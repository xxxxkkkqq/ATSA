# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Prepare deterministic, episode-boundary-preserving Omni-Modal packed shards."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import struct
import sys
import tempfile
from typing import Any, Iterable, Iterator

import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import save_file
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.omni_talker import RVQ_BOOKS, RVQ_VOCAB  # noqa: E402
from src.omni_vision import AUDIO_PAD_ID, IMAGE_PAD_ID, VIDEO_PAD_ID  # noqa: E402
from tools.phase2b_sources import (  # noqa: E402
    MATHARENA_SOURCE_IDS,
    PHASE2B_SFT_SOURCE_IDS,
    SWE_SOURCE_IDS,
    THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
    TRACE_JSONL_SOURCE_IDS,
    has_lean_sorry_or_admit,
    iter_coding_traces_jsonl_episodes,
    iter_fenicsx_pde_episodes,
    iter_goedel_lean4_episodes,
    iter_high_quality_cpt_encoded,
    iter_matharena_episodes,
    iter_swe_parquet_episodes,
    iter_webarena_frontier_episodes,
    strip_explicit_cot as _strip_explicit_cot_raw,
)

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ROLES = ("system", "user", "assistant", "tool")
ASSISTANT_HEADER = IM_START + "assistant\n"


def render_turn(role: str, content: str) -> str:
    if role not in ROLES:
        raise ValueError(f"unsupported role: {role!r}")
    return f"{IM_START}{role}\n{content}{IM_END}\n"


def render_conversation(messages: Iterable[tuple[str, str]]) -> str:
    return "".join(render_turn(role, content) for role, content in messages)


def prediction_mask(length: int, ranges: Iterable[tuple[int, int]]) -> tuple[bool, ...]:
    if length < 2:
        raise ValueError("an episode requires at least two serialized tokens")
    mask = [False] * length
    for start, stop in ranges:
        if not (0 <= start < stop <= length):
            raise ValueError("supervised range is outside the episode")
        for idx in range(start, stop):
            mask[idx] = True
    if mask[0] or not any(mask[1:]):
        raise ValueError("episode requires at least one assistant target after position 0")
    return tuple(mask)


OMNI_ROOT = Path("/data/turing-language-lab/omni-modal")
OMNI_SOURCES_DIR = OMNI_ROOT / "sources"
EXTRACTED_VIDEOS_DIR = OMNI_ROOT / "extracted-videos"
GROUNDED_EPOCH_DIR = Path("/data/turing-language-lab/visual-sft/grounded-epoch")
MIXED_SFT_DIR = Path("/data/turing-language-lab/mixed-instruction-sft")
TOKENIZER_DIR = ROOT / "models/qwen3.5-0.8b-base"

VISION_ANCHORS = 16
VIDEO_TUBELETS = 2
VIDEO_ANCHORS = VISION_ANCHORS * VIDEO_TUBELETS
AUDIO_ANCHORS = 24
DEFAULT_MAX_PACK_TOKENS = 32768
DEFAULT_MAX_EPISODE_TOKENS = 4096
DEFAULT_REPLAY_RATIO = 0.18
SCHEMA_VERSION = "omni-packed-dataset-v1"

VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"
VIDEO_PAD = "<|video_pad|>"
AUDIO_START = "<|audio_start|>"
AUDIO_END = "<|audio_end|>"
AUDIO_PAD = "<|audio_pad|>"

IMAGE_ANCHOR_SPAN = VISION_START + (IMAGE_PAD * VISION_ANCHORS) + VISION_END
VIDEO_ANCHOR_SPAN = VISION_START + (VIDEO_PAD * VIDEO_ANCHORS) + VISION_END
AUDIO_ANCHOR_SPAN = AUDIO_START + (AUDIO_PAD * AUDIO_ANCHORS) + AUDIO_END

# Default per-domain train episode caps for Phase 2A balanced (~200M token) core language mix.
DEFAULT_PHASE2_LANGUAGE_CAPS: dict[str, int | None] = {
    "mixed-math": 50000,
    "mixed-spark": 15000,
    "mixed-proofs": 8000,
    "mixed-physics": 25000,
    "mixed-agentic": None,
    "mixed-chat": 24000,
    "mixed-cpt": 18000,
}

_SYNTHETIC_PERSONA_RE = re.compile(
    r"(?:"
    r"\bas an ai (?:language model|assistant|model|system)\b"
    r"|\bas a large language model\b"
    r"|\bi(?:'m| am) (?:just )?an ai\b"
    r"|\bhello[,!]?\s+(?:i'm|i am|my name is)\s+omni\b"
    r"|\bmy knowledge cutoff\b"
    r"|\bi cannot browse the internet\b"
    r")",
    re.IGNORECASE,
)

_LEADING_BOILERPLATE_RE = re.compile(
    r"^\s*(?:"
    r"(?:sure|certainly|absolutely|of course)\s*[!.,]+\s*"
    r"|(?:great|excellent|wonderful|good|fantastic)\s+question\s*[!.,]+\s*"
    r"|that(?:'s| is)\s+a\s+(?:great|good|very good|wonderful|excellent|interesting)\s+question\s*[!.,]+\s*"
    r"|thank(?:s| you)\s+for\s+(?:asking|your question|reaching out)\s*[!.,]+\s*"
    r"|i(?:'d| would)\s+be\s+(?:happy|glad|delighted)\s+to\s+help(?:\s+you(?:\s+with\s+that)?)?\s*[!.,]+\s*"
    r"|happy\s+to\s+help\s*[!.,]+\s*"
    r")+",
    re.IGNORECASE,
)

_TRAILING_BOILERPLATE_RE = re.compile(
    r"(?:\s*\n+|\s+)(?:"
    r"(?:i\s+)?hope\s+(?:this|that)\s+helps\s*[!.]*"
    r"|(?:please\s+)?let\s+me\s+know\s+if\s+you\s+(?:have|need)\s+any\s+(?:other\s+|further\s+|more\s+)?(?:questions|help|assistance|clarification)[^.!?\n]*[!.]*"
    r"|feel\s+free\s+to\s+(?:ask|reach\s+out)\s+if\s+you\s+(?:have|need)[^.!?\n]*[!.]*"
    r")\s*$",
    re.IGNORECASE,
)


def is_synthetic_persona_sample(text: str, *, split_name: str = "") -> bool:
    """Return True when an assistant turn contains canned AI-identity disclaimers or synthetic persona."""
    if split_name.strip().lower() == "identity":
        return True
    return bool(_SYNTHETIC_PERSONA_RE.search(text))


def strip_ai_boilerplate(text: str) -> str:
    """Strip hollow sycophantic openings and sign-off clichés while preserving substantive prose/code."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    for _ in range(2):
        next_cleaned = _LEADING_BOILERPLATE_RE.sub("", cleaned, count=1).lstrip()
        if next_cleaned == cleaned or not next_cleaned:
            break
        cleaned = next_cleaned
    for _ in range(2):
        next_cleaned = _TRAILING_BOILERPLATE_RE.sub("", cleaned, count=1).rstrip()
        if next_cleaned == cleaned or not next_cleaned:
            break
        cleaned = next_cleaned
    return cleaned


def strip_explicit_cot(text: str, *, clean_boilerplate: bool = True) -> str:
    """Strip `<think>`/`<thought>`/`<reasoning>` scratchpads and optional sycophantic boilerplate."""
    return _strip_explicit_cot_raw(
        text,
        boilerplate_cleaner=strip_ai_boilerplate if clean_boilerplate else None,
    )

PHASE_SOURCES: dict[int, tuple[str, ...]] = {
    1: (
        "grounded-epoch",
        "docmatix",
        "cauldron-ai2d",
        "cauldron-chartqa",
        "cauldron-docvqa",
        "cauldron-infographic-vqa",
        "cauldron-geomverse",
        "cauldron-intergps",
        "cauldron-tabmwp",
        "cauldron-datikz",
        "cauldron-vsr",
        "cauldron-nlvr2",
        "nextqa-mc",
        "nextqa-oe",
        "llava-video-academic",
        "librispeech-clean-100",
        "librispeech-dev-clean",
        "libritts-r-clean-100",
        "libritts-r-dev-clean",
        "esc50-audio",
        "voiceassistant-400k",
    ),
    2: (
        "grounded-epoch",
        "docmatix",
        "cauldron-ai2d",
        "cauldron-chartqa",
        "cauldron-docvqa",
        "cauldron-infographic-vqa",
        "cauldron-geomverse",
        "cauldron-intergps",
        "cauldron-tabmwp",
        "cauldron-datikz",
        "cauldron-vsr",
        "cauldron-nlvr2",
        "nextqa-mc",
        "nextqa-oe",
        "llava-video-academic",
        "librispeech-clean-100",
        "librispeech-dev-clean",
        "libritts-r-clean-100",
        "libritts-r-dev-clean",
        "esc50-audio",
        "voiceassistant-400k",
        "language-replay",
        *PHASE2B_SFT_SOURCE_IDS,
    ),
    3: (
        "voiceassistant-400k",
        "libritts-r-clean-100",
        "libritts-r-dev-clean",
    ),
}


@dataclass(frozen=True)
class OmniEpisode:
    episode_id: str
    source_id: str
    item_id: str
    modality: str  # "text" | "image" | "video" | "audio" | "omni" | "talker"
    messages: tuple[tuple[str, str], ...]
    media_refs: tuple[dict[str, Any], ...] = ()
    rvq_codes: tuple[tuple[int, ...], ...] | None = None  # [F, 8] for Phase 3


@dataclass(frozen=True)
class EncodedEpisode:
    episode_id: str
    source_id: str
    item_id: str
    split: str
    modality: str
    input_ids: tuple[int, ...]
    target_mask: tuple[bool, ...]
    supervised_ranges: tuple[tuple[int, int], ...]
    image_anchors: int
    video_anchors: int
    audio_anchors: int
    media_refs: tuple[dict[str, Any], ...]
    rvq_codes: tuple[tuple[int, ...], ...] | None = None


def deterministic_split(source_id: str, item_id: str, *, dev_mod: int = 64, test_mod: int = 64) -> str:
    """Assign train/dev/test deterministically by (source_id, item_id) with zero cross-split leakage."""
    if not source_id or not item_id:
        raise ValueError("source_id and item_id must be non-empty for split assignment")
    key = f"{source_id}:{item_id}".encode("utf-8")
    bucket = int(hashlib.sha256(key).hexdigest()[:12], 16) % (dev_mod * test_mod)
    if bucket < test_mod:
        return "dev"
    if bucket < test_mod + dev_mod:
        return "test"
    return "train"


def load_omni_tokenizer(tokenizer_dir: Path = TOKENIZER_DIR):
    return AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)


def format_anchor_span(modality: str, count: int = 1) -> str:
    if count < 0:
        raise ValueError("anchor span count must be non-negative")
    if modality == "image":
        return IMAGE_ANCHOR_SPAN * count
    if modality == "video":
        return VIDEO_ANCHOR_SPAN * count
    if modality == "audio":
        return AUDIO_ANCHOR_SPAN * count
    raise ValueError(f"unsupported anchor modality: {modality}")


def encode_causal_episode(
    tokenizer,
    episode: OmniEpisode,
    *,
    split: str,
    max_tokens: int = DEFAULT_MAX_EPISODE_TOKENS,
    forbid_explicit_cot: bool = True,
) -> EncodedEpisode:
    """Render `<|im_start|>role\\n...<|im_end|>\\n` and derive exact assistant-only target_mask."""
    if split not in ("train", "dev", "test"):
        raise ValueError(f"invalid split: {split}")
    messages = episode.messages
    if not messages or messages[-1][0] != "assistant":
        raise ValueError(f"episode {episode.episode_id} must end with an assistant turn")
    for idx, (role, content) in enumerate(messages):
        if role not in ROLES:
            raise ValueError(f"unsupported role {role!r} in {episode.episode_id}")
        if role == "system" and idx != 0:
            raise ValueError(f"system message must be first in {episode.episode_id}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"empty message content in {episode.episode_id}")
        if IM_START in content or IM_END in content:
            raise ValueError(f"injected role token in {episode.episode_id}")

    # O(N) per-turn tokenization: `<|im_start|>` and `<|im_end|>` are non-mergeable special tokens,
    # so turn renders compose associatively without O(K * N) prefix re-encoding on 256K trajectories.
    assistant_head = tuple(tokenizer.encode(ASSISTANT_HEADER, add_special_tokens=False))
    tokens_list: list[int] = []
    ranges: list[tuple[int, int]] = []
    for idx, (role, content) in enumerate(messages):
        turn_start = len(tokens_list)
        turn_tokens = tuple(
            tokenizer.encode(render_turn(role, content), add_special_tokens=False)
        )
        if not turn_tokens:
            raise ValueError(f"empty tokenized turn {idx} in {episode.episode_id}")
        if role == "assistant":
            body_tokens = tuple(
                tokenizer.encode(ASSISTANT_HEADER + content + IM_END, add_special_tokens=False)
            )
            if (
                len(turn_tokens) < len(body_tokens)
                or len(body_tokens) <= len(assistant_head)
                or turn_tokens[: len(assistant_head)] != assistant_head
                or turn_tokens[: len(body_tokens)] != body_tokens
            ):
                raise ValueError(
                    f"assistant boundary mismatch at turn {idx} in {episode.episode_id}"
                )
            ranges.append((turn_start + len(assistant_head), turn_start + len(body_tokens)))
        tokens_list.extend(turn_tokens)
        if len(tokens_list) > max_tokens:
            raise ValueError(
                f"episode {episode.episode_id} token length > {max_tokens}"
            )

    tokens = tuple(tokens_list)
    if not (2 <= len(tokens) <= max_tokens):
        raise ValueError(
            f"episode {episode.episode_id} token length {len(tokens)} outside [2, {max_tokens}]"
        )
    if forbid_explicit_cot and (
        THINK_START_TOKEN_ID in tokens or THINK_END_TOKEN_ID in tokens
    ):
        raise ValueError(f"explicit <think> token forbidden in {episode.episode_id}")

    mask = prediction_mask(len(tokens), ranges)
    image_anchors = sum(1 for tok in tokens if tok == IMAGE_PAD_ID)
    video_anchors = sum(1 for tok in tokens if tok == VIDEO_PAD_ID)
    audio_anchors = sum(1 for tok in tokens if tok == AUDIO_PAD_ID)

    if image_anchors % VISION_ANCHORS != 0:
        raise ValueError(
            f"image anchor count {image_anchors} is not a multiple of {VISION_ANCHORS}"
        )
    if video_anchors % VIDEO_ANCHORS != 0:
        raise ValueError(
            f"video anchor count {video_anchors} is not a multiple of {VIDEO_ANCHORS}"
        )
    if audio_anchors % AUDIO_ANCHORS != 0:
        raise ValueError(
            f"audio anchor count {audio_anchors} is not a multiple of {AUDIO_ANCHORS}"
        )

    if episode.rvq_codes is not None:
        for frame in episode.rvq_codes:
            if len(frame) != RVQ_BOOKS or any(not (0 <= c < RVQ_VOCAB) for c in frame):
                raise ValueError(f"invalid RVQ code frame in {episode.episode_id}")

    return EncodedEpisode(
        episode_id=episode.episode_id,
        source_id=episode.source_id,
        item_id=episode.item_id,
        split=split,
        modality=episode.modality,
        input_ids=tokens,
        target_mask=mask,
        supervised_ranges=tuple(ranges),
        image_anchors=image_anchors,
        video_anchors=video_anchors,
        audio_anchors=audio_anchors,
        media_refs=episode.media_refs,
        rvq_codes=episode.rvq_codes,
    )


def pack_episodes(
    episodes: Iterable[EncodedEpisode],
    *,
    max_pack_tokens: int = DEFAULT_MAX_PACK_TOKENS,
) -> list[list[EncodedEpisode]]:
    """Greedily pack complete episodes into shards without ever splitting or crossing boundaries."""
    if max_pack_tokens < 2:
        raise ValueError("max_pack_tokens must be >= 2")
    packs: list[list[EncodedEpisode]] = []
    current: list[EncodedEpisode] = []
    current_tokens = 0
    for ep in episodes:
        ep_len = len(ep.input_ids)
        if ep_len > max_pack_tokens:
            raise ValueError(
                f"episode {ep.episode_id} length {ep_len} exceeds max_pack_tokens {max_pack_tokens}"
            )
        if current and current_tokens + ep_len > max_pack_tokens:
            packs.append(current)
            current = []
            current_tokens = 0
        current.append(ep)
        current_tokens += ep_len
    if current:
        packs.append(current)
    return packs


def discover_omni_sources(
    sources_dir: Path = OMNI_SOURCES_DIR,
) -> dict[str, list[Path]]:
    """Discover ready data files in `sources_dir` without receipt/hash gating."""
    found: dict[str, list[Path]] = {}
    if not sources_dir.exists():
        return found
    for source_dir in sorted(p for p in sources_dir.iterdir() if p.is_dir()):
        source_id = source_dir.name
        files: list[Path] = []
        for data_path in sorted(source_dir.iterdir()):
            if not data_path.is_file():
                continue
            name = data_path.name
            if (
                name.endswith(".receipt.json")
                or name.endswith(".part")
                or name.endswith(".part.json")
                or name.endswith(".tmp")
            ):
                continue
            files.append(data_path)
        if files:
            found[source_id] = files
    return found


def _iter_docmatix(path: Path, limit: int | None) -> Iterator[OmniEpisode]:
    count = 0
    parquet_row = 0
    source_path = str(path)
    with pq.ParquetFile(path, pre_buffer=False) as pf:
        for batch in pf.iter_batches(batch_size=16, use_threads=False):
            for row in batch.to_pylist():
                row_idx = parquet_row
                parquet_row += 1
                images = row.get("images") or []
                texts = row.get("texts") or []
                if not images or not texts:
                    continue
                messages: list[tuple[str, str]] = []
                prefix = format_anchor_span("image", len(images))
                for turn_idx, pair in enumerate(texts):
                    user_txt = (pair.get("user") or "").strip()
                    asst_txt = (pair.get("assistant") or "").strip()
                    if not user_txt or not asst_txt:
                        continue
                    if turn_idx == 0:
                        user_txt = f"{prefix}\n{user_txt}"
                    messages.append(("user", user_txt))
                    messages.append(("assistant", asst_txt))
                if not messages:
                    continue
                item_id = f"{path.stem}:{row_idx}"
                yield OmniEpisode(
                    episode_id=f"docmatix/{item_id}",
                    source_id="docmatix",
                    item_id=item_id,
                    modality="image",
                    messages=tuple(messages),
                    media_refs=tuple(
                        {
                            "type": "image",
                            "kind": "parquet",
                            "source_id": "docmatix",
                            "source_file": path.name,
                            "source_path": source_path,
                            "row": row_idx,
                            "index": i,
                        }
                        for i in range(len(images))
                    ),
                )
                count += 1
                if limit is not None and count >= limit:
                    return


def _iter_cauldron(source_id: str, path: Path, limit: int | None) -> Iterator[OmniEpisode]:
    count = 0
    parquet_row = 0
    source_path = str(path)
    with pq.ParquetFile(path, pre_buffer=False) as pf:
        for batch in pf.iter_batches(batch_size=32, use_threads=False):
            for row in batch.to_pylist():
                row_idx = parquet_row
                parquet_row += 1
                images = row.get("images") or []
                texts = row.get("texts") or []
                if not images or not texts:
                    continue
                messages: list[tuple[str, str]] = []
                prefix = format_anchor_span("image", len(images))
                for turn_idx, pair in enumerate(texts):
                    user_txt = (pair.get("user") or "").strip()
                    asst_txt = (pair.get("assistant") or "").strip()
                    if not user_txt or not asst_txt:
                        continue
                    if turn_idx == 0:
                        user_txt = f"{prefix}\n{user_txt}"
                    messages.append(("user", user_txt))
                    messages.append(("assistant", asst_txt))
                if not messages:
                    continue
                item_id = f"{path.stem}:{row_idx}"
                yield OmniEpisode(
                    episode_id=f"{source_id}/{item_id}",
                    source_id=source_id,
                    item_id=item_id,
                    modality="image",
                    messages=tuple(messages),
                    media_refs=tuple(
                        {
                            "type": "image",
                            "kind": "parquet",
                            "source_id": source_id,
                            "source_file": path.name,
                            "source_path": source_path,
                            "row": row_idx,
                            "index": i,
                        }
                        for i in range(len(images))
                    ),
                )
                count += 1
                if limit is not None and count >= limit:
                    return


def _iter_nextqa(
    source_id: str,
    path: Path,
    limit: int | None,
    extracted_dir: Path = EXTRACTED_VIDEOS_DIR / "nextqa",
) -> Iterator[OmniEpisode]:
    count = 0
    with pq.ParquetFile(path, pre_buffer=False) as pf:
        for batch in pf.iter_batches(batch_size=64, use_threads=False):
            for row in batch.to_pylist():
                question = str(row.get("question") or "").strip()
                if not question:
                    continue
                video_id = str(row.get("video", count))
                video_path = extracted_dir / f"{video_id}.mp4"
                if not video_path.is_file():
                    continue
                qid = str(row.get("qid", count))
                if source_id == "nextqa-mc":
                    choices = [str(row.get(f"a{i}", "")).strip() for i in range(5)]
                    ans_idx = row.get("answer")
                    if not isinstance(ans_idx, int) or not (0 <= ans_idx < len(choices)):
                        continue
                    options_text = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))
                    user_txt = f"{format_anchor_span('video', 1)}\n{question}\n{options_text}"
                    asst_txt = f"{chr(65 + ans_idx)}. {choices[ans_idx]}"
                else:
                    asst_txt = str(row.get("answer") or "").strip()
                    if not asst_txt:
                        continue
                    user_txt = f"{format_anchor_span('video', 1)}\n{question}"
                item_id = f"{video_id}:{qid}"
                yield OmniEpisode(
                    episode_id=f"{source_id}/{item_id}",
                    source_id=source_id,
                    item_id=item_id,
                    modality="video",
                    messages=(("user", user_txt), ("assistant", asst_txt)),
                    media_refs=(
                        {
                            "type": "video",
                            "kind": "video-file",
                            "video_path": str(video_path),
                        },
                    ),
                )
                count += 1
                if limit is not None and count >= limit:
                    return


def _iter_llava_video(
    path: Path,
    limit: int | None,
    extracted_dir: Path = EXTRACTED_VIDEOS_DIR / "llava-video-academic",
) -> Iterator[OmniEpisode]:
    if not path.name.endswith("_processed.json"):
        return
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        return
    count = 0
    stem = path.stem
    for row_idx, row in enumerate(records):
        rel_video = str(row.get("video") or "").strip()
        if not rel_video:
            continue
        video_path = extracted_dir / rel_video
        if not video_path.is_file():
            continue
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        messages: list[tuple[str, str]] = []
        valid = True
        for turn_idx in range(0, len(convs) - 1, 2):
            h_turn = convs[turn_idx]
            g_turn = convs[turn_idx + 1]
            if h_turn.get("from") != "human" or g_turn.get("from") != "gpt":
                valid = False
                break
            u_txt = str(h_turn.get("value") or "").replace("<image>", "").strip()
            a_txt = str(g_turn.get("value") or "").strip()
            if not u_txt or not a_txt:
                valid = False
                break
            if turn_idx == 0:
                u_txt = f"{format_anchor_span('video', 1)}\n{u_txt}"
            messages.append(("user", u_txt))
            messages.append(("assistant", a_txt))
        if not valid or not messages:
            continue
        raw_id = str(row.get("id") or row_idx)
        item_id = rel_video
        yield OmniEpisode(
            episode_id=f"llava-video-academic/{stem}:{raw_id}:{row_idx}",
            source_id="llava-video-academic",
            item_id=item_id,
            modality="video",
            messages=tuple(messages),
            media_refs=(
                {
                    "type": "video",
                    "kind": "video-file",
                    "video_path": str(video_path),
                },
            ),
        )
        count += 1
        if limit is not None and count >= limit:
            return


def _iter_audio_parquet(source_id: str, path: Path, limit: int | None) -> Iterator[OmniEpisode]:
    count = 0
    parquet_row = 0
    source_path = str(path)
    text_cols = (
        ["answer", "question", "index", "split_name"]
        if source_id == "voiceassistant-400k"
        else ["text", "text_normalized", "category", "id", "filename"]
    )
    audio_col = "question_audio" if source_id == "voiceassistant-400k" else "audio"
    with pq.ParquetFile(path, pre_buffer=False) as pf:
        avail_cols = [c for c in text_cols if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=32, columns=avail_cols, use_threads=False):
            for row in batch.to_pylist():
                row_idx = parquet_row
                parquet_row += 1
                if source_id == "voiceassistant-400k":
                    asst_txt = str(row.get("answer") or "").strip()
                    if not asst_txt:
                        continue
                    split_tag = str(row.get("split_name") or "")
                    if is_synthetic_persona_sample(asst_txt, split_name=split_tag):
                        continue
                    asst_txt = strip_ai_boilerplate(asst_txt)
                    if len(asst_txt) < 2:
                        continue
                    item_id = f"{path.stem}:{row.get('split_name', '')}:{row.get('index', row_idx)}:{row_idx}"
                    user_txt = f"{format_anchor_span('audio', 1)}\nRespond helpfully to the user's spoken request."
                else:
                    asst_txt = str(
                        row.get("text_normalized")
                        or row.get("text")
                        or row.get("category")
                        or ""
                    ).strip()
                    if not asst_txt:
                        continue
                    item_id = str(row.get("id") or row.get("filename") or f"{path.stem}:{row_idx}")
                    prompt = (
                        "Classify the sound in this audio clip."
                        if source_id == "esc50-audio"
                        else "Transcribe the spoken audio."
                    )
                    user_txt = f"{format_anchor_span('audio', 1)}\n{prompt}"
                yield OmniEpisode(
                    episode_id=f"{source_id}/{item_id}",
                    source_id=source_id,
                    item_id=item_id,
                    modality="audio",
                    messages=(("user", user_txt), ("assistant", asst_txt)),
                    media_refs=(
                        {
                            "type": "audio",
                            "kind": "audio-parquet",
                            "source_id": source_id,
                            "source_file": path.name,
                            "source_path": source_path,
                            "row": row_idx,
                            "column": audio_col,
                        },
                    ),
                )
                count += 1
                if limit is not None and count >= limit:
                    return


def _iter_grounded_epoch(
    epoch_dir: Path = GROUNDED_EPOCH_DIR,
    limit: int | None = None,
    tokenizer=None,
) -> Iterator[OmniEpisode]:
    db_path = epoch_dir / "epoch.sqlite"
    if not db_path.exists():
        return
    if tokenizer is None:
        tokenizer = load_omni_tokenizer()
    con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    try:
        query = "SELECT idx, source, loc, grp, first_image, second_image, ids, lo, hi FROM epoch ORDER BY idx"
        if limit is not None:
            query += f" LIMIT {int(limit)}"
        for idx, source, loc, grp, img1, img2, ids_blob, lo, hi in con.execute(query):
            token_ids = struct.unpack(f"<{len(ids_blob) // 4}I", ids_blob)
            full_text = tokenizer.decode(token_ids, skip_special_tokens=False)
            # Extract user and assistant turns from the grounded-epoch serialized conversation
            if IM_START + "user\n" not in full_text or IM_START + "assistant\n" not in full_text:
                continue
            user_part = full_text.split(IM_START + "user\n", 1)[1].split(IM_END, 1)[0]
            asst_part = full_text.split(IM_START + "assistant\n", 1)[1].split(IM_END, 1)[0]
            num_images = 2 if img2 is not None else 1
            user_txt = f"{format_anchor_span('image', num_images)}\n{user_part.strip()}"
            item_id = f"{source}:{grp}:{loc}:{idx}"
            media = [{"type": "image", "kind": "grounded-epoch", "asset_id": int(img1)}]
            if img2 is not None:
                media.append({"type": "image", "kind": "grounded-epoch", "asset_id": int(img2)})
            yield OmniEpisode(
                episode_id=f"grounded-epoch/{item_id}",
                source_id="grounded-epoch",
                item_id=item_id,
                modality="image",
                messages=(("user", user_txt), ("assistant", asst_part.strip())),
                media_refs=tuple(media),
            )
    finally:
        con.close()


def _iter_language_replay(
    mixed_dir: Path = MIXED_SFT_DIR,
    limit: int | None = None,
    tokenizer=None,
    clean_boilerplate: bool = True,
) -> Iterator[OmniEpisode]:
    """Stream language replay episodes from mixed-instruction-sft staged shards."""
    if not mixed_dir.exists():
        return
    if tokenizer is None:
        tokenizer = load_omni_tokenizer()
    count = 0
    for folder in sorted(p for p in mixed_dir.iterdir() if p.is_dir()):
        rows_path = folder / "rows.jsonl"
        tokens_path = folder / "tokens.u32"
        if not rows_path.exists() or not tokens_path.exists():
            continue
        with rows_path.open("rb") as meta_f, tokens_path.open("rb") as tok_f:
            for line in meta_f:
                row = json.loads(line)
                if "supervised_ranges" not in row and "supervised_range" not in row:
                    continue
                n = int(row["inputs"])
                offset = int(row["offset"])
                tok_f.seek(offset * 4)
                buf = tok_f.read((n + 1) * 4)
                if len(buf) != (n + 1) * 4:
                    continue
                token_ids = np.frombuffer(buf, dtype="<u4").tolist()
                text = tokenizer.decode(token_ids, skip_special_tokens=False)
                if IM_START + "user\n" not in text or IM_START + "assistant\n" not in text:
                    continue
                user_part = text.split(IM_START + "user\n", 1)[1].split(IM_END, 1)[0].strip()
                asst_part = text.split(IM_START + "assistant\n", 1)[1].split(IM_END, 1)[0].strip()
                if clean_boilerplate:
                    if is_synthetic_persona_sample(asst_part):
                        continue
                    asst_part = strip_ai_boilerplate(asst_part)
                if not user_part or not asst_part:
                    continue
                item_id = f"{folder.name}:{row['id']}"
                yield OmniEpisode(
                    episode_id=f"language-replay/{item_id}",
                    source_id="language-replay",
                    item_id=item_id,
                    modality="text",
                    messages=(("user", user_part), ("assistant", asst_part)),
                )
                count += 1
                if limit is not None and count >= limit:
                    return


def _parse_chatml_turns(text: str) -> list[tuple[str, str]] | None:
    """Parse serialized `<|im_start|>role\\n...<|im_end|>` text into `(role, content)` pairs."""
    turns: list[tuple[str, str]] = []
    pos = 0
    while True:
        start = text.find(IM_START, pos)
        if start < 0:
            break
        nl = text.find("\n", start + len(IM_START))
        if nl < 0:
            return None
        role = text[start + len(IM_START) : nl].strip()
        if role not in ROLES:
            return None
        end = text.find(IM_END, nl + 1)
        if end < 0:
            return None
        body = text[nl + 1 : end]
        turns.append((role, body))
        pos = end + len(IM_END)
    if not turns or turns[-1][0] != "assistant":
        return None
    return turns


def iter_curated_mixed_language_encoded(
    tokenizer,
    *,
    mixed_dir: Path = MIXED_SFT_DIR,
    min_tokens: int = 2,
    max_tokens: int = 8192,
    cpt_min_tokens: int | None = None,
    domain_caps: dict[str, int | None] | None = None,
    clean_boilerplate: bool = True,
    forbid_explicit_cot: bool = True,
    supervise_all_tool_turns: bool = True,
    filter_stats: Counter[str] | None = None,
) -> Iterator[EncodedEpisode]:
    """Stream pre-tokenized SFT & CPT episodes from `mixed-instruction-sft` with anti-boilerplate filtering.

    Preserves exact multi-turn `supervised_ranges`, original deduplicated `train`/`dev`/`test` splits,
    prioritizes multi-turn chat trajectories, strips sycophantic chat boilerplate, and includes
    native Gutenberg prose + code CPT anchors.
    """
    locators_db = mixed_dir / "sft-families/locators.sqlite"
    if not locators_db.is_file():
        return

    caps = dict(DEFAULT_PHASE2_LANGUAGE_CAPS if domain_caps is None else domain_caps)
    counts: Counter[str] = Counter()
    stats = filter_stats if filter_stats is not None else Counter()

    removed_families: set[int] = set()
    review_root = mixed_dir / "sft-content-review"
    if review_root.is_dir():
        review_dirs = sorted(p for p in review_root.iterdir() if p.is_dir())
        if review_dirs:
            rem_file = review_dirs[-1] / "removed-original-families.json"
            if rem_file.is_file():
                removed_families = set(json.loads(rem_file.read_text(encoding="utf-8")))

    omitted_families: set[int] = set()
    omit_file = mixed_dir / "supervised-selection/omitted-supplement.json"
    if omit_file.is_file():
        omitted_families = set(json.loads(omit_file.read_text(encoding="utf-8")))

    def _decode_row_episode(
        shard_dir: Path,
        tok_arr: np.ndarray,
        row: dict[str, Any],
        source_tag: str,
        split: str,
        is_chat: bool,
    ) -> EncodedEpisode | None:
        n_inputs = int(row["inputs"])
        seq_len = n_inputs + 1
        if not (max(2, min_tokens) <= seq_len <= max_tokens):
            stats["skipped_length"] += 1
            return None
        offset = int(row["offset"])
        if offset < 0 or offset + seq_len > tok_arr.shape[0]:
            return None

        raw_ranges = row.get("supervised_ranges")
        if raw_ranges is None and "supervised_range" in row:
            raw_ranges = [row["supervised_range"]]
        if not raw_ranges:
            return None
        ranges = tuple((int(lo), int(hi)) for lo, hi in raw_ranges if 0 < int(lo) < int(hi) <= seq_len)
        if not ranges:
            return None

        seq_list = tok_arr[offset : offset + seq_len].tolist()
        item_id = f"{shard_dir.name}:{row.get('id', offset)}"
        if forbid_explicit_cot and (
            THINK_START_TOKEN_ID in seq_list or THINK_END_TOKEN_ID in seq_list
        ):
            stats["dropped_explicit_cot"] += 1
            return None

        is_tool_trajectory = supervise_all_tool_turns and (
            str(row.get("subset") or "").lower() == "tir"
            or source_tag in ("mixed-agentic", "mixed-gpt", "mixed-opus")
        )
        if is_tool_trajectory:
            full_text = tokenizer.decode(seq_list, skip_special_tokens=False)
            turns = _parse_chatml_turns(full_text)
            if turns is not None and any(r == "tool" for r, _ in turns):
                cleaned_turns: list[tuple[str, str]] = []
                for role, content in turns:
                    if role == "assistant":
                        content = strip_explicit_cot(content, clean_boilerplate=clean_boilerplate)
                    else:
                        content = content.strip()
                    if not content:
                        cleaned_turns = []
                        break
                    cleaned_turns.append((role, content))
                if cleaned_turns and cleaned_turns[-1][0] == "assistant":
                    try:
                        rewritten_tir = encode_causal_episode(
                            tokenizer,
                            OmniEpisode(
                                episode_id=f"{source_tag}/{item_id}",
                                source_id=source_tag,
                                item_id=item_id,
                                modality="text",
                                messages=tuple(cleaned_turns),
                            ),
                            split=split,
                            max_tokens=max_tokens,
                            forbid_explicit_cot=forbid_explicit_cot,
                        )
                        stats["reencoded_multiturn_tir"] += 1
                        return rewritten_tir
                    except ValueError:
                        pass

        if is_chat and clean_boilerplate:
            # Fast boundary probe on first/last tokens of each assistant turn before full decode.
            needs_rewrite = False
            for lo, hi in ranges:
                # Exclude trailing `<|im_end|>` token at `hi - 1` when inspecting text boundaries.
                body_end = hi - 1 if seq_list[hi - 1] == tokenizer.eos_token_id or hi - lo > 1 else hi
                head_txt = tokenizer.decode(seq_list[lo : min(body_end, lo + 36)], skip_special_tokens=True)
                tail_txt = tokenizer.decode(seq_list[max(lo, body_end - 36) : body_end], skip_special_tokens=True)
                if is_synthetic_persona_sample(head_txt) or is_synthetic_persona_sample(tail_txt):
                    stats["dropped_persona"] += 1
                    return None
                if _LEADING_BOILERPLATE_RE.search(head_txt) or _TRAILING_BOILERPLATE_RE.search(tail_txt):
                    needs_rewrite = True

            if needs_rewrite:
                full_text = tokenizer.decode(seq_list, skip_special_tokens=False)
                turns = _parse_chatml_turns(full_text)
                if turns is None:
                    return None
                cleaned_turns: list[tuple[str, str]] = []
                for role, content in turns:
                    if role == "assistant":
                        if is_synthetic_persona_sample(content):
                            stats["dropped_persona"] += 1
                            return None
                        content = strip_ai_boilerplate(content)
                    if not content.strip():
                        return None
                    cleaned_turns.append((role, content))
                try:
                    rewritten = encode_causal_episode(
                        tokenizer,
                        OmniEpisode(
                            episode_id=f"{source_tag}/{item_id}",
                            source_id=source_tag,
                            item_id=item_id,
                            modality="text",
                            messages=tuple(cleaned_turns),
                        ),
                        split=split,
                        max_tokens=max_tokens,
                    )
                except ValueError:
                    return None
                stats["stripped_boilerplate"] += 1
                return rewritten

        try:
            mask = prediction_mask(seq_len, ranges)
        except ValueError:
            return None

        return EncodedEpisode(
            episode_id=f"{source_tag}/{item_id}",
            source_id=source_tag,
            item_id=item_id,
            split=split,
            modality="text",
            input_ids=tuple(seq_list),
            target_mask=mask,
            supervised_ranges=ranges,
            image_anchors=0,
            video_anchors=0,
            audio_anchors=0,
            media_refs=(),
        )

    con = sqlite3.connect(f"file:{locators_db}?mode=ro&immutable=1", uri=True)
    try:
        shard_paths = dict(con.execute("SELECT n, path FROM shards").fetchall())
        # Prioritize multi-turn chat shards first (`multi_turn_instruction_following`), then general shards.
        ordered_shards = sorted(
            shard_paths.items(),
            key=lambda kv: (0 if "multi_turn" in kv[1] else 1, kv[0]),
        )
        for shard_n, rel_path in ordered_shards:
            shard_dir = mixed_dir / rel_path
            rows_path = shard_dir / "rows.jsonl"
            tokens_path = shard_dir / "tokens.u32"
            if not rows_path.is_file() or not tokens_path.is_file():
                continue
            ep_rows = con.execute(
                "SELECT source, meta_offset, meta_bytes, family, split FROM episodes WHERE shard=? ORDER BY meta_offset",
                (shard_n,),
            ).fetchall()
            if not ep_rows:
                continue
            # Skip opening train-only shards once their domain cap is already full.
            first_src = f"mixed-{ep_rows[0][0]}"
            cap = caps.get(first_src)
            if (
                cap is not None
                and counts[first_src] >= cap
                and all(r[4] == "train" and f"mixed-{r[0]}" == first_src for r in ep_rows)
            ):
                continue

            tok_arr = np.memmap(tokens_path, dtype="<u4", mode="r")
            with rows_path.open("rb") as meta_f:
                for src_name, m_off, m_bytes, fam, split in ep_rows:
                    if split not in ("train", "dev", "test"):
                        continue
                    if int(fam) in removed_families or int(fam) in omitted_families:
                        continue
                    source_tag = f"mixed-{src_name}"
                    dom_cap = caps.get(source_tag)
                    if split == "train" and dom_cap is not None and counts[source_tag] >= dom_cap:
                        continue
                    meta_f.seek(int(m_off))
                    row = json.loads(meta_f.read(int(m_bytes)))
                    enc = _decode_row_episode(
                        shard_dir,
                        tok_arr,
                        row,
                        source_tag,
                        split,
                        is_chat=(src_name == "chat"),
                    )
                    if enc is None:
                        continue
                    if split == "train":
                        counts[source_tag] += 1
                    yield enc
            del tok_arr
    finally:
        con.close()

    # Stream native CPT prose & code pools (Project Gutenberg + verified code origins).
    cpt_cap = caps.get("mixed-cpt")
    effective_cpt_min = max(2, min_tokens if cpt_min_tokens is None else cpt_min_tokens)
    cpt_pools = (
        "code-origins",
        "numerical-code-origins",
        "gutenberg-candidates",
        "gutenberg-extension",
        "gutenberg-shards-4-7",
    )
    for pool_name in cpt_pools:
        if cpt_cap is not None and counts["mixed-cpt"] >= cpt_cap:
            break
        pool_dir = mixed_dir / pool_name
        rows_path = pool_dir / "rows.jsonl"
        tokens_path = pool_dir / "tokens.u32"
        if not rows_path.is_file() or not tokens_path.is_file():
            continue
        tok_arr = np.memmap(tokens_path, dtype="<u4", mode="r")
        with rows_path.open("rb") as meta_f:
            for line in meta_f:
                row = json.loads(line)
                n_inputs = int(row.get("inputs", 0))
                seq_len = n_inputs + 1
                if not (effective_cpt_min <= seq_len <= max_tokens):
                    continue
                offset = int(row["offset"])
                if offset < 0 or offset + seq_len > tok_arr.shape[0]:
                    continue
                item_id = f"{pool_name}:{row.get('id', offset)}"
                split = deterministic_split("mixed-cpt", item_id)
                if cpt_cap is not None and counts["mixed-cpt"] >= cpt_cap:
                    break
                seq_list = tok_arr[offset : offset + seq_len].tolist()
                if forbid_explicit_cot and (
                    THINK_START_TOKEN_ID in seq_list or THINK_END_TOKEN_ID in seq_list
                ):
                    continue
                mask = (False,) + (True,) * (seq_len - 1)
                if split == "train":
                    counts["mixed-cpt"] += 1
                yield EncodedEpisode(
                    episode_id=f"mixed-cpt/{item_id}",
                    source_id="mixed-cpt",
                    item_id=item_id,
                    split=split,
                    modality="text",
                    input_ids=tuple(seq_list),
                    target_mask=mask,
                    supervised_ranges=((1, seq_len),),
                    image_anchors=0,
                    video_anchors=0,
                    audio_anchors=0,
                    media_refs=(),
                )
        del tok_arr


def iter_reused_phase1_encoded(
    phase1_dir: Path,
    *,
    exclude_sources: set[str] | None = None,
    allowed_sources: set[str] | None = None,
) -> Iterator[EncodedEpisode]:
    """Fast-stream already-validated `EncodedEpisode` items from an existing Phase 1 directory."""
    db_path = phase1_dir / "index.sqlite"
    manifest_path = phase1_dir / "manifest.json"
    if not db_path.is_file() or not manifest_path.is_file():
        return
    excluded = exclude_sources or set()
    con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    try:
        shards = con.execute("SELECT shard_id, filename FROM shards ORDER BY shard_id").fetchall()
        for shard_id, filename in shards:
            shard_path = phase1_dir / filename
            if not shard_path.is_file():
                continue
            rows = con.execute(
                "SELECT episode_id, source_id, item_id, split, modality, offset, length, "
                "image_anchors, video_anchors, audio_anchors, media_refs_json "
                "FROM episodes WHERE shard_id=? ORDER BY offset",
                (int(shard_id),),
            ).fetchall()
            if not rows:
                continue
            tensors = None
            for (
                ep_id,
                src_id,
                item_id,
                split,
                modality,
                offset,
                length,
                img_anc,
                vid_anc,
                aud_anc,
                refs_json,
            ) in rows:
                if src_id in excluded:
                    continue
                if allowed_sources is not None and src_id not in allowed_sources:
                    continue
                if tensors is None:
                    from safetensors.torch import load_file as _load_sf

                    tensors = _load_sf(str(shard_path))
                off = int(offset)
                ln = int(length)
                ids = tuple(tensors["input_ids"][off : off + ln].tolist())
                mask = tuple(bool(x) for x in tensors["target_mask"][off : off + ln].tolist())
                yield EncodedEpisode(
                    episode_id=str(ep_id),
                    source_id=str(src_id),
                    item_id=str(item_id),
                    split=str(split),
                    modality=str(modality),
                    input_ids=ids,
                    target_mask=mask,
                    supervised_ranges=(),
                    image_anchors=int(img_anc),
                    video_anchors=int(vid_anc),
                    audio_anchors=int(aud_anc),
                    media_refs=tuple(json.loads(refs_json)),
                )
            del tensors
    finally:
        con.close()


def interleave_encoded_streams(
    primary: Iterable[EncodedEpisode],
    secondary: Iterable[EncodedEpisode],
    *,
    primary_block_tokens: int = 8192,
    secondary_block_tokens: int = 8192,
) -> Iterator[EncodedEpisode]:
    """Interleave two `EncodedEpisode` streams in token-sized blocks to preserve parquet locality while mixing shards."""
    it_a = iter(primary)
    it_b = iter(secondary)
    done_a = False
    done_b = False

    while not (done_a and done_b):
        if not done_a:
            tok_a = 0
            while tok_a < primary_block_tokens:
                try:
                    ep = next(it_a)
                except StopIteration:
                    done_a = True
                    break
                yield ep
                tok_a += len(ep.input_ids)
        if not done_b:
            tok_b = 0
            while tok_b < secondary_block_tokens:
                try:
                    ep = next(it_b)
                except StopIteration:
                    done_b = True
                    break
                yield ep
                tok_b += len(ep.input_ids)


def iter_phase_episodes(
    phase: int,
    *,
    max_episodes: int | None = None,
    max_per_source: int | None = None,
    sources: Iterable[str] | None = None,
    replay_ratio: float = DEFAULT_REPLAY_RATIO,
    sources_dir: Path = OMNI_SOURCES_DIR,
    grounded_dir: Path = GROUNDED_EPOCH_DIR,
    mixed_dir: Path = MIXED_SFT_DIR,
    tokenizer=None,
) -> Iterator[OmniEpisode]:
    if phase not in PHASE_SOURCES:
        raise ValueError(f"unsupported phase: {phase}")
    if not (0.0 <= replay_ratio <= 1.0):
        raise ValueError("replay_ratio must be in [0.0, 1.0]")

    ready_sources = discover_omni_sources(sources_dir)
    phase_list = PHASE_SOURCES[phase]
    if sources is not None:
        requested = set(sources)
        unknown = requested - set(phase_list)
        if unknown:
            raise ValueError(f"sources not in phase {phase}: {sorted(unknown)}")
        active_sources = tuple(s for s in phase_list if s in requested)
    else:
        active_sources = phase_list
    allowed = set(active_sources)
    emitted = 0

    def remaining() -> int | None:
        return None if max_episodes is None else max(0, max_episodes - emitted)

    # Reserve 15-20% language replay budget in Phase 2 when max_episodes is bounded
    replay_budget: int | None = None
    omni_budget: int | None = max_episodes
    if phase == 2 and max_episodes is not None and "language-replay" in allowed:
        replay_budget = max(1, int(round(max_episodes * replay_ratio)))
        omni_budget = max(0, max_episodes - replay_budget)

    def _bound_cap(budget: int | None, so_far: int) -> int | None:
        caps = []
        if budget is not None:
            caps.append(max(0, budget - emitted))
        if max_per_source is not None:
            caps.append(max(0, max_per_source - so_far))
        return min(caps) if caps else None

    for source_id in active_sources:
        if omni_budget is not None and emitted >= omni_budget and source_id != "language-replay":
            continue
        source_emitted = 0
        if source_id == "grounded-epoch":
            cap = _bound_cap(omni_budget, source_emitted)
            if cap == 0:
                continue
            for ep in _iter_grounded_epoch(grounded_dir, limit=cap, tokenizer=tokenizer):
                yield ep
                emitted += 1
                source_emitted += 1
                if (omni_budget is not None and emitted >= omni_budget) or (
                    max_per_source is not None and source_emitted >= max_per_source
                ):
                    break
        elif source_id == "language-replay":
            cap = replay_budget if replay_budget is not None else remaining()
            if max_per_source is not None:
                cap = max_per_source if cap is None else min(cap, max_per_source)
            if cap == 0:
                continue
            for ep in _iter_language_replay(mixed_dir, limit=cap, tokenizer=tokenizer):
                yield ep
                emitted += 1
                source_emitted += 1
                if (max_episodes is not None and emitted >= max_episodes) or (
                    max_per_source is not None and source_emitted >= max_per_source
                ):
                    return
        elif source_id in ready_sources:
            if source_id == "gpt6-fenicsx-pde":
                cap = _bound_cap(omni_budget, source_emitted)
                if cap != 0:
                    for ep in iter_fenicsx_pde_episodes(
                        ready_sources[source_id],
                        episode_cls=OmniEpisode,
                        limit=cap,
                    ):
                        yield ep
                        emitted += 1
                        source_emitted += 1
                continue
            for path in ready_sources[source_id]:
                cap = _bound_cap(omni_budget, source_emitted)
                if cap == 0:
                    break
                if source_id == "docmatix":
                    it = _iter_docmatix(path, cap)
                elif source_id.startswith("cauldron-"):
                    it = _iter_cauldron(source_id, path, cap)
                elif source_id in ("nextqa-mc", "nextqa-oe"):
                    it = _iter_nextqa(source_id, path, cap)
                elif source_id == "llava-video-academic":
                    it = _iter_llava_video(path, cap)
                elif source_id in (
                    "librispeech-clean-100",
                    "librispeech-dev-clean",
                    "esc50-audio",
                    "libritts-r-clean-100",
                    "libritts-r-dev-clean",
                    "voiceassistant-400k",
                ):
                    it = _iter_audio_parquet(source_id, path, cap)
                elif source_id in SWE_SOURCE_IDS:
                    it = iter_swe_parquet_episodes(
                        source_id,
                        path,
                        episode_cls=OmniEpisode,
                        boilerplate_cleaner=strip_ai_boilerplate,
                        persona_checker=is_synthetic_persona_sample,
                        limit=cap,
                    )
                elif source_id in TRACE_JSONL_SOURCE_IDS:
                    it = iter_coding_traces_jsonl_episodes(
                        source_id,
                        path,
                        episode_cls=OmniEpisode,
                        boilerplate_cleaner=strip_ai_boilerplate,
                        persona_checker=is_synthetic_persona_sample,
                        limit=cap,
                    )
                elif source_id == "webarena-pro-frontier":
                    it = iter_webarena_frontier_episodes(
                        path,
                        episode_cls=OmniEpisode,
                        boilerplate_cleaner=strip_ai_boilerplate,
                        persona_checker=is_synthetic_persona_sample,
                        limit=cap,
                    )
                elif source_id in MATHARENA_SOURCE_IDS:
                    it = iter_matharena_episodes(
                        source_id,
                        path,
                        episode_cls=OmniEpisode,
                        boilerplate_cleaner=strip_ai_boilerplate,
                        persona_checker=is_synthetic_persona_sample,
                        limit=cap,
                    )
                elif source_id == "goedel-lean4-v2":
                    it = iter_goedel_lean4_episodes(
                        path,
                        episode_cls=OmniEpisode,
                        limit=cap,
                    )
                else:
                    continue
                for ep in it:
                    yield ep
                    emitted += 1
                    source_emitted += 1
                    if (omni_budget is not None and emitted >= omni_budget) or (
                        max_per_source is not None and source_emitted >= max_per_source
                    ):
                        break
                if max_per_source is not None and source_emitted >= max_per_source:
                    break


class StreamingPackedDatasetWriter:
    """Incremental episode-boundary-preserving shard packer with bounded host RAM."""

    def __init__(self, output_dir: Path, *, phase: int, max_pack_tokens: int) -> None:
        if max_pack_tokens < 2:
            raise ValueError("max_pack_tokens must be >= 2")
        self.output_dir = output_dir
        self.phase = phase
        self.max_pack_tokens = max_pack_tokens
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for stale in self.output_dir.glob("*-shard-*.safetensors"):
            stale.unlink()
        self._tmp = tempfile.TemporaryDirectory(dir=self.output_dir)
        self._tmp_dir = Path(self._tmp.name)
        self._db_path = self._tmp_dir / "index.sqlite"
        self._con = sqlite3.connect(self._db_path)
        self._con.execute("PRAGMA synchronous=OFF")
        self._con.execute("PRAGMA journal_mode=MEMORY")
        self._con.executescript(
            """
            CREATE TABLE shards (
                shard_id INTEGER PRIMARY KEY,
                split TEXT NOT NULL,
                filename TEXT NOT NULL,
                num_episodes INTEGER NOT NULL,
                num_tokens INTEGER NOT NULL,
                num_targets INTEGER NOT NULL
            );
            CREATE TABLE episodes (
                episode_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                item_id TEXT NOT NULL,
                split TEXT NOT NULL,
                modality TEXT NOT NULL,
                shard_id INTEGER NOT NULL,
                offset INTEGER NOT NULL,
                length INTEGER NOT NULL,
                targets INTEGER NOT NULL,
                image_anchors INTEGER NOT NULL,
                video_anchors INTEGER NOT NULL,
                audio_anchors INTEGER NOT NULL,
                media_refs_json TEXT NOT NULL
            );
            """
        )
        self.seen_items: dict[tuple[str, str], str] = {}
        self.seen_episode_ids: set[str] = set()
        self.shard_records: list[dict[str, Any]] = []
        self.split_episodes: dict[str, int] = {"train": 0, "dev": 0, "test": 0}
        self.split_tokens: dict[str, int] = {"train": 0, "dev": 0, "test": 0}
        self.split_targets: dict[str, int] = {"train": 0, "dev": 0, "test": 0}
        self.source_counts: dict[str, Counter[str]] = {
            s: Counter() for s in ("train", "dev", "test")
        }
        self._buffers: dict[str, list[EncodedEpisode]] = {
            "train": [],
            "dev": [],
            "test": [],
        }
        self._buffer_tokens: dict[str, int] = {"train": 0, "dev": 0, "test": 0}
        self._shard_id = 0
        self._closed = False

    def _flush_pack(self, split: str, pack: list[EncodedEpisode]) -> None:
        if not pack:
            return
        self._shard_id += 1
        filename = f"{split}-shard-{self._shard_id:05d}.safetensors"
        shard_path = self._tmp_dir / filename

        flat_ids: list[int] = []
        flat_mask: list[bool] = []
        cu_seqlens = [0]
        for ep in pack:
            flat_ids.extend(ep.input_ids)
            flat_mask.extend(ep.target_mask)
            cu_seqlens.append(cu_seqlens[-1] + len(ep.input_ids))

        tensors = {
            "input_ids": torch.tensor(flat_ids, dtype=torch.int64),
            "target_mask": torch.tensor(flat_mask, dtype=torch.bool),
            "cu_seqlens": torch.tensor(cu_seqlens, dtype=torch.int32),
        }
        save_file(tensors, str(shard_path))
        num_tokens = len(flat_ids)
        num_targets = sum(1 for m in flat_mask if m)
        self.split_episodes[split] += len(pack)
        self.split_tokens[split] += num_tokens
        self.split_targets[split] += num_targets

        self._con.execute(
            "INSERT INTO shards VALUES (?, ?, ?, ?, ?, ?)",
            (self._shard_id, split, filename, len(pack), num_tokens, num_targets),
        )
        offset = 0
        for ep in pack:
            ep_len = len(ep.input_ids)
            ep_targets = sum(1 for m in ep.target_mask if m)
            self._con.execute(
                "INSERT INTO episodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ep.episode_id,
                    ep.source_id,
                    ep.item_id,
                    split,
                    ep.modality,
                    self._shard_id,
                    offset,
                    ep_len,
                    ep_targets,
                    ep.image_anchors,
                    ep.video_anchors,
                    ep.audio_anchors,
                    json.dumps(ep.media_refs, separators=(",", ":")),
                ),
            )
            offset += ep_len
            self.source_counts[split][ep.source_id] += 1

        self.shard_records.append(
            {
                "shard_id": self._shard_id,
                "split": split,
                "filename": filename,
                "num_episodes": len(pack),
                "num_tokens": num_tokens,
                "num_targets": num_targets,
            }
        )
        os.replace(shard_path, self.output_dir / filename)

    def add(self, ep: EncodedEpisode) -> None:
        if ep.episode_id in self.seen_episode_ids:
            return
        key = (ep.source_id, ep.item_id)
        prev_split = self.seen_items.get(key)
        if prev_split is not None and prev_split != ep.split:
            raise ValueError(f"split leakage detected for {key}: {prev_split} vs {ep.split}")
        ep_len = len(ep.input_ids)
        if ep_len > self.max_pack_tokens:
            raise ValueError(
                f"episode {ep.episode_id} length {ep_len} exceeds max_pack_tokens {self.max_pack_tokens}"
            )
        self.seen_items[key] = ep.split
        self.seen_episode_ids.add(ep.episode_id)
        buf = self._buffers[ep.split]
        if buf and self._buffer_tokens[ep.split] + ep_len > self.max_pack_tokens:
            self._flush_pack(ep.split, buf)
            self._buffers[ep.split] = []
            self._buffer_tokens[ep.split] = 0
        self._buffers[ep.split].append(ep)
        self._buffer_tokens[ep.split] += ep_len

    def finalize(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("writer already finalized")
        self._closed = True
        try:
            for split in ("train", "dev", "test"):
                self._flush_pack(split, self._buffers[split])
                self._buffers[split] = []
            self._con.commit()
            self._con.close()
            os.replace(self._db_path, self.output_dir / "index.sqlite")
        finally:
            self._tmp.cleanup()

        split_counts = {
            split: {
                "episodes": self.split_episodes[split],
                "tokens": self.split_tokens[split],
                "targets": self.split_targets[split],
                "sources": dict(sorted(self.source_counts[split].items())),
            }
            for split in ("train", "dev", "test")
        }
        manifest = {
            "schema": SCHEMA_VERSION,
            "phase": self.phase,
            "max_pack_tokens": self.max_pack_tokens,
            "vision_anchors": VISION_ANCHORS,
            "video_anchors": VIDEO_ANCHORS,
            "audio_anchors": AUDIO_ANCHORS,
            "pad_ids": {
                "image": IMAGE_PAD_ID,
                "video": VIDEO_PAD_ID,
                "audio": AUDIO_PAD_ID,
            },
            "splits": split_counts,
            "shards": self.shard_records,
        }
        manifest_path = self.output_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return manifest

    def abort(self) -> None:
        if not self._closed:
            self._closed = True
            self._con.close()
            self._tmp.cleanup()


def write_packed_dataset(
    output_dir: Path,
    encoded_episodes: Iterable[EncodedEpisode],
    *,
    phase: int,
    max_pack_tokens: int = DEFAULT_MAX_PACK_TOKENS,
) -> dict[str, Any]:
    """Stream-pack episodes into deterministic SQLite index, safetensors shards, and manifest.json."""
    writer = StreamingPackedDatasetWriter(
        output_dir, phase=phase, max_pack_tokens=max_pack_tokens
    )
    try:
        for ep in encoded_episodes:
            writer.add(ep)
        return writer.finalize()
    except Exception:
        writer.abort()
        raise


PHASE2B_STAGE_SPECS: dict[str, dict[str, Any]] = {
    "32k": {
        "pack_tokens": 32768,
        "max_episode_tokens": 32768,
        "cpt_min_tokens": 1024,
        "ext_cpt_train_tokens": 28_000_000,
        "omni_replay_train_tokens": 30_000_000,
        "block_tokens": 16384,
    },
    "64k": {
        "pack_tokens": 65536,
        "max_episode_tokens": 65536,
        "cpt_min_tokens": 2048,
        "ext_cpt_train_tokens": 24_000_000,
        "omni_replay_train_tokens": 26_000_000,
        "block_tokens": 32768,
    },
    "256k": {
        "pack_tokens": 262144,
        "max_episode_tokens": 262144,
        "cpt_min_tokens": 4096,
        "ext_cpt_train_tokens": 22_000_000,
        "omni_replay_train_tokens": 24_000_000,
        "block_tokens": 65536,
    },
}

# Per-source caps across the unified single-pass Phase 2B frontier SFT pool (`None` = 100% uncapped).
PHASE2B_UNIFIED_SFT_CAPS: dict[str, int | None] = {
    "longtail-swe-opus55": None,
    "longtail-swe-gpt61sol": None,
    "longtail-swe-gpt56sol": None,
    "longtail-swe-gpt56luna": None,
    "swe-rebench-multi26": None,
    "swe-rebench-py26": 1500,
    "webarena-pro-frontier": None,
    "gpt-5.6-sol-traces": None,
    "fable-5-traces": None,
    "arxivmath-1026": None,
    "arxivmath-0926": None,
    "arxivmath-0826": None,
    "arxivmath-0626": None,
    "arxivmath-0526": None,
    "arxivmath-0426": None,
    "arxivmath-0326": None,
    "arxivmath-0226": None,
    "arxivmath-0126": None,
    "arxivlean-0926": None,
    "arxivlean-0626": None,
    "arxivlean-0326": None,
    "gpt6-fenicsx-pde": None,
    "goedel-lean4-v2": 8500,
}

PHASE2B_UNIFIED_MIXED_CAPS: dict[str, int | None] = {
    "mixed-math": 3000,
    "mixed-proofs": 3500,
    "mixed-spark": 2000,
    "mixed-physics": 800,
    "mixed-agentic": None,
    "mixed-chat": 1200,
    "mixed-cpt": 4500,
}


def _route_episode_stages(ep: EncodedEpisode, *, allow_bridge: bool = True) -> tuple[str, ...]:
    """Route an encoded episode to its matching curriculum stage(s) (`32k`, `64k`, `256k`) in one pass."""
    length = len(ep.input_ids)
    h = int(hashlib.sha256(ep.episode_id.encode("utf-8")).hexdigest()[:8], 16)
    if length <= 32768:
        # Bridge ~16% of 16K..32K trajectories into 64k so medium-context transitions stay smooth
        if allow_bridge and length >= 16384 and (h % 6 == 0):
            return ("32k", "64k")
        return ("32k",)
    if length <= 65536:
        # Bridge ~16% of 32K..64K trajectories into 256k
        if allow_bridge and (h % 6 == 0):
            return ("64k", "256k")
        return ("64k",)
    if length <= 262144:
        return ("256k",)
    return ()


def build_phase2b_curriculum(
    tokenizer,
    *,
    output_dir: Path,
    stages: tuple[str, ...] = ("32k", "64k", "256k"),
    sources_dir: Path = OMNI_SOURCES_DIR,
    mixed_dir: Path = MIXED_SFT_DIR,
    phase2a_dir: Path = OMNI_ROOT / "prepared-v3/phase-2",
    phase1_dir: Path = OMNI_ROOT / "prepared-v3/phase-1",
    clean_boilerplate: bool = True,
    max_episodes: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Single-pass builder for Phase 2B (`32k`, `64k`, `256k`) mixing 60% SFT + 20% HQ CPT + 20% Omni Replay."""
    active_set = set(stages)
    max_global_tok = max(int(PHASE2B_STAGE_SPECS[s]["max_episode_tokens"]) for s in stages)
    filter_stats: Counter[str] = Counter()
    skipped = 0

    writers: dict[str, StreamingPackedDatasetWriter] = {}
    dry_counts: dict[str, dict[str, Any]] = {
        s: {
            "splits": Counter(),
            "tokens": Counter(),
            "sources": Counter(),
        }
        for s in stages
    }
    if not dry_run:
        for s in stages:
            writers[s] = StreamingPackedDatasetWriter(
                output_dir / f"phase-2b-{s}",
                phase=2,
                max_pack_tokens=int(PHASE2B_STAGE_SPECS[s]["pack_tokens"]),
            )

    def _iter_sft_all() -> Iterator[EncodedEpisode]:
        nonlocal skipped
        for src_id in PHASE2B_SFT_SOURCE_IDS:
            cap = PHASE2B_UNIFIED_SFT_CAPS.get(src_id)
            for ep in iter_phase_episodes(
                2,
                max_per_source=cap,
                sources=(src_id,),
                sources_dir=sources_dir,
                mixed_dir=mixed_dir,
                tokenizer=tokenizer,
            ):
                split = deterministic_split(ep.source_id, ep.item_id)
                try:
                    enc = encode_causal_episode(
                        tokenizer,
                        ep,
                        split=split,
                        max_tokens=max_global_tok,
                        forbid_explicit_cot=True,
                    )
                except ValueError:
                    skipped += 1
                    continue
                yield enc

        if (mixed_dir / "sft-families/locators.sqlite").is_file():
            sft_only_caps = dict(PHASE2B_UNIFIED_MIXED_CAPS)
            sft_only_caps["mixed-cpt"] = 0
            yield from iter_curated_mixed_language_encoded(
                tokenizer,
                mixed_dir=mixed_dir,
                min_tokens=8193,
                max_tokens=max_global_tok,
                domain_caps=sft_only_caps,
                clean_boilerplate=clean_boilerplate,
                forbid_explicit_cot=True,
                supervise_all_tool_turns=True,
                filter_stats=filter_stats,
            )

    def _iter_cpt_for_stage() -> Iterator[tuple[str, EncodedEpisode]]:
        total_ext_budget = sum(
            int(PHASE2B_STAGE_SPECS[s]["ext_cpt_train_tokens"]) for s in stages
        )
        stage_ext_tok: Counter[str] = Counter()
        rr_idx = 0
        stage_order = list(stages)

        def _pick_cpt_stage(ep_len: int, split: str) -> str | None:
            nonlocal rr_idx
            if ep_len > 65536:
                cand = "256k" if "256k" in active_set else None
                if cand and split == "train" and stage_ext_tok[cand] >= int(PHASE2B_STAGE_SPECS[cand]["ext_cpt_train_tokens"]):
                    return None
                return cand
            if ep_len > 32768:
                for cand in ("64k", "256k"):
                    if cand in active_set:
                        if split == "train" and stage_ext_tok[cand] >= int(PHASE2B_STAGE_SPECS[cand]["ext_cpt_train_tokens"]):
                            continue
                        return cand
                return None
            for _ in range(len(stage_order)):
                cand = stage_order[rr_idx % len(stage_order)]
                rr_idx += 1
                min_t = int(PHASE2B_STAGE_SPECS[cand]["cpt_min_tokens"])
                bud = int(PHASE2B_STAGE_SPECS[cand]["ext_cpt_train_tokens"])
                if ep_len >= min_t and (split != "train" or stage_ext_tok[cand] < bud):
                    return cand
            return None

        for enc in iter_high_quality_cpt_encoded(
            tokenizer,
            sources_dir=sources_dir,
            encoded_cls=EncodedEpisode,
            split_fn=deterministic_split,
            min_tokens=1024,
            max_tokens=max_global_tok,
            max_train_tokens=total_ext_budget,
        ):
            stg = _pick_cpt_stage(len(enc.input_ids), enc.split)
            if stg is None:
                continue
            if enc.split == "train":
                stage_ext_tok[stg] += len(enc.input_ids)
            yield (stg, enc)

        if (mixed_dir / "sft-families/locators.sqlite").is_file():
            cpt_only_caps = {k: 0 for k in DEFAULT_PHASE2_LANGUAGE_CAPS}
            cpt_only_caps["mixed-cpt"] = PHASE2B_UNIFIED_MIXED_CAPS["mixed-cpt"]
            mcpt_rr = 0
            for enc in iter_curated_mixed_language_encoded(
                tokenizer,
                mixed_dir=mixed_dir,
                min_tokens=1024,
                max_tokens=max_global_tok,
                cpt_min_tokens=1024,
                domain_caps=cpt_only_caps,
                clean_boilerplate=clean_boilerplate,
                forbid_explicit_cot=True,
                filter_stats=filter_stats,
            ):
                ep_len = len(enc.input_ids)
                if ep_len > 65536:
                    if "256k" in active_set:
                        yield ("256k", enc)
                elif ep_len > 32768:
                    for cand in ("64k", "256k"):
                        if cand in active_set:
                            yield (cand, enc)
                            break
                elif stage_order:
                    stg = stage_order[mcpt_rr % len(stage_order)]
                    mcpt_rr += 1
                    yield (stg, enc)

    def _iter_replay_for_stage() -> Iterator[tuple[str, EncodedEpisode]]:
        replay_dir = phase2a_dir if (phase2a_dir / "index.sqlite").is_file() else phase1_dir
        if not (replay_dir / "index.sqlite").is_file():
            return
        budgets = {s: int(PHASE2B_STAGE_SPECS[s]["omni_replay_train_tokens"]) for s in stages}
        emitted = Counter()
        stage_list = list(stages)
        con = sqlite3.connect(f"file:{replay_dir / 'index.sqlite'}?mode=ro&immutable=1", uri=True)
        try:
            shards = con.execute(
                "SELECT shard_id, split, filename FROM shards ORDER BY shard_id"
            ).fetchall()
            from safetensors.torch import load_file as _load_sf

            for shard_id, sh_split, filename in shards:
                sid_int = int(shard_id)
                if sh_split == "train":
                    if sid_int % 3 != 0:
                        continue
                    target_stg = stage_list[(sid_int // 3) % len(stage_list)]
                    if emitted[target_stg] >= budgets[target_stg]:
                        # Check if all stages have met their replay budget
                        if all(emitted[s] >= budgets[s] for s in stage_list):
                            break
                        continue
                    dest_stages = (target_stg,)
                elif sh_split in ("dev", "test"):
                    if sid_int % 4 != 0:
                        continue
                    dest_stages = tuple(stage_list)
                else:
                    continue

                shard_path = replay_dir / filename
                if not shard_path.is_file():
                    continue
                rows = con.execute(
                    "SELECT episode_id, source_id, item_id, split, modality, offset, length, "
                    "image_anchors, video_anchors, audio_anchors, media_refs_json "
                    "FROM episodes WHERE shard_id=? ORDER BY offset",
                    (sid_int,),
                ).fetchall()
                if not rows:
                    continue
                tensors = _load_sf(str(shard_path))
                for (
                    ep_id,
                    src_id,
                    item_id,
                    ep_split,
                    modality,
                    off,
                    ln,
                    img_anc,
                    vid_anc,
                    aud_anc,
                    refs_json,
                ) in rows:
                    ln_int = int(ln)
                    ids = tuple(tensors["input_ids"][int(off) : int(off) + ln_int].tolist())
                    if THINK_START_TOKEN_ID in ids or THINK_END_TOKEN_ID in ids:
                        continue
                    mask = tuple(
                        bool(x)
                        for x in tensors["target_mask"][int(off) : int(off) + ln_int].tolist()
                    )
                    enc = EncodedEpisode(
                        episode_id=f"replay2a:{ep_id}",
                        source_id=str(src_id),
                        item_id=str(item_id),
                        split=str(ep_split),
                        modality=str(modality),
                        input_ids=ids,
                        target_mask=mask,
                        supervised_ranges=(),
                        image_anchors=int(img_anc),
                        video_anchors=int(vid_anc),
                        audio_anchors=int(aud_anc),
                        media_refs=tuple(json.loads(refs_json)),
                    )
                    for stg in dest_stages:
                        if ln_int <= int(PHASE2B_STAGE_SPECS[stg]["max_episode_tokens"]):
                            if ep_split == "train":
                                emitted[stg] += ln_int
                            yield (stg, enc)
                del tensors
        finally:
            con.close()

    def _tagged_sft() -> Iterator[tuple[str, EncodedEpisode]]:
        for enc in _iter_sft_all():
            for stg in _route_episode_stages(enc):
                if stg in active_set:
                    yield (stg, enc)

    def _interleave_tagged(
        primary: Iterable[tuple[str, EncodedEpisode]],
        secondary: Iterable[tuple[str, EncodedEpisode]],
        *,
        tok_a_budget: int = 49152,
        tok_b_budget: int = 32768,
    ) -> Iterator[tuple[str, EncodedEpisode]]:
        it_a = iter(primary)
        it_b = iter(secondary)
        done_a = False
        done_b = False
        while not (done_a and done_b):
            if not done_a:
                acc = 0
                while acc < tok_a_budget:
                    try:
                        stg, ep = next(it_a)
                    except StopIteration:
                        done_a = True
                        break
                    yield (stg, ep)
                    acc += len(ep.input_ids)
            if not done_b:
                acc = 0
                while acc < tok_b_budget:
                    try:
                        stg, ep = next(it_b)
                    except StopIteration:
                        done_b = True
                        break
                    yield (stg, ep)
                    acc += len(ep.input_ids)

    try:
        aux_tagged = _interleave_tagged(
            _iter_cpt_for_stage(),
            _iter_replay_for_stage(),
            tok_a_budget=32768,
            tok_b_budget=32768,
        )
        full_stream = _interleave_tagged(
            _tagged_sft(),
            aux_tagged,
            tok_a_budget=49152,
            tok_b_budget=32768,
        )
        emitted_total = 0
        for stg, enc in full_stream:
            if dry_run:
                dry_counts[stg]["splits"][enc.split] += 1
                dry_counts[stg]["tokens"][enc.split] += len(enc.input_ids)
                dry_counts[stg]["sources"][enc.source_id] += 1
            else:
                writers[stg].add(enc)
            emitted_total += 1
            if max_episodes is not None and emitted_total >= max_episodes:
                break

        summaries: dict[str, Any] = {}
        for s in stages:
            pack_tok = int(PHASE2B_STAGE_SPECS[s]["pack_tokens"])
            if dry_run:
                summaries[s] = {
                    "dry_run": True,
                    "stage": s,
                    "max_pack_tokens": pack_tok,
                    "splits": dict(dry_counts[s]["splits"]),
                    "tokens": dict(dry_counts[s]["tokens"]),
                    "sources": dict(dry_counts[s]["sources"]),
                    "skipped_episodes": skipped,
                    "filter_stats": dict(filter_stats),
                }
            else:
                manifest = writers[s].finalize()
                summaries[s] = {
                    "output_dir": str(output_dir / f"phase-2b-{s}"),
                    "max_pack_tokens": pack_tok,
                    "splits": manifest["splits"],
                    "num_shards": len(manifest["shards"]),
                    "skipped_episodes": skipped,
                    "filter_stats": dict(filter_stats),
                }
        return summaries
    except Exception:
        for w in writers.values():
            w.abort()
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--output-dir", type=Path, default=OMNI_ROOT / "prepared")
    parser.add_argument("--sources", type=str, default=None, help="Comma-separated source IDs")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-per-source", type=int, default=None)
    parser.add_argument("--max-pack-tokens", type=int, default=DEFAULT_MAX_PACK_TOKENS)
    parser.add_argument("--max-episode-tokens", type=int, default=DEFAULT_MAX_EPISODE_TOKENS)
    parser.add_argument("--replay-ratio", type=float, default=DEFAULT_REPLAY_RATIO)
    parser.add_argument(
        "--language-scale",
        type=float,
        default=1.0,
        help="Multiplier on DEFAULT_PHASE2_LANGUAGE_CAPS for Phase 2 curated mixed-language pool.",
    )
    parser.add_argument(
        "--no-clean-boilerplate",
        action="store_true",
        help="Disable anti-boilerplate / synthetic-persona filtering.",
    )
    parser.add_argument(
        "--reuse-phase1-dir",
        type=Path,
        default=None,
        help="Optional Phase 1 packed dir to stream objective vision/video/ASR shards without re-tokenizing.",
    )
    parser.add_argument(
        "--phase-2b-stage",
        choices=("32k", "64k", "256k", "all"),
        default=None,
        help="Build Phase 2B frontier agentic + math/Lean + HQ CPT + Omni replay curriculum (`32k`, `64k`, `256k`, or `all`).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.phase_2b_stage is not None:
        if args.phase != 2:
            parser.error("--phase-2b-stage requires --phase 2")
        tokenizer = load_omni_tokenizer()
        clean_boilerplate = not args.no_clean_boilerplate
        stages = ("32k", "64k", "256k") if args.phase_2b_stage == "all" else (args.phase_2b_stage,)
        summaries = build_phase2b_curriculum(
            tokenizer,
            output_dir=args.output_dir,
            stages=stages,
            clean_boilerplate=clean_boilerplate,
            max_episodes=args.max_episodes,
            dry_run=args.dry_run,
        )
        print(json.dumps(summaries, indent=2, sort_keys=True))
        return 0

    selected_sources = (
        [s.strip() for s in args.sources.split(",") if s.strip()]
        if args.sources
        else None
    )
    tokenizer = load_omni_tokenizer()
    clean_boilerplate = not args.no_clean_boilerplate
    use_curated_phase2_language = (
        args.phase == 2
        and (selected_sources is None or "language-replay" in selected_sources)
        and (MIXED_SFT_DIR / "sft-families/locators.sqlite").is_file()
    )
    omni_selected_sources = (
        [s for s in (selected_sources or PHASE_SOURCES[args.phase]) if s != "language-replay"]
        if use_curated_phase2_language
        else selected_sources
    )

    stats = {
        "encoded": 0,
        "skipped": 0,
        "splits": Counter(),
        "sources": Counter(),
        "filter": Counter(),
    }

    def _stream_omni_encoded() -> Iterator[EncodedEpisode]:
        if omni_selected_sources is not None and len(omni_selected_sources) == 0:
            return
        reuse_dir = args.reuse_phase1_dir
        if (
            reuse_dir is not None
            and reuse_dir.is_dir()
            and args.max_per_source is None
            and args.max_episodes is None
        ):
            allowed_set = set(omni_selected_sources) if omni_selected_sources is not None else None
            # Reuse objective multimodal episodes; re-encode `voiceassistant-400k` fresh with boilerplate cleaning & new shards.
            yield from iter_reused_phase1_encoded(
                reuse_dir,
                exclude_sources={"voiceassistant-400k"},
                allowed_sources=allowed_set,
            )
            fresh_sources = (
                ["voiceassistant-400k"]
                if (allowed_set is None or "voiceassistant-400k" in allowed_set)
                else []
            )
            if not fresh_sources:
                return
            episodes = iter_phase_episodes(
                args.phase,
                sources=fresh_sources,
                replay_ratio=args.replay_ratio,
                tokenizer=tokenizer,
            )
        else:
            episodes = iter_phase_episodes(
                args.phase,
                max_episodes=args.max_episodes,
                max_per_source=args.max_per_source,
                sources=omni_selected_sources,
                replay_ratio=args.replay_ratio,
                tokenizer=tokenizer,
            )
        for ep in episodes:
            split = deterministic_split(ep.source_id, ep.item_id)
            try:
                enc = encode_causal_episode(
                    tokenizer,
                    ep,
                    split=split,
                    max_tokens=args.max_episode_tokens,
                )
            except ValueError:
                stats["skipped"] += 1
                continue
            yield enc

    def _stream_encoded() -> Iterator[EncodedEpisode]:
        if use_curated_phase2_language:
            scaled_caps = {
                k: (None if v is None else max(1, int(round(v * args.language_scale))))
                for k, v in DEFAULT_PHASE2_LANGUAGE_CAPS.items()
            }
            if args.max_per_source is not None:
                scaled_caps = {
                    k: args.max_per_source if v is None else min(v, args.max_per_source)
                    for k, v in scaled_caps.items()
                }
            lang_stream = iter_curated_mixed_language_encoded(
                tokenizer,
                max_tokens=max(args.max_episode_tokens, 8192),
                domain_caps=scaled_caps,
                clean_boilerplate=clean_boilerplate,
                filter_stats=stats["filter"],
            )
            combined: Iterable[EncodedEpisode] = interleave_encoded_streams(
                _stream_omni_encoded(),
                lang_stream,
                primary_block_tokens=8192,
                secondary_block_tokens=8192,
            )
        else:
            combined = _stream_omni_encoded()

        for enc in combined:
            stats["encoded"] += 1
            stats["splits"][enc.split] += 1
            stats["sources"][enc.source_id] += 1
            yield enc
            if args.max_episodes is not None and stats["encoded"] >= args.max_episodes:
                break

    if args.dry_run:
        for _ in _stream_encoded():
            pass
        summary = {
            "dry_run": True,
            "phase": args.phase,
            "encoded_episodes": stats["encoded"],
            "skipped_episodes": stats["skipped"],
            "filter_stats": dict(stats["filter"]),
            "splits": dict(stats["splits"]),
            "sources": dict(stats["sources"]),
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    phase_dir = args.output_dir / f"phase-{args.phase}"
    manifest = write_packed_dataset(
        phase_dir,
        _stream_encoded(),
        phase=args.phase,
        max_pack_tokens=args.max_pack_tokens,
    )
    print(
        json.dumps(
            {
                "phase": args.phase,
                "output_dir": str(phase_dir),
                "skipped_episodes": stats["skipped"],
                "filter_stats": dict(stats["filter"]),
                "splits": manifest["splits"],
                "shard_count": len(manifest["shards"]),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

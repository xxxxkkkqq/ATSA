# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Prepare Phase 3 SpeechTalker 24 kHz 8-codebook Mimi RVQ packed shards.

Sources:
  1. `libritts-r-clean-100` & `libritts-r-dev-clean`: studio 24 kHz spoken prose decoded via PyAV
     and encoded directly into 8-codebook Mimi RVQ (`12.5 Hz`, `1920` samples/frame).
  2. `voiceassistant-400k`: multi-domain spoken assistant QA (`question_audio` -> Whisper input
     anchor; `answer` cleaned of synthetic persona/AI boilerplate; `answer_snac` transcoded via
     frozen 24 kHz SNAC decoder -> 8-codebook Mimi RVQ).

Outputs a packed `OmniShardDataset`-compatible directory (`manifest.json`, `index.sqlite` with
`rvq_offset` / `rvq_frames`, and `*-shard-*.safetensors` containing `input_ids`, `target_mask`,
`cu_seqlens`, `target_codes` `[F_shard, 8]` int16, and `rvq_cu_seqlens`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import os
from typing import Any, Iterable, Iterator

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.torch import save_file
import torch
from transformers import MimiModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.omni_talker import MIMI_DIR, RVQ_BOOKS, RVQ_VOCAB  # noqa: E402
from src.snac_codec import DEFAULT_SNAC_DIR, SNAC24kDecoder, parse_voiceassistant_snac  # noqa: E402
from tools import resource_guard  # noqa: E402
from tools.prepare_omni_dataset import (  # noqa: E402
    AUDIO_ANCHORS,
    AUDIO_PAD_ID,
    IMAGE_PAD_ID,
    OMNI_SOURCES_DIR,
    SCHEMA_VERSION,
    TOKENIZER_DIR,
    VIDEO_ANCHORS,
    VIDEO_PAD_ID,
    VISION_ANCHORS,
    EncodedEpisode,
    OmniEpisode,
    deterministic_split,
    discover_omni_sources,
    encode_causal_episode,
    format_anchor_span,
    is_synthetic_persona_sample,
    load_omni_tokenizer,
    strip_ai_boilerplate,
)

DEFAULT_OUTPUT_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-3-rvq")
MIMI_SAMPLE_RATE = 24000
MIMI_HOP_SAMPLES = 1920  # 24000 Hz / 12.5 Hz = 1920 samples per RVQ frame
MAX_SPEECH_SECONDS = 24.0
MAX_SPEECH_SAMPLES = int(MIMI_SAMPLE_RATE * MAX_SPEECH_SECONDS)


def decode_audio_bytes_24khz(
    raw: bytes,
    *,
    max_samples: int = MAX_SPEECH_SAMPLES,
) -> np.ndarray:
    """Decode WAV/FLAC/MP3 bytes into 24 kHz mono float32 waveform in `[-1, 1]`."""
    chunks: list[np.ndarray] = []
    total = 0
    with av.open(io.BytesIO(raw)) as container:
        resampler = av.audio.resampler.AudioResampler(
            format="fltp", layout="mono", rate=MIMI_SAMPLE_RATE
        )
        for frame in container.decode(audio=0):
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray()[0]
                chunks.append(arr)
                total += int(arr.shape[0])
            if total >= max_samples:
                break
        if total < max_samples:
            for out_frame in resampler.resample(None):
                arr = out_frame.to_ndarray()[0]
                chunks.append(arr)
                total += int(arr.shape[0])
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    wav = np.concatenate(chunks).astype(np.float32, copy=False)
    if wav.shape[0] > max_samples:
        wav = wav[:max_samples]
    return np.clip(wav, -1.0, 1.0)


@torch.no_grad()
def encode_waveforms_to_mimi_rvq(
    mimi: MimiModel,
    waveforms: list[np.ndarray | torch.Tensor],
    device: torch.device,
) -> list[torch.Tensor]:
    """Batch-encode variable-length 24 kHz waveforms into `[F_i, 8]` int16 CPU tensors."""
    if not waveforms:
        return []
    lengths = [int(w.shape[-1]) for w in waveforms]
    if any(ln < MIMI_HOP_SAMPLES for ln in lengths):
        raise ValueError("waveform shorter than one 80 ms Mimi frame (1920 samples)")
    padded_lengths = [
        ((ln + MIMI_HOP_SAMPLES - 1) // MIMI_HOP_SAMPLES) * MIMI_HOP_SAMPLES
        for ln in lengths
    ]
    max_pad = max(padded_lengths)
    bsz = len(waveforms)
    batch_wav = torch.zeros((bsz, 1, max_pad), dtype=torch.float32, device=device)
    batch_mask = torch.zeros((bsz, 1, max_pad), dtype=torch.bool, device=device)
    for idx, w in enumerate(waveforms):
        w_t = torch.from_numpy(w) if isinstance(w, np.ndarray) else w
        ln = int(w_t.shape[-1])
        batch_wav[idx, 0, :ln] = w_t.to(device=device, dtype=torch.float32)
        batch_mask[idx, 0, : padded_lengths[idx]] = True
    encoded = mimi.encode(
        batch_wav, padding_mask=batch_mask, num_quantizers=RVQ_BOOKS
    ).audio_codes  # [B, 8, F_max]
    results: list[torch.Tensor] = []
    for idx, pad_ln in enumerate(padded_lengths):
        f_len = pad_ln // MIMI_HOP_SAMPLES
        codes_f8 = encoded[idx, :, :f_len].transpose(0, 1).contiguous().to(
            device="cpu", dtype=torch.int16
        )
        if bool(((codes_f8 < 0) | (codes_f8 >= RVQ_VOCAB)).any()):
            raise ValueError("Mimi encoder produced out-of-range RVQ code")
        results.append(codes_f8)
    return results


@torch.no_grad()
def transcode_snac_batch_to_mimi_rvq(
    snac: SNAC24kDecoder,
    mimi: MimiModel,
    snac_tuples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> list[torch.Tensor]:
    """Decode 24 kHz SNAC code tuples to waveform and re-quantize into 8-book Mimi RVQ."""
    if not snac_tuples:
        return []
    by_len: dict[int, list[int]] = {}
    for idx, (c0, _, _) in enumerate(snac_tuples):
        by_len.setdefault(int(c0.numel()), []).append(idx)

    waveforms: list[torch.Tensor | None] = [None] * len(snac_tuples)
    for indices in by_len.values():
        b_c0 = torch.stack([snac_tuples[i][0] for i in indices], dim=0).to(device=device)
        b_c1 = torch.stack([snac_tuples[i][1] for i in indices], dim=0).to(device=device)
        b_c2 = torch.stack([snac_tuples[i][2] for i in indices], dim=0).to(device=device)
        wav_batch = snac.decode([b_c0, b_c1, b_c2])[:, 0, :]
        if wav_batch.shape[-1] > MAX_SPEECH_SAMPLES:
            wav_batch = wav_batch[:, :MAX_SPEECH_SAMPLES]
        wav_batch = wav_batch.clamp(-1.0, 1.0)
        for local_i, orig_i in enumerate(indices):
            waveforms[orig_i] = wav_batch[local_i]

    return encode_waveforms_to_mimi_rvq(
        mimi,
        [w for w in waveforms if w is not None],
        device=device,
    )


class Phase3RVQDatasetWriter:
    """Packed shard writer storing both token sequences and 8-codebook Mimi RVQ frames."""

    def __init__(
        self,
        output_dir: Path,
        *,
        max_pack_tokens: int = 8192,
        max_pack_rvq_frames: int = 32768,
    ) -> None:
        if max_pack_tokens < 2 or max_pack_rvq_frames < 1:
            raise ValueError("invalid Phase 3 shard packing bounds")
        self.output_dir = Path(output_dir)
        self.max_pack_tokens = int(max_pack_tokens)
        self.max_pack_rvq_frames = int(max_pack_rvq_frames)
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
                num_targets INTEGER NOT NULL,
                num_rvq_frames INTEGER NOT NULL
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
                media_refs_json TEXT NOT NULL,
                rvq_offset INTEGER NOT NULL,
                rvq_frames INTEGER NOT NULL
            );
            """
        )
        self.seen_items: dict[tuple[str, str], str] = {}
        self.seen_episode_ids: set[str] = set()
        self.shard_records: list[dict[str, Any]] = []
        self.split_episodes: dict[str, int] = {"train": 0, "dev": 0, "test": 0}
        self.split_tokens: dict[str, int] = {"train": 0, "dev": 0, "test": 0}
        self.split_targets: dict[str, int] = {"train": 0, "dev": 0, "test": 0}
        self.split_frames: dict[str, int] = {"train": 0, "dev": 0, "test": 0}
        self.source_counts: dict[str, Counter[str]] = {
            s: Counter() for s in ("train", "dev", "test")
        }
        self._buffers: dict[str, list[tuple[EncodedEpisode, torch.Tensor]]] = {
            "train": [],
            "dev": [],
            "test": [],
        }
        self._buf_tokens: dict[str, int] = {"train": 0, "dev": 0, "test": 0}
        self._buf_frames: dict[str, int] = {"train": 0, "dev": 0, "test": 0}
        self._shard_id = 0
        self._closed = False

    def _flush_pack(
        self, split: str, pack: list[tuple[EncodedEpisode, torch.Tensor]]
    ) -> None:
        if not pack:
            return
        self._shard_id += 1
        filename = f"{split}-shard-{self._shard_id:05d}.safetensors"
        shard_path = self._tmp_dir / filename

        flat_ids: list[int] = []
        flat_mask: list[bool] = []
        cu_seqlens = [0]
        rvq_cu = [0]
        rvq_tensors: list[torch.Tensor] = []

        for ep, codes in pack:
            flat_ids.extend(ep.input_ids)
            flat_mask.extend(ep.target_mask)
            cu_seqlens.append(cu_seqlens[-1] + len(ep.input_ids))
            rvq_tensors.append(codes.to(dtype=torch.int16))
            rvq_cu.append(rvq_cu[-1] + int(codes.shape[0]))

        target_codes = torch.cat(rvq_tensors, dim=0)
        tensors = {
            "input_ids": torch.tensor(flat_ids, dtype=torch.int64),
            "target_mask": torch.tensor(flat_mask, dtype=torch.bool),
            "cu_seqlens": torch.tensor(cu_seqlens, dtype=torch.int32),
            "target_codes": target_codes,
            "rvq_cu_seqlens": torch.tensor(rvq_cu, dtype=torch.int32),
        }
        save_file(tensors, str(shard_path))

        num_tokens = len(flat_ids)
        num_targets = sum(1 for m in flat_mask if m)
        num_frames = int(target_codes.shape[0])
        self.split_episodes[split] += len(pack)
        self.split_tokens[split] += num_tokens
        self.split_targets[split] += num_targets
        self.split_frames[split] += num_frames

        self._con.execute(
            "INSERT INTO shards VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                self._shard_id,
                split,
                filename,
                len(pack),
                num_tokens,
                num_targets,
                num_frames,
            ),
        )
        tok_off = 0
        rvq_off = 0
        for ep, codes in pack:
            ep_len = len(ep.input_ids)
            ep_targets = sum(1 for m in ep.target_mask if m)
            f_len = int(codes.shape[0])
            self._con.execute(
                "INSERT INTO episodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ep.episode_id,
                    ep.source_id,
                    ep.item_id,
                    split,
                    ep.modality,
                    self._shard_id,
                    tok_off,
                    ep_len,
                    ep_targets,
                    ep.image_anchors,
                    ep.video_anchors,
                    ep.audio_anchors,
                    json.dumps(ep.media_refs, separators=(",", ":")),
                    rvq_off,
                    f_len,
                ),
            )
            tok_off += ep_len
            rvq_off += f_len
            self.source_counts[split][ep.source_id] += 1

        self.shard_records.append(
            {
                "shard_id": self._shard_id,
                "split": split,
                "filename": filename,
                "num_episodes": len(pack),
                "num_tokens": num_tokens,
                "num_targets": num_targets,
                "num_rvq_frames": num_frames,
            }
        )
        os.replace(shard_path, self.output_dir / filename)

    def add(self, ep: EncodedEpisode, codes_f8: torch.Tensor) -> None:
        if ep.episode_id in self.seen_episode_ids:
            return
        if codes_f8.ndim != 2 or codes_f8.shape[1] != RVQ_BOOKS or codes_f8.shape[0] < 1:
            raise ValueError(f"invalid RVQ code shape {tuple(codes_f8.shape)} for {ep.episode_id}")
        key = (ep.source_id, ep.item_id)
        prev_split = self.seen_items.get(key)
        if prev_split is not None and prev_split != ep.split:
            raise ValueError(f"split leakage detected for {key}: {prev_split} vs {ep.split}")
        ep_len = len(ep.input_ids)
        f_len = int(codes_f8.shape[0])
        if ep_len > self.max_pack_tokens:
            return
        self.seen_items[key] = ep.split
        self.seen_episode_ids.add(ep.episode_id)
        buf = self._buffers[ep.split]
        if buf and (
            self._buf_tokens[ep.split] + ep_len > self.max_pack_tokens
            or self._buf_frames[ep.split] + f_len > self.max_pack_rvq_frames
        ):
            self._flush_pack(ep.split, buf)
            self._buffers[ep.split] = []
            self._buf_tokens[ep.split] = 0
            self._buf_frames[ep.split] = 0
        self._buffers[ep.split].append((ep, codes_f8.to(dtype=torch.int16)))
        self._buf_tokens[ep.split] += ep_len
        self._buf_frames[ep.split] += f_len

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
                "rvq_frames": self.split_frames[split],
                "rvq_tokens": self.split_frames[split] * RVQ_BOOKS,
                "sources": dict(sorted(self.source_counts[split].items())),
            }
            for split in ("train", "dev", "test")
        }
        manifest = {
            "schema": SCHEMA_VERSION,
            "phase": 3,
            "rvq_books": RVQ_BOOKS,
            "rvq_vocab": RVQ_VOCAB,
            "rvq_frame_rate_hz": 12.5,
            "max_pack_tokens": self.max_pack_tokens,
            "max_pack_rvq_frames": self.max_pack_rvq_frames,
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
        (self.output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return manifest

    def abort(self) -> None:
        if not self._closed:
            self._closed = True
            self._con.close()
            self._tmp.cleanup()


def iter_libritts_rvq_episodes(
    tokenizer: Any,
    mimi: MimiModel,
    paths: Iterable[Path],
    *,
    source_id: str,
    device: torch.device,
    encode_batch_size: int = 16,
    max_tokens: int = 4096,
    limit: int | None = None,
) -> Iterator[tuple[EncodedEpisode, torch.Tensor]]:
    """Yield `(EncodedEpisode, codes_f8)` from LibriTTS-R 24 kHz parquet shards."""
    emitted = 0
    staged_eps: list[EncodedEpisode] = []
    staged_wavs: list[np.ndarray] = []

    def _flush() -> Iterator[tuple[EncodedEpisode, torch.Tensor]]:
        if not staged_eps:
            return
        codes_list = encode_waveforms_to_mimi_rvq(mimi, staged_wavs, device=device)
        for ep, codes in zip(staged_eps, codes_list, strict=True):
            yield ep, codes
        staged_eps.clear()
        staged_wavs.clear()

    for path in paths:
        with pq.ParquetFile(path, pre_buffer=False) as pf:
            cols = [
                c
                for c in ("audio", "text_normalized", "text_original", "id")
                if c in pf.schema_arrow.names
            ]
            for batch in pf.iter_batches(batch_size=32, columns=cols, use_threads=False):
                for row_idx, row in enumerate(batch.to_pylist()):
                    text = str(
                        row.get("text_normalized") or row.get("text_original") or ""
                    ).strip()
                    if len(text) < 2:
                        continue
                    aud = row.get("audio")
                    raw_bytes = aud.get("bytes") if isinstance(aud, dict) else None
                    if not raw_bytes:
                        continue
                    wav = decode_audio_bytes_24khz(bytes(raw_bytes))
                    if wav.shape[0] < MIMI_HOP_SAMPLES:
                        continue
                    item_id = str(row.get("id") or f"{path.stem}:{row_idx}")
                    split = (
                        "dev"
                        if source_id == "libritts-r-dev-clean"
                        else deterministic_split(source_id, item_id)
                    )
                    ep_obj = OmniEpisode(
                        episode_id=f"{source_id}/{item_id}",
                        source_id=source_id,
                        item_id=item_id,
                        modality="talker",
                        messages=(
                            ("user", f"Read the following text aloud naturally:\n{text}"),
                            ("assistant", text),
                        ),
                    )
                    try:
                        enc = encode_causal_episode(
                            tokenizer, ep_obj, split=split, max_tokens=max_tokens
                        )
                    except ValueError:
                        continue
                    staged_eps.append(enc)
                    staged_wavs.append(wav)
                    if len(staged_eps) >= encode_batch_size:
                        for pair in _flush():
                            yield pair
                            emitted += 1
                            if limit is not None and emitted >= limit:
                                return
                pa.default_memory_pool().release_unused()
    for pair in _flush():
        yield pair
        emitted += 1
        if limit is not None and emitted >= limit:
            return


def iter_voiceassistant_rvq_episodes(
    tokenizer: Any,
    snac: SNAC24kDecoder,
    mimi: MimiModel,
    paths: Iterable[Path],
    *,
    device: torch.device,
    encode_batch_size: int = 8,
    max_tokens: int = 4096,
    max_snac_groups: int = 280,
    limit: int | None = None,
) -> Iterator[tuple[EncodedEpisode, torch.Tensor]]:
    """Yield `(EncodedEpisode, codes_f8)` from VoiceAssistant-400K (`question_audio` + `answer_snac`)."""
    source_id = "voiceassistant-400k"
    emitted = 0
    staged_eps: list[EncodedEpisode] = []
    staged_snac: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def _flush() -> Iterator[tuple[EncodedEpisode, torch.Tensor]]:
        if not staged_eps:
            return
        codes_list = transcode_snac_batch_to_mimi_rvq(snac, mimi, staged_snac, device=device)
        for ep, codes in zip(staged_eps, codes_list, strict=True):
            yield ep, codes
        staged_eps.clear()
        staged_snac.clear()

    for path in paths:
        parquet_row = 0
        source_path = str(path)
        with pq.ParquetFile(path, pre_buffer=False) as pf:
            cols = [
                c
                for c in ("split_name", "index", "answer", "answer_snac")
                if c in pf.schema_arrow.names
            ]
            for batch in pf.iter_batches(batch_size=32, columns=cols, use_threads=False):
                for row in batch.to_pylist():
                    row_idx = parquet_row
                    parquet_row += 1
                    asst_raw = str(row.get("answer") or "").strip()
                    split_tag = str(row.get("split_name") or "")
                    if not asst_raw or is_synthetic_persona_sample(
                        asst_raw, split_name=split_tag
                    ):
                        continue
                    asst_txt = strip_ai_boilerplate(asst_raw)
                    if len(asst_txt) < 2:
                        continue
                    parsed_snac = parse_voiceassistant_snac(
                        str(row.get("answer_snac") or ""),
                        max_groups=max_snac_groups,
                    )
                    if parsed_snac is None:
                        continue
                    item_id = f"{path.stem}:{split_tag}:{row.get('index', row_idx)}:{row_idx}"
                    split = deterministic_split(source_id, item_id)
                    user_txt = (
                        f"{format_anchor_span('audio', 1)}\n"
                        "Respond helpfully to the user's spoken request."
                    )
                    ep_obj = OmniEpisode(
                        episode_id=f"{source_id}/{item_id}",
                        source_id=source_id,
                        item_id=item_id,
                        modality="talker",
                        messages=(("user", user_txt), ("assistant", asst_txt)),
                        media_refs=(
                            {
                                "type": "audio",
                                "kind": "audio-parquet",
                                "source_id": source_id,
                                "source_file": path.name,
                                "source_path": source_path,
                                "row": row_idx,
                                "column": "question_audio",
                            },
                        ),
                    )
                    try:
                        enc = encode_causal_episode(
                            tokenizer, ep_obj, split=split, max_tokens=max_tokens
                        )
                    except ValueError:
                        continue
                    staged_eps.append(enc)
                    staged_snac.append(parsed_snac)
                    if len(staged_eps) >= encode_batch_size:
                        for pair in _flush():
                            yield pair
                            emitted += 1
                            if limit is not None and emitted >= limit:
                                return
                pa.default_memory_pool().release_unused()
    for pair in _flush():
        yield pair
        emitted += 1
        if limit is not None and emitted >= limit:
            return


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sources-dir", type=Path, default=OMNI_SOURCES_DIR)
    parser.add_argument("--tokenizer-dir", type=Path, default=TOKENIZER_DIR)
    parser.add_argument("--mimi-dir", type=Path, default=MIMI_DIR)
    parser.add_argument("--snac-dir", type=Path, default=DEFAULT_SNAC_DIR)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--max-pack-tokens", type=int, default=8192)
    parser.add_argument("--max-pack-rvq-frames", type=int, default=32768)
    parser.add_argument("--max-episode-tokens", type=int, default=4096)
    parser.add_argument("--max-voiceassistant-episodes", type=int, default=180000)
    parser.add_argument("--max-libritts-episodes", type=int, default=None)
    parser.add_argument("--encode-batch-size", type=int, default=16)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--unit", type=str, default=None)
    parser.add_argument("--maximum", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def prepare_phase3_dataset(args: argparse.Namespace) -> dict[str, Any]:
    if (args.unit is None) != (args.maximum is None):
        raise ValueError("--unit and --maximum must be provided together")
    if args.unit is not None:
        resource_guard.verify_membership(args.unit, args.maximum)

    ready_sources = discover_omni_sources(args.sources_dir)
    required = ("libritts-r-clean-100", "libritts-r-dev-clean", "voiceassistant-400k")
    missing = [s for s in required if s not in ready_sources]
    if missing:
        raise FileNotFoundError(f"missing Phase 3 audio sources: {missing}")

    if args.dry_run:
        summary = {
            "dry_run": True,
            "output_dir": str(args.output_dir),
            "device": args.device,
            "source_shards": {s: len(ready_sources[s]) for s in required},
            "max_voiceassistant_episodes": args.max_voiceassistant_episodes,
            "max_libritts_episodes": args.max_libritts_episodes,
        }
        print(json.dumps(summary, sort_keys=True))
        return summary

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for Phase 3 RVQ preparation, but CUDA is unavailable")
    torch.set_num_threads(max(1, int(args.num_threads)))

    tokenizer = load_omni_tokenizer(args.tokenizer_dir)
    mimi = MimiModel.from_pretrained(
        str(args.mimi_dir), local_files_only=True, torch_dtype=torch.float32
    ).to(device=device)
    mimi.eval()
    mimi.requires_grad_(False)
    snac = SNAC24kDecoder.from_pretrained_dir(args.snac_dir, device=device)

    writer = Phase3RVQDatasetWriter(
        args.output_dir,
        max_pack_tokens=args.max_pack_tokens,
        max_pack_rvq_frames=args.max_pack_rvq_frames,
    )
    try:
        it_tts_train = iter_libritts_rvq_episodes(
            tokenizer,
            mimi,
            ready_sources["libritts-r-clean-100"],
            source_id="libritts-r-clean-100",
            device=device,
            encode_batch_size=args.encode_batch_size,
            max_tokens=args.max_episode_tokens,
            limit=args.max_libritts_episodes,
        )
        it_tts_dev = iter_libritts_rvq_episodes(
            tokenizer,
            mimi,
            ready_sources["libritts-r-dev-clean"],
            source_id="libritts-r-dev-clean",
            device=device,
            encode_batch_size=args.encode_batch_size,
            max_tokens=args.max_episode_tokens,
            limit=args.max_libritts_episodes,
        )
        it_va = iter_voiceassistant_rvq_episodes(
            tokenizer,
            snac,
            mimi,
            ready_sources["voiceassistant-400k"],
            device=device,
            encode_batch_size=max(1, args.encode_batch_size // 2),
            max_tokens=args.max_episode_tokens,
            limit=args.max_voiceassistant_episodes,
        )

        for ep, codes in it_tts_dev:
            writer.add(ep, codes)

        # Interleave studio LibriTTS-R and conversational VoiceAssistant-400K in blocks of 64 episodes.
        done_tts = False
        done_va = False
        while not (done_tts and done_va):
            if not done_tts:
                for _ in range(64):
                    try:
                        ep, codes = next(it_tts_train)
                    except StopIteration:
                        done_tts = True
                        break
                    writer.add(ep, codes)
            if not done_va:
                for _ in range(64):
                    try:
                        ep, codes = next(it_va)
                    except StopIteration:
                        done_va = True
                        break
                    writer.add(ep, codes)

        manifest = writer.finalize()
    except Exception:
        writer.abort()
        raise

    print(json.dumps({"status": "completed", "splits": manifest["splits"]}, sort_keys=True))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    prepare_phase3_dataset(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stage-2 Pure Late-2026 GPT/Claude SFT v3 with Loop-Specialized Variable-K / Adaptive-K Pass-2."""

from __future__ import annotations

import argparse
import gc
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torchao.optim import AdamW8bit

from src import runtime_config as runtime
from src.core.blocks import build_packed_metadata
from src.core.ce_loss import build_sweep2_schedule, sharded_tied_ce_loss
from src.cpt_streams import (
    AnchorPaperStream,
    BucketedDocumentStream,
    DEFAULT_EOS_ID,
)
from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS, OmniLanguageEngine
from src.omni_data import _extract_episode_targets
from src.omni_optimizer import bind_adamw8bit, resume_config_with_rounding
from src.omni_triton_kernels import triton_ce_logprobs
from src.sft_curriculum import (
    SFT_STAGE_DIFFICULTY_TIERS,
    SFT_STAGE_LENGTHS,
    SFT_STAGE_MIN_CONTEXT,
    sft_stage_cohort_mask,
)

DEFAULT_INIT_CKPT = runtime.PARENTS_ROOT / "frontier-cpt-vark-10800"
DEFAULT_SFT_DIR = runtime.SFT_V3_DIR
DEFAULT_SFT_BIN_DIR = runtime.SFT_V3_BIN_DIR
DEFAULT_CPT_REPLAY_DIR = runtime.CPT_DIR
DEFAULT_ANCHOR_BIN = runtime.ANCHOR_BIN
DEFAULT_OUT_DIR = runtime.DATA_ROOT / "sft-v3-joint-curriculum"
DEFAULT_SEQ_SCHEDULE = "8192,16384,32768,65536,131072,262144"


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, str(tmp))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_safetensors_save(tensors: dict[str, torch.Tensor], path: Path) -> None:
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        save_file(tensors, str(tmp))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


LENGTH_STAGES = SFT_STAGE_LENGTHS
SFT_CURRICULUM_VERSION = 3
DIFFICULTY_TIER_STAGES = SFT_STAGE_DIFFICULTY_TIERS
VALIDATION_BATCHES_PER_EVAL = 8
MAX_VALIDATION_SEQ_LEN = 262144


def validation_chunk_group(seq_len: int) -> int:
    """Match validation's source checkpoint granularity to the training stage."""
    return 9 if int(seq_len) >= 65536 else 6


def token_weighted_micro_scales(target_counts: Sequence[int]) -> list[float]:
    total = sum(max(0, int(n)) for n in target_counts)
    return [max(0, int(n)) / total if total else 0.0 for n in target_counts]


def schedule_microbatch_loops(
    k_cycle: Sequence[int], cursor: int, count: int
) -> tuple[tuple[int, ...], int]:
    """Assign a Pass-2 loop count to each microbatch and return the next cycle cursor."""
    cycle = tuple(int(k) for k in k_cycle)
    if not cycle or any(k < 1 for k in cycle):
        raise ValueError("k_cycle must contain positive loop counts")
    if cursor < 0 or count < 0:
        raise ValueError("k-cycle cursor and microbatch count must be non-negative")
    assigned = tuple(cycle[(cursor + i) % len(cycle)] for i in range(count))
    return assigned, cursor + count


def _record_checkpoint_validation(checkpoint: Path, metrics: dict[str, Any]) -> None:
    manifest = checkpoint / "manifest.json"
    if not manifest.is_file() or manifest.resolve().is_relative_to(runtime.PARENTS_ROOT.resolve()):
        return
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    metadata["validation_pending_step"] = 0
    metadata["validation_metrics"] = metrics
    _atomic_write_json(metadata, manifest)


def resolve_training_loop_schedule(
    *,
    adaptive_k: bool,
    bptt_loops: int,
    max_loops: int,
    early_stop_eps: float | None,
) -> tuple[tuple[int, ...], float]:
    """Resolve microbatch K-cycle and per-token convergence threshold.

    In Adaptive-K mode, recurrence is capped at `min(4, bptt_loops, max_loops)` so
    active loops never exceed BPTT depth or touch untrained `loop >= 4` slots, while
    retaining 25% `K=1` microbatches to keep single-pass representations anchored.
    """
    eps = (
        (DEFAULT_ADAPTIVE_STOP_EPS if adaptive_k else 0.0)
        if early_stop_eps is None
        else float(early_stop_eps)
    )
    if adaptive_k:
        cap = max(1, min(4, int(bptt_loops), int(max_loops)))
        return (1, cap, cap, cap), eps
    return (1, 2, 4, 2), eps


def resolve_training_loop_schedules(
    args: argparse.Namespace,
) -> tuple[tuple[int, ...], tuple[int, ...], float]:
    """Use the BPTT depth of each context bucket to cap its adaptive cycle."""
    short_cycle, eps = resolve_training_loop_schedule(
        adaptive_k=args.adaptive_k,
        bptt_loops=args.bptt_loops,
        max_loops=args.max_loops,
        early_stop_eps=args.early_stop_eps,
    )
    long_cycle, _ = resolve_training_loop_schedule(
        adaptive_k=args.adaptive_k,
        bptt_loops=args.bptt_loops_64k,
        max_loops=args.max_loops,
        early_stop_eps=eps,
    )
    return short_cycle, long_cycle, eps


def validation_batch_window(
    batches: Sequence[Any],
    round_index: int,
    window_size: int = VALIDATION_BATCHES_PER_EVAL,
    max_seq_len: int | None = None,
) -> list[Any]:
    if not batches:
        return []
    if round_index < 0 or window_size < 1:
        raise ValueError("validation round and window size must be valid")
    candidates = [
        batch for batch in batches
        if max_seq_len is None or int(batch[0].numel()) <= int(max_seq_len)
    ]
    if not candidates:
        raise ValueError(f"no validation batches fit max_seq_len={max_seq_len}")
    if len(candidates) <= window_size:
        return candidates
    start = (round_index * window_size) % len(candidates)
    end = start + window_size
    if end <= len(candidates):
        return candidates[start:end]
    return candidates[start:] + candidates[: end - len(candidates)]


def curriculum_stage(step: int, stage_steps: int, stages: Sequence[int] = LENGTH_STAGES) -> int:
    if not stages or stage_steps < 1:
        raise ValueError("curriculum requires non-empty stages and positive stage_steps")
    return min(len(stages) - 1, max(0, int(step) - 1) // int(stage_steps))


def select_scheduled_targets(
    targets: torch.Tensor, active_indices: torch.Tensor, loss_subindices: torch.Tensor
) -> torch.Tensor:
    """Select target IDs at the active hidden rows retained by Sweep2Schedule."""
    if active_indices.ndim != 1 or loss_subindices.ndim != 1:
        raise ValueError("schedule indices must be one-dimensional")
    if targets.ndim != 1:
        raise ValueError("targets must be one-dimensional")
    if loss_subindices.numel() and (
        int(loss_subindices.min()) < 0 or int(loss_subindices.max()) >= active_indices.numel()
    ):
        raise ValueError("loss_subindices outside active_indices")
    target_positions = active_indices.index_select(0, loss_subindices.to(active_indices.device))
    if target_positions.numel() and int(target_positions.max()) >= targets.numel():
        raise ValueError("active target index outside targets")
    return targets.index_select(0, target_positions.to(targets.device))


def prepare_shifted_sft_tensors(lengths, ids_np, mask_np, device):
    """Flatten episodes, shifting logits inputs and assistant-only next-token targets causally."""
    ids = torch.as_tensor(np.asarray(ids_np, dtype=np.int64), dtype=torch.long, device=device)
    mask = torch.as_tensor(np.asarray(mask_np, dtype=np.bool_), dtype=torch.bool, device=device)
    if ids.numel() != mask.numel() or sum(lengths) != ids.numel():
        raise ValueError("packed ids/mask/episode lengths disagree")
    inp, targets, pred_mask, out_lengths = [], [], [], []
    start = 0
    for length in lengths:
        if length < 2:
            raise ValueError("episodes must contain at least two tokens")
        end = start + length
        inp.append(ids[start : end - 1])
        targets.append(ids[start + 1 : end])
        pred_mask.append(mask[start + 1 : end])
        out_lengths.append(length - 1)
        start = end
    return torch.cat(inp), torch.cat(targets), torch.cat(pred_mask), out_lengths


class BinarySFTBucketReader:
    """Merge length buckets in monotonic difficulty order without shuffling episodes."""

    def __init__(
        self,
        root: Path,
        buckets=None,
        max_pack_tokens: int = 8192,
        seed: int = 0,
    ):
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        manifest_bytes = manifest_path.read_bytes()
        self.manifest = json.loads(manifest_bytes)
        self._source_manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
        self._legacy_v3_pack = self.manifest.get("schema") == "atsa-sft-v3-bin-v3"
        self._legacy_v2_stream = False
        source_files = {manifest_path}
        fingerprint_bucket_map = (
            self.manifest.get("buckets", {})
            if not self._legacy_v3_pack
            else {
                name: self.manifest["buckets"][name]
                for name in (buckets or [f"b_{n}k" for n in (2, 8, 16, 32, 64, 128, 256)])
                if name in self.manifest.get("buckets", {})
            }
        )
        for info in fingerprint_bucket_map.values():
            for key in (
                "ids_file",
                "mask_file",
                "offsets_file",
                "domains_file",
                "difficulty_file",
                "source_rows_file",
                "window_indices_file",
                "window_counts_file",
            ):
                if info.get(key):
                    source_files.add(self.root / info[key])
        self._source_file_fingerprints = {}
        for path in sorted(source_files):
            stat = path.stat()
            self._source_file_fingerprints[path.name] = (
                str(path.resolve()),
                int(stat.st_size),
                int(stat.st_mtime_ns),
                int(stat.st_ino),
            )
        requested = tuple(buckets or [f"b_{n}k" for n in (2, 8, 16, 32, 64, 128, 256)])
        self.buckets = tuple(name for name in requested if name in self.manifest["buckets"])
        self.available_buckets = self.buckets
        if not self.buckets:
            raise ValueError("binary SFT manifest contains none of the supported train buckets")
        if self.manifest.get("difficulty_curriculum_version") != SFT_CURRICULUM_VERSION and not (
            self._legacy_v3_pack and int(self.manifest.get("difficulty_curriculum_version", -1)) == 2
        ):
            raise ValueError("unsupported SFT binary curriculum version")
        self.max_pack_tokens = int(max_pack_tokens)
        if self.max_pack_tokens <= 0:
            raise ValueError("max_pack_tokens must be positive")
        self.seed = int(seed)
        self.max_difficulty_tier = 0
        self._legacy_v2_stream = False
        self.bucket_cursors: dict[str, int] = {}
        self.bucket_epochs: dict[str, int] = {}
        self.active_buckets: set[str] = set()
        self.repeat_difficulty_tier = 0
        self.deferred_oversize_skips = 0
        self.maps: dict[str, tuple[Any, Any, Any, Any]] = {}
        self.difficulty_scores: dict[str, Any] = {}
        self.window_lengths: dict[str, Any] = {}
        self.eligible_indices: dict[str, np.ndarray] = {}
        self.source_rows: dict[str, Any] = {}
        self.window_indices: dict[str, Any] = {}
        for name in self.buckets:
            info = self.manifest["buckets"][name]
            if not info.get("difficulty_file"):
                raise ValueError(f"SFT difficulty ordering is missing for bucket {name}")
            offsets = np.load(self.root / info["offsets_file"], mmap_mode="r")
            ids = np.memmap(self.root / info["ids_file"], dtype=np.uint32, mode="r")
            mask = np.memmap(self.root / info["mask_file"], dtype=np.uint8, mode="r")
            difficulties = np.load(self.root / info["difficulty_file"], mmap_mode="r")
            domains = (
                np.load(self.root / info["domains_file"], mmap_mode="r")
                if info.get("domains_file")
                else np.zeros(len(offsets) - 1, dtype=np.uint16)
            )
            if len(domains) != len(offsets) - 1:
                raise ValueError(f"domain index length differs from episode offsets for {name}")
            if len(difficulties) != len(offsets) - 1:
                raise ValueError(f"difficulty index length differs from episode offsets for {name}")
            if np.any(difficulties[1:] < difficulties[:-1]):
                raise ValueError(f"SFT episodes are not sorted easy-to-hard in bucket {name}")
            self.maps[name] = (ids, mask, offsets, domains)
            self.difficulty_scores[name] = difficulties
            self.window_lengths[name] = np.diff(offsets)
            source_rows_file = info.get("source_rows_file")
            window_indices_file = info.get("window_indices_file")
            if self._legacy_v3_pack:
                self.source_rows[name] = None
                self.window_indices[name] = None
            else:
                if not source_rows_file or not window_indices_file:
                    raise ValueError(f"SFT source/window identity metadata is missing for {name}")
                self.source_rows[name] = np.load(self.root / source_rows_file, mmap_mode="r")
                self.window_indices[name] = np.load(self.root / window_indices_file, mmap_mode="r")
                if len(self.source_rows[name]) != len(offsets) - 1 or len(self.window_indices[name]) != len(offsets) - 1:
                    raise ValueError(f"SFT source/window metadata differs from episode offsets in {name}")
            if int(offsets[0]) != 0 or int(offsets[-1]) != len(ids) or len(mask) != len(ids):
                raise ValueError(f"invalid episode offsets or token masks in SFT bucket {name}")
            if np.any(offsets[1:] <= offsets[:-1]):
                raise ValueError(f"non-increasing episode offsets in SFT bucket {name}")
            self.bucket_cursors[name] = 0
            self.bucket_epochs[name] = 0
        self.eligible_indices = {
            name: np.arange(len(self.window_lengths[name]), dtype=np.int64)
            for name in self.buckets
        }
        self.active_buckets = set(self.buckets)

    def _eligible_bucket_names_for(self, max_pack_tokens: int) -> tuple[str, ...]:
        return tuple(
            name for name in self.available_buckets
            if any(self.window_lengths[name] <= int(max_pack_tokens))
        )

    def _eligible_bucket_names(self) -> tuple[str, ...]:
        return self._eligible_bucket_names_for(self.max_pack_tokens)

    def _eligible_buckets(self) -> tuple[str, ...]:
        return self._eligible_bucket_names()

    def set_curriculum(self, max_pack_tokens: int, max_difficulty_tier: int) -> None:
        if int(max_pack_tokens) <= 0:
            raise ValueError("max_pack_tokens must be positive")
        if not 0 <= int(max_difficulty_tier) <= 3:
            raise ValueError("max_difficulty_tier must be between 0 and 3")
        try:
            stage_idx = LENGTH_STAGES.index(int(max_pack_tokens))
        except ValueError as exc:
            raise ValueError(f"SFT length {max_pack_tokens} is not a configured curriculum stage") from exc
        stage_changed = (
            self.max_pack_tokens != int(max_pack_tokens)
            or self.max_difficulty_tier != int(max_difficulty_tier)
        )
        if self._legacy_v2_stream:
            eligible_buckets = set(self._eligible_bucket_names_for(int(max_pack_tokens)))
            self.eligible_indices = {
                name: np.arange(len(self.window_lengths[name]), dtype=np.int64)
                for name in self.buckets
            }
            difficulty_increased = int(max_difficulty_tier) > self.max_difficulty_tier
            for name in eligible_buckets - self.active_buckets:
                self.bucket_cursors[name] = int(np.searchsorted(
                    self.difficulty_scores[name], int(max_difficulty_tier) << 42, side="left"
                ))
            if difficulty_increased:
                for name in eligible_buckets & self.active_buckets:
                    self.bucket_cursors[name] = int(np.searchsorted(
                        self.difficulty_scores[name], int(max_difficulty_tier) << 42, side="left"
                    ))
            self.active_buckets.update(eligible_buckets)
            self.max_pack_tokens = int(max_pack_tokens)
            self.max_difficulty_tier = int(max_difficulty_tier)
            if stage_changed:
                self.repeat_difficulty_tier = self.max_difficulty_tier
            return
        self.eligible_indices = {}
        for name in self.buckets:
            lengths = self.window_lengths[name]
            tiers = self.difficulty_scores[name] >> 42
            eligible_mask = sft_stage_cohort_mask(stage_idx, lengths, tiers)
            eligible_mask &= tiers <= int(max_difficulty_tier)
            self.eligible_indices[name] = np.flatnonzero(eligible_mask)
        eligible = {name for name, indices in self.eligible_indices.items() if len(indices)}
        if not eligible:
            raise RuntimeError(
                f"No real SFT windows fit stage {max_pack_tokens} and tier <= {max_difficulty_tier}"
            )
        if stage_changed:
            for name in self.buckets:
                self.bucket_cursors[name] = 0
                self.bucket_epochs[name] = 0
        self.active_buckets = eligible
        self.max_pack_tokens = int(max_pack_tokens)
        self.max_difficulty_tier = int(max_difficulty_tier)
        self.repeat_difficulty_tier = self.max_difficulty_tier

    def __len__(self):
        return sum(len(v[2]) - 1 for v in self.maps.values())

    def state_dict(self) -> dict[str, Any]:
        return {
            "curriculum_version": 2 if self._legacy_v2_stream else SFT_CURRICULUM_VERSION,
            "buckets": list(self.buckets),
            "inventory": {
                name: len(offsets) - 1
                for name, (_ids, _mask, offsets, _domains) in self.maps.items()
            },
            "cohort_inventory": {name: len(indices) for name, indices in self.eligible_indices.items()},
            "bucket_cursors": dict(self.bucket_cursors),
            "bucket_epochs": dict(self.bucket_epochs),
            "active_buckets": sorted(self.active_buckets),
            "repeat_difficulty_tier": int(self.repeat_difficulty_tier),
            "max_pack_tokens": int(self.max_pack_tokens),
            "max_difficulty_tier": int(self.max_difficulty_tier),
            "source_manifest_hash": self._source_manifest_hash,
            "source_file_fingerprints": self._source_file_fingerprints,
            "seed": self.seed,
        }

    def evaluation_batches(
        self,
        stage_idx: int,
        split: str,
    ) -> list[tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor, list[dict[str, Any]]]]:
        if split not in {"validation", "test"}:
            raise ValueError(f"unsupported SFT evaluation split: {split}")
        stage_seq_len = int(LENGTH_STAGES[stage_idx])
        split_infos = self.manifest.get(split, {})
        if split == "validation" and self._legacy_v3_pack:
            split_infos = {"val": self.manifest.get("val", {})}
        batches: list[
            tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor, list[dict[str, Any]]]
        ] = []
        pack_id_parts: list[torch.Tensor] = []
        pack_mask_parts: list[torch.Tensor] = []
        pack_lengths: list[int] = []
        pack_identities: list[dict[str, Any]] = []
        pack_tokens = 0

        def _flush_packed_eval_batch() -> None:
            nonlocal pack_tokens
            if not pack_lengths:
                return
            packed_ids = (
                pack_id_parts[0]
                if len(pack_id_parts) == 1
                else torch.cat(pack_id_parts, dim=0)
            )
            packed_mask = (
                pack_mask_parts[0]
                if len(pack_mask_parts) == 1
                else torch.cat(pack_mask_parts, dim=0)
            )
            cu_seqlens = [0]
            for ep_len in pack_lengths:
                cu_seqlens.append(cu_seqlens[-1] + ep_len)
            pred_mask, targets = _extract_episode_targets(
                packed_ids, packed_mask, cu_seqlens
            )
            if targets.numel():
                batches.append(
                    (
                        packed_ids,
                        pred_mask,
                        list(pack_lengths),
                        targets,
                        list(pack_identities),
                    )
                )
            pack_id_parts.clear()
            pack_mask_parts.clear()
            pack_lengths.clear()
            pack_identities.clear()
            pack_tokens = 0

        for _name, info in split_infos.items():
            if not info.get("episodes"):
                continue
            offsets = np.load(self.root / info["offsets_file"], mmap_mode="r")
            ids = np.memmap(self.root / info["ids_file"], dtype=np.uint32, mode="r")
            masks = np.memmap(self.root / info["mask_file"], dtype=np.uint8, mode="r")
            tiers = np.load(self.root / info["difficulty_file"], mmap_mode="r") >> 42
            domains = np.load(self.root / info["domains_file"], mmap_mode="r")
            source_rows = (
                np.load(self.root / info["source_rows_file"], mmap_mode="r")
                if info.get("source_rows_file") else None
            )
            window_indices = (
                np.load(self.root / info["window_indices_file"], mmap_mode="r")
                if info.get("window_indices_file") else None
            )
            window_counts = (
                np.load(self.root / info["window_counts_file"], mmap_mode="r")
                if info.get("window_counts_file") else None
            )
            lengths = np.diff(offsets)
            chosen = np.flatnonzero(sft_stage_cohort_mask(stage_idx, lengths, tiers))
            for index in chosen:
                start, end = int(offsets[index]), int(offsets[index + 1])
                ep_len = end - start
                if ep_len < 2 or ep_len > stage_seq_len:
                    continue
                ids_np = np.asarray(ids[start:end], dtype=np.int64)
                mask_np = np.asarray(masks[start:end], dtype=np.bool_)
                if not np.any(mask_np[1:]):
                    continue
                if pack_lengths and pack_tokens + ep_len > stage_seq_len:
                    _flush_packed_eval_batch()
                episode_ids = torch.as_tensor(ids_np, dtype=torch.long)
                episode_mask = torch.as_tensor(mask_np, dtype=torch.bool)
                identity = {
                    "source_row": int(source_rows[index]) if source_rows is not None else -1,
                    "window_index": int(window_indices[index]) if window_indices is not None else 0,
                    "window_count": int(window_counts[index]) if window_counts is not None else 1,
                    "true_context_tokens": ep_len,
                    "difficulty_tier": int(tiers[index]),
                    "domain_id": int(domains[index]),
                }
                pack_id_parts.append(episode_ids)
                pack_mask_parts.append(episode_mask)
                pack_lengths.append(ep_len)
                pack_identities.append(identity)
                pack_tokens += ep_len
        _flush_packed_eval_batch()
        return batches

    def load_state_dict(self, state: dict[str, Any]) -> None:
        state_version = int(state.get("curriculum_version", -1))
        if state_version != SFT_CURRICULUM_VERSION and not (
            self._legacy_v3_pack and state_version == 2
        ):
            raise ValueError("SFT checkpoint uses an unsupported difficulty curriculum")
        if tuple(state.get("buckets", ())) != self.buckets:
            raise ValueError("SFT binary bucket list changed across resume")
        if state.get("source_manifest_hash") != self._source_manifest_hash or state.get(
            "source_file_fingerprints"
        ) != self._source_file_fingerprints:
            raise ValueError("SFT binary source files changed across resume")
        expected_inventory = {
            name: len(offsets) - 1
            for name, (_ids, _mask, offsets, _domains) in self.maps.items()
        }
        if state.get("inventory") != expected_inventory:
            raise ValueError("SFT binary episode inventory changed across resume")
        if int(state.get("seed", -1)) != self.seed:
            raise ValueError("SFT sampling seed changed across resume")
        saved_max_pack_tokens = int(state.get("max_pack_tokens", -1))
        if saved_max_pack_tokens <= 0 or not self._eligible_bucket_names_for(saved_max_pack_tokens):
            raise ValueError("SFT checkpoint has an invalid pack length")
        saved_max_tier = int(state.get("max_difficulty_tier", -1))
        if not 0 <= saved_max_tier <= 3:
            raise ValueError("SFT checkpoint has an invalid difficulty curriculum tier")
        cursors = state.get("bucket_cursors")
        epochs = state.get("bucket_epochs")
        active_buckets = set(state.get("active_buckets", ()))
        repeat_difficulty_tier = int(state.get("repeat_difficulty_tier", -1))
        if state_version == 2:
            self.max_difficulty_tier = int(state.get("max_difficulty_tier", 0))
        if not 0 <= repeat_difficulty_tier <= saved_max_tier:
            raise ValueError("SFT checkpoint has an invalid repeat difficulty tier")
        self._legacy_v2_stream = self._legacy_v3_pack and state_version == 2
        if self._legacy_v2_stream:
            self.max_pack_tokens = saved_max_pack_tokens
            self.max_difficulty_tier = saved_max_tier
            self.active_buckets = set(active_buckets)
            self.eligible_indices = {
                name: np.arange(len(self.window_lengths[name]), dtype=np.int64)
                for name in self.buckets
            }
        else:
            self.set_curriculum(saved_max_pack_tokens, saved_max_tier)
        if state_version == SFT_CURRICULUM_VERSION:
            expected_cohorts = {name: len(indices) for name, indices in self.eligible_indices.items()}
            saved_cohorts = state.get("cohort_inventory")
            if saved_cohorts != expected_cohorts:
                raw_inventory = {
                    name: len(self.maps[name][2]) - 1 for name in self.buckets
                }
                if saved_cohorts != raw_inventory:
                    raise ValueError("SFT checkpoint stage cohort changed across resume")
                self.eligible_indices = {
                    name: np.arange(len(self.window_lengths[name]), dtype=np.int64)
                    for name in self.buckets
                }
                self.active_buckets = set(active_buckets)
        if not isinstance(cursors, dict) or set(cursors) != set(self.buckets):
            raise ValueError("SFT checkpoint is missing length-bucket cursors")
        if not isinstance(epochs, dict) or set(epochs) != set(self.buckets):
            raise ValueError("SFT checkpoint is missing length-bucket epochs")
        if active_buckets != self.active_buckets and state_version == SFT_CURRICULUM_VERSION:
            raise ValueError("SFT checkpoint has an invalid active length-bucket set")
        for name in self.buckets:
            cursor = int(cursors[name])
            epoch = int(epochs[name])
            if state_version != SFT_CURRICULUM_VERSION:
                cursor_limit = len(self.maps[name][2]) - 1
            elif name in active_buckets:
                cursor_limit = len(self.eligible_indices[name])
            else:
                cursor_limit = len(self.maps[name][2]) - 1
            if not 0 <= cursor <= cursor_limit or epoch < 0:
                raise ValueError(f"Invalid difficulty cursor/epoch for SFT bucket {name}")
            self.bucket_cursors[name] = cursor
            self.bucket_epochs[name] = epoch
        self.repeat_difficulty_tier = repeat_difficulty_tier
        if state_version != SFT_CURRICULUM_VERSION:
            self.active_buckets = set(active_buckets)
            self.eligible_indices = {
                name: np.arange(len(self.window_lengths[name]), dtype=np.int64)
                for name in self.buckets
            }

    def next_batch(self, dev: torch.device, seq_len: int):
        if self.max_pack_tokens != int(seq_len):
            raise ValueError("SFT reader curriculum must be set before requesting a batch")
        lengths, ids_np, mask_np = self.next_packed_batch()
        ids, targets, pred_mask, out_lengths = prepare_shifted_sft_tensors(
            lengths, ids_np, mask_np, torch.device("cpu")
        )
        mask_np_shifted = pred_mask.numpy()
        ids = ids.to(dev)
        pred_mask = pred_mask.to(dev)
        targets = targets.to(dev)
        packed = build_packed_metadata(out_lengths, dev)
        schedule = build_sweep2_schedule(packed, pred_mask, target_mask_cpu=mask_np_shifted)
        return ids, packed, schedule, targets

    def _next_packed_batch_legacy_v2(self):
        eligible = self._eligible_buckets()
        if not eligible:
            raise RuntimeError(f"No binary SFT buckets fit stage length {self.max_pack_tokens}")
        heap: list[tuple[int, str]] = []
        for name in eligible:
            cursor = self.bucket_cursors[name]
            offsets = self.maps[name][2]
            if cursor < len(offsets) - 1:
                heapq.heappush(heap, (int(self.difficulty_scores[name][cursor]), name))
        lengths: list[int] = []
        id_parts: list[np.ndarray] = []
        mask_parts: list[np.ndarray] = []
        total = 0
        while heap and total < int(self.max_pack_tokens * 0.94):
            score, name = heapq.heappop(heap)
            if score >> 42 > self.max_difficulty_tier:
                break
            cursor = self.bucket_cursors[name]
            ids_map, mask_map, offsets, _domains = self.maps[name]
            start, end = int(offsets[cursor]), int(offsets[cursor + 1])
            length = end - start
            if length > self.max_pack_tokens:
                self.bucket_cursors[name] += 1
                self.deferred_oversize_skips += 1
            elif total and total + length > self.max_pack_tokens:
                heapq.heappush(heap, (score, name))
                break
            else:
                lengths.append(length)
                id_parts.append(ids_map[start:end])
                mask_parts.append(mask_map[start:end])
                total += length
                self.bucket_cursors[name] += 1
            cursor = self.bucket_cursors[name]
            if cursor < len(offsets) - 1:
                heapq.heappush(heap, (int(self.difficulty_scores[name][cursor]), name))
        if lengths:
            ids = np.concatenate(id_parts).astype(np.uint32, copy=False)
            masks = np.concatenate(mask_parts).astype(np.uint8, copy=False)
            if not np.any(masks):
                raise RuntimeError("SFT difficulty-ordered batch contains no supervised targets")
            return lengths, ids, masks
        boundary = self.repeat_difficulty_tier << 42
        repeat_ranges = {}
        for name in eligible:
            scores = self.difficulty_scores[name]
            start = int(np.searchsorted(scores, boundary, side="left"))
            end = int(np.searchsorted(scores, (self.max_difficulty_tier + 1) << 42, side="left"))
            repeat_ranges[name] = (start, end)
        if not any(start < end for start, end in repeat_ranges.values()):
            raise RuntimeError(
                f"No SFT examples at difficulty tier <= {self.max_difficulty_tier} fit {self.max_pack_tokens} tokens"
            )
        for name, (start, end) in repeat_ranges.items():
            self.bucket_epochs[name] += 1
            self.bucket_cursors[name] = start if start < end else end
        return self._next_packed_batch_legacy_v2()

    def next_packed_batch(self):
        if self._legacy_v2_stream:
            return self._next_packed_batch_legacy_v2()
        eligible = self._eligible_buckets()
        if not eligible:
            raise RuntimeError(
                f"No real SFT windows fit stage length {self.max_pack_tokens} and tier <= {self.max_difficulty_tier}"
            )
        episode_heap: list[tuple[int, str]] = []
        for name in eligible:
            cursor = self.bucket_cursors[name]
            indices = self.eligible_indices[name]
            if cursor < len(indices):
                actual_index = int(indices[cursor])
                heapq.heappush(episode_heap, (int(self.difficulty_scores[name][actual_index]), name))

        lengths: list[int] = []
        id_parts: list[np.ndarray] = []
        mask_parts: list[np.ndarray] = []
        total = 0
        while episode_heap and total < int(self.max_pack_tokens * 0.94):
            score, name = heapq.heappop(episode_heap)
            cursor = self.bucket_cursors[name]
            ids_map, mask_map, offsets, _domains = self.maps[name]
            actual_index = int(self.eligible_indices[name][cursor])
            start, end = int(offsets[actual_index]), int(offsets[actual_index + 1])
            n_tokens = end - start
            if n_tokens > self.max_pack_tokens:
                self.bucket_cursors[name] += 1
                self.deferred_oversize_skips += 1
            elif total and total + n_tokens > self.max_pack_tokens:
                heapq.heappush(episode_heap, (score, name))
                break
            else:
                lengths.append(n_tokens)
                id_parts.append(ids_map[start:end])
                mask_parts.append(mask_map[start:end])
                total += n_tokens
                self.bucket_cursors[name] += 1

            cursor = self.bucket_cursors[name]
            if cursor < len(self.eligible_indices[name]):
                actual_index = int(self.eligible_indices[name][cursor])
                heapq.heappush(episode_heap, (int(self.difficulty_scores[name][actual_index]), name))

        if lengths:
            ids = np.concatenate(id_parts).astype(np.uint32, copy=False)
            masks = np.concatenate(mask_parts).astype(np.uint8, copy=False)
            if not np.any(masks):
                raise RuntimeError("SFT difficulty-ordered batch contains no supervised targets")
            return lengths, ids, masks
        if not any(len(self.eligible_indices[name]) for name in eligible):
            raise RuntimeError(f"No SFT windows remain for stage length {self.max_pack_tokens}")
        for name in eligible:
            self.bucket_epochs[name] += 1
            self.bucket_cursors[name] = 0
        return self.next_packed_batch()


@torch.no_grad()
def evaluate_sft_val_multi_k(
    engine: OmniLanguageEngine,
    val_batches: list[tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor]],
    dev: torch.device,
    *,
    ks: tuple[int, ...] = (1, 2, 4),
    seq_len: int,
    early_stop_eps: float = 0.0,
    include_adaptive: bool = True,
    adaptive_eps: float = DEFAULT_ADAPTIVE_STOP_EPS,
    adaptive_max_k: int = 4,
) -> dict[str, float]:
    """Evaluate SFT v3 assistant-only validation NLL/PPL AND Top-5% hardest-token NLL across fixed Ks + Adaptive-K."""
    prev_long = engine.long_context_chunking
    prev_grp = engine.source_checkpoint_group
    prev_early_stop_eps = engine.sweep2_early_stop_eps
    engine.eval()
    results: dict[str, float] = {}
    k1_hard_idx: torch.Tensor | None = None
    eval_modes: list[tuple[str, int, float]] = [
        (f"k{k}", int(k), float(early_stop_eps)) for k in ks
    ]
    if include_adaptive and adaptive_eps > 0.0:
        eval_modes.append(("adaptive", int(adaptive_max_k), float(adaptive_eps)))

    if not val_batches:
        for tag, _k_lim, _mode_eps in eval_modes:
            results[f"val_nll_{tag}"] = 0.0
            results[f"val_ppl_{tag}"] = 0.0
            results[f"top5pct_hard_nll_{tag}"] = 0.0
            results[f"mean_token_loops_{tag}"] = 0.0
            results[f"mean_executed_loops_{tag}"] = 0.0
            results[f"max_executed_loops_{tag}"] = 0
        results["val_supervised_tokens"] = 0
        engine.train()
        return results

    try:
        all_nll: torch.Tensor | None = None
        engine.configure_long_context_chunking(
            True, source_checkpoint_group=validation_chunk_group(seq_len)
        )
        mode_token_nlls: dict[str, list[torch.Tensor]] = {tag: [] for tag, _, _ in eval_modes}
        mode_exec_loops: dict[str, list[int]] = {tag: [] for tag, _, _ in eval_modes}
        mode_w_loops: dict[str, float] = {tag: 0.0 for tag, _, _ in eval_modes}
        mode_w_total: dict[str, int] = {tag: 0 for tag, _, _ in eval_modes}
        w_emb = engine.core.embed_tokens.weight

        for batch in val_batches:
            f_ids, p_mask, lengths, tgts = batch[:4]
            if int(f_ids.numel()) > int(seq_len):
                raise ValueError(
                    f"validation batch has {f_ids.numel()} tokens, exceeding current stage length {seq_len}"
                )
            true_context_tokens = int(sum(lengths))
            if true_context_tokens != int(f_ids.numel()):
                raise ValueError("validation batch token count differs from its real episode lengths")
            inp_g = f_ids.to(dev, dtype=torch.long)
            pm_g = p_mask.to(dev, dtype=torch.bool)
            tgt_g = tgts.to(dev, dtype=torch.long)
            packed = build_packed_metadata(lengths, dev)
            schedule = build_sweep2_schedule(
                packed, pm_g, target_mask_cpu=p_mask.detach().cpu().numpy()
            )
            idx_m = schedule.active_indices
            if idx_m.numel() == 0:
                del inp_g, pm_g, tgt_g, packed, schedule
                continue

            # Source encoder, Sweep 1, MemoryCell, and Archive KV projection are loop-independent:
            # compute ONCE per validation batch and reuse across fixed K=(1,2,4) + Adaptive-K.
            x_emb = engine.core.embed_tokens(inp_g)
            evidence = engine.encode_source(x_emb, packed)
            del x_emb
            shared_kv_box: list | None = None
            if int(evidence.shape[0]) <= 131072:
                shared_kv_box = [engine._project_archive_no_grad(evidence, packed.positions)]
            beta, pay, r1_m, g1_m, c1_m = engine._run_chunked_sweep1(
                evidence, packed, idx_m, shared_kv_box=shared_kv_box
            )
            root_r = engine._run_fused_memory_prefix_read(
                beta, pay, packed.is_episode_start, idx_m, r1_m, g1_m
            )
            del beta, pay, r1_m

            for tag, k_lim, mode_eps in eval_modes:
                engine.sweep2_num_loops = int(k_lim)
                engine.sweep2_early_stop_eps = float(mode_eps)
                h = engine._run_chunked_sweep2(
                    evidence, root_r, g1_m, c1_m, packed, schedule, shared_kv_box=shared_kv_box
                )
                mode_exec_loops[tag].extend(engine.last_sweep2_executed_loop_counts)
                sup_h = (
                    h
                    if schedule.loss_subindices.numel() == h.shape[0]
                    else h[schedule.loss_subindices]
                )
                n_sup = int(sup_h.shape[0])
                mode_w_loops[tag] += float(engine.last_sweep2_mean_token_loops) * n_sup
                mode_w_total[tag] += n_sup
                per_tok: list[torch.Tensor] = []
                for s in range(0, n_sup, 1024):
                    e = min(s + 1024, n_sup)
                    logits_bf16 = torch.matmul(sup_h[s:e], w_emb.t())
                    if logits_bf16.is_cuda:
                        logp_t, _ = triton_ce_logprobs(logits_bf16, tgt_g[s:e])
                        nll_t = -logp_t
                    else:
                        nll_t = torch.nn.functional.cross_entropy(
                            logits_bf16.float(), tgt_g[s:e], reduction="none"
                        )
                    per_tok.append(nll_t.detach().cpu())
                    del logits_bf16
                mode_token_nlls[tag].append(torch.cat(per_tok, dim=0))
                del h, sup_h

            if shared_kv_box is not None:
                shared_kv_box.clear()
            del inp_g, pm_g, tgt_g, packed, schedule, evidence, root_r, g1_m, c1_m

        for tag, _k_lim, _mode_eps in eval_modes:
            all_nll = torch.cat(mode_token_nlls[tag], dim=0)
            mean_nll = float(all_nll.mean().item())
            if k1_hard_idx is None:
                n_top5 = max(1, int(all_nll.numel() * 0.05))
                _, k1_hard_idx = torch.topk(all_nll, k=n_top5, largest=True, sorted=False)
            top5_nll = float(all_nll.index_select(0, k1_hard_idx).mean().item())
            results[f"val_nll_{tag}"] = round(mean_nll, 5)
            results[f"val_ppl_{tag}"] = round(math.exp(min(mean_nll, 20.0)), 4)
            results[f"top5pct_hard_nll_{tag}"] = round(top5_nll, 5)
            results[f"mean_token_loops_{tag}"] = round(
                mode_w_loops[tag] / max(mode_w_total[tag], 1), 4
            )
            results[f"mean_executed_loops_{tag}"] = round(
                sum(mode_exec_loops[tag]) / max(len(mode_exec_loops[tag]), 1), 4
            )
            results[f"max_executed_loops_{tag}"] = max(mode_exec_loops[tag], default=0)
        results["val_supervised_tokens"] = int(all_nll.numel()) if all_nll is not None and val_batches else 0
    finally:
        engine.sweep2_early_stop_eps = prev_early_stop_eps
        engine.configure_long_context_chunking(prev_long, source_checkpoint_group=prev_grp)
        engine.train()
    return results


def _sft_resume_config(args: argparse.Namespace) -> dict[str, Any]:
    """Return trajectory-defining args for fail-closed exact resume."""
    excluded = {
        "start_step", "resume_checkpoint", "weights_only_resume", "out_dir",
    }
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in sorted(vars(args).items())
        if key not in excluded
    }


def _sft_resume_config_matches(saved: Any, args: argparse.Namespace) -> bool:
    if not isinstance(saved, dict):
        return False
    current = _sft_resume_config(args)
    if "adaptive_k" not in saved and "early_stop_eps" not in saved:
        # Older checkpoints omitted both fields. Their original settings
        # cannot be recovered from the manifest, so use the caller's flags.
        current.pop("adaptive_k", None)
        current.pop("early_stop_eps", None)
    return saved == current


def _load_sft_language_state(
    engine: OmniLanguageEngine, language_state: dict[str, torch.Tensor], *, exact_resume: bool = False
) -> tuple[int, list[str]]:
    # load_state_dict copies into the destination dtype. Promote the BF16
    # gate parameters first to avoid rounding an FP32 checkpoint on load.
    promoted_fp32 = engine.promote_precision_gates_fp32()
    missing, unexpected = engine.load_state_dict(language_state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected tensors in init_checkpoint: {unexpected[:8]}")
    # named_parameters saves the tied embedding only once.
    if exact_resume and (missing_params := set(missing) - {"core.lm_head.weight"}):
        raise RuntimeError(f"Missing tensors in SFT resume checkpoint: {sorted(missing_params)[:8]}")
    return promoted_fp32, missing


def save_sft_checkpoint(
    *,
    engine: OmniLanguageEngine,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    step: int,
    seq_cycle: Sequence[int],
    step_seq_len: int,
    step_grad_accum: int,
    step_difficulty_tier: int,
    p_cpt: float,
    p_anchor: float,
    validation_pending_step: int,
    sft_stream: BinarySFTBucketReader,
    cpt_stream: Any,
    anchor_stream: Any,
    k_cursor: int,
    rng: random.Random,
) -> None:
    ckpt_dir = args.out_dir / f"step-{step:06d}"
    if ckpt_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing SFT checkpoint directory: {ckpt_dir}")
    staging_dir = args.out_dir / f".step-{step:06d}.tmp.{os.getpid()}"
    if staging_dir.exists():
        raise FileExistsError(
            f"refusing to remove or reuse existing SFT checkpoint staging directory: {staging_dir}"
        )
    staging_dir.mkdir(parents=True)
    tensors = {
        f"engine.{name}": parameter.detach().cpu().contiguous()
        for name, parameter in engine.named_parameters()
    }
    bridge_path = (
        args.omni_bridge_parent / "model.safetensors" if args.omni_bridge_parent else None
    )
    if bridge_path is not None and bridge_path.is_file():
        for name, tensor in load_file(str(bridge_path)).items():
            if name.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")) and name not in tensors:
                tensors[name] = tensor.contiguous()
    _atomic_safetensors_save(tensors, staging_dir / "model.safetensors")
    manifest_data = {
        "schema": CHECKPOINT_SCHEMA,
        "step": step,
        "validation_pending_step": int(validation_pending_step),
        "resume_config": _sft_resume_config(args),
        "stage": "sft-v3-loop-specialized-var-k",
        "init_from_checkpoint": str(args.init_checkpoint),
        "bptt_loops": int(args.bptt_loops),
        "bptt_loops_64k": int(args.bptt_loops_64k),
        "seq_schedule": list(seq_cycle),
        "difficulty_curriculum_version": SFT_CURRICULUM_VERSION,
        "max_difficulty_tier": int(step_difficulty_tier),
        "input_tokens_per_step": int(step_seq_len * step_grad_accum),
        "sft_dir": str(args.sft_dir),
        "cpt_replay_ratio": float(p_cpt),
        "anchor_ratio": float(p_anchor),
        "contract": {
            "sweep2_workspaces": 1,
            "moe_num_experts": 24,
            "moe_top_k": 4,
            "moe_expert_dim": 256,
            "moe_route_scale": 1.0,
            "loop_specialization": True,
            "max_loops": int(args.max_loops),
        },
        "model": {
            "file": "model.safetensors",
            "tensors": {
                name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                for name, tensor in tensors.items()
            },
        },
    }
    _atomic_write_json(manifest_data, staging_dir / "manifest.json")
    optimizer_payload = {
        "version": 3,
        "step": step,
        "validation_pending_step": int(validation_pending_step),
        "config": _sft_resume_config(args),
        "optimizer": optimizer.state_dict(),
        "streams": {
            "sft": sft_stream.state_dict(),
            "cpt": cpt_stream.state_dict() if cpt_stream is not None else None,
            "anchor": anchor_stream.state_dict() if anchor_stream is not None else None,
        },
        "k_cursor": int(k_cursor),
        "python_rng_state": rng.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all(),
    }
    _atomic_torch_save(optimizer_payload, staging_dir / "optimizer.pt")
    staging_dir.replace(ckpt_dir)
    _atomic_torch_save(optimizer_payload, args.out_dir / "optimizer_latest.pt")
    print(
        f"[save] {ckpt_dir} ({len(tensors)} tensors, schema={CHECKPOINT_SCHEMA}) + optimizer_latest.pt",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage-2 Pure Late-2026 GPT/Claude SFT v3 with Loop-Specialized Variable-K / Adaptive-K Pass-2."
    )
    parser.add_argument("--init-checkpoint", type=Path, default=DEFAULT_INIT_CKPT)
    parser.add_argument("--resume-checkpoint", type=Path, default=None, help="Exact step checkpoint directory used with --start-step")
    parser.add_argument("--sft-dir", type=Path, default=DEFAULT_SFT_DIR)
    parser.add_argument(
        "--sft-bin-dir",
        type=Path,
        default=DEFAULT_SFT_BIN_DIR,
    )
    parser.add_argument("--cpt-replay-dir", type=Path, default=DEFAULT_CPT_REPLAY_DIR)
    parser.add_argument("--cpt-replay-ratio", type=float, default=0.075)
    parser.add_argument("--anchor-bin", type=Path, default=DEFAULT_ANCHOR_BIN)
    parser.add_argument("--anchor-ratio", type=float, default=0.025)
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=runtime.DONOR_DIR,
    )
    parser.add_argument(
        "--omni-bridge-parent",
        type=Path,
        default=DEFAULT_INIT_CKPT,
        help="Parent checkpoint providing the 28 untouched multimodal bridge tensors for omni-checkpoint-v1 export.",
    )
    parser.add_argument("--eos-id", type=int, default=DEFAULT_EOS_ID)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seq-schedule", type=str, default=DEFAULT_SEQ_SCHEDULE)
    parser.add_argument("--max-steps", type=int, default=9000)
    parser.add_argument("--start-step", type=int, default=0, help="Optimizer checkpoint step; exact stream and RNG state are restored from optimizer_latest.pt")
    parser.add_argument("--weights-only-resume", action="store_true", help="Allow a non-exact resume from model weights only (stream/optimizer state resets)")
    parser.add_argument("--stage-steps", type=int, default=1500, help="Optimizer steps per progressive length stage")
    parser.add_argument("--rewarmup-steps", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1.2e-5)
    parser.add_argument("--proc-lr", type=float, default=2.5e-5)
    parser.add_argument("--loop-lr", type=float, default=2.5e-4)
    parser.add_argument("--min-lr", type=float, default=2.5e-6)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument(
        "--bptt-loops",
        type=int,
        default=4,
        help="Pass-2 BPTT depth for <=32K sequences.",
    )
    parser.add_argument(
        "--bptt-loops-64k",
        type=int,
        default=4,
        help="Pass-2 BPTT depth at >=64K sequences.",
    )
    parser.add_argument("--max-loops", type=int, default=8)
    parser.add_argument(
        "--early-stop-eps",
        type=float,
        default=None,
        help=f"Per-token Pass-2 relative state-delta threshold (defaults to {DEFAULT_ADAPTIVE_STOP_EPS} with --adaptive-k, 0.0 otherwise).",
    )
    parser.add_argument(
        "--adaptive-k",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable calibrated per-token Adaptive-K Pass-2 recurrence capped at trained BPTT depth (K<=4).",
    )
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()

    if min(args.bptt_loops, args.bptt_loops_64k, args.max_loops) < 1:
        parser.error("BPTT depths and --max-loops must be positive")
    if not (
        args.cpt_replay_ratio >= 0.0
        and args.anchor_ratio >= 0.0
        and args.cpt_replay_ratio + args.anchor_ratio <= 1.0
    ):
        parser.error("CPT and anchor replay probabilities must be non-negative and sum to at most 1")

    short_cycle, long_cycle, args.early_stop_eps = resolve_training_loop_schedules(args)

    if args.start_step > 0 and args.resume_checkpoint is None and not args.weights_only_resume:
        parser.error("exact resume requires --resume-checkpoint; use --weights-only-resume only for an intentional stream reset")
    if args.resume_checkpoint is not None and args.start_step <= 0:
        parser.error("--resume-checkpoint requires a positive --start-step")
    if not math.isfinite(args.early_stop_eps) or args.early_stop_eps < 0.0:
        parser.error("--early-stop-eps must be a finite nonnegative relative state-delta threshold")
    if args.cpt_replay_ratio > 0.0 and not args.cpt_replay_dir.is_dir():
        parser.error(f"CPT replay is required at ratio {args.cpt_replay_ratio}, but directory is missing: {args.cpt_replay_dir}")
    if args.anchor_ratio > 0.0 and (args.anchor_bin is None or not args.anchor_bin.is_file()):
        parser.error(f"paper anchor replay is required at ratio {args.anchor_ratio}, but file is missing: {args.anchor_bin}")
    if not args.sft_dir.is_dir() or not (
        (args.sft_dir / "episodes.jsonl").is_file()
        or (args.sft_dir / "val.jsonl").is_file()
    ):
        parser.error(f"SFT candidate corpus or val.jsonl is missing under {args.sft_dir}")
    if not args.sft_bin_dir.is_dir():
        parser.error(f"SFT binary pack directory is missing: {args.sft_bin_dir}")

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if os.environ.get("ATSA_EXTENDED_TRITON") is None:
        os.environ["ATSA_EXTENDED_TRITON"] = "1"
    if os.environ.get("ATSA_EXTENDED_TRITON") == "1":
        import src.core.blocks as _core_blocks
        import src.omni_core as _omni_core

        _core_blocks.USE_EXTENDED_TRITON_KERNELS = True
        _omni_core.USE_EXTENDED_TRITON_KERNELS = True
    dev = torch.device("cuda:0")
    rng = random.Random(args.seed + args.start_step)
    torch.manual_seed(args.seed + args.start_step)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    engine = OmniLanguageEngine(
        gradient_checkpointing=True,
        long_context_chunking=True,
        auto_chunk_threshold=0,
    ).to(device=dev, dtype=torch.bfloat16)
    engine.memory.enable_rms_gate(init_gain=0.05)
    engine.memory.to(device=dev)
    engine.sweep2_bptt_loops = int(args.bptt_loops)
    engine.sweep2_early_stop_eps = float(args.early_stop_eps)
    engine.sweep2_unckpt_last_substeps = -1

    model_ckpt_dir = args.resume_checkpoint if args.resume_checkpoint is not None else args.init_checkpoint
    model_path = model_ckpt_dir / "model.safetensors"
    manifest_p = model_ckpt_dir / "manifest.json"
    if not model_path.is_file():
        parser.error(f"Model checkpoint file does not exist: {model_path}")
    args.bf16_stochastic_round = True
    resume_meta: dict[str, Any] | None = None
    if args.resume_checkpoint is not None:
        resume_manifest = model_ckpt_dir / "manifest.json"
        if not resume_manifest.is_file():
            parser.error(f"Resume checkpoint has no manifest: {resume_manifest}")
        resume_meta = json.loads(resume_manifest.read_text(encoding="utf-8"))
        manifest_step = int(resume_meta.get("step", -1))
        if manifest_step != args.start_step:
            parser.error(f"--start-step={args.start_step} does not match resume manifest step={manifest_step}")
        if not args.weights_only_resume:
            saved_config = resume_config_with_rounding(resume_meta.get("resume_config"))
            args.bf16_stochastic_round = saved_config["bf16_stochastic_round"]
            if not _sft_resume_config_matches(saved_config, args):
                parser.error("SFT exact-resume configuration is missing or changed; use --weights-only-resume only for an intentional reset")
            if "adaptive_k" not in saved_config:
                print(
                    "Legacy checkpoint did not record recurrence settings. "
                    f"Resuming with adaptive_k={args.adaptive_k}, early_stop_eps={args.early_stop_eps}.",
                    flush=True,
                )
    if manifest_p.exists():
        m_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
        t_keys = m_obj.get("model", {}).get("tensors", {})
        if any("sweep2_moe" in k for k in t_keys):
            engine.attach_sweep2_moe(num_experts=24, top_k=4, expert_dim=256)
            engine.sweep2_moe.to(device=dev, dtype=torch.bfloat16)
            print("Attached Sweep-2 SubstepSwiGLUMoEBank (E=24, Top-4, d_exp=256)", flush=True)

    engine.core.controller.enable_loop_step_conditioning(max_loops=args.max_loops, init_anchor_alpha=0.25)
    engine.enable_loop_refinement(max_loops=args.max_loops, init_bias=-2.2)
    engine.enable_loop_specialization(max_loops=args.max_loops)

    raw_state = load_file(str(model_path))
    lang_state = {}
    for k, v in raw_state.items():
        if k.startswith("engine."):
            lang_state[k[len("engine.") :]] = v
        elif not k.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")):
            lang_state[k] = v
    promoted_fp32, missing = _load_sft_language_state(
        engine, lang_state, exact_resume=resume_meta is not None and not args.weights_only_resume
    )
    engine.to(device=dev)
    n_engine_tensors = sum(1 for _ in engine.named_parameters())
    print(
        f"Warm-started {len(lang_state)} tensors into {n_engine_tensors}-tensor loop-specialized engine "
        f"from {args.init_checkpoint} (new_zero_init={missing}, promoted_fp32_elems={promoted_fp32:,})",
        flush=True,
    )

    loop_mem_params, proc_nodc_params, proc_wd_params, base_nodc_params, base_wd_params = (
        [],
        [],
        [],
        [],
        [],
    )
    for name, p in engine.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".expert_bias"):
            continue
        is_nodc = p.ndim <= 1 or p.dtype == torch.float32 or "embed_tokens" in name
        if name.startswith("memory.") or "loop_" in name:
            loop_mem_params.append(p)
        elif "controller" in name or "procedure" in name or "sweep2_moe" in name:
            if is_nodc:
                proc_nodc_params.append(p)
            else:
                proc_wd_params.append(p)
        else:
            if is_nodc:
                base_nodc_params.append(p)
            else:
                base_wd_params.append(p)

    raw_groups = [
        {"params": loop_mem_params, "lr": args.loop_lr, "base_lr": args.loop_lr, "weight_decay": 0.0},
        {"params": proc_nodc_params, "lr": args.proc_lr, "base_lr": args.proc_lr, "weight_decay": 0.0},
        {"params": proc_wd_params, "lr": args.proc_lr, "base_lr": args.proc_lr, "weight_decay": 0.01},
        {"params": base_nodc_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.0},
        {"params": base_wd_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.01},
    ]
    param_groups = [g for g in raw_groups if g["params"]]
    optimizer = bind_adamw8bit(AdamW8bit(param_groups, bf16_stochastic_round=args.bf16_stochastic_round))

    loaded_opt_state = False
    resume_blob: dict[str, Any] | None = None
    opt_latest_path = (
        args.resume_checkpoint / "optimizer.pt"
        if args.resume_checkpoint is not None and (args.resume_checkpoint / "optimizer.pt").is_file()
        else args.out_dir / "optimizer_latest.pt"
    )
    if args.start_step > 0:
        if args.weights_only_resume:
            print(
                "Explicit weights-only resume requested: optimizer, streams, and RNG state are reset.",
                flush=True,
            )
        else:
            if not opt_latest_path.is_file():
                raise FileNotFoundError(
                    f"exact resume requires matching optimizer state: {opt_latest_path}; "
                    "use --weights-only-resume only for an intentional reset"
                )
            candidate = torch.load(str(opt_latest_path), map_location="cpu", weights_only=False)
            if not isinstance(candidate, dict):
                raise ValueError("optimizer checkpoint is not a mapping")
            candidate_step = int(candidate.get("step", -1))
            if candidate_step != int(args.start_step):
                raise ValueError(
                    f"optimizer checkpoint step={candidate_step} does not match requested step={args.start_step}"
                )
            if candidate.get("optimizer") is None:
                raise ValueError("optimizer checkpoint has no optimizer state")
            if int(candidate.get("version", 0)) < 3:
                raise ValueError("optimizer checkpoint predates the joint difficulty curriculum")
            if resume_meta is None or candidate.get("config") != resume_meta["resume_config"]:
                raise ValueError("SFT optimizer and manifest configurations differ")
            required = {"streams", "k_cursor", "python_rng_state", "torch_rng_state", "cuda_rng_states"}
            missing = sorted(required.difference(candidate))
            if missing:
                raise ValueError(f"exact optimizer checkpoint missing fields: {missing}")
            optimizer.load_state_dict(candidate["optimizer"])
            resume_blob = candidate
            loaded_opt_state = True
            torch.set_rng_state(candidate["torch_rng_state"])
            torch.cuda.set_rng_state_all(candidate["cuda_rng_states"])
            print(
                f"Restored AdamW8bit state from {opt_latest_path} (step={args.start_step}; stream_state=present)",
                flush=True,
            )

    sft_stream = BinarySFTBucketReader(
        args.sft_bin_dir,
        max_pack_tokens=args.seq_len,
        seed=args.seed,
    )
    print(f"SFT v3 binary stream ready: {len(sft_stream):,} episodes; {len(sft_stream.buckets)} usable buckets", flush=True)

    cpt_stream = (
        BucketedDocumentStream(
            args.cpt_replay_dir,
            eos_id=args.eos_id,
            skip_tokens=0,
            seed=args.seed + 5150,
        )
        if args.cpt_replay_ratio > 0.0 and args.cpt_replay_dir.is_dir()
        else None
    )
    anchor_stream = (
        AnchorPaperStream(args.anchor_bin, eos_id=args.eos_id, seed=args.seed + 7170)
        if args.anchor_bin is not None and args.anchor_ratio > 0.0 and args.anchor_bin.is_file()
        else None
    )
    p_cpt = float(args.cpt_replay_ratio) if cpt_stream is not None else 0.0
    p_anchor = float(args.anchor_ratio) if anchor_stream is not None else 0.0
    p_sft = max(0.0, 1.0 - (p_cpt + p_anchor))
    val_batches_by_length: dict[int, list[tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor, list[dict[str, Any]]]]] = {}
    test_batches_by_length: dict[int, list[tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor, list[dict[str, Any]]]]] = {}
    val_sup_tokens_by_length: dict[int, int] = {}
    val_true_context_tokens_by_length: dict[int, int] = {}
    for stage_len in LENGTH_STAGES:
        stage_idx = LENGTH_STAGES.index(stage_len)
        stage_batches = sft_stream.evaluation_batches(stage_idx, "validation")
        test_batches = sft_stream.evaluation_batches(stage_idx, "test")
        if not stage_batches and not sft_stream._legacy_v3_pack:
            raise ValueError(
                f"SFT validation cohort has no real {stage_len}-token windows at >= {SFT_STAGE_MIN_CONTEXT[stage_idx]} tokens"
            )
        if not test_batches and not sft_stream._legacy_v3_pack:
            raise ValueError(
                f"SFT final-test cohort has no real {stage_len}-token windows at >= {SFT_STAGE_MIN_CONTEXT[stage_idx]} tokens"
            )
        val_batches_by_length[stage_len] = stage_batches
        test_batches_by_length[stage_len] = test_batches
        val_sup_tokens_by_length[stage_len] = sum(int(batch[3].numel()) for batch in stage_batches)
        val_true_context_tokens_by_length[stage_len] = sum(
            int(sum(batch[2])) for batch in stage_batches
        )
    val_batches = val_batches_by_length[args.seq_len]
    val_sup_toks = val_sup_tokens_by_length[args.seq_len]
    if sft_stream._legacy_v3_pack and not any(test_batches_by_length.values()):
        print("SFT v3 pack has no independent test split; validation is shared-only.", flush=True)
    if resume_blob is not None:
        stream_state = resume_blob.get("streams")
        if not isinstance(stream_state, dict):
            raise ValueError("optimizer checkpoint is missing exact stream-resume state; refusing a non-deterministic resume")
        if (cpt_stream is None) != (stream_state.get("cpt") is None):
            raise ValueError("CPT replay stream configuration changed across resume")
        if (anchor_stream is None) != (stream_state.get("anchor") is None):
            raise ValueError("Anchor replay stream configuration changed across resume")
        sft_stream.load_state_dict(stream_state["sft"])
        if cpt_stream is not None:
            cpt_stream.load_state_dict(stream_state["cpt"])
        if anchor_stream is not None:
            anchor_stream.load_state_dict(stream_state["anchor"])
        k_cursor = int(resume_blob.get("k_cursor", -1))
        if k_cursor < 0:
            raise ValueError("optimizer checkpoint has an invalid K-cycle cursor")
        random_state = resume_blob.get("python_rng_state")
        if random_state is None:
            raise ValueError("optimizer checkpoint is missing Python RNG state")
        rng.setstate(random_state)
        print("Restored SFT/CPT/anchor stream cursors, K cycle, and Python RNG exactly", flush=True)
    print(
        f"Prepared SFT v3 stage-{args.seq_len} validation={len(val_batches_by_length[args.seq_len])} "
        f"test={len(test_batches_by_length[args.seq_len])} batches "
        f"(true_context_tokens={val_true_context_tokens_by_length[args.seq_len]:,}, "
        f"packed_tokens={sum(int(batch[0].numel()) for batch in val_batches):,}, "
        f"assistant_targets={val_sup_toks:,})",
        flush=True,
    )

    requested = tuple(int(x.strip()) for x in args.seq_schedule.split(",") if x.strip())
    if requested != LENGTH_STAGES:
        raise ValueError(f"SFT v3 stages must be {LENGTH_STAGES}, got {requested}")
    seq_cycle = LENGTH_STAGES
    step_token_budget = int(args.seq_len * args.grad_accum)
    if args.stage_steps < 1 or args.max_steps < len(LENGTH_STAGES) * args.stage_steps:
        raise ValueError("max_steps must include stage_steps for all six length stages")
    k_cursor = int(resume_blob.get("k_cursor", 0)) if resume_blob is not None else 0
    if not 0 <= k_cursor:
        raise ValueError("optimizer checkpoint has an invalid K-cycle cursor")
    if args.start_step > 0 and loaded_opt_state and resume_blob is None and not args.weights_only_resume:
        raise ValueError("exact resume was requested but optimizer_latest.pt lacks versioned stream state")
    print(
        f"Schedule ready: budget={step_token_budget:,} tok/step, seq_cycle={seq_cycle}, "
        f"k_cycle={short_cycle}(<=32K)/{long_cycle}(>=64K), early_stop_eps={args.early_stop_eps}, "
        f"bptt={args.bptt_loops}(<=32K)/{args.bptt_loops_64k}(>=64K), "
        f"sft_v3={p_sft:.3f}, cpt_replay={p_cpt:.3f}, papers_anchor={p_anchor:.3f}",
        flush=True,
    )

    eval_adaptive_eps = (
        args.early_stop_eps if args.early_stop_eps > 0.0 else DEFAULT_ADAPTIVE_STOP_EPS
    )
    if resume_meta is not None and "validation_pending_step" in resume_meta:
        pending_validation_step = int(resume_meta.get("validation_pending_step", 0))
    else:
        pending_validation_step = int(resume_blob.get("validation_pending_step", 0)) if resume_blob else 0
    if pending_validation_step:
        pending_stage = min((pending_validation_step - 1) // args.stage_steps, len(seq_cycle) - 1)
        pending_seq_len = seq_cycle[pending_stage]
        val_round = max(0, math.ceil((pending_validation_step - 1) / args.eval_every))
        pending_val_batches = val_batches_by_length[pending_seq_len]
        eval_batches = validation_batch_window(
            pending_val_batches,
            val_round,
            max_seq_len=pending_seq_len,
        )
        val_metrics = evaluate_sft_val_multi_k(
            engine,
            eval_batches,
            dev,
            seq_len=pending_seq_len,
            early_stop_eps=0.0,
            include_adaptive=True,
            adaptive_eps=eval_adaptive_eps,
        )
        val_metrics["val_batches_seen"] = len(eval_batches)
        val_metrics["val_batches_total"] = len(pending_val_batches)
        val_metrics["val_supervised_targets_total"] = val_sup_tokens_by_length[pending_seq_len]
        val_metrics["val_seq_len"] = pending_seq_len
        val_metrics["val_true_context_tokens_seen"] = sum(int(sum(batch[2])) for batch in eval_batches)
        val_metrics["val_packed_tokens_seen"] = sum(int(batch[0].numel()) for batch in eval_batches)
        print(
            f"[eval recovered step={pending_validation_step}] {json.dumps(val_metrics)}",
            flush=True,
        )
        if not args.weights_only_resume:
            _record_checkpoint_validation(model_ckpt_dir, val_metrics)

    prev_step_seq_len = args.seq_len
    t0 = time.time()
    t_win = t0
    tok_win = 0
    sup_tok_win = 0
    cpt_micros = 0
    anchor_micros = 0
    cpt_supervised_tokens = 0
    anchor_supervised_tokens = 0
    total_micros = 0
    engine.train()

    for step in range(args.start_step + 1, args.max_steps + 1):
        if step <= args.warmup_steps:
            scale = step / max(args.warmup_steps, 1)
        else:
            prog = (step - args.warmup_steps) / max(args.max_steps - args.warmup_steps, 1)
            min_ratio = args.min_lr / max(args.lr, 1e-12)
            scale = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

        steps_since_resume = step - args.start_step
        if args.start_step > 0 and not loaded_opt_state and args.rewarmup_steps > 0:
            if steps_since_resume <= args.rewarmup_steps:
                rw = 0.15 + 0.85 * (steps_since_resume / float(args.rewarmup_steps))
                scale *= rw

        for pg in optimizer.param_groups:
            lr_pg = pg["base_lr"] * scale
            if isinstance(pg["lr"], torch.Tensor):
                pg["lr"].fill_(lr_pg)
            else:
                pg["lr"] = lr_pg
        lr_now = args.lr * scale

        stage_idx = min((step - 1) // args.stage_steps, len(seq_cycle) - 1)
        step_seq_len = seq_cycle[stage_idx]
        step_difficulty_tier = DIFFICULTY_TIER_STAGES[stage_idx]
        sft_stream.set_curriculum(step_seq_len, step_difficulty_tier)
        step_grad_accum = max(1, step_token_budget // step_seq_len)

        if step == args.start_step + 1 or step_seq_len != prev_step_seq_len:
            print(
                f"[curriculum step={step}] length={step_seq_len:,} max_difficulty_tier={step_difficulty_tier} "
                f"input_tokens_per_step<={step_seq_len * step_grad_accum:,}",
                flush=True,
            )

        if step_seq_len != prev_step_seq_len:
            torch.cuda.empty_cache()
        prev_step_seq_len = step_seq_len

        if step_seq_len >= 65536:
            k_cycle = long_cycle
            engine.configure_long_context_chunking(True, source_checkpoint_group=9)
            engine.sweep2_bptt_loops = int(args.bptt_loops_64k)
            engine.sweep2_unckpt_last_substeps = 0
        else:
            k_cycle = short_cycle
            engine.configure_long_context_chunking(True, source_checkpoint_group=6)
            engine.sweep2_bptt_loops = int(args.bptt_loops)
            engine.sweep2_unckpt_last_substeps = 0

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        k_step = 2
        step_tokens = 0
        step_sup_tokens = 0
        step_weighted_loops = 0.0
        micros = []
        micro_k_steps, k_cursor = schedule_microbatch_loops(
            k_cycle, k_cursor, step_grad_accum
        )
        for micro_i in range(step_grad_accum):
            k_step = micro_k_steps[micro_i]
            u = rng.random()
            targets_preselected = False
            if cpt_stream is not None and u < p_cpt:
                cpt_len = min(step_seq_len, 32768) if engine.sweep2_bptt_loops >= 4 else step_seq_len
                inp_b, packed_b, schedule_b, tgt_b = cpt_stream.next_batch(dev, seq_len=cpt_len)
                targets_preselected = True
                cpt_micros += 1
            elif anchor_stream is not None and u < (p_cpt + p_anchor):
                anc_len = min(step_seq_len, 32768) if engine.sweep2_bptt_loops >= 4 else step_seq_len
                inp_b, packed_b, schedule_b, tgt_b = anchor_stream.next_batch(dev, seq_len=anc_len)
                targets_preselected = True
                anchor_micros += 1
            else:
                inp_b, packed_b, schedule_b, tgt_b = sft_stream.next_batch(dev, seq_len=step_seq_len)

            total_micros += 1
            step_tokens += int(inp_b.numel())
            supervised_count = int(schedule_b.loss_subindices.numel())
            step_sup_tokens += supervised_count
            if cpt_stream is not None and u < p_cpt:
                cpt_supervised_tokens += supervised_count
            elif anchor_stream is not None and u < (p_cpt + p_anchor):
                anchor_supervised_tokens += supervised_count
            micros.append(
                (inp_b, packed_b, schedule_b, tgt_b, supervised_count, targets_preselected, k_step)
            )

        micro_scales = token_weighted_micro_scales([m[4] for m in micros])
        for (
            inp_b,
            packed_b,
            schedule_b,
            tgt_b,
            supervised_count,
            targets_preselected,
            k_step,
        ), micro_scale in zip(micros, micro_scales, strict=True):
            engine.sweep2_num_loops = int(k_step)
            h = engine.forward_packed(packed_b, schedule_b, input_ids=inp_b)
            step_weighted_loops += float(engine.last_sweep2_mean_token_loops) * supervised_count
            sup_h = h if schedule_b.loss_subindices.numel() == h.shape[0] else h[schedule_b.loss_subindices]
            del h
            sup_targets = (
                tgt_b
                if targets_preselected
                else select_scheduled_targets(
                    tgt_b, schedule_b.active_indices, schedule_b.loss_subindices
                )
            )
            use_one_pass_ce = step_grad_accum == 1
            loss, _ = sharded_tied_ce_loss(
                sup_h,
                sup_targets,
                engine.core.embed_tokens.weight,
                shard_rows=(
                    1024
                    if step_seq_len >= 262144
                    else (2048 if use_one_pass_ce and step_seq_len >= 65536 else 1024)
                ),
                force_two_pass=(not use_one_pass_ce and step_seq_len >= 65536),
                compute_accuracy=False,
                validate_targets=False,
            )
            if micro_scale != 1.0:
                loss = loss * micro_scale
            del sup_h
            loss.backward()
            loss_accum += float(loss.item())
            del inp_b, packed_b, schedule_b, tgt_b, supervised_count, targets_preselected, loss

        if not math.isfinite(loss_accum):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"non-finite SFT loss at step {step}: {loss_accum}")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(engine.parameters(), 1.0).item())
        if not math.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"non-finite SFT gradient norm at step {step}: {grad_norm}")
        optimizer.step()
        if engine.sweep2_moe is not None:
            engine.sweep2_moe.update_load_balance_biases()

        tok_win += step_tokens
        sup_tok_win += step_sup_tokens

        if step % 10 == 0 or step == args.start_step + 1:
            now = time.time()
            dt = max(now - t_win, 1e-6)
            tps = tok_win / dt
            sup_pct = 100.0 * sup_tok_win / max(tok_win, 1)
            cpt_pct = 100.0 * cpt_supervised_tokens / max(sup_tok_win, 1)
            anc_pct = 100.0 * anchor_supervised_tokens / max(sup_tok_win, 1)
            t_win = now
            tok_win = 0
            sup_tok_win = 0
            cpt_supervised_tokens = 0
            anchor_supervised_tokens = 0
            vram_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
            mem_gain_mean = float(engine.memory.mem_gain.detach().float().abs().mean().item())
            ctrl = engine.core.controller
            ref_bias = getattr(ctrl, "loop_refine_bias", None)
            ref_gate = (
                float(torch.sigmoid(ref_bias[1:4].detach().float()).mean().item())
                if isinstance(ref_bias, torch.nn.Parameter)
                else 0.0
            )
            lq_emb = getattr(ctrl, "loop_query_embed", None)
            loop_q_rms = (
                float(lq_emb[:4].detach().float().pow(2).mean().sqrt().item())
                if isinstance(lq_emb, torch.nn.Parameter)
                else 0.0
            )
            loop_r_std = 0.0
            if engine.sweep2_moe is not None:
                stds = [
                    float(blk.loop_router_bias[:4].detach().float().std().item())
                    for blk in engine.sweep2_moe.blocks
                    if getattr(blk, "loop_router_bias", None) is not None
                ]
                if stds:
                    loop_r_std = sum(stds) / len(stds)
            mean_k_step = step_weighted_loops / max(step_sup_tokens, 1)
            print(
                f"step={step}/{args.max_steps} L={step_seq_len // 1024}K K={k_step}(eff={mean_k_step:.2f}) "
                f"loss={loss_accum:.4f} gnorm={grad_norm:.2f} lr={lr_now:.2e} "
                f"tok/s={tps:,.0f} sup={sup_pct:.1f}% vram={vram_gb:.2f}GiB "
                f"mem_gain={mem_gain_mean:.4f} ref_gate={ref_gate:.4f} "
                f"loop_r_std={loop_r_std:.4f} loop_q_rms={loop_q_rms:.4f} "
                f"cpt={cpt_pct:.1f}% anc={anc_pct:.1f}% elapsed={now - t0:.1f}s",
                flush=True,
            )

        checkpoint_saved = False
        should_evaluate = step % args.eval_every == 0 or step == 1
        should_save = step % args.save_every == 0 or step == args.max_steps
        if should_evaluate or should_save:
            save_sft_checkpoint(
                engine=engine,
                optimizer=optimizer,
                args=args,
                step=step,
                seq_cycle=seq_cycle,
                step_seq_len=step_seq_len,
                step_grad_accum=step_grad_accum,
                step_difficulty_tier=step_difficulty_tier,
                p_cpt=p_cpt,
                p_anchor=p_anchor,
                validation_pending_step=step if should_evaluate else 0,
                sft_stream=sft_stream,
                cpt_stream=cpt_stream,
                anchor_stream=anchor_stream,
                k_cursor=k_cursor,
                rng=rng,
            )
            checkpoint_saved = True

        if should_evaluate:
            gc.collect()
            torch.cuda.empty_cache()
            val_round = max(0, math.ceil((step - 1) / args.eval_every))
            stage_val_batches = val_batches_by_length[step_seq_len]
            eval_batches = validation_batch_window(
                stage_val_batches,
                val_round,
                max_seq_len=step_seq_len,
            )
            val_metrics = evaluate_sft_val_multi_k(
                engine,
                eval_batches,
                dev,
                seq_len=step_seq_len,
                early_stop_eps=0.0,
                include_adaptive=True,
                adaptive_eps=eval_adaptive_eps,
            )
            val_metrics["val_batches_seen"] = len(eval_batches)
            val_metrics["val_batches_total"] = len(stage_val_batches)
            val_metrics["val_supervised_targets_total"] = val_sup_tokens_by_length[step_seq_len]
            val_metrics["val_seq_len"] = step_seq_len
            val_metrics["val_true_context_tokens_seen"] = sum(int(sum(batch[2])) for batch in eval_batches)
            val_metrics["val_packed_tokens_seen"] = sum(int(batch[0].numel()) for batch in eval_batches)
            print(f"[eval step={step}] {json.dumps(val_metrics)}", flush=True)
            _record_checkpoint_validation(args.out_dir / f"step-{step:06d}", val_metrics)
            gc.collect()
            torch.cuda.empty_cache()

        if should_save and not checkpoint_saved:
            save_sft_checkpoint(
                engine=engine,
                optimizer=optimizer,
                args=args,
                step=step,
                seq_cycle=seq_cycle,
                step_seq_len=step_seq_len,
                step_grad_accum=step_grad_accum,
                step_difficulty_tier=step_difficulty_tier,
                p_cpt=p_cpt,
                p_anchor=p_anchor,
                validation_pending_step=step if should_evaluate else 0,
                sft_stream=sft_stream,
                cpt_stream=cpt_stream,
                anchor_stream=anchor_stream,
                k_cursor=k_cursor,
                rng=rng,
            )


if __name__ == "__main__":
    main()

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Shared EOS-isolated pretraining, document-bucket, anchor, and anti-forgetting replay streams."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import sqlite3
import subprocess
from typing import TYPE_CHECKING, Any, Iterator

import numpy as np
from safetensors.torch import load_file
import torch

from src.core.blocks import PackedBatch, build_packed_metadata
from src.core.ce_loss import build_sweep2_schedule
from src.omni_data import _extract_episode_targets
from src.sft_loss_mask import encode_assistant_only_episode

if TYPE_CHECKING:
    from src.rl_v3.general_replay import GeneralReplayFilter

DEFAULT_EOS_ID = 248044


def _pack_pt_docs_to_gpu(
    doc_arrays: list[np.ndarray], dev: torch.device
) -> tuple[torch.Tensor, PackedBatch, object, torch.Tensor]:
    """Pack intact PT documents (`[d_0, d_1, ...]`) with exact `cu_seqlens` isolation and zero cross-doc loss."""
    lengths = [int(a.size) for a in doc_arrays if int(a.size) >= 2]
    if not lengths:
        raise ValueError("Cannot pack empty PT document list")
    flat_np = np.concatenate([a for a in doc_arrays if int(a.size) >= 2], axis=0).astype(np.int64, copy=False)
    flat_ids = torch.from_numpy(flat_np)
    flat_mask = torch.ones(flat_ids.numel(), dtype=torch.bool)
    cu = [0]
    for ln in lengths:
        cu.append(cu[-1] + ln)
    pred_mask, targets = _extract_episode_targets(flat_ids, flat_mask, cu)
    if dev.type == "cuda":
        inp_gpu = flat_ids.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
        pred_gpu = pred_mask.pin_memory().to(dev, dtype=torch.bool, non_blocking=True)
        tgt_gpu = targets.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
    else:
        inp_gpu = flat_ids.to(dev, dtype=torch.long)
        pred_gpu = pred_mask.to(dev, dtype=torch.bool)
        tgt_gpu = targets.to(dev, dtype=torch.long)
    packed_b = build_packed_metadata(lengths, dev)
    schedule_b = build_sweep2_schedule(packed_b, pred_gpu, target_mask_cpu=pred_mask.numpy())
    return inp_gpu, packed_b, schedule_b, tgt_gpu


def _check_replay_filter(state: dict[str, Any], replay_filter: GeneralReplayFilter | None) -> None:
    # A legacy cursor can opt in at its original physical position.
    if "general_replay_filter_sha256" in state and (
        replay_filter is None or not replay_filter.accepts_checkpoint(state["general_replay_filter_sha256"])
    ):
        raise ValueError("general replay filter changed or was disabled across resume")


class ShardTokenStream:
    """Memory-mapped uint32 shard stream with zero host-RAM bloat."""

    def __init__(
        self, shards_dir: Path, split: str = "train", seq_len: int = 8192,
        *, replay_filter: GeneralReplayFilter | None = None,
    ) -> None:
        if replay_filter is not None and split != "train":
            raise ValueError("general replay filter applies only to training shards")
        self.replay_filter = replay_filter
        self.tokens_skipped = 0
        manifest = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
        self.seq_len = int(seq_len)
        if split == "val":
            self.paths = [shards_dir / manifest["val_shard"]["file"]]
        else:
            self.paths = [shards_dir / s["file"] for s in manifest["train_shards"]]
        self._shard_i = 0
        self._offset = 0
        self._shard_lens = [int(np.memmap(p, dtype=np.uint32, mode="r").size) for p in self.paths]
        self._shard_fingerprints = [
            (str(p.resolve()), length, int(p.stat().st_size), int(p.stat().st_mtime_ns))
            for p, length in zip(self.paths, self._shard_lens, strict=True)
        ]
        self._total_tokens = max(1, sum(self._shard_lens))
        self._mmap = np.memmap(self.paths[0], dtype=np.uint32, mode="r")

    def state_dict(self) -> dict[str, Any]:
        state = {
            "paths": self._shard_fingerprints,
            "seq_len": self.seq_len,
            "shard_i": int(self._shard_i),
            "offset": int(self._offset),
            "shared_boundary": True,
        }
        if self.replay_filter is not None:
            state["general_replay_filter_sha256"] = self.replay_filter.content_sha256
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        _check_replay_filter(state, self.replay_filter)
        if "general_replay_filter_sha256" in state and (
            state.get("shared_boundary") is not True
            or any(type(state.get(key)) is not int for key in ("shard_i", "offset", "seq_len"))
        ):
            raise ValueError("invalid filtered CPT replay cursor")
        expected_paths = self._shard_fingerprints
        if state.get("paths") != expected_paths or int(state.get("seq_len", -1)) != self.seq_len:
            raise ValueError("legacy CPT shard inventory or sequence length changed across resume")
        shard_i = int(state.get("shard_i", -1))
        offset = int(state.get("offset", -1))
        if not 0 <= shard_i < len(self.paths) or not 0 <= offset <= self._shard_lens[shard_i]:
            raise ValueError("legacy CPT shard cursor is invalid")
        self._shard_i = shard_i
        # Old cursors pointed just past the final target of a window.
        self._offset = offset if state.get("shared_boundary") else max(0, offset - 1)
        self._mmap = np.memmap(self.paths[shard_i], dtype=np.uint32, mode="r")

    def _retained_spans(self) -> Iterator[tuple[int, int, int]]:
        for idx, length in enumerate(self._shard_lens):
            offset = 0
            while offset < length:
                skip, take = self._span(idx, offset)
                if take:
                    yield idx, offset, take
                offset += skip + take

    def fast_forward(self, skip_chunks: int) -> None:
        """Seek from the beginning in retained tokens, without reading the token arrays."""
        if skip_chunks <= 0:
            return
        total = self._total_tokens
        if self.replay_filter is not None:
            total = sum(size for _, _, size in self._retained_spans())
        if not total:
            raise ValueError("no CPT replay tokens left after filtering")
        rem = (int(skip_chunks) * self.seq_len) % total
        for idx, start, size in self._retained_spans():
            if rem < size:
                self._shard_i = idx
                self._offset = start + rem
                self._mmap = np.memmap(self.paths[idx], dtype=np.uint32, mode="r")
                return
            rem -= size

    def _span(self, shard_i: int, offset: int) -> tuple[int, int]:
        if self.replay_filter is None:
            return 0, self._shard_lens[shard_i] - offset
        skip, take = self.replay_filter.cpt_span(shard_i, offset)
        if min(skip, take) != 0 or not 0 < skip + take <= self._shard_lens[shard_i] - offset:
            raise ValueError("invalid CPT replay filter span")
        return skip, take

    def next_chunk(self, seq_len: int | None = None) -> np.ndarray:
        need = int(seq_len or self.seq_len) + 1
        if need < 2:
            raise ValueError("seq_len must be positive")
        out = np.empty(need, dtype=np.int64)
        filled = 0
        skipped = 0
        while filled < need:
            if self._offset == len(self._mmap):
                self._shard_i = (self._shard_i + 1) % len(self.paths)
                self._offset = 0
                self._mmap = np.memmap(self.paths[self._shard_i], dtype=np.uint32, mode="r")
            skip, avail = self._span(self._shard_i, self._offset)
            if skip:
                self._offset += skip
                self.tokens_skipped += skip
                skipped += skip
                if skipped >= self._total_tokens:
                    raise ValueError("no CPT replay tokens left after filtering")
                continue
            skipped = 0
            take = min(need - filled, avail)
            out[filled : filled + take] = self._mmap[self._offset : self._offset + take]
            self._offset += take
            filled += take
        # The last target is the next window's first input, even at a shard boundary.
        self._offset -= 1
        return out


class BucketedDocumentStream:
    """Zero-truncation EOS-aligned document stream partitioned by length (`8K / 16K / 32K / 64K`)
    and ordered in progressive complexity/length bands with cross-domain mixing.
    """

    BUCKET_KEYS = (8192, 16384, 32768, 65536)

    def __init__(
        self,
        shards_dir: Path,
        *,
        eos_id: int = DEFAULT_EOS_ID,
        skip_tokens: int = 0,
        seed: int = 20261214,
        num_curriculum_bands: int = 4,
    ) -> None:
        manifest = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
        self.paths = [shards_dir / s["file"] for s in manifest["train_shards"]]
        if not self.paths:
            raise ValueError(f"No CPT train shards found in {shards_dir}")
        self.eos_id = int(eos_id)
        self.seed = int(seed)
        self.skip_tokens = int(skip_tokens)
        self.num_curriculum_bands = int(num_curriculum_bands)
        self._mmaps = [np.memmap(p, dtype=np.uint32, mode="r") for p in self.paths]
        shard_lens = [int(mm.size) for mm in self._mmaps]
        self._shard_fingerprints = [
            (str(p.resolve()), length, int(p.stat().st_size), int(p.stat().st_mtime_ns))
            for p, length in zip(self.paths, shard_lens, strict=True)
        ]
        self._total_tokens = max(1, sum(shard_lens))
        total_tokens = self._total_tokens

        rem = int(skip_tokens) % total_tokens if skip_tokens > 0 else 0
        start_sh, start_off = 0, 0
        for idx, slen in enumerate(shard_lens):
            if rem < slen:
                start_sh, start_off = idx, rem
                break
            rem -= slen
        self.resume_shard = start_sh
        self.resume_offset = start_off

        self._index_documents()

    def _index_documents(self, *, legacy: bool = False) -> None:
        start_sh, start_off = self.resume_shard, self.resume_offset
        self._legacy_windows = legacy
        self.rng = random.Random(self.seed + 4242)
        raw_buckets: dict[int, list[tuple[int, int, int]]] = {k: [] for k in self.BUCKET_KEYS}
        scan_order = list(range(start_sh, len(self.paths))) + list(range(0, start_sh))
        prefix = np.empty(0, dtype=np.int64)
        for sh_i in scan_order:
            mm = self._mmaps[sh_i]
            ends = np.flatnonzero(mm == self.eos_id) + 1
            split = 0
            # Start on the next intact document. Revisit the straddling one on wrap.
            if sh_i == start_sh and start_off:
                split = int(ends.searchsorted(start_off, side="left")) + 1
                prefix_end = int(ends.searchsorted(start_off, side="right")) if legacy else split
                prefix = ends[:prefix_end]
            self._add_documents(raw_buckets, sh_i, ends, split, legacy)
        if prefix.size:
            self._add_documents(raw_buckets, start_sh, prefix, 0, legacy)
        if legacy and not any(raw_buckets.values()):
            for sh_i, mm in enumerate(self._mmaps):
                self._add_documents(raw_buckets, sh_i, np.flatnonzero(mm == self.eos_id) + 1, 0, True)

        self.buckets: dict[int, list[tuple[int, int, int]]] = {}
        self.cursors: dict[int, int] = {}
        self._used_ahead: dict[int, set[int]] = {key: set() for key in self.BUCKET_KEYS}
        for k in self.BUCKET_KEYS:
            ordered = self._order_by_curriculum_bands(raw_buckets[k], self.num_curriculum_bands)
            self.buckets[k] = ordered
            self.cursors[k] = 0
        self.inventory = {
            "paths": self._shard_fingerprints,
            "eos_id": self.eos_id,
            "seed": self.seed,
            "num_curriculum_bands": self.num_curriculum_bands,
            "resume_shard": int(start_sh),
            "resume_offset": int(start_off),
            "skip_tokens": self.skip_tokens,
            "bucket_sizes": {str(k): len(self.buckets[k]) for k in self.BUCKET_KEYS},
            "bucket_digest": {
                str(k): hashlib.sha256(
                    json.dumps(self.buckets[k], separators=(",", ":")).encode()
                ).hexdigest()
                for k in self.BUCKET_KEYS
            },
        }

    def _add_documents(
        self,
        out_buckets: dict[int, list[tuple[int, int, int]]],
        shard: int,
        ends: np.ndarray,
        first: int,
        legacy: bool,
    ) -> None:
        if first >= len(ends):
            return
        max_win = self.BUCKET_KEYS[-1]
        stride = max_win if legacy else max_win - 1
        prev = int(ends[first - 1]) if first else 0
        for stop in ends[first:]:
            start, prev = prev, int(stop)
            length = prev - start
            if length < 2:
                continue
            if length <= max_win:
                key = next(k for k in self.BUCKET_KEYS if length <= k)
                out_buckets[key].append((shard, start, length))
                continue
            for offset in range(start, prev - 1, stride):
                size = min(max_win, prev - offset)
                if not legacy or size >= 256:
                    out_buckets[max_win].append((shard, offset, size))

    def _order_by_curriculum_bands(
        self, items: list[tuple[int, int, int]], num_bands: int
    ) -> list[tuple[int, int, int]]:
        if len(items) <= 1 or num_bands <= 1:
            out = list(items)
            self.rng.shuffle(out)
            return out
        by_len = sorted(items, key=lambda t: t[2])
        n = len(by_len)
        result: list[tuple[int, int, int]] = []
        for b in range(num_bands):
            lo = (b * n) // num_bands
            hi = ((b + 1) * n) // num_bands
            band = by_len[lo:hi]
            self.rng.shuffle(band)
            result.extend(band)
        return result

    def state_dict(self) -> dict[str, Any]:
        return {
            "inventory": self.inventory,
            "cursors": {str(key): int(value) for key, value in self.cursors.items()},
            "legacy_windows": self._legacy_windows,
            "used_ahead": {str(key): sorted(indices) for key, indices in self._used_ahead.items()},
            "rng_state": self.rng.getstate(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        # A pre-overlap cursor is meaningful only in the original shuffled inventory.
        legacy = state.get("legacy_windows", state.get("inventory") != self.inventory)
        if legacy != self._legacy_windows:
            self._index_documents(legacy=legacy)
        if state.get("inventory") != self.inventory:
            raise ValueError("CPT corpus, resume offset, or bucket inventory changed across resume")
        cursors = state.get("cursors")
        expected = {str(key): len(self.buckets[key]) for key in self.BUCKET_KEYS}
        if not isinstance(cursors, dict) or set(cursors) != set(expected):
            raise ValueError("CPT bucket inventory changed across resume")
        restored = {int(key): int(value) for key, value in cursors.items()}
        if any(not 0 <= restored[key] < max(expected[str(key)], 1) for key in self.BUCKET_KEYS):
            raise ValueError("invalid CPT bucket cursor")
        used = state.get("used_ahead", {})
        for key, cursor in restored.items():
            indices = set(used.get(str(key), []))
            if any(not cursor < i < len(self.buckets[key]) for i in indices):
                raise ValueError("invalid CPT bucket lookahead")
            self._used_ahead[key] = indices
        self.cursors = restored
        if "rng_state" not in state:
            raise ValueError("CPT checkpoint is missing its RNG state")
        self.rng.setstate(state["rng_state"])

    def summary_str(self) -> str:
        parts = []
        for k in self.BUCKET_KEYS:
            toks_m = sum(t[2] for t in self.buckets[k]) / 1e6
            parts.append(f"<={k // 1024}K:{len(self.buckets[k])}({toks_m:.1f}M)")
        return " ".join(parts)

    def _pop_fitting(self, bkey: int, max_tokens: int, lookahead: int = 16) -> np.ndarray | None:
        arr_list = self.buckets.get(bkey) or []
        if not arr_list:
            return None
        n = len(arr_list)
        cur = self.cursors[bkey] % n
        used = self._used_ahead[bkey]
        for idx in range(cur, min(cur + lookahead, n)):
            if idx in used:
                continue
            sh_i, start, ln = arr_list[idx]
            if ln <= max_tokens:
                # Advance only over documents actually consumed in this pass.
                used.add(idx)
                while cur in used:
                    used.remove(cur)
                    cur += 1
                self.cursors[bkey] = cur % n
                return np.asarray(self._mmaps[sh_i][start : start + ln], dtype=np.int64)
        return None

    def next_batch(self, dev: torch.device, seq_len: int | None = None):
        """Pack complete EOS-aligned documents up to ``seq_len``."""
        target_len = int(seq_len or self.BUCKET_KEYS[0])
        if target_len < 2:
            raise ValueError("seq_len must be at least two tokens")
        primary_key = next((k for k in self.BUCKET_KEYS if target_len <= k), self.BUCKET_KEYS[-1])
        docs: list[np.ndarray] = []
        total = 0

        while total < target_len:
            rem = target_len - total
            cand = self._pop_fitting(primary_key, rem, lookahead=(4 if docs else 32))
            if cand is None:
                break
            docs.append(cand)
            total += int(cand.size)
            if total >= int(target_len * 0.94):
                break

        for fallback_key in (32768, 16384, 8192):
            if fallback_key > target_len:
                continue
            while target_len - total >= 256:
                cand = self._pop_fitting(fallback_key, target_len - total, lookahead=24)
                if cand is None:
                    break
                docs.append(cand)
                total += int(cand.size)

        if not docs:
            for key in self.BUCKET_KEYS:
                cand = self._pop_fitting(key, target_len, lookahead=64)
                if cand is not None:
                    docs.append(cand)
                    break
        if not docs:
            raise RuntimeError("BucketedDocumentStream contains zero valid documents")
        return _pack_pt_docs_to_gpu(docs, dev)


class AnchorPaperStream:
    """EOS-aligned cyclic stream over a packed anchor shard."""

    def __init__(
        self, bin_path: Path, *, eos_id: int = DEFAULT_EOS_ID, seed: int = 20261215
    ) -> None:
        self.path = Path(bin_path).resolve()
        self.eos_id = int(eos_id)
        self.seed = int(seed)
        self.rng = random.Random(seed + 1337)
        self._mmap = np.memmap(self.path, dtype=np.uint32, mode="r")
        self._token_count = int(self._mmap.size)
        self._fingerprint = (
            str(self.path), self._token_count, int(self.path.stat().st_size),
            int(self.path.stat().st_mtime_ns),
        )
        self._content_hash = hashlib.sha256(memoryview(self._mmap).cast("B")).hexdigest()
        eos_pos = np.flatnonzero(self._mmap == self.eos_id)
        self._papers: list[tuple[int, int]] = []
        prev = 0
        for p in eos_pos:
            end = int(p) + 1
            if end - prev >= 2:
                self._papers.append((prev, end - prev))
            prev = end
        if prev + 2 <= int(self._mmap.size):
            self._papers.append((prev, int(self._mmap.size) - prev))
        if not self._papers:
            raise ValueError("anchor shard has no within-document targets")
        self._paper_inventory = tuple(sorted(self._papers))
        self.rng.shuffle(self._papers)
        self._paper_idx = 0
        self._within_off = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "fingerprint": self._fingerprint,
            "content_hash": self._content_hash,
            "eos_id": self.eos_id,
            "seed": self.seed,
            "token_count": self._token_count,
            "papers": list(self._papers),
            "paper_idx": int(self._paper_idx),
            "within_offset": int(self._within_off),
            "shared_boundary": True,
            "rng_state": self.rng.getstate(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("fingerprint") != self._fingerprint:
            raise ValueError("anchor shard content or file metadata changed across resume")
        if state.get("content_hash") != self._content_hash:
            raise ValueError("anchor shard content changed across resume")
        if int(state.get("eos_id", self.eos_id)) != self.eos_id:
            raise ValueError("anchor EOS id changed across resume")
        if int(state.get("seed", -1)) != self.seed:
            raise ValueError("anchor seed changed across resume")
        if int(state.get("token_count", self._token_count)) != self._token_count:
            raise ValueError("anchor shard size changed across resume")
        saved_path = state.get("path")
        if saved_path is not None and Path(str(saved_path)).resolve() != self.path.resolve():
            raise ValueError("anchor shard changed across resume")
        papers = [tuple(map(int, item)) for item in state.get("papers", [])]
        expected_papers = list(self._paper_inventory)
        if sorted(papers) != expected_papers:
            raise ValueError("anchor paper inventory changed across resume")
        idx = int(state.get("paper_idx", 0))
        within = int(state.get("within_offset", 0))
        if not 0 <= idx < len(papers):
            raise ValueError("invalid anchor paper cursor")
        if not 0 <= within <= papers[idx][1]:
            raise ValueError("invalid anchor within-paper cursor")
        self._papers = papers
        self._paper_idx = idx
        # Older checkpoints point one token beyond the last prediction target.
        self._within_off = within if state.get("shared_boundary") else max(0, within - 1)
        if "rng_state" not in state:
            raise ValueError("anchor checkpoint is missing its RNG state")
        self.rng.setstate(state["rng_state"])

    def next_batch(self, dev: torch.device, seq_len: int = 8192):
        target_len = int(seq_len)
        if target_len < 2:
            raise ValueError("seq_len must be at least two tokens")
        docs: list[np.ndarray] = []
        total = 0
        while total < target_len:
            rem = target_len - total
            if rem < 512 and docs:
                break
            p_start, p_len = self._papers[self._paper_idx]
            avail = p_len - self._within_off
            if avail <= rem:
                docs.append(np.asarray(self._mmap[p_start + self._within_off : p_start + p_len], dtype=np.int64))
                total += avail
                self._within_off = 0
                self._paper_idx = (self._paper_idx + 1) % len(self._papers)
                if self._paper_idx == 0:
                    self.rng.shuffle(self._papers)
            else:
                take = rem
                docs.append(np.asarray(self._mmap[p_start + self._within_off : p_start + self._within_off + take], dtype=np.int64))
                total += take
                self._within_off += take - 1
                break
        if not docs:
            raise RuntimeError("AnchorPaperStream produced an empty batch")
        return _pack_pt_docs_to_gpu(docs, dev)


class PriorReplayStream:
    """Streams masked text-only packed episodes from prior Phase-2 shards for anti-forgetting."""

    def __init__(
        self,
        replay_dir: Path,
        seq_len: int = 8192,
        seed: int = 20261214,
        max_ep_len: int | None = None,
    ) -> None:
        self.replay_dir = Path(replay_dir)
        self.seq_len = int(seq_len)
        self.max_ep_len = int(max_ep_len) if max_ep_len is not None else max(int(seq_len), 65536)
        self.rng = random.Random(seed + 777)
        db_path = self.replay_dir / "index.sqlite"
        if not db_path.is_file():
            raise FileNotFoundError(f"Missing index.sqlite in replay_dir={self.replay_dir}")

        con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        try:
            shard_files = dict(
                con.execute("SELECT shard_id, filename FROM shards WHERE split='train'").fetchall()
            )
            by_shard: dict[str, list[tuple[int, int]]] = {}
            for sh_id, off, ln in con.execute(
                "SELECT shard_id, offset, length FROM episodes "
                "WHERE split='train' AND modality='text' AND targets > 0 AND length >= 2 AND length <= ?",
                (self.max_ep_len,),
            ):
                fname = shard_files.get(int(sh_id))
                if fname is not None:
                    by_shard.setdefault(str(fname), []).append((int(off), int(ln)))
        finally:
            con.close()

        self._shard_entries: list[tuple[str, list[tuple[int, int]]]] = sorted(by_shard.items())
        if not self._shard_entries:
            raise FileNotFoundError(f"No text train episodes <= {self.max_ep_len} in {self.replay_dir}")
        self._shard_fingerprints = []
        for fname, _entries in self._shard_entries:
            shard_path = self.replay_dir / fname
            stat = shard_path.stat()
            self._shard_fingerprints.append(
                (fname, int(stat.st_size), int(stat.st_mtime_ns), int(stat.st_ino))
            )
        self._shard_order: list[int] = []
        self._cur_ids: torch.Tensor | None = None
        self._cur_mask: torch.Tensor | None = None
        self._cur_eps: list[tuple[int, int]] = []
        self._ep_cursor = 0
        self._cur_shard_idx: int | None = None
        self._inventory_digest = self._make_inventory_digest()

    def _make_inventory_digest(self) -> str:
        payload = [
            (name, size, mtime_ns, inode, [(int(off), int(ln)) for off, ln in entries])
            for (name, entries), (_name, size, mtime_ns, inode) in zip(
                self._shard_entries, self._shard_fingerprints, strict=True
            )
        ]
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()

    def state_dict(self) -> dict[str, Any]:
        return {
            "inventory_digest": self._inventory_digest,
            "seq_len": self.seq_len,
            "max_ep_len": self.max_ep_len,
            "rng_state": self.rng.getstate(),
            "shard_order": list(self._shard_order),
            "current_shard_idx": self._cur_shard_idx,
            "current_episodes": list(self._cur_eps),
            "episode_cursor": int(self._ep_cursor),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("inventory_digest") != self._inventory_digest:
            raise ValueError("prior replay corpus/index inventory changed across resume")
        if int(state.get("seq_len", -1)) != self.seq_len or int(state.get("max_ep_len", -1)) != self.max_ep_len:
            raise ValueError("prior replay length configuration changed across resume")
        shard_order = list(map(int, state.get("shard_order", [])))
        if len(shard_order) != len(set(shard_order)):
            raise ValueError("prior replay pending shard order contains duplicates")
        if any(not 0 <= idx < len(self._shard_entries) for idx in shard_order):
            raise ValueError("prior replay has an invalid pending shard order")
        cur_idx = state.get("current_shard_idx")
        current_eps = [tuple(map(int, item)) for item in state.get("current_episodes", [])]
        cursor = int(state.get("episode_cursor", 0))
        if cur_idx is None:
            if current_eps or cursor != 0:
                raise ValueError("prior replay checkpoint has inconsistent empty-shard state")
            self._cur_ids = None
            self._cur_mask = None
            self._cur_eps = []
            self._cur_shard_idx = None
            self._ep_cursor = 0
        else:
            cur_idx = int(cur_idx)
            if not 0 <= cur_idx < len(self._shard_entries):
                raise ValueError("prior replay has an invalid current shard")
            valid_eps = set(self._shard_entries[cur_idx][1])
            if any(item not in valid_eps for item in current_eps) or sorted(current_eps) != sorted(valid_eps):
                raise ValueError("prior replay current episode inventory changed across resume")
            if not 0 <= cursor <= len(current_eps):
                raise ValueError("prior replay episode cursor is invalid")
            fname, _ = self._shard_entries[cur_idx]
            shard = load_file(str(self.replay_dir / fname))
            if "input_ids" not in shard or "target_mask" not in shard:
                raise ValueError(f"prior replay shard is missing required tensors: {fname}")
            self._cur_ids = shard["input_ids"]
            self._cur_mask = shard["target_mask"]
            self._cur_eps = current_eps
            self._cur_shard_idx = cur_idx
            self._ep_cursor = cursor
        if "rng_state" not in state:
            raise ValueError("prior replay checkpoint is missing its RNG state")
        self._shard_order = shard_order
        self.rng.setstate(state["rng_state"])

    def _load_next_shard(self) -> None:
        if not self._shard_order:
            self._shard_order = list(range(len(self._shard_entries)))
            self.rng.shuffle(self._shard_order)
        idx = self._shard_order.pop()
        fname, eps = self._shard_entries[idx]
        d = load_file(str(self.replay_dir / fname))
        self._cur_ids = d["input_ids"]
        self._cur_mask = d["target_mask"]
        self._cur_shard_idx = idx
        self._cur_eps = list(eps)
        self.rng.shuffle(self._cur_eps)
        self._ep_cursor = 0

    def next_batch(self, dev: torch.device, seq_len: int | None = None):
        target_len = int(seq_len) if seq_len is not None else self.seq_len
        while True:
            ep_ids: list[torch.Tensor] = []
            ep_masks: list[torch.Tensor] = []
            lengths: list[int] = []
            total = 0
            while total < target_len:
                if self._cur_ids is None or self._ep_cursor >= len(self._cur_eps):
                    self._load_next_shard()
                off, ln = self._cur_eps[self._ep_cursor]
                if ln > target_len:
                    self._ep_cursor += 1
                    continue
                if lengths and total + ln > target_len:
                    break
                self._ep_cursor += 1
                assert self._cur_ids is not None and self._cur_mask is not None
                ep_ids.append(self._cur_ids[off : off + ln])
                ep_masks.append(self._cur_mask[off : off + ln])
                lengths.append(ln)
                total += ln
                if total >= int(target_len * 0.88):
                    break

            if not lengths:
                continue
            flat_ids = torch.cat(ep_ids, dim=0).to(dtype=torch.long)
            flat_mask = torch.cat(ep_masks, dim=0).to(dtype=torch.bool)
            cu = [0]
            for ln in lengths:
                cu.append(cu[-1] + ln)
            pred_mask, targets = _extract_episode_targets(flat_ids, flat_mask, cu)
            if targets.numel() == 0:
                continue
            if dev.type == "cuda":
                inp_gpu = flat_ids.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
                pred_gpu = pred_mask.pin_memory().to(dev, dtype=torch.bool, non_blocking=True)
                tgt_gpu = targets.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
            else:
                inp_gpu = flat_ids.to(dev, dtype=torch.long)
                pred_gpu = pred_mask.to(dev, dtype=torch.bool)
                tgt_gpu = targets.to(dev, dtype=torch.long)
            packed_b = build_packed_metadata(lengths, dev)
            schedule_b = build_sweep2_schedule(
                packed_b, pred_gpu, target_mask_cpu=pred_mask.numpy()
            )
            return inp_gpu, packed_b, schedule_b, tgt_gpu


class OldPTReplayStream:
    """Memory-mapped random-shard stream over general pretraining shards."""

    def __init__(
        self,
        shards_dir: Path,
        seq_len: int = 8192,
        seed: int = 20261215,
        start_shard: int = 15,
        end_shard: int = 26,
    ) -> None:
        manifest = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
        all_paths = [shards_dir / s["file"] for s in manifest["train_shards"]]
        sliced = all_paths[start_shard : end_shard + 1]
        self.paths = sliced if sliced else all_paths
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.rng = random.Random(seed + 2026)
        self._mmaps = [np.memmap(p, dtype=np.uint32, mode="r") for p in self.paths]

    def state_dict(self) -> dict[str, Any]:
        return {
            "paths": [
                (
                    str(path.resolve()), int(len(mm)), int(path.stat().st_size),
                    int(path.stat().st_mtime_ns), int(path.stat().st_ino),
                )
                for path, mm in zip(self.paths, self._mmaps, strict=True)
            ],
            "seq_len": self.seq_len,
            "seed": self.seed,
            "rng_state": self.rng.getstate(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        expected = [
            (
                str(path.resolve()), int(len(mm)), int(path.stat().st_size),
                int(path.stat().st_mtime_ns), int(path.stat().st_ino),
            )
            for path, mm in zip(self.paths, self._mmaps, strict=True)
        ]
        if state.get("paths") != expected or int(state.get("seq_len", -1)) != self.seq_len:
            raise ValueError("old PT replay inventory or sequence length changed across resume")
        if int(state.get("seed", -1)) != self.seed:
            raise ValueError("old PT replay seed changed across resume")
        if "rng_state" not in state:
            raise ValueError("old PT replay checkpoint is missing its RNG state")
        self.rng.setstate(state["rng_state"])

    def next_chunk(self, seq_len: int | None = None) -> np.ndarray:
        need = int(seq_len or self.seq_len) + 1
        mm = self.rng.choice(self._mmaps)
        max_off = max(0, len(mm) - need)
        off = self.rng.randint(0, max_off)
        return np.array(mm[off : off + need], dtype=np.int64)


class SFTv3ReplayStream:
    """Zero-RAM-bloat multi-bucket stream over SFT v3 (`b_2k`, `b_8k`, `b_32k`, `b_long`)
    with strict assistant-only loss masking and zero truncation across `8K..64K` steps.
    """

    def __init__(
        self,
        sft_dir: Path,
        tokenizer_dir: Path,
        seed: int = 20261215,
        *,
        enable_targeted_mix: bool = True,
        replay_filter: GeneralReplayFilter | None = None,
    ) -> None:
        from transformers import AutoTokenizer

        self.sft_dir = Path(sft_dir)
        self.replay_filter = replay_filter
        self.rows_skipped = 0
        self.failed_turns_masked = 0
        self.short_dialogue_rows_skipped = 0
        self.rng = random.Random(seed + 9001)
        self.seed = int(seed)
        self.enable_targeted_mix = bool(enable_targeted_mix)
        self.tok = AutoTokenizer.from_pretrained(
            str(tokenizer_dir), trust_remote_code=True, local_files_only=True
        )
        self._handles: dict[str, tuple[object, int, tuple[int, int, int]]] = {}
        for bname in ("train_b_2k.jsonl", "train_b_8k.jsonl", "train_b_32k.jsonl", "train_b_long.jsonl"):
            p = self.sft_dir / bname
            if p.is_file() and p.stat().st_size > 0:
                stat = p.stat()
                self._handles[bname] = (
                    p.open("rb"), int(stat.st_size),
                    (int(stat.st_size), int(stat.st_mtime_ns), int(stat.st_ino)),
                )
        if not self._handles:
            raise FileNotFoundError(f"No SFT v3 bucket files found in {self.sft_dir}")
        self._aux_rng = random.Random(self.seed + 7919)
        self._control_cursor = 0
        self._control_order = list(range(1024))
        self._aux_rng.shuffle(self._control_order)
        self._short_dialogues: Any = None
        self._short_dialogues_loaded = False

    def state_dict(self) -> dict[str, Any]:
        inventory = {
            name: {
                "path": str((self.sft_dir / name).resolve()),
                "fingerprint": fingerprint,
            }
            for name, (_fh, _size, fingerprint) in self._handles.items()
        }
        state = {
            "inventory": inventory,
            "seed": self.seed,
            "rng_state": self.rng.getstate(),
            "aux_rng_state": self._aux_rng.getstate(),
            "control_order": list(self._control_order),
            "control_cursor": self._control_cursor,
            "enable_targeted_mix": self.enable_targeted_mix,
        }
        if self.replay_filter is not None:
            state["general_replay_filter_sha256"] = self.replay_filter.content_sha256
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        _check_replay_filter(state, self.replay_filter)
        if "general_replay_filter_sha256" in state and (
            type(state.get("seed")) is not int or "aux_rng_state" not in state
            or type(state.get("control_cursor")) is not int or not isinstance(state.get("control_order"), list)
            or any(type(seed) is not int or seed < 0 for seed in state["control_order"])
            or type(state.get("enable_targeted_mix")) is not bool
        ):
            raise ValueError("invalid filtered SFT replay control state")
        inventory = {
            name: {
                "path": str((self.sft_dir / name).resolve()),
                "fingerprint": fingerprint,
            }
            for name, (_fh, _size, fingerprint) in self._handles.items()
        }
        if state.get("inventory") != inventory:
            raise ValueError("SFT v3 replay files changed across resume")
        if int(state.get("seed", -1)) != self.seed:
            raise ValueError("SFT v3 replay seed changed across resume")
        if "rng_state" not in state:
            raise ValueError("SFT v3 replay checkpoint is missing its RNG state")
        if state.get("enable_targeted_mix", self.enable_targeted_mix) != self.enable_targeted_mix:
            raise ValueError("SFT v3 replay mixture changed across resume")
        if "aux_rng_state" in state:
            order = list(state["control_order"])
            cursor = int(state["control_cursor"])
            if len(order) != 1024 or len(set(order)) != 1024 or not 0 <= cursor <= len(order):
                raise ValueError("invalid SFT v3 control replay state")
            if self.replay_filter is not None and (
                any(type(seed) is not int or seed < 0 for seed in order)
                or min(order) % len(order) or max(order) - min(order) != len(order) - 1
            ):
                raise ValueError("invalid SFT v3 control replay block")
            self.rng.setstate(state["rng_state"])
            self._aux_rng.setstate(state["aux_rng_state"])
            self._control_cursor = cursor
            self._control_order = order
            return
        # Older checkpoints saved only the ordinary JSONL sampler.
        self.rng.setstate(state["rng_state"])
        derived_seed = int(self.rng.getstate()[1][0]) ^ (self.seed + 7919)
        self._aux_rng = random.Random(derived_seed)
        self._control_cursor = 0
        self._control_order = list(range(1024))
        self._aux_rng.shuffle(self._control_order)

    def _get_short_dialogues(self) -> Any:
        if not self._short_dialogues_loaded:
            try:
                from src.rl_v3.short_dialogues import ShortDialogues

                self._short_dialogues = ShortDialogues(self.sft_dir, self.tok, replay_filter=self.replay_filter)
                self.short_dialogue_rows_skipped = self._short_dialogues.rows_skipped
            except Exception:
                if self.replay_filter is not None:
                    raise
                self._short_dialogues = None
            self._short_dialogues_loaded = True
        return self._short_dialogues

    def _sample_control_episode(self, max_len: int) -> tuple[list[int], list[bool]] | None:
        from src.rl_v3.control_examples import control_messages

        for _ in range(4):
            if self._control_cursor >= len(self._control_order):
                base = max(self._control_order) + 1
                self._control_order = list(range(base, base + 1024))
                self._aux_rng.shuffle(self._control_order)
                self._control_cursor = 0
            seed_val = self._control_order[self._control_cursor]
            self._control_cursor += 1
            try:
                msgs = control_messages(seed_val)
                ep = encode_assistant_only_episode(self.tok, msgs, forbid_explicit_cot=True)
            except (OSError, subprocess.TimeoutExpired, RuntimeError, ValueError):
                continue
            if 2 <= len(ep.input_ids) <= max_len and any(ep.target_mask):
                return list(ep.input_ids), list(ep.target_mask)
        return None

    def _sample_short_dialogue_episode(self, max_len: int) -> tuple[list[int], list[bool]] | None:
        sd = self._get_short_dialogues()
        if sd is None:
            return None
        for _ in range(4):
            msgs = sd.messages(self._aux_rng.randrange(1, 10_000_000))
            if not msgs:
                return None
            try:
                ep = encode_assistant_only_episode(self.tok, msgs, forbid_explicit_cot=True)
            except ValueError:
                continue
            if 2 <= len(ep.input_ids) <= max_len and any(ep.target_mask):
                return list(ep.input_ids), list(ep.target_mask)
        return None

    def _sample_ood_warmup_episode(self, max_len: int) -> tuple[list[int], list[bool]] | None:
        from src.agentic_rl import (
            generate_protocol_warmup_episode,
            render_harness_system_prompt,
            sample_harness_spec,
        )

        for _ in range(4):
            spec = sample_harness_spec(self._aux_rng, curriculum="uniform")
            ep_seed = self._aux_rng.randrange(1, 10_000_000)
            raw = generate_protocol_warmup_episode(ep_seed, spec, kb=None)
            msgs: list[dict[str, Any]] = [
                {"role": "system", "content": render_harness_system_prompt(spec)},
                {"role": "user", "content": str(raw["prompt"])},
            ]
            turns = list(raw["turns"])
            has_retry = bool(raw.get("has_error_recovery"))
            retry_idx = next(
                (
                    idx
                    for idx, (_act, kind, _obs) in enumerate(turns[:-1])
                    if has_retry and kind == "Sandbox Output"
                ),
                -1,
            )
            for idx, (act_txt, kind, obs_txt) in enumerate(turns):
                msgs.append(
                    {
                        "role": "assistant",
                        "content": str(act_txt),
                        "loss": idx != retry_idx,
                    }
                )
                if kind is not None and obs_txt is not None:
                    msgs.append({"role": "tool", "content": f"[{kind}]\n{obs_txt}"})
            try:
                ep = encode_assistant_only_episode(self.tok, msgs, forbid_explicit_cot=True)
            except ValueError:
                continue
            if 2 <= len(ep.input_ids) <= max_len and any(ep.target_mask):
                return list(ep.input_ids), list(ep.target_mask)
        return None

    def _sample_targeted_episode(self, max_len: int) -> tuple[list[int], list[bool]] | None:
        if not self.enable_targeted_mix or max_len < 256:
            return None
        draw = self._aux_rng.random()
        if draw < 0.45:
            return self._sample_control_episode(max_len)
        if draw < 0.75:
            return self._sample_ood_warmup_episode(max_len)
        return self._sample_short_dialogue_episode(max_len)

    def _sample_from_candidates(
        self, bucket_names: tuple[str, ...], max_len: int, max_tries: int = 40
    ) -> tuple[list[int], list[bool]] | None:
        avail = [b for b in bucket_names if b in self._handles]
        if not avail:
            avail = list(self._handles.keys())
        for _ in range(max_tries):
            bname = self.rng.choice(avail)
            fh, fsize, _fingerprint = self._handles[bname]
            pos = self.rng.randint(0, max(0, fsize - 2))
            fh.seek(pos)
            if pos > 0:
                fh.readline()
            raw = fh.readline()
            if not raw:
                fh.seek(0)
                raw = fh.readline()
            # Use the actual row start, including the EOF wrap to byte zero.
            masked_turns = ()
            if self.replay_filter is not None:
                offset = fh.tell() - len(raw)
                if self.replay_filter.exclude_sft(bname, offset):
                    self.rows_skipped += 1
                    continue
                masked_turns = self.replay_filter.masked_turns(bname, offset)
            if not raw or len(raw) > max_len * 28:
                continue
            try:
                rec = json.loads(raw.decode("utf-8", errors="replace"))
                msgs = rec.get("messages") or []
                for index in masked_turns:
                    msgs[index]["loss"] = False
                ep = encode_assistant_only_episode(
                    self.tok, msgs, tools=rec.get("tools"), forbid_explicit_cot=True
                )
            except Exception:
                if self.replay_filter is not None:
                    raise
                continue
            ln = len(ep.input_ids)
            if 2 <= ln <= max_len and any(ep.target_mask):
                self.failed_turns_masked += len(masked_turns)
                return ep.input_ids, ep.target_mask
        return None

    def next_batch(self, dev: torch.device, seq_len: int = 8192):
        target_len = int(seq_len)
        if target_len >= 65536:
            primary_tier = ("train_b_long.jsonl", "train_b_32k.jsonl")
        elif target_len >= 16384:
            primary_tier = ("train_b_32k.jsonl", "train_b_8k.jsonl")
        else:
            primary_tier = ("train_b_2k.jsonl", "train_b_8k.jsonl")
        short_tier = ("train_b_2k.jsonl", "train_b_8k.jsonl")

        while True:
            ep_ids: list[torch.Tensor] = []
            ep_masks: list[torch.Tensor] = []
            lengths: list[int] = []
            total = 0

            first = self._sample_from_candidates(primary_tier, target_len, max_tries=48)
            if first is None:
                first = self._sample_from_candidates(short_tier, target_len, max_tries=48)
            if first is None:
                raise RuntimeError(f"Failed to sample a valid SFT v3 episode <= {target_len}")
            ep_ids.append(torch.tensor(first[0], dtype=torch.long))
            ep_masks.append(torch.tensor(first[1], dtype=torch.bool))
            lengths.append(len(first[0]))
            total += len(first[0])

            while target_len - total >= 384 and total < int(target_len * 0.90):
                rem = target_len - total
                nxt = None
                if self.enable_targeted_mix and self._aux_rng.random() < 0.50:
                    nxt = self._sample_targeted_episode(rem)
                if nxt is None:
                    tier = primary_tier if rem > 8192 else short_tier
                    nxt = self._sample_from_candidates(tier, rem, max_tries=16)
                if nxt is None:
                    break
                ep_ids.append(torch.tensor(nxt[0], dtype=torch.long))
                ep_masks.append(torch.tensor(nxt[1], dtype=torch.bool))
                lengths.append(len(nxt[0]))
                total += len(nxt[0])

            flat_ids = torch.cat(ep_ids, dim=0)
            flat_mask = torch.cat(ep_masks, dim=0)
            cu = [0]
            for ln in lengths:
                cu.append(cu[-1] + ln)
            pred_mask, targets = _extract_episode_targets(flat_ids, flat_mask, cu)
            if targets.numel() == 0:
                continue
            if dev.type == "cuda":
                inp_gpu = flat_ids.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
                pred_gpu = pred_mask.pin_memory().to(dev, dtype=torch.bool, non_blocking=True)
                tgt_gpu = targets.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
            else:
                inp_gpu = flat_ids.to(dev, dtype=torch.long)
                pred_gpu = pred_mask.to(dev, dtype=torch.bool)
                tgt_gpu = targets.to(dev, dtype=torch.long)
            packed_b = build_packed_metadata(lengths, dev)
            schedule_b = build_sweep2_schedule(
                packed_b, pred_gpu, target_mask_cpu=pred_mask.numpy()
            )
            return inp_gpu, packed_b, schedule_b, tgt_gpu


def build_eos_isolated_pt_batch(
    inp_1d: torch.Tensor, eos_id: int, dev: torch.device
) -> tuple[PackedBatch, torch.Tensor]:
    """Split a PT token chunk at `eos_id` boundaries so GDN/Attention/MemoryCell never bleed across documents,
    and mask `eos_id -> next_doc_first_token` phantom cross-document CE loss.
    """
    seq_len = int(inp_1d.numel())
    eos_pos = torch.nonzero(inp_1d == int(eos_id), as_tuple=False).flatten().tolist()
    lengths: list[int] = []
    prev = 0
    for pos in eos_pos:
        end = int(pos) + 1
        if end > prev:
            lengths.append(end - prev)
            prev = end
    if prev < seq_len:
        lengths.append(seq_len - prev)
    if not lengths:
        lengths = [seq_len]
    packed = build_packed_metadata(lengths, dev)
    return packed, inp_1d != int(eos_id)

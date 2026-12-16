# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stage-1 Frontier CPT with ATSA-RMS + Trajectory-Bank Variable-K + Zero-Truncation Multi-Length Bucketing."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torchao.optim import AdamW8bit

from src.core.blocks import PackedBatch, build_packed_metadata
from src.core.ce_loss import build_sweep2_schedule, sharded_tied_ce_loss
from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.omni_core import OmniLanguageEngine
from src.omni_data import _extract_episode_targets
from src.omni_optimizer import bind_adamw8bit
from src.sft_loss_mask import encode_assistant_only_episode

DEFAULT_INIT_CKPT = Path("/data/turing-language-lab/omni-modal/parents/stage4b-agentic-v2-cov")
DEFAULT_SHARDS_DIR = Path("/data/turing-language-lab/omni-modal/master-corpus-v1/pt_cpt_core_fp")
DEFAULT_REPLAY_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-2")
DEFAULT_OUT_DIR = Path("/data/turing-language-lab/omni-modal/frontier-cpt-var-k")
DEFAULT_EOS_ID = 248044
DEFAULT_SEQ_SCHEDULE = "8192,8192,8192,16384,8192,32768,8192,16384,8192,65536"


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
    inp_gpu = flat_ids.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
    pred_gpu = pred_mask.pin_memory().to(dev, dtype=torch.bool, non_blocking=True)
    tgt_gpu = targets.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
    packed_b = build_packed_metadata(lengths, dev)
    schedule_b = build_sweep2_schedule(packed_b, pred_gpu)
    return inp_gpu, packed_b, schedule_b, tgt_gpu


class ShardTokenStream:
    """Memory-mapped uint32 shard stream with zero host-RAM bloat (legacy fixed-window fallback)."""

    def __init__(self, shards_dir: Path, split: str = "train", seq_len: int = 8192) -> None:
        manifest = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
        self.seq_len = int(seq_len)
        if split == "val":
            self.paths = [shards_dir / manifest["val_shard"]["file"]]
        else:
            self.paths = [shards_dir / s["file"] for s in manifest["train_shards"]]
        self._shard_i = 0
        self._offset = 0
        self._shard_lens = [int(np.memmap(p, dtype=np.uint32, mode="r").size) for p in self.paths]
        self._total_tokens = max(1, sum(self._shard_lens))
        self._mmap = np.memmap(self.paths[0], dtype=np.uint32, mode="r")

    def fast_forward(self, skip_chunks: int) -> None:
        """O(1) arithmetic fast-forward across memory-mapped shards (zero array allocations)."""
        if skip_chunks <= 0:
            return
        tok_skip = (int(skip_chunks) * (self.seq_len + 1)) % self._total_tokens
        rem = tok_skip
        for idx, slen in enumerate(self._shard_lens):
            if rem < slen:
                self._shard_i = idx
                self._offset = rem
                self._mmap = np.memmap(self.paths[idx], dtype=np.uint32, mode="r")
                return
            rem -= slen

    def next_chunk(self, seq_len: int | None = None) -> np.ndarray:
        need = int(seq_len or self.seq_len) + 1
        out = np.empty(need, dtype=np.int64)
        filled = 0
        while filled < need:
            avail = len(self._mmap) - self._offset
            take = min(need - filled, avail)
            if take > 0:
                out[filled : filled + take] = self._mmap[self._offset : self._offset + take]
                self._offset += take
                filled += take
            if filled < need:
                self._shard_i = (self._shard_i + 1) % len(self.paths)
                self._offset = 0
                self._mmap = np.memmap(self.paths[self._shard_i], dtype=np.uint32, mode="r")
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
        self.eos_id = int(eos_id)
        self.rng = random.Random(seed + 4242)
        self._mmaps = [np.memmap(p, dtype=np.uint32, mode="r") for p in self.paths]
        shard_lens = [int(mm.size) for mm in self._mmaps]
        total_tokens = max(1, sum(shard_lens))

        rem = int(skip_tokens) % total_tokens if skip_tokens > 0 else 0
        start_sh, start_off = 0, 0
        for idx, slen in enumerate(shard_lens):
            if rem < slen:
                start_sh, start_off = idx, rem
                break
            rem -= slen
        self.resume_shard = start_sh
        self.resume_offset = start_off

        raw_buckets: dict[int, list[tuple[int, int, int]]] = {k: [] for k in self.BUCKET_KEYS}
        scan_order = list(range(start_sh, len(self.paths)))
        if not scan_order:
            scan_order = list(range(len(self.paths)))
        self._scan_shards_into_buckets(scan_order, start_sh, start_off, raw_buckets)
        # Fallback to full corpus if skip_tokens landed at the very end
        if sum(len(v) for v in raw_buckets.values()) == 0:
            self._scan_shards_into_buckets(list(range(len(self.paths))), 0, 0, raw_buckets)

        self.buckets: dict[int, list[tuple[int, int, int]]] = {}
        self.cursors: dict[int, int] = {}
        for k in self.BUCKET_KEYS:
            ordered = self._order_by_curriculum_bands(raw_buckets[k], num_curriculum_bands)
            self.buckets[k] = ordered
            self.cursors[k] = 0

    def _scan_shards_into_buckets(
        self,
        shard_indices: list[int],
        start_sh: int,
        start_off: int,
        out_buckets: dict[int, list[tuple[int, int, int]]],
    ) -> None:
        max_win = 65536
        for sh_i in shard_indices:
            mm = self._mmaps[sh_i]
            base_off = start_off if sh_i == start_sh else 0
            sub = mm[base_off:] if base_off > 0 else mm
            eos_rel = np.flatnonzero(sub == self.eos_id)
            prev = 0
            if base_off > 0 and eos_rel.size > 0:
                # Skip partial leading document so every document starts at token 0
                prev = int(eos_rel[0]) + 1
                eos_rel = eos_rel[1:]
            for rel_p in eos_rel:
                end_rel = int(rel_p) + 1
                ln = end_rel - prev
                abs_start = base_off + prev
                prev = end_rel
                if ln < 2:
                    continue
                if ln <= 8192:
                    out_buckets[8192].append((sh_i, abs_start, ln))
                elif ln <= 16384:
                    out_buckets[16384].append((sh_i, abs_start, ln))
                elif ln <= 32768:
                    out_buckets[32768].append((sh_i, abs_start, ln))
                elif ln <= max_win:
                    out_buckets[65536].append((sh_i, abs_start, ln))
                else:
                    # Segment >64K monographs into contiguous 64K windows
                    pos = 0
                    while pos + 2 <= ln:
                        wlen = min(max_win, ln - pos)
                        if wlen >= 256 or pos == 0:
                            out_buckets[65536].append((sh_i, abs_start + pos, wlen))
                        pos += max_win

    def _order_by_curriculum_bands(
        self, items: list[tuple[int, int, int]], num_bands: int
    ) -> list[tuple[int, int, int]]:
        """Sort ascending by document length into `num_bands` difficulty tiers, shuffling within each band
        so shorter/cleaner derivations precede deeper ones while mixing all formal/math/FP domains.
        """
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
        cur = self.cursors[bkey]
        for off in range(min(lookahead, n)):
            idx = (cur + off) % n
            sh_i, start, ln = arr_list[idx]
            if ln <= max_tokens:
                if off > 0:
                    arr_list[cur % n], arr_list[idx] = arr_list[idx], arr_list[cur % n]
                self.cursors[bkey] = (cur + 1) % n
                return np.asarray(self._mmaps[sh_i][start : start + ln], dtype=np.int64)
        return None

    def next_batch(self, dev: torch.device, seq_len: int):
        target_len = int(seq_len)
        primary_key = 8192
        for k in self.BUCKET_KEYS:
            if target_len <= k:
                primary_key = k
                break
            primary_key = k

        docs: list[np.ndarray] = []
        total = 0

        # 1. Pack intact primary-bucket documents without splitting any document
        while total < target_len:
            rem = target_len - total
            cand = self._pop_fitting(primary_key, rem, lookahead=(4 if docs else 32))
            if cand is None:
                break
            docs.append(cand)
            total += int(cand.size)
            if total >= int(target_len * 0.94):
                break

        # 2. Fill remaining tail slack with intact shorter documents (`<= rem`) for ~98-100% density
        for fallback_key in (16384, 8192):
            if fallback_key > target_len:
                continue
            while target_len - total >= 256:
                rem = target_len - total
                cand = self._pop_fitting(fallback_key, rem, lookahead=24)
                if cand is None:
                    break
                docs.append(cand)
                total += int(cand.size)

        if not docs:
            # Ultimate fallback if target_len < smallest item
            cand = self._pop_fitting(8192, max(target_len, 8192), lookahead=64)
            if cand is None:
                raise RuntimeError("BucketedDocumentStream contains zero valid documents")
            docs.append(cand[:target_len])

        return _pack_pt_docs_to_gpu(docs, dev)


class AnchorPaperStream:
    """EOS-aligned cyclic stream over a packed anchor shard."""

    def __init__(
        self, bin_path: Path, *, eos_id: int = DEFAULT_EOS_ID, seed: int = 20261215
    ) -> None:
        self.path = bin_path
        self.eos_id = int(eos_id)
        self.rng = random.Random(seed + 1337)
        self._mmap = np.memmap(bin_path, dtype=np.uint32, mode="r")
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
            self._papers.append((0, int(self._mmap.size)))
        self.rng.shuffle(self._papers)
        self._paper_idx = 0
        self._within_off = 0

    def next_batch(self, dev: torch.device, seq_len: int):
        target_len = int(seq_len)
        docs: list[np.ndarray] = []
        total = 0
        while total < target_len:
            rem = target_len - total
            if rem < 512 and docs:
                break
            p_start, p_len = self._papers[self._paper_idx]
            avail = p_len - self._within_off
            if avail <= rem:
                docs.append(
                    np.asarray(
                        self._mmap[p_start + self._within_off : p_start + p_len], dtype=np.int64
                    )
                )
                total += avail
                self._within_off = 0
                self._paper_idx = (self._paper_idx + 1) % len(self._papers)
                if self._paper_idx == 0:
                    self.rng.shuffle(self._papers)
            else:
                if docs and rem < int(target_len * 0.5):
                    # Keep rest of batch clean rather than chopping a tiny sliver of the next paper
                    break
                take = rem
                docs.append(
                    np.asarray(
                        self._mmap[p_start + self._within_off : p_start + self._within_off + take],
                        dtype=np.int64,
                    )
                )
                total += take
                self._within_off += take
                if p_len - self._within_off < 256:
                    self._within_off = 0
                    self._paper_idx = (self._paper_idx + 1) % len(self._papers)
                break
        return _pack_pt_docs_to_gpu(docs, dev)


class PriorReplayStream:
    """Streams masked text-only packed episodes from prior Phase-2 shards for anti-forgetting.

    Preserves exact per-episode `cu_seqlens` boundaries and `target_mask` so SFT replay
    episodes compute loss ONLY on model-generated assistant tokens.
    """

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
        self._shard_order: list[int] = []
        self._cur_ids: torch.Tensor | None = None
        self._cur_mask: torch.Tensor | None = None
        self._cur_eps: list[tuple[int, int]] = []
        self._ep_cursor = 0

    def _load_next_shard(self) -> None:
        if not self._shard_order:
            self._shard_order = list(range(len(self._shard_entries)))
            self.rng.shuffle(self._shard_order)
        idx = self._shard_order.pop()
        fname, eps = self._shard_entries[idx]
        d = load_file(str(self.replay_dir / fname))
        self._cur_ids = d["input_ids"]
        self._cur_mask = d["target_mask"]
        self._cur_eps = list(eps)
        self.rng.shuffle(self._cur_eps)
        self._ep_cursor = 0

    def next_batch(self, dev: torch.device, seq_len: int | None = None):
        """Pack text-only episodes up to `seq_len` preserving exact episode boundaries and `target_mask`."""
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
            inp_gpu = flat_ids.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
            pred_gpu = pred_mask.pin_memory().to(dev, dtype=torch.bool, non_blocking=True)
            tgt_gpu = targets.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
            packed_b = build_packed_metadata(lengths, dev)
            schedule_b = build_sweep2_schedule(packed_b, pred_gpu)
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
        self.rng = random.Random(seed + 2026)
        self._mmaps = [np.memmap(p, dtype=np.uint32, mode="r") for p in self.paths]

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
    ) -> None:
        from transformers import AutoTokenizer

        self.sft_dir = Path(sft_dir)
        self.rng = random.Random(seed + 9001)
        self.tok = AutoTokenizer.from_pretrained(
            str(tokenizer_dir), trust_remote_code=True, local_files_only=True
        )
        self._handles: dict[str, tuple[object, int]] = {}
        for bname in ("train_b_2k.jsonl", "train_b_8k.jsonl", "train_b_32k.jsonl", "train_b_long.jsonl"):
            p = self.sft_dir / bname
            if p.is_file() and p.stat().st_size > 0:
                self._handles[bname] = (p.open("rb"), p.stat().st_size)
        if not self._handles:
            raise FileNotFoundError(f"No SFT v3 bucket files found in {self.sft_dir}")

    def _sample_from_candidates(
        self, bucket_names: tuple[str, ...], max_len: int, max_tries: int = 40
    ) -> tuple[list[int], list[bool]] | None:
        avail = [b for b in bucket_names if b in self._handles]
        if not avail:
            avail = list(self._handles.keys())
        for _ in range(max_tries):
            bname = self.rng.choice(avail)
            fh, fsize = self._handles[bname]
            pos = self.rng.randint(0, max(0, fsize - 2))
            fh.seek(pos)
            if pos > 0:
                fh.readline()
            raw = fh.readline()
            if not raw:
                fh.seek(0)
                raw = fh.readline()
            if not raw or len(raw) > max_len * 28:
                # Fast byte pre-filter before tokenizing ultra-long >64K lines
                continue
            try:
                rec = json.loads(raw.decode("utf-8", errors="replace"))
                msgs = rec.get("messages") or []
                ep = encode_assistant_only_episode(self.tok, msgs, forbid_explicit_cot=True)
            except Exception:
                continue
            ln = len(ep.input_ids)
            if 2 <= ln <= max_len and any(ep.target_mask):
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

            # 1. Sample primary length-matched intact trajectory
            first = self._sample_from_candidates(primary_tier, target_len, max_tries=48)
            if first is None:
                first = self._sample_from_candidates(short_tier, target_len, max_tries=48)
            if first is None:
                raise RuntimeError(f"Failed to sample a valid SFT v3 episode <= {target_len}")
            ep_ids.append(torch.tensor(first[0], dtype=torch.long))
            ep_masks.append(torch.tensor(first[1], dtype=torch.bool))
            lengths.append(len(first[0]))
            total += len(first[0])

            # 2. Pack remaining space with intact episodes (`<= rem`, zero truncation)
            while target_len - total >= 384 and total < int(target_len * 0.90):
                rem = target_len - total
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
            inp_gpu = flat_ids.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
            pred_gpu = pred_mask.pin_memory().to(dev, dtype=torch.bool, non_blocking=True)
            tgt_gpu = targets.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
            packed_b = build_packed_metadata(lengths, dev)
            schedule_b = build_sweep2_schedule(packed_b, pred_gpu)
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
    pred_mask = inp_1d != int(eos_id)
    if not bool(pred_mask.any().item()):
        pred_mask = torch.ones(seq_len, device=dev, dtype=torch.bool)
    return packed, pred_mask


@torch.no_grad()
def evaluate_val_multi_k(
    engine: OmniLanguageEngine,
    fixed_val_chunks: list[np.ndarray],
    dev: torch.device,
    *,
    ks: tuple[int, ...] = (1, 2, 4),
    eos_id: int = DEFAULT_EOS_ID,
) -> dict[str, float]:
    """Evaluate fixed 8K validation chunks on the exact unchunked path for apples-to-apples comparison."""
    prev_long = engine.long_context_chunking
    prev_grp = engine.source_checkpoint_group
    engine.configure_long_context_chunking(False, source_checkpoint_group=prev_grp)
    engine.eval()
    results: dict[str, float] = {}
    try:
        for k in ks:
            engine.sweep2_num_loops = k
            engine.sweep2_early_stop_eps = 0.0
            losses = []
            for arr in fixed_val_chunks:
                inp = torch.from_numpy(arr[:-1]).to(dev, dtype=torch.long)
                tgt = torch.from_numpy(arr[1:]).to(dev, dtype=torch.long)
                packed, pred_mask = build_eos_isolated_pt_batch(inp, eos_id, dev)
                schedule = build_sweep2_schedule(packed, pred_mask)
                h = engine.forward_packed(packed, schedule, input_ids=inp)
                loss, _ = sharded_tied_ce_loss(
                    h[schedule.loss_subindices], tgt[pred_mask], engine.core.embed_tokens.weight
                )
                losses.append(float(loss.item()))
            mean_loss = sum(losses) / max(len(losses), 1)
            results[f"val_loss_k{k}"] = round(mean_loss, 5)
            results[f"val_ppl_k{k}"] = round(math.exp(min(mean_loss, 20.0)), 3)
    finally:
        engine.configure_long_context_chunking(prev_long, source_checkpoint_group=prev_grp)
        engine.train()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage-1 Frontier CPT with ATSA-RMS + Trajectory-Bank Variable-K + Multi-Length Bucketing."
    )
    parser.add_argument("--init-checkpoint", type=Path, default=DEFAULT_INIT_CKPT)
    parser.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS_DIR)
    parser.add_argument("--anchor-bin", type=Path, default=None)
    parser.add_argument("--anchor-ratio", type=float, default=0.0)
    parser.add_argument("--replay-dir", type=Path, default=DEFAULT_REPLAY_DIR)
    parser.add_argument("--replay-ratio", type=float, default=0.10)
    parser.add_argument("--old-pt-dir", type=Path, default=None)
    parser.add_argument("--old-pt-ratio", type=float, default=0.0)
    parser.add_argument("--sft-v3-dir", type=Path, default=None)
    parser.add_argument("--sft-v3-ratio", type=float, default=0.0)
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "models" / "qwen3.5-0.8b-base",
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
    parser.add_argument(
        "--seq-schedule",
        type=str,
        default=DEFAULT_SEQ_SCHEDULE,
        help="Comma-separated per-step sequence length cycle (constant tokens/step = seq_len * grad_accum).",
    )
    parser.add_argument(
        "--disable-length-bucketing",
        action="store_true",
        help="Fallback to legacy fixed-window ShardTokenStream instead of EOS-intact BucketedDocumentStream.",
    )
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--stream-offset-steps", type=int, default=-1)
    parser.add_argument("--rewarmup-steps", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--mem-lr", type=float, default=3.0e-4)
    parser.add_argument("--proc-lr", type=float, default=3.0e-5)
    parser.add_argument("--min-lr", type=float, default=3.0e-6)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--bptt-loops", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda:0")
    rng = random.Random(args.seed + args.start_step)
    torch.manual_seed(args.seed + args.start_step)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    engine = OmniLanguageEngine(
        gradient_checkpointing=True, long_context_chunking=False
    ).to(device=dev, dtype=torch.bfloat16)
    engine.memory.enable_rms_gate(init_gain=0.05)
    engine.memory.to(device=dev)
    engine.sweep2_bptt_loops = args.bptt_loops
    engine.sweep2_unckpt_last_substeps = -1  # Auto uncheckpoint top-3 Pass-2 substeps at <=8K (+32% MFU)

    # Auto-attach Sweep-2 MoE if present in parent checkpoint
    manifest_p = args.init_checkpoint / "manifest.json"
    if manifest_p.exists():
        m_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
        t_keys = m_obj.get("model", {}).get("tensors", {})
        if any("sweep2_moe" in k for k in t_keys):
            engine.attach_sweep2_moe(num_experts=24, top_k=4, expert_dim=256)
            engine.sweep2_moe.to(device=dev, dtype=torch.bfloat16)
            print("Attached Sweep-2 SubstepSwiGLUMoEBank (E=24, Top-4, d_exp=256)", flush=True)

    # Attach Pass-2 loop-step conditioning + append-only trajectory bank & monotonic refinement gate
    engine.core.controller.enable_loop_step_conditioning(max_loops=8, init_anchor_alpha=0.25)
    engine.enable_loop_refinement(max_loops=8, init_bias=-2.2)

    # Load engine.* language + sweep2_moe tensors directly (skipping multimodal vision/audio/reader tensors)
    raw_state = load_file(str(args.init_checkpoint / "model.safetensors"))
    lang_state = {}
    for k, v in raw_state.items():
        if k.startswith("engine."):
            lang_state[k[len("engine.") :]] = v
        elif not k.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")):
            lang_state[k] = v
    missing, unexpected = engine.load_state_dict(lang_state, strict=False)
    engine.to(device=dev)
    promoted_fp32 = engine.promote_precision_gates_fp32()
    print(
        f"Warm-started {len(lang_state)} language+MoE tensors from {args.init_checkpoint} "
        f"(missing={len(missing)}, unexpected={len(unexpected)}, promoted_fp32_elems={promoted_fp32:,})",
        flush=True,
    )

    mem_params, proc_nodc_params, proc_wd_params, base_nodc_params, base_wd_params = [], [], [], [], []
    for name, p in engine.named_parameters():
        if not p.requires_grad:
            continue
        is_nodc = p.ndim <= 1 or p.dtype == torch.float32 or "embed_tokens" in name
        if name.startswith("memory.") or "loop_" in name:
            mem_params.append(p)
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
        {"params": mem_params, "lr": args.mem_lr, "base_lr": args.mem_lr, "weight_decay": 0.0},
        {"params": proc_nodc_params, "lr": args.proc_lr, "base_lr": args.proc_lr, "weight_decay": 0.0},
        {"params": proc_wd_params, "lr": args.proc_lr, "base_lr": args.proc_lr, "weight_decay": 0.01},
        {"params": base_nodc_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.0},
        {"params": base_wd_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.01},
    ]
    param_groups = [g for g in raw_groups if g["params"]]
    # Selective FP32 1D/gate promotion with deterministic BF16 rounding (`bf16_stochastic_round=False`)
    # prevents 1-ULP random-walk diffusion on warm-started BF16 embeddings and sparse experts.
    optimizer = bind_adamw8bit(AdamW8bit(param_groups, bf16_stochastic_round=False))

    loaded_opt_state = False
    opt_latest_path = args.out_dir / "optimizer_latest.pt"
    if args.start_step > 0 and opt_latest_path.is_file():
        try:
            opt_blob = torch.load(str(opt_latest_path), map_location="cpu", weights_only=False)
            if isinstance(opt_blob, dict) and int(opt_blob.get("step", -1)) == int(args.start_step):
                optimizer.load_state_dict(opt_blob["optimizer"])
                loaded_opt_state = True
                print(f"Restored exact AdamW8bit moments from {opt_latest_path} (step={args.start_step})", flush=True)
        except Exception as exc:
            print(f"Skipping optimizer_latest.pt ({exc}); using {args.rewarmup_steps}-step smooth re-warmup.", flush=True)

    # Stratified fixed 8K validation subset across val_000.bin (apples-to-apples across every eval)
    val_manifest = json.loads((args.shards_dir / "manifest.json").read_text(encoding="utf-8"))
    val_mmap = np.memmap(args.shards_dir / val_manifest["val_shard"]["file"], dtype=np.uint32, mode="r")
    val_total = len(val_mmap)
    n_val_chunks = 8
    val_seq_len = 8192
    stride = max(1, (val_total - val_seq_len - 1) // n_val_chunks)
    fixed_val_chunks = [
        np.array(val_mmap[i * stride : i * stride + val_seq_len + 1], dtype=np.int64)
        for i in range(n_val_chunks)
    ]

    anchor_stream = (
        AnchorPaperStream(args.anchor_bin, eos_id=args.eos_id, seed=args.seed)
        if args.anchor_bin is not None and args.anchor_ratio > 0.0 and args.anchor_bin.is_file()
        else None
    )
    replay_stream = (
        PriorReplayStream(args.replay_dir, max_ep_len=65536, seed=args.seed)
        if args.replay_ratio > 0.0 and args.replay_dir.exists()
        else None
    )
    old_pt_stream = (
        OldPTReplayStream(args.old_pt_dir, seq_len=args.seq_len, seed=args.seed)
        if args.old_pt_dir is not None and args.old_pt_ratio > 0.0 and args.old_pt_dir.is_dir()
        else None
    )
    sft_v3_stream = (
        SFTv3ReplayStream(args.sft_v3_dir, args.tokenizer_dir, seed=args.seed)
        if args.sft_v3_dir is not None and args.sft_v3_ratio > 0.0 and args.sft_v3_dir.is_dir()
        else None
    )
    p_old_sft = args.replay_ratio if replay_stream is not None else 0.0
    p_sft_v3 = args.sft_v3_ratio if sft_v3_stream is not None else 0.0
    p_old_pt = args.old_pt_ratio if old_pt_stream is not None else 0.0
    p_anchor = args.anchor_ratio if anchor_stream is not None else 0.0
    p_main = max(0.0, 1.0 - (p_old_sft + p_sft_v3 + p_old_pt + p_anchor))

    offset_steps = args.start_step if args.stream_offset_steps < 0 else args.stream_offset_steps
    skip_chunks = int(offset_steps * args.grad_accum * p_main) if offset_steps > 0 else 0
    skip_tokens = skip_chunks * (args.seq_len + 1)

    if args.disable_length_bucketing:
        bucket_stream = None
        legacy_stream = ShardTokenStream(args.shards_dir, split="train", seq_len=args.seq_len)
        if skip_chunks > 0:
            legacy_stream.fast_forward(skip_chunks)
        seq_cycle = (args.seq_len,)
    else:
        legacy_stream = None
        bucket_stream = BucketedDocumentStream(
            args.shards_dir,
            eos_id=args.eos_id,
            skip_tokens=skip_tokens,
            seed=args.seed,
        )
        seq_cycle = tuple(int(x.strip()) for x in args.seq_schedule.split(",") if x.strip())
        if not seq_cycle:
            seq_cycle = (args.seq_len,)

    step_token_budget = int(args.seq_len * args.grad_accum)
    if bucket_stream is not None:
        print(
            f"Resuming at step={args.start_step} (offset_steps={offset_steps}, resume_shard={bucket_stream.resume_shard}, "
            f"resume_off={bucket_stream.resume_offset:,}) | Zero-truncation buckets: {bucket_stream.summary_str()}",
            flush=True,
        )
    print(
        f"Schedule ready: budget={step_token_budget:,} tok/step, seq_cycle={seq_cycle}, "
        f"old_sft={p_old_sft:.3f}, sft_v3={p_sft_v3:.3f}, old_pt={p_old_pt:.3f}, anchor={p_anchor:.3f}",
        flush=True,
    )

    k_cycle = (1, 2, 2, 4)
    k_cursor = 0
    prev_step_seq_len = args.seq_len
    t0 = time.time()
    t_win = t0
    tok_win = 0
    replay_micros = 0
    sft_v3_micros = 0
    old_pt_micros = 0
    anchor_micros = 0
    total_micros = 0
    engine.train()

    for step in range(args.start_step + 1, args.max_steps + 1):
        if step <= args.warmup_steps:
            scale = step / max(args.warmup_steps, 1)
        else:
            prog = (step - args.warmup_steps) / max(args.max_steps - args.warmup_steps, 1)
            min_ratio = args.min_lr / max(args.lr, 1e-12)
            scale = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

        # Smooth optimizer re-warmup when resuming from weight-only checkpoint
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

        # During initial 8 moment-warmup steps on weight-only resume, keep <=16K before hitting 64K
        raw_seq_len = seq_cycle[(step - 1) % len(seq_cycle)]
        if (
            args.start_step > 0
            and not loaded_opt_state
            and args.rewarmup_steps > 0
            and steps_since_resume <= 8
            and raw_seq_len > 16384
        ):
            step_seq_len = 16384
        else:
            step_seq_len = raw_seq_len
        step_grad_accum = max(1, step_token_budget // step_seq_len)

        if step_seq_len != prev_step_seq_len:
            torch.cuda.empty_cache()
        prev_step_seq_len = step_seq_len

        if step_seq_len <= 8192:
            engine.configure_long_context_chunking(False, source_checkpoint_group=6)
        elif step_seq_len >= 65536:
            engine.configure_long_context_chunking(True, source_checkpoint_group=8)
        else:
            engine.configure_long_context_chunking(True, source_checkpoint_group=6)

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        k_step = 2
        step_tokens = 0

        for _ in range(step_grad_accum):
            k_step = k_cycle[k_cursor % len(k_cycle)]
            k_cursor += 1
            engine.sweep2_num_loops = k_step
            u = rng.random()
            if replay_stream is not None and u < p_old_sft:
                inp_b, packed_b, schedule_b, tgt_b = replay_stream.next_batch(dev, seq_len=step_seq_len)
                replay_micros += 1
            elif sft_v3_stream is not None and u < (p_old_sft + p_sft_v3):
                inp_b, packed_b, schedule_b, tgt_b = sft_v3_stream.next_batch(dev, seq_len=step_seq_len)
                sft_v3_micros += 1
            elif old_pt_stream is not None and u < (p_old_sft + p_sft_v3 + p_old_pt):
                arr = old_pt_stream.next_chunk(seq_len=step_seq_len)
                t_gpu = torch.from_numpy(arr).pin_memory().to(dev, dtype=torch.long, non_blocking=True)
                inp_b, tgt_all = t_gpu[:-1], t_gpu[1:]
                packed_b, pred_mask_b = build_eos_isolated_pt_batch(inp_b, args.eos_id, dev)
                schedule_b = build_sweep2_schedule(packed_b, pred_mask_b)
                tgt_b = tgt_all[pred_mask_b]
                old_pt_micros += 1
            elif anchor_stream is not None and u < (p_old_sft + p_sft_v3 + p_old_pt + p_anchor):
                inp_b, packed_b, schedule_b, tgt_b = anchor_stream.next_batch(dev, seq_len=step_seq_len)
                anchor_micros += 1
            elif bucket_stream is not None:
                inp_b, packed_b, schedule_b, tgt_b = bucket_stream.next_batch(dev, seq_len=step_seq_len)
            else:
                assert legacy_stream is not None
                arr = legacy_stream.next_chunk(seq_len=step_seq_len)
                t_gpu = torch.from_numpy(arr).pin_memory().to(dev, dtype=torch.long, non_blocking=True)
                inp_b, tgt_all = t_gpu[:-1], t_gpu[1:]
                packed_b, pred_mask_b = build_eos_isolated_pt_batch(inp_b, args.eos_id, dev)
                schedule_b = build_sweep2_schedule(packed_b, pred_mask_b)
                tgt_b = tgt_all[pred_mask_b]

            total_micros += 1
            step_tokens += int(inp_b.numel())
            h = engine.forward_packed(packed_b, schedule_b, input_ids=inp_b)
            sup_h = h if schedule_b.loss_subindices.numel() == h.shape[0] else h[schedule_b.loss_subindices]
            del h
            loss, _ = sharded_tied_ce_loss(sup_h, tgt_b, engine.core.embed_tokens.weight)
            loss = loss / float(step_grad_accum)
            del sup_h
            loss.backward()
            loss_accum += float(loss.item())
            del inp_b, packed_b, schedule_b, tgt_b, loss

        if step_seq_len >= 65536:
            # Ensure contiguous 970 MiB headroom for torchao 8-bit single_param_adam on 254M embed_tokens
            torch.cuda.empty_cache()

        torch.nn.utils.clip_grad_norm_(engine.parameters(), 1.0)
        optimizer.step()
        if engine.sweep2_moe is not None:
            engine.sweep2_moe.update_load_balance_biases()

        tok_win += step_tokens

        if step % 10 == 0 or step == args.start_step + 1:
            now = time.time()
            dt = max(now - t_win, 1e-6)
            tps = tok_win / dt
            t_win = now
            tok_win = 0
            vram_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
            mem_gain_mean = float(engine.memory.mem_gain.detach().float().abs().mean().item())
            ref_bias = getattr(engine.core.controller, "loop_refine_bias", None)
            ref_gate = (
                float(torch.sigmoid(ref_bias[:4].detach().float()).mean().item())
                if isinstance(ref_bias, torch.nn.Parameter)
                else 0.0
            )
            rep_pct = 100.0 * replay_micros / max(total_micros, 1)
            sft3_pct = 100.0 * sft_v3_micros / max(total_micros, 1)
            opt_pct = 100.0 * old_pt_micros / max(total_micros, 1)
            anc_pct = 100.0 * anchor_micros / max(total_micros, 1)
            extra = ""
            if sft_v3_stream is not None:
                extra += f" sft3={sft3_pct:.1f}%"
            if old_pt_stream is not None:
                extra += f" oldpt={opt_pct:.1f}%"
            if anchor_stream is not None:
                extra += f" anchor={anc_pct:.1f}%"
            print(
                f"step={step}/{args.max_steps} L={step_seq_len // 1024}K K={k_step} loss={loss_accum:.4f} "
                f"lr={lr_now:.2e} tok/s={tps:,.0f} vram={vram_gb:.2f}GiB "
                f"mem_gain={mem_gain_mean:.4f} ref_gate={ref_gate:.4f} replay={rep_pct:.1f}%{extra} elapsed={now-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0:
            gc.collect()
            torch.cuda.empty_cache()
            val_metrics = evaluate_val_multi_k(engine, fixed_val_chunks, dev)
            print(f"[eval step={step}] {json.dumps(val_metrics)}", flush=True)

        if step % args.save_every == 0 or step == args.max_steps:
            ckpt_dir = args.out_dir / f"step-{step:06d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            tensors = {f"engine.{k}": v.detach().cpu().contiguous() for k, v in engine.named_parameters()}
            # Preserve untouched 28 multimodal bridge tensors so exported checkpoint is 100% omni-checkpoint-v1 compatible
            bridge_path = args.omni_bridge_parent / "model.safetensors" if args.omni_bridge_parent else None
            if bridge_path is not None and bridge_path.is_file():
                for bk, bv in load_file(str(bridge_path)).items():
                    if bk.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")) and bk not in tensors:
                        tensors[bk] = bv.contiguous()
            save_file(tensors, str(ckpt_dir / "model.safetensors"))
            (ckpt_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema": CHECKPOINT_SCHEMA,
                        "step": step,
                        "bptt_loops": args.bptt_loops,
                        "seq_schedule": list(seq_cycle),
                        "shards_dir": str(args.shards_dir),
                        "anchor_bin": str(args.anchor_bin) if args.anchor_bin else None,
                        "anchor_ratio": float(p_anchor),
                        "replay_ratio": float(p_old_sft),
                        "sft_v3_ratio": float(p_sft_v3),
                        "old_pt_ratio": float(p_old_pt),
                        "model": {
                            "file": "model.safetensors",
                            "tensors": {
                                k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                                for k, v in tensors.items()
                            },
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            opt_tmp = args.out_dir / "optimizer_latest.pt.tmp"
            torch.save({"step": step, "optimizer": optimizer.state_dict()}, str(opt_tmp))
            opt_tmp.replace(opt_latest_path)
            print(f"[save] {ckpt_dir} ({len(tensors)} tensors, schema={CHECKPOINT_SCHEMA}) + optimizer_latest.pt", flush=True)


if __name__ == "__main__":
    main()

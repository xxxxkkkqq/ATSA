#!/usr/bin/env python3
# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Offline Qwen3.5 BPE pre-tokenizer, exact 2K..256K length bucketer & Easy->Hard sorter for SFT v3.

Guarantees:
  1. Encodes every conversation via `encode_assistant_only_episode` (strict assistant-only `target_mask`,
     zero `<think>`/`<thought>` tokens `248068`/`248069`).
  2. Keeps all <=256K trajectories 100% intact across 7 progressive token-length buckets:
     `b_2k`, `b_8k`, `b_16k`, `b_32k`, `b_64k`, `b_128k`, `b_256k` (+ `val`).
  3. Splits ONLY ultra-long `>256K` multi-turn trajectories strictly on complete ChatML turn boundaries
     (retaining `system` + initial `user` task prompt + 2-turn overlap context with `loss=False`,
     zero mid-turn BPE slicing).
  4. Physically sorts every train bucket in strictly ascending joint difficulty/length order
     (`Easy -> Hard`: `(difficulty_tier, token_length, num_tool_turns, num_assistant_turns)`) and writes compact
     `ids.bin` (`uint32`), `mask.bin` (`uint8`), `offsets.npy` (`int64`), `domains.npy` (`uint16`),
     `difficulty.npy` (`int64`), and `manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from transformers import AutoTokenizer
from src.sft_curriculum import (
    assign_sft_splits,
    sft_difficulty_tier,
    sft_length_stage,
)

from src.sft_loss_mask import (
    CHATML_ROLE_NORMALIZATION,
    THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
    encode_assistant_only_episode,
)

BUCKETS: tuple[tuple[str, int], ...] = (
    ("b_2k", 2048),
    ("b_8k", 8192),
    ("b_16k", 16384),
    ("b_32k", 32768),
    ("b_64k", 65536),
    ("b_128k", 131072),
    ("b_256k", 262144),
)

def compute_episode_difficulty_score(
    domain: str,
    n_tokens: int,
    sup_tokens: int,
    n_asst: int,
    n_tool: int,
) -> tuple[int, int]:
    """Compute `(tier, token_length, tool_turns, assistant_turns)` ordering.

    Tiers:
      - Tier 0: Foundational single-turn instruction, logic, PDE & concise proofs (`n_tool == 0`,
                `n_asst == 1`, `sup_tokens <= 768`, foundational/clean single-turn domains).
      - Tier 1: Multi-step mathematical derivations, disproofs, longer Lean 4 proofs & multi-turn
                tool-free reasoning (`n_tool == 0`).
      - Tier 2: Moderate multi-turn tool-assisted coding/web/SWE/science trajectories (`1 <= n_tool <= 6`).
      - Tier 3: Deep multi-turn SWE/scientific/frontier-CS/ML-posttrain trajectories (`n_tool >= 7`
                or `domain in DEEP_RESEARCH_DOMAINS`).
    """
    tier = sft_difficulty_tier(domain, sup_tokens, n_asst, n_tool)

    tool_clamped = min(max(int(n_tool), 0), 1023)
    asst_clamped = min(max(int(n_asst), 0), 1023)
    len_clamped = min(max(int(n_tokens), 0), (1 << 22) - 1)
    score = (tier << 42) | (len_clamped << 20) | (tool_clamped << 10) | asst_clamped
    return tier, int(score)


def split_ultra_long_messages_on_turn_boundaries(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    tools: Any,
    max_tokens: int,
    *,
    context_overlap_turns: int = 2,
) -> list[tuple[np.ndarray, np.ndarray, int, int]]:
    """Encode a conversation into 1+ `(ids_u32, mask_u8, n_asst, n_tool)` segments `<= max_tokens`.

    - Intact episodes `<= max_tokens` are encoded in a single pass with zero splitting.
    - Episodes `> max_tokens` are partitioned strictly at complete ChatML turn boundaries,
      preserving leading `system` + first `user` task prompt (`loss=False`) and up to
      `context_overlap_turns` preceding turns (`loss=False`), with ZERO mid-turn BPE truncation.
    """
    max_tok = int(max_tokens)
    try:
        ep = encode_assistant_only_episode(
            tokenizer,
            messages,
            tools=tools,
            forbid_explicit_cot=True,
            max_tokens=max_tok,
        )
        return [
            (
                np.asarray(ep.input_ids, dtype=np.uint32),
                np.asarray(ep.target_mask, dtype=np.uint8),
                int(ep.num_assistant_turns),
                int(ep.num_tool_turns),
            )
        ]
    except ValueError as exc:
        if "exceeds max_tokens" not in str(exc):
            return []

    norm_msgs: list[dict[str, Any]] = []
    for raw in messages:
        if not isinstance(raw, dict):
            continue
        raw_role = str(raw.get("role") or "").strip().lower()
        role = CHATML_ROLE_NORMALIZATION.get(raw_role)
        content = str(raw.get("content") or "")
        if role is None or not content:
            continue
        allow_loss = (role == "assistant") and (raw.get("loss", True) is not False)
        norm_msgs.append({"role": role, "content": content, "loss": allow_loss})

    if not norm_msgs or not any(m["loss"] for m in norm_msgs):
        return []

    turn_lens = [
        len(
            tokenizer.encode(
                f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n",
                add_special_tokens=False,
            )
        )
        + 2
        for m in norm_msgs
    ]

    prefix_end = 0
    prefix_budget_cap = int(max_tok * 0.40)
    prefix_toks = 0
    idx = 0
    while idx < len(norm_msgs) and norm_msgs[idx]["role"] == "system":
        if prefix_toks + turn_lens[idx] <= prefix_budget_cap:
            prefix_toks += turn_lens[idx]
            prefix_end = idx + 1
            idx += 1
        else:
            break
    if idx < len(norm_msgs) and norm_msgs[idx]["role"] == "user":
        if prefix_toks + turn_lens[idx] <= prefix_budget_cap:
            prefix_toks += turn_lens[idx]
            prefix_end = idx + 1

    anchor_prefix = [
        {"role": m["role"], "content": m["content"], "loss": False}
        for m in norm_msgs[:prefix_end]
    ]
    tools_toks = 0
    eff_tools = tools
    if eff_tools:
        tools_str = (
            eff_tools
            if isinstance(eff_tools, str)
            else json.dumps(list(eff_tools), ensure_ascii=False)
        )
        tools_toks = len(tokenizer.encode(tools_str, add_special_tokens=False)) + 16
        if prefix_toks + tools_toks > prefix_budget_cap:
            eff_tools = None
            tools_toks = 0

    base_prefix_toks = prefix_toks + tools_toks
    out: list[tuple[np.ndarray, np.ndarray, int, int]] = []
    cur = prefix_end
    n_turns = len(norm_msgs)

    while cur < n_turns:
        if turn_lens[cur] + base_prefix_toks > max_tok - 16:
            if norm_msgs[cur]["loss"] and turn_lens[cur] <= max_tok - 16:
                ctx_single: list[dict[str, Any]] = []
                if cur > 0 and turn_lens[cur - 1] + turn_lens[cur] <= max_tok - 16:
                    ctx_single.append(
                        {
                            "role": norm_msgs[cur - 1]["role"],
                            "content": norm_msgs[cur - 1]["content"],
                            "loss": False,
                        }
                    )
                ctx_single.append(dict(norm_msgs[cur]))
                try:
                    ep_s = encode_assistant_only_episode(
                        tokenizer,
                        ctx_single,
                        forbid_explicit_cot=True,
                        max_tokens=max_tok,
                    )
                    out.append(
                        (
                            np.asarray(ep_s.input_ids, dtype=np.uint32),
                            np.asarray(ep_s.target_mask, dtype=np.uint8),
                            int(ep_s.num_assistant_turns),
                            int(ep_s.num_tool_turns),
                        )
                    )
                except ValueError:
                    pass
            cur += 1
            continue

        overlap_msgs: list[dict[str, Any]] = []
        overlap_toks = 0
        if context_overlap_turns > 0 and cur > prefix_end:
            ov_cap = max(0, int((max_tok - base_prefix_toks) * 0.20))
            ov_start = max(prefix_end, cur - int(context_overlap_turns))
            for ov_i in reversed(range(ov_start, cur)):
                if overlap_toks + turn_lens[ov_i] <= ov_cap:
                    overlap_msgs.insert(
                        0,
                        {
                            "role": norm_msgs[ov_i]["role"],
                            "content": norm_msgs[ov_i]["content"],
                            "loss": False,
                        },
                    )
                    overlap_toks += turn_lens[ov_i]
                else:
                    break

        used_toks = base_prefix_toks + overlap_toks
        body_msgs: list[dict[str, Any]] = []
        end_cur = cur
        while end_cur < n_turns:
            t_len = turn_lens[end_cur]
            if used_toks + t_len > max_tok - 8:
                break
            body_msgs.append(dict(norm_msgs[end_cur]))
            used_toks += t_len
            end_cur += 1

        if end_cur == cur:
            cur += 1
            continue

        if any(m["loss"] for m in body_msgs):
            cand_window = anchor_prefix + overlap_msgs + body_msgs
            if cand_window and cand_window[0]["role"] == "assistant" and cur > 0:
                prev_m = norm_msgs[cur - 1]
                if used_toks + turn_lens[cur - 1] <= max_tok - 8:
                    cand_window.insert(
                        0,
                        {
                            "role": prev_m["role"],
                            "content": prev_m["content"],
                            "loss": False,
                        },
                    )
            while body_msgs:
                try:
                    ep_w = encode_assistant_only_episode(
                        tokenizer,
                        cand_window,
                        # Tool definitions are part of the non-supervised
                        # system context and must survive even when the
                        # prefix budget cannot retain a system/user anchor.
                        tools=eff_tools,
                        forbid_explicit_cot=True,
                        max_tokens=max_tok,
                    )
                    out.append(
                        (
                            np.asarray(ep_w.input_ids, dtype=np.uint32),
                            np.asarray(ep_w.target_mask, dtype=np.uint8),
                            int(ep_w.num_assistant_turns),
                            int(ep_w.num_tool_turns),
                        )
                    )
                    break
                except ValueError:
                    if len(body_msgs) <= 1:
                        break
                    body_msgs.pop()
                    end_cur -= 1
                    if not any(m["loss"] for m in body_msgs):
                        break
                    cand_window = anchor_prefix + overlap_msgs + body_msgs

        cur = max(cur + 1, end_cur)

    return out


_WORKER_TOK: Any = None
_WORKER_MAX_TOKENS: int = 262144


def _init_worker(tokenizer_dir_str: str, max_tokens: int) -> None:
    global _WORKER_TOK, _WORKER_MAX_TOKENS
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _WORKER_TOK = AutoTokenizer.from_pretrained(
        tokenizer_dir_str, local_files_only=True, trust_remote_code=True
    )
    _WORKER_MAX_TOKENS = int(max_tokens)


def _encode_line_task(
    item: tuple[int, str],
) -> tuple[int, dict[str, Any], str, list[tuple[bytes, bytes, int, int, int, int]]]:
    source_row, line = item
    try:
        rec = json.loads(line)
    except Exception:
        return (source_row, {}, "unknown", [])
    msgs = rec.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return (source_row, rec, "unknown", [])
    domain = str(rec.get("domain") or "unknown")
    eps = split_ultra_long_messages_on_turn_boundaries(
        _WORKER_TOK, msgs, rec.get("tools"), _WORKER_MAX_TOKENS
    )
    if not eps:
        return (source_row, rec, domain, [])

    encoded_segments: list[tuple[bytes, bytes, int, int, int, int]] = []
    for ids, mask, n_asst, n_tool in eps:
        if int(ids.size) < 2:
            continue
        # Double-check explicit CoT absence at raw array level
        if bool(((ids == THINK_START_TOKEN_ID) | (ids == THINK_END_TOKEN_ID)).any()):
            continue
        sup = int(mask.sum())
        if sup <= 0:
            continue
        encoded_segments.append(
            (ids.tobytes(), mask.tobytes(), int(ids.size), sup, n_asst, n_tool)
        )
    return (source_row, rec, domain, encoded_segments)


class _TmpUnsortedBucket:
    """Append-only temporary disk buffer storing unsorted episodes with tiny RAM metadata."""

    def __init__(self, out_dir: Path, name: str) -> None:
        self.name = name
        self.out_dir = out_dir
        self.tmp_ids_path = out_dir / f".tmp_{name}.ids.bin"
        self.tmp_mask_path = out_dir / f".tmp_{name}.mask.bin"
        self._f_ids = self.tmp_ids_path.open("wb")
        self._f_mask = self.tmp_mask_path.open("wb")
        self._tok_cursor = 0
        # `(tok_start, n_tokens, sup_tokens, domain_id, tier, difficulty_score, source_row, window_idx, window_count)`
        self.records: list[tuple[int, int, int, int, int, int, int, int, int]] = []

    def append(
        self,
        ids_bytes: bytes,
        mask_bytes: bytes,
        n_tokens: int,
        sup_tokens: int,
        domain_id: int,
        tier: int,
        difficulty_score: int,
        source_row: int,
        window_idx: int,
        window_count: int,
    ) -> None:
        self._f_ids.write(ids_bytes)
        self._f_mask.write(mask_bytes)
        self.records.append(
            (
                self._tok_cursor,
                n_tokens,
                sup_tokens,
                domain_id,
                tier,
                difficulty_score,
                source_row,
                window_idx,
                window_count,
            )
        )
        self._tok_cursor += n_tokens

    def route_to(
        self,
        buckets: dict[str, dict[str, "_TmpUnsortedBucket"]],
        split_by_row: dict[int, str],
    ) -> None:
        self._f_ids.close()
        self._f_mask.close()
        if not self.records:
            self.tmp_ids_path.unlink(missing_ok=True)
            self.tmp_mask_path.unlink(missing_ok=True)
            return
        source_ids = np.memmap(self.tmp_ids_path, dtype=np.uint32, mode="r")
        source_mask = np.memmap(self.tmp_mask_path, dtype=np.uint8, mode="r")
        for start, n_tokens, supervised, domain_id, tier, score, source_row, window_idx, window_count in self.records:
            split = split_by_row[source_row]
            bucket = next(name for name, upper in BUCKETS if n_tokens <= upper)
            target = buckets[split][bucket]
            end = start + n_tokens
            target.append(
                source_ids[start:end].tobytes(),
                source_mask[start:end].tobytes(),
                n_tokens,
                supervised,
                domain_id,
                tier,
                score,
                source_row,
                window_idx,
                window_count,
            )
        del source_ids, source_mask
        self.tmp_ids_path.unlink(missing_ok=True)
        self.tmp_mask_path.unlink(missing_ok=True)

    def finalize_sorted(
        self, domain_vocab: Sequence[str], *, sort_by_difficulty: bool = True
    ) -> dict[str, Any]:
        self._f_ids.close()
        self._f_mask.close()

        ids_path = self.out_dir / f"{self.name}.ids.bin"
        mask_path = self.out_dir / f"{self.name}.mask.bin"
        off_path = self.out_dir / f"{self.name}.offsets.npy"
        dom_path = self.out_dir / f"{self.name}.domains.npy"
        diff_path = self.out_dir / f"{self.name}.difficulty.npy"
        source_path = self.out_dir / f"{self.name}.source_rows.npy"
        window_path = self.out_dir / f"{self.name}.window_indices.npy"
        window_count_path = self.out_dir / f"{self.name}.window_counts.npy"

        if not self.records:
            ids_path.write_bytes(b"")
            mask_path.write_bytes(b"")
            np.save(off_path, np.zeros(1, dtype=np.int64))
            np.save(dom_path, np.zeros(0, dtype=np.uint16))
            np.save(diff_path, np.zeros(0, dtype=np.int64))
            np.save(source_path, np.zeros(0, dtype=np.int64))
            np.save(window_path, np.zeros(0, dtype=np.int32))
            np.save(window_count_path, np.zeros(0, dtype=np.int32))
            self.tmp_ids_path.unlink(missing_ok=True)
            self.tmp_mask_path.unlink(missing_ok=True)
            return {
                "episodes": 0,
                "total_tokens": 0,
                "supervised_tokens": 0,
                "min_tokens": 0,
                "max_tokens": 0,
                "difficulty_tiers": {"0": 0, "1": 0, "2": 0, "3": 0},
                "by_domain": {},
                "ids_file": ids_path.name,
                "mask_file": mask_path.name,
                "offsets_file": off_path.name,
                "domains_file": dom_path.name,
                "difficulty_file": diff_path.name,
                "source_rows_file": source_path.name,
                "window_indices_file": window_path.name,
                "window_counts_file": window_count_path.name,
            }

        if sort_by_difficulty:
            ordered = sorted(self.records, key=lambda r: (r[5], r[6], r[7]))
        else:
            ordered = sorted(self.records, key=lambda r: (r[6], r[7]))

        src_ids = np.memmap(self.tmp_ids_path, dtype=np.uint32, mode="r")
        src_mask = np.memmap(self.tmp_mask_path, dtype=np.uint8, mode="r")

        n_eps = len(ordered)
        offsets = np.empty(n_eps + 1, dtype=np.int64)
        domains = np.empty(n_eps, dtype=np.uint16)
        diffs = np.empty(n_eps, dtype=np.int64)
        source_rows = np.empty(n_eps, dtype=np.int64)
        window_indices = np.empty(n_eps, dtype=np.int32)
        window_counts = np.empty(n_eps, dtype=np.int32)
        offsets[0] = 0

        total_sup = 0
        min_tok = ordered[0][1]
        max_tok = ordered[0][1]
        tier_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        dom_stats: dict[str, dict[str, int]] = {}

        with ids_path.open("wb") as f_ids, mask_path.open("wb") as f_mask:
            cur_off = 0
            for i, (t_start, n_tok, sup_tok, dom_id, tier, diff_sc, source_row, window_idx, window_count) in enumerate(ordered):
                t_end = t_start + n_tok
                f_ids.write(src_ids[t_start:t_end].tobytes())
                f_mask.write(src_mask[t_start:t_end].tobytes())
                cur_off += n_tok
                offsets[i + 1] = cur_off
                domains[i] = dom_id
                diffs[i] = diff_sc
                source_rows[i] = source_row
                window_indices[i] = window_idx
                window_counts[i] = window_count
                total_sup += sup_tok
                if n_tok < min_tok:
                    min_tok = n_tok
                if n_tok > max_tok:
                    max_tok = n_tok
                tier_counts[tier] = tier_counts.get(tier, 0) + 1
                dname = domain_vocab[dom_id]
                ds = dom_stats.setdefault(dname, {"episodes": 0, "tokens": 0, "supervised_tokens": 0})
                ds["episodes"] += 1
                ds["tokens"] += n_tok
                ds["supervised_tokens"] += sup_tok

        del src_ids, src_mask
        np.save(off_path, offsets)
        np.save(dom_path, domains)
        np.save(diff_path, diffs)
        np.save(source_path, source_rows)
        np.save(window_path, window_indices)
        np.save(window_count_path, window_counts)
        self.tmp_ids_path.unlink(missing_ok=True)
        self.tmp_mask_path.unlink(missing_ok=True)

        return {
            "episodes": n_eps,
            "total_tokens": int(offsets[-1]),
            "supervised_tokens": int(total_sup),
            "min_tokens": int(min_tok),
            "median_tokens": int(np.median([record[1] for record in ordered])),
            "p90_tokens": int(np.percentile([record[1] for record in ordered], 90)),
            "max_tokens": int(max_tok),
            "difficulty_tiers": {str(k): int(v) for k, v in sorted(tier_counts.items())},
            "by_domain": dom_stats,
            "ids_file": ids_path.name,
            "mask_file": mask_path.name,
            "offsets_file": off_path.name,
            "domains_file": dom_path.name,
            "difficulty_file": diff_path.name,
            "source_rows_file": source_path.name,
            "window_indices_file": window_path.name,
            "window_counts_file": window_count_path.name,
        }


def _iter_jsonl_tasks(sft_dir: Path, limit: int = 0):
    source_path = sft_dir / "episodes.jsonl"
    if source_path.is_file():
        files = [source_path]
    else:
        files = sorted(sft_dir.glob("train_b_*.jsonl"))
        if (sft_dir / "val.jsonl").is_file():
            files.append(sft_dir / "val.jsonl")
        if not files:
            raise FileNotFoundError(
                f"SFT candidate corpus needs episodes.jsonl or existing train/val JSONL files under {sft_dir}"
            )
    source_row = 0
    for path in files:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                if limit > 0 and source_row >= limit:
                    return
                yield source_row, line
                source_row += 1


def pack_sft_v3(
    sft_dir: Path,
    out_dir: Path,
    tokenizer_dir: Path,
    max_tokens: int = 262144,
    limit: int = 0,
    workers: int = 0,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if workers <= 0:
        workers = 1 if (0 < limit <= 512) else min(12, max(1, (os.cpu_count() or 4) - 2))

    def iter_encoded():
        rows = _iter_jsonl_tasks(sft_dir, limit=limit)
        if workers == 1:
            _init_worker(str(tokenizer_dir), max_tokens)
            for item in rows:
                yield _encode_line_task(item)
            return
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=workers,
            initializer=_init_worker,
            initargs=(str(tokenizer_dir), int(max_tokens)),
        ) as pool:
            yield from pool.imap(_encode_line_task, rows, chunksize=8)

    temporary_buckets = {
        name: _TmpUnsortedBucket(out_dir, f"pending_{name}") for name, _ in BUCKETS
    }
    domain_to_id: dict[str, int] = {}
    domain_vocab: list[str] = []

    def get_domain_id(domain: str) -> int:
        if domain not in domain_to_id:
            domain_to_id[domain] = len(domain_vocab)
            domain_vocab.append(domain)
        return domain_to_id[domain]

    source_records: dict[int, dict[str, Any]] = {}
    source_identities: set[tuple[str, str]] = set()
    skipped = 0
    split_source_rows = 0
    raw_rows = 0
    for source_row, rec, domain, segs in iter_encoded():
        raw_rows += 1
        if not segs:
            skipped += 1
            continue
        if len(segs) > 1:
            split_source_rows += 1
        source_id = str(rec.get("source_dataset") or "unknown")
        sample_id = str(rec.get("sample_id") or f"row:{source_row}")
        identity = (source_id, sample_id)
        if identity in source_identities:
            raise ValueError(f"duplicate SFT source/sample identity: {identity}")
        source_identities.add(identity)
        tier = max(
            compute_episode_difficulty_score(domain, n_tok, sup_tok, n_asst, n_tool)[0]
            for _ids, _mask, n_tok, sup_tok, n_asst, n_tool in segs
        )
        max_window_tokens = max(segment[2] for segment in segs)
        source_records[source_row] = {
            "row_index": int(source_row),
            "source_dataset": source_id,
            "sample_id": sample_id,
            "max_window_stage": sft_length_stage(max_window_tokens),
            "max_difficulty_tier": tier,
            "max_window_tokens": max_window_tokens,
            "window_count": len(segs),
        }
        domain_id = get_domain_id(domain)
        for window_index, (ids_b, mask_b, n_tok, supervised, n_asst, n_tool) in enumerate(segs):
            tier, diff_score = compute_episode_difficulty_score(
                domain, n_tok, supervised, n_asst, n_tool
            )
            bucket = next(name for name, upper in BUCKETS if n_tok <= upper)
            temporary_buckets[bucket].append(
                ids_b,
                mask_b,
                n_tok,
                supervised,
                domain_id,
                tier,
                diff_score,
                source_row,
                window_index,
                len(segs),
            )
        if raw_rows % 25000 == 0:
            print(f"[pack_sft_v3] measured {raw_rows:,} source rows; skipped={skipped}", flush=True)

    split_by_row = assign_sft_splits(list(source_records.values()))
    split_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_cohorts: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    for row_index, sample in source_records.items():
        split = split_by_row[row_index]
        split_counts[split] += 1
        cohort_key = f"stage_{sample['max_window_stage']}_tier_{sample['max_difficulty_tier']}"
        split_cohorts[split][cohort_key] = split_cohorts[split].get(cohort_key, 0) + 1

    split_buckets = {
        split: {
            name: _TmpUnsortedBucket(out_dir, f"{split}_{name}")
            for name, _ in BUCKETS
        }
        for split in ("train", "val", "test")
    }
    for pending in temporary_buckets.values():
        pending.route_to(split_buckets, split_by_row)

    processed_segments = sum(len(bucket.records) for split in split_buckets.values() for bucket in split.values())

    with (out_dir / "source_samples.jsonl").open("w", encoding="utf-8") as source_handle:
        for row_index in sorted(source_records):
            sample = dict(source_records[row_index])
            sample["split"] = split_by_row[row_index]
            source_handle.write(json.dumps(sample, ensure_ascii=False) + "\n")

    with (sft_dir / "episodes.jsonl").open("r", encoding="utf-8") as source_handle:
        output_handles = {
            ("train", bucket): (out_dir / f"train_{bucket}.jsonl").open("w", encoding="utf-8")
            for bucket in ("b_2k", "b_8k", "b_32k", "b_long")
        }
        output_handles[("val", "all")] = (out_dir / "val.jsonl").open("w", encoding="utf-8")
        output_handles[("test", "all")] = (out_dir / "test.jsonl").open("w", encoding="utf-8")
        try:
            for source_row, line in enumerate(source_handle):
                sample = source_records.get(source_row)
                if sample is None:
                    continue
                split = split_by_row[source_row]
                if split == "train":
                    bucket = "b_2k" if sample["max_window_tokens"] <= 2048 else "b_8k" if sample["max_window_tokens"] <= 8192 else "b_32k" if sample["max_window_tokens"] <= 32768 else "b_long"
                    output_handles[(split, bucket)].write(line)
                else:
                    output_handles[(split, "all")].write(line)
        finally:
            for handle in output_handles.values():
                handle.close()
    bucket_manifests = {
        name: bucket.finalize_sorted(domain_vocab, sort_by_difficulty=True)
        for name, bucket in split_buckets["train"].items()
    }
    val_manifests = {
        name: bucket.finalize_sorted(domain_vocab, sort_by_difficulty=False)
        for name, bucket in split_buckets["val"].items()
    }
    test_manifests = {
        name: bucket.finalize_sorted(domain_vocab, sort_by_difficulty=False)
        for name, bucket in split_buckets["test"].items()
    }
    window_cohorts = {"train": {}, "val": {}, "test": {}}
    for split, bucket_map in split_buckets.items():
        for bucket_name, bucket in bucket_map.items():
            for record in bucket.records:
                n_tokens = int(record[1])
                tier = int(record[4])
                stage = sft_length_stage(n_tokens)
                key = f"stage_{stage}_tier_{tier}"
                cohort = window_cohorts[split].setdefault(
                    key,
                    {"windows": 0, "min_tokens": n_tokens, "max_tokens": n_tokens},
                )
                cohort["windows"] += 1
                cohort["min_tokens"] = min(cohort["min_tokens"], n_tokens)
                cohort["max_tokens"] = max(cohort["max_tokens"], n_tokens)

    manifest = {
        "schema": "atsa-sft-v3-bin-v4",
        "difficulty_curriculum_version": 3,
        "max_tokens": int(max_tokens),
        "ordering": "strict_ascending_joint_score(tier, token_length, num_tool_turns, num_assistant_turns)",
        "raw_rows_seen": int(raw_rows),
        "processed_episodes": int(processed_segments),
        "split_gt_max_tokens_rows": int(split_source_rows),
        "skipped_episodes": int(skipped),
        "split_rows": split_counts,
        "split_cohorts_by_source_max_length_and_tier": split_cohorts,
        "split_window_cohorts_by_real_length_and_tier": window_cohorts,
        "elapsed_seconds": round(time.time() - t0, 2),
        "domain_vocab": domain_vocab,
        "buckets": bucket_manifests,
        "validation": val_manifests,
        "test": test_manifests,
        "source_samples_file": "source_samples.jsonl",
        "train_jsonl_buckets": {
            name: f"train_{name}.jsonl" for name in ("b_2k", "b_8k", "b_32k", "b_long")
        },
        "validation_jsonl": "val.jsonl",
        "test_jsonl": "test.jsonl",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Offline Qwen3.5 BPE 2K..256K binary packer & Easy->Hard sorter for SFT v3"
    )
    from src import runtime_config as runtime

    ap.add_argument(
        "--sft-dir",
        type=Path,
        default=runtime.SFT_V3_DIR,
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=runtime.DATA_ROOT / "master-corpus-v1/sft_bin_v3_joint_curriculum",
    )
    ap.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=runtime.DONOR_DIR,
    )
    ap.add_argument("--max-tokens", type=int, default=262144)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for smoke tests")
    args = ap.parse_args()
    m = pack_sft_v3(
        args.sft_dir,
        args.out_dir,
        args.tokenizer_dir,
        max_tokens=args.max_tokens,
        limit=args.limit,
        workers=args.workers,
    )
    print(json.dumps(m, indent=2), flush=True)


if __name__ == "__main__":
    main()

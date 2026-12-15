#!/usr/bin/env python3
# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Offline one-shot Qwen3.5 BPE pre-tokenizer & exact length-bucketed binary packer for SFT v3.

Eliminates online JSON/BPE overhead, `chars / 3.3` bucket overflow, and >256K OOM:
  - Encodes every conversation via `encode_assistant_only_episode` (strict assistant-only mask).
  - Splits >256K multi-turn agent trajectories cleanly at complete turn boundaries (zero hard truncation).
  - Writes exact token-length buckets (`b_2k`, `b_8k`, `b_32k`, `b_256k`, `val`) as compact
    `ids.bin` (uint32) + `mask.bin` (uint8) + `offsets.npy` (int64) + `manifest.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from transformers import AutoTokenizer

from src.sft_loss_mask import encode_assistant_only_episode

BUCKETS: tuple[tuple[str, int], ...] = (
    ("b_2k", 2048),
    ("b_8k", 8192),
    ("b_32k", 32768),
    ("b_256k", 262144),
)


def _split_long_messages_to_fit(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: Any,
    max_tokens: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 1+ `(ids_u32, mask_u8)` episodes each <= `max_tokens`, split only at turn boundaries."""
    try:
        ep = encode_assistant_only_episode(
            tokenizer, messages, tools=tools, forbid_explicit_cot=True, max_tokens=max_tokens
        )
        return [
            (
                np.asarray(ep.input_ids, dtype=np.uint32),
                np.asarray(ep.target_mask, dtype=np.uint8),
            )
        ]
    except ValueError as exc:
        if "exceeds max_tokens" not in str(exc):
            return []

    # Multi-segment turn-boundary partitioning: emit contiguous <= max_tokens segments
    # strictly ending on an `assistant` turn (preserving late-stage fixes & final answers).
    # For segments after the first, retain the initial user problem prompt (mask=0) if present.
    sys_prefix = [messages[0]] if messages and str(messages[0].get("role", "")).lower() == "system" else []
    body = messages[len(sys_prefix) :]
    initial_user = (
        [body[0]]
        if body
        and str(body[0].get("role", "")).lower() == "user"
        and len(str(body[0].get("content", ""))) <= 48000
        else []
    )
    out: list[tuple[np.ndarray, np.ndarray]] = []
    start = 0
    while start < len(body):
        seg_prefix = sys_prefix + (initial_user if start > 0 else [])
        asst_ends = [
            i + 1
            for i in range(start, len(body))
            if str(body[i].get("role", "")).lower() == "assistant"
        ]
        if not asst_ends:
            break
        lo, hi = 0, len(asst_ends) - 1
        best_ep = None
        best_end = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            end_idx = asst_ends[mid]
            cand = seg_prefix + body[start:end_idx]
            try:
                ep = encode_assistant_only_episode(
                    tokenizer, cand, tools=tools, forbid_explicit_cot=True, max_tokens=max_tokens
                )
                best_ep = ep
                best_end = end_idx
                lo = mid + 1
            except ValueError as exc:
                if "exceeds max_tokens" in str(exc):
                    hi = mid - 1
                else:
                    lo = mid + 1
        if best_ep is None:
            # Skip an oversized single turn so we can still recover subsequent turns
            start = asst_ends[0]
            continue
        out.append(
            (
                np.asarray(best_ep.input_ids, dtype=np.uint32),
                np.asarray(best_ep.target_mask, dtype=np.uint8),
            )
        )
        start = best_end
    return out


class _BinaryBucketWriter:
    def __init__(self, out_dir: Path, name: str) -> None:
        self.name = name
        self.ids_path = out_dir / f"{name}.ids.bin"
        self.mask_path = out_dir / f"{name}.mask.bin"
        self.off_path = out_dir / f"{name}.offsets.npy"
        self._f_ids = self.ids_path.open("wb")
        self._f_mask = self.mask_path.open("wb")
        self.offsets: list[int] = [0]
        self.sup_tokens: int = 0

    def add(self, ids: np.ndarray, mask: np.ndarray) -> None:
        self._f_ids.write(ids.tobytes())
        self._f_mask.write(mask.tobytes())
        self.offsets.append(self.offsets[-1] + int(ids.size))
        self.sup_tokens += int(mask.sum())

    def close(self) -> dict[str, Any]:
        self._f_ids.close()
        self._f_mask.close()
        np.save(self.off_path, np.asarray(self.offsets, dtype=np.int64))
        return {
            "episodes": len(self.offsets) - 1,
            "total_tokens": self.offsets[-1],
            "supervised_tokens": self.sup_tokens,
            "ids_file": self.ids_path.name,
            "mask_file": self.mask_path.name,
            "offsets_file": self.off_path.name,
        }


def pack_sft_v3(
    sft_dir: Path,
    out_dir: Path,
    tokenizer_dir: Path,
    max_tokens: int = 262144,
    limit: int = 0,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(
        str(tokenizer_dir), local_files_only=True, trust_remote_code=True
    )
    writers = {name: _BinaryBucketWriter(out_dir, name) for name, _ in BUCKETS}
    val_writer = _BinaryBucketWriter(out_dir, "val")

    skipped = 0
    processed = 0
    for split, files in (
        ("train", sorted(sft_dir.glob("train_b_*.jsonl"))),
        ("val", [sft_dir / "val.jsonl"] if (sft_dir / "val.jsonl").is_file() else []),
    ):
        for fp in files:
            with fp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if limit > 0 and processed >= limit:
                        break
                    try:
                        rec = json.loads(line)
                    except Exception:
                        skipped += 1
                        continue
                    msgs = rec.get("messages")
                    if not isinstance(msgs, list) or not msgs:
                        skipped += 1
                        continue
                    eps = _split_long_messages_to_fit(tok, msgs, rec.get("tools"), max_tokens)
                    if not eps:
                        skipped += 1
                        continue
                    for ids, mask in eps:
                        processed += 1
                        if split == "val":
                            val_writer.add(ids, mask)
                            continue
                        n = int(ids.size)
                        target_bucket = BUCKETS[-1][0]
                        for bname, blimit in BUCKETS:
                            if n <= blimit:
                                target_bucket = bname
                                break
                        writers[target_bucket].add(ids, mask)

    manifest = {
        "schema": "atsa-sft-v3-bin-v1",
        "max_tokens": max_tokens,
        "processed_episodes": processed,
        "skipped_episodes": skipped,
        "buckets": {name: w.close() for name, w in writers.items()},
        "val": val_writer.close(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline Qwen3.5 BPE binary packer for SFT v3")
    ap.add_argument(
        "--sft-dir",
        type=Path,
        default=Path("/data/turing-language-lab/omni-modal/master-corpus-v1/sft"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/data/turing-language-lab/omni-modal/master-corpus-v1/sft_bin_v3"),
    )
    ap.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path("/home/xkq/桌面/ATSA/models/qwen3.5-0.8b-base"),
    )
    ap.add_argument("--max-tokens", type=int, default=262144)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for smoke tests")
    args = ap.parse_args()
    m = pack_sft_v3(args.sft_dir, args.out_dir, args.tokenizer_dir, args.max_tokens, args.limit)
    print(json.dumps(m, indent=2), flush=True)


if __name__ == "__main__":
    main()

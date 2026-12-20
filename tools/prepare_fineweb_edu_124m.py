#!/usr/bin/env python3
# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Low-RAM FineWeb-Edu uint16 shard builder for the 124M 2.5B-token ablation.

Downloads ONE Parquet file at a time into a temporary directory under `--out-dir`,
streams only the `"text"` column in small PyArrow batches (`memory_map=True`),
tokenizes with fast GPT-2 BPE + EOT separator, writes atomic `uint16` shards, and
deletes each Parquet file immediately after consumption.

Produces:
- `val_000.bin`: 20,000,000 held-out validation tokens (uint16, ~40 MB)
- `train_000.bin` .. `train_024.bin`: 2,500,000,000 training tokens (100M/shard, ~5.0 GB total)
- `dataset_meta.json`: exact shard inventory, token counts, and provenance metadata

Peak host RSS stays under ~700 MiB (zero swap).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runtime_config as runtime  # noqa: E402

# Use standard resumable HTTP download instead of hf_xet CAS to avoid transient chunk-decode errors
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


DEFAULT_OUT_DIR = runtime.FINEWEB_124M_DIR
DEFAULT_DATASET = "HuggingFaceFW/fineweb-edu"
DEFAULT_SUBSET = "sample-10BT"
DEFAULT_TOKENIZER = "gpt2"


def write_uint16_shard(path: Path, arr: np.ndarray) -> dict[str, object]:
    """Atomically write one uint16 token shard and return metadata with header hash."""
    assert arr.dtype == np.uint16 and arr.ndim == 1
    tmp = path.with_suffix(path.suffix + ".tmp")
    arr.tofile(tmp)
    os.replace(tmp, path)
    head_hash = hashlib.sha256(arr[: min(65536, arr.size)].tobytes()).hexdigest()[:16]
    return {
        "file": path.name,
        "tokens": int(arr.size),
        "bytes": int(path.stat().st_size),
        "head_sha256": head_hash,
    }


def _resolve_parquet_prefix(subset_name: str) -> str:
    if subset_name.startswith("sample-"):
        return f"sample/{subset_name.split('-', 1)[1]}/"
    return f"{subset_name}/"


def _list_parquet_files(dataset_name: str, subset_name: str) -> list[str]:
    from huggingface_hub import HfApi

    prefix = _resolve_parquet_prefix(subset_name)
    files = [
        f
        for f in HfApi().list_repo_files(dataset_name, repo_type="dataset")
        if f.startswith(prefix) and f.endswith(".parquet")
    ]
    files.sort()
    if not files:
        raise FileNotFoundError(f"No parquet files found under {dataset_name}:{prefix}")
    return files


def prepare_shards(
    out_dir: Path,
    *,
    train_tokens: int = 2_500_000_000,
    val_tokens: int = 20_000_000,
    shard_tokens: int = 100_000_000,
    batch_docs: int = 256,
    dataset_name: str = DEFAULT_DATASET,
    subset_name: str = DEFAULT_SUBSET,
    tokenizer_name: str = DEFAULT_TOKENIZER,
) -> dict[str, object]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_parquet_dir = out_dir / ".tmp_parquet"
    tmp_parquet_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    tokenizer.model_max_length = 10_000_000
    eot_id = int(tokenizer.eos_token_id)
    if eot_id > 65535 or int(tokenizer.vocab_size) > 65535:
        raise ValueError(f"Tokenizer vocab_size={tokenizer.vocab_size} exceeds uint16")

    parquet_files = _list_parquet_files(dataset_name, subset_name)
    print(
        f"[prepare_fineweb] discovered {len(parquet_files)} parquet files in {dataset_name}/{subset_name}",
        flush=True,
    )

    t0 = time.time()
    val_meta: list[dict[str, object]] = []
    train_meta: list[dict[str, object]] = []
    source_files_used: list[str] = []

    # Pre-allocate single bounded uint16 write buffer (~191 MiB for 100M tokens)
    max_buf = max(val_tokens, shard_tokens)
    buf = np.empty((max_buf,), dtype=np.uint16)
    pos = 0
    docs_seen = 0
    total_written = 0
    collecting_val = val_tokens > 0
    target_val = val_tokens
    train_remaining = train_tokens
    train_shard_idx = 0

    def _flush_shard(name: str, count: int, is_val: bool) -> None:
        nonlocal total_written
        info = write_uint16_shard(out_dir / name, buf[:count])
        total_written += count
        if is_val:
            val_meta.append(info)
        else:
            train_meta.append(info)
        elapsed = max(time.time() - t0, 1e-6)
        rate = total_written / elapsed / 1e6
        print(
            f"[prepare_fineweb] wrote {name} ({count:,} tok) | total={total_written:,} "
            f"| docs={docs_seen:,} | {rate:.2f} M tok/s",
            flush=True,
        )

    try:
        for rel_file in parquet_files:
            if not collecting_val and train_remaining <= 0:
                break
            print(f"[prepare_fineweb] downloading {rel_file} ...", flush=True)
            local_path: Path | None = None
            for attempt in range(1, 6):
                try:
                    local_path = Path(
                        hf_hub_download(
                            repo_id=dataset_name,
                            repo_type="dataset",
                            filename=rel_file,
                            local_dir=str(tmp_parquet_dir),
                        )
                    )
                    break
                except Exception as err:
                    if attempt == 5:
                        raise
                    wait_s = min(60, 5 * attempt)
                    print(
                        f"[prepare_fineweb] download retry {attempt}/5 for {rel_file} after error: {err} (wait {wait_s}s)",
                        flush=True,
                    )
                    time.sleep(wait_s)
            assert local_path is not None
            source_files_used.append(rel_file)
            print(f"[prepare_fineweb] streaming {rel_file} ({local_path.stat().st_size / 1e9:.2f} GB) ...", flush=True)

            pf = pq.ParquetFile(local_path, memory_map=True)
            try:
                for batch in pf.iter_batches(batch_size=batch_docs, columns=["text"]):
                    if not collecting_val and train_remaining <= 0:
                        break
                    texts = [t for t in batch.column(0).to_pylist() if t]
                    if not texts:
                        continue
                    docs_seen += len(texts)
                    encoded = tokenizer(
                        texts, add_special_tokens=False, return_attention_mask=False
                    )["input_ids"]

                    for ids in encoded:
                        if not ids:
                            continue
                        n_ids = len(ids)
                        n_doc = n_ids + 1
                        doc_arr = np.empty((n_doc,), dtype=np.uint16)
                        doc_arr[:-1] = ids
                        doc_arr[-1] = eot_id
                        offset = 0

                        while offset < n_doc and (collecting_val or train_remaining > 0):
                            cur_limit = target_val if collecting_val else min(shard_tokens, train_remaining)
                            take = min(n_doc - offset, cur_limit - pos)
                            buf[pos : pos + take] = doc_arr[offset : offset + take]
                            pos += take
                            offset += take

                            if pos == cur_limit:
                                if collecting_val:
                                    _flush_shard("val_000.bin", pos, is_val=True)
                                    collecting_val = False
                                    pos = 0
                                else:
                                    _flush_shard(f"train_{train_shard_idx:03d}.bin", pos, is_val=False)
                                    train_shard_idx += 1
                                    train_remaining -= pos
                                    pos = 0
            finally:
                del pf
                gc.collect()
                # Immediately reclaim disk space before downloading next parquet file
                if local_path.exists():
                    local_path.unlink()
    finally:
        shutil.rmtree(tmp_parquet_dir, ignore_errors=True)

    if pos > 0 and train_remaining > 0:
        take = min(pos, train_remaining)
        _flush_shard(f"train_{train_shard_idx:03d}.bin", take, is_val=False)
        train_remaining -= take

    meta = {
        "schema": "fineweb-edu-uint16-v1",
        "dataset": dataset_name,
        "subset": subset_name,
        "source_parquet_files": source_files_used,
        "tokenizer": tokenizer_name,
        "vocab_size": int(tokenizer.vocab_size),
        "padded_vocab_size": 50304,
        "eot_token_id": eot_id,
        "dtype": "uint16",
        "val_tokens": sum(int(s["tokens"]) for s in val_meta),
        "train_tokens": sum(int(s["tokens"]) for s in train_meta),
        "val_shards": val_meta,
        "train_shards": train_meta,
        "docs_processed": docs_seen,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    meta_path = out_dir / "dataset_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare_fineweb] DONE -> {meta_path}", flush=True)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare FineWeb-Edu 2.5B uint16 shards for 124M ablation")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train-tokens", type=int, default=2_500_000_000)
    parser.add_argument("--val-tokens", type=int, default=20_000_000)
    parser.add_argument("--shard-tokens", type=int, default=100_000_000)
    parser.add_argument("--batch-docs", type=int, default=256)
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--subset", type=str, default=DEFAULT_SUBSET)
    parser.add_argument("--tokenizer", type=str, default=DEFAULT_TOKENIZER)
    args = parser.parse_args()

    prepare_shards(
        args.out_dir,
        train_tokens=args.train_tokens,
        val_tokens=args.val_tokens,
        shard_tokens=args.shard_tokens,
        batch_docs=args.batch_docs,
        dataset_name=args.dataset,
        subset_name=args.subset,
        tokenizer_name=args.tokenizer,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

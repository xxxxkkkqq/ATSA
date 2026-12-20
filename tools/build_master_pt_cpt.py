# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Consolidate ALL high-grade PT + CPT datasets into master-corpus-v1/pt_cpt/ (Qwen3.5 uint32 shards).

Zero-Junk Policy:
  - Purges emacs_lisp config scripts from lisp_haskell_fp_pt.jsonl
  - Filters MegaMath-Web-Pro-Max to top-purity math docs (finemath_score >= 0.95 & math_score >= 0.98 & len >= 1000)
  - Filters FineMath-4+ to score >= 4.2 & len >= 800, deduped against MegaMath/high_math_pt
  - Filters OpusDB-Pretrain to English high-density edu docs (len >= 1200)
  - Strips any documents containing explicit <think> tokens (248068/248069) or matching held-out eval benchmarks
  - Never mixes pretrain-124m-fineweb (GPT-2 50K uint16) into Qwen3.5 248K uint32 shards!

Curriculum Order (highest mathematical density -> formal proofs -> math web -> STEM edu -> FP/logic):
  1. 15 Mathematicians' Primary Works & Monographs
  2. 47 Frontier 2026 Papers (incl. OpenAI 12.12 12 blockbusters)
  3. OpenAI 2026 Frontier Lean v4.34.1 + Lean Foundation
  4. Formal Proof Assistants & Logic (Mathlib4 v4.33.1, Coq, Isabelle, Agda, Idris, Metamath set.mm, Alloy)
  5. MegaMath-Web-Pro-Max (top-20% purity filtered)
  6. FineMath-4+ (score >= 4.2, deduped) + Proof-Pile-2 GAP
  7. OpusDB-Pretrain (English STEM/Edu)
  8. Clean Functional & Logic Programming (Haskell, Scheme, Common Lisp, Racket, Clojure, Prolog; no emacs_lisp)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runtime_config as runtime  # noqa: E402
from tools.build_master_rl import BENCHMARKS_DIR, _prompt_fingerprints, load_all_benchmark_fingerprints  # noqa: E402

QUARANTINE_DATA = Path(
    os.environ.get("ATSA_QUARANTINE_DATA_DIR", str(ROOT.parent / "dataset-review-quarantine/data"))
)
SOURCES_DIR = runtime.SOURCES_DIR
DEFAULT_TOKENIZER = runtime.DONOR_DIR
DEFAULT_OUT_DIR = runtime.DATA_ROOT / "master-corpus-v1/pt_cpt"

THINK_START_ID = 248068
THINK_END_ID = 248069


def iter_jsonl_texts(path: Path, *, exclude_sources: set[str] | None = None, only_sources: set[str] | None = None) -> Iterator[str]:
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            src = str(obj.get("source_dataset") or "")
            if exclude_sources and src in exclude_sources:
                continue
            if only_sources and src not in only_sources:
                continue
            txt = obj.get("text", "")
            if isinstance(txt, str) and len(txt.strip()) >= 120:
                yield txt


def iter_megamath_top(pq_dir: Path) -> Iterator[str]:
    if not pq_dir.is_dir():
        return
    for pqp in sorted(pq_dir.glob("*.parquet")):
        with pq.ParquetFile(pqp, pre_buffer=False) as pf:
            for batch in pf.iter_batches(batch_size=2048, columns=["text", "finemath_score", "math_score", "lang"], use_threads=False):
                d = batch.to_pydict()
                for txt, fm, ms, lang in zip(d["text"], d["finemath_score"], d["math_score"], d["lang"]):
                    if not txt or len(txt) < 1000:
                        continue
                    if lang and str(lang).lower() != "en":
                        continue
                    if fm is None or ms is None or float(fm) < 0.95 or float(ms) < 0.98:
                        continue
                    yield txt


def iter_finemath_4plus(pq_dir: Path) -> Iterator[str]:
    if not pq_dir.is_dir():
        return
    for pqp in sorted(pq_dir.glob("*.parquet")):
        with pq.ParquetFile(pqp, pre_buffer=False) as pf:
            cols = [c for c in ("text", "score") if c in pf.schema.names]
            for batch in pf.iter_batches(batch_size=1024, columns=cols, use_threads=False):
                d = batch.to_pydict()
                scores = d.get("score") or [5.0] * len(d["text"])
                for txt, sc in zip(d["text"], scores):
                    if not txt or len(txt) < 800:
                        continue
                    if sc is not None and float(sc) < 4.2:
                        continue
                    yield txt


def iter_opusdb_edu(pq_dir: Path) -> Iterator[str]:
    if not pq_dir.is_dir():
        return
    for pqp in sorted(pq_dir.glob("*.parquet")):
        with pq.ParquetFile(pqp, pre_buffer=False) as pf:
            cols = [c for c in ("text", "language") if c in pf.schema.names]
            for batch in pf.iter_batches(batch_size=1024, columns=cols, use_threads=False):
                d = batch.to_pydict()
                langs = d.get("language") or ["en"] * len(d["text"])
                for txt, lg in zip(d["text"], langs):
                    if not txt or len(txt) < 1200:
                        continue
                    if lg and str(lg).lower() != "en":
                        continue
                    yield txt


def main() -> None:
    parser = argparse.ArgumentParser(description="Consolidate ALL clean PT + CPT into master-corpus-v1/pt_cpt/.")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--shard-tokens", type=int, default=32_000_000)
    parser.add_argument("--val-every", type=int, default=120)
    args = parser.parse_args()
    if args.shard_tokens <= 0:
        parser.error("--shard-tokens must be positive")
    if args.val_every < 2:
        parser.error("--val-every must be at least 2")

    required_jsonl = (
        QUARANTINE_DATA / "datasets_clean/pt/mathematicians_masters_pt.jsonl",
        QUARANTINE_DATA / "tensor_spectrum_and_2026_12_12_pt/pt_papers_all_merged.jsonl",
        QUARANTINE_DATA / "tensor_spectrum_and_2026_12_12_pt/pt_04_accompanying_lean_v4341_formalizations.jsonl",
        QUARANTINE_DATA / "datasets_clean/pt/openai_math_2026_pt.jsonl",
        QUARANTINE_DATA / "datasets_clean/pt/math_logic_pt.jsonl",
        QUARANTINE_DATA / "datasets_clean/pt/high_math_pt.jsonl",
        QUARANTINE_DATA / "datasets_clean/pt/lisp_haskell_fp_pt.jsonl",
        QUARANTINE_DATA / "datasets_clean/pt/prolog_pt.jsonl",
    )
    required_dirs = (
        SOURCES_DIR / "frontier-cpt-2026/megamath_web_pro_max",
        SOURCES_DIR / "cpt-finemath-4plus",
        SOURCES_DIR / "cpt-opusdb-pretrain",
    )
    missing = [str(p) for p in required_jsonl if not p.is_file()]
    missing.extend(str(p) for p in required_dirs if not p.is_dir())
    if missing:
        parser.error("required PT/CPT source(s) missing:\n  " + "\n  ".join(missing))

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("[0/10] Loading benchmark fingerprints + Qwen3.5 tokenizer...", flush=True)
    bench_fps = load_all_benchmark_fingerprints(BENCHMARKS_DIR)
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer), use_fast=True)
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 248044)

    train_buf: list[int] = []
    val_buf: list[int] = []
    train_shards: list[dict] = []
    source_stats: dict[str, dict[str, int]] = {}
    shard_idx = 0
    seen_doc_hashes: set[str] = set()
    dedup_dropped = 0
    decontam_dropped = 0
    think_dropped = 0

    def flush_train_shard() -> None:
        nonlocal shard_idx, train_buf
        if not train_buf:
            return
        arr = np.asarray(train_buf, dtype=np.uint32)
        fname = f"train_{shard_idx:03d}.bin"
        arr.tofile(args.out_dir / fname)
        train_shards.append({"file": fname, "tokens": int(arr.size)})
        print(f"  [flush] {fname}: {arr.size:,} tokens ({time.time() - t0:.1f}s)", flush=True)
        shard_idx += 1
        train_buf = []

    sources: list[tuple[str, Iterator[str]]] = [
        ("1_masters_15", iter_jsonl_texts(QUARANTINE_DATA / "datasets_clean/pt/mathematicians_masters_pt.jsonl")),
        ("2_frontier_47_papers_2026", iter_jsonl_texts(QUARANTINE_DATA / "tensor_spectrum_and_2026_12_12_pt/pt_papers_all_merged.jsonl")),
        ("3_frontier_lean_v4341", iter_jsonl_texts(QUARANTINE_DATA / "tensor_spectrum_and_2026_12_12_pt/pt_04_accompanying_lean_v4341_formalizations.jsonl")),
        ("4_openai_math_2026_lean", iter_jsonl_texts(QUARANTINE_DATA / "datasets_clean/pt/openai_math_2026_pt.jsonl")),
        ("5_math_logic_formal", iter_jsonl_texts(QUARANTINE_DATA / "datasets_clean/pt/math_logic_pt.jsonl")),
        ("6_megamath_web_pro_max_top", iter_megamath_top(SOURCES_DIR / "frontier-cpt-2026/megamath_web_pro_max")),
        ("7_finemath_4plus_full", iter_finemath_4plus(SOURCES_DIR / "cpt-finemath-4plus")),
        ("8_proof_pile_2_gap", iter_jsonl_texts(QUARANTINE_DATA / "datasets_clean/pt/high_math_pt.jsonl", only_sources={"EleutherAI/proof-pile-2:gap"})),
        ("9_opusdb_edu_stem", iter_opusdb_edu(SOURCES_DIR / "cpt-opusdb-pretrain")),
        ("10_fp_logic_clean_no_elisp", iter_jsonl_texts(QUARANTINE_DATA / "datasets_clean/pt/lisp_haskell_fp_pt.jsonl", exclude_sources={"bigcode/the-stack-smol-xl:emacs_lisp"})),
        ("11_prolog_clean", iter_jsonl_texts(QUARANTINE_DATA / "datasets_clean/pt/prolog_pt.jsonl")),
    ]

    doc_global = 0
    for tag, it in sources:
        docs = 0
        toks = 0
        batch_texts: list[str] = []
        batch_is_val: list[bool] = []

        def _flush_batch() -> None:
            nonlocal toks, think_dropped
            if not batch_texts:
                return
            enc = tok(batch_texts, add_special_tokens=False)["input_ids"]
            for ids, is_v in zip(enc, batch_is_val):
                if not ids:
                    continue
                if THINK_START_ID in ids or THINK_END_ID in ids:
                    think_dropped += 1
                    continue
                ids.append(eos_id)
                toks += len(ids)
                if is_v:
                    val_buf.extend(ids)
                else:
                    train_buf.extend(ids)
            batch_texts.clear()
            batch_is_val.clear()
            if len(train_buf) >= args.shard_tokens:
                flush_train_shard()

        for txt in it:
            # Full normalized-body SHA-1 dedup (prevents false drops on identical Lean4/LaTeX headers)
            norm_body = " ".join(txt.split())
            h_doc = hashlib.sha1(norm_body.encode("utf-8", errors="ignore")).hexdigest()
            if h_doc in seen_doc_hashes:
                dedup_dropped += 1
                continue
            # Paragraph-aligned benchmark decontamination (matches embedded problem statements)
            leaked = False
            for para in txt.split("\n\n"):
                p_strip = para.strip()
                if len(p_strip) < 40:
                    continue
                h_full, h_pref = _prompt_fingerprints(p_strip[:300])
                if h_full in bench_fps or h_pref in bench_fps:
                    leaked = True
                    break
            if leaked:
                decontam_dropped += 1
                continue
            seen_doc_hashes.add(h_doc)
            docs += 1
            doc_global += 1
            batch_texts.append(txt)
            batch_is_val.append((doc_global % args.val_every) == 0)
            if len(batch_texts) >= 128:
                _flush_batch()
        _flush_batch()
        source_stats[tag] = {"docs": docs, "tokens": toks}
        print(f"[pt_cpt] {tag}: {docs:,} docs, {toks/1e6:.2f}M tokens ({time.time() - t0:.1f}s)", flush=True)

    flush_train_shard()
    val_arr = np.asarray(val_buf, dtype=np.uint32)
    val_arr.tofile(args.out_dir / "val_000.bin")

    manifest = {
        "schema": "atsa-master-pt-cpt-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tokenizer": str(args.tokenizer),
        "eos_id": eos_id,
        "dtype": "uint32",
        "train_shards": train_shards,
        "train_tokens": sum(s["tokens"] for s in train_shards),
        "val_shard": {"file": "val_000.bin", "tokens": int(val_arr.size)},
        "dedup_dropped": dedup_dropped,
        "decontam_dropped": decontam_dropped,
        "think_dropped": think_dropped,
        "purged_junk": [
            "bigcode/the-stack-smol-xl:emacs_lisp (14.3M config noise)",
            "MegaMath-Web-Pro-Max bottom 79% (finemath_score < 0.95 or math_score < 0.98 or len < 1000)",
            "FineMath-4+ low-score (< 4.2) & duplicate docs",
            "OpusDB non-English & short (< 1200 chars) docs",
            "pretrain-124m-fineweb excluded (incompatible GPT-2 50K uint16 tokenizer; retained separately for 124M ablation)",
        ],
        "sources": source_stats,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"DONE: train={manifest['train_tokens']/1e6:.2f}M tok ({len(train_shards)} shards), "
        f"val={val_arr.size/1e6:.2f}M tok in {manifest['elapsed_seconds']}s"
    )


if __name__ == "__main__":
    main()

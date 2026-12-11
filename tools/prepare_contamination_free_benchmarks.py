# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Compile and decontaminate the external post-cutoff benchmark suite on CPU.

Reads raw downloaded datasets from `/data/turing-language-lab/omni-modal/benchmarks/raw/`,
deduplicates every normalized problem prompt against Stage 2B / Stage 4A / Stage 4B training
sources, verifies media references, and writes deterministic JSONL suites + `manifest.json`
under `/data/turing-language-lab/omni-modal/benchmarks/prepared-v1/`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.contamination_free_benchmarks import (  # noqa: E402
    DEFAULT_PREPARED_BENCHMARKS_DIR,
    DEFAULT_RAW_DIR,
    SUITE_FILENAMES,
    build_gsm_symbolic_tasks,
    build_livebench_tasks,
    build_livecodebench_tasks,
    build_matharena_2026_tasks,
    build_verina_lean4_tasks,
    build_vision_indispensable_tasks,
    collect_training_fingerprints,
    normalize_decontam_fingerprint,
)

DEFAULT_STAGE4A_TRAIN = Path(
    "/data/turing-language-lab/omni-modal/prepared-v3/phase-4-rlvr/tasks.jsonl"
)
DEFAULT_STAGE4B_TRAIN = Path(
    "/data/turing-language-lab/omni-modal/prepared-v3/phase-4b-agentic/tasks.jsonl"
)
DEFAULT_SOURCES_DIR = Path("/data/turing-language-lab/omni-modal/sources")


def _collect_phase2b_arxiv_fingerprints(sources_dir: Path, raw_dir: Path) -> set[str]:
    """Collect fingerprints from `arxivmath-*` & `arxivlean-*` used in Phase 2B SFT."""
    fps: set[str] = set()
    for p in list(raw_dir.glob("MathArena__arxiv*/*/*.parquet")) + list(
        sources_dir.glob("arxiv*/*.parquet")
    ):
        if not p.is_file():
            continue
        try:
            pf = pq.ParquetFile(p, pre_buffer=False, memory_map=False)
            cols = [c for c in ("problem", "prompt") if c in pf.schema_arrow.names]
            if cols:
                for rg in range(pf.num_row_groups):
                    tb = pf.read_row_group(rg, columns=cols, use_threads=False)
                    col = tb[cols[0]]
                    for i in range(tb.num_rows):
                        val = str(col[i].as_py() or "").strip()
                        if val:
                            fps.add(normalize_decontam_fingerprint(val))
            pf.close()
        except Exception:
            continue
    return fps


def write_jsonl_with_sha256(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            h.update(line.encode("utf-8"))
            f.write(line)
    return h.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_PREPARED_BENCHMARKS_DIR)
    p.add_argument("--stage4a-train", type=Path, default=DEFAULT_STAGE4A_TRAIN)
    p.add_argument("--stage4b-train", type=Path, default=DEFAULT_STAGE4B_TRAIN)
    p.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    p.add_argument("--gsm-max-templates", type=int, default=100)
    p.add_argument("--gsm-instances-per-template", type=int, default=5)
    p.add_argument("--lcb-max-private-cases", type=int, default=24)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    train_fps = collect_training_fingerprints([args.stage4a_train, args.stage4b_train])
    train_fps |= _collect_phase2b_arxiv_fingerprints(args.sources_dir, args.raw_dir)

    builders = {
        "matharena_2026": lambda: build_matharena_2026_tasks(args.raw_dir),
        "gsm_symbolic": lambda: build_gsm_symbolic_tasks(
            args.raw_dir,
            max_templates=args.gsm_max_templates,
            instances_per_template=args.gsm_instances_per_template,
        ),
        "livebench_postcutoff": lambda: build_livebench_tasks(args.raw_dir),
        "livecodebench_v5_v6": lambda: build_livecodebench_tasks(
            args.raw_dir,
            max_private_cases=args.lcb_max_private_cases,
        ),
        "lean4_verina_2026": lambda: build_verina_lean4_tasks(args.raw_dir),
        "vision_indispensable": lambda: build_vision_indispensable_tasks(args.raw_dir),
    }

    suite_summaries: dict[str, Any] = {}
    total_tasks = 0
    total_dropped_overlap = 0

    for suite_name, fname in SUITE_FILENAMES.items():
        raw_rows = builders[suite_name]()
        kept: list[dict[str, Any]] = []
        dropped = 0
        for row in raw_rows:
            fp = normalize_decontam_fingerprint(str(row.get("prompt") or ""))
            if fp in train_fps:
                dropped += 1
                continue
            kept.append(row)

        out_path = args.output_dir / fname
        digest = write_jsonl_with_sha256(out_path, kept)
        subset_counts = dict(sorted(Counter(str(r.get("subset") or suite_name) for r in kept).items()))
        suite_summaries[suite_name] = {
            "file": fname,
            "sha256": digest,
            "count": len(kept),
            "decontaminated_dropped": dropped,
            "subsets": subset_counts,
        }
        total_tasks += len(kept)
        total_dropped_overlap += dropped
        print(
            json.dumps(
                {
                    "suite": suite_name,
                    "count": len(kept),
                    "dropped_overlap": dropped,
                    "subsets": subset_counts,
                }
            ),
            flush=True,
        )

    manifest = {
        "schema": "atsa-contamination-free-benchmarks-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(args.raw_dir),
        "output_dir": str(args.output_dir),
        "training_fingerprints_checked": len(train_fps),
        "total_tasks": total_tasks,
        "total_decontaminated_dropped": total_dropped_overlap,
        "excluded_phase2b_training_families": [
            "MathArena/arxivmath-0126..1026",
            "MathArena/arxivlean-0326..0926",
            "Goedel-Lean4-v2",
        ],
        "suites": suite_summaries,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared {total_tasks} contamination-free tasks -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

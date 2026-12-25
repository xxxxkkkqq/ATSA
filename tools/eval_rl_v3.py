# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Compare SFT, initial RL and later RL checkpoints on the same held-out six-draw tasks.

Use --checkpoint sft9000=PATH --checkpoint rl-initial=PATH --checkpoint PATH.
Reuse the output directory and per-track limit for subsequent training evaluations.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoTokenizer

from src import runtime_config as runtime
from src.rl_v3.envs import SharedRLToolResources, validate_rl_tokenizer
from src.rl_v3.evaluation import FixedRLEvaluator
from src.rlvr_verifiers import close_all_lean_lsp_workers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Verified RL version directory.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="[LABEL=]PATH")
    parser.add_argument("--per-track", type=int, default=0, help="Fixed tasks per domain, 0 for all.")
    parser.add_argument("--tokenizer-dir", type=Path, default=runtime.DONOR_DIR)
    parser.add_argument("--knowledge-db", type=Path, default=runtime.KNOWLEDGE_DB)
    parser.add_argument("--sandbox-workers", type=int, default=8)
    args = parser.parse_args()
    checkpoints = {}
    for spec in args.checkpoint:
        label, sep, path = spec.partition("=")
        checkpoint = Path(path if sep else spec)
        name = label if sep else checkpoint.name
        if not name or name in checkpoints or not (checkpoint / "model.safetensors").is_file():
            parser.error(f"invalid checkpoint or duplicate label: {spec}")
        checkpoints[name] = checkpoint

    runtime.configure_torch(torch)
    dev = torch.device(runtime.DEVICE)
    tok = AutoTokenizer.from_pretrained(
        str(args.tokenizer_dir), local_files_only=True, trust_remote_code=True,
    )
    validate_rl_tokenizer(tok, args.tokenizer_dir)
    evaluator = FixedRLEvaluator(
        data_dir=args.data_dir, out_dir=args.out_dir, tok=tok,
        per_track=args.per_track, knowledge_db=args.knowledge_db,
    )
    resources = SharedRLToolResources(
        max_workers=args.sandbox_workers,
        knowledge_db_path=args.knowledge_db if args.knowledge_db.is_file() else None,
    )
    stopping = False

    def request_stop(_signum, _frame) -> None:
        nonlocal stopping
        stopping = True

    previous_handler = signal.signal(signal.SIGTERM, request_stop)
    try:
        for name, checkpoint in checkpoints.items():
            result = evaluator.evaluate(
                checkpoint=checkpoint, label=name, resources=resources, dev=dev,
                should_stop=lambda: stopping,
            )
            if result is None:
                print("[fixed-eval] interrupted at a wave boundary", flush=True)
                raise SystemExit(143)
            print(f"[fixed-eval] {name} {json.dumps(result['overall'])}", flush=True)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        resources.close()
        close_all_lean_lsp_workers()


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Evaluate the held-out practice templates once per item, without rules or tools."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import runtime_config as runtime
from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS
from src.phase_trainer_common import resolve_chat_stop_ids
from src.rl_v3.evaluation import _digest, _sha256
from tools import atsa_skill_practice as practice
from tools import eval_atsa_skill_exam as exam
from tools.build_verified_rl_admission import _math_tokenizer
from tools.eval_advanced_math import checkpoint_identity
from tools.eval_target_shift import publish
from tools.infer_omni_modal import serialize_prompt


def prepare(directory, tok):
    rows = practice.read_practice(directory, "eval")
    prompts = []
    for row in rows:
        public = practice.practice_prompt(row, assisted=False)
        if (row["split"] != "eval" or row.get("hint")
                or public != f"{row['prompt']}\n\n{exam.INSTRUCTION}"):
            raise ValueError("The held-out user prompt must contain only the task and answer format")
        text = serialize_prompt(public)
        ids = tok.encode(text, add_special_tokens=False)
        if not ids or tok.decode(ids, skip_special_tokens=False) != text:
            raise ValueError("Prompt failed tokenization round trip")
        prompts.append(ids)
    if not rows or len(set(map(tuple, prompts))) != len(rows):
        raise ValueError("Expected distinct held-out prompts")
    eos, _ = resolve_chat_stop_ids(tok)
    settings = dict(
        schema="atsa-skill-practice-unaided-v1", instruction=exam.INSTRUCTION,
        draws=1, tools=False, assisted=False, batch_size=32, max_new_tokens=64,
        temperature=0.0, compact_interval=8, logits_dtype="fp32", seed=20261228,
        k="adaptive", num_loops=4, early_stop_eps=DEFAULT_ADAPTIVE_STOP_EPS,
        eos_ids=sorted(eos), blocked_ids=list(exam.THINK_IDS),
        tokenizer_sha256=_sha256(runtime.DONOR_DIR / "tokenizer.json"),
        manifest_sha256=_sha256(directory / "manifest.json"),
        data_sha256=_sha256(directory / "eval.jsonl"), prompt_sha256=_digest(prompts),
        evaluator_sha256=_sha256(Path(__file__)),
        sources={module.__name__: _sha256(Path(module.__file__)) for module in (
            practice, exam, exam.exam, exam.omni_decode, exam.omni_source_decode,
            exam.omni_sweep_decode, exam.rollout, exam.objectives, exam.rlvr_verifiers,
        )},
    )
    return rows, prompts, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--practice-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    tok = _math_tokenizer()
    identity = checkpoint_identity(args.checkpoint)
    rows, prompts, settings = prepare(args.practice_dir, tok)
    if args.preflight:
        report = dict(preflight=True, complete=False, checkpoint=identity, n=len(rows),
                      protocol=settings, protocol_sha256=_digest(settings))
    else:
        report = exam.evaluate(args.checkpoint, identity, tok, rows, prompts, settings)
    publish(args.output, report)
    print(json.dumps(report.get("summary", report), sort_keys=True))


if __name__ == "__main__":
    main()

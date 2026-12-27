# SPDX-License-Identifier: Apache-2.0
"""One greedy numeric short answer per English diagnostic item, no tools or retries.

python tools/eval_atsa_skill_exam.py --checkpoint DIR --preflight
python tools/eval_atsa_skill_exam.py --checkpoint DIR --output NEW.json [--k 2]

--per-module 10 gives a fixed, balanced 100-item subset with intact pairs.
Python and debugging questions measure reading/prediction, not sandbox recovery.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src import omni_decode, omni_source_decode, omni_sweep_decode, rlvr_verifiers
from src import runtime_config as runtime
from src.core.blocks import VOCAB
from src.phase_trainer_common import resolve_chat_stop_ids
from src.rl_v3 import objectives, rollout
from src.rl_v3.evaluation import _digest, _sha256
from tools import atsa_skill_exam as exam
from tools.build_verified_rl_admission import _math_tokenizer
from tools.eval_advanced_math import checkpoint_identity
from tools.eval_target_shift import publish
from tools.infer_omni_modal import serialize_prompt


INSTRUCTION = (
    "Return only the final number. Use an integer for whole numbers, otherwise a reduced "
    "fraction p/q. No units, code, or explanation."
)
THINK_IDS = (rlvr_verifiers.THINK_START_TOKEN_ID, rlvr_verifiers.THINK_END_TOKEN_ID)
PAIR_VARIANTS = {"equivalent": ("equation", "story"), "contrast": ("a", "b")}


def _exam_digest(rows):
    """Same canonical JSONL byte stream as atsa_skill_exam.publish()."""
    digest = sha256()
    for row in rows:
        line = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest.update((line + "\n").encode())
    return digest.hexdigest()


def select_tasks(tasks: list[dict], per_module: int) -> list[dict]:
    """Stratify by template with the same indices on both sides of each pair."""
    templates = defaultdict(list)
    for task in tasks:
        templates[task["module"], task["template_id"]].append(task["task_id"])
    if per_module not in range(10, 101, 10):
        raise ValueError("per-module size must be a multiple of ten in [10,100]")
    if len(templates) != 50 or any(len(ids) != 20 for ids in templates.values()):
        raise ValueError("Expected 50 templates, 20 items each")
    keep = set()
    for ids in templates.values():
        keep.update(sorted(ids)[:per_module // 5])
    selected = [task for task in tasks if task["task_id"] in keep]
    counts = defaultdict(int)
    for row in selected:
        counts[row["module"]] += 1
    if len(keep) != 10 * per_module or len(counts) != 10 or set(counts.values()) != {per_module}:
        raise ValueError("Duplicate IDs or unbalanced module counts")
    pairs = _pairs(selected)
    if len(pairs["equivalent"]) != per_module or len(pairs["contrast"]) != per_module // 2:
        raise ValueError("Wrong number of paired questions")
    return selected


def _pairs(rows: list[dict]) -> dict[str, list[tuple[dict, dict]]]:
    pairs = defaultdict(list)
    for row in rows:
        if row["pair_id"] is not None:
            pairs[row["pair_id"]].append(row)
    grouped = {kind: [] for kind in PAIR_VARIANTS}
    for key, group in pairs.items():
        members = {row["variant"]: row for row in group}
        kind = "equivalent" if "equation" in members else "contrast"
        variants = PAIR_VARIANTS[kind]
        if len(group) != 2 or set(members) != set(variants):
            raise ValueError(f"Broken pair {key}")
        left, right = (members[v] for v in variants)
        if (left["answer"] == right["answer"]) != (kind == "equivalent"):
            raise ValueError(f"Inconsistent pair answers for {key}")
        grouped[kind].append((left, right))
    return grouped


def prepare(tok, *, per_module: int, k: str, batch_size: int, max_new_tokens: int):
    bank = exam.make_exam()
    tasks = select_tasks(bank, per_module)
    prompts = []
    for task in tasks:
        # Project only the question into ChatML, including for paired examples.
        question = task["prompt"]
        if task["split"] != "eval" or "<|" in question or rlvr_verifiers.has_explicit_cot_leak(question):
            raise ValueError(f"Invalid diagnostic item: {task['task_id']}")
        text = serialize_prompt(f"{question}\n\n{INSTRUCTION}")
        ids = tok.encode(text, add_special_tokens=False)
        if not ids or tok.decode(ids, skip_special_tokens=False) != text:
            raise ValueError(f"Prompt failed round trip: {task['task_id']}")
        prompts.append(ids)
    if len(set(map(tuple, prompts))) != len(tasks):
        raise ValueError("Duplicate diagnostic prompts")
    eos, _ = resolve_chat_stop_ids(tok)
    schedule, = rollout.parse_k_schedule(k)
    protocol = dict(
        schema="atsa-skill-exam-direct-v1", instruction=INSTRUCTION, per_module=per_module,
        draws=1, temperature=0.0, tools=False, max_new_tokens=max_new_tokens,
        batch_size=batch_size, logits_dtype="fp32", compact_interval=8,
        seed=20261228, k=k, num_loops=schedule.num_loops, early_stop_eps=schedule.early_stop_eps,
        eos_ids=sorted(eos), blocked_ids=list(THINK_IDS),
        exam_sha256=_exam_digest(bank), subset_sha256=_exam_digest(tasks), prompt_sha256=_digest(prompts),
        tokenizer_sha256=_sha256(runtime.DONOR_DIR / "tokenizer.json"),
        evaluator_sha256=_sha256(Path(__file__)),
        sources={module.__name__: _sha256(Path(module.__file__)) for module in (
            exam, omni_decode, omni_source_decode, omni_sweep_decode, rollout, objectives, rlvr_verifiers,
        )},
    )
    return tasks, prompts, protocol


def record(tok, task, prompt, generated, protocol):
    eos = protocol["eos_ids"]
    stops = eos + protocol["blocked_ids"]
    limit = protocol["max_new_tokens"]
    if (not 0 < len(generated) <= limit
            or any(type(t) is not int or not 0 <= t < VOCAB for t in generated)
            or any(t in stops for t in generated[:-1])
            or (len(generated) < limit and generated[-1] not in stops)):
        raise ValueError(f"Invalid decode boundaries for {task['task_id']}")
    stopped = generated[-1] in stops
    body = generated[:-1] if stopped else generated
    text = tok.decode(body, skip_special_tokens=False)
    leaked = rlvr_verifiers.has_explicit_cot_leak(text, generated)
    repeated = objectives.has_repetition_collapse(text)
    # Some tokenizers silently discard padded rows of the output vocabulary.
    unmapped = any(token >= len(tok) for token in body)
    accepted = generated[-1] in eos and not (leaked or repeated or unmapped)
    value = exam.parse_answer(text) if accepted else None
    correct = accepted and exam.grade(text, task["answer"])
    if correct != (value == task["answer"]):
        raise ValueError("Inconsistent diagnostic parser and scorer")
    return dict(
        task_id=task["task_id"], module=task["module"], template_id=task["template_id"],
        level=task["level"], pair_id=task["pair_id"], variant=task["variant"],
        prompt=task["prompt"], answer=task["answer"], prompt_ids=prompt, generated_ids=generated,
        response=None if leaked else text, generated_tokens=len(generated), truncated=not stopped,
        cot_leaked=leaked, repeated=repeated, unmapped=unmapped, prediction=value,
        valid=value is not None, correct=correct,
    )


def _metrics(rows):
    counts = {key: sum(row[key] for row in rows) for key in (
        "correct", "valid", "truncated", "repeated", "cot_leaked", "unmapped", "generated_tokens",
    )}
    n = len(rows)
    return dict(n=n, **counts, accuracy=counts["correct"] / n, valid_rate=counts["valid"] / n)


def summarize(rows):
    summary = {"overall": _metrics(rows), "pairs": {}}
    for field in ("module", "level", "template_id"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[field]].append(row)
        summary[f"by_{field}"] = {key: _metrics(group) for key, group in sorted(groups.items())}
    for kind, pairs in _pairs(rows).items():
        left_name, right_name = PAIR_VARIANTS[kind]
        summary["pairs"][kind] = {
            "n": len(pairs),
            "both_correct": sum(a["correct"] and b["correct"] for a, b in pairs),
            f"only_{left_name}": sum(a["correct"] and not b["correct"] for a, b in pairs),
            f"only_{right_name}": sum(b["correct"] and not a["correct"] for a, b in pairs),
            "both_wrong": sum(not a["correct"] and not b["correct"] for a, b in pairs),
            "both_valid": sum(a["valid"] and b["valid"] for a, b in pairs),
            "same_value": sum(a["valid"] and a["prediction"] == b["prediction"] for a, b in pairs),
        }
    return summary


@torch.no_grad()
def evaluate(checkpoint, identity, tok, tasks, prompts, protocol):
    started = time.monotonic()
    runtime.configure_torch(torch)
    torch.manual_seed(protocol["seed"])
    device = torch.device(runtime.DEVICE)
    engine, features = rollout.load_and_configure_rl_v3_engine(
        checkpoint, device=device, gradient_checkpointing=False,
        default_num_loops=protocol["num_loops"], early_stop_eps=protocol["early_stop_eps"],
    )
    if checkpoint_identity(checkpoint) != identity:
        raise ValueError("Checkpoint changed during load")
    engine.eval().requires_grad_(False)
    batch = protocol["batch_size"]
    limit = protocol["max_new_tokens"]
    stops = protocol["eos_ids"] + protocol["blocked_ids"]
    decoder = omni_decode.PersistentRolloutEngine(
        SimpleNamespace(engine=engine), max_batch_size=batch, max_sensory_groups=batch,
        max_seq_cap=max(map(len, prompts)) + limit, logits_dtype=protocol["logits_dtype"],
        buckets=(32, 16, 8), top_k=1,
    )
    records = []
    for start in range(0, len(tasks), batch):
        inputs = prompts[start:start + batch]
        outputs = decoder.generate_grouped(
            inputs, group_size=1, max_new_tokens=limit, temperature=0.0, top_p=1.0,
            stop_ids=stops, compact_interval=protocol["compact_interval"],
        )
        for task, ids, tokens in zip(tasks[start:start + batch], inputs, outputs, strict=True):
            records.append(record(tok, task, ids, tokens, protocol))
        print(f"[skill-exam] {checkpoint.name} K={protocol['k']} {len(records)}/{len(tasks)}", flush=True)
    elapsed = time.monotonic() - started
    return dict(
        complete=True, checkpoint=identity, protocol=protocol, protocol_sha256=_digest(protocol),
        features=features, records=records, records_sha256=_digest(records), summary=summarize(records),
        elapsed_s=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true", help="Validate the exam and weights on CPU")
    parser.add_argument("--per-module", type=int, choices=range(10, 101, 10), default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--k", choices=("1", "2", "4", "adaptive"), default="adaptive")
    args = parser.parse_args()
    if not args.preflight and not args.output:
        parser.error("--output NEW.json is required for generation")
    if args.output and os.path.lexists(args.output):
        parser.error(f"refusing to overwrite {args.output}")
    if not 1 <= args.batch_size <= 64 or not 1 <= args.max_new_tokens <= 2048:
        parser.error("batch size must be 1..64 and generation limit must be 1..2048")
    tok = _math_tokenizer()
    tasks, prompts, protocol = prepare(
        tok, per_module=args.per_module, k=args.k, batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    identity = checkpoint_identity(args.checkpoint)
    if args.preflight:
        report = dict(complete=False, preflight=True, checkpoint=identity, protocol=protocol,
                      protocol_sha256=_digest(protocol), n=len(tasks), max_prompt_tokens=max(map(len, prompts)))
    else:
        report = evaluate(args.checkpoint, identity, tok, tasks, prompts, protocol)
    if args.output:
        publish(args.output, report)
    print(json.dumps(report["summary"]["overall"] if report["complete"] else report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

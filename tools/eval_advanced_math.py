# SPDX-License-Identifier: Apache-2.0
"""Greedy tool-enabled evaluation of the three independent advanced math families.

python tools/eval_advanced_math.py --data-dir RELEASE --preflight [--checkpoint STEP]
python tools/eval_advanced_math.py --data-dir RELEASE --checkpoint STEP --output NEW.json
python tools/eval_advanced_math.py --compare BEFORE.json AFTER.json [--output NEW.json]
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import random
import re
import sys
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from safetensors import safe_open
import torch

from src import rlvr_verifiers, runtime_config as runtime
from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS
from src.rl_v3.envs import SharedRLToolResources, _single_number, build_track_prompt_ids
from src.rl_v3.evaluation import _Counts, _digest, _isolated_policy, _sha256
from src.rl_v3.rollout import (
    BUDGET_HIT_FIELDS, PYTHON_EVENTS, load_and_configure_rl_v3_engine, max_prompt_tokens,
    rollout_multiplexed_wave,
)
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.tasks import load_admitted_manifest
from tools import eval_target_shift, verified_rl_advanced_math as math
from tools.build_verified_rl import FILES, _problem_keys, read_advanced_math_holdout
from tools.build_verified_rl_admission import _math_tokenizer

LEVELS = ("L4", "L5", "L6")
WAVE_SIZE = 12
WORKERS = 4
SCHEMA = "atsa-advanced-math-greedy-v1"
DECODE = eval_target_shift.DECODE
SEED = eval_target_shift.SEED


def checkpoint_identity(directory: Path) -> dict:
    manifest_path = directory / "manifest.json"
    model_path = directory / "model.safetensors"
    manifest = json.loads(manifest_path.read_bytes())
    model = manifest.get("model", {})
    step = manifest.get("step")
    rollout_round = manifest.get("metadata", {}).get("rollout_round")
    if (manifest.get("schema") != CHECKPOINT_SCHEMA or model.get("file") != model_path.name
            or type(step) is not int or step < 0 or not model.get("tensors")):
        raise ValueError("Invalid evaluation checkpoint manifest")
    label = re.fullmatch(r"step-(\d+)(?:-round-(\d+))?", directory.name)
    if label and (int(label[1]) != step or (label[2] and int(label[2]) != rollout_round)):
        raise ValueError("Checkpoint step or round differs from its directory")
    # Read tensor descriptors through a CPU memory map, without restoring an optimizer.
    with safe_open(str(model_path), framework="pt", device="cpu") as weights:
        if set(weights.keys()) != set(model["tensors"]):
            raise ValueError("Checkpoint tensor inventory differs")
        for name, descriptor in model["tensors"].items():
            tensor = weights.get_tensor(name)
            if list(tensor.shape) != descriptor["shape"] or str(tensor.dtype) != descriptor["dtype"]:
                raise ValueError(f"Checkpoint tensor differs: {name}")
    digest = _sha256(model_path)
    if model.get("sha256", digest) != digest:
        raise ValueError("Checkpoint model digest differs")
    return dict(name=directory.name, step=step, rollout_round=rollout_round,
                manifest_sha256=_sha256(manifest_path), model_sha256=digest)


def prepare(directory: Path, tok):
    manifest = load_admitted_manifest(directory)
    tasks = read_advanced_math_holdout(directory, manifest)
    expected = [level for level in LEVELS for _ in range(WAVE_SIZE)]
    if [task["capability_level"] for task in tasks] != expected:
        raise ValueError("Expected twelve holdouts per level, ordered L4 to L6")
    task_ids = {task["task_id"] for task in tasks}
    templates = {task["template_id"] for task in tasks}
    keys = set().union(*(_problem_keys(task["prompt"]) for task in tasks))
    for name in FILES:
        with (directory / name).open("rb") as stream:
            for row in map(json.loads, stream):
                if (row["task_id"] in task_ids or row["template_id"] in templates
                        or keys.intersection(_problem_keys(row["prompt"]))):
                    raise ValueError(f"Advanced math holdout overlaps {name}")

    limit = max_prompt_tokens(DECODE["max_episode_tokens"], DECODE["max_turn_tokens"])
    prompts = []
    for task in tasks:
        # The model receives this public projection. Only the environment needs the full task.
        public = {k: task[k] for k in ("prompt", "rl_track", "verifier_type")}
        ids = build_track_prompt_ids(tok, public)
        text = tok.decode(ids, skip_special_tokens=False)
        gold = task["ground_truth"]
        if (not 0 < len(ids) <= limit or ids != build_track_prompt_ids(tok, task)
                or text.count(task["prompt"]) != 1 or "run_python" not in text
                or re.search(rf"(?<![0-9/]){re.escape(gold)}(?![0-9/])", text)):
            raise ValueError(f"Invalid or contaminated prompt for {task['task_id']}")
        if (rlvr_verifiers.score_verifiable_task(task, gold) != 1
                or rlvr_verifiers.score_verifiable_task(task, rf"-\boxed{{{gold}}}") != 0):
            raise ValueError("Strict numeric verifier unavailable")
        prompts.append(ids)
    if len(set(map(tuple, prompts))) != len(tasks):
        raise ValueError("Duplicate encoded holdout prompt")
    protocol = dict(
        schema=SCHEMA, dataset_sha256=manifest["advanced_math_holdout"]["sha256"],
        manifest_sha256=_sha256(directory / "manifest.json"),
        task_ids=[t["task_id"] for t in tasks], prompt_sha256=_digest(prompts),
        eos_ids=sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}),
        seed=SEED, wave_size=WAVE_SIZE, decode=DECODE, sandbox_workers=WORKERS,
        max_loops=4, early_stop_eps=DEFAULT_ADAPTIVE_STOP_EPS,
        knowledge_sha256=_sha256(runtime.KNOWLEDGE_DB), evaluator_sha256=_sha256(Path(__file__)),
        recorder_sha256=_sha256(Path(eval_target_shift.__file__)),
        verifier_sha256=_sha256(Path(rlvr_verifiers.__file__)),
    )
    return tasks, prompts, protocol


def _submitted_value(text: str | None) -> str | None:
    if not text:
        return None
    field = rlvr_verifiers._single_number_field(text)
    number = _single_number(re.sub(r"\s+", "", field.replace(",", "")), answer=True)
    if number is None or not rlvr_verifiers._verify_exact_number(
        text, str(number), integer=number.denominator == 1, single=True,
    ):
        return None
    return str(number)


def record(tok, task, prompt, episode, resources):
    # This replays the entire terminal submission, including structured submit calls.
    row = eval_target_shift.record(tok, task, prompt, episode, resources)
    row["submitted_value"] = _submitted_value(row["final_answer"])
    if row["reward"] != int(row["submitted_value"] == task["ground_truth"]):
        raise ValueError("Parsed value disagrees with the strict terminal reward")
    return row


def _metrics(rows: list[dict]) -> dict:
    counts = _Counts()
    for row in rows:
        counts.add_episode(row)
    metrics = dict(
        episodes=len(rows), correct=sum(int(r["reward"]) for r in rows),
        valid_values=sum(r["submitted_value"] is not None for r in rows),
        tool_calls=counts.tool_successes + counts.tool_errors,
    )
    for key in ("tool_successes", "tool_errors", "tool_rejections", "protocol_errors", "generated_tokens",
                "budget_exhausted", "terminal_truncated", "terminal_token_truncated", "recovered_token_truncations"):
        metrics[key] = getattr(counts, key)
    for key in ("python_called", *PYTHON_EVENTS, *BUDGET_HIT_FIELDS):
        metrics[key] = sum(bool(row[key]) for row in rows)
    return metrics


def summarize(rows: list[dict]) -> dict:
    expected = list(math.advanced_math_holdout())
    for task, row in zip(expected, rows, strict=True):
        if any(row.get(key) != task[key] for key in ("task_id", "capability_level", "ground_truth")):
            raise ValueError("Missing, duplicated or altered advanced math holdout")
    return {
        "overall": _metrics(rows),
        "by_level": {level: _metrics([r for r in rows if r["capability_level"] == level]) for level in LEVELS},
    }


def evaluate(checkpoint, tok, tasks, prompts, protocol, identity):
    started = time.monotonic()
    runtime.configure_torch(torch)
    dev = torch.device(runtime.DEVICE)
    torch.manual_seed(SEED)
    engine, features = load_and_configure_rl_v3_engine(checkpoint, device=dev, gradient_checkpointing=False)
    if checkpoint_identity(checkpoint) != identity:
        raise ValueError("Evaluation checkpoint changed during load")
    records = []
    with _isolated_policy(engine, dev):
        for start in range(0, len(tasks), WAVE_SIZE):
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            batch = tasks[start:start + WAVE_SIZE]
            prefixes = prompts[start:start + WAVE_SIZE]
            with closing(SharedRLToolResources(max_workers=WORKERS, knowledge_db_path=runtime.KNOWLEDGE_DB)) as tools:
                groups = rollout_multiplexed_wave(
                    engine, tok, batch, tools, prompt_ids=prefixes, dev=dev,
                    eos_ids=frozenset(protocol["eos_ids"]), seed=SEED, **DECODE,
                )
                for task, prefix, (ep,) in zip(batch, prefixes, groups, strict=True):
                    records.append(record(tok, task, prefix, ep, tools))
            print(f"[advanced-math] {checkpoint.name} {len(records)}/{len(tasks)}", flush=True)
    return dict(checkpoint=identity, protocol=protocol, protocol_sha256=_digest(protocol), complete=True,
                records=records, summary=summarize(records), features=features, elapsed_s=time.monotonic() - started)


def preflight(tok, tasks, protocol, identity):
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as tools:
        for task in tasks:
            math.checked_math_episode(task, tools, tok)
    return dict(preflight=True, checkpoint=identity, protocol=protocol, protocol_sha256=_digest(protocol),
                summary=dict(verified_references=len(tasks), by_level=Counter(t["capability_level"] for t in tasks)))


def compare(before_path: Path, after_path: Path) -> dict:
    before, after = (json.loads(path.read_bytes()) for path in (before_path, after_path))
    for report in (before, after):
        if (report.get("complete") is not True or report["protocol"]["schema"] != SCHEMA
                or report["protocol_sha256"] != _digest(report["protocol"])
                or report["summary"] != summarize(report["records"])):
            raise ValueError("Invalid advanced math report")
    if before["protocol_sha256"] != after["protocol_sha256"]:
        raise ValueError("Advanced math evaluation protocols differ")
    delta = {}
    for level in ("overall", *LEVELS):
        left, right = [r["summary"]["overall"] if level == "overall" else r["summary"]["by_level"][level]
                       for r in (before, after)]
        delta[level] = {key: right[key] - left[key] for key in left}
    return dict(protocol_sha256=before["protocol_sha256"], before=before["checkpoint"], after=after["checkpoint"],
                summary=dict(before=before["summary"], after=after["summary"], delta=delta))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.output and os.path.lexists(args.output):
        parser.error(f"refusing to overwrite {args.output}")
    if args.compare:
        if args.data_dir or args.checkpoint:
            parser.error("--compare takes two completed evaluation reports only")
        report = compare(*args.compare)
    else:
        if not args.data_dir or (not args.preflight and not (args.checkpoint and args.output)):
            parser.error("expected --data-dir and either --preflight or --checkpoint with --output")
        if not is_bwrap_available():
            raise RuntimeError("Advanced math requires the training sandbox")
        identity = checkpoint_identity(args.checkpoint) if args.checkpoint else None
        tok = _math_tokenizer()
        tasks, prompts, protocol = prepare(args.data_dir, tok)
        if args.preflight:
            report = preflight(tok, tasks, protocol, identity)
        else:
            report = evaluate(args.checkpoint, tok, tasks, prompts, protocol, identity)
    if args.output:
        eval_target_shift.publish(args.output, report)
    print(json.dumps(report["summary"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

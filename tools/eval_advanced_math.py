# SPDX-License-Identifier: Apache-2.0
"""Greedy tool-enabled evaluation of the three independent advanced math families.

python tools/eval_advanced_math.py --data-dir RELEASE --preflight [--checkpoint STEP]
python tools/eval_advanced_math.py --data-dir RELEASE --checkpoint STEP --output NEW.json
python tools/eval_advanced_math.py --compare BEFORE.json AFTER.json [--output NEW.json]

Comparison checks the recorded tasks, token accounting, tool events and grading
offline. Authenticating weights, decoding tokens and verifying tool execution
independently require the original checkpoints, tokenizer and environment.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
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
from src.rl_v3.envs import (
    EpisodeEnvSession, SharedRLToolResources, _python_error_kind, _single_number, build_track_prompt_ids,
    parse_python_tool_call,
)
from src.rl_v3.evaluation import _Counts, _digest, _episode_record, _isolated_policy, _sha256
from src.rl_v3.objectives import score_rl_v3_episode
from src.rl_v3.rollout import (
    BUDGET_HIT_FIELDS, PYTHON_EVENTS, _recovery_events, load_and_configure_rl_v3_engine, max_prompt_tokens,
    rollout_multiplexed_wave,
)
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.tasks import load_admitted_manifest
from tools import eval_target_shift, verified_rl_advanced_math as math
from tools.analyze_target_shift import last_python
from tools.build_verified_rl import FILES, _canonical, _problem_keys, read_advanced_math_holdout
from tools.build_verified_rl_admission import _math_tokenizer

LEVELS = ("L4", "L5", "L6")
WAVE_SIZE = 12
WORKERS = 4
SCHEMA = "atsa-advanced-math-greedy-v1"
DECODE = eval_target_shift.DECODE
SEED = eval_target_shift.SEED


def _protocol_settings(tasks):
    return dict(schema=SCHEMA, task_ids=[task["task_id"] for task in tasks], seed=SEED,
                wave_size=WAVE_SIZE, decode=DECODE, sandbox_workers=WORKERS,
                max_loops=4, early_stop_eps=DEFAULT_ADAPTIVE_STOP_EPS)


def _check_label(name, step, rollout_round):
    label = re.fullmatch(r"step-(\d+)(?:-round-(\d+))?", name)
    if label and (int(label[1]) != step or (label[2] and int(label[2]) != rollout_round)):
        raise ValueError("Checkpoint step or round differs from its directory")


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
    _check_label(directory.name, step, rollout_round)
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
        **_protocol_settings(tasks), dataset_sha256=manifest["advanced_math_holdout"]["sha256"],
        manifest_sha256=_sha256(directory / "manifest.json"), prompt_sha256=_digest(prompts),
        eos_ids=sorted({tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}),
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


def _check_fields(row, expected):
    # JSON distinguishes booleans from integer counts, unlike dict equality.
    if _canonical({key: row[key] for key in expected}) != _canonical(expected):
        raise ValueError(f"Inconsistent advanced math fields for {row.get('task_id', 'protocol')}")


class _RecordedSession(EpisodeEnvSession):
    """Replay parsing and admission with recorded receipts. Never dispatch report text."""

    status: str
    result: str | None

    def _execute_chatml_tool(self, parsed):
        if parsed.name == "run_python":
            self.python_results[-1] = self.result
            if self.result is None:
                # The only Python dispatch without a result tag is an empty code argument.
                return "", True
        return "", self.status == "error"


def _check_feedback(feedback, outcome, status, result):
    prefix = "\n<|im_start|>tool\n"
    suffix = "<|im_end|>\n<|im_start|>assistant\n"
    block = feedback.removeprefix("<|im_end|>")
    if not block.startswith(prefix) or not block.endswith(suffix):
        raise ValueError("Invalid ChatML feedback envelope")
    if status == "error" and result is not None:
        # step_turn appends a warning on the second identical failure. The recorded
        # error tag is computed before that warning and before any further clipping.
        body = block[len(prefix):-len(suffix)].removesuffix(outcome.observation_text)
        if "...[truncated " not in body and _python_error_kind(body) != result:
            raise ValueError("Python error tag disagrees with recorded feedback")


def _check_trajectory(row, session, eos):
    ids, mask = row["input_ids"], row["target_mask"]
    cursor = row["prompt_tokens"]
    limit = DECODE["max_episode_tokens"]
    loops = row["mean_loops"]
    if type(loops) not in (int, float) or not 1 <= loops <= 4:
        raise ValueError("Invalid mean loop count")
    if (not isinstance(ids, list) or not isinstance(mask, list) or len(ids) != len(mask)
            or type(cursor) is not int or not 0 < cursor < len(ids) <= limit or any(mask[:cursor])
            or cursor > max_prompt_tokens(limit, DECODE["max_turn_tokens"])
            or any(type(x) is not int or x < 0 for x in ids) or any(type(x) is not bool for x in mask)
            or not 1 <= len(row["turns"]) <= DECODE["max_turns"]):
        raise ValueError("Invalid evaluation token or turn inventory")
    last_value = last_python(row)
    token_hit = context_hit = False
    turns = zip(row["turns"], row["turn_token_counts"], row["turn_truncated"],
                row["turn_tool_status"], row["python_results"], strict=True)
    for index, (turn, size, cut, status, result) in enumerate(turns, 1):
        end = cursor + size
        budget = min(DECODE["max_turn_tokens"], limit - cursor)
        if size > budget or (cut and size != budget) or end > len(ids) or not all(mask[cursor:end]):
            raise ValueError("Invalid evaluation assistant span")
        if any(token in eos for token in ids[cursor:end - 1]) or (cut and ids[end - 1] in eos):
            raise ValueError("Unexpected stop token inside assistant span")
        token_hit |= cut and size == DECODE["max_turn_tokens"]
        context_hit |= cut and size < DECODE["max_turn_tokens"]
        session.status, session.result = status, result
        calls = session.tool_calls_count
        final_turn = index == DECODE["max_turns"]
        outcome = session.step_turn(turn["assistant"], ids[cursor:end], is_final_allowed_turn=final_turn,
                                    truncated=cut, allow_truncation_retry=end + 256 < limit)
        dispatched = session.tool_calls_count > calls
        rejected = outcome.is_tool_call and not cut and not dispatched
        python_call = dispatched and parse_python_tool_call(turn["assistant"]) is not None
        if (dispatched != (status in ("ok", "error")) or rejected != (status == "rejected")
                or (dispatched and outcome.had_error != (status == "error"))
                or python_call != (result is not None)):
            raise ValueError("Tool status disagrees with recorded action")
        cursor = end
        while cursor < len(mask) and not mask[cursor]:
            cursor += 1
        last = index == len(row["turns"])
        has_feedback = cursor > end
        if has_feedback != bool(turn["feedback_chatml"]) or has_feedback == last or (outcome.done and not last):
            raise ValueError("Invalid evaluation feedback boundary")
        if has_feedback:
            if cursor + 16 >= limit:
                raise ValueError("Insufficient context for a continuation after feedback")
            _check_feedback(turn["feedback_chatml"], outcome, status, result)

    # An unfinished last action can only end early if its feedback no longer fits.
    count_hit = final_turn and rejected
    if (cursor != len(ids) or type(row["reward"]) not in (int, float)
            or row["reward"] != score_rl_v3_episode(session.task, session)
            or row["reward"] != int(row["submitted_value"] == session.task["ground_truth"])):
        raise ValueError("Incomplete trajectory or inconsistent terminal reward")
    session._last_python_value = _single_number(last_value) if last_value is not None else None
    blocked = session.cot_leaked or session.ended_on_tool_call or session.truncated or session.had_repetition_collapse
    final = None if blocked else session.final_answer_text
    _check_fields(row, dict(
        generated_sha256=_episode_record(row)["generated_sha256"], context_tokens=len(ids),
        protocol_errors=session.protocol_errors, turn_had_error=session.turn_had_error,
        cot_leaked=session.cot_leaked, ended_on_tool_call=session.ended_on_tool_call,
        budget_exhausted=count_hit or not outcome.done, context_limit_hit=context_hit or not outcome.done,
        turn_count_limit_hit=count_hit, turn_token_limit_hit=token_hit,
        tool_calls=session.tool_calls_count, python_called=any(session.python_results),
        python_answer_match=session.python_answer_match, **_recovery_events(session, row["turn_tool_status"]),
        final_answer=final, submitted_value=_submitted_value(final),
    ))
    if not session.cot_leaked and not session.ended_on_tool_call:
        _check_fields(row, {"answer_preview": session.final_answer_text[:512]})
    elif "answer_preview" in row:
        raise ValueError("Unexpected answer preview on blocked submission")
    return ids[:row["prompt_tokens"]]


def _check_report(report, tasks, resources):
    protocol = report["protocol"]
    checkpoint = report["checkpoint"]
    step, rnd = checkpoint["step"], checkpoint["rollout_round"]
    _check_label(checkpoint["name"], step, rnd)
    if type(step) is not int or step < 0 or (rnd is not None and (type(rnd) is not int or rnd < 0)):
        raise ValueError("Invalid checkpoint identity")
    for key in ("manifest_sha256", "model_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", checkpoint[key]):
            raise ValueError(f"Invalid checkpoint {key}")
    if (report["complete"] is not True or report["protocol_sha256"] != _digest(protocol)
            or _canonical(report["summary"]) != _canonical(summarize(report["records"]))):
        raise ValueError("Invalid advanced math report")
    prompts = []
    for row, task in zip(report["records"], tasks, strict=True):
        _check_fields(row, task)
        session = _RecordedSession(task, resources, max_truncation_retries=DECODE["max_truncation_retries"])
        with closing(session):
            prompts.append(_check_trajectory(row, session, protocol["eos_ids"]))
    if protocol["prompt_sha256"] != _digest(prompts):
        raise ValueError("Invalid advanced math prompt digest")


def _paired(before, after):
    events = ("correct", "valid_values", "python_called", "python_succeeded", "python_failed",
              "python_retried", "python_retry_succeeded", "python_final_value_match", "terminal_truncated")
    overall = {key: Counter() for key in events}
    by_level = {level: {key: Counter() for key in events} for level in LEVELS}
    pairs = []
    for left, right in zip(before, after, strict=True):
        level = left["capability_level"]
        first, second = _metrics([left]), _metrics([right])
        for key in events:
            transition = f"{first[key]}->{second[key]}"
            overall[key][transition] += 1
            by_level[level][key][transition] += 1
        pairs.append(dict(task_id=left["task_id"], capability_level=level, before=first, after=second))
    return dict(overall=overall, by_level=by_level, by_task=pairs)


def compare(before_path: Path, after_path: Path) -> dict:
    before, after = (json.loads(path.read_bytes()) for path in (before_path, after_path))
    if (before["protocol_sha256"] != after["protocol_sha256"]
            or _canonical(before["features"]) != _canonical(after["features"])):
        raise ValueError("Advanced math evaluation protocols differ")
    features = before["features"]
    flags = ("has_rms_gate", "has_moe", "has_loop_step", "has_loop_refine", "has_loop_specialization")
    counts = ("language_tensors", "bridge_tensors_in_source", "total_checkpoint_tensors", "max_loop_slots",
              "promoted_fp32_elems")
    if (not isinstance(features, dict) or any(type(features.get(key)) is not bool for key in flags)
            or any(type(features.get(key)) is not int or features[key] < 0 for key in counts)
            or not features["max_loop_slots"] or not features["language_tensors"]
            or features["total_checkpoint_tensors"] < features["language_tensors"] + features["bridge_tensors_in_source"]):
        raise ValueError("Invalid evaluation engine features")
    protocol = before["protocol"]
    tasks = list(math.advanced_math_holdout())
    dataset = "".join(_canonical(task) + "\n" for task in tasks)
    _check_fields(protocol, dict(**_protocol_settings(tasks), dataset_sha256=sha256(dataset.encode()).hexdigest()))
    eos = protocol["eos_ids"]
    if not 1 <= len(eos) <= 2 or any(type(x) is not int or x < 0 for x in eos) or eos != sorted(set(eos)):
        raise ValueError("Invalid stop token ids")
    for key in ("manifest_sha256", "knowledge_sha256", "evaluator_sha256", "recorder_sha256", "verifier_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", protocol[key]):
            raise ValueError(f"Invalid protocol {key}")
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        for report in (before, after):
            _check_report(report, tasks, resources)
    previous, current = before["checkpoint"], after["checkpoint"]
    first, last = previous["rollout_round"], current["rollout_round"]
    if (previous["model_sha256"] == current["model_sha256"] or previous["manifest_sha256"] == current["manifest_sha256"]
            or previous["step"] >= current["step"] or (first is not None and last is not None and first >= last)):
        raise ValueError("Expected distinct checkpoints in increasing training order")
    delta = {}
    for level in ("overall", *LEVELS):
        left, right = [r["summary"]["overall"] if level == "overall" else r["summary"]["by_level"][level]
                       for r in (before, after)]
        delta[level] = {key: right[key] - left[key] for key in left}
    return dict(protocol_sha256=before["protocol_sha256"], before=previous, after=current,
                paired=_paired(before["records"], after["records"]),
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

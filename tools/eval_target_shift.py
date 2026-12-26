# SPDX-License-Identifier: Apache-2.0
"""Offline greedy target-shift diagnostic. Run once per checkpoint.

python tools/eval_target_shift.py --audit VERIFIED_DIR REPLAY_DIR
python tools/eval_target_shift.py --checkpoint STEP_DIR --output NEW_REPORT.json

Each scenario occurs once per wave. A new rollout resets every cache and
workspace. Neither the other question nor either answer enters the prompt.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from fractions import Fraction
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from transformers import AutoTokenizer

from src import runtime_config as runtime
from src.rl_v3.envs import (
    EpisodeEnvSession, SharedRLToolResources, _single_number, build_track_prompt_ids,
    validate_rl_tokenizer,
)
from src.rl_v3.evaluation import _Counts, _DECODE, _digest, _episode_record, _isolated_policy, _sha256
from src.rl_v3.objectives import has_repetition_collapse, score_rl_v3_episode
from src.rl_v3.rollout import load_and_configure_rl_v3_engine, rollout_multiplexed_wave
from src.rl_v3.targeted_replay import TargetedReplay
from src.rl_v3.tasks import TIER_FILES, load_admitted_manifest
from src.rlvr_verifiers import _exact_final_value, _verify_exact_number

DATA = Path(__file__).with_name("target_shift.json")
FAMILIES = ("inspection", "tank", "recorder", "springs", "microstates", "walk_time")
FORMAT = "Return a single exact number without units, as an integer or a fraction in lowest terms."
SEED = 20261225
DECODE = {**_DECODE, "temperature": 0.0, "group_size": 1, "max_truncation_retries": 2,
          "compute_decode_logprobs": False, "collect_sampling_stats": False, "adaptive_graph_stop": False}


def prepare(tok):
    pairs = json.loads(DATA.read_text(encoding="utf-8"))
    if Counter(pair["family"] for pair in pairs) != {family: 2 for family in FAMILIES}:
        raise ValueError("expected two conditions per family")
    if any(len({pair[key] for pair in pairs}) != 12 for key in ("pair_id", "scenario")):
        raise ValueError("duplicate pair or condition")
    tasks, prompts = [], []
    for target in (0, 1):
        for pair in pairs:
            answers = pair["answers"]
            questions = pair["questions"]
            if not (len(answers) == len(set(answers)) == len(questions) == len(set(questions)) == 2):
                raise ValueError("each condition needs two distinct questions and answers")
            gold = answers[target]
            if str(Fraction(gold)) != gold:
                raise ValueError(f"noncanonical answer {gold!r}")
            family = pair["family"]
            track = "stem_logic_long" if family in ("springs", "microstates") else "math_tir"
            prompt = f"{pair['scenario']} {questions[target]} {FORMAT}"
            # Encode from an allowlist of public fields, before attaching the verifier.
            public = dict(prompt=prompt, rl_track=track, verifier_type="math")
            ids = build_track_prompt_ids(tok, public)
            verifier = "exact_fraction" if "/" in gold else "exact_integer"
            task = dict(public, task_id=f"target_shift/{pair['pair_id']}/{target}", pair_id=pair["pair_id"],
                        family=family, target=target, split="eval", ground_truth=gold,
                        verifier_payload={verifier: True})
            if ids != build_track_prompt_ids(tok, task) or tok.decode(ids).count(prompt) != 1:
                raise ValueError("prompt changed when adding private metadata or in tokenization")
            for answer in answers:
                if re.search(rf"(?<![0-9/]){re.escape(answer)}(?![0-9/])", tok.decode(ids)):
                    raise ValueError(f"answer literal in prompt for {task['task_id']}")
            tasks.append(task)
            prompts.append(ids)
    return pairs, tasks, prompts


def corpus_texts(verified, replay, tok):
    load_admitted_manifest(verified)
    for name in [*(f"train/{file}" for file in TIER_FILES.values()), "eval.jsonl"]:
        with (verified / name).open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                yield name, row["prompt"]
    corpus = TargetedReplay(replay, tok.eos_token_id)
    for pool, rows in corpus.pools.items():
        for row in rows:
            start = row["offset"]
            tokens = corpus.tokens[start:start + row["tokens"]]
            # Scan the actual tokens of entire documents, including plain-text CPT.
            yield pool, tok.decode(tokens.tolist(), skip_special_tokens=False)


def narrative(text):
    return " ".join(re.findall(r"[a-z]+|#", re.sub(r"\d+", "#", text.lower())))


def audit(verified, replay, tok, pairs):
    conditions = {pair["pair_id"]: narrative(pair["scenario"]) for pair in pairs}
    counts = Counter()
    longest = dict.fromkeys(conditions, 0)
    starts = defaultdict(list)
    for name, condition in conditions.items():
        words = condition.split()
        for i, word in enumerate(words):
            starts[word].append((name, words[i:]))
    for source, text in corpus_texts(verified, replay, tok):
        counts[source] += 1
        # A full condition match also catches every exact prompt or parameter-only rewrite.
        tokens = narrative(text).split()
        for i, word in enumerate(tokens):
            for name, suffix in starts.get(word, ()):
                width = longest[name]
                if len(suffix) <= width or tokens[i:i + width] != suffix[:width]:
                    continue
                while width < len(suffix) and i + width < len(tokens) and suffix[width] == tokens[i + width]:
                    width += 1
                longest[name] = width
                if width == len(conditions[name].split()):
                    raise ValueError(f"condition or numeric variant already present in {source}: {name}")
    return dict(records=counts, masked_condition_hits=0, longest_masked_word_run=longest,
                dataset_sha256=_sha256(DATA), verified_manifest_sha256=_sha256(verified / "manifest.json"),
                replay_manifest_sha256=_sha256(replay / "manifest.json"),
                replay_tokens_sha256=_sha256(replay / "tokens.bin"))


def submitted_value(text):
    """Require one unambiguous integer or reduced rational for paired error analysis."""
    lines = text.splitlines()
    if len(lines) > 1 and not re.search(r"\\(?:boxed|fbox)\s*\{", text):
        if not re.match(r"\s*final answer\s*:", lines[-1], flags=re.IGNORECASE):
            return None
    if not lines:
        return None
    literal = _exact_final_value(text)
    number = _single_number(re.sub(r"\s+", "", literal.replace(",", "")), answer=True)
    if number is None or not _verify_exact_number(text, str(number), integer=number.denominator == 1):
        return None
    return str(number)


def record(tok, task, prompt, episode, resources):
    row = _episode_record(episode)
    ids, mask = episode["input_ids"], episode["target_mask"]
    if ids[:len(prompt)] != prompt or any(mask[:len(prompt)]) or len(mask) != len(ids):
        raise ValueError("invalid prompt boundary")
    turns = []
    pos = len(prompt)
    for size in row["turn_token_counts"]:
        end = pos + size
        if not all(mask[pos:end]) or end > len(ids):
            raise ValueError("invalid assistant span")
        assistant_ids = ids[pos:end]
        text = tok.decode(assistant_ids, skip_special_tokens=True).strip()
        pos = end
        while pos < len(ids) and not mask[pos]:
            pos += 1
        turns.append(dict(assistant=text, feedback_chatml=tok.decode(ids[end:pos])))
    if not turns or pos != len(ids):
        raise ValueError("incomplete trajectory")
    final = prediction = None
    blocked = (episode["cot_leaked"] or episode["ended_on_tool_call"] or row["budget_exhausted"]
               or row["turn_truncated"][-1] or row["turn_tool_status"][-1] != "none"
               or any(has_repetition_collapse(turn["assistant"]) for turn in turns))
    if not blocked:
        # The rollout preview is capped at 512 chars. Parse the full last turn
        # with dispatch disabled, including structured submit(answer=...) calls.
        with closing(EpisodeEnvSession(task, resources)) as session:
            outcome = session.step_turn(text, assistant_ids, is_final_allowed_turn=True)
            if outcome.is_tool_call or session.final_answer_text[:512] != episode["final_answer_text"]:
                raise ValueError("inconsistent final submission")
            if score_rl_v3_episode(task, session) != row["reward"]:
                raise ValueError("terminal verifier disagrees with rollout")
            final = session.final_answer_text
            prediction = submitted_value(final)
    elif row["reward"]:
        raise ValueError("invalid terminal turn received credit")
    if row["reward"] not in (0, 1):
        raise ValueError("expected binary reward")
    row.update(task, turns=turns, input_ids=ids, target_mask=mask, mean_loops=episode["mean_loops"],
               cot_leaked=episode["cot_leaked"], ended_on_tool_call=episode["ended_on_tool_call"],
               final_answer=final, submitted_value=prediction, tool_calls=episode["tool_calls"])
    return row


def summarize(records):
    counts = _Counts()
    groups = {}
    for row in records:
        counts.add_episode(row)
        groups.setdefault(row["pair_id"], []).append(row)
    if len(groups) != 12 or any([row["target"] for row in group] != [0, 1] for group in groups.values()):
        raise ValueError("missing or duplicate target")
    both = same = 0
    for left, right in groups.values():
        both += int(left["reward"] and right["reward"])
        for row, other in ((left, right), (right, left)):
            row["other_target"] = not row["reward"] and row["submitted_value"] == other["ground_truth"]
        same += (not left["reward"] and not right["reward"] and left["submitted_value"] is not None
                 and left["submitted_value"] == right["submitted_value"])
    summary = dict(episodes=len(records), pairs=len(groups), correct=sum(int(r["reward"]) for r in records),
                   both_correct=both, other_target=sum(r["other_target"] for r in records), same_wrong=same,
                   valid_values=sum(r["submitted_value"] is not None for r in records),
                   tool_calls=counts.tool_successes + counts.tool_errors)
    for key in ("generated_tokens", "tool_successes", "tool_errors", "tool_rejections", "protocol_errors",
                "retry_opportunities", "retry_tool_successes", "retry_successes", "error_recoveries",
                "terminal_truncated", "recovered_token_truncations"):
        summary[key] = getattr(counts, key)
    for key in ("python_called", "python_succeeded", "python_failed", "python_retried", "python_retry_succeeded"):
        summary[key] = sum(bool(row[key]) for row in records)
    return summary


def evaluate(checkpoint, tok, tasks, prompts):
    started = time.monotonic()
    identity = dict(name=checkpoint.name, step=json.loads((checkpoint / "manifest.json").read_bytes())["step"],
                    model_sha256=_sha256(checkpoint / "model.safetensors"))
    eos = frozenset((tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")))
    protocol = dict(schema="atsa-target-shift-v1", dataset_sha256=_sha256(DATA), prompt_sha256=_digest(prompts),
                    task_ids=[task["task_id"] for task in tasks], seed=SEED, wave_size=12, decode=DECODE,
                    eos_ids=sorted(eos), sandbox_workers=4, evaluator_sha256=_sha256(Path(__file__)),
                    knowledge_sha256=_sha256(runtime.KNOWLEDGE_DB))
    runtime.configure_torch(torch)
    dev = torch.device(runtime.DEVICE)
    torch.manual_seed(SEED)
    engine, features = load_and_configure_rl_v3_engine(checkpoint, device=dev, gradient_checkpointing=False)
    records = []
    with _isolated_policy(engine, dev):
        protocol.update(max_loops=engine.sweep2_num_loops, early_stop_eps=engine.sweep2_early_stop_eps)
        for start in (0, 12):
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            batch, prefixes = tasks[start:start + 12], prompts[start:start + 12]
            with closing(SharedRLToolResources(max_workers=4, knowledge_db_path=runtime.KNOWLEDGE_DB)) as resources:
                groups = rollout_multiplexed_wave(engine, tok, batch, resources, prompt_ids=prefixes, dev=dev,
                                                  eos_ids=eos, seed=SEED, **DECODE)
                for task, prefix, (ep,) in zip(batch, prefixes, groups, strict=True):
                    records.append(record(tok, task, prefix, ep, resources))
            print(f"[target-shift] {checkpoint.name} {len(records)}/24 {time.monotonic()-started:.1f}s", flush=True)
    summary = summarize(records)
    return dict(checkpoint=identity, protocol=protocol, protocol_sha256=_digest(protocol), complete=True,
                features=features, records=records, summary=summary, elapsed_s=time.monotonic() - started)


def publish(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)  # Atomic publication, including concurrent no-clobber runs.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--audit", type=Path, nargs=2, metavar=("VERIFIED_DIR", "REPLAY_DIR"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.checkpoint and not args.output:
        parser.error("--checkpoint requires --output NEW_REPORT.json")
    if args.output and os.path.lexists(args.output):
        parser.error(f"refusing to overwrite {args.output}")
    tok = AutoTokenizer.from_pretrained(str(runtime.DONOR_DIR), local_files_only=True, trust_remote_code=True)
    validate_rl_tokenizer(tok, runtime.DONOR_DIR)
    pairs, tasks, prompts = prepare(tok)
    if args.audit:
        report = audit(*args.audit, tok, pairs)
    else:
        report = evaluate(args.checkpoint, tok, tasks, prompts)
    if args.output:
        publish(args.output, report)
    print(json.dumps(report.get("summary", report), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

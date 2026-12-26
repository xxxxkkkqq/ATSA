# SPDX-License-Identifier: Apache-2.0

"""Behavior counters checked against scripted actions, independent of grading."""

from collections import Counter
from contextlib import closing
import json
import random
from types import SimpleNamespace

import pytest
import torch

from src.rl_v3 import rollout
from src.rl_v3.envs import EpisodeEnvSession, SharedRLToolResources
from src.rl_v3.sandbox import is_bwrap_available
from stages.stage4_rl import train_unified_rl as trainer
from tests.test_rl_v3_curriculum import _task
from tests.test_rl_v3_evaluation import _TokenTape


def _tool(name, **args):
    return '<tool_call>' + json.dumps({"name": name, "arguments": args}) + '</tool_call>'


def _wave(monkeypatch, task, texts, rows, *, cuts=()):
    """One token per scripted turn. The real rollout dispatches tools and grades submissions."""
    cache = _TokenTape(rows)
    monkeypatch.setattr(rollout, "EngineDecodeCache", lambda *a, **kw: cache)
    tok = SimpleNamespace(decode=lambda ids, **kw: texts[ids[0]], encode=lambda text, **kw: [14])
    with closing(SharedRLToolResources(max_workers=2, knowledge_db_path=None)) as resources:
        with torch.random.fork_rng(devices=[]):
            return rollout.rollout_multiplexed_wave(
                cache.engine, tok, [task] * (len(rows) // 6), resources, group_size=6,
                max_turns=6, max_turn_tokens=1, max_episode_tokens=1024,
                temperature=1.0, top_p=1.0, top_k=1, dev=cache.device, seed=11,
                prompt_ids=[[15] for _ in range(len(rows) // 6)], eos_ids=frozenset(range(16)) - set(cuts),
                max_truncation_retries=1, overlap_grading=True,
            )


def _summarize(groups, track):
    reports = [{"groups": 0} for _ in range(4)]
    for group in groups:
        trainer._record_turn_usage(group, *reports)
        trainer._record_behavior(group, track, *reports)
    assert reports[0] == reports[1] == reports[2] == reports[3]
    return reports[0]


@pytest.mark.parametrize("track", ["math_tir", "stem_logic_long"])
def test_random_python_dispatch_and_submission(monkeypatch, track):
    # A successful execution may return the wrong value or several numbers.
    right, wrong, two, three, many, error, search, empty, invalid, cut, cut_answer = range(11)
    texts = [
        r"\boxed{2}", "3", _tool("run_python", code="two"), _tool("python", code="three"),
        _tool("run_python", code="many"), _tool("run_python", code="error"),
        _tool("search_knowledge", query="number"), _tool("run_python", code=" "), "<tool_call>broken",
        _tool("run_python", code="must not run"), "2",
    ]
    outputs = {"two": ("4/2", False), "three": ("3.00", False), "many": ("2\n3", False), "error": ("2", True)}
    monkeypatch.setattr(EpisodeEnvSession, "_run_python_in_workspace", lambda self, code: outputs[code])
    rows = [
        [two, right], [three, wrong], [two, wrong], [three, right], [error, right], [error, two, right],
        [two, error, right], [two, many, right], [empty, right], [cut, right], [search, right], [right],
        [two, cut_answer, cut_answer], [two, cut, right], [invalid, right], [two, cut, cut],
        [invalid] * 5 + [two], [two, search, two, search, two, search],
    ]
    rng = random.Random(2001)
    for _ in range(180):
        # Distinct tool invocations avoid the environment's repeated-action stop.
        prefix = rng.sample(range(two, cut + 1), rng.randint(0, 5))
        rows.append([*prefix, rng.choice([right, wrong])])
    task = {**_task("1+1", track), "verifier_payload": {"exact_integer": True}}
    groups = _wave(monkeypatch, task, texts, rows, cuts=[cut, cut_answer])
    totals = Counter()
    episodes = [ep for group in groups for ep in group]
    for row, ep in zip(rows, episodes, strict=True):
        # The final permitted action never executes. Earlier errors keep the last successful observation.
        calls = [item for item in row[:-1] if item in (two, three, many, error, search, empty)]
        successes = [item for item in calls if item in (two, three, many)]
        submitted = {right: two, wrong: three}.get(row[-1])
        match = bool(successes) and successes[-1] == submitted
        reward = int(row[-1] == right)
        assert ep["tool_calls"] == len(calls)
        assert ep["python_called"] == any(i in (two, three, many, error) for i in calls)
        assert ep["python_succeeded"] == bool(successes)
        assert ep["python_answer_match"] == match
        assert ep["reward"] == reward
        assert ep["target_mask"] == [False, True] * len(row)
        assert ep["input_ids"][1::2] == row
        totals["tokens"] += len(row)
        totals["tool_calls"] += len(calls)
        totals["no_tool_episodes"] += not calls
        totals["no_tool_correct"] += reward if not calls else 0
        totals["python_called"] += bool(successes or error in calls)
        totals["python_succeeded"] += bool(successes)
        totals["python_succeeded_correct"] += reward if successes else 0
        totals["python_answer_match"] += match
        totals["python_answer_match_correct"] += reward if match else 0
        totals["cut_tokens"] += row.count(cut) + row.count(cut_answer)
        totals["cut_retries"] += cut in row[:-1] or cut_answer in row[:-1]
        totals["cut_retry_correct"] += reward if cut in row[:-1] else 0
        totals["budget_exhausted"] += row[-1] in (two, search)
        totals["truncated"] += cut in row or cut_answer in row or row[-1] in (two, search)
        totals["protocol_errors"] += row.count(invalid) + row[:-1].count(cut) + row[:-1].count(cut_answer)
    report = _summarize(groups, track)
    for name, count in totals.items():
        assert report[name] == count, name
    assert report["longest_correct_turn"] == 1
    assert report["consecutive_cut_episodes"] == 2


def test_single_value_agreement_is_exact_and_conservative(monkeypatch):
    pairs = [
        ("-0.25", r"\boxed{-\frac{1}{4}}", True), ("-7/14", "Final Answer: -.5", True),
        ("1/3", _tool("submit", answer=r"\fbox{2/6}"), True), ("2", "2.00000000000000001", False),
        ("2", "Answer A: 3, Answer B: 2", False), ("2", "2 kg", False), ("2", "2\n2", False),
        ("2", r"\boxed{2}\boxed{2}", False), ("2", "0" * 400 + "2", False),
        ("0" * 400 + "2", "2", False), ("2/0", "2", False), ("1+1", "2", False),
        ("1e999999999999", "1e999999999999", False), ("0.3", "0.30000000000000004", False),
    ]
    monkeypatch.setattr(EpisodeEnvSession, "_run_python_in_workspace", lambda self, code: (code, False))
    for observation, answer, match in pairs:
        with closing(EpisodeEnvSession(_task("1+1"), SimpleNamespace())) as session:
            action = _tool("run_python", code=observation)
            session.step_turn(action, [1], is_final_allowed_turn=False)
            assert session.python_succeeded and not session.python_answer_match
            session.step_turn(answer, [2], is_final_allowed_turn=True)
            assert session.python_answer_match == match, (observation, answer)


def test_sandbox_execution_and_first_public_check_are_distinct_from_reward(monkeypatch):
    if not is_bwrap_available():
        pytest.skip("requires the production sandbox")
    math = {**_task("1+1"), "verifier_payload": {"exact_integer": True}}
    texts = ["2", "3", _tool("run_python", code="print(1+1)"), _tool("run_python", code="print(1/0)"),
             _tool("run_python", code="print(1+2)"), _tool("run_python", code="print(2, 3)")]
    groups = _wave(monkeypatch, math, texts, [[0], [2, 0], [3, 2, 0], [4, 1], [3, 0], [5, 0]])
    report = _summarize(groups, "math_tir")
    assert [ep["reward"] for ep in groups[0]] == [1, 1, 1, 0, 1, 1]
    assert report["python_called"] == 5 and report["python_succeeded"] == 4
    assert report["python_answer_match"] == 3 and report["python_answer_match_correct"] == 2

    swe = _task("double", "swe_workspace")
    swe["verifier_payload"] = {
        "starter_files": {"solution.py": "def f(x): return x\n"},
        "public_test_code": "assert f(1) == 2", "test_code": "assert f(3) == 6",
    }
    final, test, fix, bad, partial = range(5)
    texts = ["Done", _tool("run_tests")]
    for expr in ("2*x", "3*x", "2"):
        texts.append(_tool("edit_file", path="solution.py", content=f"def f(x): return {expr}\n"))
    rows = [
        [test, fix, test, final], [bad, test, fix, test, final], [partial, test, final],
        [fix, test, bad, test, final], [fix, final], [test, final],
    ]
    groups = _wave(monkeypatch, swe, texts, rows)
    report = _summarize(groups, "swe_workspace")
    assert [ep["reward"] for ep in groups[0]] == [1, 1, 0, 0, 1, 0]
    assert [ep["first_public_pass_after_edit"] for ep in groups[0]] == [True, False, True, True, False, False]
    assert report["workspace_edited"] == 5 and report["tested_after_edit"] == 4
    assert report["public_pass_after_edit"] == 4 and report["first_public_pass_after_edit"] == 3
    assert report["first_public_pass_after_edit_correct"] == 1

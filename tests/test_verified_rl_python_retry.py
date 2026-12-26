# SPDX-License-Identifier: Apache-2.0

"""Independently solve the printed problems and check each supervised tool recovery."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import random
import re
from types import SimpleNamespace

import pytest

from src.rl_v3.envs import parse_chatml_tool_call
from src.rl_v3.sandbox import is_bwrap_available
from src.rlvr_verifiers import score_verifiable_task
from tests.test_rl_v3_curriculum import _release
from tests.test_verified_rl_exact_tools import _grid_value
from tests.test_verified_rl_harness import _sft_turns
from tests.test_verified_rl_recovery import _Tokenizer
from tools import verified_rl_python_retry as retry
from tools.verified_rl_quantitative import quantitative_tasks
from tools.verified_rl_science import science_tasks


def _solve(prompt):
    """Take numbers and target units from the question, never the ID or label."""
    numbers = list(map(int, re.findall(r"\d+", prompt)))
    if "flagged image" in prompt:
        east, west, _ = numbers
        probability = Fraction(east, east + west)
        if "a + b" in prompt:
            return probability.numerator + probability.denominator
        return probability
    if "printer" in prompt:
        start, top, bottom, refill, sheets, ink = numbers
        used = start * Fraction(top, bottom) + sheets * ink
        return (start + refill - used) / 1000 if "liters remain" in prompt else used
    if "logger" in prompt:
        min_x, max_x, min_y, max_y, budget = numbers
        exceeds = "exceed the budget" in prompt
        total = 0
        for x in range(min_x, max_x + 1):
            for y in range(min_y, max_y + 1):
                total += (x * y + y > budget) == exceeds
        return total
    if "springs" in prompt:
        first, second, force = numbers
        distance = Fraction(force, first) + Fraction(force, second)
        return 100 * distance if "centimeters" in prompt else force / distance
    if "labeled sites" in prompt:
        sites, levels, target = numbers
        assignments = product(range(levels + 1), repeat=sites)
        count = sum(state.count(0) == sites - target for state in assignments)
        return Fraction(count, (levels + 1)**sites) if "probability" in prompt else count
    assert "particle" in prompt
    start, left, end, ms, p, q, r, s = numbers
    assert left == 0 and p == r == 1 and q == s
    # Solve the first-step equations for all interior vertices at once.
    ticks = _grid_value(start, [q] * (end - 1))
    return ticks * ms / 1000 if "seconds" in prompt else ticks


def test_all_printed_targets_are_distinct_from_their_paired_alternatives():
    pairs = defaultdict(list)
    prompts = set()
    cases = Counter()
    errors = Counter()
    rng = random.Random(1109)
    for pool, kind, task, _, exception in retry._examples():
        prompt = task["prompt"]
        assert prompt not in prompts
        prompts.add(prompt)
        pair, variant = task["source_id"].rsplit(":", 1)
        assert task["split"] == "train" and task["source_date"] == "2026-12-26"
        assert task["task_id"] == "atsa/python-retry-20261226:" + task["source_id"]
        assert pool.endswith(task["source_kind"].removeprefix("derived_"))
        cases[task["template_id"], kind, variant] += 1
        if kind == "python_retry":
            errors[exception] += 1
        else:
            assert exception is None
        answer = _solve(prompt)
        assert task["ground_truth"] == str(answer)
        assert score_verifiable_task(task, rf"\boxed{{{answer}}}") == 1
        wrong = answer + rng.choice((-1, 1)) * rng.randint(1, 20)
        assert score_verifiable_task(task, rf"\boxed{{{wrong}}}") == 0
        pairs[pair].append((task, answer))
    assert len(prompts) == 144 and len(pairs) == 72
    assert len(cases) == 6 * 3 * 2 and set(cases.values()) == {4}
    assert errors == {name: 12 for name in ("NameError", "SyntaxError", "TypeError", "AssertionError")}
    for (one, first), (two, second) in pairs.values():
        assert re.findall(r"\d+", one["prompt"]) == re.findall(r"\d+", two["prompt"])
        assert first != second
        assert score_verifiable_task(one, rf"\boxed{{{second}}}") == 0
        assert score_verifiable_task(two, rf"\boxed{{{first}}}") == 0


def test_source_guard_rejects_prior_demos_missing_families_and_reused_questions(tmp_path):
    examples = list(retry._examples())
    task = examples[0][2]
    base = SimpleNamespace(pools={})
    _release(tmp_path, [])
    with pytest.raises(ValueError, match="missing Python practice"):
        retry._check_sources(tmp_path, base, examples)
    _release(tmp_path, [dict(task, task_id="other")])
    with pytest.raises(ValueError, match="overlaps"):
        retry._check_sources(tmp_path, base, examples)
    base.pools["sft_quantitative"] = [{"instance": task["task_id"]}]
    with pytest.raises(ValueError, match="already present"):
        retry._check_sources(tmp_path, base, examples)


def _capture_masks(monkeypatch, module):
    masks = {}
    encode = module.encode_assistant_only_episode

    def capture(*args, **kwargs):
        episode = encode(*args, **kwargs)
        masks[episode.input_ids] = episode.target_mask
        return episode

    monkeypatch.setattr(module, "encode_assistant_only_episode", capture)
    return masks


def _check_labels(turns, failed, mask, row):
    """Reconstruct every token's label from the boundaries, including both kinds of closing markers."""
    expected = [False] * len(mask)
    ranges = []
    for index, (start, stop, _, _) in enumerate(turns):
        assert stop - start <= row["turn_limit"]
        if index == failed:
            assert list(map(tuple, row["failure_ranges"])) == [(start, stop - 1)]
            assert row["failure_tokens"] == [stop - start - 1]
            continue
        ranges.append((start, stop))
        for token in range(start, stop):
            expected[token] = True
    assert list(map(tuple, row["supervised_ranges"])) == ranges
    assert list(mask) == expected


@pytest.mark.skipif(not is_bwrap_available(), reason="requires the training sandbox")
def test_sandbox_feedback_final_answer_and_assistant_labels(tmp_path, monkeypatch):
    _release(tmp_path, [*quantitative_tasks(183), *science_tasks(183)])
    tok = _Tokenizer()
    tok.eos_token_id = tok.convert_tokens_to_ids("<|endoftext|>")
    masks = _capture_masks(monkeypatch, retry)
    tasks = {row[2]["task_id"]: row for row in retry._examples()}

    def collect(pool, source, sample_id, ids, **row):
        name, kind, task, _, exception = tasks.pop(row["instance"])
        assert pool == name and source == task["source_dataset"]
        assert sample_id == f"{kind}:{task['task_id']}" and row["recovery_kind"] == kind
        assert row["authoring"] == "verified_programmatic_template" and row["tool_checked"]
        assert "teacher" not in row
        answer = str(_solve(task["prompt"]))
        if pool.startswith("cpt_"):
            assert ids[-1] == tok.eos_token_id and tok.eos_token_id not in ids[:-1]
            doc = tok.decode(ids[:-1])
            assert doc.startswith(task["prompt"] + "\n\n```python\n")
            assert doc.endswith("\n```\n\nExact output\n" + answer)
            return
        turns = list(_sft_turns(tok, task, ids))
        assert len(turns) == (3 if exception else 2)
        _check_labels(turns, 0 if exception else None, masks.pop(tuple(ids)), row)
        for _, _, action, _ in turns[:-1]:
            assert parse_chatml_tool_call(action).name == "run_python"
        if exception:
            assert row["failure_origin"] == "python_exception" and row["error_type"] == exception
            assert turns[0][3].splitlines()[-1].partition(":")[0] == exception
            paths = re.findall(r'File "([^"]+)"', turns[0][3])
            assert paths and set(paths) == {"/workspace/_turn_exec.py"}
            assert turns[0][2] != turns[1][2]
        else:
            assert "failure_ranges" not in row
        assert turns[-2][3] == answer
        assert turns[-1][2] == rf"\boxed{{{answer}}}"

    retry.write_python_retry_demos(tmp_path, SimpleNamespace(pools={}), tok, collect)
    assert not tasks and not masks

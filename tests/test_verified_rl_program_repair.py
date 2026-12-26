# SPDX-License-Identifier: Apache-2.0

"""Check both targets from the printed data, independently of the supplied programs."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations, product
import random
import re
from textwrap import dedent
from types import SimpleNamespace

import pytest
import sympy as sp

from src.rl_v3.envs import parse_chatml_tool_call
from src.rl_v3.sandbox import is_bwrap_available, run_sandboxed_python
from src.rlvr_verifiers import score_verifiable_task
from tests.test_rl_v3_curriculum import _release
from tests.test_verified_rl_harness import _sft_turns
from tests.test_verified_rl_python_retry import _capture_masks, _check_labels
from tests.test_verified_rl_recovery import _Tokenizer
from tools import verified_rl_program_repair as repair
from tools import verified_rl_python_retry as retry
from tools.verified_rl_quantitative import quantitative_tasks
from tools.verified_rl_science import science_tasks


_TARGETS = {
    "inspection": ("exactly one part needing rework and no scrap", "at least one scrap part"),
    "tank": ("grams of dye remain", "final dye concentration in g/L"),
    "recorder": ("How many valid pairs", "sum of y - x"),
    "springs": ("applied force in newtons", "extension of the parallel section in mm"),
    "microstates": ("How many configurations", "probability that the first site is excited"),
    "walk_time": ("total number of steps", "number of left steps"),
}


def _question(prompt):
    matches = [(family, target) for family, phrases in _TARGETS.items()
               for target, phrase in enumerate(phrases) if phrase in prompt]
    (family, target), = matches
    assert prompt.count("?") == 1
    numbers = tuple(map(int, re.findall(r"\d+", prompt)))
    if family == "walk_time":
        assert numbers[0] == 0 and "always steps one unit right" in prompt
        assert "equal probability" in prompt and "stops on reaching the right endpoint" in prompt
        numbers = numbers[1:]
    elif family == "inspection":
        assert "Two parts" in prompt and "uniformly without replacement" in prompt
    elif family == "microstates":
        assert "labeled sites" in prompt and "adjacent sites cannot both be excited" in prompt
        assert not target or "uniform choice among allowed configurations" in prompt
    elif family == "tank":
        assert "well-mixed" in prompt and "pure water, mix thoroughly" in prompt
    elif family == "springs":
        assert "in parallel" in prompt and "in series" in prompt and "static equilibrium" in prompt
        assert "initially unstretched" in prompt
    else:
        assert "positive integer" in prompt and "x < y <=" in prompt and "x + y <=" in prompt
    return family, target, numbers


def _solve(family, target, numbers):
    if family == "inspection":
        accepted, rework, scrap = numbers
        parts = "A" * accepted + "R" * rework + "S" * scrap
        # Ordered draws of distinct physical parts, including equal labels.
        draws = [parts[i] + parts[j] for i, j in permutations(range(len(parts)), 2)]
        hits = sum("S" in pair if target else sorted(pair) == ["A", "R"] for pair in draws)
        return Fraction(hits, len(draws))
    if family == "tank":
        liters, grams, first, water, second = numbers
        for draw, refill in ((first, water), (second, 0)):
            assert 0 < draw < liters
            grams -= Fraction(grams, liters) * draw
            liters += refill - draw
        return grams / liters if target else grams
    if family == "recorder":
        top, budget = numbers
        settings = product(range(1, top + 1), repeat=2)
        return sum(y - x if target else 1 for x, y in settings if x < y and x + y <= budget)
    if family == "springs":
        a, b, c, length = numbers
        # Force (N), parallel travel (m) and third spring travel (m).
        matrix = sp.Matrix([[1, -a - b, 0], [1, 0, -c], [0, 1, 1]])
        force, parallel, _ = matrix.LUsolve(sp.Matrix([0, 0, sp.Rational(length, 1000)]))
        return Fraction(1000 * parallel if target else force)
    if family == "microstates":
        sites, excited = numbers
        states = [bits for bits in range(1 << sites)
                  if bits.bit_count() == excited and not (bits & (bits << 1))]
        return Fraction(sum(bits & 1 for bits in states), len(states)) if target else len(states)
    assert family == "walk_time"
    end, start = numbers
    assert 0 <= start <= end and end >= 1
    # Count visits to each transient site via incoming probability flow.
    flow = sp.eye(end)
    if end > 1:
        flow[1, 0] -= 1
    for site in range(1, end):
        flow[site - 1, site] -= sp.Rational(1, 2)
        if site + 1 < end:
            flow[site + 1, site] -= sp.Rational(1, 2)
    initial = sp.Matrix([int(site == start) for site in range(end)])
    visits = flow.LUsolve(initial)
    return Fraction(sum(visits[1:]), 2) if target else Fraction(sum(visits))


def test_distinct_targets_and_exact_grading_from_question_text():
    pairs = defaultdict(list)
    counts = Counter()
    errors = Counter()
    for pool, kind, task, _, error in repair._examples():
        family, target, numbers = _question(task["prompt"])
        assert task["template_id"].endswith("." + family) and task["target_index"] == target
        assert pool == "sft_" + task["source_kind"].removeprefix("derived_")
        assert kind == "program_repair" and task["split"] == "train"
        assert task["task_id"] == f"{task['pair_id']}:{target}"
        answer = _solve(family, target, numbers)
        verifier = "exact_integer" if answer.denominator == 1 else "exact_fraction"
        assert task["verifier_payload"] == {verifier: True}
        assert task["ground_truth"] == str(answer)
        assert score_verifiable_task(task, rf"\boxed{{{answer}}}") == 1
        pairs[family, numbers].append((task, answer, error))
        counts[family, target] += 1
        errors[error] += 1
    assert counts == {key: 6 for key in product(_TARGETS, (0, 1))}
    assert errors == {"SyntaxError": 36, "AssertionError": 18, "NameError": 12, "TypeError": 6}
    assert len(pairs) == len({rows[0][0]["pair_id"] for rows in pairs.values()}) == 36
    for (one, first, error1), (two, second, error2) in pairs.values():
        assert one["pair_id"] == two["pair_id"] and one["target_index"] != two["target_index"]
        assert (error1, error2).count("SyntaxError") == 1
        assert first != second
        assert score_verifiable_task(one, rf"\boxed{{{second}}}") == 0
        assert score_verifiable_task(two, rf"\boxed{{{first}}}") == 0


def test_reused_questions_and_missing_practice_templates_are_rejected(tmp_path):
    examples = list(repair._examples())
    task = examples[0][2]
    base = SimpleNamespace(pools={})
    _release(tmp_path, [])
    with pytest.raises(ValueError, match="missing Python practice"):
        repair._check_sources(tmp_path, base, examples)
    _release(tmp_path, [dict(task, task_id="train-copy")])
    with pytest.raises(ValueError, match="overlaps"):
        repair._check_sources(tmp_path, base, examples)
    base.pools["sft_quantitative"] = [{"sample_id": "program_repair:" + task["task_id"]}]
    with pytest.raises(ValueError, match="already present"):
        repair._check_sources(tmp_path, base, examples)


def _program(action):
    call = parse_chatml_tool_call(action)
    assert call.name == "run_python" and not call.parse_error and set(call.arguments) == {"code"}
    return call.arguments["code"]


def _restore_inputs(failed, corrected, numbers):
    assignment, = re.findall(r"^[a-z, ]+ = \d+(?:, \d+)+$", corrected, re.MULTILINE)
    assert tuple(map(int, re.findall(r"\d+", assignment))) == numbers
    body = failed.partition("\n")[2]
    if body.startswith("if "):
        body = dedent(body.partition("\n")[2])
    return assignment + "\n" + body


def _random_inputs(family, rng):
    if family == "inspection":
        return tuple(rng.randint(1, 20) for _ in range(3))
    if family == "tank":
        volume, water = rng.randint(2, 100), rng.randint(1, 50)
        first = rng.randrange(1, volume)
        second = rng.randrange(1, volume - first + water)
        return volume, rng.randint(1, 100), first, water, second
    if family == "recorder":
        top = rng.randint(3, 30)
        return top, rng.randint(3, 2 * top)
    if family == "springs":
        return tuple(rng.randint(1, 500) for _ in range(4))
    if family == "microstates":
        sites = rng.randint(1, 14)
        return sites, rng.randint(0, (sites + 1) // 2)
    assert family == "walk_time"
    end = rng.randint(2, 15)
    return end, rng.randint(0, end)


def _replace_inputs(program, original, new):
    old_values = ", ".join(map(str, original))
    new_values = ", ".join(map(str, new))
    assert program.count(" = " + old_values + "\n") == 1
    return program.replace(" = " + old_values + "\n", " = " + new_values + "\n")


@pytest.mark.skipif(not is_bwrap_available(), reason="requires the training sandbox")
def test_repair_replaces_faulty_model_and_only_correct_turns_receive_loss(tmp_path, monkeypatch):
    _release(tmp_path, [*quantitative_tasks(183), *science_tasks(183)])
    tokenizer = _Tokenizer()
    rng = random.Random(20261226)
    masks = _capture_masks(monkeypatch, retry)
    expected = {row[2]["task_id"]: row for row in repair._examples()}

    def collect(pool, source, sample_id, ids, **row):
        name, kind, task, _, error = expected.pop(row["instance"])
        assert pool == name and source == task["source_dataset"] and sample_id == f"{kind}:{row['instance']}"
        assert row["recovery_kind"] == kind and row["pair_id"] == task["pair_id"]
        assert row["authoring"] == "verified_programmatic_template" and row["tool_checked"] is True
        assert "teacher" not in row and "original_teacher" not in row
        turns = list(_sft_turns(tokenizer, task, ids))
        assert len(turns) == 3
        _check_labels(turns, 0, masks.pop(tuple(ids)), row)
        failure, repair_turn, final = turns
        assert row["failure_origin"] == "python_exception" and row["error_type"] == error
        assert failure[3].splitlines()[-1].partition(":")[0] == error
        assert set(re.findall(r'File "([^"]+)"', failure[3])) == {"/workspace/_turn_exec.py"}
        family, target, numbers = _question(task["prompt"])
        answer = str(_solve(family, target, numbers))
        assert repair_turn[3] == answer and final[2] == rf"\boxed{{{answer}}}"
        corrected = _program(repair_turn[2])
        assert "assert " in corrected
        # Repair only the initial syntax/name/type mistake. The model must still fail a check.
        draft = _restore_inputs(_program(failure[2]), corrected, numbers)
        result = run_sandboxed_python(["-c", draft], workspace_dir=tmp_path)
        assert result.returncode != 0 and result.stderr.strip().endswith("AssertionError")
        assert not result.stdout
        new = _random_inputs(family, rng)
        program = _replace_inputs(corrected, numbers, new)
        rerun = run_sandboxed_python(["-c", program], workspace_dir=tmp_path)
        assert rerun.returncode == 0 and not rerun.stderr
        assert rerun.stdout.strip() == str(_solve(family, target, new))

    repair.write_program_repair_demos(tmp_path, SimpleNamespace(pools={}), tokenizer, collect)
    assert not expected and not masks

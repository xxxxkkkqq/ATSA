# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Independent question-level oracles and real verifier checks for the RL release."""

from __future__ import annotations

import ast
from contextlib import closing
from fractions import Fraction
from itertools import combinations, permutations, product
import json
import random
import re

import pytest

from src.agentic_rl import format_harness_action
from src.rl_v3.envs import EpisodeEnvSession, SharedRLToolResources, render_user_prompt_for_task
from src.rl_v3.objectives import has_repetition_collapse, score_rl_v3_episode
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.workspace_tasks import grade_modules
from src.rlvr_verifiers import DEFAULT_LEAN_BIN, score_verifiable_task
from tools import build_verified_rl
from tools.build_verified_rl_admission import Rejected, legacy_task, validate_task
from tools.build_verified_rl_tasks import FAMILIES, generated_task
from tools.verified_rl_arithmetic import convert_arithmetic


@pytest.mark.parametrize("skill,level,question,label,expected", [
    ("linear_equation", 3, "Solve for y: -y - 4 = 5y + 2.", "-1", "-1"),
    ("linear_equation", 4, "Solve for m: 7(m + 2) = 5(m + 7) - 23.", "-1", "-1"),
    ("linear_equation", 5, "Solve for x: (x + 9)/8 = (x - 2)/6 + 3.", "-37", "-37"),
    ("fraction_mul_div", 5, "Evaluate 1/3 ÷ 1 3/4 × (-1 1/3).", "-16/63", "-16/63"),
    ("fraction_add_sub", 4, "Find -2 1/2 - (-1/3).", "-13/6", "-13/6"),
    ("order_of_operations", 3, "Evaluate 10 - 2 × (8 ÷ 4).", "6", "6"),
    ("ratio", 5, "A:B = 2:3 and B:C = 4:5. If the total of A, B and C is 70, what is C?", "30", "30"),
    ("unit_conversion", 4, "A pump moves 50 milliliters every 3 seconds. How many liters does it move in 1 minutes?",
     "1", "1"),
    ("percent_change", 4, "After a 20% decrease, a value is 2. What was the original value?", "2.5", "5/2"),
])
def test_arithmetic_from_printed_problem(skill, level, question, label, expected):
    raw = {"id": "ar2-1234567890abcdef", "instruction": question, "skill": skill,
           "level": level, "template_id": skill + ".p0", "answer_value": label,
           "reasoning": "discarded", "check": "never run"}
    row = convert_arithmetic(raw)
    assert row["ground_truth"] == expected
    assert not {"reasoning", "check"}.intersection(row)
    validate_task(row, None)
    assert score_verifiable_task(row, expected) == 1
    assert convert_arithmetic({**raw, "answer_value": str(Fraction(label) + 1)}) is None
    with pytest.raises(Rejected, match="arithmetic_mismatch"):
        validate_task({**row, "ground_truth": "999"}, None)


def test_extension_preserves_existing_items_and_rejects_older_renamed_fixes():
    original = {"task_id": "old", "source_kind": "upstream_git_fix", "split": "train"}
    dates = dict.fromkeys(("source_date", "source_mainline_date", "source_author_date"), "2026-07-01T02:00:00Z")
    new = {**original, "task_id": "new", **dates}
    assert list(build_verified_rl._additions([original, new], [original])) == [new]
    with pytest.raises(Rejected, match="changed_imported_task"):
        list(build_verified_rl._additions([{**original, "prompt": "changed"}], [original]))
    with pytest.raises(Rejected, match="missing_imported_tasks"):
        list(build_verified_rl._additions([new], [original]))
    with pytest.raises(Rejected, match="extension_changed_eval"):
        list(build_verified_rl._additions([{**new, "split": "eval"}], []))
    for field in dates:
        with pytest.raises(Rejected, match="git_fix_outside_2026_h2"):
            list(build_verified_rl._additions([{**new, field: "2026-07-01T01:00:00+08:00"}], []))


def _families(track):
    return [(split, family) for split, tracks in FAMILIES.items() for family in tracks[track]]


def _numbers(prompt):
    return [int(s) for s in re.findall(r"-?\d+", prompt)]


def _fraction_answer(total, count):
    fraction = Fraction(total, count)
    return fraction.numerator + fraction.denominator


def _math_answer(family, prompt):
    """Read parameters back from the question. Never use the generator seed or hidden fields."""
    numbers = _numbers(prompt)
    if family == "linear":
        multiplier, offset, total = numbers
        return next(x for x in range(-100, 101) if multiplier * x + offset == total)
    if family == "crates":
        crates, size, sold = numbers
        return sum(size for _ in range(crates)) - sold
    if family == "tickets":
        seats, low, high, total, requested = numbers
        assert high == requested
        for cheap in range(seats + 1):
            if cheap * low + (seats - cheap) * high == total:
                return seats - cheap
    if family == "marbles":
        red, blue = numbers
        outcomes = list(combinations("R" * red + "B" * blue, 2))
        return _fraction_answer(outcomes.count(("R", "R")), len(outcomes))
    if family == "teams":
        seniors, juniors, size, count = numbers
        members = "S" * seniors + "J" * juniors
        return sum(team.count("S") == count for team in combinations(members, size))
    if family == "multiples":
        first, last, a, b = numbers
        assert first == 1
        return len(set(range(a, last + 1, a)) ^ set(range(b, last + 1, b)))
    if family == "rectangles":
        rows, cols = numbers
        count = 0
        for height in range(1, rows + 1):
            for width in range(1, cols + 1):
                if width != height:
                    count += (rows + 1 - height) * (cols + 1 - width)
        return count
    if family == "spaced":
        length, ones = numbers
        return sum(bits.bit_count() == ones and "11" not in bin(bits) for bits in range(2**length))
    if family == "paths":
        x0, y0, xmax, ymax, bad_x, bad_y = numbers

        def paths(x, y):
            if (x, y) == (bad_x, bad_y) or x > xmax or y > ymax:
                return 0
            if (x, y) == (xmax, ymax):
                return 1
            return paths(x + 1, y) + paths(x, y + 1)

        return paths(x0, y0)
    if family == "inversions":
        first, last, target = numbers
        count = 0
        for order in permutations(range(first, last + 1)):
            inversions = 0
            for index, value in enumerate(order):
                inversions += sum(previous > value for previous in order[:index])
            count += inversions == target
        return count
    if family == "necklaces":
        red, black = numbers
        representatives = []
        for beads in product("RB", repeat=red + black):
            word = "".join(beads)
            if word.count("R") != red:
                continue
            if not any(word in old + old for old in representatives):
                representatives.append(word)
        return len(representatives)
    if family == "forbidden":
        size, first, last, *restricted = numbers
        assert size == last - first + 1
        count = 0
        for boxes in permutations(range(first, last + 1)):
            misplaced = [i for i, box in enumerate(boxes, first) if i == box and i in restricted]
            count += not misplaced
        return count
    if family == "draws":
        red, green, required = numbers
        stopping_times = []
        for order in product("RG", repeat=red + green):
            if order.count("R") != red:
                continue
            for n in range(1, len(order) + 1):
                if order[:n].count("R") == required:
                    stopping_times.append(n)
                    break
        return _fraction_answer(sum(stopping_times), len(stopping_times))
    if family == "average":
        mean, *known = numbers
        return (len(known) + 1) * mean - sum(known)
    if family == "relay":
        distance, v1, v2 = numbers
        return next(x for x in range(distance + 1) if x * v2 == (distance - x) * v1)
    if family == "dice":
        first, last, total = numbers
        faces = range(first, last + 1)
        return _fraction_answer(sum(total - a in faces for a in faces), len(faces) ** 2)
    if family == "arrangements":
        size, distance = numbers
        count = 0
        for order in permutations(range(size)):
            count += order.index(1) in (order.index(0) - distance, order.index(0) + distance)
        return count
    if family == "paint":
        width, height, depth, required = numbers
        count = 0
        for x, y, z in product(range(width), range(height), range(depth)):
            faces = [x == 0, x == width-1, y == 0, y == height-1, z == 0, z == depth-1]
            count += sum(faces) == required
        return count
    if family == "suffix":
        first, last, k = numbers
        count = 0
        for order in permutations(range(first, last + 1)):
            tail = order[-k:]
            increasing = all(tail[i] < tail[i + 1] for i in range(k - 1))
            count += increasing and order[-k-1] > tail[0]
        return count
    raise AssertionError(prompt)


def _logic_answer(family, prompt):
    numbers = _numbers(prompt)
    lists = [ast.literal_eval(value) for value in re.findall(r"\[[^]]*\]", prompt)]
    if family == "seats":
        n, first, last, left, right, a, b, gap = numbers
        assert n == last - first + 1
        count = 0
        for row in permutations(range(first, last + 1)):
            if row.index(left) < row.index(right) and abs(row.index(a) - row.index(b)) >= gap:
                count += 1
        return count
    if family in ("switches", "truth"):
        n = numbers[1] + 1
        count = 0
        for mask in range(2**n):
            active = {i for i in range(n) if mask & (1 << i)}
            if family == "switches":
                if numbers[-1] in active and all(len({a, b} & active) == 1 for a, b in lists[0]):
                    count += 1
            else:
                false = sum(a in active and b not in active for a, b in lists[0])
                count += len(lists[0]) - false == numbers[2]
        return count
    if family == "swaps":
        values, swaps = lists
        for a, b in swaps:
            values[a], values[b] = values[b], values[a]
        return values[numbers[-1]]
    if family == "walk":
        steps, start = numbers[-2:]
        endpoints = [start]
        for _ in range(steps):
            endpoints = [b for current in endpoints for a, b in lists[0] if current == a]
        return len(endpoints)
    if family == "transfer":
        counts, moves = lists
        for source, destination, quantity in moves:
            assert counts[source] >= quantity
            counts[source] -= quantity
            counts[destination] += quantity
        return counts[numbers[-1]]
    if family == "queue":
        people, skips = lists
        cursor = 0
        for skip in skips:
            cursor = (cursor + skip) % len(people)
            del people[cursor]
        assert len(people) == 1
        return people[0]
    if family == "stack":
        top_first = lists[0][::-1]
        for move in re.findall(r"pop|push \d+", prompt):
            if move == "pop":
                del top_first[0]
            else:
                top_first.insert(0, int(move.split()[1]))
        return top_first[0]
    if family == "assignments":
        first, last, coefficient, total = numbers
        count = 0
        for a, b, c in product(range(first, last + 1), repeat=3):
            if len({a, b, c}) == 3 and a < c and a + coefficient*b + c == total:
                count += 1
        return count
    raise AssertionError(prompt)


@pytest.mark.parametrize("track,oracle", [("math_tir", _math_answer), ("stem_logic_long", _logic_answer)])
def test_integer_answers_follow_visible_prompts(track, oracle):
    rng = random.Random(8314)
    for split, family in _families(track):
        for index in range(8):
            task = generated_task(split, track, family, index, rng.randrange(10**9))
            expected = oracle(family, task["prompt"])
            assert task["verifier_payload"]["exact_integer"] is True
            assert str(expected) == task["ground_truth"], task["prompt"]
            assert score_verifiable_task(task, str(expected)) == 1.0
            assert score_verifiable_task(task, str(expected + 1)) == 0.0


def test_exact_number_formats_are_opt_in():
    row = {"verifier_type": "math", "ground_truth": "10000"}
    assert score_verifiable_task(row, "10000.1") == 1.0
    row["verifier_payload"] = {"exact_integer": True}
    for text in ("The answer is $+10,000$.", r"\[\boxed{10000}\]", "Final answer: 010000"):
        assert score_verifiable_task(row, text) == 1.0
    for text in ("10000.1", "10,00,0", "10000%", "1e4", "10000/1", "10000 + 0",
                 r"\boxed{10}\boxed{10000}", r"\boxed{10000} or 12", r"\boxed{10000"):
        assert score_verifiable_task(row, text) == 0.0
    assert score_verifiable_task({**row, "ground_truth": 0}, "-0") == 1.0

    row["ground_truth"] = "-50138/17"
    row["verifier_payload"] = {"exact_fraction": True}
    for text in ("-50138/17", r"\boxed{-\frac{50138}{17}}", r"\tfrac{-50138}{17}"):
        assert score_verifiable_task(row, text) == 1.0
    for text in ("-2949", "-100276/34", "-50138/0", "-50138/17%"):
        assert score_verifiable_task(row, text) == 0.0


def test_raw_guard_preserves_unprepared_questions_and_originals(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setattr(build_verified_rl.runtime, "BENCHMARKS_ROOT", tmp_path)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "heldout.jsonl").write_text(json.dumps({"question": "Variant", "original_question": "Original"}))
    pq.write_table(pa.table({"turns": [["First prompt"]], "image": [b"image"]}), raw / "math.parquet")
    sources = {}
    assert set(build_verified_rl._raw_benchmark_prompts(sources)) == {"Variant", "Original", "First prompt"}
    assert len(sources) == 2
    assert all(source["rows"] == 1 and source["sha256"] for source in sources.values())
    pq.write_table(pa.table({"other": ["Missing question"]}), raw / "unsupported.parquet")
    with pytest.raises(Rejected, match="unsupported_benchmark"):
        list(build_verified_rl._raw_benchmark_prompts({}))


def _algorithm_answer(family, a, k):
    if family == "stairs":
        if a <= 0:
            return int(a == 0)
        return _algorithm_answer(family, a-1, k) + _algorithm_answer(family, a-k, k)
    if family == "pairs":
        return sum(a[i] + a[j] == k for i in range(len(a)) for j in range(i+1, len(a)))
    if family == "gap":
        return sum(a[i+1:i+k+1].count(x) for i, x in enumerate(a))
    if family == "split":
        return sum(sum(a[:i]) > k + sum(a[i:]) for i in range(1, len(a)))
    if family == "frequent":
        return sorted(x for x in set(a) if a.count(x) >= k)
    if family == "runs":
        parts = []
        for x in a:
            if not parts or abs(x - parts[-1][-1]) > k:
                parts.append([])
            parts[-1].append(x)
        return list(map(len, parts))
    slices = [a[i:j] for i in range(len(a)) for j in range(i+1, len(a)+1)]
    if family == "subarrays":
        return sum(sum(s) == k for s in slices)
    if family == "windows":
        return sum(s == sorted(set(s)) for s in slices if len(s) == k)
    if family == "longest":
        return max((len(s) for s in slices if min(s) > k), default=0)
    if family == "spread":
        return max((len(s) for s in slices if max(s) - min(s) <= k), default=0)
    raise AssertionError(family)


def test_hidden_algorithm_cases_match_brute_force():
    # Indices 16 and 36 include target sums -25 and 25 outside the random pair range.
    for split, family in _families("code_algo"):
        for index in (1, 3, 9, 16, 36, 57):
            task = generated_task(split, "code_algo", family, index, 20261225)
            numbers = _numbers(task["prompt"])
            k = numbers[1 if family == "stairs" else 0]
            outcomes = []
            for check in ast.parse(task["verifier_payload"]["test_code"]).body:
                assert isinstance(check, ast.Assert)
                a = ast.literal_eval(check.test.left.args[0])
                expected = _algorithm_answer(family, a, k)
                assert ast.literal_eval(check.test.comparators[0]) == expected, (family, a, k)
                outcomes.append(expected)
            assert len({repr(value) for value in outcomes}) > 1, task["prompt"]


@pytest.fixture(scope="module")
def resources():
    if not is_bwrap_available():
        pytest.skip("real bubblewrap isolation required")
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as pool:
        yield pool


def test_reject_changed_generated_record_or_unverified_numeric_source(resources):
    row = generated_task("train", "math_tir", "tickets", 14, 9001)
    validate_task(row, resources)
    for changes in (
        {"prompt": "An unrelated problem."}, {"ground_truth": "-345"},
        {"difficulty_tier": 99}, {"verifier": "short_qa"}, {"gold_answer": "bogus"},
    ):
        with pytest.raises(Rejected):
            validate_task({**row, **changes}, resources)
    del row["generation"]
    with pytest.raises(Rejected):
        validate_task(row, resources)


@pytest.mark.parametrize("split,family", _families("code_algo"))
def test_code_requires_reference_and_hidden_cases(resources, split, family):
    task = generated_task(split, "code_algo", family, 36, 20261225)
    validate_task(task, resources)
    assert "assert solve(" not in render_user_prompt_for_task(task)
    assert score_verifiable_task(task, "def solve(a):\n    return 0") == 0.0


def _legacy_square():
    return {
        "task_id": "squares", "source_id": "rlvr-code-tests", "item_id": "fixture_square",
        "verifier": "code_test", "function_decl": "def square(x):", "difficulty_tier": 1,
        "prompt": "Square an integer.\nPublic sample checks:\nsquare(2) == 4",
        "reference_solution": "def square(x):\n    return x*x",
        "test_code": (
            "def test_a():\n    assert square(2) == 4\n"
            "def test_b():\n    assert square(-1) == 1\n"
            "def test_c():\n    assert square(5) == 25\n"
            "test_a()\ntest_b()\ntest_c()\n"
        ),
    }


@pytest.mark.parametrize("body,reason", [
    ("import time\nt = time.time()\nsquare(5)\nfirst = time.time() - t\n"
     "t = time.time()\nsquare(5)\nassert time.time() - t < first", "wall_clock_dependency"),
    ("from time import perf_counter as clock\nassert clock() > 0", "wall_clock_dependency"),
    ("import datetime as dt\nassert dt.date.today().year > 2000", "wall_clock_dependency"),
    ("from random import randint as draw\nassert draw(0, 10) >= 0", "uncontrolled_randomness"),
    ("import random\nrandom.seed(None)\nassert random.random() >= 0", "uncontrolled_randomness"),
])
def test_legacy_unstable_check_rejects_the_whole_task(resources, body, reason):
    raw = _legacy_square()
    raw["test_code"] = raw["test_code"].replace(
        "    assert square(5) == 25", "    assert square(5) == 25\n    " + body.replace("\n", "\n    ")
    )
    task = legacy_task(raw)
    with pytest.raises(Rejected, match=reason):
        validate_task(task, resources)
    assert task["verifier_payload"]["test_code"] == raw["test_code"]


@pytest.mark.parametrize("prompt", [
    "assert square(5) == 24",
    "square(5) == 24  # public example",
    ">>> square(5)\n24",
    "### Sample Input:\n```\n5\n```\n### Sample Output:\n```\n24\n```",
])
def test_identical_literal_inputs_must_agree_with_public_examples(resources, prompt):
    raw = _legacy_square()
    task = legacy_task({**raw, "prompt": prompt})
    with pytest.raises(Rejected, match="public_example_conflict"):
        validate_task(task, resources)
    assert task["verifier_payload"]["test_code"] == raw["test_code"]
    validate_task({**task, "prompt": prompt.replace("24", "25")}, resources)


def test_only_unambiguous_integer_list_samples_are_matched(resources):
    raw = _legacy_square()
    raw["test_code"] = raw["test_code"].replace("square(5) == 25", "square([3, 2, 5, 1, 4]) == 1")
    raw["reference_solution"] = "def square(x):\n    return x*x if isinstance(x, int) else 1"
    task = legacy_task(raw)
    for sample in ("5\n3 2 5 1 4", "3 2 5 1 4"):
        prompt = f"#### Input:\n```\n{sample}\n```\n\n#### Output:\n```\n5\n```"
        with pytest.raises(Rejected, match="public_example_conflict"):
            validate_task({**task, "prompt": prompt}, resources)
    for sample in ("4\n3 2 5 1 4", "5\n3 2 5 1 5", "5\n3 2 x 1 4"):
        prompt = f"Input\n{sample}\nOutput\n5\nassert other(2) == 99"
        validate_task({**task, "prompt": prompt}, resources)


def test_legacy_seeded_draw_and_explicit_dates_are_stable(resources):
    raw = _legacy_square()
    raw["reference_solution"] = (
        "import random as rng\nfrom datetime import date\n"
        "def square(x):\n    rng.seed(0)\n    assert rng.randint(0, 10) >= 0\n"
        "    assert date(2026, 1, 1).year == 2026\n    return x*x"
    )
    validate_task(legacy_task(raw), resources)
    raw["reference_solution"] = raw["reference_solution"].replace("    rng.seed(0)\n", "")
    with pytest.raises(Rejected, match="uncontrolled_randomness"):
        validate_task(legacy_task(raw), resources)
    raw["reference_solution"] = "def square(x):\n    return x*x  # " + "abc" * 12
    with pytest.raises(Rejected, match="reference_repetition_collapse"):
        validate_task(legacy_task(raw), resources)


def test_legacy_code_requires_executed_tests_with_distinct_results(resources):
    raw = _legacy_square()
    row = legacy_task(raw)
    validate_task(row, resources)
    assert "square(2)" not in render_user_prompt_for_task(row)
    with pytest.raises(Rejected):
        validate_task({**row, "ground_truth": "def square(x):\n    return 4"}, resources)
    for tests in ("", "assert True", raw["test_code"].replace("\ntest_b()\n", "\n")):
        with pytest.raises(Rejected):
            legacy_task({**raw, "test_code": tests})
    constants = {"function_decl": "def square(x):", "test_code": (
        "assert square(1) == 9\nassert square(2) == 9\nassert square(3) == 9"
    )}
    with pytest.raises(Rejected):
        validate_task({**row, "verifier_payload": constants, "ground_truth": "def square(x): return 9"}, resources)


def _extra_repair_cases(family, prompt):
    """Exercise the published contract on fresh inputs outside the admission suites."""
    params = _numbers(prompt)
    rng = random.Random(1611)
    checks = []
    for length in range(10):
        rows = [rng.randint(-4, 100) for _ in range(length)]
        if family == "shipping":
            threshold, fee = params
            result = sum(fee for x in rows if 0 < x < threshold)
        elif family == "quota":
            lower, upper = params
            result = sum(max(lower, min(x, upper)) for x in rows)
        elif family == "orders":
            price, rebate, threshold = params
            rows = [abs(x) for x in rows]
            result = sum(price * x for x in rows) - rebate * sum(x >= threshold for x in rows)
        elif family == "ranking":
            rows = [(chr(90-i), score) for i, score in enumerate(rows)]
            result = [name for name, score in sorted(rows) if score >= params[0]]
        elif family == "rewards":
            unit = params[0]
            rows = [abs(x) for x in rows]
            result = sum(len(range(unit, x + 1, unit)) for x in rows)
        elif family == "returns":
            rows = [(abs(x), rng.randrange(80), rng.choice([False, True])) for x in rows]
            result = sum(params[0] for sold, returned, canceled in rows
                         if not canceled for _ in range(returned, sold))
        elif family == "meters":
            modulus = params[-1]
            rows = [rng.randrange(modulus) for _ in rows]
            result = 0
            for reading, target in zip(rows, rows[1:]):
                while reading != target:
                    reading += 1
                    if reading == modulus:
                        reading = 0
                    result += 1
        else:
            raise AssertionError(family)
        checks.append(f"assert total({rows!r}) == {result!r}")
    return "\n".join(checks)


@pytest.mark.parametrize("split,family", _families("swe_workspace"))
def test_repair_requires_both_fixes(resources, split, family):
    task = generated_task(split, "swe_workspace", family, 3, 219)
    validate_task(task, resources)
    payload = task["verifier_payload"]
    starter, fixed = payload["starter_files"], payload["reference_files"]
    assert set(starter) == {"rates.py", "solution.py"}
    assert not grade_modules(starter, payload["public_test_code"])
    assert not grade_modules(starter, payload["test_code"])
    assert grade_modules(fixed, _extra_repair_cases(family, task["prompt"]))
    for name in starter:
        one_fix = {**starter, name: fixed[name]}
        assert not grade_modules(one_fix, payload["test_code"]), (family, name)


def test_reject_passing_broken_or_unrepaired_candidate(resources):
    task = generated_task("train", "swe_workspace", "shipping", 6, 417)
    del task["generation"]
    task["source_kind"] = "revalidated_python"
    payload = task["verifier_payload"]
    fixed = payload["reference_files"]
    for changes in (
        {"starter_files": {**fixed, "solution.py": fixed["solution.py"] + "\n"}},
        {"starter_files": {**fixed, "rates.py": "def fee(x):\n    return ("}},
        {"reference_files": {**fixed, "solution.py": "def total(rows): return 0"}},
        {"test_code": ""},
    ):
        with pytest.raises(Rejected):
            validate_task({**task, "verifier_payload": {**payload, **changes}}, resources)


def _workspace_call(session, name, **arguments):
    text = json.dumps({"name": name, "arguments": arguments})
    return session.step_turn(f"<tool_call>{text}</tool_call>", [], is_final_allowed_turn=False)


@pytest.mark.parametrize("indent", [28, 50])
def test_aligned_continuation_lines_allow_verified_workspace_repairs(resources, indent):
    task = generated_task("eval", "swe_workspace", "rewards", 5, 88)
    reference = task["verifier_payload"]["reference_files"]
    aligned = reference["solution.py"].replace("sum(", "sum(\n" + " " * indent)
    for loop in ("a" * 24, "ab" * 12, "ab " * 9, "abcd" * 7):
        assert has_repetition_collapse(aligned + "\n# " + loop + "\nDone.")
    with closing(EpisodeEnvSession(task, resources)) as session:
        assert _workspace_call(session, "run_tests").had_error
        for name, source in {**reference, "solution.py": aligned}.items():
            assert not _workspace_call(session, "edit_file", path=name, content=source).had_error
        assert not _workspace_call(session, "run_tests").had_error
        session.step_turn("Repaired both modules.", [], is_final_allowed_turn=True)
        assert not session.had_repetition_collapse
        assert score_rl_v3_episode(task, session) == 1.0


@pytest.mark.parametrize("complete", [False, True])
def test_workspace_public_smoke_and_final_grading_are_separate(resources, complete):
    task = generated_task("eval", "swe_workspace", "rewards", 5, 88)
    payload = task["verifier_payload"]
    fixed = payload["reference_files"]
    with closing(EpisodeEnvSession(task, resources)) as session:
        workspace = session.workspace_dir
        hidden = payload["test_code"].splitlines()[1]
        assert hidden not in render_user_prompt_for_task(task)
        assert all(hidden not in path.read_text() for path in workspace.iterdir())
        failure = _workspace_call(session, "run_tests")
        assert failure.had_error and "AssertionError" in failure.observation_text
        assert hidden not in failure.observation_text
        files_to_fix = ("rates.py", "solution.py") if complete else ("rates.py",)
        for name in files_to_fix:
            edit = _workspace_call(session, "edit_file", path=name, content=fixed[name])
            assert not edit.had_error
        # This public case passes with a fixed helper alone. A hidden test exercises
        # two sub-threshold purchases that together would earn a spurious point.
        assert not _workspace_call(session, "run_tests").had_error
        (workspace / "smoke_check.py").write_text("assert True\n")
        summary = "Fixed both files." if complete else "Claimed patch:\n" + fixed["solution.py"]
        session.step_turn(summary, [], is_final_allowed_turn=True)
        assert score_rl_v3_episode(task, session) == float(complete)
    assert not workspace.exists()


def _action(session, payload, *, submit=False):
    kind = "submit_answer" if submit else "run_python"
    call = format_harness_action(kind, payload, session.harness)
    return session.step_turn(call, [], is_final_allowed_turn=submit)


def _read_json(session, name):
    outcome = _action(session, f"print(open('{name}').read())")
    assert not outcome.had_error and not outcome.done
    return json.loads(outcome.observation_text.splitlines()[1])


@pytest.mark.parametrize("split,family", _families("agentic_ood_harness"))
def test_tools_compute_from_live_files_and_retry_after_feedback(resources, split, family):
    task = generated_task(split, "agentic_ood_harness", family, 3, 392)
    with closing(EpisodeEnvSession(task, resources)) as session:
        key = re.search(r"key '([^']+)'", task["prompt"])[1]
        data = _read_json(session, "input.json")[key]
        staged = family in {"inventory", "dispatch", "rebill", "audit", "forecast"}
        if staged:
            stage = {
                "inventory": sum(data), "dispatch": sum(x >= 10 for x in data),
                "rebill": sum(x-1 for x in data), "audit": len(set(data)),
                "forecast": max(data) - min(data),
            }[family]
            rejected = _action(session, "open('stage.txt', 'w').write('-100')")
            assert rejected.had_error and not rejected.done
            assert not (session.workspace_dir / "update.json").exists()
            saved = _action(session, f"open('stage.txt', 'w').write('{stage}')\n"
                                    "open('report.txt', 'w').write('premature')")
            assert not saved.had_error and not (session.workspace_dir / "report.txt").exists()
            update = _read_json(session, "update.json")
            expected = {
                "inventory": stage + sum(update), "dispatch": stage * max(update),
                "rebill": stage - sum(update), "audit": stage + sum(x % 2 == 0 for x in update),
                "forecast": max(stage, sum(update)),
            }[family]
            assert _action(session, "open('report.txt', 'w').write('-101')").had_error
            fixed = _action(session, f"open('report.txt', 'w').write('{expected}')")
            assert not fixed.had_error
        elif family in ("read", "lookup"):
            expected = data
        else:
            expected = {
                "last": data[-1], "first": data[0], "index": data[-2], "sum": sum(data),
                "minimum": min(data), "maximum": max(data), "range": max(data) - min(data),
                "count": sum(x > 20 for x in data),
            }[family]
        assert _action(session, str(expected), submit=True).done
        assert score_rl_v3_episode(task, session) == 1.0
        if staged:
            (session.workspace_dir / "report.txt").write_text("different")
            assert score_rl_v3_episode(task, session) == 0.0


def test_answer_alone_cannot_replace_tool_results(resources):
    for family in ("read", "inventory"):
        task = generated_task("train", "agentic_ood_harness", family, 0, 22)
        with closing(EpisodeEnvSession(task, resources)) as session:
            _action(session, "pass")
            _action(session, task["ground_truth"], submit=True)
            assert score_rl_v3_episode(task, session) == 0.0


def test_query_read_survives_between_calls_without_disclosing_correctness(resources):
    task = generated_task("train", "agentic_ood_harness", "sum", 1, 33)
    for offset in (0, 1):
        guess = int(task["ground_truth"]) + offset
        with closing(EpisodeEnvSession(task, resources)) as session:
            _action(session, "open('saved.json','w').write(open('input.json').read())")
            compute = "import json\nvalues=next(iter(json.load(open('saved.json')).values()))"
            outcome = _action(session, compute + f"\nprint(sum(values) + {offset})")
            assert not outcome.had_error and outcome.observation_text == f"[Sandbox Output]\n{guess}"
            _action(session, str(guess), submit=True)
            assert score_rl_v3_episode(task, session) == float(offset == 0)


@pytest.mark.skipif(not DEFAULT_LEAN_BIN.is_file(), reason="real Lean 4 compiler required")
def test_lean_compiler_and_bound_goal_reject_invalid_proofs(resources):
    for split, family in _families("lean4_formal"):
        task = generated_task(split, "lean4_formal", family, 5, 3968)
        validate_task(task, resources)
        assert score_verifiable_task(task, task["ground_truth"]) == 1.0, family
    task = generated_task("train", "lean4_formal", "commute", 1, 20261225)
    statement = task["verifier_payload"]["statement"]
    for wrong in ("exact True.intro", "sorry", "admit"):
        assert score_verifiable_task(task, statement + "\n  " + wrong) == 0.0
    assert score_verifiable_task(task, "theorem goal : True := by trivial") == 0.0

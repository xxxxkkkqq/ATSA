# SPDX-License-Identifier: Apache-2.0

"""Role boundaries, exact rewards, adaptive decisions and executable math demonstrations."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import comb, prod
from types import SimpleNamespace

import pytest

from src.rl_v3.envs import parse_chatml_tool_call
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE
from src.rlvr_verifiers import score_verifiable_task
from tests.test_rl_v3_curriculum import _release
from tests.test_verified_rl_harness import _sft_turns
from tests.test_verified_rl_recovery import _Tokenizer
from tools import verified_rl_advanced_math as math


def test_distinct_roles_and_canonical_metadata():
    train = [math._task(family, i) for family in math._TRAIN for i in range(math.TRAIN_COUNT)]
    probes = list(math.advanced_math_holdout())
    demos = list(math.advanced_math_demos())
    assert len(train) == 336 and len(demos) == 56 and len(probes) == 36
    assert math.RL_COUNT == len(train) + len(math._PROBLEMS) == 348
    assert Counter(t["capability_level"] for t in train) == {"L4": 96, "L5": 144, "L6": 96}
    assert Counter(t["capability_level"] for t in probes) == {"L4": 12, "L5": 12, "L6": 12}
    rows = train + probes + demos
    for key in ("task_id", "prompt", "source_id"):
        assert len({t[key] for t in rows}) == len(rows)
    assert {t["template_id"] for t in train} == {t["template_id"] for t in demos}
    assert not {t["template_id"] for t in train} & {t["template_id"] for t in probes}
    assert all(math.validate_advanced_math(t) for t in train)
    assert all(not math.validate_advanced_math(t) for t in probes + demos)
    for row in train[:1] + probes[:1] + demos[:1]:
        for changes in [dict(prompt="other"), dict(ground_truth="0"), dict(template_author="other"),
                        dict(teacher="other"), dict(verifier_payload={"exact_integer": True}),
                        dict(difficulty_tier=float(row["difficulty_tier"]))]:
            forged = {**row, **changes}
            assert not math.validate_advanced_math(forged)
            with pytest.raises(ValueError):
                math.reference_program(forged)
    for row in train[:1] + probes[:1]:
        with pytest.raises(ValueError):
            math.demo_program(row)


def test_public_counting_questions_share_one_bucket_but_keep_distinct_ids(monkeypatch):
    tasks = []
    for line, (_, solver) in math._PROBLEMS.items():
        text = f"Fixture question {line}"
        monkeypatch.setitem(math._PROBLEMS, line, (sha256(text.encode()).hexdigest(), solver))
        tasks.append(math._public_task(line, text))
    assert {task["template_id"] for task in tasks} == {"math_tir.advanced.hendrycks_counting"}
    assert len({task["task_id"] for task in tasks}) == len({task["source_id"] for task in tasks}) == 12


def test_public_solvers_and_pinned_provenance(tmp_path):
    assert math._public_answers() == {
        214: Fraction(91, 100), 349: 5, 353: 58, 357: 90, 371: 253, 420: 167, 509: 3,
        526: Fraction(3, 16), 624: Fraction(6, 7), 675: Fraction(35, 72), 721: Fraction(7, 24), 747: 24,
    }
    # A public question cannot be admitted merely by declaring the right source and row.
    with pytest.raises(ValueError, match="Unexpected upstream"):
        math._public_task(349, "Different question")
    source = tmp_path / "untrusted.parquet"
    source.write_bytes(b"not the pinned training split")
    with pytest.raises(ValueError, match="pinned"):
        list(math.advanced_math_tasks(source))


def test_exact_scoring_applies_to_one_complete_numeric_field_only():
    for row in [*math.advanced_math_demos(), *math.advanced_math_holdout()]:
        value = Fraction(row["ground_truth"])
        assert row["verifier_payload"]["strict_single_answer"] is True
        assert score_verifiable_task(row, str(value)) == 1
        assert score_verifiable_task(row, rf"\boxed{{{value}}}") == 1
        assert score_verifiable_task(row, f"Final Answer: {value}") == 1
        if value.denominator > 1:
            assert score_verifiable_task(row, rf"\boxed{{\frac{{{value.numerator}}}{{{value.denominator}}}}}") == 1
        for invalid in (
            str(float(value)), str(value + 1), f"{2 * value.numerator}/{2 * value.denominator}",
            f"{value} kg", rf"-\boxed{{{value}}}", rf"2 \times \boxed{{{value}}}",
            f"Answer: {value + 1}\nAnswer: {value}", rf"\boxed{{0}} \boxed{{{value}}}",
            f"{value} or 0", "1/0", "inf", "NaN",
        ):
            assert score_verifiable_task(row, invalid) == 0, invalid
    legacy = {"verifier_type": "math", "verifier_payload": {"exact_integer": True}, "ground_truth": "5"}
    assert score_verifiable_task(legacy, r"The calculation gives \boxed{5}") == 1


def test_model_comparison_has_nonzero_signed_errors():
    for family in ("quota_rooks", "conditioned_dice", "weighted_trees", "stopping_race"):
        cases = math._bank(family)
        values = {p.answer for p in cases}
        assert 0 not in values and min(values) < 0 < max(values)
        assert len(values) == len(cases)
        assert all("minus the analyst's" in p.prompt for p in cases)
    for case in math._bank("word_constraints"):
        counts, pairs = case.args
        assert pairs < min(counts[:2])


def test_inspection_needs_both_observation_and_depletion():
    for case in math._bank("inspection_policy"):
        n, low, high, prior, prize, cash = case.args
        choices = []
        for seen in range(4):
            margin = sum(
                weight * comb(red, seen) * comb(n - red, 3 - seen)
                * (prize * comb(red - seen, 2) - cash * comb(n - 3, 2))
                for red, weight in ((low, prior), (high, 6 - prior))
            )
            assert margin
            choices.append(margin > 0)
        assert sum(a != b for a, b in zip(choices, choices[1:])) >= 2


def test_sensor_optimum_requires_fees_and_report():
    for case in math._bank("failure_signal"):
        rates, fees, accuracy, reward = case.args
        choices = []
        fee_sensitive = False
        for report in (0, 1):
            success = [0] * 4
            mass = 0
            for state in product((0, 1), repeat=4):
                if all(state[:2]) or all(state[2:]):
                    continue
                weight = prod(p if works else 10 - p for p, works in zip(rates, state))
                weight *= accuracy if state[0] == report else 10 - accuracy
                mass += weight
                for i, partner in enumerate((1, 0, 3, 2)):
                    success[i] += weight * state[partner]
            net = [reward * count - mass * fee for count, fee in zip(success, fees)]
            assert net.count(max(net)) == 1
            choices.append(net.index(max(net)))
            fee_sensitive |= success[choices[-1]] < max(success)
        assert choices[0] // 2 != choices[1] // 2 and fee_sensitive


def test_inventory_has_unique_adaptive_policies_in_both_directions():
    winners = set()
    for case in math._bank("inventory_recourse"):
        cost, rush, price, first, low, high = case.args
        profits = {}
        for order, small, large in product(range(5), repeat=3):
            profit = -100 * cost * order
            for demand, freq, chance, extra in [(1, first, low, small), (3, 10 - first, high, large)]:
                stock = max(order - demand, 0) + extra
                sales = 10 * min(order, demand) + chance * min(stock, 1) + (10 - chance) * min(stock, 4)
                profit += freq * (price * sales - 10 * rush * extra)
            profits[order, small, large] = Fraction(profit, 100)
        best = max(profits.values())
        assert best == case.answer
        winner, = [policy for policy in profits if profits[policy] == best]
        assert winner[1] != winner[2]
        winners.add(winner)
    assert len({order for order, _, _ in winners}) > 1
    assert {low > high for _, low, high in winners} == {True, False}


@pytest.mark.skipif(not is_bwrap_available(), reason="requires the training sandbox")
def test_all_demo_turns_run_in_training_sandbox(tmp_path):
    tok = _Tokenizer()
    _release(tmp_path, [math._task(family, 0) for family in math._TRAIN])
    tasks = {t["task_id"]: t for t in math.advanced_math_demos()}

    def check(pool, source, sample_id, ids, **row):
        task = tasks.pop(row["instance"])
        assert pool == "sft_math" and source == math.SOURCE
        assert sample_id == f"advanced_math:{task['task_id']}"
        assert row["source_date"] == task["source_date"] == row["generated_on"]
        assert row["template_author"] == task["template_author"] == math.AUTHOR
        assert row["authoring"] == PROGRAMMATIC_TEMPLATE and row["tool_checked"] is True
        assert "teacher" not in row and "original_teacher" not in row
        action, final = _sft_turns(tok, task, ids)
        assert list(map(tuple, row["supervised_ranges"])) == [action[:2], final[:2]]
        call = parse_chatml_tool_call(action[2])
        assert call.name == "run_python" and call.arguments == {"code": math.demo_program(task)}
        assert action[3] == task["ground_truth"]
        assert final[2] == rf"\boxed{{{action[3]}}}" and final[3] is None

    math.write_advanced_math_demos(tmp_path, SimpleNamespace(pools={}), tok, check)
    assert not tasks

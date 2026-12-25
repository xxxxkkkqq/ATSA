# SPDX-License-Identifier: Apache-2.0

"""Contrast pairs, printed-problem oracles and real tool execution for quantitative replay."""

from collections import Counter
from fractions import Fraction
from itertools import batched
import re

import pytest

from src.rl_v3.sandbox import is_bwrap_available, run_sandboxed_python
from src.rlvr_verifiers import score_verifiable_task
from tools.verified_rl_quantitative import (
    SOURCE,
    SOURCE_DATE,
    quantitative_demo,
    quantitative_tasks,
    validate_quantitative,
)


def _from_prompt(prompt):
    """Solve from the displayed quantities and question, without reading the source ID."""
    numbers = list(map(int, re.findall(r"\d+", prompt)))
    if "rail" in prompt:
        length, pieces, cuts, loss, *bundle = numbers
        assert cuts == pieces - 1
        return Fraction((length - cuts * loss) * (bundle[0] if bundle else 1), pieces)
    if "dryer" in prompt:
        active, idle, total, pause = numbers
        power = [idle] * pause + [active] * (total - pause)
        if "active drying alone" in prompt:
            power = power[pause:]
        return sum(Fraction(watts, 60) for watts in power)
    if "tank" in prompt:
        initial, a, b, refill, c, d = numbers
        volume = (initial * (1 - Fraction(a, b)) + refill) * (1 - Fraction(c, d))
        return initial + refill - volume if "drained in total" in prompt else volume
    if "recorder" in prompt:
        x_min, x_max, y_min, y_max, limit = numbers
        count = 0
        for x in range(x_min, x_max + 1):
            for y in range(y_min, y_max + 1):
                if x * y < limit or (x * y == limit and "at most" in prompt):
                    count += 1
        return count
    if "rework" in prompt:
        size, first, second = numbers
        joint = Fraction(first, 2 * size)
        if "Given that the part needs rework" in prompt:
            return joint / Fraction(first + second, 2 * size)
        return joint / Fraction(1, 2)
    assert "syrup" in prompt
    start, current, desired = numbers
    added = Fraction(start * (current - desired), desired)
    return added if "grams of water" in prompt else start + added


def test_quantitative_pairs_have_distinct_answers_and_opposite_demonstration_modes():
    rows = list(quantitative_tasks(20261225))
    assert rows == list(quantitative_tasks(20261225))
    assert rows != list(quantitative_tasks(20261226))
    assert (
        len(rows) == len({r["task_id"] for r in rows}) == len({r["prompt"] for r in rows}) == 384
    )
    templates = Counter(r["template_id"] for r in rows)
    assert len(templates) == 6 and set(templates.values()) == {64}
    for first, second in batched(rows, 2):
        assert first["template_id"] == second["template_id"]
        assert first["source_id"].split(":")[2:] == second["source_id"].split(":")[2:]
        assert first["ground_truth"] != second["ground_truth"]
        assert (
            quantitative_demo(first)["direct_answer"] != quantitative_demo(second)["direct_answer"]
        )


def test_exact_answers_and_demonstrations_from_printed_problems():
    for row in quantitative_tasks(20261225):
        assert validate_quantitative(row)
        assert row["source_dataset"] == SOURCE and row["source_date"] == SOURCE_DATE
        assert row["source_kind"] == "derived_quantitative" and row["split"] == "train"
        assert row["rl_track"] == "math_tir" and row["verifier_type"] == "math"
        answer = _from_prompt(row["prompt"])
        assert str(answer) == row["ground_truth"]
        kind = "exact_integer" if answer.denominator == 1 else "exact_fraction"
        assert row["verifier_payload"] == {kind: True}
        demo = quantitative_demo(row)
        assert demo["direct_answer"] == ("code" not in demo)
        assert demo["answer"].count(r"\boxed{") == 1
        assert demo["answer"].endswith(rf"\boxed{{{answer}}}")
        assert score_verifiable_task(row, demo["answer"]) == 1.0
        assert score_verifiable_task(row, str(answer + 1)) == 0.0
        assert (
            score_verifiable_task(row, f"{2 * answer.numerator}/{2 * answer.denominator}") == 0.0
        )


@pytest.mark.skipif(not is_bwrap_available(), reason="real sandbox required")
def test_quantitative_tool_code_prints_the_exact_requested_quantity(tmp_path):
    executed = 0
    for row in quantitative_tasks(20261225):
        demo = quantitative_demo(row)
        if demo["direct_answer"]:
            continue
        result = run_sandboxed_python(
            ["-I", "-B", "-c", demo["code"]],
            workspace_dir=tmp_path,
            workspace_readonly=True,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == row["ground_truth"]
        executed += 1
    assert executed == 192


def test_quantitative_validation_rejects_tampered_sources_prompts_and_answers():
    row = next(quantitative_tasks(20261225))
    for key, value in (
        ("source_id", None),
        ("source_id", "unknown:0:123"),
        ("source_id", "rail:2:211:5:4"),
        ("source_id", "rail:1:212:5:4"),  # uneven integer cut
        ("source_id", "rail:0:211:5"),
        ("source_id", "rail:1:211:0:4"),
        ("source_id", "inspection:0:12:5:7"),  # both queries have the same denominator
        ("source_dataset", "unknown"),
        ("source_date", "2026-01-01"),
        ("split", "eval"),
        ("difficulty_tier", True),
        ("verifier_payload", {"exact_integer": 1}),
        ("ground_truth", "999"),
        ("prompt", row["prompt"].replace("equal", "unequal")),
    ):
        corrupted = {**row, key: value}
        assert not validate_quantitative(corrupted)
        with pytest.raises(ValueError, match="invalid quantitative"):
            quantitative_demo(corrupted)

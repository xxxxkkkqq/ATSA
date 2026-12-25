# SPDX-License-Identifier: Apache-2.0

"""Exact labels, source identity and deterministic sampling for the science extension."""

from collections import Counter
from fractions import Fraction

import pytest

from src.rl_v3.sandbox import is_bwrap_available, run_sandboxed_python
from src.rlvr_verifiers import score_verifiable_task
from tools.verified_rl_science import _task, science_demo, science_tasks, validate_science


@pytest.mark.parametrize(
    "family,tier,params,expected",
    [
        ("springs", 1, (2, 2, 3), "4"),
        ("springs", 3, (2, 3, 2, 3, 8), "23/3"),
        ("poisson", 2, (4, 1, 2), "3"),
        ("poisson", 4, (6, 2, 3, 6, 2), "5/6"),
        ("microstates", 1, (5, 2, 2), "40"),
        ("microstates", 3, (6, 4, 2, 3), "300"),
        ("walk_time", 2, (4, 1, 3), "9/2"),
        ("walk_time", 4, (4, 2, 1, 3), "16/5"),
        ("triangle", 2, (1, 1, 1), "1/24"),
        ("triangle", 4, (1, 1, 1, 2, 7), "103/21"),
    ],
)
def test_reference_cases(family, tier, params, expected):
    row = _task(family, tier, params)
    assert validate_science(row)
    assert row["ground_truth"] == expected


def test_reproducible_science_release_and_exact_grading():
    rows = list(science_tasks(20261225))
    assert rows == list(science_tasks(20261225))
    assert rows != list(science_tasks(42))
    assert len({row["task_id"] for row in rows}) == len({row["prompt"] for row in rows}) == 480
    strata = Counter((row["template_id"], row["difficulty_tier"]) for row in rows)
    assert len(strata) == 10 and set(strata.values()) == {48}
    for row in rows:
        assert row["split"] == "train" and row["source_date"] == "2026-12-25"
        assert row["source_kind"] == "derived_science" and "generation" not in row
        assert row["prompt"].endswith(
            " Use an integer for whole numbers, otherwise a reduced fraction p/q. Omit units."
        )
        assert validate_science(row)
        gold = Fraction(row["ground_truth"])
        assert str(gold) == row["ground_truth"]
        assert score_verifiable_task(row, rf"\boxed{{{gold}}}") == 1
        assert score_verifiable_task(row, str(gold + 1)) == 0
        assert score_verifiable_task(row, f"{2 * gold.numerator}/{2 * gold.denominator}") == 0


def test_reject_invalid_source_parameters_and_mismatched_labels():
    row = _task("springs", 1, (2, 2, 3))
    for key, value in (
        ("source_id", None),
        ("source_id", "springs:1:2:2"),
        ("source_id", "springs:1:2:2:3:7"),
        ("source_id", "springs:1:0:2:3"),
        ("source_id", "springs:1:2:2:4"),
        ("source_id", "unknown:2:2:2:2"),
        ("source_dataset", "other"),
        ("source_date", "2026-01-01"),
        ("split", "eval"),
        ("difficulty_tier", True),
        ("verifier_payload", {"exact_integer": 1}),
        ("ground_truth", "3"),
        ("prompt", row["prompt"].replace("2 kg", "4 kg")),
    ):
        assert not validate_science({**row, key: value}), (key, value)
        with pytest.raises(ValueError, match="invalid science"):
            science_demo({**row, key: value}, use_tool=True)


def test_science_demos_match_prompt_mode_and_return_a_single_exact_value():
    for row in science_tasks(20261225):
        plain = science_demo(row, use_tool=False)
        checked = science_demo(row, use_tool=True)
        assert plain["direct_answer"] == (row["rl_track"] == "math_tir")
        assert "code" not in plain and checked["code"] and not checked["direct_answer"]
        answer = checked["answer"]
        assert answer == plain["answer"] and answer.count(r"\boxed{") == 1
        assert answer.endswith(rf"\boxed{{{row['ground_truth']}}}")
        assert score_verifiable_task(row, answer) == 1.0


@pytest.mark.skipif(not is_bwrap_available(), reason="real sandbox required")
def test_science_tool_examples_cover_each_level_and_check_their_results(tmp_path):
    seen = set()
    for row in science_tasks(20261225):
        key = row["template_id"], row["difficulty_tier"]
        if key in seen:
            continue
        seen.add(key)
        code = science_demo(row, use_tool=True)["code"]
        result = run_sandboxed_python(
            ["-I", "-B", "-c", code],
            workspace_dir=tmp_path,
            workspace_readonly=True,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == row["ground_truth"]
    assert len(seen) == 10

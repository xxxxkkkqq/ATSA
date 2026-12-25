# SPDX-License-Identifier: Apache-2.0

"""Check the printed graphs, exact answers and counterbalanced examples."""

import ast
from collections import Counter, defaultdict
from fractions import Fraction
from math import gcd

import pytest

from src.rlvr_verifiers import score_verifiable_task
from tools.verified_rl_graph import SOURCE, graph_demo, graph_tasks, validate_graph


@pytest.fixture(scope="module")
def rows():
    return list(graph_tasks(20261225))


def test_release_and_demonstrations(rows):
    assert rows == list(graph_tasks(20261225))
    assert rows != list(graph_tasks(42))
    assert len({r["task_id"] for r in rows}) == len({r["prompt"] for r in rows}) == len(rows) == 288
    modes = Counter()
    labels = Counter()
    for row in rows:
        assert validate_graph(row)
        assert row["source_dataset"] == SOURCE and row["source_date"] == "2026-12-25"
        assert row["source_kind"] == "derived_graph" and row["split"] == "train"
        demo = graph_demo(row)
        mode = row["template_id"], demo["direct_answer"]
        modes[mode] += 1
        answer = row["ground_truth"]
        assert demo["answer"].count(r"\boxed{") == 1
        assert demo["answer"].endswith(rf"\boxed{{{answer}}}")
        assert score_verifiable_task(row, demo["answer"]) == 1
        if row["verifier_type"] == "mcq":
            assert row["rl_track"] == "stem_logic_long" and row["verifier_payload"] == {}
            assert "code" not in demo
            labels[mode, answer] += 1
            for letter in "ABCD":
                assert score_verifiable_task(row, letter) == int(letter == answer)
        else:
            assert row["rl_track"] == "math_tir" and row["verifier_type"] == "math"
            value = Fraction(answer)
            assert str(value) == answer
            assert score_verifiable_task(row, str(value + 1)) == 0
            assert ("code" in demo) != demo["direct_answer"]
            if "code" in demo:
                ast.parse(demo["code"])
    assert len(modes) == 12 and set(modes.values()) == {24}
    assert len(labels) == 16 and set(labels.values()) == {6}


def test_mcq_witness_in_displayed_options(rows):
    for row in rows:
        if row["verifier_type"] != "mcq":
            continue
        question, *options = row["prompt"].splitlines()
        blocks = {option[0]: ast.literal_eval(option[3:]) for option in options}
        assert list(blocks) == list("ABCD")
        destinations = ast.literal_eval(question.split(" are ")[1].split(". ")[0])
        label = {state: letter for letter, block in blocks.items() for state in block}
        assert sorted(label) == list(range(len(destinations)))
        valid = []
        for letter, block in blocks.items():
            if row["template_id"].endswith(".closed"):
                for start in block:
                    reach = {start}
                    for _ in block:
                        reach.update({v for u in reach for v in destinations[u]})
                    if reach != set(block):
                        break
                else:
                    valid.append(letter)
            else:
                u, v = block
                left = Counter(label[i] for i in destinations[u])
                right = Counter(label[i] for i in destinations[v])
                if left != right:
                    valid.append(letter)
        assert valid == [row["ground_truth"]]


def test_period_from_first_returns(rows):
    seen = set()
    periods = defaultdict(set)
    for row in rows:
        if not row["template_id"].endswith(".period"):
            continue
        before, after = row["prompt"].split(". What is the period of state ")
        start = int(after.split(",")[0])
        arcs = ast.literal_eval(before.split(" are ")[1])
        n = len({u for u, v in arcs})
        frontier = {start}
        returns = []
        for length in range(1, n + 1):
            frontier = {v for u, v in arcs if u in frontier}
            if start in frontier:
                returns.append(length)
                frontier.remove(start)
        assert not frontier
        assert str(gcd(*returns)) == row["ground_truth"]
        periods[n].add(gcd(*returns))
        seen.add(tuple(returns))
    assert len(seen) == 48
    assert all(len(values) > 1 for values in periods.values())


def test_mismatched_task_rejected(rows):
    original = rows[0]
    for name, value in (
        ("source_id", None), ("source_id", "unknown:2"), ("source_id", "distance:-1"),
        ("source_id", "distance:99999"), ("source_date", "2026-01-01"), ("split", "eval"),
        ("prompt", original["prompt"] + " Extra hint"), ("ground_truth", "-1"),
        ("difficulty_tier", True), ("verifier_payload", {"exact_integer": 1}),
    ):
        bad = {**original, name: value}
        assert not validate_graph(bad)
        with pytest.raises(ValueError):
            graph_demo(bad)

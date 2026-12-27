# SPDX-License-Identifier: Apache-2.0

from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
import re
import sys

import pytest

from tools import atsa_skill_exam as exam


@pytest.fixture(scope="module")
def rows():
    return exam.make_exam()


def test_inventory_and_answers(rows):
    assert len(rows) == len({r["task_id"] for r in rows}) == len({r["prompt"] for r in rows}) == 1000
    assert Counter(Counter(r["module"] for r in rows).values()) == {100: 10}
    assert Counter(Counter(r["template_id"] for r in rows).values()) == {20: 50}
    assert Counter(r["level"] for r in rows) == {"L1": 80, "L2": 680, "L3": 240}
    assert max(Counter((r["template_id"], r["answer"]) for r in rows).values()) <= 2
    for row in rows:
        prompt, answer = row["prompt"], row["answer"]
        assert row["split"] == "eval" and prompt.isascii() and "<|" not in prompt
        assert len(prompt) < 256
        assert abs(Fraction(answer)) not in map(Fraction, re.findall(r"[0-9]+(?:/[0-9]+)?", prompt))
        assert exam.grade(answer, answer) and exam.grade(rf"\boxed{{{answer}}}", answer)
        assert not exam.grade(str(Fraction(answer) + 1), answer)


def test_equations_and_condition_pairs(rows):
    pairs = defaultdict(list)
    for row in rows:
        if row["pair_id"]:
            pairs[row["pair_id"]].append(row)
        else:
            assert row["variant"] is None
    assert len(pairs) == 150
    assert pairs.keys().isdisjoint(row["task_id"] for row in rows)
    for left, right in pairs.values():
        assert left["params"] == right["params"]
        variants = {left["variant"], right["variant"]}
        if left["module"] == "contrasts":
            assert variants == {"a", "b"} and left["answer"] != right["answer"]
        else:
            assert variants == {"equation", "story"} and left["answer"] == right["answer"]


def test_single_canonical_response():
    assert exam.parse_answer(" 0\n") == "0"
    assert exam.parse_answer(r"\boxed{ -7/11 }") == "-7/11"
    for text in (None, "", "2 3", "02", "-0", "4/2", "-4/6", "1/0", "1/-2", "2/1", "3.0", "4 kg",
                 "Answer: 4", "4\n4", "3+1", "0" * 300, r"-\boxed{4}", r"\boxed{2}\boxed{4}",
                 r"\boxed{4.}", r"\boxed{4} or 0", "<think>4</think>4"):
        assert exam.parse_answer(text) is None
        assert not exam.grade(text, "4")


def test_frozen_cli_and_no_overwrite(rows, tmp_path, monkeypatch):
    path = tmp_path / "exam"
    monkeypatch.setattr(sys, "argv", ["exam", str(path)])
    exam.main()
    data = (path / "exam.jsonl").read_bytes()
    meta = json.loads((path / "manifest.json").read_bytes())
    assert meta["exam_sha256"] == sha256(data).hexdigest()
    assert meta["exam_sha256"] == "eebd360b2925f1245771437714dd5bd03c8d18347539d53609de9c209be57722"
    assert meta["records"] == 1000 and meta["pairs"] == 150
    assert list(map(json.loads, data.splitlines())) == rows
    with pytest.raises(FileExistsError):
        exam.main()
    assert (path / "exam.jsonl").read_bytes() == data

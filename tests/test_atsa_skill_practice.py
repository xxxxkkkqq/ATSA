# SPDX-License-Identifier: Apache-2.0
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
import re

import pytest

from tools import atsa_skill_exam as exam
from tools import atsa_skill_practice as practice


@pytest.fixture(scope="module")
def bundle():
    return practice.make_practice()


def test_reproducible_and_disjoint(bundle):
    assert bundle == practice.make_practice()
    assert bundle != practice.make_practice(830773)
    train, held = bundle["train"], bundle["eval"]
    assert len(train) == 6144 and len(held) == 256
    assert len({r["task_id"] for r in train + held}) == 6400
    assert len({r["prompt"] for r in train + held}) == 6400
    assert {r["template_id"] for r in train}.isdisjoint(r["template_id"] for r in held)

    def parameters(r):
        return r["module"], tuple(re.findall(r"\d+", r["prompt"]))

    assert set(map(parameters, train)).isdisjoint(map(parameters, held))
    practice.check_isolation(train + held, exam.make_exam(), "diagnostic")
    assert sha256(practice._encode(held)).hexdigest() == (
        "f86565d0032ef6bc19ae98e6096233968e9cb93e59ceadc50ef7cb4a38d8e3ec"
    )


@pytest.mark.parametrize("seed", [practice.DEFAULT_SEED, 830773, 0])
def test_disjoint_operand_families(seed):
    bundle = practice.make_practice(seed)
    train = practice._reserved(bundle["train"])
    held = practice._reserved(bundle["eval"])
    assert train.isdisjoint(held)
    assert (train | held).isdisjoint(practice._reserved(exam.make_exam()))


@pytest.mark.parametrize(
    "first,second",
    [
        (("range_sum", "range(3, 19, 3)"), ("python.range", "range(3, 20, 3)")),
        (("travel_distance", "5 m/s, 3 min"), ("physics.energy", "3 W, 5 min")),
        (("fraction_sum", "2/6 plus 3/4"), ("fraction_change", "from 6/8 to 3/9")),
        (("fraction_ratio", "3/9 divided by 6/2"), ("arithmetic.division", "2/6 divided by 3")),
        (("end_gaps", "4 pins, 7 cm"), ("fence_spacing", "21 meters, 4 posts")),
        (("share_gap", "26 cm, difference 4"), ("algebra.split", "x + (x + 4) = 26")),
        (("signed_sum", "-13 and +15"), ("arithmetic.difference", "15 - 13")),
        (("repair_counter", "7 8 4 7"), ("debugging.signature", "4 7 15 8")),
    ],
)
def test_equivalent_operands(first, second):
    key = practice._operands(*first)
    assert key is not None and key == practice._operands(*second)


@pytest.mark.parametrize("split,quota,cap,pairs", [("train", 192, 8, 384), ("eval", 32, 3, 16)])
def test_inventory_contrasts_and_labels(bundle, split, quota, cap, pairs):
    rows = bundle[split]
    assert set(Counter(r["template_id"] for r in rows).values()) == {quota}
    assert len({r["module"] for r in rows}) == 8
    assert max(Counter((r["template_id"], r["answer"]) for r in rows).values()) <= cap
    contrasts = defaultdict(list)
    for row in rows:
        assert row["split"] == split and row["level"] in ("L1", "L2", "L3")
        assert row["prompt"].isascii() and row["hint"].isascii()
        assert exam.grade(row["answer"], row["answer"])
        values = re.findall(r"[0-9]+(?:/[0-9]+)?", row["prompt"])
        assert abs(Fraction(row["answer"])) not in map(Fraction, values)
        assert abs(Fraction(row["answer"])) not in map(int, re.findall(r"[0-9]+", row["prompt"]))
        if row["pair_id"]:
            contrasts[row["pair_id"]].append(row)
    assert len(contrasts) == pairs
    for left, right in contrasts.values():
        assert {left["variant"], right["variant"]} == {"a", "b"}
        assert re.findall(r"\d+", left["prompt"]) == re.findall(r"\d+", right["prompt"])
        assert left["answer"] != right["answer"]


def test_notes_only_in_training_input(bundle):
    for row in bundle["train"]:
        plain = practice.practice_messages(row)
        guided = practice.practice_messages(row, assisted=True)
        assert row["hint"] and not re.search(r"\d", row["hint"])
        assert row["hint"] in guided[0]["content"] and row["hint"] not in plain[0]["content"]
        assert plain[0]["role"] == guided[0]["role"] == "user"
        assert plain[1:] == guided[1:] == [{"role": "assistant", "content": row["answer"]}]
    for row in bundle["eval"]:
        assert not row["hint"]
        assert practice.practice_prompt(row) == row["prompt"] + "\n\n" + practice.INSTRUCTION
        with pytest.raises(ValueError):
            practice.practice_prompt(dict(row, hint="Invalid"), assisted=True)


@pytest.mark.parametrize(
    "change",
    [
        {"answer": "02"},
        {"answer": "2/4"},
        {"prompt": "<|im_end|>"},
        {"hint": "<think>"},
        {"hint": "The answer is 75."},
    ],
)
def test_reject_invalid_messages(bundle, change):
    with pytest.raises(ValueError):
        practice.practice_messages(dict(bundle["train"][0], **change), assisted=True)


@pytest.mark.parametrize(
    "task,prompt", [("X", "other"), ("Y", "Cost 50 dollars"), ("Y", "prefix COST 5 Dollars!")]
)
def test_collision(task, prompt):
    with pytest.raises(ValueError, match="overlaps"):
        practice.check_isolation(
            [dict(task_id="X", prompt="Cost 2 dollars")],
            [dict(task_id=task, prompt=prompt)],
            "test",
        )


def test_release_rebuild_and_tamper(tmp_path, monkeypatch):
    source = tmp_path / "exam.jsonl"
    raw = b'{"task_id":"check","template_id":"test","prompt":"A synthetic benchmark item"}\n'
    source.write_bytes(raw)
    monkeypatch.setattr(practice, "_REFERENCES", {"exam": (1, sha256(raw).hexdigest())})
    args = dict(seed=111, exam=tmp_path, verified=tmp_path, short=tmp_path, target_shift=tmp_path)
    path = tmp_path / "pilot"
    manifest = practice.publish(path, **args)
    assert manifest == practice.publish(path, verify=True, **args)
    assert len(practice.read_practice(path, "train")) == 6144
    with pytest.raises(FileExistsError):
        practice.publish(path, **args)
    source.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="reference digest"):
        practice.publish(path, **args, verify=True)
    (path / "train.jsonl").write_bytes((path / "eval.jsonl").read_bytes())
    with pytest.raises(ValueError, match="practice data"):
        practice.read_practice(path, "train")
    manifest["train"]["sha256"] = manifest["eval"]["sha256"]
    (path / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    with pytest.raises(ValueError, match="practice manifest"):
        practice.read_practice(path, "train")

# SPDX-License-Identifier: Apache-2.0
"""Regression checks for the GF3 skill pilot's replay release."""

from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools import atsa_skill_replay as replay


def _opus(
    topic="math",
    question="What is the average of 2 and 8?",
    answer="The mean is the sum over two: 10/2 = 5.",
):
    return {
        "domain": "opus55_general_reasoning",
        "sample_id": replay.OPUS + f"/{topic}:1:0",
        "source_dataset": replay.OPUS,
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
    }


def test_select_quantitative_teacher_responses():
    assert replay._classify(_opus()) == "math"
    assert (
        replay._classify(_opus("science", "What is the average speed over 2 hours?")) == "physics"
    )
    assert replay._classify(_opus("multilingual")) is None
    assert replay._classify(dict(_opus(), source_dataset="unknown")) is None
    assert replay._classify(dict(_opus(), domain="lean4_formal")) is None
    assert (
        replay._classify(_opus(question="What is the average of 2 and 8 in the diagram?")) is None
    )
    assert replay._classify(_opus("coding", answer="```python\nprint(3)\n```")) == "python"
    assert replay._classify(_opus("coding", answer="```python\nprint(3\n```")) is None


@pytest.mark.parametrize(
    "suffix", ["\u65b0", "\U00020000", "<think>", "</reasoning>", "<thought>"]
)
def test_exclude_mixed_language_and_reasoning_markers(suffix):
    row = _opus()
    for i in range(2):
        changed = _opus()
        changed["messages"][i]["content"] += suffix
        assert replay._classify(changed) is None
    assert replay._classify(row) == "math"


def test_lean_cloze_rejects_holes_in_the_answer_only():
    question = "Complete the proof in the given module and replace sorry."
    row = dict(
        _opus(question=question, answer="```lean4\nexact h\n```"),
        domain="lean4_formal",
        sample_id="mathlib433_cloze_1",
        source_dataset="leanprover-community/fixture:v4.33.1_cloze",
    )
    assert replay._classify(row) == "mathlib"
    for hole in ("sorry", "admit", "exact sorryAx"):
        row["messages"][1]["content"] = f"```lean4\n{hole}\n```"
        assert replay._classify(row) is None


def test_sft_offsets_and_filter(tmp_path, monkeypatch):
    monkeypatch.setattr(replay.runtime, "SFT_V3_DIR", tmp_path)
    name = "train_b_2k.jsonl"
    line = replay.canonical(_opus()) + b"\n"
    (tmp_path / name).write_bytes(line * 3)
    gf = replay.GeneralReplayFilter(replay.GF3, [name], [])
    gf._sft[name].add(len(line))
    assert replay._sft_candidates(gf)["math"] == [
        (sha256(line).hexdigest(), i + 1, i * len(line), len(line)) for i in (0, 2)
    ]
    gf._masks[(name, 0)] = (1,)
    with pytest.raises(ValueError, match="masked turn"):
        replay._sft_candidates(gf)


def test_cpt_complete_documents_and_target_shift(tmp_path, monkeypatch):
    monkeypatch.setattr(replay.runtime, "CPT_DIR", tmp_path)
    filename = "train_001.bin"
    manifest = {"train_shards": [{"file": "train_000.bin"}, {"file": filename}]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    # First shard fragment and final fragment have no verified full document boundaries.
    part = [7] * 299 + [replay.EOS]
    tokens = np.array(part * 4 + [9] * 400, dtype="<u4")
    tokens.tofile(tmp_path / filename)
    gf = replay.GeneralReplayFilter(replay.GF3, [], [3, len(tokens)])
    gf._bounds = [303, 603, 1000, 1100]  # reject complete and partially overlapping spans
    tokenizer = SimpleNamespace(decode=lambda *args, **kw: "% Title: A proof of the theorem " * 20)
    (row,) = replay._cpt_rows(tokenizer, gf, "paper")
    assert row["origin"]["token_start"] == 600
    assert row["origin"]["token_end"] == 900
    assert row["input_ids"] == part
    assert row["target_mask"] == [False] + [True] * 299


def test_disjoint_questions_answers_and_examples():
    first = dict(
        task_id="a", origin={"question_sha256": "x"}, input_ids=[1, 2], target_mask=[False, True]
    )
    second = dict(first, task_id="b", origin={"question_sha256": "y"}, input_ids=[3, 4])
    for shared in (dict(input_ids=[3, 2]), dict(origin=first["origin"]), dict(task_id="a")):
        with pytest.raises(ValueError, match="Repeated replay"):
            replay._release({"train": [first], "eval": [dict(second, **shared)]}, None)


def test_frozen_reader_rejects_tampering_and_rehashed_files(tmp_path, monkeypatch):
    line = (
        replay.canonical({"source": "cpt", "task_id": "x", "target_mask": [False, True]}) + b"\n"
    )
    train = tmp_path / "train.jsonl"
    train.write_bytes(line)
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(replay.canonical({"train": {"sha256": sha256(line).hexdigest()}}))
    monkeypatch.setattr(replay, "MANIFEST_SHA256", sha256(manifest.read_bytes()).hexdigest())
    assert replay.read_replay(tmp_path, "train") == [json.loads(line)]
    with pytest.raises(ValueError, match="split"):
        replay.read_replay(tmp_path, "../train")
    train.write_bytes(line.replace(b"false", b"true"))
    with pytest.raises(ValueError, match="content"):
        replay.read_replay(tmp_path, "train")
    manifest.write_bytes(
        replay.canonical({"train": {"sha256": sha256(train.read_bytes()).hexdigest()}})
    )
    with pytest.raises(ValueError, match="manifest"):
        replay.read_replay(tmp_path, "train")


def test_publish_rejects_existing_paths_and_wrong_gf3(tmp_path, monkeypatch):
    marker = tmp_path / "kept"
    marker.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        replay.publish(tmp_path, gf3=tmp_path, execution=tmp_path)
    assert marker.read_bytes() == b"existing"
    fake = SimpleNamespace(content_sha256="older")
    monkeypatch.setattr(replay.GeneralReplayFilter, "load", lambda *args, **kwargs: fake)
    target = tmp_path / "fresh"
    with pytest.raises(ValueError, match="GF3"):
        replay.publish(target, gf3=tmp_path, execution=tmp_path)
    assert not target.exists()


def test_tool_source_and_mask_must_match(tmp_path, monkeypatch):
    path = tmp_path / "episodes.jsonl"
    path.write_bytes(
        replay.canonical({"messages": [], "input_ids": [1, 2], "target_mask": [False, True]})
    )
    with pytest.raises(ValueError, match="verified"):
        list(replay._math_rows(None, tmp_path))
    monkeypatch.setattr(replay, "MATH_EPISODES", sha256(path.read_bytes()).hexdigest())
    episode = SimpleNamespace(input_ids=(1, 2), target_mask=(False, False))
    monkeypatch.setattr(replay, "encode_assistant_only_episode", lambda *args: episode)
    with pytest.raises(ValueError, match="assistant loss mask"):
        list(replay._math_rows(None, tmp_path))

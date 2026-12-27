# SPDX-License-Identifier: Apache-2.0
"""CPU tests for balanced selection, greedy rollout boundaries and strict scoring."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from tools import eval_atsa_skill_exam as runner


class Tokenizer:
    eos_token_id = 248044

    def __len__(self):
        return 248077

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [248046] if text == "<|im_end|>" else list(map(ord, text))

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(chr(token) for token in ids if token < len(self))


def test_fixed_nested_subsets_preserve_both_sides_of_every_pair(tmp_path):
    bank = runner.exam.make_exam()
    manifest = runner.exam.publish(tmp_path / "exam")
    assert runner._exam_digest(bank) == manifest["exam_sha256"]
    previous = set()
    for count in range(10, 101, 10):
        selected = runner.select_tasks(bank, count)
        ids = {task["task_id"] for task in selected}
        assert previous < ids
        assert len(ids) == count * 10
        assert len({task["pair_id"] for task in selected if task["pair_id"]}) == count * 3 // 2
        assert [task for task in bank if task["task_id"] in ids] == selected
        previous = ids
    member = next(task for task in bank if task["variant"] == "story")
    member["pair_id"] = None
    with pytest.raises(ValueError, match="pair"):
        runner.select_tasks(bank, 100)


def test_terminal_status_precedes_numeric_credit():
    tok = Tokenizer()
    task = dict(task_id="id", module="arithmetic", template_id="division", level="L1",
                pair_id=None, variant=None, prompt="What is 6/3?", answer="2")

    def score(text, end, limit=64):
        generated = list(map(ord, text)) + end
        protocol = dict(eos_ids=[248044, 248046], blocked_ids=list(runner.THINK_IDS), max_new_tokens=limit)
        return runner.record(tok, task, [12], generated, protocol)

    assert score("2", [248044], 2)["correct"]
    assert score(r"\boxed{2}", [248046])["correct"]
    wrong = score("3", [248044])
    assert wrong["valid"] and not wrong["correct"]
    assert not score("2 3", [248044])["valid"]
    assert not score("2", [248078, 248044])["valid"]
    assert score("2", [248078, 248044])["unmapped"]
    cut = score("2", [], 1)
    assert cut["truncated"] and not cut["valid"]
    assert score("x" * 42, [248044])["repeated"]
    for text, stops in [("2", [248068]), ("<thought>2</thought>", [248044])]:
        leaked = score(text, stops)
        assert leaked["cot_leaked"] and not leaked["valid"] and leaked["response"] is None
    for tail in [[], [248044, 248044], [248069, 1], [runner.VOCAB], [False], [1] * 64]:
        with pytest.raises(ValueError, match="decode boundaries"):
            score("2", tail)


def test_direct_entrypoint_with_mock_graph_and_real_pair_inventory(tmp_path, monkeypatch):
    tok = Tokenizer()
    (tmp_path / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(runner.runtime, "DONOR_DIR", tmp_path)
    monkeypatch.setattr(runner.runtime, "configure_torch", lambda t: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev: 0)
    monkeypatch.setattr(runner, "_math_tokenizer", lambda: tok)
    monkeypatch.setattr(runner, "checkpoint_identity", lambda directory: {"model_sha256": "1" * 64})
    tasks = runner.select_tasks(runner.exam.make_exam(), 10)
    seen = []

    def load(directory, **kwargs):
        assert kwargs["default_num_loops"] == 2 and kwargs["early_stop_eps"] == 0
        assert not kwargs["gradient_checkpointing"]
        return torch.nn.Identity(), {}

    class Decoder:
        def __init__(self, model: SimpleNamespace, **kwargs):
            assert not model.engine.training
            assert kwargs["max_batch_size"] == kwargs["max_sensory_groups"] == 32

        def generate_grouped(self, prompts, **kwargs):
            assert kwargs["group_size"] == 1 and kwargs["temperature"] == 0
            assert set(kwargs["stop_ids"]) == {248044, 248046, 248068, 248069}
            answers = []
            for ids in prompts:
                task = tasks[len(seen)]
                seen.append(task["task_id"])
                rendered = tok.decode(ids, skip_special_tokens=False)
                assert rendered == runner.serialize_prompt(task["prompt"] + "\n\n" + runner.INSTRUCTION)
                prediction = task["answer"] if task["variant"] != "story" else "100000000"
                answers.append([*map(ord, prediction), 248046])
            return answers

    monkeypatch.setattr(runner.rollout, "load_and_configure_rl_v3_engine", load)
    monkeypatch.setattr(runner.omni_decode, "PersistentRolloutEngine", Decoder)
    path = tmp_path / "report.json"
    argv = ["probe", "--checkpoint", str(tmp_path), "--per-module", "10", "--k", "2"]
    monkeypatch.setattr(sys, "argv", argv + ["--preflight", "--output", str(tmp_path / "cpu.json")])
    runner.main()
    preflight = json.loads((tmp_path / "cpu.json").read_text())
    assert preflight["preflight"] and not preflight["complete"] and seen == []
    monkeypatch.setattr(sys, "argv", argv + ["--output", str(path)])
    runner.main()
    assert seen == [task["task_id"] for task in tasks]
    report = json.loads(path.read_text())
    assert report["complete"] and report["protocol_sha256"] == preflight["protocol_sha256"]
    assert report["records_sha256"] == runner._digest(report["records"])
    summary = report["summary"]
    assert summary["overall"]["valid"] == 100 and summary["overall"]["correct"] == 90
    assert summary["by_module"]["quantities"]["correct"] == 0
    assert summary["pairs"]["equivalent"]["only_equation"] == 10
    assert summary["pairs"]["contrast"]["both_correct"] == 5
    assert summary["pairs"]["contrast"]["same_value"] == 0
    with pytest.raises(SystemExit):
        runner.main()
    assert len(seen) == 100

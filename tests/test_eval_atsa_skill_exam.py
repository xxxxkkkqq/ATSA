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

    def get_vocab(self):
        return {"<|im_end|>": 248046, "<|endoftext|>": 248044}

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
    (tmp_path / "manifest.json").write_text(json.dumps({
        "model": {"tensors": {"engine.core.controller.loop_step_embed": {"shape": [8, 1024]}}},
    }))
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


def test_pre_cpt_moe_recovers_only_the_fp32_substep_biases(tmp_path):
    from safetensors.torch import save_file

    original = torch.tensor([[0.10001, 0.20002]], dtype=torch.float32)
    rounded = original.bfloat16()
    assert not torch.equal(original, rounded.float())
    blocks = [SimpleNamespace(substep_bias=torch.nn.Parameter(rounded)) for _ in range(2)]
    engine = SimpleNamespace(sweep2_moe=SimpleNamespace(blocks=blocks))
    name = "engine.sweep2_moe.blocks.0.substep_bias"
    save_file({name: original, "sweep2_moe.blocks.1.substep_bias": rounded}, tmp_path / "model.safetensors")
    assert runner.restore_router_precision(engine, tmp_path) == [name]
    assert torch.equal(blocks[0].substep_bias, original)
    assert blocks[0].substep_bias.dtype == torch.float32
    assert blocks[1].substep_bias.dtype == torch.bfloat16
    assert torch.equal(blocks[1].substep_bias, rounded)


@pytest.mark.parametrize("style", ["chat", "plain"])
def test_cross_backend_prompts_and_stops_match(tmp_path, monkeypatch, style):
    tok, peer = Tokenizer(), Tokenizer()
    monkeypatch.setattr(runner.runtime, "DONOR_DIR", tmp_path)
    (tmp_path / "tokenizer.json").write_text("{}")
    spec = dict(per_module=10, k="adaptive", batch_size=32, max_new_tokens=64, style=style)
    tasks, ids, protocol = runner.prepare(tok, **spec)
    hf_tasks, hf_ids, hf_protocol = runner.prepare(tok, **spec, peer=peer)
    assert hf_tasks == tasks and ids == hf_ids
    for field in ("eos_ids", "blocked_ids", "subset_sha256", "prompt_sha256", "format", "max_new_tokens"):
        assert protocol[field] == hf_protocol[field]
    assert protocol["kind"] == "atsa" and hf_protocol["kind"] == "hf"
    assert "k" not in hf_protocol and "num_loops" not in hf_protocol
    if style == "plain":
        assert tok.decode(ids[0], skip_special_tokens=False) == (
            f"Question: {tasks[0]['prompt']}\n\n{runner.INSTRUCTION}\nAnswer:"
        )
    monkeypatch.setattr(peer, "encode", lambda *a, **kw: [42])
    with pytest.raises(ValueError, match="HF prompt IDs differ"):
        runner.prepare(tok, **spec, peer=peer)
    monkeypatch.setattr(peer, "get_vocab", lambda: {})
    with pytest.raises(ValueError, match="vocabularies differ"):
        runner.prepare(tok, **spec, peer=peer)


def test_hf_nothink_requires_an_empty_closed_template_prefix(tmp_path, monkeypatch):
    tok, peer = Tokenizer(), Tokenizer()
    monkeypatch.setattr(runner.runtime, "DONOR_DIR", tmp_path)
    (tmp_path / "tokenizer.json").write_text("{}")
    spec = dict(per_module=10, k="adaptive", batch_size=32, max_new_tokens=64, style="hf-nothink")
    peer.chat_template = "stub"

    def template(messages, *, add_generation_prompt, tokenize, enable_thinking):
        assert add_generation_prompt and not tokenize and not enable_thinking
        return runner.serialize_prompt(messages[0]["content"]) + "<think>\n\n</think>\n\n"

    peer.apply_chat_template = template
    _, ids, protocol = runner.prepare(tok, **spec, peer=peer)
    assert protocol["chat_template_sha256"] == runner.sha256(b"stub").hexdigest()
    assert tok.decode(ids[0], skip_special_tokens=False).endswith("<think>\n\n</think>\n\n")
    peer.apply_chat_template = lambda *a, **kw: "<think>\n"
    with pytest.raises(ValueError, match="Unexpected Qwen"):
        runner.prepare(tok, **spec, peer=peer)


def test_hf_left_padding_and_per_row_stop_boundaries():
    protocol = dict(max_new_tokens=3, eos_ids=[248044, 248046], blocked_ids=[248068, 248069],
                    pad_token_id=248044)
    tail = [[52, 248046, 248044], [248068, 248044, 248044], [57, 58, 59]]

    class Model(torch.nn.Module):
        def generate(self, *, input_ids, attention_mask, generation_config):
            assert input_ids.tolist() == [[248044, 1], [2, 3], [4, 5]]
            assert attention_mask.tolist() == [[0, 1], [1, 1], [1, 1]]
            assert generation_config.eos_token_id == [248044, 248046, 248068, 248069]
            assert generation_config.max_new_tokens == 3 and not generation_config.do_sample
            assert generation_config.num_beams == generation_config.num_return_sequences == 1
            return torch.cat([input_ids, torch.tensor(tail)], dim=1)

    model = Model()
    model.weight = torch.nn.Parameter(torch.zeros(1))
    inputs = [[1], [2, 3], [4, 5]]
    assert runner._hf_generate(model, inputs, protocol) == [[52, 248046], [248068], [57, 58, 59]]
    tail[0][-1] = 42
    with pytest.raises(ValueError, match="Only HF padding"):
        runner._hf_generate(model, inputs, protocol)


def test_at_most_one_vocab_lookup_per_run(tmp_path, monkeypatch):
    class Counted(Tokenizer):
        calls = 0

        def __len__(self):
            self.calls += 1
            return super().__len__()

        def decode(self, ids, *, skip_special_tokens):
            return "".join(map(chr, ids))

    tok = Counted()
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev: 0)
    tasks = runner.select_tasks(runner.exam.make_exam(), 10)
    protocol = dict(batch_size=32, max_new_tokens=64, eos_ids=[248046], blocked_ids=[248068, 248069])

    def generate(inputs):
        return [[49, 50, 51, 248046] for _ in inputs]

    report = runner._collect(tmp_path, {}, tok, tasks, [[1]] * 100, protocol, generate, {}, 0, "cpu")
    assert tok.calls == 1 and report["summary"]["overall"]["valid"] == 100

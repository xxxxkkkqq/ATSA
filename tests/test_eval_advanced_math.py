# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the standalone, single-draw advanced math evaluation."""

from contextlib import closing
from hashlib import sha256
import json
import sys

import pytest
from safetensors.torch import save_file
import torch

from src.rl_v3 import rollout
from src.rl_v3.envs import EpisodeEnvSession, SharedRLToolResources
from tests.test_rl_v3_behavior import _tool
from tests.test_rl_v3_curriculum import _task
from tests.test_rl_v3_target_shift import _ScriptTape, _TextTokens
from tests.test_verified_rl_recovery import _Tokenizer
from tools import build_verified_rl as build
from tools import eval_advanced_math as probe


@pytest.fixture
def release(tmp_path, monkeypatch):
    path = tmp_path / "release"
    knowledge = tmp_path / "knowledge"
    knowledge.write_bytes(b"test index")
    monkeypatch.setattr(probe.runtime, "KNOWLEDGE_DB", knowledge)
    build._publish(path, [_task("training")], [_task("fixed", split="eval")], {"schema": build.SCHEMA},
                   holdout=list(probe.math.advanced_math_holdout()))
    return path


def _checkpoint(tmp_path, step):
    root = tmp_path / f"step-{step:06d}-round-000101"
    root.mkdir()
    save_file({"engine.test": torch.tensor([float(step)])}, root / "model.safetensors")
    manifest = dict(schema=probe.CHECKPOINT_SCHEMA, step=step, metadata={"rollout_round": 101},
                    model={"file": "model.safetensors", "tensors": {"engine.test": {"shape": [1], "dtype": "torch.float32"}}})
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_public_prompts_and_canonical_holdout(release, monkeypatch):
    tok = _TextTokens()
    tasks, prompts, protocol = probe.prepare(release, tok)
    assert len(tasks) == len(set(map(tuple, prompts))) == 36
    assert [t["capability_level"] for t in tasks] == [level for level in ("L4", "L5", "L6") for _ in range(12)]
    assert protocol["decode"]["temperature"] == 0 and protocol["decode"]["group_size"] == 1
    assert protocol["prompt_sha256"] == probe._digest(prompts)
    for task, ids in zip(tasks, prompts, strict=True):
        text = tok.decode(ids)
        assert task["prompt"] in text and "run_python" in text
        assert task["task_id"] not in text and task["template_id"] not in text
        assert "ground_truth" not in text and "verifier_payload" not in text
    original = probe.build_track_prompt_ids
    monkeypatch.setattr(probe, "build_track_prompt_ids", lambda t, q: original(t, q) + t.encode(q["task_id"])
                        if "task_id" in q else original(t, q))
    with pytest.raises(ValueError, match="contaminated"):
        probe.prepare(release, tok)
    path = release / build.ADVANCED_HOLDOUT
    path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="holdout_changed"):
        probe.prepare(release, tok)


def test_rejects_training_copy_even_if_manifest_resealed(tmp_path):
    tasks = list(probe.math.advanced_math_holdout())
    leaked = dict(_task("changed-id"), prompt=tasks[-1]["prompt"])
    release = tmp_path / "release"
    build._publish(release, [leaked], [_task("fixed", split="eval")], {"schema": build.SCHEMA}, holdout=tasks)
    with pytest.raises(ValueError, match="overlaps"):
        probe.prepare(release, _TextTokens())


def test_checkpoint_identity_binds_manifest_step_and_tensor_descriptors(tmp_path):
    checkpoint = _checkpoint(tmp_path, 37)
    result = probe.checkpoint_identity(checkpoint)
    assert result["step"] == 37 and result["rollout_round"] == 101
    assert result["model_sha256"] == sha256((checkpoint / "model.safetensors").read_bytes()).hexdigest()
    path = checkpoint / "manifest.json"
    manifest = json.loads(path.read_bytes())
    for change in [dict(step=38), dict(metadata={"rollout_round": 41}), dict(schema="other")]:
        path.write_text(json.dumps({**manifest, **change}))
        with pytest.raises(ValueError, match="checkpoint|Checkpoint"):
            probe.checkpoint_identity(checkpoint)
    path.write_text(json.dumps(manifest))
    save_file({"engine.test": torch.tensor([3, 4])}, checkpoint / "model.safetensors")
    with pytest.raises(ValueError, match="tensor differs"):
        probe.checkpoint_identity(checkpoint)


def test_scored_tools_ambiguous_answers_and_budget_termination(release, monkeypatch):
    tok = _TextTokens()
    tasks, prompts, _ = probe.prepare(release, tok)
    monkeypatch.setattr(EpisodeEnvSession, "_run_python_in_workspace", lambda self, code: (code[6:-1], False))
    scripts = []
    for i, task in enumerate(tasks):
        gold = task["ground_truth"]
        call = _tool("run_python", code=f"print({gold})")
        actions = [[call, gold], [rf"-\boxed{{{gold}}}"], ["-1"], [call, call]][i % 4]
        scripts.append([tok.convert_tokens_to_ids(s) for s in actions])
    cache = _ScriptTape(scripts)
    monkeypatch.setattr(rollout, "EngineDecodeCache", lambda *a, **kw: cache)
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        groups = rollout.rollout_multiplexed_wave(
            cache.engine, tok, tasks, resources, prompt_ids=prompts, dev=cache.device,
            group_size=1, max_turn_tokens=1, max_turns=2, max_episode_tokens=1024,
            eos_ids=frozenset(range(256)), temperature=0.0, top_p=1.0, top_k=0,
            compute_decode_logprobs=False, collect_sampling_stats=False,
        )
        rows = [probe.record(tok, task, prompt, ep, resources)
                for task, prompt, (ep,) in zip(tasks, prompts, groups, strict=True)]
    metrics = probe.summarize(rows)
    for level in ("L4", "L5", "L6"):
        part = metrics["by_level"][level]
        assert part["episodes"] == 12 and part["correct"] == 3 and part["valid_values"] == 6
        assert part["python_called"] == part["python_succeeded"] == 6
        assert part["python_answer_match"] == part["python_final_value_match"] == 3
        assert part["budget_exhausted"] == part["turn_count_limit_hit"] == 3
        assert part["tool_calls"] == part["tool_successes"] == 6
    assert metrics["overall"]["correct"] == 9
    for bad in (rows[:-1], rows + rows[:1], rows[1:] + rows[:1]):
        with pytest.raises(ValueError):
            probe.summarize(bad)


def test_cli_same_protocol_across_two_cpu_rollouts_and_no_clobber(release, tmp_path, monkeypatch):
    monkeypatch.setattr(probe.runtime, "DEVICE", "cpu")
    monkeypatch.setattr(probe.runtime, "configure_torch", lambda _: None)
    monkeypatch.setattr(probe, "load_and_configure_rl_v3_engine", lambda *a, **kw: (torch.nn.Identity(), {}))
    monkeypatch.setattr(probe, "_math_tokenizer", _TextTokens)
    monkeypatch.setattr(probe, "is_bwrap_available", lambda: True)
    monkeypatch.setattr(rollout, "EngineDecodeCache", lambda *a, **kw: _ScriptTape([[1]] * 12))
    paths = []
    for step in (37, 91):
        checkpoint = _checkpoint(tmp_path, step)
        output = tmp_path / f"report-{step}.json"
        paths.append(output)
        monkeypatch.setattr(sys, "argv", ["eval", "--data-dir", str(release), "--checkpoint", str(checkpoint),
                                         "--output", str(output)])
        probe.main()
        report = json.loads(output.read_bytes())
        assert report["complete"] and report["checkpoint"]["step"] == step
        assert report["protocol"]["task_ids"] == [row["task_id"] for row in report["records"]]
        assert len(report["records"]) == 36 and report["summary"]["overall"]["correct"] == 0
        with pytest.raises(SystemExit):
            probe.main()
        assert report == json.loads(output.read_bytes())
    comparison = probe.compare(*paths)
    assert comparison["summary"]["delta"]["overall"]["correct"] == 0
    report["protocol"]["seed"] += 1
    report["protocol_sha256"] = probe._digest(report["protocol"])
    paths[-1].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="protocols differ"):
        probe.compare(*paths)


@pytest.mark.skipif(not probe.is_bwrap_available(), reason="requires the training sandbox")
def test_preflight_runs_every_reference_without_loading_model(release, monkeypatch, tmp_path):
    path = tmp_path / "preflight.json"
    tok = _Tokenizer()
    tok.eos_token_id = tok.convert_tokens_to_ids("<|im_end|>")
    monkeypatch.setattr(probe, "_math_tokenizer", lambda: tok)
    monkeypatch.setattr(probe, "load_and_configure_rl_v3_engine", lambda *a, **kw: pytest.fail("model load"))
    monkeypatch.setattr(sys, "argv", ["eval", "--data-dir", str(release), "--preflight", "--output", str(path)])
    probe.main()
    result = json.loads(path.read_bytes())
    assert result["preflight"] and result["checkpoint"] is None
    assert result["summary"] == {"verified_references": 36, "by_level": {"L4": 12, "L5": 12, "L6": 12}}

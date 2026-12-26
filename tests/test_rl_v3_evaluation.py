# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Independent six-draw metric, checkpoint, and compacted rollout oracles."""

from itertools import combinations, product
import json
from pathlib import Path
import random
from statistics import mean
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.rl_v3 import evaluation, rollout
from src.rl_v3.envs import EpisodeEnvSession, SharedRLToolResources, parse_chatml_tool_call, validate_rl_tokenizer
from src.rl_v3.tasks import RL_V3_TRACKS
from tests.test_rl_v3_curriculum import _release, _task


def _episode(reward, events, *, exhausted=False):
    return {
        "reward": reward,
        "turn_token_counts": [1] * len(events),
        "turn_tool_status": ["none" if event == "cut" else event for event in events],
        "turn_had_error": [event in ("cut", "error", "rejected") for event in events],
        "turn_truncated": [event == "cut" for event in events],
        "budget_exhausted": exhausted,
        "protocol_errors": events.count("rejected"),
    }


def _brute_metrics(groups):
    # Draw every possible size-k subset of the six samples. No closed-form
    # estimator or production accumulator is used in this reference.
    expected = {}
    for k in (1, 6):
        results = []
        for group in groups:
            for draw in combinations(group["episodes"], k):
                results.append(any(ep["reward"] for ep in draw))
        expected[f"pass@{k}"] = mean(results)
    expected["first_draw_pass@1"] = mean(group["episodes"][0]["reward"] for group in groups)
    mixed = 0
    tokens = 0
    attempts, calls, retries, retry_tools, recoveries = [], [], [], [], []
    any_cut, terminal_cut = [], []
    token_cut, terminal_token_cut, exhausted = [], [], []
    for group in groups:
        if any(a["reward"] != b["reward"] for a, b in combinations(group["episodes"], 2)):
            mixed += 1
        for ep in group["episodes"]:
            received_error = False
            retry_ok = False
            had_cut = False
            for turn, status in enumerate(ep["turn_tool_status"]):
                tokens += ep["turn_token_counts"][turn]
                if turn > 0 and ep["turn_had_error"][turn - 1]:
                    received_error = True
                if status != "none":
                    attempts.append(status == "ok")
                if status in ("ok", "error"):
                    calls.append(status == "ok")
                if received_error and status == "ok":
                    retry_ok = True
                if ep["turn_truncated"][turn]:
                    had_cut = True
            if received_error:
                retry_tools.append(retry_ok)
                retries.append(retry_ok and ep["reward"] == 1)
                recoveries.append(ep["reward"] == 1)
            any_cut.append(had_cut or ep["budget_exhausted"])
            terminal_cut.append(ep["turn_truncated"][-1] or ep["budget_exhausted"])
            token_cut.append(had_cut)
            terminal_token_cut.append(ep["turn_truncated"][-1])
            exhausted.append(ep["budget_exhausted"])
    recovered_cuts = sum(any_cut) - sum(terminal_cut)
    expected.update({
        "groups": len(groups),
        "episodes": 6 * len(groups),
        "tool_attempts": len(attempts),
        "tool_calls": len(calls),
        "tool_success_rate": mean(attempts) if attempts else None,
        "tool_execution_success_rate": mean(calls) if calls else None,
        "retry_opportunities": len(retries),
        "retry_success_rate": mean(retries) if retries else None,
        "retry_tool_success_rate": mean(retry_tools) if retries else None,
        "error_recovery_rate": mean(recoveries) if retries else None,
        "truncation_rate": mean(any_cut),
        "terminal_truncation_rate": mean(terminal_cut),
        "token_truncated": sum(token_cut),
        "terminal_token_truncated": sum(terminal_token_cut),
        "budget_exhausted": sum(exhausted),
        "recovered_token_truncations": recovered_cuts,
        "token_truncation_rate": mean(token_cut),
        "terminal_token_truncation_rate": mean(terminal_token_cut),
        "budget_exhausted_rate": mean(exhausted),
        "recovered_token_truncation_rate": recovered_cuts / len(any_cut),
        "generated_tokens": tokens,
        "signal_groups": mixed,
        "signal_groups_per_mtok": mixed / tokens * 1_000_000,
    })
    return expected


def test_six_draw_metrics_against_enumeration():
    from stages.stage4_rl.train_unified_rl import _compute_wave_diversity_and_drift_metrics

    rng = random.Random(25061)
    groups = []
    # Exhaust all 64 binary outcomes, with deliberately uneven domain sizes.
    for index, rewards in enumerate(product((0, 1), repeat=6)):
        track = RL_V3_TRACKS[index % 6] if index < 30 else "math_tir"
        episodes = []
        for reward in rewards:
            events = rng.choices(["ok", "error", "rejected", "cut"], k=rng.randrange(10))
            exhausted = not reward and rng.random() < 0.2
            events.append("none" if reward else rng.choice(["none", "cut", "rejected"]))
            ep = _episode(reward, events, exhausted=exhausted)
            ep["turn_token_counts"] = [rng.randint(1, 1024) for _ in events]
            episodes.append(ep)
        groups.append({"task_id": str(index), "rl_track": track, "episodes": episodes})
    reports = evaluation.summarize_groups(groups)
    assert set(reports["by_track"]) == set(RL_V3_TRACKS)
    for track in [None, *RL_V3_TRACKS]:
        selected = [g for g in groups if not track or g["rl_track"] == track]
        actual = reports["by_track"][track] if track else reports["overall"]
        expected = _brute_metrics(selected)
        for key, value in expected.items():
            assert actual[key] == pytest.approx(value, rel=1e-12, abs=1e-12), (track, key)
        wave = _compute_wave_diversity_and_drift_metrics([ep for g in selected for ep in g["episodes"]])
        assert wave["trunc_rate"] == expected["truncation_rate"]
        assert wave["token_trunc_rate"] == expected["token_truncation_rate"]
        assert wave["budget_exhausted_rate"] == expected["budget_exhausted_rate"]


def test_no_tools_terminal_error_and_invalid_groups():
    episodes = [_episode(0, ["none"]) for _ in range(6)]
    group = {"task_id": "one", "rl_track": "math_tir", "episodes": episodes}
    report = evaluation.summarize_groups([group])["overall"]
    assert report["tool_success_rate"] is report["retry_success_rate"] is None
    assert report["signal_groups_per_mtok"] == 0
    episodes[0] = _episode(0, ["ok", "rejected"], exhausted=True)
    assert evaluation.summarize_groups([group])["overall"]["retry_opportunities"] == 0
    for bad in ([], [group, group], [{**group, "episodes": episodes[:5]}]):
        with pytest.raises(ValueError):
            evaluation.summarize_groups(bad)
    for change in ({"reward": 0.5}, {"turn_had_error": []}, {"turn_token_counts": [0]}):
        episodes[0] = {**_episode(0, ["none"]), **change}
        with pytest.raises(ValueError):
            evaluation.summarize_groups([group])


def test_fixed_subsets_are_deterministic_balanced_template_prefixes():
    rows = []
    for track in RL_V3_TRACKS:
        for n in range(7):
            row = _task(f"held-{track}-{n}", track, split="eval")
            row["template_id"] = f"{track}-{n % 3}"
            rows.append(json.dumps(row))
    full = evaluation._select_tasks("\n".join(rows).encode(), 0)
    random.Random(894).shuffle(rows)
    data = "\n".join(rows).encode()
    subset = evaluation._select_tasks(data, 3)
    assert subset == full[:18]
    assert [row["rl_track"] for row in subset] == list(RL_V3_TRACKS) * 3
    assert len({row["template_id"] for row in subset}) == 18
    with pytest.raises(ValueError):
        evaluation._select_tasks(data, 8)


class _PromptTokenizer:
    eos_token = "<|endoftext|>"
    eos_token_id = 300
    markers = {eos_token: 300, "<|im_end|>": 301, "<|im_start|>": 302, "</tool_call>": 304}

    def convert_tokens_to_ids(self, token):
        return self.markers.get(token)

    def encode(self, text, add_special_tokens=False):
        if text in self.markers:
            return [self.markers[text]]
        return list(text.encode())

    def decode(self, ids, skip_special_tokens=False):
        for marker, token_id in self.markers.items():
            if ids == [token_id]:
                return marker
        return bytes(ids).decode()


def test_rl_tokenizer_rejects_config_only_or_broken_stops(tmp_path):
    tok = _PromptTokenizer()
    validate_rl_tokenizer(tok, tmp_path)
    tok.encode = lambda text, **kw: [tok.markers[text]] if text in tok.markers else []
    with pytest.raises(ValueError, match="--tokenizer-dir.*ATSA_DONOR_DIR.*round-trip"):
        validate_rl_tokenizer(tok, tmp_path)
    tok = _PromptTokenizer()
    decode = tok.decode
    tok.decode = lambda ids, **kw: decode(ids, **kw).replace("</tool_call>", "")
    with pytest.raises(ValueError, match="round-trip"):
        validate_rl_tokenizer(tok, tmp_path)
    for marker in _PromptTokenizer.markers:
        tok = _PromptTokenizer()
        tok.markers = dict(tok.markers)
        del tok.markers[marker]
        with pytest.raises(ValueError, match="--tokenizer-dir.*ATSA_DONOR_DIR"):
            validate_rl_tokenizer(tok, tmp_path)
    tok = _PromptTokenizer()
    tok.eos_token_id = None
    with pytest.raises(ValueError, match="EOS"):
        validate_rl_tokenizer(tok, tmp_path)


def _checkpoint(path: Path, step: int):
    path.mkdir()
    (path / "model.safetensors").write_bytes(f"model-{step}".encode())
    (path / "manifest.json").write_text(json.dumps({
        "schema": CHECKPOINT_SCHEMA, "step": step, "model": {"file": "model.safetensors"},
    }))
    return path


def _mock_wave(engine, tok, tasks, resources, **kwargs):
    assert not engine.training and not torch.is_grad_enabled()
    assert engine.sweep2_num_loops == 4 and engine.sweep2_early_stop_eps == 0.025
    assert kwargs["group_size"] == 6
    assert kwargs["max_episode_tokens"] == 12288
    assert kwargs["max_turn_tokens"] == 2048 and kwargs["max_turns"] == 10
    assert kwargs["top_k"] == 0 and kwargs["top_p"] == kwargs["temperature"] == 1.0
    assert not kwargs["compute_decode_logprobs"] and not kwargs["collect_sampling_stats"]
    engine.last_sweep2_mean_token_loops = 3.99
    engine.gradient_checkpointing = False
    groups = []
    for _ in tasks:
        episodes = []
        for _ in range(6):
            ep = _episode(random.randrange(2), ["ok", "none"])
            ep["input_ids"] = [0, int(np.random.randint(2, 50)), 1, int(torch.randint(50, 100, ()).item())]
            ep["target_mask"] = [False, True, False, True]
            ep["tool_calls"] = 1
            episodes.append(ep)
        groups.append(episodes)
    return groups


def test_fixed_checkpoint_interruption_rng_isolation_and_idempotence(tmp_path, monkeypatch):
    data = tmp_path / "version"
    _release(data, [_task("training")])
    out = tmp_path / "reports"
    kwargs = dict(data_dir=data, out_dir=out, tok=_PromptTokenizer(), knowledge_db=None)
    evaluator = evaluation.FixedRLEvaluator(**kwargs)
    checkpoint = _checkpoint(tmp_path / "sft9000", 9000)
    engine = torch.nn.Sequential(torch.nn.Identity())
    engine[0].eval()
    engine.sweep2_num_loops = 2
    engine.sweep2_early_stop_eps = 0.05
    engine.gradient_checkpointing = True
    engine.last_sweep2_mean_token_loops = 1.5
    state = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    run = dict(checkpoint=checkpoint, engine=engine, resources=None, dev=torch.device("cpu"))
    waves = []

    def record_wave(engine, tok, tasks, resources, **options):
        waves.append([task["task_id"] for task in tasks])
        return _mock_wave(engine, tok, tasks, resources, **options)

    monkeypatch.setattr(evaluation, "rollout_multiplexed_wave", record_wave)
    assert evaluator.evaluate(**run, should_stop=lambda: len(waves) == 1) is None
    progress = out / "checkpoints" / "sft9000.json"
    partial = json.loads(progress.read_text())
    assert not partial["complete"] and partial["summary"] is None
    assert len(partial["groups"]) == 4
    old_protocol = json.loads((out / "protocol.json").read_text())
    assert old_protocol.pop("stop_semantics_version") == "chatml-paired-close-v2"
    progress.write_text(json.dumps({**partial, "protocol_sha256": evaluation._digest(old_protocol)}))
    with pytest.raises(ValueError, match="protocol changed"):
        evaluator.evaluate(**run)
    progress.write_text(json.dumps(partial))
    resumed = evaluation.FixedRLEvaluator(**kwargs)
    result = resumed.evaluate(**run)
    assert [len(wave) for wave in waves] == [4, 2]
    assert result == resumed.evaluate(**run)
    assert len(waves) == 2
    assert result == resumed.evaluate(**run, label="uninterrupted")
    complete = json.loads(progress.read_text())
    fresh = json.loads((progress.parent / "uninterrupted.json").read_text())
    assert complete["groups"] == fresh["groups"]
    assert [g["task_id"] for g in fresh["groups"]] == waves[0] + waves[1]
    assert len(json.loads((out / "comparison.json").read_text())["results"]) == 2

    def fail_wave(*args, **options):
        _mock_wave(*args, **options)
        raise RuntimeError("interrupted during generation")

    monkeypatch.setattr(evaluation, "rollout_multiplexed_wave", fail_wave)
    with pytest.raises(RuntimeError, match="during generation"):
        resumed.evaluate(**run, label="failed")
    assert not (progress.parent / "failed.json").exists()
    assert engine.training and not engine[0].training and engine.gradient_checkpointing
    assert engine.sweep2_num_loops == 2 and engine.sweep2_early_stop_eps == 0.05
    assert engine.last_sweep2_mean_token_loops == 1.5
    assert random.getstate() == state[0]
    np.testing.assert_equal(np.random.get_state(), state[1])
    assert torch.equal(torch.random.get_rng_state(), state[2])

    (checkpoint / "model.safetensors").write_bytes(b"different weights")
    with pytest.raises(ValueError, match="identity"):
        resumed.evaluate(**run)
    manifest = json.loads((checkpoint / "manifest.json").read_text())
    manifest["metadata"] = {"sampler": "StratifiedCompetenceRLSampler"}
    (checkpoint / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="incomplete RL checkpoint"):
        resumed.evaluate(**run, label="partial-rl")
    kwargs["tok"].eos_token_id = 999
    with pytest.raises(ValueError, match="protocol"):
        evaluation.FixedRLEvaluator(**kwargs)


def test_cli_compares_three_checkpoints_and_avoids_reloading_completed_models(tmp_path, monkeypatch):
    from tools import eval_rl_v3

    data = tmp_path / "data"
    _release(data, [_task("training")])
    out = tmp_path / "reports"
    argv = ["eval_rl_v3.py", "--data-dir", str(data), "--out-dir", str(out),
            "--knowledge-db", str(tmp_path / "absent.sqlite")]
    for label, step in (("sft", 9000), ("initial", 125), ("later", 250)):
        path = _checkpoint(tmp_path / str(step), step)
        argv.extend(["--checkpoint", f"{label}={path}"])
    loaded = []

    def load(path, **kwargs):
        loaded.append(path.name)
        return torch.nn.Identity(), {}

    monkeypatch.setattr(eval_rl_v3.sys, "argv", argv)
    monkeypatch.setattr(eval_rl_v3.runtime, "DEVICE", "cpu")
    monkeypatch.setattr(eval_rl_v3.runtime, "configure_torch", lambda _: None)
    monkeypatch.setattr(eval_rl_v3.AutoTokenizer, "from_pretrained", lambda *a, **kw: _PromptTokenizer())
    monkeypatch.setattr(evaluation, "load_and_configure_rl_v3_engine", load)
    monkeypatch.setattr(evaluation, "rollout_multiplexed_wave", _mock_wave)
    eval_rl_v3.main()
    eval_rl_v3.main()
    assert loaded == ["9000", "125", "250"]
    reports = json.loads((out / "comparison.json").read_text())["results"]
    assert {r["label"]: r["step"] for r in reports} == {"sft": 9000, "initial": 125, "later": 250}
    assert all(r["overall"]["episodes"] == 36 for r in reports)


class _TokenTape:
    """Deterministic logits indexed by the original, pre-compaction row."""

    def __init__(self, rows):
        self.engine = torch.nn.Identity()
        self.device = torch.device("cpu")
        self.tape = rows
        self.active = list(range(len(rows)))
        self.lengths = [1] * len(rows)
        self.position = 0
        self.captured = []
        self.compactions = 0

    def logits(self):
        logits = torch.zeros(len(self.active), 16)
        for local, original in enumerate(self.active):
            logits[local, self.tape[original][self.position]] = 1
        return logits

    def prefill_grouped(self, prompts, group_size):
        return self.logits()

    def step(self, tokens):
        self.position += 1
        for original in self.active:
            self.lengths[original] += 1
        return self.logits()

    def select(self, keep):
        self.active = [self.active[i] for i in keep.tolist()]
        self.compactions += 1

    def snapshot_slot(self, local):
        original = self.active[local]
        self.captured.append(original)
        return SimpleNamespace(row=original, src_len=self.lengths[original])

    def restore_snapshots(self, snapshots):
        self.active = [snapshot.row for snapshot in snapshots]

    def append_tokens(self, chunks):
        for original, chunk in zip(self.active, chunks, strict=True):
            self.lengths[original] += len(chunk)
        self.position += 1
        return self.logits()


def test_evaluation_skips_entropy_without_changing_draws_or_rng(monkeypatch):
    rng = random.Random(612)
    tape = [rng.choices(range(16), k=24) for _ in range(24)]
    budgets = [rng.randint(1, 24) for _ in tape]

    def generate(stats):
        cache = _TokenTape(tape)
        telemetry = {}
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(9301)
            ids, _, _, snaps, loops = rollout._decode_batched_turn(
                cache, cache.logits(), ep_budgets=budgets, stop_ids=frozenset({0}),
                temperature=1.0, top_p=1.0, top_k=0, compact_interval=2,
                capture_snapshots=True, compute_logprobs=stats,
                collect_sampling_stats=stats, telemetry_out=telemetry,
            )
            return ids, snaps, loops, telemetry["truncated"], torch.get_rng_state().tolist()

    expected = generate(True)
    monkeypatch.setattr(torch.special, "entr", lambda _: pytest.fail("unneeded entropy reduction"))
    assert generate(False) == expected


def test_training_and_evaluation_count_recovered_and_budget_cuts_identically():
    from stages.stage4_rl.train_unified_rl import (
        VerifiedTrajectoryReplayBuffer, _compute_wave_diversity_and_drift_metrics,
    )

    episodes = [_episode(1, ["cut", "none"]), _episode(0, ["ok"], exhausted=True)]
    episodes.extend(_episode(1, ["none"]) for _ in range(4))
    for ep in episodes:
        ep["truncated"] = ep["turn_truncated"][-1]
    fixed = evaluation.summarize_groups([
        {"task_id": "cut", "rl_track": "math_tir", "episodes": episodes},
    ])["overall"]
    diagnostics = _compute_wave_diversity_and_drift_metrics(episodes)
    assert diagnostics["trunc_rate"] == fixed["truncation_rate"] == 2 / 6
    assert fixed["terminal_truncation_rate"] == 1 / 6
    recovered = {**episodes[0], "input_ids": [1, 2, 3, 4], "target_mask": [False, True, False, True]}
    assert not VerifiedTrajectoryReplayBuffer().consider_group(_task("cut"), [recovered])


def test_snapshot_mask_tracks_original_slots_after_compaction():
    rng = random.Random(20261225)
    for _ in range(40):
        batch = rng.randint(8, 24)
        tape = [[rng.randrange(1, 16) for _ in range(16)] for _ in range(batch)]
        budgets = [rng.randint(3, 16) for _ in tape]
        mask = [rng.choice([True, False]) for _ in tape]
        # Force at least half the rows to stop before the first compaction.
        for row in range(batch):
            if row % 2 == 0:
                tape[row][0] = 0
            elif rng.randrange(2):
                tape[row][rng.randint(2, 15)] = 0
        mask[0], mask[1] = False, True
        cache = _TokenTape(tape)
        telemetry = {}
        ids, _, _, snaps, _ = rollout._decode_batched_turn(
            cache, cache.logits(), ep_budgets=budgets, stop_ids=frozenset({0}),
            temperature=0.0, top_p=1.0, capture_snapshots=True, snapshot_mask=mask,
            compact_interval=2, compute_logprobs=False, telemetry_out=telemetry,
        )
        assert cache.compactions > 0
        assert sorted(cache.captured) == [i for i, wanted in enumerate(mask) if wanted]
        for row in range(batch):
            expected = []
            for token in tape[row][:budgets[row]]:
                expected.append(token)
                if token == 0:
                    break
            assert ids[row] == expected
            assert telemetry["truncated"][row] == (expected[-1] != 0)
            if mask[row]:
                assert (snaps[row].row, snaps[row].src_len) == (row, len(expected))
            else:
                assert snaps[row] is None


def test_task_caps_keep_all_draws_together_and_reserve_only_their_own_prompt_space(monkeypatch):
    from stages.stage4_rl import train_unified_rl as trainer

    cases = [
        ("agentic_ood_harness", 4, "", 512), ("math_tir", 2, "arithmetic_v2", 512),
        ("math_tir", 3, "derived_quantitative", 1024), ("stem_logic_long", 4, "derived_science", 1024),
        ("swe_workspace", 2, "upstream_git_fix", 2048), ("swe_workspace", 1, "revalidated_python", 1024),
        ("lean4_formal", 4, "", 4096), ("code_algo", 3, "", 2048), ("math_tir", 4, "", 4096),
    ]
    tasks = [dict(_task(str(i), track, tier=tier), source_kind=source) for i, (track, tier, source, _) in enumerate(cases)]
    for task, (_, _, _, cap) in zip(tasks, cases, strict=True):
        assert rollout.task_turn_tokens(task, 4096) == cap
        assert rollout.task_turn_tokens({**task, "ground_truth": "changed"}, 777) == min(cap, 777)
    calls = []

    def generate(engine, tok, batch, resources, **kwargs):
        assert kwargs["adaptive_graph_stop"] is True
        calls.append(kwargs["turn_token_limits"])
        return [[{"id": t["task_id"]}] * kwargs["group_size"] for t in batch]

    monkeypatch.setattr(trainer, "rollout_multiplexed_wave", generate)
    args = SimpleNamespace(
        turn_budget_policy="task", adaptive_graph_stop=True, tasks_per_step=len(tasks), group_size=6, max_turn_tokens=4096,
        max_episode_tokens=12288, max_long_episode_tokens=24576, long_turn_tokens=4096,
        max_turns=10, temperature=1.0, top_p=1.0, top_k=0, sandbox_timeout=3.5,
        partial_test_scale=0, loop_efficiency_bonus=0,
    )
    # A 11776-token prompt fits the 512-token task. It would not fit a 4K reservation.
    prompts = [[1] * (12288 - case[-1]) for case in cases]
    prompts[-1].append(1)
    out = trainer._rollout_by_length(
        None, None, tasks, prompts, None, args=args, eos_ids=frozenset(), dev=torch.device("cpu"), seed=1,
    )
    assert calls == [[case[-1] for case in cases[:-1]], [4096]]
    assert out == [[{"id": task["task_id"]}] * 6 for task in tasks]


@pytest.mark.parametrize("policy,tier,ceiling,long_turn,expected", [
    ("task", 1, 4096, 2560, 512),
    ("task", 2, 4096, 2560, 1024),
    ("task", 4, 2048, 4096, 2048),
    ("fixed", 1, 2048, 4096, 4096),
    ("fixed", 1, 4096, 2560, 4096),
])
def test_long_prompt_admission_and_all_six_draws(monkeypatch, policy, tier, ceiling, long_turn, expected):
    from stages.stage4_rl import train_unified_rl as trainer

    # The first question misses by one token. Its final token must never be
    # silently dropped to make it fit, even for a short-answer task.
    args = SimpleNamespace(
        turn_budget_policy=policy, adaptive_graph_stop=False, tasks_per_step=1, group_size=6,
        max_episode_tokens=12288, max_long_episode_tokens=32768,
        max_turn_tokens=ceiling, long_turn_tokens=long_turn,
        max_turns=10, temperature=1.0, top_p=1.0, top_k=0, sandbox_timeout=3.5,
        partial_test_scale=0, loop_efficiency_bonus=0,
    )
    exact = [17] * (32768 - expected - 1) + [99]
    prompts_by_id = {"too_long": [42, *exact], "fits": exact}
    rows = iter(_task(key, tier=tier) for key in prompts_by_id)
    sampler = SimpleNamespace(next_task=rows.__next__)
    monkeypatch.setattr(trainer, "build_track_prompt_ids", lambda tok, task: prompts_by_id[task["task_id"]])
    tasks, prompts, skipped = trainer._sample_intact_prompts(
        sampler, None, 1, 32768 - max(ceiling, long_turn),
        rng=random.Random(31), direct_answer_prob=0.0,
        task_budget=(32768, ceiling) if policy == "task" else None,
    )
    assert skipped == 1 and [task["task_id"] for task in tasks] == ["fits"]
    assert prompts == [exact]

    def generate(engine, tok, batch, resources, **kwargs):
        assert batch == tasks and kwargs["prompt_ids"] == [exact]
        assert kwargs["adaptive_graph_stop"] is False
        assert kwargs["max_episode_tokens"] == 32768
        assert kwargs["turn_token_limits"] == [expected] and kwargs["max_turn_tokens"] == expected
        # A single wave at this length only fits two of the six draws.
        assert kwargs["group_size"] == 2
        return [[kwargs["seed"], kwargs["seed"] + 1]]

    monkeypatch.setattr(trainer, "rollout_multiplexed_wave", generate)
    groups = trainer._rollout_by_length(
        None, None, tasks, prompts, None, args=args, eos_ids=frozenset(), dev=torch.device("cpu"), seed=45,
    )
    assert groups == [[45, 46, 47, 48, 49, 50]]


def test_mixed_turn_caps_against_independent_slot_loop(monkeypatch):
    from stages.stage4_rl.train_unified_rl import _record_turn_usage

    rng = random.Random(20261226)
    tok = SimpleNamespace(decode=lambda ids, **kw: "2")
    tasks = [{**_task(str(i)), "direct_answer": True} for i in range(6)]
    resources = SharedRLToolResources(knowledge_db_path=None)
    try:
        for _ in range(16):
            caps = [rng.choice((2, 4, 17, 33)) for _ in tasks]
            rows = [rng.choices(range(16), k=33) for _ in range(36)]
            cache = _TokenTape(rows)
            monkeypatch.setattr(rollout, "EngineDecodeCache", lambda *args, cache=cache, **kw: cache)
            timing = {}
            groups = rollout.rollout_multiplexed_wave(
                cache.engine, tok, tasks, resources, group_size=6, max_turns=10, max_turn_tokens=33,
                turn_token_limits=caps, max_episode_tokens=64, prompt_ids=[[8] * (64 - cap) for cap in caps],
                temperature=0.0, top_p=1.0, eos_ids=frozenset({0}), dev=cache.device, timing=timing,
            )
            track = {}
            lengths = []
            cuts = 0
            for i, group in enumerate(groups):
                _record_turn_usage(group, track, {})
                for j, episode in enumerate(group):
                    expected = []
                    for token in rows[6 * i + j][:caps[i]]:
                        expected.append(token)
                        if token == 0:
                            break
                    lengths.append(len(expected))
                    cut = expected[-1] != 0
                    cuts += len(expected) if cut else 0
                    assert episode["input_ids"] == [8] * (64 - caps[i]) + expected
                    assert episode["turn_token_limit"] == caps[i]
                    assert episode["turn_token_limit_hit"] == cut
                    assert not episode["context_limit_hit"]
                    assert len(episode["behavior_logprobs"]) == len(episode["sampling_logprobs"]) == len(expected)
            assert track["tokens"] == sum(lengths) and track["cut_tokens"] == cuts
            assert timing["decode_steps"] == max(lengths)
            assert timing["single_lane_steps"] == max(lengths) - sorted(lengths)[-2]
    finally:
        resources.close()


def _single_turn_wave(monkeypatch, tok, rows):
    cache = _TokenTape(rows)
    monkeypatch.setattr(rollout, "EngineDecodeCache", lambda *args, **kwargs: cache)
    resources = SharedRLToolResources(knowledge_db_path=None)
    try:
        return rollout.rollout_multiplexed_wave(
            cache.engine, tok, [_task(str(i)) for i in range(len(rows))], resources,
            prompt_ids=[[8] for _ in rows], group_size=1, max_turns=1, max_turn_tokens=len(rows[0]),
            max_episode_tokens=512, temperature=0.0, top_p=1.0, eos_ids=frozenset({0}), dev=cache.device,
        )
    finally:
        resources.close()


def test_chatml_stop_distinguishes_literals_from_closing_tags(monkeypatch):
    pieces = {
        0: "", 1: "</tool_call>", 2: "Literal: ", 3: " continues", 4: 'print("', 5: '")',
        6: '<tool_call>{"name":"submit","arguments":{"answer":"A', 7: 'B"}}',
        8: '<tool_call><function=submit><parameter=answer>A', 9: 'B</parameter></function>',
    }
    tok = SimpleNamespace(
        convert_tokens_to_ids={"</tool_call>": 1, "<|im_end|>": 0}.get,
        decode=lambda ids, **kwargs: "".join(pieces[i] for i in ids),
    )
    rows = [[2, 1, 3, 0, 0], [4, 1, 5, 0, 0], [6, 1, 7, 1, 0], [8, 1, 9, 1, 0], [2, 3, 3, 3, 1]]
    episodes = [group[0] for group in _single_turn_wave(monkeypatch, tok, rows)]
    assert [ep["turn_token_counts"] for ep in episodes] == [[4], [4], [4], [4], [5]]
    assert [ep["final_answer_text"] for ep in episodes[:4]] == [
        "Literal: </tool_call> continues", 'print("</tool_call>")', "A</tool_call>B", "A</tool_call>B",
    ]
    assert [ep["truncated"] for ep in episodes] == [False, False, False, False, True]
    assert episodes[-1]["reward"] == 0.0


@pytest.mark.parametrize(("prefix", "suffix", "answer"), [
    ('<tool_call><function=submit><parameter=answer>A</function>',
     'B</parameter></function>', 'A</function></tool_call>B'),
    ('Use <tool_call> like this: <tool_call>{"name":"submit","arguments":{"answer":"A',
     'B"}}', 'A</tool_call>B'),
])
def test_submit_requires_complete_argument_before_stopping(monkeypatch, prefix, suffix, answer):
    pieces = ["", "</tool_call>", prefix, suffix]
    tok = SimpleNamespace(
        convert_tokens_to_ids={"</tool_call>": 1, "<|im_end|>": 0}.get,
        decode=lambda ids, **kwargs: "".join(pieces[i] for i in ids),
    )
    partial = prefix + pieces[1]
    assert parse_chatml_tool_call(partial).name == "invalid"
    assert parse_chatml_tool_call(partial + suffix + pieces[1]).arguments == {"answer": answer}
    ep = _single_turn_wave(monkeypatch, tok, [[2, 1, 3, 1, 0]])[0][0]
    assert ep["turn_token_counts"] == [4]
    assert ep["final_answer_text"] == answer
    assert not ep["truncated"] and not ep["ended_on_tool_call"]


@pytest.mark.parametrize("value", [0, 0.0])
def test_submit_preserves_numeric_zero_and_field_priority(value):
    keys = ("answer", "final_answer", "solution", "code", "value")
    for i, key in enumerate(keys):
        args = dict.fromkeys(keys, "other")
        args.update(zip(keys[:i], [None, "  ", False, True]))
        args[key] = value
        call = json.dumps({"name": "submit", "arguments": args})
        session = EpisodeEnvSession(_task("zero"), SimpleNamespace())
        result = session.step_turn(f"<tool_call>{call}</tool_call>", [1], is_final_allowed_turn=True)
        assert result.done and not result.is_tool_call and not result.had_error
        assert session.final_answer_text == result.submitted_answer == str(value)
        assert session.tool_calls_count == 0


def test_submit_skips_empty_and_boolean_fields():
    for value in (None, "", "  ", False, True, [], {}):
        call = json.dumps({"name": "submit", "arguments": {"answer": value}})
        session = EpisodeEnvSession(_task("empty"), SimpleNamespace())
        result = session.step_turn(f"<tool_call>{call}</tool_call>", [1], is_final_allowed_turn=True)
        assert result.had_error and result.submitted_answer is None and session.ended_on_tool_call


@pytest.mark.parametrize("valid", [True, False])
def test_ood_repeat_guard_compares_full_actions(valid):
    searches = []
    resources = SimpleNamespace(search_knowledge=lambda query, **kw: searches.append(query))
    session = EpisodeEnvSession(_task("long", "agentic_ood_harness"), resources)
    prefix = " ".join(str(i) for i in range(150))
    for step, suffix in enumerate("abccc", 1):
        query = prefix + suffix
        text = json.dumps({"tool": session.harness.search_tool_name, "query": query}) if valid else query
        result = session.step_turn(text, [step], is_final_allowed_turn=False)
        assert result.done == (step == 5)
        assert result.had_error == (not valid or step == 5)
    assert searches == ([prefix + suffix for suffix in "abcc"] if valid else [])
    assert session.tool_calls_count == len(searches)


@pytest.mark.parametrize(("answer", "second"), [
    ('A', '<tool_call>{"name":"submit","arguments":{"answer":"2"}}</tool_call>'),
    ('A', '<tool_call><function=submit><parameter=answer>2</parameter></function></tool_call>'),
    ('2</parameter>', '<tool_call>{"name":"unknown"}</tool_call>'),
])
def test_xml_and_second_action_cannot_form_one_submission(monkeypatch, answer, second):
    first = f'<tool_call><function=submit><parameter=answer>{answer}</function></tool_call>'
    assert parse_chatml_tool_call(first + second).name == "invalid"
    tok = SimpleNamespace(decode=lambda ids, **kwargs: first + second)
    ep = _single_turn_wave(monkeypatch, tok, [[0]])[0][0]
    assert ep["turn_tool_status"] == ["rejected"]
    assert ep["reward"] == 0.0


@pytest.mark.parametrize("failed_token", ["</tool_call>", "<|im_end|>"])
def test_rollout_propagates_stop_token_lookup_failure(monkeypatch, failed_token):
    def lookup(token):
        if token == failed_token:
            raise RuntimeError("token lookup failed")
        return 1

    tok = SimpleNamespace(convert_tokens_to_ids=lookup, decode=lambda *args, **kwargs: "2")
    with pytest.raises(RuntimeError, match="token lookup failed"):
        _single_turn_wave(monkeypatch, tok, [[0]])


def test_mixed_rollout_tracks_actual_calls_rejections_recovery_and_budget(monkeypatch):
    def call(code):
        payload = {"name": "run_python", "arguments": {"code": code}}
        return "<tool_call>" + json.dumps(payload) + "</tool_call>"

    pieces = {
        1: "2", 2: call("bad"), 3: call("good"), 4: "unknown protocol", 5: call("oversize"),
        6: "<tool_call>", 7: '{"tool":"submit_answer", "answer":"2"}',
    }
    tok = SimpleNamespace(
        decode=lambda ids, **kwargs: pieces[ids[0]],
        encode=lambda text, **kwargs: [9] * (512 if "oversize" in text else 1),
    )
    cache = _TokenTape([[1], [2, 3, 1], [4, 7], [6, 3, 1], [3, 3, 3], [5]])
    tasks = [_task(str(i)) for i in range(6)]
    tasks[0]["direct_answer"] = True
    tasks[2]["rl_track"] = "agentic_ood_harness"

    def execute(session, action):
        code = action.arguments["code"]
        return code, code == "bad"

    monkeypatch.setattr(rollout, "EngineDecodeCache", lambda *args, **kwargs: cache)
    monkeypatch.setattr(EpisodeEnvSession, "_execute_chatml_tool", execute)
    monkeypatch.setattr(rollout, "score_rl_v3_episode", lambda task, sess, **kw: float(sess.final_answer_text == "2"))
    resources = SharedRLToolResources(knowledge_db_path=None)
    try:
        results = rollout.rollout_multiplexed_wave(
            cache.engine, tok, tasks, resources, prompt_ids=[[8] for _ in tasks], group_size=1,
            max_turns=3, max_turn_tokens=1, max_episode_tokens=512, temperature=0.0, top_p=1.0,
            eos_ids=frozenset({1, 2, 3, 4, 5, 7}), dev=cache.device,
        )
    finally:
        resources.close()
    assert 0 not in cache.captured  # Direct-answer peers never need continuation state.
    episodes = [evaluation._episode_record(group[0]) for group in results]
    assert [ep["turn_tool_status"] for ep in episodes] == [
        ["none"], ["error", "ok", "none"], ["rejected", "none"],
        ["none", "ok", "none"], ["ok", "ok", "rejected"], ["ok"],
    ]
    assert episodes[3]["turn_truncated"] == [True, False, False]
    assert [ep["budget_exhausted"] for ep in episodes] == [False] * 4 + [True] * 2
    assert [i for i, ep in enumerate(episodes) if ep["turn_token_limit_hit"]] == [3]
    assert [i for i, ep in enumerate(episodes) if ep["turn_count_limit_hit"]] == [4]
    assert [i for i, ep in enumerate(episodes) if ep["context_limit_hit"]] == [5]
    assert [ep["prompt_tokens"] for ep in episodes] == [1] * 6
    assert [ep["context_tokens"] for ep in episodes] == [2, 6, 4, 6, 6, 2]
    assert [ep["reward"] for ep in episodes] == [1, 1, 1, 1, 0, 0]
    assert [sum(ep["turn_token_counts"]) for ep in episodes] == [1, 3, 2, 3, 3, 1]
    with pytest.raises(ValueError):
        evaluation._episode_record({**results[1][0], "tool_calls": 0})
    with pytest.raises(ValueError):
        evaluation._episode_record({**results[1][0], "turn_token_counts": [99]})


def test_generation_cut_by_remaining_context(monkeypatch):
    cache = _TokenTape([[1] + [2] * 17])
    tok = SimpleNamespace(
        decode=lambda ids, **kwargs: '<tool_call>{"name":"python"}</tool_call>' if ids == [1] else "2",
        encode=lambda text, **kwargs: [9] * 13,
    )
    monkeypatch.setattr(rollout, "EngineDecodeCache", lambda *args, **kwargs: cache)
    resources = SharedRLToolResources(knowledge_db_path=None)
    try:
        results = rollout.rollout_multiplexed_wave(
            cache.engine, tok, [_task("short")], resources, prompt_ids=[[8]], group_size=1,
            max_turns=3, max_turn_tokens=24, max_episode_tokens=32, temperature=0.0, top_p=1.0,
            eos_ids=frozenset({1}), dev=cache.device,
        )
    finally:
        resources.close()
    ep = evaluation._episode_record(results[0][0])
    assert ep["turn_token_counts"] == [1, 17] and ep["context_tokens"] == 32
    assert ep["context_limit_hit"] and not ep["turn_token_limit_hit"] and not ep["turn_count_limit_hit"]
    assert not ep["budget_exhausted"] and ep["turn_truncated"] == [False, True]


def test_workspace_records_canonical_actions_and_dispatched_retests(monkeypatch):
    names = ("private_unknown", "bash", "pytest")
    pieces = [f'<tool_call>{{"name":"{name}","command":"private_argument"}}</tool_call>' for name in names]
    pieces.append("Done")
    tok = SimpleNamespace(decode=lambda ids, **kw: pieces[ids[0]], encode=lambda text, **kw: [9])
    cache = _TokenTape([[0, 1, 2, 3], [2, 0, 1, 2]])
    task = _task("repair", "swe_workspace")
    task["verifier_payload"] = {
        "starter_files": {"solution.py": "import helper", "helper.py": "x = 1"},
        "public_test_code": "assert helper.x == 2",
    }

    def execute(session, action):
        if action.name == "run_shell":
            (session.workspace_dir / "helper.py").write_text("x = 2")
        return "private_feedback", False

    monkeypatch.setattr(rollout, "EngineDecodeCache", lambda *args, **kwargs: cache)
    monkeypatch.setattr(EpisodeEnvSession, "_execute_chatml_tool", execute)
    monkeypatch.setattr(rollout, "score_rl_v3_episode", lambda *args, **kw: 0.0)
    resources = SharedRLToolResources(knowledge_db_path=None)
    try:
        results = rollout.rollout_multiplexed_wave(
            cache.engine, tok, [task], resources, prompt_ids=[[8]], group_size=2,
            max_turns=4, max_turn_tokens=1, max_episode_tokens=512, temperature=0.0, top_p=1.0,
            eos_ids=frozenset(range(4)), dev=cache.device,
        )
    finally:
        resources.close()
    first, second = map(evaluation._episode_record, results[0])
    assert "private" not in json.dumps([first, second])
    assert first["swe_actions"] == ["invalid", "run_shell", "run_tests", "final"]
    assert first["workspace_edited"] and first["tested_after_edit"]
    assert first["public_pass_after_edit"]
    assert second["swe_actions"] == ["run_tests", "invalid", "run_shell", "run_tests"]
    assert second["turn_tool_status"][-1] == "rejected"
    assert second["workspace_edited"] and not second["tested_after_edit"]
    assert not second["public_pass_after_edit"]


def test_submit_after_shell_edits_secondary_module_and_public_failure(monkeypatch):
    task = _task("repair", "swe_workspace")
    task["verifier_payload"] = {
        "starter_files": {"solution.py": "import helper", "helper.py": "x = 1"},
        "public_test_code": "assert helper.x == 2",
    }

    def execute(session, action):
        if action.name == "run_shell":
            (session.workspace_dir / "helper.py").write_text("x = 2")
            return "ok", False
        return "AssertionError", True

    monkeypatch.setattr(EpisodeEnvSession, "_execute_chatml_tool", execute)
    session = EpisodeEnvSession(task, SimpleNamespace())
    try:
        for name in ("bash", "run_tests", "submit"):
            text = f'<tool_call>{{"name":"{name}","arguments":{{}}}}</tool_call>'
            result = session.step_turn(text, [1], is_final_allowed_turn=name == "submit")
        assert session.swe_edited and session.tested_after_edit and not session.public_pass_after_edit
        assert result.done and result.submitted_answer and not session.ended_on_tool_call
    finally:
        session.close()


def test_swe_telemetry_ignores_unreadable_modules_and_missing_workspace(monkeypatch):
    task = _task("missing", "swe_workspace")
    task["verifier_payload"] = {
        "starter_files": {"solution.py": "import helper\r\n", "helper.py": "x = 1"},
        "public_test_code": "assert helper.x == 2",
    }
    session = EpisodeEnvSession(task, SimpleNamespace())
    monkeypatch.setattr(session, "_execute_chatml_tool", lambda action: ("failure", True))
    try:
        helper = session.workspace_dir / "helper.py"
        helper.unlink()
        for i in range(3):
            if i == 1:
                helper.write_bytes(bytes([255]))
            if i == 2:
                session.close()
            payload = json.dumps({"name": "bash", "command": str(i)})
            result = session.step_turn(f"<tool_call>{payload}</tool_call>", [i], is_final_allowed_turn=False)
            assert result.had_error and not session.swe_edited
    finally:
        session.close()

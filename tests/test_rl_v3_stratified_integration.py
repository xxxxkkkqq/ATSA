# SPDX-License-Identifier: Apache-2.0

"""CPU integration checks for admission, online CE, and full trainer resume."""

from collections import Counter
from copy import deepcopy
import json
import random
import re
import sys
from types import SimpleNamespace

import pytest
import torch

from stages.stage4_rl import train_unified_rl as trainer
from tests.test_rl_v3_curriculum import _release
from tests.test_rl_v3_replay_oracle import host_metadata as host_metadata
from tests.test_rl_v3_replay_quality import _RolloutTokenizer, _python, _wave
from tests.test_rl_v3_replay_quality import resources as resources
from tools.build_verified_rl_tasks import generated_task


@pytest.fixture(scope="module")
def cases(resources):
    """Grade scripted actions with the training sandbox, sharing one vocabulary across tasks."""
    tok = _RolloutTokenizer()
    tok.eos_token = "<|im_end|>"
    tok.eos_token_id = tok.convert_tokens_to_ids(tok.eos_token)
    tasks = [generated_task("train", "math_tir", "crates", i, 20261225) for i in range(7)]
    rows = []
    for i, original in enumerate(tasks):
        for style in range(3 if i == 0 else 1):
            task = {**original, "prompt_style": style, "direct_answer": False}
            crates, size, sold = map(int, re.findall(r"\d+", task["prompt"]))
            answer = crates * size - sold
            assert answer == int(task["ground_truth"]) > 0
            failed = tok.encode(_python(f"print({crates}*size-{sold})") + tok.eos_token)
            correct = tok.encode(_python(f"print({crates}*{size}-{sold})"))
            final = tok.encode(r"\boxed{" + str(answer) + "}" + tok.eos_token)
            fixed = _wave(tok, resources, task, [failed, correct, final])
            clean = _wave(tok, resources, task, [correct, final])
            direct = _wave(tok, resources, task, [final])
            wrong = _wave(tok, resources, task, [tok.encode(r"\boxed{0}" + tok.eos_token)])
            assert [ep["reward"] for ep in (fixed, clean, direct, wrong)] == [1, 1, 1, 0]
            assert fixed["turn_tool_status"] == ["error", "ok", "none"]
            rows.append(
                SimpleNamespace(
                    task=task,
                    fixed=fixed,
                    clean=clean,
                    direct=direct,
                    wrong=wrong,
                    labels=correct + final,
                    failed=failed,
                )
            )
    return SimpleNamespace(tok=tok, tasks=tasks, rows=rows)


def _buffer(cases, capacity=4):
    return trainer.VerifiedTrajectoryReplayBuffer(
        capacity,
        stratified=True,
        tokenizer=cases.tok,
        train_tasks=cases.tasks,
    )


def test_group_keeps_recovery_without_changing_policy_and_counts_all_wins(cases):
    row = cases.rows[0]
    buf = _buffer(cases)
    group = [row.clean, row.direct, row.fixed, row.wrong, row.fixed]
    original = deepcopy(group)
    assert buf.consider_group(row.task, group, step=42, rollout_round=60)
    assert original == group
    (saved,) = buf.state_dict()
    assert saved["recovered"] and saved["evidence"]["masked_turns"] == [0]
    assert saved["input_ids"] == row.fixed["input_ids"]
    values = [v for v, keep in zip(saved["input_ids"], saved["target_mask"], strict=True) if keep]
    assert values == row.labels
    assert sum(row.fixed["target_mask"]) == len(row.labels) + len(row.failed)
    metrics = buf.take_round_metrics()
    source = row.task["source_dataset"]
    assert metrics["decisions"] == {"accepted": 3, "answer_only": 1, "unsolved": 1}
    assert metrics["accepted_by_source"] == {source: 3}
    assert metrics["quarantined_by_source"] == {source: {"answer_only": 1}}
    assert metrics["quarantined_by_track"] == {"math_tir": {"answer_only": 1}}
    assert metrics["retention"] == {"inserted": 1, "within_group_duplicate": 2}
    assert not buf.consider_group(row.task, [row.clean], step=43, rollout_round=61)
    assert buf.state_dict() == [saved]
    next_metrics = buf.take_round_metrics()
    assert (
        next_metrics["decisions"] == {"accepted": 1} and next_metrics["quarantined_by_track"] == {}
    )
    assert next_metrics["retention"] == {"kept_existing": 1}
    assert metrics["quarantined_by_track"] == {"math_tir": {"answer_only": 1}}

    replacement = _buffer(cases)
    assert replacement.consider_group(row.task, [row.clean], step=41, rollout_round=59)
    assert replacement.consider_group(row.task, [row.fixed], step=42, rollout_round=60)
    assert replacement.state_dict() == [saved]


def test_reject_source_and_checkpoint_damage_atomically(cases):
    row, other = cases.rows[0], cases.rows[-1]
    buf = _buffer(cases)
    changed = {
        "task_id": "not-in-training",
        "split": "eval",
        "source_id": "other-id",
        "source_kind": "other",
        "source_dataset": "other",
        "prompt": "New prompt",
        "verifier_payload": {},
        "ground_truth": "0",
    }
    for field, value in changed.items():
        assert not buf.consider_group({**row.task, field: value}, [row.fixed])
    assert buf.take_round_metrics()["decisions"] == {"invalid_source": len(changed)}
    assert not buf.has_candidates()
    assert buf.consider_group(row.task, [row.fixed], step=45, rollout_round=58)
    assert buf.consider_group(other.task, [other.clean], step=46, rollout_round=59)
    saved = buf.state_dict()
    entry = saved[-1]
    bad_evidence = {**entry["evidence"], "sha256": "0" * 64}
    for field, value in {
        "evidence": bad_evidence,
        "key": "elsewhere:tools:s0",
        "tier": 2,
        "step": 39,
        "input_ids": [0] + entry["input_ids"][1:],
        "target_mask": entry["target_mask"][:-1] + [False],
    }.items():
        with pytest.raises(ValueError):
            buf.load_state_dict([saved[0], {**entry, field: value}])
        assert buf.state_dict() == saved
    for clock in ({"step": 45}, {"rollout_round": 58}):
        with pytest.raises(ValueError):
            buf.load_state_dict(saved, **clock)
        assert buf.state_dict() == saved
    with pytest.raises(ValueError):
        _buffer(cases, capacity=1).load_state_dict(saved)
    with pytest.raises(ValueError):
        trainer.VerifiedTrajectoryReplayBuffer().load_state_dict(saved)
    with pytest.raises(ValueError):
        trainer.VerifiedTrajectoryReplayBuffer(
            stratified=True, train_tasks=cases.tasks[:1]
        ).load_state_dict(saved)
    copy = deepcopy(saved)
    buf.load_state_dict(copy)
    copy[0]["target_mask"][0] = True
    buf.state_dict()[-1]["evidence"].clear()
    assert buf.state_dict() == saved


def test_random_insert_and_draw_match_through_restarts(cases, host_metadata):
    fifo = trainer.VerifiedTrajectoryReplayBuffer(capacity=4)
    for row in cases.rows[:4]:
        assert fifo.consider_group(row.task, [row.direct])
    legacy = fifo.state_dict()
    # A successful answer-only FIFO episode can never match these inputs.
    labels = {
        tuple(ep["input_ids"]): row.labels for row in cases.rows for ep in (row.clean, row.fixed)
    }
    control, interrupted = _buffer(cases), _buffer(cases)
    control.load_state_dict(legacy)
    interrupted.load_state_dict(legacy)
    rng, resumed = random.Random(92), random.Random(92)
    script = random.Random(613)
    outcomes = set()
    retired = Counter()
    for i in range(100):
        step = i * 8
        row = script.choice(cases.rows)
        group = script.choices([row.fixed, row.clean, row.direct, row.wrong], k=3)
        budget = script.choice([1, len(row.clean["input_ids"]), 12288])
        for buf, draws in ((control, rng), (interrupted, resumed)):
            buf.consider_group(row.task, group, step=step, rollout_round=step + 10)
            before = draws.getstate()
            inputs = buf.sample_batch(draws, host_metadata, seq_len=budget)
            metrics = buf.take_round_metrics()
            samples = metrics["draws"]
            outcomes.add(len(samples))
            assert len({r["task_hash"] for r in samples}) == len(samples)
            saved = buf.state_dict()
            live = [item for item in saved if "evidence" in item]
            counts = Counter(item["key"].rsplit(":", 2)[0] for item in live)
            assert max(counts.values(), default=0) <= 2
            assert metrics["distinct_tasks"] == len(counts)
            assert metrics["eligible"] == len(live) == len(buf) - metrics["legacy"]
            assert len({item["key"] for item in saved}) == len(buf) <= 4
            assert metrics["recovered"] == sum(item["recovered"] for item in live)
            batch = None
            if inputs is None:
                assert not samples and before == draws.getstate()
            else:
                ids, lengths, schedule, targets = inputs
                assert len(ids) == sum(lengths) <= budget
                assert len(targets) == sum(r["targets"] for r in samples)
                assert len(samples) == len(lengths)
                expected_labels = []
                for chunk in ids.split(lengths):
                    expected_labels.extend(labels[tuple(chunk.tolist())])
                assert targets.tolist() == expected_labels
                assert ids[schedule.loss_subindices + 1].tolist() == expected_labels
                batch = ids.tolist(), lengths, schedule.loss_subindices.tolist(), targets.tolist()
            actual = saved, batch, metrics, draws.getstate()
            if buf is control:
                expected = actual
                retired.update(metrics["retention"])
                survivors = [item for item in saved if "evidence" not in item]
                assert survivors == [item for item in legacy if item in survivors]
                assert len(survivors) + retired["legacy_retired"] == 4
                legacy = survivors
            else:
                assert actual == expected
        if i % 7 == 3:
            interrupted = _buffer(cases)
            interrupted.load_state_dict(
                json.loads(json.dumps(expected[0])), step=step, rollout_round=step + 10
            )
            resumed = random.Random()
            resumed.setstate(expected[-1])
    assert outcomes == {0, 1, 2}
    assert not legacy and retired["audited_retired"] > 4


def test_same_key_upgrades_cannot_turn_three_legacy_styles_into_three_eligible_rows(cases):
    styles = cases.rows[:3]
    fifo = trainer.VerifiedTrajectoryReplayBuffer(capacity=4)
    audited = []
    for row in styles:
        assert fifo.consider_group(row.task, [row.direct])
        single = _buffer(cases)
        assert single.consider_group(row.task, [row.fixed])
        audited.extend(single.state_dict())

    buf = _buffer(cases)
    buf.load_state_dict(fifo.state_dict())
    assert len(buf) == 3 and not buf.has_candidates()
    for row in styles[:2]:
        assert buf.consider_group(row.task, [row.fixed])
        metrics = buf.take_round_metrics()
        assert metrics["eligible"] <= 2
        assert metrics["legacy"] + metrics["eligible"] == len(buf)
    third = styles[2]
    mixed = buf.state_dict()
    assert not buf.consider_group(third.task, [third.clean])
    assert buf.take_round_metrics()["retention"] == {"rejected": 1}
    assert buf.state_dict() == mixed
    buf.load_state_dict(mixed)
    assert buf.consider_group(third.task, [third.fixed], step=1, rollout_round=1)
    metrics = buf.take_round_metrics()
    assert metrics["eligible"] == 2 and metrics["legacy"] == 0
    assert metrics["retention"] == {"replaced": 1, "audited_retired": 1, "legacy_retired": 1}
    saved = buf.state_dict()
    assert {item["prompt_style"] for item in saved} == {1, 2}
    with pytest.raises(ValueError):
        buf.load_state_dict(audited)
    assert buf.state_dict() == saved


class _Engine(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(512, 6)
        self.core = SimpleNamespace(embed_tokens=self.embedding)
        self.sweep2_moe = None
        self.forward_calls = []

    def configure_long_context_chunking(self, enabled):
        pass

    def forward_packed(self, packed, schedule, *, input_ids):
        hidden = self.embedding(input_ids)
        if hidden.requires_grad:
            hidden.retain_grad()
            self.forward_calls.append(hidden)
        return hidden


@pytest.fixture
def cpu_engine(monkeypatch, host_metadata):
    # Keep the trainer's target extraction, SAPO, backward passes and optimizer live.
    def ce(hidden, targets, weight):
        return torch.nn.functional.cross_entropy(hidden @ weight.T, targets), 0

    monkeypatch.setattr(trainer, "sharded_tied_ce_loss", ce)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(78)
        yield _Engine()


def test_replay_only_gradients_and_fully_rejected_wave(cases, cpu_engine):
    row = cases.rows[0]
    buf = _buffer(cases)
    rng = random.Random(91)
    original_rng = rng.getstate()
    engine = cpu_engine
    optimizer = torch.optim.SGD(engine.parameters(), lr=0)
    options = dict(
        dev=torch.device("cpu"),
        sft_replay=None,
        sft_replay_weight=0,
        cpt_replay=None,
        cpt_replay_weight=0,
        targeted_replay=SimpleNamespace(has_transfer=True, next_pair=lambda dev: None),
        verified_replay=buf,
        verified_replay_weight=0.05,
        replay_rng=rng,
        eos_id=0,
        clip_low=None,
        clip_high=None,
        warp_anchor=None,
        loss_mode="sapo",
        dual_clip_c=3,
        kl_beta=0,
        kl_target=0,
        ppo_epochs=2,
        grad_clip_norm=100,
    )
    _, tokens, ce, updated, metrics = trainer._run_wave_ppo_updates(
        engine, optimizer, [], **options
    )
    assert not updated and tokens == ce == metrics["online_sampled"] == 0
    assert buf.consider_group(row.task, [row.fixed])
    disabled = {**options, "verified_replay_weight": 0}
    _, tokens, ce, updated, metrics = trainer._run_wave_ppo_updates(
        engine, optimizer, [], **disabled
    )
    assert not updated and tokens == ce == metrics["online_sampled"] == 0
    assert rng.getstate() == original_rng and not buf.take_round_metrics()["draws"]
    episodes = [row.fixed, row.wrong]
    advantages, turns, signal = trainer.compute_turn_credit_advantages([1, 0], episodes)
    assert signal
    _, tokens, ce, updated, metrics = trainer._run_wave_ppo_updates(
        engine,
        optimizer,
        [(episodes, advantages, turns)],
        mis_threshold=1e-5,
        **options,
    )
    assert not updated and tokens == ce == metrics["online_sampled"] == 0
    assert metrics["mis_drop_frac"] == 1 and rng.getstate() == original_rng
    assert not buf.take_round_metrics()["draws"]
    engine.forward_calls.clear()
    _, tokens, ce, updated, metrics = trainer._run_wave_ppo_updates(
        engine, optimizer, [], **options
    )
    assert updated and tokens == metrics["effective_tokens"] == metrics["effective_groups"] == 0
    assert (
        metrics["online_candidates"] == metrics["online_sampled"] == metrics["ppo_epochs_run"] == 1
    )
    (actual_hidden,) = engine.forward_calls
    (draw,) = buf.take_round_metrics()["draws"]
    assert draw["masked_turns"] == 1 and draw["targets"] == len(row.labels)
    assert draw["recovered"] and draw["verified_process"] and draw["kind"] == "exact_python"

    # Identify the two supervised spans directly from the scripted actions. The failed
    # call (including its sampled close) and both tool replies are context only.
    ids = row.fixed["input_ids"]
    _, n_correct, n_final = row.fixed["turn_token_counts"]
    correct = row.labels[:n_correct]
    (start,) = [i for i in range(len(ids)) if ids[i : i + n_correct] == correct]
    positions = list(range(start, start + n_correct)) + list(range(len(ids) - n_final, len(ids)))
    predictors = torch.tensor(positions) - 1
    weight = engine.embedding.weight.detach().clone().requires_grad_()
    hidden = weight[ids]
    loss = torch.nn.functional.cross_entropy(
        hidden[predictors] @ weight.T, torch.tensor(row.labels)
    )
    expected_hidden, expected_weight = torch.autograd.grad(loss * 0.05, (hidden, weight))
    torch.testing.assert_close(actual_hidden.grad, expected_hidden)
    torch.testing.assert_close(engine.embedding.weight.grad, expected_weight)
    assert actual_hidden.grad.any(dim=-1).nonzero().flatten().tolist() == predictors.tolist()
    assert ce == metrics["online_ce"] == pytest.approx(loss.item())
    assert metrics["weighted_replay_ce"] == pytest.approx(0.05 * loss.item())


def test_config_requires_unambiguous_checkpoint_policy():
    args = SimpleNamespace(stratified_online_replay=None)
    config = {"capacity": 128, "max_episode_tokens": 12288}
    assert not trainer._resolve_stratified_online_replay(args, {})
    assert not trainer._resolve_stratified_online_replay(args, {"verified_replay_config": config})
    for bad in (
        None,
        {},
        {**config, "capacity": True},
        {**config, "max_episode_tokens": 0},
        {**config, "stratified_online_replay": 1},
        {**config, "extra": "unexpected"},
    ):
        with pytest.raises(ValueError):
            trainer._resolve_stratified_online_replay(args, {"verified_replay_config": bad})
    for annotated in ({"evidence": {}}, {"recovered": True}):
        with pytest.raises(ValueError):
            trainer._resolve_stratified_online_replay(args, {"verified_replay": [annotated]})


def test_cli_rejects_unverified_split_before_model_loading(tmp_path, monkeypatch, capsys):
    (tmp_path / "model.safetensors").touch()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_unified_rl.py",
            "--init-checkpoint",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--stratified-online-replay",
            "--sft-replay-weight",
            "0",
            "--cpt-replay-weight",
            "0",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        trainer.main()
    assert exc.value.code == 2 and "--admitted-rl-dir" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_trainer_cli_opt_in_and_resume_across_zero_policy_rounds(
    tmp_path, monkeypatch, cpu_engine, cases
):
    release = tmp_path / "release"
    _release(release, cases.tasks[:1])
    initial = tmp_path / "initial"
    initial.mkdir()
    trainer.save_file(
        {"engine.embedding.weight": cpu_engine.embedding.weight.detach()},
        str(initial / "model.safetensors"),
    )

    def model(source, **kwargs):
        engine = _Engine()
        weights = trainer.load_file(str(source / "model.safetensors"), device="cpu")
        engine.load_state_dict({"embedding.weight": weights["engine.embedding.weight"]})
        return engine, dict(
            language_tensors=1,
            bridge_tensors_in_source=0,
            has_loop_specialization=False,
            promoted_fp32_elems=0,
        )

    def optimizer(engine, **kwargs):
        return torch.optim.SGD(engine.parameters(), lr=0.02), dict(
            trainable_tensors=1, frozen_tensors=0
        )

    monkeypatch.setattr(trainer.runtime, "configure_torch", lambda _: None)
    monkeypatch.setattr(trainer.AutoTokenizer, "from_pretrained", lambda *a, **kw: cases.tok)
    monkeypatch.setattr(trainer, "load_and_configure_rl_v3_engine", model)
    monkeypatch.setattr(trainer, "configure_rl_v3_optimizer", optimizer)

    def run(out, scripts, *extra, resume=None, steps=2, save_rounds=0):
        pending = iter(scripts)

        def replay_group(engine, tok, tasks, prompts, resources, **kw):
            (task,) = tasks
            case = cases.rows[task["prompt_style"]]
            group = [getattr(case, name) for name in next(pending)]
            assert all(ep["input_ids"][: ep["prompt_tokens"]] == prompts[0] for ep in group)
            return [deepcopy(group)]

        args = [
            "train_unified_rl.py",
            "--init-checkpoint",
            str(initial),
            "--out-dir",
            str(out),
            "--admitted-rl-dir",
            str(release),
            "--sft-replay-weight",
            "0",
            "--cpt-replay-weight",
            "0",
            "--kl-beta",
            "0",
            "--tasks-per-step",
            "1",
            "--group-size",
            "2",
            "--max-resample-attempts",
            "0",
            "--max-steps",
            str(steps),
            "--save-every-rounds",
            str(save_rounds),
            "--direct-answer-prob",
            "0",
            "--mis-threshold",
            "0",
            "--sandbox-workers",
            "1",
            "--knowledge-db",
            str(tmp_path / "absent"),
            "--turn-budget-policy",
            "task-v2",
            "--max-turn-tokens",
            "4096",
            *extra,
        ]
        if resume:
            args.extend(["--resume-checkpoint", str(resume)])
        monkeypatch.setattr(sys, "argv", args)
        monkeypatch.setattr(trainer, "_rollout_by_length", replay_group)
        trainer.main()
        assert next(pending, None) is None
        return [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]

    def state(checkpoint):
        return torch.load(checkpoint / "train_state.pt", map_location="cpu", weights_only=False)[
            "round_state"
        ]

    (legacy,) = run(tmp_path / "fifo", [("direct", "wrong")], steps=1)
    original = tmp_path / "fifo/step-000001-round-000001"
    fifo = state(original)
    assert len(fifo["verified_replay"]) == 1 and legacy["online_ce"] > 0
    assert (
        "online_replay" not in legacy
        and "stratified_online_replay" not in fifo["verified_replay_config"]
    )
    assert (
        "stratified_online_replay"
        not in json.loads((original / "manifest.json").read_text())["metadata"]
    )
    scripts = [("direct", "direct"), ("clean", "fixed"), ("fixed", "wrong")]
    empty, ce_only, joint = run(
        tmp_path / "switched", scripts, "--stratified-online-replay", resume=original
    )
    first = tmp_path / "switched/step-000001-round-000002"
    last = tmp_path / "switched/step-000002-round-000004"
    # Neither round is due by policy-step cadence. The first opt-in round must
    # be durable even when every full-credit result was quarantined.
    assert sorted(first.parent.glob("step-*")) == [first, last]
    assert state(first)["verified_replay"] == fifo["verified_replay"]
    assert state(first)["verified_replay_rng"] == fifo["verified_replay_rng"]
    assert state(first)["verified_replay_config"]["stratified_online_replay"] is True
    assert (
        json.loads((first / "manifest.json").read_text())["metadata"]["stratified_online_replay"]
        is True
    )
    assert empty["online_replay"]["legacy"] == 1 and empty["online_replay"]["decisions"] == {
        "answer_only": 2
    }
    assert empty["online_candidates"] == empty["updated"] == empty["replay_only_update"] == 0
    assert (
        ce_only["replay_only_update"] == 1
        and ce_only["updated"] == ce_only["effective_policy_tokens"] == 0
    )
    assert ce_only["online_replay"]["draws"][0]["recovered"] and ce_only["online_ce"] > 0
    assert ce_only["step"] == empty["step"] == 1 and ce_only["empty_rounds"] == 2
    assert (
        joint["updated"] == joint["effective_groups"] == 1 and joint["effective_policy_tokens"] > 0
    )
    assert joint["online_sampled"] == len(joint["online_replay"]["draws"]) == 1
    assert joint["online_ce"] > 0 and joint["empty_rounds"] == 0

    # Repeating the flag or inheriting it is an ordinary resume. No extra
    # checkpoint should be written for the first replay-only round.
    for name, extra in (("implicit", ()), ("explicit", ("--stratified-online-replay",))):
        out = tmp_path / name
        run(out, scripts[1:], *extra, resume=first)
        assert list(out.glob("step-*")) == [out / last.name]
        assert state(out / last.name) == state(last)

    run(tmp_path / "periodic", scripts[1:], resume=first, save_rounds=1)
    middle = tmp_path / "periodic/step-000001-round-000003"
    assert state(middle)["verified_replay_rng"] != fifo["verified_replay_rng"]
    (resumed,) = run(tmp_path / "resumed", scripts[-1:], resume=middle)
    replayed = tmp_path / "resumed" / last.name
    for name in (
        "online_replay",
        "online_ce",
        "weighted_replay_ce",
        "effective_policy_tokens",
        "pg_loss",
    ):
        assert resumed[name] == joint[name]
    assert state(replayed) == state(last)
    assert (replayed / "sampler_state.json").read_bytes() == (
        last / "sampler_state.json"
    ).read_bytes()
    assert (replayed / "model.safetensors").read_bytes() == (
        last / "model.safetensors"
    ).read_bytes()
    with pytest.raises(ValueError, match="cannot disable"):
        run(tmp_path / "downgrade", [], "--no-stratified-online-replay", resume=first)
    with pytest.raises(ValueError, match="capacity"):
        run(tmp_path / "shrink", [], "--verified-rl-buffer-size", "64", resume=first)
    path = first / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["metadata"]["stratified_online_replay"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest disagrees"):
        run(tmp_path / "inconsistent", [], resume=first)

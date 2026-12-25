# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Compare the trainer's packing, replay and effective-group accounting to explicit loops."""

import json
import random
from types import SimpleNamespace

import pytest
import torch

from src import cpt_streams
from src.rl_v3.objectives import compute_turn_credit_advantages
from stages.stage4_rl import train_unified_rl as trainer


@pytest.fixture
def host_metadata(monkeypatch):
    # Only CUDA metadata construction is substituted. Use the actual positions
    # proposed by the production packer, including any episode-boundary errors.
    def schedule(lengths, mask, **kwargs):
        if "target_mask_cpu" in kwargs:
            assert kwargs["target_mask_cpu"].tolist() == mask.tolist()
        assert sum(lengths) == len(mask)
        return SimpleNamespace(loss_subindices=torch.nonzero(mask).flatten())

    monkeypatch.setattr(trainer, "build_packed_metadata", lambda lengths, dev: lengths)
    monkeypatch.setattr(trainer, "build_sweep2_schedule", schedule)
    return torch.device("cpu")


def _tickets(entries, budget, rng):
    """Spell out every ticket, re-check capacity after each draw and forbid repeats."""
    selected = []
    for _ in range(2):
        tickets = []
        for item in entries:
            if item in selected or len(item["input_ids"]) > budget:
                continue
            tickets.append(item)
            if item["prompt_style"] in (1, 2):
                tickets.append(item)
            if item["tool_calls"]:
                tickets.extend([item, item])
        if not tickets:
            break
        winner = tickets[int(len(tickets) * rng.random())]
        selected.append(winner)
        budget -= len(winner["input_ids"])
    return selected


@pytest.mark.parametrize("transfer", [False, True])
def test_verified_replay_fifo_weighting_and_targets(host_metadata, tmp_path, transfer):
    rng = random.Random(913)
    buffer = trainer.VerifiedTrajectoryReplayBuffer(capacity=13)
    expected = []
    for index in range(80):
        size = rng.randint(4, 137)
        episode = {
            "reward": 1.0,
            "input_ids": list(range(1000 * index, 1000 * index + size)),
            "target_mask": [True, False] + rng.choices([True, False], k=size - 4) + [True, True],
            "tool_calls": rng.randrange(3),
        }
        task = {
            "task_id": f"item:{index}", "prompt_style": rng.randrange(3),
            "rl_track": trainer.RL_V3_TRACKS[index % len(trainer.RL_V3_TRACKS)],
        }
        assert buffer.consider_group(task, [episode])
        expected.append({**episode, **task})
        if len(expected) > 13:
            expected.pop(0)
        assert [row["input_ids"] for row in buffer.state_dict()] == [row["input_ids"] for row in expected]
    saved = json.loads(json.dumps(buffer.state_dict()))
    restored = trainer.VerifiedTrajectoryReplayBuffer(capacity=13)
    restored.load_state_dict(saved, strict=True)
    assert restored.state_dict() == saved
    for broken in (saved + [saved[0]], saved[:-1] + [{**saved[-1], "target_mask": []}]):
        with pytest.raises(ValueError):
            restored.load_state_dict(broken, strict=True)
        assert restored.state_dict() == saved
    holdout = tmp_path / "eval.jsonl"
    holdout.write_text(json.dumps({"task_id": "item:79", "prompt": "held out"}))
    with pytest.raises(ValueError):
        restored.check_eval_disjoint(holdout)
    reference_rng = random.Random(923)
    actual_rng = random.Random(923)
    if transfer:
        expected = [row for row in expected if row["rl_track"] not in ("math_tir", "stem_logic_long")]
    for _ in range(300):
        budget = rng.randint(1, 256)
        chosen = _tickets(expected, budget, reference_rng)
        stats = {}
        options = {"exclude_answer_only": True, "stats": stats} if transfer else {}
        actual = restored.sample_batch(actual_rng, host_metadata, seq_len=budget, **options)
        if transfer:
            assert stats["online_candidates"] == sum(len(r["input_ids"]) <= budget for r in expected)
            assert stats["online_sampled"] == len(chosen)
        if not chosen:
            assert actual is None
            continue
        tokens, lengths, schedule, targets = actual
        positions, answers, sequence = [], [], []
        for row in chosen:
            for offset, token in enumerate(row["input_ids"]):
                # Position zero has no predictor inside this episode, even if masked on.
                if offset and row["target_mask"][offset]:
                    positions.append(len(sequence) - 1)
                    answers.append(token)
                sequence.append(token)
        assert sequence == tokens.tolist()
        assert lengths == [len(row["input_ids"]) for row in chosen]
        assert schedule.loss_subindices.tolist() == positions
        assert targets.tolist() == answers
    assert actual_rng.getstate() == reference_rng.getstate()
    assert restored.state_dict() == saved


def test_packed_turn_targets_logprobs_and_leave_one_out(host_metadata):
    rng = random.Random(3803)
    for _ in range(100):
        rewards = rng.choices([0, 1], k=rng.randint(2, 10))
        episodes = []
        positions, answers, inputs, turns, weights, credits, raw, sampled = ([] for _ in range(8))
        advantages = []
        for i, reward in enumerate(rewards):
            others = [r for j, r in enumerate(rewards) if i != j]
            advantage = reward - sum(others) / len(others)
            advantages.append(advantage)
            ids, mask, logp, logq = [], [], [], []
            counts = []
            for _ in range(rng.randint(1, 6)):
                context = rng.randint(1, 15)
                ids.extend(rng.choices(range(1, 100), k=context))
                mask.extend([False] * context)
                length = rng.randint(1, 12)
                counts.append(length)
                weights.append(length)
                for _ in range(length):
                    token = rng.randrange(101, 200)
                    positions.append(len(inputs) + len(ids) - 1)
                    answers.append(token)
                    turns.append(len(credits))
                    ids.append(token)
                    mask.append(True)
                    logp.append(-rng.random())
                    logq.append(-rng.random())
                credits.append(advantage)
            inputs.extend(ids[:-1])
            raw.extend(logp)
            sampled.extend(logq)
            episodes.append({"input_ids": ids, "target_mask": mask, "turn_token_counts": counts,
                             "has_rollout_logprobs": True, "behavior_logprobs": logp,
                             "sampling_logprobs": logq})
        got, by_turn, signal = compute_turn_credit_advantages(rewards, episodes)
        assert signal == (len(set(rewards)) == 2)
        assert got == pytest.approx(advantages, abs=1e-7)
        batch = trainer._pack_episode_entries(
            list(zip(episodes, by_turn, strict=True)), dev=host_metadata, require_behavior_logprobs=True,
        )
        assert batch["inp"].tolist() == inputs
        assert batch["sup_tgt"].tolist() == answers
        assert batch["schedule"].loss_subindices.tolist() == positions
        assert batch["turn_ids"].tolist() == turns
        assert batch["turn_weights"].tolist() == weights
        assert batch["turn_advs"].tolist() == pytest.approx(credits, abs=1e-7)
        assert batch["old_logprobs"].tolist() == pytest.approx(raw, abs=1e-7)
        assert batch["rollout_logprobs"].tolist() == pytest.approx(raw, abs=1e-7)
        assert batch["sampling_logprobs"].tolist() == pytest.approx(sampled, abs=1e-7)


@pytest.fixture
def tiny_engine():
    class TinyEngine(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(15, 8)
            self.core = SimpleNamespace(embed_tokens=self.embedding)
            self.sweep2_moe = None
            self.gradient_checkpointing = False

        def configure_long_context_chunking(self, enabled):
            pass

        def forward_packed(self, packed, schedule, *, input_ids):
            return self.embedding(input_ids)

    torch.manual_seed(401)
    return TinyEngine()


def test_mis_counts_prompts_once_across_splits_and_epochs(host_metadata, tiny_engine):
    engine = tiny_engine
    optimizer = torch.optim.SGD(engine.parameters(), lr=0.001)
    groups = []
    # One group fully rejected, one with both turns kept, one with one turn kept.
    for drift in ([2, 2, 2], [0, 0, 0], [0, 0, 2]):
        episodes = []
        for i in range(6):
            ids = torch.tensor([1, 2, 3, 4, 5, 6 + i])
            with torch.no_grad():
                scores = engine.embedding(ids[:-1]) @ engine.embedding.weight.T
                logp = scores.log_softmax(-1)[[1, 2, 4], [3, 4, 6 + i]]
            episodes.append({
                "input_ids": ids.tolist(), "target_mask": [False, False, True, True, False, True],
                "turn_token_counts": [2, 1], "has_rollout_logprobs": True,
                "behavior_logprobs": (logp - torch.tensor(drift)).tolist(),
            })
        advantages, turns, _ = compute_turn_credit_advantages([1, 1, 0, 0, 0, 0], episodes)
        groups.append((episodes, advantages, turns))
    for batch in (groups[:1], groups):
        token_counts = []
        _, _, _, updated, metrics = trainer._run_wave_ppo_updates(
            engine, optimizer, batch, dev=host_metadata, sft_replay=None, sft_replay_weight=0,
            cpt_replay=None, cpt_replay_weight=0, eos_id=0, clip_low=None, clip_high=None,
            warp_anchor=None, loss_mode="sapo", dual_clip_c=3, kl_beta=0, kl_target=0,
            ppo_epochs=2, grad_clip_norm=1, max_pack_tokens=10, policy_tokens_by_group=token_counts,
        )
        if len(batch) == 1:
            assert not updated and metrics["effective_groups"] == 0
            assert token_counts == [0]
        else:
            assert updated and metrics["effective_groups"] == 2
            assert token_counts == [0, 18, 12]
            assert metrics["effective_tokens"] == 6 * (3 + 2)
            assert metrics["microbatches"] == 9
            assert metrics["policy_scale"] == pytest.approx(3 / 640)
            assert "weighted_replay_ce" not in metrics


@pytest.mark.parametrize("transfer,include_code", [(False, False), (True, False), (True, True)])
def test_online_filter_and_first_epoch_losses(host_metadata, tiny_engine, monkeypatch, transfer, include_code):
    monkeypatch.setattr(cpt_streams, "build_packed_metadata", trainer.build_packed_metadata)
    optimizer = torch.optim.SGD(tiny_engine.parameters(), lr=0.01)
    recorded_ce = []
    norms = []

    def ce(hidden, targets, weight):
        loss = torch.nn.functional.cross_entropy(hidden @ weight.T, targets)
        recorded_ce.append((targets.tolist(), loss.item()))
        return loss, 0

    def capture_norm(params, max_norm, **kwargs):
        norms.append(torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in params])).item())
        return clip(params, max_norm, **kwargs)

    clip = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", capture_norm)
    monkeypatch.setattr(trainer, "sharded_tied_ce_loss", ce)
    verified = trainer.VerifiedTrajectoryReplayBuffer()
    tracks = ["math_tir", "stem_logic_long"]
    if include_code:
        tracks.append("code_algo")
    episodes = []
    for index, track in enumerate(tracks):
        ep = {
            "input_ids": [1, 2, 3, 4 + index], "target_mask": [False, False, True, True],
            "reward": 1.0, "tool_calls": 1,
        }
        assert verified.consider_group({"task_id": track, "rl_track": track}, [ep])
        episodes.append(ep)
    # Check both ordinary and targeted CE draws under the transfer release.
    sft = (torch.tensor([1, 2]), [2], SimpleNamespace(loss_subindices=[0]), torch.tensor([2]))
    cpt = torch.tensor([1, 7, 0]).numpy()
    targeted = SimpleNamespace(next_pair=lambda dev: (sft, cpt) if include_code else None)
    if transfer:
        targeted.has_transfer = True
    advantages, turns, _ = compute_turn_credit_advantages([1, 0], episodes[:2])
    _, tokens, replay_loss, updated, metrics = trainer._run_wave_ppo_updates(
        tiny_engine, optimizer, [(episodes[:2], advantages, turns)], dev=host_metadata,
        sft_replay=SimpleNamespace(next_batch=lambda dev, seq_len: sft), sft_replay_weight=0.12,
        cpt_replay=SimpleNamespace(next_chunk=lambda: cpt), cpt_replay_weight=0.08,
        targeted_replay=targeted, verified_replay=verified, verified_replay_weight=0.05,
        eos_id=0, clip_low=None, clip_high=None, warp_anchor=None, loss_mode="sapo",
        dual_clip_c=3, kl_beta=0, kl_target=0, ppo_epochs=2, grad_clip_norm=1,
    )
    assert updated and tokens == 4 and metrics["effective_tokens"] == 4
    assert len(verified) == len(tracks)
    assert len(norms) == 2
    assert metrics["first_grad_norm"] == pytest.approx(norms[0])
    assert metrics["grad_norm"] == pytest.approx(norms[1])
    if transfer:
        assert metrics["online_candidates"] == metrics["online_sampled"] == int(include_code)
        if include_code:
            assert recorded_ce[2][0] == [3, 6]
        else:
            assert "online_ce" not in metrics
    else:
        assert "online_candidates" not in metrics and "online_sampled" not in metrics
        assert sorted(recorded_ce[2][0]) == [3, 3, 4, 5]
    assert [targets for targets, _ in recorded_ce[:2]] == [[2], [7, 0]]
    assert len(recorded_ce) == 2 + int(include_code or not transfer)
    assert replay_loss == pytest.approx(sum(loss for _, loss in recorded_ce))
    for key, (_, loss) in zip(("sft_ce", "cpt_ce", "online_ce"), recorded_ce):
        assert metrics[key] == pytest.approx(loss)
    expected = sum(weight * loss for weight, (_, loss) in zip((0.12, 0.08, 0.05), recorded_ce))
    assert metrics["weighted_replay_ce"] == pytest.approx(expected)

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Independent per-episode accounting of the steps used to predict each token."""

from contextlib import closing
import random
from types import SimpleNamespace

import pytest
import torch

from src.rl_v3 import rollout
from src.rl_v3.envs import EpisodeEnvSession, SharedRLToolResources
from tests.test_rl_v3_curriculum import _task
from tests.test_rl_v3_evaluation import _TokenTape


@pytest.mark.parametrize("stats", [True, False])
def test_grouped_prefill_then_sparse_tool_continuations(monkeypatch, stats):
    # Keep the production grouped expansion, observation append and wave scheduler.
    # Only the model, state snapshots and tool execution are simulated.
    prompt_depths = [2, 4, 3]
    engine = torch.nn.Identity()
    engine.sweep2_num_loops = 4
    engine.sweep2_early_stop_eps = 0.025
    engine.core = SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.eye(2)))
    continuing = []

    def states(depths, *, final):
        engine.last_sweep2_token_loops = torch.tensor(depths, dtype=torch.int32)
        engine.last_sweep2_mean_token_loops = sum(depths) / len(depths)
        # Sample either an answer or a tool call. Always answer after a tool call.
        return torch.tensor([[0.0, -1000.0 if final else 0.0]] * len(depths))

    def append(chunks, lengths):
        assert len(continuing) == len(chunks) == len(lengths)
        return states([2 + slot % 3 for slot in continuing], final=True)

    source = SimpleNamespace(
        prefill=lambda prompts: prompts, repeat_interleave=lambda n: None,
        append_tokens=lambda chunks: chunks,
    )
    sweeps = SimpleNamespace(
        prefill=lambda prompts, lengths: states(prompt_depths, final=False),
        repeat_interleave=lambda n: None, append_tokens=append,
    )
    monkeypatch.setattr(rollout, "SourceDecodeCache", lambda *a, **kw: source)
    monkeypatch.setattr(rollout, "SweepDecodeCache", lambda *a, **kw: sweeps)
    monkeypatch.setattr(
        rollout.EngineDecodeCache, "snapshot_slot",
        lambda self, slot: SimpleNamespace(src_len=1, row=slot),
    )
    monkeypatch.setattr(
        rollout.EngineDecodeCache, "restore_snapshots",
        lambda self, snaps: continuing.extend(s.row for s in snaps),
    )
    monkeypatch.setattr(EpisodeEnvSession, "_run_python_in_workspace", lambda *a: ("2", False))
    tool = '<tool_call>{"name":"run_python","code":"print(2)"}</tool_call>'
    tokenizer = SimpleNamespace(
        decode=lambda ids, **kw: tool if ids[0] else "2", encode=lambda text, **kw: [7],
    )
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as pool:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(4133)
            groups = rollout.rollout_multiplexed_wave(
                engine, tokenizer, [_task(str(i)) for i in range(3)], pool,
                prompt_ids=[[8], [9], [10]], group_size=6, max_turns=2,
                max_turn_tokens=1, max_episode_tokens=512, temperature=1.0, top_p=1.0,
                eos_ids=frozenset({0, 1}), dev=torch.device("cpu"),
                collect_sampling_stats=stats, compute_decode_logprobs=stats,
            )
    assert 1 < len(continuing) < 18 and len({slot % 3 for slot in continuing}) > 1
    for task, group in enumerate(groups):
        for draw, episode in enumerate(group):
            slot = task * 6 + draw
            costs = [prompt_depths[task]]
            if slot in continuing:
                costs.append(2 + slot % 3)
            assert episode["turn_token_counts"] == [1] * len(costs)
            assert episode["mean_loops"] == sum(costs) / len(costs)
            assert episode["reward"] == 1.0


class _LoopTape(_TokenTape):
    def __init__(self, tape, depths, initial):
        super().__init__(tape)
        self.depths = depths
        self.engine.sweep2_num_loops = 4
        self.engine.sweep2_early_stop_eps = 0.025
        self.engine.last_sweep2_token_loops = initial
        self.engine.last_sweep2_mean_token_loops = initial.float().mean().item()
        self.sweeps = SimpleNamespace(adaptive_graph_stop=True)

    def step(self, tokens):
        logits = super().step(tokens)
        self.sweeps.step_token_loops = torch.tensor(
            [self.depths[row][self.position] for row in self.active], dtype=torch.int32,
        )
        return logits


def _sample(cache, budgets, *, compact_interval=1, **kwargs):
    telemetry = {}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3902)
        ids, policy, sampling, snaps, mean = rollout._decode_batched_turn(
            cache, cache.logits(), ep_budgets=budgets, stop_ids=frozenset(),
            temperature=0.8, top_p=0.91, top_k=8, compact_interval=compact_interval,
            capture_snapshots=True, telemetry_out=telemetry, **kwargs,
        )
        state = torch.get_rng_state().tolist()
    totals = telemetry.pop("loop_sums")
    return totals, mean, telemetry, (ids, policy, sampling, snaps, state)


def test_random_compacted_turns_against_per_row_sums_and_original_draws():
    rng = random.Random(39883)
    for group in (1, 2, 6):
        for trial in range(16):
            count = group * rng.choice((4, 6, 8))
            tape = [rng.choices(range(16), k=10) for _ in range(count)]
            depths = [rng.choices((2, 3, 4), k=10) for _ in tape]
            first = rng.choices((2, 3, 4), k=count // group) if trial else [2] * (count // group)
            initial = torch.tensor(first, dtype=torch.int32 if trial % 2 else torch.int64)
            budgets = [1 if row % 2 == 0 else rng.randint(2, 10) for row in range(count)]
            cache = _LoopTape(tape, depths, initial)
            totals, mean, telemetry, draws = _sample(cache, budgets, initial_group_size=group)
            assert cache.compactions >= 1
            expected = []
            for row, length in enumerate(budgets):
                total = first[row // group]
                for token in range(1, length):
                    total += depths[row][token]
                expected.append(total)
            assert totals == expected
            assert mean == sum(expected) / sum(budgets)
            assert telemetry["num_all_k2_steps"] == telemetry["graph_skipped_tails"] == 0
            # Replaying without the row map must yield the same probabilities,
            # entropy, tokens, snapshots, graph counters and final RNG state.
            previous, _, old_telemetry, baseline = _sample(_LoopTape(tape, depths, initial), budgets)
            assert draws == baseline and telemetry == old_telemetry
            for row, total in enumerate(previous):
                assert total == expected[row] - first[row // group] + initial.float().mean().item()


def test_only_replayed_steps_contribute_to_graph_skips(monkeypatch):
    # CPU simulation of a graph that writes the next logits into one fixed buffer.
    def capture(cache, tokens):
        output = torch.empty_like(cache.logits())

        def replay():
            output.copy_(cache.step(tokens))

        return SimpleNamespace(replay=replay), output

    monkeypatch.setattr(rollout, "capture_cached_step", capture)
    # Row zero stops after prefill but its K=4 steps still force the whole graph to
    # run its tail. The all-K=2 prefill itself must never count as a skipped tail.
    depths = [[4 if i % 3 else 2 for i in range(70)], *[[2] * 70 for _ in range(3)]]
    for group in (None, 2):
        cache = _LoopTape([[1] * 70 for _ in depths], depths, torch.tensor([2, 2]))
        cache.device = SimpleNamespace(type="cuda")
        cache.sweeps.capacity = 128
        cache.sweeps._maximum_length = 1
        _, _, telemetry, _ = _sample(
            cache, [1, 65, 67, 70], compact_interval=0, initial_group_size=group,
        )
        assert telemetry["graph_captures"] == 1
        assert telemetry["graph_replays"] == 69
        assert telemetry["num_all_k2_steps"] == telemetry["graph_skipped_tails"] == 23


@pytest.mark.parametrize("counts", [
    None, [2, 4], torch.tensor([2]), torch.tensor([[2, 4]]), torch.tensor([2.0, 4.0]),
    torch.empty(2, device="meta", dtype=torch.int32),
])
def test_missing_or_incompatible_depths_preserve_the_previous_mean(counts):
    cache = _TokenTape([[1]] * 4)
    cache.engine.sweep2_num_loops = 4
    cache.engine.sweep2_early_stop_eps = 0.025
    cache.engine.last_sweep2_mean_token_loops = 3.5
    if counts is not None:
        cache.engine.last_sweep2_token_loops = counts
    assert _sample(cache, [1] * 4, initial_group_size=2)[0] == [3.5] * 4


def test_fixed_depth_ignores_stale_counts():
    cache = _TokenTape([[1, 2]] * 4)
    cache.engine.sweep2_num_loops = 4
    cache.engine.sweep2_early_stop_eps = 0.0
    cache.engine.last_sweep2_token_loops = torch.tensor([2, 4])
    assert _sample(cache, [1, 2, 1, 2], initial_group_size=2)[0] == [4, 8, 4, 8]

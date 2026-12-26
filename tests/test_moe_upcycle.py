# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CUDA integration tests for Sparse MoE (`SubstepSwiGLUMoEBank`)."""

from __future__ import annotations

import math
import random
import unittest
from unittest.mock import patch

import torch

from src.omni_decode import CudaGraphGreedyDecode, IncrementalDecodeCache
from src.omni_inference import inference_context, next_token_logits
from src.omni_substep_moe import SubstepSwiGLUMoEBank
from tests.test_omni_decode import LanguageOnlyOmni
from tests.test_omni_long_context import _build_compact_cuda_engine


def _adaptive_engine(device):
    engine = _build_compact_cuda_engine(device, seed=103)
    engine.sweep2_num_loops = 4
    engine.sweep2_early_stop_eps = 0.025
    engine.enable_loop_refinement(max_loops=4)
    engine.enable_loop_specialization(max_loops=4)
    bank = engine.attach_sweep2_moe(num_experts=8, top_k=4, expert_dim=64, seed=41)
    with torch.no_grad():
        for block in bank.blocks:
            block.down_proj.normal_(std=0.03)
    return engine


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for SubstepSwiGLUMoEBank tests")
class SubstepMoeCudaTest(unittest.TestCase):
    def test_adaptive_graph_skips_only_fully_converged_tails(self):
        from src.rl_v3.rollout import EngineDecodeCache, capture_cached_step

        device = torch.device("cuda:0")
        engine = _adaptive_engine(device)
        controller = engine.core.controller
        prompts = [[1, 2, i] for i in range(3, 7)]
        rng = random.Random(20261226)
        cases = [[4] * 4, [3] * 4, [2] * 4, [3, 2, 2, 3], [2, 3, 4, 2], [2] * 4, [3] * 4]
        cases.extend(rng.choices((2, 3, 4), k=4) for _ in range(12))
        # Capture on a fully converged batch. The first replay needs the tail.
        depths = torch.full((4,), 2, dtype=torch.int32, device=device)
        calls = torch.zeros(3, dtype=torch.int32, device=device)
        tokens = torch.arange(4, dtype=torch.long, device=device)

        def controlled_refinement(loop_i, r_in, g_in, c_in, rn, gn, cn):
            # These writes execute on replay, independently of reported loop counts.
            calls[loop_i - 1].add_(1)
            stop = (depths == loop_i + 1)[:, None, None]
            return torch.where(stop, r_in, -r_in), gn, cn

        def reference_refinement(loop_i, r_in, g_in, c_in, rn, gn, cn):
            # Run all four loops without adaptive masking. Pick each row's requested
            # (r, g, c) from its history just before the terminal read.
            r = torch.stack([r_in[i] if k == loop_i + 1 else -r_in[i] for i, k in enumerate(target)])
            history.append((r, gn, cn))
            if loop_i < 3:
                return r, gn, cn
            return tuple(
                torch.stack([history[k - 2][field][i] for i, k in enumerate(target)])
                for field in range(3)
            )

        with inference_context(LanguageOnlyOmni(engine)):
            reference = EngineDecodeCache(engine, max_new_tokens=24)
            self.assertFalse(reference.sweeps.adaptive_graph_stop_k3)
            reference.prefill_grouped(prompts, 1)
            graphs = []
            for enabled, split_k3 in ((False, False), (True, False), (True, True)):
                cache = EngineDecodeCache(
                    engine, max_new_tokens=24, adaptive_graph_stop=enabled, adaptive_graph_stop_k3=split_k3,
                )
                self.assertEqual(cache.sweeps.adaptive_graph_stop, enabled)
                self.assertEqual(cache.sweeps.adaptive_graph_stop_k3, split_k3)
                cache.prefill_grouped(prompts, 1)
                with patch.object(controller, "apply_loop_refinement", controlled_refinement):
                    graph, logits = capture_cached_step(cache, tokens)
                self.assertEqual(cache.sweeps._maximum_length, reference.sweeps._maximum_length)
                torch.testing.assert_close(cache.mutable_tensors(), reference.mutable_tensors(), rtol=0, atol=0)
                graphs.append((enabled, split_k3, cache, graph, logits))

            k3_exits = 0
            for target in cases:
                history = []
                depths.copy_(torch.tensor(target, dtype=depths.dtype, device=device))
                tokens.copy_(torch.tensor(rng.choices(range(1, 256), k=4), device=device))
                with patch.object(engine, "sweep2_early_stop_eps", 0.0), patch.object(
                    controller, "apply_loop_refinement", reference_refinement
                ):
                    expected = reference.step(tokens)
                k3_exits += int(max(target) == 3)
                for enabled, split_k3, cache, graph, logits in graphs:
                    with self.subTest(depths=target, adaptive_graph_stop=enabled, split_k3=split_k3):
                        calls.zero_()
                        graph.replay()
                        cache.sweeps._maximum_length += 1
                        run_k3 = not enabled or max(target) > 2
                        run_k4 = run_k3 and (not split_k3 or max(target) == 4)
                        self.assertEqual(calls.tolist(), [1, int(run_k3), int(run_k4)])
                        self.assertEqual(getattr(graph, "graph_skipped_k4", 0), k3_exits if split_k3 else 0)
                        self.assertEqual(cache.sweeps.step_token_loops.tolist(), target)
                        torch.testing.assert_close(logits, expected, rtol=0, atol=0)

            used = reference.sweeps._maximum_length
            for _, _, cache, _, _ in graphs:
                torch.testing.assert_close(cache.mutable_tensors(), reference.mutable_tensors(), rtol=0, atol=0)
                for actual, expected in zip(
                    cache.sweeps.keys + cache.sweeps.values,
                    reference.sweeps.keys + reference.sweeps.values,
                    strict=True,
                ):
                    torch.testing.assert_close(actual[:, :used], expected[:, :used], rtol=0, atol=0)
            chunks = [[17, 18], [19], [20, 21, 22], [23, 24]]
            expected = reference.append_tokens(chunks)
            next_expected = reference.step(expected.argmax(-1))
            for _, _, cache, _, _ in graphs:
                actual = cache.append_tokens(chunks)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(cache.step(actual.argmax(-1)), next_expected, rtol=0, atol=0)

    def test_adaptive_rollout_graph_preserves_samples_and_continuations(self):
        from src.rl_v3 import rollout

        device = torch.device("cuda:0")
        engine = _adaptive_engine(device)
        omni = LanguageOnlyOmni(engine)
        prompts = [[1, 2, 3], [12, 13, 14, 15]]

        # Four noncontiguous survivors force a second capture at step 16.
        budgets = [7, 88, 13, 86, 85, 10, 87, 14]

        def generate(use_graph, adaptive_graph_stop=False, *, split_k3=False, sampling_stats=True):
            torch.manual_seed(642)
            cache = rollout.EngineDecodeCache(
                engine, max_new_tokens=100, adaptive_graph_stop=adaptive_graph_stop, adaptive_graph_stop_k3=split_k3,
            )
            self.assertEqual(cache.sweeps.adaptive_graph_stop, adaptive_graph_stop)
            initial = cache.prefill_grouped(prompts, 4)
            telemetry = {}
            trace = []
            draw = rollout.sample_tokens_with_logprobs

            def observed_draw(logits, **kwargs):
                # Count every physical row, including completed episodes awaiting compaction.
                counts = getattr(cache.sweeps, "step_token_loops", None)
                trace.append(None if counts is None else counts.tolist())
                return draw(logits, **kwargs)

            with patch.object(rollout, "sample_tokens_with_logprobs", observed_draw):
                ids, lp, q, snaps, loops = rollout._decode_batched_turn(
                    cache, initial, ep_budgets=budgets, initial_group_size=4,
                    stop_ids=frozenset(), temperature=1.0, top_p=1.0, top_k=0,
                    capture_snapshots=True, use_cuda_graph=use_graph, telemetry_out=telemetry,
                    compute_logprobs=sampling_stats, collect_sampling_stats=sampling_stats,
                )
            self.assertEqual(list(map(len, ids)), budgets)
            self.assertEqual(telemetry["graph_captures"], 2 if use_graph else 0)
            self.assertEqual(telemetry["graph_replays"], max(budgets) - 1 if use_graph else 0)
            self.assertEqual(list(map(len, trace[1:])), [8] * 15 + [4] * (max(budgets) - 16))
            depths = [max(row) for row in trace[1:]] if use_graph else []
            self.assertEqual(telemetry["num_all_k2_steps"], depths.count(2))
            self.assertEqual(telemetry["graph_skipped_tails"], depths.count(2) if adaptive_graph_stop else 0)
            self.assertEqual(telemetry["graph_skipped_k4"], depths.count(3) if split_k3 else 0)
            setup = telemetry["graph_setup_s"]
            self.assertTrue(math.isfinite(setup))
            if use_graph:
                self.assertGreater(setup, 0.0)
            else:
                self.assertEqual(setup, 0.0)
            stats = (telemetry["entropies"], telemetry["truncated"], telemetry["loop_sums"], trace[1:])
            rng = torch.get_rng_state().tolist(), torch.cuda.get_rng_state(device).tolist()
            cache.restore_snapshots(snaps)
            after = cache.append_tokens([[seq[-1], 19] for seq in ids])
            return ids, lp, q, loops, stats, rng, after.cpu()

        def private_bytes():
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            return sum(
                value for key, value in torch.cuda.memory_stats(device).items()
                if key.startswith("reserved_bytes_by_private_pools.") and key.endswith(".all.current")
            )

        with inference_context(omni):
            eager = generate(False)
            initial_private = private_bytes()
            for enabled, split_k3 in ((False, False), (True, False), (True, True)):
                with self.subTest(adaptive_graph_stop=enabled, split_k3=split_k3):
                    captured = generate(True, adaptive_graph_stop=enabled, split_k3=split_k3)
                    self.assertEqual(eager[:-1], captured[:-1])
                    torch.testing.assert_close(eager[-1], captured[-1], rtol=0, atol=0)
                    self.assertLessEqual(private_bytes(), initial_private)

                    # Fixed evaluation draws the same tokens and omits probability reductions.
                    evaluation = generate(True, adaptive_graph_stop=enabled, split_k3=split_k3, sampling_stats=False)
                    self.assertEqual(evaluation[0], eager[0])
                    self.assertEqual(evaluation[1], evaluation[2])
                    self.assertFalse(any(value for row in evaluation[1] for value in row))
                    self.assertFalse(any(evaluation[4][0]))
                    self.assertEqual(evaluation[3], eager[3])
                    self.assertEqual(evaluation[4][1:], eager[4][1:])
                    self.assertEqual(evaluation[5], eager[5])
                    torch.testing.assert_close(evaluation[-1], eager[-1], rtol=0, atol=0)
                    self.assertLessEqual(private_bytes(), initial_private)

    def test_zero_init_identity_wakeup_and_incremental_decode_parity(self):
        device = torch.device("cuda:0")
        engine = _build_compact_cuda_engine(device, seed=20261208)
        omni = LanguageOnlyOmni(engine)
        prompts = [list(range(1, 20)), list(range(30, 44))]

        with inference_context(omni):
            dense_logits = next_token_logits(omni, prompts, logits_dtype="fp32")

        bank: SubstepSwiGLUMoEBank = engine.attach_sweep2_moe(
            num_experts=8, top_k=2, expert_dim=64, route_scale=2.0, bias_lr=1e-2, seed=20261208
        )
        # Zero-init down_proj preserves exact functional equivalence at step 0
        with inference_context(omni):
            zero_moe_logits = next_token_logits(omni, prompts, logits_dtype="fp32")
        torch.testing.assert_close(zero_moe_logits, dense_logits, rtol=0.0, atol=0.0)

        # Wake up experts with non-zero down_proj and well-separated bias margin, then verify decode parity
        with torch.no_grad():
            margin = torch.linspace(-1.5, 1.5, bank.num_experts, device=device)
            for blk in bank.blocks:
                blk.substep_bias.copy_(margin.unsqueeze(0).expand_as(blk.substep_bias))
                blk.down_proj.normal_(mean=0.0, std=0.03)

        with inference_context(omni):
            cache = IncrementalDecodeCache(omni, max_new_tokens=8, logits_dtype="fp32", fused_norms=True)
            graph_cache = IncrementalDecodeCache(omni, max_new_tokens=8, logits_dtype="fp32", fused_norms=True)
            seqs = [list(p) for p in prompts]
            prefill_logits = cache.prefill(seqs)
            graph_cache.prefill(seqs)
            ref_prefill = next_token_logits(omni, seqs, logits_dtype="fp32")
            torch.testing.assert_close(prefill_logits, ref_prefill, rtol=0.05, atol=0.05)

            toks = torch.tensor([55, 66], dtype=torch.long, device=device)
            graph = CudaGraphGreedyDecode(graph_cache, toks)
            for s, t in zip(seqs, [55, 66], strict=True):
                s.append(t)
            eager_step = cache.step(toks)
            graph_top1 = graph.step(toks)
            ref_step = next_token_logits(omni, seqs, logits_dtype="fp32")
            torch.testing.assert_close(eager_step, ref_step, rtol=0.05, atol=0.05)
            torch.testing.assert_close(graph_top1, eager_step.argmax(-1), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

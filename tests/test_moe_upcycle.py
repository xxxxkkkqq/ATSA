# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CUDA integration tests for Sparse MoE (`SubstepSwiGLUMoEBank`)."""

from __future__ import annotations

import unittest

import torch

from src.omni_decode import CudaGraphGreedyDecode, IncrementalDecodeCache
from src.omni_inference import inference_context, next_token_logits
from src.omni_substep_moe import SubstepSwiGLUMoEBank
from tests.test_omni_decode import LanguageOnlyOmni
from tests.test_omni_long_context import _build_compact_cuda_engine


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for SubstepSwiGLUMoEBank tests")
class SubstepMoeCudaTest(unittest.TestCase):
    def test_adaptive_rollout_graph_preserves_samples_and_continuations(self):
        from src.rl_v3.rollout import EngineDecodeCache, _decode_batched_turn

        device = torch.device("cuda:0")
        engine = _build_compact_cuda_engine(device, seed=103)
        engine.sweep2_num_loops = 4
        engine.sweep2_early_stop_eps = 0.025
        bank = engine.attach_sweep2_moe(num_experts=8, top_k=4, expert_dim=64, seed=41)
        omni = LanguageOnlyOmni(engine)
        prompts = [[1, 2, 3], [12, 13, 14, 15]]

        def generate(use_graph):
            torch.manual_seed(642)
            cache = EngineDecodeCache(engine, max_new_tokens=100)
            initial = cache.prefill_grouped(prompts, 4)
            telemetry = {}
            ids, lp, q, snaps, loops = _decode_batched_turn(
                cache, initial, ep_budgets=[7, 10, 13, 14, 85, 86, 87, 88],
                stop_ids=frozenset(), temperature=1.0, top_p=1.0, top_k=0,
                capture_snapshots=True, use_cuda_graph=use_graph, telemetry_out=telemetry,
            )
            cache.restore_snapshots(snaps)
            after = cache.append_tokens([[seq[-1], 19] for seq in ids])
            return ids, lp, q, loops, telemetry, after

        with inference_context(omni):
            for block in bank.blocks:
                block.down_proj.normal_(std=0.03)
            eager = generate(False)
            captured = generate(True)
        self.assertEqual(eager[:-1], captured[:-1])
        torch.testing.assert_close(eager[-1], captured[-1], rtol=0, atol=0)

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

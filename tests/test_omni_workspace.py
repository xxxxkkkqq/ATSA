# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CUDA equivalence checks for pure W=1 Sweep-2 chunking, on-the-fly archive KV, and Substep MoE."""

from __future__ import annotations

from contextlib import ExitStack
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from src import omni_core
from src.omni_core import HIDDEN, build_packed_metadata, build_sweep2_schedule
from tests.test_omni_long_context import _build_compact_cuda_engine


@unittest.skipUnless(torch.cuda.is_available(), "workspace equivalence requires CUDA")
class OmniWorkspaceCudaTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        if not torch.cuda.is_bf16_supported():
            self.skipTest("selected CUDA device does not support BF16")
        if torch.cuda.mem_get_info(self.device)[0] < 1024**3:
            self.skipTest("less than 1 GiB free on GPU")
        self.engine = _build_compact_cuda_engine(self.device, seed=20261207)
        self.lengths = [32, 40, 24]
        self.packed = build_packed_metadata(self.lengths, self.device)
        mask = torch.zeros(sum(self.lengths), dtype=torch.bool, device=self.device)
        mask[12:28] = True
        mask[44:68] = True
        mask[84:96] = True
        self.schedule = build_sweep2_schedule(self.packed, mask, coalesce_gap=1)
        self.token_ids = torch.randint(
            0, 256, (sum(self.lengths),), dtype=torch.long, device=self.device
        )
        self.cotangent = torch.randn(
            (self.schedule.active_indices.numel(), HIDDEN),
            dtype=torch.bfloat16,
            device=self.device,
        ) / 32.0

    def tearDown(self):
        if hasattr(self, "engine"):
            del self.engine
        torch.cuda.empty_cache()

    def _small_groups(self, *, on_the_fly: bool = False):
        stack = ExitStack()
        stack.enter_context(mock.patch.object(omni_core, "SWEEP2_ACTIVE_CHUNK", 16))
        stack.enter_context(mock.patch.object(omni_core, "SWEEP2_TOKEN_CHUNK", 16))
        stack.enter_context(mock.patch.object(omni_core, "SWEEP2_K_CHUNK", 80))
        stack.enter_context(
            mock.patch.object(
                omni_core,
                "ON_THE_FLY_KV_THRESHOLD",
                16 if on_the_fly else 65536,
            )
        )
        return stack

    def _configure(self, *, chunked: bool):
        self.engine.sweep2_workspaces = 1
        self.engine.configure_long_context_chunking(
            chunked,
            source_checkpoint_group=4,
            sweep1_token_chunk=128,
            memory_scan_chunk=17,
        )

    def _forward_backward(self):
        self.engine.train()
        self.engine.zero_grad(set_to_none=True)
        hidden = self.engine.forward_packed(
            self.packed, self.schedule, input_ids=self.token_ids
        )
        objective = (hidden.float() * self.cotangent.float()).sum()
        objective.backward()
        gradients = {
            name: None if param.grad is None else param.grad.detach().float().cpu()
            for name, param in self.engine.named_parameters()
        }
        return hidden.detach().float().cpu(), gradients

    def _assert_gradients_close(self, expected, actual):
        self.assertEqual(set(expected), set(actual))
        for name, reference in expected.items():
            received = actual[name]
            if reference is None and received is None:
                continue
            if reference is None:
                self.assertEqual(float(received.abs().max()), 0.0, name)
                continue
            if received is None:
                self.assertEqual(float(reference.abs().max()), 0.0, name)
                continue
            self.assertTrue(bool(torch.isfinite(received).all()), name)
            reference_norm = float(reference.norm())
            if reference_norm < 1e-6:
                torch.testing.assert_close(received, reference, rtol=0.1, atol=1e-6, msg=name)
                continue
            cosine = float(F.cosine_similarity(received.flatten(), reference.flatten(), dim=0))
            relative_l2 = float((received - reference).norm()) / reference_norm
            self.assertGreater(cosine, 0.995, f"{name}: gradient cosine={cosine}")
            self.assertLess(relative_l2, 0.10, f"{name}: relative gradient L2={relative_l2}")

    def _assert_forward_close(self, expected, actual):
        torch.testing.assert_close(actual, expected, rtol=3e-2, atol=6e-2)
        cosine = float(F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0))
        self.assertGreater(cosine, 0.9995, f"forward cosine={cosine}")

    def test_single_workspace_streamed_forward_and_backward_match_across_groups(self):
        self.assertEqual(self.engine.sweep2_workspaces, 1)
        self._configure(chunked=False)
        with self._small_groups():
            output_ref, gradients_ref = self._forward_backward()
            self._configure(chunked=True)
            groups = self.engine._build_sweep2_group_specs(self.schedule, self.device)
            self.assertGreater(len(groups), 1)
            output, gradients = self._forward_backward()

        self._assert_forward_close(output_ref, output)
        self._assert_gradients_close(gradients_ref, gradients)
        for name in ("core.controller.proposal.weight", "core.controller.return_message.weight"):
            gradient = gradients[name]
            self.assertTrue(gradient is None or int(torch.count_nonzero(gradient)) == 0, name)

    def test_on_the_fly_archive_multiple_groups_preserves_gradients(self):
        self._configure(chunked=False)
        with self._small_groups():
            output_ref, gradients_ref = self._forward_backward()
        self._configure(chunked=True)
        with self._small_groups(on_the_fly=True):
            self.assertLess(omni_core.ON_THE_FLY_KV_THRESHOLD, self.token_ids.numel())
            self.assertGreater(
                len(self.engine._build_sweep2_group_specs(self.schedule, self.device)), 1
            )
            output, gradients = self._forward_backward()
        self._assert_forward_close(output_ref, output)
        self._assert_gradients_close(gradients_ref, gradients)

    def test_attached_substep_moe_chunked_and_on_the_fly_equivalence(self):
        bank = self.engine.attach_sweep2_moe(
            num_experts=8, top_k=2, expert_dim=64, route_scale=1.5, seed=20261208
        )
        with torch.no_grad():
            margin = torch.arange(8, device=self.device, dtype=torch.float32) * 1.5
            for b_i, blk in enumerate(bank.blocks):
                blk.down_proj.normal_(mean=0.0, std=0.02)
                for s_i in range(blk.substep_bias.shape[0]):
                    blk.substep_bias[s_i].copy_(
                        torch.roll(margin, shifts=(b_i * 2 + s_i)).to(blk.substep_bias.dtype)
                    )
        self._configure(chunked=False)
        with self._small_groups():
            output_ref, gradients_ref = self._forward_backward()
        self.engine.configure_long_context_chunking(
            True,
            source_checkpoint_group=4,
            sweep1_token_chunk=128,
            memory_scan_chunk=128,
        )
        with self._small_groups(on_the_fly=True):
            output, gradients = self._forward_backward()
        self._assert_forward_close(output_ref, output)
        self._assert_gradients_close(gradients_ref, gradients)

    def test_k_tiled_archive_attention_multi_tile_forward_and_backward(self):
        from src.core.sweep1 import ArchiveKVWorkspace, archive_tiled_attn

        ev = torch.randn(sum(self.lengths), HIDDEN, device=self.device, dtype=torch.bfloat16)
        q = torch.randn(28, 8, 256, device=self.device, dtype=torch.bfloat16)
        cot = torch.randn(28, 8, 256, device=self.device, dtype=torch.bfloat16) / 16.0
        kv_ranges = ((0, 28), (32, 60))
        cq = torch.tensor([0, 16, 28], device=self.device, dtype=torch.int32)
        ck = torch.tensor([0, 28, 56], device=self.device, dtype=torch.int32)

        ws_single = ArchiveKVWorkspace(self.engine, ev, self.packed.positions, need_kv=True)
        ws_single.k_tile = 65536
        q_single = q.clone().requires_grad_(True)
        o_single = archive_tiled_attn(q_single, ws_single, 0, kv_ranges, cq, ck, 16, 28)
        (o_single.float() * cot.float()).sum().backward()
        gev_single = torch.zeros_like(ev)
        self.engine._backward_archive_kv(
            ev, self.packed.positions, ws_single.grad_ka_list, ws_single.grad_va_list, gev_single
        )

        ws_tiled = ArchiveKVWorkspace(self.engine, ev, self.packed.positions, need_kv=True)
        ws_tiled.k_tile = 10
        q_tiled = q.clone().requires_grad_(True)
        o_tiled = archive_tiled_attn(q_tiled, ws_tiled, 0, kv_ranges, cq, ck, 16, 28)
        (o_tiled.float() * cot.float()).sum().backward()
        gev_tiled = torch.zeros_like(ev)
        self.engine._backward_archive_kv(
            ev, self.packed.positions, ws_tiled.grad_ka_list, ws_tiled.grad_va_list, gev_tiled
        )

        torch.testing.assert_close(o_tiled.float(), o_single.float(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(q_tiled.grad.float(), q_single.grad.float(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(gev_tiled.float(), gev_single.float(), rtol=2e-2, atol=2e-2)

        self._configure(chunked=False)
        with self._small_groups():
            output_ref, gradients_ref = self._forward_backward()
        self.engine.configure_long_context_chunking(
            True,
            source_checkpoint_group=4,
            sweep1_token_chunk=16,
            memory_scan_chunk=17,
        )
        with self._small_groups(on_the_fly=True), mock.patch.object(omni_core, "ARCHIVE_K_TILE", 16):
            output_otf, gradients_otf = self._forward_backward()
        with self._small_groups(on_the_fly=False), mock.patch.object(omni_core, "ARCHIVE_K_TILE", 16):
            output_cached, gradients_cached = self._forward_backward()
        torch.testing.assert_close(output_otf, output_cached, rtol=0.0, atol=0.0)
        torch.testing.assert_close(output_otf, output_ref, rtol=3e-2, atol=9e-2)
        self.assertGreater(
            float(F.cosine_similarity(output_otf.flatten(), output_ref.flatten(), dim=0)),
            0.9995,
        )
        self._assert_gradients_close(gradients_ref, gradients_otf)
        self._assert_gradients_close(gradients_ref, gradients_cached)


if __name__ == "__main__":
    unittest.main()

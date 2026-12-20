"""CUDA checks for pure single-root (W=1) Controller decode fusions and their BF16 boundaries."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F


class OmniSweepKernelsHostTest(unittest.TestCase):
    def test_cpu_controller_states_are_rejected(self):
        from src.omni_decode_sweep_kernels import local_attention_mix_gate, query_norm

        states = torch.ones((2, 1, 1024), dtype=torch.bfloat16)
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "CUDA"):
            query_norm(states, states, states[0, 0])
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "CUDA"):
            local_attention_mix_gate(states, states, states, states, states, states)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class OmniSweepKernelsCudaTest(unittest.TestCase):
    def setUp(self):
        from src.omni_core import Controller

        self.device = torch.device("cuda:0")
        torch.manual_seed(8123)
        self.controller = Controller().to(self.device)
        with torch.no_grad():
            for value in self.controller.parameters():
                value.normal_(0, 0.03)

    def _states(self):
        r = torch.randn((2, 1, 2048), device=self.device, dtype=torch.bfloat16)[..., :1024]
        g = torch.randn_like(r)
        c = torch.randn((2, 1, 2, 1024), device=self.device, dtype=torch.bfloat16)
        return r, g, c

    def _assert_close(self, actual, expected, *, atol=0.004):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(bool(torch.isfinite(actual).all()))
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=atol)

    @torch.no_grad()
    def test_query_norm_preserves_bf16_scaled_goal_and_mix_rms(self):
        from src.omni_core import DonorNorm, rms
        from src.omni_decode_sweep_kernels import query_norm

        r, g, _ = self._states()
        norm = DonorNorm(1024).to(self.device)
        norm.weight.normal_(0, 0.05)
        expected_input = r + 0.1 * g
        query, mix = query_norm(r, g, norm.weight)
        self._assert_close(query, norm(expected_input))
        self.assertEqual(mix.dtype, torch.float32)
        self._assert_close(mix, rms(expected_input).float())
        unrounded = rms(r.float() + 0.1 * g.float()).to(torch.bfloat16)
        self.assertFalse(torch.equal(rms(expected_input), unrounded))

    @torch.no_grad()
    def test_mix_gate_keeps_both_bf16_rounding_points(self):
        from src.omni_decode_sweep_kernels import mix_gate

        shape = (2, 1, 8, 256)
        temporal = torch.randn(shape, device=self.device, dtype=torch.bfloat16)
        local = torch.randn_like(temporal)
        gate = torch.randn((2, 1, 8, 512), device=self.device, dtype=torch.bfloat16)[..., :256]
        logits = torch.randn(shape[:-1], device=self.device, dtype=torch.float32)
        eta = 1e-4 + (1 - 2e-4) * logits.sigmoid()
        mixed = ((1 - eta[..., None]) * temporal.float() + eta[..., None] * local.float()).to(torch.bfloat16)
        expected = mixed * gate.sigmoid()
        actual = mix_gate(logits, temporal, local, gate)
        self._assert_close(actual, expected)
        delayed = ((1 - eta[..., None]) * temporal.float() + eta[..., None] * local.float()) * gate.float().sigmoid()
        self.assertFalse(torch.equal(expected, delayed.to(expected.dtype)))

    @torch.no_grad()
    def test_fused_local_attention_matches_fp32_gqa_with_strides_and_bf16_local_output(self):
        from src.omni_core import _local_gqa_attention
        from src.omni_decode_sweep_kernels import local_attention_mix_gate

        batch, bank = 2, 4
        shape = (batch, 1, 8, 256)
        q, temporal, gate = [
            torch.randn((*shape[:-1], 512), device=self.device, dtype=torch.bfloat16)[..., :256]
            for _ in range(3)
        ]
        key, value = [
            torch.randn((batch, 1, bank, 2, 512), device=self.device, dtype=torch.bfloat16)[..., :256]
            for _ in range(2)
        ]
        logits = torch.randn(shape[:-1], device=self.device, dtype=torch.float32)
        local = _local_gqa_attention(
            q.reshape(batch, 8, 1, 256),
            key.reshape(batch, bank, 2, 256),
            value.reshape(batch, bank, 2, 256),
            None,
        ).reshape(shape)
        eta = 1e-4 + (1 - 2e-4) * logits.sigmoid()
        mixed = ((1 - eta[..., None]) * temporal.float() + eta[..., None] * local.float()).to(torch.bfloat16)
        expected = mixed * gate.sigmoid()
        actual = local_attention_mix_gate(logits, temporal, gate, q, key, value)
        self._assert_close(actual, expected)
        self.assertTrue(actual.is_contiguous())

        qf = q.float().reshape(batch, 2, 4, 256)
        kf = key.float().reshape(batch, bank, 2, 256).permute(0, 2, 3, 1)
        vf = value.float().reshape(batch, bank, 2, 256).permute(0, 2, 1, 3)
        scores = torch.matmul(qf, kf) * (1 / 16)
        unrounded_local = torch.matmul(scores.softmax(-1), vf).reshape(shape)
        delayed = ((1 - eta[..., None]) * temporal.float()
                   + eta[..., None] * unrounded_local).to(torch.bfloat16) * gate.sigmoid()
        self.assertFalse(torch.equal(delayed, expected))

    @torch.no_grad()
    def test_fused_local_attention_respects_kv_head_groups_and_cuda_graph_replay(self):
        from src.omni_decode_sweep_kernels import local_attention_mix_gate

        q = torch.zeros((2, 1, 8, 256), device=self.device, dtype=torch.bfloat16)
        key = torch.zeros((2, 1, 4, 2, 256), device=self.device, dtype=torch.bfloat16)
        value = torch.zeros_like(key)
        value[..., 0, :] = 2.0
        value[..., 1, :] = -3.0
        logits = torch.zeros((2, 1, 8), device=self.device, dtype=torch.float32)
        temporal = torch.zeros_like(q)
        gate = torch.zeros_like(q)
        expected = local_attention_mix_gate(logits, temporal, gate, q, key, value)
        torch.testing.assert_close(expected[:, :, :4], torch.full_like(expected[:, :, :4], 0.5), rtol=0, atol=0)
        torch.testing.assert_close(expected[:, :, 4:], torch.full_like(expected[:, :, 4:], -0.75), rtol=0, atol=0)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            local_attention_mix_gate(logits, temporal, gate, q, key, value)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = local_attention_mix_gate(logits, temporal, gate, q, key, value)
        pointer = captured.data_ptr()
        q.normal_()
        key.normal_()
        value.normal_()
        graph.replay()
        reference = local_attention_mix_gate(logits, temporal, gate, q, key, value)
        torch.testing.assert_close(captured, reference, rtol=0, atol=0)
        self.assertEqual(captured.data_ptr(), pointer)

    @torch.no_grad()
    def test_goal_scratch_and_local_bank_updates_follow_single_root_controller(self):
        from src.omni_core import DonorNorm
        from src.omni_decode_sweep_kernels import goal_finish, local_bank_norm, norm_gate, scratch_finish

        ctrl = self.controller
        r, g, c = self._states()
        _, _, gamma, normalized_r = norm_gate(
            r, g, ctrl.goal_gate_weight, ctrl.goal_gate_bias, normalize_r=True
        )
        actual_goal = goal_finish(ctrl.goal(normalized_r), ctrl.role[0], g, gamma)
        expected_goal = ctrl.update_goals_root(r, g)
        self._assert_close(actual_goal, expected_goal)

        z, z_float, rho, _ = norm_gate(r, g, ctrl.strength_weight, ctrl.strength_bias)
        self.assertEqual(z.dtype, torch.bfloat16)
        self.assertEqual(z_float.dtype, torch.float32)
        torch.testing.assert_close(z_float, z.float(), rtol=0, atol=0)
        logits = F.linear(z_float, ctrl.address.weight.float(), ctrl.address.bias.float())
        actual_scratch = scratch_finish(logits, ctrl.payload(z), rho, c)
        self._assert_close(actual_scratch, ctrl.write_scratch(r, g, c))

        bank = ctrl.local_bank_root(r, g, c)
        norm = DonorNorm(1024).to(self.device)
        norm.weight.normal_(0, 0.05)
        actual_bank = local_bank_norm(r, g, c, ctrl.slot, norm.weight)
        self._assert_close(actual_bank, norm(bank))

    @torch.no_grad()
    def test_graph_replay_has_stable_outputs_and_does_not_mutate_controller(self):
        from src.omni_decode_sweep_kernels import goal_finish, norm_gate, query_norm

        ctrl = self.controller
        r, g, _ = self._states()
        state = {name: value.clone() for name, value in ctrl.state_dict().items()}

        def run():
            query, mix = query_norm(r, g, ctrl.role[0])
            _, _, gamma, normalized_r = norm_gate(
                r, g, ctrl.goal_gate_weight, ctrl.goal_gate_bias, normalize_r=True
            )
            goal = goal_finish(ctrl.goal(normalized_r), ctrl.role[0], g, gamma)
            return query, mix, goal

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = run()
        pointers = [value.data_ptr() for value in outputs]
        for _ in range(2):
            r.normal_()
            g.normal_()
            graph.replay()
            expected = run()
            for actual, reference in zip(outputs, expected, strict=True):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        self.assertEqual(pointers, [value.data_ptr() for value in outputs])
        for name, value in ctrl.state_dict().items():
            torch.testing.assert_close(value, state[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

"""Numerical and state-ownership checks for optional one-token Source kernels."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F


class OmniDecodeSourceKernelsHostTest(unittest.TestCase):
    def test_cpu_inputs_are_rejected_without_fallback(self):
        from src.omni_decode_source_kernels import prepare_gdn_step, recurrent_gdn_step_inplace

        with torch.no_grad(), self.assertRaisesRegex(ValueError, "CUDA"):
            prepare_gdn_step(torch.zeros((1, 6144), dtype=torch.bfloat16),
                             torch.zeros((1, 16), dtype=torch.bfloat16),
                             torch.zeros((1, 16), dtype=torch.bfloat16),
                             torch.zeros(16, dtype=torch.bfloat16), torch.ones(16))
        q = torch.zeros((1, 1, 16, 128), dtype=torch.bfloat16)
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "CUDA"):
            recurrent_gdn_step_inplace(q, q, q, torch.zeros((1, 1, 16)),
                                       torch.zeros((1, 1, 16), dtype=torch.bfloat16),
                                       torch.zeros((1, 16, 128, 128)))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class OmniDecodeSourceKernelsCudaTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        torch.manual_seed(3761)

    @staticmethod
    def _bf16_ulps(actual, expected):
        def ordered(x):
            bits = x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
            magnitude = bits & 0x7FFF
            return torch.where((bits & 0x8000) != 0, 0x8000 - magnitude, 0x8000 + magnitude)

        return (ordered(actual) - ordered(expected)).abs()

    @torch.no_grad()
    def test_preparation_retains_bf16_normalization_beta_and_strided_projection_layouts(self):
        from fla.modules.l2norm import l2norm_fwd
        from src.omni_decode_source_kernels import prepare_gdn_step

        for batch in (1, 4, 16):
            with self.subTest(batch=batch):
                convolved = torch.randn((batch, 6144 + 16), device=self.device,
                                        dtype=torch.bfloat16)[:, :6144]
                convolved[0, :128].zero_()
                projections = torch.randn((batch, 8224), device=self.device, dtype=torch.bfloat16)
                beta_logits, decay_logits = projections[:, -32:-16], projections[:, -16:]
                # Include saturated and threshold-crossing cases in addition to
                # ordinary learned values. Projection views are not contiguous.
                beta_logits[0] = torch.linspace(-80, 80, 16, device=self.device).to(torch.bfloat16)
                decay_logits[0] = torch.tensor(
                    [-80, -32, -21, -20, -1, -0.01, 0, 0.01, 1, 19.875, 20, 20.125, 21, 32, 64, 80],
                    device=self.device, dtype=torch.bfloat16,
                )
                bias = torch.randn(16, device=self.device, dtype=torch.bfloat16)
                scale = -torch.randn(16, device=self.device, dtype=torch.float32).exp()
                originals = [value.clone() for value in (convolved, beta_logits, decay_logits, bias, scale)]
                q0, k0, v0 = (part.reshape(batch, 1, 16, 128) for part in convolved.chunk(3, -1))
                q0, _ = l2norm_fwd(q0.contiguous())
                k0, _ = l2norm_fwd(k0.contiguous())
                beta0 = beta_logits.sigmoid().unsqueeze(1)
                decay0 = (scale * F.softplus(decay_logits.float() + bias)).unsqueeze(1)
                q, k, v, beta, decay = prepare_gdn_step(convolved, beta_logits, decay_logits, bias, scale)
                self.assertTrue(all(value.is_contiguous() for value in (q, k, v, beta, decay)))
                for actual, expected in ((q, q0), (k, k0), (beta, beta0)):
                    self.assertEqual(actual.dtype, torch.bfloat16)
                    self.assertLessEqual(int(self._bf16_ulps(actual, expected).max()), 1)
                torch.testing.assert_close(v, v0, rtol=0, atol=0)
                torch.testing.assert_close(decay, decay0, rtol=3e-6, atol=1e-7)
                for value, before in zip((convolved, beta_logits, decay_logits, bias, scale), originals, strict=True):
                    torch.testing.assert_close(value, before, rtol=0, atol=0)

    @torch.no_grad()
    def test_inplace_recurrence_matches_the_identical_fla_kernel_and_preserves_state_pointer(self):
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
        from src.omni_decode_source_kernels import recurrent_gdn_step_inplace

        for batch in (1, 4, 16):
            with self.subTest(batch=batch):
                q = torch.randn((batch, 1, 16, 128), device=self.device, dtype=torch.bfloat16) * 0.1
                k = torch.randn_like(q) * 0.1
                v = torch.randn_like(q)
                beta = torch.rand((batch, 1, 16), device=self.device, dtype=torch.bfloat16)
                decay = -torch.rand((batch, 1, 16), device=self.device, dtype=torch.float32)
                state = torch.randn((batch, 16, 128, 128), device=self.device, dtype=torch.float32) * 0.01
                pointer = state.data_ptr()
                before = [value.clone() for value in (q, k, v, beta, decay)]
                for _ in range(3):
                    expected, final = fused_recurrent_gated_delta_rule(
                        q, k, v, g=decay, beta=beta, initial_state=state.clone(),
                        output_final_state=True, use_qk_l2norm_in_kernel=False,
                    )
                    actual = recurrent_gdn_step_inplace(q, k, v, decay, beta, state)
                    self.assertEqual(state.data_ptr(), pointer)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(state, final, rtol=0, atol=0)
                for value, original in zip((q, k, v, beta, decay), before, strict=True):
                    torch.testing.assert_close(value, original, rtol=0, atol=0)

    @torch.no_grad()
    def test_preparation_and_inplace_state_survive_cuda_graph_replay(self):
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
        from src.omni_decode_source_kernels import prepare_gdn_step, recurrent_gdn_step_inplace

        batch = 4
        convolved = torch.randn((batch, 6144), device=self.device, dtype=torch.bfloat16)
        projections = torch.randn((batch, 8224), device=self.device, dtype=torch.bfloat16)
        bias = torch.randn(16, device=self.device, dtype=torch.bfloat16)
        scale = -torch.randn(16, device=self.device, dtype=torch.float32).exp()
        state = torch.randn((batch, 16, 128, 128), device=self.device) * 0.01

        def run():
            q, k, v, beta, decay = prepare_gdn_step(convolved, projections[:, -32:-16],
                                                  projections[:, -16:], bias, scale)
            return recurrent_gdn_step_inplace(q, k, v, decay, beta, state)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        initial = state.clone()
        pointer = state.data_ptr()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
        state.copy_(initial)
        output_pointer = captured.data_ptr()
        for _ in range(3):
            convolved.normal_()
            projections.normal_()
            q, k, v, beta, decay = prepare_gdn_step(convolved, projections[:, -32:-16],
                                                  projections[:, -16:], bias, scale)
            expected, final = fused_recurrent_gated_delta_rule(
                q, k, v, g=decay, beta=beta, initial_state=state.clone(),
                output_final_state=True, use_qk_l2norm_in_kernel=False,
            )
            graph.replay()
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)
            torch.testing.assert_close(state, final, rtol=0, atol=0)
            self.assertEqual(state.data_ptr(), pointer)
            self.assertEqual(captured.data_ptr(), output_pointer)


if __name__ == "__main__":
    unittest.main()

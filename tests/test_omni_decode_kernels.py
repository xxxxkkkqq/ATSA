"""CUDA numerical checks for stateless inference norm fusions."""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F


def _donor_reference(x, weight):
    value = x.float()
    normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1.0e-6)
    return (normalized * (1.0 + weight.float())).to(x.dtype)


def _gated_reference(x, gate, weight):
    value = x.float()
    normalized = (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1.0e-6)).to(x.dtype)
    return (weight * normalized * F.silu(gate.float())).to(x.dtype)


def _bf16_ulp_distance(actual, expected):
    def ordered(value):
        bits = value.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        magnitude = bits & 0x7FFF
        return torch.where((bits & 0x8000) != 0, 0x8000 - magnitude, 0x8000 + magnitude)

    return (ordered(actual) - ordered(expected)).abs()


class OmniDecodeKernelsHostTest(unittest.TestCase):
    def test_cpu_inputs_are_rejected_without_fallback(self):
        from src.omni_decode_kernels import donor_norm, gated_norm, residual_donor_norm

        x = torch.ones((2, 128), dtype=torch.bfloat16)
        weight = torch.ones(128, dtype=torch.float32)
        with torch.no_grad():
            for call in (lambda: donor_norm(x, weight), lambda: gated_norm(x, x, weight),
                         lambda: residual_donor_norm(x, x, weight)):
                with self.assertRaisesRegex(ValueError, "CUDA"):
                    call()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class OmniDecodeKernelsCudaTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        torch.manual_seed(7214)

    def _assert_ulps(self, actual, expected, maximum=1):
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertTrue(actual.is_contiguous())
        self.assertTrue(bool(torch.isfinite(actual).all()))
        distance = _bf16_ulp_distance(actual, expected)
        self.assertLessEqual(int(distance.max()), maximum)

    @torch.no_grad()
    def test_donor_norm_widths_magnitudes_and_noncontiguous_projection_rows(self):
        from src.omni_decode_kernels import donor_norm

        for width in (127, 128, 256, 1024):
            # Permuted outer dimensions plus a projection chunk test genuine
            # striding, including row layouts that cannot be flattened by view.
            x = torch.randn((3, 2, 4, width * 2), device=self.device, dtype=torch.bfloat16)
            x = x[..., :width].permute(1, 0, 2, 3)
            scales = torch.tensor([0.0, 2.0**-16, 1.0, 2.0**16], device=self.device)
            x.mul_(scales[None, None, :, None])
            for weight_dtype in (torch.bfloat16, torch.float32):
                with self.subTest(width=width, weight_dtype=weight_dtype):
                    weight = torch.randn(width, device=self.device, dtype=weight_dtype) * 0.3
                    before = x.clone()
                    self._assert_ulps(donor_norm(x, weight), _donor_reference(x, weight))
                    torch.testing.assert_close(x, before, rtol=0, atol=0)

    @torch.no_grad()
    def test_donor_norm_bf16_ties_are_rounded_once_after_fp32_weight(self):
        from src.omni_decode_kernels import donor_norm

        # x=+/-32 has an exactly representable FP32 square/mean/rsqrt even
        # after epsilon, making these true round-to-even output ties.
        x = torch.full((2, 128), 32.0, device=self.device, dtype=torch.bfloat16)
        x[1].neg_()
        tie_weights = torch.tensor([1 / 256, 3 / 256, 5 / 256, 7 / 256],
                                   device=self.device, dtype=torch.float32)
        weight = tie_weights.repeat(32)
        expected = _donor_reference(x, weight)
        torch.testing.assert_close(donor_norm(x, weight), expected, rtol=0, atol=0)
        torch.testing.assert_close(expected[0, :4].float(),
                                   torch.tensor([1.0, 1.015625, 1.015625, 1.03125], device=self.device),
                                   rtol=0, atol=0)

    @torch.no_grad()
    def test_gated_norm_retains_bf16_rms_and_weight_product_rounding(self):
        from src.omni_decode_kernels import gated_norm

        x = torch.randn((2, 3, 16, 128), device=self.device, dtype=torch.bfloat16).permute(1, 0, 2, 3)
        gate = (torch.randn((3, 2, 16, 256), device=self.device, dtype=torch.bfloat16) * 3)[..., :128]
        value = x.float()
        unrounded_rms = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1.0e-6)
        for weight_dtype in (torch.bfloat16, torch.float32):
            with self.subTest(weight_dtype=weight_dtype):
                weight = torch.randn(128, device=self.device, dtype=weight_dtype)
                reference = _gated_reference(x, gate, weight)
                self._assert_ulps(gated_norm(x, gate, weight), reference, maximum=2)
                delayed_rounding = (weight.float() * unrounded_rms * F.silu(gate.float())).to(x.dtype)
                self.assertFalse(torch.equal(reference, delayed_rounding))
                if weight_dtype == torch.bfloat16:
                    delayed_weight_product = (
                        weight.float() * unrounded_rms.to(x.dtype).float() * F.silu(gate.float())
                    ).to(x.dtype)
                    self.assertFalse(torch.equal(reference, delayed_weight_product))

    @torch.no_grad()
    def test_gated_norm_zero_and_extreme_finite_gates(self):
        from src.omni_decode_kernels import gated_norm

        x = torch.randn((7, 128), device=self.device, dtype=torch.bfloat16)
        x[0].zero_()
        x[1].mul_(2.0**-16)
        x[2].mul_(2.0**16)
        gate = torch.tensor([-80.0, -32.0, -1.0, 0.0, 1.0, 32.0, 80.0],
                            device=self.device, dtype=torch.bfloat16)[:, None].expand_as(x).contiguous()
        weight = torch.randn(128, device=self.device, dtype=torch.float32)
        self._assert_ulps(gated_norm(x, gate, weight), _gated_reference(x, gate, weight), maximum=2)

    @torch.no_grad()
    def test_residual_norm_keeps_bf16_residual_before_normalizing(self):
        from src.omni_decode_kernels import residual_donor_norm

        x = torch.randn((2, 3, 1024), device=self.device, dtype=torch.bfloat16).transpose(0, 1)
        residual = torch.randn((3, 2, 2048), device=self.device, dtype=torch.bfloat16)[..., :1024]
        weight = torch.randn(1024, device=self.device, dtype=torch.bfloat16) * 0.1
        summed, normalized = residual_donor_norm(x, residual, weight)
        reference_sum = x + residual
        torch.testing.assert_close(summed, reference_sum, rtol=0, atol=0)
        self._assert_ulps(normalized, _donor_reference(reference_sum, weight))
        self.assertNotEqual(summed.data_ptr(), x.data_ptr())
        self.assertNotEqual(summed.data_ptr(), residual.data_ptr())

    @torch.no_grad()
    def test_graph_replay_and_parameter_tree_remain_unchanged(self):
        from src.omni_core import DonorNorm, GatedNorm
        from src.omni_decode_kernels import donor_norm, gated_norm, residual_donor_norm

        module = torch.nn.ModuleDict({
            "donor": DonorNorm(128), "gated": GatedNorm(128, dtype=torch.float32),
        }).to(self.device)
        module["donor"].weight.normal_(0, 0.1)
        module["gated"].weight.normal_(1, 0.1)
        parameters = [(name, id(value), value.data_ptr()) for name, value in module.named_parameters()]
        state = {name: value.clone() for name, value in module.state_dict().items()}
        attributes = {name: tuple(vars(value)) for name, value in module.named_modules()}
        x = torch.randn((3, 128), device=self.device, dtype=torch.bfloat16)
        gate = torch.randn_like(x)
        residual = torch.randn_like(x)

        def run():
            donor = donor_norm(x, module["donor"].weight)
            gated = gated_norm(x, gate, module["gated"].weight)
            summed, normed = residual_donor_norm(x, residual, module["donor"].weight)
            return donor, gated, summed, normed

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
        pointers = [value.data_ptr() for value in captured]
        for _ in range(2):
            x.normal_()
            gate.normal_()
            residual.normal_()
            graph.replay()
            self._assert_ulps(captured[0], module["donor"](x))
            self._assert_ulps(captured[1], module["gated"](x, gate), maximum=2)
            torch.testing.assert_close(captured[2], x + residual, rtol=0, atol=0)
            self._assert_ulps(captured[3], module["donor"](x + residual))
        self.assertEqual([value.data_ptr() for value in captured], pointers)
        self.assertEqual([(name, id(value), value.data_ptr()) for name, value in module.named_parameters()], parameters)
        self.assertEqual({name: tuple(vars(value)) for name, value in module.named_modules()}, attributes)
        self.assertEqual(tuple(module.state_dict()), tuple(state))
        for name, value in module.state_dict().items():
            torch.testing.assert_close(value, state[name], rtol=0, atol=0)

    def test_rejects_grad_enabled_calls_and_non_bf16_inputs(self):
        from src.omni_decode_kernels import donor_norm

        x = torch.ones((2, 128), device=self.device, dtype=torch.bfloat16)
        weight = torch.ones(128, device=self.device, dtype=torch.float32)
        with torch.enable_grad(), self.assertRaisesRegex(ValueError, "no-grad"):
            donor_norm(x, weight)
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "BF16"):
            donor_norm(x.float(), weight)


if __name__ == "__main__":
    unittest.main()

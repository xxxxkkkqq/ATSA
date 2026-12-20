"""Exact existing-fusion comparisons for CUDA norm plus BF16 partial RoPE."""

from __future__ import annotations

import unittest

import torch


def _rotate(normalized, cos, sin):
    from src.omni_core import ROPE_DIM

    cos, sin = (value.reshape(value.shape[0], *([1] * (normalized.ndim - 2)), ROPE_DIM)
                for value in (cos, sin))
    part = normalized[..., :ROPE_DIM]
    rotated = torch.cat((-part[..., ROPE_DIM // 2:], part[..., :ROPE_DIM // 2]), -1)
    return torch.cat((part * cos + rotated * sin, normalized[..., ROPE_DIM:]), -1)


class OmniDecodeRopeHostTest(unittest.TestCase):
    def test_cpu_inputs_are_rejected_without_fallback(self):
        from src.omni_core import ROPE_DIM
        from src.omni_decode_rope import norm_rope

        with torch.no_grad(), self.assertRaisesRegex(ValueError, "CUDA"):
            norm_rope(torch.ones((1, 8, 256), dtype=torch.bfloat16), torch.zeros(256),
                      torch.ones((1, ROPE_DIM), dtype=torch.bfloat16),
                      torch.zeros((1, ROPE_DIM), dtype=torch.bfloat16))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class OmniDecodeRopeCudaTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        torch.manual_seed(2647)

    def _rotary(self, batch):
        from src.omni_core import ROPE_DIM

        angles = torch.randn((batch, 2 * ROPE_DIM), device=self.device)[:, :ROPE_DIM]
        # Noncontiguous leading strides are valid for the shared rotary tables.
        cos = torch.empty((batch, 2 * ROPE_DIM), device=self.device, dtype=torch.bfloat16)[:, :ROPE_DIM]
        sin = torch.empty_like(cos, memory_format=torch.contiguous_format)
        cos.copy_(angles.cos())
        sin.copy_(angles.sin())
        return cos, sin

    @staticmethod
    def _assert_bits(actual, expected):
        torch.testing.assert_close(actual.contiguous().view(torch.int16),
                                   expected.contiguous().view(torch.int16), rtol=0, atol=0)

    @torch.no_grad()
    def test_exact_existing_fused_norm_then_rotation_for_batches_shapes_and_strides(self):
        from src.omni_decode_kernels import donor_norm
        from src.omni_decode_rope import norm_rope

        for batch in (1, 4):
            shapes = [(batch, 256), (batch, 8, 256), (batch, 3, 8, 256), (batch, 3, 6, 2, 256)]
            for shape in shapes:
                # Projection chunk leading strides differ from a contiguous
                # BF16 tensor. Some cases also permute workspace/head axes.
                x = torch.randn((*shape[:-1], 512), device=self.device, dtype=torch.bfloat16)[..., :256]
                if x.ndim >= 4:
                    x = x.transpose(1, 2)
                cos, sin = self._rotary(batch)
                for dtype in (torch.bfloat16, torch.float32):
                    with self.subTest(batch=batch, shape=tuple(x.shape), dtype=dtype):
                        weight = torch.randn(256, device=self.device, dtype=dtype) * 0.2
                        before = [value.clone() for value in (x, weight, cos, sin)]
                        expected = _rotate(donor_norm(x, weight), cos, sin)
                        actual = norm_rope(x, weight, cos, sin)
                        self.assertTrue(actual.is_contiguous())
                        self._assert_bits(actual, expected)
                        for value, original in zip((x, weight, cos, sin), before, strict=True):
                            if value.dtype == torch.bfloat16:
                                self._assert_bits(value, original)
                            else:
                                torch.testing.assert_close(value, original, rtol=0, atol=0)

    @torch.no_grad()
    def test_bf16_normalization_and_each_rotation_product_rounding_are_observable(self):
        from src.omni_core import ROPE_DIM
        from src.omni_decode_kernels import donor_norm
        from src.omni_decode_rope import norm_rope

        x = torch.randn((4, 3, 8, 256), device=self.device, dtype=torch.bfloat16)
        weight = torch.randn(256, device=self.device, dtype=torch.bfloat16) * 0.2
        cos, sin = self._rotary(4)
        normalized = donor_norm(x, weight)
        expected = _rotate(normalized, cos, sin)
        self._assert_bits(norm_rope(x, weight, cos, sin), expected)
        # Delay only the product casts, keeping the already-rounded norm.
        delayed_products = _rotate(normalized.float(), cos.float(), sin.float()).to(torch.bfloat16)
        self.assertFalse(torch.equal(expected[..., :ROPE_DIM], delayed_products[..., :ROPE_DIM]))
        # Delay only the norm cast, still round both rotation products before
        # adding. This must differ on the generated midpoint witnesses.
        value = x.float()
        precise = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1.0e-6)
        precise = precise * (1.0 + weight.float())
        shape = (4, 1, 1, ROPE_DIM)
        part = precise[..., :ROPE_DIM]
        rotated = torch.cat((-part[..., ROPE_DIM // 2:], part[..., :ROPE_DIM // 2]), -1)
        first = (part * cos.float().reshape(shape)).to(torch.bfloat16)
        second = (rotated * sin.float().reshape(shape)).to(torch.bfloat16)
        self.assertFalse(torch.equal(expected[..., :ROPE_DIM], first + second))

    @torch.no_grad()
    def test_pytorch_norm_reduction_tolerance_is_separate_from_exact_fused_baseline(self):
        from src.omni_core import ROPE_DIM
        from src.omni_decode_rope import norm_rope

        x = torch.randn((4, 8, 256), device=self.device, dtype=torch.bfloat16)
        weight = torch.randn(256, device=self.device, dtype=torch.float32) * 0.1
        cos = torch.ones((4, ROPE_DIM), device=self.device, dtype=torch.bfloat16)
        sin = torch.zeros_like(cos)
        value = x.float()
        expected = (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
                    * (1.0 + weight)).to(torch.bfloat16)
        actual = norm_rope(x, weight, cos, sin)

        def ordered(tensor):
            bits = tensor.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
            magnitude = bits & 0x7FFF
            return torch.where((bits & 0x8000) != 0, 0x8000 - magnitude, 0x8000 + magnitude)

        self.assertLessEqual(int((ordered(actual) - ordered(expected)).abs().max()), 1)

    @torch.no_grad()
    def test_cuda_graph_replay_matches_eager_bitwise_and_retains_output_pointer(self):
        from src.omni_decode_kernels import donor_norm
        from src.omni_decode_rope import norm_rope

        x = torch.randn((4, 3, 8, 512), device=self.device, dtype=torch.bfloat16)[..., :256]
        weight = torch.randn(256, device=self.device, dtype=torch.bfloat16) * 0.1
        cos, sin = self._rotary(4)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            norm_rope(x, weight, cos, sin)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = norm_rope(x, weight, cos, sin)
        pointer = captured.data_ptr()
        for _ in range(3):
            x.normal_()
            cos.uniform_(-1, 1)
            sin.uniform_(-1, 1)
            graph.replay()
            self._assert_bits(captured, _rotate(donor_norm(x, weight), cos, sin))
            self.assertEqual(captured.data_ptr(), pointer)

    def test_rejects_training_context_wrong_dtype_and_bad_rotary_shape(self):
        from src.omni_decode_rope import norm_rope

        x = torch.ones((4, 8, 256), device=self.device, dtype=torch.bfloat16)
        weight = torch.zeros(256, device=self.device, dtype=torch.bfloat16)
        cos, sin = self._rotary(4)
        with torch.enable_grad(), self.assertRaisesRegex(ValueError, "no-grad"):
            norm_rope(x, weight, cos, sin)
        with torch.no_grad():
            with self.assertRaisesRegex(ValueError, "BF16"):
                norm_rope(x.float(), weight, cos, sin)
            with self.assertRaisesRegex(ValueError, "cos"):
                norm_rope(x, weight, cos[:1], sin)


if __name__ == "__main__":
    unittest.main()

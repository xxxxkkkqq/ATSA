"""Cast-point, layout and graph checks for optional generation-local MLPs."""

from __future__ import annotations

import unittest

import torch
from torch import nn
import torch.nn.functional as F


class CompactMLP(nn.Module):
    def __init__(self, hidden=128, intermediate=256, device="cpu"):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False, device=device, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False, device=device, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False, device=device, dtype=torch.bfloat16)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class OmniDecodeMLPHostTest(unittest.TestCase):
    def test_cpu_weights_and_inputs_are_rejected_without_fallback(self):
        from src.omni_decode_mlp import PreparedDecodeMLP, _silu_product, prepare_mlp, run_mlp

        mlp = CompactMLP()
        x = torch.zeros((2, 128), dtype=torch.bfloat16)
        prepared = PreparedDecodeMLP(torch.zeros((512, 128), dtype=torch.bfloat16), mlp.down_proj.weight)
        with torch.no_grad():
            for call in (lambda: prepare_mlp(mlp), lambda: run_mlp(prepared, x), lambda: _silu_product(x)):
                with self.assertRaisesRegex(ValueError, "CUDA"):
                    call()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class OmniDecodeMLPCudaTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        torch.manual_seed(8619)

    @staticmethod
    def _bf16_ulps(actual, expected):
        def ordered(x):
            bits = x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
            magnitude = bits & 0x7FFF
            return torch.where((bits & 0x8000) != 0, 0x8000 - magnitude, 0x8000 + magnitude)

        return (ordered(actual) - ordered(expected)).abs()

    @torch.no_grad()
    def test_silu_product_retains_intermediate_bf16_rounding_and_projection_strides(self):
        from src.omni_decode_mlp import _silu_product

        for width in (127, 256, 3584):
            with self.subTest(width=width):
                projected = torch.randn((3, 2, 4 * width), device=self.device, dtype=torch.bfloat16)
                projected = projected[..., :2 * width].transpose(0, 1)
                gate, up = projected.chunk(2, -1)
                expected = F.silu(gate) * up
                actual = _silu_product(projected)
                self.assertTrue(actual.is_contiguous())
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertLessEqual(int(self._bf16_ulps(actual, expected).max()), 1)
                delayed_rounding = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
                self.assertFalse(torch.equal(expected, delayed_rounding))

        # Zero and saturated gates also test that the explicit BF16 SiLU cast
        # survives compiler fusion. At these values the eager answer is exact.
        gate = torch.tensor([-80, -32, 0, 32, 80], device=self.device, dtype=torch.bfloat16)
        up = torch.tensor([0.5, -2, 3, -0.25, 0.125], device=self.device, dtype=torch.bfloat16)
        projected = torch.cat((gate, up))
        torch.testing.assert_close(_silu_product(projected), F.silu(gate) * up, rtol=0, atol=0)

    @torch.no_grad()
    def test_prepared_mlp_preserves_weights_and_matches_original_for_batched_and_strided_inputs(self):
        from src.omni_decode_mlp import prepare_mlp, run_mlp

        mlp = CompactMLP(device=self.device)
        parameters = [(name, id(value), value.data_ptr()) for name, value in mlp.named_parameters()]
        before = {name: value.clone() for name, value in mlp.state_dict().items()}
        attributes = {name: tuple(vars(module)) for name, module in mlp.named_modules()}
        prepared = prepare_mlp(mlp)
        torch.testing.assert_close(prepared.gate_up_weight[:256], mlp.gate_proj.weight, rtol=0, atol=0)
        torch.testing.assert_close(prepared.gate_up_weight[256:], mlp.up_proj.weight, rtol=0, atol=0)
        self.assertIs(prepared.down_weight, mlp.down_proj.weight)
        self.assertNotEqual(prepared.gate_up_weight.data_ptr(), mlp.gate_proj.weight.data_ptr())
        inputs = [torch.randn(128, device=self.device, dtype=torch.bfloat16),
                  torch.randn((4, 128), device=self.device, dtype=torch.bfloat16),
                  torch.randn((2, 3, 256), device=self.device, dtype=torch.bfloat16)[..., :128].transpose(0, 1)]
        for x in inputs:
            actual = run_mlp(prepared, x)
            expected = mlp(x)
            self.assertEqual(actual.shape, x.shape)
            self.assertEqual(actual.dtype, torch.bfloat16)
            # GEMM shape changes can affect reductions; this compact numerical
            # check is separate from the isolated BF16 activation test above.
            torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.002)
        self.assertEqual([(name, id(value), value.data_ptr()) for name, value in mlp.named_parameters()], parameters)
        self.assertEqual({name: tuple(vars(module)) for name, module in mlp.named_modules()}, attributes)
        self.assertEqual(tuple(mlp.state_dict()), tuple(before))
        for name, value in mlp.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    @torch.no_grad()
    def test_prepared_mlp_cuda_graph_replay_matches_eager_and_keeps_output_pointer(self):
        from src.omni_decode_mlp import prepare_mlp, run_mlp

        mlp = CompactMLP(device=self.device)
        prepared = prepare_mlp(mlp)
        x = torch.randn((4, 3, 128), device=self.device, dtype=torch.bfloat16)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run_mlp(prepared, x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run_mlp(prepared, x)
        pointer = captured.data_ptr()
        for _ in range(3):
            x.normal_()
            graph.replay()
            expected = run_mlp(prepared, x)
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)
            self.assertEqual(captured.data_ptr(), pointer)

    def test_rejects_training_context_and_wrong_input_dtypes(self):
        from src.omni_decode_mlp import prepare_mlp, run_mlp

        mlp = CompactMLP(device=self.device)
        with torch.enable_grad(), self.assertRaisesRegex(ValueError, "no-grad"):
            prepare_mlp(mlp)
        with torch.no_grad():
            prepared = prepare_mlp(mlp)
            with self.assertRaisesRegex(ValueError, "BF16"):
                run_mlp(prepared, torch.ones((2, 128), device=self.device, dtype=torch.float32))


if __name__ == "__main__":
    unittest.main()

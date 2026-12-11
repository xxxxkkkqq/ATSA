"""Exact CUDA argmax and FP32 margin checks for greedy decode sampling."""

from __future__ import annotations

import unittest

import torch


class OmniDecodeSamplingHostTest(unittest.TestCase):
    def test_cpu_and_non_tensor_inputs_are_rejected_without_fallback(self):
        from src.omni_decode_sampling import argmax_with_margin

        with torch.no_grad():
            for logits in (torch.ones((2, 8), dtype=torch.bfloat16), None):
                with self.subTest(logits_type=type(logits).__name__):
                    with self.assertRaisesRegex(ValueError, "CUDA"):
                        argmax_with_margin(logits)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class OmniDecodeSamplingCudaTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        torch.manual_seed(7419)

    def _assert_exact(self, logits, token_ids, margins):
        self.assertEqual(token_ids.shape, logits.shape[:1])
        self.assertEqual(margins.shape, logits.shape[:1])
        self.assertEqual(token_ids.dtype, torch.int64)
        self.assertEqual(margins.dtype, torch.float32)
        self.assertEqual(token_ids.device, logits.device)
        self.assertEqual(margins.device, logits.device)
        self.assertTrue(token_ids.is_contiguous())
        self.assertTrue(margins.is_contiguous())
        top_two = logits.topk(2, dim=-1).values.float()
        expected_margin = top_two[:, 0] - top_two[:, 1]
        torch.testing.assert_close(token_ids, logits.argmax(dim=-1), rtol=0, atol=0)
        # Compare representations as well as values, including subnormal gaps.
        torch.testing.assert_close(
            margins.view(torch.int32), expected_margin.view(torch.int32), rtol=0, atol=0,
        )

    def _check(self, logits):
        from src.omni_decode_sampling import argmax_with_margin

        token_ids, margins = argmax_with_margin(logits)
        self._assert_exact(logits, token_ids, margins)
        return token_ids, margins

    @torch.no_grad()
    def test_random_tile_boundaries_and_long_vocabulary(self):
        for dtype in (torch.bfloat16, torch.float32):
            for batch, vocab in ((1, 2), (4, 1023), (3, 1024), (4, 1025), (7, 248320)):
                with self.subTest(dtype=dtype, batch=batch, vocab=vocab):
                    logits = torch.randn((batch, vocab), device=self.device, dtype=dtype)
                    self._check(logits)

    @torch.no_grad()
    def test_strided_rows_and_storage_offset_leave_logits_unchanged(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                storage = torch.randn((6, 8211), device=self.device, dtype=dtype)
                logits = storage[1::2, 7:4104]
                self.assertEqual(logits.stride(-1), 1)
                self.assertFalse(logits.is_contiguous())
                before = storage.clone()
                self._check(logits)
                torch.testing.assert_close(storage, before, rtol=0, atol=0)

    @torch.no_grad()
    def test_lowest_id_ties_within_and_across_tiles(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                logits = torch.full((6, 4097), -7.0, device=self.device, dtype=dtype)
                logits[0].fill_(3.0)
                logits[1, [9, 1023, 1024, 2048, 4096]] = 8.0
                logits[2, [1024, 2048]] = 9.0
                logits[3, 4096], logits[3, 0] = 10.0, 9.0
                logits[4, 1024], logits[4, 1030], logits[4, 3000] = 9.0, 8.0, 7.0
                logits[5, 9], logits[5, 2048], logits[5, 2049] = 9.0, 8.0, 8.0
                ids, margins = self._check(logits)
                torch.testing.assert_close(
                    ids, torch.tensor([0, 9, 1024, 4096, 1024, 9], device=self.device),
                    rtol=0, atol=0,
                )
                torch.testing.assert_close(
                    margins, torch.tensor([0., 0., 0., 1., 1., 1.], device=self.device),
                    rtol=0, atol=0,
                )

    @torch.no_grad()
    def test_margin_is_fp32_at_verification_threshold(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                center = torch.tensor(0.9375, device=self.device, dtype=dtype)
                positive = torch.full_like(center, float("inf"))
                negative = torch.full_like(center, -float("inf"))
                seconds = torch.stack((torch.nextafter(center, positive), center,
                                       torch.nextafter(center, negative)))
                logits = torch.full((3, 2051), -4.0, device=self.device, dtype=dtype)
                logits[:, 2048] = 1.0
                logits[:, 1023] = seconds
                _, margins = self._check(logits)
                self.assertEqual((margins < 0.0625).tolist(), [True, False, False])
                self.assertEqual((margins == 0.0625).tolist(), [False, True, False])

    @torch.no_grad()
    def test_extreme_finite_values_and_subnormal_gaps(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                limits = torch.finfo(dtype)
                subnormal = limits.tiny * limits.eps
                logits = torch.full((6, 2051), -limits.max, device=self.device, dtype=dtype)
                logits[0, [3, 1024]] = limits.max
                logits[1, 2050] = limits.max
                logits[3, 5] = 0.0
                logits[4:].zero_()
                logits[4, 2050] = subnormal
                logits[5, 2050], logits[5, 1] = 2 * subnormal, subnormal
                self._check(logits)

    @torch.no_grad()
    def test_cuda_graph_replay_keeps_output_pointers_and_updates_values(self):
        from src.omni_decode_sampling import argmax_with_margin

        logits = torch.randn((3, 248320), device=self.device, dtype=torch.float32)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            argmax_with_margin(logits)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = argmax_with_margin(logits)
        pointers = [value.data_ptr() for value in captured]
        for _ in range(2):
            logits.normal_()
            graph.replay()
            self._assert_exact(logits, *captured)
            self.assertEqual([value.data_ptr() for value in captured], pointers)

    @torch.no_grad()
    def test_empty_batch_and_invalid_metadata(self):
        from src.omni_decode_sampling import argmax_with_margin

        empty = torch.empty((0, 2), device=self.device, dtype=torch.float32)
        self._check(empty)
        invalid_shapes = ((8,), (2, 3, 4), (2, 0), (2, 1))
        for shape in invalid_shapes:
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "shape"):
                argmax_with_margin(torch.empty(shape, device=self.device, dtype=torch.float32))
        for dtype in (torch.float16, torch.float64, torch.int64):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "BF16 or FP32"):
                argmax_with_margin(torch.ones((2, 8), device=self.device, dtype=dtype))
        strided_columns = torch.ones((2, 16), device=self.device)[:, ::2]
        with self.assertRaisesRegex(ValueError, "contiguous last dimension"):
            argmax_with_margin(strided_columns)
        with torch.enable_grad(), self.assertRaisesRegex(ValueError, "no-grad"):
            argmax_with_margin(torch.ones((2, 8), device=self.device))


if __name__ == "__main__":
    unittest.main()

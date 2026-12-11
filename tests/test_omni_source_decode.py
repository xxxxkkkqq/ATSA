"""CUDA checks for Source recurrence, convolution/window boundaries and selection."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class OmniSourceDecodeCudaTest(unittest.TestCase):
    def setUp(self):
        from tests.test_omni_long_context import _build_compact_cuda_engine

        self.device = torch.device("cuda:0")
        self.engine = _build_compact_cuda_engine(self.device).eval()

    def _full(self, prompts):
        from src.omni_core import build_packed_metadata

        packed = build_packed_metadata([len(prompt) for prompt in prompts], self.device)
        ids = torch.tensor([token for prompt in prompts for token in prompt], dtype=torch.long, device=self.device)
        with torch.no_grad():
            return self.engine.encode_source(self.engine.core.embed_tokens(ids), packed), packed

    def _assert_last(self, actual, prompts):
        reference, packed = self._full(prompts)
        reference = reference[packed.cu_seqlens_i64[1:] - 1]
        self.assertTrue(bool(torch.isfinite(actual).all()))
        torch.testing.assert_close(actual.float(), reference.float(), rtol=0.04, atol=0.025)
        cosine = torch.nn.functional.cosine_similarity(actual.float(), reference.float(), dim=-1)
        self.assertTrue(bool((cosine > 0.999).all()), cosine)

    def test_varlen_prefill_and_steps_match_full_source_across_conv_and_window_boundaries(self):
        from src.omni_source_decode import SourceDecodeCache

        prompts = [[5], [7, 8, 9], [(index % 250) + 1 for index in range(254)]]
        for merged in (False, True):
            with self.subTest(merged_projections=merged):
                cache = SourceDecodeCache(self.engine, merge_projections=merged)
                current = [list(prompt) for prompt in prompts]
                got = cache.prefill(current)
                reference, _ = self._full(current)
                torch.testing.assert_close(got, reference, rtol=0, atol=0)
                pointers = [tensor.data_ptr() for tensor in cache.mutable_tensors()]
                for step in range(5):
                    new_ids = [30 + step, 50 + step, 70 + step]
                    for prompt, token in zip(current, new_ids):
                        prompt.append(token)
                    actual = cache.step(torch.tensor(new_ids, dtype=torch.long, device=self.device))
                    self._assert_last(actual, current)
                    self.assertEqual([tensor.data_ptr() for tensor in cache.mutable_tensors()], pointers)
                self.assertEqual(cache.lengths.tolist(), [len(prompt) for prompt in current])
                for state in cache.gdn_state.values():
                    self.assertEqual(state.dtype, torch.float32)

    def test_select_reorders_and_removes_every_layer_state_without_episode_leakage(self):
        from src.omni_source_decode import SourceDecodeCache

        prompts = [[4, 5], [20, 21, 22, 23], [(index % 230) + 1 for index in range(257)]]
        cache = SourceDecodeCache(self.engine)
        cache.prefill(prompts)
        cache.select(torch.tensor([2, 0], dtype=torch.long, device=self.device))
        current = [list(prompts[2]), list(prompts[0])]
        for tokens in ([80, 81], [90, 91]):
            for prompt, token in zip(current, tokens):
                prompt.append(token)
            actual = cache.step(torch.tensor(tokens, dtype=torch.long, device=self.device))
            self._assert_last(actual, current)
        self.assertEqual(cache.batch_size, 2)
        self.assertEqual(cache.lengths.tolist(), [259, 4])
        for state in cache.gdn_state.values():
            self.assertEqual(state.shape[0], 2)
        self.assertEqual(cache.stem_k.shape[0], 2)

    def test_state_snapshot_restores_step_side_effects_and_repeated_prefill_resets_cache(self):
        from src.omni_source_decode import SourceDecodeCache

        cache = SourceDecodeCache(self.engine)
        prompts = [[2, 3, 4], [10, 11]]
        cache.prefill(prompts)
        mutable = cache.mutable_tensors()
        saved = [tensor.clone() for tensor in mutable]
        tokens = torch.tensor([20, 21], dtype=torch.long, device=self.device)
        first = cache.step(tokens)
        for target, value in zip(mutable, saved):
            target.copy_(value)
        second = cache.step(tokens)
        torch.testing.assert_close(second, first, rtol=0, atol=0)
        cache.prefill([[17]])
        got = cache.step(torch.tensor([18], dtype=torch.long, device=self.device))
        self._assert_last(got, [[17, 18]])

    def test_streamed_prefill_carries_recurrence_and_conv_across_episode_chunk_boundaries(self):
        from src.omni_source_decode import SourceDecodeCache

        prompts = [[4], [(index % 240) + 1 for index in range(35)],
                   [((index + 60) % 240) + 1 for index in range(260)]]
        self.engine.configure_long_context_chunking(True)
        with (patch("src.omni_core.GDN_TOKEN_CHUNK", 32),
              patch("src.omni_source_decode.GDN_TOKEN_CHUNK", 32)):
            cache = SourceDecodeCache(self.engine)
            actual = cache.prefill(prompts)
            reference, _ = self._full(prompts)
            torch.testing.assert_close(actual.float(), reference.float(), rtol=0.005, atol=0.005)
            for prompt, token in zip(prompts, [20, 21, 22]):
                prompt.append(token)
            got = cache.step(torch.tensor([20, 21, 22], dtype=torch.long, device=self.device))
            self._assert_last(got, prompts)


if __name__ == "__main__":
    unittest.main()

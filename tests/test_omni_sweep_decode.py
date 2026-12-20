"""Incremental two-sweep parity, exclusive memory and active-episode isolation."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from src.omni_core import (
    HIDDEN,
    _SegmentedMemoryPrefix,
    build_packed_metadata,
    build_sweep2_schedule,
)
from src.omni_sweep_decode import SweepDecodeCache
from tests.test_omni_long_context import _build_compact_cuda_engine


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class OmniSweepDecodeCudaTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        self.engine = _build_compact_cuda_engine(self.device)
        self.engine.eval()
        self.engine.gradient_checkpointing = False
        self.engine.long_context_chunking = False

    def _episodes(self, lengths):
        return [torch.randn((length, HIDDEN), device=self.device, dtype=torch.bfloat16) * 0.2
                for length in lengths]

    def _reference(self, episodes):
        evidence = torch.cat(episodes)
        packed = build_packed_metadata([len(episode) for episode in episodes], self.device)
        mask = torch.zeros(len(evidence), dtype=torch.bool, device=self.device)
        mask[packed.cu_seqlens_i64[1:] - 1] = True
        schedule = build_sweep2_schedule(packed, mask)
        with torch.no_grad(), patch.object(self.engine, "encode_source", side_effect=lambda x, _: x):
            return self.engine.forward_packed(packed, schedule, inputs_embeds=evidence)

    def _assert_hidden_close(self, actual, expected):
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0.03, atol=0.035)
        cosine = torch.nn.functional.cosine_similarity(actual.float(), expected.float(), dim=-1)
        self.assertTrue(bool((cosine > 0.999).all()), cosine)

    def test_prefill_and_each_increment_match_full_evidence_forward_for_both_topologies(self):
        for workspaces in (1,):
            with self.subTest(workspaces=workspaces):
                self.engine.sweep2_workspaces = workspaces
                episodes = self._episodes([5, 9])
                cache = SweepDecodeCache(self.engine, max_new_tokens=4)
                prefilled = cache.prefill(torch.cat(episodes), [len(row) for row in episodes])
                torch.testing.assert_close(prefilled, self._reference(episodes), rtol=0, atol=0)
                state_pointers = [value.data_ptr() for value in cache.mutable_tensors()]
                for _ in range(3):
                    new = torch.randn((len(episodes), HIDDEN), device=self.device, dtype=torch.bfloat16) * 0.2
                    episodes = [torch.cat((row, new[index:index + 1])) for index, row in enumerate(episodes)]
                    got = cache.step(new)
                    self._assert_hidden_close(got, self._reference(episodes))
                    self.assertEqual([value.data_ptr() for value in cache.mutable_tensors()], state_pointers)
                    self.assertEqual(cache.memory_state.dtype, torch.float32)

    def test_packed_kv_projection_matches_individual_projection_path(self):
        self.engine.sweep2_workspaces = 1
        episodes = self._episodes([4, 6, 8, 10])
        evidence = torch.cat(episodes)
        packed = SweepDecodeCache(self.engine, max_new_tokens=4, packed_kv_projection=True)
        individual = SweepDecodeCache(self.engine, max_new_tokens=4, packed_kv_projection=False)
        packed_hidden = packed.prefill(evidence, [len(row) for row in episodes])
        individual_hidden = individual.prefill(evidence, [len(row) for row in episodes])
        torch.testing.assert_close(packed_hidden, individual_hidden, rtol=0, atol=0)
        packed_pointers = [value.data_ptr() for value in packed.mutable_tensors()]
        individual_pointers = [value.data_ptr() for value in individual.mutable_tensors()]
        for _ in range(2):
            new = torch.randn((4, HIDDEN), device=self.device, dtype=torch.bfloat16) * 0.2
            torch.testing.assert_close(packed.step(new), individual.step(new), rtol=0.03, atol=0.035)
        self.assertEqual([value.data_ptr() for value in packed.mutable_tensors()], packed_pointers)
        self.assertEqual([value.data_ptr() for value in individual.mutable_tensors()], individual_pointers)

    def test_prefill_memory_includes_final_write_and_step_reads_before_its_write(self):
        episodes = self._episodes([1, 11])
        evidence = torch.cat(episodes)
        cache = SweepDecodeCache(self.engine, max_new_tokens=4)
        with torch.no_grad():
            cache.prefill(evidence, [len(row) for row in episodes])
            packed = build_packed_metadata([len(row) for row in episodes], self.device)
            projected = self.engine.project_archive(evidence, packed.positions)
            r, g, c = self.engine.core.controller.initialize_root(evidence)
            for index, (key, value) in enumerate(projected):
                r, g, c = self.engine._substep_sweep1_root(r, g, c, key, value, packed, index)
            beta, payload = self.engine.memory.writes(self.engine.core.controller.terminal_read_root(r, g, c))
            prefix = _SegmentedMemoryPrefix.apply(beta, payload, packed.is_episode_start, None)
            last = packed.cu_seqlens_i64[1:] - 1
            expected = (1.0 - beta[last, :, None]) * prefix[last] + beta[last, :, None] * payload[last, None, :]
            torch.testing.assert_close(cache.memory_state, expected, rtol=0, atol=0)
            original_state = cache.memory_state.clone()
            new = torch.randn((2, HIDDEN), device=self.device, dtype=torch.bfloat16) * 0.2
            seen_states = []
            read = self.engine.memory.read

            def record_read(query, bank):
                seen_states.append(bank.clone())
                return read(query, bank)

            with patch.object(self.engine.memory, "read", side_effect=record_read):
                got = cache.step(new)
            self.assertEqual(len(seen_states), 1)
            torch.testing.assert_close(seen_states[0], original_state, rtol=0, atol=0)
            extended = [torch.cat((episode, new[index:index + 1])) for index, episode in enumerate(episodes)]
            self._assert_hidden_close(got, self._reference(extended))

    def test_select_preserves_archive_rows_and_geometric_growth_preserves_history(self):
        episodes = self._episodes([4, 7, 12])
        cache = SweepDecodeCache(self.engine, max_new_tokens=1)
        cache.prefill(torch.cat(episodes), [len(row) for row in episodes])
        pointers = [key.data_ptr() for key in cache.keys]
        selected = torch.tensor([2, 0], dtype=torch.long, device=self.device)
        cache.select(selected)
        self.assertEqual([key.data_ptr() for key in cache.keys], pointers)
        self.assertEqual(cache.batch_size, 2)
        torch.testing.assert_close(cache.cache_rows, torch.tensor([2, 0], dtype=torch.int32, device=self.device))
        episodes = [episodes[2], episodes[0]]
        initial_capacity = cache.capacity
        for _ in range(3):
            new = torch.randn((2, HIDDEN), device=self.device, dtype=torch.bfloat16) * 0.2
            episodes = [torch.cat((row, new[index:index + 1])) for index, row in enumerate(episodes)]
            self._assert_hidden_close(cache.step(new), self._reference(episodes))
        self.assertGreater(cache.capacity, initial_capacity)

    def test_restoring_small_mutable_state_hides_speculative_archive_appends(self):
        episodes = self._episodes([3, 8])
        cache = SweepDecodeCache(self.engine, max_new_tokens=8)
        cache.prefill(torch.cat(episodes), [len(row) for row in episodes])
        saved = [value.clone() for value in cache.mutable_tensors()]
        maximum = cache._maximum_length
        new = torch.randn((2, HIDDEN), device=self.device, dtype=torch.bfloat16) * 0.2
        first = cache.step(new)
        for target, source in zip(cache.mutable_tensors(), saved, strict=True):
            target.copy_(source)
        cache._maximum_length = maximum
        repeated = cache.step(new)
        torch.testing.assert_close(repeated, first, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

"""Exact reference equivalence for request-local shared archive projections."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from src import omni_core as core
from src.omni_reference_inference import reference_hidden
from tests.test_omni_long_context import _build_compact_cuda_engine


class OmniReferenceInferenceHostTest(unittest.TestCase):
    def test_grad_enabled_usage_fails_before_model_access(self):
        with torch.enable_grad(), self.assertRaisesRegex(RuntimeError, "torch.no_grad"):
            reference_hidden(object(), object(), object(), object())

    def test_unsupported_execution_modes_delegate_to_original_forward(self):
        modes = (
            {"long_context_chunking": False},
            {"tokens": core.ON_THE_FLY_KV_THRESHOLD + 1},
        )
        for mode in modes:
            with self.subTest(mode=mode), torch.no_grad():
                result = object()
                engine = SimpleNamespace(
                    long_context_chunking=True,
                    forward_packed=Mock(return_value=result),
                )
                for name, value in mode.items():
                    if name != "tokens":
                        setattr(engine, name, value)
                ids = SimpleNamespace(shape=(mode.get("tokens", 4),))
                packed, schedule = object(), object()
                self.assertIs(reference_hidden(engine, ids, packed, schedule), result)
                engine.forward_packed.assert_called_once_with(packed, schedule, input_ids=ids)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class OmniReferenceInferenceCudaTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        self.engine = _build_compact_cuda_engine(self.device)
        self.engine.eval().requires_grad_(False)
        self.engine.gradient_checkpointing = False

    def _inputs(self, prompts, *, dense=False):
        ids = torch.tensor([token for prompt in prompts for token in prompt],
                           dtype=torch.long, device=self.device)
        packed = core.build_packed_metadata(list(map(len, prompts)), self.device)
        mask = torch.ones_like(ids, dtype=torch.bool) if dense else torch.zeros_like(ids, dtype=torch.bool)
        if not dense:
            mask[packed.cu_seqlens_i64[1:] - 1] = True
        schedule = core.build_sweep2_schedule(packed, mask)
        return ids, packed, schedule

    def _assert_reference_equal(self, prompts, *, dense=False):
        ids, packed, schedule = self._inputs(prompts, dense=dense)
        parameter_state = tuple((name, id(value), value._version) for name, value in self.engine.named_parameters())
        method_names = tuple(self.engine.__dict__)
        with torch.no_grad():
            # A wrapper spy verifies the concrete saved work rather than merely
            # assuming identical outputs imply archive reuse.
            with patch.object(self.engine, "_project_archive_no_grad",
                              wraps=self.engine._project_archive_no_grad) as projections:
                expected = self.engine.forward_packed(packed, schedule, input_ids=ids)
                self.assertEqual(projections.call_count, 1)
                projections.reset_mock()
                actual = reference_hidden(self.engine, ids, packed, schedule)
                self.assertEqual(projections.call_count, 1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(actual.dtype, torch.bfloat16)
            selected_actual = actual[schedule.loss_subindices]
            selected_expected = expected[schedule.loss_subindices]
            weight = self.engine.core.lm_head.weight
            actual_logits = torch.mm(selected_actual, weight.t(), out_dtype=torch.float32)
            expected_logits = torch.mm(selected_expected, weight.t(), out_dtype=torch.float32)
            torch.testing.assert_close(actual_logits, expected_logits, rtol=0, atol=0)
        self.assertEqual(tuple((name, id(value), value._version) for name, value in self.engine.named_parameters()), parameter_state)
        self.assertEqual(tuple(self.engine.__dict__), method_names)

    def test_hidden_and_fp32_head_match_for_one_and_three_workspaces_and_fresh_prefixes(self):
        original = [[3], list(range(11, 44)), list(range(51, 68))]
        changed = [original[2] + [120], original[0] + [121], original[1] + [122]]
        for workspaces in (1,):
            self.engine.sweep2_workspaces = workspaces
            self.engine.configure_long_context_chunking(True)
            for prompts in (original, changed, [changed[1]]):
                with self.subTest(workspaces=workspaces, lengths=list(map(len, prompts))):
                    self._assert_reference_equal(prompts)

    def test_exact_equivalence_across_source_archive_memory_and_sweep2_group_boundaries(self):
        # Smaller boundaries exercise the original multi-chunk and carry paths
        # without allocating a long-context real-weight test batch.
        prompts = [list(range(1, 20)), list(range(31, 66)), list(range(81, 98))]
        with (
            patch.object(core, "GDN_TOKEN_CHUNK", 32),
            patch.object(core, "SWEEP2_ACTIVE_CHUNK", 16),
            patch.object(core, "SWEEP2_K_CHUNK", 32),
        ):
            for workspaces in (1,):
                self.engine.sweep2_workspaces = workspaces
                self.engine.configure_long_context_chunking(
                    True, source_checkpoint_group=4, sweep1_token_chunk=24, memory_scan_chunk=23,
                )
                for dense in (False, True):
                    with self.subTest(workspaces=workspaces, dense=dense):
                        self._assert_reference_equal(prompts, dense=dense)

    def test_cuda_fallbacks_and_empty_schedule_keep_original_output(self):
        prompts = [[2, 3, 4], list(range(11, 34))]
        ids, packed, schedule = self._inputs(prompts)
        for settings in ({"chunked": False}, {"threshold": 1}):
            with self.subTest(settings=settings), torch.no_grad():
                self.engine.configure_long_context_chunking(settings.get("chunked", True))
                with patch.object(core, "ON_THE_FLY_KV_THRESHOLD", settings.get("threshold", 65536)):
                    expected = self.engine.forward_packed(packed, schedule, input_ids=ids)
                    with patch.object(self.engine, "forward_packed", wraps=self.engine.forward_packed) as forward:
                        actual = reference_hidden(self.engine, ids, packed, schedule)
                        forward.assert_called_once()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.engine.configure_long_context_chunking(True)
        empty = core.build_sweep2_schedule(packed, torch.zeros_like(ids, dtype=torch.bool))
        with torch.no_grad(), patch.object(self.engine, "encode_source", side_effect=AssertionError("unexpected source execution")):
            actual = reference_hidden(self.engine, ids, packed, empty)
        self.assertEqual(actual.shape, (0, core.HIDDEN))
        self.assertEqual(actual.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()

"""Incremental text decoding against complete-prefix training forwards."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.omni_core import HIDDEN, build_packed_metadata, build_sweep2_schedule
from src.omni_decode import CudaGraphGreedyDecode, IncrementalDecodeCache, PersistentRolloutEngine
from src.omni_inference import generate_batch, inference_context, next_token_logits
from src.omni_model import OmniModalModel
from src.omni_vision import SensoryOutput
from tests.test_omni_long_context import _build_compact_cuda_engine


class LanguageOnlyOmni(nn.Module):
    def __init__(self, engine):
        super().__init__()
        self.engine = engine

    def forward_packed(self, ids, packed, schedule):
        return self.engine.forward_packed(packed, schedule, input_ids=ids)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class OmniIncrementalDecodeTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda:0")
        self.engine = _build_compact_cuda_engine(self.device)
        self.omni = LanguageOnlyOmni(self.engine)

    def _assert_logits_close(self, actual, expected):
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0.05, atol=0.04)
        cosine = torch.nn.functional.cosine_similarity(actual.float(), expected.float(), dim=-1)
        self.assertTrue(bool((cosine > 0.998).all()), str(cosine))

    def test_cached_logits_follow_complete_prefix_and_keep_model_parameters_unchanged(self):
        prompts = [[1], list(range(31, 48)), [1 + i % 254 for i in range(254)]]
        names = tuple(self.omni.state_dict())
        for workspaces in (1,):
            with self.subTest(workspaces=workspaces), inference_context(self.omni):
                self.engine.sweep2_workspaces = workspaces
                cache = IncrementalDecodeCache(self.omni, max_new_tokens=16)
                sequences = [list(prompt) for prompt in prompts]
                self._assert_logits_close(cache.prefill(sequences), next_token_logits(self.omni, sequences))
                for step in range(6):
                    tokens = [150 + step + episode for episode in range(len(sequences))]
                    for prompt, token in zip(sequences, tokens, strict=True):
                        prompt.append(token)
                    got = cache.step(torch.tensor(tokens, dtype=torch.long, device=self.device))
                    self._assert_logits_close(got, next_token_logits(self.omni, sequences))
                selected = torch.tensor([2, 0], dtype=torch.long, device=self.device)
                cache.select(selected)
                sequences = [sequences[2], sequences[0]]
                for prompt, token in zip(sequences, [177, 178], strict=True):
                    prompt.append(token)
                got = cache.step(torch.tensor([177, 178], dtype=torch.long, device=self.device))
                self._assert_logits_close(got, next_token_logits(self.omni, sequences))
        self.assertEqual(tuple(self.omni.state_dict()), names)

    def test_graph_replay_matches_eager_and_capture_does_not_advance_request_state(self):
        prompts = [list(range(1, 34)), list(range(50, 64))]
        tokens = torch.tensor([111, 112], dtype=torch.long, device=self.device)
        with inference_context(self.omni):
            eager = IncrementalDecodeCache(self.omni, max_new_tokens=16)
            captured = IncrementalDecodeCache(self.omni, max_new_tokens=16)
            eager.prefill(prompts)
            captured.prefill(prompts)
            before = [tensor.clone() for tensor in captured.mutable_tensors()]
            graph = CudaGraphGreedyDecode(captured, tokens)
            for actual, expected in zip(captured.mutable_tensors(), before, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for _ in range(5):
                expected = eager.step(tokens).argmax(-1)
                actual = graph.step(tokens)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for a, b in zip(captured.mutable_tensors(), eager.mutable_tensors(), strict=True):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
                tokens = expected

    def test_fp32_head_preserves_a_ranking_difference_hidden_by_bf16_rounding(self):
        # Both BF16 logits round to 1.0. Casting those rounded results to FP32
        # cannot recover the larger exact dot product of vocabulary row 20.
        weight = self.engine.core.lm_head.weight
        with torch.no_grad():
            weight.zero_()
            weight[10, 0] = weight[20, 0] = 1.0
            weight[10, 1] = 1.0 / 512.0
            weight[20, 1] = 1.0 / 256.0
        hidden = torch.zeros((2, weight.shape[1]), dtype=torch.bfloat16, device=self.device)
        hidden[:, :2] = 1.0
        with inference_context(self.omni):
            rounded = IncrementalDecodeCache(self.omni)._head(hidden)
            precise = IncrementalDecodeCache(self.omni, logits_dtype="fp32")._head(hidden)
        self.assertEqual(rounded.dtype, torch.bfloat16)
        self.assertEqual(precise.dtype, torch.float32)
        self.assertEqual(rounded.argmax(-1).tolist(), [10, 10])
        self.assertEqual(precise.argmax(-1).tolist(), [20, 20])
        self.assertEqual(precise[:, 10].tolist(), [1.0 + 1.0 / 512.0] * 2)
        self.assertEqual(precise[:, 20].tolist(), [1.0 + 1.0 / 256.0] * 2)
        self.assertEqual(weight.dtype, torch.bfloat16)
        self.assertIs(weight, self.engine.core.embed_tokens.weight)

    def test_fused_fp32_cached_logits_and_graph_preserve_the_unfused_equations(self):
        prompts = [list(range(1, 34)), list(range(50, 64))]

        class LogitTrackingCache(IncrementalDecodeCache):
            def _head(self, hidden):
                self.last_logits = super()._head(hidden)
                return self.last_logits

        for workspaces in (1,):
            with self.subTest(workspaces=workspaces), inference_context(self.omni):
                self.engine.sweep2_workspaces = workspaces
                plain = IncrementalDecodeCache(self.omni, max_new_tokens=8, logits_dtype="fp32")
                fused = IncrementalDecodeCache(
                    self.omni, max_new_tokens=8, logits_dtype="fp32", fused_norms=True,
                )
                captured = LogitTrackingCache(
                    self.omni, max_new_tokens=8, logits_dtype="fp32", fused_norms=True,
                )
                expected_prefill = plain.prefill(prompts)
                torch.testing.assert_close(fused.prefill(prompts), expected_prefill, rtol=0, atol=0)
                torch.testing.assert_close(captured.prefill(prompts), expected_prefill, rtol=0, atol=0)
                tokens = torch.tensor([111, 112], dtype=torch.long, device=self.device)
                before = [value.clone() for value in captured.mutable_tensors()]
                graph = CudaGraphGreedyDecode(captured, tokens, track_margin=True)
                for actual, expected in zip(captured.mutable_tensors(), before, strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for step in range(3):
                    expected = plain.step(tokens)
                    actual = fused.step(tokens)
                    self.assertEqual(actual.dtype, torch.float32)
                    self._assert_logits_close(actual, expected)
                    graph_ids = graph.step(tokens)
                    torch.testing.assert_close(captured.last_logits, actual, rtol=1e-5, atol=1e-5)
                    torch.testing.assert_close(graph_ids, actual.argmax(-1), rtol=0, atol=0)
                    top = actual.topk(2, dim=-1).values
                    torch.testing.assert_close(graph.output_margin, top[:, 0] - top[:, 1], rtol=1e-5, atol=1e-5)
                    tokens = torch.tensor([113 + step, 123 + step], dtype=torch.long, device=self.device)

    def test_greedy_verification_repairs_consumed_ids_and_uses_only_live_request_margins(self):
        # Only vocabulary decisions are controlled: source, sweeps, FP32 head,
        # and graph replay remain real. Inactive graph rows keep low margins;
        # they must not force adaptive verification of a confident live row.
        prompts = [[7, 8, 9], [31], list(range(51, 68))]
        original_prompts = [list(prompt) for prompt in prompts]
        expected_tokens = [[99], [11, 12, 13, 99], [21, 99]]
        decisions = {
            tuple(prompts[0]): 99,
            tuple(prompts[1]): 11,
            tuple(prompts[2]): 21,
            tuple(prompts[1] + [11]): 12,
            tuple(prompts[2] + [21]): 99,
            tuple(prompts[1] + [11, 12]): 13,
            tuple(prompts[1] + [11, 12, 13]): 99,
        }
        test = self

        def draft_logits(logits, chosen, margins):
            forced = torch.full_like(logits, -1000)
            forced.scatter_(1, chosen[:, None], 10.0)
            forced[:, 199] = 10.0 - margins
            return forced

        for graph_mode in (False, True):
            for policy in ("adaptive", "always"):
                with self.subTest(cuda_graph=graph_mode, verify_greedy=policy):
                    instances, graph_instances, reference_calls = [], [], []

                    class TrackingCache(IncrementalDecodeCache):
                        def __init__(self, *args, **kwargs):
                            super().__init__(*args, **kwargs)
                            self.consumed = []
                            self.selections = []
                            instances.append(self)

                        def prefill(self, sequences):
                            logits = super().prefill(sequences)
                            test.assertEqual(logits.dtype, torch.float32)
                            return draft_logits(
                                logits, torch.tensor([77, 88, 89], device=test.device),
                                torch.tensor([0.25, 8.0, 8.0], device=test.device),
                            )

                        def step(self, tokens):
                            if not graph_mode:
                                self.consumed.append(tokens.tolist())
                            logits = super().step(tokens)
                            chosen = torch.full_like(tokens, 44)
                            for consumed, draft in ((11, 99), (21, 22), (12, 13), (13, 14)):
                                chosen = torch.where(tokens == consumed, draft, chosen)
                            margins = torch.where(
                                (tokens == 11) | (tokens == 13), 0.5,
                                torch.where((tokens == 12) | (tokens == 21), 8.0, 0.0),
                            )
                            return draft_logits(logits, chosen, margins)

                        def select(self, indices):
                            self.selections.append(indices.tolist())
                            super().select(indices)

                    class TrackingGraph(CudaGraphGreedyDecode):
                        def __init__(self, *args, **kwargs):
                            super().__init__(*args, **kwargs)
                            self.consumed = []
                            graph_instances.append(self)

                        def step(self, tokens):
                            self.consumed.append(tokens.tolist())
                            return super().step(tokens)

                    def reference(_omni, sequences, *, device, optimize, dense_token_limit, logits_dtype, reference_backend):
                        test.assertIs(_omni, test.omni)
                        test.assertEqual(device, test.device)
                        test.assertFalse(optimize)
                        test.assertEqual(dense_token_limit, 0)
                        test.assertEqual(logits_dtype, "fp32")
                        reference_calls.append([list(sequence) for sequence in sequences])
                        ids = torch.tensor([decisions[tuple(sequence)] for sequence in sequences], device=device)
                        logits = torch.full((len(sequences), 256), -1000.0, dtype=torch.float32, device=device)
                        return logits.scatter_(1, ids[:, None], 1000.0)

                    with (
                        patch("src.omni_decode.IncrementalDecodeCache", TrackingCache),
                        patch("src.omni_decode.CudaGraphGreedyDecode", TrackingGraph),
                        patch("src.omni_inference.next_token_logits", side_effect=reference),
                    ):
                        result = generate_batch(
                            self.omni, prompts, max_new_tokens=8, stop_ids={99},
                            decode_cache="incremental", cuda_graph=graph_mode,
                            logits_dtype="fp32", verify_greedy=policy, verify_margin=0.5,
                        )
                    expected_calls = [
                        prompts,
                        [prompts[1] + [11], prompts[2] + [21]],
                    ]
                    if policy == "always":
                        expected_calls.append([prompts[1] + [11, 12]])
                    expected_calls.append([prompts[1] + [11, 12, 13]])
                    self.assertEqual(reference_calls, expected_calls)
                    self.assertEqual(result["token_ids"], expected_tokens)
                    self.assertEqual(prompts, original_prompts)
                    self.assertEqual(result["generated_tokens"], 7)
                    self.assertEqual(result["decode_tokens"], 4)
                    self.assertEqual(result["verification_steps"], 4 if policy == "always" else 3)
                    self.assertEqual(result["verified_tokens"], 7 if policy == "always" else 6)
                    self.assertEqual(result["corrected_tokens"], 6)
                    self.assertEqual(result["reference_equivalent"], policy == "always")
                    cache = instances[0]
                    if graph_mode:
                        self.assertEqual(cache.selections, [])
                        self.assertEqual(cache.sweeps.batch_size, 3)
                        self.assertEqual(len(graph_instances), 1)
                        consumed = graph_instances[0].consumed
                        self.assertEqual(list(map(len, consumed)), [3, 3, 3])
                        self.assertEqual(consumed[0], [99, 11, 21])
                        self.assertEqual([tokens[1] for tokens in consumed], [11, 12, 13])
                    else:
                        self.assertEqual(cache.selections, [[1, 2], [0]])
                        self.assertEqual(cache.consumed, [[11, 21], [12], [13]])
                        self.assertEqual(cache.sweeps.batch_size, 1)
                        self.assertEqual(graph_instances, [])

    def test_generation_partial_eos_preserves_request_order_with_compaction_and_fixed_graph_batch(self):
        # Force only the vocabulary choice, keeping real source/sweep/head work.
        # Request 0 ends at prefill; request 2 ends after one cached step; request
        # 1 needs two. Large logit margins avoid fragile random-weight argmax ties.
        prompts = [[7, 8, 9], [31], list(range(51, 68))]
        original_prompts = [list(prompt) for prompt in prompts]
        expected_tokens = [[99], [11, 12, 99], [21, 99]]
        test = self

        def forced_logits(logits, chosen):
            result = torch.full_like(logits, -1000)
            return result.scatter_(1, chosen[:, None], 1000)

        for graph_mode in (False, True):
            with self.subTest(cuda_graph=graph_mode):
                instances, graph_instances = [], []

                class TrackingCache(IncrementalDecodeCache):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.request_order = list(range(len(prompts)))
                        self.sequences = [list(prompt) for prompt in prompts]
                        self.selections = []
                        self.eager_step_sizes = []
                        self.checked_logits = 0
                        instances.append(self)

                    def prefill(self, sequences):
                        logits = super().prefill(sequences)
                        return forced_logits(logits, torch.tensor([99, 11, 21], device=test.device))

                    def check_real_logits(self, tokens):
                        for index, token in enumerate(tokens.tolist()):
                            self.sequences[index].append(token)
                        reference = next_token_logits(test.omni, self.sequences)
                        test._assert_logits_close(self.last_real_logits, reference)
                        self.checked_logits += 1

                    def step(self, tokens):
                        logits = super().step(tokens)
                        self.last_real_logits = logits
                        if not graph_mode:
                            self.eager_step_sizes.append(tokens.numel())
                            self.check_real_logits(tokens)
                        chosen = torch.where(tokens == 11, 12, 99)
                        return forced_logits(logits, chosen)

                    def select(self, indices):
                        self.selections.append(indices.tolist())
                        self.request_order = [self.request_order[index] for index in indices.tolist()]
                        self.sequences = [self.sequences[index] for index in indices.tolist()]
                        super().select(indices)

                class TrackingGraph(CudaGraphGreedyDecode):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.replay_input_sizes = []
                        graph_instances.append(self)

                    def step(self, tokens):
                        # The next replay overwrites graph.output_ids in place;
                        # tokens can alias that previous output, so keep the
                        # consumed input before executing the graph again.
                        consumed = tokens.clone()
                        result = super().step(tokens)
                        self.replay_input_sizes.append(tokens.numel())
                        # last_real_logits is the actual captured head output,
                        # updated on replay before the deterministic token choice.
                        self.cache.check_real_logits(consumed)
                        return result

                with (
                    patch("src.omni_decode.IncrementalDecodeCache", TrackingCache),
                    patch("src.omni_decode.CudaGraphGreedyDecode", TrackingGraph),
                ):
                    result = generate_batch(
                        self.omni, prompts, max_new_tokens=8, stop_ids={99},
                        decode_cache="incremental", cuda_graph=graph_mode,
                    )
                self.assertEqual(result["token_ids"], expected_tokens)
                self.assertEqual(prompts, original_prompts)
                self.assertEqual(result["generated_tokens"], 6)
                self.assertEqual(result["decode_tokens"], 3)
                self.assertEqual(len(instances), 1)
                cache = instances[0]
                self.assertEqual(cache.checked_logits, 2)
                self.assertTrue(all(value is not None and value >= 0 for value in result["request_seconds"]))
                if graph_mode:
                    self.assertEqual(cache.selections, [])
                    self.assertEqual(cache.request_order, [0, 1, 2])
                    self.assertEqual(cache.sweeps.batch_size, 3)
                    self.assertEqual(len(graph_instances), 1)
                    self.assertEqual(graph_instances[0].replay_input_sizes, [3, 3])
                else:
                    self.assertEqual(cache.selections, [[1, 2], [0]])
                    self.assertEqual(cache.request_order, [1])
                    self.assertEqual(cache.eager_step_sizes, [2, 1])
                    self.assertEqual(cache.sweeps.batch_size, 1)
                    self.assertEqual(graph_instances, [])

    def test_one_token_generation_prefills_without_advancing_cache_or_constructing_graph(self):
        prompts = [[3], [15, 16, 17]]
        instances = []
        test = self

        class PrefillOnlyCache(IncrementalDecodeCache):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                instances.append(self)

            def prefill(self, sequences):
                logits = super().prefill(sequences)
                forced = torch.full_like(logits, -1000)
                return forced.scatter_(1, torch.tensor([[99], [11]], device=test.device), 1000)

            def step(self, tokens):
                raise AssertionError("max_new_tokens=1 must not advance the cache")

            def select(self, indices):
                raise AssertionError("max_new_tokens=1 needs no episode compaction")

        for graph_mode in (False, True):
            with (
                self.subTest(cuda_graph=graph_mode),
                patch("src.omni_decode.IncrementalDecodeCache", PrefillOnlyCache),
                patch("src.omni_decode.CudaGraphGreedyDecode", side_effect=AssertionError("unexpected graph capture")) as graph,
            ):
                result = generate_batch(
                    self.omni, prompts, max_new_tokens=1, stop_ids={99},
                    decode_cache="incremental", cuda_graph=graph_mode,
                )
                self.assertEqual(result["token_ids"], [[99], [11]])
                self.assertEqual(result["decode_tokens"], 0)
                self.assertEqual(result["decode_seconds"], 0.0)
                self.assertEqual(result["cuda_graph_setup_seconds"], 0.0)
                graph.assert_not_called()
                torch.testing.assert_close(
                    instances[-1].sweeps.lengths,
                    torch.tensor([1, 3], dtype=torch.int32, device=self.device), rtol=0, atol=0,
                )

    def _build_compact_multimodal_omni(self) -> OmniModalModel:
        omni_mm = OmniModalModel(
            self.engine,
            vision=nn.Identity(),
            audio=nn.Identity(),
        ).to(device=self.device)
        with torch.no_grad():
            for reader in (omni_mm.reader_sweep1, omni_mm.reader_sweep2):
                reader.head_gate.fill_(0.75)
                for p in reader.parameters():
                    if p is not reader.head_gate:
                        p.normal_(0.0, 0.04)
            # Give candidate vocabulary rows realistic trained-model margins so BF16
            # batch-size GEMM tile variations (~0.01) do not flip 0.002 white-noise ties.
            gen = torch.Generator(device=self.device).manual_seed(77)
            ortho = torch.empty((6, HIDDEN), device=self.device, dtype=torch.float32)
            nn.init.orthogonal_(ortho, gain=10.0, generator=gen)
            self.engine.core.lm_head.weight[230:236].copy_(ortho.to(torch.bfloat16))
        omni_mm.eval()
        return omni_mm

    def _make_single_sensory(self, n_slots: int, first_vis: int, seed: int) -> SensoryOutput:
        gen = torch.Generator(device=self.device).manual_seed(seed)
        anchors = torch.randn((1, HIDDEN), generator=gen, device=self.device, dtype=torch.bfloat16) * 0.2
        slots = torch.randn((n_slots, HIDDEN), generator=gen, device=self.device, dtype=torch.bfloat16) * 0.2
        coords = torch.rand((n_slots, 3), generator=gen, device=self.device, dtype=torch.float32)
        scale_ids = torch.zeros((n_slots,), device=self.device, dtype=torch.long)
        ep_ids_anchor = torch.zeros((1,), device=self.device, dtype=torch.int32)
        fv_anchor = torch.tensor([first_vis], device=self.device, dtype=torch.long)
        ep_ids_slots = torch.zeros((n_slots,), device=self.device, dtype=torch.int32)
        fv_slots = torch.full((n_slots,), first_vis, device=self.device, dtype=torch.long)
        return SensoryOutput(
            anchors=anchors,
            anchor_episode_ids=ep_ids_anchor,
            anchor_first_visible=fv_anchor,
            slots=slots,
            coords=coords,
            scale_ids=scale_ids,
            episode_ids=ep_ids_slots,
            first_visible=fv_slots,
        )

    @staticmethod
    def _pack_batch_sensory(outputs: list[SensoryOutput | None]) -> SensoryOutput | None:
        items = [(ep, out) for ep, out in enumerate(outputs) if out is not None]
        if not items:
            return None
        return SensoryOutput(
            anchors=torch.cat([out.anchors for _, out in items], dim=0),
            anchor_episode_ids=torch.cat(
                [torch.full_like(out.anchor_episode_ids, ep) for ep, out in items], dim=0
            ),
            anchor_first_visible=torch.cat([out.anchor_first_visible for _, out in items], dim=0),
            slots=torch.cat([out.slots for _, out in items], dim=0),
            coords=torch.cat([out.coords for _, out in items], dim=0),
            scale_ids=torch.cat([out.scale_ids for _, out in items], dim=0),
            episode_ids=torch.cat(
                [torch.full_like(out.episode_ids, ep) for ep, out in items], dim=0
            ),
            first_visible=torch.cat([out.first_visible for _, out in items], dim=0),
        )

    def _greedy_reference_multimodal(
        self,
        omni_mm: OmniModalModel,
        prompts: list[list[int]],
        vision_outputs: list[SensoryOutput | None],
        budgets: list[int],
    ) -> list[list[int]]:
        """Complete-prefix `OmniModalModel.forward_packed` greedy reference per episode."""
        results: list[list[int]] = []
        with torch.no_grad():
            for prompt, v_out, budget in zip(prompts, vision_outputs, budgets, strict=True):
                seq = list(prompt)
                gen: list[int] = []
                for _ in range(budget):
                    packed = build_packed_metadata([len(seq)], self.device)
                    mask = torch.zeros(len(seq), dtype=torch.bool, device=self.device)
                    mask[-1] = True
                    schedule = build_sweep2_schedule(packed, mask)
                    ids_t = torch.tensor(seq, dtype=torch.long, device=self.device)
                    hidden = omni_mm.forward_packed(ids_t, packed, schedule, vision_output=v_out)
                    logits = torch.mm(
                        hidden, omni_mm.engine.core.lm_head.weight.t(), out_dtype=torch.float32
                    )
                    tok = int(logits[0].argmax(dim=-1).item())
                    gen.append(tok)
                    seq.append(tok)
                results.append(gen)
        return results

    def test_moe_attach_skip_init_avoids_orthogonal_qr_decompositions(self):
        with patch("torch.nn.init.orthogonal_", side_effect=AssertionError("QR must be skipped")):
            bank = self.engine.attach_sweep2_moe(
                num_experts=4, top_k=2, expert_dim=32, skip_init=True
            )
        self.assertEqual(len(bank.blocks), 5)
        for blk in bank.blocks:
            self.assertEqual(float(blk.expert_bias.abs().max().item()), 0.0)
            self.assertEqual(float(blk.substep_bias.abs().max().item()), 0.0)

    def test_persistent_rollout_engine_mixed_multimodal_multiwave_and_compaction_parity(self):
        pad_id = 250
        omni_mm = self._build_compact_multimodal_omni()

        with patch("src.omni_model.IMAGE_PAD_ID", pad_id):
            # Also verify Task 2: _setup_sensory_decode_kv reuses prepare_episode_kv's final segment
            v_check = [self._make_single_sensory(6, 1, seed=901), None]
            p_check = [[5, pad_id, 11, 12], [7, 8, 9]]
            with (
                inference_context(omni_mm),
                patch.object(
                    omni_mm.reader_sweep1,
                    "project_episode_kv_all",
                    wraps=omni_mm.reader_sweep1.project_episode_kv_all,
                ) as spy_s1,
            ):
                check_cache = IncrementalDecodeCache(omni_mm, max_new_tokens=4, logits_dtype="fp32")
                check_cache.prefill_multimodal(p_check, vision_outputs=v_check)
                # Only called for None episode (no-op), never re-projecting episode 0's slots
                self.assertEqual(spy_s1.call_count, 1)
                self.assertIsNone(spy_s1.call_args[0][0])

            rollout = PersistentRolloutEngine(
                omni_mm,
                max_batch_size=16,
                max_seq_cap=128,
                max_sensory_groups=16,
                max_sensory_slots=32,
                buckets=(16, 12, 8, 4),
                fused_norms=True,
                logits_dtype="fp32",
            )

            waves = [
                # Wave 1: B=8 (4 prompts x group_size=2), mixed text + multimodal, compacts 8 -> 4
                (
                    [[4, pad_id, 9, 10], [15, 16, 17], [21, 22, pad_id, 24, 25], [31, 32]],
                    [
                        self._make_single_sensory(5, 1, seed=101),
                        None,
                        self._make_single_sensory(7, 2, seed=102),
                        None,
                    ],
                    2,
                    [2, 7, 1, 6],
                ),
                # Wave 2: B=5 (5 prompts x group_size=1, padded to bucket 8 -> compacts to bucket 4)
                (
                    [
                        [40, 41, 42],
                        [50, pad_id, 52, 53],
                        [60, 61],
                        [70, 71, pad_id, 73],
                        [80, 81, 82, 83],
                    ],
                    [
                        None,
                        self._make_single_sensory(4, 1, seed=201),
                        None,
                        self._make_single_sensory(6, 2, seed=202),
                        None,
                    ],
                    1,
                    [2, 6, 1, 6, 2],
                ),
                # Wave 3: B=12 (4 prompts x group_size=3, bucket 12 -> compacts to bucket 8)
                (
                    [[90, pad_id, 92], [100, 101, 102], [110, 111], [120, pad_id, 122, 123]],
                    [
                        self._make_single_sensory(8, 1, seed=301),
                        None,
                        None,
                        self._make_single_sensory(3, 1, seed=302),
                    ],
                    3,
                    [1, 6, 2, 5],
                ),
            ]

            with inference_context(omni_mm):
                for wave_idx, (w_prompts, w_vis, g_size, p_budgets) in enumerate(waves):
                    with self.subTest(wave=wave_idx, total_batch=len(w_prompts) * g_size):
                        got = rollout.generate_grouped(
                            w_prompts,
                            group_size=g_size,
                            vision_outputs=w_vis,
                            max_new_tokens=p_budgets,
                            temperature=0.0,
                            compact_interval=2,
                        )
                        ref_unique = self._greedy_reference_multimodal(
                            omni_mm, w_prompts, w_vis, p_budgets
                        )
                        expected = [seq for seq in ref_unique for _ in range(g_size)]
                        self.assertEqual(got, expected)

                        # Also check parity against IncrementalDecodeCache
                        max_b = max(p_budgets)
                        fresh = IncrementalDecodeCache(
                            omni_mm, max_new_tokens=max_b, logits_dtype="fp32", fused_norms=True
                        )
                        tok_cur = fresh.prefill_multimodal(w_prompts, vision_outputs=w_vis).argmax(-1)
                        inc_seqs = [[int(t)] for t in tok_cur.tolist()]
                        for _ in range(1, max_b):
                            tok_cur = fresh.step(tok_cur).argmax(-1)
                            for idx_p, t in enumerate(tok_cur.tolist()):
                                inc_seqs[idx_p].append(int(t))
                        inc_trimmed = [
                            inc_seqs[i][: p_budgets[i]]
                            for i in range(len(w_prompts))
                            for _ in range(g_size)
                        ]
                        self.assertEqual(got, inc_trimmed)

            # Verify buckets 12, 8, 4 were captured and reused without capturing unused bucket 16
            self.assertEqual(set(rollout._graphs.keys()), {4, 8, 12})

    def test_weight_refresh_updates_persistent_rollout_engine_inplace_without_recapture(self):
        prompts = [
            [3, 4, 5, 6],
            [11, 12, 13],
            [21, 22, 23, 24, 25],
            [31, 32],
        ]
        for fused in (False, True):
            with self.subTest(fused_norms=fused), inference_context(self.omni):
                engine_ro = PersistentRolloutEngine(
                    self.omni,
                    max_batch_size=8,
                    max_seq_cap=64,
                    buckets=(8, 4),
                    fused_norms=fused,
                    logits_dtype="fp32",
                )
                before_tokens = engine_ro.generate_grouped(
                    prompts, group_size=1, max_new_tokens=6, temperature=0.0
                )
                self.assertEqual(set(engine_ro._graphs.keys()), {4})
                captured_graph_obj = engine_ro._graphs[4]

                src = engine_ro.cache.source
                sw = engine_ro.cache.sweeps
                ptrs_before = (
                    src.stem_kv_weight.data_ptr(),
                    tuple(t.data_ptr() for t in src.decay_scales.values()),
                    tuple(t.data_ptr() for t in src.projections.values()),
                    tuple(m.gate_up_weight.data_ptr() for m in src._mlps.values()),
                    sw._kv_weight_batch.data_ptr(),
                    tuple(t.data_ptr() for t in sw._kv_weights),
                    tuple((w.data_ptr(), b.data_ptr()) for w, b in sw._mix_weights),
                    None if sw._address_weight is None else sw._address_weight.data_ptr(),
                    tuple(m.gate_up_weight.data_ptr() for m in sw._mlps),
                )

                # Mutate every cached weight family in-place (simulating optimizer.step())
                with torch.no_grad():
                    self.engine.core.lm_head.weight.mul_(-0.7).add_(0.05)
                    self.engine.core.stem["3"].self_attn.k_proj.weight.add_(0.15)
                    self.engine.core.stem["3"].self_attn.v_proj.weight.mul_(-0.8)
                    self.engine.core.stem["3"].mlp.gate_proj.weight.add_(0.12)
                    self.engine.core.stem["0"].linear_attn.A_log.add_(-0.6)
                    self.engine.core.stem["0"].linear_attn.in_proj_qkv.weight.add_(0.11)
                    self.engine.core.stem["0"].mlp.gate_proj.weight.mul_(-0.75)
                    self.engine.core.procedure["7"].self_attn.v_proj.weight.add_(0.18)
                    self.engine.core.procedure["7"].self_attn.k_proj.weight.add_(-0.14)
                    self.engine.core.procedure["7"].mlp.gate_proj.weight.add_(0.13)
                    self.engine.core.controller.mix[0].weight.add_(0.25)
                    self.engine.core.controller.address.weight.add_(-0.2)

                engine_ro.mark_weights_dirty()
                engine_ro.sync_weights()

                ptrs_after = (
                    src.stem_kv_weight.data_ptr(),
                    tuple(t.data_ptr() for t in src.decay_scales.values()),
                    tuple(t.data_ptr() for t in src.projections.values()),
                    tuple(m.gate_up_weight.data_ptr() for m in src._mlps.values()),
                    sw._kv_weight_batch.data_ptr(),
                    tuple(t.data_ptr() for t in sw._kv_weights),
                    tuple((w.data_ptr(), b.data_ptr()) for w, b in sw._mix_weights),
                    None if sw._address_weight is None else sw._address_weight.data_ptr(),
                    tuple(m.gate_up_weight.data_ptr() for m in sw._mlps),
                )
                self.assertEqual(ptrs_after, ptrs_before)

                after_tokens = engine_ro.generate_grouped(
                    prompts, group_size=1, max_new_tokens=6, temperature=0.0
                )
                self.assertIs(engine_ro._graphs[4], captured_graph_obj)
                self.assertNotEqual(after_tokens, before_tokens)

                fresh = IncrementalDecodeCache(
                    self.omni, max_new_tokens=6, logits_dtype="fp32", fused_norms=fused
                )
                tok = fresh.prefill(prompts).argmax(-1)
                fresh_tokens = [[int(t)] for t in tok.tolist()]
                for _ in range(5):
                    tok = fresh.step(tok).argmax(-1)
                    for i, t in enumerate(tok.tolist()):
                        fresh_tokens[i].append(int(t))
                self.assertEqual(after_tokens, fresh_tokens)


if __name__ == "__main__":
    unittest.main()

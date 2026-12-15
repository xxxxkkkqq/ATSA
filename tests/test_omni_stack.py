# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Host and actual-CUDA acceptance checks for the Omni model stack."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
import subprocess
import tempfile
import unittest

import torch
from torch import nn

from src.omni_audio import AudioMerger
from src.omni_checkpoint import (
    InvalidOmniCheckpoint,
    load_omni_checkpoint,
    save_omni_checkpoint,
)
from src.omni_core import (
    OmniLanguageEngine,
    _SegmentedMemoryPrefix,
    build_packed_metadata,
    build_sweep2_schedule,
    load_language_parent_engine,
)
from src.omni_model import OmniModalModel, SensoryBank, SensoryReader3D
from src.omni_vision import SensoryOutput, OmniVisionBranch

ROOT = Path(__file__).resolve().parents[1]
PARENT_MANIFEST = Path("/data/turing-language-lab/omni-modal/parents/parent-manifest.json")


class _EmptyBranch(nn.Module):
    """Dependency-injection placeholder for tests that exercise only the packed reader."""


class OmniHostContractTest(unittest.TestCase):
    def test_parent_schema_matches_the_local_engine_parameter_tree(self):
        manifest = json.loads(PARENT_MANIFEST.read_text(encoding="utf-8"))["language_parent"]
        with torch.device("meta"):
            engine = OmniLanguageEngine()
        parameters = dict(engine.named_parameters())
        expected = {row["name"]: row for row in manifest["parameters"]}
        self.assertEqual(len(parameters), 348)
        self.assertEqual(set(parameters), set(expected))
        self.assertEqual(sum(parameter.numel() for parameter in parameters.values()), 758737774)
        for name, parameter in parameters.items():
            self.assertEqual(list(parameter.shape), expected[name]["shape"], name)
            self.assertEqual(str(parameter.dtype), expected[name]["dtype"], name)
        self.assertIs(engine.core.lm_head.weight, engine.core.embed_tokens.weight)

    def test_no_cpu_fallback_for_packed_execution_or_checkpoint_restore(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            build_packed_metadata([1], torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "CUDA"):
            load_language_parent_engine(device="cpu")

    def test_tokenizer_pad_ids_match_local_tokenizer(self):
        config = json.loads((ROOT / "models/qwen3.5-0.8b-base/tokenizer_config.json").read_text())
        added = config.get("added_tokens_decoder", {})
        ids_by_token = {row["content"]: int(token_id) for token_id, row in added.items()}
        self.assertEqual(ids_by_token["<|image_pad|>"], 248056)
        self.assertEqual(ids_by_token["<|video_pad|>"], 248057)
        self.assertEqual(ids_by_token["<|audio_pad|>"], 248076)

    def test_chunked_segmented_memory_prefix_matches_unchunked_forward_and_backward_on_cpu(self):
        torch.manual_seed(20261205)
        n = 53
        beta_base = (torch.rand((n, 2), dtype=torch.float32) * 0.4).requires_grad_(True)
        payload_base = torch.randn((n, 1024), dtype=torch.float32, requires_grad=True)
        starts = torch.zeros(n, dtype=torch.bool)
        for idx in (0, 11, 12, 24, 39):
            starts[idx] = True
        cotangent = torch.randn((n, 2, 1024), dtype=torch.float32)

        out_ref = _SegmentedMemoryPrefix.apply(beta_base, payload_base, starts, None)
        (out_ref * cotangent).sum().backward()

        for chunk_size in (7, 11, 16, 24):
            beta_chk = beta_base.detach().clone().requires_grad_(True)
            payload_chk = payload_base.detach().clone().requires_grad_(True)
            out_chk = _SegmentedMemoryPrefix.apply(beta_chk, payload_chk, starts, chunk_size)
            torch.testing.assert_close(out_chk, out_ref, rtol=1e-5, atol=1e-6)
            (out_chk * cotangent).sum().backward()
            torch.testing.assert_close(beta_chk.grad, beta_base.grad, rtol=5e-5, atol=5e-5)
            torch.testing.assert_close(payload_chk.grad, payload_base.grad, rtol=5e-5, atol=5e-5)


@unittest.skipUnless(torch.cuda.is_available(), "Omni numerical acceptance requires CUDA")
class OmniCudaAcceptanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_bf16_supported():
            raise unittest.SkipTest("selected CUDA device does not support BF16")
        cls.device = torch.device("cuda:0")
        cls.engine = load_language_parent_engine()
        cls.engine.eval()

    @classmethod
    def tearDownClass(cls):
        del cls.engine
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def test_selected_parent_loads_exactly_and_keeps_tied_head(self):
        self.assertEqual(len(list(self.engine.parameters())), 348)
        self.assertEqual(sum(value.numel() for value in self.engine.parameters()), 758737774)
        self.assertIs(self.engine.core.lm_head.weight, self.engine.core.embed_tokens.weight)
        self.assertTrue(all(value.device == self.device for value in self.engine.parameters()))

    def test_packed_engine_runs_complete_history_and_isolates_episodes(self):
        lengths = [4, 3]
        packed = build_packed_metadata(lengths, self.device)
        targets = torch.tensor(
            [False, True, True, False, False, True, False], dtype=torch.bool, device=self.device
        )
        schedule = build_sweep2_schedule(packed, targets, coalesce_gap=1)
        self.assertEqual(schedule.active_indices.tolist(), [1, 2, 5])
        self.assertEqual(schedule.loss_subindices.tolist(), [0, 1, 2])
        self.assertEqual(schedule.spans, ((0, 1, 3), (4, 1, 2)))
        token_ids = torch.tensor([1, 17, 29, 31, 8, 15, 23], dtype=torch.long, device=self.device)
        with torch.no_grad():
            hidden = self.engine.forward_packed(packed, schedule, input_ids=token_ids)
        self.assertEqual(tuple(hidden.shape), (3, 1024))
        self.assertTrue(bool(torch.isfinite(hidden).all()))
        future_changed = token_ids.clone()
        future_changed[3] = 47
        other_episode_changed = token_ids.clone()
        other_episode_changed[0] = 51
        with torch.no_grad():
            future_hidden = self.engine.forward_packed(packed, schedule, input_ids=future_changed)
            other_episode_hidden = self.engine.forward_packed(
                packed, schedule, input_ids=other_episode_changed
            )
        torch.testing.assert_close(hidden[:2], future_hidden[:2], rtol=0.0, atol=0.0)
        torch.testing.assert_close(hidden[2:], other_episode_hidden[2:], rtol=0.0, atol=0.0)

    def test_segmented_exclusive_memory_matches_independent_recurrence_and_gradients(self):
        torch.manual_seed(4821)
        beta = (
            torch.rand((6, 2), dtype=torch.float32, device=self.device, requires_grad=True) * 0.35
        )
        beta.retain_grad()
        payload = torch.randn(
            (6, 1024), dtype=torch.float32, device=self.device, requires_grad=True
        )
        starts = torch.tensor([True, False, False, True, False, False], device=self.device)
        actual = _SegmentedMemoryPrefix.apply(beta, payload, starts)

        state = torch.zeros((2, 1024), dtype=torch.float32, device=self.device)
        expected_rows = []
        for index in range(beta.shape[0]):
            if bool(starts[index]):
                state = torch.zeros_like(state)
            expected_rows.append(state)
            state = (1.0 - beta[index, :, None]) * state + beta[index, :, None] * payload[index]
        expected = torch.stack(expected_rows)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-6)

        cotangent = torch.randn_like(actual)
        (actual * cotangent).sum().backward()
        beta_grad = beta.grad.detach().clone()
        payload_grad = payload.grad.detach().clone()
        beta_reference = beta.detach().clone().requires_grad_(True)
        payload_reference = payload.detach().clone().requires_grad_(True)
        state = torch.zeros((2, 1024), dtype=torch.float32, device=self.device)
        reference_rows = []
        for index in range(beta_reference.shape[0]):
            if bool(starts[index]):
                state = torch.zeros_like(state)
            reference_rows.append(state)
            state = (1.0 - beta_reference[index, :, None]) * state + beta_reference[
                index, :, None
            ] * payload_reference[index]
        reference = torch.stack(reference_rows)
        (reference * cotangent).sum().backward()
        torch.testing.assert_close(beta_grad, beta_reference.grad, rtol=0.0, atol=1e-5)
        torch.testing.assert_close(payload_grad, payload_reference.grad, rtol=0.0, atol=1e-5)

        singleton_beta = torch.rand((1, 2), device=self.device)
        singleton_payload = torch.randn((1, 1024), device=self.device)
        singleton = _SegmentedMemoryPrefix.apply(
            singleton_beta, singleton_payload, torch.ones(1, dtype=torch.bool, device=self.device)
        )
        self.assertEqual(int(torch.count_nonzero(singleton)), 0)

    def test_long_context_chunking_matches_unchunked_forward_and_all_348_parameter_gradients(self):
        torch.manual_seed(7719)
        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        if free_bytes < 4 * 1024**3:
            self.skipTest("full 759M backward check skipped while background GPU training holds VRAM; covered by tests.test_omni_long_context")
        lengths = [19, 26]
        n = sum(lengths)
        packed = build_packed_metadata(lengths, self.device)
        targets = torch.zeros(n, dtype=torch.bool, device=self.device)
        for pos in (4, 5, 16, 18, 25, 26, 41, 44):
            targets[pos] = True
        schedule = build_sweep2_schedule(packed, targets, coalesce_gap=4)
        token_ids = torch.randint(10, 4096, (n,), dtype=torch.long, device=self.device)
        cotangent = torch.randn(
            (schedule.active_indices.numel(), 1024), dtype=torch.bfloat16, device=self.device
        )
        prev_grad = {name: param.requires_grad for name, param in self.engine.named_parameters()}
        was_training = self.engine.training

        try:
            self.engine.requires_grad_(True)
            self.engine.train()

            self.engine.configure_long_context_chunking(False)
            self.engine.zero_grad(set_to_none=True)
            out_base = self.engine.forward_packed(packed, schedule, input_ids=token_ids)
            (out_base.float() * cotangent.float()).sum().backward()
            grads_base = {
                name: None if param.grad is None else param.grad.detach().cpu()
                for name, param in self.engine.named_parameters()
            }
            self.assertEqual(len(grads_base), 348)

            self.engine.configure_long_context_chunking(
                True,
                source_checkpoint_group=4,
                sweep1_token_chunk=16,
                memory_scan_chunk=13,
            )
            self.engine.zero_grad(set_to_none=True)
            out_chunked = self.engine.forward_packed(packed, schedule, input_ids=token_ids)
            (out_chunked.float() * cotangent.float()).sum().backward()
            grads_chunked = {
                name: None if param.grad is None else param.grad.detach().cpu()
                for name, param in self.engine.named_parameters()
            }

            fwd_cos = torch.nn.functional.cosine_similarity(
                out_chunked.float().flatten(), out_base.float().flatten(), dim=0
            ).item()
            self.assertGreater(fwd_cos, 0.9999)
            torch.testing.assert_close(out_chunked.float(), out_base.float(), rtol=4e-2, atol=0.25)
            # Exact bitwise match under matching grad_mode when token count stays inside a single Sweep-1/memory chunk
            self.engine.configure_long_context_chunking(False)
            with torch.no_grad():
                out_base_ng = self.engine.forward_packed(packed, schedule, input_ids=token_ids)
            self.engine.configure_long_context_chunking(
                True,
                source_checkpoint_group=4,
                sweep1_token_chunk=64,
                memory_scan_chunk=64,
            )
            with torch.no_grad():
                out_grouped_only = self.engine.forward_packed(packed, schedule, input_ids=token_ids)
            torch.testing.assert_close(out_grouped_only, out_base_ng, rtol=0.0, atol=0.0)
            torch.testing.assert_close(out_grouped_only.float(), out_base.float(), rtol=4e-2, atol=0.25)

            for name in grads_base:
                if grads_base[name] is None and grads_chunked[name] is None:
                    continue
                self.assertTrue(bool(torch.isfinite(grads_chunked[name]).all()), name)
                g_ref = grads_base[name].float()
                g_chk = grads_chunked[name].float()
                if g_ref.norm().item() > 1e-6:
                    cos = torch.nn.functional.cosine_similarity(
                        g_chk.flatten(), g_ref.flatten(), dim=0
                    ).item()
                    self.assertGreater(cos, 0.999, f"{name} cosine={cos}")
        finally:
            self.engine.configure_long_context_chunking(False)
            self.engine.zero_grad(set_to_none=True)
            for name, param in self.engine.named_parameters():
                param.requires_grad_(prev_grad[name])
            self.engine.train(was_training)
            torch.cuda.empty_cache()

    def test_sensory_reader_blocks_future_and_cross_episode_slots_and_gradients(self):
        torch.manual_seed(91)
        reader = SensoryReader3D().to(self.device)
        with torch.no_grad():
            reader.head_gate.copy_(torch.linspace(0.2, 0.7, 8, device=self.device))
        queries = torch.randn(
            (10, 1024), dtype=torch.bfloat16, device=self.device, requires_grad=True
        )
        query_episodes = torch.tensor([0] * 5 + [1] * 5, dtype=torch.int32, device=self.device)
        query_positions = torch.tensor(list(range(5)) * 2, dtype=torch.long, device=self.device)
        slots = torch.randn(
            (3, 1024), dtype=torch.bfloat16, device=self.device, requires_grad=True
        )
        bank = SensoryBank(
            slots=slots,
            coords=torch.tensor(
                [[0.2, 0.5, 0.5], [0.8, 0.2, 0.7], [0.5, 0.5, 0.5]],
                dtype=torch.float32,
                device=self.device,
            ),
            scale_ids=torch.tensor([0, 1, 2], dtype=torch.long, device=self.device),
            episode_ids=torch.tensor([0, 0, 1], dtype=torch.int32, device=self.device),
            first_visible=torch.tensor([1, 3, 0], dtype=torch.long, device=self.device),
        )
        first = reader(queries, query_episodes, query_positions, [5, 5], bank)
        changed_slots = slots.detach().clone()
        changed_slots[1].add_(12.0)
        changed_bank = SensoryBank(
            slots=changed_slots,
            coords=bank.coords,
            scale_ids=bank.scale_ids,
            episode_ids=bank.episode_ids,
            first_visible=bank.first_visible,
        )
        second = reader(queries, query_episodes, query_positions, [5, 5], changed_bank)
        torch.testing.assert_close(first[:3], second[:3], rtol=0.0, atol=0.0)
        torch.testing.assert_close(first[5:], second[5:], rtol=0.0, atol=0.0)
        self.assertFalse(torch.equal(first[3:5], second[3:5]))
        self.assertTrue(torch.equal(first[0], queries[0]))
        changed_episode_zero = slots.detach().clone()
        changed_episode_zero[0].sub_(9.0)
        isolated_bank = SensoryBank(
            slots=changed_episode_zero,
            coords=bank.coords,
            scale_ids=bank.scale_ids,
            episode_ids=bank.episode_ids,
            first_visible=bank.first_visible,
        )
        isolated = reader(queries, query_episodes, query_positions, [5, 5], isolated_bank)
        torch.testing.assert_close(first[5:], isolated[5:], rtol=0.0, atol=0.0)

        reader.zero_grad(set_to_none=True)
        if slots.grad is not None:
            slots.grad = None
        early = reader(queries, query_episodes, query_positions, [5, 5], bank)
        early[:3].float().sum().backward()
        self.assertEqual(int(torch.count_nonzero(slots.grad[1:])), 0)
        self.assertGreater(float(slots.grad[0].abs().sum()), 0.0)

    def test_visual_donor_and_merger_forward_with_attached_merger_gradient(self):
        visual = OmniVisionBranch().to(self.device)
        visual.load_parents()
        frame_pair = torch.rand((3, 2, 64, 64), dtype=torch.bfloat16, device=self.device)
        result = visual.forward_items([frame_pair], [0], [0])
        self.assertEqual(tuple(result.anchors.shape), (16, 1024))
        self.assertEqual(tuple(result.slots.shape), (4, 1024))
        self.assertEqual(result.episode_ids.tolist(), [0] * 4)
        self.assertTrue(
            all(not parameter.requires_grad for parameter in visual.blocks.parameters())
        )
        result.anchors.float().sum().backward()
        self.assertTrue(
            any(parameter.grad is not None for parameter in visual.merger.parameters())
        )
        self.assertTrue(all(parameter.grad is None for parameter in visual.blocks.parameters()))
        with self.assertRaisesRegex(ValueError, "active crops"):
            visual.forward_items([frame_pair], [0], [0], roi_boxes=[None], is_crop=[True])
        del visual
        torch.cuda.empty_cache()

    def test_audio_merger_preserves_cuda_bf16_route(self):
        merger = AudioMerger().to(self.device)
        features = torch.randn(
            (2, 5, 768), dtype=torch.bfloat16, device=self.device, requires_grad=True
        )
        merged = merger(features)
        self.assertEqual(tuple(merged.shape), (2, 3, 1024))
        merged.float().square().mean().backward()
        self.assertIsNotNone(features.grad)
        self.assertTrue(any(parameter.grad is not None for parameter in merger.parameters()))
        with self.assertRaisesRegex(ValueError, "CUDA BF16"):
            merger(torch.zeros((1, 2, 768), dtype=torch.float32, device=self.device))

    def test_anchor_replacement_keeps_episode_order_and_rejects_future_placeholders(self):
        model = OmniModalModel(self.engine, vision=_EmptyBranch(), audio=_EmptyBranch())
        packed = build_packed_metadata([20, 4], self.device)
        input_ids = torch.zeros((24,), dtype=torch.long, device=self.device)
        input_ids[torch.tensor([2, 3], device=self.device)] = 248056
        input_ids[torch.tensor([20], device=self.device)] = 248057
        anchors = torch.stack(
            [
                torch.full((1024,), value, dtype=torch.bfloat16, device=self.device)
                for value in (1, 2, 3)
            ]
        )
        visual_output = SensoryOutput(
            anchors=anchors,
            anchor_episode_ids=torch.tensor([0, 0, 1], dtype=torch.int32, device=self.device),
            anchor_first_visible=torch.tensor([0, 0, 0], dtype=torch.long, device=self.device),
            slots=torch.empty((0, 1024), dtype=torch.bfloat16, device=self.device),
            coords=torch.empty((0, 3), dtype=torch.float32, device=self.device),
            scale_ids=torch.empty((0,), dtype=torch.long, device=self.device),
            episode_ids=torch.empty((0,), dtype=torch.int32, device=self.device),
            first_visible=torch.empty((0,), dtype=torch.long, device=self.device),
        )
        embeds = model.build_multimodal_embeds(input_ids, packed, visual_output)
        torch.testing.assert_close(embeds[2], anchors[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(embeds[3], anchors[1], rtol=0.0, atol=0.0)
        torch.testing.assert_close(embeds[20], anchors[2], rtol=0.0, atol=0.0)
        self.assertTrue(torch.equal(embeds[0], self.engine.core.embed_tokens(input_ids)[0]))
        invalid = SensoryOutput(
            **{
                **visual_output.__dict__,
                "anchor_first_visible": torch.tensor(
                    [4, 0, 0], dtype=torch.long, device=self.device
                ),
            }
        )
        with self.assertRaisesRegex(ValueError, "serialized before"):
            model.build_multimodal_embeds(input_ids, packed, invalid)

    def test_multimodal_forward_routes_gradients_through_merger_and_readers(self):
        torch.manual_seed(613)
        visual = OmniVisionBranch().to(self.device)
        model = OmniModalModel(self.engine, vision=visual, audio=_EmptyBranch()).to(self.device)
        with torch.no_grad():
            model.reader_sweep1.head_gate.fill_(0.4)
            model.reader_sweep2.head_gate.fill_(0.4)
        frames = torch.rand((3, 2, 32, 32), dtype=torch.bfloat16, device=self.device)
        visual_output = visual.forward_items([frames], [0], [0])
        input_ids = torch.zeros((18,), dtype=torch.long, device=self.device)
        input_ids[:16] = 248056
        input_ids[16:] = torch.tensor([17, 29], dtype=torch.long, device=self.device)
        packed = build_packed_metadata([18], self.device)
        target_mask = torch.zeros((18,), dtype=torch.bool, device=self.device)
        target_mask[-2:] = True
        schedule = build_sweep2_schedule(packed, target_mask)
        model.zero_grad(set_to_none=True)
        hidden = model.forward_packed(input_ids, packed, schedule, visual_output)
        loss = hidden.float().square().mean()
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(
            any(parameter.grad is not None for parameter in visual.merger.parameters())
        )
        self.assertTrue(
            any(parameter.grad is not None for parameter in model.reader_sweep1.parameters())
        )
        self.assertTrue(
            any(parameter.grad is not None for parameter in model.reader_sweep2.parameters())
        )
        self.assertTrue(any(parameter.grad is not None for parameter in self.engine.parameters()))
        del model
        del visual
        torch.cuda.empty_cache()

    def test_checkpoint_fresh_instance_restores_model_optimizer_and_rng(self):
        torch.manual_seed(9821)
        random.seed(9812)
        model = nn.Linear(8, 4, bias=False).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        inputs = torch.randn((3, 8), device=self.device)
        model(inputs).square().mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        expected_weights = model.weight.detach().clone()
        cursor = {"updates": 1, "next_episode": 3}
        contract = {"parent": "tiny-cuda-fixture", "schema": "omni-checkpoint-v1"}
        with tempfile.TemporaryDirectory(
            prefix="omni-checkpoint-", dir=ROOT / ".scratch"
        ) as folder:
            checkpoint = Path(folder) / "step-000001"
            save_omni_checkpoint(checkpoint, model, optimizer, cursor, "phase-test", contract)
            expected_python_rng = random.random()
            expected_cpu_rng = torch.rand(4)
            expected_cuda_rng = torch.rand(4, device=self.device)
            random.seed(11)
            torch.manual_seed(12)
            restored = nn.Linear(8, 4, bias=False).to(self.device)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
            with torch.no_grad():
                restored.weight.zero_()
            load_omni_checkpoint(checkpoint, restored, restored_optimizer, contract)
            torch.testing.assert_close(restored.weight, expected_weights, rtol=0.0, atol=0.0)
            self.assertEqual(random.random(), expected_python_rng)
            self.assertTrue(torch.equal(torch.rand(4), expected_cpu_rng))
            self.assertTrue(torch.equal(torch.rand(4, device=self.device), expected_cuda_rng))
            self.assertEqual(len(restored_optimizer.state), 1)
            self.assertEqual(int(restored_optimizer.state[restored.weight]["step"].item()), 1)
            restore_script = "\n".join(
                (
                    "import sys, torch",
                    "from torch import nn",
                    "from pathlib import Path",
                    "from src.omni_checkpoint import load_omni_checkpoint",
                    "model = nn.Linear(8, 4, bias=False).cuda()",
                    "optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)",
                    "load_omni_checkpoint(Path(sys.argv[1]), model, optimizer)",
                    "assert int(optimizer.state[model.weight]['step'].item()) == 1",
                )
            )
            result = subprocess.run(
                [
                    "/home/xkq/miniconda3/envs/train/bin/python",
                    "-B",
                    "-c",
                    restore_script,
                    str(checkpoint),
                ],
                cwd=ROOT,
                env={
                    **os.environ,
                    "PYTHONPATH": str(ROOT),
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
                text=True,
                capture_output=True,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                save_omni_checkpoint(checkpoint, model, optimizer, cursor, "phase-test", contract)
            model_file = checkpoint / "model.safetensors"
            model_file.write_bytes(model_file.read_bytes() + b"corruption")
            with self.assertRaisesRegex(InvalidOmniCheckpoint, "corrupted or unreadable"):
                load_omni_checkpoint(checkpoint, restored, restored_optimizer, contract)

    def test_nonfinite_model_state_cannot_be_published(self):
        model = nn.Linear(2, 2, bias=False).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters())
        with torch.no_grad():
            model.weight[0, 0] = float("nan")
        with tempfile.TemporaryDirectory(
            prefix="omni-nonfinite-", dir=ROOT / ".scratch"
        ) as folder:
            destination = Path(folder) / "invalid"
            with self.assertRaisesRegex(ValueError, "non-finite"):
                save_omni_checkpoint(
                    destination,
                    model,
                    optimizer,
                    {"updates": 0},
                    "phase-test",
                    {"fixture": True},
                )
            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(folder).iterdir()), [])


@unittest.skipUnless(torch.cuda.is_available(), "Mimi/CUDA isolation check requires CUDA")
class SpeechTalkerRouteTest(unittest.TestCase):
    def test_conditioning_is_detached_and_loss_is_finite(self):
        from unittest.mock import patch
        from src.omni_talker import SpeechTalker

        class FrozenCodec(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(
                    torch.zeros((), dtype=torch.float32), requires_grad=False
                )

        device = torch.device("cuda:0")
        with patch("src.omni_talker.MimiModel.from_pretrained", return_value=FrozenCodec()):
            model = SpeechTalker(layers=1).to(device)
        conditioning = torch.randn(
            (3, 1024), dtype=torch.bfloat16, device=device, requires_grad=True
        )
        codes = torch.randint(0, 2048, (3, 8), dtype=torch.long, device=device)
        cu = torch.tensor([0, 2, 3], dtype=torch.int32, device=device)
        starts = torch.tensor([True, False, True], dtype=torch.bool, device=device)
        loss = model.forward_loss(conditioning, codes, cu, 2, starts)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertIsNone(conditioning.grad)
        self.assertTrue(any(parameter.grad is not None for parameter in model.blocks.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in model.mimi.parameters()))


if __name__ == "__main__":
    unittest.main()

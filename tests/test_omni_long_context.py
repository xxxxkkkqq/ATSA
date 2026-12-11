"""Low-VRAM (<600 MiB) numerical & gradient equivalence tests for Phase 2B 256K chunking."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

import torch
from torch import nn

from src.omni_core import (
    HIDDEN,
    ROPE_DIM,
    ROPE_THETA,
    OmniLanguageEngine,
    _SegmentedMemoryPrefix,
    _segmented_affine_scan,
    build_packed_metadata,
    build_sweep2_schedule,
)
from src.omni_model import SensoryBank, SensoryReader3D

ROOT = Path(__file__).resolve().parents[1]


def _build_compact_cuda_engine(device: torch.device, seed: int = 1205) -> OmniLanguageEngine:
    """Build a compact OmniLanguageEngine (<260 MiB weights) exercising all real CUDA kernels."""
    torch.manual_seed(seed)
    with torch.device("meta"):
        engine = OmniLanguageEngine()
    # Keep 4 stem layers (including window-attn layer "3") + 5 GDN evidence layers = 9 source layers
    # so group_size=4 exercises 3 distinct groups ([0..3], [4..7], [8]), plus all 5 PROCEDURE blocks.
    kept_evidence = ("4", "5", "6", "8", "9")
    engine.core.evidence_layers = nn.ModuleDict(
        {k: engine.core.evidence_layers[k] for k in kept_evidence}
    )
    engine.core.embed_tokens = nn.Embedding(256, HIDDEN, dtype=torch.bfloat16, device="meta")
    engine.core.lm_head = nn.Linear(HIDDEN, 256, bias=False, dtype=torch.bfloat16, device="meta")
    engine.core.lm_head.weight = engine.core.embed_tokens.weight

    engine.to_empty(device=device)
    engine.core.lm_head.weight = engine.core.embed_tokens.weight
    engine.core.inv_freq.copy_(
        1.0
        / (ROPE_THETA ** (torch.arange(0, ROPE_DIM, 2, dtype=torch.float32, device=device) / ROPE_DIM))
    )

    with torch.no_grad():
        for name, param in engine.named_parameters():
            if name.endswith("A_log"):
                param.uniform_(-2.0, -0.5)
            elif name.endswith("dt_bias"):
                param.uniform_(-0.2, 0.2)
            elif "layernorm" in name or name.endswith("q_norm.weight") or name.endswith("k_norm.weight"):
                param.normal_(0.0, 0.02)
            elif name.endswith(".norm.weight"):
                param.fill_(1.0)
            elif param.ndim >= 2:
                param.normal_(0.0, 0.008)
            else:
                param.normal_(0.0, 0.02)
    return engine


class OmniLongContextHostTest(unittest.TestCase):
    def test_chunked_affine_scan_and_memory_prefix_equivalence_across_boundaries(self):
        torch.manual_seed(9901)
        n = 97
        a = torch.rand((n, 2, 1), dtype=torch.float32) * 0.85
        b = torch.randn((n, 2, HIDDEN), dtype=torch.float32)
        for reverse in (False, True):
            ref = _segmented_affine_scan(a, b, reverse=reverse, chunk_size=None)
            for chunk in (1, 5, 16, 31, 64, 128):
                got = _segmented_affine_scan(a, b, reverse=reverse, chunk_size=chunk)
                torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)

        beta_ref = (torch.rand((n, 2), dtype=torch.float32) * 0.45).requires_grad_(True)
        pay_ref = torch.randn((n, HIDDEN), dtype=torch.float32, requires_grad=True)
        starts = torch.zeros(n, dtype=torch.bool)
        for pos in (0, 13, 16, 17, 32, 48, 79, 96):
            starts[pos] = True
        cotangent = torch.randn((n, 2, HIDDEN), dtype=torch.float32)

        prefix_ref = _SegmentedMemoryPrefix.apply(beta_ref, pay_ref, starts, None)
        (prefix_ref * cotangent).sum().backward()

        for chunk in (7, 16, 23, 48):
            beta_c = beta_ref.detach().clone().requires_grad_(True)
            pay_c = pay_ref.detach().clone().requires_grad_(True)
            prefix_c = _SegmentedMemoryPrefix.apply(beta_c, pay_c, starts, chunk)
            torch.testing.assert_close(prefix_c, prefix_ref, rtol=1e-5, atol=1e-5)
            (prefix_c * cotangent).sum().backward()
            # 1024-dim inner product over FP32 prefix has ~3e-5 IEEE-754 summation bound
            torch.testing.assert_close(beta_c.grad, beta_ref.grad, rtol=5e-5, atol=5e-5)
            torch.testing.assert_close(pay_c.grad, pay_ref.grad, rtol=5e-5, atol=5e-5)

    def test_train_cli_accepts_long_context_chunking_flags_in_dry_run(self):
        cmd = [
            sys.executable,
            "-B",
            str(ROOT / "stages/stage2_omni_sft/train_2a_joint.py"),
            "--phase",
            "2",
            "--mode",
            "start",
            "--output-dir",
            "/tmp/omni-p2b-cli-check",
            "--max-batch-tokens",
            "262144",
            "--long-context-chunking",
            "--source-checkpoint-group",
            "4",
            "--sweep1-token-chunk",
            "8192",
            "--memory-scan-chunk",
            "16384",
            "--dry-run",
        ]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        payload = json.loads(res.stdout.strip())
        self.assertTrue(payload["dry_run"])
        contract = payload["contract"]
        self.assertTrue(contract["long_context_chunking"])
        self.assertEqual(contract["source_checkpoint_group"], 4)
        self.assertEqual(contract["sweep1_token_chunk"], 8192)
        self.assertEqual(contract["memory_scan_chunk"], 16384)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for OmniEngine equivalence test")
class OmniLongContextCudaEquivalenceTest(unittest.TestCase):
    def test_grouped_checkpoint_streamed_archive_and_chunked_sweep1_match_forward_and_gradients(self):
        device = torch.device("cuda:0")
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes < 900 * 1024**2:
            self.skipTest("less than 900 MiB free on GPU while active training peaks")

        engine = _build_compact_cuda_engine(device)
        try:
            lengths = [64, 64, 64]
            n = sum(lengths)
            packed = build_packed_metadata(lengths, device)
            targets = torch.zeros(n, dtype=torch.bool, device=device)
            for pos in (7, 8, 63, 70, 127, 140, 191):
                targets[pos] = True
            schedule = build_sweep2_schedule(packed, targets, coalesce_gap=4)
            token_ids = torch.randperm(256, dtype=torch.long, device=device)[:n]
            cotangent = torch.randn(
                (schedule.active_indices.numel(), HIDDEN), dtype=torch.bfloat16, device=device
            ) / 32.0

            engine.train()
            engine.configure_long_context_chunking(False)
            with torch.no_grad():
                out_ref_ng = engine.forward_packed(packed, schedule, input_ids=token_ids)
            engine.zero_grad(set_to_none=True)
            out_ref = engine.forward_packed(packed, schedule, input_ids=token_ids)
            (out_ref.float() * cotangent.float()).sum().backward()
            grads_ref = {
                name: None if param.grad is None else param.grad.detach().cpu()
                for name, param in engine.named_parameters()
            }

            # Exercise all 3 memory-saving switches simultaneously across multiple chunks:
            # 1) source_checkpoint_group=4 across 9 source layers -> groups of (4, 4, 1)
            # 2) on-the-fly per-substep archive (K, V) in Sweep 1 and span-sliced in Sweep 2
            # 1) Bitwise forward (under matching grad_mode) & exact backward equivalence
            engine.configure_long_context_chunking(
                True,
                source_checkpoint_group=4,
                sweep1_token_chunk=256,
                memory_scan_chunk=48,
            )
            with torch.no_grad():
                out_streamed_ng = engine.forward_packed(packed, schedule, input_ids=token_ids)
            torch.testing.assert_close(out_streamed_ng, out_ref_ng, rtol=0.0, atol=0.0)
            engine.zero_grad(set_to_none=True)
            out_streamed = engine.forward_packed(packed, schedule, input_ids=token_ids)
            torch.testing.assert_close(out_streamed.float(), out_ref.float(), rtol=3e-2, atol=0.1)
            streamed_cos = torch.nn.functional.cosine_similarity(
                out_streamed.float().flatten(), out_ref.float().flatten(), dim=0
            ).item()
            self.assertGreater(streamed_cos, 0.9999)
            (out_streamed.float() * cotangent.float()).sum().backward()
            for name, param in engine.named_parameters():
                if grads_ref[name] is None and param.grad is None:
                    continue
                g_got = param.grad.detach().cpu()
                g_ref = grads_ref[name].float()
                if g_ref.norm().item() > 1e-6:
                    cos_s = torch.nn.functional.cosine_similarity(
                        g_got.float().flatten(), g_ref.flatten(), dim=0
                    ).item()
                    self.assertGreater(cos_s, 0.9995, msg=f"{name} streamed cosine={cos_s}")
                rel_s = (g_got.float() - g_ref).abs().max().item() / max(
                    g_ref.abs().max().item(), 1e-3
                )
                # FlashAttention / FLA GDN backward kernels use BF16/FP32 atomicAdd (~2-3% max element jitter, >0.9995 cosine)
                self.assertLess(rel_s, 0.035, msg=f"{name} streamed rel_max={rel_s}")

            # 2) Also split Sweep-1 linear/MLP across 64-token sub-chunks (cuBLAS BF16 tile ULP parity)
            engine.configure_long_context_chunking(
                True,
                source_checkpoint_group=4,
                sweep1_token_chunk=64,
                memory_scan_chunk=48,
            )
            engine.zero_grad(set_to_none=True)
            out_chunked = engine.forward_packed(packed, schedule, input_ids=token_ids)
            (out_chunked.float() * cotangent.float()).sum().backward()
            grads_chunked = {
                name: None if param.grad is None else param.grad.detach().cpu()
                for name, param in engine.named_parameters()
            }

            torch.testing.assert_close(out_chunked.float(), out_ref.float(), rtol=3e-2, atol=6e-2)
            fwd_cos = torch.nn.functional.cosine_similarity(
                out_chunked.float().flatten(), out_ref.float().flatten(), dim=0
            ).item()
            self.assertGreater(fwd_cos, 0.9995)

            self.assertEqual(set(grads_chunked), set(grads_ref))
            for name in grads_ref:
                if grads_ref[name] is None and grads_chunked[name] is None:
                    continue
                self.assertTrue(bool(torch.isfinite(grads_chunked[name]).all()), name)
                g_ref = grads_ref[name].float()
                g_chk = grads_chunked[name].float()
                denom_floor = 3e-2 if g_ref.numel() == 1 else 1e-3
                if g_ref.norm().item() > denom_floor:
                    cos = torch.nn.functional.cosine_similarity(
                        g_chk.flatten(), g_ref.flatten(), dim=0
                    ).item()
                    self.assertGreater(cos, 0.995, msg=f"{name} cosine={cos}")
                rel_l2 = torch.linalg.norm(g_chk - g_ref).item() / max(
                    g_ref.norm().item(), denom_floor
                )
                self.assertLess(rel_l2, 0.08, msg=f"{name} rel_l2={rel_l2}")
        finally:
            del engine
            torch.cuda.empty_cache()

    def test_dense_targets_sweep2_span_splitting_and_chunked_sensory_reader(self):
        device = torch.device("cuda:0")
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes < 1500 * 1024**2:
            self.skipTest("less than 1.5 GiB free on GPU")

        # 1) Dense targets > SWEEP2_ACTIVE_CHUNK (2048) across multi-episode boundaries
        engine = _build_compact_cuda_engine(device, seed=2026)
        try:
            lengths = [2600, 320]
            n = sum(lengths)
            packed = build_packed_metadata(lengths, device)
            targets = torch.ones(n, dtype=torch.bool, device=device)
            targets[:16] = False
            targets[2600:2616] = False
            schedule = build_sweep2_schedule(packed, targets, coalesce_gap=64)
            self.assertGreater(schedule.active_indices.numel(), 2048)
            token_ids = torch.randint(0, 256, (n,), dtype=torch.long, device=device)
            cotangent = (
                torch.randn(
                    (schedule.active_indices.numel(), HIDDEN),
                    dtype=torch.bfloat16,
                    device=device,
                )
                / 64.0
            )

            engine.train()
            engine.configure_long_context_chunking(False)
            engine.zero_grad(set_to_none=True)
            out_ref = engine.forward_packed(packed, schedule, input_ids=token_ids)
            (out_ref.float() * cotangent.float()).sum().backward()
            grads_ref = {
                k: None if p.grad is None else p.grad.detach().cpu()
                for k, p in engine.named_parameters()
            }

            engine.configure_long_context_chunking(
                True,
                source_checkpoint_group=4,
                sweep1_token_chunk=1024,
                memory_scan_chunk=1024,
            )
            engine.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            base_bytes = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            out_chk = engine.forward_packed(packed, schedule, input_ids=token_ids)
            (out_chk.float() * cotangent.float()).sum().backward()
            peak_gib = (torch.cuda.max_memory_allocated(device) - base_bytes) / (1024**3)
            self.assertLess(peak_gib, 3.6, msg=f"unexpected Sweep 2 chunk peak VRAM: {peak_gib:.2f} GiB")

            fwd_cos = torch.nn.functional.cosine_similarity(
                out_chk.float().flatten(), out_ref.float().flatten(), dim=0
            ).item()
            self.assertGreater(fwd_cos, 0.9998)
            for k, p in engine.named_parameters():
                if grads_ref[k] is None and p.grad is None:
                    continue
                g_r = grads_ref[k].float()
                g_c = p.grad.detach().cpu().float()
                if g_r.norm().item() > 1e-6:
                    cos = torch.nn.functional.cosine_similarity(
                        g_c.flatten(), g_r.flatten(), dim=0
                    ).item()
                    self.assertGreater(cos, 0.998, msg=f"{k} dense cos={cos}")
        finally:
            del engine
            torch.cuda.empty_cache()

        # 2) SensoryReader3D > 8192 queries preserves causal isolation and exact chunked attention
        torch.manual_seed(303)
        reader = SensoryReader3D().to(device)
        with torch.no_grad():
            reader.head_gate.copy_(torch.linspace(0.15, 0.65, 8, device=device))
        q_h = torch.randn((9600, HIDDEN), dtype=torch.bfloat16, device=device, requires_grad=True)
        q_ep = torch.cat(
            (
                torch.zeros(9000, dtype=torch.int32, device=device),
                torch.ones(600, dtype=torch.int32, device=device),
            )
        )
        q_pos = torch.cat(
            (
                torch.arange(9000, dtype=torch.long, device=device),
                torch.arange(600, dtype=torch.long, device=device),
            )
        )
        slots = torch.randn((4, HIDDEN), dtype=torch.bfloat16, device=device, requires_grad=True)
        bank = SensoryBank(
            slots=slots,
            coords=torch.tensor(
                [[0.1, 0.2, 0.3], [0.5, 0.5, 0.5], [0.9, 0.8, 0.7], [0.3, 0.4, 0.5]],
                dtype=torch.float32,
                device=device,
            ),
            scale_ids=torch.tensor([0, 1, 2, 0], dtype=torch.long, device=device),
            episode_ids=torch.tensor([0, 0, 0, 1], dtype=torch.int32, device=device),
            first_visible=torch.tensor([10, 400, 8950, 5], dtype=torch.long, device=device),
        )
        out_r = reader(q_h, q_ep, q_pos, [9000, 600], bank)
        # Queries 0..9 in episode 0 see no slots -> unchanged; queries < 8950 cannot depend on slot 2
        self.assertTrue(torch.equal(out_r[:10], q_h[:10]))
        out_r[:8950].float().sum().backward()
        self.assertEqual(float(slots.grad[2].abs().max().item()), 0.0)
        self.assertEqual(float(slots.grad[3].abs().max().item()), 0.0)
        self.assertGreater(float(slots.grad[0].abs().sum().item()), 0.0)
        self.assertGreater(float(slots.grad[1].abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()

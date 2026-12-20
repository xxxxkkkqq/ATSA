# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA parity tests for warm-start-compatible RMS-matched MemoryCell gating."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from src.core.blocks import HIDDEN, SLOTS, normalize_fp32
from src.core.memory import MemoryCell, _SegmentedMemoryPrefix, run_fused_memory_prefix_read
from src.phase_trainer_common import (
    load_warmstart_model_weights,
    maybe_attach_checkpoint_memory_rms_gate,
)


class MemoryCellRMSGateCPUTests(unittest.TestCase):
    def test_no_grad_fused_prefix_read_matches_materialized_reference(self) -> None:
        from types import SimpleNamespace

        torch.manual_seed(29)
        memory = MemoryCell(rms_gate=True, init_gain=0.20)
        n = 41
        is_start = torch.zeros(n, dtype=torch.bool)
        is_start[0] = True
        is_start[17] = True
        idx_m = torch.tensor([1, 3, 8, 16, 17, 19, 31, 40], dtype=torch.long)
        roots = torch.randn(n, HIDDEN, dtype=torch.bfloat16)
        beta, payload = memory.writes(roots)
        r1 = torch.randn(idx_m.numel(), HIDDEN, dtype=torch.bfloat16)
        g1 = torch.randn_like(r1)
        eager_engine = SimpleNamespace(
            memory=memory,
            alpha=0.1,
            gradient_checkpointing=False,
            memory_scan_chunk=9,
            sweep1_token_chunk=5,
        )
        fused_engine = SimpleNamespace(
            memory=memory,
            alpha=0.1,
            gradient_checkpointing=True,
            memory_scan_chunk=9,
            sweep1_token_chunk=5,
        )
        with torch.no_grad():
            eager = run_fused_memory_prefix_read(
                eager_engine, beta, payload, is_start, idx_m, r1, g1
            )
            fused = run_fused_memory_prefix_read(
                fused_engine, beta, payload, is_start, idx_m, r1, g1
            )
        self.assertTrue(torch.allclose(fused.float(), eager.float(), atol=1e-5, rtol=1e-5))

    def test_legacy_memory_cell_exact_parity(self) -> None:
        torch.manual_seed(11)
        mem = MemoryCell()
        self.assertFalse(mem.rms_gate)
        self.assertEqual(
            set(dict(mem.named_parameters())),
            {"slot_code", "gate_weight", "gate_bias", "projection.weight"},
        )
        with torch.no_grad():
            for p in mem.parameters():
                p.normal_(0.0, 0.2)

        r1 = torch.randn(6, HIDDEN, dtype=torch.bfloat16) * 2.5
        g1 = torch.randn(6, HIDDEN, dtype=torch.bfloat16)
        bank = torch.randn(6, SLOTS, HIDDEN, dtype=torch.float32) * 0.4

        mq = normalize_fp32(r1.float() + 0.1 * g1.float())
        mp, mr = mem.read(mq, bank)
        expected_contrib = 0.1 * mr[:, None] * mp
        expected_root = (r1.float() + expected_contrib).to(torch.bfloat16)

        got_contrib, got_rate = mem.compute_injection(r1, g1, bank, 0.1)
        got_root = mem.apply_injection(r1, g1, bank, 0.1)
        self.assertTrue(torch.equal(got_contrib, expected_contrib))
        self.assertTrue(torch.equal(got_rate, mr))
        self.assertTrue(torch.equal(got_root, expected_root))

    def test_rms_gate_scaling_ablation_and_gradients(self) -> None:
        torch.manual_seed(19)
        mem = MemoryCell()
        with torch.no_grad():
            for p in mem.parameters():
                p.normal_(0.0, 0.15)
        mem.enable_rms_gate(init_gain=0.05)
        # Idempotent second call must not overwrite parameters
        with torch.no_grad():
            mem.mem_gain.fill_(0.20)
        mem.enable_rms_gate(init_gain=0.99)
        self.assertTrue(torch.allclose(mem.mem_gain.float(), torch.full((HIDDEN,), 0.20), atol=1e-2))
        self.assertEqual(len(list(mem.parameters())), 7)

        # Proposition 1: writes() remains bounded in [-1, 1]
        roots = torch.randn(8, HIDDEN, dtype=torch.bfloat16) * 5.0
        beta, pay = mem.writes(roots)
        self.assertTrue(bool((beta >= 0.0).all() and (beta <= 1.0).all()))
        self.assertTrue(bool((pay.abs() <= 1.0).all()))

        # RMS scaling tracks r1 RMS linearly (~0.5 * 0.20 = 10% at read_gate=0)
        r1_small = torch.randn(4, HIDDEN, dtype=torch.bfloat16) * 1.0
        r1_large = r1_small * 4.0
        g1 = torch.zeros_like(r1_small)
        bank = torch.randn(4, SLOTS, HIDDEN, dtype=torch.float32) * 0.5
        c_small, mr_small = mem.compute_injection(r1_small, g1, bank, 0.1)
        c_large, _ = mem.compute_injection(r1_large, g1, bank, 0.1)
        self.assertTrue(torch.allclose(mr_small, torch.full((4,), 0.5), atol=1e-5))
        ratio = c_large.norm(dim=-1) / c_small.norm(dim=-1).clamp_min(1e-6)
        self.assertTrue(torch.allclose(ratio, torch.full((4,), 4.0), rtol=2e-2))

        # alpha == 0.0 ablation cleanly zeroes injection even in rms_gate mode
        c_zero, _ = mem.compute_injection(r1_small, g1, bank, 0.0)
        self.assertEqual(float(c_zero.abs().max().item()), 0.0)

        # Gradients flow cleanly into all 7 parameters and all 3 input tensors
        r1_req = r1_small.clone().detach().requires_grad_(True)
        g1_req = torch.randn(4, HIDDEN, dtype=torch.bfloat16, requires_grad=True)
        bank_req = bank.clone().detach().requires_grad_(True)
        out = mem.apply_injection(r1_req, g1_req, bank_req, 0.1)
        loss = out.float().pow(2).mean()
        loss.backward()
        for name, p in mem.named_parameters():
            if name in ("gate_weight", "gate_bias"):
                # Write-only gate params receive grads from writes(), not read_rms()
                continue
            self.assertIsNotNone(p.grad, f"missing read grad for {name}")
            self.assertTrue(bool(torch.isfinite(p.grad).all()), f"non-finite grad for {name}")
            self.assertGreater(float(p.grad.abs().max().item()), 0.0, f"zero grad for {name}")
        for label, ten in (("r1", r1_req), ("g1", g1_req), ("bank", bank_req)):
            self.assertIsNotNone(ten.grad, f"missing grad for {label}")
            self.assertTrue(bool(torch.isfinite(ten.grad).all()), f"non-finite grad for {label}")

    def test_meta_device_and_manifest_auto_attach(self) -> None:
        with torch.device("meta"):
            mem = MemoryCell(rms_gate=True, init_gain=0.05)
        self.assertTrue(mem.rms_gate)
        self.assertEqual(mem.mem_gain.device.type, "meta")
        self.assertEqual(tuple(mem.mem_gain.shape), (HIDDEN,))

        class _DummyEngine:
            def __init__(self) -> None:
                self.memory = MemoryCell()

            def enable_memory_rms_gate(self, *, init_gain: float = 0.05) -> MemoryCell:
                return self.memory.enable_rms_gate(init_gain=init_gain)

        class _DummyOmni:
            def __init__(self) -> None:
                self.engine = _DummyEngine()

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            (ckpt / "manifest.json").write_text(
                json.dumps({"model": {"tensors": {"engine.memory.slot_code": {}}}}),
                encoding="utf-8",
            )
            omni_old = _DummyOmni()
            self.assertFalse(maybe_attach_checkpoint_memory_rms_gate(ckpt, omni_old))
            self.assertFalse(omni_old.engine.memory.rms_gate)

            (ckpt / "manifest.json").write_text(
                json.dumps(
                    {
                        "model": {
                            "tensors": {
                                "engine.memory.slot_code": {},
                                "engine.memory.mem_gain": {"shape": [HIDDEN], "dtype": "torch.bfloat16"},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            omni_rms = _DummyOmni()
            self.assertTrue(maybe_attach_checkpoint_memory_rms_gate(ckpt, omni_rms))
            self.assertTrue(omni_rms.engine.memory.rms_gate)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for fused/decode RMS-gate tests")
class MemoryCellRMSGateCUDATests(unittest.TestCase):
    def test_cuda_fused_vs_eager_forward_and_backward_parity(self) -> None:
        from types import SimpleNamespace

        device = torch.device("cuda:0")
        torch.manual_seed(123)
        mem_eager = MemoryCell(rms_gate=True, init_gain=0.20).to(device)
        with torch.no_grad():
            for p in mem_eager.parameters():
                p.normal_(0.0, 0.15)
            mem_eager.mem_gain.uniform_(0.10, 0.30)

        mem_fused = MemoryCell(rms_gate=True, init_gain=0.20).to(device)
        mem_fused.load_state_dict(mem_eager.state_dict())

        n = 32
        is_start = torch.zeros(n, dtype=torch.bool, device=device)
        is_start[0] = True
        is_start[17] = True
        idx_m = torch.tensor([1, 5, 16, 17, 20, 31], dtype=torch.long, device=device)
        roots = torch.randn(n, HIDDEN, dtype=torch.bfloat16, device=device)
        r1_base = torch.randn(idx_m.numel(), HIDDEN, dtype=torch.bfloat16, device=device) * 2.0
        g1_base = torch.randn(idx_m.numel(), HIDDEN, dtype=torch.bfloat16, device=device)
        grad_out = torch.randn_like(r1_base)

        # Eager reference path
        r1_e = r1_base.clone().detach().requires_grad_(True)
        g1_e = g1_base.clone().detach().requires_grad_(True)
        roots_e = roots.clone().detach().requires_grad_(True)
        beta_e, pay_e = mem_eager.writes(roots_e)
        prefix_e = _SegmentedMemoryPrefix.apply(beta_e, pay_e, is_start, None)
        out_e = mem_eager.apply_injection(r1_e, g1_e, prefix_e[idx_m], 0.1)
        out_e.backward(grad_out)

        # Fused checkpointed path (uses _FusedMemoryPrefixReadFn)
        r1_f = r1_base.clone().detach().requires_grad_(True)
        g1_f = g1_base.clone().detach().requires_grad_(True)
        roots_f = roots.clone().detach().requires_grad_(True)
        beta_f, pay_f = mem_fused.writes(roots_f)
        eng_stub = SimpleNamespace(
            memory=mem_fused,
            alpha=0.1,
            gradient_checkpointing=True,
            memory_scan_chunk=8,
            sweep1_token_chunk=3,
        )
        out_f = run_fused_memory_prefix_read(eng_stub, beta_f, pay_f, is_start, idx_m, r1_f, g1_f)
        out_f.backward(grad_out)

        self.assertTrue(torch.allclose(out_f.float(), out_e.float(), atol=1e-2, rtol=1e-2))
        self.assertTrue(torch.allclose(r1_f.grad.float(), r1_e.grad.float(), atol=2e-2, rtol=2e-2))
        self.assertTrue(torch.allclose(g1_f.grad.float(), g1_e.grad.float(), atol=2e-2, rtol=2e-2))
        self.assertTrue(torch.allclose(roots_f.grad.float(), roots_e.grad.float(), atol=2e-2, rtol=2e-2))
        for (ne, pe), (nf, pf) in zip(mem_eager.named_parameters(), mem_fused.named_parameters()):
            self.assertEqual(ne, nf)
            self.assertIsNotNone(pf.grad, f"missing fused grad for {nf}")
            self.assertTrue(
                torch.allclose(pf.grad.float(), pe.grad.float(), atol=3e-2, rtol=3e-2),
                f"grad mismatch on {nf}: max_diff={(pf.grad.float() - pe.grad.float()).abs().max().item()}",
            )

    def test_cuda_warmstart_legacy_to_rms_gate_and_roundtrip(self) -> None:
        from safetensors.torch import save_file
        from src.omni_checkpoint import CHECKPOINT_SCHEMA

        device = torch.device("cuda:0")
        torch.manual_seed(77)

        class _Wrap(torch.nn.Module):
            def __init__(self, rms: bool = False) -> None:
                super().__init__()
                self.memory = MemoryCell(rms_gate=rms, init_gain=0.05)

            def enable_memory_rms_gate(self, *, init_gain: float = 0.05) -> MemoryCell:
                return self.memory.enable_rms_gate(init_gain=init_gain)

        legacy = _Wrap(rms=False).to(device)
        with torch.no_grad():
            for p in legacy.parameters():
                p.normal_(0.0, 0.1)

        with tempfile.TemporaryDirectory() as tmp:
            legacy_dir = Path(tmp) / "legacy"
            legacy_dir.mkdir()
            tensors = {k: v.detach().cpu().contiguous() for k, v in legacy.named_parameters()}
            save_file(tensors, str(legacy_dir / "model.safetensors"), metadata={"schema": CHECKPOINT_SCHEMA})
            (legacy_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema": CHECKPOINT_SCHEMA,
                        "model": {
                            "file": "model.safetensors",
                            "tensors": {
                                k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                                for k, v in tensors.items()
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            # Warm-start legacy 4-tensor checkpoint into RMS-gate-enabled 7-tensor model
            upgraded = _Wrap(rms=True).to(device)
            loaded = load_warmstart_model_weights(legacy_dir, upgraded)
            self.assertEqual(loaded, 4)
            self.assertTrue(torch.equal(upgraded.memory.slot_code, legacy.memory.slot_code))
            self.assertTrue(
                torch.allclose(upgraded.memory.mem_gain.float(), torch.full((HIDDEN,), 0.05, device=device), atol=1e-3)
            )

            # Save upgraded 7-tensor checkpoint and reload into fresh default (rms=False) model -> auto-attaches!
            with torch.no_grad():
                upgraded.memory.mem_gain.fill_(0.27)
                upgraded.memory.read_gate_bias.fill_(0.35)
            rms_dir = Path(tmp) / "rms"
            rms_dir.mkdir()
            rms_tensors = {k: v.detach().cpu().contiguous() for k, v in upgraded.named_parameters()}
            save_file(rms_tensors, str(rms_dir / "model.safetensors"), metadata={"schema": CHECKPOINT_SCHEMA})
            (rms_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema": CHECKPOINT_SCHEMA,
                        "model": {
                            "file": "model.safetensors",
                            "tensors": {
                                k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                                for k, v in rms_tensors.items()
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            fresh = _Wrap(rms=False).to(device)
            self.assertFalse(fresh.memory.rms_gate)
            loaded2 = load_warmstart_model_weights(rms_dir, fresh)
            self.assertEqual(loaded2, 7)
            self.assertTrue(fresh.memory.rms_gate)
            self.assertTrue(torch.equal(fresh.memory.mem_gain, upgraded.memory.mem_gain))
            self.assertTrue(torch.equal(fresh.memory.read_gate_bias, upgraded.memory.read_gate_bias))

    def test_cuda_incremental_decode_and_graph_parity_with_rms_gate(self) -> None:
        from src.omni_decode import CudaGraphGreedyDecode, IncrementalDecodeCache
        from src.omni_inference import inference_context, next_token_logits
        from tests.test_omni_decode import LanguageOnlyOmni
        from tests.test_omni_long_context import _build_compact_cuda_engine

        device = torch.device("cuda:0")
        engine = _build_compact_cuda_engine(device)
        engine.enable_memory_rms_gate(init_gain=0.25)
        with torch.no_grad():
            torch.manual_seed(99)
            engine.memory.read_gate_weight.normal_(0.0, 0.2)
            engine.memory.read_gate_bias.fill_(0.15)
            engine.memory.mem_gain.uniform_(0.15, 0.35)
        omni = LanguageOnlyOmni(engine)
        prompts = [list(range(1, 20)), list(range(40, 56))]
        with inference_context(omni):
            cache = IncrementalDecodeCache(omni, max_new_tokens=16)
            seqs = [list(p) for p in prompts]
            got_prefill = cache.prefill(seqs)
            exp_prefill = next_token_logits(omni, seqs)
            torch.testing.assert_close(got_prefill.float(), exp_prefill.float(), rtol=0.05, atol=0.04)

            for step_i in range(3):
                toks = [120 + step_i, 130 + step_i]
                for s, t in zip(seqs, toks, strict=True):
                    s.append(t)
                got = cache.step(torch.tensor(toks, dtype=torch.long, device=device))
                exp = next_token_logits(omni, seqs)
                torch.testing.assert_close(got.float(), exp.float(), rtol=0.05, atol=0.04)

            # Multi-token append_tokens parity
            chunks = [[201, 202, 203], [211, 212]]
            for s, ch in zip(seqs, chunks, strict=True):
                s.extend(ch)
            got_app = cache.append_tokens(chunks)
            exp_app = next_token_logits(omni, seqs)
            torch.testing.assert_close(got_app.float(), exp_app.float(), rtol=0.05, atol=0.04)

            # CUDA Graph greedy decode capture & replay parity
            eager = IncrementalDecodeCache(omni, max_new_tokens=12)
            captured = IncrementalDecodeCache(omni, max_new_tokens=12)
            eager.prefill(prompts)
            captured.prefill(prompts)
            tok_t = torch.tensor([88, 99], dtype=torch.long, device=device)
            graph = CudaGraphGreedyDecode(captured, tok_t)
            for _ in range(3):
                exp_tok = eager.step(tok_t).argmax(-1)
                got_tok = graph.step(tok_t)
                torch.testing.assert_close(got_tok, exp_tok, rtol=0, atol=0)
                tok_t = exp_tok


if __name__ == "__main__":
    unittest.main()

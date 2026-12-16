# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CUDA tests for variable-K Pass-2 latent recurrence in ATSA-RMS."""

from __future__ import annotations

import pytest
import torch

from src.core.blocks import PROCEDURE, PackedBatch
from src.core.ce_loss import build_sweep2_schedule
from src.omni_core import OmniLanguageEngine


def _make_tiny_inputs(dev: torch.device, seq_len: int = 32, max_tok: int = 250):
    torch.manual_seed(42)
    input_ids = torch.randint(10, max_tok, (seq_len,), device=dev, dtype=torch.long)
    target_mask = torch.zeros(seq_len, device=dev, dtype=torch.bool)
    target_mask[seq_len // 2 :] = True
    is_start = torch.zeros(seq_len, device=dev, dtype=torch.bool)
    is_start[0] = True
    packed = PackedBatch(
        cu_seqlens_i32=torch.tensor([0, seq_len], device=dev, dtype=torch.int32),
        cu_seqlens_i64=torch.tensor([0, seq_len], device=dev, dtype=torch.int64),
        seq_idx=torch.zeros((1, seq_len), device=dev, dtype=torch.int32),
        positions=torch.arange(seq_len, device=dev, dtype=torch.int64),
        is_episode_start=is_start,
        max_seqlen=seq_len,
        cu_seqlens_host=(0, seq_len),
    )
    schedule = build_sweep2_schedule(packed, target_mask)
    return input_ids, packed, schedule


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_variable_k_forward_backward_and_truncated_bptt():
    dev = torch.device("cuda:0")
    engine = OmniLanguageEngine(gradient_checkpointing=True).to(device=dev, dtype=torch.bfloat16)
    engine.memory.enable_rms_gate(init_gain=0.1)
    engine.memory.to(device=dev)
    engine.attach_sweep2_moe(num_experts=8, top_k=2, expert_dim=128)
    engine.sweep2_moe.to(device=dev, dtype=torch.bfloat16)
    input_ids, packed, schedule = _make_tiny_inputs(dev, seq_len=32)

    # 1. K=1 baseline
    engine.train()
    engine.sweep2_num_loops = 1
    h_k1 = engine.forward_packed(packed, schedule, input_ids=input_ids)
    assert torch.isfinite(h_k1).all(), "K=1 hidden not finite"
    h_k1.float().pow(2).mean().backward()
    engine.zero_grad(set_to_none=True)

    # 2. K=3 with full BPTT (bptt_loops=3)
    engine.sweep2_num_loops = 3
    engine.sweep2_bptt_loops = 3
    h_k3 = engine.forward_packed(packed, schedule, input_ids=input_ids)
    assert torch.isfinite(h_k3).all(), "K=3 hidden not finite"
    h_k3.float().pow(2).mean().backward()
    proc_blk = engine.core.procedure[str(PROCEDURE[0])]
    assert proc_blk.self_attn.o_proj.weight.grad is not None
    assert torch.isfinite(proc_blk.self_attn.o_proj.weight.grad).all()
    assert engine.memory.mem_gain.grad is not None
    assert torch.isfinite(engine.memory.mem_gain.grad).all()
    engine.zero_grad(set_to_none=True)

    # 3. K=4 with truncated BPTT (bptt_loops=2)
    engine.sweep2_num_loops = 4
    engine.sweep2_bptt_loops = 2
    h_k4 = engine.forward_packed(packed, schedule, input_ids=input_ids)
    assert torch.isfinite(h_k4).all(), "K=4 truncated BPTT hidden not finite"
    h_k4.float().pow(2).mean().backward()
    assert proc_blk.self_attn.o_proj.weight.grad is not None
    assert torch.isfinite(proc_blk.self_attn.o_proj.weight.grad).all()
    engine.zero_grad(set_to_none=True)

    # 4. Eval mode: loop delta tracking & adaptive early stopping
    engine.eval()
    with torch.no_grad():
        engine.sweep2_num_loops = 4
        engine.sweep2_early_stop_eps = 0.0
        _ = engine.forward_packed(packed, schedule, input_ids=input_ids)
        assert len(engine.last_sweep2_loop_deltas) == 4
        assert all(d >= 0.0 for d in engine.last_sweep2_loop_deltas)

        # Very large eps triggers early stop after loop_i == 1 (2 loops total)
        engine.sweep2_early_stop_eps = 1e6
        _ = engine.forward_packed(packed, schedule, input_ids=input_ids)
        assert len(engine.last_sweep2_loop_deltas) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_variable_slot_local_gqa_triton_fwd_bwd_parity():
    from src.core.blocks import _local_gqa_nomask_eager
    from src.omni_triton_kernels import triton_local_gqa_varslot

    dev = torch.device("cuda:0")
    torch.manual_seed(2026)
    n, qh, kvh, hd = 96, 8, 2, 256
    for num_slots in (4, 5, 7, 11):
        q0 = torch.randn((n, qh, 1, hd), device=dev, dtype=torch.bfloat16, requires_grad=True)
        k0 = torch.randn((n, num_slots, kvh, hd), device=dev, dtype=torch.bfloat16, requires_grad=True)
        v0 = torch.randn((n, num_slots, kvh, hd), device=dev, dtype=torch.bfloat16, requires_grad=True)
        g_out = torch.randn((n, qh, hd), device=dev, dtype=torch.bfloat16)

        q1 = q0.detach().clone().requires_grad_(True)
        k1 = k0.detach().clone().requires_grad_(True)
        v1 = v0.detach().clone().requires_grad_(True)

        y_ref = _local_gqa_nomask_eager(q0, k0, v0)
        y_ref.backward(g_out)

        y_tri = triton_local_gqa_varslot(q1, k1, v1)
        y_tri.backward(g_out)

        torch.testing.assert_close(y_tri.float(), y_ref.float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(q1.grad.float(), q0.grad.float(), rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(k1.grad.float(), k0.grad.float(), rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(v1.grad.float(), v0.grad.float(), rtol=3e-2, atol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_trajectory_bank_refinement_warmstart_bptt_and_chunked_parity():
    import src.core.sweep2 as sweep2_mod
    from tests.test_omni_long_context import _build_compact_cuda_engine

    dev = torch.device("cuda:0")
    engine = _build_compact_cuda_engine(dev)
    engine.memory.enable_rms_gate(init_gain=0.08)
    engine.memory.to(device=dev)
    engine.core.controller.enable_loop_step_conditioning(max_loops=8, init_anchor_alpha=0.25)
    engine.to(device=dev)

    input_ids, packed, schedule = _make_tiny_inputs(dev, seq_len=48)

    # 1. K=1 warm-start exactness before vs after attaching loop refinement + FP32 gates
    engine.eval()
    engine.sweep2_num_loops = 1
    with torch.no_grad():
        h_before = engine.forward_packed(packed, schedule, input_ids=input_ids).clone()

    engine.enable_loop_refinement(max_loops=8, init_bias=-2.0)
    engine.to(device=dev)
    promoted = engine.promote_precision_gates_fp32()
    assert promoted > 0

    with torch.no_grad():
        h_after = engine.forward_packed(packed, schedule, input_ids=input_ids)
    torch.testing.assert_close(h_after.float(), h_before.float(), rtol=1e-2, atol=1e-2)

    # Give loop_refine_weight non-zero values so state-dependent gate is exercised on both paths
    with torch.no_grad():
        engine.core.controller.loop_refine_weight.normal_(mean=0.0, std=0.05)

    # 2. K=4 forward+backward with selective top-substep uncheckpointing + truncated BPTT
    engine.train()
    engine.sweep2_num_loops = 4
    engine.sweep2_bptt_loops = 2
    engine.sweep2_unckpt_last_substeps = -1
    h_k4 = engine.forward_packed(packed, schedule, input_ids=input_ids)
    assert torch.isfinite(h_k4).all()
    h_k4.float().pow(2).mean().backward()
    ctrl = engine.core.controller
    assert ctrl.loop_refine_weight.grad is not None
    assert ctrl.loop_refine_bias.grad is not None
    assert torch.isfinite(ctrl.loop_refine_weight.grad).all()
    assert torch.isfinite(ctrl.loop_refine_bias.grad).all()
    assert float(ctrl.loop_refine_weight.grad.abs().sum().item()) > 0.0
    assert float(ctrl.loop_refine_bias.grad[:3].abs().sum().item()) > 0.0
    engine.zero_grad(set_to_none=True)

    # 3. Unchunked vs chunked Sweep-2 parity at K=4
    engine.eval()
    old_chunk = sweep2_mod.SWEEP2_TOKEN_CHUNK
    try:
        sweep2_mod.SWEEP2_TOKEN_CHUNK = 8
        with torch.no_grad():
            engine.configure_long_context_chunking(False)
            h_unchunked = engine.forward_packed(packed, schedule, input_ids=input_ids)
            engine.configure_long_context_chunking(True, source_checkpoint_group=4, sweep1_token_chunk=16, memory_scan_chunk=16)
            h_chunked = engine.forward_packed(packed, schedule, input_ids=input_ids)
        torch.testing.assert_close(h_chunked.float(), h_unchunked.float(), rtol=3e-2, atol=0.1)
        cos_chunked = torch.nn.functional.cosine_similarity(
            h_chunked.float().flatten(), h_unchunked.float().flatten(), dim=0
        ).item()
        assert cos_chunked > 0.9999, f"chunked vs unchunked K=4 cosine={cos_chunked}"
    finally:
        sweep2_mod.SWEEP2_TOKEN_CHUNK = old_chunk


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_trajectory_bank_incremental_decode_and_cudagraph_parity():
    from src.omni_decode import CudaGraphGreedyDecode, IncrementalDecodeCache
    from src.omni_inference import inference_context, next_token_logits
    from tests.test_omni_decode import LanguageOnlyOmni
    from tests.test_omni_long_context import _build_compact_cuda_engine

    dev = torch.device("cuda:0")
    engine = _build_compact_cuda_engine(dev)
    engine.memory.enable_rms_gate(init_gain=0.1)
    engine.core.controller.enable_loop_step_conditioning(max_loops=8, init_anchor_alpha=0.25)
    engine.enable_loop_refinement(max_loops=8, init_bias=-1.2)
    engine.to(device=dev)
    engine.promote_precision_gates_fp32()
    with torch.no_grad():
        engine.core.controller.loop_refine_weight.normal_(mean=0.0, std=0.08)
        engine.core.controller.loop_step_embed.normal_(mean=0.0, std=0.04)
    engine.sweep2_num_loops = 4
    omni = LanguageOnlyOmni(engine)

    prompts = [[3, 17, 29], list(range(40, 59))]
    for fused in (False, True):
        with inference_context(omni):
            cache = IncrementalDecodeCache(omni, max_new_tokens=12, fused_norms=fused)
            seqs = [list(p) for p in prompts]
            ref0 = next_token_logits(omni, seqs)
            got0 = cache.prefill(seqs)
            cos0 = torch.nn.functional.cosine_similarity(got0.float(), ref0.float(), dim=-1)
            assert bool((cos0 > 0.998).all()), f"prefill cosine mismatch (fused={fused}): {cos0}"

            for step_i in range(3):
                toks = [120 + step_i + b for b in range(len(seqs))]
                for s, t in zip(seqs, toks, strict=True):
                    s.append(t)
                got = cache.step(torch.tensor(toks, dtype=torch.long, device=dev))
                ref = next_token_logits(omni, seqs)
                cos = torch.nn.functional.cosine_similarity(got.float(), ref.float(), dim=-1)
                assert bool((cos > 0.998).all()), f"step {step_i} cosine mismatch (fused={fused}): {cos}"

            # Multi-token append_tokens parity
            extra = [[201, 202, 203], [211, 212]]
            for s, ex in zip(seqs, extra, strict=True):
                s.extend(ex)
            got_app = cache.append_tokens(extra)
            ref_app = next_token_logits(omni, seqs)
            cos_app = torch.nn.functional.cosine_similarity(got_app.float(), ref_app.float(), dim=-1)
            assert bool((cos_app > 0.998).all()), f"append_tokens cosine mismatch (fused={fused}): {cos_app}"

    # CUDA Graph greedy decode parity vs eager at K=4
    with inference_context(omni):
        eager = IncrementalDecodeCache(omni, max_new_tokens=10, fused_norms=True)
        cap = IncrementalDecodeCache(omni, max_new_tokens=10, fused_norms=True)
        eager.prefill(prompts)
        cap.prefill(prompts)
        toks = torch.tensor([88, 99], dtype=torch.long, device=dev)
        graph = CudaGraphGreedyDecode(cap, toks)
        for _ in range(4):
            exp_tok = eager.step(toks).argmax(-1)
            act_tok = graph.step(toks)
            torch.testing.assert_close(act_tok, exp_tok, rtol=0, atol=0)
            toks = exp_tok


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bucketed_document_stream_zero_truncation(tmp_path):
    import json
    import numpy as np
    from stages.stage2_omni_sft.train_frontier_cpt_var_k import BucketedDocumentStream

    eos_id = 248044
    rng = np.random.default_rng(123)
    docs = []
    for ln in (512, 1800, 4200, 9600, 14000, 22000, 30000, 48000, 72000):
        arr = rng.integers(10, 5000, size=(ln,), dtype=np.uint32)
        arr[-1] = eos_id
        docs.append(arr)
    flat = np.concatenate(docs, axis=0)
    (tmp_path / "train_000.bin").write_bytes(flat.tobytes())
    (tmp_path / "val_000.bin").write_bytes(flat[:16385].tobytes())
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "eos_id": eos_id,
                "train_shards": [{"file": "train_000.bin", "tokens": int(flat.size)}],
                "val_shard": {"file": "val_000.bin", "tokens": 16385},
            }
        ),
        encoding="utf-8",
    )

    stream = BucketedDocumentStream(tmp_path, eos_id=eos_id, skip_tokens=0, seed=7)
    assert len(stream.buckets[8192]) == 3
    assert len(stream.buckets[16384]) == 2
    assert len(stream.buckets[32768]) == 2
    assert len(stream.buckets[65536]) == 3  # 48K intact + two windows from 72K

    dev = torch.device("cuda:0")
    for seq_len in (8192, 16384, 32768, 65536):
        inp_b, packed_b, schedule_b, tgt_b = stream.next_batch(dev, seq_len=seq_len)
        assert int(inp_b.numel()) <= seq_len
        assert int(tgt_b.numel()) == int(schedule_b.loss_subindices.numel())
        if seq_len <= 32768:
            # Every <=32K packed episode must end cleanly on eos_id (zero mid-document truncation)
            for end_idx in packed_b.cu_seqlens_host[1:]:
                assert int(inp_b[end_idx - 1].item()) == eos_id


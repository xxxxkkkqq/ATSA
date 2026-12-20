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

    proc_blk = engine.core.procedure[str(PROCEDURE[0])]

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

    # 3. Chunked early-stop forward records per-group counts and backward replays them.
    engine.train()
    engine.sweep2_num_loops = 4
    engine.sweep2_bptt_loops = 4
    engine.configure_long_context_chunking(True, source_checkpoint_group=4, sweep1_token_chunk=16, memory_scan_chunk=16)
    engine.sweep2_early_stop_eps = 1e6
    stopped = engine.forward_packed(packed, schedule, input_ids=input_ids)
    stop_counts = list(engine.last_sweep2_executed_loop_counts)
    assert stop_counts and all(count == 2 for count in stop_counts), stop_counts
    assert len(engine.last_sweep2_loop_deltas) == len(stop_counts) * (stop_counts[0] - 1)
    stopped.float().pow(2).mean().backward()
    assert proc_blk.self_attn.o_proj.weight.grad is not None
    assert torch.isfinite(proc_blk.self_attn.o_proj.weight.grad).all()
    engine.zero_grad(set_to_none=True)

    # With stopping disabled, chunked K=4 keeps all requested loops.
    engine.sweep2_early_stop_eps = 0.0
    with torch.no_grad():
        _ = engine.forward_packed(packed, schedule, input_ids=input_ids)
    assert engine.last_sweep2_executed_loop_counts == [4]

    # 4. Unchunked vs chunked Sweep-2 parity at K=4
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
    engine.sweep2_early_stop_eps = 0.0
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

    # Relative-state stopping must match full-prefix and incremental inference.
    engine.sweep2_early_stop_eps = 1e6
    engine.sweep2_num_loops = 4
    with inference_context(omni):
        seqs = [list(p) for p in prompts]
        ref_stop = next_token_logits(omni, seqs)
        assert engine.last_sweep2_executed_loops == 2
        cache_stop = IncrementalDecodeCache(omni, max_new_tokens=10, fused_norms=False)
        got_stop = cache_stop.prefill(seqs)
        assert engine.last_sweep2_executed_loops == 2
        torch.testing.assert_close(got_stop.float(), ref_stop.float(), rtol=2e-3, atol=2e-2)

    engine.sweep2_early_stop_eps = 0.0
    engine.sweep2_num_loops = 4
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
    from src.cpt_streams import BucketedDocumentStream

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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_loop_specialization_zero_init_invariance_gradients_decode_and_warmstart(tmp_path):
    import json
    from safetensors.torch import save_file
    from src.omni_checkpoint import CHECKPOINT_SCHEMA
    from src.omni_decode import CudaGraphGreedyDecode, IncrementalDecodeCache
    from src.omni_inference import inference_context, next_token_logits
    from src.phase_trainer_common import load_warmstart_model_weights
    from tests.test_omni_decode import LanguageOnlyOmni
    from tests.test_omni_long_context import _build_compact_cuda_engine

    dev = torch.device("cuda:0")
    engine = _build_compact_cuda_engine(dev)
    engine.memory.enable_rms_gate(init_gain=0.1)
    engine.core.controller.enable_loop_step_conditioning(max_loops=8, init_anchor_alpha=0.25)
    engine.enable_loop_refinement(max_loops=8, init_bias=-1.4)
    engine.attach_sweep2_moe(num_experts=8, top_k=2, expert_dim=128)
    engine.sweep2_moe.to(device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        # Make MoE experts non-zero so routing changes actively affect outputs and gradients
        for blk in engine.sweep2_moe.blocks:
            blk.down_proj.normal_(mean=0.0, std=0.03)
        engine.core.controller.loop_refine_weight.normal_(mean=0.0, std=0.06)
    engine.to(device=dev)
    engine.promote_precision_gates_fp32()

    input_ids, packed, schedule = _make_tiny_inputs(dev, seq_len=48)

    # 1. Exact bit-level warm-start invariance at K=1, 2, 4 upon zero-init attachment
    engine.eval()
    before_by_k = {}
    with torch.no_grad():
        for k in (1, 2, 4):
            engine.sweep2_num_loops = k
            before_by_k[k] = engine.forward_packed(packed, schedule, input_ids=input_ids).clone()

    engine.enable_loop_specialization(max_loops=8)
    engine.promote_precision_gates_fp32()

    with torch.no_grad():
        for k in (1, 2, 4):
            engine.sweep2_num_loops = k
            after_k = engine.forward_packed(packed, schedule, input_ids=input_ids)
            torch.testing.assert_close(after_k, before_by_k[k], rtol=0, atol=0)

    # 2. Full 4-loop BPTT gives non-zero gradients on loops 0..3 for both loop_router_bias and loop_query_embed
    engine.train()
    engine.sweep2_num_loops = 4
    engine.sweep2_bptt_loops = 4
    for chunked in (False, True):
        engine.configure_long_context_chunking(
            chunked, source_checkpoint_group=4, sweep1_token_chunk=16, memory_scan_chunk=16
        )
        engine.zero_grad(set_to_none=True)
        h_out = engine.forward_packed(packed, schedule, input_ids=input_ids)
        assert torch.isfinite(h_out).all()
        h_out.float().pow(2).mean().backward()

        lqe = engine.core.controller.loop_query_embed
        assert lqe.grad is not None and torch.isfinite(lqe.grad).all()
        for l_i in range(4):
            assert float(lqe.grad[l_i].abs().sum().item()) > 0.0, (
                f"zero grad on loop_query_embed[{l_i}] (chunked={chunked})"
            )
        assert float(lqe.grad[4:].abs().sum().item()) == 0.0

        for b_i, blk in enumerate(engine.sweep2_moe.blocks):
            lrb = blk.loop_router_bias
            assert lrb.grad is not None and torch.isfinite(lrb.grad).all()
            for l_i in range(4):
                assert float(lrb.grad[l_i].abs().sum().item()) > 0.0, (
                    f"zero grad on block {b_i} loop_router_bias[{l_i}] (chunked={chunked})"
                )
            assert float(lrb.grad[4:].abs().sum().item()) == 0.0

    # 3. Assign distinct per-loop biases & query embeddings; verify unchunked == chunked == IncrementalDecode == CudaGraph
    with torch.no_grad():
        torch.manual_seed(202612)
        engine.core.controller.loop_query_embed.normal_(mean=0.0, std=0.08)
        base_margin = torch.arange(8, device=dev, dtype=torch.float32) * 2.0
        for b_i, blk in enumerate(engine.sweep2_moe.blocks):
            for l_i in range(blk.loop_router_bias.shape[0]):
                blk.loop_router_bias[l_i].copy_(torch.roll(base_margin, shifts=(l_i * 2 + b_i)))

    engine.eval()
    engine.sweep2_num_loops = 3
    import src.core.sweep2 as sweep2_mod

    old_act_chunk = sweep2_mod.SWEEP2_ACTIVE_CHUNK
    try:
        # Force Sweep-2 active-span splitting (16 active tokens -> two 8-token groups) while keeping
        # Sweep-1 linear GEMM untiled (`sweep1_token_chunk=256`) so both paths enter Sweep-2 identically.
        sweep2_mod.SWEEP2_ACTIVE_CHUNK = 8
        with torch.no_grad():
            x_emb = engine.core.embed_tokens(input_ids)
            engine.configure_long_context_chunking(False)
            ev0 = engine.encode_source(x_emb, packed)
            h_unchunk = engine.forward_from_evidence(ev0, packed, schedule)
            engine.configure_long_context_chunking(
                True, source_checkpoint_group=4, sweep1_token_chunk=256, memory_scan_chunk=16
            )
            h_chunk = engine.forward_from_evidence(ev0, packed, schedule)
    finally:
        sweep2_mod.SWEEP2_ACTIVE_CHUNK = old_act_chunk
        engine.configure_long_context_chunking(False)
    cos_uc = torch.nn.functional.cosine_similarity(
        h_unchunk.float().flatten(), h_chunk.float().flatten(), dim=0
    ).item()
    assert cos_uc > 0.999, f"loop-specialized chunked vs unchunked cosine={cos_uc}"

    omni = LanguageOnlyOmni(engine)
    prompts = [[5, 19, 33, 41], list(range(60, 77))]
    for fused in (False, True):
        with inference_context(omni):
            cache = IncrementalDecodeCache(omni, max_new_tokens=10, fused_norms=fused)
            seqs = [list(p) for p in prompts]
            ref0 = next_token_logits(omni, seqs)
            got0 = cache.prefill(seqs)
            cos0 = torch.nn.functional.cosine_similarity(got0.float(), ref0.float(), dim=-1)
            assert bool((cos0 > 0.998).all()), f"prefill cosine (fused={fused}): {cos0}"

            for step_i in range(2):
                toks = [130 + step_i + b for b in range(len(seqs))]
                for s, t in zip(seqs, toks, strict=True):
                    s.append(t)
                got = cache.step(torch.tensor(toks, dtype=torch.long, device=dev))
                ref = next_token_logits(omni, seqs)
                cos = torch.nn.functional.cosine_similarity(got.float(), ref.float(), dim=-1)
                assert bool((cos > 0.998).all()), f"step {step_i} cosine (fused={fused}): {cos}"

            extra = [[180, 181], [191, 192, 193]]
            for s, ex in zip(seqs, extra, strict=True):
                s.extend(ex)
            got_app = cache.append_tokens(extra)
            ref_app = next_token_logits(omni, seqs)
            cos_app = torch.nn.functional.cosine_similarity(got_app.float(), ref_app.float(), dim=-1)
            assert bool((cos_app > 0.998).all()), f"append_tokens cosine (fused={fused}): {cos_app}"

    with inference_context(omni):
        eager = IncrementalDecodeCache(omni, max_new_tokens=8, fused_norms=True)
        cap = IncrementalDecodeCache(omni, max_new_tokens=8, fused_norms=True)
        eager.prefill(prompts)
        cap.prefill(prompts)
        toks = torch.tensor([71, 82], dtype=torch.long, device=dev)
        graph = CudaGraphGreedyDecode(cap, toks)
        for _ in range(3):
            exp_tok = eager.step(toks).argmax(-1)
            act_tok = graph.step(toks)
            torch.testing.assert_close(act_tok, exp_tok, rtol=0, atol=0)
            toks = exp_tok

    # 4. Checkpoint save & warm-start auto-attach round-trip via load_warmstart_model_weights
    ckpt_dir = tmp_path / "loop_spec_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tensors = {f"engine.{k}": v.detach().cpu().contiguous() for k, v in engine.named_parameters()}
    save_file(tensors, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": CHECKPOINT_SCHEMA,
                "contract": {
                    "sweep2_workspaces": 1,
                    "moe_num_experts": 8,
                    "moe_top_k": 2,
                    "moe_expert_dim": 128,
                    "moe_route_scale": 1.0,
                },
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
    fresh_engine = _build_compact_cuda_engine(dev)
    fresh_omni = LanguageOnlyOmni(fresh_engine)
    loaded_n = load_warmstart_model_weights(ckpt_dir, fresh_omni)
    assert loaded_n == len(tensors)
    assert getattr(fresh_engine.core.controller, "loop_query_conditioning", False)
    assert all(getattr(b, "loop_routing", False) for b in fresh_engine.sweep2_moe.blocks)
    fresh_engine.eval()
    fresh_engine.sweep2_num_loops = 3
    fresh_engine.configure_long_context_chunking(False)
    engine.configure_long_context_chunking(False)
    with torch.no_grad():
        h_ref = engine.forward_packed(packed, schedule, input_ids=input_ids)
        h_reloaded = fresh_engine.forward_packed(packed, schedule, input_ids=input_ids)
    torch.testing.assert_close(h_reloaded, h_ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_per_token_adaptive_k_batch_invariance_chunked_bwd_and_decode():
    from src.core.blocks import build_packed_metadata
    from src.omni_decode import CudaGraphGreedyDecode, IncrementalDecodeCache
    from src.omni_inference import inference_context, next_token_logits
    from tests.test_omni_decode import LanguageOnlyOmni
    from tests.test_omni_long_context import _build_compact_cuda_engine

    dev = torch.device("cuda:0")
    engine = _build_compact_cuda_engine(dev)
    engine.memory.enable_rms_gate(init_gain=0.1)
    engine.core.controller.enable_loop_step_conditioning(max_loops=8, init_anchor_alpha=0.25)
    engine.enable_loop_refinement(max_loops=8, init_bias=-0.6)
    # Intentionally call enable_loop_specialization BEFORE attach_sweep2_moe to verify order independence
    engine.enable_loop_specialization(max_loops=8)
    engine.attach_sweep2_moe(num_experts=8, top_k=2, expert_dim=128)
    engine.sweep2_moe.to(device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        torch.manual_seed(20261220)
        base_margin = torch.arange(8, device=dev, dtype=torch.float32) * 2.0
        for b_i, blk in enumerate(engine.sweep2_moe.blocks):
            blk.down_proj.normal_(mean=0.0, std=0.04)
            for l_i in range(blk.loop_router_bias.shape[0]):
                blk.loop_router_bias[l_i].copy_(torch.roll(base_margin, shifts=(l_i * 2 + b_i)))
        engine.core.controller.loop_refine_weight.normal_(mean=0.0, std=0.10)
        engine.core.controller.loop_query_embed.normal_(mean=0.0, std=0.08)
    engine.to(device=dev)
    engine.promote_precision_gates_fp32()

    # Calibrate an intermediate eps at the widest interior gap of per-token loop-1 deltas so SOME rows
    # halt at K=2 while others continue to K=3..4 without sitting on a 1e-4 BF16 boundary tie.
    input_ids, packed, schedule = _make_tiny_inputs(dev, seq_len=32)
    engine.eval()
    engine.configure_long_context_chunking(False)
    with torch.no_grad():
        engine.sweep2_num_loops = 1
        engine.sweep2_early_stop_eps = 0.0
        h_l1 = engine.forward_packed(packed, schedule, input_ids=input_ids)
        engine.sweep2_num_loops = 2
        h_l2 = engine.forward_packed(packed, schedule, input_ids=input_ids)
        tok_d = ((h_l2 - h_l1).float().norm(dim=-1) / (h_l2.float().norm(dim=-1) + 1e-6)).sort().values
        # Wait: sweep2 checks pre-final_norm r, so also probe binary search or sorted Sweep-2 deltas:
        lo, hi = 1e-4, 0.5
        best_eps = float(engine.last_sweep2_loop_deltas[1])
        best_gap_score = -1.0
        for cand in torch.linspace(
            float(engine.last_sweep2_loop_deltas[1]) * 0.6,
            float(engine.last_sweep2_loop_deltas[1]) * 1.4,
            17,
        ).tolist():
            engine.enable_adaptive_k(eps=cand, max_loops=4)
            _ = engine.forward_packed(packed, schedule, input_ids=input_ids)
            ml = engine.last_sweep2_mean_token_loops
            if 2.2 <= ml <= 3.8:
                best_eps = cand
                break
    engine.enable_adaptive_k(eps=best_eps, max_loops=4)

    # 1. Unchunked vs chunked forward + backward parity under Adaptive-K
    import src.core.sweep2 as sweep2_mod

    old_act_chunk = sweep2_mod.SWEEP2_ACTIVE_CHUNK
    try:
        sweep2_mod.SWEEP2_ACTIVE_CHUNK = 8
        engine.train()
        engine.sweep2_bptt_loops = 4
        engine.configure_long_context_chunking(False)
        engine.zero_grad(set_to_none=True)
        h_unchunk = engine.forward_packed(packed, schedule, input_ids=input_ids)
        mean_loops_unchunk = engine.last_sweep2_mean_token_loops
        assert 1.0 < mean_loops_unchunk <= 4.0
        h_unchunk.float().pow(2).mean().backward()
        grad_unchunk = engine.core.controller.loop_query_embed.grad.detach().clone()

        engine.configure_long_context_chunking(
            True, source_checkpoint_group=4, sweep1_token_chunk=256, memory_scan_chunk=256
        )
        engine.zero_grad(set_to_none=True)
        h_chunk = engine.forward_packed(packed, schedule, input_ids=input_ids)
        mean_loops_chunk = engine.last_sweep2_mean_token_loops
        h_chunk.float().pow(2).mean().backward()
        grad_chunk = engine.core.controller.loop_query_embed.grad.detach().clone()
    finally:
        sweep2_mod.SWEEP2_ACTIVE_CHUNK = old_act_chunk
        engine.configure_long_context_chunking(False)

    cos_fwd = torch.nn.functional.cosine_similarity(
        h_unchunk.float().flatten(), h_chunk.float().flatten(), dim=0
    ).item()
    cos_bwd = torch.nn.functional.cosine_similarity(
        grad_unchunk[:4].float().flatten(), grad_chunk[:4].float().flatten(), dim=0
    ).item()
    assert cos_fwd > 0.999, f"Adaptive-K chunked vs unchunked forward cosine={cos_fwd}"
    assert cos_bwd > 0.995, f"Adaptive-K chunked vs unchunked backward cosine={cos_bwd}"
    assert abs(mean_loops_unchunk - mean_loops_chunk) < 0.15

    # 2. Batch-size invariance: two episodes with different Adaptive-K stopping depths packed together vs individually
    engine.eval()
    engine.configure_long_context_chunking(False)
    seq_a = torch.tensor([11, 22, 33, 44, 55, 66, 77, 88], device=dev, dtype=torch.long)
    seq_b = torch.tensor([101, 102, 103, 104, 105, 106, 107, 108, 109, 110], device=dev, dtype=torch.long)
    mask_a = torch.tensor([False, False, False, False, True, True, True, True], device=dev)
    mask_b = torch.tensor([False, False, False, False, False, True, True, True, True, True], device=dev)
    with torch.no_grad():
        pa = build_packed_metadata([len(seq_a)], dev)
        sa = build_sweep2_schedule(pa, mask_a)
        eva = engine.encode_source(engine.core.embed_tokens(seq_a), pa)

        pb = build_packed_metadata([len(seq_b)], dev)
        sb = build_sweep2_schedule(pb, mask_b)
        evb = engine.encode_source(engine.core.embed_tokens(seq_b), pb)

        ha = engine.forward_from_evidence(eva, pa, sa)
        la = engine.last_sweep2_mean_token_loops
        hb = engine.forward_from_evidence(evb, pb, sb)
        lb = engine.last_sweep2_mean_token_loops

        pab = build_packed_metadata([len(seq_a), len(seq_b)], dev)
        sab = build_sweep2_schedule(pab, torch.cat([mask_a, mask_b], dim=0))
        hab = engine.forward_from_evidence(torch.cat([eva, evb], dim=0), pab, sab)
        lab = engine.last_sweep2_mean_token_loops
    cos_bi = torch.nn.functional.cosine_similarity(
        torch.cat([ha, hb], dim=0).float().flatten(), hab.float().flatten(), dim=0
    ).item()
    assert cos_bi > 0.9995, f"Per-token Adaptive-K batch invariance cosine={cos_bi}"
    expected_lab = (la * int(mask_a.sum().item()) + lb * int(mask_b.sum().item())) / float(
        int(mask_a.sum().item()) + int(mask_b.sum().item())
    )
    assert abs(lab - expected_lab) < 1e-4, f"Expected exact token-weighted loops {expected_lab}, got {lab}"

    # 3. IncrementalDecodeCache prefill + step + append_tokens parity under Adaptive-K
    omni = LanguageOnlyOmni(engine)
    prompts = [[7, 15, 29, 43], [61, 62, 63, 64, 65, 66, 67]]
    with inference_context(omni):
        cache = IncrementalDecodeCache(omni, max_new_tokens=10, fused_norms=False)
        seqs = [list(p) for p in prompts]
        got0 = cache.prefill(seqs)
        ref0 = next_token_logits(omni, seqs)
        assert bool((torch.nn.functional.cosine_similarity(got0.float(), ref0.float(), dim=-1) > 0.998).all())

        step_toks = [120, 121]
        for s, t in zip(seqs, step_toks, strict=True):
            s.append(t)
        got1 = cache.step(torch.tensor(step_toks, device=dev, dtype=torch.long))
        ref1 = next_token_logits(omni, seqs)
        assert bool((torch.nn.functional.cosine_similarity(got1.float(), ref1.float(), dim=-1) > 0.998).all())

        app_toks = [[140, 141], [150, 151, 152]]
        for s, ex in zip(seqs, app_toks, strict=True):
            s.extend(ex)
        got2 = cache.append_tokens(app_toks)
        ref2 = next_token_logits(omni, seqs)
        # Multi-step prefill -> recurrent GDN step -> chunked GDN append across 4 Pass-2 loops
        # accumulates ~2e-3 BF16 ULP drift on small random-init weights.
        assert bool((torch.nn.functional.cosine_similarity(got2.float(), ref2.float(), dim=-1) > 0.995).all())

        # 4. CudaGraphGreedyDecode exact greedy parity with Adaptive-K active
        eager_ad = IncrementalDecodeCache(omni, max_new_tokens=8, fused_norms=True)
        cap_ad = IncrementalDecodeCache(omni, max_new_tokens=8, fused_norms=True)
        eager_ad.prefill(prompts)
        cap_ad.prefill(prompts)
        toks_ad = torch.tensor([91, 92], dtype=torch.long, device=dev)
        graph_ad = CudaGraphGreedyDecode(cap_ad, toks_ad)
        for _ in range(3):
            exp_t = eager_ad.step(toks_ad).argmax(-1)
            act_t = graph_ad.step(toks_ad)
            torch.testing.assert_close(act_t, exp_t, rtol=0, atol=0)
            toks_ad = exp_t




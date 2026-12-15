# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CUDA tests for variable-K Pass-2 latent recurrence in ATSA-RMS."""

from __future__ import annotations

import pytest
import torch

from src.core.blocks import PROCEDURE, PackedBatch
from src.core.ce_loss import build_sweep2_schedule
from src.omni_core import OmniLanguageEngine


def _make_tiny_inputs(dev: torch.device, seq_len: int = 32):
    torch.manual_seed(42)
    input_ids = torch.randint(10, 1000, (seq_len,), device=dev, dtype=torch.long)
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

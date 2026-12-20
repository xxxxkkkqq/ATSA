# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CPU-safe unit tests for the 124M 3-way matched pretraining ablation pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch

from tools.atsa_jlens import ATSAProbeAdapter
from tools.pretrain_124m_ablation import (
    ATSA124MLM,
    LoopedHybrid124MLM,
    SinglePass124MLM,
    Uint16ShardStream,
    apply_rope,
    batched_exclusive_affine_prefix_scan_fp32,
    build_124m_model,
    chunked_tied_ce_loss,
    count_unique_parameters,
    load_124m_checkpoint,
    make_124m_config,
    precompute_rope_cos_sin,
    save_124m_checkpoint,
)
from tools.triton_124m_kernels import (
    _RefAdjointExclusiveAffineScanFn,
    ref_add_rms_norm,
    ref_exclusive_affine_scan_sequential,
    ref_fused_linear_ce_1pass,
    ref_gated_rms_norm,
    ref_gdn_beta_decay,
    ref_mul_sigmoid,
    ref_rms_norm,
    ref_rmsnorm_rope,
)


def test_124m_exact_parameter_matching_within_half_percent() -> None:
    counts = {}
    for arch in ("transformer", "hybrid", "looped", "atsa", "atsa_rms", "atsa_vark"):
        cfg = make_124m_config(arch)
        with torch.device("meta"):
            model = build_124m_model(cfg)
        counts[arch] = count_unique_parameters(model)

    # All six models must sit near 124.8M and match each other within 0.5%
    for arch, n in counts.items():
        assert 123_500_000 <= n <= 126_000_000, f"{arch} param count out of band: {n:,}"
    lo, hi = min(counts.values()), max(counts.values())
    rel_spread = (hi - lo) / lo
    assert rel_spread < 0.005, f"Parameter spread too wide: {counts} (rel={rel_spread:.4f})"


def test_fp32_blelloch_exclusive_prefix_scan_matches_sequential_reference() -> None:
    torch.manual_seed(7)
    bsz, seqlen, slots, d = 2, 19, 2, 8
    beta = torch.rand(bsz, seqlen, slots) * 0.4
    payload = torch.randn(bsz, seqlen, d)
    is_start = torch.zeros(bsz, seqlen, dtype=torch.bool)
    is_start[:, 0] = True
    is_start[0, 7] = True
    is_start[1, 11] = True

    got = batched_exclusive_affine_prefix_scan_fp32(beta, payload, is_start)

    # Exact sequential reference
    ref = torch.zeros_like(got)
    state = torch.zeros(bsz, slots, d, dtype=torch.float32)
    for t in range(seqlen):
        reset = is_start[:, t]
        state = torch.where(reset[:, None, None], 0.0, state)
        ref[:, t] = state
        bt = beta[:, t, :, None]
        state = (1.0 - bt) * state + bt * payload[:, t, None, :]

    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("arch", ("transformer", "hybrid", "looped", "atsa", "atsa_rms", "atsa_vark"))
def test_strict_causality_and_full_gradient_flow(arch: str) -> None:
    torch.manual_seed(11)
    cfg = make_124m_config(arch, vocab_size=128, hidden_size=64, n_layers=4)
    cfg.eot_token_id = 127
    if arch == "atsa_vark":
        cfg.early_stop_eps = 0.0  # exercise all 4 loops so every loop parameter receives gradients
    model = build_124m_model(cfg)
    model.eval()

    x1 = torch.randint(0, 120, (2, 12))
    x2 = x1.clone()
    x2[:, 7:] = (x2[:, 7:] + 13) % 120

    with torch.no_grad():
        h1 = model.forward_hidden(x1)
        h2 = model.forward_hidden(x2)
    # Changing tokens at positions >= 7 must NEVER affect hidden states at positions < 7
    assert torch.allclose(h1[:, :7], h2[:, :7], atol=1e-5), f"Causality violation in {arch}"

    # Verify gradients flow cleanly through every parameter
    model.train()
    y = torch.randint(0, 120, (2, 12))
    h = model.forward_hidden(x1)
    loss = chunked_tied_ce_loss(h, model.lm_head.weight, y, chunk_tokens=10)
    loss.backward()
    zero_grad_names = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
    ]
    assert not zero_grad_names, f"Missing/non-finite gradients in {arch}: {zero_grad_names}"


@pytest.mark.parametrize("arch", ("atsa", "atsa_rms", "atsa_vark"))
def test_atsa_target_selective_pass2_matches_full_pass2_and_jlens_trace(arch: str) -> None:
    torch.manual_seed(19)
    cfg = make_124m_config(arch, vocab_size=128, hidden_size=64, n_layers=4)
    cfg.eot_token_id = 127
    model = build_124m_model(cfg)
    assert isinstance(model, ATSA124MLM)
    model.eval()

    x = torch.randint(0, 120, (1, 10))
    x[0, 4] = cfg.eot_token_id  # document boundary inside window
    target_idx = torch.tensor([3, 6, 9], dtype=torch.long)

    with torch.no_grad():
        h_full = model.forward_hidden(x)
        h_sel = model.forward_hidden(x, target_indices=target_idx)
        assert torch.allclose(h_full[:, target_idx], h_sel, atol=1e-5)

        adapter = ATSAProbeAdapter(model, kind="generic")
        traced = adapter.trace_single_prompt(x[0])
        assert torch.allclose(traced["final_hidden"], h_full[0, -1], atol=1e-5)
        for key in ("evidence", "sweep1_root", "mem_slot0", "mem_slot1", "mem_read", "sweep2_in"):
            assert key in traced and traced[key].shape == (64,)


def test_looped_hybrid_jlens_trace_matches_forward() -> None:
    torch.manual_seed(29)
    cfg = make_124m_config("looped", vocab_size=128, hidden_size=64, n_layers=4)
    model = build_124m_model(cfg)
    assert isinstance(model, LoopedHybrid124MLM)
    model.eval()
    x = torch.randint(0, 120, (1, 10))
    with torch.no_grad():
        h_full = model.forward_hidden(x)
        adapter = ATSAProbeAdapter(model, kind="generic")
        traced = adapter.trace_single_prompt(x[0])
        assert torch.allclose(traced["final_hidden"], h_full[0, -1], atol=1e-5)
        for key in ("loop1_gqa1", "loop1_out", "loop2_in", "loop2_gqa1", "loop2_out"):
            assert key in traced and traced[key].shape == (64,)


def test_uint16_shard_stream_cross_shard_boundary_determinism() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p0 = Path(tmp) / "train_000.bin"
        p1 = Path(tmp) / "train_001.bin"
        a0 = np.arange(0, 100, dtype=np.uint16)
        a1 = np.arange(100, 200, dtype=np.uint16)
        a0.tofile(p0)
        a1.tofile(p1)

        stream = Uint16ShardStream([p0, p1], seq_len=16, batch_size=2)
        # Step 3 starts at offset 3 * 32 = 96 -> crosses cleanly from shard 0 (96..99) into shard 1 (100..128)
        x, y = stream.get_batch(3, torch.device("cpu"))
        assert x.shape == (2, 16) and y.shape == (2, 16)
        expected_x = torch.arange(96, 128, dtype=torch.long).reshape(2, 16)
        expected_y = torch.arange(97, 129, dtype=torch.long).reshape(2, 16)
        assert torch.equal(x, expected_x)
        assert torch.equal(y, expected_y)


def test_exclusive_affine_scan_reverse_adjoint_gradcheck_fp64() -> None:
    """Verify exact analytical reverse-time adjoint backward against finite differences."""
    torch.manual_seed(23)
    bsz, seqlen, slots, d = 2, 9, 2, 4
    beta = (torch.rand(bsz, seqlen, slots, dtype=torch.float64) * 0.6 + 0.1).requires_grad_(True)
    payload = torch.randn(bsz, seqlen, d, dtype=torch.float64, requires_grad=True)
    is_start = torch.zeros(bsz, seqlen, dtype=torch.bool)
    is_start[:, 0] = True
    is_start[0, 4] = True
    is_start[1, 6] = True

    # Forward matches sequential reference to machine epsilon
    out_adj = _RefAdjointExclusiveAffineScanFn.apply(beta, payload, is_start)
    out_ref = ref_exclusive_affine_scan_sequential(beta, payload, is_start)
    assert torch.allclose(out_adj, out_ref, atol=1e-12, rtol=1e-12)

    # Exact reverse-adjoint backward passes float64 finite-difference gradcheck
    assert torch.autograd.gradcheck(
        lambda b, p: _RefAdjointExclusiveAffineScanFn.apply(b, p, is_start),
        (beta, payload),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )


def test_fused_124m_kernel_formulas_match_eager_autograd() -> None:
    """Verify all fused kernel forward + backward formulas match naive PyTorch autograd."""
    torch.manual_seed(31)
    bsz, seqlen, n_heads, d = 2, 7, 4, 16
    eps = 1e-6

    # 1. Fused QK-RMSNorm + RoPE (including strided non-contiguous input!)
    raw = torch.randn(bsz, seqlen, n_heads, 2 * d, requires_grad=True)
    w = torch.randn(d, requires_grad=True)
    cos, sin = precompute_rope_cos_sin(seqlen, d, 10_000.0, torch.device("cpu"))
    q_slice, gate_slice = raw.chunk(2, dim=-1)
    y_fused = ref_rmsnorm_rope(q_slice, w, cos, sin, eps)
    y_eager = apply_rope(ref_rms_norm(q_slice, w, eps), cos, sin)
    assert torch.allclose(y_fused, y_eager, atol=1e-6, rtol=1e-5)

    # 2. Fused Add + RMSNorm
    res = torch.randn(bsz, seqlen, d, requires_grad=True)
    delta = torch.randn(bsz, seqlen, d, requires_grad=True)
    x_out, y_norm = ref_add_rms_norm(res, delta, w, eps)
    assert torch.allclose(x_out, res + delta, atol=1e-6)
    assert torch.allclose(y_norm, ref_rms_norm(res + delta, w, eps), atol=1e-6)

    # 3. Fused MulSigmoid & GatedRMSNorm & GDN Beta/Decay
    o = torch.randn(bsz, seqlen, n_heads, d)
    assert torch.allclose(ref_mul_sigmoid(o, gate_slice), (o * gate_slice.sigmoid()).reshape(bsz, seqlen, -1), atol=1e-6)
    assert torch.allclose(
        ref_gated_rms_norm(o, gate_slice, w, eps),
        (ref_rms_norm(o, w, eps) * torch.nn.functional.silu(gate_slice)).reshape(bsz, seqlen, -1),
        atol=1e-6,
    )
    rb = torch.randn(bsz, seqlen, n_heads)
    ra = torch.randn(bsz, seqlen, n_heads)
    alog = torch.randn(n_heads)
    dt = torch.randn(n_heads)
    beta, decay = ref_gdn_beta_decay(rb, ra, alog, dt)
    assert torch.allclose(beta, rb.sigmoid(), atol=1e-6)
    assert torch.allclose(decay, -alog.exp() * torch.nn.functional.softplus(ra + dt), atol=1e-6)

    # 4. Chunked 1-pass tied CE matches F.cross_entropy on both loss & gradients
    h1 = torch.randn(bsz, seqlen, d, requires_grad=True)
    w1 = torch.randn(37, d, requires_grad=True)
    tgt = torch.randint(0, 37, (bsz, seqlen))
    loss_chunked = ref_fused_linear_ce_1pass(h1, w1, tgt, chunk_tokens=5)
    loss_chunked.backward()

    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    loss_ref = torch.nn.functional.cross_entropy(torch.nn.functional.linear(h2, w2).reshape(-1, 37), tgt.reshape(-1))
    loss_ref.backward()
    assert torch.allclose(loss_chunked, loss_ref, atol=1e-6)
    assert torch.allclose(h1.grad, h2.grad, atol=1e-6)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-6)


@pytest.mark.parametrize("arch", ("transformer", "hybrid", "looped", "atsa", "atsa_rms", "atsa_vark"))
def test_124m_checkpoint_save_and_load_roundtrip(arch: str) -> None:
    torch.manual_seed(41)
    cfg = make_124m_config(arch, vocab_size=128, hidden_size=64, n_layers=4)
    model = build_124m_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 120, (2, 10))
    with torch.no_grad():
        h_before = model.forward_hidden(x)
        if isinstance(model, SinglePass124MLM):
            # Also confirm fused Add+RMSNorm chain equals layer-by-layer forward
            z = model.embed_tokens(x)
            cos, sin = model._get_rope(x.shape[1], x.device)
            for blk in model.layers:
                z = blk(z, cos, sin)
            assert torch.allclose(h_before, model.final_norm(z), atol=1e-5)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "ckpt"
        save_124m_checkpoint(ckpt, model, opt, cfg, step=5, tokens_seen=1024, val_loss=2.5)
        reloaded, cfg2, meta = load_124m_checkpoint(ckpt, device="cpu")
        assert cfg2 == cfg and meta["step"] == 5
        with torch.no_grad():
            h_after = reloaded.forward_hidden(x)
        assert torch.allclose(h_before, h_after, atol=1e-6)


def test_atsa_vark_adaptive_k_batch_invariance_and_multi_k_eval() -> None:
    from tools.eval_124m_ablation import eval_atsa_vark_multi_k

    torch.manual_seed(53)
    cfg = make_124m_config("atsa_vark", vocab_size=128, hidden_size=64, n_layers=4)
    model = build_124m_model(cfg)
    assert isinstance(model, ATSA124MLM)
    model.eval()
    model.sweep2_num_loops = 4
    model.sweep2_early_stop_eps = 0.05

    x = torch.randint(0, 120, (2, 12))
    with torch.no_grad():
        h_batch = model.forward_hidden(x)
        h_single0 = model.forward_hidden(x[:1])
        h_single1 = model.forward_hidden(x[1:])
    assert torch.allclose(h_batch[0], h_single0[0], atol=1e-5)
    assert torch.allclose(h_batch[1], h_single1[0], atol=1e-5)
    assert 1.0 <= model.last_mean_token_loops <= 4.0

    with tempfile.TemporaryDirectory() as tmp:
        val_bin = Path(tmp) / "val_000.bin"
        np.random.default_rng(7).integers(0, 120, size=256, dtype=np.uint16).tofile(val_bin)
        res = eval_atsa_vark_multi_k(
            model, val_bin, torch.device("cpu"), seq_len=16, batch_size=2, max_batches=2, early_stop_eps=0.025
        )
    assert set(res.keys()) == {"k1", "k2", "k4", "adaptive_eps0.025"}
    for metrics in res.values():
        assert metrics["ppl"] > 0.0 and metrics["top5pct_hard_nll"] > 0.0

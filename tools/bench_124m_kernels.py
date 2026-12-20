#!/usr/bin/env python3
# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CUDA SM120 numerical parity + tok/s micro-benchmark for the 124M fused kernels.

Run AFTER the active GPU training job finishes to:
1. Verify every custom CUDA Triton kernel (forward + backward) against exact PyTorch references.
2. Measure exact BF16 training throughput (tok/s) and peak VRAM across `transformer`, `hybrid`,
   and `atsa` at `seq_len=2048, micro_batch=16` (or custom batch size).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.pretrain_124m_ablation import (
    ATSA124MLM,
    build_124m_model,
    chunked_tied_ce_loss,
    count_unique_parameters,
    make_124m_config,
    precompute_rope_cos_sin,
)
from tools.triton_124m_kernels import (
    fused_linear_ce_124m,
    ref_add_rms_norm,
    ref_exclusive_affine_scan_sequential,
    ref_fused_linear_ce_1pass,
    ref_gated_rms_norm,
    ref_gdn_beta_decay,
    ref_mul_sigmoid,
    ref_rms_norm,
    ref_rmsnorm_rope,
    ref_swiglu,
    triton_add_rms_norm_124m,
    triton_exclusive_affine_scan_fp32,
    triton_gated_rms_norm_124m,
    triton_gdn_beta_decay_124m,
    triton_mul_sigmoid_124m,
    triton_rms_norm_124m,
    triton_rmsnorm_rope_124m,
    triton_swiglu_124m,
)


def _max_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def verify_cuda_kernel_parity(device: torch.device) -> None:
    torch.manual_seed(2026)
    bsz, seqlen, hq, d_head, d_model = 4, 128, 12, 64, 768

    # 1. RMSNorm
    x = torch.randn(bsz, seqlen, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(d_model, device=device, dtype=torch.float32, requires_grad=True)
    dy = torch.randn_like(x)
    y_t = triton_rms_norm_124m(x, w)
    y_t.backward(dy)
    dx_t, dw_t = x.grad.clone(), w.grad.clone()
    x.grad = w.grad = None
    y_r = ref_rms_norm(x, w)
    y_r.backward(dy)
    print(f"[parity] rms_norm         fwd={_max_err(y_t, y_r):.2e} dx={_max_err(dx_t, x.grad):.2e} dw={_max_err(dw_t, w.grad):.2e}")

    # 2. Add + RMSNorm
    r = torch.randn(bsz, seqlen, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
    dlt = torch.randn_like(r, requires_grad=True)
    w2 = torch.randn(d_model, device=device, dtype=torch.float32, requires_grad=True)
    gx, gy = torch.randn_like(r), torch.randn_like(r)
    xo_t, yn_t = triton_add_rms_norm_124m(r, dlt, w2)
    (xo_t * gx + yn_t * gy).sum().backward()
    dr_t, dd_t, dw2_t = r.grad.clone(), dlt.grad.clone(), w2.grad.clone()
    r.grad = dlt.grad = w2.grad = None
    xo_r, yn_r = ref_add_rms_norm(r, dlt, w2)
    (xo_r * gx + yn_r * gy).sum().backward()
    print(
        f"[parity] add_rms_norm     xo={_max_err(xo_t, xo_r):.2e} yn={_max_err(yn_t, yn_r):.2e} "
        f"dr={_max_err(dr_t, r.grad):.2e} dd={_max_err(dd_t, dlt.grad):.2e} dw={_max_err(dw2_t, w2.grad):.2e}"
    )

    # 3. Strided QK-RMSNorm + RoPE
    packed = torch.randn(bsz, seqlen, hq, 2 * d_head, device=device, dtype=torch.bfloat16, requires_grad=True)
    wq = torch.randn(d_head, device=device, dtype=torch.float32, requires_grad=True)
    cos, sin = precompute_rope_cos_sin(seqlen, d_head, 10_000.0, device)
    dq = torch.randn(bsz, seqlen, hq, d_head, device=device, dtype=torch.bfloat16)
    q_s, _ = packed.chunk(2, dim=-1)
    y_t = triton_rmsnorm_rope_124m(q_s, wq, cos, sin)
    y_t.backward(dq)
    dp_t, dwq_t = packed.grad.clone(), wq.grad.clone()
    packed.grad = wq.grad = None
    q_s2, _ = packed.chunk(2, dim=-1)
    y_r = ref_rmsnorm_rope(q_s2, wq, cos, sin)
    y_r.backward(dq)
    print(f"[parity] rmsnorm_rope     fwd={_max_err(y_t, y_r):.2e} dp={_max_err(dp_t, packed.grad):.2e} dw={_max_err(dwq_t, wq.grad):.2e}")

    # 4. Strided MulSigmoid
    o = torch.randn(bsz, seqlen, hq, d_head, device=device, dtype=torch.bfloat16, requires_grad=True)
    packed.grad = None
    _, g_s = packed.chunk(2, dim=-1)
    dy_flat = torch.randn(bsz, seqlen, hq * d_head, device=device, dtype=torch.bfloat16)
    y_t = triton_mul_sigmoid_124m(o, g_s)
    y_t.backward(dy_flat)
    do_t, dp_t = o.grad.clone(), packed.grad.clone()
    o.grad = packed.grad = None
    _, g_s2 = packed.chunk(2, dim=-1)
    y_r = ref_mul_sigmoid(o, g_s2)
    y_r.backward(dy_flat)
    print(f"[parity] mul_sigmoid      fwd={_max_err(y_t, y_r):.2e} do={_max_err(do_t, o.grad):.2e} dg={_max_err(dp_t, packed.grad):.2e}")

    # 5. SwiGLU
    gu = torch.randn(bsz, seqlen, 2 * 1920, device=device, dtype=torch.bfloat16, requires_grad=True)
    dact = torch.randn(bsz, seqlen, 1920, device=device, dtype=torch.bfloat16)
    y_t = triton_swiglu_124m(gu)
    y_t.backward(dact)
    dgu_t = gu.grad.clone()
    gu.grad = None
    y_r = ref_swiglu(gu)
    y_r.backward(dact)
    print(f"[parity] swiglu           fwd={_max_err(y_t, y_r):.2e} dgu={_max_err(dgu_t, gu.grad):.2e}")

    # 6. GDN Beta/Decay (strided)
    zba = torch.randn(bsz, seqlen, d_model + 2 * hq, device=device, dtype=torch.bfloat16, requires_grad=True)
    alog = torch.randn(hq, device=device, dtype=torch.float32, requires_grad=True)
    dtb = torch.randn(hq, device=device, dtype=torch.float32, requires_grad=True)
    _, rb, ra = zba.split((d_model, hq, hq), dim=-1)
    db_g, dd_g = torch.randn(bsz, seqlen, hq, device=device, dtype=torch.bfloat16), torch.randn(bsz, seqlen, hq, device=device, dtype=torch.float32)
    b_t, d_t = triton_gdn_beta_decay_124m(rb, ra, alog, dtb, beta_dtype=torch.bfloat16)
    (b_t.float() * db_g.float() + d_t * dd_g).sum().backward()
    dz_t, da_t, ddt_t = zba.grad.clone(), alog.grad.clone(), dtb.grad.clone()
    zba.grad = alog.grad = dtb.grad = None
    _, rb2, ra2 = zba.split((d_model, hq, hq), dim=-1)
    b_r, d_r = ref_gdn_beta_decay(rb2, ra2, alog, dtb, beta_dtype=torch.bfloat16)
    (b_r.float() * db_g.float() + d_r * dd_g).sum().backward()
    print(
        f"[parity] gdn_beta_decay   b={_max_err(b_t, b_r):.2e} d={_max_err(d_t, d_r):.2e} "
        f"dzba={_max_err(dz_t, zba.grad):.2e} dalog={_max_err(da_t, alog.grad):.2e} ddt={_max_err(ddt_t, dtb.grad):.2e}"
    )

    # 7. Strided Gated RMSNorm
    zba.grad = None
    rz, _, _ = zba.split((d_model, hq, hq), dim=-1)
    z_v = rz.view(bsz, seqlen, hq, d_head)
    o.grad = None
    wn = torch.randn(d_head, device=device, dtype=torch.float32, requires_grad=True)
    y_t = triton_gated_rms_norm_124m(o, z_v, wn)
    y_t.backward(dy_flat)
    do_t, dz_t, dwn_t = o.grad.clone(), zba.grad.clone(), wn.grad.clone()
    o.grad = zba.grad = wn.grad = None
    rz2, _, _ = zba.split((d_model, hq, hq), dim=-1)
    y_r = ref_gated_rms_norm(o, rz2.view(bsz, seqlen, hq, d_head), wn)
    y_r.backward(dy_flat)
    print(
        f"[parity] gated_rms_norm   fwd={_max_err(y_t, y_r):.2e} do={_max_err(do_t, o.grad):.2e} "
        f"dz={_max_err(dz_t, zba.grad):.2e} dw={_max_err(dwn_t, wn.grad):.2e}"
    )

    # 8. Single-Pass FP32 Exclusive Prefix Scan
    beta = (torch.rand(bsz, seqlen, 2, device=device, dtype=torch.float32) * 0.5).requires_grad_(True)
    pay = torch.randn(bsz, seqlen, d_model, device=device, dtype=torch.float32, requires_grad=True)
    is_start = torch.zeros(bsz, seqlen, dtype=torch.bool, device=device)
    is_start[:, 0] = True
    is_start[:, 47] = True
    is_start[1, 91] = True
    dscan = torch.randn(bsz, seqlen, 2, d_model, device=device, dtype=torch.float32)
    y_t = triton_exclusive_affine_scan_fp32(beta, pay, is_start)
    y_t.backward(dscan)
    db_t, dp_t = beta.grad.clone(), pay.grad.clone()
    beta.grad = pay.grad = None
    y_r = ref_exclusive_affine_scan_sequential(beta, pay, is_start)
    y_r.backward(dscan)
    print(
        f"[parity] exclusive_scan   fwd={_max_err(y_t, y_r):.2e} dbeta={_max_err(db_t, beta.grad):.2e} "
        f"dpay={_max_err(dp_t, pay.grad):.2e}"
    )

    # 9. Liger-Style 1-Pass Fused Linear CE
    h_ce = torch.randn(bsz, seqlen, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_ce = torch.randn(4096, d_model, device=device, dtype=torch.float32, requires_grad=True)
    tgt = torch.randint(0, 4096, (bsz, seqlen), device=device)
    l_t = fused_linear_ce_124m(h_ce, w_ce, tgt, chunk_tokens=192)
    (l_t * 0.125).backward()
    dh_t, dw_t = h_ce.grad.clone(), w_ce.grad.clone()
    h_ce.grad = w_ce.grad = None
    l_r = ref_fused_linear_ce_1pass(h_ce, w_ce, tgt, chunk_tokens=192)
    (l_r * 0.125).backward()
    print(
        f"[parity] fused_linear_ce  loss={abs(l_t.item() - l_r.item()):.2e} "
        f"dh={_max_err(dh_t, h_ce.grad):.2e} dw={_max_err(dw_t, w_ce.grad):.2e}"
    )


def benchmark_arch(arch: str, *, micro_batch: int, seq_len: int, warmup: int, iters: int, device: torch.device) -> None:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    cfg = make_124m_config(arch)
    model = build_124m_model(cfg).to(device)
    if isinstance(model, ATSA124MLM):
        for fn_name in ("initialize_root", "mix_heads", "update_goal", "write_scratch", "terminal_read"):
            setattr(model.controller, fn_name, torch.compile(getattr(model.controller, fn_name), mode="default"))
        for fn_name in ("writes", "read"):
            setattr(model.memory, fn_name, torch.compile(getattr(model.memory, fn_name), mode="default"))
        model._local_gqa_4slot = torch.compile(model._local_gqa_4slot, mode="default")  # type: ignore[method-assign]

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), fused=True)
    x = torch.randint(0, 50257, (micro_batch, seq_len), device=device)
    y = torch.randint(0, 50257, (micro_batch, seq_len), device=device)

    for _ in range(warmup):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(x)
            loss = chunked_tied_ce_loss(h, model.lm_head.weight, y)
        loss.backward()
        opt.step()

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(x)
            loss = chunked_tied_ce_loss(h, model.lm_head.weight, y)
        loss.backward()
        opt.step()
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    tps = (micro_batch * seq_len * iters) / dt
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    eta_2p5b_h = 2_500_000_000 / tps / 3600.0
    print(
        f"[bench] {arch:12s} | params={count_unique_parameters(model):,} | B={micro_batch} T={seq_len} "
        f"| {tps:,.0f} tok/s | peak_vram={peak_gib:.2f} GiB | 2.5B ETA={eta_2p5b_h:.2f}h",
        flush=True,
    )
    del model, opt, x, y
    torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser(description="CUDA parity & throughput micro-benchmark for 124M fused kernels")
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    verify_cuda_kernel_parity(device)
    for arch in ("transformer", "hybrid", "atsa"):
        benchmark_arch(
            arch,
            micro_batch=args.micro_batch,
            seq_len=args.seq_len,
            warmup=args.warmup,
            iters=args.iters,
            device=device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

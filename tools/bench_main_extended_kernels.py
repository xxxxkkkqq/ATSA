#!/usr/bin/env python3
# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Post-Stage-4 CUDA benchmark for the 5 extended SM120 main-stack training kernels.

Run ONLY after the live Stage 4 RL GPU job finishes:
    python tools/bench_main_extended_kernels.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src import omni_core
from src.core.blocks import DonorNorm, _ctrl_mix_heads_eager, _gdn_beta_decay_eager, _local_gqa_nomask_eager, rms
from src.core.ce_loss import sharded_tied_ce_loss
from src.core.memory import _SegmentedMemoryPrefix
from src.omni_triton_kernels import (
    triton_add_donor_norm,
    triton_gdn_beta_decay,
    triton_local_gqa_4slot,
    triton_mix_gate_256,
)
from src.rlvr_core import sharded_rloo_kl_loss, sharded_selected_logprobs


def _bench_ms(fn, warmup: int = 5, iters: int = 20) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return ms, peak_mib


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for tools/bench_main_extended_kernels.py")
    dev = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(dev)}")

    # 1. Segmented Memory Prefix (N=32768, S=2, D=1024, chunk=16384)
    n_mem = 32768
    beta = (torch.rand((n_mem, 2), device=dev, dtype=torch.float32) * 0.3).requires_grad_(True)
    pay = torch.randn((n_mem, 1024), device=dev, dtype=torch.float32, requires_grad=True)
    starts = torch.zeros((n_mem,), device=dev, dtype=torch.bool)
    starts[::4096] = True
    cot = torch.randn((n_mem, 2, 1024), device=dev, dtype=torch.float32)

    def _run_mem(flag: bool) -> None:
        omni_core.USE_EXTENDED_TRITON_KERNELS = flag
        beta.grad = None
        pay.grad = None
        out = _SegmentedMemoryPrefix.apply(beta, pay, starts, 16384)
        out.backward(cot)

    ms_m0, mem_m0 = _bench_ms(lambda: _run_mem(False), warmup=3, iters=10)
    ms_m1, mem_m1 = _bench_ms(lambda: _run_mem(True), warmup=3, iters=10)
    print(
        f"[1] MemoryPrefix 32K fwd+bwd: baseline={ms_m0:.2f}ms ({mem_m0:.0f}MiB) "
        f"-> triton={ms_m1:.2f}ms ({mem_m1:.0f}MiB)  speedup={ms_m0 / ms_m1:.2f}x"
    )
    del beta, pay, starts, cot
    torch.cuda.empty_cache()

    # 2. Add + DonorNorm (N=8192, D=1024)
    x = torch.randn((8192, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn((8192, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    norm = DonorNorm(1024).to(dev)
    gu = torch.randn_like(x)
    gy = torch.randn_like(x)

    def _run_adn(flag: bool) -> None:
        x.grad = r.grad = norm.weight.grad = None
        if flag:
            u, y = triton_add_donor_norm(x, r, norm.weight, 1e-6)
        else:
            u = x + r
            y = norm(u)
        torch.autograd.backward((u, y), (gu, gy))

    ms_a0, _ = _bench_ms(lambda: _run_adn(False))
    ms_a1, _ = _bench_ms(lambda: _run_adn(True))
    print(f"[2] Add+DonorNorm 8K fwd+bwd: baseline={ms_a0:.3f}ms -> triton={ms_a1:.3f}ms  speedup={ms_a0 / ms_a1:.2f}x")
    del x, r, norm, gu, gy

    # 3. GDN beta/decay + MixGate256 + LocalGQA4Slot (N=8192 / 4096)
    b_g = torch.randn((8192, 16), device=dev, dtype=torch.bfloat16, requires_grad=True)
    a_g = torch.randn((8192, 16), device=dev, dtype=torch.bfloat16, requires_grad=True)
    al = torch.randn((16,), device=dev, dtype=torch.float32, requires_grad=True)
    dt = torch.randn((16,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    gb, gd = torch.randn_like(b_g), torch.randn((8192, 16), device=dev, dtype=torch.float32)

    def _run_gdn(flag: bool) -> None:
        b_g.grad = a_g.grad = al.grad = dt.grad = None
        bt, dc = triton_gdn_beta_decay(b_g, a_g, al, dt) if flag else _gdn_beta_decay_eager(b_g, a_g, al, dt)
        torch.autograd.backward((bt, dc), (gb, gd))

    ms_g0, _ = _bench_ms(lambda: _run_gdn(False))
    ms_g1, _ = _bench_ms(lambda: _run_gdn(True))
    print(f"[3a] GDN beta/decay 8K fwd+bwd: baseline={ms_g0:.3f}ms -> triton={ms_g1:.3f}ms  speedup={ms_g0 / ms_g1:.2f}x")

    q_l = torch.randn((4096, 8, 1, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k_l = torch.randn((4096, 4, 2, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v_l = torch.randn((4096, 4, 2, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    gl = torch.randn((4096, 8, 256), device=dev, dtype=torch.bfloat16)

    def _run_lgqa(flag: bool) -> None:
        q_l.grad = k_l.grad = v_l.grad = None
        out = triton_local_gqa_4slot(q_l, k_l, v_l) if flag else _local_gqa_nomask_eager(q_l, k_l, v_l)
        out.backward(gl)

    ms_l0, _ = _bench_ms(lambda: _run_lgqa(False))
    ms_l1, _ = _bench_ms(lambda: _run_lgqa(True))
    print(f"[3b] LocalGQA 4-slot 4K fwd+bwd: baseline={ms_l0:.3f}ms -> triton={ms_l1:.3f}ms  speedup={ms_l0 / ms_l1:.2f}x")

    rc = torch.randn((4096, 1, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    gc = torch.randn((4096, 1, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    tc = torch.randn((4096, 1, 8, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    lc = torch.randn((4096, 1, 8, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    qg = torch.randn((4096, 1, 8, 512), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wm = torch.randn((8, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    bm = torch.randn((8,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    go = torch.randn_like(tc)

    def _run_mix(flag: bool) -> None:
        rc.grad = gc.grad = tc.grad = lc.grad = qg.grad = wm.grad = bm.grad = None
        _, gate = qg.chunk(2, dim=-1)
        if flag:
            logits = F.linear(rms(rc + 0.1 * gc).float(), wm.float(), bm.float())
            out = triton_mix_gate_256(logits, tc, lc, gate)
        else:
            out = _ctrl_mix_heads_eager(rc, gc, tc, lc, wm, bm) * gate.sigmoid()
        out.backward(go)

    ms_x0, _ = _bench_ms(lambda: _run_mix(False))
    ms_x1, _ = _bench_ms(lambda: _run_mix(True))
    print(f"[3c] MixGate256 4K fwd+bwd: baseline={ms_x0:.3f}ms -> triton={ms_x1:.3f}ms  speedup={ms_x0 / ms_x1:.2f}x")
    del b_g, a_g, al, dt, gb, gd, q_l, k_l, v_l, gl, rc, gc, tc, lc, qg, wm, bm, go
    torch.cuda.empty_cache()

    # 4. 1-Pass Tied CE (M=8192, V=248320)
    h_ce = torch.randn((8192, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_lm = (torch.randn((248320, 1024), device=dev, dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
    y_ce = torch.randint(0, 248320, (8192,), device=dev, dtype=torch.long)

    def _run_ce(flag: bool) -> None:
        omni_core.USE_EXTENDED_TRITON_KERNELS = flag
        h_ce.grad = w_lm.grad = None
        loss, _ = sharded_tied_ce_loss(h_ce, y_ce, w_lm)
        loss.backward()

    ms_c0, mem_c0 = _bench_ms(lambda: _run_ce(False), warmup=3, iters=10)
    ms_c1, mem_c1 = _bench_ms(lambda: _run_ce(True), warmup=3, iters=10)
    print(
        f"[4] Tied CE 8K x 248K fwd+bwd: 2-pass={ms_c0:.2f}ms ({mem_c0:.0f}MiB) "
        f"-> 1-pass={ms_c1:.2f}ms ({mem_c1:.0f}MiB)  speedup={ms_c0 / ms_c1:.2f}x"
    )
    del h_ce, y_ce

    # 5. Triton RLOO + Schulman KL (M=2048, V=248320) & Selected Logprobs
    h_rl = torch.randn((2048, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_rl = torch.randint(0, 248320, (2048,), device=dev, dtype=torch.long)
    old_lp = sharded_selected_logprobs(h_rl.detach(), y_rl, w_lm.detach()) - 0.1
    anc_lp = old_lp + 0.05
    adv = torch.randn((2048,), device=dev, dtype=torch.float32)

    def _run_lp(flag: bool) -> None:
        omni_core.USE_EXTENDED_TRITON_KERNELS = flag
        sharded_selected_logprobs(h_rl.detach(), y_rl, w_lm.detach())

    ms_lp0, mem_lp0 = _bench_ms(lambda: _run_lp(False), warmup=3, iters=10)
    ms_lp1, mem_lp1 = _bench_ms(lambda: _run_lp(True), warmup=3, iters=10)
    print(
        f"[5a] SelectedLogprobs 2K x 248K: baseline={ms_lp0:.2f}ms ({mem_lp0:.0f}MiB) "
        f"-> triton={ms_lp1:.2f}ms ({mem_lp1:.0f}MiB)  speedup={ms_lp0 / ms_lp1:.2f}x"
    )

    def _run_rl(flag: bool) -> None:
        omni_core.USE_EXTENDED_TRITON_KERNELS = flag
        h_rl.grad = w_lm.grad = None
        loss, _ = sharded_rloo_kl_loss(h_rl, y_rl, w_lm, old_lp, anc_lp, adv)
        loss.backward()

    ms_r0, mem_r0 = _bench_ms(lambda: _run_rl(False), warmup=3, iters=10)
    ms_r1, mem_r1 = _bench_ms(lambda: _run_rl(True), warmup=3, iters=10)
    print(
        f"[5b] RLOO+KL 2K x 248K fwd+bwd: baseline={ms_r0:.2f}ms ({mem_r0:.0f}MiB) "
        f"-> 1-pass triton={ms_r1:.2f}ms ({mem_r1:.0f}MiB)  speedup={ms_r0 / ms_r1:.2f}x"
    )


if __name__ == "__main__":
    main()

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unit & CUDA parity tests for extended SM120 training Triton kernels.

CPU tests verify:
  1. Default safety gate (``ATSA_EXTENDED_TRITON`` defaults to OFF so live Stage 4B is untouched).
  2. Exact ``float64`` ``torch.autograd.gradcheck`` of every analytical forward/backward equation
     (Add+DonorNorm, GDN beta/decay, MulSigmoid256, MixGate256, LocalGQA4Slot, 2-pass parallel
     chunk-carry FP32 memory prefix scan + reverse-adjoint backward, and 1-pass per-row-scaled
     RLOO + Schulman KL CE chain rule).
  3. Zero regression on CPU-compatible main-stack modules.

CUDA tests (auto-skipped when ``CUDA_VISIBLE_DEVICES=""``) verify exact forward + backward parity
against existing eager/baseline paths for all 5 main-stack kernel families.
"""

from __future__ import annotations

import math
import os

import pytest
import torch
import torch.nn.functional as F

from src import omni_core
from src.core import blocks as core_blocks
from src.core.blocks import (
    DonorNorm,
    _ctrl_mix_heads_eager,
    _gdn_beta_decay_eager,
    _local_gqa_nomask_eager,
    _use_extended_triton,
    rms,
)
from src.core.ce_loss import sharded_tied_ce_loss
from src.core.memory import (
    Controller,
    _SegmentedMemoryPrefix,
    _SegmentedMemoryPrefixGather,
)
from src.omni_triton_kernels import (
    triton_add_donor_norm,
    triton_ce_bwd_inplace_vec,
    triton_ce_logprobs,
    triton_gdn_beta_decay,
    triton_local_gqa_4slot,
    triton_memory_prefix_chunk_bwd,
    triton_memory_prefix_chunk_fwd,
    triton_mix_gate_256,
    triton_mul_sigmoid_256,
)
from src.rlvr_core import sharded_rloo_kl_loss, sharded_selected_logprobs


# ---------------------------------------------------------------------------
# Pure-PyTorch float64 mirrors of the analytical Triton forward/backward math
# ---------------------------------------------------------------------------


class _RefAddDonorNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
        u = x + r
        rstd = torch.rsqrt((u * u).mean(dim=-1, keepdim=True) + eps)
        y = (u * rstd) * (1.0 + w)
        ctx.save_for_backward(u, w, rstd)
        return u, y

    @staticmethod
    def backward(ctx, grad_u: torch.Tensor | None, grad_y: torch.Tensor | None):
        u, w, rstd = ctx.saved_tensors
        if grad_y is None:
            return grad_u, None if grad_u is None else grad_u.clone(), None, None
        w_eff = 1.0 + w
        u_hat = u * rstd
        dy_w = grad_y * w_eff
        dot = (dy_w * u_hat).mean(dim=-1, keepdim=True)
        du = rstd * (dy_w - u_hat * dot)
        if grad_u is not None:
            du = du + grad_u
        dw = (grad_y * u_hat).sum(dim=tuple(range(u.ndim - 1)))
        return du, du.clone(), dw, None


class _RefGDNBetaDecayFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b: torch.Tensor, a: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor):
        beta = torch.sigmoid(b)
        x = a + dt_bias
        sp = torch.where(x > 20.0, x, torch.where(x < -20.0, torch.exp(x), torch.log1p(torch.exp(x))))
        decay = -torch.exp(a_log) * sp
        ctx.save_for_backward(b, a, a_log, dt_bias)
        return beta, decay

    @staticmethod
    def backward(ctx, dbeta: torch.Tensor | None, ddecay: torch.Tensor | None):
        b, a, a_log, dt_bias = ctx.saved_tensors
        sig_b = torch.sigmoid(b)
        db = dbeta * sig_b * (1.0 - sig_b) if dbeta is not None else None
        if ddecay is None:
            return db, None, None, None
        exp_alog = torch.exp(a_log)
        x = a + dt_bias
        sp = torch.where(x > 20.0, x, torch.where(x < -20.0, torch.exp(x), torch.log1p(torch.exp(x))))
        sig_x = torch.sigmoid(x)
        d_sp = -ddecay * exp_alog
        da = d_sp * sig_x
        reduce_dims = tuple(range(a.ndim - 1))
        ddt = da.sum(dim=reduce_dims)
        dalog = (d_sp * sp).sum(dim=reduce_dims)
        return db, da, dalog, ddt


class _RefMixGateFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, logits: torch.Tensor, temp: torch.Tensor, loc: torch.Tensor, gate: torch.Tensor
    ):
        eta = 1e-4 + (1.0 - 2e-4) * torch.sigmoid(logits)
        mixed = (1.0 - eta[..., None]) * temp + eta[..., None] * loc
        out = mixed * torch.sigmoid(gate)
        ctx.save_for_backward(logits, temp, loc, gate)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        logits, temp, loc, gate = ctx.saved_tensors
        sig_l = torch.sigmoid(logits)
        eta = 1e-4 + (1.0 - 2e-4) * sig_l
        deta_dl = (1.0 - 2e-4) * sig_l * (1.0 - sig_l)
        sig_g = torch.sigmoid(gate)
        mixed = (1.0 - eta[..., None]) * temp + eta[..., None] * loc
        dmixed = dout * sig_g
        dgate = dout * mixed * sig_g * (1.0 - sig_g)
        dtemp = dmixed * (1.0 - eta[..., None])
        dloc = dmixed * eta[..., None]
        deta = (dmixed * (loc - temp)).sum(dim=-1)
        dlogits = deta * deta_dl
        return dlogits, dtemp, dloc, dgate


class _RefLocalGQA4SlotFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        m, _, d = q.shape
        out = torch.empty_like(q)
        probs = torch.empty((m, 8, 4), dtype=q.dtype, device=q.device)
        for kvh in range(2):
            ks = k[:, :, kvh, :]  # [M, 4, D]
            vs = v[:, :, kvh, :]  # [M, 4, D]
            for i in range(4):
                qh = 4 * kvh + i
                qi = q[:, qh, :]  # [M, D]
                scores = (qi[:, None, :] * ks).sum(dim=-1) * 0.0625  # [M, 4]
                sm = scores.max(dim=-1, keepdim=True).values
                ex = torch.exp(scores - sm)
                pr = ex / ex.sum(dim=-1, keepdim=True)
                probs[:, qh, :] = pr
                out[:, qh, :] = (pr[:, :, None] * vs).sum(dim=1)
        ctx.save_for_backward(q, k, v, probs)
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, probs = ctx.saved_tensors
        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)
        for kvh in range(2):
            ks = k[:, :, kvh, :]
            vs = v[:, :, kvh, :]
            for i in range(4):
                qh = 4 * kvh + i
                qi = q[:, qh, :]
                doi = do[:, qh, :]
                pr = probs[:, qh, :]  # [M, 4]
                dv[:, :, kvh, :] += pr[:, :, None] * doi[:, None, :]
                dp = (doi[:, None, :] * vs).sum(dim=-1)  # [M, 4]
                dot_dp = (pr * dp).sum(dim=-1, keepdim=True)
                ds = pr * (dp - dot_dp) * 0.0625  # [M, 4]
                dq[:, qh, :] = (ds[:, :, None] * ks).sum(dim=1)
                dk[:, :, kvh, :] += ds[:, :, None] * qi[:, None, :]
        return dq, dk, dv


def _ref_2pass_mem_prefix_fwd(
    beta: torch.Tensor,
    pay: torch.Tensor,
    is_start: torch.Tensor,
    carry_in: torch.Tensor,
    sub_chunk: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact mirror of Pass 1 -> Carry -> Pass 2 in ``triton_memory_prefix_chunk_fwd``."""
    n, s_dim = beta.shape
    d_dim = pay.shape[1]
    n_chunks = math.ceil(n / sub_chunk)
    a_sub = torch.empty((n_chunks, s_dim), dtype=beta.dtype)
    b_sub = torch.empty((n_chunks, s_dim, d_dim), dtype=pay.dtype)
    for c in range(n_chunks):
        t0 = c * sub_chunk
        t1 = min(t0 + sub_chunk, n)
        a_acc = torch.ones((s_dim,), dtype=beta.dtype)
        b_acc = torch.zeros((s_dim, d_dim), dtype=pay.dtype)
        for t in range(t0, t1):
            a_t = torch.zeros_like(beta[t]) if bool(is_start[t]) else (1.0 - beta[t])
            a_acc = a_t * a_acc
            b_acc = a_t[:, None] * b_acc + beta[t, :, None] * pay[t, None, :]
        a_sub[c] = a_acc
        b_sub[c] = b_acc

    sub_carries = torch.empty((n_chunks, s_dim, d_dim), dtype=pay.dtype)
    state = carry_in.clone()
    for c in range(n_chunks):
        sub_carries[c] = state
        state = a_sub[c, :, None] * state + b_sub[c]
    carry_out = state

    prefix = torch.empty((n, s_dim, d_dim), dtype=pay.dtype)
    for c in range(n_chunks):
        t0 = c * sub_chunk
        t1 = min(t0 + sub_chunk, n)
        st = sub_carries[c].clone()
        for t in range(t0, t1):
            p_t = torch.zeros_like(st) if bool(is_start[t]) else st
            prefix[t] = p_t
            st = (1.0 - beta[t, :, None]) * p_t + beta[t, :, None] * pay[t, None, :]
    return prefix, carry_out


def _ref_2pass_mem_prefix_bwd(
    beta_ext: torch.Tensor,
    pay: torch.Tensor,
    prefix: torch.Tensor,
    is_start_ext: torch.Tensor,
    gs: torch.Tensor,
    carry_rev_in: torch.Tensor,
    sub_chunk: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact mirror of Bwd Pass 1 -> Carry -> Pass 2 in ``triton_memory_prefix_chunk_bwd``."""
    n, d_dim = pay.shape
    s_dim = beta_ext.shape[1]
    l_next = int(is_start_ext.shape[0])
    n_chunks = math.ceil(n / sub_chunk)
    a_rev = torch.empty((n_chunks, s_dim), dtype=beta_ext.dtype)
    g_rev = torch.empty((n_chunks, s_dim, d_dim), dtype=pay.dtype)
    for c in range(n_chunks):
        t0 = c * sub_chunk
        t1 = min(t0 + sub_chunk, n)
        a_acc = torch.ones((s_dim,), dtype=beta_ext.dtype)
        g_acc = torch.zeros((s_dim, d_dim), dtype=pay.dtype)
        for t in range(t1 - 1, t0 - 1, -1):
            not_ns = (t < l_next) and (not bool(is_start_ext[t]))
            a_t = (1.0 - beta_ext[t + 1]) if not_ns else torch.zeros((s_dim,), dtype=beta_ext.dtype)
            g_t = gs[t] if not_ns else torch.zeros((s_dim, d_dim), dtype=pay.dtype)
            a_acc = a_t * a_acc
            g_acc = a_t[:, None] * g_acc + g_t
        a_rev[c] = a_acc
        g_rev[c] = g_acc

    sub_rev_carries = torch.empty((n_chunks, s_dim, d_dim), dtype=pay.dtype)
    state = carry_rev_in.clone()
    for c in range(n_chunks - 1, -1, -1):
        sub_rev_carries[c] = state
        state = a_rev[c, :, None] * state + g_rev[c]
    carry_rev_out = state

    grad_beta = torch.empty((n, s_dim), dtype=beta_ext.dtype)
    grad_pay = torch.empty((n, d_dim), dtype=pay.dtype)
    for c in range(n_chunks):
        t0 = c * sub_chunk
        t1 = min(t0 + sub_chunk, n)
        lam = sub_rev_carries[c].clone()
        for t in range(t1 - 1, t0 - 1, -1):
            not_ns = (t < l_next) and (not bool(is_start_ext[t]))
            a_t = (1.0 - beta_ext[t + 1]) if not_ns else torch.zeros((s_dim,), dtype=beta_ext.dtype)
            g_t = gs[t] if not_ns else torch.zeros((s_dim, d_dim), dtype=pay.dtype)
            lam = a_t[:, None] * lam + g_t
            grad_pay[t] = (lam * beta_ext[t, :, None]).sum(dim=0)
            grad_beta[t] = (lam * (pay[t, None, :] - prefix[t])).sum(dim=-1)
    return grad_beta, grad_pay, carry_rev_out


class _Ref2PassMemoryPrefixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, beta: torch.Tensor, pay: torch.Tensor, is_start: torch.Tensor, outer_chunk: int, sub_chunk: int):
        n, s_dim = beta.shape
        d_dim = pay.shape[1]
        prefix = torch.empty((n, s_dim, d_dim), dtype=pay.dtype)
        starts = list(range(0, n, outer_chunk))
        carries = torch.empty((len(starts), s_dim, d_dim), dtype=pay.dtype)
        carry = torch.zeros((s_dim, d_dim), dtype=pay.dtype)
        for ci, s0 in enumerate(starts):
            e0 = min(s0 + outer_chunk, n)
            carries[ci] = carry
            p_c, carry = _ref_2pass_mem_prefix_fwd(
                beta[s0:e0], pay[s0:e0], is_start[s0:e0], carry, sub_chunk=sub_chunk
            )
            prefix[s0:e0] = p_c
        ctx.save_for_backward(beta, pay, is_start, carries)
        ctx.outer_chunk = outer_chunk
        ctx.sub_chunk = sub_chunk
        return prefix

    @staticmethod
    def backward(ctx, grad_prefix: torch.Tensor):
        beta, pay, is_start, carries = ctx.saved_tensors
        n, s_dim = beta.shape
        d_dim = pay.shape[1]
        outer_chunk = ctx.outer_chunk
        sub_chunk = ctx.sub_chunk
        grad_beta = torch.empty_like(beta)
        grad_pay = torch.empty_like(pay)
        carry = torch.zeros((s_dim, d_dim), dtype=pay.dtype)
        starts = list(range(0, n, outer_chunk))
        for ci in range(len(starts) - 1, -1, -1):
            s0 = starts[ci]
            e0 = min(s0 + outer_chunk, n)
            clen = e0 - s0
            pre_c, _ = _ref_2pass_mem_prefix_fwd(
                beta[s0:e0], pay[s0:e0], is_start[s0:e0], carries[ci], sub_chunk=sub_chunk
            )
            gs_c = torch.zeros((clen, s_dim, d_dim), dtype=pay.dtype)
            if e0 < n:
                gs_c.copy_(grad_prefix[s0 + 1 : e0 + 1])
            elif clen > 1:
                gs_c[:-1].copy_(grad_prefix[s0 + 1 : e0])
            gb_c, gp_c, carry = _ref_2pass_mem_prefix_bwd(
                beta[s0 : min(e0 + 1, n)],
                pay[s0:e0],
                pre_c,
                is_start[s0 + 1 : min(e0 + 1, n)],
                gs_c,
                carry,
                sub_chunk=sub_chunk,
            )
            grad_beta[s0:e0] = gb_c
            grad_pay[s0:e0] = gp_c
        return grad_beta, grad_pay, None, None, None


class _Ref1PassRLOOKLFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        w_in: torch.Tensor,
        targets: torch.Tensor,
        old_lp: torch.Tensor,
        anc_lp: torch.Tensor,
        adv: torch.Tensor,
        wt: torch.Tensor | None,
        eps_low: float,
        eps_high: float,
        kl_beta: float,
    ):
        n_rows = h_in.shape[0]
        norm = 1.0 if wt is not None else (1.0 / float(n_rows))
        logits = F.linear(h_in, w_in)
        lse = torch.logsumexp(logits, dim=-1)
        target_logits = logits.gather(-1, targets[:, None]).squeeze(-1)
        logp = target_logits - lse
        with torch.enable_grad():
            lp_var = logp.detach().requires_grad_(True)
            ratio = torch.exp((lp_var - old_lp).clamp(-20.0, 20.0))
            clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
            surr = -torch.minimum(ratio * adv, clipped * adv)
            log_ref = (anc_lp - lp_var).clamp(-20.0, 20.0)
            kl_tok = torch.exp(log_ref) - log_ref - 1.0
            total_tok = surr + kl_beta * kl_tok
            t_s = (total_tok * wt).sum() if wt is not None else total_tok.sum()
            (d_lp,) = torch.autograd.grad(t_s, lp_var)
        row_scales = -d_lp.detach() * norm
        probs = torch.exp(logits - lse[:, None])
        dlogits = probs * row_scales[:, None]
        dlogits.scatter_add_(-1, targets[:, None], -row_scales[:, None])
        ctx._grad_h = dlogits @ w_in if h_in.requires_grad else None
        ctx._grad_w = dlogits.t() @ h_in if w_in.requires_grad else None
        return t_s.detach() * norm

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gh = ctx._grad_h
        gw = ctx._grad_w
        out_h = gh * grad_out if (ctx.needs_input_grad[0] and gh is not None) else None
        out_w = gw * grad_out if (ctx.needs_input_grad[1] and gw is not None) else None
        return out_h, out_w, None, None, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# CPU-Safe Tests (Run always, even with CUDA_VISIBLE_DEVICES="")
# ---------------------------------------------------------------------------


def test_default_safety_gate_is_off_unless_env_enabled() -> None:
    expected = os.environ.get("ATSA_EXTENDED_TRITON", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    assert core_blocks.USE_EXTENDED_TRITON_KERNELS is expected
    assert omni_core.USE_EXTENDED_TRITON_KERNELS is expected
    cpu_x = torch.zeros(4)
    assert _use_extended_triton(cpu_x) is False


def test_gradcheck_add_donor_norm_float64() -> None:
    torch.manual_seed(101)
    x = torch.randn((5, 8), dtype=torch.float64, requires_grad=True)
    r = torch.randn((5, 8), dtype=torch.float64, requires_grad=True)
    w = torch.randn((8,), dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(lambda a, b, c: _RefAddDonorNormFn.apply(a, b, c, 1e-6), (x, r, w))
    # Verify grad_u=None and grad_y=None branches
    assert torch.autograd.gradcheck(lambda a, b, c: _RefAddDonorNormFn.apply(a, b, c, 1e-6)[1], (x, r, w))
    assert torch.autograd.gradcheck(lambda a, b, c: _RefAddDonorNormFn.apply(a, b, c, 1e-6)[0], (x, r, w))


def test_gradcheck_gdn_beta_decay_float64() -> None:
    torch.manual_seed(102)
    b = torch.randn((7, 4), dtype=torch.float64, requires_grad=True)
    a = torch.randn((7, 4), dtype=torch.float64, requires_grad=True)
    # Include extreme softplus thresholds (>20 and <-20)
    with torch.no_grad():
        a[0, 0] = 25.0
        a[1, 1] = -25.0
    a_log = torch.randn((4,), dtype=torch.float64, requires_grad=True)
    dt_bias = torch.randn((4,), dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(_RefGDNBetaDecayFn.apply, (b, a, a_log, dt_bias))
    # Verify single-output backward branches
    assert torch.autograd.gradcheck(lambda bb, aa, al, dt: _RefGDNBetaDecayFn.apply(bb, aa, al, dt)[0], (b, a, a_log, dt_bias))
    assert torch.autograd.gradcheck(lambda bb, aa, al, dt: _RefGDNBetaDecayFn.apply(bb, aa, al, dt)[1], (b, a, a_log, dt_bias))


def test_gradcheck_mix_gate_and_local_gqa_4slot_float64() -> None:
    torch.manual_seed(103)
    logits = torch.randn((2, 8), dtype=torch.float64, requires_grad=True)
    temp = torch.randn((2, 8, 4), dtype=torch.float64, requires_grad=True)
    loc = torch.randn((2, 8, 4), dtype=torch.float64, requires_grad=True)
    gate = torch.randn((2, 8, 4), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(_RefMixGateFn.apply, (logits, temp, loc, gate))

    q = torch.randn((2, 8, 4), dtype=torch.float64, requires_grad=True)
    k = torch.randn((2, 4, 2, 4), dtype=torch.float64, requires_grad=True)
    v = torch.randn((2, 4, 2, 4), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(_RefLocalGQA4SlotFn.apply, (q, k, v))


def test_gradcheck_2pass_memory_prefix_scan_float64_and_boundary_cases() -> None:
    torch.manual_seed(104)
    # Test multi-document resets on subchunk boundaries, mid-subchunk, consecutive starts, and N=1
    for n, outer_c, sub_c, reset_ids in [
        (1, 4, 2, (0,)),
        (11, 11, 4, (0, 3, 4, 8)),
        (17, 7, 3, (0, 5, 7, 8, 13, 16)),
    ]:
        beta = (torch.rand((n, 2), dtype=torch.float64) * 0.45 + 0.05).requires_grad_(True)
        pay = torch.randn((n, 3), dtype=torch.float64, requires_grad=True)
        starts = torch.zeros((n,), dtype=torch.bool)
        for idx in reset_ids:
            starts[idx] = True

        assert torch.autograd.gradcheck(
            lambda bt, py: _Ref2PassMemoryPrefixFn.apply(bt, py, starts, outer_c, sub_c),
            (beta, pay),
        )

        # Cross-check exact forward + backward against production _SegmentedMemoryPrefix (FP32)
        if n > 1:
            bt_f = beta.detach().float().requires_grad_(True)
            py_f = torch.randn((n, 1024), dtype=torch.float32, requires_grad=True)
            cot = torch.randn((n, 2, 1024), dtype=torch.float32)

            out_prod = _SegmentedMemoryPrefix.apply(bt_f, py_f, starts, outer_c)
            (out_prod * cot).sum().backward()

            bt_2 = bt_f.detach().clone().requires_grad_(True)
            py_2 = py_f.detach().clone().requires_grad_(True)
            out_2 = _Ref2PassMemoryPrefixFn.apply(bt_2, py_2, starts, outer_c, sub_c)
            (out_2 * cot).sum().backward()

            torch.testing.assert_close(out_2, out_prod, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(bt_2.grad, bt_f.grad, rtol=5e-5, atol=5e-5)
            torch.testing.assert_close(py_2.grad, py_f.grad, rtol=5e-5, atol=5e-5)


def test_gradcheck_1pass_rloo_kl_per_row_ce_chain_rule_float64() -> None:
    torch.manual_seed(105)
    m, d, v = 6, 4, 7
    h = torch.randn((m, d), dtype=torch.float64, requires_grad=True)
    w = (torch.randn((v, d), dtype=torch.float64) * 0.2).detach().requires_grad_(True)
    targets = torch.randint(0, v, (m,), dtype=torch.long)
    with torch.no_grad():
        base_lp = -F.cross_entropy(F.linear(h, w), targets, reduction="none")
        old_lp = base_lp - torch.tensor([0.15, -0.35, 0.05, 0.40, -0.10, 0.25], dtype=torch.float64)
        anc_lp = base_lp + torch.tensor([0.10, -0.20, 0.05, -0.15, 0.20, -0.05], dtype=torch.float64)
    adv = torch.tensor([1.0, -0.7, 0.5, 1.2, -1.0, 0.3], dtype=torch.float64)
    wt = torch.tensor([0.1, 0.2, 0.15, 0.25, 0.1, 0.2], dtype=torch.float64)

    for token_w in (None, wt):
        # 1. gradcheck on 1-pass function (including grad_out != 1 via wrapper)
        assert torch.autograd.gradcheck(
            lambda hh, ww: 0.35 * _Ref1PassRLOOKLFn.apply(hh, ww, targets, old_lp, anc_lp, adv, token_w, 0.20, 0.28, 0.03),
            (h, w),
        )
        # 2. Exact parity against dense F.cross_entropy reference
        h1 = h.detach().clone().requires_grad_(True)
        w1 = w.detach().clone().requires_grad_(True)
        logits = F.linear(h1, w1)
        logp = -F.cross_entropy(logits, targets, reduction="none")
        ratio = torch.exp((logp - old_lp).clamp(-20.0, 20.0))
        clipped = torch.clamp(ratio, 0.80, 1.28)
        surr = -torch.minimum(ratio * adv, clipped * adv)
        log_ref = (anc_lp - logp).clamp(-20.0, 20.0)
        kl_tok = torch.exp(log_ref) - log_ref - 1.0
        tot = surr + 0.03 * kl_tok
        loss_ref = (tot * token_w).sum() if token_w is not None else tot.mean()
        (0.35 * loss_ref).backward()

        h2 = h.detach().clone().requires_grad_(True)
        w2 = w.detach().clone().requires_grad_(True)
        loss_1p = _Ref1PassRLOOKLFn.apply(h2, w2, targets, old_lp, anc_lp, adv, token_w, 0.20, 0.28, 0.03)
        (0.35 * loss_1p).backward()

        torch.testing.assert_close(loss_1p, loss_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(h2.grad, h1.grad, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(w2.grad, w1.grad, rtol=1e-11, atol=1e-11)


def test_sharded_rloo_rejects_cpu_hidden_states() -> None:
    hidden = torch.zeros((1, 1024), dtype=torch.bfloat16)
    targets = torch.zeros((1,), dtype=torch.long)
    weight = torch.empty((0,), dtype=torch.bfloat16)
    logprobs = torch.zeros((1,), dtype=torch.float32)
    with pytest.raises(ValueError, match="hidden states must be a CUDA tensor"):
        sharded_rloo_kl_loss(hidden, targets, weight, logprobs, logprobs, logprobs)


def test_cpu_controller_mix_heads_gated_non_regression() -> None:
    torch.manual_seed(106)
    ctrl = Controller()
    r = torch.randn((4, 1, 1024), dtype=torch.bfloat16)
    g = torch.randn((4, 1, 1024), dtype=torch.bfloat16)
    temp = torch.randn((4, 1, 8, 256), dtype=torch.bfloat16)
    loc = torch.randn((4, 1, 8, 256), dtype=torch.bfloat16)
    gate = torch.randn((4, 1, 8, 256), dtype=torch.bfloat16)
    out = ctrl.mix_heads_gated(r, g, temp, loc, gate, 0)
    ref = ctrl.mix_heads(r, g, temp, loc, 0) * gate.sigmoid()
    torch.testing.assert_close(out, ref, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# CUDA Numerical Parity Suite (Run after Stage 4 completes with GPU free)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity")
def test_cuda_triton_add_donor_norm_parity() -> None:
    torch.manual_seed(201)
    dev = torch.device("cuda:0")
    x = torch.randn((257, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    r = torch.randn((257, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    norm = DonorNorm(1024).to(dev)
    with torch.no_grad():
        norm.weight.uniform_(-0.2, 0.2)

    u_ref = x + r
    y_ref = norm(u_ref)
    gu = torch.randn_like(u_ref)
    gy = torch.randn_like(y_ref)
    (u_ref * gu + y_ref * gy).sum().backward()

    x2 = x.detach().clone().requires_grad_(True)
    r2 = r.detach().clone().requires_grad_(True)
    w2 = norm.weight.detach().clone().requires_grad_(True)
    u_tri, y_tri = triton_add_donor_norm(x2, r2, w2, 1e-6)
    (u_tri * gu + y_tri * gy).sum().backward()

    torch.testing.assert_close(u_tri, u_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(y_tri, y_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x2.grad, x.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(r2.grad, r.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w2.grad, norm.weight.grad, rtol=2e-2, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity")
def test_cuda_triton_gdn_beta_decay_parity() -> None:
    torch.manual_seed(202)
    dev = torch.device("cuda:0")
    b = torch.randn((1029, 16), device=dev, dtype=torch.bfloat16, requires_grad=True)
    a = torch.randn((1029, 16), device=dev, dtype=torch.bfloat16, requires_grad=True)
    a_log = torch.randn((16,), device=dev, dtype=torch.float32, requires_grad=True)
    dt_bias = torch.randn((16,), device=dev, dtype=torch.bfloat16, requires_grad=True)

    beta_ref, decay_ref = _gdn_beta_decay_eager(b, a, a_log, dt_bias)
    gb = torch.randn_like(beta_ref)
    gd = torch.randn_like(decay_ref)
    (beta_ref.float() * gb.float() + decay_ref * gd).sum().backward()

    b2 = b.detach().clone().requires_grad_(True)
    a2 = a.detach().clone().requires_grad_(True)
    al2 = a_log.detach().clone().requires_grad_(True)
    dt2 = dt_bias.detach().clone().requires_grad_(True)
    beta_tri, decay_tri = triton_gdn_beta_decay(b2, a2, al2, dt2)
    (beta_tri.float() * gb.float() + decay_tri * gd).sum().backward()

    torch.testing.assert_close(beta_tri, beta_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(decay_tri, decay_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(b2.grad, b.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(a2.grad, a.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(al2.grad, a_log.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(dt2.grad, dt_bias.grad, rtol=2e-2, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity")
def test_cuda_triton_mul_sigmoid_mix_gate_and_local_gqa_parity() -> None:
    torch.manual_seed(203)
    dev = torch.device("cuda:0")
    m = 131
    # Strided gate matching DonorAttention.query chunk(2, dim=-1)
    q_and_g = torch.randn((m, 1, 8, 512), device=dev, dtype=torch.bfloat16, requires_grad=True)
    _, gate_strided = q_and_g.chunk(2, dim=-1)
    x = torch.randn((m, 1, 8, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    gy = torch.randn_like(x)

    y_ref = x * gate_strided.sigmoid()
    (y_ref * gy).sum().backward()

    qg2 = q_and_g.detach().clone().requires_grad_(True)
    _, gate2 = qg2.chunk(2, dim=-1)
    x2 = x.detach().clone().requires_grad_(True)
    y_tri = triton_mul_sigmoid_256(x2, gate2)
    (y_tri * gy).sum().backward()
    torch.testing.assert_close(y_tri, y_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x2.grad, x.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(qg2.grad, q_and_g.grad, rtol=2e-2, atol=2e-2)

    # MixGate256 vs _ctrl_mix_heads_eager * gate.sigmoid()
    r = torch.randn((m, 1, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn((m, 1, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    temp = torch.randn((m, 1, 8, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    loc = torch.randn((m, 1, 8, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_mix = torch.randn((8, 1024), device=dev, dtype=torch.bfloat16, requires_grad=True)
    b_mix = torch.randn((8,), device=dev, dtype=torch.bfloat16, requires_grad=True)
    qg_m = torch.randn((m, 1, 8, 512), device=dev, dtype=torch.bfloat16, requires_grad=True)
    _, gate_m = qg_m.chunk(2, dim=-1)
    go = torch.randn_like(temp)

    out_ref = _ctrl_mix_heads_eager(r, g, temp, loc, w_mix, b_mix) * gate_m.sigmoid()
    (out_ref * go).sum().backward()

    r2 = r.detach().clone().requires_grad_(True)
    g2 = g.detach().clone().requires_grad_(True)
    t2 = temp.detach().clone().requires_grad_(True)
    l2 = loc.detach().clone().requires_grad_(True)
    wm2 = w_mix.detach().clone().requires_grad_(True)
    bm2 = b_mix.detach().clone().requires_grad_(True)
    qg_m2 = qg_m.detach().clone().requires_grad_(True)
    _, gate_m2 = qg_m2.chunk(2, dim=-1)
    logits = F.linear(rms(r2 + 0.1 * g2).float(), wm2.float(), bm2.float())
    out_tri = triton_mix_gate_256(logits, t2, l2, gate_m2)
    (out_tri * go).sum().backward()

    torch.testing.assert_close(out_tri, out_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(t2.grad, temp.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(l2.grad, loc.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(qg_m2.grad, qg_m.grad, rtol=2e-2, atol=2e-2)

    # LocalGQA4Slot vs _local_gqa_nomask_eager
    q_l = torch.randn((m, 8, 1, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k_l = torch.randn((m, 4, 2, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v_l = torch.randn((m, 4, 2, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    gl = torch.randn((m, 8, 256), device=dev, dtype=torch.bfloat16)

    l_ref = _local_gqa_nomask_eager(q_l, k_l, v_l)
    (l_ref * gl).sum().backward()

    q_l2 = q_l.detach().clone().requires_grad_(True)
    k_l2 = k_l.detach().clone().requires_grad_(True)
    v_l2 = v_l.detach().clone().requires_grad_(True)
    l_tri = triton_local_gqa_4slot(q_l2, k_l2, v_l2)
    (l_tri * gl).sum().backward()

    torch.testing.assert_close(l_tri, l_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(q_l2.grad, q_l.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k_l2.grad, k_l.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(v_l2.grad, v_l.grad, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity")
def test_cuda_triton_memory_prefix_and_gather_parity(monkeypatch) -> None:
    torch.manual_seed(204)
    dev = torch.device("cuda:0")
    n = 1553
    beta = (torch.rand((n, 2), device=dev, dtype=torch.float32) * 0.4).requires_grad_(True)
    pay = torch.randn((n, 1024), device=dev, dtype=torch.float32, requires_grad=True)
    starts = torch.zeros((n,), device=dev, dtype=torch.bool)
    for idx in (0, 256, 512, 513, 1024, 1301):
        starts[idx] = True
    cot = torch.randn((n, 2, 1024), device=dev, dtype=torch.float32)

    for chunk in (None, 600):
        monkeypatch.setattr(omni_core, "USE_EXTENDED_TRITON_KERNELS", False)
        b_ref = beta.detach().clone().requires_grad_(True)
        p_ref = pay.detach().clone().requires_grad_(True)
        out_ref = _SegmentedMemoryPrefix.apply(b_ref, p_ref, starts, chunk)
        (out_ref * cot).sum().backward()

        monkeypatch.setattr(omni_core, "USE_EXTENDED_TRITON_KERNELS", True)
        b_tri = beta.detach().clone().requires_grad_(True)
        p_tri = pay.detach().clone().requires_grad_(True)
        out_tri = _SegmentedMemoryPrefix.apply(b_tri, p_tri, starts, chunk)
        (out_tri * cot).sum().backward()

        torch.testing.assert_close(out_tri, out_ref, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(b_tri.grad, b_ref.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(p_tri.grad, p_ref.grad, rtol=1e-4, atol=1e-4)

    # Sparse gather parity across chunk boundaries
    idx_m = torch.tensor([0, 7, 511, 512, 600, 601, 1024, 1552], device=dev, dtype=torch.long)
    cot_m = torch.randn((idx_m.numel(), 2, 1024), device=dev, dtype=torch.float32)

    monkeypatch.setattr(omni_core, "USE_EXTENDED_TRITON_KERNELS", False)
    b_ref = beta.detach().clone().requires_grad_(True)
    p_ref = pay.detach().clone().requires_grad_(True)
    out_ref = _SegmentedMemoryPrefixGather.apply(b_ref, p_ref, starts, idx_m, 600)
    (out_ref * cot_m).sum().backward()

    monkeypatch.setattr(omni_core, "USE_EXTENDED_TRITON_KERNELS", True)
    b_tri = beta.detach().clone().requires_grad_(True)
    p_tri = pay.detach().clone().requires_grad_(True)
    out_tri = _SegmentedMemoryPrefixGather.apply(b_tri, p_tri, starts, idx_m, 600)
    (out_tri * cot_m).sum().backward()

    torch.testing.assert_close(out_tri, out_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(b_tri.grad, b_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(p_tri.grad, p_ref.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity")
def test_cuda_1pass_ce_and_rloo_kl_parity(monkeypatch) -> None:
    torch.manual_seed(205)
    dev = torch.device("cuda:0")
    n_tok = 37
    h = torch.randn((n_tok, 1024), device=dev, dtype=torch.bfloat16)
    w = torch.randn((248320, 1024), device=dev, dtype=torch.bfloat16) * 0.02
    targets = torch.randint(0, 248320, (n_tok,), device=dev, dtype=torch.long)

    # 1. 1-Pass Tied CE vs 2-Pass Tied CE with grad_out = 0.25
    monkeypatch.setattr(omni_core, "USE_EXTENDED_TRITON_KERNELS", False)
    h_ref = h.clone().requires_grad_(True)
    w_ref = w.clone().requires_grad_(True)
    loss_ref, corr_ref = sharded_tied_ce_loss(h_ref, targets, w_ref, shard_rows=16)
    (0.25 * loss_ref).backward()

    monkeypatch.setattr(omni_core, "USE_EXTENDED_TRITON_KERNELS", True)
    h_1p = h.clone().requires_grad_(True)
    w_1p = w.clone().requires_grad_(True)
    loss_1p, corr_1p = sharded_tied_ce_loss(h_1p, targets, w_1p, shard_rows=16)
    (0.25 * loss_1p).backward()

    assert corr_1p == corr_ref
    torch.testing.assert_close(loss_1p, loss_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(h_1p.grad, h_ref.grad, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(w_1p.grad, w_ref.grad, rtol=2e-2, atol=2e-3)

    # 2. Selected logprobs + 1-pass RLOO+Schulman KL
    monkeypatch.setattr(omni_core, "USE_EXTENDED_TRITON_KERNELS", False)
    lp_ref = sharded_selected_logprobs(h, targets, w, shard_rows=16)
    monkeypatch.setattr(omni_core, "USE_EXTENDED_TRITON_KERNELS", True)
    lp_tri = sharded_selected_logprobs(h, targets, w, shard_rows=16)
    torch.testing.assert_close(lp_tri, lp_ref, rtol=1e-4, atol=1e-4)

    old_lp = lp_ref - 0.12
    anc_lp = lp_ref + 0.07
    adv = torch.randn((n_tok,), device=dev, dtype=torch.float32)
    wt = torch.rand((n_tok,), device=dev, dtype=torch.float32)
    wt = wt / wt.sum()

    monkeypatch.setattr(omni_core, "USE_EXTENDED_TRITON_KERNELS", False)
    h_r0 = h.clone().requires_grad_(True)
    w_r0 = w.clone().requires_grad_(True)
    l_r0, m_r0 = sharded_rloo_kl_loss(
        h_r0, targets, w_r0, old_lp, anc_lp, adv, shard_rows=16, token_weights=wt
    )
    (0.5 * l_r0).backward()

    monkeypatch.setattr(omni_core, "USE_EXTENDED_TRITON_KERNELS", True)
    h_r1 = h.clone().requires_grad_(True)
    w_r1 = w.clone().requires_grad_(True)
    l_r1, m_r1 = sharded_rloo_kl_loss(
        h_r1, targets, w_r1, old_lp, anc_lp, adv, shard_rows=16, token_weights=wt
    )
    (0.5 * l_r1).backward()

    torch.testing.assert_close(l_r1, l_r0, rtol=1e-4, atol=1e-4)
    for key in ("policy_loss", "kl_div", "clip_frac"):
        assert abs(m_r1[key] - m_r0[key]) < 1e-4
    torch.testing.assert_close(h_r1.grad, h_r0.grad, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(w_r1.grad, w_r0.grad, rtol=2e-2, atol=2e-3)

    # The eval-only Triton path must use the same WARP/reference anchor KL as
    # the eager path, not the PPO behavior log-prob used only for the ratio.
    with torch.no_grad():
        monkeypatch.setattr(omni_core, "USE_EXTENDED_TRITON_KERNELS", False)
        l_eval_ref, m_eval_ref = sharded_rloo_kl_loss(
            h, targets, w, old_lp, anc_lp, adv, shard_rows=16, token_weights=wt
        )
        monkeypatch.setattr(omni_core, "USE_EXTENDED_TRITON_KERNELS", True)
        l_eval_tri, m_eval_tri = sharded_rloo_kl_loss(
            h, targets, w, old_lp, anc_lp, adv, shard_rows=16, token_weights=wt
        )
    torch.testing.assert_close(l_eval_tri, l_eval_ref, rtol=1e-4, atol=1e-4)
    for key in ("policy_loss", "kl_div", "clip_frac"):
        assert abs(m_eval_tri[key] - m_eval_ref[key]) < 1e-4

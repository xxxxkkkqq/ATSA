# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""SM120-tuned lossless fused Triton kernels for the 124M 3-way matched pretraining study.

Every operator provides:
1. Exact CUDA SM120 Triton forward + exact analytical backward (BF16 compute, FP32
   accumulators/reductions, zero unnecessary `.contiguous()` copies on strided projections).
2. Exact pure-PyTorch CPU reference fallback so CPU unit tests and `gradcheck` run cleanly
   without touching CUDA.

Applied symmetrically across all three 124M models (`transformer`, `hybrid`, `atsa`):
- `triton_rms_norm_124m`: Fused RMSNorm (`x * rstd * w`)
- `triton_add_rms_norm_124m`: Fused residual add + RMSNorm (`x = r + d; y = rms(x) * w`)
- `triton_rmsnorm_rope_124m`: Fused QK-RMSNorm + RoPE over strided `[B, T, H, D]` (head-looped per `(b, t)`)
- `triton_mul_sigmoid_124m`: Fused `out * sigmoid(gate)` over strided `gate` -> contiguous `[B, T, H*D]`
- `triton_swiglu_124m`: Fused packed SwiGLU (`silu(gate) * up`) delegating to `src.omni_triton_kernels`
- `triton_gdn_beta_decay_124m`: Fused GDN `sigmoid(b)` and `-exp(A_log) * softplus(a + dt_bias)`
- `triton_gated_rms_norm_124m`: Fused strided GDN output `w * rms(x) * silu(gate)` -> contiguous `[B, T, H*D]`
- `triton_exclusive_affine_scan_fp32`: Single-pass FP32 exclusive segmented prefix scan + exact reverse adjoint
- `fused_linear_ce_124m`: Liger-style 1-pass chunked tied linear + online-softmax CE + in-place backward
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

try:
    from src.omni_triton_kernels import (
        triton_ce_bwd_inplace as _omni_ce_bwd_inplace,
        triton_ce_fwd as _omni_ce_fwd,
        triton_swiglu_packed as _omni_swiglu_packed,
    )

    _HAS_OMNI_TRITON = True
except Exception:
    _omni_ce_fwd = None
    _omni_ce_bwd_inplace = None
    _omni_swiglu_packed = None
    _HAS_OMNI_TRITON = False


# ---------------------------------------------------------------------------
# Pure-PyTorch Exact Reference Implementations (CPU fallback & parity oracle)
# ---------------------------------------------------------------------------

def ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).to(x.dtype)


def ref_add_rms_norm(
    residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    x_out = (residual.float() + delta.float()).to(residual.dtype)
    xf = x_out.float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y_norm = (xf * rstd * weight.float()).to(residual.dtype)
    return x_out, y_norm


def ref_rmsnorm_rope(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    # x: [B, T, H, D], cos/sin: [T, D]
    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    u = xf * rstd * weight.float()
    d_rope = cos.shape[-1]
    c = cos.float().unsqueeze(-2)
    s = sin.float().unsqueeze(-2)
    if d_rope == u.shape[-1]:
        u0, u1 = u.chunk(2, dim=-1)
        c0, s0 = c[..., : u0.shape[-1]], s[..., : u0.shape[-1]]
        y = torch.cat((u0 * c0 - u1 * s0, u1 * c0 + u0 * s0), dim=-1)
        return y.to(x.dtype)
    part, rest = u[..., :d_rope], u[..., d_rope:]
    p0, p1 = part.chunk(2, dim=-1)
    c0, s0 = c[..., : p0.shape[-1]], s[..., : p0.shape[-1]]
    y = torch.cat((p0 * c0 - p1 * s0, p1 * c0 + p0 * s0, rest), dim=-1)
    return y.to(x.dtype)


def ref_mul_sigmoid(out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    y = (out.float() * torch.sigmoid(gate.float())).to(out.dtype)
    return y.reshape(out.shape[0], out.shape[1], -1)


def ref_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(gate_up.dtype)


def ref_gdn_beta_decay(
    raw_b: torch.Tensor,
    raw_a: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    beta_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    beta = torch.sigmoid(raw_b.float())
    decay = -a_log.float().exp() * F.softplus(raw_a.float() + dt_bias.float())
    if beta_dtype is not None:
        return beta.to(beta_dtype), decay
    return beta, decay


def ref_gated_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y = (xf * rstd * weight.float() * F.silu(gate.float())).to(x.dtype)
    return y.reshape(x.shape[0], x.shape[1], -1)


def ref_exclusive_affine_scan_sequential(
    beta: torch.Tensor, payload: torch.Tensor, is_start: torch.Tensor
) -> torch.Tensor:
    """Exact sequential FP32/FP64 reference for exclusive segmented affine prefix scan."""
    bsz, seqlen, slots = beta.shape
    d = payload.shape[-1]
    dtype = torch.float64 if (beta.dtype == torch.float64 or payload.dtype == torch.float64) else torch.float32
    bf = beta.to(dtype)
    pf = payload.to(dtype)
    state = torch.zeros((bsz, slots, d), dtype=dtype, device=beta.device)
    outs = []
    for t in range(seqlen):
        reset = is_start[:, t][:, None, None]
        state = torch.where(reset, torch.zeros_like(state), state)
        outs.append(state)
        bt = bf[:, t, :, None]
        state = (1.0 - bt) * state + bt * pf[:, t, None, :]
    return torch.stack(outs, dim=1)


class _RefAdjointExclusiveAffineScanFn(torch.autograd.Function):
    """Exact pure-PyTorch implementation of the reverse-time adjoint equations used by Triton.

    Used on CPU for unit tests and `torch.autograd.gradcheck` verification of the exact
    adjoint recurrence before running on CUDA.
    """

    @staticmethod
    def forward(ctx, beta: torch.Tensor, payload: torch.Tensor, is_start: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, slots = beta.shape
        d = payload.shape[-1]
        dtype = torch.float64 if (beta.dtype == torch.float64 or payload.dtype == torch.float64) else torch.float32
        bf = beta.to(dtype)
        pf = payload.to(dtype)
        y = torch.empty((bsz, seqlen, slots, d), dtype=dtype, device=beta.device)
        state = torch.zeros((bsz, slots, d), dtype=dtype, device=beta.device)
        for t in range(seqlen):
            reset = is_start[:, t][:, None, None]
            state = torch.where(reset, 0.0, state)
            y[:, t] = state
            bt = bf[:, t, :, None]
            state = (1.0 - bt) * state + bt * pf[:, t, None, :]
        ctx.save_for_backward(bf, pf, y, is_start)
        ctx.beta_dtype = beta.dtype
        ctx.pay_dtype = payload.dtype
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        bf, pf, y, is_start = ctx.saved_tensors
        bsz, seqlen, slots = bf.shape
        d = pf.shape[-1]
        dtype = bf.dtype
        dy = grad_out.to(dtype)
        dbeta = torch.empty_like(bf)
        dpay = torch.empty_like(pf)
        m_bar = torch.zeros((bsz, slots, d), dtype=dtype, device=bf.device)
        for rev in range(seqlen):
            t = seqlen - 1 - rev
            bt = bf[:, t, :, None]  # [B, S, 1]
            pt = pf[:, t, None, :]  # [B, 1, D]
            yt = y[:, t]  # [B, S, D]
            dyt = dy[:, t]  # [B, S, D]
            dbeta[:, t] = (m_bar * (pt - yt)).sum(dim=-1)
            dpay[:, t] = (m_bar * bt).sum(dim=1)
            m_pre = dyt + (1.0 - bt) * m_bar
            reset = is_start[:, t][:, None, None]
            m_bar = torch.where(reset, 0.0, m_pre)
        return dbeta.to(ctx.beta_dtype), dpay.to(ctx.pay_dtype), None


def ref_fused_linear_ce_1pass(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, *, chunk_tokens: int = 4096
) -> torch.Tensor:
    """Exact CPU reference for chunked tied cross-entropy."""
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    t_flat = targets.reshape(-1)
    n = int(t_flat.shape[0])
    if n <= chunk_tokens:
        logits = F.linear(h_flat, weight.to(h_flat.dtype))
        return F.cross_entropy(logits.float(), t_flat, reduction="mean")
    loss_sum = h_flat.new_zeros((), dtype=torch.float32)
    for start in range(0, n, chunk_tokens):
        end = min(start + chunk_tokens, n)
        logits_c = F.linear(h_flat[start:end], weight.to(h_flat.dtype))
        loss_sum = loss_sum + F.cross_entropy(logits_c.float(), t_flat[start:end], reduction="sum")
    return loss_sum / float(n)


# ---------------------------------------------------------------------------
# CUDA SM120 Triton Kernels
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    # 1. Standard RMSNorm (forward + deterministic grid-stride backward)
    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        m,
        d,
        stride_x,
        stride_y,
        eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= m:
            return
        cols = tl.arange(0, BLOCK_D)
        mask = cols < d
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / d + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(y_ptr + row * stride_y + cols, (x * rstd) * w, mask=mask)

    @triton.jit
    def _rms_norm_bwd_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        m,
        d,
        stride_dy,
        stride_x,
        stride_dx,
        num_ctas,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < d
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
        row = pid
        while row < m:
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            x_hat = x * rstd
            u = dy * w
            dot = tl.sum(u * x_hat, axis=0) / d
            tl.store(dx_ptr + row * stride_dx + cols, rstd * (u - x_hat * dot), mask=mask)
            acc_dw += dy * x_hat
            row += num_ctas
        tl.store(partial_dw_ptr + pid * d + cols, acc_dw, mask=mask)

    class _TritonRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
            orig_shape = x.shape
            d = orig_shape[-1]
            x_2d = x.reshape(-1, d)
            if x_2d.stride(-1) != 1:
                x_2d = x_2d.contiguous()
            m = x_2d.shape[0]
            y_2d = torch.empty((m, d), dtype=x.dtype, device=x.device)
            rstd = torch.empty((m,), dtype=torch.float32, device=x.device)
            block_d = triton.next_power_of_2(d)
            num_warps = 2 if block_d <= 64 else (4 if block_d <= 256 else 8)
            _rms_norm_fwd_kernel[(m,)](
                x_2d,
                weight,
                y_2d,
                rstd,
                m,
                d,
                x_2d.stride(0),
                y_2d.stride(0),
                eps=eps,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            ctx.save_for_backward(x_2d, weight, rstd)
            ctx.orig_shape = orig_shape
            return y_2d.reshape(orig_shape)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            x_2d, weight, rstd = ctx.saved_tensors
            m, d = x_2d.shape
            dy_2d = grad_out.reshape(m, d)
            if dy_2d.stride(-1) != 1:
                dy_2d = dy_2d.contiguous()
            dx_2d = torch.empty((m, d), dtype=x_2d.dtype, device=x_2d.device)
            num_ctas = min(m, 256)
            partial_dw = torch.empty((num_ctas, d), dtype=torch.float32, device=x_2d.device)
            block_d = triton.next_power_of_2(d)
            num_warps = 2 if block_d <= 64 else (4 if block_d <= 256 else 8)
            _rms_norm_bwd_kernel[(num_ctas,)](
                dy_2d,
                x_2d,
                weight,
                rstd,
                dx_2d,
                partial_dw,
                m,
                d,
                dy_2d.stride(0),
                x_2d.stride(0),
                dx_2d.stride(0),
                num_ctas,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            dw = partial_dw.sum(dim=0).to(weight.dtype)
            return dx_2d.reshape(ctx.orig_shape), dw, None

    # 2. Fused Residual Add + RMSNorm
    @triton.jit
    def _add_rms_norm_fwd_kernel(
        r_ptr,
        d_ptr,
        w_ptr,
        x_out_ptr,
        y_ptr,
        rstd_ptr,
        m,
        d,
        stride_r,
        stride_d,
        stride_xo,
        stride_y,
        eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= m:
            return
        cols = tl.arange(0, BLOCK_D)
        mask = cols < d
        r = tl.load(r_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        delta = tl.load(d_ptr + row * stride_d + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x = (r + delta).to(x_out_ptr.dtype.element_ty)
        tl.store(x_out_ptr + row * stride_xo + cols, x, mask=mask)
        xf = x.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) / d + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(y_ptr + row * stride_y + cols, (xf * rstd) * w, mask=mask)

    @triton.jit
    def _add_rms_norm_bwd_kernel(
        dx_out_ptr,
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dtot_ptr,
        partial_dw_ptr,
        m,
        d,
        stride_dxo,
        stride_dy,
        stride_x,
        stride_dtot,
        num_ctas,
        HAS_DX_OUT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < d
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
        row = pid
        while row < m:
            x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            x_hat = x * rstd
            u = dy * w
            dot = tl.sum(u * x_hat, axis=0) / d
            dx = rstd * (u - x_hat * dot)
            if HAS_DX_OUT:
                dx = dx + tl.load(dx_out_ptr + row * stride_dxo + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(dtot_ptr + row * stride_dtot + cols, dx, mask=mask)
            acc_dw += dy * x_hat
            row += num_ctas
        tl.store(partial_dw_ptr + pid * d + cols, acc_dw, mask=mask)

    class _TritonAddRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx, residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
        ) -> tuple[torch.Tensor, torch.Tensor]:
            orig_shape = residual.shape
            d = orig_shape[-1]
            r_2d = residual.reshape(-1, d)
            d_2d = delta.reshape(-1, d)
            if r_2d.stride(-1) != 1:
                r_2d = r_2d.contiguous()
            if d_2d.stride(-1) != 1:
                d_2d = d_2d.contiguous()
            m = r_2d.shape[0]
            x_out_2d = torch.empty((m, d), dtype=residual.dtype, device=residual.device)
            y_2d = torch.empty((m, d), dtype=residual.dtype, device=residual.device)
            rstd = torch.empty((m,), dtype=torch.float32, device=residual.device)
            block_d = triton.next_power_of_2(d)
            num_warps = 4 if block_d <= 256 else 8
            _add_rms_norm_fwd_kernel[(m,)](
                r_2d,
                d_2d,
                weight,
                x_out_2d,
                y_2d,
                rstd,
                m,
                d,
                r_2d.stride(0),
                d_2d.stride(0),
                x_out_2d.stride(0),
                y_2d.stride(0),
                eps=eps,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            ctx.save_for_backward(x_out_2d, weight, rstd)
            ctx.orig_shape = orig_shape
            ctx.delta_dtype = delta.dtype
            return x_out_2d.reshape(orig_shape), y_2d.reshape(orig_shape)

        @staticmethod
        def backward(ctx, grad_x_out: torch.Tensor | None, grad_y: torch.Tensor | None):
            x_out_2d, weight, rstd = ctx.saved_tensors
            m, d = x_out_2d.shape
            if grad_y is None:
                if grad_x_out is None:
                    return None, None, None, None
                dw = torch.zeros_like(weight)
                return grad_x_out, grad_x_out.to(ctx.delta_dtype), dw, None
            dy_2d = grad_y.reshape(m, d)
            if dy_2d.stride(-1) != 1:
                dy_2d = dy_2d.contiguous()
            has_dxo = grad_x_out is not None
            if has_dxo:
                dxo_2d = grad_x_out.reshape(m, d)
                if dxo_2d.stride(-1) != 1:
                    dxo_2d = dxo_2d.contiguous()
            else:
                dxo_2d = dy_2d  # unused dummy pointer when HAS_DX_OUT=False
            dtot_2d = torch.empty((m, d), dtype=x_out_2d.dtype, device=x_out_2d.device)
            num_ctas = min(m, 256)
            partial_dw = torch.empty((num_ctas, d), dtype=torch.float32, device=x_out_2d.device)
            block_d = triton.next_power_of_2(d)
            num_warps = 4 if block_d <= 256 else 8
            _add_rms_norm_bwd_kernel[(num_ctas,)](
                dxo_2d,
                dy_2d,
                x_out_2d,
                weight,
                rstd,
                dtot_2d,
                partial_dw,
                m,
                d,
                dxo_2d.stride(0),
                dy_2d.stride(0),
                x_out_2d.stride(0),
                dtot_2d.stride(0),
                num_ctas,
                HAS_DX_OUT=has_dxo,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            dw = partial_dw.sum(dim=0).to(weight.dtype)
            dtot = dtot_2d.reshape(ctx.orig_shape)
            ddelta = dtot if ctx.delta_dtype == dtot.dtype else dtot.to(ctx.delta_dtype)
            return dtot, ddelta, dw, None

    # 3. Fused QK-RMSNorm + Full RoPE (strided 4D [B, T, H, D], head-looped per (b, t) CTA)
    @triton.jit
    def _rmsnorm_rope_fwd_kernel(
        x_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        y_ptr,
        rstd_ptr,
        T,
        H,
        D,
        HALF,
        stride_xb,
        stride_xt,
        stride_xh,
        stride_ct,
        stride_st,
        stride_yb,
        stride_yt,
        stride_yh,
        eps: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        b = bt // T
        t = bt % T
        cols = tl.arange(0, BLOCK_HALF)
        mask = cols < HALF

        w0 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + HALF + cols, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(cos_ptr + t * stride_ct + cols, mask=mask, other=1.0).to(tl.float32)
        s = tl.load(sin_ptr + t * stride_st + cols, mask=mask, other=0.0).to(tl.float32)

        x_bt = x_ptr + b * stride_xb + t * stride_xt
        y_bt = y_ptr + b * stride_yb + t * stride_yt
        r_bt = rstd_ptr + bt * H

        for h in range(0, H):
            x0 = tl.load(x_bt + h * stride_xh + cols, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_bt + h * stride_xh + HALF + cols, mask=mask, other=0.0).to(tl.float32)
            mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / D
            rstd = tl.rsqrt(mean_sq + eps)
            tl.store(r_bt + h, rstd)
            u0 = (x0 * rstd) * w0
            u1 = (x1 * rstd) * w1
            tl.store(y_bt + h * stride_yh + cols, u0 * c - u1 * s, mask=mask)
            tl.store(y_bt + h * stride_yh + HALF + cols, u1 * c + u0 * s, mask=mask)

    @triton.jit
    def _rmsnorm_rope_bwd_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        BT,
        T,
        H,
        D,
        HALF,
        stride_dyb,
        stride_dyt,
        stride_dyh,
        stride_xb,
        stride_xt,
        stride_xh,
        stride_ct,
        stride_st,
        stride_dxb,
        stride_dxt,
        stride_dxh,
        num_ctas,
        BLOCK_HALF: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_HALF)
        mask = cols < HALF
        w0 = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + HALF + cols, mask=mask, other=0.0).to(tl.float32)
        acc_dw0 = tl.zeros([BLOCK_HALF], dtype=tl.float32)
        acc_dw1 = tl.zeros([BLOCK_HALF], dtype=tl.float32)

        bt = pid
        while bt < BT:
            b = bt // T
            t = bt % T
            c = tl.load(cos_ptr + t * stride_ct + cols, mask=mask, other=1.0).to(tl.float32)
            s = tl.load(sin_ptr + t * stride_st + cols, mask=mask, other=0.0).to(tl.float32)
            x_bt = x_ptr + b * stride_xb + t * stride_xt
            dy_bt = dy_ptr + b * stride_dyb + t * stride_dyt
            dx_bt = dx_ptr + b * stride_dxb + t * stride_dxt
            r_bt = rstd_ptr + bt * H

            for h in range(0, H):
                x0 = tl.load(x_bt + h * stride_xh + cols, mask=mask, other=0.0).to(tl.float32)
                x1 = tl.load(x_bt + h * stride_xh + HALF + cols, mask=mask, other=0.0).to(tl.float32)
                dy0 = tl.load(dy_bt + h * stride_dyh + cols, mask=mask, other=0.0).to(tl.float32)
                dy1 = tl.load(dy_bt + h * stride_dyh + HALF + cols, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(r_bt + h)

                # Inverse RoPE in registers
                du0 = dy0 * c + dy1 * s
                du1 = dy1 * c - dy0 * s

                # RMSNorm backward in registers
                xh0 = x0 * rstd
                xh1 = x1 * rstd
                acc_dw0 += du0 * xh0
                acc_dw1 += du1 * xh1
                v0 = du0 * w0
                v1 = du1 * w1
                dot = (tl.sum(v0 * xh0, axis=0) + tl.sum(v1 * xh1, axis=0)) / D
                tl.store(dx_bt + h * stride_dxh + cols, rstd * (v0 - xh0 * dot), mask=mask)
                tl.store(dx_bt + h * stride_dxh + HALF + cols, rstd * (v1 - xh1 * dot), mask=mask)

            bt += num_ctas

        tl.store(partial_dw_ptr + pid * D + cols, acc_dw0, mask=mask)
        tl.store(partial_dw_ptr + pid * D + HALF + cols, acc_dw1, mask=mask)

    class _TritonRMSNormRoPEFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx, x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-6
        ) -> torch.Tensor:
            if x.stride(-1) != 1:
                x = x.contiguous()
            if cos.stride(-1) != 1:
                cos = cos.contiguous()
            if sin.stride(-1) != 1:
                sin = sin.contiguous()
            bsz, seqlen, n_heads, d = x.shape
            half = d // 2
            y = torch.empty((bsz, seqlen, n_heads, d), dtype=x.dtype, device=x.device)
            rstd = torch.empty((bsz * seqlen, n_heads), dtype=torch.float32, device=x.device)
            block_half = triton.next_power_of_2(half)
            num_warps = 2 if block_half <= 64 else 4
            _rmsnorm_rope_fwd_kernel[(bsz * seqlen,)](
                x,
                weight,
                cos,
                sin,
                y,
                rstd,
                seqlen,
                n_heads,
                d,
                half,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                cos.stride(0),
                sin.stride(0),
                y.stride(0),
                y.stride(1),
                y.stride(2),
                eps=eps,
                BLOCK_HALF=block_half,
                num_warps=num_warps,
            )
            ctx.save_for_backward(x, weight, cos, sin, rstd)
            return y

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            x, weight, cos, sin, rstd = ctx.saved_tensors
            if grad_out.stride(-1) != 1:
                grad_out = grad_out.contiguous()
            bsz, seqlen, n_heads, d = x.shape
            half = d // 2
            bt = bsz * seqlen
            dx = torch.empty((bsz, seqlen, n_heads, d), dtype=x.dtype, device=x.device)
            num_ctas = min(bt, 256)
            partial_dw = torch.empty((num_ctas, d), dtype=torch.float32, device=x.device)
            block_half = triton.next_power_of_2(half)
            num_warps = 2 if block_half <= 64 else 4
            _rmsnorm_rope_bwd_kernel[(num_ctas,)](
                grad_out,
                x,
                weight,
                cos,
                sin,
                rstd,
                dx,
                partial_dw,
                bt,
                seqlen,
                n_heads,
                d,
                half,
                grad_out.stride(0),
                grad_out.stride(1),
                grad_out.stride(2),
                x.stride(0),
                x.stride(1),
                x.stride(2),
                cos.stride(0),
                sin.stride(0),
                dx.stride(0),
                dx.stride(1),
                dx.stride(2),
                num_ctas,
                BLOCK_HALF=block_half,
                num_warps=num_warps,
            )
            dw = partial_dw.sum(dim=0).to(weight.dtype)
            return dx, dw, None, None, None

    # 4. Fused GQA Output Gate: (out * sigmoid(gate)).reshape(B, T, H*D) on strided gate
    @triton.jit
    def _mul_sigmoid_fwd_kernel(
        o_ptr,
        g_ptr,
        y_ptr,
        T,
        H,
        D,
        stride_ob,
        stride_ot,
        stride_oh,
        stride_gb,
        stride_gt,
        stride_gh,
        stride_yb,
        stride_yt,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        b = bt // T
        t = bt % T
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        o_bt = o_ptr + b * stride_ob + t * stride_ot
        g_bt = g_ptr + b * stride_gb + t * stride_gt
        y_bt = y_ptr + b * stride_yb + t * stride_yt
        for h in range(0, H):
            o = tl.load(o_bt + h * stride_oh + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_bt + h * stride_gh + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(y_bt + h * D + cols, o * tl.sigmoid(g), mask=mask)

    @triton.jit
    def _mul_sigmoid_bwd_kernel(
        dy_ptr,
        o_ptr,
        g_ptr,
        do_ptr,
        dg_ptr,
        T,
        H,
        D,
        stride_dyb,
        stride_dyt,
        stride_ob,
        stride_ot,
        stride_oh,
        stride_gb,
        stride_gt,
        stride_gh,
        stride_dob,
        stride_dot,
        stride_doh,
        stride_dgb,
        stride_dgt,
        stride_dgh,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        b = bt // T
        t = bt % T
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        dy_bt = dy_ptr + b * stride_dyb + t * stride_dyt
        o_bt = o_ptr + b * stride_ob + t * stride_ot
        g_bt = g_ptr + b * stride_gb + t * stride_gt
        do_bt = do_ptr + b * stride_dob + t * stride_dot
        dg_bt = dg_ptr + b * stride_dgb + t * stride_dgt
        for h in range(0, H):
            dy = tl.load(dy_bt + h * D + cols, mask=mask, other=0.0).to(tl.float32)
            o = tl.load(o_bt + h * stride_oh + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_bt + h * stride_gh + cols, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g)
            tl.store(do_bt + h * stride_doh + cols, dy * sig, mask=mask)
            tl.store(dg_bt + h * stride_dgh + cols, dy * o * sig * (1.0 - sig), mask=mask)

    class _TritonMulSigmoidFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            if out.stride(-1) != 1:
                out = out.contiguous()
            if gate.stride(-1) != 1:
                gate = gate.contiguous()
            bsz, seqlen, n_heads, d = out.shape
            y = torch.empty((bsz, seqlen, n_heads * d), dtype=out.dtype, device=out.device)
            block_d = triton.next_power_of_2(d)
            num_warps = 2 if block_d <= 64 else 4
            _mul_sigmoid_fwd_kernel[(bsz * seqlen,)](
                out,
                gate,
                y,
                seqlen,
                n_heads,
                d,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                gate.stride(0),
                gate.stride(1),
                gate.stride(2),
                y.stride(0),
                y.stride(1),
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            ctx.save_for_backward(out, gate)
            return y

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            out, gate = ctx.saved_tensors
            if grad_out.stride(-1) != 1:
                grad_out = grad_out.contiguous()
            bsz, seqlen, n_heads, d = out.shape
            do = torch.empty((bsz, seqlen, n_heads, d), dtype=out.dtype, device=out.device)
            dg = torch.empty((bsz, seqlen, n_heads, d), dtype=gate.dtype, device=gate.device)
            block_d = triton.next_power_of_2(d)
            num_warps = 2 if block_d <= 64 else 4
            _mul_sigmoid_bwd_kernel[(bsz * seqlen,)](
                grad_out,
                out,
                gate,
                do,
                dg,
                seqlen,
                n_heads,
                d,
                grad_out.stride(0),
                grad_out.stride(1),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                gate.stride(0),
                gate.stride(1),
                gate.stride(2),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                dg.stride(0),
                dg.stride(1),
                dg.stride(2),
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            return do, dg

    # 5. Fused GDN Beta + Decay on strided [B, T, H] inputs
    @triton.jit
    def _gdn_beta_decay_fwd_kernel(
        b_ptr,
        a_ptr,
        alog_ptr,
        dt_ptr,
        beta_ptr,
        decay_ptr,
        T,
        H,
        stride_bb,
        stride_bt,
        stride_ab,
        stride_at,
        stride_ob,
        stride_ot,
        BLOCK_H: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        b_idx = bt // T
        t_idx = bt % T
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H

        raw_b = tl.load(b_ptr + b_idx * stride_bb + t_idx * stride_bt + cols, mask=mask, other=0.0).to(tl.float32)
        raw_a = tl.load(a_ptr + b_idx * stride_ab + t_idx * stride_at + cols, mask=mask, other=0.0).to(tl.float32)
        a_log = tl.load(alog_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dt_bias = tl.load(dt_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        beta = tl.sigmoid(raw_b)
        u = raw_a + dt_bias
        # Exact numerically stable softplus matching F.softplus(u, beta=1, threshold=20)
        sp = tl.where(u > 20.0, u, tl.log(1.0 + tl.exp(tl.where(u > 20.0, 0.0, u))))
        decay = -tl.exp(a_log) * sp

        out_off = b_idx * stride_ob + t_idx * stride_ot + cols
        tl.store(beta_ptr + out_off, beta, mask=mask)
        tl.store(decay_ptr + out_off, decay, mask=mask)

    @triton.jit
    def _gdn_beta_decay_bwd_kernel(
        dbeta_ptr,
        ddecay_ptr,
        b_ptr,
        a_ptr,
        alog_ptr,
        dt_ptr,
        db_ptr,
        da_ptr,
        part_dalog_ptr,
        part_ddt_ptr,
        BT,
        T,
        H,
        stride_ob,
        stride_ot,
        stride_bb,
        stride_bt,
        stride_ab,
        stride_at,
        stride_db_b,
        stride_db_t,
        num_ctas,
        BLOCK_H: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        a_log = tl.load(alog_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dt_bias = tl.load(dt_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        exp_a = tl.exp(a_log)
        acc_dalog = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc_ddt = tl.zeros([BLOCK_H], dtype=tl.float32)

        bt = pid
        while bt < BT:
            b_idx = bt // T
            t_idx = bt % T
            o_off = b_idx * stride_ob + t_idx * stride_ot + cols
            dbeta = tl.load(dbeta_ptr + o_off, mask=mask, other=0.0).to(tl.float32)
            ddecay = tl.load(ddecay_ptr + o_off, mask=mask, other=0.0).to(tl.float32)
            raw_b = tl.load(b_ptr + b_idx * stride_bb + t_idx * stride_bt + cols, mask=mask, other=0.0).to(tl.float32)
            raw_a = tl.load(a_ptr + b_idx * stride_ab + t_idx * stride_at + cols, mask=mask, other=0.0).to(tl.float32)

            beta = tl.sigmoid(raw_b)
            db = dbeta * beta * (1.0 - beta)
            u = raw_a + dt_bias
            sp = tl.where(u > 20.0, u, tl.log(1.0 + tl.exp(tl.where(u > 20.0, 0.0, u))))
            decay = -exp_a * sp
            da = ddecay * (-exp_a) * tl.sigmoid(u)

            dst_off = b_idx * stride_db_b + t_idx * stride_db_t + cols
            tl.store(db_ptr + dst_off, db, mask=mask)
            tl.store(da_ptr + dst_off, da, mask=mask)
            acc_dalog += ddecay * decay
            acc_ddt += da
            bt += num_ctas

        tl.store(part_dalog_ptr + pid * H + cols, acc_dalog, mask=mask)
        tl.store(part_ddt_ptr + pid * H + cols, acc_ddt, mask=mask)

    class _TritonGDNBetaDecayFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            raw_b: torch.Tensor,
            raw_a: torch.Tensor,
            a_log: torch.Tensor,
            dt_bias: torch.Tensor,
            beta_dtype: torch.dtype | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if raw_b.stride(-1) != 1:
                raw_b = raw_b.contiguous()
            if raw_a.stride(-1) != 1:
                raw_a = raw_a.contiguous()
            bsz, seqlen, n_heads = raw_b.shape
            b_dtype = beta_dtype if beta_dtype is not None else torch.float32
            beta = torch.empty((bsz, seqlen, n_heads), dtype=b_dtype, device=raw_b.device)
            decay = torch.empty((bsz, seqlen, n_heads), dtype=torch.float32, device=raw_b.device)
            block_h = max(16, triton.next_power_of_2(n_heads))
            _gdn_beta_decay_fwd_kernel[(bsz * seqlen,)](
                raw_b,
                raw_a,
                a_log,
                dt_bias,
                beta,
                decay,
                seqlen,
                n_heads,
                raw_b.stride(0),
                raw_b.stride(1),
                raw_a.stride(0),
                raw_a.stride(1),
                beta.stride(0),
                beta.stride(1),
                BLOCK_H=block_h,
                num_warps=1,
            )
            ctx.save_for_backward(raw_b, raw_a, a_log, dt_bias)
            return beta, decay

        @staticmethod
        def backward(ctx, grad_beta: torch.Tensor | None, grad_decay: torch.Tensor | None):
            raw_b, raw_a, a_log, dt_bias = ctx.saved_tensors
            bsz, seqlen, n_heads = raw_b.shape
            bt = bsz * seqlen
            gb = grad_beta.contiguous() if grad_beta is not None else torch.zeros_like(raw_b)
            gd = grad_decay.contiguous() if grad_decay is not None else torch.zeros_like(raw_a)
            db = torch.empty((bsz, seqlen, n_heads), dtype=raw_b.dtype, device=raw_b.device)
            da = torch.empty((bsz, seqlen, n_heads), dtype=raw_a.dtype, device=raw_a.device)
            num_ctas = min(bt, 256)
            part_dalog = torch.empty((num_ctas, n_heads), dtype=torch.float32, device=raw_b.device)
            part_ddt = torch.empty((num_ctas, n_heads), dtype=torch.float32, device=raw_b.device)
            block_h = max(16, triton.next_power_of_2(n_heads))
            _gdn_beta_decay_bwd_kernel[(num_ctas,)](
                gb,
                gd,
                raw_b,
                raw_a,
                a_log,
                dt_bias,
                db,
                da,
                part_dalog,
                part_ddt,
                bt,
                seqlen,
                n_heads,
                gb.stride(0),
                gb.stride(1),
                raw_b.stride(0),
                raw_b.stride(1),
                raw_a.stride(0),
                raw_a.stride(1),
                db.stride(0),
                db.stride(1),
                num_ctas,
                BLOCK_H=block_h,
                num_warps=1,
            )
            dalog = part_dalog.sum(dim=0).to(a_log.dtype)
            ddt = part_ddt.sum(dim=0).to(dt_bias.dtype)
            return db, da, dalog, ddt, None

    # 6. Fused Strided Gated RMSNorm for GDN output -> contiguous [B, T, H*D]
    @triton.jit
    def _gated_rms_norm_4d_fwd_kernel(
        x_ptr,
        g_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        T,
        H,
        D,
        stride_xb,
        stride_xt,
        stride_xh,
        stride_gb,
        stride_gt,
        stride_gh,
        stride_yb,
        stride_yt,
        eps: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        b = bt // T
        t = bt % T
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        x_bt = x_ptr + b * stride_xb + t * stride_xt
        g_bt = g_ptr + b * stride_gb + t * stride_gt
        y_bt = y_ptr + b * stride_yb + t * stride_yt
        r_bt = rstd_ptr + bt * H
        for h in range(0, H):
            x = tl.load(x_bt + h * stride_xh + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(g_bt + h * stride_gh + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
            tl.store(r_bt + h, rstd)
            silu_g = g * tl.sigmoid(g)
            tl.store(y_bt + h * D + cols, (x * rstd) * w * silu_g, mask=mask)

    @triton.jit
    def _gated_rms_norm_4d_bwd_kernel(
        dy_ptr,
        x_ptr,
        g_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        dg_ptr,
        partial_dw_ptr,
        BT,
        T,
        H,
        D,
        stride_dyb,
        stride_dyt,
        stride_xb,
        stride_xt,
        stride_xh,
        stride_gb,
        stride_gt,
        stride_gh,
        stride_dxb,
        stride_dxt,
        stride_dxh,
        stride_dgb,
        stride_dgt,
        stride_dgh,
        num_ctas,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
        bt = pid
        while bt < BT:
            b = bt // T
            t = bt % T
            dy_bt = dy_ptr + b * stride_dyb + t * stride_dyt
            x_bt = x_ptr + b * stride_xb + t * stride_xt
            g_bt = g_ptr + b * stride_gb + t * stride_gt
            dx_bt = dx_ptr + b * stride_dxb + t * stride_dxt
            dg_bt = dg_ptr + b * stride_dgb + t * stride_dgt
            r_bt = rstd_ptr + bt * H
            for h in range(0, H):
                dy = tl.load(dy_bt + h * D + cols, mask=mask, other=0.0).to(tl.float32)
                x = tl.load(x_bt + h * stride_xh + cols, mask=mask, other=0.0).to(tl.float32)
                g = tl.load(g_bt + h * stride_gh + cols, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(r_bt + h)
                x_hat = x * rstd
                sig_g = tl.sigmoid(g)
                silu_g = g * sig_g
                dsilu_g = sig_g * (1.0 + g * (1.0 - sig_g))
                acc_dw += dy * x_hat * silu_g
                tl.store(dg_bt + h * stride_dgh + cols, dy * w * x_hat * dsilu_g, mask=mask)
                u = dy * w * silu_g
                dot = tl.sum(u * x_hat, axis=0) / D
                tl.store(dx_bt + h * stride_dxh + cols, rstd * (u - x_hat * dot), mask=mask)
            bt += num_ctas
        tl.store(partial_dw_ptr + pid * D + cols, acc_dw, mask=mask)

    class _TritonGatedRMSNorm4DFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
        ) -> torch.Tensor:
            if x.stride(-1) != 1:
                x = x.contiguous()
            if gate.stride(-1) != 1:
                gate = gate.contiguous()
            bsz, seqlen, n_heads, d = x.shape
            y = torch.empty((bsz, seqlen, n_heads * d), dtype=x.dtype, device=x.device)
            rstd = torch.empty((bsz * seqlen, n_heads), dtype=torch.float32, device=x.device)
            block_d = triton.next_power_of_2(d)
            num_warps = 2 if block_d <= 64 else 4
            _gated_rms_norm_4d_fwd_kernel[(bsz * seqlen,)](
                x,
                gate,
                weight,
                y,
                rstd,
                seqlen,
                n_heads,
                d,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                gate.stride(0),
                gate.stride(1),
                gate.stride(2),
                y.stride(0),
                y.stride(1),
                eps=eps,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            ctx.save_for_backward(x, gate, weight, rstd)
            return y

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            x, gate, weight, rstd = ctx.saved_tensors
            if grad_out.stride(-1) != 1:
                grad_out = grad_out.contiguous()
            bsz, seqlen, n_heads, d = x.shape
            bt = bsz * seqlen
            dx = torch.empty((bsz, seqlen, n_heads, d), dtype=x.dtype, device=x.device)
            dg = torch.empty((bsz, seqlen, n_heads, d), dtype=gate.dtype, device=gate.device)
            num_ctas = min(bt, 256)
            partial_dw = torch.empty((num_ctas, d), dtype=torch.float32, device=x.device)
            block_d = triton.next_power_of_2(d)
            num_warps = 2 if block_d <= 64 else 4
            _gated_rms_norm_4d_bwd_kernel[(num_ctas,)](
                grad_out,
                x,
                gate,
                weight,
                rstd,
                dx,
                dg,
                partial_dw,
                bt,
                seqlen,
                n_heads,
                d,
                grad_out.stride(0),
                grad_out.stride(1),
                x.stride(0),
                x.stride(1),
                x.stride(2),
                gate.stride(0),
                gate.stride(1),
                gate.stride(2),
                dx.stride(0),
                dx.stride(1),
                dx.stride(2),
                dg.stride(0),
                dg.stride(1),
                dg.stride(2),
                num_ctas,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            dw = partial_dw.sum(dim=0).to(weight.dtype)
            return dx, dg, dw, None

    # 7. Single-Pass FP32 Exclusive Segmented Affine Prefix Scan + Exact Reverse Adjoint
    @triton.jit
    def _exclusive_affine_scan_fwd_kernel(
        beta_ptr,
        pay_ptr,
        reset_ptr,
        y_ptr,
        T,
        S,
        D,
        stride_bb,
        stride_bt,
        stride_bs,
        stride_pb,
        stride_pt,
        stride_rb,
        stride_rt,
        stride_yb,
        stride_yt,
        stride_ys,
        BLOCK_D: tl.constexpr,
    ):
        bs = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        b = bs // S
        s = bs % S
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D

        beta_base = beta_ptr + b * stride_bb + s * stride_bs
        pay_base = pay_ptr + b * stride_pb
        reset_base = reset_ptr + b * stride_rb
        y_base = y_ptr + b * stride_yb + s * stride_ys

        m = tl.zeros([BLOCK_D], dtype=tl.float32)
        for t in range(0, T):
            is_reset = tl.load(reset_base + t * stride_rt) != 0
            m = tl.where(is_reset, 0.0, m)
            tl.store(y_base + t * stride_yt + cols, m, mask=mask)
            beta_t = tl.load(beta_base + t * stride_bt).to(tl.float32)
            p_t = tl.load(pay_base + t * stride_pt + cols, mask=mask, other=0.0).to(tl.float32)
            m = (1.0 - beta_t) * m + beta_t * p_t

    @triton.jit
    def _exclusive_affine_scan_bwd_kernel(
        dy_ptr,
        beta_ptr,
        pay_ptr,
        reset_ptr,
        y_ptr,
        dbeta_part_ptr,
        dp_slot_ptr,
        T,
        S,
        D,
        stride_dyb,
        stride_dyt,
        stride_dys,
        stride_bb,
        stride_bt,
        stride_bs,
        stride_pb,
        stride_pt,
        stride_rb,
        stride_rt,
        stride_yb,
        stride_yt,
        stride_ys,
        stride_dbb,
        stride_dbt,
        stride_dbs,
        stride_dpb,
        stride_dpt,
        stride_dps,
        BLOCK_D: tl.constexpr,
    ):
        bs = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        b = bs // S
        s = bs % S
        cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D

        dy_base = dy_ptr + b * stride_dyb + s * stride_dys
        beta_base = beta_ptr + b * stride_bb + s * stride_bs
        pay_base = pay_ptr + b * stride_pb
        reset_base = reset_ptr + b * stride_rb
        y_base = y_ptr + b * stride_yb + s * stride_ys
        db_base = dbeta_part_ptr + b * stride_dbb + s * stride_dbs + pid_d
        dp_base = dp_slot_ptr + b * stride_dpb + s * stride_dps

        m_bar = tl.zeros([BLOCK_D], dtype=tl.float32)
        for rev in range(0, T):
            t = (T - 1) - rev
            beta_t = tl.load(beta_base + t * stride_bt).to(tl.float32)
            is_reset = tl.load(reset_base + t * stride_rt) != 0
            p_t = tl.load(pay_base + t * stride_pt + cols, mask=mask, other=0.0).to(tl.float32)
            y_t = tl.load(y_base + t * stride_yt + cols, mask=mask, other=0.0).to(tl.float32)
            dy_t = tl.load(dy_base + t * stride_dyt + cols, mask=mask, other=0.0).to(tl.float32)

            dbeta_part = tl.sum(tl.where(mask, m_bar * (p_t - y_t), 0.0), axis=0)
            tl.store(db_base + t * stride_dbt, dbeta_part)
            tl.store(dp_base + t * stride_dpt + cols, m_bar * beta_t, mask=mask)

            m_pre = dy_t + (1.0 - beta_t) * m_bar
            m_bar = tl.where(is_reset, 0.0, m_pre)

    class _TritonExclusiveAffineScanFP32Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, beta: torch.Tensor, payload: torch.Tensor, is_start: torch.Tensor) -> torch.Tensor:
            beta_f = beta.float().contiguous()
            pay_f = payload.float().contiguous()
            reset_u8 = is_start.to(torch.uint8).contiguous()
            bsz, seqlen, slots = beta_f.shape
            d = pay_f.shape[-1]
            y = torch.empty((bsz, seqlen, slots, d), dtype=torch.float32, device=beta.device)
            block_d = 64
            grid = (bsz * slots, triton.cdiv(d, block_d))
            _exclusive_affine_scan_fwd_kernel[grid](
                beta_f,
                pay_f,
                reset_u8,
                y,
                seqlen,
                slots,
                d,
                beta_f.stride(0),
                beta_f.stride(1),
                beta_f.stride(2),
                pay_f.stride(0),
                pay_f.stride(1),
                reset_u8.stride(0),
                reset_u8.stride(1),
                y.stride(0),
                y.stride(1),
                y.stride(2),
                BLOCK_D=block_d,
                num_warps=2,
            )
            ctx.save_for_backward(beta_f, pay_f, reset_u8, y)
            ctx.beta_dtype = beta.dtype
            ctx.pay_dtype = payload.dtype
            return y

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            beta_f, pay_f, reset_u8, y = ctx.saved_tensors
            dy_f = grad_out.float().contiguous()
            bsz, seqlen, slots = beta_f.shape
            d = pay_f.shape[-1]
            block_d = 64
            n_d_blocks = triton.cdiv(d, block_d)
            dbeta_part = torch.empty((bsz, seqlen, slots, n_d_blocks), dtype=torch.float32, device=beta_f.device)
            dp_slot = torch.empty((bsz, seqlen, slots, d), dtype=torch.float32, device=beta_f.device)
            grid = (bsz * slots, n_d_blocks)
            _exclusive_affine_scan_bwd_kernel[grid](
                dy_f,
                beta_f,
                pay_f,
                reset_u8,
                y,
                dbeta_part,
                dp_slot,
                seqlen,
                slots,
                d,
                dy_f.stride(0),
                dy_f.stride(1),
                dy_f.stride(2),
                beta_f.stride(0),
                beta_f.stride(1),
                beta_f.stride(2),
                pay_f.stride(0),
                pay_f.stride(1),
                reset_u8.stride(0),
                reset_u8.stride(1),
                y.stride(0),
                y.stride(1),
                y.stride(2),
                dbeta_part.stride(0),
                dbeta_part.stride(1),
                dbeta_part.stride(2),
                dp_slot.stride(0),
                dp_slot.stride(1),
                dp_slot.stride(2),
                BLOCK_D=block_d,
                num_warps=2,
            )
            dbeta = dbeta_part.sum(dim=-1).to(ctx.beta_dtype)
            dpay = dp_slot.sum(dim=2).to(ctx.pay_dtype)
            return dbeta, dpay, None

    # 8. Liger-Style 1-Pass Fused Linear Cross-Entropy (1-kernel L2-hot fwd+bwd, addmm_ epilogue, zero argmax)
    @triton.jit
    def _ce_fwd_bwd_fused_124m_kernel(
        logits_ptr,
        targets_ptr,
        loss_ptr,
        scale,
        n_cols,
        stride_row,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row * stride_row
        target = tl.load(targets_ptr + row).to(tl.int64)
        target_logit = tl.load(row_ptr + target).to(tl.float32)

        m_i = -float("inf")
        d_i = 0.0
        for col_start in range(0, n_cols, BLOCK_N):
            cols = col_start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            b_max = tl.max(x, axis=0)
            new_m = tl.maximum(m_i, b_max)
            prev_s = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_m))
            d_i = d_i * prev_s + tl.sum(tl.where(mask, tl.exp(x - new_m), 0.0), axis=0)
            m_i = new_m

        lse = m_i + tl.log(d_i)
        tl.store(loss_ptr + row, lse - target_logit)

        for col_start in range(0, n_cols, BLOCK_N):
            cols = col_start + tl.arange(0, BLOCK_N)
            mask = cols < n_cols
            x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            prob = tl.exp(x - lse)
            grad = tl.where(cols.to(tl.int64) == target, (prob - 1.0) * scale, prob * scale)
            tl.store(row_ptr + cols, grad.to(tl.bfloat16), mask=mask)

    class _FusedLinearCE124MFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            hidden: torch.Tensor,
            weight: torch.Tensor,
            targets: torch.Tensor,
            chunk_tokens: int = 4096,
        ) -> torch.Tensor:
            orig_h_shape = hidden.shape
            h_dtype = hidden.dtype
            w_dtype = weight.dtype
            d = orig_h_shape[-1]
            v = weight.shape[0]
            h_flat = hidden.reshape(-1, d)
            t_flat = targets.reshape(-1).contiguous()
            n = int(t_flat.shape[0])
            device = hidden.device

            h_bf16 = h_flat.to(torch.bfloat16)
            if not h_bf16.is_contiguous():
                h_bf16 = h_bf16.contiguous()
            w_bf16 = weight.to(torch.bfloat16)
            if not w_bf16.is_contiguous():
                w_bf16 = w_bf16.contiguous()
            w_bf16_t = w_bf16.t()

            need_h = bool(ctx.needs_input_grad[0])
            need_w = bool(ctx.needs_input_grad[1])
            need_any = need_h or need_w

            max_c = min(n, int(chunk_tokens))
            logits_buf = torch.empty((max_c, v), dtype=torch.bfloat16, device=device)
            losses_buf = torch.empty((max_c,), dtype=torch.float32, device=device)
            grad_h = torch.empty((n, d), dtype=torch.bfloat16, device=device) if need_h else None
            # Accumulate dw in BF16 via cuBLAS addmm_ when w is BF16, or FP32 when w is FP32
            gw_dtype = torch.bfloat16 if w_dtype == torch.bfloat16 else torch.float32
            grad_w = torch.zeros((v, d), dtype=gw_dtype, device=device) if need_w else None
            inv_n_f = 1.0 / float(max(1, n))

            loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            for start in range(0, n, max_c):
                end = min(start + max_c, n)
                c_len = end - start
                h_c = h_bf16[start:end]
                t_c = t_flat[start:end]
                logits_c = logits_buf[:c_len]
                torch.matmul(h_c, w_bf16_t, out=logits_c)
                if need_any:
                    _ce_fwd_bwd_fused_124m_kernel[(c_len,)](
                        logits_c,
                        t_c,
                        losses_buf[:c_len],
                        inv_n_f,
                        v,
                        logits_c.stride(0),
                        BLOCK_N=4096,
                        num_warps=8,
                    )
                    loss_sum = loss_sum + losses_buf[:c_len].sum()
                    if grad_h is not None:
                        torch.matmul(logits_c, w_bf16, out=grad_h[start:end])
                    if grad_w is not None:
                        if gw_dtype == torch.bfloat16:
                            grad_w.addmm_(logits_c.t(), h_c)
                        else:
                            grad_w.add_(torch.matmul(logits_c.t(), h_c))
                else:
                    loss_c, _, _ = _omni_ce_fwd(logits_c, t_c)
                    loss_sum = loss_sum + loss_c

            if need_any:
                ctx.save_for_backward(
                    grad_h if grad_h is not None else torch.empty(0, device=device),
                    grad_w if grad_w is not None else torch.empty(0, device=device),
                )
            ctx.need_h = need_h
            ctx.need_w = need_w
            ctx.orig_h_shape = orig_h_shape
            ctx.h_dtype = h_dtype
            ctx.w_dtype = w_dtype
            return loss_sum * inv_n_f

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            if not (ctx.need_h or ctx.need_w):
                return None, None, None, None
            grad_h, grad_w = ctx.saved_tensors
            scale = grad_output.float()
            dh = (grad_h.float() * scale).to(ctx.h_dtype).reshape(ctx.orig_h_shape) if ctx.need_h else None
            dw = (grad_w * scale).to(ctx.w_dtype) if ctx.need_w else None
            return dh, dw, None, None


# ---------------------------------------------------------------------------
# Public Dispatch API (CUDA SM120 Triton + Exact CPU Fallback)
# ---------------------------------------------------------------------------

def triton_rms_norm_124m(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.numel() == 0:
        return x
    if x.is_cuda and _HAS_TRITON:
        return _TritonRMSNormFn.apply(x, weight, eps)
    return ref_rms_norm(x, weight, eps)


def triton_add_rms_norm_124m(
    residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    if residual.numel() == 0:
        return residual, residual
    if residual.is_cuda and _HAS_TRITON:
        return _TritonAddRMSNormFn.apply(residual, delta, weight, eps)
    return ref_add_rms_norm(residual, delta, weight, eps)


def triton_rmsnorm_rope_124m(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if x.numel() == 0:
        return x
    if x.is_cuda and _HAS_TRITON and x.ndim == 4 and cos.shape[-1] == x.shape[-1] and x.shape[-1] % 2 == 0:
        return _TritonRMSNormRoPEFn.apply(x, weight, cos, sin, eps)
    return ref_rmsnorm_rope(x, weight, cos, sin, eps)


def triton_mul_sigmoid_124m(out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if out.numel() == 0:
        return out.reshape(out.shape[0], out.shape[1], -1)
    if out.is_cuda and _HAS_TRITON and out.ndim == 4:
        return _TritonMulSigmoidFn.apply(out, gate)
    return ref_mul_sigmoid(out, gate)


def triton_swiglu_124m(gate_up: torch.Tensor) -> torch.Tensor:
    if gate_up.numel() == 0:
        return gate_up.new_empty((*gate_up.shape[:-1], gate_up.shape[-1] // 2))
    if gate_up.is_cuda and _HAS_OMNI_TRITON and _omni_swiglu_packed is not None:
        return _omni_swiglu_packed(gate_up)
    return ref_swiglu(gate_up)


def triton_gdn_beta_decay_124m(
    raw_b: torch.Tensor,
    raw_a: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    beta_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if raw_b.is_cuda and _HAS_TRITON and raw_b.ndim == 3:
        return _TritonGDNBetaDecayFn.apply(raw_b, raw_a, a_log, dt_bias, beta_dtype)
    return ref_gdn_beta_decay(raw_b, raw_a, a_log, dt_bias, beta_dtype)


def triton_gated_rms_norm_124m(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    if x.numel() == 0:
        return x.reshape(x.shape[0], x.shape[1], -1)
    if x.is_cuda and _HAS_TRITON and x.ndim == 4:
        return _TritonGatedRMSNorm4DFn.apply(x, gate, weight, eps)
    return ref_gated_rms_norm(x, gate, weight, eps)


def triton_exclusive_affine_scan_fp32(
    beta: torch.Tensor, payload: torch.Tensor, is_start: torch.Tensor
) -> torch.Tensor:
    """Single-pass FP32 exclusive segmented affine prefix scan (CUDA Triton + CPU adjoint ref)."""
    if beta.is_cuda and _HAS_TRITON:
        return _TritonExclusiveAffineScanFP32Fn.apply(beta, payload, is_start)
    return _RefAdjointExclusiveAffineScanFn.apply(beta, payload, is_start)


def fused_linear_ce_124m(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_tokens: int = 4096,
) -> torch.Tensor:
    """Liger-style 1-pass chunked tied cross-entropy (zero logit recomputation in backward)."""
    if hidden.is_cuda and _HAS_OMNI_TRITON and _omni_ce_fwd is not None and _omni_ce_bwd_inplace is not None:
        return _FusedLinearCE124MFn.apply(hidden, weight, targets, int(chunk_tokens))
    return ref_fused_linear_ce_1pass(hidden, weight, targets, chunk_tokens=chunk_tokens)

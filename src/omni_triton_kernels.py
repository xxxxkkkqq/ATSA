# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""SM120 / Blackwell-tuned Triton kernels for deterministic pure-GPU training (8K..256K).

All kernels execute the exact same forward PTX under ``torch.no_grad()`` and
``torch.enable_grad()``, eliminating Dynamo guard overhead, cold-start compilation,
and activation-checkpointing ``grad_mode`` rounding drift.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _ce_fwd_online_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    loss_ptr,
    corr_ptr,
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
    max_val = -float("inf")
    max_idx = 0

    for col_start in range(0, n_cols, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < n_cols
        x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)

        block_max = tl.max(x, axis=0)
        new_m = tl.maximum(m_i, block_max)
        prev_scale = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_m))
        d_i = d_i * prev_scale + tl.sum(tl.where(mask, tl.exp(x - new_m), 0.0), axis=0)
        m_i = new_m

        block_argmax = tl.argmax(x, axis=0) + col_start
        is_better = block_max > max_val
        max_val = tl.where(is_better, block_max, max_val)
        max_idx = tl.where(is_better, block_argmax, max_idx)

    lse = m_i + tl.log(d_i)
    tl.store(lse_ptr + row, lse)
    tl.store(loss_ptr + row, lse - target_logit)
    tl.store(corr_ptr + row, (max_idx.to(tl.int64) == target).to(tl.int64))


@triton.jit
def _ce_bwd_inplace_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    scale_ptr,
    n_cols,
    stride_row,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    col_start = col_block * BLOCK_N
    cols = col_start + tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    row_ptr = logits_ptr + row * stride_row
    lse = tl.load(lse_ptr + row)
    scale = tl.load(scale_ptr)
    target = tl.load(targets_ptr + row).to(tl.int64)

    x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    prob = tl.exp(x - lse)
    grad = tl.where(cols.to(tl.int64) == target, (prob - 1.0) * scale, prob * scale)
    tl.store(row_ptr + cols, grad.to(tl.bfloat16), mask=mask)


def triton_ce_fwd(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass online-softmax CE forward on CUDA BF16 [M, V] logits."""
    m, v = logits.shape
    lse = torch.empty((m,), dtype=torch.float32, device=logits.device)
    losses = torch.empty((m,), dtype=torch.float32, device=logits.device)
    corrs = torch.empty((m,), dtype=torch.int64, device=logits.device)
    _ce_fwd_online_kernel[(m,)](
        logits,
        targets,
        lse,
        losses,
        corrs,
        v,
        logits.stride(0),
        BLOCK_N=4096,
        num_warps=8,
    )
    return losses.sum(), corrs.sum(), lse


def triton_ce_bwd_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Single-pass in-place CE backward: overwrites BF16 ``logits`` with ``dlogits``."""
    m, v = logits.shape
    block_n = 4096
    grid = (m, triton.cdiv(v, block_n))
    _ce_bwd_inplace_kernel[grid](
        logits,
        targets,
        lse,
        scale,
        v,
        logits.stride(0),
        BLOCK_N=block_n,
        num_warps=8,
    )
    return logits


@triton.jit
def _ce_fwd_bwd_inplace_kernel(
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
        tl.store(row_ptr + cols, grad.to(logits_ptr.dtype.element_ty), mask=mask)


def triton_ce_fwd_bwd_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    scale: float,
    *,
    losses_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-kernel L2-hot online-softmax CE forward + in-place backward (no argmax, zero sync)."""
    m, v = logits.shape
    if m == 0:
        return torch.zeros((), dtype=torch.float32, device=logits.device)
    if logits.stride(-1) != 1:
        raise ValueError("triton_ce_fwd_bwd_inplace requires row-major contiguous last dimension")
    targets_c = targets.contiguous()
    losses = (
        losses_buf[:m]
        if losses_buf is not None and losses_buf.shape[0] >= m
        else torch.empty((m,), dtype=torch.float32, device=logits.device)
    )
    _ce_fwd_bwd_inplace_kernel[(m,)](
        logits,
        targets_c,
        losses,
        float(scale),
        v,
        logits.stride(0),
        BLOCK_N=4096,
        num_warps=8,
    )
    return losses.sum()


@triton.jit
def _donor_norm_fwd_kernel(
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
    mean_sq = tl.sum(x * x, axis=0) / d
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + row, rstd)
    y = (x * rstd) * (1.0 + w)
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask)


@triton.jit
def _donor_norm_bwd_kernel(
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
    w_eff = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)

    row = pid
    while row < m:
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_hat = x * rstd
        dy_w = dy * w_eff
        dot = tl.sum(dy_w * x_hat, axis=0) / d
        dx = rstd * (dy_w - x_hat * dot)
        tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)
        acc_dw += dy * x_hat
        row += num_ctas

    tl.store(partial_dw_ptr + pid * d + cols, acc_dw, mask=mask)


class _TritonDonorNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        orig_shape = x.shape
        d = orig_shape[-1]
        x_2d = x.reshape(-1, d).contiguous()
        m = x_2d.shape[0]
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((m,), dtype=torch.float32, device=x.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _donor_norm_fwd_kernel[(m,)](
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
        dy_2d = grad_out.reshape(m, d).contiguous()
        dx_2d = torch.empty_like(x_2d)
        num_ctas = min(m, 256)
        partial_dw = torch.empty((num_ctas, d), dtype=torch.float32, device=x_2d.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _donor_norm_bwd_kernel[(num_ctas,)](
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


def triton_donor_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused Triton DonorNorm: (rms_fp32(x) * (1 + weight)).to(x.dtype)."""
    if x.numel() == 0:
        return x
    return _TritonDonorNormFn.apply(x, weight, eps)


@triton.jit
def _gated_norm_fwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    m,
    d,
    stride_x,
    stride_g,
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
    g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / d + eps)
    tl.store(rstd_ptr + row, rstd)
    x_hat = (x * rstd).to(y_ptr.dtype.element_ty).to(tl.float32)
    silu_g = g * tl.sigmoid(g)
    tl.store(y_ptr + row * stride_y + cols, w * x_hat * silu_g, mask=mask)


@triton.jit
def _gated_norm_bwd_kernel(
    dy_ptr,
    x_ptr,
    g_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dg_ptr,
    partial_dw_ptr,
    m,
    d,
    stride_dy,
    stride_x,
    stride_g,
    stride_dx,
    stride_dg,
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
        g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_hat = x * rstd
        sig_g = tl.sigmoid(g)
        silu_g = g * sig_g
        dsilu_g = sig_g * (1.0 + g * (1.0 - sig_g))
        acc_dw += dy * x_hat * silu_g
        tl.store(dg_ptr + row * stride_dg + cols, dy * w * x_hat * dsilu_g, mask=mask)
        u = dy * w * silu_g
        dot = tl.sum(u * x_hat, axis=0) / d
        tl.store(dx_ptr + row * stride_dx + cols, rstd * (u - x_hat * dot), mask=mask)
        row += num_ctas

    tl.store(partial_dw_ptr + pid * d + cols, acc_dw, mask=mask)


class _TritonGatedNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
    ) -> torch.Tensor:
        orig_shape = x.shape
        d = orig_shape[-1]
        x_2d = x.reshape(-1, d).contiguous()
        g_2d = gate.reshape(-1, d).contiguous()
        m = x_2d.shape[0]
        y_2d = torch.empty_like(x_2d)
        rstd = torch.empty((m,), dtype=torch.float32, device=x.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _gated_norm_fwd_kernel[(m,)](
            x_2d,
            g_2d,
            weight,
            y_2d,
            rstd,
            m,
            d,
            x_2d.stride(0),
            g_2d.stride(0),
            y_2d.stride(0),
            eps=eps,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, g_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.gate_shape = gate.shape
        return y_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, g_2d, weight, rstd = ctx.saved_tensors
        m, d = x_2d.shape
        dy_2d = grad_out.reshape(m, d).contiguous()
        dx_2d = torch.empty_like(x_2d)
        dg_2d = torch.empty_like(g_2d)
        num_ctas = min(m, 256)
        partial_dw = torch.empty((num_ctas, d), dtype=torch.float32, device=x_2d.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _gated_norm_bwd_kernel[(num_ctas,)](
            dy_2d,
            x_2d,
            g_2d,
            weight,
            rstd,
            dx_2d,
            dg_2d,
            partial_dw,
            m,
            d,
            dy_2d.stride(0),
            x_2d.stride(0),
            g_2d.stride(0),
            dx_2d.stride(0),
            dg_2d.stride(0),
            num_ctas,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        dw = partial_dw.sum(dim=0).to(weight.dtype)
        return dx_2d.reshape(ctx.orig_shape), dg_2d.reshape(ctx.gate_shape), dw, None


def triton_gated_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Fused Triton GatedNorm: (weight * rms(x) * silu(gate)).to(x.dtype)."""
    if x.numel() == 0:
        return x
    return _TritonGatedNormFn.apply(x, gate, weight, eps)


@triton.jit
def _swiglu_packed_fwd_kernel(
    gu_ptr,
    y_ptr,
    d,
    stride_gu,
    stride_y,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1) * BLOCK_D
    cols = col_start + tl.arange(0, BLOCK_D)
    mask = cols < d
    base = gu_ptr + row * stride_gu
    g = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + d + cols, mask=mask, other=0.0).to(tl.float32)
    silu = (g * tl.sigmoid(g)).to(y_ptr.dtype.element_ty).to(tl.float32)
    tl.store(y_ptr + row * stride_y + cols, silu * u, mask=mask)


@triton.jit
def _swiglu_packed_bwd_kernel(
    dy_ptr,
    gu_ptr,
    dgu_ptr,
    d,
    stride_dy,
    stride_gu,
    stride_dgu,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1) * BLOCK_D
    cols = col_start + tl.arange(0, BLOCK_D)
    mask = cols < d
    base_gu = gu_ptr + row * stride_gu
    base_dgu = dgu_ptr + row * stride_dgu
    g = tl.load(base_gu + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base_gu + d + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu = g * sig
    dsilu = sig * (1.0 + g * (1.0 - sig))
    tl.store(base_dgu + cols, dy * u * dsilu, mask=mask)
    tl.store(base_dgu + d + cols, dy * silu, mask=mask)


class _TritonSwiGLUPackedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor) -> torch.Tensor:
        orig_prefix = gate_up.shape[:-1]
        two_d = gate_up.shape[-1]
        d = two_d // 2
        gu_2d = gate_up.reshape(-1, two_d)
        if gu_2d.stride(-1) != 1:
            gu_2d = gu_2d.contiguous()
        m = gu_2d.shape[0]
        y_2d = torch.empty((m, d), dtype=gate_up.dtype, device=gate_up.device)
        block_d = 1024 if d >= 1024 else triton.next_power_of_2(d)
        grid = (m, triton.cdiv(d, block_d))
        _swiglu_packed_fwd_kernel[grid](
            gu_2d,
            y_2d,
            d,
            gu_2d.stride(0),
            y_2d.stride(0),
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(gu_2d)
        ctx.orig_prefix = orig_prefix
        ctx.two_d = two_d
        return y_2d.reshape(*orig_prefix, d)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (gu_2d,) = ctx.saved_tensors
        m, two_d = gu_2d.shape
        d = two_d // 2
        dy_2d = grad_out.reshape(m, d)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()
        dgu_2d = torch.empty((m, two_d), dtype=gu_2d.dtype, device=gu_2d.device)
        block_d = 1024 if d >= 1024 else triton.next_power_of_2(d)
        grid = (m, triton.cdiv(d, block_d))
        _swiglu_packed_bwd_kernel[grid](
            dy_2d,
            gu_2d,
            dgu_2d,
            d,
            dy_2d.stride(0),
            gu_2d.stride(0),
            dgu_2d.stride(0),
            BLOCK_D=block_d,
            num_warps=4,
        )
        return dgu_2d.reshape(*ctx.orig_prefix, two_d)


def triton_swiglu_packed(gate_up: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU over packed [..., 2*D] gate_up -> [..., D]."""
    if gate_up.numel() == 0:
        return gate_up.new_empty((*gate_up.shape[:-1], gate_up.shape[-1] // 2))
    return _TritonSwiGLUPackedFn.apply(gate_up)


@triton.jit
def _swiglu_weighted_fwd_kernel(
    gu_ptr,
    w_ptr,
    y_ptr,
    d,
    stride_gu,
    stride_y,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < d
    base = gu_ptr + row * stride_gu
    g = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + d + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + row).to(tl.float32)
    act = (g * tl.sigmoid(g) * u).to(y_ptr.dtype.element_ty).to(tl.float32)
    tl.store(y_ptr + row * stride_y + cols, act * w, mask=mask)


@triton.jit
def _swiglu_weighted_bwd_kernel(
    dy_ptr,
    gu_ptr,
    w_ptr,
    dgu_ptr,
    dw_ptr,
    d,
    stride_dy,
    stride_gu,
    stride_dgu,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < d
    base_gu = gu_ptr + row * stride_gu
    base_dgu = dgu_ptr + row * stride_dgu
    g = tl.load(base_gu + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base_gu + d + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + row).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu = g * sig
    act = (silu * u).to(dy_ptr.dtype.element_ty).to(tl.float32)
    dw = tl.sum(tl.where(mask, dy * act, 0.0), axis=0)
    tl.store(dw_ptr + row, dw)
    dsilu = sig * (1.0 + g * (1.0 - sig))
    dy_w = dy * w
    tl.store(base_dgu + cols, dy_w * u * dsilu, mask=mask)
    tl.store(base_dgu + d + cols, dy_w * silu, mask=mask)


class _TritonSwiGLUWeightedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        n, two_d = gate_up.shape
        d = two_d // 2
        gu_c = gate_up if gate_up.stride(-1) == 1 else gate_up.contiguous()
        w_c = weights.reshape(n).contiguous()
        y = torch.empty((n, d), dtype=gate_up.dtype, device=gate_up.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _swiglu_weighted_fwd_kernel[(n,)](
            gu_c,
            w_c,
            y,
            d,
            gu_c.stride(0),
            y.stride(0),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(gu_c, w_c)
        ctx.w_shape = weights.shape
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gu_c, w_c = ctx.saved_tensors
        n, two_d = gu_c.shape
        d = two_d // 2
        dy_c = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        dgu = torch.empty((n, two_d), dtype=gu_c.dtype, device=gu_c.device)
        dw = torch.empty((n,), dtype=w_c.dtype, device=w_c.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _swiglu_weighted_bwd_kernel[(n,)](
            dy_c,
            gu_c,
            w_c,
            dgu,
            dw,
            d,
            dy_c.stride(0),
            gu_c.stride(0),
            dgu.stride(0),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return dgu, dw.reshape(ctx.w_shape)


def triton_swiglu_weighted(gate_up: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Fused MoE expert SwiGLU + routing weight scale: [N, 2*D], [N] -> [N, D]."""
    if gate_up.numel() == 0:
        return gate_up.new_empty((gate_up.shape[0], gate_up.shape[1] // 2))
    return _TritonSwiGLUWeightedFn.apply(gate_up, weights)


@triton.jit
def _rotate_partial_fwd_kernel(
    x_ptr,
    pos_ptr,
    inv_ptr,
    y_ptr,
    stride_xm,
    stride_xh,
    stride_ym,
    stride_yh,
):
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pos = tl.load(pos_ptr + m).to(tl.float32)
    r32 = tl.arange(0, 32)
    inv = tl.load(inv_ptr + r32).to(tl.float32)
    freq = pos * inv
    c = tl.cos(freq).to(y_ptr.dtype.element_ty).to(tl.float32)
    s = tl.sin(freq).to(y_ptr.dtype.element_ty).to(tl.float32)

    base_x = x_ptr + m * stride_xm + h * stride_xh
    base_y = y_ptr + m * stride_ym + h * stride_yh
    x0 = tl.load(base_x + r32).to(tl.float32)
    x1 = tl.load(base_x + 32 + r32).to(tl.float32)
    tl.store(base_y + r32, x0 * c - x1 * s)
    tl.store(base_y + 32 + r32, x1 * c + x0 * s)

    tail = 64 + tl.arange(0, 256)
    tmask = tail < 256
    xt = tl.load(base_x + tail, mask=tmask, other=0.0)
    tl.store(base_y + tail, xt, mask=tmask)


@triton.jit
def _rotate_partial_bwd_kernel(
    dy_ptr,
    pos_ptr,
    inv_ptr,
    dx_ptr,
    stride_dym,
    stride_dyh,
    stride_dxm,
    stride_dxh,
):
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pos = tl.load(pos_ptr + m).to(tl.float32)
    r32 = tl.arange(0, 32)
    inv = tl.load(inv_ptr + r32).to(tl.float32)
    freq = pos * inv
    c = tl.cos(freq).to(dx_ptr.dtype.element_ty).to(tl.float32)
    s = tl.sin(freq).to(dx_ptr.dtype.element_ty).to(tl.float32)

    base_dy = dy_ptr + m * stride_dym + h * stride_dyh
    base_dx = dx_ptr + m * stride_dxm + h * stride_dxh
    dy0 = tl.load(base_dy + r32).to(tl.float32)
    dy1 = tl.load(base_dy + 32 + r32).to(tl.float32)
    tl.store(base_dx + r32, dy0 * c + dy1 * s)
    tl.store(base_dx + 32 + r32, dy1 * c - dy0 * s)

    tail = 64 + tl.arange(0, 256)
    tmask = tail < 256
    dyt = tl.load(base_dy + tail, mask=tmask, other=0.0)
    tl.store(base_dx + tail, dyt, mask=tmask)


class _TritonRotatePartialFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        n_heads, h_dim = orig_shape[-2], orig_shape[-1]
        x_3d = x.reshape(-1, n_heads, h_dim)
        if x_3d.stride(-1) != 1:
            x_3d = x_3d.contiguous()
        m = x_3d.shape[0]
        pos_1d = positions.reshape(m).contiguous()
        inv_c = inv_freq.contiguous()
        y_3d = torch.empty((m, n_heads, h_dim), dtype=x.dtype, device=x.device)
        _rotate_partial_fwd_kernel[(m, n_heads)](
            x_3d,
            pos_1d,
            inv_c,
            y_3d,
            x_3d.stride(0),
            x_3d.stride(1),
            y_3d.stride(0),
            y_3d.stride(1),
            num_warps=4,
        )
        ctx.save_for_backward(pos_1d, inv_c)
        ctx.orig_shape = orig_shape
        return y_3d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        pos_1d, inv_c = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        n_heads, h_dim = orig_shape[-2], orig_shape[-1]
        m = pos_1d.shape[0]
        dy_3d = grad_out.reshape(m, n_heads, h_dim)
        if dy_3d.stride(-1) != 1:
            dy_3d = dy_3d.contiguous()
        dx_3d = torch.empty((m, n_heads, h_dim), dtype=grad_out.dtype, device=grad_out.device)
        _rotate_partial_bwd_kernel[(m, n_heads)](
            dy_3d,
            pos_1d,
            inv_c,
            dx_3d,
            dy_3d.stride(0),
            dy_3d.stride(1),
            dx_3d.stride(0),
            dx_3d.stride(1),
            num_warps=4,
        )
        return dx_3d.reshape(orig_shape), None, None


def triton_rotate_partial(
    x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
) -> torch.Tensor:
    """Fused 64-dim partial RoPE rotation on [..., H, 256] saving only int64 positions."""
    if x.numel() == 0:
        return x
    return _TritonRotatePartialFn.apply(x, positions, inv_freq)


@triton.jit
def _grouped_mm_decode_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    starts_ptr,
    ends_ptr,
    gather_ptr,
    K,
    N,
    stride_xm,
    stride_xk,
    stride_we,
    stride_wk,
    stride_wn,
    stride_ym,
    stride_yn,
    HAS_GATHER: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    start = tl.load(starts_ptr + e).to(tl.int64)
    end = tl.load(ends_ptr + e).to(tl.int64)
    if start >= end:
        return

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    w_base = w_ptr + e * stride_we

    m_cur = start
    while m_cur < end:
        offs_m = m_cur + tl.arange(0, BLOCK_M)
        mask_m = offs_m < end
        if HAS_GATHER:
            row_m = tl.load(gather_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
        else:
            row_m = offs_m
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            a = tl.load(
                x_ptr + row_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b = tl.load(
                w_base + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc += tl.dot(a, b, out_dtype=tl.float32)
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
            acc.to(y_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )
        m_cur += BLOCK_M


def triton_grouped_mm_decode(
    x_in: torch.Tensor,
    w: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    *,
    gather_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """CUDA-Graph-safe zero-weight-copy grouped GEMM for MoE decode.

    Computes ``y[starts[e]:ends[e]] = x_perm[starts[e]:ends[e]] @ w[e]`` for
    each expert ``e`` without copying expert weights or triggering host sync.
    When ``gather_idx`` is provided, rows are gathered directly from ``x_in``
    on the fly without materializing ``x_perm``.
    """
    n_tok = int(gather_idx.shape[0]) if gather_idx is not None else int(x_in.shape[0])
    k_dim = int(x_in.shape[1])
    num_experts, _, n_dim = w.shape
    y = torch.empty((n_tok, n_dim), device=x_in.device, dtype=x_in.dtype)
    if n_tok == 0:
        return y
    x_c = x_in if x_in.stride(-1) == 1 else x_in.contiguous()
    w_c = w if w.stride(-1) == 1 else w.contiguous()
    has_gather = gather_idx is not None
    g_c = gather_idx.contiguous() if has_gather else starts
    block_m = 16
    block_n = 64
    block_k = 64
    grid = (num_experts, triton.cdiv(n_dim, block_n))
    _grouped_mm_decode_kernel[grid](
        x_c,
        w_c,
        y,
        starts,
        ends,
        g_c,
        k_dim,
        n_dim,
        x_c.stride(0),
        x_c.stride(1),
        w_c.stride(0),
        w_c.stride(1),
        w_c.stride(2),
        y.stride(0),
        y.stride(1),
        HAS_GATHER=has_gather,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=3,
    )
    return y


# ============================================================================
# Extended SM120 Training Kernels (Gated via ATSA_EXTENDED_TRITON)
# ============================================================================


@triton.jit
def _ce_logprobs_online_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    logp_ptr,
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
        block_max = tl.max(x, axis=0)
        new_m = tl.maximum(m_i, block_max)
        prev_scale = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_m))
        d_i = d_i * prev_scale + tl.sum(tl.where(mask, tl.exp(x - new_m), 0.0), axis=0)
        m_i = new_m

    lse = m_i + tl.log(d_i)
    tl.store(lse_ptr + row, lse)
    tl.store(logp_ptr + row, target_logit - lse)


@triton.jit
def _ce_bwd_inplace_vec_kernel(
    logits_ptr,
    targets_ptr,
    lse_ptr,
    row_scales_ptr,
    n_cols,
    stride_row,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    col_start = col_block * BLOCK_N
    cols = col_start + tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    row_ptr = logits_ptr + row * stride_row
    lse = tl.load(lse_ptr + row)
    scale = tl.load(row_scales_ptr + row)
    target = tl.load(targets_ptr + row).to(tl.int64)

    x = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    prob = tl.exp(x - lse)
    grad = tl.where(cols.to(tl.int64) == target, (prob - 1.0) * scale, prob * scale)
    tl.store(row_ptr + cols, grad.to(tl.bfloat16), mask=mask)


def triton_ce_logprobs(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass online-softmax selected log-probs on CUDA BF16 [M, V] logits -> (logp, lse)."""
    m, v = logits.shape
    lse = torch.empty((m,), dtype=torch.float32, device=logits.device)
    logp = torch.empty((m,), dtype=torch.float32, device=logits.device)
    if m == 0:
        return logp, lse
    logits_c = logits if logits.stride(-1) == 1 else logits.contiguous()
    targets_c = targets.contiguous()
    _ce_logprobs_online_kernel[(m,)](
        logits_c,
        targets_c,
        lse,
        logp,
        v,
        logits_c.stride(0),
        BLOCK_N=4096,
        num_warps=8,
    )
    return logp, lse


def triton_ce_bwd_inplace_vec(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    row_scales: torch.Tensor,
) -> torch.Tensor:
    """In-place per-row-scaled CE backward: overwrites BF16 ``logits`` with ``dlogits``."""
    m, v = logits.shape
    if m == 0:
        return logits
    if logits.stride(-1) != 1:
        raise ValueError("triton_ce_bwd_inplace_vec requires row-major contiguous last dimension")
    targets_c = targets.contiguous()
    lse_c = lse.contiguous()
    scales_c = row_scales.contiguous()
    block_n = 4096
    grid = (m, triton.cdiv(v, block_n))
    _ce_bwd_inplace_vec_kernel[grid](
        logits,
        targets_c,
        lse_c,
        scales_c,
        v,
        logits.stride(0),
        BLOCK_N=block_n,
        num_warps=8,
    )
    return logits


@triton.jit
def _add_donor_norm_fwd_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    u_ptr,
    y_ptr,
    rstd_ptr,
    m,
    d,
    stride_x,
    stride_r,
    stride_u,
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
    r = tl.load(r_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    u_out = (x + r).to(u_ptr.dtype.element_ty)
    tl.store(u_ptr + row * stride_u + cols, u_out, mask=mask)
    u_f = u_out.to(tl.float32)
    mean_sq = tl.sum(u_f * u_f, axis=0) / d
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + row, rstd)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (u_f * rstd) * (1.0 + w)
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask)


@triton.jit
def _add_donor_norm_bwd_kernel(
    du_in_ptr,
    dy_ptr,
    u_ptr,
    w_ptr,
    rstd_ptr,
    du_out_ptr,
    partial_dw_ptr,
    m,
    d,
    stride_du_in,
    stride_dy,
    stride_u,
    stride_du_out,
    num_ctas,
    HAS_DU: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < d
    w_eff = 1.0 + tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)

    row = pid
    while row < m:
        u = tl.load(u_ptr + row * stride_u + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        u_hat = u * rstd
        dy_w = dy * w_eff
        dot = tl.sum(dy_w * u_hat, axis=0) / d
        du = rstd * (dy_w - u_hat * dot)
        if HAS_DU:
            du = du + tl.load(du_in_ptr + row * stride_du_in + cols, mask=mask, other=0.0).to(
                tl.float32
            )
        tl.store(du_out_ptr + row * stride_du_out + cols, du, mask=mask)
        acc_dw += dy * u_hat
        row += num_ctas

    tl.store(partial_dw_ptr + pid * d + cols, acc_dw, mask=mask)


class _TritonAddDonorNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        d = orig_shape[-1]
        x_2d = x.reshape(-1, d)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        r_2d = residual.reshape(-1, d)
        if r_2d.stride(-1) != 1:
            r_2d = r_2d.contiguous()
        m = x_2d.shape[0]
        u_2d = torch.empty((m, d), dtype=x.dtype, device=x.device)
        y_2d = torch.empty((m, d), dtype=x.dtype, device=x.device)
        rstd = torch.empty((m,), dtype=torch.float32, device=x.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _add_donor_norm_fwd_kernel[(m,)](
            x_2d,
            r_2d,
            weight,
            u_2d,
            y_2d,
            rstd,
            m,
            d,
            x_2d.stride(0),
            r_2d.stride(0),
            u_2d.stride(0),
            y_2d.stride(0),
            eps=eps,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(u_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        return u_2d.reshape(orig_shape), y_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_u: torch.Tensor | None, grad_y: torch.Tensor | None):
        u_2d, weight, rstd = ctx.saved_tensors
        m, d = u_2d.shape
        orig_shape = ctx.orig_shape
        need_x = bool(ctx.needs_input_grad[0])
        need_r = bool(ctx.needs_input_grad[1])
        need_w = bool(ctx.needs_input_grad[2])

        if grad_y is None:
            if grad_u is None:
                return None, None, None, None
            gx = grad_u if need_x else None
            gr = (grad_u.clone() if need_x else grad_u) if need_r else None
            return gx, gr, None, None

        dy_2d = grad_y.reshape(m, d)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()
        has_du = grad_u is not None
        if has_du:
            du_in_2d = grad_u.reshape(m, d)
            if du_in_2d.stride(-1) != 1:
                du_in_2d = du_in_2d.contiguous()
        else:
            du_in_2d = dy_2d

        du_out_2d = torch.empty((m, d), dtype=u_2d.dtype, device=u_2d.device)
        num_ctas = min(m, 256)
        partial_dw = torch.empty((num_ctas, d), dtype=torch.float32, device=u_2d.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _add_donor_norm_bwd_kernel[(num_ctas,)](
            du_in_2d,
            dy_2d,
            u_2d,
            weight,
            rstd,
            du_out_2d,
            partial_dw,
            m,
            d,
            du_in_2d.stride(0),
            dy_2d.stride(0),
            u_2d.stride(0),
            du_out_2d.stride(0),
            num_ctas,
            HAS_DU=has_du,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        du_shaped = du_out_2d.reshape(orig_shape)
        gx = du_shaped if need_x else None
        gr = (du_shaped.clone() if need_x else du_shaped) if need_r else None
        dw = partial_dw.sum(dim=0).to(weight.dtype) if need_w else None
        return gx, gr, dw, None


def triton_add_donor_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add + DonorNorm: returns ``(u = x + residual, DonorNorm(u, weight))``."""
    if x.numel() == 0:
        return x + residual, x
    return _TritonAddDonorNormFn.apply(x, residual, weight, eps)


@triton.jit
def _gdn_beta_decay_fwd_kernel(
    b_ptr,
    a_ptr,
    alog_ptr,
    dt_ptr,
    beta_ptr,
    decay_ptr,
    n,
    h_dim,
    stride_b,
    stride_a,
    stride_beta,
    stride_decay,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < h_dim
    mask = (rows[:, None] < n) & col_mask[None, :]

    b = tl.load(b_ptr + rows[:, None] * stride_b + cols[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    a = tl.load(a_ptr + rows[:, None] * stride_a + cols[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    alog = tl.load(alog_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    dt = tl.load(dt_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)

    beta = tl.sigmoid(b)
    x = a + dt[None, :]
    sp = tl.where(x > 20.0, x, tl.where(x < -20.0, tl.exp(x), tl.log(1.0 + tl.exp(x))))
    decay = -tl.exp(alog)[None, :] * sp

    tl.store(beta_ptr + rows[:, None] * stride_beta + cols[None, :], beta, mask=mask)
    tl.store(decay_ptr + rows[:, None] * stride_decay + cols[None, :], decay, mask=mask)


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
    partial_dalog_ptr,
    partial_ddt_ptr,
    n,
    h_dim,
    stride_dbeta,
    stride_ddecay,
    stride_b,
    stride_a,
    stride_db,
    stride_da,
    num_ctas,
    HAS_DBETA: tl.constexpr,
    HAS_DDECAY: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    col_mask = cols < h_dim
    alog = tl.load(alog_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    dt = tl.load(dt_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    exp_alog = tl.exp(alog)

    acc_dalog = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_ddt = tl.zeros([BLOCK_H], dtype=tl.float32)

    tile_idx = pid
    while tile_idx * BLOCK_N < n:
        rows = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rows[:, None] < n) & col_mask[None, :]
        if HAS_DBETA:
            b = tl.load(b_ptr + rows[:, None] * stride_b + cols[None, :], mask=mask, other=0.0).to(
                tl.float32
            )
            dbeta = tl.load(
                dbeta_ptr + rows[:, None] * stride_dbeta + cols[None, :], mask=mask, other=0.0
            ).to(tl.float32)
            sig_b = tl.sigmoid(b)
            db = dbeta * sig_b * (1.0 - sig_b)
            tl.store(db_ptr + rows[:, None] * stride_db + cols[None, :], db, mask=mask)

        if HAS_DDECAY:
            a = tl.load(a_ptr + rows[:, None] * stride_a + cols[None, :], mask=mask, other=0.0).to(
                tl.float32
            )
            ddecay = tl.load(
                ddecay_ptr + rows[:, None] * stride_ddecay + cols[None, :], mask=mask, other=0.0
            ).to(tl.float32)
            x = a + dt[None, :]
            sp = tl.where(x > 20.0, x, tl.where(x < -20.0, tl.exp(x), tl.log(1.0 + tl.exp(x))))
            sig_x = tl.sigmoid(x)
            d_sp = -ddecay * exp_alog[None, :]
            da = tl.where(mask, d_sp * sig_x, 0.0)
            tl.store(da_ptr + rows[:, None] * stride_da + cols[None, :], da, mask=mask)
            acc_ddt += tl.sum(da, axis=0)
            acc_dalog += tl.sum(tl.where(mask, d_sp * sp, 0.0), axis=0)

        tile_idx += num_ctas

    tl.store(partial_dalog_ptr + pid * h_dim + cols, acc_dalog, mask=col_mask)
    tl.store(partial_ddt_ptr + pid * h_dim + cols, acc_ddt, mask=col_mask)


class _TritonGDNBetaDecayFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, b: torch.Tensor, a: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_prefix = b.shape[:-1]
        h_dim = int(b.shape[-1])
        b_2d = b.reshape(-1, h_dim)
        if b_2d.stride(-1) != 1:
            b_2d = b_2d.contiguous()
        a_2d = a.reshape(-1, h_dim)
        if a_2d.stride(-1) != 1:
            a_2d = a_2d.contiguous()
        n = int(b_2d.shape[0])
        beta_2d = torch.empty((n, h_dim), dtype=b.dtype, device=b.device)
        decay_2d = torch.empty((n, h_dim), dtype=torch.float32, device=b.device)
        alog_c = a_log.contiguous()
        dt_c = dt_bias.contiguous()
        block_n = 128
        block_h = triton.next_power_of_2(h_dim)
        grid = (triton.cdiv(n, block_n),)
        _gdn_beta_decay_fwd_kernel[grid](
            b_2d,
            a_2d,
            alog_c,
            dt_c,
            beta_2d,
            decay_2d,
            n,
            h_dim,
            b_2d.stride(0),
            a_2d.stride(0),
            beta_2d.stride(0),
            decay_2d.stride(0),
            BLOCK_N=block_n,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(b_2d, a_2d, alog_c, dt_c)
        ctx.orig_prefix = orig_prefix
        ctx.h_dim = h_dim
        return beta_2d.reshape(*orig_prefix, h_dim), decay_2d.reshape(*orig_prefix, h_dim)

    @staticmethod
    def backward(ctx, grad_beta: torch.Tensor | None, grad_decay: torch.Tensor | None):
        b_2d, a_2d, alog_c, dt_c = ctx.saved_tensors
        n, h_dim = b_2d.shape
        orig_prefix = ctx.orig_prefix
        has_dbeta = grad_beta is not None
        has_ddecay = grad_decay is not None
        if not has_dbeta and not has_ddecay:
            return None, None, None, None

        if has_dbeta:
            dbeta_2d = grad_beta.reshape(n, h_dim)
            if dbeta_2d.stride(-1) != 1:
                dbeta_2d = dbeta_2d.contiguous()
            db_2d = torch.empty_like(b_2d)
        else:
            dbeta_2d = b_2d
            db_2d = b_2d

        if has_ddecay:
            ddecay_2d = grad_decay.reshape(n, h_dim)
            if ddecay_2d.stride(-1) != 1:
                ddecay_2d = ddecay_2d.contiguous()
            da_2d = torch.empty_like(a_2d)
        else:
            ddecay_2d = a_2d
            da_2d = a_2d

        block_n = 128
        block_h = triton.next_power_of_2(h_dim)
        n_tiles = triton.cdiv(n, block_n)
        num_ctas = min(n_tiles, 256)
        partial_dalog = torch.empty((num_ctas, h_dim), dtype=torch.float32, device=b_2d.device)
        partial_ddt = torch.empty((num_ctas, h_dim), dtype=torch.float32, device=b_2d.device)
        _gdn_beta_decay_bwd_kernel[(num_ctas,)](
            dbeta_2d,
            ddecay_2d,
            b_2d,
            a_2d,
            alog_c,
            dt_c,
            db_2d,
            da_2d,
            partial_dalog,
            partial_ddt,
            n,
            h_dim,
            dbeta_2d.stride(0),
            ddecay_2d.stride(0),
            b_2d.stride(0),
            a_2d.stride(0),
            db_2d.stride(0),
            da_2d.stride(0),
            num_ctas,
            HAS_DBETA=has_dbeta,
            HAS_DDECAY=has_ddecay,
            BLOCK_N=block_n,
            BLOCK_H=block_h,
            num_warps=4,
        )
        gb = db_2d.reshape(*orig_prefix, h_dim) if has_dbeta else None
        ga = da_2d.reshape(*orig_prefix, h_dim) if has_ddecay else None
        galog = partial_dalog.sum(dim=0).to(alog_c.dtype) if has_ddecay else None
        gdt = partial_ddt.sum(dim=0).to(dt_c.dtype) if has_ddecay else None
        return gb, ga, galog, gdt


def triton_gdn_beta_decay(
    b: torch.Tensor, a: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GDN beta (BF16 sigmoid) + decay (FP32 -exp(A_log)*softplus(a+dt_bias))."""
    if b.numel() == 0:
        return b.sigmoid(), (-a_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias))
    return _TritonGDNBetaDecayFn.apply(b, a, a_log, dt_bias)


@triton.jit
def _mul_sigmoid_256_fwd_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    stride_xm,
    stride_xh,
    stride_gm,
    stride_gh,
    stride_ym,
    stride_yh,
    BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    x = tl.load(x_ptr + m * stride_xm + h * stride_xh + cols).to(tl.float32)
    g = tl.load(g_ptr + m * stride_gm + h * stride_gh + cols).to(tl.float32)
    y = x * tl.sigmoid(g)
    tl.store(y_ptr + m * stride_ym + h * stride_yh + cols, y)


@triton.jit
def _mul_sigmoid_256_bwd_kernel(
    dy_ptr,
    x_ptr,
    g_ptr,
    dx_ptr,
    dg_ptr,
    stride_dym,
    stride_dyh,
    stride_xm,
    stride_xh,
    stride_gm,
    stride_gh,
    stride_dxm,
    stride_dxh,
    stride_dgm,
    stride_dgh,
    BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    dy = tl.load(dy_ptr + m * stride_dym + h * stride_dyh + cols).to(tl.float32)
    x = tl.load(x_ptr + m * stride_xm + h * stride_xh + cols).to(tl.float32)
    g = tl.load(g_ptr + m * stride_gm + h * stride_gh + cols).to(tl.float32)
    sig = tl.sigmoid(g)
    tl.store(dx_ptr + m * stride_dxm + h * stride_dxh + cols, dy * sig)
    tl.store(dg_ptr + m * stride_dgm + h * stride_dgh + cols, dy * x * sig * (1.0 - sig))


class _TritonMulSigmoid256Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        n_heads, h_dim = int(orig_shape[-2]), int(orig_shape[-1])
        x_3d = x.reshape(-1, n_heads, h_dim)
        if x_3d.stride(-1) != 1:
            x_3d = x_3d.contiguous()
        g_3d = gate.reshape(-1, n_heads, h_dim)
        if g_3d.stride(-1) != 1:
            g_3d = g_3d.contiguous()
        m = int(x_3d.shape[0])
        y_3d = torch.empty((m, n_heads, h_dim), dtype=x.dtype, device=x.device)
        _mul_sigmoid_256_fwd_kernel[(m, n_heads)](
            x_3d,
            g_3d,
            y_3d,
            x_3d.stride(0),
            x_3d.stride(1),
            g_3d.stride(0),
            g_3d.stride(1),
            y_3d.stride(0),
            y_3d.stride(1),
            BLOCK_D=h_dim,
            num_warps=4,
        )
        ctx.save_for_backward(x_3d, g_3d)
        ctx.orig_shape = orig_shape
        return y_3d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_3d, g_3d = ctx.saved_tensors
        m, n_heads, h_dim = x_3d.shape
        dy_3d = grad_out.reshape(m, n_heads, h_dim)
        if dy_3d.stride(-1) != 1:
            dy_3d = dy_3d.contiguous()
        dx_3d = torch.empty((m, n_heads, h_dim), dtype=x_3d.dtype, device=x_3d.device)
        dg_3d = torch.empty((m, n_heads, h_dim), dtype=g_3d.dtype, device=g_3d.device)
        _mul_sigmoid_256_bwd_kernel[(m, n_heads)](
            dy_3d,
            x_3d,
            g_3d,
            dx_3d,
            dg_3d,
            dy_3d.stride(0),
            dy_3d.stride(1),
            x_3d.stride(0),
            x_3d.stride(1),
            g_3d.stride(0),
            g_3d.stride(1),
            dx_3d.stride(0),
            dx_3d.stride(1),
            dg_3d.stride(0),
            dg_3d.stride(1),
            BLOCK_D=h_dim,
            num_warps=4,
        )
        return dx_3d.reshape(ctx.orig_shape), dg_3d.reshape(ctx.orig_shape)


def triton_mul_sigmoid_256(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused ``x * sigmoid(gate)`` handling strided ``gate`` directly on [..., H, 256]."""
    if x.numel() == 0:
        return x * gate.sigmoid()
    return _TritonMulSigmoid256Fn.apply(x, gate)


@triton.jit
def _mix_gate_256_fwd_kernel(
    logits_ptr,
    temp_ptr,
    local_ptr,
    gate_ptr,
    out_ptr,
    stride_lm,
    stride_tm,
    stride_th,
    stride_locm,
    stride_loch,
    stride_gm,
    stride_gh,
    stride_om,
    stride_oh,
    BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    logit = tl.load(logits_ptr + m * stride_lm + h).to(tl.float32)
    eta = 1e-4 + (1.0 - 2e-4) * tl.sigmoid(logit)

    t = tl.load(temp_ptr + m * stride_tm + h * stride_th + cols).to(tl.float32)
    loc = tl.load(local_ptr + m * stride_locm + h * stride_loch + cols).to(tl.float32)
    g = tl.load(gate_ptr + m * stride_gm + h * stride_gh + cols).to(tl.float32)

    mixed = (1.0 - eta) * t + eta * loc
    out = mixed * tl.sigmoid(g)
    tl.store(out_ptr + m * stride_om + h * stride_oh + cols, out)


@triton.jit
def _mix_gate_256_bwd_kernel(
    dout_ptr,
    logits_ptr,
    temp_ptr,
    local_ptr,
    gate_ptr,
    dlogits_ptr,
    dtemp_ptr,
    dlocal_ptr,
    dgate_ptr,
    stride_dom,
    stride_doh,
    stride_lm,
    stride_tm,
    stride_th,
    stride_locm,
    stride_loch,
    stride_gm,
    stride_gh,
    stride_dlm,
    stride_dtm,
    stride_dth,
    stride_dlocm,
    stride_dloch,
    stride_dgm,
    stride_dgh,
    BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    logit = tl.load(logits_ptr + m * stride_lm + h).to(tl.float32)
    sig_l = tl.sigmoid(logit)
    eta = 1e-4 + (1.0 - 2e-4) * sig_l
    deta_dl = (1.0 - 2e-4) * sig_l * (1.0 - sig_l)

    t = tl.load(temp_ptr + m * stride_tm + h * stride_th + cols).to(tl.float32)
    loc = tl.load(local_ptr + m * stride_locm + h * stride_loch + cols).to(tl.float32)
    g = tl.load(gate_ptr + m * stride_gm + h * stride_gh + cols).to(tl.float32)
    dout = tl.load(dout_ptr + m * stride_dom + h * stride_doh + cols).to(tl.float32)

    sig_g = tl.sigmoid(g)
    mixed = (1.0 - eta) * t + eta * loc
    dmixed = dout * sig_g

    tl.store(dgate_ptr + m * stride_dgm + h * stride_dgh + cols, dout * mixed * sig_g * (1.0 - sig_g))
    tl.store(dtemp_ptr + m * stride_dtm + h * stride_dth + cols, dmixed * (1.0 - eta))
    tl.store(dlocal_ptr + m * stride_dlocm + h * stride_dloch + cols, dmixed * eta)
    deta = tl.sum(dmixed * (loc - t), axis=0)
    tl.store(dlogits_ptr + m * stride_dlm + h, deta * deta_dl)


class _TritonMixGate256Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        temporal: torch.Tensor,
        local: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = temporal.shape
        n_heads, h_dim = int(orig_shape[-2]), int(orig_shape[-1])
        l_2d = logits.reshape(-1, n_heads)
        if l_2d.stride(-1) != 1:
            l_2d = l_2d.contiguous()
        t_3d = temporal.reshape(-1, n_heads, h_dim)
        if t_3d.stride(-1) != 1:
            t_3d = t_3d.contiguous()
        loc_3d = local.reshape(-1, n_heads, h_dim)
        if loc_3d.stride(-1) != 1:
            loc_3d = loc_3d.contiguous()
        g_3d = gate.reshape(-1, n_heads, h_dim)
        if g_3d.stride(-1) != 1:
            g_3d = g_3d.contiguous()
        m = int(t_3d.shape[0])
        out_3d = torch.empty((m, n_heads, h_dim), dtype=temporal.dtype, device=temporal.device)
        _mix_gate_256_fwd_kernel[(m, n_heads)](
            l_2d,
            t_3d,
            loc_3d,
            g_3d,
            out_3d,
            l_2d.stride(0),
            t_3d.stride(0),
            t_3d.stride(1),
            loc_3d.stride(0),
            loc_3d.stride(1),
            g_3d.stride(0),
            g_3d.stride(1),
            out_3d.stride(0),
            out_3d.stride(1),
            BLOCK_D=h_dim,
            num_warps=4,
        )
        ctx.save_for_backward(l_2d, t_3d, loc_3d, g_3d)
        ctx.logits_shape = logits.shape
        ctx.orig_shape = orig_shape
        ctx.gate_shape = gate.shape
        return out_3d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        l_2d, t_3d, loc_3d, g_3d = ctx.saved_tensors
        m, n_heads, h_dim = t_3d.shape
        do_3d = grad_out.reshape(m, n_heads, h_dim)
        if do_3d.stride(-1) != 1:
            do_3d = do_3d.contiguous()
        dl_2d = torch.empty((m, n_heads), dtype=l_2d.dtype, device=l_2d.device)
        dt_3d = torch.empty((m, n_heads, h_dim), dtype=t_3d.dtype, device=t_3d.device)
        dloc_3d = torch.empty((m, n_heads, h_dim), dtype=loc_3d.dtype, device=loc_3d.device)
        dg_3d = torch.empty((m, n_heads, h_dim), dtype=g_3d.dtype, device=g_3d.device)
        _mix_gate_256_bwd_kernel[(m, n_heads)](
            do_3d,
            l_2d,
            t_3d,
            loc_3d,
            g_3d,
            dl_2d,
            dt_3d,
            dloc_3d,
            dg_3d,
            do_3d.stride(0),
            do_3d.stride(1),
            l_2d.stride(0),
            t_3d.stride(0),
            t_3d.stride(1),
            loc_3d.stride(0),
            loc_3d.stride(1),
            g_3d.stride(0),
            g_3d.stride(1),
            dl_2d.stride(0),
            dt_3d.stride(0),
            dt_3d.stride(1),
            dloc_3d.stride(0),
            dloc_3d.stride(1),
            dg_3d.stride(0),
            dg_3d.stride(1),
            BLOCK_D=h_dim,
            num_warps=4,
        )
        return (
            dl_2d.reshape(ctx.logits_shape),
            dt_3d.reshape(ctx.orig_shape),
            dloc_3d.reshape(ctx.orig_shape),
            dg_3d.reshape(ctx.gate_shape),
        )


def triton_mix_gate_256(
    logits: torch.Tensor,
    temporal: torch.Tensor,
    local: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Fused Controller head mix + output sigmoid gate on [..., 8, 256]."""
    if temporal.numel() == 0:
        return temporal.new_empty(temporal.shape)
    return _TritonMixGate256Fn.apply(logits, temporal, local, gate)


@triton.jit
def _local_gqa_4slot_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    probs_ptr,
    stride_qm,
    stride_qh,
    stride_km,
    stride_ks,
    stride_kh,
    stride_vm,
    stride_vs,
    stride_vh,
    stride_om,
    stride_oh,
    stride_pm,
    stride_ph,
    BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    kvh = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)

    k_base = k_ptr + m * stride_km + kvh * stride_kh
    v_base = v_ptr + m * stride_vm + kvh * stride_vh
    k0 = tl.load(k_base + 0 * stride_ks + cols).to(tl.float32)
    k1 = tl.load(k_base + 1 * stride_ks + cols).to(tl.float32)
    k2 = tl.load(k_base + 2 * stride_ks + cols).to(tl.float32)
    k3 = tl.load(k_base + 3 * stride_ks + cols).to(tl.float32)
    v0 = tl.load(v_base + 0 * stride_vs + cols).to(tl.float32)
    v1 = tl.load(v_base + 1 * stride_vs + cols).to(tl.float32)
    v2 = tl.load(v_base + 2 * stride_vs + cols).to(tl.float32)
    v3 = tl.load(v_base + 3 * stride_vs + cols).to(tl.float32)

    q_base = q_ptr + m * stride_qm + (kvh * 4) * stride_qh
    o_base = out_ptr + m * stride_om + (kvh * 4) * stride_oh
    p_base = probs_ptr + m * stride_pm + (kvh * 4) * stride_ph

    for i in tl.static_range(4):
        qi = tl.load(q_base + i * stride_qh + cols).to(tl.float32)
        s0 = tl.sum(qi * k0, axis=0) * 0.0625
        s1 = tl.sum(qi * k1, axis=0) * 0.0625
        s2 = tl.sum(qi * k2, axis=0) * 0.0625
        s3 = tl.sum(qi * k3, axis=0) * 0.0625
        sm = tl.maximum(tl.maximum(s0, s1), tl.maximum(s2, s3))
        e0 = tl.exp(s0 - sm)
        e1 = tl.exp(s1 - sm)
        e2 = tl.exp(s2 - sm)
        e3 = tl.exp(s3 - sm)
        inv_s = 1.0 / (e0 + e1 + e2 + e3)
        p0 = e0 * inv_s
        p1 = e1 * inv_s
        p2 = e2 * inv_s
        p3 = e3 * inv_s
        oi = p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3
        tl.store(o_base + i * stride_oh + cols, oi)
        pi_ptr = p_base + i * stride_ph
        tl.store(pi_ptr + 0, p0)
        tl.store(pi_ptr + 1, p1)
        tl.store(pi_ptr + 2, p2)
        tl.store(pi_ptr + 3, p3)


@triton.jit
def _local_gqa_4slot_bwd_kernel(
    do_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    probs_ptr,
    dq_ptr,
    dk_ptr,
    dv_ptr,
    stride_dom,
    stride_doh,
    stride_qm,
    stride_qh,
    stride_km,
    stride_ks,
    stride_kh,
    stride_vm,
    stride_vs,
    stride_vh,
    stride_pm,
    stride_ph,
    stride_dqm,
    stride_dqh,
    stride_dkm,
    stride_dks,
    stride_dkh,
    stride_dvm,
    stride_dvs,
    stride_dvh,
    BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    kvh = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)

    k_base = k_ptr + m * stride_km + kvh * stride_kh
    v_base = v_ptr + m * stride_vm + kvh * stride_vh
    k0 = tl.load(k_base + 0 * stride_ks + cols).to(tl.float32)
    k1 = tl.load(k_base + 1 * stride_ks + cols).to(tl.float32)
    k2 = tl.load(k_base + 2 * stride_ks + cols).to(tl.float32)
    k3 = tl.load(k_base + 3 * stride_ks + cols).to(tl.float32)
    v0 = tl.load(v_base + 0 * stride_vs + cols).to(tl.float32)
    v1 = tl.load(v_base + 1 * stride_vs + cols).to(tl.float32)
    v2 = tl.load(v_base + 2 * stride_vs + cols).to(tl.float32)
    v3 = tl.load(v_base + 3 * stride_vs + cols).to(tl.float32)

    dk0 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dk1 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dk2 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dk3 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dv0 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dv1 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dv2 = tl.zeros([BLOCK_D], dtype=tl.float32)
    dv3 = tl.zeros([BLOCK_D], dtype=tl.float32)

    q_base = q_ptr + m * stride_qm + (kvh * 4) * stride_qh
    do_base = do_ptr + m * stride_dom + (kvh * 4) * stride_doh
    dq_base = dq_ptr + m * stride_dqm + (kvh * 4) * stride_dqh
    p_base = probs_ptr + m * stride_pm + (kvh * 4) * stride_ph

    for i in tl.static_range(4):
        qi = tl.load(q_base + i * stride_qh + cols).to(tl.float32)
        doi = tl.load(do_base + i * stride_doh + cols).to(tl.float32)
        pi_ptr = p_base + i * stride_ph
        p0 = tl.load(pi_ptr + 0)
        p1 = tl.load(pi_ptr + 1)
        p2 = tl.load(pi_ptr + 2)
        p3 = tl.load(pi_ptr + 3)

        dv0 += p0 * doi
        dv1 += p1 * doi
        dv2 += p2 * doi
        dv3 += p3 * doi

        dp0 = tl.sum(doi * v0, axis=0)
        dp1 = tl.sum(doi * v1, axis=0)
        dp2 = tl.sum(doi * v2, axis=0)
        dp3 = tl.sum(doi * v3, axis=0)
        dot_dp = p0 * dp0 + p1 * dp1 + p2 * dp2 + p3 * dp3
        ds0 = p0 * (dp0 - dot_dp) * 0.0625
        ds1 = p1 * (dp1 - dot_dp) * 0.0625
        ds2 = p2 * (dp2 - dot_dp) * 0.0625
        ds3 = p3 * (dp3 - dot_dp) * 0.0625

        dqi = ds0 * k0 + ds1 * k1 + ds2 * k2 + ds3 * k3
        tl.store(dq_base + i * stride_dqh + cols, dqi)
        dk0 += ds0 * qi
        dk1 += ds1 * qi
        dk2 += ds2 * qi
        dk3 += ds3 * qi

    dk_base = dk_ptr + m * stride_dkm + kvh * stride_dkh
    dv_base = dv_ptr + m * stride_dvm + kvh * stride_dvh
    tl.store(dk_base + 0 * stride_dks + cols, dk0)
    tl.store(dk_base + 1 * stride_dks + cols, dk1)
    tl.store(dk_base + 2 * stride_dks + cols, dk2)
    tl.store(dk_base + 3 * stride_dks + cols, dk3)
    tl.store(dv_base + 0 * stride_dvs + cols, dv0)
    tl.store(dv_base + 1 * stride_dvs + cols, dv1)
    tl.store(dv_base + 2 * stride_dvs + cols, dv2)
    tl.store(dv_base + 3 * stride_dvs + cols, dv3)


class _TritonLocalGQA4SlotFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        m = int(k.shape[0])
        q_3d = q.reshape(m, 8, 256)
        if q_3d.stride(-1) != 1:
            q_3d = q_3d.contiguous()
        k_4d = k if k.stride(-1) == 1 else k.contiguous()
        v_4d = v if v.stride(-1) == 1 else v.contiguous()
        out = torch.empty((m, 8, 256), dtype=q.dtype, device=q.device)
        probs = torch.empty((m, 8, 4), dtype=torch.float32, device=q.device)
        _local_gqa_4slot_fwd_kernel[(m, 2)](
            q_3d,
            k_4d,
            v_4d,
            out,
            probs,
            q_3d.stride(0),
            q_3d.stride(1),
            k_4d.stride(0),
            k_4d.stride(1),
            k_4d.stride(2),
            v_4d.stride(0),
            v_4d.stride(1),
            v_4d.stride(2),
            out.stride(0),
            out.stride(1),
            probs.stride(0),
            probs.stride(1),
            BLOCK_D=256,
            num_warps=4,
        )
        ctx.save_for_backward(q_3d, k_4d, v_4d, probs)
        ctx.q_shape = q.shape
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_3d, k_4d, v_4d, probs = ctx.saved_tensors
        m = int(k_4d.shape[0])
        do_3d = grad_out.reshape(m, 8, 256)
        if do_3d.stride(-1) != 1:
            do_3d = do_3d.contiguous()
        dq = torch.empty((m, 8, 256), dtype=q_3d.dtype, device=q_3d.device)
        dk = torch.empty((m, 4, 2, 256), dtype=k_4d.dtype, device=k_4d.device)
        dv = torch.empty((m, 4, 2, 256), dtype=v_4d.dtype, device=v_4d.device)
        _local_gqa_4slot_bwd_kernel[(m, 2)](
            do_3d,
            q_3d,
            k_4d,
            v_4d,
            probs,
            dq,
            dk,
            dv,
            do_3d.stride(0),
            do_3d.stride(1),
            q_3d.stride(0),
            q_3d.stride(1),
            k_4d.stride(0),
            k_4d.stride(1),
            k_4d.stride(2),
            v_4d.stride(0),
            v_4d.stride(1),
            v_4d.stride(2),
            probs.stride(0),
            probs.stride(1),
            dq.stride(0),
            dq.stride(1),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            dv.stride(0),
            dv.stride(1),
            dv.stride(2),
            BLOCK_D=256,
            num_warps=4,
        )
        return dq.reshape(ctx.q_shape), dk, dv


def triton_local_gqa_4slot(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Fused FP32 4-slot local GQA attention: q[M, 8, (1,) 256], kv[M, 4, 2, 256] -> [M, 8, 256]."""
    m = int(k.shape[0])
    if m == 0:
        return q.new_empty((0, 8, 256))
    return _TritonLocalGQA4SlotFn.apply(q, k, v)


@triton.jit
def _mem_prefix_fwd_pass1_kernel(
    beta_ptr,
    pay_ptr,
    is_start_u8_ptr,
    a_sub_ptr,
    b_sub_ptr,
    n,
    d,
    stride_b0,
    stride_b1,
    stride_p0,
    stride_a0,
    stride_a1,
    stride_bs0,
    stride_bs1,
    SUB_CHUNK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    db = tl.program_id(2).to(tl.int64)
    cols = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = cols < d

    t = c * SUB_CHUNK
    t1 = tl.minimum(t + SUB_CHUNK, n)
    a_acc = tl.full((), 1.0, dtype=tl.float32)
    b_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    while t < t1:
        is_s = tl.load(is_start_u8_ptr + t) != 0
        bt = tl.load(beta_ptr + t * stride_b0 + s * stride_b1).to(tl.float32)
        pay = tl.load(pay_ptr + t * stride_p0 + cols, mask=mask_d, other=0.0).to(tl.float32)
        a_t = tl.where(is_s, 0.0, 1.0 - bt)
        a_acc = a_t * a_acc
        b_acc = a_t * b_acc + bt * pay
        t += 1

    if db == 0:
        tl.store(a_sub_ptr + c * stride_a0 + s * stride_a1, a_acc)
    tl.store(b_sub_ptr + c * stride_bs0 + s * stride_bs1 + cols, b_acc, mask=mask_d)


@triton.jit
def _mem_prefix_fwd_carry_kernel(
    a_sub_ptr,
    b_sub_ptr,
    carry_in_ptr,
    sub_carries_ptr,
    carry_out_ptr,
    n_chunks,
    d,
    stride_a0,
    stride_a1,
    stride_bs0,
    stride_bs1,
    stride_ci0,
    stride_sc0,
    stride_sc1,
    stride_co0,
    BLOCK_D: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    db = tl.program_id(1).to(tl.int64)
    cols = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = cols < d

    state = tl.load(carry_in_ptr + s * stride_ci0 + cols, mask=mask_d, other=0.0).to(tl.float32)
    c = tl.full((), 0, dtype=tl.int64)
    while c < n_chunks:
        tl.store(sub_carries_ptr + c * stride_sc0 + s * stride_sc1 + cols, state, mask=mask_d)
        a_c = tl.load(a_sub_ptr + c * stride_a0 + s * stride_a1).to(tl.float32)
        b_c = tl.load(b_sub_ptr + c * stride_bs0 + s * stride_bs1 + cols, mask=mask_d, other=0.0).to(
            tl.float32
        )
        state = a_c * state + b_c
        c += 1
    tl.store(carry_out_ptr + s * stride_co0 + cols, state, mask=mask_d)


@triton.jit
def _mem_prefix_fwd_pass2_kernel(
    beta_ptr,
    pay_ptr,
    is_start_u8_ptr,
    sub_carries_ptr,
    prefix_ptr,
    n,
    d,
    stride_b0,
    stride_b1,
    stride_p0,
    stride_sc0,
    stride_sc1,
    stride_pre0,
    stride_pre1,
    SUB_CHUNK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    db = tl.program_id(2).to(tl.int64)
    cols = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = cols < d

    t = c * SUB_CHUNK
    t1 = tl.minimum(t + SUB_CHUNK, n)
    state = tl.load(
        sub_carries_ptr + c * stride_sc0 + s * stride_sc1 + cols, mask=mask_d, other=0.0
    ).to(tl.float32)

    while t < t1:
        is_s = tl.load(is_start_u8_ptr + t) != 0
        p_t = tl.where(is_s, 0.0, state)
        tl.store(prefix_ptr + t * stride_pre0 + s * stride_pre1 + cols, p_t, mask=mask_d)
        bt = tl.load(beta_ptr + t * stride_b0 + s * stride_b1).to(tl.float32)
        pay = tl.load(pay_ptr + t * stride_p0 + cols, mask=mask_d, other=0.0).to(tl.float32)
        state = (1.0 - bt) * p_t + bt * pay
        t += 1


@triton.jit
def _mem_prefix_bwd_pass1_kernel(
    beta_ext_ptr,
    is_start_ext_u8_ptr,
    gs_ptr,
    a_rev_ptr,
    g_rev_ptr,
    n,
    l_next,
    d,
    stride_b0,
    stride_b1,
    stride_gs0,
    stride_gs1,
    stride_ar0,
    stride_ar1,
    stride_gr0,
    stride_gr1,
    SUB_CHUNK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    db = tl.program_id(2).to(tl.int64)
    cols = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = cols < d

    t0 = c * SUB_CHUNK
    t = tl.minimum(t0 + SUB_CHUNK, n) - 1
    a_acc = tl.full((), 1.0, dtype=tl.float32)
    g_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    while t >= t0:
        in_next = t < l_next
        raw_ns = tl.load(is_start_ext_u8_ptr + t, mask=in_next, other=1)
        not_ns = in_next & (raw_ns == 0)
        bt_next = tl.load(
            beta_ext_ptr + (t + 1) * stride_b0 + s * stride_b1, mask=not_ns, other=0.0
        ).to(tl.float32)
        a_rev = tl.where(not_ns, 1.0 - bt_next, 0.0)
        g_val = tl.load(
            gs_ptr + t * stride_gs0 + s * stride_gs1 + cols,
            mask=mask_d & not_ns,
            other=0.0,
        ).to(tl.float32)
        a_acc = a_rev * a_acc
        g_acc = a_rev * g_acc + g_val
        t -= 1

    if db == 0:
        tl.store(a_rev_ptr + c * stride_ar0 + s * stride_ar1, a_acc)
    tl.store(g_rev_ptr + c * stride_gr0 + s * stride_gr1 + cols, g_acc, mask=mask_d)


@triton.jit
def _mem_prefix_bwd_carry_kernel(
    a_rev_ptr,
    g_rev_ptr,
    carry_rev_in_ptr,
    sub_rev_carries_ptr,
    carry_rev_out_ptr,
    n_chunks,
    d,
    stride_ar0,
    stride_ar1,
    stride_gr0,
    stride_gr1,
    stride_ci0,
    stride_sc0,
    stride_sc1,
    stride_co0,
    BLOCK_D: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    db = tl.program_id(1).to(tl.int64)
    cols = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = cols < d

    state = tl.load(carry_rev_in_ptr + s * stride_ci0 + cols, mask=mask_d, other=0.0).to(tl.float32)
    c = tl.full((), 0, dtype=tl.int64) + n_chunks - 1
    while c >= 0:
        tl.store(sub_rev_carries_ptr + c * stride_sc0 + s * stride_sc1 + cols, state, mask=mask_d)
        a_c = tl.load(a_rev_ptr + c * stride_ar0 + s * stride_ar1).to(tl.float32)
        g_c = tl.load(g_rev_ptr + c * stride_gr0 + s * stride_gr1 + cols, mask=mask_d, other=0.0).to(
            tl.float32
        )
        state = a_c * state + g_c
        c -= 1
    tl.store(carry_rev_out_ptr + s * stride_co0 + cols, state, mask=mask_d)


@triton.jit
def _mem_prefix_bwd_pass2_s2_kernel(
    beta_ext_ptr,
    pay_ptr,
    prefix_ptr,
    is_start_ext_u8_ptr,
    gs_ptr,
    sub_rev_carries_ptr,
    grad_pay_ptr,
    partial_dbeta_ptr,
    n,
    l_next,
    d,
    stride_b0,
    stride_b1,
    stride_p0,
    stride_pre0,
    stride_pre1,
    stride_gs0,
    stride_gs1,
    stride_sc0,
    stride_sc1,
    stride_gp0,
    stride_pdb0,
    stride_pdb1,
    SUB_CHUNK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64)
    db = tl.program_id(1).to(tl.int64)
    cols = db * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = cols < d

    t0 = c * SUB_CHUNK
    t = tl.minimum(t0 + SUB_CHUNK, n) - 1

    lam0 = tl.load(
        sub_rev_carries_ptr + c * stride_sc0 + 0 * stride_sc1 + cols, mask=mask_d, other=0.0
    ).to(tl.float32)
    lam1 = tl.load(
        sub_rev_carries_ptr + c * stride_sc0 + 1 * stride_sc1 + cols, mask=mask_d, other=0.0
    ).to(tl.float32)

    while t >= t0:
        in_next = t < l_next
        raw_ns = tl.load(is_start_ext_u8_ptr + t, mask=in_next, other=1)
        not_ns = in_next & (raw_ns == 0)

        bt0_n = tl.load(
            beta_ext_ptr + (t + 1) * stride_b0 + 0 * stride_b1, mask=not_ns, other=0.0
        ).to(tl.float32)
        bt1_n = tl.load(
            beta_ext_ptr + (t + 1) * stride_b0 + 1 * stride_b1, mask=not_ns, other=0.0
        ).to(tl.float32)
        a0 = tl.where(not_ns, 1.0 - bt0_n, 0.0)
        a1 = tl.where(not_ns, 1.0 - bt1_n, 0.0)

        g0 = tl.load(
            gs_ptr + t * stride_gs0 + 0 * stride_gs1 + cols, mask=mask_d & not_ns, other=0.0
        ).to(tl.float32)
        g1 = tl.load(
            gs_ptr + t * stride_gs0 + 1 * stride_gs1 + cols, mask=mask_d & not_ns, other=0.0
        ).to(tl.float32)

        lam0 = a0 * lam0 + g0
        lam1 = a1 * lam1 + g1

        bt0 = tl.load(beta_ext_ptr + t * stride_b0 + 0 * stride_b1).to(tl.float32)
        bt1 = tl.load(beta_ext_ptr + t * stride_b0 + 1 * stride_b1).to(tl.float32)
        pay = tl.load(pay_ptr + t * stride_p0 + cols, mask=mask_d, other=0.0).to(tl.float32)
        p0 = tl.load(
            prefix_ptr + t * stride_pre0 + 0 * stride_pre1 + cols, mask=mask_d, other=0.0
        ).to(tl.float32)
        p1 = tl.load(
            prefix_ptr + t * stride_pre0 + 1 * stride_pre1 + cols, mask=mask_d, other=0.0
        ).to(tl.float32)

        tl.store(grad_pay_ptr + t * stride_gp0 + cols, lam0 * bt0 + lam1 * bt1, mask=mask_d)
        db0 = tl.sum(tl.where(mask_d, lam0 * (pay - p0), 0.0), axis=0)
        db1 = tl.sum(tl.where(mask_d, lam1 * (pay - p1), 0.0), axis=0)
        tl.store(partial_dbeta_ptr + t * stride_pdb0 + 0 * stride_pdb1 + db, db0)
        tl.store(partial_dbeta_ptr + t * stride_pdb0 + 1 * stride_pdb1 + db, db1)
        t -= 1


def triton_memory_prefix_chunk_fwd(
    beta_c: torch.Tensor,
    pay_c: torch.Tensor,
    is_start_c: torch.Tensor,
    carry_in: torch.Tensor,
    *,
    prefix_out: torch.Tensor | None = None,
    sub_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2-pass deterministic parallel FP32 Triton exclusive prefix scan for a chunk `[L, S, D]`."""
    n = int(beta_c.shape[0])
    s_dim = int(beta_c.shape[1])
    d_dim = int(pay_c.shape[1])
    if n == 0:
        out = (
            prefix_out[:0]
            if prefix_out is not None
            else pay_c.new_empty((0, s_dim, d_dim))
        )
        return out, carry_in.clone()

    beta_f = beta_c.contiguous()
    pay_f = pay_c.contiguous()
    is_u8 = is_start_c.to(torch.uint8).contiguous()
    carry_f = carry_in.contiguous()
    prefix = (
        prefix_out
        if prefix_out is not None
        else torch.empty((n, s_dim, d_dim), dtype=torch.float32, device=pay_c.device)
    )
    carry_out = torch.empty((s_dim, d_dim), dtype=torch.float32, device=pay_c.device)

    block_d = 64
    n_dblocks = triton.cdiv(d_dim, block_d)
    n_chunks = triton.cdiv(n, sub_chunk)

    a_sub = torch.empty((n_chunks, s_dim), dtype=torch.float32, device=pay_c.device)
    b_sub = torch.empty((n_chunks, s_dim, d_dim), dtype=torch.float32, device=pay_c.device)
    sub_carries = torch.empty((n_chunks, s_dim, d_dim), dtype=torch.float32, device=pay_c.device)

    _mem_prefix_fwd_pass1_kernel[(n_chunks, s_dim, n_dblocks)](
        beta_f,
        pay_f,
        is_u8,
        a_sub,
        b_sub,
        n,
        d_dim,
        beta_f.stride(0),
        beta_f.stride(1),
        pay_f.stride(0),
        a_sub.stride(0),
        a_sub.stride(1),
        b_sub.stride(0),
        b_sub.stride(1),
        SUB_CHUNK=sub_chunk,
        BLOCK_D=block_d,
        num_warps=4,
    )
    _mem_prefix_fwd_carry_kernel[(s_dim, n_dblocks)](
        a_sub,
        b_sub,
        carry_f,
        sub_carries,
        carry_out,
        n_chunks,
        d_dim,
        a_sub.stride(0),
        a_sub.stride(1),
        b_sub.stride(0),
        b_sub.stride(1),
        carry_f.stride(0),
        sub_carries.stride(0),
        sub_carries.stride(1),
        carry_out.stride(0),
        BLOCK_D=block_d,
        num_warps=4,
    )
    _mem_prefix_fwd_pass2_kernel[(n_chunks, s_dim, n_dblocks)](
        beta_f,
        pay_f,
        is_u8,
        sub_carries,
        prefix,
        n,
        d_dim,
        beta_f.stride(0),
        beta_f.stride(1),
        pay_f.stride(0),
        sub_carries.stride(0),
        sub_carries.stride(1),
        prefix.stride(0),
        prefix.stride(1),
        SUB_CHUNK=sub_chunk,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return prefix, carry_out


def triton_memory_prefix_chunk_bwd(
    beta_ext: torch.Tensor,
    pay_c: torch.Tensor,
    prefix_c: torch.Tensor,
    is_start_ext: torch.Tensor,
    gs_c: torch.Tensor,
    carry_rev_in: torch.Tensor,
    *,
    sub_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-pass deterministic parallel FP32 Triton reverse-adjoint backward for `[L, 2, D]`."""
    n = int(pay_c.shape[0])
    s_dim = int(beta_ext.shape[1])
    d_dim = int(pay_c.shape[1])
    if s_dim != 2:
        raise ValueError(f"triton_memory_prefix_chunk_bwd expects S=2 slots, got {s_dim}")
    if n == 0:
        return (
            pay_c.new_empty((0, s_dim)),
            pay_c.new_empty((0, d_dim)),
            carry_rev_in.clone(),
        )

    beta_f = beta_ext.contiguous()
    pay_f = pay_c.contiguous()
    pre_f = prefix_c.contiguous()
    is_ext_u8 = is_start_ext.to(torch.uint8).contiguous()
    l_next = int(is_ext_u8.shape[0])
    gs_f = gs_c.contiguous()
    carry_f = carry_rev_in.contiguous()

    block_d = 64
    n_dblocks = triton.cdiv(d_dim, block_d)
    n_chunks = triton.cdiv(n, sub_chunk)

    a_rev = torch.empty((n_chunks, s_dim), dtype=torch.float32, device=pay_c.device)
    g_rev = torch.empty((n_chunks, s_dim, d_dim), dtype=torch.float32, device=pay_c.device)
    sub_rev_carries = torch.empty((n_chunks, s_dim, d_dim), dtype=torch.float32, device=pay_c.device)
    carry_rev_out = torch.empty((s_dim, d_dim), dtype=torch.float32, device=pay_c.device)
    grad_pay = torch.empty((n, d_dim), dtype=torch.float32, device=pay_c.device)
    partial_dbeta = torch.empty((n, s_dim, n_dblocks), dtype=torch.float32, device=pay_c.device)

    _mem_prefix_bwd_pass1_kernel[(n_chunks, s_dim, n_dblocks)](
        beta_f,
        is_ext_u8,
        gs_f,
        a_rev,
        g_rev,
        n,
        l_next,
        d_dim,
        beta_f.stride(0),
        beta_f.stride(1),
        gs_f.stride(0),
        gs_f.stride(1),
        a_rev.stride(0),
        a_rev.stride(1),
        g_rev.stride(0),
        g_rev.stride(1),
        SUB_CHUNK=sub_chunk,
        BLOCK_D=block_d,
        num_warps=4,
    )
    _mem_prefix_bwd_carry_kernel[(s_dim, n_dblocks)](
        a_rev,
        g_rev,
        carry_f,
        sub_rev_carries,
        carry_rev_out,
        n_chunks,
        d_dim,
        a_rev.stride(0),
        a_rev.stride(1),
        g_rev.stride(0),
        g_rev.stride(1),
        carry_f.stride(0),
        sub_rev_carries.stride(0),
        sub_rev_carries.stride(1),
        carry_rev_out.stride(0),
        BLOCK_D=block_d,
        num_warps=4,
    )
    _mem_prefix_bwd_pass2_s2_kernel[(n_chunks, n_dblocks)](
        beta_f,
        pay_f,
        pre_f,
        is_ext_u8,
        gs_f,
        sub_rev_carries,
        grad_pay,
        partial_dbeta,
        n,
        l_next,
        d_dim,
        beta_f.stride(0),
        beta_f.stride(1),
        pay_f.stride(0),
        pre_f.stride(0),
        pre_f.stride(1),
        gs_f.stride(0),
        gs_f.stride(1),
        sub_rev_carries.stride(0),
        sub_rev_carries.stride(1),
        grad_pay.stride(0),
        partial_dbeta.stride(0),
        partial_dbeta.stride(1),
        SUB_CHUNK=sub_chunk,
        BLOCK_D=block_d,
        num_warps=4,
    )
    grad_beta = partial_dbeta.sum(dim=-1)
    return grad_beta, grad_pay, carry_rev_out


# ============================================================================
# Variable-Slot LocalGQA (S = 4..16) & Fused Controller Kernels
# ============================================================================


@triton.jit
def _local_gqa_varslot_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    probs_ptr,
    stride_qm,
    stride_qh,
    stride_km,
    stride_ks,
    stride_kh,
    stride_vm,
    stride_vs,
    stride_vh,
    stride_om,
    stride_oh,
    stride_pm,
    stride_ph,
    NUM_SLOTS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    kvh = tl.program_id(1).to(tl.int64)
    slots = tl.arange(0, BLOCK_S)
    cols = tl.arange(0, BLOCK_D)
    slot_mask = slots < NUM_SLOTS

    k_base = k_ptr + m * stride_km + kvh * stride_kh
    v_base = v_ptr + m * stride_vm + kvh * stride_vh
    k_tile = tl.load(
        k_base + slots[:, None] * stride_ks + cols[None, :],
        mask=slot_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    v_tile = tl.load(
        v_base + slots[:, None] * stride_vs + cols[None, :],
        mask=slot_mask[:, None],
        other=0.0,
    ).to(tl.float32)

    q_base = q_ptr + m * stride_qm + (kvh * 4) * stride_qh
    o_base = out_ptr + m * stride_om + (kvh * 4) * stride_oh
    p_base = probs_ptr + m * stride_pm + (kvh * 4) * stride_ph

    for i in tl.static_range(4):
        qi = tl.load(q_base + i * stride_qh + cols).to(tl.float32)
        scores = tl.sum(k_tile * qi[None, :], axis=1) * 0.0625
        scores = tl.where(slot_mask, scores, -float("inf"))
        sm = tl.max(scores, axis=0)
        exps = tl.where(slot_mask, tl.exp(scores - sm), 0.0)
        probs = exps / tl.sum(exps, axis=0)
        oi = tl.sum(probs[:, None] * v_tile, axis=0)
        tl.store(o_base + i * stride_oh + cols, oi)
        tl.store(p_base + i * stride_ph + slots, probs, mask=slot_mask)


@triton.jit
def _local_gqa_varslot_bwd_kernel(
    do_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    probs_ptr,
    dq_ptr,
    dk_ptr,
    dv_ptr,
    stride_dom,
    stride_doh,
    stride_qm,
    stride_qh,
    stride_km,
    stride_ks,
    stride_kh,
    stride_vm,
    stride_vs,
    stride_vh,
    stride_pm,
    stride_ph,
    stride_dqm,
    stride_dqh,
    stride_dkm,
    stride_dks,
    stride_dkh,
    stride_dvm,
    stride_dvs,
    stride_dvh,
    NUM_SLOTS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    kvh = tl.program_id(1).to(tl.int64)
    slots = tl.arange(0, BLOCK_S)
    cols = tl.arange(0, BLOCK_D)
    slot_mask = slots < NUM_SLOTS

    k_base = k_ptr + m * stride_km + kvh * stride_kh
    v_base = v_ptr + m * stride_vm + kvh * stride_vh
    k_tile = tl.load(
        k_base + slots[:, None] * stride_ks + cols[None, :],
        mask=slot_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    v_tile = tl.load(
        v_base + slots[:, None] * stride_vs + cols[None, :],
        mask=slot_mask[:, None],
        other=0.0,
    ).to(tl.float32)

    dk_tile = tl.zeros([BLOCK_S, BLOCK_D], dtype=tl.float32)
    dv_tile = tl.zeros([BLOCK_S, BLOCK_D], dtype=tl.float32)

    q_base = q_ptr + m * stride_qm + (kvh * 4) * stride_qh
    do_base = do_ptr + m * stride_dom + (kvh * 4) * stride_doh
    dq_base = dq_ptr + m * stride_dqm + (kvh * 4) * stride_dqh
    p_base = probs_ptr + m * stride_pm + (kvh * 4) * stride_ph

    for i in tl.static_range(4):
        qi = tl.load(q_base + i * stride_qh + cols).to(tl.float32)
        doi = tl.load(do_base + i * stride_doh + cols).to(tl.float32)
        pi = tl.load(p_base + i * stride_ph + slots, mask=slot_mask, other=0.0).to(tl.float32)

        dv_tile += pi[:, None] * doi[None, :]
        dpi = tl.sum(v_tile * doi[None, :], axis=1)
        dot_dp = tl.sum(pi * dpi, axis=0)
        dsi = pi * (dpi - dot_dp) * 0.0625

        dqi = tl.sum(dsi[:, None] * k_tile, axis=0)
        tl.store(dq_base + i * stride_dqh + cols, dqi)
        dk_tile += dsi[:, None] * qi[None, :]

    dk_base = dk_ptr + m * stride_dkm + kvh * stride_dkh
    dv_base = dv_ptr + m * stride_dvm + kvh * stride_dvh
    tl.store(
        dk_base + slots[:, None] * stride_dks + cols[None, :],
        dk_tile,
        mask=slot_mask[:, None],
    )
    tl.store(
        dv_base + slots[:, None] * stride_dvs + cols[None, :],
        dv_tile,
        mask=slot_mask[:, None],
    )


class _TritonLocalGQAVarSlotFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        m = int(k.shape[0])
        num_slots = int(k.shape[1])
        block_s = triton.next_power_of_2(num_slots)
        q_3d = q.reshape(m, 8, 256)
        if q_3d.stride(-1) != 1:
            q_3d = q_3d.contiguous()
        k_4d = k if k.stride(-1) == 1 else k.contiguous()
        v_4d = v if v.stride(-1) == 1 else v.contiguous()
        out = torch.empty((m, 8, 256), dtype=q.dtype, device=q.device)
        probs = torch.empty((m, 8, num_slots), dtype=torch.float32, device=q.device)
        _local_gqa_varslot_fwd_kernel[(m, 2)](
            q_3d,
            k_4d,
            v_4d,
            out,
            probs,
            q_3d.stride(0),
            q_3d.stride(1),
            k_4d.stride(0),
            k_4d.stride(1),
            k_4d.stride(2),
            v_4d.stride(0),
            v_4d.stride(1),
            v_4d.stride(2),
            out.stride(0),
            out.stride(1),
            probs.stride(0),
            probs.stride(1),
            NUM_SLOTS=num_slots,
            BLOCK_S=block_s,
            BLOCK_D=256,
            num_warps=4,
        )
        ctx.save_for_backward(q_3d, k_4d, v_4d, probs)
        ctx.q_shape = q.shape
        ctx.num_slots = num_slots
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_3d, k_4d, v_4d, probs = ctx.saved_tensors
        m = int(k_4d.shape[0])
        num_slots = ctx.num_slots
        block_s = triton.next_power_of_2(num_slots)
        do_3d = grad_out.reshape(m, 8, 256)
        if do_3d.stride(-1) != 1:
            do_3d = do_3d.contiguous()
        dq = torch.empty((m, 8, 256), dtype=q_3d.dtype, device=q_3d.device)
        dk = torch.empty((m, num_slots, 2, 256), dtype=k_4d.dtype, device=k_4d.device)
        dv = torch.empty((m, num_slots, 2, 256), dtype=v_4d.dtype, device=v_4d.device)
        _local_gqa_varslot_bwd_kernel[(m, 2)](
            do_3d,
            q_3d,
            k_4d,
            v_4d,
            probs,
            dq,
            dk,
            dv,
            do_3d.stride(0),
            do_3d.stride(1),
            q_3d.stride(0),
            q_3d.stride(1),
            k_4d.stride(0),
            k_4d.stride(1),
            k_4d.stride(2),
            v_4d.stride(0),
            v_4d.stride(1),
            v_4d.stride(2),
            probs.stride(0),
            probs.stride(1),
            dq.stride(0),
            dq.stride(1),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            dv.stride(0),
            dv.stride(1),
            dv.stride(2),
            NUM_SLOTS=num_slots,
            BLOCK_S=block_s,
            BLOCK_D=256,
            num_warps=4,
        )
        return dq.reshape(ctx.q_shape), dk, dv


def triton_local_gqa_varslot(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Fused FP32 variable-slot local GQA attention: q[M, 8, (1,) 256], kv[M, S, 2, 256] -> [M, 8, 256]."""
    m = int(k.shape[0])
    if m == 0:
        return q.new_empty((0, 8, 256))
    if int(k.shape[1]) == 4:
        return triton_local_gqa_4slot(q, k, v)
    return _TritonLocalGQAVarSlotFn.apply(q, k, v)


@triton.jit
def _rms_unit_fwd_kernel(
    x_ptr,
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
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / d + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * stride_y + cols, x * rstd, mask=mask)


@triton.jit
def _rms_unit_bwd_kernel(
    dy_ptr,
    x_ptr,
    rstd_ptr,
    dx_ptr,
    m,
    d,
    stride_dy,
    stride_x,
    stride_dx,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= m:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < d
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    x_hat = x * rstd
    dot = tl.sum(dy * x_hat, axis=0) / d
    dx = rstd * (dy - x_hat * dot)
    tl.store(dx_ptr + row * stride_dx + cols, dx, mask=mask)


class _TritonRMSUnitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        orig_shape = x.shape
        d = int(orig_shape[-1])
        x_2d = x.reshape(-1, d)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        m = int(x_2d.shape[0])
        y_2d = torch.empty((m, d), dtype=x.dtype, device=x.device)
        rstd = torch.empty((m,), dtype=torch.float32, device=x.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _rms_unit_fwd_kernel[(m,)](
            x_2d,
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
        ctx.save_for_backward(x_2d, rstd)
        ctx.orig_shape = orig_shape
        return y_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, rstd = ctx.saved_tensors
        m, d = x_2d.shape
        dy_2d = grad_out.reshape(m, d)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()
        dx_2d = torch.empty((m, d), dtype=x_2d.dtype, device=x_2d.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _rms_unit_bwd_kernel[(m,)](
            dy_2d,
            x_2d,
            rstd,
            dx_2d,
            m,
            d,
            dy_2d.stride(0),
            x_2d.stride(0),
            dx_2d.stride(0),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return dx_2d.reshape(ctx.orig_shape), None


def triton_rms_unit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused parameter-free FP32 unit RMSNorm: (x * rsqrt(mean(x^2) + eps)).to(x.dtype)."""
    if x.numel() == 0:
        return x
    return _TritonRMSUnitFn.apply(x, eps)


@triton.jit
def _ctrl_goal_finish_fwd_kernel(
    z_ptr,
    g_ptr,
    proj_ptr,
    gw_ptr,
    gb_ptr,
    role_ptr,
    out_ptr,
    m,
    d,
    stride_z,
    stride_g,
    stride_p,
    stride_o,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= m:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < d
    z = tl.load(z_ptr + row * stride_z + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
    proj = tl.load(proj_ptr + row * stride_p + cols, mask=mask, other=0.0).to(tl.float32)
    gw = tl.load(gw_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    gb = tl.load(gb_ptr).to(tl.float32)
    role0 = tl.load(role_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    gamma = tl.sigmoid(tl.sum(z * gw, axis=0) + gb)
    target = libdevice.tanh(proj + role0)
    out = (1.0 - gamma) * g + gamma * target
    tl.store(out_ptr + row * stride_o + cols, out, mask=mask)


@triton.jit
def _ctrl_goal_finish_bwd_kernel(
    dout_ptr,
    z_ptr,
    g_ptr,
    proj_ptr,
    gw_ptr,
    gb_ptr,
    role_ptr,
    dz_ptr,
    dg_ptr,
    dproj_ptr,
    partial_dgw_ptr,
    partial_dgb_ptr,
    partial_drole_ptr,
    m,
    d,
    stride_do,
    stride_z,
    stride_g,
    stride_p,
    stride_dz,
    stride_dg,
    stride_dp,
    num_ctas,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < d
    gw = tl.load(gw_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    gb = tl.load(gb_ptr).to(tl.float32)
    role0 = tl.load(role_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    acc_dgw = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_drole = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_dgb = 0.0

    row = pid
    while row < m:
        dout = tl.load(dout_ptr + row * stride_do + cols, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + row * stride_z + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        proj = tl.load(proj_ptr + row * stride_p + cols, mask=mask, other=0.0).to(tl.float32)

        gamma = tl.sigmoid(tl.sum(z * gw, axis=0) + gb)
        target = libdevice.tanh(proj + role0)

        dg = dout * (1.0 - gamma)
        du = dout * gamma * (1.0 - target * target)
        dgamma = tl.sum(tl.where(mask, dout * (target - g), 0.0), axis=0)
        dlogit = dgamma * gamma * (1.0 - gamma)
        dz = dlogit * gw

        tl.store(dz_ptr + row * stride_dz + cols, dz, mask=mask)
        tl.store(dg_ptr + row * stride_dg + cols, dg, mask=mask)
        tl.store(dproj_ptr + row * stride_dp + cols, du, mask=mask)

        acc_dgw += dlogit * z
        acc_dgb += dlogit
        acc_drole += du
        row += num_ctas

    tl.store(partial_dgw_ptr + pid * d + cols, acc_dgw, mask=mask)
    tl.store(partial_dgb_ptr + pid, acc_dgb)
    tl.store(partial_drole_ptr + pid * d + cols, acc_drole, mask=mask)


class _TritonCtrlGoalFinishFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        z_rg: torch.Tensor,
        g: torch.Tensor,
        proj: torch.Tensor,
        gw: torch.Tensor,
        gb: torch.Tensor,
        role0: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = g.shape
        d = int(orig_shape[-1])
        z_2d = z_rg.reshape(-1, d)
        if z_2d.stride(-1) != 1:
            z_2d = z_2d.contiguous()
        g_2d = g.reshape(-1, d)
        if g_2d.stride(-1) != 1:
            g_2d = g_2d.contiguous()
        p_2d = proj.reshape(-1, d)
        if p_2d.stride(-1) != 1:
            p_2d = p_2d.contiguous()
        gw_c = gw.contiguous()
        gb_c = gb.contiguous()
        role_c = role0.contiguous()
        m = int(g_2d.shape[0])
        out_2d = torch.empty((m, d), dtype=g.dtype, device=g.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _ctrl_goal_finish_fwd_kernel[(m,)](
            z_2d,
            g_2d,
            p_2d,
            gw_c,
            gb_c,
            role_c,
            out_2d,
            m,
            d,
            z_2d.stride(0),
            g_2d.stride(0),
            p_2d.stride(0),
            out_2d.stride(0),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(z_2d, g_2d, p_2d, gw_c, gb_c, role_c)
        ctx.orig_shape = orig_shape
        ctx.gb_shape = gb.shape
        return out_2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z_2d, g_2d, p_2d, gw_c, gb_c, role_c = ctx.saved_tensors
        m, d = g_2d.shape
        do_2d = grad_out.reshape(m, d)
        if do_2d.stride(-1) != 1:
            do_2d = do_2d.contiguous()
        dz_2d = torch.empty((m, d), dtype=z_2d.dtype, device=z_2d.device)
        dg_2d = torch.empty((m, d), dtype=g_2d.dtype, device=g_2d.device)
        dp_2d = torch.empty((m, d), dtype=p_2d.dtype, device=p_2d.device)
        num_ctas = min(m, 256)
        partial_dgw = torch.empty((num_ctas, d), dtype=torch.float32, device=g_2d.device)
        partial_dgb = torch.empty((num_ctas,), dtype=torch.float32, device=g_2d.device)
        partial_drole = torch.empty((num_ctas, d), dtype=torch.float32, device=g_2d.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _ctrl_goal_finish_bwd_kernel[(num_ctas,)](
            do_2d,
            z_2d,
            g_2d,
            p_2d,
            gw_c,
            gb_c,
            role_c,
            dz_2d,
            dg_2d,
            dp_2d,
            partial_dgw,
            partial_dgb,
            partial_drole,
            m,
            d,
            do_2d.stride(0),
            z_2d.stride(0),
            g_2d.stride(0),
            p_2d.stride(0),
            dz_2d.stride(0),
            dg_2d.stride(0),
            dp_2d.stride(0),
            num_ctas,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return (
            dz_2d.reshape(ctx.orig_shape),
            dg_2d.reshape(ctx.orig_shape),
            dp_2d.reshape(ctx.orig_shape),
            partial_dgw.sum(dim=0).to(gw_c.dtype),
            partial_dgb.sum().to(gb_c.dtype).reshape(ctx.gb_shape),
            partial_drole.sum(dim=0).to(role_c.dtype),
        )


def triton_ctrl_goal_finish(
    z_rg: torch.Tensor,
    g: torch.Tensor,
    proj: torch.Tensor,
    gw: torch.Tensor,
    gb: torch.Tensor,
    role0: torch.Tensor,
) -> torch.Tensor:
    """Fused Controller goal-gate dot + tanh(proj + role0) + convex goal update."""
    if g.numel() == 0:
        return g.clone()
    return _TritonCtrlGoalFinishFn.apply(z_rg, g, proj, gw, gb, role0)


@triton.jit
def _ctrl_scratch_finish_fwd_kernel(
    z_ptr,
    pay_ptr,
    al_ptr,
    old_ptr,
    sw_ptr,
    sb_ptr,
    out_ptr,
    m,
    d,
    stride_z,
    stride_p,
    stride_al,
    stride_old_m,
    stride_old_s,
    stride_out_m,
    stride_out_s,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= m:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < d
    z = tl.load(z_ptr + row * stride_z + cols, mask=mask, other=0.0).to(tl.float32)
    pay_lin = tl.load(pay_ptr + row * stride_p + cols, mask=mask, other=0.0).to(tl.float32)
    sw = tl.load(sw_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    sb = tl.load(sb_ptr).to(tl.float32)

    rho = tl.sigmoid(tl.sum(z * sw, axis=0) + sb)
    al0 = tl.load(al_ptr + row * stride_al + 0).to(tl.float32)
    al1 = tl.load(al_ptr + row * stride_al + 1).to(tl.float32)
    m_a = tl.maximum(al0, al1)
    e0 = tl.exp(al0 - m_a)
    e1 = tl.exp(al1 - m_a)
    inv_e = 1.0 / (e0 + e1)
    w0 = rho * (e0 * inv_e)
    w1 = rho * (e1 * inv_e)

    pay = libdevice.tanh(pay_lin)
    old0 = tl.load(old_ptr + row * stride_old_m + 0 * stride_old_s + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    old1 = tl.load(old_ptr + row * stride_old_m + 1 * stride_old_s + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    tl.store(
        out_ptr + row * stride_out_m + 0 * stride_out_s + cols,
        (1.0 - w0) * old0 + w0 * pay,
        mask=mask,
    )
    tl.store(
        out_ptr + row * stride_out_m + 1 * stride_out_s + cols,
        (1.0 - w1) * old1 + w1 * pay,
        mask=mask,
    )


@triton.jit
def _ctrl_scratch_finish_bwd_kernel(
    dout_ptr,
    z_ptr,
    pay_ptr,
    al_ptr,
    old_ptr,
    sw_ptr,
    sb_ptr,
    dz_ptr,
    dpay_ptr,
    dal_ptr,
    dold_ptr,
    partial_dsw_ptr,
    partial_dsb_ptr,
    m,
    d,
    stride_do_m,
    stride_do_s,
    stride_z,
    stride_p,
    stride_al,
    stride_old_m,
    stride_old_s,
    stride_dz,
    stride_dp,
    stride_dal,
    stride_dold_m,
    stride_dold_s,
    num_ctas,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < d
    sw = tl.load(sw_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    sb = tl.load(sb_ptr).to(tl.float32)

    acc_dsw = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_dsb = 0.0

    row = pid
    while row < m:
        do0 = tl.load(dout_ptr + row * stride_do_m + 0 * stride_do_s + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        do1 = tl.load(dout_ptr + row * stride_do_m + 1 * stride_do_s + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        z = tl.load(z_ptr + row * stride_z + cols, mask=mask, other=0.0).to(tl.float32)
        pay_lin = tl.load(pay_ptr + row * stride_p + cols, mask=mask, other=0.0).to(tl.float32)
        old0 = tl.load(old_ptr + row * stride_old_m + 0 * stride_old_s + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        old1 = tl.load(old_ptr + row * stride_old_m + 1 * stride_old_s + cols, mask=mask, other=0.0).to(
            tl.float32
        )

        rho = tl.sigmoid(tl.sum(z * sw, axis=0) + sb)
        al0 = tl.load(al_ptr + row * stride_al + 0).to(tl.float32)
        al1 = tl.load(al_ptr + row * stride_al + 1).to(tl.float32)
        m_a = tl.maximum(al0, al1)
        e0 = tl.exp(al0 - m_a)
        e1 = tl.exp(al1 - m_a)
        inv_e = 1.0 / (e0 + e1)
        a0 = e0 * inv_e
        a1 = e1 * inv_e
        w0 = rho * a0
        w1 = rho * a1
        pay = libdevice.tanh(pay_lin)

        dold0 = do0 * (1.0 - w0)
        dold1 = do1 * (1.0 - w1)
        dpay = (do0 * w0 + do1 * w1) * (1.0 - pay * pay)

        dw0 = tl.sum(tl.where(mask, do0 * (pay - old0), 0.0), axis=0)
        dw1 = tl.sum(tl.where(mask, do1 * (pay - old1), 0.0), axis=0)
        drho = dw0 * a0 + dw1 * a1
        da0 = dw0 * rho
        da1 = dw1 * rho
        dot_da = a0 * da0 + a1 * da1
        dal0 = a0 * (da0 - dot_da)
        dal1 = a1 * (da1 - dot_da)

        dlogit = drho * rho * (1.0 - rho)
        dz = dlogit * sw

        tl.store(dz_ptr + row * stride_dz + cols, dz, mask=mask)
        tl.store(dpay_ptr + row * stride_dp + cols, dpay, mask=mask)
        tl.store(dal_ptr + row * stride_dal + 0, dal0)
        tl.store(dal_ptr + row * stride_dal + 1, dal1)
        tl.store(dold_ptr + row * stride_dold_m + 0 * stride_dold_s + cols, dold0, mask=mask)
        tl.store(dold_ptr + row * stride_dold_m + 1 * stride_dold_s + cols, dold1, mask=mask)

        acc_dsw += dlogit * z
        acc_dsb += dlogit
        row += num_ctas

    tl.store(partial_dsw_ptr + pid * d + cols, acc_dsw, mask=mask)
    tl.store(partial_dsb_ptr + pid, acc_dsb)


class _TritonCtrlScratchFinishFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        z: torch.Tensor,
        pay_lin: torch.Tensor,
        addr_logits: torch.Tensor,
        old_scratch: torch.Tensor,
        sw: torch.Tensor,
        sb: torch.Tensor,
    ) -> torch.Tensor:
        z_shape = z.shape
        old_shape = old_scratch.shape
        al_shape = addr_logits.shape
        d = int(z_shape[-1])
        m = int(z.numel() // d)
        z_2d = z.reshape(m, d)
        if z_2d.stride(-1) != 1:
            z_2d = z_2d.contiguous()
        p_2d = pay_lin.reshape(m, d)
        if p_2d.stride(-1) != 1:
            p_2d = p_2d.contiguous()
        al_2d = addr_logits.reshape(m, 2)
        if al_2d.stride(-1) != 1:
            al_2d = al_2d.contiguous()
        old_3d = old_scratch.reshape(m, 2, d)
        if old_3d.stride(-1) != 1:
            old_3d = old_3d.contiguous()
        sw_c = sw.contiguous()
        sb_c = sb.contiguous()
        out_3d = torch.empty((m, 2, d), dtype=old_scratch.dtype, device=old_scratch.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _ctrl_scratch_finish_fwd_kernel[(m,)](
            z_2d,
            p_2d,
            al_2d,
            old_3d,
            sw_c,
            sb_c,
            out_3d,
            m,
            d,
            z_2d.stride(0),
            p_2d.stride(0),
            al_2d.stride(0),
            old_3d.stride(0),
            old_3d.stride(1),
            out_3d.stride(0),
            out_3d.stride(1),
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        ctx.save_for_backward(z_2d, p_2d, al_2d, old_3d, sw_c, sb_c)
        ctx.z_shape = z_shape
        ctx.al_shape = al_shape
        ctx.old_shape = old_shape
        ctx.sb_shape = sb.shape
        return out_3d.reshape(old_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z_2d, p_2d, al_2d, old_3d, sw_c, sb_c = ctx.saved_tensors
        m, _, d = old_3d.shape
        do_3d = grad_out.reshape(m, 2, d)
        if do_3d.stride(-1) != 1:
            do_3d = do_3d.contiguous()
        dz_2d = torch.empty((m, d), dtype=z_2d.dtype, device=z_2d.device)
        dp_2d = torch.empty((m, d), dtype=p_2d.dtype, device=p_2d.device)
        dal_2d = torch.empty((m, 2), dtype=al_2d.dtype, device=al_2d.device)
        dold_3d = torch.empty((m, 2, d), dtype=old_3d.dtype, device=old_3d.device)
        num_ctas = min(m, 256)
        partial_dsw = torch.empty((num_ctas, d), dtype=torch.float32, device=old_3d.device)
        partial_dsb = torch.empty((num_ctas,), dtype=torch.float32, device=old_3d.device)
        block_d = triton.next_power_of_2(d)
        num_warps = 4 if block_d <= 256 else 8
        _ctrl_scratch_finish_bwd_kernel[(num_ctas,)](
            do_3d,
            z_2d,
            p_2d,
            al_2d,
            old_3d,
            sw_c,
            sb_c,
            dz_2d,
            dp_2d,
            dal_2d,
            dold_3d,
            partial_dsw,
            partial_dsb,
            m,
            d,
            do_3d.stride(0),
            do_3d.stride(1),
            z_2d.stride(0),
            p_2d.stride(0),
            al_2d.stride(0),
            old_3d.stride(0),
            old_3d.stride(1),
            dz_2d.stride(0),
            dp_2d.stride(0),
            dal_2d.stride(0),
            dold_3d.stride(0),
            dold_3d.stride(1),
            num_ctas,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return (
            dz_2d.reshape(ctx.z_shape),
            dp_2d.reshape(ctx.z_shape),
            dal_2d.reshape(ctx.al_shape),
            dold_3d.reshape(ctx.old_shape),
            partial_dsw.sum(dim=0).to(sw_c.dtype),
            partial_dsb.sum().to(sb_c.dtype).reshape(ctx.sb_shape),
        )


def triton_ctrl_scratch_finish(
    z: torch.Tensor,
    pay_lin: torch.Tensor,
    addr_logits: torch.Tensor,
    old_scratch: torch.Tensor,
    sw: torch.Tensor,
    sb: torch.Tensor,
) -> torch.Tensor:
    """Fused Controller scratch strength + 2-slot softmax address + tanh payload write."""
    if old_scratch.numel() == 0:
        return old_scratch.clone()
    return _TritonCtrlScratchFinishFn.apply(z, pay_lin, addr_logits, old_scratch, sw, sb)

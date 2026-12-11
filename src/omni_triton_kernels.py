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

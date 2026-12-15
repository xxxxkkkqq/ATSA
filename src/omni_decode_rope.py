# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CUDA donor norm and partial RoPE for incremental procedure queries/keys.

The reduction and launch layout match ``omni_decode_kernels.donor_norm`` for
256-wide rows. Normalization is rounded to BF16 before rotation. Both rotation
products are separately rounded to BF16 before their BF16 sum, as in the
current ``SweepDecodeCache._rotate``. The remaining dimensions retain the
normalized BF16 values. Model parameters and rotary tensors remain unchanged.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from src.omni_core import ROPE_DIM
from src.omni_decode_kernels import _row_offset


@triton.jit
def _norm_rope_kernel(
    X, WEIGHT, COS, SIN, OUT,
    SHAPE: tl.constexpr, X_STRIDES: tl.constexpr,
    COS_STRIDE: tl.constexpr, SIN_STRIDE: tl.constexpr,
    ROWS_PER_EPISODE: tl.constexpr,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr, ROTARY: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = columns < WIDTH
    offset = _row_offset(row, SHAPE, X_STRIDES)
    x = tl.load(X + offset + columns, valid, other=0).to(tl.float32)
    # Keep this expression tree identical to the existing fused donor kernel.
    variance = tl.sum(x * x, axis=0) / WIDTH
    normalized = x * tl.rsqrt(variance + 1.0e-6)
    weight = tl.load(WEIGHT + columns, valid, other=0).to(tl.float32)
    output = normalized * (1.0 + weight)
    rounded = output.to(tl.bfloat16)

    is_rotary = columns < ROTARY
    partner_columns = tl.where(is_rotary, (columns + ROTARY // 2) % ROTARY, columns)
    partner = tl.gather(rounded, partner_columns, axis=0).to(tl.float32)
    rotated = tl.where(columns < ROTARY // 2, -partner, partner)
    episode = row // ROWS_PER_EPISODE
    cos = tl.load(COS + episode * COS_STRIDE + columns, is_rotary, other=0).to(tl.float32)
    sin = tl.load(SIN + episode * SIN_STRIDE + columns, is_rotary, other=0).to(tl.float32)
    first = (rounded.to(tl.float32) * cos).to(tl.bfloat16).to(tl.float32)
    second = (rotated * sin).to(tl.bfloat16).to(tl.float32)
    partial = (first + second).to(tl.bfloat16)
    result = tl.where(is_rotary, partial, rounded)
    tl.store(OUT + row * WIDTH + columns, result, valid)


def norm_rope(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
) -> torch.Tensor:
    """Fuse donor norm plus BF16 partial rotation for ``[B, *heads, 256]``.

    Leading dimensions can have arbitrary strides. Cos/sin have BF16 shape
    ``[B, ROPE_DIM]`` and broadcast across all of an episode's head dimensions.
    The output is contiguous; no input or parameter is mutated.
    """
    if not isinstance(x, torch.Tensor) or x.device.type != "cuda":
        raise ValueError("norm_rope requires a CUDA input; no CPU fallback")
    if torch.is_grad_enabled():
        raise ValueError("norm_rope requires a no-grad inference context")
    if (x.dtype != torch.bfloat16 or x.ndim < 2 or x.shape[-1] != 256
            or x.stride(-1) != 1 or any(size < 1 for size in x.shape[:-1])):
        raise ValueError("norm_rope input must be nonempty BF16 [B, *heads, 256] with unit last stride")
    if (weight.device != x.device or weight.ndim != 1 or weight.shape[0] != 256
            or weight.stride(0) != 1 or weight.dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError("norm_rope weight must be a contiguous BF16 or FP32 CUDA [256] vector")
    for name, value in (("cos", cos), ("sin", sin)):
        if (value.device != x.device or value.dtype != torch.bfloat16
                or value.shape != (x.shape[0], ROPE_DIM) or value.stride(-1) != 1):
            raise ValueError(f"norm_rope {name} must be BF16 [B, {ROPE_DIM}] on x's CUDA device")
    result = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _norm_rope_kernel[(x.numel() // 256,)](
        x, weight, cos, sin, result, tuple(x.shape[:-1]), tuple(x.stride()[:-1]),
        cos.stride(0), sin.stride(0), math.prod(x.shape[1:-1]),
        256, 256, ROPE_DIM, num_warps=4, enable_fp_fusion=False,
    )
    return result

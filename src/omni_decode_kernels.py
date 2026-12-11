# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Small, stateless CUDA/BF16 norm fusions for incremental inference.

These functions take the existing modules' parameters; they install no weights
or buffers on a model. They deliberately retain the eager formulas' BF16
rounding points. In particular, ``gated_norm`` rounds normalized ``x`` to BF16
*before* multiplying by the weight, whereas ``donor_norm`` keeps it in FP32.

The FP32 sum of squares uses Triton's reduction order, which can differ from
PyTorch's reduction. BF16 results near a rounding boundary can therefore differ
by an output ULP even though all elementwise operations and casts are retained.
Use only from a no-grad inference path, after measuring numerical and speed
results for that path. The training modules remain the reference implementation.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _row_offset(row, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = 0
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        offset += (row % SHAPE[axis]) * STRIDES[axis]
        row = row // SHAPE[axis]
    return offset


@triton.jit
def _donor_norm_kernel(
    X,
    WEIGHT,
    RESIDUAL,
    SUM,
    OUT,
    SHAPE: tl.constexpr,
    X_STRIDES: tl.constexpr,
    RESIDUAL_STRIDES: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = columns < WIDTH
    offset = _row_offset(row, SHAPE, X_STRIDES)
    x = tl.load(X + offset + columns, valid, other=0).to(tl.float32)
    if ADD_RESIDUAL:
        residual_offset = _row_offset(row, SHAPE, RESIDUAL_STRIDES)
        residual = tl.load(RESIDUAL + residual_offset + columns, valid, other=0).to(tl.float32)
        # Eager ``u = x + residual`` creates a BF16 tensor before its norm.
        rounded = (x + residual).to(tl.bfloat16)
        tl.store(SUM + row * WIDTH + columns, rounded, valid)
        x = rounded.to(tl.float32)
    variance = tl.sum(x * x, axis=0) / WIDTH
    normalized = x * tl.rsqrt(variance + 1.0e-6)
    weight = tl.load(WEIGHT + columns, valid, other=0).to(tl.float32)
    output = normalized * (1.0 + weight)
    tl.store(OUT + row * WIDTH + columns, output.to(tl.bfloat16), valid)


@triton.jit
def _gated_norm_kernel(
    X,
    GATE,
    WEIGHT,
    OUT,
    SHAPE: tl.constexpr,
    X_STRIDES: tl.constexpr,
    GATE_STRIDES: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    BF16_WEIGHT: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = columns < WIDTH
    x_offset = _row_offset(row, SHAPE, X_STRIDES)
    gate_offset = _row_offset(row, SHAPE, GATE_STRIDES)
    x = tl.load(X + x_offset + columns, valid, other=0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / WIDTH
    # omni_core.rms returns x.dtype, unlike normalize_fp32 in DonorNorm.
    normalized = (x * tl.rsqrt(variance + 1.0e-6)).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(WEIGHT + columns, valid, other=0).to(tl.float32)
    weighted = weight * normalized
    if BF16_WEIGHT:
        # torch multiplies BF16 weight * BF16 rms to a BF16 intermediate.
        weighted = weighted.to(tl.bfloat16).to(tl.float32)
    gate = tl.load(GATE + gate_offset + columns, valid, other=0).to(tl.float32)
    # F.silu(gate.float()) uses FP32 exp/div, not a BF16 sigmoid.
    activated = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    tl.store(OUT + row * WIDTH + columns, (weighted * activated).to(tl.bfloat16), valid)


def _validate_input(x: torch.Tensor, name: str) -> None:
    if not isinstance(x, torch.Tensor) or x.device.type != "cuda":
        raise ValueError(f"{name} must be a CUDA tensor; no CPU fallback")
    if x.dtype != torch.bfloat16 or x.ndim < 1 or x.stride(-1) != 1:
        raise ValueError(f"{name} must be BF16 with a contiguous last dimension")
    if not 1 <= x.shape[-1] <= 4096:
        raise ValueError(f"{name} width must be between 1 and 4096")


def _validate(x: torch.Tensor, weight: torch.Tensor) -> tuple[int, int]:
    _validate_input(x, "x")
    if torch.is_grad_enabled():
        raise ValueError("fused decode norms require a no-grad inference context")
    if (weight.device != x.device or weight.ndim != 1 or weight.shape[0] != x.shape[-1]
            or weight.stride(0) != 1 or weight.dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError("weight must be a contiguous BF16 or FP32 vector on x's CUDA device")
    return x.numel() // x.shape[-1], triton.next_power_of_2(x.shape[-1])


def _validate_peer(x: torch.Tensor, peer: torch.Tensor, name: str) -> None:
    _validate_input(peer, name)
    if peer.shape != x.shape or peer.device != x.device:
        raise ValueError(f"{name} must have x's shape and CUDA device")


def donor_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``DonorNorm(x)`` using its unchanged BF16/FP32 parameter vector.

    Leading dimensions may be strided, including q/k projection chunks. The
    returned BF16 tensor is contiguous and none of the inputs is modified.
    """
    rows, block = _validate(x, weight)
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if rows:
        _donor_norm_kernel[(rows,)](
            x, weight, x, output, output,
            tuple(x.shape[:-1]), tuple(x.stride()[:-1]), (), x.shape[-1], block, False,
            num_warps=4, enable_fp_fusion=False,
        )
    return output


def residual_donor_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``u = x + residual`` and ``DonorNorm(u)`` in one kernel.

    ``u`` is rounded to BF16 before the FP32 norm, as in a donor block. Both
    outputs are new contiguous BF16 tensors, suitable for the residual and MLP.
    """
    rows, block = _validate(x, weight)
    _validate_peer(x, residual, "residual")
    summed = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    output = torch.empty_like(summed)
    if rows:
        _donor_norm_kernel[(rows,)](
            x, weight, residual, summed, output,
            tuple(x.shape[:-1]), tuple(x.stride()[:-1]), tuple(residual.stride()[:-1]),
            x.shape[-1], block, True, num_warps=4, enable_fp_fusion=False,
        )
    return summed, output


def gated_norm(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``GatedNorm(x, gate)`` retaining the eager BF16 rms intermediate.

    The GDN's usual FP32 weights and BF16 weights are both supported with their
    respective PyTorch promotion/rounding behavior. Inputs remain unchanged.
    """
    rows, block = _validate(x, weight)
    _validate_peer(x, gate, "gate")
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if rows:
        _gated_norm_kernel[(rows,)](
            x, gate, weight, output,
            tuple(x.shape[:-1]), tuple(x.stride()[:-1]), tuple(gate.stride()[:-1]),
            x.shape[-1], block, weight.dtype == torch.bfloat16,
            num_warps=4, enable_fp_fusion=False,
        )
    return output

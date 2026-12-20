# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Generation-local BF16 MLP projections and a cast-preserving CUDA activation.

The existing gate/up matrices are concatenated once per request. Both matrix
products still use PyTorch; the original down-projection weight is shared.
The pointwise kernel rounds SiLU to BF16 before multiplying by BF16 up values,
then rounds the product to BF16 before the down projection, as DonorMLP does.

A concatenated GEMM may select a different reduction algorithm from two separate
GEMMs. Construct fresh prepared weights after a model update, and validate the
optional inference path numerically; no bitwise equivalence is claimed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@dataclass(frozen=True)
class PreparedDecodeMLP:
    """Request-owned gate/up concatenation, plus the unchanged down weight."""

    gate_up_weight: torch.Tensor
    down_weight: torch.Tensor


@triton.jit
def _row_offset(row, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = 0
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        offset += (row % SHAPE[axis]) * STRIDES[axis]
        row = row // SHAPE[axis]
    return offset


@triton.jit
def _silu_product_kernel(
    PROJECTED, OUTPUT,
    SHAPE: tl.constexpr, STRIDES: tl.constexpr,
    WIDTH: tl.constexpr, ELEMENTS: tl.constexpr, BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < ELEMENTS
    row, column = index // WIDTH, index % WIDTH
    source = _row_offset(row, SHAPE, STRIDES) + column
    gate = tl.load(PROJECTED + source, valid, other=0).to(tl.float32)
    up = tl.load(PROJECTED + source + WIDTH, valid, other=0).to(tl.float32)
    activated = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    # F.silu(BF16 gate) materializes BF16 before the next multiplication.
    activated = activated.to(tl.bfloat16).to(tl.float32)
    product = (activated * up).to(tl.bfloat16)
    tl.store(OUTPUT + index, product, valid)


def _require_no_grad() -> None:
    if torch.is_grad_enabled():
        raise ValueError("prepared decode MLP requires a no-grad inference context")


def prepare_mlp(mlp: Any) -> PreparedDecodeMLP:
    """Copy gate/up into one CUDA BF16 matrix without changing the module.

    This is a one-time request setup operation, not a per-token concatenation.
    Only the bias-free MLP shape used by the trained donor is supported.
    """
    gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    weights = (gate.weight, up.weight, down.weight)
    if any(weight.device.type != "cuda" for weight in weights):
        raise ValueError("decode MLP requires CUDA weights; no CPU fallback")
    _require_no_grad()
    if any(weight.dtype != torch.bfloat16 or weight.ndim != 2 for weight in weights):
        raise ValueError("decode MLP weights must be CUDA BF16 matrices")
    if (up.weight.device != gate.weight.device or down.weight.device != gate.weight.device
            or up.weight.shape != gate.weight.shape
            or down.weight.shape != (gate.weight.shape[1], gate.weight.shape[0])
            or min(gate.weight.shape) < 1):
        raise ValueError("gate/up/down weights must have matching MLP dimensions and device")
    if any(module.bias is not None for module in (gate, up, down)):
        raise ValueError("decode MLP requires the donor's bias-free projections")
    return PreparedDecodeMLP(torch.cat((gate.weight, up.weight), dim=0), down.weight)


@torch.no_grad()
def refresh_mlp(prepared: PreparedDecodeMLP, mlp: Any) -> PreparedDecodeMLP:
    """Refresh prepared gate/up weights in-place, preserving `gate_up_weight.data_ptr()`."""
    gate, up, down = mlp.gate_proj, mlp.up_proj, mlp.down_proj
    g_rows = gate.weight.shape[0]
    if (
        prepared.gate_up_weight.shape != (g_rows + up.weight.shape[0], gate.weight.shape[1])
        or prepared.gate_up_weight.device != gate.weight.device
        or prepared.gate_up_weight.dtype != gate.weight.dtype
    ):
        raise ValueError("prepared decode MLP shape, dtype, or device mismatch during refresh")
    prepared.gate_up_weight[:g_rows].copy_(gate.weight)
    prepared.gate_up_weight[g_rows:].copy_(up.weight)
    object.__setattr__(prepared, "down_weight", down.weight)
    return prepared


def _silu_product(projected: torch.Tensor) -> torch.Tensor:
    """BF16 SiLU-and-product for [*rows, 2 * width] projection layouts."""
    if not isinstance(projected, torch.Tensor) or projected.device.type != "cuda":
        raise ValueError("MLP projections must be CUDA tensors; no CPU fallback")
    _require_no_grad()
    if (projected.dtype != torch.bfloat16 or projected.ndim < 1
            or projected.stride(-1) != 1 or projected.shape[-1] < 2
            or projected.shape[-1] % 2):
        raise ValueError("MLP projections must be BF16 with a contiguous even-width last dimension")
    width = projected.shape[-1] // 2
    output = torch.empty((*projected.shape[:-1], width), dtype=projected.dtype, device=projected.device)
    if output.numel():
        _silu_product_kernel[(triton.cdiv(output.numel(), 256),)](
            projected, output, tuple(projected.shape[:-1]), tuple(projected.stride()[:-1]),
            width, output.numel(), 256, num_warps=4, enable_fp_fusion=False,
        )
    return output


def run_mlp(prepared: PreparedDecodeMLP, x: torch.Tensor) -> torch.Tensor:
    """Run one decode MLP with unchanged BF16 matrix-product cast points."""
    if not isinstance(x, torch.Tensor) or x.device.type != "cuda":
        raise ValueError("decode MLP input must be a CUDA tensor; no CPU fallback")
    _require_no_grad()
    if (x.dtype != torch.bfloat16 or x.ndim < 1 or x.stride(-1) != 1
            or x.shape[-1] != prepared.gate_up_weight.shape[1]
            or x.device != prepared.gate_up_weight.device):
        raise ValueError("decode MLP input must have the prepared weights' device and BF16 hidden width")
    projected = F.linear(x, prepared.gate_up_weight)
    return F.linear(_silu_product(projected), prepared.down_weight)

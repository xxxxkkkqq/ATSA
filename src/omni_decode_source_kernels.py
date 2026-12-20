# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CUDA-only preparation and in-place recurrence for one-token Source decode.

The recurrence reuses FLA's installed Triton kernel without changing its math.
Its programs own disjoint columns of one episode/head state, so for T=1 each
program can read its old FP32 state and write the result to the same address.
This removes the public wrapper's temporary state and subsequent copy-back.

Preparation keeps the training calculation's BF16 q/k normalization result and
BF16 sigmoid beta before the FP32 recurrence. Softplus and decay remain FP32.
Like the optional decode norms, FP32 reductions need not be bit-identical to a
separately scheduled normalization kernel. No parameters or model state are
installed or modified by this module; the request owns the supplied state.
"""

from __future__ import annotations

from fla.ops.gated_delta_rule.fused_recurrent import (
    fused_recurrent_gated_delta_rule_fwd_kernel,
)
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _prepare_gdn_step_kernel(
    CONVOLVED, BETA_LOGITS, DECAY_LOGITS, DT_BIAS, DECAY_SCALE,
    Q, K, V, BETA, DECAY,
    CONVOLVED_STRIDE: tl.constexpr,
    BETA_STRIDE: tl.constexpr,
    DECAY_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    episode = row // 16
    head = row % 16
    columns = tl.arange(0, 128)
    source = episode * CONVOLVED_STRIDE + head * 128 + columns
    q = tl.load(CONVOLVED + source).to(tl.float32)
    k = tl.load(CONVOLVED + source + 2048).to(tl.float32)
    v = tl.load(CONVOLVED + source + 4096)
    # Match l2norm_fwd: L2 sum, epsilon, reciprocal sqrt, then BF16 storage.
    q = q * (1.0 / tl.sqrt(tl.sum(q * q, axis=0) + 1.0e-6))
    k = k * (1.0 / tl.sqrt(tl.sum(k * k, axis=0) + 1.0e-6))
    output = row * 128 + columns
    tl.store(Q + output, q.to(tl.bfloat16))
    tl.store(K + output, k.to(tl.bfloat16))
    tl.store(V + output, v)

    beta = tl.load(BETA_LOGITS + episode * BETA_STRIDE + head).to(tl.float32)
    beta = tl.div_rn(1.0, 1.0 + libdevice.exp(-beta))
    tl.store(BETA + row, beta.to(tl.bfloat16))
    decay = tl.load(DECAY_LOGITS + episode * DECAY_STRIDE + head).to(tl.float32)
    bias = tl.load(DT_BIAS + head).to(tl.float32)
    value = decay + bias
    # F.softplus(...), beta=1 and threshold=20, before FP32 scale multiply.
    activated = tl.where(value > 20.0, value, libdevice.log1p(libdevice.exp(value)))
    scale = tl.load(DECAY_SCALE + head).to(tl.float32)
    tl.store(DECAY + row, scale * activated)


def _require_no_grad_cuda(x: torch.Tensor, name: str) -> None:
    if not isinstance(x, torch.Tensor) or x.device.type != "cuda":
        raise ValueError(f"{name} must be a CUDA tensor; no CPU fallback")
    if torch.is_grad_enabled():
        raise ValueError("fused Source decoding requires a no-grad inference context")


def prepare_gdn_step(
    convolved: torch.Tensor,
    beta_logits: torch.Tensor,
    decay_logits: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare contiguous BF16 q/k/v/beta and FP32 decay in one CUDA kernel.

    Merged projection views may have a larger leading stride; their final
    dimension must remain contiguous. The convolved input is [batch, 6144].
    """
    _require_no_grad_cuda(convolved, "convolved")
    if (convolved.dtype != torch.bfloat16 or convolved.ndim != 2
            or convolved.shape[1] != 6144 or convolved.stride(1) != 1
            or convolved.shape[0] < 1):
        raise ValueError("convolved must be nonempty CUDA BF16 [batch, 6144]")
    batch = convolved.shape[0]
    for name, tensor in (("beta logits", beta_logits), ("decay logits", decay_logits)):
        if (tensor.device != convolved.device or tensor.dtype != torch.bfloat16
                or tensor.shape != (batch, 16) or tensor.stride(1) != 1):
            raise ValueError(f"{name} must be CUDA BF16 [batch, 16] on convolved's device")
    if (dt_bias.device != convolved.device or dt_bias.shape != (16,) or dt_bias.stride(0) != 1
            or dt_bias.dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError("dt_bias must be a contiguous CUDA BF16 or FP32 [16] vector")
    if (decay_scale.device != convolved.device or decay_scale.shape != (16,)
            or decay_scale.dtype != torch.float32 or decay_scale.stride(0) != 1):
        raise ValueError("decay_scale must be a contiguous CUDA FP32 [16] vector")
    shape = (batch, 1, 16, 128)
    q, k, v = (torch.empty(shape, device=convolved.device, dtype=torch.bfloat16) for _ in range(3))
    beta = torch.empty((batch, 1, 16), device=convolved.device, dtype=torch.bfloat16)
    decay = torch.empty((batch, 1, 16), device=convolved.device, dtype=torch.float32)
    _prepare_gdn_step_kernel[(batch * 16,)](
        convolved, beta_logits, decay_logits, dt_bias, decay_scale, q, k, v, beta, decay,
        convolved.stride(0), beta_logits.stride(0), decay_logits.stride(0),
        num_warps=4, enable_fp_fusion=False,
    )
    return q, k, v, beta, decay


def recurrent_gdn_step_inplace(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    decay: torch.Tensor, beta: torch.Tensor, state: torch.Tensor,
) -> torch.Tensor:
    """Execute FLA's unchanged one-token kernel with aliased old/final state.

    Each (episode, head, V-tile) program reads and writes only its own columns.
    With T=1 there is no cross-program state dependency. Persistent state
    pointers stay fixed during eager calls and CUDA Graph capture/replay.
    """
    _require_no_grad_cuda(q, "q")
    if (q.dtype != torch.bfloat16 or q.ndim != 4 or q.shape[1:] != (1, 16, 128)
            or not q.is_contiguous() or q.shape[0] < 1):
        raise ValueError("q must be contiguous CUDA BF16 [batch, 1, 16, 128]")
    batch = q.shape[0]
    for name, tensor in (("k", k), ("v", v)):
        if (tensor.device != q.device or tensor.dtype != q.dtype or tensor.shape != q.shape
                or not tensor.is_contiguous()):
            raise ValueError(f"{name} must have q's contiguous CUDA BF16 shape")
    for name, tensor, dtype in (("decay", decay, torch.float32), ("beta", beta, torch.bfloat16)):
        if (tensor.device != q.device or tensor.shape != (batch, 1, 16)
                or tensor.dtype != dtype or not tensor.is_contiguous()):
            raise ValueError(f"{name} must be contiguous on q's CUDA device with shape [batch, 1, 16]")
    if (state.device != q.device or state.shape != (batch, 16, 128, 128)
            or state.dtype != torch.float32 or not state.is_contiguous()):
        raise ValueError("state must be contiguous CUDA FP32 [batch, 16, 128, 128]")
    output = torch.empty_like(v)
    # Reuse FLA's default BV=8, num_warps=1 and num_stages=3 exactly. Aliasing is
    # limited to the disjoint per-program state tile, never q/k/v or output.
    fused_recurrent_gated_delta_rule_fwd_kernel[(16, batch * 16)](
        q=q, k=k, v=v, g=decay, gk=None, gv=None, beta=beta,
        A_log=None, dt_bias=None, o=output, h0=state, ht=state,
        cu_seqlens=None, scale=128**-0.5, T=1, H=16, HV=16, K=128, V=128,
        BK=128, BV=8, IS_BETA_HEADWISE=True, USE_QK_L2NORM_IN_KERNEL=False,
        APPLY_BETA_SIGMOID=False, ALLOW_NEG_EIGVAL=False, STATE_V_FIRST=False,
        num_warps=1, num_stages=3,
    )
    return output

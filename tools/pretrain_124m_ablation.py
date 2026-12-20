#!/usr/bin/env python3
# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Ultra-fast standalone 124M 3-way matched pretraining script for ATSA vs baselines.

Strictly matched ~124.8M parameter architectures trained from scratch on identical
FineWeb-Edu 2.5B uint16 token streams, tokenizer, seed, schedule, and optimizer:
  1. `transformer`: Modern Transformer-124M (12x Gated-GQA + RoPE + SwiGLU + QK-RMSNorm)
  2. `hybrid`:      Single-Pass Hybrid-124M (9x GDN + 3x Gated-GQA, 3:1 ratio, no Sweep-2)
  3. `atsa`:        ATSA-124M (Pass 1: 9x GDN SourceEncoder + shared 3x GQA Sweep-1 +
                    exclusive 2-slot FP32 Prefix Memory; Pass 2: target-selective Sweep-2)

Engineered for maximum SM120 (RTX 5070 Ti 16 GiB) throughput (applied symmetrically to all 3 models):
- Pure BF16 compute with FP32 sensitive norms, reductions & exclusive prefix memory scan
- Custom SM120 Triton kernels (`tools/triton_124m_kernels.py`):
  * Liger-style 1-pass Fused Linear Cross-Entropy (`triton_ce_fwd` + `triton_ce_bwd_inplace`, zero backward logit recompute)
  * Fused Residual Add + RMSNorm across every block boundary
  * Fused strided QK-RMSNorm + RoPE (head-looped per token CTA, zero `.contiguous()` copy)
  * Fused strided GQA output gate `out * sigmoid(gate)` and GDN `w * rms(x) * silu(gate)`
  * Fused packed SwiGLU (`triton_swiglu_packed`) & fused GDN beta/decay
  * Single-pass FP32 Triton exclusive segmented affine prefix scan + exact reverse adjoint (ATSA)
- Direct `flash_attn_func` on `[B, T, H, D]` (zero transposes), FLA `chunk_gated_delta_rule`,
  zero-copy channels-last `causal_conv1d_fn`, fused QKV/KV/ZBA GEMMs
- Zero-sync ring-pinned H2D transfer, GPU-side micro-batch loss accumulation, fused FP32 AdamW
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import types
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src import runtime_config as runtime

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.triton_124m_kernels import (
    fused_linear_ce_124m,
    triton_add_rms_norm_124m,
    triton_exclusive_affine_scan_fp32,
    triton_gated_rms_norm_124m,
    triton_gdn_beta_decay_124m,
    triton_mul_sigmoid_124m,
    triton_rms_norm_124m,
    triton_rmsnorm_rope_124m,
    triton_swiglu_124m,
)


def _bootstrap_fla_namespace() -> bool:
    """Register fla/ops lightweight namespace without importing slow fla.layers."""
    if "fla" in sys.modules:
        return True
    spec = importlib.util.find_spec("fla")
    if spec is None or not spec.submodule_search_locations:
        return False
    roots = list(spec.submodule_search_locations)
    pkg = types.ModuleType("fla")
    pkg.__path__ = roots
    pkg.__package__ = "fla"
    pkg.__spec__ = spec
    pkg.__version__ = importlib.metadata.version("flash-linear-attention")
    sys.modules["fla"] = pkg
    for sub in ("ops", "modules"):
        mod = types.ModuleType(f"fla.{sub}")
        mod.__path__ = [os.path.join(root, sub) for root in roots]
        mod.__package__ = f"fla.{sub}"
        setattr(pkg, sub, mod)
        sys.modules[f"fla.{sub}"] = mod
    return True


_HAS_CUDA_GDN = False
try:
    if _bootstrap_fla_namespace():
        from causal_conv1d import causal_conv1d_fn as _causal_conv1d_fn
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _chunk_gated_delta_rule

        _HAS_CUDA_GDN = True
except Exception:
    _causal_conv1d_fn = None
    _chunk_gated_delta_rule = None

_HAS_FLASH_ATTN = False
try:
    from flash_attn import flash_attn_func as _flash_attn_func

    _HAS_FLASH_ATTN = True
except Exception:
    _flash_attn_func = None


# ---------------------------------------------------------------------------
# Configuration (exact parameter-matched ~124.8M specs)
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig124M:
    arch: str  # "transformer" | "hybrid" | "atsa" | "atsa_rms" | "atsa_vark" | "looped"
    vocab_size: int = 50304
    eot_token_id: int = 50256
    hidden_size: int = 768
    n_layers: int = 12
    n_q_heads: int = 12
    n_kv_heads: int = 4
    head_dim: int = 64
    rope_dim: int = 64
    rope_theta: float = 10_000.0
    ffn_dim: int = 2176
    gdn_heads: int = 12
    gdn_head_dim: int = 64
    memory_slots: int = 2
    memory_alpha: float = 0.1
    memory_rms_gate: bool = False
    n_loops: int = 1
    loop_specialized: bool = False
    max_loops: int = 4
    early_stop_eps: float = 0.0
    rms_eps: float = 1e-6


def make_124m_config(arch: str, *, vocab_size: int = 50304, hidden_size: int = 768, n_layers: int = 12) -> ModelConfig124M:
    """Return strictly parameter-matched (~124.8M) config for all 124M ablation architectures."""
    memory_alpha = 0.1
    memory_rms_gate = False
    n_loops = 1
    loop_specialized = False
    max_loops = 4
    early_stop_eps = 0.0
    if arch == "transformer":
        ffn = 2176 if hidden_size == 768 else max(64, (hidden_size * 17 // 6) // 32 * 32)
    elif arch == "hybrid":
        ffn = 1920 if hidden_size == 768 else max(64, (hidden_size * 5 // 2) // 32 * 32)
    elif arch == "looped":
        ffn = 1920 if hidden_size == 768 else max(64, (hidden_size * 5 // 2) // 32 * 32)
        n_loops = 2
    elif arch == "atsa":
        ffn = 1824 if hidden_size == 768 else max(64, (hidden_size * 19 // 8) // 32 * 32)
    elif arch == "atsa_rms":
        ffn = 1824 if hidden_size == 768 else max(64, (hidden_size * 19 // 8) // 32 * 32)
        memory_alpha = 1.0
        memory_rms_gate = True
    elif arch == "atsa_vark":
        ffn = 1824 if hidden_size == 768 else max(64, (hidden_size * 19 // 8) // 32 * 32)
        memory_alpha = 1.0
        memory_rms_gate = True
        n_loops = 4
        loop_specialized = True
        max_loops = 4
        early_stop_eps = 0.025
    else:
        raise ValueError(
            f"Unsupported arch={arch!r}; expected transformer|hybrid|looped|atsa|atsa_rms|atsa_vark"
        )

    n_q = max(4, hidden_size // 64)
    n_kv = max(2, n_q // 3) if n_q % 3 == 0 else max(2, n_q // 2)
    head_dim = hidden_size // n_q
    return ModelConfig124M(
        arch=arch,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        n_layers=n_layers,
        n_q_heads=n_q,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        rope_dim=head_dim,
        ffn_dim=ffn,
        gdn_heads=n_q,
        gdn_head_dim=head_dim,
        memory_alpha=memory_alpha,
        memory_rms_gate=memory_rms_gate,
        n_loops=n_loops,
        loop_specialized=loop_specialized,
        max_loops=max_loops,
        early_stop_eps=early_stop_eps,
    )


# ---------------------------------------------------------------------------
# Core Primitives (BF16 compute, FP32 norms & exclusive prefix memory scan)
# ---------------------------------------------------------------------------

def rms_norm_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    y = x.float()
    return y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_rms_norm_124m(x, self.weight, self.eps)


def precompute_rope_cos_sin(
    max_seq_len: int, rope_dim: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim))
    pos = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)  # [T, D/2]
    angles = torch.cat((freqs, freqs), dim=-1)  # [T, D]
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to x: [..., T, H, D] with cos/sin: [T, D] or [..., T, D]."""
    d_rope = cos.shape[-1]
    c = cos.to(x.dtype).unsqueeze(-2)
    s = sin.to(x.dtype).unsqueeze(-2)
    if d_rope == x.shape[-1]:
        x1, x2 = x.chunk(2, dim=-1)
        rot = torch.cat((-x2, x1), dim=-1)
        return x * c + rot * s
    part, rest = x[..., :d_rope], x[..., d_rope:]
    p1, p2 = part.chunk(2, dim=-1)
    rot = torch.cat((-p2, p1), dim=-1)
    return torch.cat((part * c + rot * s, rest), dim=-1)


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden, 2 * ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(triton_swiglu_124m(self.gate_up_proj(x)))


class GatedGQAAttention(nn.Module):
    """Fused Gated GQA with QK-RMSNorm+RoPE, single-GEMM projections, and direct FlashAttention-2."""

    def __init__(self, cfg: ModelConfig124M) -> None:
        super().__init__()
        self.n_q = cfg.n_q_heads
        self.n_kv = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, 2 * self.n_q * self.head_dim, bias=False)
        self.kv_proj = nn.Linear(cfg.hidden_size, 2 * self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_q * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_eps)

    def project_q_gate(
        self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, _ = h.shape
        q_raw, gate = self.q_proj(h).view(bsz, seqlen, self.n_q, 2 * self.head_dim).chunk(2, dim=-1)
        q = triton_rmsnorm_rope_124m(q_raw, self.q_norm.weight, cos, sin, self.q_norm.eps)
        return q, gate

    def project_kv(
        self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, _ = h.shape
        kv_dim = self.n_kv * self.head_dim
        k_raw, v_raw = self.kv_proj(h).split(kv_dim, dim=-1)
        k = triton_rmsnorm_rope_124m(
            k_raw.view(bsz, seqlen, self.n_kv, self.head_dim),
            self.k_norm.weight,
            cos,
            sin,
            self.k_norm.eps,
        )
        v = v_raw.view(bsz, seqlen, self.n_kv, self.head_dim)
        return k, v

    def project_local_kv(self, bank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project position-local 4-slot bank [B, T, 4, D] without inter-token RoPE."""
        bsz, seqlen, slots, _ = bank.shape
        kv_dim = self.n_kv * self.head_dim
        k_raw, v_raw = self.kv_proj(bank).split(kv_dim, dim=-1)
        k = self.k_norm(k_raw.view(bsz, seqlen, slots, self.n_kv, self.head_dim))
        v = v_raw.view(bsz, seqlen, slots, self.n_kv, self.head_dim)
        return k, v

    def causal_attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        is_causal_full: bool = True,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # q: [B, T_q, H_q, D_h], k/v: [B, T_k, H_kv, D_h]
        if (
            q.is_cuda
            and _HAS_FLASH_ATTN
            and _flash_attn_func is not None
            and q.dtype in (torch.bfloat16, torch.float16)
            and attn_mask is None
        ):
            return _flash_attn_func(q, k, v, causal=is_causal_full)
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        if attn_mask is not None:
            out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_mask, enable_gqa=True)
        else:
            out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=is_causal_full, enable_gqa=True)
        return out.transpose(1, 2)  # [B, T_q, H_q, D_h]

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = h.shape
        q_dim = 2 * self.n_q * self.head_dim
        kv_dim = self.n_kv * self.head_dim
        # Single fat GEMM reading h ONCE instead of 3 times
        w_qkv = torch.cat((self.q_proj.weight, self.kv_proj.weight), dim=0)
        qkv = F.linear(h, w_qkv)
        q_raw, gate = qkv[..., :q_dim].view(bsz, seqlen, self.n_q, 2 * self.head_dim).chunk(2, dim=-1)
        k_raw = qkv[..., q_dim : q_dim + kv_dim].view(bsz, seqlen, self.n_kv, self.head_dim)
        v = qkv[..., q_dim + kv_dim :].view(bsz, seqlen, self.n_kv, self.head_dim)
        q = triton_rmsnorm_rope_124m(q_raw, self.q_norm.weight, cos, sin, self.q_norm.eps)
        k = triton_rmsnorm_rope_124m(k_raw, self.k_norm.weight, cos, sin, self.k_norm.eps)
        out = self.causal_attend(q, k, v, is_causal_full=True)
        return self.o_proj(triton_mul_sigmoid_124m(out, gate))


class GatedDeltaNetLayer(nn.Module):
    """Fused Gated Delta Network linear-time recurrent layer (FLA + channels-last conv1d + Triton)."""

    def __init__(self, cfg: ModelConfig124M) -> None:
        super().__init__()
        self.n_heads = cfg.gdn_heads
        self.head_dim = cfg.gdn_head_dim
        self.inner_dim = self.n_heads * self.head_dim
        # 2 contiguous GEMMs: qkv (zero-copy channels-last into causal_conv1d) + fused z/b/a
        self.in_proj_qkv = nn.Linear(cfg.hidden_size, 3 * self.inner_dim, bias=False)
        self.in_proj_zba = nn.Linear(cfg.hidden_size, self.inner_dim + 2 * self.n_heads, bias=False)
        self.conv1d = nn.Conv1d(
            3 * self.inner_dim, 3 * self.inner_dim, kernel_size=4, groups=3 * self.inner_dim, bias=False
        )
        self.dt_bias = nn.Parameter(torch.zeros(self.n_heads))
        self.A_log = nn.Parameter(torch.empty(self.n_heads).uniform_(-2.0, -0.5))
        self.norm_weight = nn.Parameter(torch.ones(self.head_dim))
        self.out_proj = nn.Linear(self.inner_dim, cfg.hidden_size, bias=False)
        self.rms_eps = cfg.rms_eps

    def _cpu_delta_rule(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor
    ) -> torch.Tensor:
        """Exact causal sequential Gated Delta Rule fallback on CPU for unit tests."""
        bsz, seqlen, h, d = q.shape
        qf = F.normalize(q.float(), p=2, dim=-1) * (d ** -0.5)
        kf = F.normalize(k.float(), p=2, dim=-1)
        vf = v.float()
        gf = g.float().exp()  # [B, T, H]
        bf = beta.float()  # [B, T, H]
        state = torch.zeros((bsz, h, d, d), dtype=torch.float32, device=q.device)
        outs = []
        for t in range(seqlen):
            qt = qf[:, t]  # [B, H, D]
            kt = kf[:, t]
            vt = vf[:, t]
            gt = gf[:, t, :, None, None]
            bt = bf[:, t, :, None]
            state = state * gt
            v_pred = torch.einsum("bhij,bhj->bhi", state, kt)
            delta = bt * (vt - v_pred)
            state = state + torch.einsum("bhi,bhj->bhij", delta, kt)
            out_t = torch.einsum("bhij,bhj->bhi", state, qt)
            outs.append(out_t)
        return torch.stack(outs, dim=1).to(q.dtype)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = h.shape
        raw_qkv = self.in_proj_qkv(h)  # [B, T, 3*inner], contiguous
        raw_zba = self.in_proj_zba(h)  # [B, T, inner + 2*H]
        raw_z, raw_b, raw_a = raw_zba.split((self.inner_dim, self.n_heads, self.n_heads), dim=-1)

        if h.is_cuda and _HAS_CUDA_GDN and _causal_conv1d_fn is not None:
            # Zero-copy channels-last layout: raw_qkv.transpose(1, 2) has stride(1) == 1
            conv_w = self.conv1d.weight[:, 0].to(raw_qkv.dtype)
            convolved = _causal_conv1d_fn(raw_qkv.transpose(1, 2), conv_w, activation="silu").transpose(1, 2)
        else:
            conv_in = F.pad(raw_qkv.transpose(1, 2), (3, 0))
            convolved = F.silu(F.conv1d(conv_in, self.conv1d.weight, groups=3 * self.inner_dim)).transpose(1, 2)

        q, k, v = (p.reshape(bsz, seqlen, self.n_heads, self.head_dim) for p in convolved.chunk(3, dim=-1))
        beta, decay = triton_gdn_beta_decay_124m(
            raw_b, raw_a, self.A_log, self.dt_bias, beta_dtype=q.dtype if h.is_cuda else torch.float32
        )

        if h.is_cuda and _HAS_CUDA_GDN and _chunk_gated_delta_rule is not None:
            out, _ = _chunk_gated_delta_rule(
                q,
                k,
                v,
                g=decay,
                beta=beta,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            out = self._cpu_delta_rule(q, k, v, decay, beta)

        z = raw_z.view(bsz, seqlen, self.n_heads, self.head_dim)
        normed_flat = triton_gated_rms_norm_124m(out, z, self.norm_weight, self.rms_eps)
        return self.out_proj(normed_flat)


class TransformerBlock124M(nn.Module):
    def __init__(self, cfg: ModelConfig124M, *, use_gdn: bool) -> None:
        super().__init__()
        self.use_gdn = use_gdn
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.mixer: nn.Module = GatedDeltaNetLayer(cfg) if use_gdn else GatedGQAAttention(cfg)
        self.mlp = SwiGLUMLP(cfg.hidden_size, cfg.ffn_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = self.input_layernorm(x)
        delta = self.mixer(h) if self.use_gdn else self.mixer(h, cos, sin)
        u, h2 = triton_add_rms_norm_124m(
            x, delta, self.post_attention_layernorm.weight, self.post_attention_layernorm.eps
        )
        return u + self.mlp(h2)


# ---------------------------------------------------------------------------
# ATSA-Specific Modules: Controller124M & Exclusive FP32 MemoryCell124M
# ---------------------------------------------------------------------------

def batched_exclusive_affine_prefix_scan_fp32(
    beta: torch.Tensor, payload: torch.Tensor, is_start: torch.Tensor
) -> torch.Tensor:
    """Exact single-pass FP32 exclusive segmented affine prefix scan (CUDA Triton + CPU adjoint ref)."""
    return triton_exclusive_affine_scan_fp32(beta, payload, is_start)


class MemoryCell124M(nn.Module):
    """Exclusive 2-slot FP32 Prefix Memory Cell matching ATSA's exact equations.

    When `cfg.memory_rms_gate` is enabled (`atsa_rms`), preserves the bounded tanh write payload
    for FP32 EMA scan stability (Proposition 1) while lifting the fixed-alpha / tanh read ceiling
    via a unit-RMS linear readout, decoupled read gate, and learnable per-channel RMS-matched gain.
    """

    def __init__(self, cfg: ModelConfig124M) -> None:
        super().__init__()
        self.slots = cfg.memory_slots
        self.rms_gate = bool(cfg.memory_rms_gate)
        self.inv_sqrt_d = 1.0 / math.sqrt(cfg.hidden_size)
        self.slot_code = nn.Parameter(torch.randn(cfg.memory_slots, cfg.hidden_size) * 0.02)
        self.gate_weight = nn.Parameter(torch.zeros(cfg.hidden_size))
        self.gate_bias = nn.Parameter(torch.full((), -2.0))
        self.projection = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        if self.rms_gate:
            self.read_gate_weight = nn.Parameter(torch.zeros(cfg.hidden_size))
            self.read_gate_bias = nn.Parameter(torch.zeros(()))
            self.mem_gain = nn.Parameter(torch.full((cfg.hidden_size,), 0.25))
        self.rms_eps = cfg.rms_eps

    def _gate(self, z_fp32: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid((z_fp32 * self.gate_weight.float()).sum(dim=-1) * self.inv_sqrt_d + self.gate_bias.float())

    def _read_gate(self, z_fp32: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(
            (z_fp32 * self.read_gate_weight.float()).sum(dim=-1) * self.inv_sqrt_d + self.read_gate_bias.float()
        )

    def _payload(self, z_fp32: torch.Tensor) -> torch.Tensor:
        return torch.tanh(F.linear(z_fp32.to(self.projection.weight.dtype), self.projection.weight).float())

    def writes(self, roots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = rms_norm_fp32(roots, self.rms_eps)
        pay = self._payload(q)
        rate = self._gate(q)
        keys = rms_norm_fp32(self.slot_code.float(), self.rms_eps)  # [S, D]
        scores = torch.einsum("btd,sd->bts", q, keys) * self.inv_sqrt_d
        addr = scores.softmax(dim=-1)
        return rate.unsqueeze(-1) * addr, pay

    def read(self, query_fp32: torch.Tensor, bank_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # query_fp32: [B, M, D], bank_fp32: [B, M, S, D]
        addresses = bank_fp32 + self.slot_code.float()[None, None, :, :]
        keys = rms_norm_fp32(addresses, self.rms_eps)
        scores = (query_fp32.unsqueeze(-2) * keys).sum(dim=-1) * self.inv_sqrt_d  # [B, M, S]
        val = (scores.softmax(dim=-1).unsqueeze(-1) * addresses).sum(dim=-2)  # [B, M, D]
        if self.rms_gate:
            raw = F.linear(
                rms_norm_fp32(val, self.rms_eps).to(self.projection.weight.dtype),
                self.projection.weight,
            ).float()
            return rms_norm_fp32(raw, self.rms_eps), self._read_gate(query_fp32)
        return self._payload(rms_norm_fp32(val, self.rms_eps)), self._gate(query_fp32)


class Controller124M(nn.Module):
    """Single-root (W=1) workspace controller for ATSA-124M."""

    def __init__(self, cfg: ModelConfig124M, n_proc: int) -> None:
        super().__init__()
        d = cfg.hidden_size
        self.inv_sqrt_d = 1.0 / math.sqrt(d)
        self.rms_eps = cfg.rms_eps
        self.goal = nn.Linear(d, d, bias=False)
        self.payload = nn.Linear(d, d, bias=False)
        self.terminal = nn.Linear(d, d, bias=False)
        self.role0 = nn.Parameter(torch.zeros(d))
        self.slot = nn.Parameter(torch.randn(2, d) * 0.02)
        self.mix = nn.ModuleList([nn.Linear(d, cfg.n_q_heads, bias=True) for _ in range(n_proc)])
        self.goal_gate_weight = nn.Parameter(torch.zeros(d))
        self.goal_gate_bias = nn.Parameter(torch.full((), -1.0))
        self.strength_weight = nn.Parameter(torch.zeros(d))
        self.strength_bias = nn.Parameter(torch.full((), -1.0))
        self.address = nn.Linear(d, 2, bias=True)
        self.terminal_gate_logit = nn.Parameter(torch.full((), -2.0))
        self.loop_specialized = bool(cfg.loop_specialized)
        self.max_loops = max(2, int(cfg.max_loops))
        if self.loop_specialized:
            self.inv_sqrt_2d = 1.0 / math.sqrt(2.0 * d)
            self.loop_step_embed = nn.Parameter(torch.zeros(self.max_loops, d))
            self.loop_query_embed = nn.Parameter(torch.zeros(self.max_loops, n_proc, d))
            # Indexed by `loop_i - 1` for loop_i in 1..max_loops-1 so every parameter is active
            self.loop_refine_weight = nn.Parameter(torch.zeros(self.max_loops - 1, 2 * d))
            self.loop_refine_bias = nn.Parameter(torch.full((self.max_loops - 1,), -2.2))

    def initialize_root(self, evidence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g0 = torch.tanh(self.goal(rms_norm_fp32(evidence, self.rms_eps).to(evidence.dtype)).float() + self.role0.float()).to(evidence.dtype)
        r0 = (evidence.float() + 0.1 * g0.float() + self.role0.float()).to(evidence.dtype)
        c0 = evidence.new_zeros((*evidence.shape[:-1], 2, evidence.shape[-1]))
        return r0, g0, c0

    def trajectory_snapshot(self, r: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return rms_norm_fp32(r.float() + 0.1 * g.float(), self.rms_eps).to(r.dtype).unsqueeze(-2)

    def local_bank(
        self,
        r: torch.Tensor,
        g: torch.Tensor,
        c: torch.Tensor,
        traj_bank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        base = torch.cat((r.unsqueeze(-2), g.unsqueeze(-2), c + self.slot.to(c.dtype)), dim=-2)
        if traj_bank is not None:
            return torch.cat((base, traj_bank.to(base.dtype)), dim=-2)
        return base

    def loop_step_embedding(self, loop_i: int, dtype: torch.dtype) -> torch.Tensor | None:
        if not self.loop_specialized:
            return None
        slot = min(max(0, int(loop_i)), self.max_loops - 1)
        return self.loop_step_embed[slot].to(dtype=dtype)

    def loop_query_embedding(self, loop_i: int, substep_idx: int, dtype: torch.dtype) -> torch.Tensor | None:
        if not self.loop_specialized:
            return None
        slot = min(max(0, int(loop_i)), self.max_loops - 1)
        return self.loop_query_embed[slot, substep_idx].to(dtype=dtype)

    def apply_loop_refinement(
        self,
        loop_i: int,
        r_in: torch.Tensor,
        g_in: torch.Tensor,
        c_in: torch.Tensor,
        r_out: torch.Tensor,
        g_out: torch.Tensor,
        c_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.loop_specialized or loop_i <= 0:
            return r_out, g_out, c_out
        slot = min(int(loop_i) - 1, self.max_loops - 2)
        z_in = rms_norm_fp32(r_in, self.rms_eps)
        delta_r = rms_norm_fp32(r_out.float() - r_in.float(), self.rms_eps)
        feat = torch.cat((z_in, delta_r), dim=-1)
        w = self.loop_refine_weight[slot].float()
        b = self.loop_refine_bias[slot].float()
        gate = torch.sigmoid((feat * w).sum(dim=-1, keepdim=True) * self.inv_sqrt_2d + b)
        r_new = ((1.0 - gate) * r_in.float() + gate * r_out.float()).to(r_out.dtype)
        g_new = ((1.0 - gate) * g_in.float() + gate * g_out.float()).to(g_out.dtype)
        gate_c = gate.unsqueeze(-2)
        c_new = ((1.0 - gate_c) * c_in.float() + gate_c * c_out.float()).to(c_out.dtype)
        return r_new, g_new, c_new

    def mix_heads(self, r: torch.Tensor, g: torch.Tensor, temporal: torch.Tensor, local: torch.Tensor, idx: int) -> torch.Tensor:
        z = rms_norm_fp32(r + 0.1 * g, self.rms_eps).to(r.dtype)
        eta = (1e-4 + (1.0 - 2e-4) * self.mix[idx](z).float().sigmoid()).unsqueeze(-1)
        return ((1.0 - eta) * temporal.float() + eta * local.float()).to(r.dtype)

    def update_goal(self, r: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        z = rms_norm_fp32(r + g, self.rms_eps)
        gamma = torch.sigmoid((z * self.goal_gate_weight.float()).sum(dim=-1, keepdim=True) * self.inv_sqrt_d + self.goal_gate_bias.float())
        target = torch.tanh(self.goal(rms_norm_fp32(r, self.rms_eps).to(r.dtype)).float() + self.role0.float())
        return ((1.0 - gamma) * g.float() + gamma * target).to(g.dtype)

    def write_scratch(self, r_next: torch.Tensor, old_g: torch.Tensor, old_c: torch.Tensor) -> torch.Tensor:
        z = rms_norm_fp32(r_next + old_g, self.rms_eps)
        rho = torch.sigmoid((z * self.strength_weight.float()).sum(dim=-1, keepdim=True) * self.inv_sqrt_d + self.strength_bias.float())
        addr = self.address(z.to(r_next.dtype)).float().softmax(dim=-1)
        pay = torch.tanh(self.payload(z.to(r_next.dtype)).float())
        w = (rho * addr).unsqueeze(-1)
        return ((1.0 - w) * old_c.float() + w * pay.unsqueeze(-2)).to(old_c.dtype)

    def terminal_read(self, r: torch.Tensor, g: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        bank = c + self.slot.to(c.dtype)
        q = rms_norm_fp32(r + g, self.rms_eps)
        k = rms_norm_fp32(bank, self.rms_eps)
        scores = (k * q.unsqueeze(-2)).sum(dim=-1) * self.inv_sqrt_d
        val = (scores.softmax(dim=-1).unsqueeze(-1) * bank.float()).sum(dim=-2).to(r.dtype)
        proj = self.terminal(val)
        return (r.float() + self.terminal_gate_logit.float().sigmoid() * proj.float()).to(r.dtype)


# ---------------------------------------------------------------------------
# Unified 124M Language Models (Transformer, Single-Pass Hybrid, ATSA)
# ---------------------------------------------------------------------------

class Base124MLM(nn.Module):
    def __init__(self, cfg: ModelConfig124M) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.final_norm = RMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        self._rope_cache: tuple[int, torch.device, torch.Tensor, torch.Tensor] | None = None

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._rope_cache is None or self._rope_cache[0] < seq_len or self._rope_cache[1] != device:
            cap = max(seq_len, 2048)
            cos, sin = precompute_rope_cos_sin(cap, self.cfg.rope_dim, self.cfg.rope_theta, device)
            self._rope_cache = (cap, device, cos, sin)
        _, _, cos, sin = self._rope_cache
        return cos[:seq_len], sin[:seq_len]

    def _init_weights(self) -> None:
        std = 0.02
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=std)
        # Residual output scaling 1/sqrt(2*L)
        res_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "out_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, mean=0.0, std=res_std)


class SinglePass124MLM(Base124MLM):
    """Covers both Modern Transformer-124M (all GQA) and Single-Pass Hybrid-124M (3:1 GDN:GQA)."""

    def __init__(self, cfg: ModelConfig124M) -> None:
        super().__init__(cfg)
        if cfg.arch == "transformer":
            layer_is_gdn = [False] * cfg.n_layers
        elif cfg.arch == "hybrid":
            # 3:1 GDN:GQA pattern: GQA at indices 3, 7, 11 (every 4th layer)
            layer_is_gdn = [(i % 4 != 3) for i in range(cfg.n_layers)]
        else:
            raise ValueError(f"SinglePass124MLM does not handle arch={cfg.arch}")
        self.layers = nn.ModuleList([TransformerBlock124M(cfg, use_gdn=g) for g in layer_is_gdn])
        self._init_weights()

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        cos, sin = self._get_rope(input_ids.shape[1], input_ids.device)
        n_layers = len(self.layers)
        h = self.layers[0].input_layernorm(x)
        for idx, blk in enumerate(self.layers):
            delta = blk.mixer(h) if blk.use_gdn else blk.mixer(h, cos, sin)
            u, h2 = triton_add_rms_norm_124m(
                x, delta, blk.post_attention_layernorm.weight, blk.post_attention_layernorm.eps
            )
            mlp_out = blk.mlp(h2)
            if idx + 1 < n_layers:
                nxt = self.layers[idx + 1]
                x, h = triton_add_rms_norm_124m(u, mlp_out, nxt.input_layernorm.weight, nxt.input_layernorm.eps)
            else:
                x, h = triton_add_rms_norm_124m(u, mlp_out, self.final_norm.weight, self.final_norm.eps)
        return h

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids))


class LoopedHybrid124MLM(Base124MLM):
    """Parameter-matched Homogeneous 2-Loop 3:1 Hybrid-124M baseline (Ouro-style full-sequence loop)."""

    def __init__(self, cfg: ModelConfig124M) -> None:
        super().__init__(cfg)
        self.n_loops = max(2, int(cfg.n_loops))
        layer_is_gdn = [(i % 4 != 3) for i in range(cfg.n_layers)]
        self.layers = nn.ModuleList([TransformerBlock124M(cfg, use_gdn=g) for g in layer_is_gdn])
        self.loop_embed = nn.Parameter(torch.zeros(self.n_loops, cfg.hidden_size))
        self._init_weights()

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        cos, sin = self._get_rope(input_ids.shape[1], input_ids.device)
        n_layers = len(self.layers)
        for loop_idx in range(self.n_loops):
            x = x + self.loop_embed[loop_idx].to(x.dtype)
            h = self.layers[0].input_layernorm(x)
            for idx, blk in enumerate(self.layers):
                delta = blk.mixer(h) if blk.use_gdn else blk.mixer(h, cos, sin)
                u, h2 = triton_add_rms_norm_124m(
                    x, delta, blk.post_attention_layernorm.weight, blk.post_attention_layernorm.eps
                )
                mlp_out = blk.mlp(h2)
                if idx + 1 < n_layers:
                    nxt = self.layers[idx + 1]
                    x, h = triton_add_rms_norm_124m(u, mlp_out, nxt.input_layernorm.weight, nxt.input_layernorm.eps)
                else:
                    x = u + mlp_out
        return self.final_norm(x)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids))

    def trace_frontier_states(
        self,
        input_ids: torch.Tensor,
        *,
        intervene_channel: str | None = None,
        intervene_delta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Differentiable per-loop frontier trace for tools/atsa_jlens.py."""
        ids = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
        seqlen = int(ids.shape[1])
        frontier = seqlen - 1
        cos, sin = self._get_rope(seqlen, ids.device)
        states: dict[str, torch.Tensor] = {}

        x = self.embed_tokens(ids)
        gqa_indices = [i for i, blk in enumerate(self.layers) if not blk.use_gdn]
        for loop_idx in range(self.n_loops):
            tag = f"loop{loop_idx + 1}"
            x = x + self.loop_embed[loop_idx].to(x.dtype)
            if loop_idx > 0:
                ch_in = f"{tag}_in"
                if intervene_channel == ch_in and intervene_delta is not None:
                    x = x.clone()
                    x[0, frontier] = x[0, frontier] + intervene_delta.to(x.dtype)
                states[ch_in] = x[0, frontier]
            for idx, blk in enumerate(self.layers):
                x = blk(x, cos, sin)
                if idx in gqa_indices:
                    pos_gqa = gqa_indices.index(idx) + 1
                    ch = f"{tag}_gqa{pos_gqa}"
                    if intervene_channel == ch and intervene_delta is not None:
                        x = x.clone()
                        x[0, frontier] = x[0, frontier] + intervene_delta.to(x.dtype)
                    states[ch] = x[0, frontier]
            ch_out = f"{tag}_out"
            if intervene_channel == ch_out and intervene_delta is not None:
                x = x.clone()
                x[0, frontier] = x[0, frontier] + intervene_delta.to(x.dtype)
            states[ch_out] = x[0, frontier]

        states["final_hidden"] = self.final_norm(x)[0, frontier]
        return states


class ATSA124MLM(Base124MLM):
    """Asymmetric Two-Sweep Architecture (124M) with exclusive FP32 Prefix Memory & shared Procedure."""

    def __init__(self, cfg: ModelConfig124M) -> None:
        super().__init__(cfg)
        n_proc = max(1, cfg.n_layers // 4)
        n_src = cfg.n_layers - n_proc
        self.source_layers = nn.ModuleList([TransformerBlock124M(cfg, use_gdn=True) for _ in range(n_src)])
        self.procedure = nn.ModuleList([TransformerBlock124M(cfg, use_gdn=False) for _ in range(n_proc)])
        self.controller = Controller124M(cfg, n_proc)
        self.memory = MemoryCell124M(cfg)
        self.alpha = float(cfg.memory_alpha)
        self.sweep2_num_loops = max(1, int(cfg.n_loops))
        self.sweep2_early_stop_eps = max(0.0, float(cfg.early_stop_eps))
        self.last_mean_token_loops: float = 1.0
        self.last_executed_loops: int = 1
        self.last_loop_deltas: list[float] = []
        self._init_weights()

    def _local_gqa_4slot(
        self, q: torch.Tensor, lk: torch.Tensor, lv: torch.Tensor
    ) -> torch.Tensor:
        # q: [B, T, H_q, D_h], lk/lv: [B, T, S, H_kv, D_h] (S = 4 + traj_slots)
        bsz, seqlen, hq, dh = q.shape
        hkv = lk.shape[3]
        g = hq // hkv
        qg = q.float().view(bsz, seqlen, hkv, g, dh)
        kf = lk.float().permute(0, 1, 3, 4, 2)  # [B, T, H_kv, D_h, S]
        vf = lv.float().permute(0, 1, 3, 2, 4)  # [B, T, H_kv, S, D_h]
        scores = torch.matmul(qg, kf) * (dh ** -0.5)  # [B, T, H_kv, g, S]
        probs = scores.softmax(dim=-1)
        out = torch.matmul(probs, vf)  # [B, T, H_kv, g, D_h]
        return out.to(q.dtype).reshape(bsz, seqlen, hq, dh)

    def _run_procedure_substep(
        self,
        idx: int,
        r: torch.Tensor,
        g: torch.Tensor,
        c: torch.Tensor,
        k_arch: torch.Tensor,
        v_arch: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        *,
        is_causal_full: bool = True,
        attn_mask: torch.Tensor | None = None,
        traj_bank: torch.Tensor | None = None,
        loop_i: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        blk = self.procedure[idx]
        attn: GatedGQAAttention = blk.mixer  # type: ignore[assignment]
        q_emb = self.controller.loop_query_embedding(loop_i, idx, r.dtype) if loop_i is not None else None
        r_q = (r + q_emb) if q_emb is not None else r
        q_in = blk.input_layernorm(r_q + 0.1 * g)
        q, gate = attn.project_q_gate(q_in, cos_q, sin_q)

        temporal = attn.causal_attend(q, k_arch, v_arch, is_causal_full=is_causal_full, attn_mask=attn_mask)

        bank = self.controller.local_bank(r, g, c, traj_bank=traj_bank)
        lk, lv = attn.project_local_kv(blk.input_layernorm(bank))
        local = self._local_gqa_4slot(q, lk, lv)

        mixed = self.controller.mix_heads(r, g, temporal, local, idx)
        delta = attn.o_proj(triton_mul_sigmoid_124m(mixed, gate))
        u, h2 = triton_add_rms_norm_124m(
            r, delta, blk.post_attention_layernorm.weight, blk.post_attention_layernorm.eps
        )
        r_next = u + blk.mlp(h2)
        g_next = self.controller.update_goal(r, g)
        c_next = self.controller.write_scratch(r_next, g, c)
        return r_next, g_next, c_next

    def _run_pass2_loops(
        self,
        r2: torch.Tensor,
        g2: torch.Tensor,
        c2: torch.Tensor,
        archive: list[tuple[torch.Tensor, torch.Tensor]],
        cos_m: torch.Tensor,
        sin_m: torch.Tensor,
        *,
        is_causal_full: bool,
        attn_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Pass-2 shared Procedure blocks with optional Loop-Specialized Adaptive-K halting."""
        if not self.controller.loop_specialized and self.sweep2_num_loops <= 1:
            for idx in range(len(self.procedure)):
                ka, va = archive[idx]
                r2, g2, c2 = self._run_procedure_substep(
                    idx, r2, g2, c2, ka, va, cos_m, sin_m, is_causal_full=is_causal_full, attn_mask=attn_mask
                )
            self.last_executed_loops = 1
            self.last_mean_token_loops = 1.0
            self.last_loop_deltas = []
            return r2, g2, c2

        num_loops = max(1, int(self.sweep2_num_loops))
        eps = max(0.0, float(self.sweep2_early_stop_eps))
        use_adaptive = eps > 0.0 and num_loops > 1
        bsz, m_tok = int(r2.shape[0]), int(r2.shape[1])
        converged = torch.zeros((bsz, m_tok), dtype=torch.bool, device=r2.device) if use_adaptive else None
        tok_loops = torch.zeros((bsz, m_tok), dtype=torch.int32, device=r2.device) if use_adaptive else None
        traj_slots: list[torch.Tensor] = []
        deltas: list[float] = []
        executed = 0

        for loop_i in range(num_loops):
            r_frozen, g_frozen, c_frozen = r2, g2, c2
            r_prev = r2.detach()
            r_in, g_in, c_in = r2, g2, c2
            traj_bank = torch.cat(traj_slots, dim=-2) if traj_slots else None
            step_emb = self.controller.loop_step_embedding(loop_i, r2.dtype)
            if step_emb is not None:
                r2 = r2 + step_emb

            for idx in range(len(self.procedure)):
                ka, va = archive[idx]
                r2, g2, c2 = self._run_procedure_substep(
                    idx,
                    r2,
                    g2,
                    c2,
                    ka,
                    va,
                    cos_m,
                    sin_m,
                    is_causal_full=is_causal_full,
                    attn_mask=attn_mask,
                    traj_bank=traj_bank,
                    loop_i=loop_i,
                )

            if loop_i > 0:
                r2, g2, c2 = self.controller.apply_loop_refinement(
                    loop_i, r_in, g_in, c_in, r2, g2, c2
                )

            if converged is not None and loop_i > 1:
                act_3d = (~converged).unsqueeze(-1)
                act_4d = act_3d.unsqueeze(-1)
                r2 = torch.where(act_3d, r2, r_frozen)
                g2 = torch.where(act_3d, g2, g_frozen)
                c2 = torch.where(act_4d, c2, c_frozen)

            if self.controller.loop_specialized and loop_i < num_loops - 1:
                traj_slots.append(self.controller.trajectory_snapshot(r2, g2))

            executed = loop_i + 1
            if tok_loops is not None:
                if loop_i == 0:
                    tok_loops.fill_(1)
                else:
                    tok_loops.add_((~converged).to(torch.int32))

            if loop_i >= 1:
                with torch.no_grad():
                    rel = (r2.detach() - r_prev).float().norm(dim=-1) / (
                        r2.detach().float().norm(dim=-1) + 1e-6
                    )
                    deltas.append(float(rel.mean().item()))
                    if converged is not None:
                        converged = converged | (rel < eps)
                        if bool(converged.all().item()):
                            break

        self.last_executed_loops = executed
        self.last_mean_token_loops = (
            float(tok_loops.float().mean().item()) if tok_loops is not None else float(executed)
        )
        self.last_loop_deltas = deltas
        return r2, g2, c2

    def _compute_is_start(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seqlen = input_ids.shape
        is_start = torch.zeros((bsz, seqlen), dtype=torch.bool, device=input_ids.device)
        is_start[:, 0] = True
        if seqlen > 1:
            is_start[:, 1:] = input_ids[:, :-1] == self.cfg.eot_token_id
        return is_start

    def _compute_mem_contrib(
        self, r1_m: torch.Tensor, g1_m: torch.Tensor, bank_m: torch.Tensor
    ) -> torch.Tensor:
        mem_q = rms_norm_fp32(r1_m.float() + 0.1 * g1_m.float(), self.cfg.rms_eps)
        mem_pay, mem_rate = self.memory.read(mem_q, bank_m)
        if self.cfg.memory_rms_gate:
            r_rms = r1_m.float().square().mean(dim=-1, keepdim=True).add(self.cfg.rms_eps).sqrt().detach()
            return self.alpha * r_rms * self.memory.mem_gain.float() * mem_rate.unsqueeze(-1) * mem_pay
        return self.alpha * mem_rate.unsqueeze(-1) * mem_pay

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        target_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seqlen = input_ids.shape
        cos, sin = self._get_rope(seqlen, input_ids.device)
        x = self.embed_tokens(input_ids)

        # Pass 1: Linear-time Source Encoder (fused Add+RMSNorm chain across all 9 GDN blocks)
        n_src = len(self.source_layers)
        h = self.source_layers[0].input_layernorm(x)
        for idx, blk in enumerate(self.source_layers):
            delta = blk.mixer(h)
            u, h2 = triton_add_rms_norm_124m(
                x, delta, blk.post_attention_layernorm.weight, blk.post_attention_layernorm.eps
            )
            mlp_out = blk.mlp(h2)
            if idx + 1 < n_src:
                nxt = self.source_layers[idx + 1]
                x, h = triton_add_rms_norm_124m(u, mlp_out, nxt.input_layernorm.weight, nxt.input_layernorm.eps)
            else:
                x = u + mlp_out
        evidence = x

        # Shared causal KV archive projected ONCE for all Procedure blocks
        archive = [
            blk.mixer.project_kv(blk.input_layernorm(evidence), cos, sin)  # type: ignore[union-attr]
            for blk in self.procedure
        ]

        # Pass 1: Dense Sweep 1
        r1, g1, c1 = self.controller.initialize_root(evidence)
        for idx in range(len(self.procedure)):
            ka, va = archive[idx]
            r1, g1, c1 = self._run_procedure_substep(idx, r1, g1, c1, ka, va, cos, sin, is_causal_full=True)
        roots1 = self.controller.terminal_read(r1, g1, c1)

        # Exclusive 2-slot FP32 Prefix Memory
        is_start = self._compute_is_start(input_ids)
        beta, pay = self.memory.writes(roots1)
        prefix = batched_exclusive_affine_prefix_scan_fp32(beta, pay, is_start)  # [B, T, 2, D] FP32

        # Pass 2: Target-selective gather (or full [B, T] during dense pretraining)
        if target_indices is None:
            r1_m, g1_m, c1_m, bank_m = r1, g1, c1, prefix
            cos_m, sin_m = cos, sin
            is_full = True
            attn_mask = None
        else:
            # target_indices: 1D [M] sorted positions shared across batch
            r1_m = r1[:, target_indices]
            g1_m = g1[:, target_indices]
            c1_m = c1[:, target_indices]
            bank_m = prefix[:, target_indices]
            cos_m = cos[target_indices]
            sin_m = sin[target_indices]
            is_full = False
            key_pos = torch.arange(seqlen, device=input_ids.device)[None, :]
            attn_mask = key_pos <= target_indices[:, None]  # [M, T]

        mem_contrib = self._compute_mem_contrib(r1_m, g1_m, bank_m)
        r2 = (r1_m.float() + mem_contrib).to(r1_m.dtype)
        g2, c2 = g1_m, c1_m

        # Pass 2: Re-entrant Sweep 2 (single-loop or Loop-Specialized Adaptive-K) over shared archive
        r2, g2, c2 = self._run_pass2_loops(
            r2, g2, c2, archive, cos_m, sin_m, is_causal_full=is_full, attn_mask=attn_mask
        )
        return self.final_norm(self.controller.terminal_read(r2, g2, c2))

    def forward(self, input_ids: torch.Tensor, *, target_indices: torch.Tensor | None = None) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids, target_indices=target_indices))

    def trace_frontier_states(
        self,
        input_ids: torch.Tensor,
        *,
        intervene_channel: str | None = None,
        intervene_delta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Differentiable single-prompt trace exposing all ATSA channels for tools/atsa_jlens.py."""
        if input_ids.ndim == 1:
            ids = input_ids.unsqueeze(0)
        else:
            ids = input_ids
        seqlen = int(ids.shape[1])
        frontier = seqlen - 1
        cos, sin = self._get_rope(seqlen, ids.device)
        states: dict[str, torch.Tensor] = {}

        x = self.embed_tokens(ids)
        for blk in self.source_layers:
            x = blk(x, cos, sin)
        evidence = x
        if intervene_channel == "evidence" and intervene_delta is not None:
            ev_mod = evidence.clone()
            ev_mod[0, frontier] = ev_mod[0, frontier] + intervene_delta.to(evidence.dtype)
            evidence = ev_mod
        states["evidence"] = evidence[0, frontier]

        archive = [
            blk.mixer.project_kv(blk.input_layernorm(evidence), cos, sin)  # type: ignore[union-attr]
            for blk in self.procedure
        ]
        r1, g1, c1 = self.controller.initialize_root(evidence)
        for idx in range(len(self.procedure)):
            ka, va = archive[idx]
            r1, g1, c1 = self._run_procedure_substep(idx, r1, g1, c1, ka, va, cos, sin, is_causal_full=True)
            ch = f"sweep1_s{idx + 1}"
            if intervene_channel == ch and intervene_delta is not None:
                r1 = r1.clone()
                r1[0, frontier] = r1[0, frontier] + intervene_delta.to(r1.dtype)
            states[ch] = r1[0, frontier]

        roots1 = self.controller.terminal_read(r1, g1, c1)
        if intervene_channel == "sweep1_root" and intervene_delta is not None:
            roots1 = roots1.clone()
            roots1[0, frontier] = roots1[0, frontier] + intervene_delta.to(roots1.dtype)
        states["sweep1_root"] = roots1[0, frontier]

        is_start = self._compute_is_start(ids)
        beta, pay = self.memory.writes(roots1)
        prefix = batched_exclusive_affine_prefix_scan_fp32(beta, pay, is_start)
        bank_f = prefix[:, frontier : frontier + 1].clone()  # [1, 1, 2, D]
        if intervene_channel == "mem_slot0" and intervene_delta is not None:
            bank_f[0, 0, 0] = bank_f[0, 0, 0] + intervene_delta.float()
        elif intervene_channel == "mem_slot1" and intervene_delta is not None:
            bank_f[0, 0, 1] = bank_f[0, 0, 1] + intervene_delta.float()
        states["mem_slot0"] = bank_f[0, 0, 0]
        states["mem_slot1"] = bank_f[0, 0, 1]

        r1_f = r1[:, frontier : frontier + 1]
        g1_f = g1[:, frontier : frontier + 1]
        c1_f = c1[:, frontier : frontier + 1]
        mem_contrib = self._compute_mem_contrib(r1_f, g1_f, bank_f)  # [1, 1, D]
        if intervene_channel == "mem_read" and intervene_delta is not None:
            mem_contrib = mem_contrib + intervene_delta.float()[None, None, :]
        states["mem_read"] = mem_contrib[0, 0]

        r2 = (r1_f.float() + mem_contrib).to(r1_f.dtype)
        if intervene_channel == "sweep2_in" and intervene_delta is not None:
            r2 = r2 + intervene_delta.to(r2.dtype)[None, None, :]
        states["sweep2_in"] = r2[0, 0]

        g2, c2 = g1_f, c1_f
        cos_f, sin_f = cos[frontier : frontier + 1], sin[frontier : frontier + 1]
        if self.controller.loop_specialized or self.sweep2_num_loops > 1:
            num_loops = max(1, int(self.sweep2_num_loops))
            eps = max(0.0, float(self.sweep2_early_stop_eps))
            traj_slots: list[torch.Tensor] = []
            for loop_i in range(num_loops):
                r_prev = r2.detach()
                r_in, g_in, c_in = r2, g2, c2
                traj_bank = torch.cat(traj_slots, dim=-2) if traj_slots else None
                step_emb = self.controller.loop_step_embedding(loop_i, r2.dtype)
                if step_emb is not None:
                    r2 = r2 + step_emb
                for idx in range(len(self.procedure)):
                    ka, va = archive[idx]
                    r2, g2, c2 = self._run_procedure_substep(
                        idx,
                        r2,
                        g2,
                        c2,
                        ka,
                        va,
                        cos_f,
                        sin_f,
                        is_causal_full=False,
                        attn_mask=None,
                        traj_bank=traj_bank,
                        loop_i=loop_i,
                    )
                    if loop_i == 0:
                        ch = f"sweep2_s{idx + 1}"
                        if intervene_channel == ch and intervene_delta is not None:
                            r2 = r2.clone()
                            r2[0, 0] = r2[0, 0] + intervene_delta.to(r2.dtype)
                        states[ch] = r2[0, 0]
                if loop_i > 0:
                    r2, g2, c2 = self.controller.apply_loop_refinement(
                        loop_i, r_in, g_in, c_in, r2, g2, c2
                    )
                ch_loop = f"sweep2_loop{loop_i + 1}"
                if intervene_channel == ch_loop and intervene_delta is not None:
                    r2 = r2.clone()
                    r2[0, 0] = r2[0, 0] + intervene_delta.to(r2.dtype)
                states[ch_loop] = r2[0, 0]
                if self.controller.loop_specialized and loop_i < num_loops - 1:
                    traj_slots.append(self.controller.trajectory_snapshot(r2, g2))
                if eps > 0.0 and loop_i >= 1:
                    rel = float(
                        ((r2.detach() - r_prev).float().norm() / (r2.detach().float().norm() + 1e-6)).item()
                    )
                    if rel < eps:
                        break
        else:
            for idx in range(len(self.procedure)):
                ka, va = archive[idx]
                r2, g2, c2 = self._run_procedure_substep(
                    idx, r2, g2, c2, ka, va, cos_f, sin_f, is_causal_full=False, attn_mask=None
                )
                ch = f"sweep2_s{idx + 1}"
                if intervene_channel == ch and intervene_delta is not None:
                    r2 = r2.clone()
                    r2[0, 0] = r2[0, 0] + intervene_delta.to(r2.dtype)
                states[ch] = r2[0, 0]

        states["final_hidden"] = self.final_norm(self.controller.terminal_read(r2, g2, c2))[0, 0]
        return states


def build_124m_model(cfg: ModelConfig124M) -> Base124MLM:
    if cfg.arch in ("transformer", "hybrid"):
        return SinglePass124MLM(cfg)
    if cfg.arch == "looped":
        return LoopedHybrid124MLM(cfg)
    if cfg.arch in ("atsa", "atsa_rms", "atsa_vark"):
        return ATSA124MLM(cfg)
    raise ValueError(f"Unsupported arch={cfg.arch!r}")


def count_unique_parameters(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        key = id(p) if p.device.type == "meta" else p.data_ptr()
        if key not in seen:
            seen.add(key)
            total += p.numel()
    return total


# ---------------------------------------------------------------------------
# Liger-Style 1-Pass Fused Tied Cross-Entropy (Low Peak VRAM, Zero Recompute)
# ---------------------------------------------------------------------------

def chunked_tied_ce_loss(
    hidden: torch.Tensor,
    lm_weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_tokens: int = 4096,
) -> torch.Tensor:
    """Liger-style 1-pass fused linear CE on CUDA (exact chunked PyTorch fallback on CPU)."""
    return fused_linear_ce_124m(hidden, lm_weight, targets, chunk_tokens=chunk_tokens)


# ---------------------------------------------------------------------------
# Deterministic Zero-Copy Memmap Shard Streamer (Ring-Pinned H2D)
# ---------------------------------------------------------------------------

class Uint16ShardStream:
    """Deterministic, zero-copy memmap token stream with ring-pinned zero-sync H2D transfer."""

    def __init__(self, shard_paths: list[Path], seq_len: int, batch_size: int) -> None:
        if not shard_paths:
            raise ValueError("shard_paths must be non-empty")
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.mmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in shard_paths]
        self.lengths = [int(m.size) for m in self.mmaps]
        self.cum_lengths = np.cumsum([0] + self.lengths)
        self.total_tokens = int(self.cum_lengths[-1])
        self.tokens_per_batch = self.batch_size * self.seq_len
        if self.total_tokens <= self.tokens_per_batch + 1:
            raise ValueError("Dataset too small for requested batch_size * seq_len")
        self._pin_bufs: list[torch.Tensor] | None = None
        self._pin_slot = 0

    def _read_slice(self, start: int, length: int) -> np.ndarray:
        """Read `length` contiguous tokens across shard boundaries (wrapping cleanly if needed)."""
        out = np.empty((length,), dtype=np.uint16)
        filled = 0
        pos = start % self.total_tokens
        while filled < length:
            shard_idx = int(np.searchsorted(self.cum_lengths, pos, side="right")) - 1
            shard_off = pos - int(self.cum_lengths[shard_idx])
            avail = self.lengths[shard_idx] - shard_off
            take = min(length - filled, avail)
            out[filled : filled + take] = self.mmaps[shard_idx][shard_off : shard_off + take]
            filled += take
            pos = (pos + take) % self.total_tokens
        return out

    def get_batch(self, micro_step: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        base = micro_step * self.tokens_per_batch
        raw = self._read_slice(base, self.tokens_per_batch + 1)
        if device.type == "cuda":
            if self._pin_bufs is None:
                self._pin_bufs = [
                    torch.empty((self.tokens_per_batch + 1,), dtype=torch.int64, pin_memory=True)
                    for _ in range(4)
                ]
            buf = self._pin_bufs[self._pin_slot]
            self._pin_slot = (self._pin_slot + 1) & 3
            buf.numpy()[:] = raw
            dev = buf.to(device, non_blocking=True)
            return dev[:-1].view(self.batch_size, self.seq_len), dev[1:].view(self.batch_size, self.seq_len)
        raw_i64 = raw.astype(np.int64)
        x = torch.from_numpy(raw_i64[:-1].reshape(self.batch_size, self.seq_len))
        y = torch.from_numpy(raw_i64[1:].reshape(self.batch_size, self.seq_len))
        return x.to(device), y.to(device)


# ---------------------------------------------------------------------------
# Training Loop, Cosine LR, Validation & Atomic Checkpointing
# ---------------------------------------------------------------------------

def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_val_loss(
    model: Base124MLM,
    val_stream: Uint16ShardStream,
    device: torch.device,
    *,
    num_batches: int = 32,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> float:
    model.eval()
    total_loss = 0.0
    for i in range(num_batches):
        x, y = val_stream.get_batch(i, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            h = model.forward_hidden(x)
            loss = chunked_tied_ce_loss(h, model.lm_head.weight, y)
        total_loss += float(loss.item())
    model.train()
    return total_loss / float(num_batches)


def save_124m_checkpoint(
    ckpt_dir: Path,
    model: Base124MLM,
    optimizer: torch.optim.Optimizer,
    cfg: ModelConfig124M,
    *,
    step: int,
    tokens_seen: int,
    val_loss: float | None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    # Exclude tied lm_head.weight alias when saving safetensors
    state = {
        k: v.detach().to("cpu").contiguous()
        for k, v in raw_model.state_dict().items()
        if k != "lm_head.weight"
    }
    tmp_model = ckpt_dir / ".model.safetensors.tmp"
    save_file(state, str(tmp_model))
    os.replace(tmp_model, ckpt_dir / "model.safetensors")

    tmp_opt = ckpt_dir / ".train_state.pt.tmp"
    torch.save({"step": step, "tokens_seen": tokens_seen, "optimizer": optimizer.state_dict()}, tmp_opt)
    os.replace(tmp_opt, ckpt_dir / "train_state.pt")

    meta = {
        "schema": "atsa-124m-ckpt-v1",
        "step": step,
        "tokens_seen": tokens_seen,
        "val_loss": val_loss,
        "val_ppl": math.exp(min(20.0, val_loss)) if val_loss is not None else None,
        "params": count_unique_parameters(raw_model),
        "config": asdict(cfg),
    }
    (ckpt_dir / "config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load_124m_checkpoint(
    ckpt_dir: Path, device: str | torch.device = "cuda:0"
) -> tuple[Base124MLM, ModelConfig124M, dict[str, Any]]:
    meta = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    cfg = ModelConfig124M(**meta["config"])
    model = build_124m_model(cfg).to(device)
    state = load_file(str(ckpt_dir / "model.safetensors"), device=str(device))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) - {"lm_head.weight"} or unexpected:
        raise ValueError(f"124M checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.lm_head.weight = model.embed_tokens.weight
    return model, cfg, meta


def _process_swap_bytes() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Ultra-fast 124M matched ablation pretraining")
    parser.add_argument(
        "--arch",
        choices=("transformer", "hybrid", "looped", "atsa", "atsa_rms", "atsa_vark"),
        required=True,
    )
    parser.add_argument(
        "--k-cycle",
        type=str,
        default="1,4,4,4",
        help="For `atsa_vark`: comma-separated per-step Pass-2 loop cycle (default: 1,4,4,4).",
    )
    parser.add_argument(
        "--early-stop-eps",
        type=float,
        default=0.025,
        help="For `atsa_vark`: per-token Adaptive-K halting epsilon when K>1 (default: 0.025).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=runtime.FINEWEB_124M_DIR,
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--total-tokens", type=int, default=2_500_000_000)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=8, help="16 * 8 * 2048 = 262,144 tokens/step")
    parser.add_argument("--max-lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=1500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bf16-params", action="store_true", help="Store weights in BF16 with AdamW8bit stochastic rounding (faster & lower VRAM)")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_shards = sorted(args.data_dir.glob("train_*.bin"))
    val_shards = sorted(args.data_dir.glob("val_*.bin"))
    if not train_shards or not val_shards:
        raise FileNotFoundError(f"Expected train_*.bin and val_*.bin in {args.data_dir}")

    train_stream = Uint16ShardStream(train_shards, args.seq_len, args.micro_batch)
    val_stream = Uint16ShardStream(val_shards, args.seq_len, args.micro_batch)

    tokens_per_step = args.micro_batch * args.grad_accum * args.seq_len
    total_steps = math.ceil(args.total_tokens / tokens_per_step)
    warmup_steps = max(1, int(round(total_steps * args.warmup_ratio)))

    cfg = make_124m_config(args.arch)
    if args.arch == "atsa_vark":
        cfg.early_stop_eps = max(0.0, float(args.early_stop_eps))
    k_cycle = tuple(max(1, int(x.strip())) for x in args.k_cycle.split(",") if x.strip()) or (1, 4, 4, 4)
    param_dtype = torch.bfloat16 if (args.bf16_params and device.type == "cuda") else torch.float32
    raw_model = build_124m_model(cfg).to(device=device, dtype=param_dtype)
    if isinstance(raw_model, ATSA124MLM) and cfg.loop_specialized:
        # Keep sensitive 1D / loop / memory gates in FP32 to match production 0.88B numerics
        for pname, p in raw_model.named_parameters():
            if p.ndim <= 1 or "loop_" in pname or pname.startswith("memory."):
                p.data = p.data.to(dtype=torch.float32)
    n_params = count_unique_parameters(raw_model)

    # Decoupled weight decay: decay >=2D weights only (never 1D norms/biases/embeddings)
    decay_params, no_decay_params = [], []
    seen_ptrs: set[int] = set()
    for name, p in raw_model.named_parameters():
        if not p.requires_grad or p.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(p.data_ptr())
        if p.ndim >= 2 and "embed_tokens" not in name and "loop_" not in name and not name.startswith("memory."):
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    if args.bf16_params and device.type == "cuda":
        from torchao.optim import AdamW8bit

        optimizer = AdamW8bit(
            [
                {"params": decay_params, "weight_decay": args.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=args.max_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            bf16_stochastic_round=True,
        )
    else:
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": args.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=args.max_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=(device.type == "cuda"),
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    latest_dir = args.out_dir / "latest"
    if args.resume and (latest_dir / "model.safetensors").is_file():
        state = load_file(str(latest_dir / "model.safetensors"), device=str(device))
        raw_model.load_state_dict(state, strict=False)
        raw_model.lm_head.weight = raw_model.embed_tokens.weight
        ts = torch.load(latest_dir / "train_state.pt", map_location=device, weights_only=False)
        optimizer.load_state_dict(ts["optimizer"])
        start_step = int(ts["step"])
        print(f"[pretrain_124m] Resumed {args.arch} from step {start_step}/{total_steps}", flush=True)

    # All backbone blocks (GQA, GDN, SwiGLU, RMSNorm, Add+RMSNorm, QK-Norm+RoPE, PrefixScan, CE)
    # run on hand-tuned SM120 Triton / FlashAttention-2 / FLA / cuBLAS kernels with zero Dynamo graph breaks.
    # For ATSA, selectively compile only the pure-PyTorch Controller, MemoryCell, and local-4-slot methods
    # (compiling methods directly preserves exact clean state_dict keys without `_orig_mod`).
    if not args.no_compile and device.type == "cuda":
        if isinstance(raw_model, ATSA124MLM):
            for fn_name in ("initialize_root", "mix_heads", "update_goal", "write_scratch", "terminal_read"):
                setattr(raw_model.controller, fn_name, torch.compile(getattr(raw_model.controller, fn_name), mode="default"))
            for fn_name in ("writes", "read"):
                setattr(raw_model.memory, fn_name, torch.compile(getattr(raw_model.memory, fn_name), mode="default"))
            raw_model._local_gqa_4slot = torch.compile(raw_model._local_gqa_4slot, mode="default")  # type: ignore[method-assign]
        else:
            raw_model.forward_hidden = torch.compile(raw_model.forward_hidden, mode="default")  # type: ignore[method-assign]
    model: nn.Module = raw_model

    print(
        f"[pretrain_124m] arch={args.arch} params={n_params:,} steps={total_steps:,} "
        f"micro_batch={args.micro_batch} grad_accum={args.grad_accum} "
        f"tok/step={tokens_per_step:,} total_tok={total_steps * tokens_per_step:,} "
        f"flash_attn={_HAS_FLASH_ATTN} fla_gdn={_HAS_CUDA_GDN}",
        flush=True,
    )

    progress_path = args.out_dir / "progress.jsonl"
    amp_dtype = torch.bfloat16
    t_window = time.perf_counter()
    tok_window = 0
    last_val_loss: float | None = None
    inv_grad_accum = 1.0 / float(args.grad_accum)

    for step in range(start_step, total_steps):
        if isinstance(raw_model, ATSA124MLM) and cfg.loop_specialized:
            k_step = k_cycle[step % len(k_cycle)]
            raw_model.sweep2_num_loops = k_step
            raw_model.sweep2_early_stop_eps = cfg.early_stop_eps if k_step > 1 else 0.0
        lr = cosine_lr(step, total_steps, warmup_steps, args.max_lr, args.min_lr)
        for pg in optimizer.param_groups:
            if isinstance(pg["lr"], torch.Tensor):
                pg["lr"].fill_(lr)
            else:
                pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum_t = torch.zeros((), dtype=torch.float32, device=device)
        base_micro = step * args.grad_accum
        for m in range(args.grad_accum):
            x, y = train_stream.get_batch(base_micro + m, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                h = model.forward_hidden(x)
                loss = chunked_tied_ce_loss(h, raw_model.lm_head.weight, y)
            (loss * inv_grad_accum).backward()
            loss_accum_t.add_(loss.detach())

        grad_norm_t = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        optimizer.step()

        tok_window += tokens_per_step
        done_step = step + 1
        tokens_seen = done_step * tokens_per_step

        if done_step % args.log_every == 0 or done_step == 1 or done_step == total_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            loss_accum = float(loss_accum_t.item()) * inv_grad_accum
            grad_norm = float(grad_norm_t.item())
            dt = max(time.perf_counter() - t_window, 1e-6)
            tps = tok_window / dt
            t_window = time.perf_counter()
            tok_window = 0
            peak_gib = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
            )
            swap_b = _process_swap_bytes()
            eta_h = (total_steps - done_step) * tokens_per_step / max(tps, 1.0) / 3600.0
            rec = {
                "step": done_step,
                "total_steps": total_steps,
                "tokens_seen": tokens_seen,
                "loss": round(loss_accum, 5),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "tok_per_sec": round(tps, 1),
                "peak_vram_gib": round(peak_gib, 3),
                "swap_bytes": swap_b,
                "eta_hours": round(eta_h, 2),
            }
            with progress_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"[{args.arch}] step {done_step:>5d}/{total_steps} | loss={loss_accum:.4f} | "
                f"lr={lr:.2e} | {tps:,.0f} tok/s | vram={peak_gib:.2f}GiB | eta={eta_h:.2f}h",
                flush=True,
            )

        if done_step % args.val_every == 0 or done_step == total_steps:
            if isinstance(raw_model, ATSA124MLM) and cfg.loop_specialized:
                raw_model.sweep2_num_loops = cfg.max_loops
                raw_model.sweep2_early_stop_eps = cfg.early_stop_eps
            last_val_loss = evaluate_val_loss(raw_model, val_stream, device, num_batches=args.val_batches)
            val_ppl = math.exp(min(20.0, last_val_loss))
            val_rec: dict[str, Any] = {
                "event": "val",
                "step": done_step,
                "tokens_seen": tokens_seen,
                "val_loss": round(last_val_loss, 5),
                "val_ppl": round(val_ppl, 3),
            }
            if isinstance(raw_model, ATSA124MLM) and cfg.loop_specialized:
                val_rec["eff_k_adaptive"] = round(raw_model.last_mean_token_loops, 3)
                raw_model.sweep2_num_loops = 1
                raw_model.sweep2_early_stop_eps = 0.0
                val_k1 = evaluate_val_loss(raw_model, val_stream, device, num_batches=min(16, args.val_batches))
                val_rec["val_ppl_k1"] = round(math.exp(min(20.0, val_k1)), 3)
            with progress_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(val_rec) + "\n")
            print(f"[{args.arch}] VAL step {done_step} | loss={last_val_loss:.4f} | ppl={val_ppl:.2f}", flush=True)

        if done_step % args.save_every == 0 or done_step == total_steps:
            save_124m_checkpoint(
                latest_dir,
                raw_model,
                optimizer,
                cfg,
                step=done_step,
                tokens_seen=tokens_seen,
                val_loss=last_val_loss,
            )

    save_124m_checkpoint(
        args.out_dir / "final",
        raw_model,
        optimizer,
        cfg,
        step=total_steps,
        tokens_seen=total_steps * tokens_per_step,
        val_loss=last_val_loss,
    )
    print(f"[pretrain_124m] FINISHED {args.arch} -> {args.out_dir / 'final'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

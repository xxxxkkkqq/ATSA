# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Packed varlen Track A + Track B1 core reusing all 348 inherited parameters."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from causal_conv1d import causal_conv1d_fn
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from flash_attn import flash_attn_varlen_func
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

STEM = (0, 1, 2, 3)
EVIDENCE = (4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22)
PROCEDURE = (7, 11, 15, 19, 23)
HIDDEN = 1024
VOCAB = 248320
SLOTS = 2
ROPE_DIM = 64
ROPE_THETA = 10_000_000.0
STEM_WINDOW = 256
SWEEP2_COALESCE_GAP = 64
SWEEP2_TOKEN_CHUNK = 2048
SWEEP2_ACTIVE_CHUNK = 2048
SWEEP1_TOKEN_CHUNK = 8192
MEMORY_SCAN_CHUNK = 16384
SOURCE_CHECKPOINT_GROUP = 4
GDN_TOKEN_CHUNK = 16384
SWEEP2_K_CHUNK = 65536
ON_THE_FLY_KV_THRESHOLD = 65536
CE_SHARD_ROWS = 512


def require_cuda(tensor: torch.Tensor, name: str = "tensor") -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
        raise ValueError(f"{name} must be a CUDA tensor; no CPU fallback")


def rms(x: torch.Tensor) -> torch.Tensor:
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


def normalize_fp32(x: torch.Tensor) -> torch.Tensor:
    y = x.float()
    return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)


class DonorNorm(nn.Module):
    def __init__(self, width: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = normalize_fp32(x)
        return (y * (1.0 + self.weight.float())).to(x.dtype)


class GatedNorm(DonorNorm):
    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return (self.weight * rms(x) * F.silu(gate.float())).to(x.dtype)


class DonorMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(1024, 3584, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(1024, 3584, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(3584, 1024, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def rotate_partial(
    x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
) -> torch.Tensor:
    freqs = positions.float()[..., None] * inv_freq
    angles = torch.cat((freqs, freqs), dim=-1)
    cos = angles.cos().to(x.dtype)[..., None, :]
    sin = angles.sin().to(x.dtype)[..., None, :]
    part = x[..., :ROPE_DIM]
    rotated = torch.cat((-part[..., 32:], part[..., :32]), dim=-1)
    return torch.cat((part * cos + rotated * sin, x[..., ROPE_DIM:]), dim=-1)


class DonorAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(1024, 4096, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(1024, 512, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(1024, 512, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(2048, 1024, bias=False, dtype=torch.bfloat16)
        self.q_norm = DonorNorm(256)
        self.k_norm = DonorNorm(256)

    def query(
        self, h: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q, gate = self.q_proj(h).reshape(*h.shape[:-1], 8, 512).chunk(2, dim=-1)
        return rotate_partial(self.q_norm(q), positions, inv_freq), gate

    def key_value(
        self, h: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights = torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0)
        raw_k, raw_v = F.linear(h, weights).chunk(2, dim=-1)
        k = self.k_norm(raw_k.reshape(*h.shape[:-1], 2, 256))
        v = raw_v.reshape(*h.shape[:-1], 2, 256)
        return rotate_partial(k, positions, inv_freq), v


class DonorGDN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1d = nn.Conv1d(6144, 6144, 4, groups=6144, bias=False, dtype=torch.bfloat16)
        self.dt_bias = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
        self.A_log = nn.Parameter(torch.zeros(16, dtype=torch.float32))
        self.norm = GatedNorm(128, dtype=torch.float32)
        self.out_proj = nn.Linear(2048, 1024, bias=False, dtype=torch.bfloat16)
        self.in_proj_qkv = nn.Linear(1024, 6144, bias=False, dtype=torch.bfloat16)
        self.in_proj_z = nn.Linear(1024, 2048, bias=False, dtype=torch.bfloat16)
        self.in_proj_b = nn.Linear(1024, 16, bias=False, dtype=torch.bfloat16)
        self.in_proj_a = nn.Linear(1024, 16, bias=False, dtype=torch.bfloat16)

    def _forward_varlen_slice(
        self,
        h: torch.Tensor,
        seq_idx: torch.Tensor,
        cu_seqlens_i64: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
    ) -> torch.Tensor:
        n = h.shape[0]
        raw = self.in_proj_qkv(h).unsqueeze(0)  # [1, N, 6144] contiguous
        convolved = causal_conv1d_fn(
            raw.transpose(1, 2),
            self.conv1d.weight[:, 0],
            activation="silu",
            seq_idx=seq_idx,
        ).transpose(1, 2)
        q, k, v = (part.reshape(1, n, 16, 128) for part in convolved.chunk(3, dim=-1))
        beta = self.in_proj_b(h).sigmoid().unsqueeze(0)
        decay = (
            -self.A_log.float().exp() * F.softplus(self.in_proj_a(h).float() + self.dt_bias)
        ).unsqueeze(0)
        out, final_state = chunk_gated_delta_rule(
            q,
            k,
            v,
            g=decay,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens_i64,
        )
        z = self.in_proj_z(h).reshape(1, n, 16, 128)
        y = self.out_proj(self.norm(out, z).reshape(n, 2048))
        if output_final_state:
            return y, final_state
        return y

    def forward_varlen(
        self,
        h: torch.Tensor,
        seq_idx: torch.Tensor,
        cu_seqlens_i64: torch.Tensor,
        token_chunk: int | None = None,
        use_checkpoint: bool = False,
        input_norm: nn.Module | None = None,
        post_norm: nn.Module | None = None,
        mlp: nn.Module | None = None,
    ) -> torch.Tensor:
        n = h.shape[0]
        if token_chunk is None or token_chunk <= 0 or n <= token_chunk:
            normed = input_norm(h) if input_norm is not None else h
            y = self._forward_varlen_slice(normed, seq_idx, cu_seqlens_i64)
            if post_norm is not None and mlp is not None:
                u = h + y
                return u + mlp(post_norm(u))
            return y

        cu_list = cu_seqlens_i64.detach().cpu().tolist()
        cu_set = set(cu_list)
        outs: list[torch.Tensor] = []
        carry: torch.Tensor | None = None
        for start in range(0, n, token_chunk):
            end = min(start + token_chunk, n)
            pad_start = max(0, start - 3)
            lead = start - pad_start
            bounds = [start] + [b for b in cu_list if start < b < end] + [end]
            local_cu = torch.tensor([b - start for b in bounds], dtype=torch.long, device=h.device)
            n_segs = len(bounds) - 1
            continues = start not in cu_set
            need_final = end < n and (end not in cu_set)

            def _run_chunk(
                x_pad: torch.Tensor,
                carry_in: torch.Tensor | None,
                s_idx: torch.Tensor = seq_idx[:, pad_start:end],
                l_cu: torch.Tensor = local_cu,
                l_lead: int = lead,
                segs: int = n_segs,
                cont: bool = continues,
                want_final: bool = need_final,
            ):
                h_pad = input_norm(x_pad) if input_norm is not None else x_pad
                h_cur = h_pad[l_lead:]
                nc = h_cur.shape[0]
                raw_pad = self.in_proj_qkv(h_pad).unsqueeze(0)
                conv_pad = causal_conv1d_fn(
                    raw_pad.transpose(1, 2),
                    self.conv1d.weight[:, 0],
                    activation="silu",
                    seq_idx=s_idx,
                ).transpose(1, 2)
                convolved = conv_pad[:, l_lead:]
                q, k, v = (part.reshape(1, nc, 16, 128) for part in convolved.chunk(3, dim=-1))
                beta = self.in_proj_b(h_cur).sigmoid().unsqueeze(0)
                decay = (
                    -self.A_log.float().exp()
                    * F.softplus(self.in_proj_a(h_cur).float() + self.dt_bias)
                ).unsqueeze(0)
                init_state = None
                if cont and carry_in is not None:
                    if segs == 1:
                        init_state = carry_in
                    else:
                        init_state = torch.zeros(
                            (segs, 16, 128, 128), device=h.device, dtype=carry_in.dtype
                        )
                        init_state[0] = carry_in[0]
                out, final_state = chunk_gated_delta_rule(
                    q,
                    k,
                    v,
                    g=decay,
                    beta=beta,
                    initial_state=init_state,
                    output_final_state=want_final,
                    use_qk_l2norm_in_kernel=True,
                    cu_seqlens=l_cu,
                )
                z = self.in_proj_z(h_cur).reshape(1, nc, 16, 128)
                y = self.out_proj(self.norm(out, z).reshape(nc, 2048))
                if post_norm is not None and mlp is not None:
                    u_cur = x_pad[l_lead:] + y
                    y = u_cur + mlp(post_norm(u_cur))
                if want_final:
                    return y, final_state[-1:]
                return y

            x_pad = h[pad_start:end]
            if use_checkpoint and torch.is_grad_enabled():
                if carry is not None:
                    res = checkpoint(_run_chunk, x_pad, carry, use_reentrant=False)
                else:
                    res = checkpoint(
                        lambda xp, fn=_run_chunk: fn(xp, None), x_pad, use_reentrant=False
                    )
            else:
                res = _run_chunk(x_pad, carry)

            if need_final:
                y_chunk, carry = res
            else:
                y_chunk, carry = res, None
            outs.append(y_chunk)
        return torch.cat(outs, dim=0)


class DonorBlock(nn.Module):
    def __init__(self, is_attention: bool) -> None:
        super().__init__()
        self.input_layernorm = DonorNorm(1024)
        self.post_attention_layernorm = DonorNorm(1024)
        self.mlp = DonorMLP()
        if is_attention:
            self.self_attn = DonorAttention()
        else:
            self.linear_attn = DonorGDN()

    def gdn_varlen(
        self,
        x: torch.Tensor,
        seq_idx: torch.Tensor,
        cu_seqlens_i64: torch.Tensor,
        token_chunk: int | None = None,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        n = x.shape[0]
        if token_chunk is None or token_chunk <= 0 or n <= token_chunk:
            u = x + self.linear_attn.forward_varlen(
                self.input_layernorm(x), seq_idx, cu_seqlens_i64
            )
            return u + self.mlp(self.post_attention_layernorm(u))

        return self.linear_attn.forward_varlen(
            x,
            seq_idx,
            cu_seqlens_i64,
            token_chunk=token_chunk,
            use_checkpoint=use_checkpoint,
            input_norm=self.input_layernorm,
            post_norm=self.post_attention_layernorm,
            mlp=self.mlp,
        )

    def stem_attn_varlen(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        inv_freq: torch.Tensor,
        cu_seqlens_i32: torch.Tensor,
        max_seqlen: int,
        token_chunk: int | None = None,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        n = x.shape[0]
        if token_chunk is None or token_chunk <= 0 or n <= token_chunk:
            h = self.input_layernorm(x)
            q, gate = self.self_attn.query(h, positions, inv_freq)
            k, v = self.self_attn.key_value(h, positions, inv_freq)
            attn = flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q=cu_seqlens_i32,
                cu_seqlens_k=cu_seqlens_i32,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                dropout_p=0.0,
                softmax_scale=1.0 / 16.0,
                causal=True,
                window_size=(STEM_WINDOW - 1, 0),
            )
            u = x + self.self_attn.o_proj((attn * gate.sigmoid()).reshape(n, 2048))
            return u + self.mlp(self.post_attention_layernorm(u))

        cu_list = cu_seqlens_i32.detach().cpu().tolist()
        out_parts = []
        for start in range(0, n, token_chunk):
            end = min(start + token_chunk, n)
            pad_start = max(0, start - (STEM_WINDOW - 1))
            lead = start - pad_start
            bounds = [pad_start] + [b for b in cu_list if pad_start < b < end] + [end]
            local_cu = torch.tensor(
                [b - pad_start for b in bounds], dtype=torch.int32, device=x.device
            )
            local_max = max(bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1))

            def _run_stem_chunk(
                x_pad: torch.Tensor,
                pos_pad: torch.Tensor = positions[pad_start:end],
                l_cu: torch.Tensor = local_cu,
                l_max: int = local_max,
                l_lead: int = lead,
            ) -> torch.Tensor:
                h_pad = self.input_layernorm(x_pad)
                q, gate = self.self_attn.query(h_pad, pos_pad, inv_freq)
                k, v = self.self_attn.key_value(h_pad, pos_pad, inv_freq)
                attn = flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    cu_seqlens_q=l_cu,
                    cu_seqlens_k=l_cu,
                    max_seqlen_q=l_max,
                    max_seqlen_k=l_max,
                    dropout_p=0.0,
                    softmax_scale=1.0 / 16.0,
                    causal=True,
                    window_size=(STEM_WINDOW - 1, 0),
                )
                attn_cur = attn[l_lead:]
                gate_cur = gate[l_lead:]
                x_cur = x_pad[l_lead:]
                uc = x_cur + self.self_attn.o_proj(
                    (attn_cur * gate_cur.sigmoid()).reshape(x_cur.shape[0], 2048)
                )
                return uc + self.mlp(self.post_attention_layernorm(uc))

            x_pad = x[pad_start:end]
            if use_checkpoint and torch.is_grad_enabled():
                out_parts.append(checkpoint(_run_stem_chunk, x_pad, use_reentrant=False))
            else:
                out_parts.append(_run_stem_chunk(x_pad))
        return torch.cat(out_parts, dim=0)


@dataclass(frozen=True)
class PackedBatch:
    cu_seqlens_i32: torch.Tensor  # [E + 1] int32
    cu_seqlens_i64: torch.Tensor  # [E + 1] int64
    seq_idx: torch.Tensor  # [1, N] int32
    positions: torch.Tensor  # [N] int64
    is_episode_start: torch.Tensor  # [N] bool
    max_seqlen: int


def build_packed_metadata(lengths: list[int], device: torch.device) -> PackedBatch:
    if device.type != "cuda":
        raise ValueError("packed model execution requires CUDA; no CPU fallback")
    if not isinstance(lengths, list) or not lengths:
        raise ValueError("packed batches require at least one complete episode")
    offsets = [0]
    for length in lengths:
        if type(length) is not int or length <= 0:
            raise ValueError("packed episode lengths must be positive")
        offsets.append(offsets[-1] + int(length))
    total = offsets[-1]
    if total >= 2**31:
        raise ValueError("packed batch exceeds supported int32 FlashAttention offsets")
    cu_i64 = torch.tensor(offsets, dtype=torch.long, device=device)
    cu_i32 = cu_i64.to(torch.int32)
    episode_ids = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.int32, device=device),
        torch.tensor(lengths, dtype=torch.long, device=device),
    )
    starts_per_token = cu_i64[:-1].repeat_interleave(
        torch.tensor(lengths, dtype=torch.long, device=device)
    )
    positions = torch.arange(total, dtype=torch.long, device=device) - starts_per_token
    is_start = torch.zeros(total, dtype=torch.bool, device=device)
    is_start[cu_i64[:-1]] = True
    return PackedBatch(
        cu_seqlens_i32=cu_i32,
        cu_seqlens_i64=cu_i64,
        seq_idx=episode_ids.unsqueeze(0).contiguous(),
        positions=positions,
        is_episode_start=is_start,
        max_seqlen=max(lengths),
    )


def _segmented_affine_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    reverse: bool = False,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Segmented inclusive scan s_t = a_t * s_{t-1} + b_t on [N, S, D] FP32."""
    n = a.shape[0]
    if n == 0:
        return b.clone()
    if chunk_size is not None and chunk_size > 0 and n > chunk_size:
        out = torch.empty_like(b)
        carry = b.new_zeros((SLOTS, HIDDEN))
        if not reverse:
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                a_chunk = a[start:end]
                b_chunk = b[start:end].clone()
                b_chunk[0].add_(a_chunk[0] * carry)
                s_chunk = _segmented_affine_scan(a_chunk, b_chunk, reverse=False, chunk_size=None)
                out[start:end].copy_(s_chunk)
                carry = s_chunk[-1]
        else:
            for end in range(n, 0, -chunk_size):
                start = max(0, end - chunk_size)
                a_chunk = a[start:end]
                b_chunk = b[start:end].clone()
                b_chunk[-1].add_(a_chunk[-1] * carry)
                s_chunk = _segmented_affine_scan(a_chunk, b_chunk, reverse=True, chunk_size=None)
                out[start:end].copy_(s_chunk)
                carry = s_chunk[0]
        return out
    if reverse:
        a, b = a.flip(0), b.flip(0)
    offset = 1
    while offset < n:
        left = a[offset:]
        b = torch.cat((b[:offset], b[offset:] + left * b[:-offset]), dim=0)
        a = torch.cat((a[:offset], left * a[:-offset]), dim=0)
        offset *= 2
    return b.flip(0) if reverse else b


class _SegmentedMemoryPrefix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        beta: torch.Tensor,
        payload: torch.Tensor,
        is_start: torch.Tensor,
        scan_chunk_size: int | None = None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        ctx.scan_chunk_size = scan_chunk_size
        n = beta.shape[0]
        if n == 0:
            prefix = payload.new_empty((0, SLOTS, HIDDEN))
            ctx.chunked = False
            ctx.save_for_backward(beta, payload, prefix, is_start)
            return prefix
        if scan_chunk_size is not None and scan_chunk_size > 0 and n > scan_chunk_size:
            prefix = payload.new_empty((n, SLOTS, HIDDEN))
            carry = payload.new_zeros((SLOTS, HIDDEN))
            starts = list(range(0, n, scan_chunk_size))
            chunk_carries = payload.new_empty((len(starts), SLOTS, HIDDEN))
            for c_idx, start in enumerate(starts):
                end = min(start + scan_chunk_size, n)
                chunk_carries[c_idx].copy_(carry)
                is_s = is_start[start:end, None, None]
                bc = beta[start:end, :, None]
                a_chunk = torch.where(is_s, 0.0, 1.0 - bc)
                b_chunk = bc * payload[start:end, None, :]
                b_chunk[0].add_(a_chunk[0] * carry)
                s_chunk = _segmented_affine_scan(a_chunk, b_chunk, reverse=False, chunk_size=None)
                p_chunk = prefix[start:end]
                p_chunk[0].copy_(torch.zeros_like(carry) if bool(is_start[start]) else carry)
                if end - start > 1:
                    p_chunk[1:].copy_(
                        torch.where(is_start[start + 1 : end, None, None], 0.0, s_chunk[:-1])
                    )
                carry = s_chunk[-1]
            ctx.chunked = True
            ctx.save_for_backward(beta, payload, is_start, chunk_carries)
            return prefix
        else:
            a = torch.where(is_start[:, None, None], 0.0, 1.0 - beta[..., None])
            b = beta[..., None] * payload[:, None, :]
            states = _segmented_affine_scan(a, b, reverse=False, chunk_size=None)
            shifted = torch.cat((states.new_zeros((1, SLOTS, HIDDEN)), states[:-1]), dim=0)
            prefix = torch.where(is_start[:, None, None], 0.0, shifted)
            ctx.chunked = False
        ctx.save_for_backward(beta, payload, prefix, is_start)
        return prefix

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_prefix: torch.Tensor | None):
        chunked = getattr(ctx, "chunked", False)
        if chunked:
            beta, payload_src, is_start, chunk_carries = ctx.saved_tensors
            prefix_src = None
        else:
            beta, payload_src, prefix_src, is_start = ctx.saved_tensors
            chunk_carries = None
        dev = beta.device
        scan_chunk_size: int | None = ctx.scan_chunk_size
        n = beta.shape[0]
        if beta.shape[0] == 0 or grad_prefix is None:
            return torch.zeros_like(beta), torch.zeros((n, HIDDEN), dtype=torch.float32, device=dev), None, None
        # prefix[t+1] depends on states[t] iff not is_start[t+1]
        if chunked and scan_chunk_size is not None:
            assert chunk_carries is not None
            grad_beta = torch.empty_like(beta)
            grad_payload = torch.empty((n, HIDDEN), dtype=torch.float32, device=dev)
            carry = torch.zeros((SLOTS, HIDDEN), dtype=torch.float32, device=dev)
            starts = list(range(0, n, scan_chunk_size))
            for c_idx in range(len(starts) - 1, -1, -1):
                start = starts[c_idx]
                end = min(start + scan_chunk_size, n)
                m = end - start
                pay_c = payload_src[start:end]
                bc_fwd = beta[start:end, :, None]
                is_s_fwd = is_start[start:end, None, None]
                a_fwd = torch.where(is_s_fwd, 0.0, 1.0 - bc_fwd)
                b_fwd = bc_fwd * pay_c[:, None, :]
                c_init = chunk_carries[c_idx]
                b_fwd[0].add_(a_fwd[0] * c_init)
                s_fwd = _segmented_affine_scan(a_fwd, b_fwd, reverse=False, chunk_size=None)
                pre_c = pay_c.new_empty((m, SLOTS, HIDDEN))
                pre_c[0].copy_(torch.zeros_like(c_init) if bool(is_start[start]) else c_init)
                if m > 1:
                    pre_c[1:].copy_(torch.where(is_start[start + 1 : end, None, None], 0.0, s_fwd[:-1]))
                del a_fwd, b_fwd, s_fwd

                is_next_start = torch.empty((m,), dtype=torch.bool, device=is_start.device)
                if end < n:
                    is_next_start.copy_(is_start[start + 1 : end + 1])
                else:
                    if m > 1:
                        is_next_start[:-1].copy_(is_start[start + 1 : end])
                    is_next_start[-1] = True
                gs_chunk = torch.empty((m, SLOTS, HIDDEN), dtype=torch.float32, device=dev)
                if end < n:
                    gs_chunk.copy_(grad_prefix[start + 1 : end + 1])
                else:
                    if m > 1:
                        gs_chunk[:-1].copy_(grad_prefix[start + 1 : end])
                    gs_chunk[-1].zero_()
                gs_chunk.masked_fill_(is_next_start[:, None, None], 0.0)
                a_chunk = beta.new_empty((m, SLOTS, 1))
                if end < n:
                    a_chunk.copy_(1.0 - beta[start + 1 : end + 1, :, None])
                else:
                    if m > 1:
                        a_chunk[:-1].copy_(1.0 - beta[start + 1 : end, :, None])
                    a_chunk[-1].zero_()
                a_chunk.masked_fill_(is_next_start[:, None, None], 0.0)
                gs_chunk[-1].add_(a_chunk[-1] * carry)
                af_chunk = _segmented_affine_scan(a_chunk, gs_chunk, reverse=True, chunk_size=None)
                grad_beta[start:end].copy_(
                    (af_chunk * (pay_c[:, None, :] - pre_c)).sum(-1)
                )
                grad_payload[start:end].copy_(
                    (af_chunk * beta[start:end, :, None]).sum(-2)
                )
                carry = af_chunk[0]
                del pre_c, gs_chunk, a_chunk, af_chunk
            return grad_beta, grad_payload, None, None
        assert prefix_src is not None
        is_end = torch.cat((is_start[1:], is_start.new_ones(1)), dim=0)
        grad_states = torch.cat(
            (grad_prefix[1:], grad_prefix.new_zeros((1, SLOTS, HIDDEN))), dim=0
        )
        grad_states = torch.where(is_end[:, None, None], 0.0, grad_states)
        a_next = torch.cat(
            (
                torch.where(is_start[1:, None, None], 0.0, 1.0 - beta[1:, :, None]),
                beta.new_zeros((1, SLOTS, 1)),
            ),
            dim=0,
        )
        after = _segmented_affine_scan(
            a_next, grad_states, reverse=True, chunk_size=None
        )
        grad_beta = (after * (payload_src[:, None, :] - prefix_src)).sum(-1)
        grad_payload = (after * beta[..., None]).sum(-2)
        return grad_beta, grad_payload, None, None


class _SegmentedMemoryPrefixGather(torch.autograd.Function):
    """Compute `prefix[idx_m]` in FP32 chunks without materializing full `[N, SLOTS, HIDDEN]`."""

    @staticmethod
    def forward(
        ctx,
        beta: torch.Tensor,
        payload: torch.Tensor,
        is_start: torch.Tensor,
        idx_m: torch.Tensor,
        scan_chunk_size: int,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        n = beta.shape[0]
        m_out = idx_m.shape[0]
        chunk = max(1, int(scan_chunk_size))
        ctx.scan_chunk_size = chunk
        if n == 0 or m_out == 0:
            ctx.empty = True
            ctx.save_for_backward(beta, payload, is_start, idx_m)
            return payload.new_empty((m_out, SLOTS, HIDDEN))

        ctx.empty = False
        bank_m = payload.new_empty((m_out, SLOTS, HIDDEN))
        carry = payload.new_zeros((SLOTS, HIDDEN))
        starts = list(range(0, n, chunk))
        chunk_carries = payload.new_empty((len(starts), SLOTS, HIDDEN))
        p_buf = payload.new_empty((min(chunk, n), SLOTS, HIDDEN))
        for c_idx, start in enumerate(starts):
            end = min(start + chunk, n)
            clen = end - start
            chunk_carries[c_idx].copy_(carry)
            is_s = is_start[start:end, None, None]
            bc = beta[start:end, :, None]
            a_chunk = torch.where(is_s, 0.0, 1.0 - bc)
            b_chunk = bc * payload[start:end, None, :]
            b_chunk[0].add_(a_chunk[0] * carry)
            s_chunk = _segmented_affine_scan(a_chunk, b_chunk, reverse=False, chunk_size=None)
            p_chunk = p_buf[:clen]
            p_chunk[0].copy_(torch.zeros_like(carry) if bool(is_start[start]) else carry)
            if clen > 1:
                p_chunk[1:].copy_(
                    torch.where(is_start[start + 1 : end, None, None], 0.0, s_chunk[:-1])
                )
            in_range = (idx_m >= start) & (idx_m < end)
            if bool(in_range.any()):
                pos_in_m = torch.nonzero(in_range, as_tuple=False).flatten()
                bank_m[pos_in_m] = p_chunk[idx_m[pos_in_m] - start]
            carry = s_chunk[-1]
        del p_buf
        ctx.save_for_backward(beta, payload, is_start, idx_m, chunk_carries)
        return bank_m

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_bank_m: torch.Tensor | None):
        if getattr(ctx, "empty", False):
            beta, payload, _, _ = ctx.saved_tensors
            return torch.zeros_like(beta), torch.zeros_like(payload), None, None, None
        beta, payload_src, is_start, idx_m, chunk_carries = ctx.saved_tensors
        dev = beta.device
        n = beta.shape[0]
        if grad_bank_m is None:
            return torch.zeros_like(beta), torch.zeros_like(payload_src), None, None, None
        chunk = ctx.scan_chunk_size
        grad_beta = torch.empty_like(beta)
        grad_payload = torch.empty_like(payload_src)
        carry = torch.zeros((SLOTS, HIDDEN), dtype=torch.float32, device=dev)
        starts = list(range(0, n, chunk))
        for c_idx in range(len(starts) - 1, -1, -1):
            start = starts[c_idx]
            end = min(start + chunk, n)
            clen = end - start
            pay_c = payload_src[start:end]
            bc_fwd = beta[start:end, :, None]
            is_s_fwd = is_start[start:end, None, None]
            a_fwd = torch.where(is_s_fwd, 0.0, 1.0 - bc_fwd)
            b_fwd = bc_fwd * pay_c[:, None, :]
            c_init = chunk_carries[c_idx]
            b_fwd[0].add_(a_fwd[0] * c_init)
            s_fwd = _segmented_affine_scan(a_fwd, b_fwd, reverse=False, chunk_size=None)
            pre_c = pay_c.new_empty((clen, SLOTS, HIDDEN))
            pre_c[0].copy_(torch.zeros_like(c_init) if bool(is_start[start]) else c_init)
            if clen > 1:
                pre_c[1:].copy_(
                    torch.where(is_start[start + 1 : end, None, None], 0.0, s_fwd[:-1])
                )
            del a_fwd, b_fwd, s_fwd

            is_next_start = torch.empty((clen,), dtype=torch.bool, device=is_start.device)
            if end < n:
                is_next_start.copy_(is_start[start + 1 : end + 1])
            else:
                if clen > 1:
                    is_next_start[:-1].copy_(is_start[start + 1 : end])
                is_next_start[-1] = True

            gs_chunk = torch.zeros((clen, SLOTS, HIDDEN), dtype=torch.float32, device=dev)
            hi_p = min(end + 1, n)
            in_grad = (idx_m >= start + 1) & (idx_m < hi_p)
            if bool(in_grad.any()):
                pos_g = torch.nonzero(in_grad, as_tuple=False).flatten()
                rel_p = idx_m[pos_g] - (start + 1)
                gs_chunk.index_add_(0, rel_p, grad_bank_m[pos_g])
            gs_chunk.masked_fill_(is_next_start[:, None, None], 0.0)

            a_chunk = beta.new_empty((clen, SLOTS, 1))
            if end < n:
                a_chunk.copy_(1.0 - beta[start + 1 : end + 1, :, None])
            else:
                if clen > 1:
                    a_chunk[:-1].copy_(1.0 - beta[start + 1 : end, :, None])
                a_chunk[-1].zero_()
            a_chunk.masked_fill_(is_next_start[:, None, None], 0.0)
            gs_chunk[-1].add_(a_chunk[-1] * carry)
            af_chunk = _segmented_affine_scan(a_chunk, gs_chunk, reverse=True, chunk_size=None)
            grad_beta[start:end].copy_((af_chunk * (pay_c[:, None, :] - pre_c)).sum(-1))
            grad_payload[start:end].copy_((af_chunk * beta[start:end, :, None]).sum(-2))
            carry = af_chunk[0]
            del pre_c, gs_chunk, a_chunk, af_chunk
        return grad_beta, grad_payload, None, None, None


class Controller(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name in ("goal", "proposal", "return_message", "payload", "terminal"):
            setattr(self, name, nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16))
        self.role = nn.Parameter(torch.zeros(3, 1024, dtype=torch.bfloat16))
        self.slot = nn.Parameter(torch.zeros(2, 1024, dtype=torch.bfloat16))
        self.mix = nn.ModuleList(
            [nn.Linear(1024, 8, bias=True, dtype=torch.bfloat16) for _ in PROCEDURE]
        )
        self.goal_gate_weight = nn.Parameter(torch.zeros(1024, dtype=torch.bfloat16))
        self.goal_gate_bias = nn.Parameter(torch.zeros((), dtype=torch.bfloat16))
        self.strength_weight = nn.Parameter(torch.zeros(1024, dtype=torch.bfloat16))
        self.strength_bias = nn.Parameter(torch.zeros((), dtype=torch.bfloat16))
        self.address = nn.Linear(1024, 2, bias=True, dtype=torch.bfloat16)
        self.terminal_gate_logit = nn.Parameter(torch.zeros((), dtype=torch.bfloat16))

    def initialize_root(
        self, evidence: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Track B1 Sweep 1 initialization: 1 root workspace [N, 1, 1024]."""
        common = self.goal(rms(evidence)).float()
        g0 = torch.tanh(common + self.role[0].float()).to(evidence.dtype)[:, None, :]
        r0 = (evidence.float()[:, None, :] + 0.1 * g0.float() + self.role[0].float()).to(
            evidence.dtype
        )
        c0 = evidence.new_zeros((evidence.shape[0], 1, 2, 1024))
        return r0, g0, c0

    def spawn_sweep2_workspaces(
        self,
        evidence_m: torch.Tensor,
        root_r: torch.Tensor,
        root_g: torch.Tensor,
        root_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Spawn the 2 child workspaces around memory-enriched root [M, 3, 1024]."""
        common = self.goal(rms(evidence_m)).float()
        prop = self.proposal(rms(root_r)).float()
        g_child = torch.tanh(common[:, None, :] + prop[:, None, :] + self.role[1:].float()).to(
            evidence_m.dtype
        )
        r_child = (
            evidence_m.float()[:, None, :] + 0.1 * g_child.float() + self.role[1:].float()
        ).to(evidence_m.dtype)
        c_child = evidence_m.new_zeros((evidence_m.shape[0], 2, 2, 1024))
        r = torch.cat((root_r[:, None, :], r_child), dim=1)
        g = torch.cat((root_g[:, None, :], g_child), dim=1)
        c = torch.cat((root_c[:, None, :, :], c_child), dim=1)
        return r, g, c

    def messages(
        self, r: torch.Tensor, g: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        summary = (r.float() + g.float() + c.float().mean(-2)).to(r.dtype)
        down = torch.tanh(self.proposal(rms(summary[:, 0, :])).float()).to(r.dtype)
        up = torch.tanh(self.return_message(rms(summary[:, 1:, :])).float()).to(r.dtype)
        return down, up

    def local_bank_full(
        self,
        r: torch.Tensor,
        g: torch.Tensor,
        c: torch.Tensor,
        down: torch.Tensor,
        up: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        child = torch.stack((down, torch.zeros_like(down)), dim=-2)
        messages = torch.stack((up, child, child), dim=-3)
        bank = torch.cat((r[:, :, None, :], g[:, :, None, :], c + self.slot, messages), dim=-2)
        mask = torch.ones((3, 6), dtype=torch.bool, device=r.device)
        mask[1:, -1] = False
        return bank, mask

    def local_bank_root(self, r: torch.Tensor, g: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return torch.cat((r[:, :, None, :], g[:, :, None, :], c + self.slot), dim=-2)

    def update_goals_root(self, r: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        gamma = torch.sigmoid(
            (rms(r + g).float() * self.goal_gate_weight.float()).sum(-1)
            + self.goal_gate_bias.float()
        )[..., None]
        target = torch.tanh(self.goal(rms(r)).float() + self.role[0].float())
        return ((1.0 - gamma) * g.float() + gamma * target).to(g.dtype)

    def update_goals_full(
        self, r: torch.Tensor, g: torch.Tensor, down: torch.Tensor
    ) -> torch.Tensor:
        gamma = torch.sigmoid(
            (rms(r + g).float() * self.goal_gate_weight.float()).sum(-1)
            + self.goal_gate_bias.float()
        )[..., None]
        target = self.goal(rms(r)).float() + self.role.float()
        incoming = torch.cat(
            (torch.zeros_like(down)[:, None, :], down[:, None, :].expand(-1, 2, 1024)), dim=-2
        )
        target = torch.tanh(target + incoming.float())
        return ((1.0 - gamma) * g.float() + gamma * target).to(g.dtype)

    def write_scratch(
        self, r_next: torch.Tensor, old_goal: torch.Tensor, old_scratch: torch.Tensor
    ) -> torch.Tensor:
        z = rms(r_next + old_goal)
        rho = torch.sigmoid(
            (z.float() * self.strength_weight.float()).sum(-1) + self.strength_bias.float()
        )
        addr = F.linear(z.float(), self.address.weight.float(), self.address.bias.float()).softmax(
            -1
        )
        pay = torch.tanh(self.payload(z).float())
        write = (rho[..., None] * addr)[..., None]
        return ((1.0 - write) * old_scratch.float() + write * pay[..., None, :]).to(
            old_scratch.dtype
        )

    def mix_heads(
        self,
        r: torch.Tensor,
        g: torch.Tensor,
        temporal: torch.Tensor,
        local: torch.Tensor,
        index: int,
    ) -> torch.Tensor:
        mod = self.mix[index]
        logits = F.linear(rms(r + 0.1 * g).float(), mod.weight.float(), mod.bias.float())
        eta = 1e-4 + (1.0 - 2e-4) * logits.sigmoid()
        return ((1.0 - eta[..., None]) * temporal.float() + eta[..., None] * local.float()).to(
            r.dtype
        )

    def terminal_read_root(
        self, r: torch.Tensor, g: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        bank = c[:, 0, :, :] + self.slot
        query = rms(r[:, 0, :].float() + g[:, 0, :].float())
        keys = rms(bank.float())
        scores = (keys * query[:, None, :]).sum(-1) / math.sqrt(1024.0)
        value = (scores.softmax(-1)[..., None] * bank.float()).sum(-2).to(r.dtype)
        projected = self.terminal(value)
        return (
            r[:, 0, :].float() + self.terminal_gate_logit.float().sigmoid() * projected.float()
        ).to(r.dtype)

    def terminal_read_full(
        self, r: torch.Tensor, g: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        _, up = self.messages(r, g, c)
        bank = torch.cat((c[:, 0, :, :] + self.slot, up), dim=-2)
        query = rms(r[:, 0, :].float() + g[:, 0, :].float())
        keys = rms(bank.float())
        scores = (keys * query[:, None, :]).sum(-1) / math.sqrt(1024.0)
        value = (scores.softmax(-1)[..., None] * bank.float()).sum(-2).to(r.dtype)
        projected = self.terminal(value)
        return (
            r[:, 0, :].float() + self.terminal_gate_logit.float().sigmoid() * projected.float()
        ).to(r.dtype)


class MemoryCell(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.slot_code = nn.Parameter(torch.zeros(SLOTS, HIDDEN, dtype=torch.bfloat16))
        self.gate_weight = nn.Parameter(torch.zeros(HIDDEN, dtype=torch.bfloat16))
        self.gate_bias = nn.Parameter(torch.zeros((), dtype=torch.bfloat16))
        self.projection = nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=torch.bfloat16)

    def _gate(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(
            (z.float() * self.gate_weight.float()).sum(-1) / 32.0 + self.gate_bias.float()
        )

    def _payload(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(F.linear(z.to(torch.bfloat16), self.projection.weight).float())

    def read(self, query: torch.Tensor, bank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        addresses = bank + self.slot_code.float()[None]
        keys = normalize_fp32(addresses)
        scores = (query[:, None, :] * keys).sum(-1) / 32.0
        value = (scores.softmax(-1)[..., None] * addresses).sum(-2)
        return self._payload(normalize_fp32(value)), self._gate(query)

    def writes(self, roots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        query = normalize_fp32(roots)
        value = self._payload(query)
        rate = self._gate(query)
        keys = normalize_fp32(self.slot_code.float())
        address = ((query[:, None, :] * keys).sum(-1) / 32.0).softmax(-1)
        return rate[:, None] * address, value


class CoreBackbone(nn.Module):
    """Exact attribute tree matching `core.*` in `model.safetensors`."""

    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN, dtype=torch.bfloat16)
        self.stem = nn.ModuleDict({str(i): DonorBlock(i == 3) for i in STEM})
        self.evidence_layers = nn.ModuleDict({str(i): DonorBlock(False) for i in EVIDENCE})
        self.procedure = nn.ModuleDict({str(i): DonorBlock(True) for i in PROCEDURE})
        self.final_norm = DonorNorm(HIDDEN)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False, dtype=torch.bfloat16)
        self.lm_head.weight = self.embed_tokens.weight
        self.controller = Controller()
        inv_freq = 1.0 / (
            ROPE_THETA ** (torch.arange(0, ROPE_DIM, 2, dtype=torch.float32) / ROPE_DIM)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)


def _local_gqa_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Fast FP32 grouped local attention over 4 or 6 bank slots: q[B, 8, 1, 256], kv[B, S, 2, 256]."""
    bsz = k.shape[0]
    qf = q.float().reshape(bsz, 2, 4, 256)
    kf = k.float().permute(0, 2, 3, 1)  # [B, 2, 256, S]
    vf = v.float().permute(0, 2, 1, 3)  # [B, 2, S, 256]
    scores = torch.matmul(qf, kf) * (1.0 / 16.0)  # [B, 2, 4, S]
    if mask is not None:
        scores = scores.masked_fill(~mask, -float("inf"))
    probs = scores.softmax(dim=-1)
    return torch.matmul(probs, vf).to(q.dtype).reshape(bsz, 8, 256)


@dataclass(frozen=True)
class Sweep2Schedule:
    active_indices: torch.Tensor  # [M] int64 into packed [N]
    loss_subindices: torch.Tensor  # [T_sup] int64 into [M]
    spans: tuple[tuple[int, int, int], ...]  # (ep_start, rel_a, rel_b)
    cu_q: torch.Tensor  # [S + 1] int32
    cu_k: torch.Tensor  # [S + 1] int32
    max_q: int
    max_k: int


def build_sweep2_schedule(
    packed: PackedBatch, target_mask: torch.Tensor, coalesce_gap: int = SWEEP2_COALESCE_GAP
) -> Sweep2Schedule:
    """Coalesce nearby target positions per episode for rectangular varlen FlashAttention."""
    if (
        not isinstance(target_mask, torch.Tensor)
        or target_mask.device.type != "cuda"
        or target_mask.dtype != torch.bool
        or target_mask.ndim != 1
        or target_mask.shape[0] != packed.positions.shape[0]
    ):
        raise ValueError("target mask must be a CUDA bool vector matching packed positions")
    if type(coalesce_gap) is not int or coalesce_gap < 1:
        raise ValueError("target span coalescing gap must be a positive integer")
    if packed.cu_seqlens_i64.device != target_mask.device:
        raise ValueError("packed metadata and target mask must share one CUDA device")
    device = target_mask.device
    cu = packed.cu_seqlens_i64.cpu().tolist()
    mask_cpu = target_mask.detach().cpu().tolist()
    spans: list[tuple[int, int, int]] = []
    active_idx: list[int] = []
    loss_subidx: list[int] = []
    offset_m = 0

    for ep in range(len(cu) - 1):
        ep_start, ep_end = cu[ep], cu[ep + 1]
        rel_targets = [i for i in range(ep_end - ep_start) if mask_cpu[ep_start + i]]
        if not rel_targets:
            continue
        cur_a = rel_targets[0]
        cur_b = cur_a + 1
        cur_targets = [cur_a]
        groups: list[tuple[int, int, list[int]]] = []
        for pos in rel_targets[1:]:
            if pos - cur_b < coalesce_gap:
                cur_b = pos + 1
                cur_targets.append(pos)
            else:
                groups.append((cur_a, cur_b, cur_targets))
                cur_a, cur_b, cur_targets = pos, pos + 1, [pos]
        groups.append((cur_a, cur_b, cur_targets))

        for a, b, t_list in groups:
            spans.append((ep_start, a, b))
            active_idx.extend(range(ep_start + a, ep_start + b))
            for t in t_list:
                loss_subidx.append(offset_m + (t - a))
            offset_m += b - a

    cu_q_list, cu_k_list = [0], [0]
    max_q, max_k = 0, 0
    for _, a, b in spans:
        lq, lk = b - a, b
        cu_q_list.append(cu_q_list[-1] + lq)
        cu_k_list.append(cu_k_list[-1] + lk)
        max_q = max(max_q, lq)
        max_k = max(max_k, lk)

    return Sweep2Schedule(
        active_indices=torch.tensor(active_idx, dtype=torch.long, device=device),
        loss_subindices=torch.tensor(loss_subidx, dtype=torch.long, device=device),
        spans=tuple(spans),
        cu_q=torch.tensor(cu_q_list, dtype=torch.int32, device=device),
        cu_k=torch.tensor(cu_k_list, dtype=torch.int32, device=device),
        max_q=max_q,
        max_k=max_k,
    )


def sharded_tied_ce_loss(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    shard_rows: int = CE_SHARD_ROWS,
) -> tuple[torch.Tensor, int]:
    """Compute exact FP32 cross-entropy over tied BF16 lm_head without materializing [M, 248320] FP32."""
    require_cuda(hidden, "hidden states")
    require_cuda(targets, "targets")
    require_cuda(weight, "language head weight")
    if hidden.ndim != 2 or hidden.shape[1] != HIDDEN or hidden.dtype != torch.bfloat16:
        raise ValueError("hidden states must be CUDA BF16 [tokens, 1024]")
    if targets.dtype != torch.long or targets.ndim != 1 or targets.shape[0] != hidden.shape[0]:
        raise ValueError("targets must be CUDA int64 [tokens]")
    if weight.shape != (VOCAB, HIDDEN) or weight.dtype != torch.bfloat16:
        raise ValueError("language head must be tied CUDA BF16 [248320, 1024]")
    if type(shard_rows) is not int or shard_rows < 1:
        raise ValueError("vocabulary head shard size must be positive")
    if hidden.shape[0] == 0:
        return hidden.sum() * 0.0, 0
    if bool(((targets < 0) | (targets >= VOCAB)).any()):
        raise ValueError("target token ID is outside the native vocabulary")
    use_checkpoint = torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad)
    correct = 0
    if use_checkpoint and hidden.shape[0] > shard_rows:
        n_rows = hidden.shape[0]
        holder: dict[str, int] = {}

        class _ChunkedShardedCEFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, h_in: torch.Tensor, w_in: torch.Tensor):
                ctx.save_for_backward(h_in, w_in)
                total_loss = torch.zeros((), dtype=torch.float32, device=h_in.device)
                corr = 0
                with torch.no_grad():
                    for start in range(0, n_rows, shard_rows):
                        hc = h_in[start : start + shard_rows]
                        yc = targets[start : start + shard_rows]
                        logits = F.linear(hc, w_in)
                        corr += int((logits.argmax(dim=-1) == yc).sum().item())
                        total_loss.add_(F.cross_entropy(logits.float(), yc, reduction="sum"))
                holder["correct"] = corr
                return total_loss / n_rows

            @staticmethod
            @once_differentiable
            def backward(ctx, grad_out: torch.Tensor):
                h_in, w_in = ctx.saved_tensors
                need_h = bool(ctx.needs_input_grad[0])
                need_w = bool(ctx.needs_input_grad[1])
                grad_h = torch.empty_like(h_in) if need_h else None
                grad_w = torch.zeros_like(w_in) if need_w else None
                scale = grad_out.float() / n_rows
                for start in range(0, n_rows, shard_rows):
                    end = min(start + shard_rows, n_rows)
                    hc = h_in[start:end].detach().requires_grad_(need_h)
                    wc = w_in.detach().requires_grad_(need_w) if need_w else w_in
                    yc = targets[start:end]
                    with torch.enable_grad():
                        loss_c = F.cross_entropy(F.linear(hc, wc).float(), yc, reduction="sum")
                        torch.autograd.backward(loss_c, scale)
                    if grad_h is not None and hc.grad is not None:
                        grad_h[start:end].copy_(hc.grad)
                    if grad_w is not None and wc.grad is not None:
                        grad_w.add_(wc.grad)
                    del hc, wc, loss_c
                return grad_h, grad_w

        loss_out = _ChunkedShardedCEFn.apply(hidden, weight)
        return loss_out, holder["correct"]

    losses = []
    for start in range(0, hidden.shape[0], shard_rows):
        h_chunk = hidden[start : start + shard_rows]
        y_chunk = targets[start : start + shard_rows]
        if use_checkpoint:
            with torch.no_grad():
                logits = F.linear(h_chunk, weight)
                correct += int((logits.argmax(dim=-1) == y_chunk).sum().item())

            def _shard_ce(
                h: torch.Tensor,
                w: torch.Tensor,
                y: torch.Tensor = y_chunk,
            ) -> torch.Tensor:
                return F.cross_entropy(F.linear(h, w).float(), y, reduction="sum")

            losses.append(checkpoint(_shard_ce, h_chunk, weight, use_reentrant=False))
        else:
            logits = F.linear(h_chunk, weight)
            with torch.no_grad():
                correct += int((logits.argmax(dim=-1) == y_chunk).sum().item())
            losses.append(F.cross_entropy(logits.float(), y_chunk, reduction="sum"))
    return torch.stack(losses).sum() / hidden.shape[0], correct


class OmniLanguageEngine(nn.Module):
    """348-parameter language engine with Track A varlen + Track B1 asymmetric workspaces."""

    def __init__(
        self,
        alpha: float = 0.1,
        gradient_checkpointing: bool = True,
        long_context_chunking: bool = False,
        source_checkpoint_group: int = SOURCE_CHECKPOINT_GROUP,
        sweep1_token_chunk: int = SWEEP1_TOKEN_CHUNK,
        memory_scan_chunk: int = MEMORY_SCAN_CHUNK,
    ) -> None:
        super().__init__()
        if source_checkpoint_group < 1:
            raise ValueError("source_checkpoint_group must be >= 1")
        if sweep1_token_chunk < 1 or memory_scan_chunk < 1:
            raise ValueError("sweep1_token_chunk and memory_scan_chunk must be >= 1")
        self.core = CoreBackbone()
        self.memory = MemoryCell()
        self.alpha = float(alpha)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.long_context_chunking = bool(long_context_chunking)
        self.source_checkpoint_group = int(source_checkpoint_group)
        self.sweep1_token_chunk = int(sweep1_token_chunk)
        self.memory_scan_chunk = int(memory_scan_chunk)

    def configure_long_context_chunking(
        self,
        enabled: bool = True,
        *,
        source_checkpoint_group: int = SOURCE_CHECKPOINT_GROUP,
        sweep1_token_chunk: int = SWEEP1_TOKEN_CHUNK,
        memory_scan_chunk: int = MEMORY_SCAN_CHUNK,
    ) -> None:
        if source_checkpoint_group < 1:
            raise ValueError("source_checkpoint_group must be >= 1")
        if sweep1_token_chunk < 1 or memory_scan_chunk < 1:
            raise ValueError("sweep1_token_chunk and memory_scan_chunk must be >= 1")
        self.long_context_chunking = bool(enabled)
        self.source_checkpoint_group = int(source_checkpoint_group)
        self.sweep1_token_chunk = int(sweep1_token_chunk)
        self.memory_scan_chunk = int(memory_scan_chunk)

    def _run_source_layer(
        self, name: str, block: DonorBlock, h: torch.Tensor, packed: PackedBatch
    ) -> torch.Tensor:
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        gdn_chunk = GDN_TOKEN_CHUNK if self.long_context_chunking else None
        if name == "3":
            return block.stem_attn_varlen(
                h,
                packed.positions,
                self.core.inv_freq,
                packed.cu_seqlens_i32,
                packed.max_seqlen,
                token_chunk=gdn_chunk,
                use_checkpoint=use_ckpt,
            )
        return block.gdn_varlen(
            h,
            packed.seq_idx,
            packed.cu_seqlens_i64,
            token_chunk=gdn_chunk,
            use_checkpoint=use_ckpt,
        )

    def encode_source(self, x: torch.Tensor, packed: PackedBatch) -> torch.Tensor:
        require_cuda(x, "inputs_embeds")
        layers = (*self.core.stem.items(), *self.core.evidence_layers.items())
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        if self.long_context_chunking:
            group_size = max(1, self.source_checkpoint_group)
            if x.shape[0] > ON_THE_FLY_KV_THRESHOLD and group_size < 7:
                group_size = 7
            engine = self
            for start in range(0, len(layers), group_size):
                group = layers[start : start + group_size]
                if not use_ckpt:
                    for lname, blk in group:
                        x = self._run_source_layer(lname, blk, x, packed)
                    continue
                grp_param_grad = any(
                    p.requires_grad for _, blk in group for p in blk.parameters()
                )
                if not x.requires_grad and not grp_param_grad:
                    with torch.no_grad():
                        for lname, blk in group:
                            x = self._run_source_layer(lname, blk, x, packed)
                    continue

                class _SourceGroupCkptFn(torch.autograd.Function):
                    @staticmethod
                    def forward(
                        ctx,
                        h_in: torch.Tensor,
                        _trigger: torch.Tensor,
                        grp: tuple[tuple[str, DonorBlock], ...] = group,
                    ) -> torch.Tensor:
                        ctx.save_for_backward(h_in)
                        ctx.grp = grp
                        h_cur = h_in
                        with torch.no_grad():
                            for lname, blk in grp:
                                h_cur = engine._run_source_layer(lname, blk, h_cur, packed)
                        return h_cur

                    @staticmethod
                    @once_differentiable
                    def backward(ctx, grad_out: torch.Tensor):
                        (h_in,) = ctx.saved_tensors
                        need_h = bool(ctx.needs_input_grad[0])
                        grp = ctx.grp
                        n_grp = len(grp)
                        if n_grp == 1:
                            h_leaf = h_in.detach().requires_grad_(need_h)
                            lname0, blk0 = grp[0]
                            with torch.enable_grad():
                                h_out = engine._run_source_layer(lname0, blk0, h_leaf, packed)
                                if h_out.requires_grad:
                                    torch.autograd.backward(h_out, grad_out)
                            return h_leaf.grad if need_h else None, None

                        inter_inputs: list[torch.Tensor] = [h_in]
                        with torch.no_grad():
                            h_cur = h_in
                            for lname, blk in grp[:-1]:
                                h_cur = engine._run_source_layer(lname, blk, h_cur, packed)
                                inter_inputs.append(h_cur)
                            del h_cur

                        g_cur = grad_out
                        for idx_l in range(n_grp - 1, -1, -1):
                            lname_l, blk_l = grp[idx_l]
                            need_prev = (idx_l > 0) or need_h
                            h_src = inter_inputs.pop()
                            h_leaf = h_src.detach().requires_grad_(need_prev)
                            del h_src
                            with torch.enable_grad():
                                h_out = engine._run_source_layer(lname_l, blk_l, h_leaf, packed)
                                if h_out.requires_grad and g_cur is not None:
                                    torch.autograd.backward(h_out, g_cur)
                            g_cur = h_leaf.grad if need_prev else None
                            del h_leaf, h_out
                        return g_cur if need_h else None, None

                trigger = torch.empty(0, device=x.device, requires_grad=grp_param_grad)
                x = _SourceGroupCkptFn.apply(x, trigger)
            return x

        for name, block in layers:
            def run_layer(
                h: torch.Tensor, lname: str = name, blk: DonorBlock = block
            ) -> torch.Tensor:
                return self._run_source_layer(lname, blk, h, packed)

            x = checkpoint(run_layer, x, use_reentrant=False) if use_ckpt else run_layer(x)
        return x

    def _project_archive_no_grad(
        self, evidence: torch.Tensor, positions: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        n = evidence.shape[0]
        chunk = max(1, self.sweep1_token_chunk)
        ka_list: list[torch.Tensor] = []
        va_list: list[torch.Tensor] = []
        with torch.no_grad():
            for si in range(5):
                blk = self.core.procedure[str(PROCEDURE[si])]
                if n <= chunk:
                    ka, va = blk.self_attn.key_value(
                        blk.input_layernorm(evidence), positions, self.core.inv_freq
                    )
                else:
                    ka = torch.empty((n, 2, 256), dtype=evidence.dtype, device=evidence.device)
                    va = torch.empty((n, 2, 256), dtype=evidence.dtype, device=evidence.device)
                    for start in range(0, n, chunk):
                        end = min(start + chunk, n)
                        kc, vc = blk.self_attn.key_value(
                            blk.input_layernorm(evidence[start:end]),
                            positions[start:end],
                            self.core.inv_freq,
                        )
                        ka[start:end].copy_(kc)
                        va[start:end].copy_(vc)
                ka_list.append(ka)
                va_list.append(va)
        return ka_list, va_list

    def _backward_archive_kv(
        self,
        evidence: torch.Tensor,
        positions: torch.Tensor,
        grad_ka_list: list[torch.Tensor | None],
        grad_va_list: list[torch.Tensor | None],
        grad_ev: torch.Tensor | None,
    ) -> None:
        n = evidence.shape[0]
        chunk = max(1, self.sweep1_token_chunk)
        for si in range(5):
            gka = grad_ka_list[si]
            gva = grad_va_list[si]
            grad_ka_list[si] = None
            grad_va_list[si] = None
            if gka is None or gva is None:
                continue
            blk = self.core.procedure[str(PROCEDURE[si])]
            blk_req = any(
                p.requires_grad
                for p in (
                    *blk.input_layernorm.parameters(),
                    *blk.self_attn.k_proj.parameters(),
                    *blk.self_attn.v_proj.parameters(),
                    *blk.self_attn.k_norm.parameters(),
                )
            )
            if grad_ev is None and not blk_req:
                del gka, gva
                continue
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                ev_c = evidence[start:end].detach().requires_grad_(grad_ev is not None)
                with torch.enable_grad():
                    kc, vc = blk.self_attn.key_value(
                        blk.input_layernorm(ev_c), positions[start:end], self.core.inv_freq
                    )
                    torch.autograd.backward((kc, vc), (gka[start:end], gva[start:end]))
                if grad_ev is not None and ev_c.grad is not None:
                    grad_ev[start:end].add_(ev_c.grad)
                del ev_c, kc, vc
            del gka, gva

    def project_archive(
        self, evidence: torch.Tensor, positions: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        projected = []
        for block in self.core.procedure.values():
            if use_ckpt:

                def run_proj(
                    ev: torch.Tensor, blk: DonorBlock = block
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    return blk.self_attn.key_value(
                        blk.input_layernorm(ev), positions, self.core.inv_freq
                    )

                k, v = checkpoint(run_proj, evidence, use_reentrant=False)
            else:
                k, v = block.self_attn.key_value(
                    block.input_layernorm(evidence), positions, self.core.inv_freq
                )
            projected.append((k, v))
        return tuple(projected)

    def _substep_sweep1_root(
        self,
        r: torch.Tensor,
        g: torch.Tensor,
        c: torch.Tensor,
        k_arch: torch.Tensor,
        v_arch: torch.Tensor,
        packed: PackedBatch,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        block = self.core.procedure[str(PROCEDURE[index])]
        n = r.shape[0]
        pos = packed.positions[:, None]
        q, gate = block.self_attn.query(
            block.input_layernorm(r + 0.1 * g), pos, self.core.inv_freq
        )
        temporal = flash_attn_varlen_func(
            q[:, 0],
            k_arch,
            v_arch,
            cu_seqlens_q=packed.cu_seqlens_i32,
            cu_seqlens_k=packed.cu_seqlens_i32,
            max_seqlen_q=packed.max_seqlen,
            max_seqlen_k=packed.max_seqlen,
            dropout_p=0.0,
            softmax_scale=1.0 / 16.0,
            causal=True,
        )[:, None, :, :]
        bank = self.core.controller.local_bank_root(r, g, c)
        lk, lv = block.self_attn.key_value(
            block.input_layernorm(bank), pos[..., None].expand(n, 1, 4), self.core.inv_freq
        )
        local = _local_gqa_attention(
            q.reshape(n, 8, 1, 256), lk.reshape(n, 4, 2, 256), lv.reshape(n, 4, 2, 256)
        ).reshape(n, 1, 8, 256)
        mixed = self.core.controller.mix_heads(r, g, temporal, local, index)
        u = r + block.self_attn.o_proj((mixed * gate.sigmoid()).reshape(n, 1, 2048))
        r_next = u + block.mlp(block.post_attention_layernorm(u))
        g_next = self.core.controller.update_goals_root(r, g)
        c_next = self.core.controller.write_scratch(r_next, g, c)
        return r_next, g_next, c_next

    def _substep_sweep2_full(
        self,
        r: torch.Tensor,
        g: torch.Tensor,
        c: torch.Tensor,
        k_source: torch.Tensor,
        v_source: torch.Tensor,
        positions_m: torch.Tensor,
        schedule: Sweep2Schedule,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        block = self.core.procedure[str(PROCEDURE[index])]
        m = r.shape[0]
        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()

        def _pre_attn(
            rc: torch.Tensor, gc: torch.Tensor, posc: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            pos3c = posc[:, None].expand(rc.shape[0], 3)
            return block.self_attn.query(
                block.input_layernorm(rc + 0.1 * gc), pos3c, self.core.inv_freq
            )

        if use_ckpt and m > SWEEP2_TOKEN_CHUNK:
            q_chunks, gate_chunks = [], []
            for start in range(0, m, SWEEP2_TOKEN_CHUNK):
                end = start + SWEEP2_TOKEN_CHUNK
                qc, gatec = checkpoint(
                    _pre_attn,
                    r[start:end],
                    g[start:end],
                    positions_m[start:end],
                    use_reentrant=False,
                )
                q_chunks.append(qc)
                gate_chunks.append(gatec)
            q = torch.cat(q_chunks, dim=0)
            gate = torch.cat(gate_chunks, dim=0)
        else:
            q, gate = _pre_attn(r, g, positions_m)

        # Map (frame=3, kv_group=2, sub=4) -> (kv_group=2, frame=3, sub=4) = 24 heads sharing 2 KV heads
        q_packed = (
            q.reshape(m, 3, 2, 4, 256).permute(0, 2, 1, 3, 4).reshape(m, 24, 256).contiguous()
        )
        t_packed = flash_attn_varlen_func(
            q_packed,
            k_source,
            v_source,
            cu_seqlens_q=schedule.cu_q,
            cu_seqlens_k=schedule.cu_k,
            max_seqlen_q=schedule.max_q,
            max_seqlen_k=schedule.max_k,
            dropout_p=0.0,
            softmax_scale=1.0 / 16.0,
            causal=True,
        )
        temporal = t_packed.reshape(m, 2, 3, 4, 256).permute(0, 2, 1, 3, 4).reshape(m, 3, 8, 256)

        def _post_attn(
            rc: torch.Tensor,
            gc: torch.Tensor,
            cc: torch.Tensor,
            posc: torch.Tensor,
            qc: torch.Tensor,
            gatec: torch.Tensor,
            tempc: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mc = rc.shape[0]
            down, up = self.core.controller.messages(rc, gc, cc)
            bank, local_mask = self.core.controller.local_bank_full(rc, gc, cc, down, up)
            pos3c = posc[:, None].expand(mc, 3)
            lk, lv = block.self_attn.key_value(
                block.input_layernorm(bank), pos3c[..., None].expand(mc, 3, 6), self.core.inv_freq
            )
            mask_flat = (
                local_mask[None, :, None, None, :].expand(mc, 3, 2, 4, 6).reshape(mc * 3, 2, 4, 6)
            )
            local = _local_gqa_attention(
                qc.reshape(mc * 3, 8, 1, 256),
                lk.reshape(mc * 3, 6, 2, 256),
                lv.reshape(mc * 3, 6, 2, 256),
                mask_flat,
            ).reshape(mc, 3, 8, 256)
            mixed = self.core.controller.mix_heads(rc, gc, tempc, local, index)
            u = rc + block.self_attn.o_proj((mixed * gatec.sigmoid()).reshape(mc, 3, 2048))
            r_next = u + block.mlp(block.post_attention_layernorm(u))
            g_next = self.core.controller.update_goals_full(rc, gc, down)
            c_next = self.core.controller.write_scratch(r_next, gc, cc)
            return r_next, g_next, c_next

        if use_ckpt and m > SWEEP2_TOKEN_CHUNK:
            r_chunks, g_chunks, c_chunks = [], [], []
            for start in range(0, m, SWEEP2_TOKEN_CHUNK):
                end = start + SWEEP2_TOKEN_CHUNK
                rn, gn, cn = checkpoint(
                    _post_attn,
                    r[start:end],
                    g[start:end],
                    c[start:end],
                    positions_m[start:end],
                    q[start:end],
                    gate[start:end],
                    temporal[start:end],
                    use_reentrant=False,
                )
                r_chunks.append(rn)
                g_chunks.append(gn)
                c_chunks.append(cn)
            return torch.cat(r_chunks, dim=0), torch.cat(g_chunks, dim=0), torch.cat(c_chunks, dim=0)
        return _post_attn(r, g, c, positions_m, q, gate, temporal)

    def _any_sweep1_param_requires_grad(self) -> bool:
        return any(
            p.requires_grad
            for mod in (self.core.controller, self.core.procedure, self.memory)
            for p in mod.parameters()
        )

    def _any_sweep2_param_requires_grad(self) -> bool:
        return any(
            p.requires_grad
            for mod in (self.core.controller, self.core.procedure, self.core.final_norm)
            for p in mod.parameters()
        )

    def _any_proc_kv_param_requires_grad(self) -> bool:
        for si in range(5):
            blk = self.core.procedure[str(PROCEDURE[si])]
            if any(
                p.requires_grad
                for p in (
                    *blk.input_layernorm.parameters(),
                    *blk.self_attn.k_proj.parameters(),
                    *blk.self_attn.v_proj.parameters(),
                    *blk.self_attn.k_norm.parameters(),
                )
            ):
                return True
        return False

    def _build_sweep1_chunk_specs(
        self, packed: PackedBatch, idx_m: torch.Tensor, n_tokens: int
    ) -> list[tuple[int, int, torch.Tensor, tuple[tuple[int, int], ...], torch.Tensor, torch.Tensor, int, int, torch.Tensor, torch.Tensor]]:
        chunk = max(1, self.sweep1_token_chunk)
        pos = packed.positions[:, None]
        dev = packed.positions.device
        if n_tokens <= chunk:
            pos_in_m = torch.arange(idx_m.numel(), dtype=torch.long, device=dev)
            return [
                (
                    0,
                    n_tokens,
                    pos,
                    ((0, n_tokens),),
                    packed.cu_seqlens_i32,
                    packed.cu_seqlens_i32,
                    packed.max_seqlen,
                    packed.max_seqlen,
                    pos_in_m,
                    idx_m,
                )
            ]

        cu_list = packed.cu_seqlens_i64.detach().cpu().tolist()
        num_eps = len(cu_list) - 1
        ep_cursor = 0
        specs = []
        for start in range(0, n_tokens, chunk):
            end = min(start + chunk, n_tokens)
            while ep_cursor < num_eps and cu_list[ep_cursor + 1] <= start:
                ep_cursor += 1
            kv_ranges: list[tuple[int, int]] = []
            cu_q_list = [0]
            cu_k_list = [0]
            max_q_c = 0
            max_k_c = 0
            e = ep_cursor
            while e < num_eps and cu_list[e] < end:
                es = cu_list[e]
                seg_s = max(start, es)
                seg_e = min(end, cu_list[e + 1])
                lq = seg_e - seg_s
                lk = seg_e - es
                kv_ranges.append((es, seg_e))
                cu_q_list.append(cu_q_list[-1] + lq)
                cu_k_list.append(cu_k_list[-1] + lk)
                max_q_c = max(max_q_c, lq)
                max_k_c = max(max_k_c, lk)
                e += 1
            in_m = (idx_m >= start) & (idx_m < end)
            pos_in_m = torch.nonzero(in_m, as_tuple=False).flatten()
            rel_m = idx_m[pos_in_m] - start if pos_in_m.numel() > 0 else pos_in_m
            specs.append(
                (
                    start,
                    end,
                    pos[start:end],
                    tuple(kv_ranges),
                    torch.tensor(cu_q_list, dtype=torch.int32, device=dev),
                    torch.tensor(cu_k_list, dtype=torch.int32, device=dev),
                    max_q_c,
                    max_k_c,
                    pos_in_m,
                    rel_m,
                )
            )
        return specs

    def _eval_sweep1_chunk(
        self,
        ev_c: torch.Tensor,
        kv_slices_5: list[tuple[torch.Tensor, torch.Tensor]] | None,
        pos_c: torch.Tensor,
        cq: torch.Tensor,
        ck: torch.Tensor,
        mq: int,
        mk: int,
        rel_m: torch.Tensor,
        *,
        ev_full: torch.Tensor | None = None,
        pos_full: torch.Tensor | None = None,
        kv_ranges: tuple[tuple[int, int], ...] | None = None,
        grad_ev_accum: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        nc = ev_c.shape[0]
        use_sub_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        ev_chunk = max(1, self.sweep1_token_chunk)
        r, g, c = self.core.controller.initialize_root(ev_c)
        for si in range(5):
            blk = self.core.procedure[str(PROCEDURE[si])]
            qc, gatec = blk.self_attn.query(
                blk.input_layernorm(r + 0.1 * g), pos_c, self.core.inv_freq
            )
            if kv_slices_5 is None:
                assert ev_full is not None and pos_full is not None and kv_ranges is not None
                engine_ref = self
                blk_cur = blk
                blk_req = any(
                    p.requires_grad
                    for p in (
                        *blk_cur.input_layernorm.parameters(),
                        *blk_cur.self_attn.k_proj.parameters(),
                        *blk_cur.self_attn.v_proj.parameters(),
                        *blk_cur.self_attn.k_norm.parameters(),
                    )
                )
                blk_req_cur = blk_req

                def _proj_s1_ranges_no_grad(
                    dtype_q: torch.dtype,
                    dev_q: torch.device,
                    b_mod: DonorBlock = blk_cur,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    total_k = sum(se - es for es, se in kv_ranges)
                    kc_buf = torch.empty((total_k, 2, 256), dtype=dtype_q, device=dev_q)
                    vc_buf = torch.empty((total_k, 2, 256), dtype=dtype_q, device=dev_q)
                    off = 0
                    with torch.no_grad():
                        for es, se in kv_ranges:
                            for s_i in range(es, se, ev_chunk):
                                e_i = min(s_i + ev_chunk, se)
                                kc_i, vc_i = b_mod.self_attn.key_value(
                                    b_mod.input_layernorm(ev_full[s_i:e_i]),
                                    pos_full[s_i:e_i],
                                    engine_ref.core.inv_freq,
                                )
                                ln_i = e_i - s_i
                                kc_buf[off : off + ln_i].copy_(kc_i)
                                vc_buf[off : off + ln_i].copy_(vc_i)
                                off += ln_i
                    return kc_buf, vc_buf

                proj_s1_fn = _proj_s1_ranges_no_grad

                if not torch.is_grad_enabled():
                    kc_t, vc_t = proj_s1_fn(qc.dtype, qc.device)
                    tempc = flash_attn_varlen_func(
                        qc[:, 0],
                        kc_t,
                        vc_t,
                        cu_seqlens_q=cq,
                        cu_seqlens_k=ck,
                        max_seqlen_q=mq,
                        max_seqlen_k=mk,
                        dropout_p=0.0,
                        softmax_scale=1.0 / 16.0,
                        causal=True,
                    )[:, None, :, :]
                    del kc_t, vc_t
                else:
                    class _OnTheFlySweep1AttnFn(torch.autograd.Function):
                        @staticmethod
                        def forward(ctx, q0_in: torch.Tensor, _trig: torch.Tensor):
                            ctx.b_mod = blk_cur
                            ctx.b_req = blk_req_cur
                            ctx.proj_fn = proj_s1_fn
                            kc_f, vc_f = ctx.proj_fn(q0_in.dtype, q0_in.device)
                            with torch.no_grad():
                                out_0 = flash_attn_varlen_func(
                                    q0_in,
                                    kc_f,
                                    vc_f,
                                    cu_seqlens_q=cq,
                                    cu_seqlens_k=ck,
                                    max_seqlen_q=mq,
                                    max_seqlen_k=mk,
                                    dropout_p=0.0,
                                    softmax_scale=1.0 / 16.0,
                                    causal=True,
                                )
                            del kc_f, vc_f
                            ctx.save_for_backward(q0_in)
                            return out_0

                        @staticmethod
                        @once_differentiable
                        def backward(ctx, grad_out0: torch.Tensor):
                            (q0_in,) = ctx.saved_tensors
                            b_mod: DonorBlock = ctx.b_mod
                            need_q0 = bool(ctx.needs_input_grad[0])
                            need_ev_all = grad_ev_accum is not None
                            need_kv_local = need_ev_all or ctx.b_req
                            kc_b, vc_b = ctx.proj_fn(q0_in.dtype, q0_in.device)
                            ctx.proj_fn = None
                            ctx.b_mod = None
                            dq0 = torch.empty_like(q0_in) if need_q0 else None
                            gkc = torch.zeros_like(kc_b) if need_kv_local else None
                            gvc = torch.zeros_like(vc_b) if need_kv_local else None
                            for sh in range(4):
                                q_p = torch.stack((q0_in[:, sh], q0_in[:, sh + 4]), dim=1).detach().requires_grad_(need_q0)
                                k_p = kc_b.detach().requires_grad_(need_kv_local)
                                v_p = vc_b.detach().requires_grad_(need_kv_local)
                                go_p = torch.stack((grad_out0.detach()[:, sh], grad_out0.detach()[:, sh + 4]), dim=1)
                                with torch.enable_grad():
                                    o_g = flash_attn_varlen_func(
                                        q_p,
                                        k_p,
                                        v_p,
                                        cu_seqlens_q=cq,
                                        cu_seqlens_k=ck,
                                        max_seqlen_q=mq,
                                        max_seqlen_k=mk,
                                        dropout_p=0.0,
                                        softmax_scale=1.0 / 16.0,
                                        causal=True,
                                    )
                                    if o_g.requires_grad:
                                        torch.autograd.backward(o_g, go_p)
                                if dq0 is not None and q_p.grad is not None:
                                    dq0[:, sh].copy_(q_p.grad[:, 0])
                                    dq0[:, sh + 4].copy_(q_p.grad[:, 1])
                                if gkc is not None and k_p.grad is not None:
                                    gkc.add_(k_p.grad)
                                if gvc is not None and v_p.grad is not None:
                                    gvc.add_(v_p.grad)
                                del q_p, k_p, v_p, go_p, o_g
                            del kc_b, vc_b
                            if need_kv_local and gkc is not None and gvc is not None:
                                off = 0
                                for es, se in kv_ranges:
                                    for s_i in range(es, se, ev_chunk):
                                        e_i = min(s_i + ev_chunk, se)
                                        ln_i = e_i - s_i
                                        ev_seg = ev_full[s_i:e_i].detach().requires_grad_(need_ev_all)
                                        with torch.enable_grad():
                                            kc_i, vc_i = b_mod.self_attn.key_value(
                                                b_mod.input_layernorm(ev_seg),
                                                pos_full[s_i:e_i],
                                                engine_ref.core.inv_freq,
                                            )
                                            torch.autograd.backward(
                                                (kc_i, vc_i),
                                                (gkc[off : off + ln_i], gvc[off : off + ln_i]),
                                            )
                                        if grad_ev_accum is not None and ev_seg.grad is not None:
                                            grad_ev_accum[s_i:e_i].add_(ev_seg.grad)
                                        off += ln_i
                                        del ev_seg, kc_i, vc_i
                            del gkc, gvc
                            return dq0, None

                    trig = torch.empty(
                        0, device=qc.device, requires_grad=(blk_req_cur or grad_ev_accum is not None)
                    )
                    tempc = _OnTheFlySweep1AttnFn.apply(qc[:, 0].contiguous(), trig)[:, None, :, :]
            else:
                kc, vc = kv_slices_5[si]
                tempc = flash_attn_varlen_func(
                    qc[:, 0],
                    kc,
                    vc,
                    cu_seqlens_q=cq,
                    cu_seqlens_k=ck,
                    max_seqlen_q=mq,
                    max_seqlen_k=mk,
                    dropout_p=0.0,
                    softmax_scale=1.0 / 16.0,
                    causal=True,
                )[:, None, :, :]

            def _post_s1(
                rc: torch.Tensor,
                gc: torch.Tensor,
                cc: torch.Tensor,
                pc: torch.Tensor,
                q_in: torch.Tensor,
                gate_in: torch.Tensor,
                t_in: torch.Tensor,
                b_mod: DonorBlock = blk,
                step_i: int = si,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                ns = rc.shape[0]
                bankc = self.core.controller.local_bank_root(rc, gc, cc)
                lkc, lvc = b_mod.self_attn.key_value(
                    b_mod.input_layernorm(bankc),
                    pc[..., None].expand(ns, 1, 4),
                    self.core.inv_freq,
                )
                localc = _local_gqa_attention(
                    q_in.reshape(ns, 8, 1, 256),
                    lkc.reshape(ns, 4, 2, 256),
                    lvc.reshape(ns, 4, 2, 256),
                ).reshape(ns, 1, 8, 256)
                mixedc = self.core.controller.mix_heads(rc, gc, t_in, localc, step_i)
                uc = rc + b_mod.self_attn.o_proj((mixedc * gate_in.sigmoid()).reshape(ns, 1, 2048))
                rn_o = uc + b_mod.mlp(b_mod.post_attention_layernorm(uc))
                gn_o = self.core.controller.update_goals_root(rc, gc)
                cn_o = self.core.controller.write_scratch(rn_o, gc, cc)
                return rn_o, gn_o, cn_o

            if use_sub_ckpt and nc > SWEEP2_TOKEN_CHUNK:
                r_p, g_p, c_p = [], [], []
                for s in range(0, nc, SWEEP2_TOKEN_CHUNK):
                    e = min(s + SWEEP2_TOKEN_CHUNK, nc)
                    rs, gs, cs = checkpoint(
                        _post_s1,
                        r[s:e],
                        g[s:e],
                        c[s:e],
                        pos_c[s:e],
                        qc[s:e],
                        gatec[s:e],
                        tempc[s:e],
                        use_reentrant=False,
                    )
                    r_p.append(rs)
                    g_p.append(gs)
                    c_p.append(cs)
                r, g, c = torch.cat(r_p, dim=0), torch.cat(g_p, dim=0), torch.cat(c_p, dim=0)
            else:
                r, g, c = _post_s1(r, g, c, pos_c, qc, gatec, tempc)

        bt, py = self.memory.writes(self.core.controller.terminal_read_root(r, g, c))
        if rel_m.numel() > 0:
            return bt, py, r[rel_m, 0], g[rel_m, 0], c[rel_m, 0]
        return bt, py, None, None, None

    def _run_chunked_sweep1(
        self, evidence: torch.Tensor, packed: PackedBatch, idx_m: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tokens = evidence.shape[0]
        m_tokens = idx_m.numel()
        dev = evidence.device
        specs = self._build_sweep1_chunk_specs(packed, idx_m, n_tokens)

        if not torch.is_grad_enabled():
            beta_o = torch.empty((n_tokens, SLOTS), dtype=torch.float32, device=dev)
            pay_o = torch.empty((n_tokens, HIDDEN), dtype=torch.float32, device=dev)
            r1_m_o = torch.empty((m_tokens, HIDDEN), dtype=evidence.dtype, device=dev)
            g1_m_o = torch.empty((m_tokens, HIDDEN), dtype=evidence.dtype, device=dev)
            c1_m_o = torch.empty((m_tokens, 2, HIDDEN), dtype=evidence.dtype, device=dev)
            if n_tokens > ON_THE_FLY_KV_THRESHOLD:
                pos_all_ng = packed.positions
                for start, end, pos_c, ranges, cq, ck, mq, mk, pos_in_m, rel_m in specs:
                    bt, py, rm, gm, cm = self._eval_sweep1_chunk(
                        evidence[start:end],
                        None,
                        pos_c,
                        cq,
                        ck,
                        mq,
                        mk,
                        rel_m,
                        ev_full=evidence,
                        pos_full=pos_all_ng,
                        kv_ranges=ranges,
                    )
                    beta_o[start:end].copy_(bt)
                    pay_o[start:end].copy_(py)
                    if pos_in_m.numel() > 0 and rm is not None and gm is not None and cm is not None:
                        r1_m_o[pos_in_m] = rm
                        g1_m_o[pos_in_m] = gm
                        c1_m_o[pos_in_m] = cm
                return beta_o, pay_o, r1_m_o, g1_m_o, c1_m_o

            ka_list, va_list = self._project_archive_no_grad(evidence, packed.positions)
            for start, end, pos_c, ranges, cq, ck, mq, mk, pos_in_m, rel_m in specs:
                kv_slices = []
                for si in range(5):
                    if len(ranges) == 1:
                        es0, se0 = ranges[0]
                        kv_slices.append((ka_list[si][es0:se0], va_list[si][es0:se0]))
                    else:
                        kv_slices.append(
                            (
                                torch.cat([ka_list[si][es:se] for es, se in ranges], dim=0),
                                torch.cat([va_list[si][es:se] for es, se in ranges], dim=0),
                            )
                        )
                bt, py, rm, gm, cm = self._eval_sweep1_chunk(
                    evidence[start:end], kv_slices, pos_c, cq, ck, mq, mk, rel_m
                )
                beta_o[start:end].copy_(bt)
                pay_o[start:end].copy_(py)
                if pos_in_m.numel() > 0 and rm is not None and gm is not None and cm is not None:
                    r1_m_o[pos_in_m] = rm
                    g1_m_o[pos_in_m] = gm
                    c1_m_o[pos_in_m] = cm
            del ka_list, va_list
            return beta_o, pay_o, r1_m_o, g1_m_o, c1_m_o

        if not self.gradient_checkpointing:
            projected = self.project_archive(evidence, packed.positions)
            beta_parts, pay_parts = [], []
            r1_m_o = torch.empty((m_tokens, HIDDEN), dtype=evidence.dtype, device=dev)
            g1_m_o = torch.empty((m_tokens, HIDDEN), dtype=evidence.dtype, device=dev)
            c1_m_o = torch.empty((m_tokens, 2, HIDDEN), dtype=evidence.dtype, device=dev)
            rm_chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for start, end, pos_c, ranges, cq, ck, mq, mk, pos_in_m, rel_m in specs:
                kv_slices = []
                for si in range(5):
                    ka_s, va_s = projected[si]
                    if len(ranges) == 1:
                        es0, se0 = ranges[0]
                        kv_slices.append((ka_s[es0:se0], va_s[es0:se0]))
                    else:
                        kv_slices.append(
                            (
                                torch.cat([ka_s[es:se] for es, se in ranges], dim=0),
                                torch.cat([va_s[es:se] for es, se in ranges], dim=0),
                            )
                        )
                bt, py, rm, gm, cm = self._eval_sweep1_chunk(
                    evidence[start:end], kv_slices, pos_c, cq, ck, mq, mk, rel_m
                )
                beta_parts.append(bt)
                pay_parts.append(py)
                if pos_in_m.numel() > 0 and rm is not None and gm is not None and cm is not None:
                    rm_chunks.append((pos_in_m, rm, gm, cm))
            for pos_in_m, rm, gm, cm in rm_chunks:
                r1_m_o = r1_m_o.index_copy(0, pos_in_m, rm)
                g1_m_o = g1_m_o.index_copy(0, pos_in_m, gm)
                c1_m_o = c1_m_o.index_copy(0, pos_in_m, cm)
            return torch.cat(beta_parts, dim=0), torch.cat(pay_parts, dim=0), r1_m_o, g1_m_o, c1_m_o

        engine = self
        any_param_grad = self._any_sweep1_param_requires_grad()

        class _ChunkedSweep1Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, ev_in: torch.Tensor, _trigger: torch.Tensor):
                ctx.save_for_backward(ev_in)
                pos_all_f = packed.positions
                beta_o = torch.empty((n_tokens, SLOTS), dtype=torch.float32, device=dev)
                pay_o = torch.empty((n_tokens, HIDDEN), dtype=torch.float32, device=dev)
                r1_m_o = torch.empty((m_tokens, HIDDEN), dtype=ev_in.dtype, device=dev)
                g1_m_o = torch.empty((m_tokens, HIDDEN), dtype=ev_in.dtype, device=dev)
                c1_m_o = torch.empty((m_tokens, 2, HIDDEN), dtype=ev_in.dtype, device=dev)
                if n_tokens > ON_THE_FLY_KV_THRESHOLD:
                    with torch.no_grad():
                        for start, end, pos_c, ranges, cq, ck, mq, mk, pos_in_m, rel_m in specs:
                            bt, py, rm, gm, cm = engine._eval_sweep1_chunk(
                                ev_in[start:end],
                                None,
                                pos_c,
                                cq,
                                ck,
                                mq,
                                mk,
                                rel_m,
                                ev_full=ev_in,
                                pos_full=pos_all_f,
                                kv_ranges=ranges,
                            )
                            beta_o[start:end].copy_(bt)
                            pay_o[start:end].copy_(py)
                            if (
                                pos_in_m.numel() > 0
                                and rm is not None
                                and gm is not None
                                and cm is not None
                            ):
                                r1_m_o[pos_in_m] = rm
                                g1_m_o[pos_in_m] = gm
                                c1_m_o[pos_in_m] = cm
                    return beta_o, pay_o, r1_m_o, g1_m_o, c1_m_o

                ka_list, va_list = engine._project_archive_no_grad(ev_in, pos_all_f)
                with torch.no_grad():
                    for start, end, pos_c, ranges, cq, ck, mq, mk, pos_in_m, rel_m in specs:
                        kv_slices = []
                        for si in range(5):
                            if len(ranges) == 1:
                                es0, se0 = ranges[0]
                                kv_slices.append((ka_list[si][es0:se0], va_list[si][es0:se0]))
                            else:
                                kv_slices.append(
                                    (
                                        torch.cat([ka_list[si][es:se] for es, se in ranges], dim=0),
                                        torch.cat([va_list[si][es:se] for es, se in ranges], dim=0),
                                    )
                                )
                        bt, py, rm, gm, cm = engine._eval_sweep1_chunk(
                            ev_in[start:end], kv_slices, pos_c, cq, ck, mq, mk, rel_m
                        )
                        beta_o[start:end].copy_(bt)
                        pay_o[start:end].copy_(py)
                        if pos_in_m.numel() > 0 and rm is not None and gm is not None and cm is not None:
                            r1_m_o[pos_in_m] = rm
                            g1_m_o[pos_in_m] = gm
                            c1_m_o[pos_in_m] = cm
                del ka_list, va_list
                return beta_o, pay_o, r1_m_o, g1_m_o, c1_m_o

            @staticmethod
            @once_differentiable
            def backward(ctx, g_beta, g_pay, g_r1_m, g_g1_m, g_c1_m):
                (ev_in,) = ctx.saved_tensors
                need_ev = bool(ctx.needs_input_grad[0])
                need_kv = need_ev or engine._any_proc_kv_param_requires_grad()
                n_ev = ev_in.shape[0]
                pos_all = packed.positions
                ev_chunk = max(1, engine.sweep1_token_chunk)
                grad_ev = torch.zeros_like(ev_in) if need_ev else None

                if n_ev <= ON_THE_FLY_KV_THRESHOLD:
                    ka_list, va_list = engine._project_archive_no_grad(ev_in, pos_all)
                    grad_ka_list: list[torch.Tensor | None] = [
                        torch.zeros_like(ka) if need_kv else None for ka in ka_list
                    ]
                    grad_va_list: list[torch.Tensor | None] = [
                        torch.zeros_like(va) if need_kv else None for va in va_list
                    ]
                    for start, end, pos_c, ranges, cq, ck, mq, mk, pos_in_m, rel_m in specs:
                        ev_c = ev_in[start:end].detach().requires_grad_(need_ev)
                        kv_leaves: list[list[tuple[int, int, torch.Tensor, torch.Tensor]]] = []
                        for si in range(5):
                            step_leaves = []
                            for es, se in ranges:
                                kl = ka_list[si][es:se].detach().requires_grad_(need_kv)
                                vl = va_list[si][es:se].detach().requires_grad_(need_kv)
                                step_leaves.append((es, se, kl, vl))
                            kv_leaves.append(step_leaves)
                        with torch.enable_grad():
                            kv_slices: list[tuple[torch.Tensor, torch.Tensor]] = []
                            for step_leaves in kv_leaves:
                                if len(step_leaves) == 1:
                                    kv_slices.append((step_leaves[0][2], step_leaves[0][3]))
                                else:
                                    kv_slices.append(
                                        (
                                            torch.cat([item[2] for item in step_leaves], dim=0),
                                            torch.cat([item[3] for item in step_leaves], dim=0),
                                        )
                                    )
                            bt, py, rm, gm, cm = engine._eval_sweep1_chunk(
                                ev_c, kv_slices, pos_c, cq, ck, mq, mk, rel_m
                            )
                            outs, grads = [], []
                            if g_beta is not None and bt.requires_grad:
                                outs.append(bt)
                                grads.append(g_beta[start:end])
                            if g_pay is not None and py.requires_grad:
                                outs.append(py)
                                grads.append(g_pay[start:end])
                            if pos_in_m.numel() > 0:
                                if g_r1_m is not None and rm is not None and rm.requires_grad:
                                    outs.append(rm)
                                    grads.append(g_r1_m[pos_in_m])
                                if g_g1_m is not None and gm is not None and gm.requires_grad:
                                    outs.append(gm)
                                    grads.append(g_g1_m[pos_in_m])
                                if g_c1_m is not None and cm is not None and cm.requires_grad:
                                    outs.append(cm)
                                    grads.append(g_c1_m[pos_in_m])
                            if outs:
                                torch.autograd.backward(outs, grads)
                        if grad_ev is not None and ev_c.grad is not None:
                            grad_ev[start:end].add_(ev_c.grad)
                        if need_kv:
                            for si, step_leaves in enumerate(kv_leaves):
                                gka = grad_ka_list[si]
                                gva = grad_va_list[si]
                                assert gka is not None and gva is not None
                                for es, se, kl, vl in step_leaves:
                                    if kl.grad is not None:
                                        gka[es:se].add_(kl.grad)
                                    if vl.grad is not None:
                                        gva[es:se].add_(vl.grad)
                        del ev_c, kv_leaves, kv_slices, bt, py, rm, gm, cm, outs, grads

                    del ka_list, va_list
                    if need_kv:
                        engine._backward_archive_kv(
                            ev_in, pos_all, grad_ka_list, grad_va_list, grad_ev
                        )
                    return grad_ev, None

                for start, end, pos_c, ranges, cq, ck, mq, mk, pos_in_m, rel_m in specs:
                    ev_c = ev_in[start:end].detach().requires_grad_(need_ev)
                    with torch.enable_grad():
                        bt, py, rm, gm, cm = engine._eval_sweep1_chunk(
                            ev_c,
                            None,
                            pos_c,
                            cq,
                            ck,
                            mq,
                            mk,
                            rel_m,
                            ev_full=ev_in,
                            pos_full=pos_all,
                            kv_ranges=ranges,
                            grad_ev_accum=grad_ev,
                        )
                        outs, grads = [], []
                        if g_beta is not None and bt.requires_grad:
                            outs.append(bt)
                            grads.append(g_beta[start:end])
                        if g_pay is not None and py.requires_grad:
                            outs.append(py)
                            grads.append(g_pay[start:end])
                        if pos_in_m.numel() > 0:
                            if g_r1_m is not None and rm is not None and rm.requires_grad:
                                outs.append(rm)
                                grads.append(g_r1_m[pos_in_m])
                            if g_g1_m is not None and gm is not None and gm.requires_grad:
                                outs.append(gm)
                                grads.append(g_g1_m[pos_in_m])
                            if g_c1_m is not None and cm is not None and cm.requires_grad:
                                outs.append(cm)
                                grads.append(g_c1_m[pos_in_m])
                        if outs:
                            torch.autograd.backward(outs, grads)
                    if grad_ev is not None and ev_c.grad is not None:
                        grad_ev[start:end].add_(ev_c.grad)
                    del ev_c, bt, py, rm, gm, cm, outs, grads

                return grad_ev, None

        trigger = torch.empty(0, device=dev, requires_grad=any_param_grad)
        return _ChunkedSweep1Fn.apply(evidence, trigger)

    def _run_fused_memory_prefix_read(
        self,
        beta: torch.Tensor,
        pay: torch.Tensor,
        is_start: torch.Tensor,
        idx_m: torch.Tensor,
        r1_m: torch.Tensor,
        g1_m: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `root_r` directly from `(beta, pay)` without retaining `[M, SLOTS, HIDDEN]` FP32 `bank_m`."""
        m = r1_m.shape[0]
        if m == 0:
            return r1_m.new_empty((0, HIDDEN))
        if not (self.gradient_checkpointing and torch.is_grad_enabled()):
            bank_m = _SegmentedMemoryPrefixGather.apply(
                beta, pay, is_start, idx_m, self.memory_scan_chunk
            )
            mq = normalize_fp32(r1_m.float() + 0.1 * g1_m.float())
            mp, mr = self.memory.read(mq, bank_m)
            return (r1_m.float() + self.alpha * mr[:, None] * mp).to(torch.bfloat16)

        engine = self
        scan_chunk = self.memory_scan_chunk
        chunk = max(1, self.sweep1_token_chunk)
        mem_param_grad = any(p.requires_grad for p in self.memory.parameters())

        class _FusedMemoryPrefixReadFn(torch.autograd.Function):
            @staticmethod
            def forward(
                ctx,
                bt_in: torch.Tensor,
                py_in: torch.Tensor,
                r1_in: torch.Tensor,
                g1_in: torch.Tensor,
                _trigger: torch.Tensor,
            ) -> torch.Tensor:
                n = bt_in.shape[0]
                sc = max(1, int(scan_chunk))
                starts = list(range(0, n, sc))
                carries = py_in.new_empty((len(starts), SLOTS, HIDDEN))
                carry = py_in.new_zeros((SLOTS, HIDDEN))
                p_buf = py_in.new_empty((min(sc, n), SLOTS, HIDDEN))
                out = torch.empty_like(r1_in)
                with torch.no_grad():
                    for c_idx, s0 in enumerate(starts):
                        e0 = min(s0 + sc, n)
                        clen = e0 - s0
                        carries[c_idx].copy_(carry)
                        is_s = is_start[s0:e0, None, None]
                        bc_f = bt_in[s0:e0, :, None]
                        a_c = torch.where(is_s, 0.0, 1.0 - bc_f)
                        b_c = bc_f * py_in[s0:e0, None, :]
                        b_c[0].add_(a_c[0] * carry)
                        s_c = _segmented_affine_scan(a_c, b_c, reverse=False, chunk_size=None)
                        p_c = p_buf[:clen]
                        p_c[0].copy_(torch.zeros_like(carry) if bool(is_start[s0]) else carry)
                        if clen > 1:
                            p_c[1:].copy_(
                                torch.where(is_start[s0 + 1 : e0, None, None], 0.0, s_c[:-1])
                            )
                        m_lo = int(torch.searchsorted(idx_m, s0))
                        m_hi = int(torch.searchsorted(idx_m, e0))
                        for start in range(m_lo, m_hi, chunk):
                            end = min(start + chunk, m_hi)
                            rc = r1_in[start:end]
                            gc = g1_in[start:end]
                            bc = p_c[idx_m[start:end] - s0]
                            mq = normalize_fp32(rc.float() + 0.1 * gc.float())
                            mp, mr = engine.memory.read(mq, bc)
                            out[start:end].copy_(
                                (rc.float() + engine.alpha * mr[:, None] * mp).to(torch.bfloat16)
                            )
                        carry = s_c[-1]
                        del a_c, b_c, s_c
                del p_buf
                ctx.save_for_backward(bt_in, py_in, r1_in, g1_in, carries)
                return out

            @staticmethod
            @once_differentiable
            def backward(ctx, grad_out: torch.Tensor):
                bt_in, py_in, r1_in, g1_in, carries = ctx.saved_tensors
                need_bt = bool(ctx.needs_input_grad[0])
                need_py = bool(ctx.needs_input_grad[1])
                need_r1 = bool(ctx.needs_input_grad[2])
                need_g1 = bool(ctx.needs_input_grad[3])
                need_bank = need_bt or need_py
                need_read_bwd = need_r1 or need_g1 or need_bank or mem_param_grad

                dev_b = bt_in.device
                n = bt_in.shape[0]
                sc = max(1, int(scan_chunk))
                starts = list(range(0, n, sc))
                grad_r1 = torch.empty_like(r1_in) if need_r1 else None
                grad_g1 = torch.empty_like(g1_in) if need_g1 else None
                grad_bt = torch.empty_like(bt_in) if need_bt else None
                grad_py = torch.empty_like(py_in) if need_py else None

                if need_read_bwd or need_bank:
                    carry_b = torch.zeros((SLOTS, HIDDEN), dtype=torch.float32, device=dev_b)
                    upper_boundary_grad: torch.Tensor | None = None
                    for c_idx in range(len(starts) - 1, -1, -1):
                        s0 = starts[c_idx]
                        e0 = min(s0 + sc, n)
                        clen = e0 - s0
                        pay_c = py_in[s0:e0]
                        bc_f = bt_in[s0:e0, :, None]
                        is_sf = is_start[s0:e0, None, None]
                        a_f = torch.where(is_sf, 0.0, 1.0 - bc_f)
                        b_f = bc_f * pay_c[:, None, :]
                        c_init = carries[c_idx]
                        b_f[0].add_(a_f[0] * c_init)
                        s_f = _segmented_affine_scan(a_f, b_f, reverse=False, chunk_size=None)
                        pre_c = pay_c.new_empty((clen, SLOTS, HIDDEN))
                        pre_c[0].copy_(torch.zeros_like(c_init) if bool(is_start[s0]) else c_init)
                        if clen > 1:
                            pre_c[1:].copy_(
                                torch.where(is_start[s0 + 1 : e0, None, None], 0.0, s_f[:-1])
                            )
                        del a_f, b_f, s_f

                        m_lo = int(torch.searchsorted(idx_m, s0))
                        m_hi = int(torch.searchsorted(idx_m, e0))
                        grad_bank_c: torch.Tensor | None = None
                        if need_read_bwd and m_hi > m_lo:
                            if need_bank:
                                grad_bank_c = torch.empty(
                                    (m_hi - m_lo, SLOTS, HIDDEN), dtype=torch.float32, device=dev_b
                                )
                            for start in range(m_lo, m_hi, chunk):
                                end = min(start + chunk, m_hi)
                                rc = r1_in[start:end].detach().requires_grad_(need_r1)
                                gc = g1_in[start:end].detach().requires_grad_(need_g1)
                                bc = pre_c[idx_m[start:end] - s0].detach().requires_grad_(need_bank)
                                with torch.enable_grad():
                                    mq = normalize_fp32(rc.float() + 0.1 * gc.float())
                                    mp, mr = engine.memory.read(mq, bc)
                                    ro = (rc.float() + engine.alpha * mr[:, None] * mp).to(
                                        torch.bfloat16
                                    )
                                    if ro.requires_grad:
                                        torch.autograd.backward(ro, grad_out[start:end])
                                if grad_r1 is not None:
                                    grad_r1[start:end].copy_(
                                        rc.grad if rc.grad is not None else torch.zeros_like(rc)
                                    )
                                if grad_g1 is not None:
                                    grad_g1[start:end].copy_(
                                        gc.grad if gc.grad is not None else torch.zeros_like(gc)
                                    )
                                if grad_bank_c is not None:
                                    grad_bank_c[start - m_lo : end - m_lo].copy_(
                                        bc.grad if bc.grad is not None else torch.zeros_like(bc)
                                    )
                                del rc, gc, bc

                        if not need_bank:
                            del pre_c
                            continue

                        is_ns = torch.empty((clen,), dtype=torch.bool, device=is_start.device)
                        if e0 < n:
                            is_ns.copy_(is_start[s0 + 1 : e0 + 1])
                        else:
                            if clen > 1:
                                is_ns[:-1].copy_(is_start[s0 + 1 : e0])
                            is_ns[-1] = True

                        gs_c = torch.zeros((clen, SLOTS, HIDDEN), dtype=torch.float32, device=dev_b)
                        next_boundary_grad: torch.Tensor | None = None
                        if grad_bank_c is not None:
                            idx_sub = idx_m[m_lo:m_hi]
                            if int(idx_sub[0].item()) == s0:
                                next_boundary_grad = grad_bank_c[0].clone()
                                if idx_sub.numel() > 1:
                                    gs_c.index_add_(0, idx_sub[1:] - (s0 + 1), grad_bank_c[1:])
                            else:
                                gs_c.index_add_(0, idx_sub - (s0 + 1), grad_bank_c)
                            del grad_bank_c
                        if upper_boundary_grad is not None:
                            gs_c[-1].add_(upper_boundary_grad)
                        upper_boundary_grad = next_boundary_grad
                        gs_c.masked_fill_(is_ns[:, None, None], 0.0)

                        a_c = bt_in.new_empty((clen, SLOTS, 1))
                        if e0 < n:
                            a_c.copy_(1.0 - bt_in[s0 + 1 : e0 + 1, :, None])
                        else:
                            if clen > 1:
                                a_c[:-1].copy_(1.0 - bt_in[s0 + 1 : e0, :, None])
                            a_c[-1].zero_()
                        a_c.masked_fill_(is_ns[:, None, None], 0.0)
                        gs_c[-1].add_(a_c[-1] * carry_b)
                        af_c = _segmented_affine_scan(a_c, gs_c, reverse=True, chunk_size=None)
                        if grad_bt is not None:
                            grad_bt[s0:e0].copy_((af_c * (pay_c[:, None, :] - pre_c)).sum(-1))
                        if grad_py is not None:
                            grad_py[s0:e0].copy_((af_c * bt_in[s0:e0, :, None]).sum(-2))
                        carry_b = af_c[0]
                        del pre_c, gs_c, a_c, af_c
                    del upper_boundary_grad
                return (
                    grad_bt,
                    grad_py,
                    grad_r1,
                    grad_g1,
                    None,
                )

        trig = torch.empty(0, device=r1_m.device, requires_grad=mem_param_grad)
        return _FusedMemoryPrefixReadFn.apply(beta, pay, r1_m, g1_m, trig)

    def _build_sweep2_group_specs(
        self, schedule: Sweep2Schedule, dev: torch.device
    ) -> list[tuple[int, int, tuple[tuple[int, int], ...], torch.Tensor, torch.Tensor, int, int]]:
        m_total = schedule.active_indices.numel()
        total_span_k = sum(rb for _, _, rb in schedule.spans)
        if m_total <= SWEEP2_ACTIVE_CHUNK and total_span_k <= SWEEP2_K_CHUNK:
            kv_ranges = tuple((es, es + rb) for es, _, rb in schedule.spans)
            return [
                (
                    0,
                    m_total,
                    kv_ranges,
                    schedule.cu_q,
                    schedule.cu_k,
                    schedule.max_q,
                    schedule.max_k,
                )
            ]

        fine_spans: list[tuple[int, int, int]] = []
        for ep_start, rel_a, rel_b in schedule.spans:
            cur = rel_a
            while cur < rel_b:
                nxt = min(cur + SWEEP2_ACTIVE_CHUNK, rel_b)
                fine_spans.append((ep_start, cur, nxt))
                cur = nxt

        groups = []
        idx = 0
        m_cursor = 0
        n_fine = len(fine_spans)
        while idx < n_fine:
            grp_kv: list[tuple[int, int]] = []
            grp_q = 0
            grp_k = 0
            max_q_g = 0
            max_k_g = 0
            cu_q_g = [0]
            cu_k_g = [0]
            while idx < n_fine:
                es, ra, rb = fine_spans[idx]
                lq = rb - ra
                lk = rb
                if grp_kv and (grp_q + lq > SWEEP2_ACTIVE_CHUNK or grp_k + lk > SWEEP2_K_CHUNK):
                    break
                grp_kv.append((es, es + rb))
                grp_q += lq
                grp_k += lk
                max_q_g = max(max_q_g, lq)
                max_k_g = max(max_k_g, lk)
                cu_q_g.append(grp_q)
                cu_k_g.append(grp_k)
                idx += 1
            groups.append(
                (
                    m_cursor,
                    m_cursor + grp_q,
                    tuple(grp_kv),
                    torch.tensor(cu_q_g, dtype=torch.int32, device=dev),
                    torch.tensor(cu_k_g, dtype=torch.int32, device=dev),
                    max_q_g,
                    max_k_g,
                )
            )
            m_cursor += grp_q
        return groups

    def _eval_sweep2_chunk(
        self,
        ev_m_c: torch.Tensor,
        root_r_c: torch.Tensor,
        g1_c: torch.Tensor,
        c1_c: torch.Tensor,
        pos_m_c: torch.Tensor,
        kv_slices_5: list[tuple[torch.Tensor, torch.Tensor]] | None,
        cq: torch.Tensor,
        ck: torch.Tensor,
        mq: int,
        mk: int,
        *,
        ev_full: torch.Tensor | None = None,
        pos_full: torch.Tensor | None = None,
        kv_ranges: tuple[tuple[int, int], ...] | None = None,
        grad_ev_accum: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mc = ev_m_c.shape[0]
        use_sub_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        ev_chunk = max(1, self.sweep1_token_chunk)
        r, g, c = self.core.controller.spawn_sweep2_workspaces(ev_m_c, root_r_c, g1_c, c1_c)
        pos3c = pos_m_c[:, None].expand(mc, 3)
        for si in range(5):
            blk = self.core.procedure[str(PROCEDURE[si])]
            qc, gatec = blk.self_attn.query(
                blk.input_layernorm(r + 0.1 * g), pos3c, self.core.inv_freq
            )
            if kv_slices_5 is None:
                assert ev_full is not None and pos_full is not None and kv_ranges is not None
                engine_ref = self
                blk_cur = blk
                blk_req = any(
                    p.requires_grad
                    for p in (
                        *blk_cur.input_layernorm.parameters(),
                        *blk_cur.self_attn.k_proj.parameters(),
                        *blk_cur.self_attn.v_proj.parameters(),
                        *blk_cur.self_attn.k_norm.parameters(),
                    )
                )
                blk_req_cur = blk_req

                def _proj_ranges_no_grad(
                    dtype_q: torch.dtype,
                    dev_q: torch.device,
                    b_mod: DonorBlock = blk_cur,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    total_k = sum(se - es for es, se in kv_ranges)
                    ks_buf = torch.empty((total_k, 2, 256), dtype=dtype_q, device=dev_q)
                    vs_buf = torch.empty((total_k, 2, 256), dtype=dtype_q, device=dev_q)
                    off = 0
                    with torch.no_grad():
                        for es, se in kv_ranges:
                            for s_i in range(es, se, ev_chunk):
                                e_i = min(s_i + ev_chunk, se)
                                kc_i, vc_i = b_mod.self_attn.key_value(
                                    b_mod.input_layernorm(ev_full[s_i:e_i]),
                                    pos_full[s_i:e_i],
                                    engine_ref.core.inv_freq,
                                )
                                ln_i = e_i - s_i
                                ks_buf[off : off + ln_i].copy_(kc_i)
                                vs_buf[off : off + ln_i].copy_(vc_i)
                                off += ln_i
                    return ks_buf, vs_buf

                proj_s2_fn = _proj_ranges_no_grad

                if not torch.is_grad_enabled():
                    ks_tmp, vs_tmp = proj_s2_fn(qc.dtype, qc.device)
                    tempc = torch.stack(
                        [
                            flash_attn_varlen_func(
                                qc[:, ws].contiguous(),
                                ks_tmp,
                                vs_tmp,
                                cu_seqlens_q=cq,
                                cu_seqlens_k=ck,
                                max_seqlen_q=mq,
                                max_seqlen_k=mk,
                                dropout_p=0.0,
                                softmax_scale=1.0 / 16.0,
                                causal=True,
                            )
                            for ws in range(3)
                        ],
                        dim=1,
                    )
                    del ks_tmp, vs_tmp
                else:
                    class _OnTheFlySweep2AttnFn(torch.autograd.Function):
                        @staticmethod
                        def forward(ctx, q_in: torch.Tensor, _trig: torch.Tensor):
                            ctx.b_mod = blk_cur
                            ctx.b_req = blk_req_cur
                            ctx.proj_fn = proj_s2_fn
                            ks_f, vs_f = ctx.proj_fn(q_in.dtype, q_in.device)
                            with torch.no_grad():
                                out_ws = torch.stack(
                                    [
                                        flash_attn_varlen_func(
                                            q_in[:, ws].contiguous(),
                                            ks_f,
                                            vs_f,
                                            cu_seqlens_q=cq,
                                            cu_seqlens_k=ck,
                                            max_seqlen_q=mq,
                                            max_seqlen_k=mk,
                                            dropout_p=0.0,
                                            softmax_scale=1.0 / 16.0,
                                            causal=True,
                                        )
                                        for ws in range(3)
                                    ],
                                    dim=1,
                                )
                            del ks_f, vs_f
                            ctx.save_for_backward(q_in)
                            return out_ws

                        @staticmethod
                        @once_differentiable
                        def backward(ctx, grad_temp: torch.Tensor):
                            (q_in,) = ctx.saved_tensors
                            b_mod: DonorBlock = ctx.b_mod
                            need_q = bool(ctx.needs_input_grad[0])
                            need_ev_all = grad_ev_accum is not None
                            need_kv_local = need_ev_all or ctx.b_req
                            ks_b, vs_b = ctx.proj_fn(q_in.dtype, q_in.device)
                            ctx.proj_fn = None
                            ctx.b_mod = None
                            dq_out = torch.empty_like(q_in) if need_q else None
                            gks = torch.zeros_like(ks_b) if need_kv_local else None
                            gvs = torch.zeros_like(vs_b) if need_kv_local else None
                            for ws in range(3):
                                for sh in range(4):
                                    q_ws = torch.stack((q_in[:, ws, sh], q_in[:, ws, sh + 4]), dim=1).detach().requires_grad_(need_q)
                                    k_ws = ks_b.detach().requires_grad_(need_kv_local)
                                    v_ws = vs_b.detach().requires_grad_(need_kv_local)
                                    go_ws = torch.stack((grad_temp.detach()[:, ws, sh], grad_temp.detach()[:, ws, sh + 4]), dim=1)
                                    with torch.enable_grad():
                                        o_ws = flash_attn_varlen_func(
                                            q_ws,
                                            k_ws,
                                            v_ws,
                                            cu_seqlens_q=cq,
                                            cu_seqlens_k=ck,
                                            max_seqlen_q=mq,
                                            max_seqlen_k=mk,
                                            dropout_p=0.0,
                                            softmax_scale=1.0 / 16.0,
                                            causal=True,
                                        )
                                        if o_ws.requires_grad:
                                            torch.autograd.backward(o_ws, go_ws)
                                    if dq_out is not None and q_ws.grad is not None:
                                        dq_out[:, ws, sh].copy_(q_ws.grad[:, 0])
                                        dq_out[:, ws, sh + 4].copy_(q_ws.grad[:, 1])
                                    if gks is not None and k_ws.grad is not None:
                                        gks.add_(k_ws.grad)
                                    if gvs is not None and v_ws.grad is not None:
                                        gvs.add_(v_ws.grad)
                                    del q_ws, k_ws, v_ws, go_ws, o_ws
                            del ks_b, vs_b
                            if need_kv_local:
                                assert gks is not None and gvs is not None
                                off = 0
                                for es, se in kv_ranges:
                                    for s_i in range(es, se, ev_chunk):
                                        e_i = min(s_i + ev_chunk, se)
                                        ln_i = e_i - s_i
                                        ev_seg = ev_full[s_i:e_i].detach().requires_grad_(need_ev_all)
                                        with torch.enable_grad():
                                            kc_i, vc_i = b_mod.self_attn.key_value(
                                                b_mod.input_layernorm(ev_seg),
                                                pos_full[s_i:e_i],
                                                engine_ref.core.inv_freq,
                                            )
                                            torch.autograd.backward(
                                                (kc_i, vc_i),
                                                (gks[off : off + ln_i], gvs[off : off + ln_i]),
                                            )
                                        if grad_ev_accum is not None and ev_seg.grad is not None:
                                            grad_ev_accum[s_i:e_i].add_(ev_seg.grad)
                                        off += ln_i
                                        del ev_seg, kc_i, vc_i
                                del gks, gvs
                            return dq_out, None

                    trig = torch.empty(
                        0, device=qc.device, requires_grad=(blk_req_cur or grad_ev_accum is not None)
                    )
                    tempc = _OnTheFlySweep2AttnFn.apply(qc, trig)
            else:
                ks, vs = kv_slices_5[si]
                q_packed = (
                    qc.reshape(mc, 3, 2, 4, 256)
                    .permute(0, 2, 1, 3, 4)
                    .reshape(mc, 24, 256)
                    .contiguous()
                )
                t_packed = flash_attn_varlen_func(
                    q_packed,
                    ks,
                    vs,
                    cu_seqlens_q=cq,
                    cu_seqlens_k=ck,
                    max_seqlen_q=mq,
                    max_seqlen_k=mk,
                    dropout_p=0.0,
                    softmax_scale=1.0 / 16.0,
                    causal=True,
                )
                tempc = (
                    t_packed.reshape(mc, 2, 3, 4, 256)
                    .permute(0, 2, 1, 3, 4)
                    .reshape(mc, 3, 8, 256)
                )

            def _post_s2(
                rc: torch.Tensor,
                gc: torch.Tensor,
                cc: torch.Tensor,
                p3c: torch.Tensor,
                q_in: torch.Tensor,
                gate_in: torch.Tensor,
                t_in: torch.Tensor,
                b_mod: DonorBlock = blk,
                step_i: int = si,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                ms = rc.shape[0]
                down, up = self.core.controller.messages(rc, gc, cc)
                bank, local_mask = self.core.controller.local_bank_full(rc, gc, cc, down, up)
                lk, lv = b_mod.self_attn.key_value(
                    b_mod.input_layernorm(bank),
                    p3c[..., None].expand(ms, 3, 6),
                    self.core.inv_freq,
                )
                mask_flat = (
                    local_mask[None, :, None, None, :]
                    .expand(ms, 3, 2, 4, 6)
                    .reshape(ms * 3, 2, 4, 6)
                )
                local = _local_gqa_attention(
                    q_in.reshape(ms * 3, 8, 1, 256),
                    lk.reshape(ms * 3, 6, 2, 256),
                    lv.reshape(ms * 3, 6, 2, 256),
                    mask_flat,
                ).reshape(ms, 3, 8, 256)
                mixed = self.core.controller.mix_heads(rc, gc, t_in, local, step_i)
                u = rc + b_mod.self_attn.o_proj((mixed * gate_in.sigmoid()).reshape(ms, 3, 2048))
                rn_o = u + b_mod.mlp(b_mod.post_attention_layernorm(u))
                gn_o = self.core.controller.update_goals_full(rc, gc, down)
                cn_o = self.core.controller.write_scratch(rn_o, gc, cc)
                return rn_o, gn_o, cn_o

            if use_sub_ckpt and mc > 512:
                r_p, g_p, c_p = [], [], []
                for s in range(0, mc, 512):
                    e = min(s + 512, mc)
                    rs, gs, cs = checkpoint(
                        _post_s2,
                        r[s:e],
                        g[s:e],
                        c[s:e],
                        pos3c[s:e],
                        qc[s:e],
                        gatec[s:e],
                        tempc[s:e],
                        use_reentrant=False,
                    )
                    r_p.append(rs)
                    g_p.append(gs)
                    c_p.append(cs)
                r, g, c = torch.cat(r_p, dim=0), torch.cat(g_p, dim=0), torch.cat(c_p, dim=0)
            else:
                r, g, c = _post_s2(r, g, c, pos3c, qc, gatec, tempc)

        return self.core.final_norm(self.core.controller.terminal_read_full(r, g, c))

    def _run_chunked_sweep2(
        self,
        evidence: torch.Tensor,
        root_r: torch.Tensor,
        g1_m: torch.Tensor,
        c1_m: torch.Tensor,
        packed: PackedBatch,
        schedule: Sweep2Schedule,
    ) -> torch.Tensor:
        idx_m = schedule.active_indices
        m_total = idx_m.numel()
        dev = evidence.device
        pos_m = packed.positions[idx_m]
        groups = self._build_sweep2_group_specs(schedule, dev)

        if not torch.is_grad_enabled():
            hidden_o = torch.empty((m_total, HIDDEN), dtype=evidence.dtype, device=dev)
            if evidence.shape[0] > ON_THE_FLY_KV_THRESHOLD:
                pos_all_ng = packed.positions
                for m_start, m_end, kv_ranges, cq, ck, mq, mk in groups:
                    idx_sub = idx_m[m_start:m_end]
                    hidden_o[m_start:m_end].copy_(
                        self._eval_sweep2_chunk(
                            evidence[idx_sub],
                            root_r[m_start:m_end],
                            g1_m[m_start:m_end],
                            c1_m[m_start:m_end],
                            pos_m[m_start:m_end],
                            None,
                            cq,
                            ck,
                            mq,
                            mk,
                            ev_full=evidence,
                            pos_full=pos_all_ng,
                            kv_ranges=kv_ranges,
                        )
                    )
                return hidden_o

            ka_list, va_list = self._project_archive_no_grad(evidence, packed.positions)
            for m_start, m_end, kv_ranges, cq, ck, mq, mk in groups:
                kv_slices = []
                for si in range(5):
                    if len(kv_ranges) == 1:
                        es0, se0 = kv_ranges[0]
                        kv_slices.append((ka_list[si][es0:se0], va_list[si][es0:se0]))
                    else:
                        kv_slices.append(
                            (
                                torch.cat([ka_list[si][es:se] for es, se in kv_ranges], dim=0),
                                torch.cat([va_list[si][es:se] for es, se in kv_ranges], dim=0),
                            )
                        )
                idx_sub = idx_m[m_start:m_end]
                hidden_o[m_start:m_end].copy_(
                    self._eval_sweep2_chunk(
                        evidence[idx_sub],
                        root_r[m_start:m_end],
                        g1_m[m_start:m_end],
                        c1_m[m_start:m_end],
                        pos_m[m_start:m_end],
                        kv_slices,
                        cq,
                        ck,
                        mq,
                        mk,
                    )
                )
            del ka_list, va_list
            return hidden_o

        if not self.gradient_checkpointing:
            projected = self.project_archive(evidence, packed.positions)
            h_parts = []
            for m_start, m_end, kv_ranges, cq, ck, mq, mk in groups:
                kv_slices = []
                for si in range(5):
                    ka_s, va_s = projected[si]
                    if len(kv_ranges) == 1:
                        es0, se0 = kv_ranges[0]
                        kv_slices.append((ka_s[es0:se0], va_s[es0:se0]))
                    else:
                        kv_slices.append(
                            (
                                torch.cat([ka_s[es:se] for es, se in kv_ranges], dim=0),
                                torch.cat([va_s[es:se] for es, se in kv_ranges], dim=0),
                            )
                        )
                idx_sub = idx_m[m_start:m_end]
                h_parts.append(
                    self._eval_sweep2_chunk(
                        evidence[idx_sub],
                        root_r[m_start:m_end],
                        g1_m[m_start:m_end],
                        c1_m[m_start:m_end],
                        pos_m[m_start:m_end],
                        kv_slices,
                        cq,
                        ck,
                        mq,
                        mk,
                    )
                )
            return torch.cat(h_parts, dim=0)

        engine = self
        any_param_grad = self._any_sweep2_param_requires_grad()

        class _ChunkedSweep2Fn(torch.autograd.Function):
            @staticmethod
            def forward(
                ctx,
                ev_in: torch.Tensor,
                rr_in: torch.Tensor,
                g1_in: torch.Tensor,
                c1_in: torch.Tensor,
                _trigger: torch.Tensor,
            ):
                ctx.save_for_backward(ev_in, rr_in, g1_in, c1_in)
                pos_all_f = packed.positions
                hidden_o = torch.empty((m_total, HIDDEN), dtype=ev_in.dtype, device=dev)
                if ev_in.shape[0] > ON_THE_FLY_KV_THRESHOLD:
                    with torch.no_grad():
                        for m_start, m_end, kv_ranges, cq, ck, mq, mk in groups:
                            idx_sub = idx_m[m_start:m_end]
                            hidden_o[m_start:m_end].copy_(
                                engine._eval_sweep2_chunk(
                                    ev_in[idx_sub],
                                    rr_in[m_start:m_end],
                                    g1_in[m_start:m_end],
                                    c1_in[m_start:m_end],
                                    pos_m[m_start:m_end],
                                    None,
                                    cq,
                                    ck,
                                    mq,
                                    mk,
                                    ev_full=ev_in,
                                    pos_full=pos_all_f,
                                    kv_ranges=kv_ranges,
                                )
                            )
                    return hidden_o

                ka_list, va_list = engine._project_archive_no_grad(ev_in, pos_all_f)
                with torch.no_grad():
                    for m_start, m_end, kv_ranges, cq, ck, mq, mk in groups:
                        kv_slices = []
                        for si in range(5):
                            if len(kv_ranges) == 1:
                                es0, se0 = kv_ranges[0]
                                kv_slices.append((ka_list[si][es0:se0], va_list[si][es0:se0]))
                            else:
                                kv_slices.append(
                                    (
                                        torch.cat([ka_list[si][es:se] for es, se in kv_ranges], dim=0),
                                        torch.cat([va_list[si][es:se] for es, se in kv_ranges], dim=0),
                                    )
                                )
                        idx_sub = idx_m[m_start:m_end]
                        hidden_o[m_start:m_end].copy_(
                            engine._eval_sweep2_chunk(
                                ev_in[idx_sub],
                                rr_in[m_start:m_end],
                                g1_in[m_start:m_end],
                                c1_in[m_start:m_end],
                                pos_m[m_start:m_end],
                                kv_slices,
                                cq,
                                ck,
                                mq,
                                mk,
                            )
                        )
                del ka_list, va_list
                return hidden_o

            @staticmethod
            @once_differentiable
            def backward(ctx, grad_hidden: torch.Tensor):
                ev_in, rr_in, g1_in, c1_in = ctx.saved_tensors
                need_ev = bool(ctx.needs_input_grad[0])
                need_rr = bool(ctx.needs_input_grad[1])
                need_g1 = bool(ctx.needs_input_grad[2])
                need_c1 = bool(ctx.needs_input_grad[3])
                need_kv = need_ev or engine._any_proc_kv_param_requires_grad()
                n_ev = ev_in.shape[0]
                pos_all = packed.positions

                grad_ev = torch.zeros_like(ev_in) if need_ev else None

                if n_ev <= ON_THE_FLY_KV_THRESHOLD:
                    grad_rr = torch.empty_like(rr_in) if need_rr else None
                    grad_g1 = torch.empty_like(g1_in) if need_g1 else None
                    grad_c1 = torch.empty_like(c1_in) if need_c1 else None
                    ka_list, va_list = engine._project_archive_no_grad(ev_in, pos_all)
                    grad_ka_list: list[torch.Tensor | None] = [
                        torch.zeros_like(ka) if need_kv else None for ka in ka_list
                    ]
                    grad_va_list: list[torch.Tensor | None] = [
                        torch.zeros_like(va) if need_kv else None for va in va_list
                    ]
                    for m_start, m_end, kv_ranges, cq, ck, mq, mk in groups:
                        idx_sub = idx_m[m_start:m_end]
                        ev_m_c = ev_in[idx_sub].detach().requires_grad_(need_ev)
                        rr_c = rr_in[m_start:m_end].detach().requires_grad_(need_rr)
                        g1_c = g1_in[m_start:m_end].detach().requires_grad_(need_g1)
                        c1_c = c1_in[m_start:m_end].detach().requires_grad_(need_c1)

                        kv_leaves: list[list[tuple[int, int, torch.Tensor, torch.Tensor]]] = []
                        for si in range(5):
                            step_leaves = []
                            for es, se in kv_ranges:
                                kl = ka_list[si][es:se].detach().requires_grad_(need_kv)
                                vl = va_list[si][es:se].detach().requires_grad_(need_kv)
                                step_leaves.append((es, se, kl, vl))
                            kv_leaves.append(step_leaves)
                        with torch.enable_grad():
                            kv_slices: list[tuple[torch.Tensor, torch.Tensor]] = []
                            for step_leaves in kv_leaves:
                                if len(step_leaves) == 1:
                                    kv_slices.append((step_leaves[0][2], step_leaves[0][3]))
                                else:
                                    kv_slices.append(
                                        (
                                            torch.cat([item[2] for item in step_leaves], dim=0),
                                            torch.cat([item[3] for item in step_leaves], dim=0),
                                        )
                                    )
                            h_c = engine._eval_sweep2_chunk(
                                ev_m_c, rr_c, g1_c, c1_c, pos_m[m_start:m_end], kv_slices, cq, ck, mq, mk
                            )
                            if h_c.requires_grad:
                                torch.autograd.backward(h_c, grad_hidden[m_start:m_end])
                        if grad_ev is not None and ev_m_c.grad is not None:
                            grad_ev.index_add_(0, idx_sub, ev_m_c.grad)
                        if grad_rr is not None:
                            if rr_c.grad is not None:
                                grad_rr[m_start:m_end].copy_(rr_c.grad)
                            else:
                                grad_rr[m_start:m_end].zero_()
                        if grad_g1 is not None:
                            if g1_c.grad is not None:
                                grad_g1[m_start:m_end].copy_(g1_c.grad)
                            else:
                                grad_g1[m_start:m_end].zero_()
                        if grad_c1 is not None:
                            if c1_c.grad is not None:
                                grad_c1[m_start:m_end].copy_(c1_c.grad)
                            else:
                                grad_c1[m_start:m_end].zero_()
                        if need_kv:
                            for si, step_leaves in enumerate(kv_leaves):
                                gka = grad_ka_list[si]
                                gva = grad_va_list[si]
                                assert gka is not None and gva is not None
                                for es, se, kl, vl in step_leaves:
                                    if kl.grad is not None:
                                        gka[es:se].add_(kl.grad)
                                    if vl.grad is not None:
                                        gva[es:se].add_(vl.grad)
                        del ev_m_c, rr_c, g1_c, c1_c, kv_leaves, kv_slices, h_c
                    del ka_list, va_list
                    if need_kv:
                        engine._backward_archive_kv(
                            ev_in, pos_all, grad_ka_list, grad_va_list, grad_ev
                        )
                    return grad_ev, grad_rr, grad_g1, grad_c1, None

                # Long-context (>64K): project single-step `(ks, vs)` on the fly inside
                # `_OnTheFlySweep2AttnFn` (~0.5 GiB peak instead of holding 5x `(K, V)` = 2.5 GiB
                # plus 5x chunk `kv_leaves` = 2.5 GiB simultaneously).
                rr_parts: list[torch.Tensor] = []
                g1_parts: list[torch.Tensor] = []
                c1_parts: list[torch.Tensor] = []
                for m_start, m_end, kv_ranges, cq, ck, mq, mk in groups:
                    idx_sub = idx_m[m_start:m_end]
                    ev_m_c = ev_in[idx_sub].detach().requires_grad_(need_ev)
                    rr_c = rr_in[m_start:m_end].detach().requires_grad_(need_rr)
                    g1_c = g1_in[m_start:m_end].detach().requires_grad_(need_g1)
                    c1_c = c1_in[m_start:m_end].detach().requires_grad_(need_c1)

                    with torch.enable_grad():
                        h_c = engine._eval_sweep2_chunk(
                            ev_m_c,
                            rr_c,
                            g1_c,
                            c1_c,
                            pos_m[m_start:m_end],
                            None,
                            cq,
                            ck,
                            mq,
                            mk,
                            ev_full=ev_in,
                            pos_full=pos_all,
                            kv_ranges=kv_ranges,
                            grad_ev_accum=grad_ev,
                        )
                        if h_c.requires_grad:
                            torch.autograd.backward(h_c, grad_hidden[m_start:m_end])
                    if grad_ev is not None and ev_m_c.grad is not None:
                        grad_ev.index_add_(0, idx_sub, ev_m_c.grad)
                    if need_rr:
                        rr_parts.append(
                            rr_c.grad.detach() if rr_c.grad is not None else torch.zeros_like(rr_c)
                        )
                    if need_g1:
                        g1_parts.append(
                            g1_c.grad.detach() if g1_c.grad is not None else torch.zeros_like(g1_c)
                        )
                    if need_c1:
                        c1_parts.append(
                            c1_c.grad.detach() if c1_c.grad is not None else torch.zeros_like(c1_c)
                        )
                    del ev_m_c, rr_c, g1_c, c1_c, h_c
                del grad_hidden, ev_in, rr_in, g1_in, c1_in
                grad_rr = torch.cat(rr_parts, dim=0) if need_rr else None
                del rr_parts
                grad_g1 = torch.cat(g1_parts, dim=0) if need_g1 else None
                del g1_parts
                grad_c1 = torch.cat(c1_parts, dim=0) if need_c1 else None
                del c1_parts
                return grad_ev, grad_rr, grad_g1, grad_c1, None

        trigger = torch.empty(0, device=dev, requires_grad=any_param_grad)
        return _ChunkedSweep2Fn.apply(evidence, root_r, g1_m, c1_m, trigger)

    def forward_packed(
        self,
        packed: PackedBatch,
        schedule: Sweep2Schedule,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        sensory_hook=None,
    ) -> torch.Tensor:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("provide exactly one of input_ids or inputs_embeds")
        value = input_ids if input_ids is not None else inputs_embeds
        require_cuda(value, "input_ids" if input_ids is not None else "inputs_embeds")
        if value.shape[0] != packed.positions.shape[0]:
            raise ValueError("packed token count differs from the language input")
        if value.device != packed.positions.device:
            raise ValueError("language input and packed metadata must share a CUDA device")
        if input_ids is not None and (input_ids.ndim != 1 or input_ids.dtype != torch.long):
            raise ValueError("packed input IDs must be CUDA int64 [tokens]")
        if inputs_embeds is not None and (
            inputs_embeds.ndim != 2
            or inputs_embeds.shape[1] != HIDDEN
            or inputs_embeds.dtype != torch.bfloat16
        ):
            raise ValueError("packed embeddings must be CUDA BF16 [tokens, 1024]")
        if schedule.active_indices.device != value.device:
            raise ValueError("Sweep2 schedule and language input must share a CUDA device")
        if schedule.active_indices.numel() == 0:
            return torch.empty((0, HIDDEN), dtype=torch.bfloat16, device=value.device)
        x = self.core.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        evidence = self.encode_source(x, packed)
        if sensory_hook is not None:
            evidence = sensory_hook(evidence, stage="pre_sweep1")

        use_ckpt = self.gradient_checkpointing and torch.is_grad_enabled()
        idx_m = schedule.active_indices
        if idx_m.numel() == 0:
            return evidence.new_empty((0, HIDDEN))

        if self.long_context_chunking:
            beta, pay, r1_m, g1_m, c1_m = self._run_chunked_sweep1(evidence, packed, idx_m)
            root_r = self._run_fused_memory_prefix_read(
                beta, pay, packed.is_episode_start, idx_m, r1_m, g1_m
            )
            del beta, pay, r1_m
            if sensory_hook is not None:
                root_r = sensory_hook(root_r, stage="pre_sweep2", active_indices=idx_m)
            return self._run_chunked_sweep2(evidence, root_r, g1_m, c1_m, packed, schedule)

        projected = self.project_archive(evidence, packed.positions)
        r1, g1, c1 = self.core.controller.initialize_root(evidence)
        for idx in range(5):
            k_arch, v_arch = projected[idx]

            def run_sweep1(
                r: torch.Tensor,
                g: torch.Tensor,
                c: torch.Tensor,
                ka: torch.Tensor,
                va: torch.Tensor,
                step_idx: int = idx,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                return self._substep_sweep1_root(r, g, c, ka, va, packed, step_idx)

            r1, g1, c1 = (
                checkpoint(run_sweep1, r1, g1, c1, k_arch, v_arch, use_reentrant=False)
                if use_ckpt
                else run_sweep1(r1, g1, c1, k_arch, v_arch)
            )
        roots1 = self.core.controller.terminal_read_root(r1, g1, c1)
        beta, pay = self.memory.writes(roots1)
        prefix = _SegmentedMemoryPrefix.apply(beta, pay, packed.is_episode_start, None)
        r1_m, g1_m, c1_m = r1[idx_m, 0], g1[idx_m, 0], c1[idx_m, 0]
        del r1, g1, c1

        ev_m, pos_m, bank_m = evidence[idx_m], packed.positions[idx_m], prefix[idx_m]
        del prefix, beta, pay

        mem_q = normalize_fp32(r1_m.float() + 0.1 * g1_m.float())
        mem_pay, mem_rate = self.memory.read(mem_q, bank_m)
        root_r = (r1_m.float() + self.alpha * mem_rate[:, None] * mem_pay).to(torch.bfloat16)
        if sensory_hook is not None:
            root_r = sensory_hook(root_r, stage="pre_sweep2", active_indices=idx_m)

        r2, g2, c2 = self.core.controller.spawn_sweep2_workspaces(ev_m, root_r, g1_m, c1_m)
        for idx in range(5):
            k_arch, v_arch = projected[idx]

            def run_sweep2(
                r: torch.Tensor,
                g: torch.Tensor,
                c: torch.Tensor,
                ka: torch.Tensor,
                va: torch.Tensor,
                step_idx: int = idx,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                k_span = torch.cat(
                    [
                        ka[episode_start : episode_start + stop]
                        for episode_start, _, stop in schedule.spans
                    ],
                    dim=0,
                )
                v_span = torch.cat(
                    [
                        va[episode_start : episode_start + stop]
                        for episode_start, _, stop in schedule.spans
                    ],
                    dim=0,
                )
                return self._substep_sweep2_full(
                    r, g, c, k_span, v_span, pos_m, schedule, step_idx
                )

            r2, g2, c2 = (
                checkpoint(run_sweep2, r2, g2, c2, k_arch, v_arch, use_reentrant=False)
                if use_ckpt
                else run_sweep2(r2, g2, c2, k_arch, v_arch)
            )
        terminal = self.core.controller.terminal_read_full(r2, g2, c2)
        return self.core.final_norm(terminal)


def load_language_parent_engine(
    manifest_path: Path = Path(
        "/data/turing-language-lab/omni-modal/parents/parent-manifest.json"
    ),
    device: str = "cuda:0",
    long_context_chunking: bool = False,
) -> OmniLanguageEngine:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("language parent loading requires CUDA; no CPU fallback")
    manifest_path = Path(manifest_path)
    all_parents = json.loads(manifest_path.read_text(encoding="utf-8"))
    if all_parents.get("schema") != "omni-parent-export-v1":
        raise ValueError("unsupported Omni parent export schema")
    manifest = all_parents["language_parent"]
    st_path = Path(manifest["safetensors_path"])
    state = load_file(str(st_path), device=device)
    expected = {row["name"]: row for row in manifest["parameters"]}
    if len(expected) != 348 or set(state) != set(expected):
        raise ValueError("language parent tensor inventory differs")
    for name, tensor in state.items():
        row = expected[name]
        if list(tensor.shape) != row["shape"] or str(tensor.dtype) != row["dtype"]:
            raise ValueError(f"language parent tensor shape/dtype differs: {name}")
    with torch.device("meta"):
        engine = OmniLanguageEngine(long_context_chunking=long_context_chunking)
    engine.to_empty(device=device)
    engine.core.lm_head.weight = engine.core.embed_tokens.weight
    engine.core.inv_freq.copy_(
        1.0
        / (
            ROPE_THETA
            ** (torch.arange(0, ROPE_DIM, 2, dtype=torch.float32, device=device) / ROPE_DIM)
        )
    )
    missing, unexpected = engine.load_state_dict(state, strict=False)
    if unexpected or missing != ["core.lm_head.weight"]:
        raise ValueError(
            f"unexpected parameter mapping: missing={missing}, unexpected={unexpected}"
        )
    engine.core.lm_head.weight = engine.core.embed_tokens.weight
    if len(list(engine.parameters())) != 348:
        raise ValueError("loaded engine does not own exactly 348 unique parameters")
    return engine

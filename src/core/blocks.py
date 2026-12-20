# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Low-level donor blocks, compiled eager kernels, and varlen packed metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.metadata
import importlib.util
import os
import sys
import types


def _bootstrap_fla_namespace() -> None:
    """Register fla/ops/modules as lightweight namespaces to avoid importing fla.layers -> torch.utils.mkldnn."""
    if "fla" in sys.modules:
        return
    spec = importlib.util.find_spec("fla")
    if spec is None or not spec.submodule_search_locations:
        return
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


_bootstrap_fla_namespace()

from causal_conv1d import causal_conv1d_fn
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from flash_attn import flash_attn_varlen_func
from src import runtime_config as runtime
from src.omni_triton_kernels import (
    triton_add_donor_norm,
    triton_ctrl_goal_finish,
    triton_ctrl_scratch_finish,
    triton_donor_norm,
    triton_gated_norm,
    triton_gdn_beta_decay,
    triton_mul_sigmoid_256,
    triton_rms_unit,
    triton_rotate_partial,
    triton_swiglu_packed,
)
import torch
from torch import nn
import torch.nn.functional as F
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
SWEEP2_TOKEN_CHUNK = 4096
SWEEP2_ACTIVE_CHUNK = 4096
SWEEP1_TOKEN_CHUNK = 8192
MEMORY_SCAN_CHUNK = 16384
SOURCE_CHECKPOINT_GROUP = 4
GDN_TOKEN_CHUNK = 16384
SWEEP2_K_CHUNK = 65536
SWEEP2_LOCAL_WIN = 16384
ARCHIVE_K_TILE = 65536
ON_THE_FLY_KV_THRESHOLD = 262144
CE_SHARD_ROWS = runtime.CE_SHARD_ROWS
USE_COMPILED_KERNELS = True
USE_EXTENDED_TRITON_KERNELS = (
    os.environ.get("ATSA_EXTENDED_TRITON", "1" if runtime.EXTENDED_TRITON else "0")
    .strip()
    .lower()
    not in {"0", "false", "no", "off"}
)


def _cfg(name: str, default):
    mod = sys.modules.get("src.omni_core") or sys.modules.get("omni_core")
    return getattr(mod, name, default) if mod is not None else default


def effective_train_otf_kv_threshold(engine) -> int:
    del engine
    return int(_cfg("ON_THE_FLY_KV_THRESHOLD", ON_THE_FLY_KV_THRESHOLD))


def _use_triton(x: torch.Tensor) -> bool:
    return bool(_cfg("USE_COMPILED_KERNELS", USE_COMPILED_KERNELS)) and x.is_cuda


def _use_extended_triton(x: torch.Tensor) -> bool:
    return (
        _use_triton(x)
        and bool(_cfg("USE_EXTENDED_TRITON_KERNELS", USE_EXTENDED_TRITON_KERNELS))
    )


def _add_donor_norm(
    x: torch.Tensor, residual: torch.Tensor, norm: nn.Module
) -> tuple[torch.Tensor, torch.Tensor]:
    # SM120 benchmark: `x + residual` followed by existing single-pass `triton_donor_norm`
    # beats multi-CTA 2-pass `triton_add_donor_norm` (0.204ms vs 0.237ms at 8K).
    u = x + residual
    return u, norm(u)


def _gated_norm_eager(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (weight * rms(x) * F.silu(gate.float())).to(x.dtype)


def _swiglu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def _gdn_beta_decay_eager(
    b: torch.Tensor, a: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    beta = b.sigmoid()
    decay = -a_log.float().exp() * F.softplus(a.float() + dt_bias)
    return beta, decay


def _rotate_partial_eager(
    x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
) -> torch.Tensor:
    freqs = positions.float()[..., None] * inv_freq
    angles = torch.cat((freqs, freqs), dim=-1)
    cos = angles.cos().to(x.dtype)[..., None, :]
    sin = angles.sin().to(x.dtype)[..., None, :]
    part = x[..., :ROPE_DIM]
    rotated = torch.cat((-part[..., 32:], part[..., :32]), dim=-1)
    return torch.cat((part * cos + rotated * sin, x[..., ROPE_DIM:]), dim=-1)


def _ctrl_mix_heads_eager(
    r: torch.Tensor,
    g: torch.Tensor,
    temporal: torch.Tensor,
    local: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    logits = F.linear(rms(r + 0.1 * g).float(), weight.float(), bias.float())
    eta = 1e-4 + (1.0 - 2e-4) * logits.sigmoid()
    return ((1.0 - eta[..., None]) * temporal.float() + eta[..., None] * local.float()).to(r.dtype)


def _ctrl_update_goals_root_eager(
    r: torch.Tensor,
    g: torch.Tensor,
    gw: torch.Tensor,
    gb: torch.Tensor,
    goal_w: torch.Tensor,
    role0: torch.Tensor,
) -> torch.Tensor:
    gamma = torch.sigmoid((rms(r + g).float() * gw.float()).sum(-1) + gb.float())[..., None]
    target = torch.tanh(F.linear(rms(r), goal_w).float() + role0.float())
    return ((1.0 - gamma) * g.float() + gamma * target).to(g.dtype)


def _ctrl_update_goals_root(
    r: torch.Tensor,
    g: torch.Tensor,
    gw: torch.Tensor,
    gb: torch.Tensor,
    goal_w: torch.Tensor,
    role0: torch.Tensor,
) -> torch.Tensor:
    if (
        _use_extended_triton(r)
        and r.numel() > 0
        and r.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and r.shape[-1] <= 4096
    ):
        z_rg = triton_rms_unit(r + g, 1e-6)
        r_norm = triton_rms_unit(r, 1e-6)
        proj = F.linear(r_norm, goal_w if goal_w.dtype == r_norm.dtype else goal_w.to(r_norm.dtype))
        return triton_ctrl_goal_finish(z_rg, g, proj, gw, gb, role0)
    return _ctrl_update_goals_root_eager(r, g, gw, gb, goal_w, role0)


def _ctrl_write_scratch_eager(
    r_next: torch.Tensor,
    old_goal: torch.Tensor,
    old_scratch: torch.Tensor,
    sw: torch.Tensor,
    sb: torch.Tensor,
    aw: torch.Tensor,
    ab: torch.Tensor,
    pw: torch.Tensor,
) -> torch.Tensor:
    z = rms(r_next + old_goal)
    rho = torch.sigmoid((z.float() * sw.float()).sum(-1) + sb.float())
    addr = F.linear(z.float(), aw.float(), ab.float()).softmax(-1)
    pay = torch.tanh(F.linear(z, pw).float())
    write = (rho[..., None] * addr)[..., None]
    return ((1.0 - write) * old_scratch.float() + write * pay[..., None, :]).to(old_scratch.dtype)


def _ctrl_write_scratch(
    r_next: torch.Tensor,
    old_goal: torch.Tensor,
    old_scratch: torch.Tensor,
    sw: torch.Tensor,
    sb: torch.Tensor,
    aw: torch.Tensor,
    ab: torch.Tensor,
    pw: torch.Tensor,
) -> torch.Tensor:
    if (
        _use_extended_triton(r_next)
        and old_scratch.numel() > 0
        and r_next.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and old_scratch.shape[-2] == 2
        and r_next.shape[-1] <= 4096
    ):
        z = triton_rms_unit(r_next + old_goal, 1e-6)
        addr_logits = F.linear(z.float(), aw.float(), ab.float())
        pay_lin = F.linear(z, pw if pw.dtype == z.dtype else pw.to(z.dtype))
        return triton_ctrl_scratch_finish(z, pay_lin, addr_logits, old_scratch, sw, sb)
    return _ctrl_write_scratch_eager(r_next, old_goal, old_scratch, sw, sb, aw, ab, pw)


def _local_gqa_nomask_eager(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    bsz = k.shape[0]
    qf = q.float().reshape(bsz, 2, 4, 256)
    kf = k.float().permute(0, 2, 3, 1)
    vf = v.float().permute(0, 2, 1, 3)
    scores = torch.matmul(qf, kf) * (1.0 / 16.0)
    probs = scores.softmax(dim=-1)
    return torch.matmul(probs, vf).to(q.dtype).reshape(bsz, 8, 256)


def require_cuda(tensor: torch.Tensor, name: str = "tensor") -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
        raise ValueError(f"{name} must be a CUDA tensor; no CPU fallback")


def rms(x: torch.Tensor) -> torch.Tensor:
    if (
        _use_extended_triton(x)
        and x.numel() > 0
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.shape[-1] <= 4096
    ):
        return triton_rms_unit(x, 1e-6)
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
        if x.numel() == 0:
            return x
        if x.is_cuda:
            return triton_donor_norm(x, self.weight, 1e-6)
        return F.rms_norm(
            x.float(), (x.shape[-1],), weight=(1.0 + self.weight.float()), eps=1e-6
        ).to(x.dtype)


class GatedNorm(DonorNorm):
    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if _use_triton(x) and x.numel() > 0:
            return triton_gated_norm(x, gate, self.weight, 1e-6)
        return _gated_norm_eager(x, gate, self.weight)


class DonorMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(1024, 3584, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(1024, 3584, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(3584, 1024, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_gu = torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0)
        gate_up = F.linear(x, w_gu)
        if _use_triton(x) and gate_up.numel() > 0:
            act = triton_swiglu_packed(gate_up)
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            act = _swiglu_mul_eager(gate, up)
        return self.down_proj(act)


def rotate_partial(
    x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor
) -> torch.Tensor:
    if _use_triton(x) and x.numel() > 0 and x.shape[-1] == 256 and inv_freq.numel() == 32:
        return triton_rotate_partial(x, positions, inv_freq)
    return _rotate_partial_eager(x, positions, inv_freq)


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

    def _fused_in_proj(
        self, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Separate qkv & z projections keep raw_qkv [N, 6144] and raw_z [N, 2048]
        # contiguous without 16.8 MB weight concat or ~5.35 GB/micro-batch split copies.
        raw_qkv = F.linear(h, self.in_proj_qkv.weight)
        raw_z = F.linear(h, self.in_proj_z.weight)
        w_ba = torch.cat((self.in_proj_b.weight, self.in_proj_a.weight), dim=0)
        raw_b, raw_a = F.linear(h, w_ba).split((16, 16), dim=-1)
        return raw_qkv, raw_z, raw_b, raw_a

    def _beta_decay(
        self, b_raw: torch.Tensor, a_raw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _use_extended_triton(b_raw) and b_raw.numel() > 0:
            return triton_gdn_beta_decay(b_raw, a_raw, self.A_log, self.dt_bias)
        return _gdn_beta_decay_eager(b_raw, a_raw, self.A_log, self.dt_bias)

    def _forward_varlen_slice(
        self,
        h: torch.Tensor,
        seq_idx: torch.Tensor,
        cu_seqlens_i64: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
    ) -> torch.Tensor:
        n = h.shape[0]
        raw_qkv, raw_z, raw_b, raw_a = self._fused_in_proj(h)
        raw = raw_qkv.contiguous().unsqueeze(0)  # [1, N, 6144] contiguous
        convolved = causal_conv1d_fn(
            raw.transpose(1, 2),
            self.conv1d.weight[:, 0],
            activation="silu",
            seq_idx=seq_idx,
        ).transpose(1, 2)
        q, k, v = (part.reshape(1, n, 16, 128) for part in convolved.chunk(3, dim=-1))
        beta, decay = self._beta_decay(raw_b, raw_a)
        out, final_state = chunk_gated_delta_rule(
            q,
            k,
            v,
            g=decay.unsqueeze(0),
            beta=beta.unsqueeze(0),
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens_i64,
        )
        z = raw_z.reshape(1, n, 16, 128)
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
        chunk_specs: tuple | None = None,
        carries_out: list[torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        n = h.shape[0]
        if token_chunk is None or token_chunk <= 0 or n <= token_chunk:
            normed = input_norm(h) if input_norm is not None else h
            y = self._forward_varlen_slice(normed, seq_idx, cu_seqlens_i64)
            if post_norm is not None and mlp is not None:
                u, normed_u = _add_donor_norm(h, y, post_norm)
                return u + mlp(normed_u)
            return y

        if chunk_specs is None:
            cu_list = cu_seqlens_i64.detach().cpu().tolist()
            cu_set = set(cu_list)
            specs_list = []
            for start in range(0, n, token_chunk):
                end = min(start + token_chunk, n)
                pad_start = max(0, start - 3)
                lead = start - pad_start
                bounds = [start] + [b for b in cu_list if start < b < end] + [end]
                local_cu = torch.tensor(
                    [b - start for b in bounds], dtype=torch.long, device=h.device
                )
                n_segs = len(bounds) - 1
                continues = start not in cu_set
                need_final = end < n and (end not in cu_set)
                specs_list.append(
                    (start, end, pad_start, lead, local_cu, n_segs, continues, need_final)
                )
            chunk_specs = tuple(specs_list)

        outs: list[torch.Tensor] = []
        carry: torch.Tensor | None = None
        for start, end, pad_start, lead, local_cu, n_segs, continues, need_final in chunk_specs:
            if carries_out is not None:
                carries_out.append(carry.detach() if (continues and carry is not None) else None)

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
                nc = h_pad.shape[0] - l_lead
                raw_qkv, raw_z_pad, raw_b_pad, raw_a_pad = self._fused_in_proj(h_pad)
                raw_pad = raw_qkv.contiguous().unsqueeze(0)
                conv_pad = causal_conv1d_fn(
                    raw_pad.transpose(1, 2),
                    self.conv1d.weight[:, 0],
                    activation="silu",
                    seq_idx=s_idx,
                ).transpose(1, 2)
                convolved = conv_pad[:, l_lead:]
                q, k, v = (part.reshape(1, nc, 16, 128) for part in convolved.chunk(3, dim=-1))
                beta, decay = self._beta_decay(raw_b_pad[l_lead:], raw_a_pad[l_lead:])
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
                    g=decay.unsqueeze(0),
                    beta=beta.unsqueeze(0),
                    initial_state=init_state,
                    output_final_state=want_final,
                    use_qk_l2norm_in_kernel=True,
                    cu_seqlens=l_cu,
                )
                z = raw_z_pad[l_lead:].reshape(1, nc, 16, 128)
                y = self.out_proj(self.norm(out, z).reshape(nc, 2048))
                if post_norm is not None and mlp is not None:
                    u_cur, normed_u = _add_donor_norm(x_pad[l_lead:], y, post_norm)
                    y = u_cur + mlp(normed_u)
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

    def backward_varlen_chunked(
        self,
        h: torch.Tensor,
        grad_out: torch.Tensor,
        seq_idx: torch.Tensor,
        chunk_specs: tuple,
        carries_in: list[torch.Tensor | None],
        *,
        need_input_grad: bool,
        input_norm: nn.Module | None = None,
        post_norm: nn.Module | None = None,
        mlp: nn.Module | None = None,
    ) -> torch.Tensor | None:
        """Direct single-pass reverse chunked backward using saved per-chunk recurrent carries.

        Eliminates PyTorch `checkpoint()`'s extra forward pass (Pass #3) inside `_SourceGroupCkptFn`.
        """
        grad_h = torch.zeros_like(h) if need_input_grad else None
        g_carry: torch.Tensor | None = None
        for c_i in range(len(chunk_specs) - 1, -1, -1):
            start, end, pad_start, lead, local_cu, n_segs, continues, need_final = chunk_specs[c_i]
            x_pad = h[pad_start:end].detach().requires_grad_(need_input_grad)
            saved_c = carries_in[c_i] if c_i < len(carries_in) else None
            carries_in[c_i] = None
            c_in = (
                saved_c.detach().requires_grad_(True)
                if (continues and saved_c is not None)
                else None
            )
            del saved_c
            with torch.enable_grad():
                h_pad = input_norm(x_pad) if input_norm is not None else x_pad
                nc = h_pad.shape[0] - lead
                raw_qkv, raw_z_pad, raw_b_pad, raw_a_pad = self._fused_in_proj(h_pad)
                raw_pad = raw_qkv.contiguous().unsqueeze(0)
                conv_pad = causal_conv1d_fn(
                    raw_pad.transpose(1, 2),
                    self.conv1d.weight[:, 0],
                    activation="silu",
                    seq_idx=seq_idx[:, pad_start:end],
                ).transpose(1, 2)
                convolved = conv_pad[:, lead:]
                q, k, v = (part.reshape(1, nc, 16, 128) for part in convolved.chunk(3, dim=-1))
                beta, decay = self._beta_decay(raw_b_pad[lead:], raw_a_pad[lead:])
                init_state = None
                if continues and c_in is not None:
                    if n_segs == 1:
                        init_state = c_in
                    else:
                        init_state = torch.zeros(
                            (n_segs, 16, 128, 128), device=h.device, dtype=c_in.dtype
                        )
                        init_state[0] = c_in[0]
                out, final_state = chunk_gated_delta_rule(
                    q,
                    k,
                    v,
                    g=decay.unsqueeze(0),
                    beta=beta.unsqueeze(0),
                    initial_state=init_state,
                    output_final_state=need_final,
                    use_qk_l2norm_in_kernel=True,
                    cu_seqlens=local_cu,
                )
                z = raw_z_pad[lead:].reshape(1, nc, 16, 128)
                y = self.out_proj(self.norm(out, z).reshape(nc, 2048))
                if post_norm is not None and mlp is not None:
                    u_cur, normed_u = _add_donor_norm(x_pad[lead:], y, post_norm)
                    y = u_cur + mlp(normed_u)

                outs_bwd: list[torch.Tensor] = []
                grads_bwd: list[torch.Tensor] = []
                if y.requires_grad:
                    outs_bwd.append(y)
                    grads_bwd.append(grad_out[start:end])
                if need_final and g_carry is not None:
                    fs_last = final_state[-1:]
                    if fs_last.requires_grad:
                        outs_bwd.append(fs_last)
                        grads_bwd.append(g_carry)
                if outs_bwd:
                    torch.autograd.backward(outs_bwd, grads_bwd)

            if grad_h is not None and x_pad.grad is not None:
                grad_h[pad_start:end].add_(x_pad.grad)
            g_carry = c_in.grad if (c_in is not None and c_in.grad is not None) else None
            del x_pad, c_in, y, out, final_state, outs_bwd, grads_bwd
        return grad_h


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
        chunk_specs: tuple | None = None,
        carries_out: list[torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        n = x.shape[0]
        if token_chunk is None or token_chunk <= 0 or n <= token_chunk:
            y = self.linear_attn.forward_varlen(
                self.input_layernorm(x), seq_idx, cu_seqlens_i64
            )
            u, normed_u = _add_donor_norm(x, y, self.post_attention_layernorm)
            return u + self.mlp(normed_u)

        return self.linear_attn.forward_varlen(
            x,
            seq_idx,
            cu_seqlens_i64,
            token_chunk=token_chunk,
            use_checkpoint=use_checkpoint,
            input_norm=self.input_layernorm,
            post_norm=self.post_attention_layernorm,
            mlp=self.mlp,
            chunk_specs=chunk_specs,
            carries_out=carries_out,
        )

    def gdn_varlen_backward_chunked(
        self,
        x: torch.Tensor,
        grad_out: torch.Tensor,
        seq_idx: torch.Tensor,
        chunk_specs: tuple,
        carries_in: list[torch.Tensor | None],
        *,
        need_input_grad: bool,
    ) -> torch.Tensor | None:
        return self.linear_attn.backward_varlen_chunked(
            x,
            grad_out,
            seq_idx,
            chunk_specs,
            carries_in,
            need_input_grad=need_input_grad,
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
        chunk_specs: tuple | None = None,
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
            gated = (
                triton_mul_sigmoid_256(attn, gate)
                if _use_extended_triton(attn) and attn.numel() > 0
                else (attn * gate.sigmoid())
            )
            o_out = self.self_attn.o_proj(gated.reshape(n, 2048))
            u, normed_u = _add_donor_norm(x, o_out, self.post_attention_layernorm)
            return u + self.mlp(normed_u)

        if chunk_specs is None:
            cu_list = cu_seqlens_i32.detach().cpu().tolist()
            specs_list = []
            for start in range(0, n, token_chunk):
                end = min(start + token_chunk, n)
                pad_start = max(0, start - (STEM_WINDOW - 1))
                lead = start - pad_start
                bounds = [pad_start] + [b for b in cu_list if pad_start < b < end] + [end]
                local_cu = torch.tensor(
                    [b - pad_start for b in bounds], dtype=torch.int32, device=x.device
                )
                local_max = max(bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1))
                specs_list.append((start, end, pad_start, lead, local_cu, local_max))
            chunk_specs = tuple(specs_list)

        out_parts = []
        for start, end, pad_start, lead, local_cu, local_max in chunk_specs:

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
                gated_cur = (
                    triton_mul_sigmoid_256(attn_cur, gate_cur)
                    if _use_extended_triton(attn_cur) and attn_cur.numel() > 0
                    else (attn_cur * gate_cur.sigmoid())
                )
                o_cur = self.self_attn.o_proj(gated_cur.reshape(x_cur.shape[0], 2048))
                uc, normed_uc = _add_donor_norm(x_cur, o_cur, self.post_attention_layernorm)
                return uc + self.mlp(normed_uc)

            x_pad = x[pad_start:end]
            if use_checkpoint and torch.is_grad_enabled():
                out_parts.append(checkpoint(_run_stem_chunk, x_pad, use_reentrant=False))
            else:
                out_parts.append(_run_stem_chunk(x_pad))
        return torch.cat(out_parts, dim=0)

    def stem_attn_varlen_backward_chunked(
        self,
        x: torch.Tensor,
        grad_out: torch.Tensor,
        positions: torch.Tensor,
        inv_freq: torch.Tensor,
        chunk_specs: tuple,
        *,
        need_input_grad: bool,
    ) -> torch.Tensor | None:
        grad_x = torch.zeros_like(x) if need_input_grad else None
        for c_i in range(len(chunk_specs) - 1, -1, -1):
            start, end, pad_start, lead, local_cu, local_max = chunk_specs[c_i]
            x_pad = x[pad_start:end].detach().requires_grad_(need_input_grad)
            with torch.enable_grad():
                h_pad = self.input_layernorm(x_pad)
                pos_pad = positions[pad_start:end]
                q, gate = self.self_attn.query(h_pad, pos_pad, inv_freq)
                k, v = self.self_attn.key_value(h_pad, pos_pad, inv_freq)
                attn = flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    cu_seqlens_q=local_cu,
                    cu_seqlens_k=local_cu,
                    max_seqlen_q=local_max,
                    max_seqlen_k=local_max,
                    dropout_p=0.0,
                    softmax_scale=1.0 / 16.0,
                    causal=True,
                    window_size=(STEM_WINDOW - 1, 0),
                )
                attn_cur = attn[lead:]
                gate_cur = gate[lead:]
                x_cur = x_pad[lead:]
                gated_cur = (
                    triton_mul_sigmoid_256(attn_cur, gate_cur)
                    if _use_extended_triton(attn_cur) and attn_cur.numel() > 0
                    else (attn_cur * gate_cur.sigmoid())
                )
                o_cur = self.self_attn.o_proj(gated_cur.reshape(x_cur.shape[0], 2048))
                uc, normed_uc = _add_donor_norm(x_cur, o_cur, self.post_attention_layernorm)
                y_cur = uc + self.mlp(normed_uc)
                if y_cur.requires_grad:
                    torch.autograd.backward(y_cur, grad_out[start:end])
            if grad_x is not None and x_pad.grad is not None:
                grad_x[pad_start:end].add_(x_pad.grad)
            del x_pad, y_cur
        return grad_x


@dataclass(frozen=True)
class PackedBatch:
    cu_seqlens_i32: torch.Tensor  # [E + 1] int32
    cu_seqlens_i64: torch.Tensor  # [E + 1] int64
    seq_idx: torch.Tensor  # [1, N] int32
    positions: torch.Tensor  # [N] int64
    is_episode_start: torch.Tensor  # [N] bool
    max_seqlen: int
    cu_seqlens_host: tuple[int, ...] = ()
    _chunk_cache: dict[tuple[str, int], tuple] = field(
        default_factory=dict, repr=False, compare=False
    )

    def _host_offsets(self) -> tuple[int, ...]:
        if self.cu_seqlens_host:
            return self.cu_seqlens_host
        key = ("_host", 0)
        cached = self._chunk_cache.get(key)
        if cached is None:
            cached = tuple(self.cu_seqlens_i64.detach().cpu().tolist())
            self._chunk_cache[key] = cached
        return cached

    def gdn_chunk_specs(self, token_chunk: int) -> tuple:
        key = ("gdn", int(token_chunk))
        cached = self._chunk_cache.get(key)
        if cached is not None:
            return cached
        n = int(self.positions.shape[0])
        cu_list = self._host_offsets()
        cu_set = set(cu_list)
        dev = self.cu_seqlens_i64.device
        specs = []
        for start in range(0, n, token_chunk):
            end = min(start + token_chunk, n)
            pad_start = max(0, start - 3)
            lead = start - pad_start
            bounds = [start] + [b for b in cu_list if start < b < end] + [end]
            local_cu = torch.tensor([b - start for b in bounds], dtype=torch.long, device=dev)
            n_segs = len(bounds) - 1
            continues = start not in cu_set
            need_final = end < n and (end not in cu_set)
            specs.append((start, end, pad_start, lead, local_cu, n_segs, continues, need_final))
        cached = tuple(specs)
        self._chunk_cache[key] = cached
        return cached

    def stem_chunk_specs(self, token_chunk: int) -> tuple:
        key = ("stem", int(token_chunk))
        cached = self._chunk_cache.get(key)
        if cached is not None:
            return cached
        n = int(self.positions.shape[0])
        cu_list = self._host_offsets()
        dev = self.cu_seqlens_i32.device
        specs = []
        for start in range(0, n, token_chunk):
            end = min(start + token_chunk, n)
            pad_start = max(0, start - (STEM_WINDOW - 1))
            lead = start - pad_start
            bounds = [pad_start] + [b for b in cu_list if pad_start < b < end] + [end]
            local_cu = torch.tensor(
                [b - pad_start for b in bounds], dtype=torch.int32, device=dev
            )
            local_max = max(bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1))
            specs.append((start, end, pad_start, lead, local_cu, local_max))
        cached = tuple(specs)
        self._chunk_cache[key] = cached
        return cached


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
        cu_seqlens_host=tuple(offsets),
    )

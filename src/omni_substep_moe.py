# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Sweep-2 Substep-Aware Fine-Grained SwiGLU Mixture-of-Experts (Blackwell SM120)."""

from __future__ import annotations

import math
from typing import Any

from src.omni_triton_kernels import triton_grouped_mm_decode, triton_swiglu_weighted
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

DECODE_BMM_MAX_TOKENS = 2
DECODE_TRITON_MAX_TOKENS = 128


def _grouped_mm_safe(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    y = torch._grouped_mm(x, w, offs=offs)
    if y.requires_grad:
        y.register_hook(lambda grad: grad.contiguous())
    return y


class SubstepSwiGLUBlockMoE(nn.Module):
    """Fine-grained SwiGLU MoE parallel to shared DonorMLP on one PROCEDURE block."""

    def __init__(
        self,
        hidden_dim: int = 1024,
        num_experts: int = 24,
        top_k: int = 4,
        expert_dim: int = 256,
        num_substeps: int = 5,
        route_scale: float = 1.0,
        bias_lr: float = 1e-3,
        bias_clip: float = 0.25,
        skip_init: bool = False,
    ) -> None:
        super().__init__()
        if num_experts < 2 or top_k < 1 or top_k > num_experts:
            raise ValueError("require 1 <= top_k <= num_experts and num_experts >= 2")
        if hidden_dim < 1 or expert_dim < 1 or num_substeps < 1:
            raise ValueError("hidden_dim, expert_dim, and num_substeps must be positive")
        self.hidden_dim = int(hidden_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.expert_dim = int(expert_dim)
        self.num_substeps = int(num_substeps)
        self.route_scale = float(route_scale)
        self.bias_lr = float(bias_lr)
        self.bias_clip = float(bias_clip)

        self.router_weight = nn.Parameter(
            torch.empty((self.num_experts, self.hidden_dim), dtype=torch.bfloat16)
        )
        self.substep_bias = nn.Parameter(
            torch.zeros((self.num_substeps, self.num_experts), dtype=torch.float32)
        )
        # Kept as requires_grad=True with detached forward reads so AdamW8bit skips it
        # (grad is None) while save_omni_checkpoint persists it natively in model.safetensors.
        self.expert_bias = nn.Parameter(
            torch.zeros((self.num_experts,), dtype=torch.float32), requires_grad=True
        )
        self.gate_up_proj = nn.Parameter(
            torch.empty(
                (self.num_experts, self.hidden_dim, 2 * self.expert_dim),
                dtype=torch.bfloat16,
            )
        )
        self.down_proj = nn.Parameter(
            torch.zeros(
                (self.num_experts, self.expert_dim, self.hidden_dim),
                dtype=torch.bfloat16,
            )
        )
        self.register_buffer(
            "_expert_iotas",
            torch.arange(self.num_experts, dtype=torch.int64).unsqueeze(0),
            persistent=False,
        )
        self.register_buffer(
            "_step_counts",
            torch.zeros((self.num_experts,), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_step_tokens",
            torch.zeros((), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_last_substep_probs",
            torch.zeros((self.num_substeps, self.num_experts), dtype=torch.float32),
            persistent=False,
        )
        self._expected_pass_tokens = 0
        self._recorded_pass_tokens = 0
        self.loop_routing: bool = False
        if not skip_init:
            self.reset_parameters()

    def enable_loop_routing(self, *, max_loops: int = 8) -> SubstepSwiGLUBlockMoE:
        """Attach warm-start-exact per-loop MoE router bias (`[max_loops, E]`, FP32 zero-init)."""
        if getattr(self, "loop_routing", False):
            return self
        dev = self.router_weight.device
        self.loop_router_bias = nn.Parameter(
            torch.zeros((int(max_loops), self.num_experts), dtype=torch.float32, device=dev)
        )
        self.loop_routing = True
        return self

    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        if self.router_weight.is_meta:
            return
        dev = self.router_weight.device
        rw = torch.empty((self.num_experts, self.hidden_dim), device=dev, dtype=torch.float32)
        nn.init.orthogonal_(rw, gain=1.0, generator=generator)
        self.router_weight.copy_(rw.to(torch.bfloat16))
        self.substep_bias.zero_()
        self.expert_bias.zero_()
        if getattr(self, "loop_routing", False) and hasattr(self, "loop_router_bias"):
            self.loop_router_bias.zero_()

        # Draw block-orthogonal frames so every gate/up column has unit L2 norm (input*w ~ O(1))
        # while experts span mutually distinct directions from step 1.
        total_cols = self.num_experts * 2 * self.expert_dim
        blocks = []
        remaining = total_cols
        while remaining > 0:
            take = min(remaining, self.hidden_dim)
            mat = torch.empty((self.hidden_dim, self.hidden_dim), device=dev, dtype=torch.float32)
            nn.init.orthogonal_(mat, gain=1.0 / math.sqrt(3.0), generator=generator)
            blocks.append(mat[:, :take])
            remaining -= take
        packed = torch.cat(blocks, dim=1)  # [H, E * 2 * d_exp]
        packed = packed.reshape(self.hidden_dim, self.num_experts, 2 * self.expert_dim).permute(1, 0, 2)
        self.gate_up_proj.copy_(packed.contiguous().to(torch.bfloat16))
        self.down_proj.zero_()

    @torch.no_grad()
    def reset_step_stats(self) -> None:
        self._step_counts.zero_()
        self._step_tokens.zero_()
        self._expected_pass_tokens = 0
        self._recorded_pass_tokens = 0

    @torch.no_grad()
    def begin_forward_pass(self, expected_tokens: int) -> None:
        self._expected_pass_tokens = int(expected_tokens)
        self._recorded_pass_tokens = 0

    @torch.no_grad()
    def update_load_balance_bias(self) -> dict[str, float]:
        total = float(self._step_tokens.item())
        if total <= 0.0:
            return {
                "load_entropy_norm": 1.0,
                "max_load_ratio": 1.0,
                "min_load_ratio": 1.0,
            }
        freqs = self._step_counts / (total * self.top_k)  # sums to 1.0
        target = 1.0 / self.num_experts
        if self.bias_lr > 0.0:
            delta = torch.sign(target - freqs) * self.bias_lr
            self.expert_bias.add_(delta).clamp_(-self.bias_clip, self.bias_clip)
        probs = freqs.clamp_min(1e-12)
        entropy = float(-(probs * probs.log()).sum().item() / math.log(self.num_experts))
        max_ratio = float((freqs.max() * self.num_experts).item())
        min_ratio = float((freqs.min() * self.num_experts).item())
        self.reset_step_stats()
        return {
            "load_entropy_norm": entropy,
            "max_load_ratio": max_ratio,
            "min_load_ratio": min_ratio,
        }

    def forward(
        self,
        u_pre_norm: torch.Tensor,
        h_normed: torch.Tensor,
        substep: int,
        *,
        loop_idx: int = 0,
        record_stats: bool = False,
        fixed_top_idx: torch.Tensor | None = None,
        out_top_idx: list[torch.Tensor] | None = None,
        outer_checkpointed: bool = False,
    ) -> torch.Tensor:
        orig_shape = h_normed.shape
        x = h_normed.reshape(-1, self.hidden_dim)
        m = x.shape[0]
        if m == 0:
            if out_top_idx is not None:
                idx_dtype = torch.uint8 if self.num_experts <= 256 else torch.int16
                out_top_idx.append(torch.empty((0, self.top_k), dtype=idx_dtype, device=x.device))
            return torch.zeros_like(h_normed)

        u_flat = u_pre_norm.reshape(m, self.hidden_dim).float()
        u_rms = F.rms_norm(u_flat, (self.hidden_dim,), eps=1e-6)
        # router_weight rows have unit L2 norm (orthogonal init), while u_rms has L2 norm sqrt(H),
        # so F.linear(u_rms, router_weight) already has unit O(1) variance without extra 1/sqrt(H).
        logits = F.linear(u_rms, self.router_weight.float()) + self.substep_bias[substep].float()
        if getattr(self, "loop_routing", False):
            l_bias = self.loop_router_bias
            l_i = min(max(0, int(loop_idx)), int(l_bias.shape[0]) - 1)
            logits = logits + l_bias[l_i].float()
        probs = logits.softmax(dim=-1)  # [M, E] FP32

        # Aux-loss-free Top-K selection: detached bias affects index choice, never gradients.
        if fixed_top_idx is not None:
            top_idx = fixed_top_idx.to(torch.int64)
        else:
            scores_for_choice = probs.detach() + self.expert_bias.detach().unsqueeze(0)
            _, top_idx = torch.topk(scores_for_choice, self.top_k, dim=-1)  # [M, K]
        if out_top_idx is not None:
            idx_dtype = torch.uint8 if self.num_experts <= 256 else torch.int16
            out_top_idx.append(top_idx.to(idx_dtype))
        top_probs = probs.gather(-1, top_idx)
        weights = (top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)) * self.route_scale

        flat_idx = top_idx.reshape(-1)
        can_record = (
            record_stats
            and (self._expected_pass_tokens <= 0 or self._recorded_pass_tokens < self._expected_pass_tokens)
            and not torch.cuda.is_current_stream_capturing()
        )
        if can_record:
            with torch.no_grad():
                counts_i = torch.bincount(flat_idx, minlength=self.num_experts)
                self._step_counts.add_(counts_i.float())
                self._step_tokens.add_(float(m))
                self._last_substep_probs[substep].copy_(probs.detach().mean(dim=0))
                self._recorded_pass_tokens += int(m)
        else:
            counts_i = None

        if m <= DECODE_BMM_MAX_TOKENS:
            x_rep = x[:, None, :].expand(m, self.top_k, self.hidden_dim).reshape(
                m * self.top_k, 1, self.hidden_dim
            )
            gu = torch.bmm(x_rep, self.gate_up_proj.index_select(0, flat_idx)).squeeze(1)
            act = triton_swiglu_weighted(gu, weights.reshape(-1).to(x.dtype))
            out_k = torch.bmm(act[:, None, :], self.down_proj.index_select(0, flat_idx)).reshape(
                m, self.top_k, self.hidden_dim
            )
            out = out_k.sum(dim=1)
            return out.reshape(orig_shape)

        def combine_experts(outputs: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
            # Restore top-k slot order before reducing. Atomic BF16 index_add on
            # repeated token indices can change logits and even Adaptive-K decisions.
            by_slot = torch.empty_like(outputs).index_copy_(0, order, outputs)
            return by_slot.reshape(m, self.top_k, self.hidden_dim).sum(dim=1)

        if (
            not self.training
            and not torch.is_grad_enabled()
            and out_top_idx is None
            and m <= DECODE_TRITON_MAX_TOKENS
        ) or torch.cuda.is_current_stream_capturing():
            order = torch.argsort(flat_idx, stable=False)
            token_idx = torch.div(order, self.top_k, rounding_mode="floor")
            counts_i = (flat_idx.unsqueeze(1) == self._expert_iotas).sum(dim=0, dtype=torch.int32)
            ends = counts_i.cumsum(dim=0, dtype=torch.int32)
            starts = ends - counts_i
            w_perm = weights.reshape(-1).index_select(0, order).to(x.dtype)
            gu = triton_grouped_mm_decode(
                x, self.gate_up_proj, starts, ends, gather_idx=token_idx
            )
            act = triton_swiglu_weighted(gu, w_perm)
            out_perm = triton_grouped_mm_decode(act, self.down_proj, starts, ends)
            return combine_experts(out_perm, order).reshape(orig_shape)

        sort_keys = flat_idx.to(torch.uint8) if self.num_experts <= 256 else flat_idx
        order = torch.argsort(sort_keys, stable=False)
        token_idx = (
            torch.bitwise_right_shift(order, 2)
            if self.top_k == 4
            else torch.div(order, self.top_k, rounding_mode="floor")
        )
        if counts_i is None:
            counts_i = torch.bincount(flat_idx, minlength=self.num_experts)
        offs = counts_i.to(torch.int32).cumsum(dim=0, dtype=torch.int32)
        w_perm = weights.reshape(-1).index_select(0, order).to(x.dtype)

        def _grouped_ffn(x_in: torch.Tensor, w_in: torch.Tensor, gu_w: torch.Tensor, dn_w: torch.Tensor) -> torch.Tensor:
            x_perm = x_in.index_select(0, token_idx)
            gu = _grouped_mm_safe(x_perm, gu_w, offs)
            act = triton_swiglu_weighted(gu, w_in)
            out_perm = _grouped_mm_safe(act, dn_w, offs)
            return combine_experts(out_perm, order)

        if self.training and torch.is_grad_enabled() and m > 4096 and not outer_checkpointed:
            out = _ckpt(_grouped_ffn, x, w_perm, self.gate_up_proj, self.down_proj, use_reentrant=False)
        else:
            out = _grouped_ffn(x, w_perm, self.gate_up_proj, self.down_proj)
        return out.reshape(orig_shape)


class SubstepSwiGLUMoEBank(nn.Module):
    """5-block Sweep-2 MoE bank corresponding to PROCEDURE = (7, 11, 15, 19, 23)."""

    def __init__(
        self,
        num_blocks: int = 5,
        hidden_dim: int = 1024,
        num_experts: int = 24,
        top_k: int = 4,
        expert_dim: int = 256,
        route_scale: float = 1.0,
        bias_lr: float = 1e-3,
        bias_clip: float = 0.25,
        seed: int = 20261208,
        skip_init: bool = False,
    ) -> None:
        super().__init__()
        self.num_blocks = int(num_blocks)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.expert_dim = int(expert_dim)
        self.seed = int(seed)
        self.blocks = nn.ModuleList(
            [
                SubstepSwiGLUBlockMoE(
                    hidden_dim=hidden_dim,
                    num_experts=num_experts,
                    top_k=top_k,
                    expert_dim=expert_dim,
                    num_substeps=num_blocks,
                    route_scale=route_scale,
                    bias_lr=bias_lr,
                    bias_clip=bias_clip,
                    skip_init=skip_init,
                )
                for _ in range(num_blocks)
            ]
        )

    def enable_loop_routing(self, *, max_loops: int = 8) -> SubstepSwiGLUMoEBank:
        """Enable warm-start-exact per-loop router biases on all 5 MoE blocks (+5 tensors)."""
        for blk in self.blocks:
            blk.enable_loop_routing(max_loops=max_loops)
        return self

    @torch.no_grad()
    def reset_all_parameters(self, seed: int | None = None) -> None:
        use_seed = self.seed if seed is None else int(seed)
        dev = self.blocks[0].router_weight.device
        if dev.type == "meta":
            return
        gen = torch.Generator(device=dev)
        gen.manual_seed(use_seed)
        for blk in self.blocks:
            blk.reset_parameters(generator=gen)

    @torch.no_grad()
    def reset_step_stats(self) -> None:
        for blk in self.blocks:
            blk.reset_step_stats()

    @torch.no_grad()
    def begin_forward_pass(self, expected_tokens: int) -> None:
        for blk in self.blocks:
            blk.begin_forward_pass(expected_tokens)

    @torch.no_grad()
    def update_load_balance_biases(self) -> dict[str, float]:
        # Single batched GPU->CPU transfer across all 5 MoE blocks (eliminates 30 .item() syncs/step).
        totals_t = torch.stack([blk._step_tokens for blk in self.blocks])
        totals = totals_t.cpu().tolist()
        stat_tensors: list[torch.Tensor] = []
        active_flags: list[bool] = []
        for blk, total in zip(self.blocks, totals, strict=True):
            if total <= 0.0:
                active_flags.append(False)
                stat_tensors.append(blk.down_proj.float().norm())
                stat_tensors.append(blk.expert_bias.abs().max())
                continue
            active_flags.append(True)
            freqs = blk._step_counts / (float(total) * blk.top_k)
            target = 1.0 / blk.num_experts
            if blk.bias_lr > 0.0:
                delta = torch.sign(target - freqs) * blk.bias_lr
                blk.expert_bias.add_(delta).clamp_(-blk.bias_clip, blk.bias_clip)
            probs = freqs.clamp_min(1e-12)
            entropy_t = -(probs * probs.log()).sum() / math.log(blk.num_experts)
            max_ratio_t = freqs.max() * blk.num_experts
            min_ratio_t = freqs.min() * blk.num_experts
            blk.reset_step_stats()
            stat_tensors.extend(
                (entropy_t, max_ratio_t, min_ratio_t, blk.down_proj.float().norm(), blk.expert_bias.abs().max())
            )
        vals = torch.stack(stat_tensors).cpu().tolist() if stat_tensors else []
        entropies, max_ratios, min_ratios, down_norms, bias_spreads = [], [], [], [], []
        cur = 0
        for is_act in active_flags:
            if is_act:
                entropies.append(float(vals[cur]))
                max_ratios.append(float(vals[cur + 1]))
                min_ratios.append(float(vals[cur + 2]))
                down_norms.append(float(vals[cur + 3]))
                bias_spreads.append(float(vals[cur + 4]))
                cur += 5
            else:
                entropies.append(1.0)
                max_ratios.append(1.0)
                min_ratios.append(1.0)
                down_norms.append(float(vals[cur]))
                bias_spreads.append(float(vals[cur + 1]))
                cur += 2
        return {
            "moe_load_entropy_norm": sum(entropies) / len(entropies),
            "moe_max_load_ratio": max(max_ratios),
            "moe_min_load_ratio": min(min_ratios),
            "moe_down_proj_norm": sum(down_norms) / len(down_norms),
            "moe_max_abs_bias": max(bias_spreads),
        }

    @torch.no_grad()
    def telemetry(self) -> dict[str, Any]:
        down_norms = [float(blk.down_proj.float().norm().item()) for blk in self.blocks]
        sub_stds = [float(blk.substep_bias.std().item()) for blk in self.blocks]
        bias_max = [float(blk.expert_bias.abs().max().item()) for blk in self.blocks]
        out: dict[str, Any] = {
            "moe_num_experts": self.num_experts,
            "moe_top_k": self.top_k,
            "moe_expert_dim": self.expert_dim,
            "moe_down_proj_mean_norm": sum(down_norms) / len(down_norms),
            "moe_substep_bias_std": sum(sub_stds) / len(sub_stds),
            "moe_expert_bias_abs_max": max(bias_max),
        }
        loop_stds = [
            float(blk.loop_router_bias.float().std().item())
            for blk in self.blocks
            if getattr(blk, "loop_routing", False) and hasattr(blk, "loop_router_bias")
        ]
        if loop_stds:
            out["moe_loop_router_bias_std"] = sum(loop_stds) / len(loop_stds)
        return out

    def forward_block(
        self,
        index: int,
        u_pre_norm: torch.Tensor,
        h_normed: torch.Tensor,
        *,
        loop_idx: int = 0,
        record_stats: bool = False,
        fixed_top_idx: torch.Tensor | None = None,
        out_top_idx: list[torch.Tensor] | None = None,
        outer_checkpointed: bool = False,
    ) -> torch.Tensor:
        return self.blocks[index](
            u_pre_norm,
            h_normed,
            substep=index,
            loop_idx=loop_idx,
            record_stats=record_stats,
            fixed_top_idx=fixed_top_idx,
            out_top_idx=out_top_idx,
            outer_checkpointed=outer_checkpointed,
        )

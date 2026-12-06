# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Retention-Safe Latent-CoT RLVR core math, WARP EMA/Slerp buffer, and parameter isolation.

Implements the four-pillar Phase 4 design (`docs/omni-modal-and-execution-plan.md` Section 6):
  1. Unbiased Leave-One-Out (RLOO / Dr.GRPO) group advantage without std-dev division + zero-variance skip.
  2. Token-normalized asymmetric clip-higher PPO/RLOO surrogate + strictly non-negative Schulman KL,
     sharded across vocabulary rows (`CE_SHARD_ROWS = 512`) so full `[T, 248320]` FP32 logits are never
     materialized in VRAM.
  3. Host-RAM WARP (Weight Averaged Rewarded Policies): zero-VRAM FP32/BF16 shadow EMA + task-vector Slerp
     between the Phase 2B SFT parent and moving EMA, with fast pinned-memory GPU weight swap for Beat B.
  4. Latent-CoT workspace parameter isolation (`1.0x` on `Controller + PROCEDURE + MemoryCell`, `0.2x` on
     source stem/evidence & multimodal mergers/readers, `0.0x` or `0.1x` on lexical `embed_tokens`/`final_norm`,
     and `0.0x` frozen on `ViT`, `Whisper`, and `SpeechTalker`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from src.omni_core import CE_SHARD_ROWS, HIDDEN, VOCAB, require_cuda


def compute_rloo_advantages(rewards: torch.Tensor | list[float]) -> tuple[torch.Tensor, bool]:
    """Compute unbiased Leave-One-Out advantages `A_i = R_i - mean_{j != i}(R_j)` without std division.

    Returns `(advantages [G] float32, has_signal)`. When all `G` rollouts achieve the exact same
    reward (`max - min <= 1e-7`), `has_signal` is `False` so the prompt is skipped before backward.
    """
    r = (
        rewards.detach().to(dtype=torch.float32)
        if isinstance(rewards, torch.Tensor)
        else torch.tensor(rewards, dtype=torch.float32)
    )
    if r.ndim != 1 or r.numel() < 2:
        raise ValueError("RLOO requires at least G >= 2 group rewards")
    if not bool(torch.isfinite(r).all()):
        raise ValueError("RLOO rewards must be finite")
    g = r.numel()
    span = float((r.max() - r.min()).item())
    if span <= 1e-7:
        return torch.zeros_like(r), False
    total = r.sum()
    leave_one_out_mean = (total - r) / float(g - 1)
    adv = r - leave_one_out_mean
    return adv, True


@torch.no_grad()
def sharded_selected_logprobs(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    shard_rows: int = CE_SHARD_ROWS,
) -> torch.Tensor:
    """Compute exact FP32 `log pi(targets[t] | hidden[t])` in `shard_rows` chunks."""
    require_cuda(hidden, "hidden states")
    require_cuda(targets, "targets")
    require_cuda(weight, "lm_head weight")
    if hidden.ndim != 2 or hidden.shape[1] != HIDDEN or hidden.dtype != torch.bfloat16:
        raise ValueError("hidden must be CUDA BF16 [tokens, 1024]")
    if targets.ndim != 1 or targets.dtype != torch.long or targets.shape[0] != hidden.shape[0]:
        raise ValueError("targets must be CUDA int64 [tokens]")
    if weight.shape != (VOCAB, HIDDEN) or weight.dtype != torch.bfloat16:
        raise ValueError("weight must be CUDA BF16 [248320, 1024]")
    n_rows = hidden.shape[0]
    out = torch.empty((n_rows,), dtype=torch.float32, device=hidden.device)
    if n_rows == 0:
        return out
    for start in range(0, n_rows, shard_rows):
        end = min(start + shard_rows, n_rows)
        logits = F.linear(hidden[start:end], weight).float()
        out[start:end].copy_(-F.cross_entropy(logits, targets[start:end], reduction="none"))
    return out


def sharded_rloo_kl_loss(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    old_logprobs: torch.Tensor,
    anchor_logprobs: torch.Tensor,
    token_advantages: torch.Tensor,
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.03,
    shard_rows: int = CE_SHARD_ROWS,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute `L_RLOO + kl_beta * D_KL^Schulman(pi_theta || pi_anchor)` over tied `lm_head` in chunks.

    Uses custom chunked backward over `shard_rows` (`512`) so peak logits memory is `512 * 248,320 * 4 B`
    (`~485 MiB`) regardless of rollout batch token count.
    """
    require_cuda(hidden, "hidden states")
    require_cuda(targets, "targets")
    require_cuda(weight, "lm_head weight")
    n_rows = hidden.shape[0]
    if n_rows == 0:
        zero = hidden.sum() * 0.0
        return zero, {"policy_loss": 0.0, "kl_div": 0.0, "clip_frac": 0.0}
    if (
        old_logprobs.shape != (n_rows,)
        or anchor_logprobs.shape != (n_rows,)
        or token_advantages.shape != (n_rows,)
    ):
        raise ValueError("RLOO logprobs and advantages must have shape [tokens]")
    if eps_low <= 0.0 or eps_high <= 0.0 or kl_beta < 0.0:
        raise ValueError("invalid RLOO clip or KL hyperparameters")

    old_lp = old_logprobs.detach().to(device=hidden.device, dtype=torch.float32)
    anc_lp = anchor_logprobs.detach().to(device=hidden.device, dtype=torch.float32)
    adv = token_advantages.detach().to(device=hidden.device, dtype=torch.float32)
    metrics_holder: dict[str, float] = {}

    def _chunk_surrogate(
        hc: torch.Tensor,
        wc: torch.Tensor,
        yc: torch.Tensor,
        old_c: torch.Tensor,
        anc_c: torch.Tensor,
        adv_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = F.linear(hc, wc).float()
        logp = -F.cross_entropy(logits, yc, reduction="none")
        # Clamp log-ratio softly at +/- 20 before exp to prevent numerical overflow
        ratio = torch.exp((logp - old_c).clamp(-20.0, 20.0))
        clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
        unclipped = ratio * adv_c
        clipped = clipped_ratio * adv_c
        surr = -torch.minimum(unclipped, clipped)
        is_clipped = (clipped < unclipped).float()

        log_ref_ratio = (anc_c - logp).clamp(-20.0, 20.0)
        kl_tok = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0
        total_tok = surr + kl_beta * kl_tok
        return total_tok.sum(), surr.sum(), kl_tok.sum(), is_clipped.sum()

    if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):

        class _ChunkedRLOOKLFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, h_in: torch.Tensor, w_in: torch.Tensor):
                ctx.save_for_backward(h_in, w_in)
                tot_sum = torch.zeros((), dtype=torch.float32, device=h_in.device)
                pol_sum = 0.0
                kl_sum = 0.0
                clip_sum = 0.0
                with torch.no_grad():
                    for start in range(0, n_rows, shard_rows):
                        end = min(start + shard_rows, n_rows)
                        t_s, p_s, k_s, c_s = _chunk_surrogate(
                            h_in[start:end],
                            w_in,
                            targets[start:end],
                            old_lp[start:end],
                            anc_lp[start:end],
                            adv[start:end],
                        )
                        tot_sum.add_(t_s)
                        pol_sum += float(p_s.item())
                        kl_sum += float(k_s.item())
                        clip_sum += float(c_s.item())
                metrics_holder["policy_loss"] = pol_sum / n_rows
                metrics_holder["kl_div"] = kl_sum / n_rows
                metrics_holder["clip_frac"] = clip_sum / n_rows
                return tot_sum / n_rows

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
                    with torch.enable_grad():
                        t_s, _, _, _ = _chunk_surrogate(
                            hc,
                            wc,
                            targets[start:end],
                            old_lp[start:end],
                            anc_lp[start:end],
                            adv[start:end],
                        )
                        torch.autograd.backward(t_s, scale)
                    if grad_h is not None and hc.grad is not None:
                        grad_h[start:end].copy_(hc.grad)
                    if grad_w is not None and wc.grad is not None:
                        grad_w.add_(wc.grad)
                    del hc, wc, t_s
                return grad_h, grad_w

        loss = _ChunkedRLOOKLFn.apply(hidden, weight)
        return loss, metrics_holder

    tot_parts: list[torch.Tensor] = []
    pol_sum = 0.0
    kl_sum = 0.0
    clip_sum = 0.0
    for start in range(0, n_rows, shard_rows):
        end = min(start + shard_rows, n_rows)
        t_s, p_s, k_s, c_s = _chunk_surrogate(
            hidden[start:end],
            weight,
            targets[start:end],
            old_lp[start:end],
            anc_lp[start:end],
            adv[start:end],
        )
        tot_parts.append(t_s)
        pol_sum += float(p_s.item())
        kl_sum += float(k_s.item())
        clip_sum += float(c_s.item())
    return torch.stack(tot_parts).sum() / n_rows, {
        "policy_loss": pol_sum / n_rows,
        "kl_div": kl_sum / n_rows,
        "clip_frac": clip_sum / n_rows,
    }


def slerp_tensor(
    v0: torch.Tensor,
    v1: torch.Tensor,
    t: float,
    *,
    dot_threshold: float = 0.9995,
) -> torch.Tensor:
    """Spherical linear interpolation between two tensors `v0` and `v1` in FP32."""
    if not (0.0 <= t <= 1.0):
        raise ValueError("slerp interpolation factor t must be in [0.0, 1.0]")
    a = v0.float()
    b = v1.float()
    if t == 0.0:
        return a.to(dtype=v0.dtype)
    if t == 1.0:
        return b.to(dtype=v0.dtype)

    norm_a = torch.linalg.vector_norm(a)
    norm_b = torch.linalg.vector_norm(b)
    if float(norm_a.item()) < 1e-12 or float(norm_b.item()) < 1e-12:
        return torch.lerp(a, b, t).to(dtype=v0.dtype)

    u_a = a / norm_a
    u_b = b / norm_b
    dot = float(torch.sum(u_a * u_b).clamp(-1.0, 1.0).item())
    if abs(dot) > dot_threshold:
        return torch.lerp(a, b, t).to(dtype=v0.dtype)

    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    if abs(sin_theta_0) < 1e-8:
        return torch.lerp(a, b, t).to(dtype=v0.dtype)
    w0 = math.sin((1.0 - t) * theta_0) / sin_theta_0
    w1 = math.sin(t * theta_0) / sin_theta_0
    target_norm = (1.0 - t) * norm_a + t * norm_b
    direction = w0 * u_a + w1 * u_b
    dir_norm = torch.linalg.vector_norm(direction).clamp_min(1e-12)
    return (direction * (target_norm / dir_norm)).to(dtype=v0.dtype)


class HostWARPAnchorBuffer:
    """Zero-GPU-VRAM host shadow buffer holding `theta_init`, `theta_ema`, and `theta_anchor`."""

    def __init__(
        self,
        model: nn.Module,
        *,
        ema_decay: float = 0.995,
        slerp_alpha: float = 0.5,
        pin_memory: bool = True,
    ) -> None:
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError("ema_decay must be in [0.0, 1.0)")
        if not (0.0 <= slerp_alpha <= 1.0):
            raise ValueError("slerp_alpha must be in [0.0, 1.0]")
        self.ema_decay = float(ema_decay)
        self.slerp_alpha = float(slerp_alpha)
        self.param_names: list[str] = []
        self.init_weights: dict[str, torch.Tensor] = {}
        self.ema_weights: dict[str, torch.Tensor] = {}
        self.anchor_weights: dict[str, torch.Tensor] = {}
        self._swap_scratch: dict[str, torch.Tensor] = {}

        seen_ptrs: set[int] = set()
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                ptr = param.data_ptr()
                if ptr in seen_ptrs:
                    continue
                seen_ptrs.add(ptr)
                self.param_names.append(name)
                cpu_copy = param.detach().to(device="cpu", copy=True)
                if pin_memory and param.device.type == "cuda":
                    cpu_copy = cpu_copy.pin_memory()
                self.init_weights[name] = cpu_copy
                self.ema_weights[name] = cpu_copy.clone()
                anchor_copy = cpu_copy.clone()
                scratch_copy = cpu_copy.clone()
                if pin_memory and param.device.type == "cuda":
                    anchor_copy = anchor_copy.pin_memory()
                    scratch_copy = scratch_copy.pin_memory()
                self.anchor_weights[name] = anchor_copy
                self._swap_scratch[name] = scratch_copy

    @torch.no_grad()
    def update_ema(self, model: nn.Module) -> None:
        """Update host EMA shadow weights `theta_ema <- mu * theta_ema + (1 - mu) * theta`."""
        param_map = dict(model.named_parameters())
        mu = self.ema_decay
        one_minus_mu = 1.0 - mu
        for name in self.param_names:
            p_cpu = param_map[name].detach().to(device="cpu", dtype=torch.float32)
            ema = self.ema_weights[name]
            blended = ema.float().mul_(mu).add_(p_cpu, alpha=one_minus_mu)
            ema.copy_(blended.to(dtype=ema.dtype))

    @torch.no_grad()
    def refresh_slerp_anchor(self, alpha: float | None = None) -> None:
        """Refresh `theta_anchor <- slerp(theta_init, theta_ema, alpha)` in host RAM."""
        t = self.slerp_alpha if alpha is None else float(alpha)
        for name in self.param_names:
            w_init = self.init_weights[name]
            w_ema = self.ema_weights[name]
            self.anchor_weights[name].copy_(slerp_tensor(w_init, w_ema, t))

    @torch.no_grad()
    def swap_in_anchor(self, model: nn.Module) -> None:
        """Save live policy weights to pinned host scratch and copy `theta_anchor` onto GPU."""
        param_map = dict(model.named_parameters())
        for name in self.param_names:
            p = param_map[name]
            self._swap_scratch[name].copy_(p.detach(), non_blocking=False)
            p.copy_(self.anchor_weights[name].to(device=p.device, non_blocking=True))
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    @torch.no_grad()
    def restore_live_policy(self, model: nn.Module) -> None:
        """Restore live policy weights from pinned host scratch after Beat B anchor forward."""
        param_map = dict(model.named_parameters())
        for name in self.param_names:
            p = param_map[name]
            p.copy_(self._swap_scratch[name].to(device=p.device, non_blocking=True))
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    @torch.no_grad()
    def apply_final_pareto_slerp(self, model: nn.Module, alpha: float = 0.75) -> None:
        """Write Pareto-optimal `slerp(theta_init, theta_ema, alpha)` into `model` at end of RL."""
        param_map = dict(model.named_parameters())
        for name in self.param_names:
            blended = slerp_tensor(self.init_weights[name], self.ema_weights[name], alpha)
            param_map[name].copy_(blended.to(device=param_map[name].device))

    def state_dict_tensors(self) -> dict[str, torch.Tensor]:
        """Export `init`, `ema`, and `anchor` weight buffers for atomic safetensors persistence."""
        out: dict[str, torch.Tensor] = {}
        for name in self.param_names:
            out[f"init.{name}"] = self.init_weights[name].detach().to(device="cpu").contiguous()
            out[f"ema.{name}"] = self.ema_weights[name].detach().to(device="cpu").contiguous()
            out[f"anchor.{name}"] = self.anchor_weights[name].detach().to(device="cpu").contiguous()
        return out

    @torch.no_grad()
    def load_state_dict_tensors(self, tensors: dict[str, torch.Tensor]) -> None:
        """Restore `init`, `ema`, and `anchor` weight buffers from safetensors."""
        for name in self.param_names:
            for prefix, store in (
                ("init", self.init_weights),
                ("ema", self.ema_weights),
                ("anchor", self.anchor_weights),
            ):
                key = f"{prefix}.{name}"
                if key not in tensors:
                    raise KeyError(f"missing WARP state tensor: {key}")
                src = tensors[key]
                dst = store[name]
                if tuple(src.shape) != tuple(dst.shape) or src.dtype != dst.dtype:
                    raise ValueError(f"WARP tensor shape/dtype mismatch on {key}")
                dst.copy_(src)


def configure_phase4_rlvr_parameters(
    omni: Any,
    talker: Any | None = None,
    *,
    lr: float = 2e-6,
    source_lr_scale: float = 0.2,
    lexical_lr_scale: float = 0.0,
) -> tuple[list[dict[str, Any]], tuple[nn.Parameter, ...]]:
    """Enforce Pillar 4 Latent-CoT Workspace Parameter Isolation (`docs/omni-modal-and-execution-plan.md` 6.2).

    Tiers:
      - `0.0x` Frozen: `vision.{patch_embed,pos_embed,blocks}`, `audio.encoder`, `talker` (if present).
      - `1.0x` Primary Reasoning Core: `engine.core.controller`, `engine.core.procedure`, `engine.memory`, `engine.alpha`.
      - `source_lr_scale` (`0.2x`): `engine.core.stem`, `engine.core.evidence_layers`, `vision.merger`,
        `audio.merger`, `reader_sweep1`, `reader_sweep2`.
      - `lexical_lr_scale` (`0.0x` default or `0.1x`): `engine.core.embed_tokens` (tied `lm_head`), `engine.core.final_norm`.
    """
    if lr <= 0.0 or source_lr_scale < 0.0 or lexical_lr_scale < 0.0:
        raise ValueError("invalid Phase 4 RLVR learning rate scales")

    omni.requires_grad_(False)
    if talker is not None:
        talker.requires_grad_(False)

    reasoning_modules = (
        omni.engine.core.controller,
        omni.engine.core.procedure,
        omni.engine.memory,
    )
    reasoning_params: list[nn.Parameter] = []
    seen_ids: set[int] = set()

    def _collect(params, target_list: list[nn.Parameter]) -> None:
        for p in params:
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                p.requires_grad_(True)
                target_list.append(p)

    for mod in reasoning_modules:
        _collect(mod.parameters(), reasoning_params)
    if isinstance(getattr(omni.engine, "alpha", None), nn.Parameter):
        _collect([omni.engine.alpha], reasoning_params)

    param_groups: list[dict[str, Any]] = [
        {"params": reasoning_params, "lr": lr, "group_name": "latent_reasoning_core"}
    ]

    if source_lr_scale > 0.0:
        source_params: list[nn.Parameter] = []
        for mod in (
            omni.engine.core.stem,
            omni.engine.core.evidence_layers,
            omni.vision.merger,
            omni.audio.merger,
            omni.reader_sweep1,
            omni.reader_sweep2,
        ):
            _collect(mod.parameters(), source_params)
        if source_params:
            param_groups.append(
                {
                    "params": source_params,
                    "lr": lr * source_lr_scale,
                    "group_name": "source_and_sensory_readers",
                }
            )

    if lexical_lr_scale > 0.0:
        lexical_params: list[nn.Parameter] = []
        for mod in (omni.engine.core.embed_tokens, omni.engine.core.final_norm):
            _collect(mod.parameters(), lexical_params)
        if lexical_params:
            param_groups.append(
                {
                    "params": lexical_params,
                    "lr": lr * lexical_lr_scale,
                    "group_name": "lexical_geometry",
                }
            )

    trainable = tuple(p for grp in param_groups for p in grp["params"])
    return param_groups, trainable

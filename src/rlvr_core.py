# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Retention-Safe Latent-CoT RLVR core math, WARP EMA/Slerp buffer, and parameter isolation.

Implements the four-pillar Phase 4 design (see `docs/training-pipeline.md` Sections 3.5–3.6):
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

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from src.core.blocks import _use_extended_triton
from src.omni_core import CE_SHARD_ROWS, HIDDEN, VOCAB, require_cuda
from src.omni_triton_kernels import triton_ce_bwd_inplace_vec, triton_ce_logprobs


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
    use_triton_lp = _use_extended_triton(hidden) and not torch.cuda.is_current_stream_capturing()
    if use_triton_lp:
        eff_rows = max(int(shard_rows), 1024)
        logits_buf = torch.empty((min(eff_rows, n_rows), VOCAB), dtype=hidden.dtype, device=hidden.device)
        w_t = weight.t()
        for start in range(0, n_rows, eff_rows):
            end = min(start + eff_rows, n_rows)
            logits_c = logits_buf[: end - start]
            torch.matmul(hidden[start:end], w_t, out=logits_c)
            logp_c, _ = triton_ce_logprobs(logits_c, targets[start:end])
            out[start:end].copy_(logp_c)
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
    token_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute token PPO/RLOO surrogate with a sampled non-negative KL penalty.

    The PPO ratio uses rollout behavior log-probabilities (`old_logprobs`). The
    Schulman k3 KL penalty uses `anchor_logprobs` as its reference policy; for
    current-policy samples its expectation estimates KL(current || anchor).
    Rollouts may be stale, so that sample estimate is approximate during PPO
    updates. Logits are processed in vocabulary chunks to bound memory.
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
    if token_weights is not None and token_weights.shape != (n_rows,):
        raise ValueError("token_weights must have shape [tokens]")
    if eps_low <= 0.0 or eps_high <= 0.0 or kl_beta < 0.0:
        raise ValueError("invalid RLOO clip or KL hyperparameters")

    old_lp = old_logprobs.detach().to(device=hidden.device, dtype=torch.float32)
    anc_lp = anchor_logprobs.detach().to(device=hidden.device, dtype=torch.float32)
    adv = token_advantages.detach().to(device=hidden.device, dtype=torch.float32)
    wt = (
        token_weights.detach().to(device=hidden.device, dtype=torch.float32)
        if token_weights is not None
        else None
    )
    inv_rows = 1.0 / float(n_rows)
    metrics_holder: dict[str, float] = {}

    def _chunk_surrogate(
        hc: torch.Tensor,
        wc: torch.Tensor,
        yc: torch.Tensor,
        old_c: torch.Tensor,
        anc_c: torch.Tensor,
        adv_c: torch.Tensor,
        wt_c: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = F.linear(hc, wc).float()
        logp = -F.cross_entropy(logits, yc, reduction="none")
        log_ratio = (logp - old_c).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
        unclipped = ratio * adv_c
        clipped = clipped_ratio * adv_c
        surr = -torch.minimum(unclipped, clipped)
        is_clipped = (clipped < unclipped).float()

        log_ref_ratio = (anc_c - logp).clamp(-20.0, 20.0)
        kl_tok = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0
        total_tok = surr + kl_beta * kl_tok
        if wt_c is not None:
            return (
                (total_tok * wt_c).sum(),
                (surr * wt_c).sum(),
                (kl_tok * wt_c).sum(),
                (is_clipped * wt_c).sum(),
            )
        return total_tok.sum(), surr.sum(), kl_tok.sum(), is_clipped.sum()

    if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad):
        use_triton_rloo = (
            _use_extended_triton(hidden) and not torch.cuda.is_current_stream_capturing()
        )
        if use_triton_rloo:
            eff_rows = max(int(shard_rows), 1024)
            norm = 1.0 if wt is not None else inv_rows

            class _TritonRLOOKL1PassFn(torch.autograd.Function):
                @staticmethod
                def forward(ctx, h_in: torch.Tensor, w_in: torch.Tensor):
                    need_h = bool(h_in.requires_grad)
                    need_w = bool(w_in.requires_grad)
                    grad_h = torch.empty_like(h_in) if need_h else None
                    grad_w = torch.zeros_like(w_in) if need_w else None
                    acc = torch.zeros((4,), dtype=torch.float32, device=h_in.device)
                    logits_buf = torch.empty(
                        (min(eff_rows, n_rows), VOCAB), dtype=h_in.dtype, device=h_in.device
                    )
                    w_t = w_in.t()
                    for start in range(0, n_rows, eff_rows):
                        end = min(start + eff_rows, n_rows)
                        cur = end - start
                        hc = h_in[start:end]
                        yc = targets[start:end]
                        logits_c = logits_buf[:cur]
                        with torch.no_grad():
                            torch.matmul(hc, w_t, out=logits_c)
                            logp_c, lse_c = triton_ce_logprobs(logits_c, yc)
                        old_c = old_lp[start:end]
                        anc_c = anc_lp[start:end]
                        adv_c = adv[start:end]
                        wt_c = wt[start:end] if wt is not None else None
                        with torch.enable_grad():
                            lp_var = logp_c.detach().requires_grad_(True)
                            log_ratio = (lp_var - old_c).clamp(-20.0, 20.0)
                            ratio = torch.exp(log_ratio)
                            clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
                            unclipped = ratio * adv_c
                            clipped = clipped_ratio * adv_c
                            surr = -torch.minimum(unclipped, clipped)
                            is_clipped = (clipped < unclipped).float()
                            log_ref_ratio = (anc_c - lp_var).clamp(-20.0, 20.0)
                            kl_tok = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0
                            total_tok = surr + kl_beta * kl_tok
                            if wt_c is not None:
                                t_s = (total_tok * wt_c).sum()
                                p_s = (surr * wt_c).sum()
                                k_s = (kl_tok * wt_c).sum()
                                c_s = (is_clipped * wt_c).sum()
                            else:
                                t_s = total_tok.sum()
                                p_s = surr.sum()
                                k_s = kl_tok.sum()
                                c_s = is_clipped.sum()
                            (d_lp,) = torch.autograd.grad(t_s, lp_var)
                        with torch.no_grad():
                            acc[0].add_(t_s.detach())
                            acc[1].add_(p_s.detach())
                            acc[2].add_(k_s.detach())
                            acc[3].add_(c_s.detach())
                            if need_h or need_w:
                                row_scales = (-d_lp.detach() * norm).contiguous()
                                dlogits = triton_ce_bwd_inplace_vec(
                                    logits_c, yc, lse_c, row_scales
                                )
                                if grad_h is not None:
                                    torch.matmul(dlogits, w_in, out=grad_h[start:end])
                                if grad_w is not None:
                                    grad_w.addmm_(dlogits.t(), hc)
                        del logp_c, lse_c, lp_var, d_lp
                    del logits_buf
                    ctx._grad_h = grad_h
                    ctx._grad_w = grad_w
                    _, pol_v, kl_v, clip_v = (acc * norm).tolist()
                    metrics_holder["policy_loss"] = float(pol_v)
                    metrics_holder["kl_div"] = float(kl_v)
                    metrics_holder["clip_frac"] = float(clip_v)
                    return acc[0] * norm

                @staticmethod
                @once_differentiable
                def backward(ctx, grad_out: torch.Tensor):
                    grad_h = ctx._grad_h
                    grad_w = ctx._grad_w
                    ctx._grad_h = None
                    ctx._grad_w = None
                    need_h = bool(ctx.needs_input_grad[0])
                    need_w = bool(ctx.needs_input_grad[1])
                    out_h = None
                    out_w = None
                    if need_h and grad_h is not None:
                        grad_h.mul_(grad_out.to(dtype=grad_h.dtype))
                        out_h = grad_h
                    if need_w and grad_w is not None:
                        grad_w.mul_(grad_out.to(dtype=grad_w.dtype))
                        out_w = grad_w
                    return out_h, out_w

            loss = _TritonRLOOKL1PassFn.apply(hidden, weight)
            return loss, metrics_holder

        class _ChunkedRLOOKLFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, h_in: torch.Tensor, w_in: torch.Tensor):
                ctx.save_for_backward(h_in, w_in)
                acc = torch.zeros((4,), dtype=torch.float32, device=h_in.device)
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
                            wt[start:end] if wt is not None else None,
                        )
                        acc[0].add_(t_s)
                        acc[1].add_(p_s)
                        acc[2].add_(k_s)
                        acc[3].add_(c_s)
                norm = 1.0 if wt is not None else inv_rows
                _, pol_v, kl_v, clip_v = (acc * norm).tolist()
                metrics_holder["policy_loss"] = float(pol_v)
                metrics_holder["kl_div"] = float(kl_v)
                metrics_holder["clip_frac"] = float(clip_v)
                return acc[0] * norm

            @staticmethod
            @once_differentiable
            def backward(ctx, grad_out: torch.Tensor):
                h_in, w_in = ctx.saved_tensors
                dev_ctx = torch.cuda.device(h_in.device) if h_in.is_cuda else nullcontext()
                with dev_ctx:
                    need_h = bool(ctx.needs_input_grad[0])
                    need_w = bool(ctx.needs_input_grad[1])
                    grad_h = torch.empty_like(h_in) if need_h else None
                    grad_w = torch.zeros_like(w_in) if need_w else None
                    scale = grad_out.float() if wt is not None else (grad_out.float() * inv_rows)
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
                                wt[start:end] if wt is not None else None,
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

    if (
        not torch.is_grad_enabled()
        and _use_extended_triton(hidden)
        and not torch.cuda.is_current_stream_capturing()
    ):
        eff_rows = max(int(shard_rows), 1024)
        logits_buf = torch.empty(
            (min(eff_rows, n_rows), VOCAB), dtype=hidden.dtype, device=hidden.device
        )
        w_t = weight.t()
        acc_eval = torch.zeros((4,), dtype=torch.float32, device=hidden.device)
        for start in range(0, n_rows, eff_rows):
            end = min(start + eff_rows, n_rows)
            logits_c = logits_buf[: end - start]
            torch.matmul(hidden[start:end], w_t, out=logits_c)
            logp, _ = triton_ce_logprobs(logits_c, targets[start:end])
            log_ratio = (logp - old_lp[start:end]).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)
            clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
            adv_c = adv[start:end]
            unclipped = ratio * adv_c
            clipped = clipped_ratio * adv_c
            surr = -torch.minimum(unclipped, clipped)
            is_clipped = (clipped < unclipped).float()
            log_ref_ratio = (anc_lp[start:end] - logp).clamp(-20.0, 20.0)
            kl_tok = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0
            total_tok = surr + kl_beta * kl_tok
            if wt is not None:
                wt_c = wt[start:end]
                acc_eval[0].add_((total_tok * wt_c).sum())
                acc_eval[1].add_((surr * wt_c).sum())
                acc_eval[2].add_((kl_tok * wt_c).sum())
                acc_eval[3].add_((is_clipped * wt_c).sum())
            else:
                acc_eval[0].add_(total_tok.sum())
                acc_eval[1].add_(surr.sum())
                acc_eval[2].add_(kl_tok.sum())
                acc_eval[3].add_(is_clipped.sum())
        norm = 1.0 if wt is not None else inv_rows
        _, pol_v, kl_v, clip_v = (acc_eval * norm).tolist()
        return acc_eval[0] * norm, {
            "policy_loss": float(pol_v),
            "kl_div": float(kl_v),
            "clip_frac": float(clip_v),
        }

    tot_parts: list[torch.Tensor] = []
    acc_eval = torch.zeros((3,), dtype=torch.float32, device=hidden.device)
    for start in range(0, n_rows, shard_rows):
        end = min(start + shard_rows, n_rows)
        t_s, p_s, k_s, c_s = _chunk_surrogate(
            hidden[start:end],
            weight,
            targets[start:end],
            old_lp[start:end],
            anc_lp[start:end],
            adv[start:end],
            wt[start:end] if wt is not None else None,
        )
        tot_parts.append(t_s)
        acc_eval[0].add_(p_s.detach())
        acc_eval[1].add_(k_s.detach())
        acc_eval[2].add_(c_s.detach())
    norm = 1.0 if wt is not None else inv_rows
    pol_v, kl_v, clip_v = (acc_eval * norm).tolist()
    return torch.stack(tot_parts).sum() * norm, {
        "policy_loss": float(pol_v),
        "kl_div": float(kl_v),
        "clip_frac": float(clip_v),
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


def _slerp_into_cuda_tiled(
    dst_cpu: torch.Tensor,
    v0_cpu: torch.Tensor,
    v1_cpu: torch.Tensor,
    t: float,
    device: torch.device,
    *,
    dot_threshold: float = 0.9995,
    tile_elems: int = 16_777_216,
) -> None:
    """Compute exact FP32 Slerp on CUDA in bounded VRAM tiles and write into `dst_cpu`."""
    if not (0.0 <= t <= 1.0):
        raise ValueError("slerp interpolation factor t must be in [0.0, 1.0]")
    if t == 0.0:
        dst_cpu.copy_(v0_cpu)
        return
    if t == 1.0:
        dst_cpu.copy_(v1_cpu)
        return

    flat0 = v0_cpu.reshape(-1)
    flat1 = v1_cpu.reshape(-1)
    flat_dst = dst_cpu.reshape(-1)
    n = flat0.numel()
    if n == 0:
        return

    if n <= tile_elems:
        a = flat0.to(device=device, dtype=torch.float32)
        b = flat1.to(device=device, dtype=torch.float32)
        stats = torch.empty((3,), dtype=torch.float32, device=device)
        stats[0] = torch.dot(a, a)
        stats[1] = torch.dot(b, b)
        stats[2] = torch.dot(a, b)
        sq_a, sq_b, ab = stats.cpu().tolist()
        norm_a = math.sqrt(max(sq_a, 0.0))
        norm_b = math.sqrt(max(sq_b, 0.0))
        if norm_a < 1e-12 or norm_b < 1e-12:
            out = torch.lerp(a, b, t).to(dtype=dst_cpu.dtype)
        else:
            dot = max(-1.0, min(1.0, ab / (norm_a * norm_b)))
            if abs(dot) > dot_threshold:
                out = torch.lerp(a, b, t).to(dtype=dst_cpu.dtype)
            else:
                theta_0 = math.acos(dot)
                sin_theta_0 = math.sin(theta_0)
                if abs(sin_theta_0) < 1e-8:
                    out = torch.lerp(a, b, t).to(dtype=dst_cpu.dtype)
                else:
                    c0 = (math.sin((1.0 - t) * theta_0) / sin_theta_0) / norm_a
                    c1 = (math.sin(t * theta_0) / sin_theta_0) / norm_b
                    direction = a.mul(c0).add_(b, alpha=c1)
                    target_norm = (1.0 - t) * norm_a + t * norm_b
                    dir_norm = torch.linalg.vector_norm(direction).clamp_min(1e-12)
                    out = direction.mul_(target_norm / dir_norm).to(dtype=dst_cpu.dtype)
        flat_dst.copy_(out, non_blocking=False)
        return

    acc = torch.zeros((3,), dtype=torch.float64, device=device)
    for start in range(0, n, tile_elems):
        end = min(start + tile_elems, n)
        a_c = flat0[start:end].to(device=device, dtype=torch.float32)
        b_c = flat1[start:end].to(device=device, dtype=torch.float32)
        acc[0].add_(torch.dot(a_c, a_c).double())
        acc[1].add_(torch.dot(b_c, b_c).double())
        acc[2].add_(torch.dot(a_c, b_c).double())
    sq_a, sq_b, ab = acc.cpu().tolist()
    norm_a = math.sqrt(max(sq_a, 0.0))
    norm_b = math.sqrt(max(sq_b, 0.0))
    use_lerp = norm_a < 1e-12 or norm_b < 1e-12
    c0 = 1.0 - t
    c1 = t
    if not use_lerp:
        dot = max(-1.0, min(1.0, ab / (norm_a * norm_b)))
        if abs(dot) > dot_threshold:
            use_lerp = True
        else:
            theta_0 = math.acos(dot)
            sin_theta_0 = math.sin(theta_0)
            if abs(sin_theta_0) < 1e-8:
                use_lerp = True
            else:
                c0 = (math.sin((1.0 - t) * theta_0) / sin_theta_0) / norm_a
                c1 = (math.sin(t * theta_0) / sin_theta_0) / norm_b

    if use_lerp:
        for start in range(0, n, tile_elems):
            end = min(start + tile_elems, n)
            a_c = flat0[start:end].to(device=device, dtype=torch.float32)
            b_c = flat1[start:end].to(device=device, dtype=torch.float32)
            flat_dst[start:end].copy_(torch.lerp(a_c, b_c, t).to(dtype=dst_cpu.dtype))
        return

    dir_sq = torch.zeros((), dtype=torch.float64, device=device)
    for start in range(0, n, tile_elems):
        end = min(start + tile_elems, n)
        a_c = flat0[start:end].to(device=device, dtype=torch.float32)
        b_c = flat1[start:end].to(device=device, dtype=torch.float32)
        d_c = a_c.mul(c0).add_(b_c, alpha=c1)
        dir_sq.add_(torch.dot(d_c, d_c).double())
    dir_norm = max(math.sqrt(max(float(dir_sq.cpu().item()), 0.0)), 1e-12)
    scale = ((1.0 - t) * norm_a + t * norm_b) / dir_norm
    s0 = c0 * scale
    s1 = c1 * scale
    for start in range(0, n, tile_elems):
        end = min(start + tile_elems, n)
        a_c = flat0[start:end].to(device=device, dtype=torch.float32)
        b_c = flat1[start:end].to(device=device, dtype=torch.float32)
        out_c = a_c.mul(s0).add_(b_c, alpha=s1).to(dtype=dst_cpu.dtype)
        flat_dst[start:end].copy_(out_c)


class HostWARPAnchorBuffer:
    """Zero-GPU-VRAM host shadow buffer holding `theta_init`, `theta_ema`, and `theta_anchor`.

    Backed by contiguous per-dtype 1D pinned host slabs so GPU<->host DMA swaps enqueue
    on the active CUDA stream without intermediate host stalls and host FP32 EMA updates
    run as cache-tiled SIMD slab operations rather than hundreds of Python tensor allocations.
    """

    _EMA_TILE_ELEMS = 16_777_216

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
        self._ema_staging: dict[str, torch.Tensor] = {}
        self._ema_slabs: list[tuple[torch.dtype, torch.Tensor, torch.Tensor]] = []
        self._ema_executor: ThreadPoolExecutor | None = None
        self._ema_future: Future[None] | None = None
        self._cuda_device: torch.device | None = None

        seen_ptrs: set[int] = set()
        by_dtype: dict[torch.dtype, list[tuple[str, nn.Parameter]]] = {}
        has_cuda = False
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                ptr = param.data_ptr()
                if ptr in seen_ptrs:
                    continue
                seen_ptrs.add(ptr)
                self.param_names.append(name)
                by_dtype.setdefault(param.dtype, []).append((name, param))
                if param.device.type == "cuda":
                    has_cuda = True
                    if self._cuda_device is None:
                        self._cuda_device = param.device

            use_pin = bool(pin_memory and has_cuda)
            if has_cuda:
                self._ema_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="warp-ema")
            for dt, items in by_dtype.items():
                total_elems = sum(p.numel() for _, p in items)
                # Keep cold `theta_init` in pageable host RAM; reuse `scratch_slab` for async EMA
                # staging (`wait_ema()` serializes access before `swap_in_anchor`), saving ~1.6 GiB RAM.
                init_slab = torch.empty((total_elems,), dtype=dt, device="cpu", pin_memory=False)
                anchor_slab = torch.empty((total_elems,), dtype=dt, device="cpu", pin_memory=use_pin)
                scratch_slab = torch.empty((total_elems,), dtype=dt, device="cpu", pin_memory=use_pin)
                staging_slab = scratch_slab
                # Keep EMA shadow weights in FP32 so 1e-6 RL updates do not underflow in BF16.
                ema_slab = torch.empty((total_elems,), dtype=torch.float32, device="cpu")
                offset = 0
                for name, param in items:
                    n_el = param.numel()
                    shape = tuple(param.shape)
                    init_view = init_slab[offset : offset + n_el].view(shape)
                    anchor_view = anchor_slab[offset : offset + n_el].view(shape)
                    scratch_view = scratch_slab[offset : offset + n_el].view(shape)
                    staging_view = staging_slab[offset : offset + n_el].view(shape)
                    ema_view = ema_slab[offset : offset + n_el].view(shape)
                    anchor_view.copy_(param.detach(), non_blocking=use_pin)
                    self.init_weights[name] = init_view
                    self.anchor_weights[name] = anchor_view
                    self._swap_scratch[name] = scratch_view
                    self._ema_staging[name] = staging_view
                    self.ema_weights[name] = ema_view
                    offset += n_el
                self._ema_slabs.append((dt, staging_slab, ema_slab))

            if use_pin and torch.cuda.is_available():
                torch.cuda.synchronize()
            for dt, items in by_dtype.items():
                # Copy initialized anchor values directly into init, scratch, and FP32 EMA slabs.
                for name, _ in items:
                    anc_v = self.anchor_weights[name]
                    self.init_weights[name].copy_(anc_v)
                    self._swap_scratch[name].copy_(anc_v)
                    self.ema_weights[name].copy_(anc_v)

    def wait_ema(self) -> None:
        """Wait for any in-flight asynchronous host EMA slab update to finish."""
        fut = self._ema_future
        if fut is not None:
            self._ema_future = None
            fut.result()

    def close(self) -> None:
        self.wait_ema()
        if self._ema_executor is not None:
            self._ema_executor.shutdown(wait=True)
            self._ema_executor = None

    def _run_ema_slabs(self, ready_event: Any | None = None) -> None:
        if ready_event is not None:
            ready_event.synchronize()
        mu = self.ema_decay
        one_minus_mu = 1.0 - mu
        tile = self._EMA_TILE_ELEMS
        with torch.no_grad():
            for dt, staging_slab, ema_slab in self._ema_slabs:
                ema_slab.mul_(mu)
                if dt == torch.float32:
                    ema_slab.add_(staging_slab, alpha=one_minus_mu)
                else:
                    n_total = staging_slab.numel()
                    for start in range(0, n_total, tile):
                        end = min(start + tile, n_total)
                        ema_slab[start:end].add_(
                            staging_slab[start:end].float(), alpha=one_minus_mu
                        )

    @torch.no_grad()
    def update_ema(self, model: nn.Module, *, async_cpu: bool = True) -> None:
        """Update host EMA shadow weights `theta_ema <- mu * theta_ema + (1 - mu) * theta`.

        When `async_cpu=True` on CUDA, enqueues non-blocking GPU->pinned-host DMA copies and
        runs the FP32 CPU slab EMA on a background thread overlapped with the next GPU rollout.
        """
        self.wait_ema()
        param_map = dict(model.named_parameters())
        need_sync = False
        for name in self.param_names:
            p = param_map[name].detach()
            if p.device.type == "cuda":
                self._ema_staging[name].copy_(p, non_blocking=True)
                need_sync = True
            else:
                self._ema_staging[name].copy_(p)
        if need_sync and async_cpu and self._ema_executor is not None and torch.cuda.is_available():
            ev = torch.cuda.Event()
            ev.record()
            self._ema_future = self._ema_executor.submit(self._run_ema_slabs, ev)
            return
        if need_sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        self._run_ema_slabs(None)

    @torch.no_grad()
    def refresh_slerp_anchor(self, alpha: float | None = None) -> None:
        """Refresh `theta_anchor <- slerp(theta_init, theta_ema, alpha)` using GPU tiles when available."""
        self.wait_ema()
        t = self.slerp_alpha if alpha is None else float(alpha)
        dev = self._cuda_device if (self._cuda_device is not None and torch.cuda.is_available()) else None
        for name in self.param_names:
            w_init = self.init_weights[name]
            w_ema = self.ema_weights[name]
            if dev is not None:
                _slerp_into_cuda_tiled(self.anchor_weights[name], w_init, w_ema, t, dev)
            else:
                self.anchor_weights[name].copy_(slerp_tensor(w_init, w_ema, t))

    @torch.no_grad()
    def swap_in_anchor(self, model: nn.Module) -> None:
        """Save live policy weights to pinned host scratch and stream `theta_anchor` onto GPU."""
        self.wait_ema()
        param_map = dict(model.named_parameters())
        for name in self.param_names:
            p = param_map[name]
            is_cuda = p.device.type == "cuda"
            self._swap_scratch[name].copy_(p.detach(), non_blocking=is_cuda)
            p.copy_(self.anchor_weights[name], non_blocking=is_cuda)

    @torch.no_grad()
    def restore_live_policy(self, model: nn.Module) -> None:
        """Restore live policy weights from pinned host scratch after Beat B anchor forward."""
        param_map = dict(model.named_parameters())
        for name in self.param_names:
            p = param_map[name]
            p.copy_(self._swap_scratch[name], non_blocking=(p.device.type == "cuda"))

    @torch.no_grad()
    def apply_final_pareto_slerp(self, model: nn.Module, alpha: float = 0.75) -> None:
        """Write Pareto-optimal `slerp(theta_init, theta_ema, alpha)` into `model` at end of RL."""
        self.wait_ema()
        param_map = dict(model.named_parameters())
        dev = self._cuda_device if (self._cuda_device is not None and torch.cuda.is_available()) else None
        for name in self.param_names:
            p = param_map[name]
            if dev is not None:
                _slerp_into_cuda_tiled(self._swap_scratch[name], self.init_weights[name], self.ema_weights[name], alpha, dev)
                p.copy_(self._swap_scratch[name], non_blocking=(p.device.type == "cuda"))
            else:
                blended = slerp_tensor(self.init_weights[name], self.ema_weights[name], alpha)
                p.copy_(blended.to(device=p.device))
        if dev is not None:
            torch.cuda.synchronize(dev)

    def state_dict_tensors(self) -> dict[str, torch.Tensor]:
        """Export `init`, `ema`, and `anchor` weight buffers for atomic safetensors persistence."""
        self.wait_ema()
        out: dict[str, torch.Tensor] = {}
        for name in self.param_names:
            out[f"init.{name}"] = self.init_weights[name].detach().to(device="cpu").contiguous()
            out[f"ema.{name}"] = self.ema_weights[name].detach().to(device="cpu").contiguous()
            out[f"anchor.{name}"] = self.anchor_weights[name].detach().to(device="cpu").contiguous()
        return out

    @torch.no_grad()
    def load_state_dict_tensors(self, tensors: dict[str, torch.Tensor]) -> None:
        """Restore `init`, `ema`, and `anchor` weight buffers from safetensors."""
        self.wait_ema()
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
                allowed_dtypes = (
                    (dst.dtype, self.init_weights[name].dtype)
                    if prefix == "ema"
                    else (dst.dtype,)
                )
                if tuple(src.shape) != tuple(dst.shape) or src.dtype not in allowed_dtypes:
                    raise ValueError(f"WARP tensor shape/dtype mismatch on {key}")
                dst.copy_(src)


def configure_phase4_rlvr_parameters(
    omni: Any,
    talker: Any | None = None,
    *,
    lr: float = 2e-6,
    source_lr_scale: float = 0.2,
    lexical_lr_scale: float = 0.0,
    moe_lr_scale: float = 1.0,
) -> tuple[list[dict[str, Any]], tuple[nn.Parameter, ...]]:
    """Enforce Pillar 4 Latent-CoT Workspace Parameter Isolation (`docs/training-pipeline.md`, Section 3.5).

    Tiers:
      - `0.0x` Frozen: `vision.{patch_embed,pos_embed,blocks}`, `audio.encoder`, `talker` (if present).
      - `1.0x` Primary Reasoning Core: `engine.core.controller`, `engine.core.procedure`, `engine.memory`, `engine.alpha`.
      - `moe_lr_scale` (`1.0x` default): `engine.sweep2_moe` (when Stage 2C `SubstepSwiGLUMoEBank` is attached).
      - `source_lr_scale` (`0.2x`): `engine.core.stem`, `engine.core.evidence_layers`, `vision.merger`,
        `audio.merger`, `reader_sweep1`, `reader_sweep2`.
      - `lexical_lr_scale` (`0.0x` default or `0.1x`): `engine.core.embed_tokens` (tied `lm_head`), `engine.core.final_norm`.
    """
    if lr <= 0.0 or source_lr_scale < 0.0 or lexical_lr_scale < 0.0 or moe_lr_scale < 0.0:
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

    sweep2_moe = getattr(omni.engine, "sweep2_moe", None)
    if sweep2_moe is not None and moe_lr_scale > 0.0:
        moe_params: list[nn.Parameter] = []
        _collect(sweep2_moe.parameters(), moe_params)
        if moe_params:
            param_groups.append(
                {
                    "params": moe_params,
                    "lr": lr * moe_lr_scale,
                    "group_name": "sweep2_moe",
                }
            )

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

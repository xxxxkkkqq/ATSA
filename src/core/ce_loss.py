# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Sweep 2 varlen causal span scheduling and SM120 Triton sharded cross-entropy."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
from src.core.blocks import (
    CE_SHARD_ROWS,
    HIDDEN,
    SWEEP2_COALESCE_GAP,
    VOCAB,
    PackedBatch,
    _cfg,
    _use_extended_triton,
    require_cuda,
)
from src.omni_triton_kernels import (
    triton_ce_bwd_inplace,
    triton_ce_fwd,
    triton_ce_fwd_bwd_inplace,
    triton_ce_logprobs,
)
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint


def token_weighted_micro_scales(target_counts: Sequence[int]) -> list[float]:
    """Scale microbatch means to a single mean over all supervised tokens."""
    counts = [max(0, int(n)) for n in target_counts]
    total = sum(counts)
    return [n / total if total else 0.0 for n in counts]


@dataclass(frozen=True)
class Sweep2Schedule:
    active_indices: torch.Tensor  # [M] int64 into packed [N]
    loss_subindices: torch.Tensor  # [T_sup] int64 into [M]
    spans: tuple[tuple[int, int, int], ...]  # (ep_start, rel_a, rel_b)
    cu_q: torch.Tensor  # [S + 1] int32
    cu_k: torch.Tensor  # [S + 1] int32
    max_q: int
    max_k: int
    k_is_full_archive: bool = False


def build_sweep2_schedule(
    packed: PackedBatch,
    target_mask: torch.Tensor,
    coalesce_gap: int = int(_cfg("SWEEP2_COALESCE_GAP", SWEEP2_COALESCE_GAP)),
    *,
    target_mask_cpu: np.ndarray | None = None,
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
    cu = packed._host_offsets()
    if target_mask_cpu is not None and int(target_mask_cpu.size) == int(target_mask.shape[0]):
        mask_np = np.asarray(target_mask_cpu, dtype=np.bool_)
    else:
        mask_np = target_mask.detach().cpu().numpy()

    spans: list[tuple[int, int, int]] = []
    active_parts: list[np.ndarray] = []
    loss_parts: list[np.ndarray] = []
    offset_m = 0

    for ep in range(len(cu) - 1):
        ep_start, ep_end = cu[ep], cu[ep + 1]
        rel_targets = np.flatnonzero(mask_np[ep_start:ep_end])
        if rel_targets.size == 0:
            continue
        if rel_targets.size == 1:
            a = int(rel_targets[0])
            b = a + 1
            spans.append((ep_start, a, b))
            active_parts.append(np.asarray([ep_start + a], dtype=np.int64))
            loss_parts.append(np.asarray([offset_m], dtype=np.int64))
            offset_m += 1
            continue
        split_at = np.flatnonzero((rel_targets[1:] - rel_targets[:-1]) > coalesce_gap) + 1
        seg_starts = np.concatenate(([0], split_at))
        seg_ends = np.concatenate((split_at, [rel_targets.size]))
        for s_i, e_i in zip(seg_starts.tolist(), seg_ends.tolist(), strict=True):
            sub_t = rel_targets[s_i:e_i]
            a = int(sub_t[0])
            b = int(sub_t[-1]) + 1
            spans.append((ep_start, a, b))
            active_parts.append(np.arange(ep_start + a, ep_start + b, dtype=np.int64))
            loss_parts.append(sub_t.astype(np.int64, copy=False) + (offset_m - a))
            offset_m += b - a

    cu_q_list, cu_k_list = [0], [0]
    max_q, max_k = 0, 0
    for _, a, b in spans:
        lq, lk = b - a, b
        cu_q_list.append(cu_q_list[-1] + lq)
        cu_k_list.append(cu_k_list[-1] + lk)
        if lq > max_q:
            max_q = lq
        if lk > max_k:
            max_k = lk

    total_n = cu[-1] if cu else 0
    k_full = bool(spans) and spans[0][0] == 0 and (spans[-1][0] + spans[-1][2] == total_n)
    if k_full:
        for s_idx in range(len(spans) - 1):
            if spans[s_idx][0] + spans[s_idx][2] != spans[s_idx + 1][0]:
                k_full = False
                break

    active_np = np.concatenate(active_parts) if active_parts else np.empty(0, dtype=np.int64)
    loss_np = np.concatenate(loss_parts) if loss_parts else np.empty(0, dtype=np.int64)
    return Sweep2Schedule(
        active_indices=torch.from_numpy(active_np).to(device=device, non_blocking=True),
        loss_subindices=torch.from_numpy(loss_np).to(device=device, non_blocking=True),
        spans=tuple(spans),
        cu_q=torch.tensor(cu_q_list, dtype=torch.int32, device=device),
        cu_k=torch.tensor(cu_k_list, dtype=torch.int32, device=device),
        max_q=max_q,
        max_k=max_k,
        k_is_full_archive=k_full,
    )


class _TritonShardedCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        w_in: torch.Tensor,
        targets: torch.Tensor,
        effective_rows: int,
        holder: dict[str, int],
        compute_accuracy: bool = True,
    ):
        n_rows = int(h_in.shape[0])
        lse_all = torch.empty((n_rows,), dtype=torch.float32, device=h_in.device)
        total_loss = torch.zeros((), dtype=torch.float32, device=h_in.device)
        total_corr = torch.zeros((), dtype=torch.int64, device=h_in.device) if compute_accuracy else None
        buf_rows = min(effective_rows, n_rows)
        logits_buf = torch.empty((buf_rows, w_in.shape[0]), dtype=h_in.dtype, device=h_in.device)
        w_t = w_in.t()
        with torch.no_grad():
            for start in range(0, n_rows, effective_rows):
                end = min(start + effective_rows, n_rows)
                cur = end - start
                logits = logits_buf[:cur]
                torch.matmul(h_in[start:end], w_t, out=logits)
                if compute_accuracy:
                    lsum, csum, lse_c = triton_ce_fwd(logits, targets[start:end])
                    lse_all[start:end].copy_(lse_c)
                    total_loss.add_(lsum)
                    assert total_corr is not None
                    total_corr.add_(csum)
                else:
                    logp_c, lse_c = triton_ce_logprobs(logits, targets[start:end])
                    lse_all[start:end].copy_(lse_c)
                    total_loss.sub_(logp_c.sum())
                del lse_c
        del logits_buf
        ctx.effective_rows = effective_rows
        ctx.save_for_backward(h_in, w_in, lse_all, targets)
        holder["correct"] = int(total_corr.item()) if total_corr is not None else 0
        return total_loss / n_rows

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        h_in, w_in, lse_all, targets = ctx.saved_tensors
        effective_rows: int = ctx.effective_rows
        n_rows = int(h_in.shape[0])
        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        grad_h = torch.empty_like(h_in) if need_h else None
        grad_w = torch.zeros_like(w_in) if need_w else None
        scale = (grad_out.float() / n_rows).contiguous()
        buf_rows = min(effective_rows, n_rows)
        logits_buf = torch.empty((buf_rows, w_in.shape[0]), dtype=h_in.dtype, device=h_in.device)
        w_t = w_in.t()
        for start in range(0, n_rows, effective_rows):
            end = min(start + effective_rows, n_rows)
            cur = end - start
            hc = h_in[start:end]
            logits = logits_buf[:cur]
            torch.matmul(hc, w_t, out=logits)
            dlogits = triton_ce_bwd_inplace(
                logits, targets[start:end], lse_all[start:end], scale
            )
            if grad_h is not None:
                torch.matmul(dlogits, w_in, out=grad_h[start:end])
            if grad_w is not None:
                grad_w.addmm_(dlogits.t(), hc)
        del logits_buf
        return grad_h, grad_w, None, None, None, None


class _TritonShardedCE1PassFn(torch.autograd.Function):
    """Single-pass Liger-style sharded tied CE eliminating backward lm_head logit recomputation."""

    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        w_in: torch.Tensor,
        targets: torch.Tensor,
        effective_rows: int,
        holder: dict[str, int],
        compute_accuracy: bool = True,
    ):
        n_rows = int(h_in.shape[0])
        need_h = bool(h_in.requires_grad)
        need_w = bool(w_in.requires_grad)
        grad_h = torch.empty_like(h_in) if need_h else None
        grad_w = torch.zeros_like(w_in) if need_w else None
        total_loss = torch.zeros((), dtype=torch.float32, device=h_in.device)
        total_corr = torch.zeros((), dtype=torch.int64, device=h_in.device) if compute_accuracy else None
        inv_n = 1.0 / float(n_rows)
        scale_unit = (
            torch.full((), inv_n, dtype=torch.float32, device=h_in.device)
            if compute_accuracy
            else None
        )
        buf_rows = min(effective_rows, n_rows)
        logits_buf = torch.empty((buf_rows, w_in.shape[0]), dtype=h_in.dtype, device=h_in.device)
        losses_buf = (
            torch.empty((buf_rows,), dtype=torch.float32, device=h_in.device)
            if not compute_accuracy
            else None
        )
        w_t = w_in.t()
        with torch.no_grad():
            for start in range(0, n_rows, effective_rows):
                end = min(start + effective_rows, n_rows)
                cur = end - start
                hc = h_in[start:end]
                yc = targets[start:end]
                logits_c = logits_buf[:cur]
                torch.matmul(hc, w_t, out=logits_c)
                if not compute_accuracy and (need_h or need_w):
                    lsum = triton_ce_fwd_bwd_inplace(logits_c, yc, inv_n, losses_buf=losses_buf)
                    total_loss.add_(lsum)
                    if grad_h is not None:
                        torch.matmul(logits_c, w_in, out=grad_h[start:end])
                    if grad_w is not None:
                        grad_w.addmm_(logits_c.t(), hc)
                else:
                    lsum, csum, lse_c = triton_ce_fwd(logits_c, yc)
                    total_loss.add_(lsum)
                    if total_corr is not None:
                        total_corr.add_(csum)
                    if need_h or need_w:
                        assert scale_unit is not None
                        dlogits = triton_ce_bwd_inplace(logits_c, yc, lse_c, scale_unit)
                        if grad_h is not None:
                            torch.matmul(dlogits, w_in, out=grad_h[start:end])
                        if grad_w is not None:
                            grad_w.addmm_(dlogits.t(), hc)
                    del lse_c
        del logits_buf, losses_buf
        ctx._grad_h = grad_h
        ctx._grad_w = grad_w
        holder["correct"] = int(total_corr.item()) if total_corr is not None else 0
        return total_loss / n_rows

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
        return out_h, out_w, None, None, None, None


class _ChunkedShardedCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        w_in: torch.Tensor,
        targets: torch.Tensor,
        shard_rows: int,
        holder: dict[str, int],
    ):
        n_rows = int(h_in.shape[0])
        ctx.shard_rows = shard_rows
        ctx.save_for_backward(h_in, w_in, targets)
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
        h_in, w_in, targets = ctx.saved_tensors
        dev_ctx = torch.cuda.device(h_in.device) if h_in.is_cuda else nullcontext()
        with dev_ctx:
            shard_rows: int = ctx.shard_rows
            n_rows = int(h_in.shape[0])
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
            return grad_h, grad_w, None, None, None


def sharded_tied_ce_loss(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    shard_rows: int | None = None,
    *,
    force_two_pass: bool = False,
    compute_accuracy: bool = True,
    validate_targets: bool = True,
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
    explicit_shard = shard_rows is not None
    if shard_rows is None:
        shard_rows = _cfg("CE_SHARD_ROWS", CE_SHARD_ROWS)
    if type(shard_rows) is not int or shard_rows < 1:
        raise ValueError("vocabulary head shard size must be positive")
    if hidden.shape[0] == 0:
        return hidden.sum() * 0.0, 0
    if validate_targets and bool(((targets < 0) | (targets >= VOCAB)).any()):
        raise ValueError("target token ID is outside the native vocabulary")
    n_rows = hidden.shape[0]
    if explicit_shard:
        effective_rows = min(shard_rows, 2048) if (force_two_pass or n_rows > 8192) else max(shard_rows, 1024)
    elif force_two_pass or n_rows > 8192:
        effective_rows = min(shard_rows, 1024)
    else:
        effective_rows = max(shard_rows, 1024)
    use_checkpoint = torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad)
    use_triton_ce = hidden.is_cuda and not torch.cuda.is_current_stream_capturing()
    if use_triton_ce and use_checkpoint:
        holder_fast: dict[str, int] = {}
        # Use 1-pass Liger-style Triton CE whenever embed_tokens.weight.grad is not already
        # allocated (zero extra 485 MiB grad_w duplicate; logits_buf is freed before forward returns).
        if (
            (not force_two_pass)
            and (weight.grad is None)
            and _use_extended_triton(hidden)
        ):
            loss_fast = _TritonShardedCE1PassFn.apply(
                hidden, weight, targets, effective_rows, holder_fast, compute_accuracy
            )
        else:
            loss_fast = _TritonShardedCEFn.apply(
                hidden, weight, targets, effective_rows, holder_fast, compute_accuracy
            )
        return loss_fast, holder_fast["correct"]

    if not torch.is_grad_enabled() and use_triton_ce:
        total_loss = torch.zeros((), dtype=torch.float32, device=hidden.device)
        total_corr = torch.zeros((), dtype=torch.int64, device=hidden.device)
        for start in range(0, n_rows, effective_rows):
            end = min(start + effective_rows, n_rows)
            logits = F.linear(hidden[start:end], weight)
            lsum, csum, _ = triton_ce_fwd(logits, targets[start:end])
            total_loss.add_(lsum)
            total_corr.add_(csum)
            del logits
        return total_loss / n_rows, int(total_corr.item())

    shard_rows = effective_rows
    correct = 0
    if use_checkpoint and hidden.shape[0] > shard_rows:
        holder: dict[str, int] = {}
        loss_out = _ChunkedShardedCEFn.apply(hidden, weight, targets, shard_rows, holder)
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

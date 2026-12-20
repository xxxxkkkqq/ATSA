# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Segmented FP32 prefix memory, single-root Controller (348-tensor compatible), and CoreBackbone."""

from __future__ import annotations

import math

from src.core.blocks import (
    EVIDENCE,
    HIDDEN,
    PROCEDURE,
    ROPE_DIM,
    ROPE_THETA,
    SLOTS,
    STEM,
    VOCAB,
    DonorBlock,
    DonorNorm,
    GatedNorm,
    _ctrl_mix_heads_eager,
    _ctrl_update_goals_root,
    _ctrl_update_goals_root_eager,
    _ctrl_write_scratch,
    _ctrl_write_scratch_eager,
    _local_gqa_nomask_eager,
    _use_extended_triton,
    normalize_fp32,
    rms,
)
from src.omni_triton_kernels import (
    triton_local_gqa_4slot,
    triton_local_gqa_varslot,
    triton_memory_prefix_chunk_bwd,
    triton_memory_prefix_chunk_fwd,
    triton_mix_gate_256,
)
import torch
from torch import nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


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
        use_triton_mem = _use_extended_triton(beta) and beta.shape[1] == SLOTS
        d_dim = int(payload.shape[1])
        if scan_chunk_size is not None and scan_chunk_size > 0 and n > scan_chunk_size:
            prefix = payload.new_empty((n, SLOTS, d_dim))
            carry = payload.new_zeros((SLOTS, d_dim))
            starts = list(range(0, n, scan_chunk_size))
            chunk_carries = payload.new_empty((len(starts), SLOTS, d_dim))
            for c_idx, start in enumerate(starts):
                end = min(start + scan_chunk_size, n)
                chunk_carries[c_idx].copy_(carry)
                if use_triton_mem:
                    _, carry = triton_memory_prefix_chunk_fwd(
                        beta[start:end],
                        payload[start:end],
                        is_start[start:end],
                        carry,
                        prefix_out=prefix[start:end],
                    )
                    continue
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
            if use_triton_mem:
                prefix, _ = triton_memory_prefix_chunk_fwd(
                    beta, payload, is_start, payload.new_zeros((SLOTS, d_dim))
                )
            else:
                a = torch.where(is_start[:, None, None], 0.0, 1.0 - beta[..., None])
                b = beta[..., None] * payload[:, None, :]
                states = _segmented_affine_scan(a, b, reverse=False, chunk_size=None)
                shifted = torch.cat((states.new_zeros((1, SLOTS, d_dim)), states[:-1]), dim=0)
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
        use_triton_mem = _use_extended_triton(beta) and beta.shape[1] == SLOTS
        d_dim = int(payload_src.shape[1])
        if chunked and scan_chunk_size is not None:
            assert chunk_carries is not None
            grad_beta = torch.empty_like(beta)
            grad_payload = torch.empty((n, d_dim), dtype=torch.float32, device=dev)
            carry = torch.zeros((SLOTS, d_dim), dtype=torch.float32, device=dev)
            starts = list(range(0, n, scan_chunk_size))
            for c_idx in range(len(starts) - 1, -1, -1):
                start = starts[c_idx]
                end = min(start + scan_chunk_size, n)
                m = end - start
                pay_c = payload_src[start:end]
                c_init = chunk_carries[c_idx]
                if use_triton_mem:
                    pre_c, _ = triton_memory_prefix_chunk_fwd(
                        beta[start:end], pay_c, is_start[start:end], c_init
                    )
                    gs_chunk = torch.empty((m, SLOTS, d_dim), dtype=torch.float32, device=dev)
                    if end < n:
                        gs_chunk.copy_(grad_prefix[start + 1 : end + 1])
                    else:
                        if m > 1:
                            gs_chunk[:-1].copy_(grad_prefix[start + 1 : end])
                        gs_chunk[-1].zero_()
                    gb_c, gp_c, carry = triton_memory_prefix_chunk_bwd(
                        beta[start : min(end + 1, n)],
                        pay_c,
                        pre_c,
                        is_start[start + 1 : min(end + 1, n)],
                        gs_chunk,
                        carry,
                    )
                    grad_beta[start:end].copy_(gb_c)
                    grad_payload[start:end].copy_(gp_c)
                    del pre_c, gs_chunk, gb_c, gp_c
                    continue
                bc_fwd = beta[start:end, :, None]
                is_s_fwd = is_start[start:end, None, None]
                a_fwd = torch.where(is_s_fwd, 0.0, 1.0 - bc_fwd)
                b_fwd = bc_fwd * pay_c[:, None, :]
                b_fwd[0].add_(a_fwd[0] * c_init)
                s_fwd = _segmented_affine_scan(a_fwd, b_fwd, reverse=False, chunk_size=None)
                pre_c = pay_c.new_empty((m, SLOTS, d_dim))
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
                gs_chunk = torch.empty((m, SLOTS, d_dim), dtype=torch.float32, device=dev)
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
        if use_triton_mem:
            gs_full = torch.empty((n, SLOTS, d_dim), dtype=torch.float32, device=dev)
            if n > 1:
                gs_full[:-1].copy_(grad_prefix[1:])
            gs_full[-1].zero_()
            grad_beta, grad_payload, _ = triton_memory_prefix_chunk_bwd(
                beta,
                payload_src,
                prefix_src,
                is_start[1:],
                gs_full,
                torch.zeros((SLOTS, d_dim), dtype=torch.float32, device=dev),
            )
            return grad_beta, grad_payload, None, None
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
        use_triton_mem = _use_extended_triton(beta) and beta.shape[1] == SLOTS
        d_dim = int(payload.shape[1])
        bank_m = payload.new_empty((m_out, SLOTS, d_dim))
        carry = payload.new_zeros((SLOTS, d_dim))
        starts = list(range(0, n, chunk))
        chunk_carries = payload.new_empty((len(starts), SLOTS, d_dim))
        p_buf = payload.new_empty((min(chunk, n), SLOTS, d_dim))
        for c_idx, start in enumerate(starts):
            end = min(start + chunk, n)
            clen = end - start
            chunk_carries[c_idx].copy_(carry)
            if use_triton_mem:
                p_chunk, next_carry = triton_memory_prefix_chunk_fwd(
                    beta[start:end],
                    payload[start:end],
                    is_start[start:end],
                    carry,
                    prefix_out=p_buf[:clen],
                )
            else:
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
                next_carry = s_chunk[-1]
            in_range = (idx_m >= start) & (idx_m < end)
            if bool(in_range.any()):
                pos_in_m = torch.nonzero(in_range, as_tuple=False).flatten()
                bank_m[pos_in_m] = p_chunk[idx_m[pos_in_m] - start]
            carry = next_carry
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
        use_triton_mem = _use_extended_triton(beta) and beta.shape[1] == SLOTS
        d_dim = int(payload_src.shape[1])
        grad_beta = torch.empty_like(beta)
        grad_payload = torch.empty_like(payload_src)
        carry = torch.zeros((SLOTS, d_dim), dtype=torch.float32, device=dev)
        starts = list(range(0, n, chunk))
        for c_idx in range(len(starts) - 1, -1, -1):
            start = starts[c_idx]
            end = min(start + chunk, n)
            clen = end - start
            pay_c = payload_src[start:end]
            c_init = chunk_carries[c_idx]
            if use_triton_mem:
                pre_c, _ = triton_memory_prefix_chunk_fwd(
                    beta[start:end], pay_c, is_start[start:end], c_init
                )
                gs_chunk = torch.zeros((clen, SLOTS, d_dim), dtype=torch.float32, device=dev)
                hi_p = min(end + 1, n)
                in_grad = (idx_m >= start + 1) & (idx_m < hi_p)
                if bool(in_grad.any()):
                    pos_g = torch.nonzero(in_grad, as_tuple=False).flatten()
                    rel_p = idx_m[pos_g] - (start + 1)
                    gs_chunk.index_add_(0, rel_p, grad_bank_m[pos_g])
                gb_c, gp_c, carry = triton_memory_prefix_chunk_bwd(
                    beta[start : min(end + 1, n)],
                    pay_c,
                    pre_c,
                    is_start[start + 1 : min(end + 1, n)],
                    gs_chunk,
                    carry,
                )
                grad_beta[start:end].copy_(gb_c)
                grad_payload[start:end].copy_(gp_c)
                del pre_c, gs_chunk, gb_c, gp_c
                continue
            bc_fwd = beta[start:end, :, None]
            is_s_fwd = is_start[start:end, None, None]
            a_fwd = torch.where(is_s_fwd, 0.0, 1.0 - bc_fwd)
            b_fwd = bc_fwd * pay_c[:, None, :]
            b_fwd[0].add_(a_fwd[0] * c_init)
            s_fwd = _segmented_affine_scan(a_fwd, b_fwd, reverse=False, chunk_size=None)
            pre_c = pay_c.new_empty((clen, SLOTS, d_dim))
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
    """Single-root workspace controller retaining all inherited 348-parameter parent tensors."""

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

    def local_bank_root(
        self,
        r: torch.Tensor,
        g: torch.Tensor,
        c: torch.Tensor,
        traj_bank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c_slotted = (
            (c + self.slot)
            if self.slot.dtype == c.dtype
            else (c.float() + self.slot.float()).to(r.dtype)
        )
        if traj_bank is not None and traj_bank.shape[2] > 0:
            return torch.cat((r[:, :, None, :], g[:, :, None, :], c_slotted, traj_bank), dim=-2)
        return torch.cat((r[:, :, None, :], g[:, :, None, :], c_slotted), dim=-2)

    def update_goals_root(self, r: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return _ctrl_update_goals_root(
            r, g, self.goal_gate_weight, self.goal_gate_bias, self.goal.weight, self.role[0]
        )

    def write_scratch(
        self, r_next: torch.Tensor, old_goal: torch.Tensor, old_scratch: torch.Tensor
    ) -> torch.Tensor:
        return _ctrl_write_scratch(
            r_next,
            old_goal,
            old_scratch,
            self.strength_weight,
            self.strength_bias,
            self.address.weight,
            self.address.bias,
            self.payload.weight,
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
        return _ctrl_mix_heads_eager(r, g, temporal, local, mod.weight, mod.bias)

    def mix_heads_gated(
        self,
        r: torch.Tensor,
        g: torch.Tensor,
        temporal: torch.Tensor,
        local: torch.Tensor,
        gate: torch.Tensor,
        index: int,
    ) -> torch.Tensor:
        if (
            _use_extended_triton(r)
            and temporal.numel() > 0
            and temporal.shape[-2] == 8
            and temporal.shape[-1] == 256
        ):
            mod = self.mix[index]
            logits = F.linear(rms(r + 0.1 * g).float(), mod.weight.float(), mod.bias.float())
            return triton_mix_gate_256(logits, temporal, local, gate)
        return self.mix_heads(r, g, temporal, local, index) * gate.sigmoid()

    def terminal_read_root(
        self, r: torch.Tensor, g: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        bank = (
            (c[:, 0, :, :] + self.slot)
            if self.slot.dtype == c.dtype
            else (c[:, 0, :, :].float() + self.slot.float()).to(r.dtype)
        )
        query = rms(r[:, 0, :].float() + g[:, 0, :].float())
        keys = rms(bank.float())
        scores = (keys * query[:, None, :]).sum(-1) / math.sqrt(1024.0)
        value = (scores.softmax(-1)[..., None] * bank.float()).sum(-2).to(r.dtype)
        projected = self.terminal(value)
        return (
            r[:, 0, :].float() + self.terminal_gate_logit.float().sigmoid() * projected.float()
        ).to(r.dtype)

    def enable_loop_step_conditioning(
        self, *, max_loops: int = 8, init_anchor_alpha: float = 0.25
    ) -> Controller:
        """Attach zero-init Pass-2 loop-step embeddings & learnable anchor gate (warm-start exact)."""
        if getattr(self, "loop_conditioning", False):
            return self
        dev = self.slot.device
        dtype = self.slot.dtype
        clamped = min(max(float(init_anchor_alpha), 1e-4), 1.0 - 1e-4)
        init_logit = math.log(clamped / (1.0 - clamped))
        self.loop_step_embed = nn.Parameter(
            torch.zeros(int(max_loops), HIDDEN, dtype=dtype, device=dev)
        )
        self.loop_anchor_logit = nn.Parameter(
            torch.full((int(max_loops),), init_logit, dtype=torch.float32, device=dev)
        )
        self.loop_conditioning: bool = True
        return self

    def loop_step_embedding(self, loop_i: int, dtype: torch.dtype) -> torch.Tensor | None:
        if not getattr(self, "loop_conditioning", False):
            return None
        emb = self.loop_step_embed
        idx = min(int(loop_i), int(emb.shape[0]) - 1)
        return emb[idx].to(dtype=dtype)

    def loop_anchor_alpha(self, loop_i: int) -> torch.Tensor | None:
        if not getattr(self, "loop_conditioning", False):
            return None
        logits = self.loop_anchor_logit
        idx = min(int(loop_i), int(logits.shape[0]) - 1)
        return torch.sigmoid(logits[idx])

    def enable_loop_refinement(
        self, *, max_loops: int = 8, init_bias: float = -2.2
    ) -> Controller:
        """Attach warm-start-exact trajectory append-bank + state-dependent monotonic refinement gate."""
        if getattr(self, "loop_refinement", False):
            return self
        dev = self.slot.device
        self.loop_refine_weight = nn.Parameter(
            torch.zeros(int(max_loops), 2 * HIDDEN, dtype=torch.float32, device=dev)
        )
        self.loop_refine_bias = nn.Parameter(
            torch.full((int(max_loops),), float(init_bias), dtype=torch.float32, device=dev)
        )
        self.loop_refinement: bool = True
        return self

    def trajectory_snapshot(self, r: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Return normalized read-only trajectory slot `[M, 1, 1, 1024]` in `r.dtype`."""
        return normalize_fp32(r + 0.1 * g).to(dtype=r.dtype).unsqueeze(2)

    def apply_loop_refinement(
        self,
        loop_i: int,
        r_in: torch.Tensor,
        g_in: torch.Tensor,
        c_in: torch.Tensor,
        rn: torch.Tensor,
        gn: torch.Tensor,
        cn: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """State-dependent per-token monotonic refinement gate for Pass-2 `loop_i >= 1`."""
        if loop_i <= 0 or not getattr(self, "loop_refinement", False):
            return rn, gn, cn
        w_all = self.loop_refine_weight
        b_all = self.loop_refine_bias
        idx = min(int(loop_i), int(w_all.shape[0]) - 1)
        s_f = r_in[:, 0].float() + 0.1 * g_in[:, 0].float()
        d_f = rn[:, 0].float() - r_in[:, 0].float()
        s_n = s_f * torch.rsqrt(s_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        d_n = d_f * torch.rsqrt(d_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        feat = torch.cat((s_n, d_n), dim=-1)
        logit = (feat @ w_all[idx].float()) * (1.0 / 32.0) + b_all[idx].float()
        gate_prob = torch.sigmoid(logit)[:, None, None]
        r_out = ((1.0 - gate_prob) * r_in.float() + gate_prob * rn.float()).to(r_in.dtype)
        g_out = ((1.0 - gate_prob) * g_in.float() + gate_prob * gn.float()).to(g_in.dtype)
        c_out = ((1.0 - gate_prob[..., None]) * c_in.float() + gate_prob[..., None] * cn.float()).to(
            c_in.dtype
        )
        return r_out, g_out, c_out

    def enable_loop_query_conditioning(self, *, max_loops: int = 8) -> Controller:
        """Attach warm-start-exact per-(loop, substep) Pass-2 query conditioning (`[max_loops, 5, 1024]`, FP32 zero-init)."""
        if getattr(self, "loop_query_conditioning", False):
            return self
        dev = self.slot.device
        self.loop_query_embed = nn.Parameter(
            torch.zeros((int(max_loops), len(PROCEDURE), HIDDEN), dtype=torch.float32, device=dev)
        )
        self.loop_query_conditioning: bool = True
        return self

    def loop_query_embedding(
        self, loop_i: int, substep_i: int, dtype: torch.dtype
    ) -> torch.Tensor | None:
        if not getattr(self, "loop_query_conditioning", False):
            return None
        emb = self.loop_query_embed
        l_idx = min(max(0, int(loop_i)), int(emb.shape[0]) - 1)
        s_idx = min(max(0, int(substep_i)), int(emb.shape[1]) - 1)
        return emb[l_idx, s_idx].to(dtype=dtype)


class MemoryCell(nn.Module):
    def __init__(self, *, rms_gate: bool = False, init_gain: float = 0.05) -> None:
        super().__init__()
        self.slot_code = nn.Parameter(torch.zeros(SLOTS, HIDDEN, dtype=torch.bfloat16))
        self.gate_weight = nn.Parameter(torch.zeros(HIDDEN, dtype=torch.bfloat16))
        self.gate_bias = nn.Parameter(torch.zeros((), dtype=torch.bfloat16))
        self.projection = nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=torch.bfloat16)
        self.rms_gate: bool = False
        if rms_gate:
            self.enable_rms_gate(init_gain=init_gain)

    def enable_rms_gate(self, *, init_gain: float = 0.05) -> MemoryCell:
        """Attach warm-start-compatible learnable RMS-matched read gate (+3 tensors, +2,049 params)."""
        if self.rms_gate:
            return self
        dev = self.slot_code.device
        dtype = self.slot_code.dtype
        self.read_gate_weight = nn.Parameter(torch.zeros(HIDDEN, dtype=dtype, device=dev))
        self.read_gate_bias = nn.Parameter(torch.zeros((), dtype=dtype, device=dev))
        self.mem_gain = nn.Parameter(
            torch.full((HIDDEN,), float(init_gain), dtype=dtype, device=dev)
        )
        self.rms_gate = True
        return self

    def _gate(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(
            (z.float() * self.gate_weight.float()).sum(-1) / 32.0 + self.gate_bias.float()
        )

    def _read_gate(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(
            (z.float() * self.read_gate_weight.float()).sum(-1) / 32.0
            + self.read_gate_bias.float()
        )

    def _payload(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(F.linear(z.to(torch.bfloat16), self.projection.weight).float())

    def read(self, query: torch.Tensor, bank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        addresses = bank + self.slot_code.float()[None]
        keys = normalize_fp32(addresses)
        scores = (query[:, None, :] * keys).sum(-1) / 32.0
        value = (scores.softmax(-1)[..., None] * addresses).sum(-2)
        return self._payload(normalize_fp32(value)), self._gate(query)

    def read_rms(self, query: torch.Tensor, bank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Linear unit-RMS readout with dedicated read gate (removes tanh read saturation)."""
        addresses = bank + self.slot_code.float()[None]
        keys = normalize_fp32(addresses)
        scores = (query[:, None, :] * keys).sum(-1) / 32.0
        value = (scores.softmax(-1)[..., None] * addresses).sum(-2)
        raw_proj = F.linear(normalize_fp32(value).to(torch.bfloat16), self.projection.weight).float()
        return normalize_fp32(raw_proj), self._read_gate(query)

    def compute_injection(
        self,
        r1_m: torch.Tensor,
        g1_m: torch.Tensor,
        bank_m: torch.Tensor,
        alpha: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute FP32 memory injection `[M, HIDDEN]` and read rate `[M]` for Sweep-2 entry."""
        r_f = r1_m.float()
        mq = normalize_fp32(r_f + 0.1 * g1_m.float())
        if not self.rms_gate:
            mp, mr = self.read(mq, bank_m)
            return float(alpha) * mr[:, None] * mp, mr
        mp, mr = self.read_rms(mq, bank_m)
        if float(alpha) == 0.0:
            return torch.zeros_like(r_f), mr
        r_rms = r_f.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt().detach()
        contrib = mr[:, None] * (self.mem_gain.float()[None, :] * r_rms) * mp
        return contrib, mr

    def apply_injection(
        self,
        r1_m: torch.Tensor,
        g1_m: torch.Tensor,
        bank_m: torch.Tensor,
        alpha: float,
    ) -> torch.Tensor:
        contrib, _ = self.compute_injection(r1_m, g1_m, bank_m, alpha)
        return (r1_m.float() + contrib).to(r1_m.dtype)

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
    """Fast FP32 grouped local attention over 4..16 bank slots: q[B, 8, 1, 256], kv[B, S, 2, 256]."""
    if mask is None:
        if (
            _use_extended_triton(q)
            and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and k.shape[0] > 0
            and 4 <= int(k.shape[1]) <= 16
            and k.shape[2] == 2
            and k.shape[3] == 256
        ):
            return triton_local_gqa_varslot(q, k, v)
        return _local_gqa_nomask_eager(q, k, v)
    bsz = k.shape[0]
    qf = q.float().reshape(bsz, 2, 4, 256)
    kf = k.float().permute(0, 2, 3, 1)  # [B, 2, 256, S]
    vf = v.float().permute(0, 2, 1, 3)  # [B, 2, S, 256]
    scores = torch.matmul(qf, kf) * (1.0 / 16.0)  # [B, 2, 4, S]
    scores = scores.masked_fill(~mask, -float("inf"))
    probs = scores.softmax(dim=-1)
    return torch.matmul(probs, vf).to(q.dtype).reshape(bsz, 8, 256)


class _FusedMemoryPrefixReadFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        bt_in: torch.Tensor,
        py_in: torch.Tensor,
        r1_in: torch.Tensor,
        g1_in: torch.Tensor,
        _trigger: torch.Tensor,
        engine,
        is_start: torch.Tensor,
        idx_m: torch.Tensor,
        scan_chunk: int,
        chunk: int,
        mem_param_grad: bool,
    ) -> torch.Tensor:
        n = bt_in.shape[0]
        sc = max(1, int(scan_chunk))
        starts = list(range(0, n, sc))
        carries = py_in.new_empty((len(starts), SLOTS, HIDDEN))
        carry = py_in.new_zeros((SLOTS, HIDDEN))
        p_buf = py_in.new_empty((min(sc, n), SLOTS, HIDDEN))
        out = torch.empty_like(r1_in)
        use_triton_mem = _use_extended_triton(bt_in) and bt_in.shape[1] == SLOTS
        bounds_t = torch.tensor(starts + [n], dtype=idx_m.dtype, device=idx_m.device)
        m_bounds = torch.searchsorted(idx_m, bounds_t).cpu().tolist()
        with torch.no_grad():
            for c_idx, s0 in enumerate(starts):
                e0 = min(s0 + sc, n)
                clen = e0 - s0
                carries[c_idx].copy_(carry)
                if use_triton_mem:
                    p_c, next_carry = triton_memory_prefix_chunk_fwd(
                        bt_in[s0:e0],
                        py_in[s0:e0],
                        is_start[s0:e0],
                        carry,
                        prefix_out=p_buf[:clen],
                    )
                else:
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
                    next_carry = s_c[-1]
                    del a_c, b_c, s_c
                m_lo = m_bounds[c_idx]
                m_hi = m_bounds[c_idx + 1]
                for start in range(m_lo, m_hi, chunk):
                    end = min(start + chunk, m_hi)
                    rc = r1_in[start:end]
                    gc = g1_in[start:end]
                    bc = p_c[idx_m[start:end] - s0]
                    out[start:end].copy_(
                        engine.memory.apply_injection(rc, gc, bc, engine.alpha)
                    )
                carry = next_carry
        del p_buf
        ctx.engine = engine
        ctx.scan_chunk = sc
        ctx.chunk = chunk
        ctx.mem_param_grad = mem_param_grad
        ctx.m_bounds = m_bounds
        ctx.save_for_backward(bt_in, py_in, r1_in, g1_in, carries, is_start, idx_m)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        bt_in, py_in, r1_in, g1_in, carries, is_start, idx_m = ctx.saved_tensors
        engine = ctx.engine
        sc: int = ctx.scan_chunk
        chunk: int = ctx.chunk
        mem_param_grad: bool = ctx.mem_param_grad
        ctx.engine = None

        need_bt = bool(ctx.needs_input_grad[0])
        need_py = bool(ctx.needs_input_grad[1])
        need_r1 = bool(ctx.needs_input_grad[2])
        need_g1 = bool(ctx.needs_input_grad[3])
        need_bank = need_bt or need_py
        need_read_bwd = need_r1 or need_g1 or need_bank or mem_param_grad

        dev_b = bt_in.device
        n = bt_in.shape[0]
        starts = list(range(0, n, sc))
        grad_r1 = torch.empty_like(r1_in) if need_r1 else None
        grad_g1 = torch.empty_like(g1_in) if need_g1 else None
        grad_bt = torch.empty_like(bt_in) if need_bt else None
        grad_py = torch.empty_like(py_in) if need_py else None

        if need_read_bwd or need_bank:
            m_bounds: list[int] = ctx.m_bounds
            nonempty_lo = [m_bounds[i] for i in range(len(starts)) if m_bounds[i + 1] > m_bounds[i]]
            first_idx_map: dict[int, int] = {}
            if nonempty_lo and need_bank:
                lo_t = torch.tensor(nonempty_lo, dtype=torch.long, device=idx_m.device)
                vals = idx_m.index_select(0, lo_t).cpu().tolist()
                first_idx_map = dict(zip(nonempty_lo, vals, strict=True))
            use_triton_mem = _use_extended_triton(bt_in) and bt_in.shape[1] == SLOTS
            carry_b = torch.zeros((SLOTS, HIDDEN), dtype=torch.float32, device=dev_b)
            upper_boundary_grad: torch.Tensor | None = None
            for c_idx in range(len(starts) - 1, -1, -1):
                s0 = starts[c_idx]
                e0 = min(s0 + sc, n)
                clen = e0 - s0
                pay_c = py_in[s0:e0]
                c_init = carries[c_idx]
                if use_triton_mem:
                    pre_c, _ = triton_memory_prefix_chunk_fwd(
                        bt_in[s0:e0], pay_c, is_start[s0:e0], c_init
                    )
                else:
                    bc_f = bt_in[s0:e0, :, None]
                    is_sf = is_start[s0:e0, None, None]
                    a_f = torch.where(is_sf, 0.0, 1.0 - bc_f)
                    b_f = bc_f * pay_c[:, None, :]
                    b_f[0].add_(a_f[0] * c_init)
                    s_f = _segmented_affine_scan(a_f, b_f, reverse=False, chunk_size=None)
                    pre_c = pay_c.new_empty((clen, SLOTS, HIDDEN))
                    pre_c[0].copy_(torch.zeros_like(c_init) if bool(is_start[s0]) else c_init)
                    if clen > 1:
                        pre_c[1:].copy_(
                            torch.where(is_start[s0 + 1 : e0, None, None], 0.0, s_f[:-1])
                        )
                    del a_f, b_f, s_f

                m_lo = m_bounds[c_idx]
                m_hi = m_bounds[c_idx + 1]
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
                            ro = engine.memory.apply_injection(rc, gc, bc, engine.alpha)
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
                    if first_idx_map[m_lo] == s0:
                        next_boundary_grad = grad_bank_c[0].clone()
                        if idx_sub.numel() > 1:
                            gs_c.index_add_(0, idx_sub[1:] - (s0 + 1), grad_bank_c[1:])
                    else:
                        gs_c.index_add_(0, idx_sub - (s0 + 1), grad_bank_c)
                    del grad_bank_c
                if upper_boundary_grad is not None:
                    gs_c[-1].add_(upper_boundary_grad)
                upper_boundary_grad = next_boundary_grad
                if use_triton_mem:
                    gb_c, gp_c, carry_b = triton_memory_prefix_chunk_bwd(
                        bt_in[s0 : min(e0 + 1, n)],
                        pay_c,
                        pre_c,
                        is_start[s0 + 1 : min(e0 + 1, n)],
                        gs_c,
                        carry_b,
                    )
                    if grad_bt is not None:
                        grad_bt[s0:e0].copy_(gb_c)
                    if grad_py is not None:
                        grad_py[s0:e0].copy_(gp_c)
                    del pre_c, gs_c, gb_c, gp_c
                    continue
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
            None,
            None,
            None,
            None,
            None,
            None,
        )


def run_fused_memory_prefix_read(
    engine,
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
    if not engine.gradient_checkpointing:
        bank_m = _SegmentedMemoryPrefixGather.apply(
            beta, pay, is_start, idx_m, engine.memory_scan_chunk
        )
        return engine.memory.apply_injection(r1_m, g1_m, bank_m, engine.alpha)

    scan_chunk = int(engine.memory_scan_chunk)
    chunk = max(1, int(engine.sweep1_token_chunk))
    needs_grad = torch.is_grad_enabled()
    mem_param_grad = needs_grad and any(p.requires_grad for p in engine.memory.parameters())
    trig = torch.empty(0, device=r1_m.device, requires_grad=mem_param_grad)
    return _FusedMemoryPrefixReadFn.apply(
        beta, pay, r1_m, g1_m, trig, engine, is_start, idx_m, scan_chunk, chunk, mem_param_grad
    )

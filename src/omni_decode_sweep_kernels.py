# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Inference-only pure single-root (W=1) Controller Triton fusions."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from src.omni_decode_kernels import _row_offset


@triton.jit
def _sigmoid(value):
    return tl.div_rn(1.0, 1.0 + libdevice.exp(-value))


@triton.jit
def _query_norm_kernel(
    R, G, WEIGHT, QUERY, MIX,
    SHAPE: tl.constexpr, R_STRIDES: tl.constexpr, G_STRIDES: tl.constexpr,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = columns < WIDTH
    r = tl.load(R + _row_offset(row, SHAPE, R_STRIDES) + columns, valid, 0).to(tl.float32)
    g = tl.load(G + _row_offset(row, SHAPE, G_STRIDES) + columns, valid, 0).to(tl.float32)
    scaled_g = (0.1 * g).to(tl.bfloat16).to(tl.float32)
    combined = (r + scaled_g).to(tl.bfloat16).to(tl.float32)
    normalized = combined * tl.rsqrt(tl.sum(combined * combined, 0) / WIDTH + 1.0e-6)
    weight = tl.load(WEIGHT + columns, valid, 0).to(tl.float32)
    tl.store(QUERY + row * WIDTH + columns, (normalized * (1.0 + weight)).to(tl.bfloat16), valid)
    tl.store(MIX + row * WIDTH + columns, normalized.to(tl.bfloat16).to(tl.float32), valid)


@triton.jit
def _mix_gate_kernel(
    LOGITS, TEMPORAL, LOCAL, GATE, OUT,
    SHAPE: tl.constexpr, T_STRIDES: tl.constexpr, L_STRIDES: tl.constexpr,
    G_STRIDES: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK)
    valid = column < 256
    logit = tl.load(LOGITS + row).to(tl.float32)
    eta = 1.0e-4 + (1.0 - 2.0e-4) * _sigmoid(logit)
    temporal = tl.load(TEMPORAL + _row_offset(row, SHAPE, T_STRIDES) + column, valid, 0).to(tl.float32)
    local = tl.load(LOCAL + _row_offset(row, SHAPE, L_STRIDES) + column, valid, 0).to(tl.float32)
    mixed = ((1.0 - eta) * temporal + eta * local).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(GATE + _row_offset(row, SHAPE, G_STRIDES) + column, valid, 0).to(tl.float32)
    gated = mixed * _sigmoid(gate).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + row * 256 + column, gated.to(tl.bfloat16), valid)


@triton.jit
def _local_attention_mix_gate_kernel(
    Q, KEY, VALUE, LOGITS, TEMPORAL, GATE, OUT,
    Q_STRIDES: tl.constexpr, K_STRIDES: tl.constexpr, V_STRIDES: tl.constexpr,
    T_STRIDES: tl.constexpr, G_STRIDES: tl.constexpr,
    NUM_SLOTS: tl.constexpr, BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0)
    head = row % 8
    batch = row // 8
    kv_head = head // 4
    columns = tl.arange(0, 256)
    slots = tl.arange(0, BLOCK_S)
    slot_valid = slots < NUM_SLOTS
    q = tl.load(Q + batch * Q_STRIDES[0] + head * Q_STRIDES[2] + columns).to(tl.float32)
    keys = tl.load(
        KEY + batch * K_STRIDES[0] + slots[:, None] * K_STRIDES[2] + kv_head * K_STRIDES[3] + columns[None, :],
        mask=slot_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    scores = tl.sum(keys * q[None, :], 1) * (1.0 / 16.0)
    scores = tl.where(slot_valid, scores, -float("inf"))
    exponentials = tl.where(slot_valid, libdevice.exp(scores - tl.max(scores, 0)), 0.0)
    probabilities = tl.div_rn(exponentials, tl.sum(exponentials, 0))
    values = tl.load(
        VALUE + batch * V_STRIDES[0] + slots[:, None] * V_STRIDES[2] + kv_head * V_STRIDES[3] + columns[None, :],
        mask=slot_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    local = tl.sum(probabilities[:, None] * values, 0).to(tl.bfloat16).to(tl.float32)
    temporal = tl.load(TEMPORAL + batch * T_STRIDES[0] + head * T_STRIDES[2] + columns).to(tl.float32)
    logit = tl.load(LOGITS + row)
    eta = 1.0e-4 + (1.0 - 2.0e-4) * _sigmoid(logit)
    mixed = ((1.0 - eta) * temporal + eta * local).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(GATE + batch * G_STRIDES[0] + head * G_STRIDES[2] + columns).to(tl.float32)
    gated = mixed * _sigmoid(gate).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + row * 256 + columns, gated.to(tl.bfloat16))


@triton.jit
def _norm_gate_kernel(
    R, G, WEIGHT, BIAS, Z, Z_FLOAT, RATE, R_NORM,
    SHAPE: tl.constexpr, R_STRIDES: tl.constexpr, G_STRIDES: tl.constexpr,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr, NORMALIZE_R: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = columns < WIDTH
    r = tl.load(R + _row_offset(row, SHAPE, R_STRIDES) + columns, valid, 0).to(tl.float32)
    g = tl.load(G + _row_offset(row, SHAPE, G_STRIDES) + columns, valid, 0).to(tl.float32)
    combined = (r + g).to(tl.bfloat16).to(tl.float32)
    z = (combined * tl.rsqrt(tl.sum(combined * combined, 0) / WIDTH + 1.0e-6)).to(tl.bfloat16)
    weight = tl.load(WEIGHT + columns, valid, 0).to(tl.float32)
    bias = tl.load(BIAS).to(tl.float32)
    rate = _sigmoid(tl.sum(z.to(tl.float32) * weight, 0) + bias)
    tl.store(Z + row * WIDTH + columns, z, valid)
    tl.store(Z_FLOAT + row * WIDTH + columns, z.to(tl.float32), valid)
    tl.store(RATE + row, rate)
    if NORMALIZE_R:
        norm_r = r * tl.rsqrt(tl.sum(r * r, 0) / WIDTH + 1.0e-6)
        tl.store(R_NORM + row * WIDTH + columns, norm_r.to(tl.bfloat16), valid)


@triton.jit
def _goal_finish_kernel(
    PROJECTED, ROLE, OLD_GOAL, RATE, OUT,
    SHAPE: tl.constexpr, G_STRIDES: tl.constexpr,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = columns < WIDTH
    projected = tl.load(PROJECTED + row * WIDTH + columns, valid, 0).to(tl.float32)
    role = tl.load(ROLE + columns, valid, 0).to(tl.float32)
    target = libdevice.tanh(projected + role)
    old_goal = tl.load(OLD_GOAL + _row_offset(row, SHAPE, G_STRIDES) + columns, valid, 0).to(tl.float32)
    rate = tl.load(RATE + row)
    tl.store(OUT + row * WIDTH + columns, ((1.0 - rate) * old_goal + rate * target).to(tl.bfloat16), valid)


@triton.jit
def _scratch_finish_kernel(
    LOGITS, PROJECTED, RATE, OLD, OUT,
    SHAPE: tl.constexpr, OLD_STRIDES: tl.constexpr,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    row_slot = tl.program_id(0)
    row = row_slot // 2
    slot = row_slot % 2
    columns = tl.arange(0, BLOCK)
    valid = columns < WIDTH
    a = tl.load(LOGITS + row * 2)
    b = tl.load(LOGITS + row * 2 + 1)
    maximum = tl.maximum(a, b)
    exp_a, exp_b = libdevice.exp(a - maximum), libdevice.exp(b - maximum)
    address = tl.div_rn(tl.where(slot == 0, exp_a, exp_b), exp_a + exp_b)
    write = tl.load(RATE + row) * address
    projected = tl.load(PROJECTED + row * WIDTH + columns, valid, 0).to(tl.float32)
    payload = libdevice.tanh(projected)
    previous = tl.load(OLD + _row_offset(row_slot, SHAPE, OLD_STRIDES) + columns, valid, 0).to(tl.float32)
    tl.store(OUT + row_slot * WIDTH + columns,
             ((1.0 - write) * previous + write * payload).to(tl.bfloat16), valid)


@triton.jit
def _local_bank_norm_kernel(
    R, G, C, SLOT, TRAJ, WEIGHT, OUT,
    R_STRIDES: tl.constexpr, G_STRIDES: tl.constexpr, C_STRIDES: tl.constexpr,
    TRAJ_STRIDES: tl.constexpr,
    NUM_SLOTS: tl.constexpr, HAS_TRAJ: tl.constexpr,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    item = row % NUM_SLOTS
    batch = row // NUM_SLOTS
    columns = tl.arange(0, BLOCK)
    valid = columns < WIDTH
    if item == 0:
        value = tl.load(R + batch * R_STRIDES[0] + columns, valid, 0).to(tl.float32)
    elif item == 1:
        value = tl.load(G + batch * G_STRIDES[0] + columns, valid, 0).to(tl.float32)
    elif item < 4:
        slot = item - 2
        scratch = tl.load(C + batch * C_STRIDES[0] + slot * C_STRIDES[2] + columns, valid, 0).to(tl.float32)
        slot_code = tl.load(SLOT + slot * WIDTH + columns, valid, 0).to(tl.float32)
        value = (scratch + slot_code).to(tl.bfloat16).to(tl.float32)
    else:
        if HAS_TRAJ:
            t_idx = item - 4
            value = tl.load(
                TRAJ + batch * TRAJ_STRIDES[0] + t_idx * TRAJ_STRIDES[2] + columns, valid, 0
            ).to(tl.float32)
        else:
            value = tl.zeros([BLOCK], dtype=tl.float32)
    normalized = value * tl.rsqrt(tl.sum(value * value, 0) / WIDTH + 1.0e-6)
    weight = tl.load(WEIGHT + columns, valid, 0).to(tl.float32)
    tl.store(OUT + row * WIDTH + columns, (normalized * (1.0 + weight)).to(tl.bfloat16), valid)


def _check_rows(r: torch.Tensor, g: torch.Tensor) -> tuple[int, int]:
    if r.device.type != "cuda" or g.device != r.device:
        raise ValueError("Controller fusion requires CUDA tensors; no CPU fallback")
    if (r.dtype != torch.bfloat16 or g.dtype != r.dtype or r.shape != g.shape
            or r.ndim != 3 or r.shape[1:] != (1, 1024)
            or r.stride(-1) != 1 or g.stride(-1) != 1):
        raise ValueError("Controller states must be BF16 [batch, 1, 1024]")
    if torch.is_grad_enabled():
        raise ValueError("Controller fusion requires no-grad inference")
    return r.shape[0], 1024


def query_norm(r: torch.Tensor, g: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = _check_rows(r, g)
    query = torch.empty(r.shape, dtype=r.dtype, device=r.device)
    mix = torch.empty(r.shape, dtype=torch.float32, device=r.device)
    _query_norm_kernel[(rows,)](
        r, g, weight, query, mix, tuple(r.shape[:-1]), tuple(r.stride()[:-1]),
        tuple(g.stride()[:-1]), width, width, num_warps=4, enable_fp_fusion=False,
    )
    return query, mix


def mix_gate(logits: torch.Tensor, temporal: torch.Tensor, local: torch.Tensor,
             gate: torch.Tensor) -> torch.Tensor:
    shape = gate.shape
    if (gate.device.type != "cuda" or temporal.device != gate.device or local.device != gate.device
            or gate.dtype != torch.bfloat16 or temporal.dtype != gate.dtype or local.dtype != gate.dtype
            or gate.ndim != 4 or shape[1:] != (1, 8, 256)
            or tuple(local.shape) != tuple(shape) or tuple(temporal.shape) != tuple(shape)
            or logits.shape != shape[:-1] or logits.dtype != torch.float32
            or any(value.stride(-1) != 1 for value in (gate, temporal, local))):
        raise ValueError("mix fusion requires matching CUDA BF16 [batch, 1, 8, 256] values")
    output = torch.empty(shape, dtype=gate.dtype, device=gate.device)
    _mix_gate_kernel[(gate.numel() // 256,)](
        logits, temporal, local, gate, output, tuple(shape[:-1]),
        tuple(temporal.stride()[:-1]), tuple(local.stride()[:-1]), tuple(gate.stride()[:-1]),
        256, num_warps=4, enable_fp_fusion=False,
    )
    return output


def local_attention_mix_gate(
    logits: torch.Tensor, temporal: torch.Tensor, gate: torch.Tensor,
    q: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
) -> torch.Tensor:
    if q.device.type != "cuda":
        raise ValueError("local attention fusion requires CUDA tensors; no CPU fallback")
    if torch.is_grad_enabled():
        raise ValueError("local attention fusion requires no-grad inference")
    shape = tuple(q.shape)
    if q.ndim != 4 or shape[1:] != (1, 8, 256):
        raise ValueError("queries must be BF16 [batch, 1, 8, 256]")
    batch = shape[0]
    if (any(tensor.device != q.device or tensor.dtype != torch.bfloat16 or tensor.stride(-1) != 1
            for tensor in (q, key, value, temporal, gate))
            or tuple(temporal.shape) != shape or tuple(gate.shape) != shape
            or key.ndim != 5 or key.shape[0] != batch or key.shape[1] != 1
            or not (4 <= int(key.shape[2]) <= 16) or tuple(key.shape[3:]) != (2, 256)
            or value.shape != key.shape or logits.device != q.device
            or logits.dtype != torch.float32 or tuple(logits.shape) != shape[:-1]
            or not logits.is_contiguous()):
        raise ValueError("local attention requires matching CUDA BF16 tensors and contiguous FP32 head logits")
    num_slots = int(key.shape[2])
    block_s = triton.next_power_of_2(num_slots)
    output = torch.empty(shape, dtype=q.dtype, device=q.device)
    if batch:
        _local_attention_mix_gate_kernel[(batch * 8,)](
            q, key, value, logits, temporal, gate, output,
            tuple(q.stride()[:-1]), tuple(key.stride()[:-1]), tuple(value.stride()[:-1]),
            tuple(temporal.stride()[:-1]), tuple(gate.stride()[:-1]),
            NUM_SLOTS=num_slots, BLOCK_S=block_s,
            num_warps=4, enable_fp_fusion=False,
        )
    return output


def norm_gate(r: torch.Tensor, g: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
              *, normalize_r: bool = False):
    rows, width = _check_rows(r, g)
    z = torch.empty_like(r, memory_format=torch.contiguous_format)
    z_float = torch.empty(r.shape, dtype=torch.float32, device=r.device)
    rate = torch.empty(r.shape[:-1], dtype=torch.float32, device=r.device)
    r_norm = torch.empty_like(z) if normalize_r else z
    _norm_gate_kernel[(rows,)](
        r, g, weight, bias, z, z_float, rate, r_norm,
        tuple(r.shape[:-1]), tuple(r.stride()[:-1]), tuple(g.stride()[:-1]),
        width, width, normalize_r, num_warps=4, enable_fp_fusion=False,
    )
    return z, z_float, rate, r_norm


def goal_finish(projected, role, old_goal, rate):
    rows, width = _check_rows(old_goal, old_goal)
    output = torch.empty(old_goal.shape, dtype=old_goal.dtype, device=old_goal.device)
    _goal_finish_kernel[(rows,)](
        projected, role, old_goal, rate, output,
        tuple(old_goal.shape[:-1]), tuple(old_goal.stride()[:-1]),
        width, width, num_warps=4, enable_fp_fusion=False,
    )
    return output


def scratch_finish(logits, projected, rate, old):
    if old.device.type != "cuda" or old.dtype != torch.bfloat16 or old.ndim != 4 or old.shape[1:] != (1, 2, 1024):
        raise ValueError("scratch fusion requires CUDA BF16 [batch, 1, 2, 1024]")
    output = torch.empty(old.shape, dtype=old.dtype, device=old.device)
    _scratch_finish_kernel[(old.numel() // 1024,)](
        logits, projected, rate, old, output, tuple(old.shape[:-1]), tuple(old.stride()[:-1]),
        1024, 1024, num_warps=4, enable_fp_fusion=False,
    )
    return output


def local_bank_norm(r, g, c, slot, weight, traj_bank: torch.Tensor | None = None):
    _check_rows(r, g)
    batch, _, width = r.shape
    has_traj = traj_bank is not None and int(traj_bank.shape[2]) > 0
    if has_traj:
        if (traj_bank.device != r.device or traj_bank.dtype != r.dtype
                or traj_bank.ndim != 4 or traj_bank.shape[0] != batch
                or traj_bank.shape[1] != 1 or traj_bank.shape[3] != width
                or traj_bank.stride(-1) != 1):
            raise ValueError("traj_bank must be CUDA BF16 [batch, 1, T, 1024] with unit last stride")
        num_slots = 4 + int(traj_bank.shape[2])
        traj_arg = traj_bank
        traj_strides = tuple(traj_bank.stride()[:-1])
    else:
        num_slots = 4
        traj_arg = c
        traj_strides = tuple(c.stride()[:-1])
    output = torch.empty((batch, 1, num_slots, width), dtype=r.dtype, device=r.device)
    if batch:
        _local_bank_norm_kernel[(batch * num_slots,)](
            r, g, c, slot, traj_arg, weight, output,
            tuple(r.stride()[:-1]), tuple(g.stride()[:-1]), tuple(c.stride()[:-1]),
            traj_strides,
            NUM_SLOTS=num_slots, HAS_TRAJ=has_traj,
            WIDTH=width, BLOCK=width, num_warps=4, enable_fp_fusion=False,
        )
    return output

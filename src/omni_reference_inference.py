# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Inference-only complete-prefix reference forward sharing one archive KV projection."""

from __future__ import annotations

import torch

from src import omni_core as core


def reference_hidden(
    engine: core.OmniLanguageEngine,
    input_ids: torch.Tensor,
    packed: core.PackedBatch,
    schedule: core.Sweep2Schedule,
) -> torch.Tensor:
    """Return complete-prefix text hidden states with one shared KV projection."""
    if torch.is_grad_enabled():
        raise RuntimeError("shared-archive reference requires torch.no_grad()")
    if not engine.long_context_chunking or input_ids.shape[0] > core.ON_THE_FLY_KV_THRESHOLD:
        return engine.forward_packed(packed, schedule, input_ids=input_ids)

    core.require_cuda(input_ids, "input_ids")
    if input_ids.shape[0] != packed.positions.shape[0]:
        raise ValueError("packed token count differs from the language input")
    if input_ids.device != packed.positions.device:
        raise ValueError("language input and packed metadata must share a CUDA device")
    if input_ids.ndim != 1 or input_ids.dtype != torch.long:
        raise ValueError("packed input IDs must be CUDA int64 [tokens]")
    if schedule.active_indices.device != input_ids.device:
        raise ValueError("Sweep2 schedule and language input must share a CUDA device")
    if schedule.active_indices.numel() == 0:
        return torch.empty((0, core.HIDDEN), dtype=torch.bfloat16, device=input_ids.device)

    evidence = engine.encode_source(engine.core.embed_tokens(input_ids), packed)
    idx_m = schedule.active_indices
    n_tokens = evidence.shape[0]
    m_tokens = idx_m.numel()
    dev = evidence.device

    specs = engine._build_sweep1_chunk_specs(packed, idx_m, n_tokens)
    beta = torch.empty((n_tokens, core.SLOTS), dtype=torch.float32, device=dev)
    pay = torch.empty((n_tokens, core.HIDDEN), dtype=torch.float32, device=dev)
    r1_m = torch.empty((m_tokens, core.HIDDEN), dtype=evidence.dtype, device=dev)
    g1_m = torch.empty((m_tokens, core.HIDDEN), dtype=evidence.dtype, device=dev)
    c1_m = torch.empty((m_tokens, 2, core.HIDDEN), dtype=evidence.dtype, device=dev)
    ka_list, va_list = engine._project_archive_no_grad(evidence, packed.positions)
    for start, end, pos_c, ranges, cq, ck, mq, mk, pos_in_m, rel_m in specs:
        kv_slices = []
        for si in range(5):
            if len(ranges) == 1:
                es0, se0 = ranges[0]
                kv_slices.append((ka_list[si][es0:se0], va_list[si][es0:se0]))
            else:
                kv_slices.append((
                    torch.cat([ka_list[si][es:se] for es, se in ranges], dim=0),
                    torch.cat([va_list[si][es:se] for es, se in ranges], dim=0),
                ))
        bt, py, rm, gm, cm = engine._eval_sweep1_chunk(
            evidence[start:end], kv_slices, pos_c, cq, ck, mq, mk, rel_m,
        )
        beta[start:end].copy_(bt)
        pay[start:end].copy_(py)
        if pos_in_m.numel() > 0 and rm is not None and gm is not None and cm is not None:
            r1_m[pos_in_m] = rm
            g1_m[pos_in_m] = gm
            c1_m[pos_in_m] = cm
    del bt, py, rm, gm, cm, kv_slices, specs

    root_r = engine._run_fused_memory_prefix_read(
        beta, pay, packed.is_episode_start, idx_m, r1_m, g1_m,
    )
    del beta, pay, r1_m

    pos_m = packed.positions[idx_m]
    groups = engine._build_sweep2_group_specs(schedule, dev)
    hidden = torch.empty((m_tokens, core.HIDDEN), dtype=evidence.dtype, device=dev)
    executed_loop_counts: list[int] = []
    group_loop_deltas: list[list[float]] = []
    group_token_loop_sums: list[tuple[float, int]] = []
    for m_start, m_end, kv_ranges, cq, ck, mq, mk in groups:
        kv_slices = []
        for si in range(5):
            if len(kv_ranges) == 1:
                es0, se0 = kv_ranges[0]
                kv_slices.append((ka_list[si][es0:se0], va_list[si][es0:se0]))
            else:
                kv_slices.append((
                    torch.cat([ka_list[si][es:se] for es, se in kv_ranges], dim=0),
                    torch.cat([va_list[si][es:se] for es, se in kv_ranges], dim=0),
                ))
        idx_sub = idx_m[m_start:m_end]
        hidden[m_start:m_end].copy_(engine._eval_sweep2_chunk(
            evidence[idx_sub], root_r[m_start:m_end], g1_m[m_start:m_end],
            c1_m[m_start:m_end], pos_m[m_start:m_end], kv_slices,
            cq, ck, mq, mk,
            executed_loop_counts=executed_loop_counts,
            group_loop_deltas=group_loop_deltas,
            group_token_loop_sums=group_token_loop_sums,
        ))
    engine.last_sweep2_loop_deltas = [delta for values in group_loop_deltas for delta in values]
    engine.last_sweep2_executed_loop_counts = list(executed_loop_counts)
    engine.last_sweep2_executed_loops = max(executed_loop_counts, default=0)
    tot_tok = sum(n for _, n in group_token_loop_sums)
    engine.last_sweep2_mean_token_loops = (
        sum(s for s, _ in group_token_loop_sums) / max(tot_tok, 1)
    )
    del ka_list, va_list
    return hidden

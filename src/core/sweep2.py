# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Pure W=1 Sweep 2 target-indexed reasoning pass with SubstepSwiGLUMoEBank (8K..256K)."""

from __future__ import annotations

from flash_attn import flash_attn_varlen_func
from src.core.blocks import (
    HIDDEN,
    ON_THE_FLY_KV_THRESHOLD,
    PROCEDURE,
    SWEEP2_ACTIVE_CHUNK,
    SWEEP2_K_CHUNK,
    SWEEP2_LOCAL_WIN,
    SWEEP2_TOKEN_CHUNK,
    DonorBlock,
    PackedBatch,
    _add_donor_norm,
    _cfg,
    effective_train_otf_kv_threshold,
)
from src.core.ce_loss import Sweep2Schedule
from src.core.memory import _local_gqa_attention
from src.core.sweep1 import (
    ArchiveKVWorkspace,
    AttnFwdCache,
    _build_tiled_segments,
    archive_tiled_attn,
    offload_kv_to_pinned_cpu,
)
import torch
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint


def substep_sweep2_root(
    engine,
    r: torch.Tensor,
    g: torch.Tensor,
    c: torch.Tensor,
    k_source: torch.Tensor,
    v_source: torch.Tensor,
    positions_m: torch.Tensor,
    schedule: Sweep2Schedule,
    index: int,
    outer_checkpointed: bool = False,
    traj_bank: torch.Tensor | None = None,
    loop_i: int = 0,
    fixed_top_idx: torch.Tensor | None = None,
    out_top_idx: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    block: DonorBlock = engine.core.procedure[str(PROCEDURE[index])]
    controller = engine.core.controller
    m = r.shape[0]
    use_ckpt = engine.gradient_checkpointing and torch.is_grad_enabled() and not outer_checkpointed
    token_chunk = int(_cfg("SWEEP2_TOKEN_CHUNK", SWEEP2_TOKEN_CHUNK))

    def _pre_attn(
        rc: torch.Tensor, gc: torch.Tensor, posc: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_emb = controller.loop_query_embedding(loop_i, index, rc.dtype)
        r_q = (rc + q_emb) if q_emb is not None else rc
        normed = block.input_layernorm(r_q + 0.1 * gc)
        return block.self_attn.query(normed, posc[:, None], engine.core.inv_freq)

    if use_ckpt and m > token_chunk:
        q_chunks, gate_chunks = [], []
        for start in range(0, m, token_chunk):
            end = start + token_chunk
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

    temporal = flash_attn_varlen_func(
        q[:, 0].contiguous(),
        k_source,
        v_source,
        cu_seqlens_q=schedule.cu_q,
        cu_seqlens_k=schedule.cu_k,
        max_seqlen_q=schedule.max_q,
        max_seqlen_k=schedule.max_k,
        dropout_p=0.0,
        softmax_scale=1.0 / 16.0,
        causal=True,
    ).unsqueeze(1)

    def _post_attn(
        rc: torch.Tensor,
        gc: torch.Tensor,
        cc: torch.Tensor,
        posc: torch.Tensor,
        qc: torch.Tensor,
        gatec: torch.Tensor,
        tempc: torch.Tensor,
        trajc: torch.Tensor | None = None,
        fixed_idx_c: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mc = rc.shape[0]
        bank = engine.core.controller.local_bank_root(rc, gc, cc, trajc)
        n_slots = int(bank.shape[2])
        lk, lv = block.self_attn.key_value(
            block.input_layernorm(bank),
            posc[:, None, None].expand(mc, 1, n_slots),
            engine.core.inv_freq,
        )
        local = _local_gqa_attention(
            qc.reshape(mc, 8, 1, 256),
            lk.reshape(mc, n_slots, 2, 256),
            lv.reshape(mc, n_slots, 2, 256),
            None,
        ).reshape(mc, 1, 8, 256)
        gated = engine.core.controller.mix_heads_gated(rc, gc, tempc, local, gatec, index)
        o_out = block.self_attn.o_proj(gated.reshape(mc, 1, 2048))
        u, normed_u = _add_donor_norm(rc, o_out, block.post_attention_layernorm)
        mlp_out = block.mlp(normed_u)
        if engine.sweep2_moe is not None and engine.enable_sweep2_moe:
            mlp_out = mlp_out + engine.sweep2_moe.forward_block(
                index,
                u,
                normed_u,
                loop_idx=loop_i,
                record_stats=engine.training and torch.is_grad_enabled(),
                fixed_top_idx=fixed_idx_c,
                out_top_idx=out_top_idx,
                outer_checkpointed=(outer_checkpointed or (use_ckpt and m > token_chunk)),
            )
        r_next = u + mlp_out
        g_next = engine.core.controller.update_goals_root(rc, gc)
        c_next = engine.core.controller.write_scratch(r_next, gc, cc)
        return r_next, g_next, c_next

    if use_ckpt and m > token_chunk:
        r_chunks, g_chunks, c_chunks = [], [], []
        for start in range(0, m, token_chunk):
            end = start + token_chunk
            tc = traj_bank[start:end] if traj_bank is not None else None
            fc = fixed_top_idx[start:end] if fixed_top_idx is not None else None
            rn, gn, cn = checkpoint(
                _post_attn,
                r[start:end],
                g[start:end],
                c[start:end],
                positions_m[start:end],
                q[start:end],
                gate[start:end],
                temporal[start:end],
                tc,
                fc,
                use_reentrant=False,
            )
            r_chunks.append(rn)
            g_chunks.append(gn)
            c_chunks.append(cn)
        return torch.cat(r_chunks, dim=0), torch.cat(g_chunks, dim=0), torch.cat(c_chunks, dim=0)
    return _post_attn(r, g, c, positions_m, q, gate, temporal, traj_bank, fixed_top_idx)


def build_sweep2_group_specs(
    schedule: Sweep2Schedule,
    dev: torch.device,
    *,
    allow_shared_prefix: bool = True,
) -> list[tuple[int, int, tuple[tuple[int, int], ...], torch.Tensor, torch.Tensor, int, int]]:
    active_chunk = int(_cfg("SWEEP2_ACTIVE_CHUNK", SWEEP2_ACTIVE_CHUNK))
    k_chunk = int(_cfg("SWEEP2_K_CHUNK", SWEEP2_K_CHUNK))
    max_local_win = int(_cfg("SWEEP2_LOCAL_WIN", SWEEP2_LOCAL_WIN))
    m_total = schedule.active_indices.numel()
    total_span_k = sum(rb for _, _, rb in schedule.spans)
    if m_total <= active_chunk and total_span_k <= k_chunk:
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
            nxt = min(cur + active_chunk, rel_b)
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
        grp_k_unique = 0
        grp_runs = 0
        cur_es = -1
        cur_win_start = 0
        cur_win_end = 0
        max_q_g = 0
        max_k_g = 0
        cu_q_g = [0]
        cu_k_g = [0]
        while idx < n_fine:
            es, ra, rb = fine_spans[idx]
            lq = rb - ra
            lk = rb
            if grp_kv:
                if grp_q + lq > active_chunk:
                    break
                if (
                    allow_shared_prefix
                    and es == cur_es
                    and (rb - cur_win_start) <= max_local_win
                ):
                    delta_k = max(0, rb - cur_win_end)
                    if grp_runs > 1 and (grp_k_unique + delta_k) > k_chunk:
                        break
                    cur_win_end = max(cur_win_end, rb)
                    grp_k_unique += delta_k
                else:
                    if (grp_k_unique if allow_shared_prefix else grp_k) + lk > k_chunk:
                        break
                    cur_es = es
                    cur_win_start = ra
                    cur_win_end = rb
                    grp_runs += 1
                    grp_k_unique += lk
            else:
                cur_es = es
                cur_win_start = ra
                cur_win_end = rb
                grp_runs = 1
                grp_k_unique = lk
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


def _build_active_attn_subplan(
    mc: int,
    active_idx: torch.Tensor,
    kv_ranges: tuple[tuple[int, int], ...],
    cq: torch.Tensor,
    ws: ArchiveKVWorkspace | None,
    dev: torch.device,
    gap_split: int = 64,
) -> tuple[
    int,
    tuple[tuple[int, int], ...],
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    torch.Tensor | None,
]:
    """Build tight contiguous causal sub-spans over active rows, skipping converged segments & gaps >= gap_split."""
    segs = _build_tiled_segments(mc, kv_ranges, cq, ws)
    act_list = active_idx.detach().cpu().tolist()
    n_act = len(act_list)
    sub_kv: list[tuple[int, int]] = []
    cu_q = [0]
    cu_k = [0]
    max_q = 0
    max_k = 0
    rel_positions: list[int] = []
    q_cursor = 0
    act_i = 0

    for qs, qe, es, seg_s, _se in segs:
        while act_i < n_act and act_list[act_i] < qs:
            act_i += 1
        if act_i >= n_act or act_list[act_i] >= qe:
            continue
        seg_act_start = act_i
        while act_i < n_act and act_list[act_i] < qe:
            act_i += 1
        seg_acts = act_list[seg_act_start:act_i]

        run_lo = seg_acts[0]
        run_hi = run_lo
        run_items = [run_lo]
        runs: list[tuple[int, int, list[int]]] = []
        for p in seg_acts[1:]:
            if p - run_hi < gap_split:
                run_hi = p
                run_items.append(p)
            else:
                runs.append((run_lo, run_hi, run_items))
                run_lo = p
                run_hi = p
                run_items = [p]
        runs.append((run_lo, run_hi, run_items))

        for r_lo, r_hi, items in runs:
            lq = r_hi - r_lo + 1
            kv_end = seg_s + (r_hi - qs) + 1
            lk = kv_end - es
            sub_kv.append((es, kv_end))
            cu_q.append(cu_q[-1] + lq)
            cu_k.append(cu_k[-1] + lk)
            if lq > max_q:
                max_q = lq
            if lk > max_k:
                max_k = lk
            for p in items:
                rel_positions.append(q_cursor + (p - r_lo))
            q_cursor += lq

    total_sub_q = q_cursor
    rel_t = (
        None
        if total_sub_q == n_act
        else torch.tensor(rel_positions, dtype=torch.long, device=dev)
    )
    sub_cq_t = torch.tensor(cu_q, dtype=torch.int32, device=dev)
    if ws is not None:
        ws.register_cq_host(sub_cq_t, cu_q)
    return (
        total_sub_q,
        tuple(sub_kv),
        sub_cq_t,
        torch.tensor(cu_k, dtype=torch.int32, device=dev),
        max_q,
        max_k,
        rel_t,
    )


def eval_sweep2_chunk(
    engine,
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
    kv_ws: ArchiveKVWorkspace | None = None,
    ev_full: torch.Tensor | None = None,
    pos_full: torch.Tensor | None = None,
    kv_ranges: tuple[tuple[int, int], ...] | None = None,
    grad_ev_accum: torch.Tensor | None = None,
    record_moe_stats: bool | None = None,
    moe_saved_idx: list[torch.Tensor] | None = None,
    moe_capture_idx: list[torch.Tensor] | None = None,
    executed_loop_counts: list[int] | None = None,
    group_loop_deltas: list[list[float]] | None = None,
    group_token_loop_sums: list[tuple[float, int]] | None = None,
    group_loop_delta_tensors: list[list[torch.Tensor]] | None = None,
    group_token_loop_sum_tensors: list[tuple[torch.Tensor | None, int]] | None = None,
    loop_count_override: int | None = None,
    early_stop_eps_override: float | None = None,
    saved_loop_active_idx: list[torch.Tensor | None] | None = None,
    capture_loop_active_idx: list[torch.Tensor | None] | None = None,
    group_halt_flip_stats: list[tuple[float, int]] | None = None,
    group_idx: int = -1,
) -> torch.Tensor:
    del ev_m_c, grad_ev_accum  # Root workspace carries memory-enriched evidence directly in W=1.
    mc = root_r_c.shape[0]
    use_sub_ckpt = engine.gradient_checkpointing and torch.is_grad_enabled()
    do_record_moe = (
        (engine.training and torch.is_grad_enabled())
        if record_moe_stats is None
        else bool(record_moe_stats)
    )
    if kv_slices_5 is None and kv_ws is None:
        assert ev_full is not None and pos_full is not None
        kv_ws = ArchiveKVWorkspace(engine, ev_full, pos_full, need_kv=False)

    r_anchor = root_r_c[:, None, :]
    r = r_anchor
    g = g1_c[:, None, :]
    c = c1_c[:, None, :, :]
    pos1c = pos_m_c[:, None]

    num_loops = max(1, int(getattr(engine, "sweep2_num_loops", 1)))
    if loop_count_override is not None:
        num_loops = max(1, min(num_loops, int(loop_count_override)))
    bptt_loops = max(1, int(getattr(engine, "sweep2_bptt_loops", 2)))
    anchor_alpha = float(getattr(engine, "sweep2_loop_anchor_alpha", 0.25))
    early_stop_eps = (
        float(early_stop_eps_override)
        if early_stop_eps_override is not None
        else float(getattr(engine, "sweep2_early_stop_eps", 0.0))
    )
    grad_outer = torch.is_grad_enabled()
    grad_start_loop = max(0, num_loops - bptt_loops) if grad_outer else num_loops
    cache_start_loop = 0 if early_stop_eps > 0.0 else max(0, num_loops - bptt_loops)
    is_bwd_replay = (
        loop_count_override is not None
        and executed_loop_counts is None
        and group_loop_deltas is None
        and group_token_loop_sums is None
        and group_loop_delta_tensors is None
        and group_token_loop_sum_tensors is None
    )
    need_deltas = not is_bwd_replay and (
        not grad_outer
        or early_stop_eps > 0.0
        or group_loop_deltas is not None
        or group_loop_delta_tensors is not None
    )
    delta_tensors: list[torch.Tensor] = []
    converged = (
        torch.zeros(mc, dtype=torch.bool, device=r.device)
        if early_stop_eps > 0.0 and num_loops > 1 and saved_loop_active_idx is None
        else None
    )
    token_loop_counts = (
        torch.zeros(mc, dtype=torch.int32, device=r.device)
        if (converged is not None and not is_bwd_replay)
        else None
    )
    replay_tok_loop_total = 0
    track_replay_flips = (
        saved_loop_active_idx is not None
        and early_stop_eps > 0.0
        and num_loops > 1
        and not is_bwd_replay
    )
    live_replay_conv = (
        torch.zeros(mc, dtype=torch.bool, device=r.device)
        if track_replay_flips
        else None
    )
    halt_flip_sum = 0.0
    halt_flip_steps = 0
    executed_loops = 0
    controller = engine.core.controller
    use_traj_refinement = bool(getattr(controller, "loop_refinement", False))
    traj_slots: list[torch.Tensor] = []

    for loop_i in range(num_loops):
        active_idx: torch.Tensor | None = None
        if loop_i > 1:
            if saved_loop_active_idx is not None:
                active_idx = (
                    saved_loop_active_idx[loop_i]
                    if loop_i < len(saved_loop_active_idx)
                    else None
                )
            elif converged is not None:
                cand_active = torch.nonzero(~converged, as_tuple=False).flatten()
                n_act = int(cand_active.numel())
                if n_act == 0:
                    break
                if n_act < mc:
                    active_idx = cand_active
        if capture_loop_active_idx is not None:
            capture_loop_active_idx.append(active_idx)

        r_frozen, g_frozen, c_frozen = r, g, c
        need_step_delta = num_loops > 1 and (
            need_deltas
            or (converged is not None and loop_i < num_loops - 1)
            or (track_replay_flips and loop_i < num_loops - 1)
        )
        r_prev = r.detach() if need_step_delta else None
        if loop_i > 0:
            if not use_traj_refinement:
                learned_alpha = controller.loop_anchor_alpha(loop_i)
                if learned_alpha is not None:
                    a_f = learned_alpha.to(dtype=r.dtype)
                    r = (1.0 - a_f) * r + a_f * r_anchor
                elif anchor_alpha > 0.0:
                    r = (1.0 - anchor_alpha) * r + anchor_alpha * r_anchor
            if grad_outer and loop_i == grad_start_loop:
                r = r.detach()
                g = g.detach()
                c = c.detach()
                r_frozen = r_frozen.detach()
                g_frozen = g_frozen.detach()
                c_frozen = c_frozen.detach()
                if traj_slots:
                    traj_slots = [t.detach() for t in traj_slots]
        loop_grad = grad_outer and (loop_i >= grad_start_loop)

        with torch.set_grad_enabled(loop_grad):
            traj_bank_full = torch.cat(traj_slots, dim=2) if traj_slots else None
            if active_idx is not None:
                r_work = r.index_select(0, active_idx)
                g_work = g.index_select(0, active_idx)
                c_work = c.index_select(0, active_idx)
                pos_work = pos1c.index_select(0, active_idx)
                traj_work = (
                    traj_bank_full.index_select(0, active_idx)
                    if traj_bank_full is not None
                    else None
                )
                subplan = (
                    _build_active_attn_subplan(mc, active_idx, kv_ranges, cq, kv_ws, r.device)
                    if (kv_slices_5 is None and kv_ranges is not None)
                    else None
                )
            else:
                r_work, g_work, c_work = r, g, c
                pos_work = pos1c
                traj_work = traj_bank_full
                subplan = None

            m_work = int(r_work.shape[0])
            r_in, g_in, c_in = r_work, g_work, c_work
            step_emb = controller.loop_step_embedding(loop_i, r_work.dtype)
            if step_emb is not None:
                r_work = r_work + step_emb
            for si in range(5):
                blk: DonorBlock = engine.core.procedure[str(PROCEDURE[si])]
                q_emb = controller.loop_query_embedding(loop_i, si, r_work.dtype)
                r_q = (r_work + q_emb) if q_emb is not None else r_work
                qc, gatec = blk.self_attn.query(
                    blk.input_layernorm(r_q + 0.1 * g_work), pos_work, engine.core.inv_freq
                )
                if kv_slices_5 is not None:
                    ks, vs = kv_slices_5[si]
                    if active_idx is not None:
                        q_full = qc.new_zeros((mc, 8, 256))
                        q_full = q_full.index_copy(0, active_idx, qc[:, 0])
                        temp_full = flash_attn_varlen_func(
                            q_full,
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
                        tempc = temp_full.index_select(0, active_idx).unsqueeze(1)
                    else:
                        tempc = flash_attn_varlen_func(
                            qc[:, 0].contiguous(),
                            ks,
                            vs,
                            cu_seqlens_q=cq,
                            cu_seqlens_k=ck,
                            max_seqlen_q=mq,
                            max_seqlen_k=mk,
                            dropout_p=0.0,
                            softmax_scale=1.0 / 16.0,
                            causal=True,
                        ).unsqueeze(1)
                else:
                    assert kv_ws is not None and kv_ranges is not None
                    use_cache_key = (
                        group_idx >= 0
                        and kv_ws.attn_cache is not None
                        and (
                            (kv_ws.attn_cache.capturing and loop_i >= cache_start_loop)
                            or (not kv_ws.attn_cache.capturing and loop_grad)
                        )
                    )
                    kv_ws.attn_cache_key = ("s2", group_idx, loop_i, si) if use_cache_key else None
                    try:
                        if subplan is not None:
                            total_sub_q, sub_kv, sub_cq, sub_ck, sub_mq, sub_mk, rel_t = subplan
                            if rel_t is None:
                                tempc = archive_tiled_attn(
                                    qc[:, 0].contiguous(),
                                    kv_ws,
                                    si,
                                    sub_kv,
                                    sub_cq,
                                    sub_ck,
                                    sub_mq,
                                    sub_mk,
                                ).unsqueeze(1)
                            else:
                                q_sub = qc.new_zeros((total_sub_q, 8, 256))
                                q_sub = q_sub.index_copy(0, rel_t, qc[:, 0])
                                temp_sub = archive_tiled_attn(
                                    q_sub,
                                    kv_ws,
                                    si,
                                    sub_kv,
                                    sub_cq,
                                    sub_ck,
                                    sub_mq,
                                    sub_mk,
                                )
                                tempc = temp_sub.index_select(0, rel_t).unsqueeze(1)
                        else:
                            tempc = archive_tiled_attn(
                                qc[:, 0].contiguous(), kv_ws, si, kv_ranges, cq, ck, mq, mk
                            ).unsqueeze(1)
                    finally:
                        kv_ws.attn_cache_key = None

                def _post_s2(
                    rc: torch.Tensor,
                    gc: torch.Tensor,
                    cc: torch.Tensor,
                    p1c: torch.Tensor,
                    q_in: torch.Tensor,
                    gate_in: torch.Tensor,
                    t_in: torch.Tensor,
                    traj_in: torch.Tensor | None = None,
                    fixed_idx_in: torch.Tensor | None = None,
                    b_mod: DonorBlock = blk,
                    step_i: int = si,
                    rec_moe: bool = do_record_moe and loop_grad,
                    l_idx: int = loop_i,
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    ms = rc.shape[0]
                    bank = controller.local_bank_root(rc, gc, cc, traj_in)
                    n_slots = int(bank.shape[2])
                    lk, lv = b_mod.self_attn.key_value(
                        b_mod.input_layernorm(bank),
                        p1c[..., None].expand(ms, 1, n_slots),
                        engine.core.inv_freq,
                    )
                    local = _local_gqa_attention(
                        q_in.reshape(ms, 8, 1, 256),
                        lk.reshape(ms, n_slots, 2, 256),
                        lv.reshape(ms, n_slots, 2, 256),
                        None,
                    ).reshape(ms, 1, 8, 256)
                    gated = controller.mix_heads_gated(
                        rc, gc, t_in, local, gate_in, step_i
                    )
                    o_out = b_mod.self_attn.o_proj(gated.reshape(ms, 1, 2048))
                    u, normed_u = _add_donor_norm(rc, o_out, b_mod.post_attention_layernorm)
                    mlp_out = b_mod.mlp(normed_u)
                    if engine.sweep2_moe is not None and engine.enable_sweep2_moe:
                        mlp_out = mlp_out + engine.sweep2_moe.forward_block(
                            step_i,
                            u,
                            normed_u,
                            loop_idx=l_idx,
                            record_stats=rec_moe,
                            fixed_top_idx=fixed_idx_in,
                            out_top_idx=moe_capture_idx,
                        )
                    rn_o = u + mlp_out
                    gn_o = controller.update_goals_root(rc, gc)
                    cn_o = controller.write_scratch(rn_o, gc, cc)
                    return rn_o, gn_o, cn_o

                moe_slot = loop_i * 5 + si
                cand_saved_idx = (
                    moe_saved_idx[moe_slot]
                    if (moe_saved_idx is not None and moe_slot < len(moe_saved_idx))
                    else None
                )
                step_saved_idx = (
                    cand_saved_idx
                    if (cand_saved_idx is not None and int(cand_saved_idx.shape[0]) == m_work)
                    else None
                )
                sub_ckpt_limit = 4096
                if use_sub_ckpt and loop_grad and m_work > sub_ckpt_limit:
                    r_p, g_p, c_p = [], [], []
                    for s in range(0, m_work, sub_ckpt_limit):
                        e = min(s + sub_ckpt_limit, m_work)
                        sub_fixed = step_saved_idx[s:e] if step_saved_idx is not None else None
                        sub_traj = traj_work[s:e] if traj_work is not None else None
                        rs, gs, cs = checkpoint(
                            _post_s2,
                            r_work[s:e],
                            g_work[s:e],
                            c_work[s:e],
                            pos_work[s:e],
                            qc[s:e],
                            gatec[s:e],
                            tempc[s:e],
                            sub_traj,
                            sub_fixed,
                            use_reentrant=False,
                        )
                        r_p.append(rs)
                        g_p.append(gs)
                        c_p.append(cs)
                    r_work = torch.cat(r_p, dim=0)
                    g_work = torch.cat(g_p, dim=0)
                    c_work = torch.cat(c_p, dim=0)
                elif use_sub_ckpt and loop_grad and moe_capture_idx is None and m_work > 1024:
                    r_work, g_work, c_work = checkpoint(
                        _post_s2,
                        r_work,
                        g_work,
                        c_work,
                        pos_work,
                        qc,
                        gatec,
                        tempc,
                        traj_work,
                        step_saved_idx,
                        use_reentrant=False,
                    )
                else:
                    r_work, g_work, c_work = _post_s2(
                        r_work, g_work, c_work, pos_work, qc, gatec, tempc, traj_work, step_saved_idx
                    )

            if use_traj_refinement and loop_i > 0:
                r_work, g_work, c_work = controller.apply_loop_refinement(
                    loop_i, r_in, g_in, c_in, r_work, g_work, c_work
                )

            if active_idx is not None:
                r = r_frozen.index_copy(0, active_idx, r_work)
                g = g_frozen.index_copy(0, active_idx, g_work)
                c = c_frozen.index_copy(0, active_idx, c_work)
            else:
                r, g, c = r_work, g_work, c_work

            if use_traj_refinement and loop_i < num_loops - 1:
                traj_slots.append(controller.trajectory_snapshot(r, g))

        executed_loops = loop_i + 1
        if saved_loop_active_idx is not None and not is_bwd_replay:
            replay_tok_loop_total += m_work
        if token_loop_counts is not None:
            if loop_i == 0:
                token_loop_counts.fill_(1)
            else:
                token_loop_counts.add_((~converged).to(torch.int32))
        if r_prev is not None and loop_i > 0:
            if active_idx is not None:
                r_prev_w = r_prev.index_select(0, active_idx)
                rel_w = (r_work.detach() - r_prev_w).float().norm(dim=(1, 2)) / (
                    r_work.detach().float().norm(dim=(1, 2)) + 1e-6
                )
                if need_deltas:
                    delta_tensors.append(rel_w.sum() / float(max(mc, 1)))
                if converged is not None:
                    newly_conv = rel_w < early_stop_eps
                    converged = converged.clone()
                    converged.index_copy_(0, active_idx, newly_conv)
                if live_replay_conv is not None and (loop_i + 1) < len(saved_loop_active_idx):
                    prev_active_conv = live_replay_conv.index_select(0, active_idx)
                    live_replay_conv = live_replay_conv.clone()
                    live_replay_conv.index_copy_(
                        0, active_idx, prev_active_conv | (rel_w < early_stop_eps)
                    )
                    next_act = saved_loop_active_idx[loop_i + 1]
                    if next_act is None:
                        saved_next_conv = torch.zeros(mc, dtype=torch.bool, device=r.device)
                    else:
                        saved_next_conv = torch.ones(mc, dtype=torch.bool, device=r.device)
                        saved_next_conv.index_fill_(0, next_act, False)
                    halt_flip_sum += float((live_replay_conv != saved_next_conv).float().mean().item())
                    halt_flip_steps += 1
            else:
                rel_per_item = (r.detach() - r_prev).float().norm(dim=(1, 2)) / (
                    r.detach().float().norm(dim=(1, 2)) + 1e-6
                )
                if need_deltas:
                    delta_tensors.append(rel_per_item.mean())
                if converged is not None:
                    converged = converged | (rel_per_item < early_stop_eps)
                if live_replay_conv is not None and (loop_i + 1) < len(saved_loop_active_idx):
                    live_replay_conv = live_replay_conv | (rel_per_item < early_stop_eps)
                    next_act = saved_loop_active_idx[loop_i + 1]
                    if next_act is None:
                        saved_next_conv = torch.zeros(mc, dtype=torch.bool, device=r.device)
                    else:
                        saved_next_conv = torch.ones(mc, dtype=torch.bool, device=r.device)
                        saved_next_conv.index_fill_(0, next_act, False)
                    halt_flip_sum += float((live_replay_conv != saved_next_conv).float().mean().item())
                    halt_flip_steps += 1

    if not is_bwd_replay:
        if group_loop_delta_tensors is not None:
            group_loop_delta_tensors.append(delta_tensors)
            loop_deltas: list[float] = []
        else:
            loop_deltas = (
                [float(x) for x in torch.stack(delta_tensors).tolist()]
                if delta_tensors
                else []
            )
        if executed_loop_counts is not None:
            executed_loop_counts.append(executed_loops)
        if group_loop_deltas is not None and group_loop_delta_tensors is None:
            group_loop_deltas.append(loop_deltas)
        if group_token_loop_sum_tensors is not None:
            tok_sum_t = (
                token_loop_counts.float().sum()
                if token_loop_counts is not None
                else (
                    torch.tensor(float(replay_tok_loop_total), dtype=torch.float32, device=r.device)
                    if saved_loop_active_idx is not None
                    else None
                )
            )
            group_token_loop_sum_tensors.append((tok_sum_t, mc))
        elif group_token_loop_sums is not None:
            tok_sum = (
                float(token_loop_counts.float().sum().item())
                if token_loop_counts is not None
                else (
                    float(replay_tok_loop_total)
                    if saved_loop_active_idx is not None
                    else float(executed_loops * mc)
                )
            )
            group_token_loop_sums.append((tok_sum, mc))
        if group_halt_flip_stats is not None:
            group_halt_flip_stats.append((halt_flip_sum, halt_flip_steps))
        else:
            engine.last_sweep2_halt_flip_rate = (
                halt_flip_sum / float(halt_flip_steps) if halt_flip_steps > 0 else 0.0
            )
        if group_loop_delta_tensors is None:
            engine.last_sweep2_loop_deltas = loop_deltas
        engine.last_sweep2_executed_loops = executed_loops

    return engine.core.final_norm(engine.core.controller.terminal_read_root(r, g, c))


def _run_sweep2_no_grad_pass(
    engine,
    ev_in: torch.Tensor,
    rr_in: torch.Tensor,
    g1_in: torch.Tensor,
    c1_in: torch.Tensor,
    pos_all: torch.Tensor,
    pos_m: torch.Tensor,
    groups: list,
    otf_threshold: int,
    shared_kv_box: list | None,
    *,
    capture_moe_routing: bool,
    executed_loop_counts: list[int] | None = None,
    group_loop_deltas: list[list[float]] | None = None,
    group_token_loop_sums: list[tuple[float, int]] | None = None,
    group_loop_active_idx: list[list[torch.Tensor | None]] | None = None,
    saved_group_active_idx: list[list[torch.Tensor | None]] | None = None,
    saved_moe_groups: list[list[torch.Tensor]] | None = None,
    saved_loop_counts: list[int] | None = None,
    group_halt_flip_stats: list[tuple[float, int]] | None = None,
    attn_cache: AttnFwdCache | None = None,
) -> tuple[torch.Tensor, list[list[torch.Tensor]] | None]:
    n_ev = int(ev_in.shape[0])
    m_total = int(rr_in.shape[0])
    dev = ev_in.device
    hidden_o = torch.empty((m_total, HIDDEN), dtype=ev_in.dtype, device=dev)

    ka_list: list[torch.Tensor] | None = None
    va_list: list[torch.Tensor] | None = None
    if n_ev <= otf_threshold:
        if shared_kv_box:
            ka_list, va_list = shared_kv_box[0]
        else:
            ka_list, va_list = engine._project_archive_no_grad(ev_in, pos_all)

    ws = ArchiveKVWorkspace(
        engine,
        ev_in,
        pos_all,
        ka_list=ka_list,
        va_list=va_list,
        need_kv=False,
        attn_cache=attn_cache,
    )
    has_moe = capture_moe_routing and engine.sweep2_moe is not None and engine.enable_sweep2_moe
    moe_group_idx: list[list[torch.Tensor]] | None = [] if has_moe else None
    ev_empty = ev_in[:0]
    delta_t_groups: list[list[torch.Tensor]] | None = (
        [] if group_loop_deltas is not None else None
    )
    tok_sum_t_groups: list[tuple[torch.Tensor | None, int]] | None = (
        [] if group_token_loop_sums is not None else None
    )
    local_exec_counts: list[int] = (
        executed_loop_counts if executed_loop_counts is not None else []
    )

    with torch.no_grad():
        for g_idx, (m_start, m_end, kv_ranges, cq, ck, mq, mk) in enumerate(groups):
            cap_g: list[torch.Tensor] | None = [] if has_moe else None
            cap_act: list[torch.Tensor | None] | None = (
                [] if group_loop_active_idx is not None else None
            )
            replayed_act = (
                saved_group_active_idx[g_idx]
                if (saved_group_active_idx is not None and g_idx < len(saved_group_active_idx))
                else None
            )
            replayed_moe = (
                saved_moe_groups[g_idx]
                if (saved_moe_groups is not None and g_idx < len(saved_moe_groups))
                else None
            )
            replayed_loops = (
                saved_loop_counts[g_idx]
                if (saved_loop_counts is not None and g_idx < len(saved_loop_counts))
                else None
            )
            hidden_o[m_start:m_end].copy_(
                engine._eval_sweep2_chunk(
                    ev_empty,
                    rr_in[m_start:m_end],
                    g1_in[m_start:m_end],
                    c1_in[m_start:m_end],
                    pos_m[m_start:m_end],
                    None,
                    cq,
                    ck,
                    mq,
                    mk,
                    kv_ws=ws,
                    kv_ranges=kv_ranges,
                    record_moe_stats=(engine.training if capture_moe_routing else False),
                    moe_saved_idx=replayed_moe,
                    moe_capture_idx=cap_g if replayed_moe is None else None,
                    executed_loop_counts=local_exec_counts,
                    group_loop_delta_tensors=delta_t_groups,
                    group_token_loop_sum_tensors=tok_sum_t_groups,
                    loop_count_override=replayed_loops,
                    saved_loop_active_idx=replayed_act,
                    capture_loop_active_idx=cap_act if replayed_act is None else None,
                    group_halt_flip_stats=group_halt_flip_stats,
                    group_idx=g_idx,
                )
            )
            if moe_group_idx is not None:
                if replayed_moe is not None:
                    moe_group_idx.append(list(replayed_moe))
                elif cap_g is not None:
                    moe_group_idx.append(cap_g)
            if group_loop_active_idx is not None:
                if replayed_act is not None:
                    group_loop_active_idx.append(list(replayed_act))
                elif cap_act is not None:
                    group_loop_active_idx.append(cap_act)

        if delta_t_groups is not None or tok_sum_t_groups is not None:
            flat_scalars: list[torch.Tensor] = []
            if delta_t_groups is not None:
                for dt_list in delta_t_groups:
                    flat_scalars.extend(dt_list)
            if tok_sum_t_groups is not None:
                for ts_t, _mc in tok_sum_t_groups:
                    if ts_t is not None:
                        flat_scalars.append(ts_t)
            host_vals = (
                [float(v) for v in torch.stack(flat_scalars).cpu().tolist()]
                if flat_scalars
                else []
            )
            cursor = 0
            if delta_t_groups is not None and group_loop_deltas is not None:
                for dt_list in delta_t_groups:
                    n_d = len(dt_list)
                    group_loop_deltas.append(host_vals[cursor : cursor + n_d])
                    cursor += n_d
            if tok_sum_t_groups is not None and group_token_loop_sums is not None:
                for g_idx, (ts_t, mc_g) in enumerate(tok_sum_t_groups):
                    if ts_t is not None:
                        tok_sum_val = host_vals[cursor]
                        cursor += 1
                    else:
                        tok_sum_val = float(local_exec_counts[g_idx] * mc_g)
                    group_token_loop_sums.append((tok_sum_val, mc_g))

    ws.release_scratch()
    del ka_list, va_list
    return hidden_o, moe_group_idx


class _ChunkedSweep2Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        ev_in: torch.Tensor,
        rr_in: torch.Tensor,
        g1_in: torch.Tensor,
        c1_in: torch.Tensor,
        _trigger: torch.Tensor,
        engine,
        packed: PackedBatch,
        pos_m: torch.Tensor,
        groups: list,
        otf_threshold: int,
        shared_kv_box: list | None,
        attn_cache: AttnFwdCache | None = None,
    ):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(ev_in, rr_in, g1_in, pos_m)
        ctx.engine = engine
        ctx.packed = packed
        ctx.groups = groups
        ctx.otf_threshold = otf_threshold
        ctx.shared_kv_box = shared_kv_box
        ctx.attn_cache = attn_cache
        ctx.early_stop_eps = float(getattr(engine, "sweep2_early_stop_eps", 0.0))
        engine.last_sweep2_loop_deltas = []
        engine.last_sweep2_executed_loop_counts = []
        executed_loop_counts: list[int] = []
        group_loop_deltas: list[list[float]] = []
        group_token_loop_sums: list[tuple[float, int]] = []
        replay_state = getattr(engine, "_sweep2_replay", None)
        replay_mode = getattr(engine, "_sweep2_replay_mode", "") if replay_state is not None else ""
        use_chunk_replay = replay_mode == "replay" and isinstance(replay_state, dict) and replay_state.get("path") == "chunked"
        ext_active_idx = (
            replay_state.get("group_loop_active_idx")
            if (use_chunk_replay and replay_state.get("replay_halt", True))
            else None
        )
        ext_moe_idx = (
            replay_state.get("moe_group_idx")
            if (use_chunk_replay and replay_state.get("replay_moe", True))
            else None
        )
        ext_loop_counts = (
            replay_state.get("executed_loop_counts")
            if (ext_active_idx is not None)
            else None
        )
        group_loop_active_idx: list[list[torch.Tensor | None]] | None = (
            [] if (ctx.early_stop_eps > 0.0 or ext_active_idx is not None) else None
        )
        group_halt_flip_stats: list[tuple[float, int]] = []
        hidden_o, moe_group_idx = _run_sweep2_no_grad_pass(
            engine,
            ev_in,
            rr_in,
            g1_in,
            c1_in,
            packed.positions,
            pos_m,
            groups,
            otf_threshold,
            shared_kv_box,
            capture_moe_routing=True,
            executed_loop_counts=executed_loop_counts,
            group_loop_deltas=group_loop_deltas,
            group_token_loop_sums=group_token_loop_sums,
            group_loop_active_idx=group_loop_active_idx,
            saved_group_active_idx=ext_active_idx,
            saved_moe_groups=ext_moe_idx,
            saved_loop_counts=ext_loop_counts,
            group_halt_flip_stats=group_halt_flip_stats,
            attn_cache=attn_cache,
        )
        engine.last_sweep2_loop_deltas = [delta for values in group_loop_deltas for delta in values]
        engine.last_sweep2_executed_loop_counts = list(executed_loop_counts)
        engine.last_sweep2_executed_loops = max(executed_loop_counts, default=0)
        tot_tok = sum(n for _, n in group_token_loop_sums)
        engine.last_sweep2_mean_token_loops = (
            sum(s for s, _ in group_token_loop_sums) / max(tot_tok, 1)
        )
        tot_flip_sum = sum(fs for fs, _ in group_halt_flip_stats)
        tot_flip_steps = sum(fn for _, fn in group_halt_flip_stats)
        engine.last_sweep2_halt_flip_rate = (
            tot_flip_sum / float(tot_flip_steps) if tot_flip_steps > 0 else 0.0
        )
        ctx.executed_loop_counts = executed_loop_counts
        ctx.group_loop_active_idx = group_loop_active_idx
        c1_to_cpu = bool(c1_in.is_cuda and len(groups) > 1 and int(ev_in.shape[0]) > 131072 and int(c1_in.shape[0]) > 98304)
        if len(groups) <= 1:
            ctx.c1_chunks = [c1_in.detach()]
        elif c1_to_cpu:
            ctx.c1_chunks = [c1_in[ms:me].detach().cpu() for ms, me, *_ in groups]
        else:
            ctx.c1_chunks = [c1_in[ms:me].detach().clone() for ms, me, *_ in groups]
        ctx.moe_group_idx = moe_group_idx
        return hidden_o

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_hidden: torch.Tensor | None):
        ev_in, rr_in, g1_in, pos_m = ctx.saved_tensors
        engine = ctx.engine
        packed: PackedBatch = ctx.packed
        groups: list = ctx.groups
        otf_threshold: int = ctx.otf_threshold
        shared_kv_box: list | None = ctx.shared_kv_box
        attn_cache: AttnFwdCache | None = getattr(ctx, "attn_cache", None)
        c1_chunks: list[torch.Tensor | None] = ctx.c1_chunks
        saved_moe_groups: list[list[torch.Tensor] | None] | None = ctx.moe_group_idx
        executed_loop_counts: list[int] = ctx.executed_loop_counts
        saved_early_stop_eps: float = ctx.early_stop_eps
        saved_group_active_idx: list[list[torch.Tensor | None] | None] | None = (
            ctx.group_loop_active_idx
        )
        ctx.engine = None
        ctx.packed = None
        ctx.groups = None
        ctx.shared_kv_box = None
        ctx.attn_cache = None
        ctx.c1_chunks = None
        ctx.executed_loop_counts = None
        ctx.group_loop_active_idx = None
        ctx.moe_group_idx = None
        if attn_cache is not None:
            attn_cache.capturing = False

        if grad_hidden is None:
            if attn_cache is not None:
                attn_cache.clear_prefix("s2")
            return None, None, None, None, None, None, None, None, None, None, None, None

        need_ev = bool(ctx.needs_input_grad[0])
        need_rr = bool(ctx.needs_input_grad[1])
        need_g1 = bool(ctx.needs_input_grad[2])
        need_c1 = bool(ctx.needs_input_grad[3])
        need_kv = need_ev or engine._any_proc_kv_param_requires_grad()
        n_ev = int(ev_in.shape[0])
        pos_all = packed.positions

        if need_rr or need_g1 or need_c1:
            n_ev_m_bytes = rr_in.numel() * rr_in.element_size()
        else:
            n_ev_m_bytes = 0
        c1_on_cpu = bool(
            need_c1
            and ev_in.is_cuda
            and len(groups) > 1
            and n_ev > 131072
            and int(rr_in.shape[0]) > 98304
        )
        grad_rr = torch.empty_like(rr_in) if need_rr else None
        grad_g1 = torch.empty_like(g1_in) if need_g1 else None
        grad_c1_chunks: list[torch.Tensor | None] | None = (
            [None] * len(groups) if need_c1 else None
        )
        grad_ev = torch.zeros_like(ev_in) if (need_ev and n_ev > 262144) else None

        ka_list: list[torch.Tensor] | None = None
        va_list: list[torch.Tensor] | None = None
        if n_ev <= otf_threshold:
            kv_bytes = 5 * 2 * n_ev * 2 * 256 * 2
            box_is_cpu = bool(
                shared_kv_box and shared_kv_box[0][0] and not shared_kv_box[0][0][0].is_cuda
            )
            if box_is_cpu and shared_kv_box:
                ka_list, va_list = shared_kv_box[0]
            else:
                keep_kv_gpu = n_ev <= 131072
                if not keep_kv_gpu and ev_in.is_cuda:
                    free_b, _ = torch.cuda.mem_get_info(ev_in.device)
                    cached_unused = torch.cuda.memory_reserved(ev_in.device) - torch.cuda.memory_allocated(ev_in.device)
                    avail_b = free_b + max(0, cached_unused)
                    m_bytes = n_ev_m_bytes * 6
                    extra_need = (kv_bytes if need_kv else 0) + (0 if shared_kv_box else kv_bytes) + m_bytes + 4_500_000_000
                    keep_kv_gpu = avail_b >= extra_need
                if keep_kv_gpu:
                    if shared_kv_box:
                        ka_list, va_list = shared_kv_box[0]
                    else:
                        ka_list, va_list = engine._project_archive_no_grad(ev_in, pos_all)
                elif shared_kv_box:
                    # Offload cached forward KV to pinned CPU RAM (45+ GiB/s PCIe 5.0 H2D)
                    # before allocating grad_ka_list/grad_va_list, freeing ~2.5 GiB VRAM with
                    # zero OOM risk and zero fallback to slow on-the-fly K/V reprojection.
                    ka_gpu, va_gpu = shared_kv_box.pop()
                    ka_list, va_list = offload_kv_to_pinned_cpu(ka_gpu, va_gpu)
                    del ka_gpu, va_gpu
                    shared_kv_box.append((ka_list, va_list))
                else:
                    ka_list, va_list = engine._project_archive_no_grad(
                        ev_in, pos_all, to_pinned_cpu=True
                    )

        ws = ArchiveKVWorkspace(
            engine,
            ev_in,
            pos_all,
            ka_list=ka_list,
            va_list=va_list,
            need_kv=need_kv,
            grad_ev=grad_ev,
            attn_cache=attn_cache,
        )
        del ka_list, va_list
        ev_empty = ev_in[:0]

        try:
            for g_i in range(len(groups) - 1, -1, -1):
                m_start, m_end, kv_ranges, cq, ck, mq, mk = groups[g_i]
                rr_c = rr_in[m_start:m_end].detach().requires_grad_(need_rr)
                g1_c = g1_in[m_start:m_end].detach().requires_grad_(need_g1)
                c1_raw = c1_chunks[g_i]
                c1_chunks[g_i] = None
                assert c1_raw is not None
                if c1_raw.device != ev_in.device:
                    c1_raw = c1_raw.to(ev_in.device, non_blocking=True)
                c1_c = c1_raw.requires_grad_(need_c1)
                del c1_raw
                saved_g = None
                if saved_moe_groups is not None:
                    saved_g = saved_moe_groups[g_i]
                    saved_moe_groups[g_i] = None
                saved_act_g = None
                if saved_group_active_idx is not None:
                    saved_act_g = saved_group_active_idx[g_i]
                    saved_group_active_idx[g_i] = None

                with torch.enable_grad():
                    h_c = engine._eval_sweep2_chunk(
                        ev_empty,
                        rr_c,
                        g1_c,
                        c1_c,
                        pos_m[m_start:m_end],
                        None,
                        cq,
                        ck,
                        mq,
                        mk,
                        kv_ws=ws,
                        kv_ranges=kv_ranges,
                        record_moe_stats=False,
                        moe_saved_idx=saved_g,
                        loop_count_override=executed_loop_counts[g_i],
                        early_stop_eps_override=saved_early_stop_eps,
                        saved_loop_active_idx=saved_act_g,
                        group_idx=g_i,
                    )
                    if h_c.requires_grad:
                        torch.autograd.backward(h_c, grad_hidden[m_start:m_end])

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
                if grad_c1_chunks is not None:
                    gc1_t = (
                        c1_c.grad if c1_c.grad is not None else torch.zeros_like(c1_c)
                    )
                    grad_c1_chunks[g_i] = gc1_t.cpu() if c1_on_cpu else gc1_t
                del rr_c, g1_c, c1_c, h_c, saved_g
        finally:
            if attn_cache is not None:
                attn_cache.clear_prefix("s2")
            ws.release_scratch()
        del rr_in, g1_in, c1_chunks, pos_m, grad_hidden, saved_moe_groups

        if need_ev and grad_ev is None:
            grad_ev = torch.zeros_like(ev_in)
        if need_kv and ws.grad_ka_list is not None and ws.grad_va_list is not None:
            engine._backward_archive_kv(
                ev_in, pos_all, ws.grad_ka_list, ws.grad_va_list, grad_ev
            )
        ws.grad_ka_list = None
        ws.grad_va_list = None
        if grad_c1_chunks is not None:
            grad_c1 = (
                grad_c1_chunks[0]
                if len(grad_c1_chunks) == 1
                else torch.cat([g for g in grad_c1_chunks if g is not None], dim=0)
            )
            if c1_on_cpu:
                grad_c1 = grad_c1.to(ev_in.device)
        else:
            grad_c1 = None
        del grad_c1_chunks
        return grad_ev, grad_rr, grad_g1, grad_c1, None, None, None, None, None, None, None, None


def run_chunked_sweep2(
    engine,
    evidence: torch.Tensor,
    root_r: torch.Tensor,
    g1_m: torch.Tensor,
    c1_m: torch.Tensor,
    packed: PackedBatch,
    schedule: Sweep2Schedule,
    shared_kv_box: list[tuple[list[torch.Tensor], list[torch.Tensor]]] | None = None,
    attn_cache: AttnFwdCache | None = None,
) -> torch.Tensor:
    dev = evidence.device
    idx_m = schedule.active_indices
    pos_m = packed.positions[idx_m]
    allow_shared = (not torch.is_grad_enabled()) or bool(engine.gradient_checkpointing)
    groups = engine._build_sweep2_group_specs(schedule, dev, allow_shared_prefix=allow_shared)
    otf_threshold = (
        effective_train_otf_kv_threshold(engine)
        if torch.is_grad_enabled()
        else int(_cfg("ON_THE_FLY_KV_THRESHOLD", ON_THE_FLY_KV_THRESHOLD))
    )

    if not torch.is_grad_enabled():
        replay_state = getattr(engine, "_sweep2_replay", None)
        replay_mode = getattr(engine, "_sweep2_replay_mode", "") if replay_state is not None else ""
        do_capture = replay_mode == "capture" and isinstance(replay_state, dict)
        use_chunk_replay = (
            replay_mode == "replay"
            and isinstance(replay_state, dict)
            and replay_state.get("path") == "chunked"
        )
        ext_active_idx = (
            replay_state.get("group_loop_active_idx")
            if (use_chunk_replay and replay_state.get("replay_halt", True))
            else None
        )
        ext_moe_idx = (
            replay_state.get("moe_group_idx")
            if (use_chunk_replay and replay_state.get("replay_moe", True))
            else None
        )
        ext_loop_counts = (
            replay_state.get("executed_loop_counts")
            if (ext_active_idx is not None)
            else None
        )
        executed_loop_counts: list[int] = []
        engine.last_sweep2_loop_deltas = []
        group_loop_deltas: list[list[float]] = []
        group_token_loop_sums: list[tuple[float, int]] = []
        group_halt_flip_stats: list[tuple[float, int]] = []
        cap_active_idx: list[list[torch.Tensor | None]] | None = [] if do_capture else None
        hidden_o, cap_moe_idx = _run_sweep2_no_grad_pass(
            engine,
            evidence,
            root_r,
            g1_m,
            c1_m,
            packed.positions,
            pos_m,
            groups,
            otf_threshold,
            shared_kv_box,
            capture_moe_routing=do_capture,
            executed_loop_counts=executed_loop_counts,
            group_loop_deltas=group_loop_deltas,
            group_token_loop_sums=group_token_loop_sums,
            group_loop_active_idx=cap_active_idx,
            saved_group_active_idx=ext_active_idx,
            saved_moe_groups=ext_moe_idx,
            saved_loop_counts=ext_loop_counts,
            group_halt_flip_stats=group_halt_flip_stats,
            attn_cache=attn_cache,
        )
        engine.last_sweep2_loop_deltas = [delta for values in group_loop_deltas for delta in values]
        engine.last_sweep2_executed_loop_counts = list(executed_loop_counts)
        engine.last_sweep2_executed_loops = max(executed_loop_counts, default=0)
        tot_tok = sum(n for _, n in group_token_loop_sums)
        engine.last_sweep2_mean_token_loops = (
            sum(s for s, _ in group_token_loop_sums) / max(tot_tok, 1)
        )
        tot_flip_sum = sum(fs for fs, _ in group_halt_flip_stats)
        tot_flip_steps = sum(fn for _, fn in group_halt_flip_stats)
        engine.last_sweep2_halt_flip_rate = (
            tot_flip_sum / float(tot_flip_steps) if tot_flip_steps > 0 else 0.0
        )
        if do_capture and isinstance(replay_state, dict):
            replay_state["path"] = "chunked"
            replay_state["executed_loop_counts"] = list(executed_loop_counts)
            replay_state["group_loop_active_idx"] = cap_active_idx
            replay_state["moe_group_idx"] = cap_moe_idx
            replay_state["mean_token_loops"] = float(engine.last_sweep2_mean_token_loops)
        return hidden_o

    if not engine.gradient_checkpointing:
        replay_state = getattr(engine, "_sweep2_replay", None)
        replay_mode = getattr(engine, "_sweep2_replay_mode", "") if replay_state is not None else ""
        do_capture = replay_mode == "capture" and isinstance(replay_state, dict)
        use_chunk_replay = (
            replay_mode == "replay"
            and isinstance(replay_state, dict)
            and replay_state.get("path") == "chunked"
        )
        ext_active_idx = (
            replay_state.get("group_loop_active_idx")
            if (use_chunk_replay and replay_state.get("replay_halt", True))
            else None
        )
        ext_moe_idx = (
            replay_state.get("moe_group_idx")
            if (use_chunk_replay and replay_state.get("replay_moe", True))
            else None
        )
        ext_loop_counts = (
            replay_state.get("executed_loop_counts")
            if (ext_active_idx is not None)
            else None
        )
        projected = engine.project_archive(evidence, packed.positions)
        h_parts = []
        exec_counts: list[int] = []
        tok_loop_sums: list[tuple[float, int]] = []
        halt_flip_stats: list[tuple[float, int]] = []
        cap_active_groups: list[list[torch.Tensor | None]] | None = [] if do_capture else None
        has_moe_cap = do_capture and engine.sweep2_moe is not None and engine.enable_sweep2_moe
        cap_moe_groups: list[list[torch.Tensor]] | None = [] if has_moe_cap else None
        for g_idx, (m_start, m_end, kv_ranges, cq, ck, mq, mk) in enumerate(groups):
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
            replayed_act = (
                ext_active_idx[g_idx]
                if (ext_active_idx is not None and g_idx < len(ext_active_idx))
                else None
            )
            replayed_moe = (
                ext_moe_idx[g_idx]
                if (ext_moe_idx is not None and g_idx < len(ext_moe_idx))
                else None
            )
            replayed_loops = (
                ext_loop_counts[g_idx]
                if (ext_loop_counts is not None and g_idx < len(ext_loop_counts))
                else None
            )
            cap_act_g: list[torch.Tensor | None] | None = [] if cap_active_groups is not None else None
            cap_moe_g: list[torch.Tensor] | None = [] if cap_moe_groups is not None else None
            h_parts.append(
                engine._eval_sweep2_chunk(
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
                    moe_saved_idx=replayed_moe,
                    moe_capture_idx=cap_moe_g if replayed_moe is None else None,
                    executed_loop_counts=exec_counts,
                    group_token_loop_sums=tok_loop_sums,
                    loop_count_override=replayed_loops,
                    saved_loop_active_idx=replayed_act,
                    capture_loop_active_idx=cap_act_g if replayed_act is None else None,
                    group_halt_flip_stats=halt_flip_stats,
                )
            )
            if cap_active_groups is not None and cap_act_g is not None:
                cap_active_groups.append(cap_act_g)
            if cap_moe_groups is not None and cap_moe_g is not None:
                cap_moe_groups.append(cap_moe_g)
        engine.last_sweep2_executed_loop_counts = list(exec_counts)
        engine.last_sweep2_executed_loops = max(exec_counts, default=0)
        tot_tok = sum(n for _, n in tok_loop_sums)
        engine.last_sweep2_mean_token_loops = sum(s for s, _ in tok_loop_sums) / max(tot_tok, 1)
        tot_flip_sum = sum(fs for fs, _ in halt_flip_stats)
        tot_flip_steps = sum(fn for _, fn in halt_flip_stats)
        engine.last_sweep2_halt_flip_rate = (
            tot_flip_sum / float(tot_flip_steps) if tot_flip_steps > 0 else 0.0
        )
        if do_capture and isinstance(replay_state, dict):
            replay_state["path"] = "chunked"
            replay_state["executed_loop_counts"] = list(exec_counts)
            replay_state["group_loop_active_idx"] = cap_active_groups
            replay_state["moe_group_idx"] = cap_moe_groups
            replay_state["mean_token_loops"] = float(engine.last_sweep2_mean_token_loops)
        return torch.cat(h_parts, dim=0)

    any_param_grad = engine._any_sweep2_param_requires_grad()
    trigger = torch.empty(0, device=dev, requires_grad=any_param_grad)
    return _ChunkedSweep2Fn.apply(
        evidence,
        root_r,
        g1_m,
        c1_m,
        trigger,
        engine,
        packed,
        pos_m,
        groups,
        otf_threshold,
        shared_kv_box,
        attn_cache,
    )

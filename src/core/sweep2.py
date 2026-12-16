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
    SWEEP2_TOKEN_CHUNK,
    DonorBlock,
    PackedBatch,
    _add_donor_norm,
    _cfg,
    effective_train_otf_kv_threshold,
)
from src.core.ce_loss import Sweep2Schedule
from src.core.memory import _local_gqa_attention
from src.core.sweep1 import ArchiveKVWorkspace, archive_tiled_attn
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    block: DonorBlock = engine.core.procedure[str(PROCEDURE[index])]
    m = r.shape[0]
    use_ckpt = engine.gradient_checkpointing and torch.is_grad_enabled() and not outer_checkpointed
    token_chunk = int(_cfg("SWEEP2_TOKEN_CHUNK", SWEEP2_TOKEN_CHUNK))

    def _pre_attn(
        rc: torch.Tensor, gc: torch.Tensor, posc: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normed = block.input_layernorm(rc + 0.1 * gc)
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
                record_stats=engine.training and torch.is_grad_enabled(),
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
                use_reentrant=False,
            )
            r_chunks.append(rn)
            g_chunks.append(gn)
            c_chunks.append(cn)
        return torch.cat(r_chunks, dim=0), torch.cat(g_chunks, dim=0), torch.cat(c_chunks, dim=0)
    return _post_attn(r, g, c, positions_m, q, gate, temporal, traj_bank)


def build_sweep2_group_specs(
    schedule: Sweep2Schedule, dev: torch.device
) -> list[tuple[int, int, tuple[tuple[int, int], ...], torch.Tensor, torch.Tensor, int, int]]:
    active_chunk = int(_cfg("SWEEP2_ACTIVE_CHUNK", SWEEP2_ACTIVE_CHUNK))
    k_chunk = int(_cfg("SWEEP2_K_CHUNK", SWEEP2_K_CHUNK))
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
        max_q_g = 0
        max_k_g = 0
        cu_q_g = [0]
        cu_k_g = [0]
        while idx < n_fine:
            es, ra, rb = fine_spans[idx]
            lq = rb - ra
            lk = rb
            if grp_kv and (grp_q + lq > active_chunk or grp_k + lk > k_chunk):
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
    bptt_loops = max(1, int(getattr(engine, "sweep2_bptt_loops", 2)))
    anchor_alpha = float(getattr(engine, "sweep2_loop_anchor_alpha", 0.25))
    early_stop_eps = float(getattr(engine, "sweep2_early_stop_eps", 0.0))
    grad_outer = torch.is_grad_enabled()
    grad_start_loop = max(0, num_loops - bptt_loops) if grad_outer else num_loops
    loop_deltas: list[float] = []
    controller = engine.core.controller
    use_traj_refinement = bool(getattr(controller, "loop_refinement", False))
    traj_slots: list[torch.Tensor] = []

    for loop_i in range(num_loops):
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
                if traj_slots:
                    traj_slots = [t.detach() for t in traj_slots]
        r_prev = r if (not grad_outer and num_loops > 1) else None
        loop_grad = grad_outer and (loop_i >= grad_start_loop)

        with torch.set_grad_enabled(loop_grad):
            r_in, g_in, c_in = r, g, c
            traj_bank = torch.cat(traj_slots, dim=2) if traj_slots else None
            step_emb = controller.loop_step_embedding(loop_i, r.dtype)
            if step_emb is not None:
                r = r + step_emb
            for si in range(5):
                blk: DonorBlock = engine.core.procedure[str(PROCEDURE[si])]
                qc, gatec = blk.self_attn.query(
                    blk.input_layernorm(r + 0.1 * g), pos1c, engine.core.inv_freq
                )
                if kv_slices_5 is not None:
                    ks, vs = kv_slices_5[si]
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
                    tempc = archive_tiled_attn(
                        qc[:, 0].contiguous(), kv_ws, si, kv_ranges, cq, ck, mq, mk
                    ).unsqueeze(1)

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
                            record_stats=rec_moe,
                            fixed_top_idx=fixed_idx_in,
                            out_top_idx=moe_capture_idx,
                        )
                    rn_o = u + mlp_out
                    gn_o = controller.update_goals_root(rc, gc)
                    cn_o = controller.write_scratch(rn_o, gc, cc)
                    return rn_o, gn_o, cn_o

                moe_slot = loop_i * 5 + si
                step_saved_idx = (
                    moe_saved_idx[moe_slot]
                    if (moe_saved_idx is not None and moe_slot < len(moe_saved_idx))
                    else None
                )
                sub_ckpt_limit = 4096
                if use_sub_ckpt and loop_grad and mc > sub_ckpt_limit:
                    r_p, g_p, c_p = [], [], []
                    for s in range(0, mc, sub_ckpt_limit):
                        e = min(s + sub_ckpt_limit, mc)
                        sub_fixed = step_saved_idx[s:e] if step_saved_idx is not None else None
                        sub_traj = traj_bank[s:e] if traj_bank is not None else None
                        rs, gs, cs = checkpoint(
                            _post_s2,
                            r[s:e],
                            g[s:e],
                            c[s:e],
                            pos1c[s:e],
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
                    r, g, c = torch.cat(r_p, dim=0), torch.cat(g_p, dim=0), torch.cat(c_p, dim=0)
                elif use_sub_ckpt and loop_grad and moe_capture_idx is None and mc > 512:
                    r, g, c = checkpoint(
                        _post_s2,
                        r,
                        g,
                        c,
                        pos1c,
                        qc,
                        gatec,
                        tempc,
                        traj_bank,
                        step_saved_idx,
                        use_reentrant=False,
                    )
                else:
                    r, g, c = _post_s2(r, g, c, pos1c, qc, gatec, tempc, traj_bank, step_saved_idx)

            if use_traj_refinement:
                if loop_i > 0:
                    r, g, c = controller.apply_loop_refinement(loop_i, r_in, g_in, c_in, r, g, c)
                if loop_i < num_loops - 1:
                    traj_slots.append(controller.trajectory_snapshot(r, g))

        if r_prev is not None:
            rel_delta = float(
                (r - r_prev).float().norm().item() / (r.float().norm().item() + 1e-6)
            )
            loop_deltas.append(rel_delta)
            if early_stop_eps > 0.0 and loop_i > 0 and rel_delta < early_stop_eps:
                break

    if hasattr(engine, "last_sweep2_loop_deltas"):
        engine.last_sweep2_loop_deltas = loop_deltas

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
        engine, ev_in, pos_all, ka_list=ka_list, va_list=va_list, need_kv=False
    )
    has_moe = capture_moe_routing and engine.sweep2_moe is not None and engine.enable_sweep2_moe
    moe_group_idx: list[list[torch.Tensor]] | None = [] if has_moe else None
    ev_empty = ev_in[:0]

    with torch.no_grad():
        for m_start, m_end, kv_ranges, cq, ck, mq, mk in groups:
            cap_g: list[torch.Tensor] | None = [] if has_moe else None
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
                    moe_capture_idx=cap_g,
                )
            )
            if moe_group_idx is not None and cap_g is not None:
                moe_group_idx.append(cap_g)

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
    ):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(ev_in, rr_in, g1_in, pos_m)
        ctx.engine = engine
        ctx.packed = packed
        ctx.groups = groups
        ctx.otf_threshold = otf_threshold
        ctx.shared_kv_box = shared_kv_box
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
        )
        if len(groups) <= 1:
            ctx.c1_chunks = [c1_in.detach()]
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
        c1_chunks: list[torch.Tensor | None] = ctx.c1_chunks
        saved_moe_groups: list[list[torch.Tensor] | None] | None = ctx.moe_group_idx
        ctx.engine = None
        ctx.packed = None
        ctx.groups = None
        ctx.shared_kv_box = None
        ctx.c1_chunks = None
        ctx.moe_group_idx = None

        if grad_hidden is None:
            return None, None, None, None, None, None, None, None, None, None, None

        need_ev = bool(ctx.needs_input_grad[0])
        need_rr = bool(ctx.needs_input_grad[1])
        need_g1 = bool(ctx.needs_input_grad[2])
        need_c1 = bool(ctx.needs_input_grad[3])
        need_kv = need_ev or engine._any_proc_kv_param_requires_grad()
        n_ev = int(ev_in.shape[0])
        pos_all = packed.positions

        grad_rr = torch.empty_like(rr_in) if need_rr else None
        grad_g1 = torch.empty_like(g1_in) if need_g1 else None
        grad_c1_chunks: list[torch.Tensor | None] | None = (
            [None] * len(groups) if need_c1 else None
        )
        grad_ev = torch.zeros_like(ev_in) if (need_ev and n_ev > 131072) else None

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
            need_kv=need_kv,
            grad_ev=grad_ev,
        )
        del ka_list, va_list
        ev_empty = ev_in[:0]

        for g_i in range(len(groups) - 1, -1, -1):
            m_start, m_end, kv_ranges, cq, ck, mq, mk = groups[g_i]
            rr_c = rr_in[m_start:m_end].detach().requires_grad_(need_rr)
            g1_c = g1_in[m_start:m_end].detach().requires_grad_(need_g1)
            c1_raw = c1_chunks[g_i]
            c1_chunks[g_i] = None
            assert c1_raw is not None
            c1_c = c1_raw.requires_grad_(need_c1)
            del c1_raw
            saved_g = None
            if saved_moe_groups is not None:
                saved_g = saved_moe_groups[g_i]
                saved_moe_groups[g_i] = None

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
                grad_c1_chunks[g_i] = (
                    c1_c.grad if c1_c.grad is not None else torch.zeros_like(c1_c)
                )
            del rr_c, g1_c, c1_c, h_c, saved_g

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
        else:
            grad_c1 = None
        del grad_c1_chunks
        return grad_ev, grad_rr, grad_g1, grad_c1, None, None, None, None, None, None, None


def run_chunked_sweep2(
    engine,
    evidence: torch.Tensor,
    root_r: torch.Tensor,
    g1_m: torch.Tensor,
    c1_m: torch.Tensor,
    packed: PackedBatch,
    schedule: Sweep2Schedule,
    shared_kv_box: list[tuple[list[torch.Tensor], list[torch.Tensor]]] | None = None,
) -> torch.Tensor:
    dev = evidence.device
    idx_m = schedule.active_indices
    pos_m = packed.positions[idx_m]
    groups = engine._build_sweep2_group_specs(schedule, dev)
    otf_threshold = (
        effective_train_otf_kv_threshold(engine)
        if torch.is_grad_enabled()
        else int(_cfg("ON_THE_FLY_KV_THRESHOLD", ON_THE_FLY_KV_THRESHOLD))
    )

    if not torch.is_grad_enabled():
        hidden_o, _ = _run_sweep2_no_grad_pass(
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
            capture_moe_routing=False,
        )
        return hidden_o

    if not engine.gradient_checkpointing:
        projected = engine.project_archive(evidence, packed.positions)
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
                )
            )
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
    )

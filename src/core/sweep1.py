# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Archive KV projection, K-tiled FlashAttention, and Sweep 1 causal root pass (8K..256K)."""

from __future__ import annotations

from collections.abc import Sequence

from flash_attn import flash_attn_varlen_func
from flash_attn.flash_attn_interface import (
    _wrapped_flash_attn_varlen_backward,
    _wrapped_flash_attn_varlen_forward,
)
from src.core.blocks import (
    ARCHIVE_K_TILE,
    HIDDEN,
    ON_THE_FLY_KV_THRESHOLD,
    PROCEDURE,
    SLOTS,
    DonorBlock,
    PackedBatch,
    _add_donor_norm,
    _cfg,
    effective_train_otf_kv_threshold,
)
from src.core.memory import _local_gqa_attention
import torch
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint


class ArchiveKVWorkspace:
    """Bounded-VRAM archive KV provider and gradient accumulator shared across chunks."""

    __slots__ = (
        "dk_buf",
        "dv_buf",
        "engine",
        "ev_chunk",
        "ev_full",
        "grad_ev",
        "grad_ka_list",
        "grad_va_list",
        "k_buf",
        "k_tile",
        "ka_list",
        "need_kv",
        "pos_full",
        "stream_kv_bwd",
        "trigger",
        "v_buf",
        "va_list",
    )

    def __init__(
        self,
        engine,
        ev_full: torch.Tensor,
        pos_full: torch.Tensor,
        *,
        ka_list: list[torch.Tensor] | None = None,
        va_list: list[torch.Tensor] | None = None,
        need_kv: bool = False,
        grad_ev: torch.Tensor | None = None,
    ) -> None:
        self.engine = engine
        self.ev_full = ev_full
        self.pos_full = pos_full
        self.ka_list = ka_list
        self.va_list = va_list
        self.need_kv = bool(need_kv)
        self.grad_ev = grad_ev
        self.ev_chunk = max(1, min(16384, max(4096, int(engine.sweep1_token_chunk))))
        self.k_tile = max(1, int(_cfg("ARCHIVE_K_TILE", ARCHIVE_K_TILE)))
        n_ev = int(ev_full.shape[0])
        dev = ev_full.device
        dt = ev_full.dtype
        self.stream_kv_bwd = bool(self.need_kv and n_ev > 131072)
        if self.need_kv and not self.stream_kv_bwd:
            self.grad_ka_list: list[torch.Tensor | None] | None = [
                torch.zeros((n_ev, 2, 256), dtype=dt, device=dev) for _ in range(5)
            ]
            self.grad_va_list: list[torch.Tensor | None] | None = [
                torch.zeros((n_ev, 2, 256), dtype=dt, device=dev) for _ in range(5)
            ]
        else:
            self.grad_ka_list = None
            self.grad_va_list = None
        self.k_buf: torch.Tensor | None = None
        self.v_buf: torch.Tensor | None = None
        self.dk_buf: torch.Tensor | None = None
        self.dv_buf: torch.Tensor | None = None
        self.trigger = torch.empty(0, device=dev, requires_grad=self.need_kv)

    def _ensure_kv_buf(
        self, total_k: int, dtype: torch.dtype, dev: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k_buf is None or self.k_buf.shape[0] < total_k or self.k_buf.dtype != dtype:
            cap = max(total_k, min(int(self.ev_full.shape[0]), self.k_tile))
            self.k_buf = torch.empty((cap, 2, 256), dtype=dtype, device=dev)
            self.v_buf = torch.empty((cap, 2, 256), dtype=dtype, device=dev)
        assert self.v_buf is not None
        return self.k_buf[:total_k], self.v_buf[:total_k]

    def ensure_dkv_buf(
        self, total_k: int, dtype: torch.dtype, dev: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.dk_buf is None or self.dk_buf.shape[0] < total_k or self.dk_buf.dtype != dtype:
            cap = max(total_k, min(int(self.ev_full.shape[0]), self.k_tile))
            self.dk_buf = torch.empty((cap, 2, 256), dtype=dtype, device=dev)
            self.dv_buf = torch.empty((cap, 2, 256), dtype=dtype, device=dev)
        assert self.dv_buf is not None
        return self.dk_buf[:total_k], self.dv_buf[:total_k]

    def get_kv(
        self,
        si: int,
        ranges: Sequence[tuple[int, int]],
        dtype: torch.dtype,
        dev: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total_k = sum(se - es for es, se in ranges)
        if self.ka_list is not None and self.va_list is not None:
            ka = self.ka_list[si]
            va = self.va_list[si]
            if len(ranges) == 1:
                es0, se0 = ranges[0]
                return ka[es0:se0], va[es0:se0]
            kb, vb = self._ensure_kv_buf(total_k, dtype, dev)
            off = 0
            for es, se in ranges:
                ln = se - es
                kb[off : off + ln].copy_(ka[es:se])
                vb[off : off + ln].copy_(va[es:se])
                off += ln
            return kb, vb

        kb, vb = self._ensure_kv_buf(total_k, dtype, dev)
        blk: DonorBlock = self.engine.core.procedure[str(PROCEDURE[si])]
        inv_freq = self.engine.core.inv_freq
        ev_full = self.ev_full
        pos_full = self.pos_full
        ev_chunk = self.ev_chunk
        off = 0
        with torch.no_grad():
            for es, se in ranges:
                s_i = es
                while s_i < se:
                    e_i = min(s_i + ev_chunk, se)
                    ln = e_i - s_i
                    kc_i, vc_i = blk.self_attn.key_value(
                        blk.input_layernorm(ev_full[s_i:e_i]),
                        pos_full[s_i:e_i],
                        inv_freq,
                    )
                    kb[off : off + ln].copy_(kc_i)
                    vb[off : off + ln].copy_(vc_i)
                    off += ln
                    s_i = e_i
        return kb, vb

    def accum_dkv(
        self,
        si: int,
        ranges: Sequence[tuple[int, int]],
        dk: torch.Tensor,
        dv: torch.Tensor,
    ) -> None:
        if self.stream_kv_bwd:
            blk: DonorBlock = self.engine.core.procedure[str(PROCEDURE[si])]
            blk_req = any(
                p.requires_grad
                for p in (
                    *blk.input_layernorm.parameters(),
                    *blk.self_attn.k_proj.parameters(),
                    *blk.self_attn.v_proj.parameters(),
                    *blk.self_attn.k_norm.parameters(),
                )
            )
            if self.grad_ev is None and not blk_req:
                return
            inv_freq = self.engine.core.inv_freq
            ev_full = self.ev_full
            pos_full = self.pos_full
            bwd_chunk = 32768
            off = 0
            with torch.cuda.device(ev_full.device), torch.enable_grad():
                for es, se in ranges:
                    s_i = es
                    while s_i < se:
                        e_i = min(s_i + bwd_chunk, se)
                        ln = e_i - s_i
                        ev_c = ev_full[s_i:e_i].detach().requires_grad_(self.grad_ev is not None)
                        kc_i, vc_i = blk.self_attn.key_value(
                            blk.input_layernorm(ev_c), pos_full[s_i:e_i], inv_freq
                        )
                        torch.autograd.backward(
                            (kc_i, vc_i),
                            (dk[off : off + ln], dv[off : off + ln]),
                        )
                        if self.grad_ev is not None and ev_c.grad is not None:
                            self.grad_ev[s_i:e_i].add_(ev_c.grad)
                        del ev_c, kc_i, vc_i
                        off += ln
                        s_i = e_i
            return
        if self.grad_ka_list is None or self.grad_va_list is None:
            return
        gka = self.grad_ka_list[si]
        gva = self.grad_va_list[si]
        if gka is None or gva is None:
            return
        off = 0
        for es, se in ranges:
            ln = se - es
            gka[es:se].add_(dk[off : off + ln])
            gva[es:se].add_(dv[off : off + ln])
            off += ln

    def release_scratch(self) -> None:
        self.k_buf = None
        self.v_buf = None
        self.dk_buf = None
        self.dv_buf = None
        self.ka_list = None
        self.va_list = None
        self.grad_ev = None


def _build_tiled_segments(
    total_q: int, kv_ranges: tuple[tuple[int, int], ...], cq: torch.Tensor
) -> tuple[tuple[int, int, int, int, int], ...]:
    if len(kv_ranges) == 1:
        es0, se0 = kv_ranges[0]
        return ((0, total_q, es0, se0 - total_q, se0),)
    cq_list = cq.detach().cpu().tolist()
    segs = []
    for idx, (es, se) in enumerate(kv_ranges):
        qs = int(cq_list[idx])
        qe = int(cq_list[idx + 1])
        segs.append((qs, qe, es, se - (qe - qs), se))
    return tuple(segs)


def _archive_tiled_attn_fwd_impl(
    q0: torch.Tensor,
    ws: ArchiveKVWorkspace,
    si: int,
    kv_ranges: tuple[tuple[int, int], ...],
    cq: torch.Tensor,
    ck: torch.Tensor,
    mq: int,
    mk: int,
    *,
    need_lse: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    total_k = sum(se - es for es, se in kv_ranges)
    if total_k <= ws.k_tile:
        ks, vs = ws.get_kv(si, kv_ranges, q0.dtype, q0.device)
        if not need_lse:
            out_0 = flash_attn_varlen_func(
                q0,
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
            return out_0, None, None
        out_0, lse_0, _, rng_0 = _wrapped_flash_attn_varlen_forward(
            q0,
            ks,
            vs,
            cq,
            ck,
            mq,
            mk,
            0.0,
            1.0 / 16.0,
            causal=True,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
            block_table=None,
        )
        return out_0, lse_0, rng_0

    segs = _build_tiled_segments(int(q0.shape[0]), kv_ranges, cq)
    diag_ranges = tuple((seg_s, se) for _, _, _, seg_s, se in segs)
    kd, vd = ws.get_kv(si, diag_ranges, q0.dtype, q0.device)
    o0, lse0, _, rng0 = _wrapped_flash_attn_varlen_forward(
        q0,
        kd,
        vd,
        cq,
        cq,
        mq,
        mq,
        0.0,
        1.0 / 16.0,
        causal=True,
        window_size_left=-1,
        window_size_right=-1,
        softcap=0.0,
        alibi_slopes=None,
        return_softmax=False,
        block_table=None,
    )
    out_f = o0.float()
    lse_f = lse0.float()
    del o0, lse0

    dev = q0.device
    k_tile = ws.k_tile
    for qs, qe, es, seg_s, _ in segs:
        if es >= seg_s or qs >= qe:
            continue
        lq = qe - qs
        qt = q0[qs:qe]
        cqt = torch.tensor([0, lq], dtype=torch.int32, device=dev)
        for ks_i in range(es, seg_s, k_tile):
            ke_i = min(ks_i + k_tile, seg_s)
            lkt = ke_i - ks_i
            ckt = torch.tensor([0, lkt], dtype=torch.int32, device=dev)
            kt, vt = ws.get_kv(si, ((ks_i, ke_i),), q0.dtype, dev)
            ot, lt, _, _ = _wrapped_flash_attn_varlen_forward(
                qt,
                kt,
                vt,
                cqt,
                ckt,
                lq,
                lkt,
                0.0,
                1.0 / 16.0,
                causal=False,
                window_size_left=-1,
                window_size_right=-1,
                softcap=0.0,
                alibi_slopes=None,
                return_softmax=False,
                block_table=None,
            )
            l_old = lse_f[:, qs:qe]
            lt_f = lt.float()
            l_new = torch.logaddexp(l_old, lt_f)
            w_old = torch.exp(l_old - l_new).transpose(0, 1).unsqueeze(-1)
            w_t = torch.exp(lt_f - l_new).transpose(0, 1).unsqueeze(-1)
            out_f[qs:qe] = out_f[qs:qe] * w_old + ot.float() * w_t
            lse_f[:, qs:qe] = l_new
            del ot, lt, lt_f, l_new, w_old, w_t

    out_comb = out_f.to(q0.dtype)
    if not need_lse:
        return out_comb, None, None
    return out_comb, lse_f.contiguous(), rng0


class _ArchiveTiledAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q0_in: torch.Tensor,
        _trig: torch.Tensor,
        ws: ArchiveKVWorkspace,
        si: int,
        kv_ranges: tuple[tuple[int, int], ...],
        cq: torch.Tensor,
        ck: torch.Tensor,
        mq: int,
        mk: int,
    ) -> torch.Tensor:
        with torch.no_grad():
            out_0, lse_0, rng_0 = _archive_tiled_attn_fwd_impl(
                q0_in, ws, si, kv_ranges, cq, ck, mq, mk, need_lse=True
            )
        assert lse_0 is not None and rng_0 is not None
        ctx.ws = ws
        ctx.si = si
        ctx.kv_ranges = kv_ranges
        ctx.mq = mq
        ctx.mk = mk
        ctx.save_for_backward(q0_in, out_0, lse_0, rng_0, cq, ck)
        return out_0

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out0: torch.Tensor):
        q0_in, out_0, lse_0, rng_0, cq, ck = ctx.saved_tensors
        ws: ArchiveKVWorkspace = ctx.ws
        si: int = ctx.si
        kv_ranges: tuple[tuple[int, int], ...] = ctx.kv_ranges
        mq: int = ctx.mq
        mk: int = ctx.mk
        ctx.ws = None
        ctx.kv_ranges = None

        need_q0 = bool(ctx.needs_input_grad[0])
        need_kv = ws.need_kv
        if not need_q0 and not need_kv:
            return None, None, None, None, None, None, None, None, None

        go = grad_out0.contiguous()
        dq0 = torch.empty_like(q0_in)
        total_k = sum(se - es for es, se in kv_ranges)
        dev = q0_in.device
        dt = q0_in.dtype

        if total_k <= ws.k_tile:
            ks, vs = ws.get_kv(si, kv_ranges, dt, dev)
            dk, dv = ws.ensure_dkv_buf(total_k, dt, dev)
            _wrapped_flash_attn_varlen_backward(
                go,
                q0_in,
                ks,
                vs,
                out_0,
                lse_0,
                dq0,
                dk,
                dv,
                cq,
                ck,
                mq,
                mk,
                0.0,
                1.0 / 16.0,
                True,
                -1,
                -1,
                0.0,
                None,
                False,
                rng_state=rng_0,
            )
            if need_kv:
                ws.accum_dkv(si, kv_ranges, dk, dv)
        else:
            segs = _build_tiled_segments(int(q0_in.shape[0]), kv_ranges, cq)
            diag_ranges = tuple((seg_s, se) for _, _, _, seg_s, se in segs)
            kd, vd = ws.get_kv(si, diag_ranges, dt, dev)
            dk_d, dv_d = ws.ensure_dkv_buf(int(q0_in.shape[0]), dt, dev)
            _wrapped_flash_attn_varlen_backward(
                go,
                q0_in,
                kd,
                vd,
                out_0,
                lse_0,
                dq0,
                dk_d,
                dv_d,
                cq,
                cq,
                mq,
                mq,
                0.0,
                1.0 / 16.0,
                True,
                -1,
                -1,
                0.0,
                None,
                False,
                rng_state=rng_0,
            )
            if need_kv:
                ws.accum_dkv(si, diag_ranges, dk_d, dv_d)

            dqt_buf = torch.empty((mq, 8, 256), dtype=dt, device=dev)
            k_tile = ws.k_tile
            for qs, qe, es, seg_s, _ in segs:
                if es >= seg_s or qs >= qe:
                    continue
                lq = qe - qs
                qt = q0_in[qs:qe]
                got = go[qs:qe]
                oct_s = out_0[qs:qe]
                lct_s = lse_0[:, qs:qe].contiguous()
                cqt = torch.tensor([0, lq], dtype=torch.int32, device=dev)
                dqt = dqt_buf[:lq]
                for ks_i in range(es, seg_s, k_tile):
                    ke_i = min(ks_i + k_tile, seg_s)
                    lkt = ke_i - ks_i
                    ckt = torch.tensor([0, lkt], dtype=torch.int32, device=dev)
                    kt, vt = ws.get_kv(si, ((ks_i, ke_i),), dt, dev)
                    dkt, dvt = ws.ensure_dkv_buf(lkt, dt, dev)
                    _wrapped_flash_attn_varlen_backward(
                        got,
                        qt,
                        kt,
                        vt,
                        oct_s,
                        lct_s,
                        dqt,
                        dkt,
                        dvt,
                        cqt,
                        ckt,
                        lq,
                        lkt,
                        0.0,
                        1.0 / 16.0,
                        False,
                        -1,
                        -1,
                        0.0,
                        None,
                        False,
                        rng_state=rng_0,
                    )
                    if need_q0:
                        dq0[qs:qe].add_(dqt)
                    if need_kv:
                        ws.accum_dkv(si, ((ks_i, ke_i),), dkt, dvt)
            del dqt_buf

        if not need_q0:
            dq0 = None
        return dq0, None, None, None, None, None, None, None, None


def archive_tiled_attn(
    q0: torch.Tensor,
    ws: ArchiveKVWorkspace,
    si: int,
    kv_ranges: tuple[tuple[int, int], ...],
    cq: torch.Tensor,
    ck: torch.Tensor,
    mq: int,
    mk: int,
) -> torch.Tensor:
    if not torch.is_grad_enabled():
        out_0, _, _ = _archive_tiled_attn_fwd_impl(
            q0, ws, si, kv_ranges, cq, ck, mq, mk, need_lse=False
        )
        return out_0
    return _ArchiveTiledAttnFn.apply(q0, ws.trigger, ws, si, kv_ranges, cq, ck, mq, mk)


def project_archive_no_grad(
    engine, evidence: torch.Tensor, positions: torch.Tensor
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    n = evidence.shape[0]
    chunk = max(1, min(16384, max(int(engine.sweep1_token_chunk), 4096)))
    ka_list: list[torch.Tensor] = []
    va_list: list[torch.Tensor] = []
    with torch.no_grad():
        for si in range(5):
            blk = engine.core.procedure[str(PROCEDURE[si])]
            if n <= chunk:
                ka, va = blk.self_attn.key_value(
                    blk.input_layernorm(evidence), positions, engine.core.inv_freq
                )
            else:
                ka = torch.empty((n, 2, 256), dtype=evidence.dtype, device=evidence.device)
                va = torch.empty((n, 2, 256), dtype=evidence.dtype, device=evidence.device)
                for start in range(0, n, chunk):
                    end = min(start + chunk, n)
                    kc, vc = blk.self_attn.key_value(
                        blk.input_layernorm(evidence[start:end]),
                        positions[start:end],
                        engine.core.inv_freq,
                    )
                    ka[start:end].copy_(kc)
                    va[start:end].copy_(vc)
            ka_list.append(ka)
            va_list.append(va)
    return ka_list, va_list


def backward_archive_kv(
    engine,
    evidence: torch.Tensor,
    positions: torch.Tensor,
    grad_ka_list: list[torch.Tensor | None],
    grad_va_list: list[torch.Tensor | None],
    grad_ev: torch.Tensor | None,
) -> None:
    n = evidence.shape[0]
    chunk = max(1, min(16384, max(int(engine.sweep1_token_chunk), 4096)))
    for si in range(5):
        gka = grad_ka_list[si]
        gva = grad_va_list[si]
        grad_ka_list[si] = None
        grad_va_list[si] = None
        if gka is None or gva is None:
            continue
        blk = engine.core.procedure[str(PROCEDURE[si])]
        blk_req = any(
            p.requires_grad
            for p in (
                *blk.input_layernorm.parameters(),
                *blk.self_attn.k_proj.parameters(),
                *blk.self_attn.v_proj.parameters(),
                *blk.self_attn.k_norm.parameters(),
            )
        )
        if grad_ev is None and not blk_req:
            del gka, gva
            continue
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            ev_c = evidence[start:end].detach().requires_grad_(grad_ev is not None)
            with torch.enable_grad():
                kc, vc = blk.self_attn.key_value(
                    blk.input_layernorm(ev_c), positions[start:end], engine.core.inv_freq
                )
                torch.autograd.backward((kc, vc), (gka[start:end], gva[start:end]))
            if grad_ev is not None and ev_c.grad is not None:
                grad_ev[start:end].add_(ev_c.grad)
            del ev_c, kc, vc
        del gka, gva


def substep_sweep1_root(
    engine,
    r: torch.Tensor,
    g: torch.Tensor,
    c: torch.Tensor,
    k_arch: torch.Tensor,
    v_arch: torch.Tensor,
    packed: PackedBatch,
    index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    block = engine.core.procedure[str(PROCEDURE[index])]
    n = r.shape[0]
    pos = packed.positions[:, None]
    q, gate = block.self_attn.query(
        block.input_layernorm(r + 0.1 * g), pos, engine.core.inv_freq
    )
    temporal = flash_attn_varlen_func(
        q[:, 0],
        k_arch,
        v_arch,
        cu_seqlens_q=packed.cu_seqlens_i32,
        cu_seqlens_k=packed.cu_seqlens_i32,
        max_seqlen_q=packed.max_seqlen,
        max_seqlen_k=packed.max_seqlen,
        dropout_p=0.0,
        softmax_scale=1.0 / 16.0,
        causal=True,
    )[:, None, :, :]
    bank = engine.core.controller.local_bank_root(r, g, c)
    lk, lv = block.self_attn.key_value(
        block.input_layernorm(bank), pos[..., None].expand(n, 1, 4), engine.core.inv_freq
    )
    local = _local_gqa_attention(
        q.reshape(n, 8, 1, 256), lk.reshape(n, 4, 2, 256), lv.reshape(n, 4, 2, 256)
    ).reshape(n, 1, 8, 256)
    gated = engine.core.controller.mix_heads_gated(r, g, temporal, local, gate, index)
    o_out = block.self_attn.o_proj(gated.reshape(n, 1, 2048))
    u, normed_u = _add_donor_norm(r, o_out, block.post_attention_layernorm)
    r_next = u + block.mlp(normed_u)
    g_next = engine.core.controller.update_goals_root(r, g)
    c_next = engine.core.controller.write_scratch(r_next, g, c)
    return r_next, g_next, c_next


def build_sweep1_chunk_specs(
    engine, packed: PackedBatch, idx_m: torch.Tensor, n_tokens: int
) -> list[
    tuple[
        int,
        int,
        torch.Tensor,
        tuple[tuple[int, int], ...],
        torch.Tensor,
        torch.Tensor,
        int,
        int,
        torch.Tensor,
        torch.Tensor,
    ]
]:
    chunk = max(1, engine.sweep1_token_chunk)
    pos = packed.positions[:, None]
    dev = packed.positions.device
    if n_tokens <= chunk:
        pos_in_m = torch.arange(idx_m.numel(), dtype=torch.long, device=dev)
        return [
            (
                0,
                n_tokens,
                pos,
                ((0, n_tokens),),
                packed.cu_seqlens_i32,
                packed.cu_seqlens_i32,
                packed.max_seqlen,
                packed.max_seqlen,
                pos_in_m,
                idx_m,
            )
        ]

    cu_list = packed._host_offsets()
    num_eps = len(cu_list) - 1
    ep_cursor = 0
    specs = []
    for start in range(0, n_tokens, chunk):
        end = min(start + chunk, n_tokens)
        while ep_cursor < num_eps and cu_list[ep_cursor + 1] <= start:
            ep_cursor += 1
        kv_ranges: list[tuple[int, int]] = []
        cu_q_list = [0]
        cu_k_list = [0]
        max_q_c = 0
        max_k_c = 0
        e = ep_cursor
        while e < num_eps and cu_list[e] < end:
            es = cu_list[e]
            seg_s = max(start, es)
            seg_e = min(end, cu_list[e + 1])
            lq = seg_e - seg_s
            lk = seg_e - es
            kv_ranges.append((es, seg_e))
            cu_q_list.append(cu_q_list[-1] + lq)
            cu_k_list.append(cu_k_list[-1] + lk)
            max_q_c = max(max_q_c, lq)
            max_k_c = max(max_k_c, lk)
            e += 1
        in_m = (idx_m >= start) & (idx_m < end)
        pos_in_m = torch.nonzero(in_m, as_tuple=False).flatten()
        rel_m = idx_m[pos_in_m] - start if pos_in_m.numel() > 0 else pos_in_m
        specs.append(
            (
                start,
                end,
                pos[start:end],
                tuple(kv_ranges),
                torch.tensor(cu_q_list, dtype=torch.int32, device=dev),
                torch.tensor(cu_k_list, dtype=torch.int32, device=dev),
                max_q_c,
                max_k_c,
                pos_in_m,
                rel_m,
            )
        )
    return specs


def eval_sweep1_chunk(
    engine,
    ev_c: torch.Tensor,
    kv_slices_5: list[tuple[torch.Tensor, torch.Tensor]] | None,
    pos_c: torch.Tensor,
    cq: torch.Tensor,
    ck: torch.Tensor,
    mq: int,
    mk: int,
    rel_m: torch.Tensor,
    *,
    kv_ws: ArchiveKVWorkspace | None = None,
    ev_full: torch.Tensor | None = None,
    pos_full: torch.Tensor | None = None,
    kv_ranges: tuple[tuple[int, int], ...] | None = None,
    grad_ev_accum: torch.Tensor | None = None,
    n_total_hint: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    del grad_ev_accum, n_total_hint
    nc = ev_c.shape[0]
    use_sub_ckpt = engine.gradient_checkpointing and torch.is_grad_enabled()
    if kv_slices_5 is None and kv_ws is None:
        assert ev_full is not None and pos_full is not None
        kv_ws = ArchiveKVWorkspace(engine, ev_full, pos_full, need_kv=False)

    r, g, c = engine.core.controller.initialize_root(ev_c)
    for si in range(5):
        blk: DonorBlock = engine.core.procedure[str(PROCEDURE[si])]
        qc, gatec = blk.self_attn.query(
            blk.input_layernorm(r + 0.1 * g), pos_c, engine.core.inv_freq
        )
        if kv_slices_5 is not None:
            kc, vc = kv_slices_5[si]
            tempc = flash_attn_varlen_func(
                qc[:, 0].contiguous(),
                kc,
                vc,
                cu_seqlens_q=cq,
                cu_seqlens_k=ck,
                max_seqlen_q=mq,
                max_seqlen_k=mk,
                dropout_p=0.0,
                softmax_scale=1.0 / 16.0,
                causal=True,
            )[:, None, :, :]
        else:
            assert kv_ws is not None and kv_ranges is not None
            tempc = archive_tiled_attn(
                qc[:, 0].contiguous(), kv_ws, si, kv_ranges, cq, ck, mq, mk
            )[:, None, :, :]

        def _post_s1(
            rc: torch.Tensor,
            gc: torch.Tensor,
            cc: torch.Tensor,
            pc: torch.Tensor,
            q_in: torch.Tensor,
            gate_in: torch.Tensor,
            t_in: torch.Tensor,
            b_mod: DonorBlock = blk,
            step_i: int = si,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            ns = rc.shape[0]
            bankc = engine.core.controller.local_bank_root(rc, gc, cc)
            lkc, lvc = b_mod.self_attn.key_value(
                b_mod.input_layernorm(bankc),
                pc[..., None].expand(ns, 1, 4),
                engine.core.inv_freq,
            )
            localc = _local_gqa_attention(
                q_in.reshape(ns, 8, 1, 256),
                lkc.reshape(ns, 4, 2, 256),
                lvc.reshape(ns, 4, 2, 256),
            ).reshape(ns, 1, 8, 256)
            gatedc = engine.core.controller.mix_heads_gated(
                rc, gc, t_in, localc, gate_in, step_i
            )
            o_out = b_mod.self_attn.o_proj(gatedc.reshape(ns, 1, 2048))
            uc, normed_uc = _add_donor_norm(rc, o_out, b_mod.post_attention_layernorm)
            rn_o = uc + b_mod.mlp(normed_uc)
            gn_o = engine.core.controller.update_goals_root(rc, gc)
            cn_o = engine.core.controller.write_scratch(rn_o, gc, cc)
            return rn_o, gn_o, cn_o

        s1_sub_limit = 4096
        if use_sub_ckpt and nc > s1_sub_limit:
            r_p, g_p, c_p = [], [], []
            for s in range(0, nc, s1_sub_limit):
                e = min(s + s1_sub_limit, nc)
                rs, gs, cs = checkpoint(
                    _post_s1,
                    r[s:e],
                    g[s:e],
                    c[s:e],
                    pos_c[s:e],
                    qc[s:e],
                    gatec[s:e],
                    tempc[s:e],
                    use_reentrant=False,
                )
                r_p.append(rs)
                g_p.append(gs)
                c_p.append(cs)
            r, g, c = torch.cat(r_p, dim=0), torch.cat(g_p, dim=0), torch.cat(c_p, dim=0)
        elif use_sub_ckpt and nc > 512:
            r, g, c = checkpoint(
                _post_s1,
                r,
                g,
                c,
                pos_c,
                qc,
                gatec,
                tempc,
                use_reentrant=False,
            )
        else:
            r, g, c = _post_s1(r, g, c, pos_c, qc, gatec, tempc)

    bt, py = engine.memory.writes(engine.core.controller.terminal_read_root(r, g, c))
    if rel_m.numel() > 0:
        return bt, py, r[rel_m, 0], g[rel_m, 0], c[rel_m, 0]
    return bt, py, None, None, None


def _run_sweep1_no_grad_pass(
    engine,
    ev_in: torch.Tensor,
    pos_all: torch.Tensor,
    specs: list,
    m_tokens: int,
    otf_thresh: int,
    shared_kv_box: list | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_tokens = int(ev_in.shape[0])
    dev = ev_in.device
    beta_o = torch.empty((n_tokens, SLOTS), dtype=torch.float32, device=dev)
    pay_o = torch.empty((n_tokens, HIDDEN), dtype=torch.float32, device=dev)
    r1_m_o = torch.empty((m_tokens, HIDDEN), dtype=ev_in.dtype, device=dev)
    g1_m_o = torch.empty((m_tokens, HIDDEN), dtype=ev_in.dtype, device=dev)
    c1_m_o = torch.empty((m_tokens, 2, HIDDEN), dtype=ev_in.dtype, device=dev)

    ka_list: list[torch.Tensor] | None = None
    va_list: list[torch.Tensor] | None = None
    if n_tokens <= otf_thresh:
        if shared_kv_box:
            ka_list, va_list = shared_kv_box[0]
        else:
            ka_list, va_list = engine._project_archive_no_grad(ev_in, pos_all)

    ws = ArchiveKVWorkspace(
        engine, ev_in, pos_all, ka_list=ka_list, va_list=va_list, need_kv=False
    )
    with torch.no_grad():
        for start, end, pos_c, ranges, cq, ck, mq, mk, pos_in_m, rel_m in specs:
            bt, py, rm, gm, cm = engine._eval_sweep1_chunk(
                ev_in[start:end],
                None,
                pos_c,
                cq,
                ck,
                mq,
                mk,
                rel_m,
                kv_ws=ws,
                kv_ranges=ranges,
            )
            beta_o[start:end].copy_(bt)
            pay_o[start:end].copy_(py)
            if pos_in_m.numel() > 0 and rm is not None and gm is not None and cm is not None:
                r1_m_o[pos_in_m] = rm
                g1_m_o[pos_in_m] = gm
                c1_m_o[pos_in_m] = cm
    ws.release_scratch()
    del ka_list, va_list
    return beta_o, pay_o, r1_m_o, g1_m_o, c1_m_o


class _ChunkedSweep1Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        ev_in: torch.Tensor,
        _trigger: torch.Tensor,
        engine,
        packed: PackedBatch,
        specs: list,
        m_tokens: int,
        shared_kv_box: list | None,
    ):
        otf_thresh = effective_train_otf_kv_threshold(engine)
        ctx.save_for_backward(ev_in)
        ctx.engine = engine
        ctx.packed = packed
        ctx.specs = specs
        ctx.otf_thresh = otf_thresh
        ctx.shared_kv_box = shared_kv_box
        return _run_sweep1_no_grad_pass(
            engine, ev_in, packed.positions, specs, m_tokens, otf_thresh, shared_kv_box
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, g_beta, g_pay, g_r1_m, g_g1_m, g_c1_m):
        (ev_in,) = ctx.saved_tensors
        engine = ctx.engine
        packed: PackedBatch = ctx.packed
        specs: list = ctx.specs
        otf_thresh: int = ctx.otf_thresh
        shared_kv_box: list | None = ctx.shared_kv_box
        ctx.engine = None
        ctx.packed = None
        ctx.specs = None
        ctx.shared_kv_box = None

        need_ev = bool(ctx.needs_input_grad[0])
        need_kv = need_ev or engine._any_proc_kv_param_requires_grad()
        n_ev = int(ev_in.shape[0])
        pos_all = packed.positions
        grad_ev = torch.zeros_like(ev_in) if need_ev else None

        ka_list: list[torch.Tensor] | None = None
        va_list: list[torch.Tensor] | None = None
        if n_ev <= otf_thresh:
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

        for start, end, pos_c, ranges, cq, ck, mq, mk, pos_in_m, rel_m in reversed(specs):
            ev_c = ev_in[start:end].detach().requires_grad_(need_ev)
            with torch.enable_grad():
                bt, py, rm, gm, cm = engine._eval_sweep1_chunk(
                    ev_c,
                    None,
                    pos_c,
                    cq,
                    ck,
                    mq,
                    mk,
                    rel_m,
                    kv_ws=ws,
                    kv_ranges=ranges,
                )
                outs, grads = [], []
                if g_beta is not None and bt.requires_grad:
                    outs.append(bt)
                    grads.append(g_beta[start:end])
                if g_pay is not None and py.requires_grad:
                    outs.append(py)
                    grads.append(g_pay[start:end])
                if pos_in_m.numel() > 0:
                    if g_r1_m is not None and rm is not None and rm.requires_grad:
                        outs.append(rm)
                        grads.append(g_r1_m[pos_in_m])
                    if g_g1_m is not None and gm is not None and gm.requires_grad:
                        outs.append(gm)
                        grads.append(g_g1_m[pos_in_m])
                    if g_c1_m is not None and cm is not None and cm.requires_grad:
                        outs.append(cm)
                        grads.append(g_c1_m[pos_in_m])
                if outs:
                    torch.autograd.backward(outs, grads)
            if grad_ev is not None and ev_c.grad is not None:
                grad_ev[start:end].add_(ev_c.grad)
            del ev_c, bt, py, rm, gm, cm, outs, grads

        ws.release_scratch()
        if shared_kv_box:
            shared_kv_box.clear()
        if need_kv and ws.grad_ka_list is not None and ws.grad_va_list is not None:
            engine._backward_archive_kv(
                ev_in, pos_all, ws.grad_ka_list, ws.grad_va_list, grad_ev
            )
        ws.grad_ka_list = None
        ws.grad_va_list = None
        return grad_ev, None, None, None, None, None, None


def run_chunked_sweep1(
    engine,
    evidence: torch.Tensor,
    packed: PackedBatch,
    idx_m: torch.Tensor,
    shared_kv_box: list | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_tokens = int(evidence.shape[0])
    m_tokens = int(idx_m.numel())
    dev = evidence.device
    specs = engine._build_sweep1_chunk_specs(packed, idx_m, n_tokens)

    if not torch.is_grad_enabled():
        otf_thresh = int(_cfg("ON_THE_FLY_KV_THRESHOLD", ON_THE_FLY_KV_THRESHOLD))
        return _run_sweep1_no_grad_pass(
            engine, evidence, packed.positions, specs, m_tokens, otf_thresh, shared_kv_box
        )

    if not engine.gradient_checkpointing:
        projected = engine.project_archive(evidence, packed.positions)
        beta_parts, pay_parts = [], []
        r1_m_o = torch.empty((m_tokens, HIDDEN), dtype=evidence.dtype, device=dev)
        g1_m_o = torch.empty((m_tokens, HIDDEN), dtype=evidence.dtype, device=dev)
        c1_m_o = torch.empty((m_tokens, 2, HIDDEN), dtype=evidence.dtype, device=dev)
        rm_chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for start, end, pos_c, ranges, cq, ck, mq, mk, pos_in_m, rel_m in specs:
            kv_slices = []
            for si in range(5):
                ka_s, va_s = projected[si]
                if len(ranges) == 1:
                    es0, se0 = ranges[0]
                    kv_slices.append((ka_s[es0:se0], va_s[es0:se0]))
                else:
                    kv_slices.append(
                        (
                            torch.cat([ka_s[es:se] for es, se in ranges], dim=0),
                            torch.cat([va_s[es:se] for es, se in ranges], dim=0),
                        )
                    )
            bt, py, rm, gm, cm = engine._eval_sweep1_chunk(
                evidence[start:end], kv_slices, pos_c, cq, ck, mq, mk, rel_m
            )
            beta_parts.append(bt)
            pay_parts.append(py)
            if pos_in_m.numel() > 0 and rm is not None and gm is not None and cm is not None:
                rm_chunks.append((pos_in_m, rm, gm, cm))
        for pos_in_m, rm, gm, cm in rm_chunks:
            r1_m_o = r1_m_o.index_copy(0, pos_in_m, rm)
            g1_m_o = g1_m_o.index_copy(0, pos_in_m, gm)
            c1_m_o = c1_m_o.index_copy(0, pos_in_m, cm)
        return torch.cat(beta_parts, dim=0), torch.cat(pay_parts, dim=0), r1_m_o, g1_m_o, c1_m_o

    any_param_grad = engine._any_sweep1_param_requires_grad()
    trigger = torch.empty(0, device=dev, requires_grad=any_param_grad)
    return _ChunkedSweep1Fn.apply(
        evidence, trigger, engine, packed, specs, m_tokens, shared_kv_box
    )

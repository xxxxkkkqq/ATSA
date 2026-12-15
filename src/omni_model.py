# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unified language, visual, audio and causally visible 3D sensory model."""

from __future__ import annotations

from dataclasses import dataclass

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from src.omni_audio import OmniAudioBranch
from src.omni_core import HIDDEN, DonorNorm, OmniLanguageEngine, PackedBatch, Sweep2Schedule
from src.omni_vision import (
    AUDIO_PAD_ID,
    IMAGE_PAD_ID,
    VIDEO_PAD_ID,
    OmniVisionBranch,
    SensoryOutput,
)

READER_QUERY_CHUNK = 8192


@dataclass(frozen=True)
class SensoryBank:
    slots: torch.Tensor
    coords: torch.Tensor
    scale_ids: torch.Tensor
    episode_ids: torch.Tensor
    first_visible: torch.Tensor


@dataclass(frozen=True)
class CachedEpisodeSensoryKV:
    segments: tuple[tuple[int, torch.Tensor, torch.Tensor], ...]


def _apply_rope_128(x: torch.Tensor, angles_64: torch.Tensor) -> torch.Tensor:
    full = torch.cat((angles_64, angles_64), dim=-1)
    cos = full.cos().to(x.dtype)[:, None, :]
    sin = full.sin().to(x.dtype)[:, None, :]
    rot = torch.cat((-x[..., 64:], x[..., :64]), dim=-1)
    return x * cos + rot * sin


class SensoryReader3D(nn.Module):
    """8Q/2KV gated reader; each query sees only its episode's already-visible slots."""

    def __init__(self) -> None:
        super().__init__()
        self.q_norm = DonorNorm(HIDDEN)
        self.kv_norm = DonorNorm(HIDDEN)
        self.q_proj = nn.Linear(HIDDEN, 8 * 128, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(HIDDEN, 2 * 128, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(HIDDEN, 2 * 128, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(8 * 128, HIDDEN, bias=False, dtype=torch.bfloat16)
        self.scale_embed = nn.Embedding(4, HIDDEN, dtype=torch.bfloat16)
        self.head_gate = nn.Parameter(torch.zeros(8, dtype=torch.float32))
        nn.init.normal_(self.scale_embed.weight, mean=0.0, std=0.01)

        inv_t = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32.0))
        inv_yx = 1.0 / (10000.0 ** (torch.arange(0, 48, 2, dtype=torch.float32) / 48.0))
        self.register_buffer("inv_t", inv_t, persistent=False)
        self.register_buffer("inv_yx", inv_yx, persistent=False)

    def _slot_angles(self, coords: torch.Tensor) -> torch.Tensor:
        scaled = coords * 64.0
        return torch.cat(
            (
                scaled[:, 0:1] * self.inv_t,
                scaled[:, 1:2] * self.inv_yx,
                scaled[:, 2:3] * self.inv_yx,
            ),
            dim=-1,
        )

    def _query_angles(
        self, positions: torch.Tensor, episode_lengths: torch.Tensor
    ) -> torch.Tensor:
        normalized_t = (positions.float() + 0.5) / episode_lengths.float().clamp_min(1)
        temporal = normalized_t[:, None] * 64.0 * self.inv_t
        zeros = temporal.new_zeros((positions.shape[0], 48))
        return torch.cat((temporal, zeros), dim=-1)

    def forward(
        self,
        queries_h: torch.Tensor,
        query_episode_ids: torch.Tensor,
        query_positions: torch.Tensor,
        episode_lengths: list[int],
        bank: SensoryBank,
    ) -> torch.Tensor:
        if queries_h.device.type != "cuda" or queries_h.dtype != torch.bfloat16:
            raise ValueError("sensory queries must be CUDA BF16")
        if queries_h.ndim != 2 or queries_h.shape[1] != HIDDEN:
            raise ValueError("sensory queries must have shape [tokens, 1024]")
        if (
            query_episode_ids.device != queries_h.device
            or query_episode_ids.dtype != torch.int32
            or query_episode_ids.shape != (queries_h.shape[0],)
            or query_positions.device != queries_h.device
            or query_positions.dtype != torch.long
            or query_positions.shape != (queries_h.shape[0],)
        ):
            raise ValueError("sensory query metadata must be matching CUDA int32/int64 vectors")
        if not episode_lengths or any(
            type(length) is not int or length < 1 for length in episode_lengths
        ):
            raise ValueError("sensory reader requires positive complete-episode lengths")
        if not isinstance(bank, SensoryBank) or not isinstance(bank.slots, torch.Tensor):
            raise ValueError("sensory reader requires a SensoryBank value")
        if bank.slots.device != queries_h.device:
            raise ValueError("sensory bank and queries must share a CUDA device")
        if bank.slots.ndim != 2:
            raise ValueError("sensory bank slots must be a CUDA matrix")
        slot_count = bank.slots.shape[0]
        if slot_count == 0 or queries_h.shape[0] == 0:
            return queries_h
        if (
            bank.slots.shape != (slot_count, HIDDEN)
            or bank.slots.dtype != torch.bfloat16
            or bank.coords.shape != (slot_count, 3)
            or bank.coords.dtype != torch.float32
            or bank.scale_ids.shape != (slot_count,)
            or bank.scale_ids.dtype != torch.long
            or bank.episode_ids.shape != (slot_count,)
            or bank.episode_ids.dtype != torch.int32
            or bank.first_visible.shape != (slot_count,)
            or bank.first_visible.dtype != torch.long
            or any(
                value.device != queries_h.device
                for value in (bank.coords, bank.scale_ids, bank.episode_ids, bank.first_visible)
            )
        ):
            raise ValueError("sensory bank tensor shapes, types or devices differ")
        dev = queries_h.device
        num_eps = len(episode_lengths)
        ep_lens_dev = torch.tensor(episode_lengths, dtype=torch.long, device=dev)
        q_ep_long = query_episode_ids.long()
        invalid_q_ep = (q_ep_long < 0) | (q_ep_long >= num_eps)
        safe_q_ep = q_ep_long.clamp(0, max(num_eps - 1, 0))
        err_flags = torch.stack(
            (
                ((bank.scale_ids < 0) | (bank.scale_ids >= self.scale_embed.num_embeddings)).any(),
                (bank.first_visible < 0).any(),
                invalid_q_ep.any(),
                (query_positions >= ep_lens_dev[safe_q_ep]).any(),
            )
        )
        # Single coalesced metadata transfer (1 D2H sync instead of 5) for varlen segment bounds
        meta_Pack = torch.cat(
            (
                err_flags.to(torch.long),
                bank.first_visible,
                bank.episode_ids.to(torch.long),
                q_ep_long,
                query_positions,
            ),
            dim=0,
        ).detach().cpu()
        err_cpu = meta_Pack[:4]
        if bool(err_cpu[0]):
            raise ValueError("sensory bank scale ID is outside the supported embedding table")
        if bool(err_cpu[1]):
            raise ValueError("sensory bank first-visible positions cannot be negative")
        if bool(err_cpu[2]):
            raise ValueError("sensory query episode ID is outside the packed batch")
        if bool(err_cpu[3]):
            raise ValueError("sensory query position exceeds its complete episode")
        c1 = 4 + slot_count
        c2 = c1 + slot_count
        c3 = c2 + queries_h.shape[0]
        fv_cpu = meta_Pack[4:c1]
        bank_ep_cpu = meta_Pack[c1:c2]
        q_ep_cpu = meta_Pack[c2:c3]
        q_pos_cpu = meta_Pack[c3:]

        query_rows_cpu: list[torch.Tensor] = []
        key_rows_cpu: list[torch.Tensor] = []
        query_lengths: list[int] = []
        key_lengths: list[int] = []
        seg_ep_lengths: list[int] = []

        present_eps = torch.unique(bank_ep_cpu, sorted=True).tolist()
        for raw_ep in present_eps:
            episode = int(raw_ep)
            if episode < 0 or episode >= num_eps:
                continue
            episode_length = episode_lengths[episode]
            q_episode = torch.nonzero(q_ep_cpu == episode, as_tuple=False).flatten()
            if q_episode.numel() == 0:
                continue
            k_episode = torch.nonzero(bank_ep_cpu == episode, as_tuple=False).flatten()
            if k_episode.numel() == 0:
                continue
            k_fv = fv_cpu[k_episode]
            q_ep_pos = q_pos_cpu[q_episode]
            boundaries = torch.unique(k_fv, sorted=True).tolist()
            n_bounds = len(boundaries)
            for index, raw_b in enumerate(boundaries):
                boundary = int(raw_b)
                if boundary >= episode_length:
                    continue
                stop = int(boundaries[index + 1]) if index + 1 < n_bounds else episode_length
                q_rows = q_episode[(q_ep_pos >= boundary) & (q_ep_pos < stop)]
                q_num = int(q_rows.numel())
                if q_num == 0:
                    continue
                k_rows = k_episode[k_fv <= boundary]
                k_num = int(k_rows.numel())
                if k_num == 0:
                    continue
                for q_start in range(0, q_num, READER_QUERY_CHUNK):
                    q_sub = q_rows[q_start : q_start + READER_QUERY_CHUNK]
                    sub_len = int(q_sub.numel())
                    query_rows_cpu.append(q_sub)
                    key_rows_cpu.append(k_rows)
                    query_lengths.append(sub_len)
                    key_lengths.append(k_num)
                    seg_ep_lengths.append(episode_length)
        if not query_rows_cpu:
            return queries_h

        query_indices = torch.cat(query_rows_cpu).to(device=dev)
        use_ckpt = torch.is_grad_enabled() and (
            queries_h.requires_grad
            or bank.slots.requires_grad
            or any(p.requires_grad for p in self.parameters())
        )

        update_parts: list[torch.Tensor] = []
        num_segs = len(query_rows_cpu)
        seg_idx = 0
        while seg_idx < num_segs:
            grp_q_rows: list[torch.Tensor] = []
            grp_k_rows: list[torch.Tensor] = []
            grp_q_lens: list[int] = []
            grp_k_lens: list[int] = []
            grp_ep_lens_cpu: list[torch.Tensor] = []
            grp_q_total = 0
            cu_q_list = [0]
            cu_k_list = [0]
            while seg_idx < num_segs:
                q_len = query_lengths[seg_idx]
                if grp_q_rows and grp_q_total + q_len > READER_QUERY_CHUNK:
                    break
                k_len = key_lengths[seg_idx]
                grp_q_rows.append(query_rows_cpu[seg_idx])
                grp_k_rows.append(key_rows_cpu[seg_idx])
                grp_q_lens.append(q_len)
                grp_k_lens.append(k_len)
                grp_ep_lens_cpu.append(
                    torch.full((q_len,), seg_ep_lengths[seg_idx], dtype=torch.long)
                )
                grp_q_total += q_len
                cu_q_list.append(grp_q_total)
                cu_k_list.append(cu_k_list[-1] + k_len)
                seg_idx += 1

            q_idx_grp = torch.cat(grp_q_rows).to(device=dev)
            k_idx_grp = torch.cat(grp_k_rows).to(device=dev)
            q_pos_grp = query_positions[q_idx_grp]
            q_ep_grp = torch.cat(grp_ep_lens_cpu).to(device=dev)
            k_scale_grp = bank.scale_ids[k_idx_grp]
            k_coords_grp = bank.coords[k_idx_grp]
            cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device=dev)
            cu_k = torch.tensor(cu_k_list, dtype=torch.int32, device=dev)
            max_q = max(grp_q_lens)
            max_k = max(grp_k_lens)

            def _run_group(
                q_h_sub: torch.Tensor,
                slots_all: torch.Tensor,
                k_idx: torch.Tensor = k_idx_grp,
                q_pos: torch.Tensor = q_pos_grp,
                q_ep: torch.Tensor = q_ep_grp,
                k_sc: torch.Tensor = k_scale_grp,
                k_co: torch.Tensor = k_coords_grp,
                cq: torch.Tensor = cu_q,
                ck: torch.Tensor = cu_k,
                mq: int = max_q,
                mk: int = max_k,
            ) -> torch.Tensor:
                q = self.q_proj(self.q_norm(q_h_sub)).reshape(-1, 8, 128)
                q = _apply_rope_128(q, self._query_angles(q_pos, q_ep))
                slots = slots_all[k_idx] + self.scale_embed(k_sc)
                kv_input = self.kv_norm(slots)
                k = self.k_proj(kv_input).reshape(-1, 2, 128)
                v = self.v_proj(kv_input).reshape(-1, 2, 128)
                k = _apply_rope_128(k, self._slot_angles(k_co))
                attended = flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cq,
                    cu_seqlens_k=ck,
                    max_seqlen_q=mq,
                    max_seqlen_k=mk,
                    dropout_p=0.0,
                    causal=False,
                )
                gated = attended.float() * torch.tanh(self.head_gate)[None, :, None]
                return self.o_proj(gated.to(q_h_sub.dtype).reshape(-1, HIDDEN))

            q_h_grp = queries_h[q_idx_grp]
            update_parts.append(
                checkpoint(_run_group, q_h_grp, bank.slots, use_reentrant=False)
                if use_ckpt
                else _run_group(q_h_grp, bank.slots)
            )

        update = update_parts[0] if len(update_parts) == 1 else torch.cat(update_parts, dim=0)
        return queries_h.index_copy(0, query_indices, queries_h[query_indices] + update)

    @torch.no_grad()
    def project_episode_kv_all(
        self, single_output: SensoryOutput | None
    ) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        """Project all sensory slots of one episode for incremental decode (`pos >= max(first_visible)`)."""
        if single_output is None or single_output.slots.shape[0] == 0:
            return None
        slots = single_output.slots + self.scale_embed(single_output.scale_ids)
        kv_input = self.kv_norm(slots)
        k_all = _apply_rope_128(
            self.k_proj(kv_input).reshape(-1, 2, 128),
            self._slot_angles(single_output.coords),
        )
        v_all = self.v_proj(kv_input).reshape(-1, 2, 128)
        max_fv = int(single_output.first_visible.max().item())
        return k_all, v_all, max_fv

    @torch.no_grad()
    def step_cached_kv(
        self,
        queries_h: torch.Tensor,
        positions: torch.Tensor,
        episode_lengths: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        kv_seqlens: torch.Tensor,
        kv_batch_idx: torch.Tensor,
        min_visible_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """CUDA-Graph-safe zero-D2H single-token sensory read over shared per-group KV caches.

        `queries_h`: `[B, 1024]` BF16
        `positions`: `[B]` int64 (0-based token index)
        `episode_lengths`: `[B]` int64 (1-based current sequence length = `positions + 1`)
        `k_cache`, `v_cache`: `[G_cap, S_cap, 2, 128]` BF16 (`S_cap >= 1`)
        `kv_seqlens`: `[B]` int32 (`0` for text-only episodes)
        `kv_batch_idx`: `[B]` int32 mapping each slot `b` to its shared group row in `k_cache`
        """
        if queries_h.shape[0] == 0:
            return queries_h
        active = kv_seqlens > 0
        if min_visible_pos is not None:
            active = active & (positions >= min_visible_pos)
        safe_seqlens = torch.where(active, kv_seqlens, 1)
        q = self.q_proj(self.q_norm(queries_h)).reshape(-1, 8, 128)
        q = _apply_rope_128(q, self._query_angles(positions, episode_lengths))
        attended = flash_attn_with_kvcache(
            q[:, None],
            k_cache,
            v_cache,
            cache_seqlens=safe_seqlens,
            cache_batch_idx=kv_batch_idx,
            causal=False,
        )[:, 0]
        gated = attended.float() * torch.tanh(self.head_gate)[None, :, None]
        update = self.o_proj(gated.to(queries_h.dtype).reshape(-1, HIDDEN))
        return torch.where(active[:, None], queries_h + update, queries_h)

    @torch.no_grad()
    def prepare_episode_kv(self, single_output: SensoryOutput | None) -> CachedEpisodeSensoryKV | None:
        """Pre-project static per-boundary K/V and CPU visibility bounds for a single episode."""
        if single_output is None or single_output.slots.shape[0] == 0:
            return None
        fv_cpu = single_output.first_visible.detach().cpu()
        boundaries = torch.unique(fv_cpu, sorted=True).tolist()
        dev = single_output.slots.device
        segments: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        for raw_b in boundaries:
            boundary = int(raw_b)
            k_rows = torch.nonzero(fv_cpu <= boundary, as_tuple=False).flatten()
            if k_rows.numel() == 0:
                continue
            k_idx = k_rows.to(device=dev)
            slots = single_output.slots[k_idx] + self.scale_embed(single_output.scale_ids[k_idx])
            kv_input = self.kv_norm(slots)
            k_b = _apply_rope_128(
                self.k_proj(kv_input).reshape(-1, 2, 128),
                self._slot_angles(single_output.coords[k_idx]),
            )
            v_b = self.v_proj(kv_input).reshape(-1, 2, 128)
            segments.append((boundary, k_b, v_b))
        return CachedEpisodeSensoryKV(segments=tuple(segments)) if segments else None

    @torch.no_grad()
    def forward_cached_episodes(
        self,
        queries_h: torch.Tensor,
        episode_lengths: list[int],
        episode_kvs: list[CachedEpisodeSensoryKV | None],
        *,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        """Zero-D2H-sync sensory read over complete packed episodes or last-token queries."""
        if queries_h.shape[0] == 0 or not episode_lengths:
            return queries_h
        dev = queries_h.device
        # Each tuple: (q_global_start, q_local_pos_start, q_len, ep_len, k_b, v_b)
        segs: list[tuple[int, int, int, int, torch.Tensor, torch.Tensor]] = []
        if last_token_only:
            for ep, (ep_len, ckv) in enumerate(zip(episode_lengths, episode_kvs)):
                if ckv is None:
                    continue
                q_pos = ep_len - 1
                chosen: tuple[int, torch.Tensor, torch.Tensor] | None = None
                for seg in ckv.segments:
                    if seg[0] <= q_pos:
                        chosen = seg
                    else:
                        break
                if chosen is not None:
                    segs.append((ep, q_pos, 1, ep_len, chosen[1], chosen[2]))
        else:
            ep_offset = 0
            for ep_len, ckv in zip(episode_lengths, episode_kvs):
                if ckv is not None:
                    n_b = len(ckv.segments)
                    for idx_b, (boundary, k_b, v_b) in enumerate(ckv.segments):
                        if boundary >= ep_len:
                            continue
                        stop = ckv.segments[idx_b + 1][0] if idx_b + 1 < n_b else ep_len
                        q_num = stop - boundary
                        if q_num <= 0:
                            continue
                        for q_start in range(0, q_num, READER_QUERY_CHUNK):
                            sub_len = min(READER_QUERY_CHUNK, q_num - q_start)
                            segs.append(
                                (
                                    ep_offset + boundary + q_start,
                                    boundary + q_start,
                                    sub_len,
                                    ep_len,
                                    k_b,
                                    v_b,
                                )
                            )
                ep_offset += ep_len

        if not segs:
            return queries_h

        q_rows_all = [
            torch.arange(g_start, g_start + q_len, dtype=torch.long)
            for g_start, _, q_len, _, _, _ in segs
        ]
        query_indices = torch.cat(q_rows_all).to(device=dev)
        head_scale = torch.tanh(self.head_gate)[None, :, None]
        update_parts: list[torch.Tensor] = []
        num_segs = len(segs)
        seg_idx = 0
        while seg_idx < num_segs:
            grp_q_rows: list[torch.Tensor] = []
            grp_q_pos: list[torch.Tensor] = []
            grp_ep_lens: list[torch.Tensor] = []
            grp_k: list[torch.Tensor] = []
            grp_v: list[torch.Tensor] = []
            grp_q_lens: list[int] = []
            grp_k_lens: list[int] = []
            grp_q_total = 0
            cu_q_list = [0]
            cu_k_list = [0]
            while seg_idx < num_segs:
                _, pos_start, q_len, ep_len, k_b, v_b = segs[seg_idx]
                if grp_q_rows and grp_q_total + q_len > READER_QUERY_CHUNK:
                    break
                k_len = int(k_b.shape[0])
                grp_q_rows.append(q_rows_all[seg_idx])
                grp_q_pos.append(torch.arange(pos_start, pos_start + q_len, dtype=torch.long))
                grp_ep_lens.append(torch.full((q_len,), ep_len, dtype=torch.long))
                grp_k.append(k_b)
                grp_v.append(v_b)
                grp_q_lens.append(q_len)
                grp_k_lens.append(k_len)
                grp_q_total += q_len
                cu_q_list.append(grp_q_total)
                cu_k_list.append(cu_k_list[-1] + k_len)
                seg_idx += 1

            q_idx_grp = torch.cat(grp_q_rows).to(device=dev)
            q_pos_grp = torch.cat(grp_q_pos).to(device=dev)
            q_ep_grp = torch.cat(grp_ep_lens).to(device=dev)
            k_cat = grp_k[0] if len(grp_k) == 1 else torch.cat(grp_k, dim=0)
            v_cat = grp_v[0] if len(grp_v) == 1 else torch.cat(grp_v, dim=0)
            cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device=dev)
            cu_k = torch.tensor(cu_k_list, dtype=torch.int32, device=dev)
            q_h_sub = queries_h[q_idx_grp]
            q = self.q_proj(self.q_norm(q_h_sub)).reshape(-1, 8, 128)
            q = _apply_rope_128(q, self._query_angles(q_pos_grp, q_ep_grp))
            attended = flash_attn_varlen_func(
                q,
                k_cat,
                v_cat,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=max(grp_q_lens),
                max_seqlen_k=max(grp_k_lens),
                dropout_p=0.0,
                causal=False,
            )
            gated = attended.float() * head_scale
            update_parts.append(self.o_proj(gated.to(q_h_sub.dtype).reshape(-1, HIDDEN)))

        update = update_parts[0] if len(update_parts) == 1 else torch.cat(update_parts, dim=0)
        return queries_h.index_copy(0, query_indices, queries_h[query_indices] + update)


class OmniModalModel(nn.Module):
    """Unified language engine with visual/audio anchors and dual 3D sensory reads."""

    def __init__(
        self,
        engine: OmniLanguageEngine,
        vision: OmniVisionBranch | None = None,
        audio: OmniAudioBranch | None = None,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.vision = vision if vision is not None else OmniVisionBranch()
        self.audio = audio if audio is not None else OmniAudioBranch()
        self.reader_sweep1 = SensoryReader3D()
        self.reader_sweep2 = SensoryReader3D()

    def phase1_trainable_parameters(self) -> tuple[nn.Parameter, ...]:
        """Freeze the inherited thinker and encoders; train only modality mergers and readers."""
        self.engine.requires_grad_(False)
        self.vision.patch_embed.requires_grad_(False)
        self.vision.pos_embed.requires_grad_(False)
        self.vision.blocks.requires_grad_(False)
        self.vision.merger.requires_grad_(True)
        self.audio.encoder.requires_grad_(False)
        self.audio.merger.requires_grad_(True)
        self.reader_sweep1.requires_grad_(True)
        self.reader_sweep2.requires_grad_(True)
        trainable = tuple(parameter for parameter in self.parameters() if parameter.requires_grad)
        expected = (
            tuple(self.vision.merger.parameters())
            + tuple(self.audio.merger.parameters())
            + tuple(self.reader_sweep1.parameters())
            + tuple(self.reader_sweep2.parameters())
        )
        if tuple(map(id, trainable)) != tuple(map(id, expected)):
            raise ValueError("Phase 1 trainable parameter partition differs")
        return trainable

    @staticmethod
    def _validate_output(output: SensoryOutput, episode_count: int, device: torch.device) -> None:
        if not isinstance(output, SensoryOutput):
            raise ValueError("multimodal outputs must use the SensoryOutput contract")
        anchor_count, slot_count = output.anchors.shape[0], output.slots.shape[0]
        expected = (
            (output.anchors, (anchor_count, HIDDEN), torch.bfloat16),
            (output.anchor_episode_ids, (anchor_count,), torch.int32),
            (output.anchor_first_visible, (anchor_count,), torch.long),
            (output.slots, (slot_count, HIDDEN), torch.bfloat16),
            (output.coords, (slot_count, 3), torch.float32),
            (output.scale_ids, (slot_count,), torch.long),
            (output.episode_ids, (slot_count,), torch.int32),
            (output.first_visible, (slot_count,), torch.long),
        )
        for tensor, shape, dtype in expected:
            if tensor.device != device or tensor.shape != shape or tensor.dtype != dtype:
                raise ValueError("multimodal output tensor shape, dtype or device differs")
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                raise ValueError("multimodal output contains non-finite values")
        if bool(
            ((output.anchor_episode_ids < 0) | (output.anchor_episode_ids >= episode_count)).any()
        ):
            raise ValueError("multimodal anchor episode is outside the packed batch")
        if bool(((output.episode_ids < 0) | (output.episode_ids >= episode_count)).any()):
            raise ValueError("sensory slot episode is outside the packed batch")

    def build_multimodal_embeds(
        self,
        input_ids: torch.Tensor,
        packed: PackedBatch,
        vision_output: SensoryOutput | None = None,
        audio_output: SensoryOutput | None = None,
    ) -> torch.Tensor:
        """Replace each modality pad with its matching causal summary anchor."""
        if input_ids.device.type != "cuda" or input_ids.dtype != torch.long or input_ids.ndim != 1:
            raise ValueError("multimodal packed IDs must be CUDA int64 [tokens]")
        if input_ids.shape[0] != packed.positions.shape[0]:
            raise ValueError("packed token IDs and episode metadata differ")
        lengths = packed.cu_seqlens_i64.diff()
        episode_count = len(lengths)
        outputs = []
        if vision_output is not None:
            self._validate_output(vision_output, episode_count, input_ids.device)
            outputs.append(
                (
                    vision_output,
                    torch.isin(
                        input_ids,
                        torch.tensor(
                            (IMAGE_PAD_ID, VIDEO_PAD_ID),
                            device=input_ids.device,
                            dtype=input_ids.dtype,
                        ),
                    ),
                )
            )
        if audio_output is not None:
            self._validate_output(audio_output, episode_count, input_ids.device)
            outputs.append(
                (
                    audio_output,
                    input_ids == AUDIO_PAD_ID,
                )
            )
        if not outputs:
            return self.engine.core.embed_tokens(input_ids)

        embeds = self.engine.core.embed_tokens(input_ids).clone()
        offsets = packed.cu_seqlens_i64.tolist()
        for output, token_mask in outputs:
            anchors = output.anchors
            placeholders = torch.nonzero(token_mask, as_tuple=False).flatten()
            if placeholders.numel() != anchors.shape[0]:
                raise ValueError("modality anchor count does not match serialized pad positions")
            permutation = []
            ordered_placeholders = []
            for episode, (start, end) in enumerate(zip(offsets, offsets[1:])):
                pad_rows = placeholders[(placeholders >= start) & (placeholders < end)]
                anchor_rows = torch.nonzero(
                    output.anchor_episode_ids == episode, as_tuple=False
                ).flatten()
                if pad_rows.numel() != anchor_rows.numel():
                    raise ValueError("modality anchor and placeholder counts differ by episode")
                anchor_order = torch.argsort(output.anchor_first_visible[anchor_rows], stable=True)
                permutation.append(anchor_rows[anchor_order])
                ordered_placeholders.append(pad_rows)
            anchor_indices = (
                torch.cat(permutation) if permutation else placeholders.new_empty((0,))
            )
            placeholder_indices = (
                torch.cat(ordered_placeholders)
                if ordered_placeholders
                else placeholders.new_empty((0,))
            )
            if anchor_indices.numel() and bool(
                (
                    output.anchor_first_visible[anchor_indices]
                    > packed.positions[placeholder_indices]
                ).any()
            ):
                raise ValueError("modality anchor is serialized before its first-visible position")
            if anchor_indices.numel():
                embeds[placeholder_indices] = anchors[anchor_indices]
        return embeds

    @staticmethod
    def _combine_banks(
        vision_output: SensoryOutput | None,
        audio_output: SensoryOutput | None,
        device: torch.device,
    ) -> SensoryBank:
        outputs = [output for output in (vision_output, audio_output) if output is not None]
        if outputs:
            return SensoryBank(
                slots=torch.cat([output.slots for output in outputs]),
                coords=torch.cat([output.coords for output in outputs]),
                scale_ids=torch.cat([output.scale_ids for output in outputs]),
                episode_ids=torch.cat([output.episode_ids for output in outputs]),
                first_visible=torch.cat([output.first_visible for output in outputs]),
            )
        empty = torch.empty(0, device=device)
        return SensoryBank(
            slots=empty.reshape(0, HIDDEN).to(torch.bfloat16),
            coords=empty.reshape(0, 3),
            scale_ids=empty.to(torch.long),
            episode_ids=empty.to(torch.int32),
            first_visible=empty.to(torch.long),
        )

    def forward_packed(
        self,
        input_ids: torch.Tensor,
        packed: PackedBatch,
        schedule: Sweep2Schedule,
        vision_output: SensoryOutput | None = None,
        audio_output: SensoryOutput | None = None,
    ) -> torch.Tensor:
        """Run complete episodes through both sweeps with causal modality visibility."""
        if vision_output is None and audio_output is None:
            return self.engine.forward_packed(packed, schedule, input_ids=input_ids)
        embeds = self.build_multimodal_embeds(input_ids, packed, vision_output, audio_output)
        bank = self._combine_banks(vision_output, audio_output, input_ids.device)
        episode_lengths = [int(length) for length in packed.cu_seqlens_i64.diff().tolist()]

        def sensory_hook(
            hidden: torch.Tensor, stage: str, active_indices: torch.Tensor | None = None
        ) -> torch.Tensor:
            if stage == "pre_sweep1":
                return self.reader_sweep1(
                    hidden,
                    packed.seq_idx[0],
                    packed.positions,
                    episode_lengths,
                    bank,
                )
            if stage == "pre_sweep2" and active_indices is not None:
                return self.reader_sweep2(
                    hidden,
                    packed.seq_idx[0, active_indices],
                    packed.positions[active_indices],
                    episode_lengths,
                    bank,
                )
            raise ValueError("unknown sensory injection point")

        return self.engine.forward_packed(
            packed,
            schedule,
            inputs_embeds=embeds,
            sensory_hook=sensory_hook,
        )

    @torch.no_grad()
    def build_single_episode_embeds(
        self,
        prompt_ids: list[int] | torch.Tensor,
        vision_output: SensoryOutput | None = None,
        audio_output: SensoryOutput | None = None,
    ) -> torch.Tensor:
        """Build `[L, 1024]` BF16 embeddings for one episode with modality summary anchors injected."""
        dev = self.engine.core.embed_tokens.weight.device
        ids_t = (
            prompt_ids.to(device=dev, dtype=torch.long)
            if isinstance(prompt_ids, torch.Tensor)
            else torch.tensor(prompt_ids, dtype=torch.long, device=dev)
        )
        if vision_output is None and audio_output is None:
            return self.engine.core.embed_tokens(ids_t)
        from src.omni_core import build_packed_metadata

        packed = build_packed_metadata([int(ids_t.numel())], dev)
        return self.build_multimodal_embeds(ids_t, packed, vision_output, audio_output)

    @torch.no_grad()
    def forward_generation_from_cached_evidence(
        self,
        evidence: torch.Tensor,
        packed: PackedBatch,
        schedule: Sweep2Schedule,
        episode_lengths: list[int],
        sweep1_kvs: list[CachedEpisodeSensoryKV | None],
        sweep2_kvs: list[CachedEpisodeSensoryKV | None],
    ) -> torch.Tensor:
        """Run Sweep 1 + MemoryCell + Sweep 2 on incrementally cached Source evidence with zero D2H syncs."""

        def sensory_hook(
            hidden: torch.Tensor, stage: str, active_indices: torch.Tensor | None = None
        ) -> torch.Tensor:
            if stage == "pre_sweep1":
                return self.reader_sweep1.forward_cached_episodes(
                    hidden, episode_lengths, sweep1_kvs, last_token_only=False
                )
            if stage == "pre_sweep2" and active_indices is not None:
                return self.reader_sweep2.forward_cached_episodes(
                    hidden, episode_lengths, sweep2_kvs, last_token_only=True
                )
            raise ValueError("unknown sensory injection point")

        return self.engine.forward_from_evidence(
            evidence,
            packed,
            schedule,
            sensory_hook=sensory_hook,
        )

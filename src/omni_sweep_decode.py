# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Inference-only archive and exclusive-memory state for incremental pure W=1 Omni sweeps."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from src.omni_core import (
    HIDDEN,
    PROCEDURE,
    ROPE_DIM,
    _SegmentedMemoryPrefix,
    _local_gqa_attention,
    build_packed_metadata,
    build_sweep2_schedule,
    require_cuda,
    rotate_partial,
)
from src.core.memory import _segmented_affine_scan
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache


class SweepDecodeCache:
    """CUDA BF16 pure W=1 two-sweep decoding with persistent FP32 exclusive memory."""

    def __init__(self, engine: Any, max_new_tokens: int = 512,
                 *, fused_norms: bool = True, packed_kv_projection: bool = True,
                 reader_sweep1: Any = None, reader_sweep2: Any = None,
                 adaptive_graph_stop: bool = False, adaptive_graph_stop_k3: bool = False) -> None:
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        self.engine = engine
        self.fused_norms = fused_norms
        self.packed_kv_projection = bool(packed_kv_projection)
        self.adaptive_graph_stop = adaptive_graph_stop
        self.adaptive_graph_stop_k3 = adaptive_graph_stop_k3
        self.max_new_tokens = max_new_tokens
        self.reader_sweep1 = reader_sweep1
        self.reader_sweep2 = reader_sweep2
        self.workspaces = 1
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        self.lengths: torch.Tensor | None = None
        self.memory_state: torch.Tensor | None = None
        self.cache_rows: torch.Tensor | None = None
        self._has_sensory = False
        self._s1_k: torch.Tensor | None = None
        self._s1_v: torch.Tensor | None = None
        self._s2_k: torch.Tensor | None = None
        self._s2_v: torch.Tensor | None = None
        self.sensory_seqlens: torch.Tensor | None = None
        self.sensory_batch_idx: torch.Tensor | None = None
        self.sensory_min_pos: torch.Tensor | None = None
        self.capacity = 0
        self._maximum_length = 0
        self._original_batch_size = 0
        proc_blocks = tuple(engine.core.procedure.values())
        k0 = proc_blocks[0].self_attn.k_proj.weight
        v0 = proc_blocks[0].self_attn.v_proj.weight
        if k0.device.type != "cuda" or k0.dtype != torch.bfloat16:
            raise ValueError("Sweep decoding requires CUDA BF16 model weights")
        with torch.no_grad():
            self._kv_weight_batch = k0.new_empty(
                (len(proc_blocks), k0.shape[0] + v0.shape[0], k0.shape[1])
            )
            self._kv_weights = [self._kv_weight_batch[i] for i in range(len(proc_blocks))]
            self._mix_weights: list[tuple[torch.Tensor, torch.Tensor]] = []
            self._address_weight: torch.Tensor | None = None
            self._address_bias: torch.Tensor | None = None
            self._mlps: list[Any] = []
            if self.fused_norms:
                from src.omni_decode_mlp import prepare_mlp

                controller = engine.core.controller
                self._mix_weights = [
                    (module.weight.detach().float().clone(), module.bias.detach().float().clone())
                    for module in controller.mix
                ]
                self._address_weight = controller.address.weight.detach().float().clone()
                self._address_bias = controller.address.bias.detach().float().clone()
                self._mlps = [prepare_mlp(block.mlp) for block in proc_blocks]
            self.refresh_weights()

    @torch.no_grad()
    def refresh_weights(self) -> None:
        """Update all cached Sweep weight copies in-place, preserving every `data_ptr()`."""
        proc_blocks = tuple(self.engine.core.procedure.values())
        for i, block in enumerate(proc_blocks):
            kw = block.self_attn.k_proj.weight
            vw = block.self_attn.v_proj.weight
            k_rows = kw.shape[0]
            self._kv_weight_batch[i, :k_rows].copy_(kw)
            self._kv_weight_batch[i, k_rows:].copy_(vw)
        if self.fused_norms:
            from src.omni_decode_mlp import refresh_mlp

            controller = self.engine.core.controller
            for (mw, mb), module in zip(self._mix_weights, controller.mix, strict=True):
                mw.copy_(module.weight)
                mb.copy_(module.bias)
            self._address_weight.copy_(controller.address.weight)
            self._address_bias.copy_(controller.address.bias)
            for prepared, block in zip(self._mlps, proc_blocks, strict=True):
                refresh_mlp(prepared, block.mlp)

    @property
    def batch_size(self) -> int:
        return 0 if self.lengths is None else self.lengths.numel()

    def mutable_tensors(self) -> list[torch.Tensor]:
        return [value for value in (self.lengths, self.memory_state) if value is not None]

    def _validate_evidence(self, evidence: torch.Tensor) -> None:
        require_cuda(evidence, "source evidence")
        if evidence.ndim != 2 or evidence.shape[1] != HIDDEN or evidence.dtype != torch.bfloat16:
            raise ValueError("source evidence must be CUDA BF16 [tokens, 1024]")
        if evidence.device != self.engine.core.embed_tokens.weight.device:
            raise ValueError("source evidence and engine must share a CUDA device")

    @staticmethod
    def _rotate(x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        cos, sin = (value.reshape(value.shape[0], *([1] * (x.ndim - 2)), ROPE_DIM)
                    for value in rotary)
        part = x[..., :ROPE_DIM]
        rotated = torch.cat((-part[..., ROPE_DIM // 2:], part[..., :ROPE_DIM // 2]), dim=-1)
        return torch.cat((part * cos + rotated * sin, x[..., ROPE_DIM:]), dim=-1)

    def _norm(self, norm, x):
        if self.fused_norms:
            from src.omni_decode_kernels import donor_norm

            return donor_norm(x, norm.weight)
        return norm(x)

    def _key_value_from_raw(self, index: int, raw: torch.Tensor, positions: torch.Tensor,
                            rotary: tuple[torch.Tensor, torch.Tensor] | None = None):
        attn = self.engine.core.procedure[str(PROCEDURE[index])].self_attn
        hidden_shape = raw.shape[:-1]
        raw_k, raw_v = raw.chunk(2, dim=-1)
        raw_k = raw_k.reshape(*hidden_shape, 2, 256)
        if rotary is not None and self.fused_norms:
            from src.omni_decode_rope import norm_rope

            key = norm_rope(raw_k, attn.k_norm.weight, *rotary)
            return key, raw_v.reshape(*hidden_shape, 2, 256)
        key = (attn.k_norm(raw_k) if rotary is None else self._norm(attn.k_norm, raw_k))
        value = raw_v.reshape(*hidden_shape, 2, 256)
        rotated = (rotate_partial(key, positions, self.engine.core.inv_freq)
                   if rotary is None else self._rotate(key, rotary))
        return rotated, value

    def _key_value(self, index: int, hidden: torch.Tensor, positions: torch.Tensor,
                   rotary: tuple[torch.Tensor, torch.Tensor] | None = None):
        raw = F.linear(hidden, self._kv_weights[index])
        return self._key_value_from_raw(index, raw, positions, rotary)

    def _packed_step_key_values(
        self, evidence: torch.Tensor, positions: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor],
    ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        if not self.packed_kv_projection or self._kv_weight_batch is None or evidence.shape[0] < 4:
            return None
        blocks = tuple(self.engine.core.procedure.values())
        normalized = torch.stack(
            [self._norm(block.input_layernorm, evidence) for block in blocks], dim=0
        )
        raw = torch.bmm(normalized, self._kv_weight_batch.transpose(1, 2))
        return [
            self._key_value_from_raw(index, raw[index], positions, rotary)
            for index in range(len(PROCEDURE))
        ]

    def _query(self, block, hidden, rotary):
        q, gate = block.self_attn.q_proj(hidden).reshape(*hidden.shape[:-1], 8, 512).chunk(2, dim=-1)
        if self.fused_norms:
            from src.omni_decode_rope import norm_rope

            return norm_rope(q, block.self_attn.q_norm.weight, *rotary), gate
        return self._rotate(self._norm(block.self_attn.q_norm, q), rotary), gate

    def _query_inputs(self, block, r, g, q_emb: torch.Tensor | None = None):
        r_q = (r + q_emb) if q_emb is not None else r
        if self.fused_norms:
            from src.omni_decode_sweep_kernels import query_norm

            if q_emb is None:
                return query_norm(r, g, block.input_layernorm.weight)
            q_in, _ = query_norm(r_q, g, block.input_layernorm.weight)
            _, mix_in = query_norm(r, g, block.input_layernorm.weight)
            return q_in, mix_in
        return self._norm(block.input_layernorm, r_q + 0.1 * g), None

    def _update_goals(self, r, g):
        controller = self.engine.core.controller
        if not self.fused_norms:
            return controller.update_goals_root(r, g)
        from src.omni_decode_sweep_kernels import goal_finish, norm_gate

        _, _, gamma, normalized_r = norm_gate(
            r, g, controller.goal_gate_weight, controller.goal_gate_bias, normalize_r=True,
        )
        projected = controller.goal(normalized_r)
        return goal_finish(projected, controller.role, g, gamma)

    def _write_scratch(self, r_next, old_goal, old_scratch):
        controller = self.engine.core.controller
        if not self.fused_norms:
            return controller.write_scratch(r_next, old_goal, old_scratch)
        from src.omni_decode_sweep_kernels import norm_gate, scratch_finish

        z, z_float, rho, _ = norm_gate(
            r_next, old_goal, controller.strength_weight, controller.strength_bias,
        )
        logits = F.linear(z_float, self._address_weight, self._address_bias)
        projected = controller.payload(z)
        return scratch_finish(logits, projected, rho, old_scratch)

    def _reserve(self, minimum: int) -> None:
        if minimum <= self.capacity:
            return
        capacity = max(minimum, 2 * self.capacity)
        for arrays in (self.keys, self.values):
            for index, previous in enumerate(arrays):
                enlarged = previous.new_empty((self._original_batch_size, capacity, 2, 256))
                enlarged[:, : self.capacity].copy_(previous)
                arrays[index] = enlarged
        self.capacity = capacity

    def _setup_sensory_decode_kv(
        self,
        sensory_outputs: list[Any | None] | None,
        batch_size: int,
        device: torch.device,
    ) -> tuple[list[Any | None] | None, list[Any | None] | None]:
        has_any = bool(
            sensory_outputs
            and any(out is not None and out.slots.shape[0] > 0 for out in sensory_outputs)
        )
        if not has_any:
            self._has_sensory = False
            self._s1_k = self._s1_v = self._s2_k = self._s2_v = None
            self.sensory_seqlens = None
            self.sensory_batch_idx = None
            self.sensory_min_pos = None
            return None, None
        if self.reader_sweep1 is None or self.reader_sweep2 is None:
            raise ValueError("Multimodal SweepDecodeCache requires reader_sweep1 and reader_sweep2")
        if len(sensory_outputs) != batch_size:
            raise ValueError("sensory_outputs length must match batch size")
        s1_ckvs = [self.reader_sweep1.prepare_episode_kv(out) for out in sensory_outputs]
        s2_ckvs = [self.reader_sweep2.prepare_episode_kv(out) for out in sensory_outputs]
        s1_proj = [
            (ckv.segments[-1][1], ckv.segments[-1][2], ckv.segments[-1][0])
            if (ckv is not None and ckv.segments)
            else self.reader_sweep1.project_episode_kv_all(out)
            for out, ckv in zip(sensory_outputs, s1_ckvs)
        ]
        s2_proj = [
            (ckv.segments[-1][1], ckv.segments[-1][2], ckv.segments[-1][0])
            if (ckv is not None and ckv.segments)
            else self.reader_sweep2.project_episode_kv_all(out)
            for out, ckv in zip(sensory_outputs, s2_ckvs)
        ]
        max_slots = max(
            (int(proj[0].shape[0]) for proj in s1_proj if proj is not None),
            default=1,
        )
        s_cap = max(1, max_slots)
        self._s1_k = torch.zeros((batch_size, s_cap, 2, 128), dtype=torch.bfloat16, device=device)
        self._s1_v = torch.zeros((batch_size, s_cap, 2, 128), dtype=torch.bfloat16, device=device)
        self._s2_k = torch.zeros((batch_size, s_cap, 2, 128), dtype=torch.bfloat16, device=device)
        self._s2_v = torch.zeros((batch_size, s_cap, 2, 128), dtype=torch.bfloat16, device=device)
        seqlens_cpu = [0] * batch_size
        min_pos_cpu = [0] * batch_size
        for ep, (p1, p2) in enumerate(zip(s1_proj, s2_proj)):
            if p1 is not None and p2 is not None:
                n_s = int(p1[0].shape[0])
                self._s1_k[ep, :n_s].copy_(p1[0])
                self._s1_v[ep, :n_s].copy_(p1[1])
                self._s2_k[ep, :n_s].copy_(p2[0])
                self._s2_v[ep, :n_s].copy_(p2[1])
                seqlens_cpu[ep] = n_s
                min_pos_cpu[ep] = max(int(p1[2]), int(p2[2]))
        self.sensory_seqlens = torch.tensor(seqlens_cpu, dtype=torch.int32, device=device)
        self.sensory_batch_idx = torch.arange(batch_size, dtype=torch.int32, device=device)
        self.sensory_min_pos = torch.tensor(min_pos_cpu, dtype=torch.long, device=device)
        self._has_sensory = True
        return s1_ckvs, s2_ckvs

    @torch.no_grad()
    def prefill(
        self,
        evidence: torch.Tensor,
        lengths: list[int],
        *,
        sensory_outputs: list[Any | None] | None = None,
    ) -> torch.Tensor:
        self._validate_evidence(evidence)
        if not lengths or any(type(length) is not int or length < 1 for length in lengths):
            raise ValueError("prefill requires positive episode lengths")
        if sum(lengths) != evidence.shape[0]:
            raise ValueError("episode lengths do not match packed evidence")
        device = evidence.device
        engine = self.engine
        self._original_batch_size = len(lengths)
        self._maximum_length = max(lengths)
        self.capacity = self._maximum_length + self.max_new_tokens
        self.lengths = torch.tensor(lengths, dtype=torch.int32, device=device)
        self.cache_rows = torch.arange(len(lengths), dtype=torch.int32, device=device)
        s1_ckvs, s2_ckvs = self._setup_sensory_decode_kv(sensory_outputs, len(lengths), device)
        if s1_ckvs is not None:
            evidence = self.reader_sweep1.forward_cached_episodes(
                evidence, lengths, s1_ckvs, last_token_only=False
            )
        packed = build_packed_metadata(lengths, device)
        last = packed.cu_seqlens_i64[1:] - 1
        projected = tuple(
            self._key_value(i, block.input_layernorm(evidence), packed.positions)
            for i, block in enumerate(engine.core.procedure.values())
        )
        shape = (len(lengths), self.capacity, 2, 256)
        self.keys = [evidence.new_empty(shape) for _ in PROCEDURE]
        self.values = [evidence.new_empty(shape) for _ in PROCEDURE]
        start = 0
        for episode, length in enumerate(lengths):
            end = start + length
            for index, (key, value) in enumerate(projected):
                self.keys[index][episode, :length].copy_(key[start:end])
                self.values[index][episode, :length].copy_(value[start:end])
            start = end

        r, g, c = engine.core.controller.initialize_root(evidence)
        for index, (key, value) in enumerate(projected):
            r, g, c = engine._substep_sweep1_root(r, g, c, key, value, packed, index)
        beta, payload = engine.memory.writes(engine.core.controller.terminal_read_root(r, g, c))
        prefix = _SegmentedMemoryPrefix.apply(beta, payload, packed.is_episode_start, None)
        r_last, g_last, c_last = r[last, 0], g[last, 0], c[last, 0]
        memory_before_last = prefix[last]
        root = engine.memory.apply_injection(r_last, g_last, memory_before_last, engine.alpha)
        if s2_ckvs is not None:
            root = self.reader_sweep2.forward_cached_episodes(
                root, lengths, s2_ckvs, last_token_only=True
            )
        beta_last = beta[last, :, None]
        self.memory_state = (
            (1.0 - beta_last) * memory_before_last + beta_last * payload[last, None, :]
        ).contiguous()

        mask = torch.zeros(evidence.shape[0], dtype=torch.bool, device=device)
        mask[last] = True
        schedule = build_sweep2_schedule(packed, mask)
        r_anchor = root[:, None, :]
        r = r_anchor
        g = g_last[:, None, :]
        c = c_last[:, None, :, :]
        controller = engine.core.controller
        use_traj_refinement = bool(getattr(controller, "loop_refinement", False))
        traj_slots: list[torch.Tensor] = []
        num_loops = max(1, int(getattr(engine, "sweep2_num_loops", 1)))
        anchor_alpha = float(getattr(engine, "sweep2_loop_anchor_alpha", 0.25))
        early_stop_eps = float(getattr(engine, "sweep2_early_stop_eps", 0.0))
        delta_tensors: list[torch.Tensor] = []
        b_rows = int(r.shape[0])
        converged = (
            torch.zeros(b_rows, dtype=torch.bool, device=device)
            if early_stop_eps > 0.0 and num_loops > 1
            else None
        )
        token_loop_counts = (
            torch.zeros(b_rows, dtype=torch.int32, device=device)
            if converged is not None
            else None
        )
        executed_loops = 0
        for loop_i in range(num_loops):
            r_frozen, g_frozen, c_frozen = r, g, c
            r_prev = r.detach()
            if loop_i > 0 and not use_traj_refinement:
                learned_alpha = controller.loop_anchor_alpha(loop_i)
                if learned_alpha is not None:
                    a_f = learned_alpha.to(dtype=r.dtype)
                    r = (1.0 - a_f) * r + a_f * r_anchor
                elif anchor_alpha > 0.0:
                    r = (1.0 - anchor_alpha) * r + anchor_alpha * r_anchor
            r_in, g_in, c_in = r, g, c
            traj_bank = torch.cat(traj_slots, dim=2) if traj_slots else None
            step_emb = controller.loop_step_embedding(loop_i, r.dtype)
            if step_emb is not None:
                r = r + step_emb
            for index, (key, value) in enumerate(projected):
                r, g, c = engine._substep_sweep2_root(
                    r, g, c, key, value, packed.positions[last], schedule, index,
                    traj_bank=traj_bank, loop_i=loop_i,
                )
            if use_traj_refinement and loop_i > 0:
                r, g, c = controller.apply_loop_refinement(loop_i, r_in, g_in, c_in, r, g, c)
            if converged is not None and loop_i > 1:
                active_3d = (~converged)[:, None, None]
                active_4d = (~converged)[:, None, None, None]
                r = torch.where(active_3d, r, r_frozen)
                g = torch.where(active_3d, g, g_frozen)
                c = torch.where(active_4d, c, c_frozen)
            if use_traj_refinement and loop_i < num_loops - 1:
                traj_slots.append(controller.trajectory_snapshot(r, g))
            executed_loops = loop_i + 1
            if token_loop_counts is not None:
                if loop_i == 0:
                    token_loop_counts.fill_(1)
                else:
                    token_loop_counts.add_((~converged).to(torch.int32))
            if early_stop_eps > 0.0 and loop_i >= 1:
                rel_per_item = (r - r_prev).float().norm(dim=(1, 2)) / (
                    r.float().norm(dim=(1, 2)) + 1e-6
                )
                delta_tensors.append(rel_per_item.mean())
                if converged is not None:
                    converged = converged | (rel_per_item < early_stop_eps)
                    if bool(converged.all()):
                        break
        engine.last_sweep2_loop_deltas = (
            [float(x) for x in torch.stack(delta_tensors).tolist()] if delta_tensors else []
        )
        engine.last_sweep2_executed_loops = executed_loops
        engine.last_sweep2_executed_loop_counts = [executed_loops]
        engine.last_sweep2_token_loops = (
            token_loop_counts.detach() if token_loop_counts is not None else None
        )
        engine.last_sweep2_mean_token_loops = (
            float(token_loop_counts.float().mean().item())
            if token_loop_counts is not None and b_rows > 0
            else float(executed_loops)
        )
        return engine.core.final_norm(controller.terminal_read_root(r, g, c))

    def _local_update(
        self,
        r,
        g,
        c,
        q,
        gate,
        temporal,
        positions,
        index,
        rotary,
        mix_norm=None,
        *,
        is_sweep2: bool = False,
        traj_bank: torch.Tensor | None = None,
        loop_i: int = 0,
    ):
        engine = self.engine
        controller = engine.core.controller
        block = engine.core.procedure[str(PROCEDURE[index])]
        batch = r.shape[0]
        if self.fused_norms:
            from src.omni_decode_sweep_kernels import local_bank_norm

            normalized_bank = local_bank_norm(
                r, g, c, controller.slot, block.input_layernorm.weight, traj_bank
            )
        else:
            bank = controller.local_bank_root(r, g, c, traj_bank)
            normalized_bank = block.input_layernorm(bank)
        n_slots = int(normalized_bank.shape[2])
        positions_local = positions[:, None, None].expand(batch, 1, n_slots)
        key, value = self._key_value(index, normalized_bank, positions_local, rotary)
        if self.fused_norms:
            from src.omni_decode_sweep_kernels import local_attention_mix_gate

            weight, bias = self._mix_weights[index]
            logits = F.linear(mix_norm, weight, bias)
            gated = local_attention_mix_gate(logits, temporal, gate, q, key, value)
        else:
            local = _local_gqa_attention(
                q.reshape(batch, 8, 1, 256),
                key.reshape(batch, n_slots, 2, 256),
                value.reshape(batch, n_slots, 2, 256), None,
            ).reshape(batch, 1, 8, 256)
            mixed = controller.mix_heads(r, g, temporal, local, index)
            gated = mixed * gate.sigmoid()
        update = block.self_attn.o_proj(gated.reshape(batch, 1, 2048))
        if self.fused_norms:
            from src.omni_decode_kernels import residual_donor_norm

            u, normalized = residual_donor_norm(r, update, block.post_attention_layernorm.weight)
        else:
            u = r + update
            normalized = block.post_attention_layernorm(u)
        if self.fused_norms:
            from src.omni_decode_mlp import run_mlp

            mlp_out = run_mlp(self._mlps[index], normalized)
        else:
            mlp_out = block.mlp(normalized)
        if is_sweep2 and engine.sweep2_moe is not None and engine.enable_sweep2_moe:
            mlp_out = mlp_out + engine.sweep2_moe.forward_block(
                index, u, normalized, loop_idx=loop_i, record_stats=False
            )
        r_next = u + mlp_out
        g_next = self._update_goals(r, g)
        c_next = self._write_scratch(r_next, g, c)
        return r_next, g_next, c_next

    def _attention(self, q, index, *, key=None, value=None):
        return flash_attn_with_kvcache(
            q, self.keys[index], self.values[index], k=key, v=value,
            cache_seqlens=self.lengths, cache_batch_idx=self.cache_rows,
            softmax_scale=1.0 / 16.0, causal=True,
        )

    @torch.no_grad()
    def step(
        self,
        evidence_new: torch.Tensor,
        *,
        begin_tail: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        self._validate_evidence(evidence_new)
        if self.lengths is None or self.memory_state is None:
            raise RuntimeError("prefill must precede incremental Sweep decoding")
        if evidence_new.shape[0] != self.batch_size or not self.batch_size:
            raise ValueError("incremental evidence needs one row per active episode")
        self._reserve(self._maximum_length + 1)
        self._maximum_length += 1
        positions = self.lengths.to(torch.long)
        ep_lengths = positions + 1
        if self._has_sensory:
            evidence_new = self.reader_sweep1.step_cached_kv(
                evidence_new,
                positions,
                ep_lengths,
                self._s1_k,
                self._s1_v,
                self.sensory_seqlens,
                self.sensory_batch_idx,
                self.sensory_min_pos,
            )
        engine = self.engine
        capturing = torch.cuda.is_current_stream_capturing()
        freqs = positions.float()[:, None] * engine.core.inv_freq
        angles = torch.cat((freqs, freqs), dim=-1)
        rotary = (angles.cos().to(evidence_new.dtype), angles.sin().to(evidence_new.dtype))
        r, g, c = engine.core.controller.initialize_root(evidence_new)
        packed_key_values = self._packed_step_key_values(evidence_new, positions, rotary)
        for index, block in enumerate(engine.core.procedure.values()):
            if packed_key_values is None:
                key, value = self._key_value(
                    index, self._norm(block.input_layernorm, evidence_new), positions, rotary
                )
            else:
                key, value = packed_key_values[index]
            query_input, mix_norm = self._query_inputs(block, r, g)
            q, gate = self._query(block, query_input, rotary)
            temporal = self._attention(q[:, 0, None], index, key=key[:, None], value=value[:, None])
            r, g, c = self._local_update(
                r, g, c, q, gate, temporal, positions, index, rotary, mix_norm, is_sweep2=False
            )
        self.lengths.add_(1)
        beta, payload = engine.memory.writes(engine.core.controller.terminal_read_root(r, g, c))
        r_last, g_last, c_last = r[:, 0], g[:, 0], c[:, 0]
        root = engine.memory.apply_injection(r_last, g_last, self.memory_state, engine.alpha)
        if self._has_sensory:
            root = self.reader_sweep2.step_cached_kv(
                root,
                positions,
                ep_lengths,
                self._s2_k,
                self._s2_v,
                self.sensory_seqlens,
                self.sensory_batch_idx,
                self.sensory_min_pos,
            )
        beta = beta[:, :, None]
        self.memory_state.copy_((1.0 - beta) * self.memory_state + beta * payload[:, None, :])
        r_anchor = root[:, None, :]
        r = r_anchor
        g = g_last[:, None, :]
        c = c_last[:, None, :, :]
        controller = engine.core.controller
        use_traj_refinement = bool(getattr(controller, "loop_refinement", False))
        traj_slots: list[torch.Tensor] = []
        num_loops = max(1, int(getattr(engine, "sweep2_num_loops", 1)))
        anchor_alpha = float(getattr(engine, "sweep2_loop_anchor_alpha", 0.25))
        early_stop_eps = float(getattr(engine, "sweep2_early_stop_eps", 0.0))
        delta_tensors: list[torch.Tensor] = []
        b_rows = int(r.shape[0])
        converged = (
            torch.zeros(b_rows, dtype=torch.bool, device=evidence_new.device)
            if early_stop_eps > 0.0 and num_loops > 1
            else None
        )
        token_loop_counts = (
            torch.zeros(b_rows, dtype=torch.int32, device=evidence_new.device)
            if converged is not None
            else None
        )
        executed_loops = 0
        split_k3 = self.adaptive_graph_stop and self.adaptive_graph_stop_k3 and num_loops == 4
        for loop_i in range(num_loops):
            if begin_tail is not None and converged is not None and (
                loop_i == 2 or (loop_i == 3 and split_k3)
            ):
                # Each boundary reads the frozen states of all physical rows,
                # including finished episodes awaiting compaction.
                early = self._norm(engine.core.final_norm, controller.terminal_read_root(r, g, c))
                begin_tail(early, (~converged).any())
            r_frozen, g_frozen, c_frozen = r, g, c
            r_prev = r.detach()
            if loop_i > 0 and not use_traj_refinement:
                learned_alpha = controller.loop_anchor_alpha(loop_i)
                if learned_alpha is not None:
                    a_f = learned_alpha.to(dtype=r.dtype)
                    r = (1.0 - a_f) * r + a_f * r_anchor
                elif anchor_alpha > 0.0:
                    r = (1.0 - anchor_alpha) * r + anchor_alpha * r_anchor
            r_in, g_in, c_in = r, g, c
            traj_bank = torch.cat(traj_slots, dim=2) if traj_slots else None
            step_emb = controller.loop_step_embedding(loop_i, r.dtype)
            if step_emb is not None:
                r = r + step_emb
            for index, block in enumerate(engine.core.procedure.values()):
                q_emb = controller.loop_query_embedding(loop_i, index, r.dtype)
                query_input, mix_norm = self._query_inputs(block, r, g, q_emb=q_emb)
                q, gate = self._query(block, query_input, rotary)
                temporal = self._attention(q[:, 0, None], index)
                r, g, c = self._local_update(
                    r,
                    g,
                    c,
                    q,
                    gate,
                    temporal,
                    positions,
                    index,
                    rotary,
                    mix_norm,
                    is_sweep2=True,
                    traj_bank=traj_bank,
                    loop_i=loop_i,
                )
            if use_traj_refinement and loop_i > 0:
                r, g, c = controller.apply_loop_refinement(loop_i, r_in, g_in, c_in, r, g, c)
            if converged is not None and loop_i > 1:
                active_3d = (~converged)[:, None, None]
                active_4d = (~converged)[:, None, None, None]
                r = torch.where(active_3d, r, r_frozen)
                g = torch.where(active_3d, g, g_frozen)
                c = torch.where(active_4d, c, c_frozen)
            if use_traj_refinement and loop_i < num_loops - 1:
                traj_slots.append(controller.trajectory_snapshot(r, g))
            executed_loops = loop_i + 1
            if token_loop_counts is not None:
                if loop_i == 0:
                    token_loop_counts.fill_(1)
                else:
                    token_loop_counts.add_((~converged).to(torch.int32))
            if early_stop_eps > 0.0 and loop_i >= 1:
                rel_per_item = (r - r_prev).float().norm(dim=(1, 2)) / (
                    r.float().norm(dim=(1, 2)) + 1e-6
                )
                if not capturing:
                    delta_tensors.append(rel_per_item.mean())
                if converged is not None:
                    converged = converged | (rel_per_item < early_stop_eps)
                    if not capturing and bool(converged.all()):
                        break
        self.step_token_loops = token_loop_counts
        if not capturing:
            engine.last_sweep2_loop_deltas = (
                [float(x) for x in torch.stack(delta_tensors).tolist()] if delta_tensors else []
            )
            engine.last_sweep2_executed_loops = executed_loops
            engine.last_sweep2_executed_loop_counts = [executed_loops]
            engine.last_sweep2_token_loops = (
                token_loop_counts.detach() if token_loop_counts is not None else None
            )
            engine.last_sweep2_mean_token_loops = (
                float(token_loop_counts.float().mean().item())
                if token_loop_counts is not None and b_rows > 0
                else float(executed_loops)
            )
        return self._norm(engine.core.final_norm, controller.terminal_read_root(r, g, c))

    @torch.no_grad()
    def append_tokens(self, evidence_new: torch.Tensor, chunk_lengths: list[int]) -> torch.Tensor:
        """Append variable-length multi-token evidence chunks to each live episode."""
        self._validate_evidence(evidence_new)
        if self.lengths is None or self.memory_state is None or self.cache_rows is None:
            raise RuntimeError("prefill must precede append_tokens")
        if len(chunk_lengths) != self.batch_size or any(length < 1 for length in chunk_lengths):
            raise ValueError("append_tokens requires positive chunk length per active episode")
        if sum(chunk_lengths) != evidence_new.shape[0]:
            raise ValueError("chunk_lengths sum does not match evidence_new rows")
        if all(length == 1 for length in chunk_lengths):
            return self.step(evidence_new)

        device = evidence_new.device
        engine = self.engine
        old_lens = [int(v) for v in self.lengths.tolist()]
        rows_cpu = [int(v) for v in self.cache_rows.tolist()]
        new_lens = [old + add for old, add in zip(old_lens, chunk_lengths)]
        max_new_len = max(new_lens)
        self._reserve(max_new_len + self.max_new_tokens)
        self._maximum_length = max(self._maximum_length, max_new_len)

        pos_parts: list[torch.Tensor] = []
        ep_len_parts: list[torch.Tensor] = []
        rep_parts: list[torch.Tensor] = []
        cu_q_list = [0]
        cu_k_list = [0]
        last_local_list: list[int] = []
        for b, (old_l, add_l, new_l) in enumerate(zip(old_lens, chunk_lengths, new_lens)):
            p = torch.arange(old_l, new_l, dtype=torch.long, device=device)
            pos_parts.append(p)
            ep_len_parts.append(p + 1)
            rep_parts.append(torch.full((add_l,), b, dtype=torch.long, device=device))
            cu_q_list.append(cu_q_list[-1] + add_l)
            cu_k_list.append(cu_k_list[-1] + new_l)
            last_local_list.append(cu_q_list[-1] - 1)

        positions = torch.cat(pos_parts, dim=0)
        if self._has_sensory:
            rep_idx = torch.cat(rep_parts, dim=0)
            evidence_new = self.reader_sweep1.step_cached_kv(
                evidence_new,
                positions,
                torch.cat(ep_len_parts, dim=0),
                self._s1_k,
                self._s1_v,
                self.sensory_seqlens.index_select(0, rep_idx),
                self.sensory_batch_idx.index_select(0, rep_idx),
                self.sensory_min_pos.index_select(0, rep_idx),
            )

        freqs = positions.float()[:, None] * engine.core.inv_freq
        angles = torch.cat((freqs, freqs), dim=-1)
        rotary = (angles.cos().to(evidence_new.dtype), angles.sin().to(evidence_new.dtype))

        cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device=device)
        cu_k = torch.tensor(cu_k_list, dtype=torch.int32, device=device)
        max_q = max(chunk_lengths)
        max_k = max_new_len

        projected_new = tuple(
            self._key_value(i, block.input_layernorm(evidence_new), positions, rotary)
            for i, block in enumerate(engine.core.procedure.values())
        )
        cat_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for index, (k_new, v_new) in enumerate(projected_new):
            k_cat_parts: list[torch.Tensor] = []
            v_cat_parts: list[torch.Tensor] = []
            off = 0
            for row, old_l, add_l, new_l in zip(rows_cpu, old_lens, chunk_lengths, new_lens):
                self.keys[index][row, old_l:new_l].copy_(k_new[off : off + add_l])
                self.values[index][row, old_l:new_l].copy_(v_new[off : off + add_l])
                k_cat_parts.append(self.keys[index][row, :new_l])
                v_cat_parts.append(self.values[index][row, :new_l])
                off += add_l
            cat_kvs.append((torch.cat(k_cat_parts, dim=0), torch.cat(v_cat_parts, dim=0)))

        r, g, c = engine.core.controller.initialize_root(evidence_new)
        for index, block in enumerate(engine.core.procedure.values()):
            query_input, mix_norm = self._query_inputs(block, r, g)
            q, gate = self._query(block, query_input, rotary)
            k_cat, v_cat = cat_kvs[index]
            temporal = flash_attn_varlen_func(
                q[:, 0],
                k_cat,
                v_cat,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=max_q,
                max_seqlen_k=max_k,
                dropout_p=0.0,
                softmax_scale=1.0 / 16.0,
                causal=True,
            )[:, None]
            r, g, c = self._local_update(
                r, g, c, q, gate, temporal, positions, index, rotary, mix_norm, is_sweep2=False
            )

        beta, payload = engine.memory.writes(engine.core.controller.terminal_read_root(r, g, c))
        bc = beta[:, :, None]
        a_seg = 1.0 - bc
        b_seg = bc * payload[:, None, :]
        starts = cu_q_list[:-1]
        starts_t = torch.tensor(starts, dtype=torch.long, device=device)
        a_seg[starts_t] = 0.0
        b_seg[starts_t] = (1.0 - bc[starts_t]) * self.memory_state + b_seg[starts_t]
        states = _segmented_affine_scan(a_seg, b_seg, reverse=False, chunk_size=None)

        last_idx = torch.tensor(last_local_list, dtype=torch.long, device=device)
        mem_before_last = torch.empty_like(self.memory_state)
        for b, (st_idx, ls_idx) in enumerate(zip(starts, last_local_list)):
            if st_idx == ls_idx:
                mem_before_last[b].copy_(self.memory_state[b])
            else:
                mem_before_last[b].copy_(states[ls_idx - 1])
        self.memory_state.copy_(states[last_idx])
        self.lengths = torch.tensor(new_lens, dtype=torch.int32, device=device)

        r_last, g_last, c_last = r[last_idx, 0], g[last_idx, 0], c[last_idx, 0]
        root = engine.memory.apply_injection(r_last, g_last, mem_before_last, engine.alpha)

        pos_last = positions[last_idx]
        if self._has_sensory:
            root = self.reader_sweep2.step_cached_kv(
                root,
                pos_last,
                pos_last + 1,
                self._s2_k,
                self._s2_v,
                self.sensory_seqlens,
                self.sensory_batch_idx,
                self.sensory_min_pos,
            )

        freqs_last = pos_last.float()[:, None] * engine.core.inv_freq
        angles_last = torch.cat((freqs_last, freqs_last), dim=-1)
        rotary_last = (angles_last.cos().to(evidence_new.dtype), angles_last.sin().to(evidence_new.dtype))
        r_anchor = root[:, None, :]
        r2 = r_anchor
        g2 = g_last[:, None, :]
        c2 = c_last[:, None, :, :]
        controller = engine.core.controller
        use_traj_refinement = bool(getattr(controller, "loop_refinement", False))
        traj_slots: list[torch.Tensor] = []
        num_loops = max(1, int(getattr(engine, "sweep2_num_loops", 1)))
        anchor_alpha = float(getattr(engine, "sweep2_loop_anchor_alpha", 0.25))
        early_stop_eps = float(getattr(engine, "sweep2_early_stop_eps", 0.0))
        delta_tensors: list[torch.Tensor] = []
        b_rows = int(r2.shape[0])
        converged = (
            torch.zeros(b_rows, dtype=torch.bool, device=device)
            if early_stop_eps > 0.0 and num_loops > 1
            else None
        )
        token_loop_counts = (
            torch.zeros(b_rows, dtype=torch.int32, device=device)
            if converged is not None
            else None
        )
        executed_loops = 0
        for loop_i in range(num_loops):
            r_frozen, g_frozen, c_frozen = r2, g2, c2
            r_prev = r2.detach()
            if loop_i > 0 and not use_traj_refinement:
                learned_alpha = controller.loop_anchor_alpha(loop_i)
                if learned_alpha is not None:
                    a_f = learned_alpha.to(dtype=r2.dtype)
                    r2 = (1.0 - a_f) * r2 + a_f * r_anchor
                elif anchor_alpha > 0.0:
                    r2 = (1.0 - anchor_alpha) * r2 + anchor_alpha * r_anchor
            r_in, g_in, c_in = r2, g2, c2
            traj_bank = torch.cat(traj_slots, dim=2) if traj_slots else None
            step_emb = controller.loop_step_embedding(loop_i, r2.dtype)
            if step_emb is not None:
                r2 = r2 + step_emb
            for index, block in enumerate(engine.core.procedure.values()):
                q_emb = controller.loop_query_embedding(loop_i, index, r2.dtype)
                query_input, mix_norm = self._query_inputs(block, r2, g2, q_emb=q_emb)
                q, gate = self._query(block, query_input, rotary_last)
                temporal = self._attention(q[:, 0, None], index)
                r2, g2, c2 = self._local_update(
                    r2,
                    g2,
                    c2,
                    q,
                    gate,
                    temporal,
                    pos_last,
                    index,
                    rotary_last,
                    mix_norm,
                    is_sweep2=True,
                    traj_bank=traj_bank,
                    loop_i=loop_i,
                )
            if use_traj_refinement and loop_i > 0:
                r2, g2, c2 = controller.apply_loop_refinement(
                    loop_i, r_in, g_in, c_in, r2, g2, c2
                )
            if converged is not None and loop_i > 1:
                active_3d = (~converged)[:, None, None]
                active_4d = (~converged)[:, None, None, None]
                r2 = torch.where(active_3d, r2, r_frozen)
                g2 = torch.where(active_3d, g2, g_frozen)
                c2 = torch.where(active_4d, c2, c_frozen)
            if use_traj_refinement and loop_i < num_loops - 1:
                traj_slots.append(controller.trajectory_snapshot(r2, g2))
            executed_loops = loop_i + 1
            if token_loop_counts is not None:
                if loop_i == 0:
                    token_loop_counts.fill_(1)
                else:
                    token_loop_counts.add_((~converged).to(torch.int32))
            if early_stop_eps > 0.0 and loop_i >= 1:
                rel_per_item = (r2 - r_prev).float().norm(dim=(1, 2)) / (
                    r2.float().norm(dim=(1, 2)) + 1e-6
                )
                delta_tensors.append(rel_per_item.mean())
                if converged is not None:
                    converged = converged | (rel_per_item < early_stop_eps)
                    if bool(converged.all()):
                        break
        engine.last_sweep2_loop_deltas = (
            [float(x) for x in torch.stack(delta_tensors).tolist()] if delta_tensors else []
        )
        engine.last_sweep2_executed_loops = executed_loops
        engine.last_sweep2_executed_loop_counts = [executed_loops]
        engine.last_sweep2_token_loops = (
            token_loop_counts.detach() if token_loop_counts is not None else None
        )
        engine.last_sweep2_mean_token_loops = (
            float(token_loop_counts.float().mean().item())
            if token_loop_counts is not None and b_rows > 0
            else float(executed_loops)
        )
        return self._norm(engine.core.final_norm, controller.terminal_read_root(r2, g2, c2))

    @torch.no_grad()
    def select(self, indices: torch.Tensor) -> None:
        require_cuda(indices, "active episode indices")
        if self.lengths is None or self.memory_state is None or self.cache_rows is None:
            raise RuntimeError("prefill must precede active-episode selection")
        if indices.ndim != 1 or indices.dtype != torch.long or indices.device != self.lengths.device:
            raise ValueError("active episode indices must be CUDA int64 [active]")
        self.lengths = self.lengths.index_select(0, indices).contiguous()
        self.memory_state = self.memory_state.index_select(0, indices).contiguous()
        self.cache_rows = self.cache_rows.index_select(0, indices).contiguous()
        if self._has_sensory:
            self.sensory_seqlens = self.sensory_seqlens.index_select(0, indices).contiguous()
            self.sensory_batch_idx = self.sensory_batch_idx.index_select(0, indices).contiguous()
            self.sensory_min_pos = self.sensory_min_pos.index_select(0, indices).contiguous()

    @torch.no_grad()
    def repeat_interleave(self, repeats: int) -> None:
        if type(repeats) is not int or repeats < 1:
            raise ValueError("repeats must be a positive integer")
        if self.lengths is None or self.memory_state is None or self.cache_rows is None:
            raise RuntimeError("prefill must precede repeat_interleave")
        if repeats == 1:
            return
        # Gather directly into each final buffer. The tail is reserved for
        # future writes, and select() may have reordered or duplicated rows.
        rows = self.cache_rows.long().repeat_interleave(repeats)
        used = self._maximum_length
        for arrays in (self.keys, self.values):
            for index, previous in enumerate(arrays):
                expanded = previous.new_empty((rows.numel(), *previous.shape[1:]))
                torch.index_select(previous[:, :used], 0, rows, out=expanded[:, :used])
                arrays[index] = expanded
        self.lengths = self.lengths.repeat_interleave(repeats).contiguous()
        self.memory_state = self.memory_state.repeat_interleave(repeats, dim=0).contiguous()
        self._original_batch_size = int(self.lengths.numel())
        self.cache_rows = torch.arange(
            self._original_batch_size, dtype=torch.int32, device=self.lengths.device
        )
        if self._has_sensory:
            self.sensory_seqlens = self.sensory_seqlens.repeat_interleave(repeats).contiguous()
            self.sensory_batch_idx = self.sensory_batch_idx.repeat_interleave(repeats).contiguous()
            self.sensory_min_pos = self.sensory_min_pos.repeat_interleave(repeats).contiguous()

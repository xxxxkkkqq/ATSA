# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Incremental CUDA/BF16 Source encoding using the training modules' weights.

Prefill executes the same packed convolution, chunk GDN and sliding attention
formulas as ``OmniLanguageEngine.encode_source``. Decode retains each GDN's
convolution history and FP32 recurrence, plus the stem's last 255 keys/values.
No state or parameter is installed on the training model.
"""

from __future__ import annotations

from typing import Any

from src.core.blocks import _use_extended_triton
from src.omni_core import GDN_TOKEN_CHUNK, STEM_WINDOW, build_packed_metadata, rotate_partial
from src.omni_triton_kernels import triton_mul_sigmoid_256
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from fla.modules.l2norm import l2norm_fwd
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
import torch
import torch.nn.functional as F


def _stem_gated_attn(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if _use_extended_triton(attn) and attn.numel() > 0:
        return triton_mul_sigmoid_256(attn, gate)
    return attn * gate.sigmoid()


class SourceDecodeCache:
    """Per-request Source state; instantiate again after changing model weights.

    ``prefill`` returns evidence in the original episode-packed token order.
    ``step`` consumes one new ID per live episode and returns one evidence row
    per episode. ``select`` reorders/removes episodes after EOS. Decode mutates
    state buffers in place and does not inspect CUDA lengths on the host, so a
    stable live batch can be captured by a CUDA graph.
    """

    def __init__(self, engine: Any, *, merge_projections: bool = True,
                 fused_norms: bool = True) -> None:
        self.engine = engine
        self.device = engine.core.embed_tokens.weight.device
        if self.device.type != "cuda" or engine.core.embed_tokens.weight.dtype != torch.bfloat16:
            raise ValueError("Source decoding requires CUDA BF16 model weights")
        self.layers = tuple((*engine.core.stem.items(), *engine.core.evidence_layers.items()))
        self.merge_projections = merge_projections
        self.fused_norms = fused_norms
        self.projections: dict[str, torch.Tensor] = {}
        self._mlps: dict[int, Any] = {}
        with torch.no_grad():
            self.decay_scales = {name: -block.linear_attn.A_log.float().exp()
                                 for name, block in self.layers if name != "3"}
            stem = engine.core.stem["3"].self_attn
            self.stem_kv_weight = torch.cat((stem.k_proj.weight, stem.v_proj.weight), dim=0)
            if fused_norms:
                from src.omni_decode_mlp import prepare_mlp

                self._mlps = {id(block.mlp): prepare_mlp(block.mlp) for _, block in self.layers}
        if merge_projections:
            with torch.no_grad():
                for name, block in self.layers:
                    if name == "3":
                        continue
                    layer = block.linear_attn
                    self.projections[name] = torch.cat([
                        layer.in_proj_qkv.weight, layer.in_proj_z.weight,
                        layer.in_proj_b.weight, layer.in_proj_a.weight,
                    ], dim=0)
        self.gdn_conv: dict[str, torch.Tensor] = {}
        self.gdn_state: dict[str, torch.Tensor] = {}
        self.lengths = torch.empty(0, dtype=torch.long, device=self.device)
        self.batch_size = 0
        self.packed = None
        self.stem_k = self.stem_v = self.stem_lengths = None

    @torch.no_grad()
    def refresh_weights(self) -> None:
        """Update all cached Source weight copies in-place, preserving every `data_ptr()`."""
        for name, block in self.layers:
            if name == "3":
                continue
            scale = self.decay_scales[name]
            scale.copy_(block.linear_attn.A_log).exp_().neg_()
            if self.merge_projections:
                layer = block.linear_attn
                proj = self.projections[name]
                offset = 0
                for w in (
                    layer.in_proj_qkv.weight,
                    layer.in_proj_z.weight,
                    layer.in_proj_b.weight,
                    layer.in_proj_a.weight,
                ):
                    rows = w.shape[0]
                    proj[offset : offset + rows].copy_(w)
                    offset += rows
        stem = self.engine.core.stem["3"].self_attn
        k_rows = stem.k_proj.weight.shape[0]
        self.stem_kv_weight[:k_rows].copy_(stem.k_proj.weight)
        self.stem_kv_weight[k_rows:].copy_(stem.v_proj.weight)
        if self.fused_norms:
            from src.omni_decode_mlp import refresh_mlp

            for _, block in self.layers:
                refresh_mlp(self._mlps[id(block.mlp)], block.mlp)

    def _gdn_projections(self, name: str, layer: Any, h: torch.Tensor):
        if self.merge_projections:
            return F.linear(h, self.projections[name]).split((6144, 2048, 16, 16), dim=-1)
        return layer.in_proj_qkv(h), layer.in_proj_z(h), layer.in_proj_b(h), layer.in_proj_a(h)

    def _norm(self, norm: Any, x: torch.Tensor) -> torch.Tensor:
        if self.fused_norms:
            from src.omni_decode_kernels import donor_norm

            return donor_norm(x, norm.weight)
        return norm(x)

    def _residual_mlp(self, block: Any, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.fused_norms:
            from src.omni_decode_kernels import residual_donor_norm

            u, normalized = residual_donor_norm(x, y, block.post_attention_layernorm.weight)
        else:
            u = x + y
            normalized = block.post_attention_layernorm(u)
        if self.fused_norms:
            from src.omni_decode_mlp import run_mlp

            return u + run_mlp(self._mlps[id(block.mlp)], normalized)
        return u + block.mlp(normalized)

    def _prefill_gdn(self, name: str, block: Any, x: torch.Tensor) -> torch.Tensor:
        """Training's DonorGDN formula, with its final state retained per episode."""
        if x.shape[0] > GDN_TOKEN_CHUNK:
            return self._prefill_gdn_chunks(name, block, x)
        layer = block.linear_attn
        h = block.input_layernorm(x)
        n = h.shape[0]
        raw, raw_z, raw_b, raw_a = layer._fused_in_proj(h)
        convolved = causal_conv1d_fn(
            raw.contiguous().unsqueeze(0).transpose(1, 2), layer.conv1d.weight[:, 0],
            activation="silu", seq_idx=self.packed.seq_idx,
        ).transpose(1, 2)
        q, k, v = (part.reshape(1, n, 16, 128) for part in convolved.chunk(3, dim=-1))
        beta, decay = layer._beta_decay(raw_b, raw_a)
        beta = beta.unsqueeze(0)
        decay = decay.unsqueeze(0)
        out, state = chunk_gated_delta_rule(
            q, k, v, g=decay, beta=beta, output_final_state=True,
            use_qk_l2norm_in_kernel=True, cu_seqlens=self.packed.cu_seqlens_i64,
        )
        self.gdn_state[name] = state.float().contiguous()
        ends = self.packed.cu_seqlens_i64[1:]
        history = torch.arange(-3, 0, dtype=torch.long, device=self.device)
        indices = ends[:, None] + history[None]
        valid = history[None] >= -self.lengths[:, None]
        self.gdn_conv[name] = torch.where(
            valid[..., None], raw[indices.clamp_min(0)], 0,
        ).transpose(1, 2).contiguous()
        z = raw_z.reshape(1, n, 16, 128)
        y = layer.out_proj(layer.norm(out, z).reshape(n, 2048))
        u = x + y
        return u + block.mlp(block.post_attention_layernorm(u))

    def _prefill_gdn_chunks(self, name: str, block: Any, x: torch.Tensor) -> torch.Tensor:
        """The training encoder's 16K streaming formula, retaining all final states."""
        layer = block.linear_attn
        n = x.shape[0]
        offsets = self._prefill_offsets
        boundaries = set(offsets)
        state_out = torch.empty((self.batch_size, 16, 128, 128), dtype=torch.float32, device=self.device)
        conv_out = torch.zeros((self.batch_size, 6144, 3), dtype=torch.bfloat16, device=self.device)
        parts = []
        carry = None
        episode = 0
        for start in range(0, n, GDN_TOKEN_CHUNK):
            end = min(start + GDN_TOKEN_CHUNK, n)
            pad_start = max(0, start - 3)
            lead = start - pad_start
            bounds = [start] + [value for value in offsets if start < value < end] + [end]
            local_cu = torch.tensor([value - start for value in bounds], dtype=torch.long, device=self.device)
            segments = len(bounds) - 1
            h_pad = block.input_layernorm(x[pad_start:end])
            raw_pad, raw_z_pad, raw_b_pad, raw_a_pad = layer._fused_in_proj(h_pad)
            convolved = causal_conv1d_fn(
                raw_pad.contiguous().unsqueeze(0).transpose(1, 2), layer.conv1d.weight[:, 0],
                activation="silu", seq_idx=self.packed.seq_idx[:, pad_start:end],
            ).transpose(1, 2)[:, lead:]
            nc = end - start
            q, k, v = (part.reshape(1, nc, 16, 128) for part in convolved.chunk(3, dim=-1))
            beta, decay = layer._beta_decay(raw_b_pad[lead:], raw_a_pad[lead:])
            beta = beta.unsqueeze(0)
            decay = decay.unsqueeze(0)
            initial = None
            if start not in boundaries:
                if segments == 1:
                    initial = carry
                else:
                    initial = state_out.new_zeros((segments, 16, 128, 128))
                    initial[0].copy_(carry[0])
            out, final = chunk_gated_delta_rule(
                q, k, v, g=decay, beta=beta, initial_state=initial, output_final_state=True,
                use_qk_l2norm_in_kernel=True, cu_seqlens=local_cu,
            )
            while offsets[episode + 1] <= start:
                episode += 1
            current = episode
            for segment, segment_end in enumerate(bounds[1:]):
                if segment_end == offsets[current + 1]:
                    state_out[current].copy_(final[segment])
                    take = min(3, offsets[current + 1] - offsets[current])
                    conv_out[current, :, -take:].copy_(
                        raw_pad[segment_end - pad_start - take:segment_end - pad_start].transpose(0, 1)
                    )
                    current += 1
            carry = final[-1:] if end not in boundaries else None
            z = raw_z_pad[lead:].reshape(1, nc, 16, 128)
            y = layer.out_proj(layer.norm(out, z).reshape(nc, 2048))
            u = x[start:end] + y
            parts.append(u + block.mlp(block.post_attention_layernorm(u)))
        self.gdn_state[name] = state_out
        self.gdn_conv[name] = conv_out
        return torch.cat(parts, dim=0)

    def _prefill_stem(self, block: Any, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] > GDN_TOKEN_CHUNK:
            return self._prefill_stem_chunks(block, x)
        h = block.input_layernorm(x)
        q, gate = block.self_attn.query(h, self.packed.positions, self.engine.core.inv_freq)
        k, v = block.self_attn.key_value(h, self.packed.positions, self.engine.core.inv_freq)
        attn = flash_attn_varlen_func(
            q, k, v, cu_seqlens_q=self.packed.cu_seqlens_i32,
            cu_seqlens_k=self.packed.cu_seqlens_i32,
            max_seqlen_q=self.packed.max_seqlen, max_seqlen_k=self.packed.max_seqlen,
            dropout_p=0.0, softmax_scale=1.0 / 16.0, causal=True,
            window_size=(STEM_WINDOW - 1, 0),
        )
        tail = STEM_WINDOW - 1
        self.stem_lengths = self.lengths.clamp_max(tail).to(torch.int32)
        self.stem_k = k.new_zeros((self.batch_size, STEM_WINDOW, 2, 256))
        self.stem_v = v.new_zeros((self.batch_size, STEM_WINDOW, 2, 256))
        offsets = torch.arange(tail, dtype=torch.long, device=self.device)
        ends = self.packed.cu_seqlens_i64[1:]
        indices = ends[:, None] - self.stem_lengths[:, None] + offsets[None]
        indices = torch.minimum(indices, ends[:, None] - 1)
        valid = offsets[None] < self.stem_lengths[:, None]
        self.stem_k[:, :tail].copy_(torch.where(valid[..., None, None], k[indices], 0))
        self.stem_v[:, :tail].copy_(torch.where(valid[..., None, None], v[indices], 0))
        u = x + block.self_attn.o_proj(_stem_gated_attn(attn, gate).reshape(x.shape[0], 2048))
        return u + block.mlp(block.post_attention_layernorm(u))

    def _prefill_stem_chunks(self, block: Any, x: torch.Tensor) -> torch.Tensor:
        tail = STEM_WINDOW - 1
        self.stem_lengths = self.lengths.clamp_max(tail).to(torch.int32)
        self.stem_k = x.new_zeros((self.batch_size, STEM_WINDOW, 2, 256))
        self.stem_v = x.new_zeros((self.batch_size, STEM_WINDOW, 2, 256))
        offsets = self._prefill_offsets
        parts = []
        episode = 0
        for start in range(0, x.shape[0], GDN_TOKEN_CHUNK):
            end = min(start + GDN_TOKEN_CHUNK, x.shape[0])
            pad_start = max(0, start - tail)
            lead = start - pad_start
            bounds = [pad_start] + [value for value in offsets if pad_start < value < end] + [end]
            local_cu = torch.tensor([value - pad_start for value in bounds], dtype=torch.int32, device=self.device)
            maximum = max(b - a for a, b in zip(bounds[:-1], bounds[1:]))
            h = block.input_layernorm(x[pad_start:end])
            positions = self.packed.positions[pad_start:end]
            q, gate = block.self_attn.query(h, positions, self.engine.core.inv_freq)
            k, v = block.self_attn.key_value(h, positions, self.engine.core.inv_freq)
            attn = flash_attn_varlen_func(
                q, k, v, cu_seqlens_q=local_cu, cu_seqlens_k=local_cu,
                max_seqlen_q=maximum, max_seqlen_k=maximum,
                dropout_p=0.0, softmax_scale=1.0 / 16.0, causal=True,
                window_size=(tail, 0),
            )
            while offsets[episode + 1] <= start:
                episode += 1
            current = episode
            while current < self.batch_size and offsets[current + 1] <= end:
                stop = offsets[current + 1]
                take = min(tail, stop - offsets[current])
                local_stop = stop - pad_start
                self.stem_k[current, :take].copy_(k[local_stop - take:local_stop])
                self.stem_v[current, :take].copy_(v[local_stop - take:local_stop])
                current += 1
            nc = end - start
            u = x[start:end] + block.self_attn.o_proj(
                _stem_gated_attn(attn[lead:], gate[lead:]).reshape(nc, 2048)
            )
            parts.append(u + block.mlp(block.post_attention_layernorm(u)))
        return torch.cat(parts, dim=0)

    def _prefill_packed_embeds(self, x: torch.Tensor, lengths: list[int]) -> torch.Tensor:
        self.batch_size = len(lengths)
        self._prefill_offsets = [0]
        for length in lengths:
            self._prefill_offsets.append(self._prefill_offsets[-1] + length)
        self.lengths = torch.tensor(lengths, dtype=torch.long, device=self.device)
        self.packed = build_packed_metadata(lengths, self.device)
        self.gdn_conv.clear()
        self.gdn_state.clear()
        for name, block in self.layers:
            x = self._prefill_stem(block, x) if name == "3" else self._prefill_gdn(name, block, x)
        return x

    @torch.no_grad()
    def prefill(self, prompts: list[list[int]]) -> torch.Tensor:
        if not prompts or any(not prompt for prompt in prompts):
            raise ValueError("Source prefill requires nonempty prompts")
        lengths = [len(prompt) for prompt in prompts]
        ids = torch.tensor([token for prompt in prompts for token in prompt], dtype=torch.long, device=self.device)
        x = self.engine.core.embed_tokens(ids)
        return self._prefill_packed_embeds(x, lengths)

    @torch.no_grad()
    def prefill_embeds(self, embeds_list: list[torch.Tensor]) -> torch.Tensor:
        if not embeds_list or any(
            e.ndim != 2 or e.shape[0] < 1 or e.shape[1] != self.engine.core.embed_tokens.weight.shape[1]
            or e.device != self.device or e.dtype != torch.bfloat16
            for e in embeds_list
        ):
            raise ValueError("Source prefill_embeds requires nonempty CUDA BF16 [L_i, hidden] tensors")
        lengths = [int(e.shape[0]) for e in embeds_list]
        x = embeds_list[0] if len(embeds_list) == 1 else torch.cat(embeds_list, dim=0)
        return self._prefill_packed_embeds(x, lengths)

    def _step_gdn(self, name: str, block: Any, x: torch.Tensor) -> torch.Tensor:
        layer = block.linear_attn
        h = self._norm(block.input_layernorm, x)
        raw, z, beta, decay = self._gdn_projections(name, layer, h)
        convolved = causal_conv1d_update(
            raw.contiguous(), self.gdn_conv[name], layer.conv1d.weight[:, 0], activation="silu",
        )
        if self.fused_norms:
            from src.omni_decode_source_kernels import prepare_gdn_step, recurrent_gdn_step_inplace

            q, k, v, beta, decay = prepare_gdn_step(
                convolved, beta, decay, layer.dt_bias, self.decay_scales[name],
            )
            out = recurrent_gdn_step_inplace(q, k, v, decay, beta, self.gdn_state[name])
        else:
            q, k, v = (part.reshape(self.batch_size, 1, 16, 128) for part in convolved.chunk(3, dim=-1))
            # Chunk GDN rounds the normalized q/k back to BF16 before recurrence.
            q, _ = l2norm_fwd(q.contiguous())
            k, _ = l2norm_fwd(k.contiguous())
            beta = beta.sigmoid().unsqueeze(1)
            decay = (self.decay_scales[name] * F.softplus(decay.float() + layer.dt_bias)).unsqueeze(1)
            out, state = fused_recurrent_gated_delta_rule(
                q, k, v.contiguous(), g=decay, beta=beta,
                initial_state=self.gdn_state[name], output_final_state=True,
                use_qk_l2norm_in_kernel=False,
            )
            self.gdn_state[name].copy_(state)
        z = z.reshape(self.batch_size, 1, 16, 128)
        if self.fused_norms:
            from src.omni_decode_kernels import gated_norm

            normalized = gated_norm(out, z, layer.norm.weight)
        else:
            normalized = layer.norm(out, z)
        y = layer.out_proj(normalized.reshape(self.batch_size, 2048))
        return self._residual_mlp(block, x, y)

    def _step_stem(self, block: Any, x: torch.Tensor) -> torch.Tensor:
        h = self._norm(block.input_layernorm, x)
        q, gate = block.self_attn.query(h, self.lengths, self.engine.core.inv_freq)
        raw_k, raw_v = F.linear(h, self.stem_kv_weight).chunk(2, dim=-1)
        k = block.self_attn.k_norm(raw_k.reshape(self.batch_size, 2, 256))
        k = rotate_partial(k, self.lengths, self.engine.core.inv_freq)
        v = raw_v.reshape(self.batch_size, 2, 256)
        attn = flash_attn_with_kvcache(
            q[:, None], self.stem_k, self.stem_v, k=k[:, None], v=v[:, None],
            cache_seqlens=self.stem_lengths, softmax_scale=1.0 / 16.0,
            causal=True, window_size=(STEM_WINDOW - 1, 0),
        )[:, 0]
        full = (self.stem_lengths == STEM_WINDOW - 1)[:, None, None, None]
        # Keep chronological order to match the full-forward attention reduction.
        # RHS is materialized before copy_, and all persistent pointers stay fixed.
        self.stem_k[:, :-1].copy_(torch.where(full, self.stem_k[:, 1:], self.stem_k[:, :-1]))
        self.stem_v[:, :-1].copy_(torch.where(full, self.stem_v[:, 1:], self.stem_v[:, :-1]))
        self.stem_lengths.add_(1).clamp_max_(STEM_WINDOW - 1)
        y = block.self_attn.o_proj(_stem_gated_attn(attn, gate).reshape(self.batch_size, 2048))
        return self._residual_mlp(block, x, y)

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        if self.packed is None:
            raise ValueError("Source decoding requires prefill first")
        if (token_ids.device != self.device or token_ids.dtype != torch.long
                or token_ids.ndim != 1 or token_ids.numel() != self.batch_size):
            raise ValueError("Source step requires one CUDA int64 token per live episode")
        x = self.engine.core.embed_tokens(token_ids)
        for name, block in self.layers:
            x = self._step_stem(block, x) if name == "3" else self._step_gdn(name, block, x)
        self.lengths.add_(1)
        return x

    def _append_gdn(
        self,
        name: str,
        block: Any,
        x: torch.Tensor,
        chunk_lengths: list[int],
        cu_i64: torch.Tensor,
        conv_seq_idx: torch.Tensor,
        conv_slice_indices: torch.Tensor,
        conv_tail_indices: torch.Tensor,
    ) -> torch.Tensor:
        layer = block.linear_attn
        h = block.input_layernorm(x)
        n_new = h.shape[0]
        raw, raw_z, raw_b, raw_a = layer._fused_in_proj(h)
        prev_conv = self.gdn_conv[name].transpose(1, 2)  # [B, 3, 6144]
        conv_parts: list[torch.Tensor] = []
        offset = 0
        for b, length in enumerate(chunk_lengths):
            conv_parts.append(prev_conv[b])
            conv_parts.append(raw[offset : offset + length])
            offset += length
        packed_raw = torch.cat(conv_parts, dim=0)
        convolved_all = causal_conv1d_fn(
            packed_raw.contiguous().unsqueeze(0).transpose(1, 2),
            layer.conv1d.weight[:, 0],
            activation="silu",
            seq_idx=conv_seq_idx,
        ).transpose(1, 2)[0]
        convolved = convolved_all.index_select(0, conv_slice_indices)
        q, k, v = (part.reshape(1, n_new, 16, 128) for part in convolved.chunk(3, dim=-1))
        beta, decay = layer._beta_decay(raw_b, raw_a)
        out, state = chunk_gated_delta_rule(
            q,
            k,
            v,
            g=decay.unsqueeze(0),
            beta=beta.unsqueeze(0),
            initial_state=self.gdn_state[name],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_i64,
        )
        self.gdn_state[name] = state.float().contiguous()
        # Each segment starts with its own zero-left-padded three-token history.
        # The last three rows therefore also cover short prefixes after compaction.
        tail = packed_raw.index_select(0, conv_tail_indices).view(self.batch_size, 3, -1)
        self.gdn_conv[name] = tail.transpose(1, 2).contiguous()
        z = raw_z.reshape(1, n_new, 16, 128)
        y = layer.out_proj(layer.norm(out, z).reshape(n_new, 2048))
        u = x + y
        return u + block.mlp(block.post_attention_layernorm(u))

    def _append_stem(
        self,
        block: Any,
        x: torch.Tensor,
        chunk_lengths: list[int],
        new_positions: torch.Tensor,
        cu_q_i32: torch.Tensor,
        max_q: int,
    ) -> torch.Tensor:
        h = block.input_layernorm(x)
        q, gate = block.self_attn.query(h, new_positions, self.engine.core.inv_freq)
        k_new, v_new = block.self_attn.key_value(h, new_positions, self.engine.core.inv_freq)
        stem_lens_cpu = [int(v) for v in self.stem_lengths.tolist()]
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        cu_k_list = [0]
        max_k = 0
        tail = STEM_WINDOW - 1
        offset = 0
        for b, (s_len, c_len) in enumerate(zip(stem_lens_cpu, chunk_lengths)):
            if s_len > 0:
                k_ep = torch.cat((self.stem_k[b, :s_len], k_new[offset : offset + c_len]), dim=0)
                v_ep = torch.cat((self.stem_v[b, :s_len], v_new[offset : offset + c_len]), dim=0)
            else:
                k_ep = k_new[offset : offset + c_len]
                v_ep = v_new[offset : offset + c_len]
            k_parts.append(k_ep)
            v_parts.append(v_ep)
            k_len = s_len + c_len
            cu_k_list.append(cu_k_list[-1] + k_len)
            if k_len > max_k:
                max_k = k_len
            take = min(tail, k_len)
            self.stem_k[b, :take].copy_(k_ep[k_len - take :])
            self.stem_v[b, :take].copy_(v_ep[k_len - take :])
            if take < tail:
                self.stem_k[b, take:tail].zero_()
                self.stem_v[b, take:tail].zero_()
            self.stem_lengths[b] = take
            offset += c_len
        cu_k_i32 = torch.tensor(cu_k_list, dtype=torch.int32, device=self.device)
        attn = flash_attn_varlen_func(
            q,
            torch.cat(k_parts, dim=0),
            torch.cat(v_parts, dim=0),
            cu_seqlens_q=cu_q_i32,
            cu_seqlens_k=cu_k_i32,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            dropout_p=0.0,
            softmax_scale=1.0 / 16.0,
            causal=True,
            window_size=(tail, 0),
        )
        u = x + block.self_attn.o_proj(_stem_gated_attn(attn, gate).reshape(x.shape[0], 2048))
        return u + block.mlp(block.post_attention_layernorm(u))

    @torch.no_grad()
    def append_tokens(self, chunks: list[list[int]]) -> torch.Tensor:
        """Append variable-length multi-token chunks to each live episode without re-prefilling."""
        if self.packed is None:
            raise ValueError("Source append_tokens requires prefill first")
        if len(chunks) != self.batch_size or any(not chunk for chunk in chunks):
            raise ValueError("Source append_tokens requires one nonempty token list per live episode")
        chunk_lengths = [len(chunk) for chunk in chunks]
        if all(length == 1 for length in chunk_lengths):
            tok_t = torch.tensor([chunk[0] for chunk in chunks], dtype=torch.long, device=self.device)
            return self.step(tok_t)
        ids = torch.tensor(
            [token for chunk in chunks for token in chunk],
            dtype=torch.long,
            device=self.device,
        )
        cu_list = [0]
        conv_seq_parts: list[torch.Tensor] = []
        conv_keep_parts: list[torch.Tensor] = []
        conv_tail_rows: list[int] = []
        pos_parts: list[torch.Tensor] = []
        cur_lens = [int(v) for v in self.lengths.tolist()]
        p_off = 0
        for b, length in enumerate(chunk_lengths):
            cu_list.append(cu_list[-1] + length)
            conv_seq_parts.append(torch.full((3 + length,), b, dtype=torch.int32, device=self.device))
            conv_keep_parts.append(
                torch.arange(p_off + 3, p_off + 3 + length, dtype=torch.long, device=self.device)
            )
            pos_parts.append(
                torch.arange(cur_lens[b], cur_lens[b] + length, dtype=torch.long, device=self.device)
            )
            p_off += 3 + length
            conv_tail_rows.extend(range(p_off - 3, p_off))
        cu_i64 = torch.tensor(cu_list, dtype=torch.long, device=self.device)
        cu_i32 = cu_i64.to(torch.int32)
        conv_seq_idx = torch.cat(conv_seq_parts, dim=0).unsqueeze(0)
        conv_slice_indices = torch.cat(conv_keep_parts, dim=0)
        conv_tail_indices = torch.tensor(conv_tail_rows, dtype=torch.long, device=self.device)
        new_positions = torch.cat(pos_parts, dim=0)
        max_q = max(chunk_lengths)
        x = self.engine.core.embed_tokens(ids)
        for name, block in self.layers:
            if name == "3":
                x = self._append_stem(block, x, chunk_lengths, new_positions, cu_i32, max_q)
            else:
                x = self._append_gdn(
                    name, block, x, chunk_lengths, cu_i64, conv_seq_idx, conv_slice_indices, conv_tail_indices
                )
        self.lengths.add_(torch.tensor(chunk_lengths, dtype=torch.long, device=self.device))
        return x

    @torch.no_grad()
    def select(self, indices: torch.Tensor) -> None:
        if indices.device != self.device or indices.dtype != torch.long or indices.ndim != 1:
            raise ValueError("Source selection requires CUDA int64 episode indices")
        self.lengths = self.lengths.index_select(0, indices)
        self.batch_size = indices.numel()
        for name in self.gdn_state:
            self.gdn_state[name] = self.gdn_state[name].index_select(0, indices)
            self.gdn_conv[name] = self.gdn_conv[name].index_select(0, indices)
        if self.stem_k is not None:
            self.stem_k = self.stem_k.index_select(0, indices)
            self.stem_v = self.stem_v.index_select(0, indices)
            self.stem_lengths = self.stem_lengths.index_select(0, indices)

    @torch.no_grad()
    def repeat_interleave(self, repeats: int) -> None:
        if type(repeats) is not int or repeats < 1:
            raise ValueError("repeats must be a positive integer")
        if self.packed is None:
            raise ValueError("Source repeat_interleave requires prefill first")
        if repeats == 1:
            return
        self.lengths = self.lengths.repeat_interleave(repeats).contiguous()
        self.batch_size = int(self.lengths.numel())
        for name in self.gdn_state:
            self.gdn_state[name] = self.gdn_state[name].repeat_interleave(repeats, dim=0).contiguous()
            self.gdn_conv[name] = self.gdn_conv[name].repeat_interleave(repeats, dim=0).contiguous()
        if self.stem_k is not None:
            self.stem_k = self.stem_k.repeat_interleave(repeats, dim=0).contiguous()
            self.stem_v = self.stem_v.repeat_interleave(repeats, dim=0).contiguous()
            self.stem_lengths = self.stem_lengths.repeat_interleave(repeats, dim=0).contiguous()

    def mutable_tensors(self) -> list[torch.Tensor]:
        """Buffers to snapshot/restore around graph warmup and capture.

        ``step`` changes no Python counters or control fields. ``batch_size`` and
        the fixed layer list change only outside captured execution (prefill or
        select); all numerical positions come from the CUDA ``lengths`` buffer.
        """
        result = [self.lengths]
        for name in self.gdn_state:
            result.extend((self.gdn_conv[name], self.gdn_state[name]))
        if self.stem_k is not None:
            result.extend((self.stem_k, self.stem_v, self.stem_lengths))
        return result

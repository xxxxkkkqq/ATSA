# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Generation-local incremental state for text and multimodal Omni decode."""

from __future__ import annotations

import gc
from typing import Any

import torch
import torch.nn.functional as F

from src.omni_core import HIDDEN, PROCEDURE, SLOTS, STEM_WINDOW
from src.omni_source_decode import SourceDecodeCache
from src.omni_sweep_decode import SweepDecodeCache

_GRAPH_KERNEL_JIT_WARMED = False


def sample_top_p_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 0.85,
    top_p: float = 0.95,
    top_k: int = 128,
) -> torch.Tensor:
    """Fast GPU top-k/top-p categorical sampling without full-vocab sort."""
    if temperature <= 1e-5:
        return logits.argmax(dim=-1)
    k = min(max(1, int(top_k)), int(logits.shape[-1]))
    top_vals, top_idx = torch.topk(logits, k=k, dim=-1, sorted=True)
    probs = F.softmax(top_vals.float() / float(temperature), dim=-1)
    if top_p < 1.0:
        cum = torch.cumsum(probs, dim=-1)
        probs = probs.masked_fill((cum - probs) > float(top_p), 0.0)
    noise = torch.empty_like(probs).exponential_().clamp_min_(1e-7)
    rel = (probs / noise).argmax(dim=-1, keepdim=True)
    return top_idx.gather(-1, rel).squeeze(-1)


class IncrementalDecodeCache:
    """Prefill once (text or mixed multimodal), then decode or append incrementally.

    Parameters stay on the training model. Convolution/GDN, sliding-window KV,
    procedure archives, shared per-group 3D-RoPE sensory KV, and exclusive FP32
    memory belong to this request only.
    """

    def __init__(
        self,
        omni: Any,
        *,
        max_new_tokens: int = 512,
        logits_dtype: str = "bf16",
        fused_norms: bool = False,
        packed_kv_projection: bool = True,
    ) -> None:
        if logits_dtype not in ("bf16", "fp32"):
            raise ValueError("logits_dtype must be bf16 or fp32")
        self.omni = omni
        self.logits_dtype = logits_dtype
        self.source = SourceDecodeCache(omni.engine, fused_norms=fused_norms)
        self.sweeps = SweepDecodeCache(
            omni.engine,
            max_new_tokens=max_new_tokens,
            fused_norms=fused_norms,
            packed_kv_projection=packed_kv_projection,
            reader_sweep1=getattr(omni, "reader_sweep1", None),
            reader_sweep2=getattr(omni, "reader_sweep2", None),
        )
        self.device = omni.engine.core.lm_head.weight.device

    def _head(self, hidden: torch.Tensor) -> torch.Tensor:
        weight = self.omni.engine.core.lm_head.weight
        if self.logits_dtype == "fp32":
            return torch.mm(hidden, weight.t(), out_dtype=torch.float32)
        return F.linear(hidden, weight)

    @staticmethod
    def _merge_single_sensory(v_out: Any | None, a_out: Any | None) -> Any | None:
        if v_out is None:
            return a_out
        if a_out is None:
            return v_out
        from src.omni_model import SensoryBank

        return SensoryBank(
            slots=torch.cat((v_out.slots, a_out.slots), dim=0),
            coords=torch.cat((v_out.coords, a_out.coords), dim=0),
            scale_ids=torch.cat((v_out.scale_ids, a_out.scale_ids), dim=0),
            episode_ids=torch.cat((v_out.episode_ids, a_out.episode_ids), dim=0),
            first_visible=torch.cat((v_out.first_visible, a_out.first_visible), dim=0),
        )

    @torch.no_grad()
    def prefill(self, prompts: list[list[int]]) -> torch.Tensor:
        evidence = self.source.prefill(prompts)
        hidden = self.sweeps.prefill(evidence, [len(prompt) for prompt in prompts])
        return self._head(hidden)

    @torch.no_grad()
    def prefill_multimodal(
        self,
        prompts: list[list[int]],
        vision_outputs: list[Any | None] | None = None,
        audio_outputs: list[Any | None] | None = None,
    ) -> torch.Tensor:
        """Prefill a mixed batch of text-only (`None`) and multimodal single-episode prompts."""
        if not prompts or any(not p for p in prompts):
            raise ValueError("prefill_multimodal requires nonempty prompts")
        n = len(prompts)
        v_list = [None] * n if vision_outputs is None else list(vision_outputs)
        a_list = [None] * n if audio_outputs is None else list(audio_outputs)
        if len(v_list) != n or len(a_list) != n:
            raise ValueError("vision_outputs/audio_outputs length must match prompts")
        if all(v is None for v in v_list) and all(a is None for a in a_list):
            return self.prefill(prompts)
        embeds_list = [
            self.omni.build_single_episode_embeds(p, v, a)
            for p, v, a in zip(prompts, v_list, a_list)
        ]
        sensory_list = [self._merge_single_sensory(v, a) for v, a in zip(v_list, a_list)]
        evidence = self.source.prefill_embeds(embeds_list)
        hidden = self.sweeps.prefill(
            evidence,
            [len(p) for p in prompts],
            sensory_outputs=sensory_list,
        )
        return self._head(hidden)

    @torch.no_grad()
    def prefill_grouped(self, prompts: list[list[int]], group_size: int) -> torch.Tensor:
        if type(group_size) is not int or group_size < 1:
            raise ValueError("group_size must be a positive integer")
        logits = self.prefill(prompts)
        if group_size > 1:
            self.repeat_interleave(group_size)
            logits = logits.repeat_interleave(group_size, dim=0)
        return logits

    @torch.no_grad()
    def prefill_multimodal_grouped(
        self,
        prompts: list[list[int]],
        group_size: int,
        vision_outputs: list[Any | None] | None = None,
        audio_outputs: list[Any | None] | None = None,
    ) -> torch.Tensor:
        """Prefill unique prompts once (text + multimodal) and expand 1 -> group_size rollouts."""
        if type(group_size) is not int or group_size < 1:
            raise ValueError("group_size must be a positive integer")
        logits = self.prefill_multimodal(prompts, vision_outputs, audio_outputs)
        if group_size > 1:
            self.repeat_interleave(group_size)
            logits = logits.repeat_interleave(group_size, dim=0)
        return logits

    @torch.no_grad()
    def repeat_interleave(self, repeats: int) -> None:
        self.source.repeat_interleave(repeats)
        self.sweeps.repeat_interleave(repeats)

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.sweeps.step(self.source.step(token_ids))
        return self._head(hidden)

    @torch.no_grad()
    def append_tokens(self, chunks: list[list[int]]) -> torch.Tensor:
        """Append multi-token observation chunks to live episodes without re-prefilling history."""
        evidence_new = self.source.append_tokens(chunks)
        hidden = self.sweeps.append_tokens(evidence_new, [len(c) for c in chunks])
        return self._head(hidden)

    @torch.no_grad()
    def select(self, indices: torch.Tensor) -> None:
        self.source.select(indices)
        self.sweeps.select(indices)

    def mutable_tensors(self) -> list[torch.Tensor]:
        return self.source.mutable_tensors() + self.sweeps.mutable_tensors()

    @torch.no_grad()
    def refresh_weights(self) -> None:
        """Refresh all copied Source and Sweep weights in-place, preserving `data_ptr()`s."""
        self.source.refresh_weights()
        self.sweeps.refresh_weights()


class CudaGraphGreedyDecode:
    """Capture a fixed-batch cached step, including the tied head and argmax."""

    @torch.no_grad()
    def __init__(
        self,
        cache: IncrementalDecodeCache,
        first_tokens: torch.Tensor,
        *,
        track_margin: bool = False,
    ) -> None:
        global _GRAPH_KERNEL_JIT_WARMED
        self.cache = cache
        self.input_ids = first_tokens.clone()
        self.graph = torch.cuda.CUDAGraph()
        buffers = cache.mutable_tensors()
        snapshot = [value.clone() for value in buffers]
        maximum_length = cache.sweeps._maximum_length

        def restore() -> None:
            for value, saved in zip(buffers, snapshot, strict=True):
                value.copy_(saved)
            cache.sweeps._maximum_length = maximum_length

        current = torch.cuda.current_stream(cache.device)
        stream = torch.cuda.Stream(device=cache.device)
        stream.wait_stream(current)
        warmup_iters = 1 if _GRAPH_KERNEL_JIT_WARMED else 2
        with torch.cuda.stream(stream):
            for _ in range(warmup_iters):
                cache.step(self.input_ids).argmax(dim=-1)
                restore()
        stream.synchronize()
        if not _GRAPH_KERNEL_JIT_WARMED:
            gc.collect()
            torch.cuda.empty_cache()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(self.graph, stream=stream):
                logits = cache.step(self.input_ids)
                if track_margin:
                    from src.omni_decode_sampling import argmax_with_margin

                    self.output_ids, self.output_margin = argmax_with_margin(logits)
                else:
                    self.output_ids = logits.argmax(dim=-1)
                    self.output_margin = None
        current.wait_stream(stream)
        restore()
        _GRAPH_KERNEL_JIT_WARMED = True

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        self.input_ids.copy_(token_ids)
        self.graph.replay()
        return self.output_ids


class CudaGraphTopPSampleDecode:
    """Capture a fixed-batch cached step + top-k nucleus Gumbel-max sampling in one CUDA Graph."""

    @torch.no_grad()
    def __init__(
        self,
        cache: IncrementalDecodeCache,
        first_tokens: torch.Tensor,
        *,
        temperature: float = 0.85,
        top_p: float = 0.95,
        top_k: int = 128,
    ) -> None:
        global _GRAPH_KERNEL_JIT_WARMED
        self.cache = cache
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = max(1, int(top_k))
        self.input_ids = first_tokens.clone()
        batch_size = int(first_tokens.shape[0])
        self.exp_noise = torch.ones((batch_size, self.top_k), dtype=torch.float32, device=cache.device)
        self.graph = torch.cuda.CUDAGraph()
        buffers = cache.mutable_tensors()
        snapshot = [value.clone() for value in buffers]
        maximum_length = cache.sweeps._maximum_length

        def restore() -> None:
            for value, saved in zip(buffers, snapshot, strict=True):
                value.copy_(saved)
            cache.sweeps._maximum_length = maximum_length

        def _sample_from_logits(logits: torch.Tensor) -> torch.Tensor:
            if self.temperature <= 1e-5:
                return logits.argmax(dim=-1)
            k = min(self.top_k, int(logits.shape[-1]))
            top_vals, top_idx = torch.topk(logits, k=k, dim=-1, sorted=True)
            probs = F.softmax(top_vals.float() / self.temperature, dim=-1)
            if self.top_p < 1.0:
                cum = torch.cumsum(probs, dim=-1)
                probs = probs.masked_fill((cum - probs) > self.top_p, 0.0)
            scores = probs / self.exp_noise[:, :k].clamp_min(1e-7)
            rel = scores.argmax(dim=-1, keepdim=True)
            return top_idx.gather(-1, rel).squeeze(-1)

        current = torch.cuda.current_stream(cache.device)
        stream = torch.cuda.Stream(device=cache.device)
        stream.wait_stream(current)
        warmup_iters = 1 if _GRAPH_KERNEL_JIT_WARMED else 2
        with torch.cuda.stream(stream):
            for _ in range(warmup_iters):
                _sample_from_logits(cache.step(self.input_ids))
                restore()
        stream.synchronize()
        if not _GRAPH_KERNEL_JIT_WARMED:
            gc.collect()
            torch.cuda.empty_cache()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(self.graph, stream=stream):
                logits = cache.step(self.input_ids)
                self.output_ids = _sample_from_logits(logits)
        current.wait_stream(stream)
        restore()
        _GRAPH_KERNEL_JIT_WARMED = True

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        self.input_ids.copy_(token_ids)
        if self.temperature > 1e-5:
            self.exp_noise.exponential_()
        self.graph.replay()
        return self.output_ids


@torch.no_grad()
def decode_from_prefilled_cache(
    cache: IncrementalDecodeCache,
    init_logits: torch.Tensor,
    *,
    max_new_tokens: int,
    stop_ids: tuple[int, ...] | list[int],
    temperature: float = 0.85,
    top_p: float = 0.95,
    use_cuda_graph: bool = True,
    compact_interval: int = 32,
) -> tuple[list[list[int]], torch.Tensor]:
    """Decode up to `max_new_tokens` from an already-prefilled `IncrementalDecodeCache`.

    Uses CUDA-Graph sampling/greedy replay with periodic straggler compaction
    (`cache.select`) whenever >=50% of active slots finish and enough tokens remain
    to amortize compaction, eliminating wasted compute on completed rollouts.
    Returns `(generated_token_lists, last_active_map_or_empty)` without mutating caller prompts.
    """
    total_batch = int(init_logits.shape[0])
    device = cache.device
    if total_batch == 0 or max_new_tokens < 1:
        return [[] for _ in range(total_batch)], torch.arange(total_batch, device=device)

    stop_t = torch.tensor(list(stop_ids), dtype=torch.long, device=device)
    token_buf = torch.zeros((total_batch, max_new_tokens), dtype=torch.long, device=device)
    gen_lens = torch.zeros((total_batch,), dtype=torch.long, device=device)

    next_tok = sample_top_p_logits(init_logits, temperature=temperature, top_p=top_p)
    token_buf[:, 0] = next_tok
    gen_lens.fill_(1)
    done_global = torch.isin(next_tok, stop_t)

    if max_new_tokens == 1:
        return [row[:1] for row in token_buf.tolist()], torch.arange(total_batch, device=device)

    active_orig = torch.arange(total_batch, dtype=torch.long, device=device)
    cur_tok = next_tok
    done_active = done_global.clone()

    def _build_graph(tok: torch.Tensor):
        if not use_cuda_graph or int(tok.numel()) < 4:
            return None
        if temperature <= 1e-5:
            return CudaGraphGreedyDecode(cache, tok)
        return CudaGraphTopPSampleDecode(cache, tok, temperature=temperature, top_p=top_p)

    graph_runner = _build_graph(cur_tok)

    for step_idx in range(1, max_new_tokens):
        if compact_interval > 0 and (step_idx % compact_interval == 0):
            alive_mask = ~done_active
            n_alive = int(alive_mask.sum().item())
            if n_alive == 0:
                break
            remaining = max_new_tokens - step_idx
            cur_bsz = int(active_orig.numel())
            if n_alive <= cur_bsz // 2 and (remaining >= 24 or graph_runner is None):
                keep_local = torch.nonzero(alive_mask, as_tuple=False).squeeze(-1)
                cache.select(keep_local)
                active_orig = active_orig.index_select(0, keep_local)
                cur_tok = cur_tok.index_select(0, keep_local)
                done_active = torch.zeros((n_alive,), dtype=torch.bool, device=device)
                graph_runner = _build_graph(cur_tok) if remaining >= 32 else None

        if graph_runner is not None:
            sampled = graph_runner.step(cur_tok).clone()
        else:
            logits = cache.step(cur_tok)
            sampled = sample_top_p_logits(logits, temperature=temperature, top_p=top_p)

        still_alive = ~done_active
        cur_tok = torch.where(still_alive, sampled, cur_tok)
        token_buf[active_orig, step_idx] = torch.where(still_alive, sampled, 0)
        gen_lens[active_orig] += still_alive.to(torch.long)
        done_active = done_active | torch.isin(sampled, stop_t)

    tok_cpu = token_buf.tolist()
    len_cpu = gen_lens.tolist()
    return [tok_cpu[i][: len_cpu[i]] for i in range(total_batch)], active_orig


def _copy_expanded(dst: torch.Tensor, src: torch.Tensor, p_count: int, g_size: int) -> None:
    if g_size == 1:
        dst.copy_(src)
    else:
        dst.view(p_count, g_size, *src.shape[1:]).copy_(src.unsqueeze(1))


class PersistentRolloutEngine:
    """Static-workspace, multi-bucket CUDA-Graphed rollout generator surviving `optimizer.step()`."""

    def __init__(
        self,
        omni: Any,
        *,
        max_batch_size: int = 64,
        max_seq_cap: int = 4096,
        max_sensory_groups: int = 16,
        max_sensory_slots: int = 1024,
        buckets: tuple[int, ...] = (64, 32, 16, 8, 4),
        top_k: int = 128,
        fused_norms: bool = False,
        packed_kv_projection: bool = True,
        logits_dtype: str = "bf16",
    ) -> None:
        if max_batch_size < 1 or max_seq_cap < 2:
            raise ValueError("max_batch_size >= 1 and max_seq_cap >= 2 are required")
        if max_sensory_groups < 1 or max_sensory_slots < 1:
            raise ValueError("max_sensory_groups and max_sensory_slots must be >= 1")
        self.omni = omni
        self.max_batch_size = int(max_batch_size)
        self.max_seq_cap = int(max_seq_cap)
        self.max_sensory_groups = int(max_sensory_groups)
        self.max_sensory_slots = int(max_sensory_slots)
        self.top_k = max(1, int(top_k))
        self.fused_norms = bool(fused_norms)
        self.packed_kv_projection = bool(packed_kv_projection)
        self.logits_dtype = logits_dtype

        valid_buckets = sorted(
            {int(b) for b in buckets if 1 <= int(b) <= self.max_batch_size}
            | {self.max_batch_size}
        )
        self.buckets: tuple[int, ...] = tuple(reversed(valid_buckets))
        self._asc_buckets: tuple[int, ...] = tuple(valid_buckets)

        self.cache = IncrementalDecodeCache(
            omni,
            max_new_tokens=self.max_seq_cap,
            logits_dtype=logits_dtype,
            fused_norms=self.fused_norms,
            packed_kv_projection=self.packed_kv_projection,
        )
        self.device = self.cache.device
        self._weights_dirty = False
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._graph_pool = torch.cuda.graph_pool_handle()

        b_max = self.max_batch_size
        s_max = self.max_seq_cap
        g_max = self.max_sensory_groups
        v_max = self.max_sensory_slots

        self._gdn_names: tuple[str, ...] = tuple(
            name for name, _ in self.cache.source.layers if name != "3"
        )
        self._gdn_conv_buf: dict[str, torch.Tensor] = {
            name: torch.zeros((b_max, 6144, 3), dtype=torch.bfloat16, device=self.device)
            for name in self._gdn_names
        }
        self._gdn_state_buf: dict[str, torch.Tensor] = {
            name: torch.zeros((b_max, 16, 128, 128), dtype=torch.float32, device=self.device)
            for name in self._gdn_names
        }
        self._stem_k_buf = torch.zeros(
            (b_max, STEM_WINDOW, 2, 256), dtype=torch.bfloat16, device=self.device
        )
        self._stem_v_buf = torch.zeros(
            (b_max, STEM_WINDOW, 2, 256), dtype=torch.bfloat16, device=self.device
        )
        self._stem_lengths_buf = torch.zeros((b_max,), dtype=torch.int32, device=self.device)
        self._source_lengths_buf = torch.zeros((b_max,), dtype=torch.long, device=self.device)

        self._num_proc = len(PROCEDURE)
        self._keys_buf: list[torch.Tensor] = [
            torch.zeros((b_max, s_max, 2, 256), dtype=torch.bfloat16, device=self.device)
            for _ in range(self._num_proc)
        ]
        self._values_buf: list[torch.Tensor] = [
            torch.zeros((b_max, s_max, 2, 256), dtype=torch.bfloat16, device=self.device)
            for _ in range(self._num_proc)
        ]
        self._sweep_lengths_buf = torch.zeros((b_max,), dtype=torch.int32, device=self.device)
        self._cache_rows_buf = torch.arange(b_max, dtype=torch.int32, device=self.device)
        self._memory_state_buf = torch.zeros(
            (b_max, SLOTS, HIDDEN), dtype=torch.float32, device=self.device
        )

        self._supports_sensory = (
            self.cache.sweeps.reader_sweep1 is not None
            and self.cache.sweeps.reader_sweep2 is not None
        )
        if self._supports_sensory:
            self._s1_k_buf = torch.zeros(
                (g_max, v_max, 2, 128), dtype=torch.bfloat16, device=self.device
            )
            self._s1_v_buf = torch.zeros(
                (g_max, v_max, 2, 128), dtype=torch.bfloat16, device=self.device
            )
            self._s2_k_buf = torch.zeros(
                (g_max, v_max, 2, 128), dtype=torch.bfloat16, device=self.device
            )
            self._s2_v_buf = torch.zeros(
                (g_max, v_max, 2, 128), dtype=torch.bfloat16, device=self.device
            )
            self._sensory_seqlens_buf = torch.zeros(
                (b_max,), dtype=torch.int32, device=self.device
            )
            self._sensory_batch_idx_buf = torch.zeros(
                (b_max,), dtype=torch.int32, device=self.device
            )
            self._sensory_min_pos_buf = torch.zeros(
                (b_max,), dtype=torch.long, device=self.device
            )

        self._input_ids_buf = torch.zeros((b_max,), dtype=torch.long, device=self.device)
        self._output_ids_buf = torch.zeros((b_max,), dtype=torch.long, device=self.device)
        self._exp_noise_buf = torch.ones(
            (b_max, self.top_k), dtype=torch.float32, device=self.device
        )
        self._temp_buf = torch.ones((1,), dtype=torch.float32, device=self.device)
        self._top_p_buf = torch.ones((1,), dtype=torch.float32, device=self.device)
        self._greedy_buf = torch.zeros((1,), dtype=torch.bool, device=self.device)
        self._iota_i32 = torch.arange(b_max, dtype=torch.int32, device=self.device)
        self._iota_i64 = torch.arange(b_max, dtype=torch.long, device=self.device)

    def mark_weights_dirty(self) -> None:
        self._weights_dirty = True

    @torch.no_grad()
    def sync_weights(self, force: bool = False) -> None:
        if force or self._weights_dirty:
            self.cache.refresh_weights()
            self._weights_dirty = False

    def _pick_bucket(self, n_active: int) -> int:
        for b in self._asc_buckets:
            if b >= n_active:
                return b
        return self.max_batch_size

    def _bind_bucket(self, bucket: int, *, max_seq_len: int) -> None:
        src = self.cache.source
        src.batch_size = bucket
        src.packed = True
        src.lengths = self._source_lengths_buf[:bucket]
        src.stem_k = self._stem_k_buf[:bucket]
        src.stem_v = self._stem_v_buf[:bucket]
        src.stem_lengths = self._stem_lengths_buf[:bucket]
        for name in self._gdn_names:
            src.gdn_conv[name] = self._gdn_conv_buf[name][:bucket]
            src.gdn_state[name] = self._gdn_state_buf[name][:bucket]

        sw = self.cache.sweeps
        sw.capacity = self.max_seq_cap
        sw._original_batch_size = self.max_batch_size
        sw._maximum_length = max_seq_len
        sw.keys = self._keys_buf
        sw.values = self._values_buf
        sw.lengths = self._sweep_lengths_buf[:bucket]
        sw.cache_rows = self._cache_rows_buf[:bucket]
        sw.memory_state = self._memory_state_buf[:bucket]
        if self._supports_sensory:
            sw._has_sensory = True
            sw._s1_k = self._s1_k_buf
            sw._s1_v = self._s1_v_buf
            sw._s2_k = self._s2_k_buf
            sw._s2_v = self._s2_v_buf
            sw.sensory_seqlens = self._sensory_seqlens_buf[:bucket]
            sw.sensory_batch_idx = self._sensory_batch_idx_buf[:bucket]
            sw.sensory_min_pos = self._sensory_min_pos_buf[:bucket]
        else:
            sw._has_sensory = False

    def _init_padding_rows(self, start: int, stop: int) -> None:
        if start >= stop:
            return
        self._source_lengths_buf[start:stop].zero_()
        self._stem_lengths_buf[start:stop].zero_()
        self._stem_k_buf[start:stop].zero_()
        self._stem_v_buf[start:stop].zero_()
        for name in self._gdn_names:
            self._gdn_conv_buf[name][start:stop].zero_()
            self._gdn_state_buf[name][start:stop].zero_()
        self._sweep_lengths_buf[start:stop].zero_()
        self._memory_state_buf[start:stop].zero_()
        if self._supports_sensory:
            self._sensory_seqlens_buf[start:stop].zero_()
            self._sensory_batch_idx_buf[start:stop].zero_()
            self._sensory_min_pos_buf[start:stop].zero_()
        self._input_ids_buf[start:stop].zero_()

    def _compact_live_rows(self, keep_local: torch.Tensor, n_alive: int, b_next: int) -> None:
        self._source_lengths_buf[:n_alive].copy_(self._source_lengths_buf.index_select(0, keep_local))
        self._stem_lengths_buf[:n_alive].copy_(self._stem_lengths_buf.index_select(0, keep_local))
        self._stem_k_buf[:n_alive].copy_(self._stem_k_buf.index_select(0, keep_local))
        self._stem_v_buf[:n_alive].copy_(self._stem_v_buf.index_select(0, keep_local))
        for name in self._gdn_names:
            self._gdn_conv_buf[name][:n_alive].copy_(
                self._gdn_conv_buf[name].index_select(0, keep_local)
            )
            self._gdn_state_buf[name][:n_alive].copy_(
                self._gdn_state_buf[name].index_select(0, keep_local)
            )
        self._sweep_lengths_buf[:n_alive].copy_(self._sweep_lengths_buf.index_select(0, keep_local))
        self._memory_state_buf[:n_alive].copy_(self._memory_state_buf.index_select(0, keep_local))
        self._cache_rows_buf[:n_alive].copy_(self._cache_rows_buf.index_select(0, keep_local))
        if self._supports_sensory:
            self._sensory_seqlens_buf[:n_alive].copy_(
                self._sensory_seqlens_buf.index_select(0, keep_local)
            )
            self._sensory_batch_idx_buf[:n_alive].copy_(
                self._sensory_batch_idx_buf.index_select(0, keep_local)
            )
            self._sensory_min_pos_buf[:n_alive].copy_(
                self._sensory_min_pos_buf.index_select(0, keep_local)
            )
        if n_alive < b_next:
            used_mask = torch.zeros((self.max_batch_size,), dtype=torch.bool, device=self.device)
            used_mask.scatter_(0, self._cache_rows_buf[:n_alive].long(), True)
            unused_rows = torch.nonzero(~used_mask, as_tuple=False).squeeze(-1).to(torch.int32)
            pad_count = b_next - n_alive
            self._cache_rows_buf[n_alive:b_next].copy_(unused_rows[:pad_count])
            self._init_padding_rows(n_alive, b_next)

    def _run_bucket_step(self, bucket: int) -> None:
        input_ids_slice = self._input_ids_buf[:bucket]
        output_ids_slice = self._output_ids_buf[:bucket]
        logits = self.cache.step(input_ids_slice)
        k = min(self.top_k, int(logits.shape[-1]))
        top_vals, top_idx = torch.topk(logits, k=k, dim=-1, sorted=True)
        probs = F.softmax(top_vals.float() / self._temp_buf.clamp_min(1e-5), dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        probs = torch.where(
            (self._top_p_buf < 1.0) & ((cum - probs) > self._top_p_buf),
            torch.zeros_like(probs),
            probs,
        )
        exp_noise_slice = self._exp_noise_buf[:bucket, :k]
        rel = (probs / exp_noise_slice.clamp_min(1e-7)).argmax(dim=-1, keepdim=True)
        sampled = top_idx.gather(-1, rel).squeeze(-1)
        greedy_tok = top_idx[:, 0]
        out = torch.where(self._greedy_buf, greedy_tok, sampled)
        output_ids_slice.copy_(out)

    def _ensure_bucket_graph(self, bucket: int) -> torch.cuda.CUDAGraph:
        global _GRAPH_KERNEL_JIT_WARMED
        existing = self._graphs.get(bucket)
        if existing is not None:
            return existing

        buffers = self.cache.mutable_tensors()
        snapshot = [t.clone() for t in buffers]
        saved_input = self._input_ids_buf[:bucket].clone()
        saved_noise = self._exp_noise_buf[:bucket].clone()
        saved_max_len = self.cache.sweeps._maximum_length

        self._input_ids_buf[:bucket].zero_()
        self._exp_noise_buf[:bucket].fill_(1.0)

        def restore() -> None:
            for target, saved in zip(buffers, snapshot, strict=True):
                target.copy_(saved)
            self.cache.sweeps._maximum_length = saved_max_len

        graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._run_bucket_step(bucket)
                restore()
        stream.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, pool=self._graph_pool, stream=stream):
                self._run_bucket_step(bucket)
        current.wait_stream(stream)
        restore()
        self._input_ids_buf[:bucket].copy_(saved_input)
        self._exp_noise_buf[:bucket].copy_(saved_noise)
        _GRAPH_KERNEL_JIT_WARMED = True
        self._graphs[bucket] = graph
        return graph

    def _generate_fallback(
        self,
        prompts: list[list[int]],
        *,
        group_size: int,
        v_list: list[Any | None],
        a_list: list[Any | None],
        slot_max_list: list[int],
        stop_ids: tuple[int, ...] | list[int],
        temperature: float,
        top_p: float,
        compact_interval: int,
    ) -> list[list[int]]:
        wave_max_new = max(slot_max_list, default=0)
        total_batch = len(prompts) * group_size
        if total_batch == 0 or wave_max_new <= 0:
            return [[] for _ in range(total_batch)]
        tmp_cache = IncrementalDecodeCache(
            self.omni,
            max_new_tokens=wave_max_new,
            logits_dtype=self.logits_dtype,
            fused_norms=self.fused_norms,
            packed_kv_projection=self.packed_kv_projection,
        )
        init_logits = tmp_cache.prefill_multimodal_grouped(prompts, group_size, v_list, a_list)
        seqs, _ = decode_from_prefilled_cache(
            tmp_cache,
            init_logits,
            max_new_tokens=wave_max_new,
            stop_ids=stop_ids,
            temperature=temperature,
            top_p=top_p,
            use_cuda_graph=True,
            compact_interval=max(0, int(compact_interval)),
        )
        return [seqs[i][: slot_max_list[i]] for i in range(total_batch)]

    def _generate_single_wave(
        self,
        prompts: list[list[int]],
        *,
        group_size: int,
        v_list: list[Any | None],
        a_list: list[Any | None],
        slot_max_list: list[int],
        stop_ids: tuple[int, ...] | list[int],
        temperature: float,
        top_p: float,
        compact_interval: int,
    ) -> list[list[int]]:
        p_count = len(prompts)
        total_batch = p_count * group_size
        wave_max_new = max(slot_max_list, default=0)
        if total_batch == 0 or wave_max_new <= 0:
            return [[] for _ in range(total_batch)]

        max_prompt_len = max(len(p) for p in prompts)
        max_sensory = max(
            (
                (0 if v is None else int(v.slots.shape[0]))
                + (0 if a is None else int(a.slots.shape[0]))
                for v, a in zip(v_list, a_list)
            ),
            default=0,
        )
        if max_sensory > 0 and not self._supports_sensory:
            raise ValueError(
                "Multimodal PersistentRolloutEngine requires reader_sweep1 and reader_sweep2"
            )
        if (
            total_batch > self.max_batch_size
            or p_count > self.max_sensory_groups
            or max_prompt_len + wave_max_new > self.max_seq_cap
            or max_sensory > self.max_sensory_slots
        ):
            return self._generate_fallback(
                prompts,
                group_size=group_size,
                v_list=v_list,
                a_list=a_list,
                slot_max_list=slot_max_list,
                stop_ids=stop_ids,
                temperature=temperature,
                top_p=top_p,
                compact_interval=compact_interval,
            )

        self.cache.sweeps.max_new_tokens = 1
        prompt_logits = self.cache.prefill_multimodal(prompts, v_list, a_list)
        init_logits = (
            prompt_logits.repeat_interleave(group_size, dim=0)
            if group_size > 1
            else prompt_logits
        )

        stop_t = torch.tensor(list(stop_ids), dtype=torch.long, device=self.device)
        n_stop = int(stop_t.numel())
        slot_max_t = torch.tensor(slot_max_list, dtype=torch.long, device=self.device)
        token_buf = torch.zeros((total_batch, wave_max_new), dtype=torch.long, device=self.device)
        tok0 = sample_top_p_logits(
            init_logits, temperature=temperature, top_p=top_p, top_k=self.top_k
        )
        active0 = slot_max_t > 0
        token_buf[:, 0] = torch.where(active0, tok0, 0)
        gen_lens = active0.to(torch.long)
        if n_stop == 0:
            hit_stop0 = torch.zeros_like(active0)
        elif n_stop <= 8:
            hit_stop0 = (tok0.unsqueeze(1) == stop_t.unsqueeze(0)).any(dim=1)
        else:
            hit_stop0 = torch.isin(tok0, stop_t)
        done_active = (gen_lens >= slot_max_t) | hit_stop0

        if wave_max_new == 1:
            tok_cpu = token_buf.tolist()
            len_cpu = gen_lens.tolist()
            return [tok_cpu[i][: len_cpu[i]] for i in range(total_batch)]

        _copy_expanded(
            self._source_lengths_buf[:total_batch], self.cache.source.lengths, p_count, group_size
        )
        _copy_expanded(
            self._stem_lengths_buf[:total_batch],
            self.cache.source.stem_lengths,
            p_count,
            group_size,
        )
        _copy_expanded(
            self._stem_k_buf[:total_batch], self.cache.source.stem_k, p_count, group_size
        )
        _copy_expanded(
            self._stem_v_buf[:total_batch], self.cache.source.stem_v, p_count, group_size
        )
        for name in self._gdn_names:
            _copy_expanded(
                self._gdn_conv_buf[name][:total_batch],
                self.cache.source.gdn_conv[name],
                p_count,
                group_size,
            )
            _copy_expanded(
                self._gdn_state_buf[name][:total_batch],
                self.cache.source.gdn_state[name],
                p_count,
                group_size,
            )

        _copy_expanded(
            self._sweep_lengths_buf[:total_batch], self.cache.sweeps.lengths, p_count, group_size
        )
        _copy_expanded(
            self._memory_state_buf[:total_batch],
            self.cache.sweeps.memory_state,
            p_count,
            group_size,
        )
        for idx in range(self._num_proc):
            _copy_expanded(
                self._keys_buf[idx][:total_batch, :max_prompt_len],
                self.cache.sweeps.keys[idx][:, :max_prompt_len],
                p_count,
                group_size,
            )
            _copy_expanded(
                self._values_buf[idx][:total_batch, :max_prompt_len],
                self.cache.sweeps.values[idx][:, :max_prompt_len],
                p_count,
                group_size,
            )
        self._cache_rows_buf[:total_batch].copy_(self._iota_i32[:total_batch])

        if self._supports_sensory:
            if self.cache.sweeps._has_sensory:
                s_cap = int(self.cache.sweeps._s1_k.shape[1])
                self._s1_k_buf[:p_count, :s_cap].copy_(self.cache.sweeps._s1_k)
                self._s1_v_buf[:p_count, :s_cap].copy_(self.cache.sweeps._s1_v)
                self._s2_k_buf[:p_count, :s_cap].copy_(self.cache.sweeps._s2_k)
                self._s2_v_buf[:p_count, :s_cap].copy_(self.cache.sweeps._s2_v)
                _copy_expanded(
                    self._sensory_seqlens_buf[:total_batch],
                    self.cache.sweeps.sensory_seqlens,
                    p_count,
                    group_size,
                )
                _copy_expanded(
                    self._sensory_batch_idx_buf[:total_batch],
                    self.cache.sweeps.sensory_batch_idx,
                    p_count,
                    group_size,
                )
                _copy_expanded(
                    self._sensory_min_pos_buf[:total_batch],
                    self.cache.sweeps.sensory_min_pos,
                    p_count,
                    group_size,
                )
            else:
                self._sensory_seqlens_buf[:total_batch].zero_()
                self._sensory_batch_idx_buf[:total_batch].zero_()
                self._sensory_min_pos_buf[:total_batch].zero_()

        is_greedy = temperature <= 1e-5
        self._temp_buf.fill_(max(float(temperature), 1e-5))
        self._top_p_buf.fill_(float(top_p))
        self._greedy_buf.fill_(bool(is_greedy))

        active_orig = self._iota_i64[:total_batch].clone()
        active_slot_max = slot_max_t
        cur_tok = tok0.clone()
        n_active = total_batch
        b_curr = self._pick_bucket(n_active)
        if n_active < b_curr:
            self._cache_rows_buf[n_active:b_curr].copy_(self._iota_i32[n_active:b_curr])
            self._init_padding_rows(n_active, b_curr)
        self._bind_bucket(b_curr, max_seq_len=max_prompt_len)

        any_short_budget = min(slot_max_list) <= 1
        for step_idx in range(1, wave_max_new):
            if (step_idx == 1 and any_short_budget) or (
                compact_interval > 0 and (step_idx % compact_interval == 0)
            ):
                alive_mask = ~done_active
                n_alive = int(alive_mask.sum().item())
                if n_alive == 0:
                    break
                b_next = self._pick_bucket(n_alive)
                if b_next < b_curr:
                    keep_local = torch.nonzero(alive_mask, as_tuple=False).squeeze(-1)
                    self._compact_live_rows(keep_local, n_alive, b_next)
                    active_orig = active_orig.index_select(0, keep_local)
                    active_slot_max = active_slot_max.index_select(0, keep_local)
                    cur_tok = cur_tok.index_select(0, keep_local)
                    done_active = torch.zeros((n_alive,), dtype=torch.bool, device=self.device)
                    n_active = n_alive
                    b_curr = b_next
                    self._bind_bucket(b_curr, max_seq_len=max_prompt_len + step_idx)

            graph = self._ensure_bucket_graph(b_curr)
            self._input_ids_buf[:n_active].copy_(cur_tok)
            if n_active < b_curr:
                self._input_ids_buf[n_active:b_curr].zero_()
            if not is_greedy:
                self._exp_noise_buf[:b_curr].exponential_()
            graph.replay()
            sampled = self._output_ids_buf[:n_active]

            still_alive = ~done_active
            cur_tok = torch.where(still_alive, sampled, cur_tok)
            token_buf[active_orig, step_idx] = torch.where(still_alive, sampled, 0)
            gen_lens[active_orig] += still_alive.to(torch.long)
            reached_max = (step_idx + 1) >= active_slot_max
            if n_stop == 0:
                done_active = done_active | reached_max
            elif n_stop <= 8:
                done_active = (
                    done_active | reached_max | (sampled.unsqueeze(1) == stop_t.unsqueeze(0)).any(dim=1)
                )
            else:
                done_active = done_active | reached_max | torch.isin(sampled, stop_t)

        tok_cpu = token_buf.tolist()
        len_cpu = gen_lens.tolist()
        return [tok_cpu[i][: len_cpu[i]] for i in range(total_batch)]

    @torch.no_grad()
    def generate_grouped(
        self,
        prompts: list[list[int]],
        *,
        group_size: int = 1,
        vision_outputs: list[Any | None] | None = None,
        audio_outputs: list[Any | None] | None = None,
        max_new_tokens: int | list[int] = 512,
        stop_ids: tuple[int, ...] | list[int] = (),
        temperature: float = 0.85,
        top_p: float = 0.95,
        compact_interval: int = 16,
    ) -> list[list[int]]:
        if type(group_size) is not int or group_size < 1:
            raise ValueError("group_size must be a positive integer")
        if not prompts:
            return []
        if any(not p for p in prompts):
            raise ValueError("generate_grouped requires nonempty prompts")

        self.sync_weights()

        p_count = len(prompts)
        total_batch = p_count * group_size
        v_list = [None] * p_count if vision_outputs is None else list(vision_outputs)
        a_list = [None] * p_count if audio_outputs is None else list(audio_outputs)
        if len(v_list) != p_count or len(a_list) != p_count:
            raise ValueError("vision_outputs/audio_outputs length must match prompts")

        if isinstance(max_new_tokens, int):
            slot_max_list = [max(0, int(max_new_tokens))] * total_batch
        else:
            raw_max = [max(0, int(x)) for x in max_new_tokens]
            if len(raw_max) == total_batch:
                slot_max_list = raw_max
            elif len(raw_max) == p_count:
                slot_max_list = [x for x in raw_max for _ in range(group_size)]
            else:
                raise ValueError(
                    "max_new_tokens list length must match len(prompts) or len(prompts) * group_size"
                )

        if max(slot_max_list, default=0) <= 0:
            return [[] for _ in range(total_batch)]

        if group_size <= self.max_batch_size and (
            p_count > self.max_sensory_groups or total_batch > self.max_batch_size
        ):
            prompts_per_wave = min(self.max_sensory_groups, self.max_batch_size // group_size)
            if prompts_per_wave >= 1:
                results: list[list[int]] = []
                for p_start in range(0, p_count, prompts_per_wave):
                    p_end = min(p_count, p_start + prompts_per_wave)
                    s_start = p_start * group_size
                    s_end = p_end * group_size
                    results.extend(
                        self._generate_single_wave(
                            prompts[p_start:p_end],
                            group_size=group_size,
                            v_list=v_list[p_start:p_end],
                            a_list=a_list[p_start:p_end],
                            slot_max_list=slot_max_list[s_start:s_end],
                            stop_ids=stop_ids,
                            temperature=temperature,
                            top_p=top_p,
                            compact_interval=compact_interval,
                        )
                    )
                return results

        return self._generate_single_wave(
            prompts,
            group_size=group_size,
            v_list=v_list,
            a_list=a_list,
            slot_max_list=slot_max_list,
            stop_ids=stop_ids,
            temperature=temperature,
            top_p=top_p,
            compact_interval=compact_interval,
        )

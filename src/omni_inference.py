# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Inference over the existing CUDA/BF16 Omni training forward.

This module deliberately shares ``OmniModalModel.forward_packed`` with training:
varlen FlashAttention, streamed source/archive/memory, and target-indexed Sweep 2
remain owned by ``omni_core``. Optional incremental text decoding retains source,
archive and memory state while reusing the training modules and equations.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import time
from typing import Any, Iterator

DEFAULT_DENSE_TOKEN_LIMIT = 8192
DEFAULT_VERIFY_MARGIN = 0.0625


@contextmanager
def inference_context(omni: Any) -> Iterator[None]:
    """Disable autograd/checkpointing, restoring the caller's training state.

    ``no_grad`` is intentional: FLA caches indices keyed by packed sequence
    metadata.  Tensors created in PyTorch ``inference_mode`` can otherwise be
    reused by a later training call and rejected by autograd's saved tensors.
    """
    import torch

    training = {module: module.training for module in omni.modules()}
    checkpointing = omni.engine.gradient_checkpointing
    omni.eval()
    omni.engine.gradient_checkpointing = False
    try:
        with torch.inference_mode(False), torch.no_grad():
            yield
    finally:
        omni.engine.gradient_checkpointing = checkpointing
        for module, was_training in training.items():
            module.training = was_training


def _model_device(omni: Any, device: Any | None) -> Any:
    import torch

    result = torch.device(device) if device is not None else next(omni.parameters()).device
    if result.type != "cuda":
        raise ValueError("Omni inference requires CUDA; no CPU fallback")
    return result


def _synchronize(device: Any) -> None:
    import torch

    torch.cuda.synchronize(device)


def _generation_metadata(lengths: list[int], device: Any) -> tuple[Any, Any]:
    """Pack known CPU lengths and last-token queries without a GPU mask roundtrip.

    These are the same PackedBatch/Sweep2Schedule consumed by training. Specifying
    repeat_interleave's known output size avoids CUDA shape synchronization.
    """
    import torch
    from src.omni_core import PackedBatch, Sweep2Schedule

    offsets = [0]
    for length in lengths:
        if type(length) is not int or length < 1:
            raise ValueError("generation requires positive episode lengths")
        offsets.append(offsets[-1] + length)
    total = offsets[-1]
    if not lengths or total >= 2**31:
        raise ValueError("generation requires a nonempty batch within int32 offsets")
    cu_i64 = torch.tensor(offsets, dtype=torch.long, device=device)
    cu_i32 = cu_i64.to(torch.int32)
    repeats = torch.tensor(lengths, dtype=torch.long, device=device)
    episode_ids = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.int32, device=device), repeats,
        output_size=total,
    )
    starts = torch.repeat_interleave(cu_i64[:-1], repeats, output_size=total)
    positions = torch.arange(total, dtype=torch.long, device=device) - starts
    is_start = torch.zeros(total, dtype=torch.bool, device=device)
    is_start[cu_i64[:-1]] = True
    packed = PackedBatch(
        cu_seqlens_i32=cu_i32, cu_seqlens_i64=cu_i64,
        seq_idx=episode_ids.unsqueeze(0).contiguous(), positions=positions,
        is_episode_start=is_start, max_seqlen=max(lengths),
        cu_seqlens_host=tuple(offsets),
    )
    schedule = Sweep2Schedule(
        active_indices=cu_i64[1:] - 1,
        loss_subindices=torch.arange(len(lengths), dtype=torch.long, device=device),
        spans=tuple((offsets[i], length - 1, length) for i, length in enumerate(lengths)),
        cu_q=torch.arange(len(lengths) + 1, dtype=torch.int32, device=device),
        cu_k=cu_i32, max_q=1, max_k=max(lengths), k_is_full_archive=True,
    )
    return packed, schedule


def next_token_logits(
    omni: Any,
    prompts: list[list[int]],
    *,
    device: Any | None = None,
    optimize: bool = True,
    dense_token_limit: int = DEFAULT_DENSE_TOKEN_LIMIT,
    logits_dtype: str = "bf16",
    reference_backend: str = "original",
) -> Any:
    """Return one vocabulary row per prompt, scoring only each last token.

    The caller may wrap many invocations in :func:`inference_context` to set
    eval mode.  This function always disables autograd and never truncates a
    prompt, including when called independently. ``optimize=False`` retains the
    original packing and streamed forward for direct before/after measurements.
    Short optimized batches reuse the engine's existing nonchunked forward,
    projecting each archive once for both sweeps. Larger batches retain streaming.
    ``logits_dtype='fp32'`` keeps the head's dot-product output in FP32; converting
    an already rounded BF16 output to FP32 would not preserve close rankings.
    ``reference_backend='shared_archive'`` reuses identical archive projections
    within this call, preserving the original streamed reference's kernel shapes.
    """
    import torch
    import torch.nn.functional as F
    from src.omni_core import build_packed_metadata, build_sweep2_schedule

    if not prompts or any(not prompt for prompt in prompts):
        raise ValueError("next_token_logits requires nonempty prompts")
    if type(dense_token_limit) is not int or dense_token_limit < 0:
        raise ValueError("dense_token_limit must be a nonnegative integer")
    if logits_dtype not in ("bf16", "fp32"):
        raise ValueError("logits_dtype must be bf16 or fp32")
    if reference_backend not in ("original", "shared_archive"):
        raise ValueError("reference_backend must be original or shared_archive")
    device = _model_device(omni, device)
    lengths = [len(prompt) for prompt in prompts]
    input_ids = torch.tensor(
        [token for prompt in prompts for token in prompt], dtype=torch.long, device=device
    )
    if optimize or reference_backend == "shared_archive":
        packed, schedule = _generation_metadata(lengths, device)
    else:
        packed = build_packed_metadata(lengths, device)
        mask = torch.zeros(input_ids.numel(), dtype=torch.bool, device=device)
        mask[packed.cu_seqlens_i64[1:] - 1] = True
        schedule = build_sweep2_schedule(packed, mask)
    chunking = omni.engine.long_context_chunking
    if optimize and input_ids.numel() <= dense_token_limit:
        omni.engine.long_context_chunking = False
    try:
        with torch.no_grad():
            if reference_backend == "shared_archive":
                from src.omni_reference_inference import reference_hidden

                hidden = reference_hidden(omni.engine, input_ids, packed, schedule)
            else:
                hidden = omni.forward_packed(input_ids, packed, schedule)
            selected = hidden[schedule.loss_subindices]
            weight = omni.engine.core.lm_head.weight
            if logits_dtype == "fp32":
                return torch.mm(selected, weight.t(), out_dtype=torch.float32)
            return F.linear(selected, weight)
    finally:
        omni.engine.long_context_chunking = chunking


def _prefix_target_logits(
    omni: Any,
    sequences: list[list[int]],
    target_counts: list[int],
    *,
    device: Any,
    reference_backend: str,
    logits_dtype: str,
) -> Any:
    """Return exact complete-prefix logits for a suffix of each sequence.

    For each sequence, the selected rows predict the next token at the final
    ``target_counts`` positions of the pre-existing prefix plus draft suffix.
    One packed forward therefore verifies a speculative block in parallel while
    retaining the complete-prefix reference equations.
    """
    import torch
    import torch.nn.functional as F
    from src.omni_core import build_packed_metadata, build_sweep2_schedule

    if not sequences or len(sequences) != len(target_counts):
        raise ValueError("sequences and target_counts must be nonempty and aligned")
    if any(count < 1 or count >= len(sequence) for sequence, count in zip(sequences, target_counts, strict=True)):
        raise ValueError("each target suffix must leave a preceding context token")
    if logits_dtype not in ("bf16", "fp32"):
        raise ValueError("logits_dtype must be bf16 or fp32")
    if reference_backend not in ("original", "shared_archive"):
        raise ValueError("reference_backend must be original or shared_archive")

    lengths = [len(sequence) for sequence in sequences]
    input_ids = torch.tensor(
        [token for sequence in sequences for token in sequence], dtype=torch.long, device=device
    )
    packed = build_packed_metadata(lengths, device)
    mask = torch.zeros(input_ids.numel(), dtype=torch.bool, device=device)
    cursor = 0
    for length, count in zip(lengths, target_counts, strict=True):
        mask[cursor + length - count - 1:cursor + length - 1] = True
        cursor += length
    schedule = build_sweep2_schedule(packed, mask)
    chunking = omni.engine.long_context_chunking
    try:
        with torch.no_grad():
            if reference_backend == "shared_archive":
                from src.omni_reference_inference import reference_hidden

                hidden = reference_hidden(omni.engine, input_ids, packed, schedule)
            else:
                hidden = omni.engine.forward_packed(packed, schedule, input_ids=input_ids)
            selected = hidden[schedule.loss_subindices]
            weight = omni.engine.core.lm_head.weight
            if logits_dtype == "fp32":
                return torch.mm(selected, weight.t(), out_dtype=torch.float32)
            return F.linear(selected, weight)
    finally:
        omni.engine.long_context_chunking = chunking


def generate_prefix_speculative(
    omni: Any,
    prompts: list[list[int]],
    *,
    max_new_tokens: int,
    stop_ids: set[int],
    block_size: int = 8,
    device: Any | None = None,
    reference_backend: str = "shared_archive",
    logits_dtype: str = "bf16",
) -> dict[str, Any]:
    """Generate with exact complete-prefix verification of speculative blocks.

    An incremental cache drafts up to ``block_size`` tokens. One complete-prefix
    forward verifies the whole draft block, and only the matching prefix is
    accepted. A mismatch rebuilds the request cache from the accepted sequence.
    The emitted tokens therefore follow the selected complete-prefix reference.
    This is greedy text generation only and is separate from the training path.
    """
    import torch
    from src.omni_decode import IncrementalDecodeCache

    if not prompts or any(not prompt for prompt in prompts):
        raise ValueError("generate_prefix_speculative requires nonempty prompts")
    if max_new_tokens < 1 or block_size < 1:
        raise ValueError("max_new_tokens and block_size must be positive")
    if logits_dtype not in ("bf16", "fp32"):
        raise ValueError("logits_dtype must be bf16 or fp32")
    if reference_backend not in ("original", "shared_archive"):
        raise ValueError("reference_backend must be original or shared_archive")
    device = _model_device(omni, device)
    sequences = [list(prompt) for prompt in prompts]
    generated = [[] for _ in prompts]
    active = list(range(len(prompts)))
    request_seconds: list[float | None] = [None for _ in prompts]
    started = time.perf_counter()
    prefill_seconds = 0.0
    verify_seconds = 0.0
    draft_tokens = verified_tokens = accepted_tokens = 0
    verification_blocks = 0
    rebuilds = 0
    cache = None
    pending_logits = None
    with inference_context(omni):
        while active:
            live_sequences = [sequences[index] for index in active]
            if cache is None:
                cache = IncrementalDecodeCache(omni, max_new_tokens=max_new_tokens)
                phase_started = time.perf_counter()
                logits = cache.prefill(live_sequences)
                if not prefill_seconds:
                    _synchronize(device)
                    prefill_seconds = time.perf_counter() - phase_started
            else:
                logits = pending_logits
            candidate_sequences = [list(sequence) for sequence in live_sequences]
            candidates = [[] for _ in active]
            counts = [0 for _ in active]
            previous = None
            for draft_index in range(block_size):
                if draft_index > 0:
                    logits = cache.step(previous)
                sampled = logits.argmax(dim=-1)
                sampled_list = sampled.tolist()
                for row, token in enumerate(sampled_list):
                    if counts[row] >= max_new_tokens - len(generated[active[row]]) or (
                        candidates[row] and candidates[row][-1] in stop_ids
                    ):
                        continue
                    candidates[row].append(int(token))
                    candidate_sequences[row].append(int(token))
                    counts[row] += 1
                draft_tokens += sum(counts[row] > draft_index for row in range(len(active)))
                previous = sampled
                if all(counts[row] >= max_new_tokens - len(generated[active[row]])
                       or candidates[row][-1] in stop_ids for row in range(len(active))):
                    break
            del logits
            reference_started = time.perf_counter()
            reference_logits = _prefix_target_logits(
                omni, candidate_sequences, counts, device=device,
                reference_backend=reference_backend, logits_dtype=logits_dtype,
            )
            _synchronize(device)
            verify_seconds += time.perf_counter() - reference_started
            verification_blocks += 1
            verified_tokens += sum(counts)
            offset = 0
            keep = []
            mismatch = False
            accepted_rows: list[list[int]] = []
            for row, index in enumerate(active):
                reference = reference_logits[offset:offset + counts[row]].argmax(dim=-1).tolist()
                offset += counts[row]
                accepted_row: list[int] = []
                for candidate, expected in zip(candidates[row], reference, strict=True):
                    if candidate != expected:
                        accepted_row.append(int(expected))
                        mismatch = True
                        break
                    accepted_row.append(int(candidate))
                    if candidate in stop_ids:
                        break
                accepted_rows.append(accepted_row)
                for token in accepted_row:
                    sequences[index].append(token)
                    generated[index].append(token)
                if generated[index] and generated[index][-1] in stop_ids:
                    request_seconds[index] = time.perf_counter() - started
                elif len(generated[index]) >= max_new_tokens:
                    request_seconds[index] = time.perf_counter() - started
                else:
                    keep.append(row)
                accepted_tokens += len(accepted_row)
            del reference_logits
            if not keep:
                break
            active_indices = [active[row] for row in keep]
            if mismatch:
                # A row with a rejected draft token has a cache state that is
                # valid only through the accepted prefix. Rebuild all live rows
                # from their accepted sequences so one row cannot desynchronize
                # the shared batch state.
                rebuilds += 1
                pending_logits = None
                cache = None
                active = active_indices
                continue
            # Every live row accepted the whole draft block. The cache has
            # consumed the final drafted token; compute the next block's first
            # logits once and retain them.
            if len(keep) != len(active):
                selection = torch.tensor(keep, dtype=torch.long, device=device)
                cache.select(selection)
                previous = previous.index_select(0, selection)
            active = active_indices
            pending_logits = cache.step(previous)
        total_seconds = time.perf_counter() - started
    return {
        "token_ids": generated,
        "prompt_tokens": sum(map(len, prompts)),
        "generated_tokens": sum(map(len, generated)),
        "prefill_seconds": prefill_seconds,
        "decode_seconds": max(0.0, verify_seconds),
        "decode_tokens": max(0, sum(map(len, generated)) - len(prompts)),
        "total_seconds": total_seconds,
        "generated_tokens_per_s": sum(map(len, generated)) / max(total_seconds, 1e-12),
        "decode_cache": "prefix_speculative",
        "context_recomputed": True,
        "reference_equivalent": True,
        "reference_backend": reference_backend,
        "speculative_block_size": block_size,
        "draft_tokens": draft_tokens,
        "verified_tokens": verified_tokens,
        "accepted_tokens": accepted_tokens,
        "verification_blocks": verification_blocks,
        "cache_rebuilds": rebuilds,
        "request_seconds": request_seconds,
    }


def generate_batch(
    omni: Any,
    prompts: list[list[int]],
    *,
    max_new_tokens: int,
    stop_ids: set[int],
    temperature: float = 0.0,
    top_p: float = 1.0,
    device: Any | None = None,
    optimize: bool = True,
    dense_token_limit: int = DEFAULT_DENSE_TOKEN_LIMIT,
    decode_cache: str = "none",
    cuda_graph: bool = False,
    logits_dtype: str = "bf16",
    fused_norms: bool = False,
    verify_greedy: str = "none",
    verify_margin: float = DEFAULT_VERIFY_MARGIN,
    reference_backend: str = "shared_archive",
    packed_kv_projection: bool = True,
) -> dict[str, Any]:
    """Generate text-only continuations in parallel with the exact training core.

    ``token_ids`` preserves input order and includes a terminating stop token.
    ``prefill_seconds`` measures the first next-token call; ``decode_seconds``
    measures all later calls. ``decode_cache='incremental'`` retains the complete
    Source/GDN, stem/procedure KV and exclusive memory state between those calls.
    Decode throughput counts only tokens produced by those later calls.  Timing
    includes packing, transfers, the model, the head and sampling, with CUDA
    synchronization at the boundaries.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError("temperature must be finite and nonnegative")
    if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    if not prompts or any(not prompt for prompt in prompts):
        raise ValueError("generate_batch requires nonempty prompts")
    if type(dense_token_limit) is not int or dense_token_limit < 0:
        raise ValueError("dense_token_limit must be a nonnegative integer")
    if decode_cache not in ("none", "incremental"):
        raise ValueError("decode_cache must be 'none' or 'incremental'")
    if cuda_graph and (decode_cache != "incremental" or temperature > 1e-5):
        raise ValueError("CUDA graph decoding requires incremental greedy generation")
    if logits_dtype not in ("bf16", "fp32"):
        raise ValueError("logits_dtype must be bf16 or fp32")
    if verify_greedy not in ("none", "adaptive", "always"):
        raise ValueError("verify_greedy must be none, adaptive or always")
    if reference_backend not in ("original", "shared_archive"):
        raise ValueError("reference_backend must be original or shared_archive")
    if not math.isfinite(verify_margin) or verify_margin < 0:
        raise ValueError("verify_margin must be finite and nonnegative")
    if verify_greedy != "none" and (decode_cache != "incremental" or temperature > 1e-5):
        raise ValueError("greedy verification requires incremental greedy generation")
    if fused_norms and decode_cache != "incremental":
        raise ValueError("fused norms require incremental decoding")

    from src.phase_trainer_common import sample_top_p

    device = _model_device(omni, device)
    sequences = [list(prompt) for prompt in prompts]
    generated: list[list[int]] = [[] for _ in prompts]
    request_seconds: list[float | None] = [None for _ in prompts]
    active = list(range(len(prompts)))
    prefill_seconds = 0.0
    decode_seconds = 0.0
    graph_setup_seconds = 0.0
    verification_seconds = 0.0
    verification_steps = verified_tokens = corrected_tokens = 0
    decode_tokens = 0
    _synchronize(device)
    started = time.perf_counter()
    cache = graph = previous_tokens = None
    with inference_context(omni):
        for step in range(max_new_tokens):
            step_started = time.perf_counter()
            if decode_cache == "incremental":
                if step == 0:
                    from src.omni_decode import IncrementalDecodeCache

                    cache_options = {}
                    if logits_dtype != "bf16":
                        cache_options["logits_dtype"] = logits_dtype
                    if fused_norms:
                        cache_options["fused_norms"] = True
                    if not packed_kv_projection:
                        cache_options["packed_kv_projection"] = False
                    cache = IncrementalDecodeCache(omni, max_new_tokens=max_new_tokens, **cache_options)
                    logits = cache.prefill(prompts)
                    sampled_tensor = sample_top_p(logits, temperature, top_p)
                    margins = (logits.topk(2, dim=-1).values.float().diff(dim=-1).neg()[:, 0]
                               if verify_greedy == "adaptive" else None)
                    del logits
                elif cuda_graph:
                    if graph is None:
                        from src.omni_decode import CudaGraphGreedyDecode

                        capture_started = time.perf_counter()
                        graph_options = {"track_margin": True} if verify_greedy == "adaptive" else {}
                        graph = CudaGraphGreedyDecode(cache, previous_tokens, **graph_options)
                        _synchronize(device)
                        graph_setup_seconds = time.perf_counter() - capture_started
                    sampled_tensor = graph.step(previous_tokens)
                    margins = graph.output_margin
                else:
                    logits = cache.step(previous_tokens)
                    sampled_tensor = sample_top_p(logits, temperature, top_p)
                    margins = (logits.topk(2, dim=-1).values.float().diff(dim=-1).neg()[:, 0]
                               if verify_greedy == "adaptive" else None)
                    del logits
            else:
                logits = next_token_logits(
                    omni, [sequences[i] for i in active], device=device,
                    optimize=optimize, dense_token_limit=dense_token_limit,
                    **({"logits_dtype": logits_dtype} if logits_dtype != "bf16" else {}),
                )
                sampled_tensor = sample_top_p(logits, temperature, top_p)
                del logits
            # CUDA -> Python .tolist() waits for the sampled IDs.  A second
            # device-wide synchronize here would repeat that same boundary.
            sampled = sampled_tensor.tolist()
            if cuda_graph:
                sampled = [sampled[i] for i in active]
            needs_verification = verify_greedy == "always"
            if verify_greedy == "adaptive":
                margin_values = margins.tolist()
                if cuda_graph:
                    margin_values = [margin_values[i] for i in active]
                needs_verification = any(value <= verify_margin for value in margin_values)
            if needs_verification:
                verification_started = time.perf_counter()
                reference_logits = next_token_logits(
                    omni, [sequences[i] for i in active], device=device,
                    optimize=False, dense_token_limit=0,
                    **({"logits_dtype": logits_dtype} if logits_dtype != "bf16" else {}),
                    reference_backend=reference_backend,
                )
                reference_ids = reference_logits.argmax(-1)
                reference_tokens = reference_ids.tolist()
                corrected_tokens += sum(a != b for a, b in zip(sampled, reference_tokens, strict=True))
                sampled = reference_tokens
                if cuda_graph:
                    import torch

                    # graph.output_ids is reused on replay. Update the actual
                    # next-step inputs, including after an accepted-token repair.
                    slots = torch.tensor(active, dtype=torch.long, device=device)
                    sampled_tensor = sampled_tensor.clone()
                    sampled_tensor.index_copy_(0, slots, reference_ids)
                else:
                    sampled_tensor = reference_ids
                del reference_logits
                _synchronize(device)
                verification_seconds += time.perf_counter() - verification_started
                verification_steps += 1
                verified_tokens += len(active)
            elapsed = time.perf_counter() - step_started
            if step == 0:
                prefill_seconds = elapsed
            else:
                decode_seconds += elapsed
                decode_tokens += len(active)

            remaining, keep = [], []
            for local, (idx, token) in enumerate(zip(active, sampled, strict=True)):
                token = int(token)
                generated[idx].append(token)
                if decode_cache == "none" or verify_greedy != "none":
                    sequences[idx].append(token)
                if token not in stop_ids:
                    remaining.append(idx)
                    keep.append(local)
                else:
                    request_seconds[idx] = time.perf_counter() - started
            if step + 1 == max_new_tokens:
                elapsed_request = time.perf_counter() - started
                for idx in remaining:
                    request_seconds[idx] = elapsed_request
            if decode_cache == "incremental" and remaining and step + 1 < max_new_tokens:
                previous_tokens = sampled_tensor
                if not cuda_graph and len(remaining) != len(active):
                    import torch

                    selected = torch.tensor(keep, dtype=torch.long, device=device)
                    cache.select(selected)
                    previous_tokens = sampled_tensor.index_select(0, selected)
            active = remaining
            if not active:
                break
    total_seconds = time.perf_counter() - started
    generated_tokens = sum(map(len, generated))
    return {
        "token_ids": generated,
        "prompt_tokens": sum(map(len, prompts)),
        "generated_tokens": generated_tokens,
        "prefill_seconds": prefill_seconds,
        "prefill_input_tokens_per_s": sum(map(len, prompts)) / max(prefill_seconds, 1e-12),
        "decode_seconds": decode_seconds,
        "decode_tokens": decode_tokens,
        "decode_tokens_per_s": decode_tokens / decode_seconds if decode_seconds else None,
        "total_seconds": total_seconds,
        "generated_tokens_per_s": generated_tokens / max(total_seconds, 1e-12),
        "request_seconds": request_seconds,
        "context_recomputed": decode_cache == "none",
        "decode_cache": decode_cache,
        "cuda_graph": cuda_graph,
        "cuda_graph_setup_seconds": graph_setup_seconds,
        "logits_dtype": logits_dtype,
        "fused_norms": fused_norms,
        "verify_greedy": verify_greedy,
        "verify_margin": verify_margin if verify_greedy == "adaptive" else None,
        "reference_backend": reference_backend if verify_greedy != "none" else None,
        "verification_seconds": verification_seconds,
        "verification_steps": verification_steps,
        "verified_tokens": verified_tokens,
        "corrected_tokens": corrected_tokens,
        "reference_equivalent": (decode_cache == "none" and not optimize) or verify_greedy == "always",
        "verification_reference": "complete-prefix, optimize=False, selected logits dtype" if verify_greedy != "none" else None,
        "implementation": ("incremental_cuda_graph" if cuda_graph else "incremental")
            if decode_cache == "incremental" else ("optimized" if optimize else "reference"),
        "dense_token_limit": dense_token_limit if optimize and decode_cache == "none" else 0,
    }


def packed_inference_loss(omni: Any, batch: dict[str, Any], device: Any) -> tuple[Any, int, int]:
    """Use the training entry's identical multimodal forward and sharded head."""
    from src.phase_trainer_common import compute_phase12_loss

    with inference_context(omni):
        return compute_phase12_loss(omni, batch, device)


def benchmark_packed_batch(
    omni: Any,
    batch: dict[str, Any],
    *,
    device: Any | None = None,
    warmup: int = 1,
    repeats: int = 3,
    compare_training: bool = True,
) -> dict[str, Any]:
    """Time the same batch/mask/head with inference vs training forward/backward.

    Training uses the real Phase-2 trainable partition and activation checkpoint
    path.  No optimizer step is performed, so no weights are changed.  Both
    timings include exact sharded CE, and exclude the dataloader/model loading.
    Peak memory is measured after clearing gradients from the preceding phase.
    """
    import torch
    from src.phase_trainer_common import compute_phase12_loss, configure_phase_parameters

    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats positive")
    device = _model_device(omni, device)
    num_input = int(batch["input_ids"].numel())
    num_targets = int(batch["targets"].numel())
    if not num_targets:
        raise ValueError("benchmark batch has no supervised targets")
    modes = {module: module.training for module in omni.modules()}
    requires_grad = {param: param.requires_grad for param in omni.parameters()}
    checkpointing = omni.engine.gradient_checkpointing
    results: dict[str, Any] = {
        "input_tokens": num_input,
        "target_tokens": num_targets,
        "active_sweep2_tokens": int(batch["schedule"].active_indices.numel()),
        "includes_head_and_ce": True,
        "includes_dataloader": False,
        "includes_optimizer_step": False,
        "weights_updated": False,
        "repeats": repeats,
        "warmup": warmup,
    }
    try:
        for training in ([False, True] if compare_training else [False]):
            label = "train_forward_backward" if training else "inference"
            omni.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if training:
                configure_phase_parameters(omni, None, 2, 1e-5, 1e-5)
                omni.train()
                omni.vision.patch_embed.eval()
                omni.vision.pos_embed.eval()
                omni.vision.blocks.eval()
                omni.audio.encoder.eval()
                omni.engine.gradient_checkpointing = True
            seconds = []
            losses = []
            correct = []
            for run_idx in range(warmup + repeats):
                omni.zero_grad(set_to_none=True)
                _synchronize(device)
                if run_idx == warmup:
                    torch.cuda.reset_peak_memory_stats(device)
                started = time.perf_counter()
                if training:
                    with torch.enable_grad():
                        loss, _, count_correct = compute_phase12_loss(omni, batch, device)
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError("non-finite training benchmark loss")
                        loss.backward()
                else:
                    loss, _, count_correct = packed_inference_loss(omni, batch, device)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("non-finite inference benchmark loss")
                _synchronize(device)
                elapsed = time.perf_counter() - started
                if run_idx >= warmup:
                    seconds.append(elapsed)
                    losses.append(float(loss.detach().item()))
                    correct.append(count_correct)
                del loss
            mean_seconds = sum(seconds) / len(seconds)
            results[label] = {
                "seconds": seconds,
                "mean_seconds": mean_seconds,
                "input_tokens_per_s": num_input / mean_seconds,
                "target_tokens_per_s": num_targets / mean_seconds,
                "mean_loss": sum(losses) / len(losses),
                "mean_correct": sum(correct) / len(correct),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            }
        if compare_training:
            results["inference_speedup_over_train_forward_backward"] = (
                results["train_forward_backward"]["mean_seconds"]
                / results["inference"]["mean_seconds"]
            )
            results["loss_abs_delta"] = abs(
                results["train_forward_backward"]["mean_loss"]
                - results["inference"]["mean_loss"]
            )
    finally:
        omni.zero_grad(set_to_none=True)
        omni.engine.gradient_checkpointing = checkpointing
        for param, needed_grad in requires_grad.items():
            param.requires_grad_(needed_grad)
        for module, was_training in modes.items():
            module.training = was_training
    return results

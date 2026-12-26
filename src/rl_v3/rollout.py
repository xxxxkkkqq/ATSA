# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Batched incremental multi-turn rollout & 414-tensor engine setup for Stage 4 RL v3.

Fixes four major bottlenecks and silent bugs in the legacy RL trainer:
  1. ``load_and_configure_rl_v3_engine`` inspects checkpoint tensors BEFORE loading,
     automatically enabling ``memory.rms_gate``, ``sweep2_moe``, ``loop_step_conditioning``,
     ``loop_refinement``, and ``loop_specialization``, tying ``lm_head``, validating zero
     unexpected/dropped tensors, and calling ``promote_precision_gates_fp32()``.
  2. ``configure_rl_v3_optimizer`` excludes ``.expert_bias`` from AdamW, enforces Pillar-4
     parameter isolation (freezing ``embed_tokens`` by default), uses stochastic BF16 rounding,
     and zeroes weight decay on 1D / FP32 / loop / memory parameters.
  3. ``EngineDecodeCache`` + ``rollout_group_batched`` prefill each task prompt ONCE and
     ``repeat_interleave(group_size)``, decode all ``G`` rollouts in parallel, execute tools
     concurrently in ``SharedRLToolResources.executor``, and append observations incrementally
     via ``append_tokens`` (O(T) instead of quadratic re-prefill).
  4. Native per-token ``Adaptive-K`` (``K_max=4, eps=0.025, bptt_loops=4``) during both
     rollout and policy updates, recording per-episode ``mean_loops`` telemetry.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import FIRST_EXCEPTION, Future, wait
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from src import runtime_config as runtime
from src.core.blocks import VOCAB, _use_extended_triton
from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS, OmniLanguageEngine
from src.omni_decode import capture_cached_step as _capture_cached_step
from src.omni_optimizer import bind_adamw8bit
from src.omni_source_decode import SourceDecodeCache
from src.omni_sweep_decode import SweepDecodeCache
from src.omni_triton_kernels import triton_ce_logprobs
from src.agentic_rl import HarnessSpec, parse_harness_action
from src.rl_v3.envs import (
    DEFAULT_MAX_TRUNCATION_RETRIES,
    EpisodeEnvSession,
    SharedRLToolResources,
    build_track_prompt_ids,
    is_chatml_tool_close,
)
from src.rl_v3.objectives import score_rl_v3_episode
from src.rl_v3.tasks import classify_rl_task_track

TURN_BUDGET_POLICIES = ("fixed", "task", "task-v2")
_COMPACT_GIT_BYTES = 1536

# Multiple events can occur in one trajectory. A full turn (including an exact
# tie) counts as a turn cut. Context cuts shorten a turn or prevent feedback.
BUDGET_HIT_FIELDS = ("turn_token_limit_hit", "turn_count_limit_hit", "context_limit_hit")
PYTHON_EVENTS = (
    "python_succeeded", "python_answer_match", "python_final_value_comparable", "python_final_value_match",
    "python_failed", "python_retried", "python_retry_succeeded", "python_retry_answer_match",
)
SWE_EVENTS = (
    "first_public_pass_after_edit", "swe_multiple_modules_changed", "swe_edited_after_public_pass",
    "swe_failed_after_edit", "swe_reedited_after_failure", "swe_retested_after_failure", "swe_retest_passed",
)


@dataclass(frozen=True)
class KScheduleItem:
    """Single-step Pass-2 loop configuration for RL rollouts and updates."""

    num_loops: int
    early_stop_eps: float
    label: str


def parse_k_schedule(
    spec: str,
    *,
    default_adaptive_loops: int = 4,
    default_early_stop_eps: float = DEFAULT_ADAPTIVE_STOP_EPS,
) -> tuple[KScheduleItem, ...]:
    """Parse ``--pass2-loops`` strings like ``'adaptive'``, ``'1,2,4'``, or ``'adaptive,4'``."""
    items: list[KScheduleItem] = []
    for raw in (spec or "adaptive").split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok == "adaptive":
            items.append(
                KScheduleItem(
                    num_loops=max(1, int(default_adaptive_loops)),
                    early_stop_eps=max(0.0, float(default_early_stop_eps)),
                    label=f"adaptive(K<={default_adaptive_loops},eps={default_early_stop_eps:g})",
                )
            )
        elif tok.startswith("adaptive:"):
            parts = tok.split(":")
            k_val = max(1, int(parts[1])) if len(parts) > 1 and parts[1] else default_adaptive_loops
            eps_val = float(parts[2]) if len(parts) > 2 and parts[2] else default_early_stop_eps
            items.append(
                KScheduleItem(
                    num_loops=k_val,
                    early_stop_eps=max(0.0, eps_val),
                    label=f"adaptive(K<={k_val},eps={eps_val:g})",
                )
            )
        else:
            k_val = max(1, int(tok))
            items.append(KScheduleItem(num_loops=k_val, early_stop_eps=0.0, label=f"K={k_val}"))
    if not items:
        raise ValueError(f"invalid --pass2-loops specification: {spec!r}")
    return tuple(items)


def _infer_max_loop_slots(lang_state: dict[str, torch.Tensor], default_slots: int = 8) -> int:
    for key in (
        "core.controller.loop_step_embed",
        "core.controller.loop_refine_bias",
        "core.controller.loop_query_embed",
        "sweep2_moe.blocks.0.loop_router_bias",
    ):
        t = lang_state.get(key)
        if t is not None and t.ndim >= 1 and int(t.shape[0]) > 0:
            return int(t.shape[0])
    return int(default_slots)


def load_and_configure_rl_v3_engine(
    checkpoint_dir: Path,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    bptt_loops: int = 4,
    gradient_checkpointing: bool = True,
    early_stop_eps: float = DEFAULT_ADAPTIVE_STOP_EPS,
    default_num_loops: int = 4,
) -> tuple[OmniLanguageEngine, dict[str, Any]]:
    """Construct an ``OmniLanguageEngine`` matching the exact checkpoint feature set with zero silent drops."""
    st_path = Path(checkpoint_dir) / "model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"checkpoint model.safetensors not found: {st_path}")

    raw_state = load_file(str(st_path), device="cpu")
    lang_state: dict[str, torch.Tensor] = {}
    bridge_count = 0
    for k, v in raw_state.items():
        if k.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")):
            bridge_count += 1
            continue
        clean_k = k[len("engine.") :] if k.startswith("engine.") else k
        if clean_k == "core.lm_head.weight":
            continue
        lang_state[clean_k] = v

    has_rms_gate = any(
        k in lang_state for k in ("memory.mem_gain", "memory.read_gate_weight", "memory.read_gate_bias")
    )
    has_moe = any(k.startswith("sweep2_moe.") for k in lang_state)
    has_loop_step = any(
        k in lang_state for k in ("core.controller.loop_step_embed", "core.controller.loop_anchor_logit")
    )
    has_loop_refine = any(
        k in lang_state for k in ("core.controller.loop_refine_weight", "core.controller.loop_refine_bias")
    )
    has_loop_spec = "core.controller.loop_query_embed" in lang_state or any(
        k.endswith(".loop_router_bias") for k in lang_state
    )
    max_loop_slots = _infer_max_loop_slots(lang_state, default_slots=8)

    engine = OmniLanguageEngine(
        gradient_checkpointing=gradient_checkpointing,
        long_context_chunking=False,
    ).to(device=device, dtype=dtype)

    if has_rms_gate:
        engine.enable_memory_rms_gate(init_gain=0.05)
    if has_loop_step:
        engine.core.controller.enable_loop_step_conditioning(
            max_loops=max_loop_slots, init_anchor_alpha=0.25
        )
    if has_loop_refine:
        engine.enable_loop_refinement(max_loops=max_loop_slots)
    if has_moe:
        router_w = lang_state.get("sweep2_moe.blocks.0.router_weight")
        if router_w is None:
            router_w = lang_state.get("sweep2_moe.blocks.0.router.weight")
        gate_up_w = lang_state.get("sweep2_moe.blocks.0.gate_up_proj")
        if gate_up_w is None:
            gate_up_w = lang_state.get("sweep2_moe.blocks.0.gate_up")
        n_exp = int(router_w.shape[0]) if (router_w is not None and router_w.ndim == 2) else runtime.MOE_NUM_EXPERTS
        if gate_up_w is not None and gate_up_w.ndim == 3:
            d_exp = (
                int(gate_up_w.shape[2]) // 2
                if "sweep2_moe.blocks.0.gate_up_proj" in lang_state
                else int(gate_up_w.shape[1]) // 2
            )
        else:
            d_exp = runtime.MOE_EXPERT_DIM
        engine.attach_sweep2_moe(
            num_experts=n_exp,
            top_k=runtime.MOE_TOP_K,
            expert_dim=d_exp,
            device=device,
            skip_init=True,
        )
        engine.sweep2_moe.to(device=device, dtype=dtype)
    if has_loop_spec:
        engine.enable_loop_specialization(max_loops=max_loop_slots)

    engine.to(device=device)
    # Promote the sensitive gates before restoring checkpoint values.  Loading a
    # FP32 checkpoint into a BF16 parameter silently rounds it during
    # ``load_state_dict`` and a later promotion cannot recover the lost bits.
    promoted_elems = engine.promote_precision_gates_fp32()
    engine.core.lm_head.weight = engine.core.embed_tokens.weight

    missing, unexpected = engine.load_state_dict(lang_state, strict=False)
    missing_real = [m for m in missing if m != "core.lm_head.weight"]
    if unexpected or missing_real:
        raise RuntimeError(
            f"RL v3 engine checkpoint mismatch on {st_path}: "
            f"missing={missing_real}, unexpected={unexpected}"
        )
    engine.core.lm_head.weight = engine.core.embed_tokens.weight

    engine.sweep2_bptt_loops = max(1, int(bptt_loops))
    engine.sweep2_num_loops = max(1, int(default_num_loops))
    engine.sweep2_early_stop_eps = max(0.0, float(early_stop_eps))

    unique_params = len({p.data_ptr() for p in engine.parameters()})
    info = {
        "language_tensors": unique_params,
        "bridge_tensors_in_source": bridge_count,
        "total_checkpoint_tensors": len(raw_state),
        "has_rms_gate": has_rms_gate,
        "has_moe": has_moe,
        "has_loop_step": has_loop_step,
        "has_loop_refine": has_loop_refine,
        "has_loop_specialization": has_loop_spec,
        "max_loop_slots": max_loop_slots,
        "promoted_fp32_elems": promoted_elems,
    }
    return engine, info


def configure_rl_v3_optimizer(
    engine: OmniLanguageEngine,
    *,
    lr: float = 1.5e-6,
    proc_lr: float = 3.0e-6,
    loop_mem_lr: float = 8.0e-6,
    router_lr_scale: float = 0.25,
    source_lr_scale: float = 0.2,
    lexical_lr_scale: float = 0.0,
    weight_decay: float = 0.01,
    use_8bit: bool = True,
) -> tuple[torch.optim.Optimizer, dict[str, int]]:
    """Configure Pillar-4 isolated optimizer excluding ``.expert_bias``, scaling MoE routers conservatively, and protecting lexical embeddings."""
    if lr <= 0.0 or proc_lr <= 0.0 or loop_mem_lr <= 0.0:
        raise ValueError("learning rates must be positive")
    if source_lr_scale < 0.0 or lexical_lr_scale < 0.0 or router_lr_scale < 0.0:
        raise ValueError("router_lr_scale, source_lr_scale, and lexical_lr_scale must be non-negative")

    seen_ptrs: set[int] = set()
    loop_mem_params: list[torch.nn.Parameter] = []
    moe_router_nodc_params: list[torch.nn.Parameter] = []
    moe_router_wd_params: list[torch.nn.Parameter] = []
    proc_nodc_params: list[torch.nn.Parameter] = []
    proc_wd_params: list[torch.nn.Parameter] = []
    source_nodc_params: list[torch.nn.Parameter] = []
    source_wd_params: list[torch.nn.Parameter] = []
    lexical_params: list[torch.nn.Parameter] = []
    frozen_count = 0

    for name, p in engine.named_parameters():
        ptr = p.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)

        if name.endswith(".expert_bias"):
            p.requires_grad_(False)
            frozen_count += 1
            continue

        is_lexical = name.startswith(("core.embed_tokens.", "core.lm_head.", "core.final_norm."))
        if is_lexical:
            if lexical_lr_scale <= 0.0:
                p.requires_grad_(False)
                frozen_count += 1
            else:
                p.requires_grad_(True)
                lexical_params.append(p)
            continue

        is_source = name.startswith(("core.stem.", "core.evidence_layers."))
        if is_source:
            if source_lr_scale <= 0.0:
                p.requires_grad_(False)
                frozen_count += 1
            else:
                p.requires_grad_(True)
                if p.ndim <= 1 or p.dtype == torch.float32:
                    source_nodc_params.append(p)
                else:
                    source_wd_params.append(p)
            continue

        is_moe_router = name.startswith("sweep2_moe.") and name.endswith(
            (".router_weight", ".substep_bias", ".loop_router_bias")
        )
        if is_moe_router:
            if router_lr_scale <= 0.0:
                p.requires_grad_(False)
                frozen_count += 1
            else:
                p.requires_grad_(True)
                if p.ndim <= 1 or p.dtype == torch.float32:
                    moe_router_nodc_params.append(p)
                else:
                    moe_router_wd_params.append(p)
            continue

        p.requires_grad_(True)
        is_nodc = p.ndim <= 1 or p.dtype == torch.float32
        if name.startswith("memory.") or "loop_" in name:
            loop_mem_params.append(p)
        elif "controller" in name or "procedure" in name or "sweep2_moe" in name:
            if is_nodc:
                proc_nodc_params.append(p)
            else:
                proc_wd_params.append(p)
        else:
            if is_nodc:
                source_nodc_params.append(p)
            else:
                source_wd_params.append(p)

    raw_groups: list[dict[str, Any]] = [
        {"params": loop_mem_params, "lr": loop_mem_lr, "weight_decay": 0.0, "group_name": "loop_memory"},
        {
            "params": moe_router_nodc_params,
            "lr": proc_lr * max(router_lr_scale, 0.0),
            "weight_decay": 0.0,
            "group_name": "moe_router_nodc",
        },
        {
            "params": moe_router_wd_params,
            "lr": proc_lr * max(router_lr_scale, 0.0),
            "weight_decay": weight_decay,
            "group_name": "moe_router_wd",
        },
        {"params": proc_nodc_params, "lr": proc_lr, "weight_decay": 0.0, "group_name": "procedure_nodc"},
        {"params": proc_wd_params, "lr": proc_lr, "weight_decay": weight_decay, "group_name": "procedure_wd"},
        {
            "params": source_nodc_params,
            "lr": lr * max(source_lr_scale, 0.0),
            "weight_decay": 0.0,
            "group_name": "source_nodc",
        },
        {
            "params": source_wd_params,
            "lr": lr * max(source_lr_scale, 0.0),
            "weight_decay": weight_decay,
            "group_name": "source_wd",
        },
        {
            "params": lexical_params,
            "lr": lr * max(lexical_lr_scale, 0.0),
            "weight_decay": 0.0,
            "group_name": "lexical",
        },
    ]
    param_groups = [g for g in raw_groups if g["params"]]
    if not param_groups:
        raise RuntimeError("no trainable parameters left in RL v3 optimizer")

    is_cuda = any(p.is_cuda for g in param_groups for p in g["params"])
    if use_8bit and is_cuda:
        from torchao.optim import AdamW8bit

        optimizer: torch.optim.Optimizer = bind_adamw8bit(
            AdamW8bit(param_groups, bf16_stochastic_round=True)
        )
    else:
        optimizer = torch.optim.AdamW(param_groups)

    stats = {
        "trainable_tensors": sum(len(g["params"]) for g in param_groups),
        "frozen_tensors": frozen_count,
        "trainable_elems": sum(int(p.numel()) for g in param_groups for p in g["params"]),
    }
    return optimizer, stats


def sample_tokens_with_logprobs(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int | None = 128,
    compute_logprobs: bool = True,
    return_entropy: bool = False,
    return_sampling_logprobs: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Return token IDs and untempered full-policy log-probabilities (zeros if disabled).

    Optional outputs are the sampling entropy followed by the selected token's log q.
    Both use the normalized distribution after temperature, top-k and nucleus filtering.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape [B, V], got {tuple(logits.shape)}")
    bsz, vocab = int(logits.shape[0]), int(logits.shape[1])
    sampling_lp: torch.Tensor | None = None
    entropy: torch.Tensor | None = None
    k = int(top_k or 0)
    use_topk = 0 < k < vocab
    use_nucleus = 0.0 < top_p < 1.0
    on_policy = temperature == 1.0 and not use_topk and not use_nucleus

    if temperature <= 1e-6:
        selected = logits.argmax(dim=-1, keepdim=True)
        entropy = sampling_lp = torch.zeros((bsz,), dtype=torch.float32, device=logits.device)
    else:
        indices = None
        if use_topk:
            values, indices = torch.topk(logits, k=k, dim=-1, sorted=True)
        elif use_nucleus:
            values, indices = torch.sort(logits, dim=-1, descending=True)
        else:
            values = logits
        if temperature != 1.0:
            values = values.float() / float(temperature)
        probs = torch.softmax(values, dim=-1, dtype=torch.float32)
        if use_nucleus:
            remove = (torch.cumsum(probs, dim=-1) - probs) > float(top_p)
            probs = probs.masked_fill(remove, 0.0)
            probs = probs / probs.sum(dim=-1, keepdim=True)
        sampled_pos = torch.multinomial(probs, 1)
        selected = sampled_pos if indices is None else indices.gather(dim=-1, index=sampled_pos)
        if return_entropy:
            entropy = torch.special.entr(probs).sum(dim=-1)
        if return_sampling_logprobs or (compute_logprobs and on_policy):
            sampling_lp = probs.gather(dim=-1, index=sampled_pos).squeeze(-1).log()

    sel_flat = selected.squeeze(-1)
    if not compute_logprobs:
        policy_lp = torch.zeros((bsz,), dtype=torch.float32, device=logits.device)
    elif on_policy:
        # The sampler already normalized all logits. Reuse that gather for both log p and log q.
        assert sampling_lp is not None
        policy_lp = sampling_lp
    elif (
        logits.is_cuda
        and logits.dtype == torch.bfloat16
        and vocab == VOCAB
        and _use_extended_triton(logits)
        and not torch.cuda.is_current_stream_capturing()
    ):
        policy_lp, _ = triton_ce_logprobs(logits, sel_flat)
    else:
        logits_f = logits.float()
        sel_logit = logits_f.gather(dim=-1, index=selected).squeeze(-1)
        lse = torch.logsumexp(logits_f, dim=-1)
        policy_lp = sel_logit - lse
    outputs: tuple[torch.Tensor, ...] = (sel_flat, policy_lp)
    if return_entropy:
        assert entropy is not None
        outputs += (entropy,)
    if return_sampling_logprobs:
        assert sampling_lp is not None
        outputs += (sampling_lp,)
    return outputs


@dataclass
class _EpisodeCacheSnapshot:
    gdn_conv: dict[str, torch.Tensor]
    gdn_state: dict[str, torch.Tensor]
    stem_k: torch.Tensor | None
    stem_v: torch.Tensor | None
    stem_len: int
    src_len: int
    swp_len: int
    cache_row: int
    memory_state: torch.Tensor


class EngineDecodeCache:
    """Pure-text ``OmniLanguageEngine`` wrapper unifying ``SourceDecodeCache`` + ``SweepDecodeCache``."""

    def __init__(
        self,
        engine: OmniLanguageEngine,
        *,
        max_new_tokens: int,
        fused_norms: bool = True,
        packed_kv_projection: bool = True,
        adaptive_graph_stop: bool = False,
        adaptive_graph_stop_k3: bool = False,
    ) -> None:
        self.engine = engine
        self.source = SourceDecodeCache(engine, fused_norms=fused_norms)
        self.sweeps = SweepDecodeCache(
            engine,
            max_new_tokens=max_new_tokens,
            fused_norms=fused_norms,
            packed_kv_projection=packed_kv_projection,
            adaptive_graph_stop=adaptive_graph_stop,
            adaptive_graph_stop_k3=adaptive_graph_stop_k3,
        )
        self.device = engine.core.embed_tokens.weight.device

    def _head(self, hidden: torch.Tensor) -> torch.Tensor:
        w = self.engine.core.embed_tokens.weight
        if hidden.dtype != w.dtype:
            hidden = hidden.to(dtype=w.dtype)
        return F.linear(hidden, w)

    @torch.no_grad()
    def prefill_grouped(self, prompts: list[list[int]], group_size: int) -> torch.Tensor:
        hidden = self.sweeps.prefill(self.source.prefill(prompts), [len(p) for p in prompts])
        # The entire episode fits in the initial capacity. On tool returns, reserve
        # only the next token beyond the observation, not a fresh episode's budget.
        self.sweeps.max_new_tokens = 1
        logits = self._head(hidden)
        if group_size > 1:
            self.sweeps.repeat_interleave(group_size)
            self.source.repeat_interleave(group_size)
            logits = logits.repeat_interleave(group_size, dim=0)
        return logits

    @torch.no_grad()
    def step(
        self,
        token_ids: torch.Tensor,
        *,
        begin_tail: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        ev = self.source.step(token_ids)
        hidden = self.sweeps.step(ev, begin_tail=begin_tail)
        return self._head(hidden)

    @torch.no_grad()
    def append_tokens(self, chunks: list[list[int]]) -> torch.Tensor:
        ev = self.source.append_tokens(chunks)
        hidden = self.sweeps.append_tokens(ev, [len(c) for c in chunks])
        return self._head(hidden)

    @torch.no_grad()
    def select(self, indices: torch.Tensor) -> None:
        self.source.select(indices)
        self.sweeps.select(indices)

    def mutable_tensors(self) -> list[torch.Tensor]:
        return self.source.mutable_tensors() + self.sweeps.mutable_tensors()

    def snapshot_slot(self, slot: int) -> _EpisodeCacheSnapshot:
        src = self.source
        swp = self.sweeps
        assert src.lengths is not None and swp.lengths is not None
        assert swp.cache_rows is not None and swp.memory_state is not None
        return _EpisodeCacheSnapshot(
            gdn_conv={name: buf[slot].clone() for name, buf in src.gdn_conv.items()},
            gdn_state={name: buf[slot].clone() for name, buf in src.gdn_state.items()},
            stem_k=src.stem_k[slot].clone() if src.stem_k is not None else None,
            stem_v=src.stem_v[slot].clone() if src.stem_v is not None else None,
            stem_len=int(src.stem_lengths[slot].item()) if src.stem_lengths is not None else 0,
            src_len=int(src.lengths[slot].item()),
            swp_len=int(swp.lengths[slot].item()),
            cache_row=int(swp.cache_rows[slot].item()),
            memory_state=swp.memory_state[slot].clone(),
        )

    @torch.no_grad()
    def restore_snapshots(self, snaps: list[_EpisodeCacheSnapshot]) -> None:
        if not snaps:
            raise ValueError("restore_snapshots requires at least one snapshot")
        src = self.source
        swp = self.sweeps
        dev = self.device
        bsz = len(snaps)
        src.batch_size = bsz
        src.lengths = torch.tensor([s.src_len for s in snaps], dtype=torch.long, device=dev)
        for name in list(src.gdn_state.keys()):
            src.gdn_conv[name] = torch.stack([s.gdn_conv[name] for s in snaps], dim=0).contiguous()
            src.gdn_state[name] = torch.stack([s.gdn_state[name] for s in snaps], dim=0).contiguous()
        if src.stem_k is not None:
            src.stem_k = torch.stack([s.stem_k for s in snaps], dim=0).contiguous()
            src.stem_v = torch.stack([s.stem_v for s in snaps], dim=0).contiguous()
            src.stem_lengths = torch.tensor([s.stem_len for s in snaps], dtype=torch.int32, device=dev)

        swp.lengths = torch.tensor([s.swp_len for s in snaps], dtype=torch.int32, device=dev)
        swp.cache_rows = torch.tensor([s.cache_row for s in snaps], dtype=torch.int32, device=dev)
        swp.memory_state = torch.stack([s.memory_state for s in snaps], dim=0).contiguous()
        swp._maximum_length = max(s.swp_len for s in snaps)


@dataclass
class _AdaptiveTail:
    graph: torch.cuda.CUDAGraph
    early_hidden: torch.Tensor
    needs_tail: torch.Tensor


@dataclass
class _AdaptiveStepGraph:
    prefix: torch.cuda.CUDAGraph
    tails: list[_AdaptiveTail]
    head_weight: torch.Tensor
    logits: torch.Tensor | None
    graph_skipped_k4: int = 0

    @torch.no_grad()
    def replay(self) -> None:
        if self.logits is None:
            raise RuntimeError("cannot replay a reset adaptive graph")
        self.prefix.replay()
        for depth, tail in enumerate(self.tails, start=2):
            if not tail.needs_tail.item():
                # The last graph owns the output buffer and the full-depth head.
                torch.mm(tail.early_hidden, self.head_weight.t(), out=self.logits)
                if depth == 3:
                    self.graph_skipped_k4 += 1
                return
            tail.graph.replay()

    def reset(self) -> None:
        for tail in reversed(self.tails):
            tail.graph.reset()
        self.prefix.reset()
        self.tails.clear()
        self.logits = None


def capture_cached_step(
    cache: EngineDecodeCache, input_ids: torch.Tensor, project: Callable | None = None,
) -> tuple[torch.cuda.CUDAGraph | _AdaptiveStepGraph, Any]:
    """Capture ordinary graphs with a K=2 exit and an optional K=3 exit (PyTorch #201639)."""
    if (
        project is not None or not cache.sweeps.adaptive_graph_stop
        or getattr(cache.engine, "sweep2_num_loops", 1) <= 2
        or getattr(cache.engine, "sweep2_early_stop_eps", 0.0) <= 0.0
    ):
        return _capture_cached_step(cache, input_ids, project)

    def capture(stream: torch.cuda.Stream) -> tuple[_AdaptiveStepGraph, torch.Tensor]:
        prefix = torch.cuda.CUDAGraph()
        tails: list[_AdaptiveTail] = []
        weight = cache.engine.core.embed_tokens.weight
        # Disjoint pools preserve the preceding graph's trajectory, loop counts
        # and frozen states while the next graph consumes them.
        with ExitStack() as graphs:
            def begin_tail(hidden: torch.Tensor, predicate: torch.Tensor) -> None:
                early_hidden = hidden.to(dtype=weight.dtype)
                graphs.close()
                tail = torch.cuda.CUDAGraph()
                tails.append(_AdaptiveTail(tail, early_hidden, predicate))
                graphs.enter_context(torch.cuda.graph(tail, stream=stream))

            graphs.enter_context(torch.cuda.graph(prefix, stream=stream))
            logits = cache.step(input_ids, begin_tail=begin_tail)
        split_k3 = cache.sweeps.adaptive_graph_stop_k3 and cache.engine.sweep2_num_loops == 4
        if len(tails) != (2 if split_k3 else 1):
            raise RuntimeError("adaptive decode did not capture the requested loop boundaries")
        return _AdaptiveStepGraph(prefix, tails, weight, logits), logits

    return _capture_cached_step(cache, input_ids, capture=capture)


@torch.no_grad()
def _decode_batched_turn(
    cache: EngineDecodeCache,
    init_logits: torch.Tensor,
    *,
    ep_budgets: list[int],
    stop_ids: frozenset[int],
    per_slot_stop_ids: list[frozenset[int]] | None = None,
    per_slot_stop_checkers: list[tuple[str, Any] | None] | None = None,
    tok: Any | None = None,
    temperature: float,
    top_p: float,
    capture_snapshots: bool,
    snapshot_mask: list[bool] | None = None,
    top_k: int | None = 128,
    compute_logprobs: bool = True,
    collect_sampling_stats: bool = True,
    compact_interval: int = 16,
    use_cuda_graph: bool = True,
    telemetry_out: dict[str, Any] | None = None,
    initial_group_size: int | None = None,
) -> tuple[list[list[int]], list[list[float]], list[list[float]], list[_EpisodeCacheSnapshot | None], float]:
    """Decode a turn into token IDs, log p, log q, continuation snapshots and mean loop count."""
    if compute_logprobs and not collect_sampling_stats:
        raise ValueError("training rollouts require both policy and sampling logprobs")
    bsz = int(init_logits.shape[0])
    if bsz == 0 or not ep_budgets:
        if telemetry_out is not None:
            telemetry_out["entropies"] = []
            telemetry_out["truncated"] = []
        return [], [], [], [], float(getattr(cache.engine, "sweep2_num_loops", 1))
    if per_slot_stop_checkers is not None and len(per_slot_stop_checkers) != bsz:
        raise ValueError("per_slot_stop_checkers must have length equal to batch size")
    if snapshot_mask is not None and len(snapshot_mask) != bsz:
        raise ValueError("snapshot_mask must have length equal to batch size")
    wave_budget = max(ep_budgets)
    if wave_budget < 1:
        if telemetry_out is not None:
            telemetry_out["entropies"] = [0.0] * bsz
            telemetry_out["truncated"] = [False] * bsz
        return [[] for _ in range(bsz)], [[] for _ in range(bsz)], [[] for _ in range(bsz)], [None] * bsz, 1.0

    if per_slot_stop_ids is not None and len(per_slot_stop_ids) != bsz:
        raise ValueError("per_slot_stop_ids must have length equal to batch size")
    stops = per_slot_stop_ids if per_slot_stop_ids is not None else [stop_ids] * bsz
    checkers = per_slot_stop_checkers if tok is not None and per_slot_stop_checkers else [None] * bsz
    pieces: dict[int, str] = {}
    ids: list[list[int]] = [[] for _ in range(bsz)]
    policy_lps: list[list[float]] = [[] for _ in range(bsz)]
    sampling_lps: list[list[float]] = [[] for _ in range(bsz)]
    entropies = [0.0] * bsz
    loop_sums = [0.0] * bsz
    done = [False] * bsz
    truncated = [False] * bsz
    snapshots: list[_EpisodeCacheSnapshot | None] = [None] * bsz
    active = list(range(bsz))
    graph = None
    graph_input = None
    graph_logits = None
    sampled: torch.Tensor | None = None
    logits = init_logits
    max_k = int(getattr(cache.engine, "sweep2_num_loops", 1))
    initial_k = float(getattr(cache.engine, "last_sweep2_mean_token_loops", 0.0) or max_k)
    # Prefill computes one state per prompt before expanding logits. Tool
    # observations instead produce one state per continuing episode.
    initial_counts = getattr(cache.engine, "last_sweep2_token_loops", None)
    if (
        initial_group_size is None
        or max_k <= 1
        or getattr(cache.engine, "sweep2_early_stop_eps", 0.0) <= 0.0
        or not isinstance(initial_counts, torch.Tensor)
        or initial_counts.ndim != 1
        or initial_counts.device != init_logits.device
        or initial_counts.dtype not in (torch.int32, torch.int64)
        or initial_counts.numel() * initial_group_size != bsz
    ):
        initial_counts = None
    elif initial_group_size > 1:
        initial_counts = initial_counts.repeat_interleave(initial_group_size, dim=0)
    captures = 0
    capture_seconds = 0.0
    graph_replays = 0
    num_all_k2_steps = 0
    graph_skipped_k4 = 0
    sweeps = getattr(cache, "sweeps", None)
    for step_idx in range(wave_budget):
        if sampled is not None:
            if compact_interval > 0 and step_idx % compact_interval == 0:
                keep = [local for local, orig in enumerate(active) if not done[orig]]
                if len(keep) <= len(active) // 2:
                    if graph is not None:
                        # Save the actual K=3 exits before releasing all private pools.
                        graph_skipped_k4 += getattr(graph, "graph_skipped_k4", 0)
                        graph = None
                        graph_input = None
                        graph_logits = None
                        sweeps.step_token_loops = None
                    indices = torch.tensor(keep, dtype=torch.long, device=cache.device)
                    cache.select(indices)
                    sampled = sampled.index_select(0, indices)
                    active = [active[local] for local in keep]

            remaining = wave_budget - step_idx
            if (
                graph is None and use_cuda_graph and cache.device.type == "cuda"
                and remaining >= 64 and cache.sweeps._maximum_length + remaining <= cache.sweeps.capacity
            ):
                started = time.monotonic()
                graph_input = sampled.clone()
                graph, graph_logits = capture_cached_step(cache, graph_input)
                capture_seconds += time.monotonic() - started
                captures += 1
            if graph is None:
                logits = cache.step(sampled)
            else:
                graph_input.copy_(sampled)
                graph.replay()
                graph_replays += 1
                cache.sweeps._maximum_length += 1
                logits = graph_logits

        # Fixed evaluation consumes tokens and stopping events only. Skip the
        # full-vocabulary entropy reduction and log q gather after the same draw.
        sample = sample_tokens_with_logprobs(
            logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            compute_logprobs=compute_logprobs,
            return_entropy=collect_sampling_stats,
            return_sampling_logprobs=collect_sampling_stats,
        )
        sampled = sample[0]
        # The host needs stop decisions immediately for continuation snapshots. Transfer
        # all slots once. All native token IDs fit exactly in a float32 mantissa.
        columns = list(sample)
        counts = getattr(sweeps, "step_token_loops", None) if step_idx else initial_counts
        if counts is not None:
            columns.append(counts)
        rows = torch.stack(columns, dim=1).tolist()
        all_k2 = graph is not None and counts is not None
        for local, orig in enumerate(active):
            # Completed slots still participate in the graph until compaction.
            row = rows[local]
            if all_k2 and row[-1] != 2:
                all_k2 = False
            if done[orig]:
                continue
            token = int(row[0])
            ids[orig].append(token)
            policy_lps[orig].append(row[1])
            if collect_sampling_stats:
                entropies[orig] += row[2]
                sampling_lps[orig].append(row[3])
            else:
                sampling_lps[orig].append(0.0)
            loop_sums[orig] += row[-1] if counts is not None else (max_k if step_idx else initial_k)
            hit_stop = token in stops[orig]
            if hit_stop and token not in stop_ids and tok is not None:
                hit_stop = is_chatml_tool_close(tok.decode(ids[orig], skip_special_tokens=True))
            checker = checkers[orig]
            if not hit_stop and checker is not None:
                trigger, check_fn = checker
                if token not in pieces:
                    pieces[token] = tok.decode([token], skip_special_tokens=True)
                if not trigger or trigger in pieces[token]:
                    hit_stop = check_fn(ids[orig])
            if hit_stop or len(ids[orig]) >= ep_budgets[orig]:
                done[orig] = True
                truncated[orig] = not hit_stop
                if capture_snapshots and (snapshot_mask is None or snapshot_mask[orig]):
                    snapshots[orig] = cache.snapshot_slot(local)
        if all_k2:
            num_all_k2_steps += 1
        del logits, columns, counts
        if all(done):
            break

    if graph is not None:
        graph_skipped_k4 += getattr(graph, "graph_skipped_k4", 0)
        sweeps.step_token_loops = None
    if telemetry_out is not None:
        telemetry_out["entropies"] = [total / len(seq) for total, seq in zip(entropies, ids, strict=True)]
        telemetry_out["truncated"] = truncated
        telemetry_out["loop_sums"] = loop_sums
        telemetry_out["graph_captures"] = captures
        telemetry_out["graph_setup_s"] = capture_seconds
        telemetry_out["graph_replays"] = graph_replays
        telemetry_out["num_all_k2_steps"] = num_all_k2_steps
        tail_enabled = max_k > 2 and getattr(sweeps, "adaptive_graph_stop", False)
        telemetry_out["graph_skipped_tails"] = num_all_k2_steps if tail_enabled else 0
        telemetry_out["graph_skipped_k4"] = graph_skipped_k4
    mean_loops = sum(loop_sums) / sum(map(len, ids))
    return ids, policy_lps, sampling_lps, snapshots, mean_loops


def max_prompt_tokens(max_episode_tokens: int, max_turn_tokens: int) -> int:
    """Budget for an intact prompt with room for a full first assistant turn."""
    if max_turn_tokens < 1 or max_episode_tokens <= max_turn_tokens:
        raise ValueError("require max_episode_tokens > max_turn_tokens >= 1")
    return max_episode_tokens - max_turn_tokens


def _is_compact_git_workspace(task: dict[str, Any]) -> bool:
    """Use only the public starter module. Multi-module edits keep the full cap."""
    payload = task.get("verifier_payload")
    if task.get("split") != "train" or not isinstance(payload, dict):
        return False
    files = payload.get("starter_files")
    if not isinstance(files, dict) or len(files) != 1:
        return False
    code = files.get("solution.py")
    if not isinstance(code, str) or len(code) > _COMPACT_GIT_BYTES or not code.strip():
        return False
    # Reject binary controls and unpaired surrogates before encoding UTF-8.
    if any(not char.isprintable() and char not in "\r\n\t" for char in code):
        return False
    return len(code.encode("utf-8")) <= _COMPACT_GIT_BYTES


def task_turn_tokens(task: dict[str, Any], ceiling: int, policy: str = "task") -> int:
    """Choose one cap per prompt group from task metadata, before sampling any answers."""
    if policy == "fixed":
        return ceiling
    if policy not in TURN_BUDGET_POLICIES:
        raise ValueError(f"unknown turn budget policy: {policy!r}")
    track = classify_rl_task_track(task)
    source = task.get("source_kind")
    tier = task.get("difficulty_tier")
    # A missing tier is not evidence of a short task. Preserve the ordinary
    # 2K budget for unfamiliar data, and honor a smaller caller-set ceiling.
    limit = 2048
    if track == "agentic_ood_harness" or source == "arithmetic_v2":
        limit = 512
    elif source in ("derived_quantitative", "derived_science", "derived_graph"):
        limit = 1024
    elif track == "swe_workspace":
        if source == "upstream_git_fix":
            if policy == "task-v2" and _is_compact_git_workspace(task):
                limit = 1024
        elif tier in (1, 2):
            limit = 1024
    elif track == "code_algo":
        if tier == 1:
            limit = 1024
    elif track in ("math_tir", "stem_logic_long", "lean4_formal"):
        if tier == 1 and track != "lean4_formal":
            limit = 512
        elif tier in (1, 2):
            limit = 1024
        elif tier == 4:
            limit = 4096
    return min(ceiling, limit)


def _build_ood_turn_stop_checker(
    tok: Any,
    harness: HarnessSpec | None,
) -> tuple[str, Any] | None:
    """Stop on a complete action in the active protocol, including on the last turn."""
    if harness is None:
        return None
    if harness.protocol == "json_function":
        trig = "}"
    elif harness.protocol == "fenced_directive":
        trig = "`"
    elif harness.protocol == "xml_tag":
        trig = ">"
    else:
        return None

    def _check(token_ids: list[int]) -> bool:
        txt = tok.decode(token_ids, skip_special_tokens=True).strip()
        if not txt:
            return False
        act = parse_harness_action(txt, harness)
        return act.kind != "invalid" or bool(act.raw_tool_name)

    return trig, _check


def _wait_for_wave_jobs(jobs: list[Future[Any]]) -> None:
    """Propagate a worker failure promptly so the wave can cancel queued jobs."""
    done, pending = wait(jobs, return_when=FIRST_EXCEPTION)
    if pending:
        for job in done:
            job.result()


def _recovery_events(session: EpisodeEnvSession, statuses: list[str]) -> dict[str, Any]:
    """Summarize ordered tool events after grading. Read-only successes cannot qualify as repairs."""
    if session.python_results:
        failed = retried = recovered = False
        for result in session.python_results:
            if result is None:
                continue
            retried |= failed
            if result in ("single_value", "other_output"):
                recovered |= failed
            else:
                failed = True
        match = session.compare_python_final_value()
        return {
            "python_results": session.python_results,
            "python_final_value_comparable": match is not None,
            "python_final_value_match": match is True,
            "python_failed": failed,
            "python_retried": retried,
            "python_retry_succeeded": recovered,
            "python_retry_answer_match": recovered and match is True,
        }

    if session.swe_module_changes:
        edited = failed = passed = edited_after_pass = False
        reedited = retested = recovered = False
        for action, status, changes in zip(session.swe_actions, statuses, session.swe_module_changes, strict=True):
            if changes:
                edited = True
                edited_after_pass |= passed
                reedited |= failed
            if action == "run_tests" and edited and status in ("ok", "error"):
                failed |= status == "error"
                passed |= status == "ok"
                retested |= reedited
                recovered |= reedited and status == "ok"
        return {
            "swe_edit_errors": session.swe_edit_errors,
            "swe_module_changes": session.swe_module_changes,
            "swe_modules_changed": session.swe_modules_changed,
            "swe_multiple_modules_changed": session.swe_modules_changed >= 2,
            "swe_edited_after_public_pass": edited_after_pass,
            "swe_failed_after_edit": failed,
            "swe_reedited_after_failure": reedited,
            "swe_retested_after_failure": retested,
            "swe_retest_passed": recovered,
        }
    return {}


def rollout_multiplexed_wave(
    engine: OmniLanguageEngine,
    tok: Any,
    tasks: list[dict[str, Any]],
    resources: SharedRLToolResources,
    *,
    group_size: int,
    max_turns: int,
    max_turn_tokens: int,
    max_episode_tokens: int,
    temperature: float,
    top_p: float,
    eos_ids: frozenset[int],
    dev: torch.device,
    top_k: int | None = 128,
    compute_decode_logprobs: bool = True,
    collect_sampling_stats: bool = True,
    sandbox_timeout: float = 3.0,
    partial_test_scale: float = 0.0,
    loop_efficiency_bonus: float = 0.0,
    seed: int = 0,
    prompt_ids: list[list[int]] | None = None,
    turn_token_limits: list[int] | None = None,
    max_truncation_retries: int = DEFAULT_MAX_TRUNCATION_RETRIES,
    adaptive_graph_stop: bool = False,
    adaptive_graph_stop_k3: bool = False,
    overlap_grading: bool = False,
    timing: dict[str, float] | None = None,
) -> list[list[dict[str, Any]]]:
    """Run ``len(tasks) * group_size`` multi-turn rollouts concurrently in ONE GPU wave."""
    if float(partial_test_scale) != 0.0 or float(loop_efficiency_bonus) != 0.0:
        raise ValueError(
            "RL v3 enforces strictly binary {0.0, 1.0} outcome-only rewards: "
            "partial_test_scale and loop_efficiency_bonus must be 0.0"
        )
    if prompt_ids is not None and len(prompt_ids) != len(tasks):
        raise ValueError("prompt_ids must contain one token sequence per task")
    if not tasks:
        return []
    n_tasks = len(tasks)
    total_eps = n_tasks * int(group_size)
    if turn_token_limits is None:
        turn_token_limits = [max_turn_tokens] * n_tasks
    if len(turn_token_limits) != n_tasks or any(
        type(cap) is not int or not 1 <= cap <= max_turn_tokens for cap in turn_token_limits
    ):
        raise ValueError("expected one turn limit in 1..max_turn_tokens per task")
    prompts = prompt_ids if prompt_ids is not None else [build_track_prompt_ids(tok, task) for task in tasks]
    for i, ids in enumerate(prompts):
        limit = max_prompt_tokens(max_episode_tokens, turn_token_limits[i])
        if not ids or len(ids) > limit:
            raise ValueError(f"prompt {i} has {len(ids)} tokens, expected 1..{limit} for an intact rollout")

    sessions: list[EpisodeEnvSession] = []
    seqs: list[list[int]] = []
    masks: list[list[bool]] = []
    behavior_lps: list[list[float]] = [[] for _ in range(total_eps)]
    sampling_lps: list[list[float]] = [[] for _ in range(total_eps)]
    turn_tok_counts: list[list[int]] = [[] for _ in range(total_eps)]
    turn_tool_status: list[list[str]] = [[] for _ in range(total_eps)]
    turn_truncated: list[list[bool]] = [[] for _ in range(total_eps)]
    budget_exhausted = [False] * total_eps
    # One episode may recover from a cut and later reach a different limit.
    limit_hits = [dict.fromkeys(BUDGET_HIT_FIELDS, False) for _ in range(total_eps)]
    ep_loop_sums: list[float] = [0.0 for _ in range(total_eps)]
    ep_ent_sums: list[float] = [0.0 for _ in range(total_eps)]

    # Dispatch only from the rollout thread. A verifier never waits on the
    # shared tool pool, even when only one worker is available.
    futures: list[tuple[int, int, int, Future[Any]]] = []
    stateless_tracks = {"math_tir", "code_algo", "lean4_formal", "stem_logic_long"}
    unique_scores: dict[int | tuple[Any, ...], Future[float]] = {}
    score_futs: dict[int, Future[float]] = {}

    def submit_score(i: int, *, early: bool) -> None:
        sess = sessions[i]
        t_idx = i // group_size
        # Stateful sessions use their own episode index and run at the tail.
        key: int | tuple[Any, ...] = i
        if sess.track in stateless_tracks and not sess.workspace_edited:
            key = (
                t_idx,
                sess.final_answer_text,
                tuple(sess.final_answer_token_ids),
                bool(sess.cot_leaked),
                bool(sess.ended_on_tool_call),
                bool(sess.truncated),
                bool(sess.had_repetition_collapse),
            )
        elif early:
            return
        if key not in unique_scores:
            unique_scores[key] = resources.executor.submit(
                score_rl_v3_episode,
                tasks[t_idx],
                sess,
                mean_loops=(ep_loop_sums[i] / float(max(1, len(behavior_lps[i])))),
                max_loops=max_k,
                partial_test_scale=partial_test_scale,
                loop_efficiency_bonus=loop_efficiency_bonus,
            )
        score_futs[i] = unique_scores[key]

    prev_ckpt = bool(getattr(engine, "gradient_checkpointing", True))
    engine.gradient_checkpointing = False
    try:
        for t_idx, (task, p_ids) in enumerate(zip(tasks, prompts)):
            for g_i in range(group_size):
                sessions.append(
                    EpisodeEnvSession(
                        task=task,
                        resources=resources,
                        rollout_seed=seed + t_idx * 97 + g_i,
                        sandbox_timeout=sandbox_timeout,
                        max_truncation_retries=max_truncation_retries,
                    )
                )
                seqs.append(list(p_ids))
                masks.append([False] * len(p_ids))

        engine.eval()
        max_k = int(getattr(engine, "sweep2_num_loops", 4))
        tool_end_id: int | None = None
        im_end_tok_id: int | None = None
        if hasattr(tok, "convert_tokens_to_ids"):
            raw_te = tok.convert_tokens_to_ids("</tool_call>")
            if isinstance(raw_te, int) and raw_te >= 0:
                tool_end_id = raw_te
            raw_ie = tok.convert_tokens_to_ids("<|im_end|>")
            if isinstance(raw_ie, int) and raw_ie >= 0:
                im_end_tok_id = raw_ie
        tool_stop_ids = eos_ids | ({tool_end_id} if tool_end_id is not None else set())

        # Prefill adds the longest prompt to this reservation. A completed row can
        # keep stepping until the other rows finish the current batched turn.
        cache_extra = max_episode_tokens + max(turn_token_limits) - max(map(len, prompts))
        cache = EngineDecodeCache(
            engine,
            max_new_tokens=cache_extra,
            fused_norms=True,
            packed_kv_projection=True,
            adaptive_graph_stop=adaptive_graph_stop,
            adaptive_graph_stop_k3=adaptive_graph_stop_k3,
        )
        turn_init_logits = cache.prefill_grouped(prompts, group_size)
        live_indices = list(range(total_eps))

        for turn_idx in range(max(1, int(max_turns))):
            if not live_indices:
                break
            is_final_turn = turn_idx >= (max_turns - 1) or all(
                sessions[i].task.get("direct_answer") for i in live_indices
            )
            ep_budgets = [
                min(turn_token_limits[i // group_size], max_episode_tokens - len(seqs[i]))
                for i in live_indices
            ]
            slot_stops = None
            if tool_end_id is not None:
                # An OOD payload can contain a literal closing tag inside code or JSON.
                slot_stops = [
                    eos_ids if sessions[i].task.get("direct_answer") or sessions[i].track == "agentic_ood_harness"
                    else tool_stop_ids
                    for i in live_indices
                ]
            slot_checkers: list[tuple[str, Any] | None] | None = None
            if any(sessions[i].track == "agentic_ood_harness" for i in live_indices):
                slot_checkers = [
                    _build_ood_turn_stop_checker(tok, sessions[i].harness)
                    if sessions[i].track == "agentic_ood_harness"
                    else None
                    for i in live_indices
                ]
            turn_tel: dict[str, Any] = {}
            started = time.monotonic()
            gen_ids_list, gen_lps_list, gen_sampling_lps, snaps, turn_mean_loops = _decode_batched_turn(
                cache,
                turn_init_logits,
                ep_budgets=ep_budgets,
                stop_ids=eos_ids,
                per_slot_stop_ids=slot_stops,
                per_slot_stop_checkers=slot_checkers,
                tok=tok,
                temperature=temperature,
                top_p=top_p,
                capture_snapshots=not is_final_turn,
                # A direct answer ends the session even in a wave with tool-enabled peers.
                snapshot_mask=[not sessions[i].task.get("direct_answer") for i in live_indices],
                top_k=top_k,
                compute_logprobs=compute_decode_logprobs,
                collect_sampling_stats=collect_sampling_stats,
                telemetry_out=turn_tel,
                initial_group_size=group_size if turn_idx == 0 else 1,
            )
            turn_init_logits = None
            if timing is not None:
                timing["decode_s"] = timing.get("decode_s", 0.0) + time.monotonic() - started
                for key in (
                    "graph_setup_s", "graph_captures", "graph_replays", "num_all_k2_steps", "graph_skipped_tails",
                    "graph_skipped_k4",
                ):
                    timing[key] = timing.get(key, 0) + turn_tel.get(key, 0)
                # A batched turn lasts as long as its slowest row. The gap to
                # the second-longest row is spent decoding one live episode.
                sizes = sorted(map(len, gen_ids_list))
                timing["decode_steps"] = timing.get("decode_steps", 0) + sizes[-1]
                tail = sizes[-1] - (sizes[-2] if len(sizes) > 1 else 0)
                timing["single_lane_steps"] = timing.get("single_lane_steps", 0) + tail
            turn_ents = list(turn_tel.get("entropies") or [])
            turn_truncs = list(turn_tel.get("truncated") or [])
            turn_loops = turn_tel.get("loop_sums")

            futures.clear()
            for local_i, ep_i in enumerate(live_indices):
                g_ids = gen_ids_list[local_i]
                g_lps = gen_lps_list[local_i]
                seqs[ep_i].extend(g_ids)
                masks[ep_i].extend([True] * len(g_ids))
                behavior_lps[ep_i].extend(g_lps)
                sampling_lps[ep_i].extend(gen_sampling_lps[local_i])
                turn_tok_counts[ep_i].append(len(g_ids))
                turn_truncated[ep_i].append(bool(turn_truncs[local_i]))
                if turn_truncs[local_i]:
                    if ep_budgets[local_i] < turn_token_limits[ep_i // group_size]:
                        limit_hits[ep_i]["context_limit_hit"] = True
                    else:
                        limit_hits[ep_i]["turn_token_limit_hit"] = True
                ep_loop_sums[ep_i] += turn_loops[local_i] if turn_loops else turn_mean_loops * len(g_ids)
                if local_i < len(turn_ents):
                    ep_ent_sums[ep_i] += float(turn_ents[local_i]) * float(len(g_ids))
                turn_txt = tok.decode(g_ids, skip_special_tokens=True).strip()
                can_retry_trunc = (
                    (not is_final_turn)
                    and (not bool(sessions[ep_i].task.get("direct_answer")))
                    and (len(seqs[ep_i]) + 256 < int(max_episode_tokens))
                )
                calls_before = sessions[ep_i].tool_calls_count
                fut = resources.executor.submit(
                    sessions[ep_i].step_turn,
                    turn_txt,
                    g_ids,
                    is_final_allowed_turn=is_final_turn,
                    truncated=turn_truncs[local_i],
                    allow_truncation_retry=can_retry_trunc,
                )
                futures.append((local_i, ep_i, calls_before, fut))

            started = time.monotonic()
            _wait_for_wave_jobs([f for _, _, _, f in futures])
            if timing is not None:
                timing["tool_wait_s"] = timing.get("tool_wait_s", 0.0) + time.monotonic() - started

            cont_snaps: list[_EpisodeCacheSnapshot] = []
            obs_chunks: list[list[int]] = []
            next_live: list[int] = []
            finished_answers: list[int] = []
            snap = None
            for local_i, ep_i, calls_before, fut in futures:
                outcome = fut.result()
                # A truncation retry is a synthetic error observation, not a dispatched call.
                status = "none"
                if sessions[ep_i].tool_calls_count > calls_before:
                    status = "error" if outcome.had_error else "ok"
                elif outcome.is_tool_call and not turn_truncs[local_i]:
                    status = "rejected"
                    if turn_idx + 1 >= max_turns and not sessions[ep_i].task.get("direct_answer"):
                        budget_exhausted[ep_i] = True
                        limit_hits[ep_i]["turn_count_limit_hit"] = True
                turn_tool_status[ep_i].append(status)
                if is_final_turn or outcome.done:
                    if (
                        overlap_grading and outcome.done
                        and not outcome.is_tool_call and not sessions[ep_i].ended_on_tool_call
                    ):
                        finished_answers.append(ep_i)
                    continue
                snap = snaps[local_i]
                if snap is None:
                    continue
                obs_text = outcome.rollout_observation
                last_gen_id = seqs[ep_i][-1] if seqs[ep_i] else -1
                close_asst = "" if (im_end_tok_id is not None and last_gen_id == im_end_tok_id) else "<|im_end|>"
                obs_block = f"{close_asst}\n<|im_start|>tool\n{obs_text}<|im_end|>\n<|im_start|>assistant\n"
                obs_ids = list(tok.encode(obs_block, add_special_tokens=False))
                if not obs_ids or len(seqs[ep_i]) + len(obs_ids) + 16 >= max_episode_tokens:
                    sessions[ep_i].ended_on_tool_call = True
                    budget_exhausted[ep_i] = bool(obs_ids)
                    limit_hits[ep_i]["context_limit_hit"] = bool(obs_ids)
                    continue
                seqs[ep_i].extend(obs_ids)
                masks[ep_i].extend([False] * len(obs_ids))
                delta_ids = seqs[ep_i][snap.src_len :]
                if not delta_ids:
                    continue
                cont_snaps.append(snap)
                obs_chunks.append(delta_ids)
                next_live.append(ep_i)

            # Drop finished slots before stacking the continuing rows. The
            # restored cache owns its tensors, so no snapshots need to survive.
            del snaps, snap
            if not next_live:
                break
            for ep_i in finished_answers:
                submit_score(ep_i, early=True)
            cache.restore_snapshots(cont_snaps)
            del cont_snaps
            turn_init_logits = cache.append_tokens(obs_chunks)
            live_indices = next_live

        del cache
        # Sample before tail submissions so single-turn waves report zero overlap.
        if timing is not None:
            timing["verifiers_submitted_early"] = timing.get("verifiers_submitted_early", 0) + len(unique_scores)
            completed = sum(f.done() for f in unique_scores.values())
            timing["verifiers_done_before_tail"] = timing.get("verifiers_done_before_tail", 0) + completed
        for i in range(total_eps):
            if i not in score_futs:
                submit_score(i, early=False)
        started = time.monotonic()
        _wait_for_wave_jobs(list(unique_scores.values()))
        if timing is not None:
            timing["verifier_wait_s"] = timing.get("verifier_wait_s", 0.0) + time.monotonic() - started

        grouped_out: list[list[dict[str, Any]]] = [[] for _ in range(n_tasks)]
        for i in range(total_eps):
            sess = sessions[i]
            mean_k = ep_loop_sums[i] / float(max(1, len(behavior_lps[i])))
            mean_ent = ep_ent_sums[i] / float(max(1, len(behavior_lps[i])))
            rew_val = float(score_futs[i].result())
            if rew_val not in (0.0, 1.0):
                raise RuntimeError(f"non-binary RL v3 episode reward emitted: {rew_val!r}")
            grouped_out[i // group_size].append(
                {
                    "input_ids": seqs[i],
                    "target_mask": masks[i],
                    "behavior_logprobs": behavior_lps[i],
                    "sampling_logprobs": sampling_lps[i],
                    "has_rollout_logprobs": bool(compute_decode_logprobs),
                    "turn_token_counts": turn_tok_counts[i],
                    "turn_token_limit": turn_token_limits[i // group_size],
                    "turn_tool_status": turn_tool_status[i],
                    "turn_truncated": turn_truncated[i],
                    "budget_exhausted": budget_exhausted[i],
                    **limit_hits[i],
                    "prompt_tokens": len(prompts[i // group_size]),
                    "context_tokens": len(seqs[i]),
                    "swe_actions": sess.swe_actions,
                    "workspace_edited": sess.swe_edited,
                    "tested_after_edit": sess.tested_after_edit,
                    "public_pass_after_edit": sess.public_pass_after_edit,
                    "first_public_pass_after_edit": getattr(sess, "first_public_pass_after_edit", False),
                    "python_called": getattr(sess, "python_called", False),
                    "python_succeeded": getattr(sess, "python_succeeded", False),
                    "python_answer_match": getattr(sess, "python_answer_match", False),
                    **_recovery_events(sess, turn_tool_status[i]),
                    "turn_had_error": list(sess.turn_had_error),
                    "reward": rew_val,
                    "turns": int(sess.turns_used),
                    "tool_calls": int(sess.tool_calls_count),
                    "had_error": bool(sess.had_execution_error),
                    "protocol_errors": int(sess.protocol_errors),
                    "ended_on_tool_call": bool(sess.ended_on_tool_call),
                    "cot_leaked": bool(sess.cot_leaked),
                    "mean_loops": float(mean_k),
                    "rollout_entropy": float(mean_ent),
                    "truncated": bool(sess.truncated),
                    "final_answer_text": sess.final_answer_text[:512],
                    "track": sess.track,
                }
            )
        return grouped_out
    except BaseException:
        # A partially submitted turn or a later decode failure can leave workers
        # using these sessions. Only running jobs need to drain after cancellation.
        submitted = list(unique_scores.values())
        submitted.extend(f for _, _, _, f in futures)
        wait([job for job in submitted if not job.cancel()])
        raise
    finally:
        engine.gradient_checkpointing = prev_ckpt
        for sess in sessions:
            sess.close()


def rollout_group_batched(
    engine: OmniLanguageEngine,
    tok: Any,
    task: dict[str, Any],
    resources: SharedRLToolResources,
    *,
    group_size: int,
    max_turns: int,
    max_turn_tokens: int,
    max_episode_tokens: int,
    temperature: float,
    top_p: float,
    eos_ids: frozenset[int],
    dev: torch.device,
    top_k: int | None = 128,
    compute_decode_logprobs: bool = True,
    sandbox_timeout: float = 3.0,
    partial_test_scale: float = 0.0,
    loop_efficiency_bonus: float = 0.0,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Run ``group_size`` parallel multi-turn rollouts for one task (wraps ``rollout_multiplexed_wave``)."""
    return rollout_multiplexed_wave(
        engine,
        tok,
        [task],
        resources,
        group_size=group_size,
        max_turns=max_turns,
        max_turn_tokens=max_turn_tokens,
        max_episode_tokens=max_episode_tokens,
        temperature=temperature,
        top_p=top_p,
        eos_ids=eos_ids,
        dev=dev,
        top_k=top_k,
        compute_decode_logprobs=compute_decode_logprobs,
        sandbox_timeout=sandbox_timeout,
        partial_test_scale=partial_test_scale,
        loop_efficiency_bonus=loop_efficiency_bonus,
        seed=seed,
    )[0]

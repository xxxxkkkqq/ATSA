# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Batched incremental multi-turn rollout & 414-tensor engine setup for Stage 4 RL v3.

Fixes four major bottlenecks and silent bugs in the legacy RL trainer:
  1. ``load_and_configure_rl_v3_engine`` inspects checkpoint tensors BEFORE loading,
     automatically enabling ``memory.rms_gate``, ``sweep2_moe``, ``loop_step_conditioning``,
     ``loop_refinement``, and ``loop_specialization``, tying ``lm_head``, validating zero
     unexpected/dropped tensors, and calling ``promote_precision_gates_fp32()``.
  2. ``configure_rl_v3_optimizer`` excludes ``.expert_bias`` from AdamW, enforces Pillar-4
     parameter isolation (freezing ``embed_tokens`` by default), disables ``bf16_stochastic_round``,
     and zeroes weight decay on 1D / FP32 / loop / memory parameters.
  3. ``EngineDecodeCache`` + ``rollout_group_batched`` prefill each task prompt ONCE and
     ``repeat_interleave(group_size)``, decode all ``G`` rollouts in parallel, execute tools
     concurrently in ``SharedRLToolResources.executor``, and append observations incrementally
     via ``append_tokens`` (O(T) instead of quadratic re-prefill).
  4. Native per-token ``Adaptive-K`` (``K_max=4, eps=0.025, bptt_loops=4``) during both
     rollout and policy updates, recording per-episode ``mean_loops`` telemetry.
"""

from __future__ import annotations

from concurrent.futures import Future, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from src import runtime_config as runtime
from src.core.blocks import VOCAB, _use_extended_triton
from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS, OmniLanguageEngine
from src.omni_optimizer import bind_adamw8bit
from src.omni_source_decode import SourceDecodeCache
from src.omni_sweep_decode import SweepDecodeCache
from src.omni_triton_kernels import triton_ce_logprobs
from src.rl_v3.envs import (
    EpisodeEnvSession,
    SharedRLToolResources,
    build_track_prompt_ids,
)
from src.rl_v3.objectives import score_rl_v3_episode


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
    engine.core.lm_head.weight = engine.core.embed_tokens.weight

    missing, unexpected = engine.load_state_dict(lang_state, strict=False)
    missing_real = [m for m in missing if m != "core.lm_head.weight"]
    if unexpected or missing_real:
        raise RuntimeError(
            f"RL v3 engine checkpoint mismatch on {st_path}: "
            f"missing={missing_real}, unexpected={unexpected}"
        )
    engine.core.lm_head.weight = engine.core.embed_tokens.weight

    promoted_elems = engine.promote_precision_gates_fp32()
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
            AdamW8bit(param_groups, bf16_stochastic_round=False)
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
) -> tuple[torch.Tensor, ...]:
    """Fast top-k/nucleus sampling returning `[B]` token IDs, exact policy log-probs `[B]`, and optional entropy `[B]`.

    Uses ``torch.topk(logits, k=top_k)`` instead of sorting the full 248,320 vocabulary on
    every decode step, and computes exact untempered ``log pi(a | s) = logit[a] - logsumexp(logits)``
    via fused ``triton_ce_logprobs`` on CUDA BF16 without materializing a ``[B, V]`` FP32 buffer.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape [B, V], got {tuple(logits.shape)}")
    bsz, vocab = int(logits.shape[0]), int(logits.shape[1])
    entropy: torch.Tensor | None = None

    if temperature <= 1e-6:
        selected = logits.argmax(dim=-1, keepdim=True)
        if return_entropy:
            entropy = torch.zeros((bsz,), dtype=torch.float32, device=logits.device)
    else:
        use_topk = top_k is not None and 0 < int(top_k) < vocab and (top_p < 1.0 - 1e-6 or vocab > 1024)
        if use_topk:
            k_eff = min(int(top_k), vocab)
            top_vals, top_idx = torch.topk(logits, k=k_eff, dim=-1, sorted=True)
            scaled = top_vals.float() / float(temperature)
            scaled = scaled - scaled.max(dim=-1, keepdim=True).values
            probs = torch.softmax(scaled, dim=-1)
            if return_entropy:
                entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
            if 0.0 < top_p < 1.0 - 1e-6:
                cum_probs = torch.cumsum(probs, dim=-1)
                remove = (cum_probs - probs) > float(top_p)
                remove[..., 0] = False
                probs = probs.masked_fill(remove, 0.0)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            sampled_pos = torch.multinomial(probs, 1)
            selected = top_idx.gather(dim=-1, index=sampled_pos)
        else:
            scaled = logits.float() / float(temperature)
            scaled = scaled - scaled.max(dim=-1, keepdim=True).values
            probs = torch.softmax(scaled, dim=-1)
            if return_entropy:
                entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
            if 0.0 < top_p < 1.0 - 1e-6:
                sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = (cum_probs - sorted_probs) > float(top_p)
                remove[..., 0] = False
                sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                sampled_pos = torch.multinomial(sorted_probs, 1)
                selected = sorted_idx.gather(dim=-1, index=sampled_pos)
            else:
                selected = torch.multinomial(probs, 1)

    sel_flat = selected.squeeze(-1)
    if not compute_logprobs:
        zero_lp = torch.zeros((bsz,), dtype=torch.float32, device=logits.device)
        if return_entropy:
            assert entropy is not None
            return sel_flat, zero_lp, entropy
        return sel_flat, zero_lp

    use_triton_lp = (
        logits.is_cuda
        and logits.dtype == torch.bfloat16
        and vocab == VOCAB
        and _use_extended_triton(logits)
        and not torch.cuda.is_current_stream_capturing()
    )
    if use_triton_lp:
        policy_lp, _ = triton_ce_logprobs(logits, sel_flat)
    else:
        logits_f = logits.float()
        sel_logit = logits_f.gather(dim=-1, index=selected).squeeze(-1)
        lse = torch.logsumexp(logits_f, dim=-1)
        policy_lp = sel_logit - lse
    if return_entropy:
        assert entropy is not None
        return sel_flat, policy_lp, entropy
    return sel_flat, policy_lp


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
    ) -> None:
        self.engine = engine
        self.source = SourceDecodeCache(engine, fused_norms=fused_norms)
        self.sweeps = SweepDecodeCache(
            engine,
            max_new_tokens=max_new_tokens,
            fused_norms=fused_norms,
            packed_kv_projection=packed_kv_projection,
        )
        self.device = engine.core.embed_tokens.weight.device

    def _head(self, hidden: torch.Tensor) -> torch.Tensor:
        w = self.engine.core.embed_tokens.weight
        if hidden.dtype != w.dtype:
            hidden = hidden.to(dtype=w.dtype)
        return F.linear(hidden, w)

    @torch.no_grad()
    def prefill_grouped(self, prompts: list[list[int]], group_size: int) -> torch.Tensor:
        ev = self.source.prefill(prompts)
        hidden = self.sweeps.prefill(ev, [len(p) for p in prompts])
        logits = self._head(hidden)
        if group_size > 1:
            self.source.repeat_interleave(group_size)
            self.sweeps.repeat_interleave(group_size)
            logits = logits.repeat_interleave(group_size, dim=0)
        return logits

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        ev = self.source.step(token_ids)
        hidden = self.sweeps.step(ev)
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


@torch.no_grad()
def _decode_batched_turn(
    cache: EngineDecodeCache,
    init_logits: torch.Tensor,
    *,
    ep_budgets: list[int],
    stop_ids: frozenset[int],
    temperature: float,
    top_p: float,
    capture_snapshots: bool,
    top_k: int | None = 128,
    compute_logprobs: bool = True,
    compact_interval: int = 16,
    telemetry_out: dict[str, Any] | None = None,
) -> tuple[list[list[int]], list[list[float]], list[_EpisodeCacheSnapshot | None], float]:
    """Decode one assistant turn across active rollouts with fast top-k sampling, entropy & Adaptive-K tracking."""
    bsz = int(init_logits.shape[0])
    if bsz == 0 or not ep_budgets:
        if telemetry_out is not None:
            telemetry_out["entropies"] = []
            telemetry_out["truncated"] = []
        return [], [], [], float(getattr(cache.engine, "sweep2_num_loops", 1))
    wave_budget = max(ep_budgets)
    if wave_budget < 1:
        if telemetry_out is not None:
            telemetry_out["entropies"] = [0.0] * bsz
            telemetry_out["truncated"] = [False] * bsz
        return [[] for _ in range(bsz)], [[] for _ in range(bsz)], [None] * bsz, 1.0

    dev = cache.device
    stop_t = (
        torch.tensor(sorted(stop_ids), dtype=torch.long, device=dev)
        if stop_ids
        else torch.empty((0,), dtype=torch.long, device=dev)
    )
    budgets_t = torch.tensor(ep_budgets, dtype=torch.long, device=dev)
    tok_buf = torch.zeros((bsz, wave_budget), dtype=torch.long, device=dev)
    lp_buf = torch.zeros((bsz, wave_budget), dtype=torch.float32, device=dev)
    ent_sum = torch.zeros((bsz,), dtype=torch.float32, device=dev)
    hit_eos_any = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    gen_lens = torch.ones((bsz,), dtype=torch.long, device=dev)
    snapshots: list[_EpisodeCacheSnapshot | None] = [None] * bsz

    loop_sum = float(getattr(cache.engine, "last_sweep2_mean_token_loops", 0.0) or getattr(cache.engine, "sweep2_num_loops", 1))
    loop_steps = 1

    nxt_tok, nxt_lp, nxt_ent = sample_tokens_with_logprobs(
        init_logits,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        compute_logprobs=compute_logprobs,
        return_entropy=True,
    )
    tok_buf[:, 0] = nxt_tok
    lp_buf[:, 0] = nxt_lp
    ent_sum.add_(nxt_ent)
    step0_stop = torch.isin(nxt_tok, stop_t) if stop_t.numel() > 0 else torch.zeros_like(nxt_tok, dtype=torch.bool)
    hit_eos_any |= step0_stop
    done_active = step0_stop | (budgets_t <= 1)

    if bool(done_active.any().item()):
        if capture_snapshots:
            for slot in torch.nonzero(done_active, as_tuple=False).flatten().tolist():
                s_i = int(slot)
                snapshots[s_i] = cache.snapshot_slot(s_i)
        if wave_budget == 1 or bool(done_active.all().item()):
            t_list = tok_buf[:, :1].tolist()
            l_list = lp_buf[:, :1].tolist()
            if telemetry_out is not None:
                telemetry_out["entropies"] = [float(x) for x in ent_sum.tolist()]
                telemetry_out["truncated"] = [
                    (not bool(e)) and (int(b) <= 1)
                    for e, b in zip(hit_eos_any.tolist(), ep_budgets)
                ]
            return (
                [[row[0]] for row in t_list],
                [[float(row[0])] for row in l_list],
                snapshots,
                loop_sum / float(loop_steps),
            )

    active_orig = torch.arange(bsz, dtype=torch.long, device=dev)
    budgets_active = budgets_t.clone()
    cur_tok = nxt_tok

    for step_idx in range(1, wave_budget):
        if compact_interval > 0 and (step_idx % compact_interval == 0):
            alive_mask = ~done_active
            n_alive = int(alive_mask.sum().item())
            if n_alive == 0:
                break
            if n_alive <= int(active_orig.numel()) // 2:
                keep_local = torch.nonzero(alive_mask, as_tuple=False).squeeze(-1)
                cache.select(keep_local)
                active_orig = active_orig.index_select(0, keep_local)
                budgets_active = budgets_active.index_select(0, keep_local)
                cur_tok = cur_tok.index_select(0, keep_local)
                done_active = torch.zeros((n_alive,), dtype=torch.bool, device=dev)

        logits = cache.step(cur_tok)
        step_loops = float(
            getattr(cache.engine, "last_sweep2_mean_token_loops", 0.0)
            or getattr(cache.engine, "sweep2_num_loops", 1)
        )
        loop_sum += step_loops
        loop_steps += 1

        sampled, sampled_lp, sampled_ent = sample_tokens_with_logprobs(
            logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            compute_logprobs=compute_logprobs,
            return_entropy=True,
        )
        still_alive = ~done_active
        cur_tok = torch.where(still_alive, sampled, cur_tok)
        tok_buf[active_orig, step_idx] = torch.where(still_alive, sampled, 0)
        lp_buf[active_orig, step_idx] = torch.where(still_alive, sampled_lp, 0.0)
        ent_sum[active_orig] += torch.where(still_alive, sampled_ent, 0.0)
        gen_lens[active_orig] += still_alive.to(torch.long)

        hit_stop = torch.isin(sampled, stop_t) if stop_t.numel() > 0 else torch.zeros_like(sampled, dtype=torch.bool)
        hit_eos_any[active_orig] |= still_alive & hit_stop
        step_stop = hit_stop | ((step_idx + 1) >= budgets_active)
        if capture_snapshots:
            newly_done = still_alive & step_stop
            if bool(newly_done.any().item()):
                done_active = done_active | step_stop
                for local_slot in torch.nonzero(newly_done, as_tuple=False).flatten().tolist():
                    l_i = int(local_slot)
                    orig_i = int(active_orig[l_i].item())
                    snapshots[orig_i] = cache.snapshot_slot(l_i)
                if bool(done_active.all().item()):
                    break
        else:
            done_active = done_active | step_stop
            if compact_interval <= 0 or (step_idx % compact_interval == 0):
                if bool(done_active.all().item()):
                    break

    max_taken = int(gen_lens.max().item())
    tok_cpu = tok_buf[:, :max_taken].tolist()
    lp_cpu = lp_buf[:, :max_taken].tolist()
    lens_cpu = gen_lens.tolist()
    if telemetry_out is not None:
        mean_ents = (ent_sum / gen_lens.float().clamp_min(1.0)).tolist()
        eos_cpu = hit_eos_any.tolist()
        telemetry_out["entropies"] = [float(x) for x in mean_ents]
        telemetry_out["truncated"] = [
            (not bool(e)) and (int(ln) >= int(b))
            for e, ln, b in zip(eos_cpu, lens_cpu, ep_budgets)
        ]
    return (
        [tok_cpu[i][: lens_cpu[i]] for i in range(bsz)],
        [[float(x) for x in lp_cpu[i][: lens_cpu[i]]] for i in range(bsz)],
        snapshots,
        loop_sum / float(max(1, loop_steps)),
    )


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
    sandbox_timeout: float = 3.0,
    partial_test_scale: float = 0.0,
    loop_efficiency_bonus: float = 0.0,
    seed: int = 0,
) -> list[list[dict[str, Any]]]:
    """Run ``len(tasks) * group_size`` multi-turn rollouts concurrently in ONE GPU wave."""
    if float(partial_test_scale) != 0.0 or float(loop_efficiency_bonus) != 0.0:
        raise ValueError(
            "RL v3 enforces strictly binary {0.0, 1.0} outcome-only rewards: "
            "partial_test_scale and loop_efficiency_bonus must be 0.0"
        )
    if not tasks:
        return []
    n_tasks = len(tasks)
    total_eps = n_tasks * int(group_size)
    max_init_prompt = max(128, int(max_episode_tokens) - int(max_turn_tokens) - 64)

    prompts: list[list[int]] = []
    sessions: list[EpisodeEnvSession] = []
    seqs: list[list[int]] = []
    masks: list[list[bool]] = []
    for t_idx, task in enumerate(tasks):
        p_ids = build_track_prompt_ids(tok, task)
        if len(p_ids) > max_init_prompt:
            head_keep = min(256, max_init_prompt // 3)
            tail_keep = max_init_prompt - head_keep
            p_ids = p_ids[:head_keep] + p_ids[-tail_keep:]
        prompts.append(p_ids)
        for g_i in range(group_size):
            sessions.append(
                EpisodeEnvSession(
                    task=task,
                    resources=resources,
                    rollout_seed=seed + t_idx * 97 + g_i,
                    sandbox_timeout=sandbox_timeout,
                )
            )
            seqs.append(list(p_ids))
            masks.append([False] * len(p_ids))

    behavior_lps: list[list[float]] = [[] for _ in range(total_eps)]
    turn_tok_counts: list[list[int]] = [[] for _ in range(total_eps)]
    ep_loop_sums: list[float] = [0.0 for _ in range(total_eps)]
    ep_loop_turns: list[int] = [0 for _ in range(total_eps)]
    ep_ent_sums: list[float] = [0.0 for _ in range(total_eps)]
    ep_ent_toks: list[int] = [0 for _ in range(total_eps)]
    ep_truncated: list[bool] = [False for _ in range(total_eps)]

    prev_ckpt = bool(getattr(engine, "gradient_checkpointing", True))
    engine.gradient_checkpointing = False
    engine.eval()
    try:
        cache_extra = max(int(max_episode_tokens), int(max_turn_tokens) * int(max_turns) + 512)
        cache = EngineDecodeCache(
            engine,
            max_new_tokens=cache_extra,
            fused_norms=True,
            packed_kv_projection=True,
        )
        turn_init_logits = cache.prefill_grouped(prompts, group_size)
        live_indices = list(range(total_eps))

        for turn_idx in range(max(1, int(max_turns))):
            if not live_indices:
                break
            is_final_turn = turn_idx >= (max_turns - 1)
            ep_budgets = [
                min(int(max_turn_tokens), max(1, int(max_episode_tokens) - len(seqs[i])))
                for i in live_indices
            ]
            turn_tel: dict[str, Any] = {}
            gen_ids_list, gen_lps_list, snaps, turn_mean_loops = _decode_batched_turn(
                cache,
                turn_init_logits,
                ep_budgets=ep_budgets,
                stop_ids=eos_ids,
                temperature=temperature,
                top_p=top_p,
                capture_snapshots=not is_final_turn,
                top_k=top_k,
                compute_logprobs=compute_decode_logprobs,
                telemetry_out=turn_tel,
            )
            turn_ents = list(turn_tel.get("entropies") or [])
            turn_truncs = list(turn_tel.get("truncated") or [])

            futures: list[tuple[int, int, Future[Any]]] = []
            for local_i, ep_i in enumerate(live_indices):
                g_ids = gen_ids_list[local_i]
                g_lps = gen_lps_list[local_i]
                seqs[ep_i].extend(g_ids)
                masks[ep_i].extend([True] * len(g_ids))
                behavior_lps[ep_i].extend(g_lps)
                turn_tok_counts[ep_i].append(len(g_ids))
                ep_loop_sums[ep_i] += turn_mean_loops
                ep_loop_turns[ep_i] += 1
                if local_i < len(turn_ents):
                    ep_ent_sums[ep_i] += float(turn_ents[local_i]) * float(len(g_ids))
                    ep_ent_toks[ep_i] += len(g_ids)
                if local_i < len(turn_truncs) and bool(turn_truncs[local_i]):
                    ep_truncated[ep_i] = True
                turn_txt = tok.decode(g_ids, skip_special_tokens=True).strip()
                fut = resources.executor.submit(
                    sessions[ep_i].step_turn,
                    turn_txt,
                    g_ids,
                    is_final_allowed_turn=is_final_turn,
                )
                futures.append((local_i, ep_i, fut))

            wait([f for _, _, f in futures])

            if is_final_turn:
                break

            cont_snaps: list[_EpisodeCacheSnapshot] = []
            obs_chunks: list[list[int]] = []
            next_live: list[int] = []
            for local_i, ep_i, fut in futures:
                outcome = fut.result()
                if outcome.done:
                    continue
                snap = snaps[local_i]
                if snap is None:
                    continue
                obs_text = (outcome.observation_text or "").strip()[:3600]
                ended_with_eos = bool(seqs[ep_i] and seqs[ep_i][-1] in eos_ids)
                prefix_close = "" if ended_with_eos else "<|im_end|>"
                obs_block = f"{prefix_close}\n<|im_start|>tool\n{obs_text}<|im_end|>\n<|im_start|>assistant\n"
                obs_ids = list(tok.encode(obs_block, add_special_tokens=False))
                if not obs_ids or len(seqs[ep_i]) + len(obs_ids) + 16 >= max_episode_tokens:
                    sessions[ep_i].ended_on_tool_call = True
                    continue
                seqs[ep_i].extend(obs_ids)
                masks[ep_i].extend([False] * len(obs_ids))
                delta_ids = seqs[ep_i][snap.src_len :]
                if not delta_ids:
                    continue
                cont_snaps.append(snap)
                obs_chunks.append(delta_ids)
                next_live.append(ep_i)

            if not next_live:
                break
            cache.restore_snapshots(cont_snaps)
            turn_init_logits = cache.append_tokens(obs_chunks)
            live_indices = next_live

        max_k = int(getattr(engine, "sweep2_num_loops", 4))
        # Deduplicate identical stateless completions within a wave before dispatching verifiers
        stateless_tracks = {"math_tir", "code_algo", "lean4_formal", "stem_logic_long"}
        dedup_key_to_fut: dict[tuple[Any, ...], Future[Any]] = {}
        score_futs: list[Future[Any]] = []
        unique_futs: list[Future[Any]] = []
        for i in range(total_eps):
            t_idx = i // group_size
            sess = sessions[i]
            dedup_key: tuple[Any, ...] | None = None
            if sess.track in stateless_tracks and not sess.workspace_edited:
                dedup_key = (
                    t_idx,
                    sess.final_answer_text,
                    tuple(sess.final_answer_token_ids),
                    bool(sess.cot_leaked),
                    bool(sess.ended_on_tool_call),
                )
            if dedup_key is not None and dedup_key in dedup_key_to_fut:
                score_futs.append(dedup_key_to_fut[dedup_key])
                continue
            fut = resources.executor.submit(
                score_rl_v3_episode,
                tasks[t_idx],
                sess,
                mean_loops=(ep_loop_sums[i] / float(max(1, ep_loop_turns[i]))),
                max_loops=max_k,
                partial_test_scale=partial_test_scale,
                loop_efficiency_bonus=loop_efficiency_bonus,
            )
            score_futs.append(fut)
            unique_futs.append(fut)
            if dedup_key is not None:
                dedup_key_to_fut[dedup_key] = fut
        wait(unique_futs)

        grouped_out: list[list[dict[str, Any]]] = [[] for _ in range(n_tasks)]
        for i in range(total_eps):
            sess = sessions[i]
            mean_k = ep_loop_sums[i] / float(max(1, ep_loop_turns[i]))
            mean_ent = ep_ent_sums[i] / float(max(1, ep_ent_toks[i]))
            rew_val = float(score_futs[i].result())
            if rew_val not in (0.0, 1.0):
                raise RuntimeError(f"non-binary RL v3 episode reward emitted: {rew_val!r}")
            grouped_out[i // group_size].append(
                {
                    "input_ids": seqs[i],
                    "target_mask": masks[i],
                    "behavior_logprobs": behavior_lps[i],
                    "has_rollout_logprobs": bool(compute_decode_logprobs),
                    "turn_token_counts": turn_tok_counts[i],
                    "turn_potentials": list(sess.turn_potentials),
                    "turn_had_error": list(sess.turn_had_error),
                    "reward": rew_val,
                    "turns": int(sess.turns_used),
                    "tool_calls": int(sess.tool_calls_count),
                    "had_error": bool(sess.had_execution_error),
                    "protocol_errors": int(sess.protocol_errors),
                    "cot_leaked": bool(sess.cot_leaked),
                    "mean_loops": float(mean_k),
                    "rollout_entropy": float(mean_ent),
                    "truncated": bool(ep_truncated[i]),
                    "final_answer_text": sess.final_answer_text[:512],
                    "track": sess.track,
                }
            )
        return grouped_out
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

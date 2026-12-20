# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stage 4 Modular RL v3 Trainer (Strict {0,1} SAPO / Turn-GSPO + HMR/R3 + TIS/MIS + WARP + Adaptive-K).

Replaces the legacy monolithic single-tool RL script with a modular, multi-environment
post-training framework backed by ``src/rl_v3/``:
  1. **Stratified 6-Track Competence-Edge Curriculum** (``StratifiedCompetenceRLSampler``):
     Balances ``math_tir``, ``code_algo``, ``swe_workspace``, ``lean4_formal``,
     ``agentic_ood_harness``, and ``stem_logic_long`` with online ``e3``-style tier weighting
     (``4 * p * (1 - p)``) and dynamic parametric math variants.
  2. **Stateful Multi-Tool `/dev/shm` `bwrap` Sandboxes** (``EpisodeEnvSession``):
     Persistent per-episode `/workspace` with ``run_python``, ``search_knowledge`` (FTS5),
     ``check_lean4`` (interactive Lean 4 + Mathlib LSP compiler diagnostics + kernel axiom audit),
     SWE repo tools (``list_files``, ``read_file``, ``edit_file``, ``run_tests``), and OOD harnesses.
  3. **Strict `{0, 1}` SAPO / Calibrated Turn-GSPO + TIS/MIS + HMR/R3 + WARP Anchor KL**:
     Strictly binary ``{0.0, 1.0}`` outcome-only rewards (zero process shaping, zero positive
     advantage on failed episodes), Dr. GRPO unbiased RLOO + A-HPO sparse-regime damping,
     DAPO token-level weighting & batch-filling dynamic sampling, Training-Inference Mismatch
     (TIM) TIS/MIS guards, Adaptive-K Halting-Mask Replay (HMR) & MoE Routing Replay (R3),
     frozen ``.expert_bias``, conservative MoE router LR, and pinned-host ``HostWARPAnchorBuffer``.
  4. **Full 414-Tensor SFT v3 Compatibility, Default SM120 Acceleration & Micro-Batch Splitting**:
     Preserves all 6 SFT v3 loop-specialization tensors + FP32 gates + 28 multimodal bridge
     tensors, runs O(T) batched ``repeat_interleave(G)`` + ``append_tokens`` TITO rollouts with
     default-enabled extended Triton kernels and gradient-equivalent oversized-group splitting.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from safetensors.torch import load_file, save_file
import torch
from transformers import AutoTokenizer

from src.agentic_rl import DEFAULT_KNOWLEDGE_DB, AsyncMicroSandboxPool
from src.core.blocks import build_packed_metadata
from src.core.ce_loss import build_sweep2_schedule, sharded_tied_ce_loss
from src.cpt_streams import (
    SFTv3ReplayStream,
    ShardTokenStream,
    build_eos_isolated_pt_batch,
)
from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS, OmniLanguageEngine
from src.omni_source_decode import SourceDecodeCache
from src.omni_sweep_decode import SweepDecodeCache
from src.rl_v3.envs import SharedRLToolResources, parse_python_tool_call
from src.rl_v3.objectives import (
    DEFAULT_MIS_THRESHOLD,
    DEFAULT_SAPO_TAU_NEG,
    DEFAULT_SAPO_TAU_POS,
    DEFAULT_TIS_CAP,
    SUPPORTED_RL_LOSS_MODES,
    AdaptiveKLController,
    compute_turn_credit_advantages,
    cosine_warmup_lr_scale,
    has_repetition_collapse,
    resolve_clip_bounds,
    sharded_selected_logprobs_any,
    sharded_turn_gspo_kl_loss,
)
from src.rl_v3.rollout import (
    configure_rl_v3_optimizer,
    load_and_configure_rl_v3_engine,
    parse_k_schedule,
    rollout_group_batched,
    rollout_multiplexed_wave,
)
from src.rl_v3.tasks import (
    DEFAULT_AGENTIC_TASKS_PATH,
    DEFAULT_TRACK_WEIGHTS,
    RL_V3_TRACKS,
    StratifiedCompetenceRLSampler,
    TieredRLTaskSampler,
)
from src import runtime_config as runtime
from src.rlvr_core import HostWARPAnchorBuffer
from src.rlvr_verifiers import (
    close_all_lean_lsp_workers,
    evict_idle_lean_lsp_workers,
    has_explicit_cot_leak,
    score_verifiable_task,
)

DEFAULT_RL_DIR = runtime.RL_DIR
DEFAULT_SFT_V3_DIR = runtime.SFT_V3_DIR
DEFAULT_CPT_DIR = runtime.CPT_DIR
DEFAULT_TOKENIZER_DIR = runtime.DONOR_DIR
DEFAULT_OUT_DIR = runtime.RL_V3_OUT_DIR

UNIFIED_SYSTEM_PROMPT = (
    "You are an autonomous mathematical, formal-proof, and software reasoning engine.\n"
    "You may answer directly when confident, OR call the Python sandbox to compute, verify, or test code:\n"
    '<tool_call>\n{"name": "run_python", "arguments": {"code": "<python code>"}}\n</tool_call>\n'
    "When finished, output your final answer clearly without calling any further tool."
)


def build_chatml_prompt_ids(tok: Any, prompt_text: str) -> list[int]:
    """Legacy single-prompt ChatML formatter retained for compatibility callers."""
    rendered = (
        f"<|im_start|>system\n{UNIFIED_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return list(tok.encode(rendered, add_special_tokens=False))


def _sampled_token_logprob(probs: torch.Tensor, selected: torch.Tensor) -> torch.Tensor:
    """Gather sampled-action log-probabilities from batched `[B, V]` probabilities."""
    if probs.ndim != 2 or selected.ndim != 2 or selected.shape[0] != probs.shape[0]:
        raise ValueError("probabilities and sampled token IDs must have shapes [B,V] and [B,1]")
    if selected.shape[1] != 1:
        raise ValueError("exactly one sampled token per row is required")
    return probs.gather(dim=-1, index=selected).squeeze(-1).clamp_min(1e-30).log()


@torch.no_grad()
def _generate_turn_tokens(
    engine: OmniLanguageEngine,
    prefix_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eos_ids: frozenset[int],
    dev: torch.device,
) -> tuple[list[int], list[float]]:
    """Single-episode cached turn decoder retained for unit tests & compatibility callers."""
    if max_new_tokens <= 0 or not prefix_ids:
        return [], []
    src_cache = SourceDecodeCache(engine, fused_norms=True)
    swp_cache = SweepDecodeCache(
        engine, max_new_tokens=max_new_tokens, fused_norms=True, packed_kv_projection=True
    )
    ev = src_cache.prefill([prefix_ids])
    last_h = swp_cache.prefill(ev, [len(prefix_ids)])[0].float()

    weight_t = engine.core.embed_tokens.weight.float().T
    generated: list[int] = []
    behavior_logprobs: list[float] = []
    for _ in range(max_new_tokens):
        logits = torch.matmul(last_h, weight_t)
        if temperature <= 0.0 or abs(temperature - 1.0) > 1e-8 or top_p < 1.0:
            raise ValueError("PPO rollouts require temperature=1 and top_p=1 so behavior logprobs match the policy")
        logits = logits - logits.max(dim=-1, keepdim=True).values
        probs = torch.softmax(logits, dim=-1)
        selected = torch.multinomial(probs, 1)
        nxt = int(selected.item())
        behavior_logprobs.append(float(_sampled_token_logprob(probs, selected).item()))
        generated.append(nxt)
        if nxt in eos_ids:
            break
        nxt_t = torch.tensor([nxt], device=dev, dtype=torch.long)
        ev_step = src_cache.step(nxt_t)
        last_h = swp_cache.step(ev_step)[0].float()
    return generated, behavior_logprobs


def rollout_unified_episode(
    engine: OmniLanguageEngine,
    tok: Any,
    task: dict[str, Any],
    sandbox: AsyncMicroSandboxPool,
    *,
    max_turns: int,
    max_turn_tokens: int,
    temperature: float,
    top_p: float,
    eos_ids: frozenset[int],
    dev: torch.device,
) -> dict[str, Any]:
    """Single-episode compatibility rollout wrapper (production uses ``rollout_group_batched``)."""
    seq_ids = build_chatml_prompt_ids(tok, str(task.get("prompt") or ""))
    sup_mask = [False] * len(seq_ids)
    all_behavior_logprobs: list[float] = []
    turn_token_counts: list[int] = []
    final_text = ""
    final_answer_token_ids: list[int] = []
    final_answer_is_tool_call = False
    turns_used = 0

    for _ in range(max(1, max_turns)):
        turns_used += 1
        gen_ids, behavior_lp = _generate_turn_tokens(
            engine,
            seq_ids,
            max_new_tokens=max_turn_tokens,
            temperature=temperature,
            top_p=top_p,
            eos_ids=eos_ids,
            dev=dev,
        )
        seq_ids.extend(gen_ids)
        sup_mask.extend([True] * len(gen_ids))
        all_behavior_logprobs.extend(behavior_lp)
        turn_token_counts.append(len(gen_ids))
        turn_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        final_text = turn_text
        final_answer_token_ids = list(gen_ids)
        final_answer_is_tool_call = parse_python_tool_call(turn_text) is not None

        if has_explicit_cot_leak(turn_text, gen_ids):
            break
        code = parse_python_tool_call(turn_text) if turns_used < max_turns else None
        if code is None:
            break
        obs = sandbox.execute_batch([code])[0]
        tool_block = f"\n<|im_start|>tool\n{obs[:4000]}<|im_end|>\n<|im_start|>assistant\n"
        tool_ids = list(tok.encode(tool_block, add_special_tokens=False))
        seq_ids.extend(tool_ids)
        sup_mask.extend([False] * len(tool_ids))

    if (
        final_answer_is_tool_call
        or not final_text
        or has_explicit_cot_leak(final_text, final_answer_token_ids)
        or has_repetition_collapse(final_text)
    ):
        reward = 0.0
    else:
        eval_task = {**task, "continuous_shaping": False} if task.get("continuous_shaping") else task
        raw_r = float(score_verifiable_task(eval_task, final_text, final_answer_token_ids))
        reward = 1.0 if raw_r >= 1.0 else 0.0
    return {
        "input_ids": seq_ids,
        "target_mask": sup_mask,
        "reward": reward,
        "behavior_logprobs": all_behavior_logprobs,
        "turn_token_counts": turn_token_counts,
        "turns": turns_used,
    }


def _align_behavior_logprobs(
    target_mask: torch.Tensor, behavior_logprobs: torch.Tensor
) -> torch.Tensor:
    """Validate compact rollout log-probs against shifted assistant targets."""
    if target_mask.ndim != 1 or behavior_logprobs.ndim != 1:
        raise ValueError("target mask and behavior logprobs must be one-dimensional")
    shifted = target_mask[1:]
    if int(shifted.sum().item()) != behavior_logprobs.numel():
        raise ValueError("behavior logprobs must align with shifted assistant target tokens")
    return behavior_logprobs


_LEAN_WATERFALL_RE = re.compile(
    r"<;>\s*\(?\s*try\s+(?:simp|simp_all|ring|ring_nf|omega|linarith|nlinarith|aesop|tauto)\b",
    re.IGNORECASE,
)


def _compute_wave_diversity_and_drift_metrics(episodes: list[dict[str, Any]]) -> dict[str, float]:
    """Compute RAGEN-2 cross-prompt response diversity, truncation rate, and Lean waterfall rate."""
    if not episodes:
        return {
            "unique_resp_ratio": 1.0,
            "trunc_rate": 0.0,
            "rollout_entropy": 0.0,
            "lean_waterfall_rate": 0.0,
        }
    norm_resps: list[str] = []
    n_trunc = 0
    ent_sum = 0.0
    lean_total = 0
    lean_wf = 0
    for ep in episodes:
        txt = str(ep.get("final_answer_text") or "").strip()
        if txt:
            norm_resps.append(re.sub(r"\s+", " ", txt[:160]))
        if ep.get("truncated"):
            n_trunc += 1
        ent_sum += float(ep.get("rollout_entropy", 0.0))
        if ep.get("track") == "lean4_formal":
            lean_total += 1
            if _LEAN_WATERFALL_RE.search(txt):
                lean_wf += 1
    uniq_ratio = (
        float(len(set(norm_resps))) / float(len(norm_resps))
        if norm_resps
        else 1.0
    )
    return {
        "unique_resp_ratio": uniq_ratio,
        "trunc_rate": float(n_trunc) / float(len(episodes)),
        "rollout_entropy": ent_sum / float(len(episodes)),
        "lean_waterfall_rate": float(lean_wf) / float(lean_total) if lean_total > 0 else 0.0,
    }


def _expand_turn_ids_for_episode(
    n_sup: int,
    turn_token_counts: list[int] | None,
    turn_advs_ep: list[float],
    base_turn_offset: int,
) -> tuple[list[int], list[float], list[float]]:
    """Map supervised tokens of one episode onto contiguous global turn IDs with DAPO token-level weights."""
    if not turn_token_counts or sum(turn_token_counts) != n_sup:
        adv_val = float(turn_advs_ep[0]) if turn_advs_ep else 0.0
        return [base_turn_offset] * n_sup, [adv_val], [float(n_sup)]

    tok_turn_ids: list[int] = []
    out_advs: list[float] = []
    out_weights: list[float] = []
    cur_t = base_turn_offset
    for idx, cnt in enumerate(turn_token_counts):
        if cnt <= 0:
            continue
        adv_m = float(turn_advs_ep[idx]) if idx < len(turn_advs_ep) else float(turn_advs_ep[-1])
        tok_turn_ids.extend([cur_t] * cnt)
        out_advs.append(adv_m)
        out_weights.append(float(cnt))
        cur_t += 1
    return tok_turn_ids, out_advs, out_weights


def _pack_episode_entries(
    entries: list[tuple[dict[str, Any], list[float]]],
    *,
    dev: torch.device,
    require_behavior_logprobs: bool,
) -> dict[str, Any] | None:
    """Pack a list of `(episode, ep_turn_advs)` entries into contiguous causal tensors."""
    inp_parts: list[torch.Tensor] = []
    tgt_parts: list[torch.Tensor] = []
    pm_parts: list[torch.Tensor] = []
    old_lp_parts: list[torch.Tensor] = []
    roll_lp_parts: list[torch.Tensor] = []
    all_have_roll_lp = True
    turn_id_list: list[int] = []
    turn_adv_list: list[float] = []
    turn_weight_list: list[float] = []
    lengths: list[int] = []

    for ep, ep_turn_advs in entries:
        ids = torch.tensor(ep["input_ids"], device=dev, dtype=torch.long)
        mask = torch.tensor(ep["target_mask"], device=dev, dtype=torch.bool)
        if ids.numel() < 2 or not bool(mask[1:].any().item()):
            continue
        pm = mask[1:]
        n_sup = int(pm.sum().item())
        has_roll = bool(ep.get("has_rollout_logprobs", False))
        raw_beh = ep.get("behavior_logprobs")
        if require_behavior_logprobs:
            behavior_lp = torch.as_tensor(raw_beh, device=dev, dtype=torch.float32)
            aligned_lp = _align_behavior_logprobs(mask, behavior_lp)
            old_lp_parts.append(aligned_lp)
            if has_roll:
                roll_lp_parts.append(aligned_lp)
            else:
                all_have_roll_lp = False
        elif has_roll and raw_beh is not None:
            behavior_lp = torch.as_tensor(raw_beh, device=dev, dtype=torch.float32)
            roll_lp_parts.append(_align_behavior_logprobs(mask, behavior_lp))
        else:
            all_have_roll_lp = False

        t_ids_ep, t_advs_ep, t_wts_ep = _expand_turn_ids_for_episode(
            n_sup,
            ep.get("turn_token_counts"),
            ep_turn_advs,
            base_turn_offset=len(turn_adv_list),
        )
        inp_parts.append(ids[:-1])
        tgt_parts.append(ids[1:])
        pm_parts.append(pm)
        turn_id_list.extend(t_ids_ep)
        turn_adv_list.extend(t_advs_ep)
        turn_weight_list.extend(t_wts_ep)
        lengths.append(int(ids.numel() - 1))

    if not inp_parts:
        return None

    inp = torch.cat(inp_parts, dim=0)
    tgt = torch.cat(tgt_parts, dim=0)
    pred_mask = torch.cat(pm_parts, dim=0)
    packed = build_packed_metadata(lengths, dev)
    schedule = build_sweep2_schedule(packed, pred_mask)
    return {
        "inp": inp,
        "sup_tgt": tgt[pred_mask],
        "packed": packed,
        "schedule": schedule,
        "old_logprobs": torch.cat(old_lp_parts, dim=0) if old_lp_parts else None,
        "rollout_logprobs": (
            torch.cat(roll_lp_parts, dim=0) if (all_have_roll_lp and roll_lp_parts) else None
        ),
        "anchor_logprobs": None,
        "sweep2_replay": None,
        "train_mean_loops": 0.0,
        "turn_ids": torch.tensor(turn_id_list, device=dev, dtype=torch.long),
        "turn_advs": torch.tensor(turn_adv_list, device=dev, dtype=torch.float32),
        "turn_weights": torch.tensor(turn_weight_list, device=dev, dtype=torch.float32),
    }


def _build_packed_microbatches(
    episodes: list[dict[str, Any]],
    advantages: list[float],
    *,
    dev: torch.device,
    turn_advantages: list[list[float]] | None = None,
    require_behavior_logprobs: bool = True,
    max_pack_tokens: int = runtime.RL_MAX_PACK_TOKENS,
) -> list[dict[str, Any]]:
    """Split signal episodes into VRAM-safe packed micro-batches along intact episode boundaries."""
    if len(episodes) != len(advantages):
        raise ValueError("episodes and advantages must have equal lengths")

    active_entries: list[tuple[dict[str, Any], list[float], int]] = []
    for ep_idx, (ep, adv) in enumerate(zip(episodes, advantages)):
        ep_turn_advs = (
            turn_advantages[ep_idx]
            if turn_advantages is not None and ep_idx < len(turn_advantages)
            else [float(adv)]
        )
        if abs(float(adv)) < 1e-8 and all(abs(x) < 1e-8 for x in ep_turn_advs):
            continue
        seq_len = max(0, len(ep.get("input_ids") or []) - 1)
        if seq_len < 1:
            continue
        active_entries.append((ep, ep_turn_advs, seq_len))

    if not active_entries:
        return []

    cap = int(max_pack_tokens)
    chunks: list[list[tuple[dict[str, Any], list[float]]]] = []
    cur: list[tuple[dict[str, Any], list[float]]] = []
    cur_toks = 0
    for ep, ep_turn_advs, seq_len in active_entries:
        if cap > 0 and cur and (cur_toks + seq_len) > cap:
            chunks.append(cur)
            cur = []
            cur_toks = 0
        cur.append((ep, ep_turn_advs))
        cur_toks += seq_len
    if cur:
        chunks.append(cur)

    out: list[dict[str, Any]] = []
    for chunk in chunks:
        pg = _pack_episode_entries(
            chunk, dev=dev, require_behavior_logprobs=require_behavior_logprobs
        )
        if pg is not None:
            out.append(pg)
    return out


def _build_packed_group_tensors(
    episodes: list[dict[str, Any]],
    advantages: list[float],
    *,
    dev: torch.device,
    turn_advantages: list[list[float]] | None = None,
    require_behavior_logprobs: bool = True,
) -> dict[str, Any] | None:
    """Pack active signal episodes of one task group into contiguous causal tensors."""
    mbs = _build_packed_microbatches(
        episodes,
        advantages,
        dev=dev,
        turn_advantages=turn_advantages,
        require_behavior_logprobs=require_behavior_logprobs,
        max_pack_tokens=0,
    )
    return mbs[0] if mbs else None


def _populate_wave_reference_logprobs(
    engine: OmniLanguageEngine,
    packed_groups: list[dict[str, Any]],
    *,
    warp_anchor: HostWARPAnchorBuffer | None,
    kl_beta: float,
    compute_old_logprobs: bool,
    enable_hmr: bool = True,
    replay_moe: bool = True,
) -> None:
    """Populate exact packed `old_logprobs`, HMR/R3 replay masks, and single-swap WARP `anchor_logprobs`."""
    if not packed_groups:
        return
    prev_training = bool(engine.training)
    prev_ckpt = bool(getattr(engine, "gradient_checkpointing", True))
    engine.gradient_checkpointing = False
    engine.eval()
    has_replay_ctx = hasattr(engine, "sweep2_replay_context")
    try:
        with torch.no_grad():
            if compute_old_logprobs:
                weight = engine.core.embed_tokens.weight
                for pg in packed_groups:
                    engine.configure_long_context_chunking(pg["inp"].numel() > 16384)
                    want_replay = (enable_hmr or replay_moe) and has_replay_ctx
                    if want_replay:
                        r_state: dict[str, Any] = {
                            "replay_halt": bool(enable_hmr),
                            "replay_moe": bool(replay_moe),
                        }
                        with engine.sweep2_replay_context(r_state, mode="capture"):
                            h_old = engine.forward_packed(pg["packed"], pg["schedule"], input_ids=pg["inp"])
                        pg["sweep2_replay"] = r_state
                    else:
                        h_old = engine.forward_packed(pg["packed"], pg["schedule"], input_ids=pg["inp"])
                    pg["train_mean_loops"] = float(
                        getattr(engine, "last_sweep2_mean_token_loops", 0.0)
                        or getattr(engine, "sweep2_num_loops", 1)
                    )
                    pg["old_logprobs"] = sharded_selected_logprobs_any(
                        h_old[pg["schedule"].loss_subindices], pg["sup_tgt"], weight
                    )
            if warp_anchor is not None and kl_beta > 0.0:
                warp_anchor.swap_in_anchor(engine)
                try:
                    weight = engine.core.embed_tokens.weight
                    for pg in packed_groups:
                        engine.configure_long_context_chunking(pg["inp"].numel() > 16384)
                        h_anc = engine.forward_packed(pg["packed"], pg["schedule"], input_ids=pg["inp"])
                        pg["anchor_logprobs"] = sharded_selected_logprobs_any(
                            h_anc[pg["schedule"].loss_subindices], pg["sup_tgt"], weight
                        )
                finally:
                    warp_anchor.restore_live_policy(engine)
            else:
                for pg in packed_groups:
                    pg["anchor_logprobs"] = pg["old_logprobs"]
    finally:
        engine.gradient_checkpointing = prev_ckpt
        engine.train(prev_training)


def _run_wave_ppo_updates(
    engine: OmniLanguageEngine,
    optimizer: torch.optim.Optimizer,
    signal_groups: list[tuple[list[dict[str, Any]], list[float], list[list[float]]]],
    *,
    sft_replay: SFTv3ReplayStream | None,
    sft_replay_weight: float,
    cpt_replay: ShardTokenStream | None,
    cpt_replay_weight: float,
    eos_id: int,
    clip_low: float | None,
    clip_high: float | None,
    dev: torch.device,
    warp_anchor: HostWARPAnchorBuffer | None,
    loss_mode: str,
    dual_clip_c: float,
    kl_beta: float,
    kl_target: float,
    ppo_epochs: int,
    grad_clip_norm: float,
    use_packed_old_logprobs: bool = True,
    sapo_tau_pos: float = DEFAULT_SAPO_TAU_POS,
    sapo_tau_neg: float = DEFAULT_SAPO_TAU_NEG,
    tis_cap: float = DEFAULT_TIS_CAP,
    mis_threshold: float = DEFAULT_MIS_THRESHOLD,
    max_pack_tokens: int = runtime.RL_MAX_PACK_TOKENS,
    enable_hmr: bool = True,
    replay_moe: bool = True,
) -> tuple[float, float, float, bool, dict[str, float]]:
    """Run multi-task micro-batch accumulated SAPO/Turn-GSPO epochs with HMR/R3, TIS/MIS & single-swap WARP KL."""
    replay_enabled = (sft_replay is not None and sft_replay_weight > 0.0) or (
        cpt_replay is not None and cpt_replay_weight > 0.0
    )
    packed_groups: list[dict[str, Any]] = []
    for eps, ep_advs, t_advs in signal_groups:
        mbs = _build_packed_microbatches(
            eps,
            ep_advs,
            dev=dev,
            turn_advantages=t_advs,
            require_behavior_logprobs=not use_packed_old_logprobs,
            max_pack_tokens=max_pack_tokens,
        )
        packed_groups.extend(mbs)

    if not packed_groups and not replay_enabled:
        return 0.0, 0.0, 0.0, False, {}

    if packed_groups:
        _populate_wave_reference_logprobs(
            engine,
            packed_groups,
            warp_anchor=warp_anchor,
            kl_beta=kl_beta,
            compute_old_logprobs=use_packed_old_logprobs,
            enable_hmr=enable_hmr,
            replay_moe=replay_moe,
        )

    eff_clip_low, eff_clip_high = resolve_clip_bounds(loss_mode, clip_low, clip_high)
    n_epochs = max(1, int(ppo_epochs)) if packed_groups else 1
    did_any_update = False
    last_pg_loss = 0.0
    total_policy_toks = float(sum(int(pg["sup_tgt"].numel()) for pg in packed_groups))
    replay_loss_val = 0.0
    agg_metrics: dict[str, float] = {}
    has_replay_ctx = hasattr(engine, "sweep2_replay_context")

    for ep_i in range(n_epochs):
        engine.train()
        optimizer.zero_grad(set_to_none=True)
        has_obj = False
        epoch_pg = 0.0
        epoch_kl = 0.0
        epoch_clip = 0.0
        epoch_clip_low = 0.0
        epoch_clip_high = 0.0
        epoch_ratio = 0.0
        epoch_mc_ent = 0.0
        epoch_kl_rt = 0.0
        epoch_tim_abs = 0.0
        epoch_tim_max = 0.0
        epoch_mis_drop = 0.0
        epoch_halt_flip = 0.0
        epoch_train_loops = 0.0

        if packed_groups:
            weight = engine.core.embed_tokens.weight
            for pg in packed_groups:
                mb_toks = float(pg["sup_tgt"].numel())
                mb_w = mb_toks / max(1.0, total_policy_toks)
                engine.configure_long_context_chunking(pg["inp"].numel() > 16384)
                r_state = pg.get("sweep2_replay") if (enable_hmr or replay_moe) else None
                ctx = (
                    engine.sweep2_replay_context(r_state, mode="replay")
                    if (r_state is not None and has_replay_ctx)
                    else nullcontext()
                )
                with ctx:
                    h = engine.forward_packed(pg["packed"], pg["schedule"], input_ids=pg["inp"])
                sup_h = h[pg["schedule"].loss_subindices]
                loss_g, m_g = sharded_turn_gspo_kl_loss(
                    sup_h,
                    pg["sup_tgt"],
                    weight,
                    pg["old_logprobs"],
                    pg["anchor_logprobs"],
                    pg["turn_ids"],
                    pg["turn_advs"],
                    turn_weights=pg["turn_weights"],
                    loss_mode=loss_mode,
                    eps_low=eff_clip_low,
                    eps_high=eff_clip_high,
                    dual_clip_c=dual_clip_c,
                    kl_beta=kl_beta,
                    sapo_tau_pos=sapo_tau_pos,
                    sapo_tau_neg=sapo_tau_neg,
                    rollout_logprobs=pg.get("rollout_logprobs"),
                    tis_cap=tis_cap,
                    mis_threshold=mis_threshold,
                )
                (loss_g * mb_w).backward()
                epoch_pg += float(loss_g.detach().item()) * mb_w
                epoch_kl += float(m_g.get("kl_div", 0.0)) * mb_w
                epoch_clip += float(m_g.get("clip_frac", 0.0)) * mb_w
                epoch_clip_low += float(m_g.get("clip_low_frac", 0.0)) * mb_w
                epoch_clip_high += float(m_g.get("clip_high_frac", 0.0)) * mb_w
                epoch_ratio += float(m_g.get("mean_ratio", 1.0)) * mb_w
                epoch_mc_ent += float(m_g.get("mc_entropy", 0.0)) * mb_w
                epoch_kl_rt += float(m_g.get("kl_rollout_train", 0.0)) * mb_w
                epoch_tim_abs += float(m_g.get("abs_tim_diff", 0.0)) * mb_w
                epoch_tim_max = max(epoch_tim_max, float(m_g.get("max_tim_diff", 0.0)))
                epoch_mis_drop += float(m_g.get("mis_drop_frac", 0.0)) * mb_w
                epoch_halt_flip += float(getattr(engine, "last_sweep2_halt_flip_rate", 0.0)) * mb_w
                epoch_train_loops += float(pg.get("train_mean_loops", 0.0)) * mb_w
                has_obj = True

        # Apply anti-forgetting SFT/CPT replay once per wave (on PPO epoch 0)
        if ep_i == 0:
            if sft_replay is not None and sft_replay_weight > 0.0:
                inp_r, packed_r, sched_r, tgt_r = sft_replay.next_batch(dev, seq_len=4096)
                if tgt_r.numel() > 0:
                    engine.configure_long_context_chunking(inp_r.numel() > 16384)
                    h_r = engine.forward_packed(packed_r, sched_r, input_ids=inp_r)
                    rloss, _ = sharded_tied_ce_loss(
                        h_r[sched_r.loss_subindices], tgt_r, engine.core.embed_tokens.weight
                    )
                    (rloss * sft_replay_weight).backward()
                    replay_loss_val += float(rloss.item())
                    has_obj = True

            if cpt_replay is not None and cpt_replay_weight > 0.0:
                arr = cpt_replay.next_chunk()
                arr_t = torch.from_numpy(arr).to(device=dev, dtype=torch.long)
                inp_c, tgt_c = arr_t[:-1], arr_t[1:]
                packed_c, pm_c = build_eos_isolated_pt_batch(inp_c, eos_id, dev)
                if bool(pm_c.any()):
                    engine.configure_long_context_chunking(inp_c.numel() > 16384)
                    sched_c = build_sweep2_schedule(packed_c, pm_c)
                    h_c = engine.forward_packed(packed_c, sched_c, input_ids=inp_c)
                    closs, _ = sharded_tied_ce_loss(
                        h_c[sched_c.loss_subindices], tgt_c[pm_c], engine.core.embed_tokens.weight
                    )
                    (closs * cpt_replay_weight).backward()
                    replay_loss_val += float(closs.item())
                    has_obj = True

        if has_obj:
            trainable = [p for p in engine.parameters() if p.requires_grad]
            gn = torch.nn.utils.clip_grad_norm_(trainable, grad_clip_norm)
            optimizer.step()
            # Hard MoE RL stability invariant (M1): NEVER mutate `.expert_bias` during RL updates!
            if engine.sweep2_moe is not None and hasattr(engine.sweep2_moe, "reset_step_stats"):
                engine.sweep2_moe.reset_step_stats()
            did_any_update = True
            last_pg_loss = epoch_pg
            agg_metrics = {
                "kl_div": epoch_kl,
                "clip_frac": epoch_clip,
                "clip_low_frac": epoch_clip_low,
                "clip_high_frac": epoch_clip_high,
                "mean_ratio": epoch_ratio,
                "mc_entropy": epoch_mc_ent,
                "kl_rollout_train": epoch_kl_rt,
                "abs_tim_diff": epoch_tim_abs,
                "max_tim_diff": epoch_tim_max,
                "mis_drop_frac": epoch_mis_drop,
                "halt_flip_rate": epoch_halt_flip,
                "train_mean_loops": epoch_train_loops,
                "microbatches": float(len(packed_groups)),
                "grad_norm": float(gn.item()) if torch.is_tensor(gn) else float(gn),
                "ppo_epochs_run": float(ep_i + 1),
            }
            if kl_target > 0.0 and epoch_kl > 3.0 * kl_target:
                break

    return last_pg_loss, total_policy_toks, replay_loss_val, did_any_update, agg_metrics


def _prune_old_step_checkpoints(out_dir: Path, *, keep_last: int) -> None:
    """Keep at most `keep_last` recent `step-XXXXXX` directories to bound disk usage."""
    if keep_last <= 0:
        return
    ckpts = sorted(
        (p for p in out_dir.iterdir() if p.is_dir() and p.name.startswith("step-")),
        key=lambda p: p.name,
    )
    for stale in ckpts[:-keep_last]:
        shutil.rmtree(stale, ignore_errors=True)


def _set_optimizer_lr_scale(
    optimizer: torch.optim.Optimizer, base_lrs: list[float], scale: float
) -> None:
    for pg, base_lr in zip(optimizer.param_groups, base_lrs):
        new_lr = float(base_lr) * float(scale)
        if isinstance(pg["lr"], torch.Tensor):
            pg["lr"].fill_(new_lr)
        else:
            pg["lr"] = new_lr


def _policy_loss_for_group(
    engine: OmniLanguageEngine,
    episodes: list[dict[str, Any]],
    advantages: list[float],
    *,
    clip_low: float,
    clip_high: float,
    dev: torch.device,
    turn_advantages: list[list[float]] | None = None,
    warp_anchor: HostWARPAnchorBuffer | None = None,
    loss_mode: str = "turn_gspo",
    dual_clip_c: float = 3.0,
    kl_beta: float = 0.02,
    metrics_out: dict[str, float] | None = None,
) -> tuple[torch.Tensor, float]:
    """Packed Turn-GSPO / Dual-Clip DAPO + true HostWARPAnchorBuffer Schulman `k3` KL."""
    if len(episodes) != len(advantages):
        raise ValueError("episodes and advantages must have equal lengths")

    inp_parts: list[torch.Tensor] = []
    tgt_parts: list[torch.Tensor] = []
    pm_parts: list[torch.Tensor] = []
    old_lp_parts: list[torch.Tensor] = []
    turn_id_list: list[int] = []
    turn_adv_list: list[float] = []
    turn_weight_list: list[float] = []
    lengths: list[int] = []

    for ep_idx, (ep, adv) in enumerate(zip(episodes, advantages)):
        ep_turn_advs = (
            turn_advantages[ep_idx]
            if turn_advantages is not None and ep_idx < len(turn_advantages)
            else [float(adv)]
        )
        if abs(float(adv)) < 1e-8 and all(abs(x) < 1e-8 for x in ep_turn_advs):
            continue
        ids = torch.tensor(ep["input_ids"], device=dev, dtype=torch.long)
        mask = torch.tensor(ep["target_mask"], device=dev, dtype=torch.bool)
        if ids.numel() < 2 or not bool(mask[1:].any().item()):
            continue
        pm = mask[1:]
        n_sup = int(pm.sum().item())
        behavior_lp = torch.as_tensor(ep["behavior_logprobs"], device=dev, dtype=torch.float32)
        aligned_lp = _align_behavior_logprobs(mask, behavior_lp)

        t_ids_ep, t_advs_ep, t_wts_ep = _expand_turn_ids_for_episode(
            n_sup,
            ep.get("turn_token_counts"),
            ep_turn_advs,
            base_turn_offset=len(turn_adv_list),
        )
        inp_parts.append(ids[:-1])
        tgt_parts.append(ids[1:])
        pm_parts.append(pm)
        old_lp_parts.append(aligned_lp)
        turn_id_list.extend(t_ids_ep)
        turn_adv_list.extend(t_advs_ep)
        turn_weight_list.extend(t_wts_ep)
        lengths.append(int(ids.numel() - 1))

    if not inp_parts:
        return torch.zeros((), device=dev, dtype=torch.float32), 0.0

    inp = torch.cat(inp_parts, dim=0)
    tgt = torch.cat(tgt_parts, dim=0)
    pred_mask = torch.cat(pm_parts, dim=0)
    old_logprobs = torch.cat(old_lp_parts, dim=0)
    turn_ids_t = torch.tensor(turn_id_list, device=dev, dtype=torch.long)
    turn_advs_t = torch.tensor(turn_adv_list, device=dev, dtype=torch.float32)
    turn_weights_t = torch.tensor(turn_weight_list, device=dev, dtype=torch.float32)

    packed = build_packed_metadata(lengths, dev)
    schedule = build_sweep2_schedule(packed, pred_mask)
    engine.configure_long_context_chunking(inp.numel() > 16384)
    sup_tgt = tgt[pred_mask]
    weight = engine.core.embed_tokens.weight

    # Compute true anchor log-probs from pinned-host WARP Slerp anchor (zero extra VRAM)
    if warp_anchor is not None and kl_beta > 0.0:
        prev_training = bool(engine.training)
        prev_ckpt = bool(getattr(engine, "gradient_checkpointing", True))
        engine.gradient_checkpointing = False
        engine.eval()
        warp_anchor.swap_in_anchor(engine)
        try:
            with torch.no_grad():
                h_anc = engine.forward_packed(packed, schedule, input_ids=inp)
                anchor_lp = sharded_selected_logprobs_any(
                    h_anc[schedule.loss_subindices], sup_tgt, engine.core.embed_tokens.weight
                )
        finally:
            warp_anchor.restore_live_policy(engine)
            engine.gradient_checkpointing = prev_ckpt
            engine.train(prev_training)
    else:
        anchor_lp = old_logprobs

    h = engine.forward_packed(packed, schedule, input_ids=inp)
    sup_h = h[schedule.loss_subindices]
    pg_loss, metrics = sharded_turn_gspo_kl_loss(
        sup_h,
        sup_tgt,
        weight,
        old_logprobs,
        anchor_lp,
        turn_ids_t,
        turn_advs_t,
        turn_weights=turn_weights_t,
        loss_mode=loss_mode,
        eps_low=clip_low,
        eps_high=clip_high,
        dual_clip_c=dual_clip_c,
        kl_beta=kl_beta,
    )
    if metrics_out is not None:
        metrics_out.update(metrics)
    return pg_loss, float(sup_tgt.numel())


def _run_optimizer_update(
    engine: OmniLanguageEngine,
    optimizer: torch.optim.Optimizer,
    episodes: list[dict[str, Any]],
    advantages: list[float],
    *,
    has_signal: bool,
    sft_replay: SFTv3ReplayStream | None,
    sft_replay_weight: float,
    cpt_replay: ShardTokenStream | None,
    cpt_replay_weight: float,
    eos_id: int,
    clip_low: float,
    clip_high: float,
    dev: torch.device,
    turn_advantages: list[list[float]] | None = None,
    warp_anchor: HostWARPAnchorBuffer | None = None,
    loss_mode: str = "turn_gspo",
    dual_clip_c: float = 3.0,
    kl_beta: float = 0.02,
    grad_clip_norm: float = 1.0,
    metrics_out: dict[str, float] | None = None,
) -> tuple[torch.Tensor, float, float, bool]:
    """Apply Turn-GSPO policy gradient and SFT/CPT anti-forgetting replay cleanly."""
    zero = torch.zeros((), device=dev, dtype=torch.float32)
    replay_enabled = (sft_replay is not None and sft_replay_weight > 0.0) or (
        cpt_replay is not None and cpt_replay_weight > 0.0
    )
    if not has_signal and not replay_enabled:
        return zero, 0.0, 0.0, False

    engine.train()
    optimizer.zero_grad(set_to_none=True)
    pg_loss = zero
    n_toks = 0.0
    replay_loss_val = 0.0
    has_objective = False

    if has_signal:
        pg_kwargs: dict[str, Any] = {
            "clip_low": clip_low,
            "clip_high": clip_high,
            "dev": dev,
        }
        if turn_advantages is not None:
            pg_kwargs["turn_advantages"] = turn_advantages
        if warp_anchor is not None:
            pg_kwargs["warp_anchor"] = warp_anchor
        if loss_mode != "turn_gspo":
            pg_kwargs["loss_mode"] = loss_mode
        if dual_clip_c != 3.0:
            pg_kwargs["dual_clip_c"] = dual_clip_c
        if kl_beta != 0.02:
            pg_kwargs["kl_beta"] = kl_beta
        if metrics_out is not None:
            pg_kwargs["metrics_out"] = metrics_out
        pg_loss, n_toks = _policy_loss_for_group(engine, episodes, advantages, **pg_kwargs)
        if n_toks > 0:
            pg_loss.backward()
            has_objective = True

    if sft_replay is not None and sft_replay_weight > 0.0:
        inp_r, packed_r, sched_r, tgt_r = sft_replay.next_batch(dev, seq_len=4096)
        if tgt_r.numel() > 0:
            engine.configure_long_context_chunking(inp_r.numel() > 16384)
            h_r = engine.forward_packed(packed_r, sched_r, input_ids=inp_r)
            rloss, _ = sharded_tied_ce_loss(
                h_r[sched_r.loss_subindices], tgt_r, engine.core.embed_tokens.weight
            )
            (rloss * sft_replay_weight).backward()
            replay_loss_val += float(rloss.item())
            has_objective = True

    if cpt_replay is not None and cpt_replay_weight > 0.0:
        arr = cpt_replay.next_chunk()
        arr_t = torch.from_numpy(arr).to(device=dev, dtype=torch.long)
        inp_c, tgt_c = arr_t[:-1], arr_t[1:]
        packed_c, pm_c = build_eos_isolated_pt_batch(inp_c, eos_id, dev)
        if bool(pm_c.any()):
            engine.configure_long_context_chunking(inp_c.numel() > 16384)
            sched_c = build_sweep2_schedule(packed_c, pm_c)
            h_c = engine.forward_packed(packed_c, sched_c, input_ids=inp_c)
            closs, _ = sharded_tied_ce_loss(
                h_c[sched_c.loss_subindices], tgt_c[pm_c], engine.core.embed_tokens.weight
            )
            (closs * cpt_replay_weight).backward()
            replay_loss_val += float(closs.item())
            has_objective = True

    if has_objective:
        trainable = [p for p in engine.parameters() if p.requires_grad]
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, grad_clip_norm)
        if metrics_out is not None:
            metrics_out["grad_norm"] = float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
        optimizer.step()
        if engine.sweep2_moe is not None and hasattr(engine.sweep2_moe, "reset_step_stats"):
            engine.sweep2_moe.reset_step_stats()
    return pg_loss, n_toks, replay_loss_val, has_objective


def _export_414_safetensors(
    engine: OmniLanguageEngine,
    target_dir: Path,
    *,
    step: int,
    bridge_parent: Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> int:
    """Atomically write a complete 414-tensor ``model.safetensors`` + ``manifest.json``."""
    target_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    for k, v in engine.named_parameters():
        if k == "core.lm_head.weight":
            continue
        if v.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(v.data_ptr())
        tensors[f"engine.{k}"] = v.detach().cpu().contiguous()

    preserved_bridge = 0
    if bridge_parent is not None and (bridge_parent / "model.safetensors").is_file():
        for bk, bv in load_file(str(bridge_parent / "model.safetensors"), device="cpu").items():
            if bk.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")) and bk not in tensors:
                tensors[bk] = bv.contiguous()
                preserved_bridge += 1

    tmp_model = target_dir / "model.safetensors.tmp"
    save_file(tensors, str(tmp_model))
    os.replace(tmp_model, target_dir / "model.safetensors")

    manifest: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA,
        "step": int(step),
        "model": {
            "file": "model.safetensors",
            "tensors": {
                k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in tensors.items()
            },
            "preserved_multimodal_bridge_tensors": preserved_bridge,
        },
    }
    if extra_meta:
        manifest["metadata"] = extra_meta
    tmp_manifest = target_dir / "manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, target_dir / "manifest.json")
    return len(tensors)


def _save_rl_checkpoint(
    engine: OmniLanguageEngine,
    optimizer: torch.optim.Optimizer,
    sampler: StratifiedCompetenceRLSampler | TieredRLTaskSampler,
    out_dir: Path,
    step: int,
    *,
    bridge_parent: Path | None = None,
    warp_anchor: HostWARPAnchorBuffer | None = None,
    kl_controller: AdaptiveKLController | None = None,
    keep_last: int = 4,
    rng: random.Random | None = None,
) -> Path:
    ckpt_dir = out_dir / f"step-{step:06d}"
    n_tensors = _export_414_safetensors(
        engine,
        ckpt_dir,
        step=step,
        bridge_parent=bridge_parent,
        extra_meta={"sampler": type(sampler).__name__},
    )
    tmp_samp = ckpt_dir / "sampler_state.json.tmp"
    tmp_samp.write_text(json.dumps(sampler.state_dict(), indent=2), encoding="utf-8")
    os.replace(tmp_samp, ckpt_dir / "sampler_state.json")

    if warp_anchor is not None:
        tmp_warp = ckpt_dir / "warp_state.safetensors.tmp"
        save_file(warp_anchor.state_dict_tensors(), str(tmp_warp))
        os.replace(tmp_warp, ckpt_dir / "warp_state.safetensors")

    train_state = {
        "step": int(step),
        "optimizer": optimizer.state_dict(),
        "kl_controller": kl_controller.state_dict() if kl_controller is not None else None,
        "python_rng": (rng or random).getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "metadata": {
            "tiers": sampler.tiers,
            "task_count": len(sampler.tasks),
            "seed": sampler.seed,
            "sampler_type": type(sampler).__name__,
        },
    }
    tmp_state = ckpt_dir / "train_state.pt.tmp"
    torch.save(train_state, tmp_state)
    os.replace(tmp_state, ckpt_dir / "train_state.pt")
    _prune_old_step_checkpoints(out_dir, keep_last=keep_last)
    print(f"[save] {ckpt_dir} ({n_tensors} tensors, schema={CHECKPOINT_SCHEMA})", flush=True)
    return ckpt_dir


def _parse_track_weights(raw: str | None) -> dict[str, float]:
    if not raw or not raw.strip():
        return dict(DEFAULT_TRACK_WEIGHTS)
    out: dict[str, float] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"invalid --track-weights entry {pair!r}; expected track=weight")
        k, v = pair.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4 Modular RL v3 Trainer (Turn-GSPO + SCoRe + WARP + Adaptive-K)."
    )
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        help="Resume full RL v3 state (model, optimizer, WARP buffer, sampler, RNG).",
    )
    parser.add_argument(
        "--omni-bridge-parent",
        type=Path,
        default=None,
        help="Source of 28 frozen multimodal bridge tensors (defaults to --init-checkpoint).",
    )
    parser.add_argument("--rl-dir", type=Path, default=DEFAULT_RL_DIR)
    parser.add_argument(
        "--agentic-tasks-path",
        type=Path,
        default=DEFAULT_AGENTIC_TASKS_PATH,
        help="Optional local phase-4b-agentic tasks.jsonl for SWE bugfix/scientific & OOD tracks.",
    )
    parser.add_argument("--knowledge-db", type=Path, default=DEFAULT_KNOWLEDGE_DB)
    parser.add_argument(
        "--sampler",
        type=str,
        choices=("stratified", "tiered"),
        default="stratified",
    )
    parser.add_argument(
        "--track-weights",
        type=str,
        default="",
        help="Optional comma-separated track=weight overrides across: " + ",".join(RL_V3_TRACKS),
    )
    parser.add_argument("--tiers", type=str, default="1,2,3,4")
    parser.add_argument("--parametric-math-prob", type=float, default=0.12)
    parser.add_argument("--sft-v3-dir", type=Path, default=DEFAULT_SFT_V3_DIR)
    parser.add_argument("--sft-replay-weight", type=float, default=0.10)
    parser.add_argument("--cpt-dir", type=Path, default=DEFAULT_CPT_DIR)
    parser.add_argument("--cpt-replay-weight", type=float, default=0.05)
    parser.add_argument("--eos-id", type=int, default=248044)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--pass2-loops",
        type=str,
        default="adaptive",
        help="Comma-separated Pass-2 loop choices, e.g. 'adaptive', 'adaptive,4', or '1,2,4'.",
    )
    parser.add_argument("--adaptive-max-loops", type=int, default=4)
    parser.add_argument("--early-stop-eps", type=float, default=DEFAULT_ADAPTIVE_STOP_EPS)
    parser.add_argument("--bptt-loops", type=int, default=4)
    parser.add_argument("--tasks-per-step", type=int, default=4, help="Concurrent tasks per multiplexed GPU wave.")
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--ppo-epochs", type=int, default=2, help="PPO/Turn-GSPO update epochs per rollout wave.")
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-turn-tokens", type=int, default=640)
    parser.add_argument("--max-episode-tokens", type=int, default=4096)
    parser.add_argument("--sandbox-timeout", type=float, default=3.5)
    parser.add_argument("--sandbox-workers", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=128)
    parser.add_argument(
        "--loss-mode",
        type=str,
        choices=SUPPORTED_RL_LOSS_MODES,
        default="sapo",
    )
    parser.add_argument("--sapo-tau-pos", type=float, default=DEFAULT_SAPO_TAU_POS)
    parser.add_argument("--sapo-tau-neg", type=float, default=DEFAULT_SAPO_TAU_NEG)
    parser.add_argument("--tis-cap", type=float, default=DEFAULT_TIS_CAP)
    parser.add_argument("--mis-threshold", type=float, default=DEFAULT_MIS_THRESHOLD)
    parser.add_argument(
        "--ahpo-neg-scale-min",
        type=float,
        default=0.6,
        help="A-HPO sparse-regime negative-advantage damping floor in (0, 1] (1.0 disables).",
    )
    parser.add_argument(
        "--max-pack-tokens",
        type=int,
        default=runtime.RL_MAX_PACK_TOKENS,
        help="Max packed tokens per micro-batch for gradient-equivalent oversized-group splitting.",
    )
    parser.add_argument(
        "--no-hmr",
        action="store_true",
        help="Disable Adaptive-K Halting-Mask Replay (enabled by default).",
    )
    parser.add_argument(
        "--no-moe-replay",
        action="store_true",
        help="Disable multi-epoch MoE Routing Replay R3 (enabled by default).",
    )
    parser.add_argument(
        "--turn-credit-beta",
        type=float,
        default=0.0,
        help="Strict outcome-only RL v3 requires 0.0 (nonzero turn shaping is rejected).",
    )
    parser.add_argument(
        "--partial-test-scale",
        type=float,
        default=0.0,
        help="Strict binary {0.0, 1.0} RL v3 requires 0.0 (partial credit is rejected).",
    )
    parser.add_argument(
        "--loop-efficiency-bonus",
        type=float,
        default=0.0,
        help="Strict binary {0.0, 1.0} RL v3 requires 0.0 (efficiency bonuses are rejected).",
    )
    parser.add_argument("--dual-clip-c", type=float, default=3.0)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--kl-target", type=float, default=0.04, help="Adaptive KL controller target (<=0 disables adaptation).")
    parser.add_argument("--no-warp-anchor", action="store_true")
    parser.add_argument("--warp-ema-decay", type=float, default=0.995)
    parser.add_argument("--warp-slerp-alpha", type=float, default=0.50)
    parser.add_argument("--warp-refresh-every", type=int, default=50)
    parser.add_argument("--export-pareto-dir", type=Path, default=None)
    parser.add_argument("--export-pareto-alpha", type=float, default=0.75)
    parser.add_argument("--max-resample-attempts", type=int, default=2)
    parser.add_argument(
        "--min-signal-groups",
        type=int,
        default=0,
        help="DAPO dynamic sampling target signal groups per step (0 => max(1, tasks_per_step // 2)).",
    )
    parser.add_argument("--lr", type=float, default=1.5e-6)
    parser.add_argument("--proc-lr", type=float, default=3.0e-6)
    parser.add_argument("--mem-lr", type=float, default=8.0e-6)
    parser.add_argument("--router-lr-scale", type=float, default=0.25)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--min-lr-ratio", type=float, default=0.25)
    parser.add_argument("--source-lr-scale", type=float, default=0.2)
    parser.add_argument("--lexical-lr-scale", type=float, default=0.0)
    parser.add_argument(
        "--clip-low",
        type=float,
        default=None,
        help="Optional override (defaults to calibrated 3e-4 for turn_gspo, 0.20 for token_dapo/rloo).",
    )
    parser.add_argument(
        "--clip-high",
        type=float,
        default=None,
        help="Optional override (defaults to calibrated 4e-4 for turn_gspo, 0.28 for token_dapo/rloo).",
    )
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--keep-last-checkpoints", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()

    if args.sft_replay_weight < 0.0 or args.cpt_replay_weight < 0.0:
        parser.error("replay weights must be non-negative")
    if args.sft_replay_weight > 0.0 and not (args.sft_v3_dir / "manifest.json").is_file():
        parser.error(f"SFT replay requested but corpus manifest is missing under: {args.sft_v3_dir}")
    if args.cpt_replay_weight > 0.0 and not (args.cpt_dir / "manifest.json").is_file():
        parser.error(f"CPT replay requested but corpus manifest is missing under: {args.cpt_dir}")
    if args.group_size < 2 or args.max_steps <= 0 or args.save_every <= 0:
        parser.error("group-size must be >=2; max-steps and save-every must be positive")
    if args.temperature <= 0.0 or not (0.0 < args.top_p <= 1.0):
        parser.error("--temperature must be > 0 and --top-p must be in (0, 1]")
    if (
        args.turn_credit_beta != 0.0
        or args.partial_test_scale != 0.0
        or args.loop_efficiency_bonus != 0.0
    ):
        parser.error(
            "RL v3 enforces strictly binary {0.0, 1.0} outcome-only rewards: "
            "--turn-credit-beta, --partial-test-scale, and --loop-efficiency-bonus must all be 0.0"
        )

    model_source = args.resume_checkpoint or args.init_checkpoint
    if not model_source.is_dir() or not (model_source / "model.safetensors").is_file():
        parser.error(f"initial/resume checkpoint model.safetensors is missing under: {model_source}")
    if args.out_dir.resolve() == model_source.resolve():
        parser.error("--out-dir must differ from the initial/resume checkpoint directory")
    if args.resume_checkpoint is not None and not (args.resume_checkpoint / "train_state.pt").is_file():
        parser.error(
            f"full resume state is missing under: {args.resume_checkpoint}; "
            "use --init-checkpoint for a weights-only start"
        )

    runtime.configure_torch(torch)
    bridge_parent = args.omni_bridge_parent or args.init_checkpoint
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"

    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=True, local_files_only=True)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = frozenset({int(x) for x in (tok.eos_token_id, im_end_id) if x is not None and int(x) >= 0})

    k_schedule = parse_k_schedule(
        args.pass2_loops,
        default_adaptive_loops=args.adaptive_max_loops,
        default_early_stop_eps=args.early_stop_eps,
    )
    engine, eng_info = load_and_configure_rl_v3_engine(
        model_source,
        device=dev,
        dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
        bptt_loops=args.bptt_loops,
        gradient_checkpointing=True,
        early_stop_eps=k_schedule[0].early_stop_eps,
        default_num_loops=k_schedule[0].num_loops,
    )
    optimizer, opt_stats = configure_rl_v3_optimizer(
        engine,
        lr=args.lr,
        proc_lr=args.proc_lr,
        loop_mem_lr=args.mem_lr,
        router_lr_scale=args.router_lr_scale,
        source_lr_scale=args.source_lr_scale,
        lexical_lr_scale=args.lexical_lr_scale,
        use_8bit=(dev.type == "cuda"),
    )

    base_lrs = [
        float(pg["lr"].item()) if isinstance(pg["lr"], torch.Tensor) else float(pg["lr"])
        for pg in optimizer.param_groups
    ]
    kl_controller = AdaptiveKLController(beta=args.kl_beta, target_kl=args.kl_target)

    warp_anchor: HostWARPAnchorBuffer | None = None
    if not args.no_warp_anchor and args.kl_beta > 0.0:
        warp_anchor = HostWARPAnchorBuffer(
            engine,
            ema_decay=args.warp_ema_decay,
            slerp_alpha=args.warp_slerp_alpha,
            pin_memory=(dev.type == "cuda"),
        )

    tiers = tuple(int(x.strip()) for x in args.tiers.split(",") if x.strip())
    if args.sampler == "stratified":
        sampler: StratifiedCompetenceRLSampler | TieredRLTaskSampler = StratifiedCompetenceRLSampler(
            args.rl_dir,
            tiers=tiers,
            agentic_tasks_path=args.agentic_tasks_path if args.agentic_tasks_path.is_file() else None,
            track_weights=_parse_track_weights(args.track_weights),
            parametric_math_prob=args.parametric_math_prob,
            seed=args.seed,
        )
    else:
        sampler = TieredRLTaskSampler(args.rl_dir, tiers=tiers, seed=args.seed)

    start_step = 0
    if args.resume_checkpoint is not None:
        sampler_state_path = args.resume_checkpoint / "sampler_state.json"
        if not sampler_state_path.is_file():
            parser.error(f"sampler state is missing from resume checkpoint: {sampler_state_path}")
        sampler.load_state_dict(json.loads(sampler_state_path.read_text(encoding="utf-8")))
        state = torch.load(args.resume_checkpoint / "train_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        if isinstance(state.get("kl_controller"), dict):
            kl_controller.load_state_dict(state["kl_controller"])
        start_step = int(state["step"])
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if state.get("cuda_rng") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        warp_path = args.resume_checkpoint / "warp_state.safetensors"
        if warp_anchor is not None and warp_path.is_file():
            warp_anchor.load_state_dict_tensors(load_file(str(warp_path), device="cpu"))
        print(f"[resume] {args.resume_checkpoint} at step {start_step} (kl_beta={kl_controller.beta:.4f})", flush=True)

    sft_replay = (
        SFTv3ReplayStream(args.sft_v3_dir, args.tokenizer_dir, seed=args.seed)
        if args.sft_replay_weight > 0.0 and args.sft_v3_dir.is_dir()
        else None
    )
    cpt_replay = (
        ShardTokenStream(args.cpt_dir, split="train", seq_len=4096)
        if args.cpt_replay_weight > 0.0 and (args.cpt_dir / "manifest.json").is_file()
        else None
    )
    resources = SharedRLToolResources(
        max_workers=args.sandbox_workers,
        knowledge_db_path=args.knowledge_db if args.knowledge_db.is_file() else None,
    )

    eff_clip_low, eff_clip_high = resolve_clip_bounds(args.loss_mode, args.clip_low, args.clip_high)
    enable_hmr = not args.no_hmr
    replay_moe = not args.no_moe_replay
    print(
        f"[RL v3 init] source={model_source} lang_tensors={eng_info['language_tensors']} "
        f"bridge={eng_info['bridge_tensors_in_source']} loop_spec={eng_info['has_loop_specialization']} "
        f"fp32_gates={eng_info['promoted_fp32_elems']:,} trainable_tensors={opt_stats['trainable_tensors']} "
        f"frozen={opt_stats['frozen_tensors']} loss_mode={args.loss_mode} "
        f"clip=({eff_clip_low:g},{eff_clip_high:g}) sapo_tau=({args.sapo_tau_pos:g},{args.sapo_tau_neg:g}) "
        f"tis_cap={args.tis_cap:g} mis={args.mis_threshold:g} ahpo_min={args.ahpo_neg_scale_min:g} "
        f"hmr={enable_hmr} r3={replay_moe} router_lrx={args.router_lr_scale:g} "
        f"max_pack={args.max_pack_tokens} warp={warp_anchor is not None} "
        f"wave={args.tasks_per_step}x{args.group_size}={args.tasks_per_step * args.group_size} "
        f"ppo_epochs={args.ppo_epochs} k_schedule={[k.label for k in k_schedule]} bptt={args.bptt_loops}",
        flush=True,
    )
    if isinstance(sampler, StratifiedCompetenceRLSampler):
        print(f"[RL v3 curriculum] {json.dumps(sampler.track_summary())}", flush=True)

    t0 = time.time()
    signal_steps = 0
    tasks_per_step = max(1, int(args.tasks_per_step))
    try:
        for step in range(start_step + 1, args.max_steps + 1):
            lr_scale = cosine_warmup_lr_scale(
                step, args.max_steps, warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio
            )
            _set_optimizer_lr_scale(optimizer, base_lrs, lr_scale)

            k_item = rng.choice(k_schedule)
            engine.sweep2_num_loops = k_item.num_loops
            engine.sweep2_early_stop_eps = k_item.early_stop_eps

            signal_groups: list[tuple[list[dict[str, Any]], list[float], list[list[float]]]] = []
            all_wave_eps: list[dict[str, Any]] = []
            wave_tasks: list[dict[str, Any]] = []
            attempts = 0
            max_attempts = 1 + max(0, int(args.max_resample_attempts))
            target_sig = (
                min(tasks_per_step, int(args.min_signal_groups))
                if int(args.min_signal_groups) > 0
                else max(1, tasks_per_step // 2)
            )

            for attempt in range(max_attempts):
                attempts = attempt + 1
                batch_tasks = [sampler.next_task() for _ in range(tasks_per_step)]
                grouped_eps = rollout_multiplexed_wave(
                    engine,
                    tok,
                    batch_tasks,
                    resources,
                    group_size=args.group_size,
                    max_turns=args.max_turns,
                    max_turn_tokens=args.max_turn_tokens,
                    max_episode_tokens=args.max_episode_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    eos_ids=eos_ids,
                    dev=dev,
                    compute_decode_logprobs=True,
                    sandbox_timeout=args.sandbox_timeout,
                    partial_test_scale=args.partial_test_scale,
                    loop_efficiency_bonus=args.loop_efficiency_bonus,
                    seed=args.seed + step * 1009 + attempt * 131,
                )
                wave_tasks.extend(batch_tasks)
                for t_obj, grp in zip(batch_tasks, grouped_eps):
                    all_wave_eps.extend(grp)
                    rew = [float(ep["reward"]) for ep in grp]
                    sampler.record_outcome(t_obj, rew)
                    ep_advs, turn_advs, sig = compute_turn_credit_advantages(
                        rew,
                        grp,
                        turn_credit_beta=args.turn_credit_beta,
                        ahpo_neg_scale_min=args.ahpo_neg_scale_min,
                    )
                    if sig:
                        signal_groups.append((grp, ep_advs, turn_advs))
                if len(signal_groups) >= target_sig:
                    break

            has_signal = bool(signal_groups)
            if has_signal:
                signal_steps += 1

            cur_kl_beta = kl_controller.beta if args.kl_beta > 0.0 else 0.0
            pg_loss_val, policy_toks, rep_loss_val, did_update, step_metrics = _run_wave_ppo_updates(
                engine,
                optimizer,
                signal_groups,
                sft_replay=sft_replay,
                sft_replay_weight=args.sft_replay_weight,
                cpt_replay=cpt_replay,
                cpt_replay_weight=args.cpt_replay_weight,
                eos_id=args.eos_id,
                clip_low=eff_clip_low,
                clip_high=eff_clip_high,
                dev=dev,
                warp_anchor=warp_anchor,
                loss_mode=args.loss_mode,
                dual_clip_c=args.dual_clip_c,
                kl_beta=cur_kl_beta,
                kl_target=args.kl_target,
                ppo_epochs=args.ppo_epochs,
                grad_clip_norm=args.grad_clip_norm,
                use_packed_old_logprobs=True,
                sapo_tau_pos=args.sapo_tau_pos,
                sapo_tau_neg=args.sapo_tau_neg,
                tis_cap=args.tis_cap,
                mis_threshold=args.mis_threshold,
                max_pack_tokens=args.max_pack_tokens,
                enable_hmr=enable_hmr,
                replay_moe=replay_moe,
            )

            if has_signal and args.kl_beta > 0.0 and args.kl_target > 0.0:
                kl_controller.update(step_metrics.get("kl_div", 0.0))

            if did_update and warp_anchor is not None:
                warp_anchor.update_ema(engine, async_cpu=True)
                if args.warp_refresh_every > 0 and (step % args.warp_refresh_every == 0):
                    warp_anchor.refresh_slerp_anchor()

            if step % 25 == 0:
                evict_idle_lean_lsp_workers(120.0)

            n_eps = float(max(1, len(all_wave_eps)))
            mean_r = sum(float(ep["reward"]) for ep in all_wave_eps) / n_eps
            pass_rate = sum(1.0 for ep in all_wave_eps if float(ep["reward"]) >= 0.95) / n_eps
            mean_t = sum(int(ep["turns"]) for ep in all_wave_eps) / n_eps
            mean_k = sum(float(ep.get("mean_loops", k_item.num_loops)) for ep in all_wave_eps) / n_eps
            mean_tools = sum(int(ep.get("tool_calls", 0)) for ep in all_wave_eps) / n_eps
            cot_leaks = sum(1 for ep in all_wave_eps if ep.get("cot_leaked"))
            tracks_seen = sorted({str(t.get("rl_track") or "unknown") for t in wave_tasks})
            vram_gib = (
                float(torch.cuda.max_memory_allocated(dev) / (1024**3))
                if dev.type == "cuda"
                else 0.0
            )
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)

            wave_diag = _compute_wave_diversity_and_drift_metrics(all_wave_eps)
            log_rec = {
                "step": step,
                "tracks": tracks_seen,
                "sig_groups": len(signal_groups),
                "total_groups": len(wave_tasks),
                "k_spec": k_item.label,
                "mean_loops": round(mean_k, 3),
                "train_mean_loops": round(step_metrics.get("train_mean_loops", 0.0), 3),
                "halt_flip_rate": round(step_metrics.get("halt_flip_rate", 0.0), 4),
                "mean_r": round(mean_r, 4),
                "pass_rate": round(pass_rate, 4),
                "cot_leaks": cot_leaks,
                "attempts": attempts,
                "updated": int(did_update),
                "turns": round(mean_t, 2),
                "tools": round(mean_tools, 2),
                "policy_toks": int(policy_toks),
                "microbatches": int(step_metrics.get("microbatches", 0)),
                "pg_loss": round(pg_loss_val, 5),
                "rep_loss": round(rep_loss_val, 5),
                "kl": round(step_metrics.get("kl_div", 0.0), 5),
                "kl_beta": round(kl_controller.beta, 5),
                "kl_rollout_train": round(step_metrics.get("kl_rollout_train", 0.0), 5),
                "abs_tim_diff": round(step_metrics.get("abs_tim_diff", 0.0), 5),
                "mis_drop_frac": round(step_metrics.get("mis_drop_frac", 0.0), 4),
                "clip": round(step_metrics.get("clip_frac", 0.0), 4),
                "clip_low": round(step_metrics.get("clip_low_frac", 0.0), 4),
                "clip_high": round(step_metrics.get("clip_high_frac", 0.0), 4),
                "ratio": round(step_metrics.get("mean_ratio", 1.0), 4),
                "rollout_entropy": round(wave_diag["rollout_entropy"], 4),
                "mc_entropy": round(step_metrics.get("mc_entropy", 0.0), 4),
                "unique_resp_ratio": round(wave_diag["unique_resp_ratio"], 4),
                "trunc_rate": round(wave_diag["trunc_rate"], 4),
                "lean_waterfall_rate": round(wave_diag["lean_waterfall_rate"], 4),
                "ppo_ep": int(step_metrics.get("ppo_epochs_run", 0)),
                "lr_scale": round(lr_scale, 4),
                "gnorm": round(step_metrics.get("grad_norm", 0.0), 3),
                "vram_gib": round(vram_gib, 2),
                "elapsed_s": round(time.time() - t0, 1),
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(log_rec) + "\n")

            if step % args.log_every == 0 or step == start_step + 1:
                sig_pct = 100.0 * signal_steps / float(max(1, step - start_step))
                print(
                    f"step={step}/{args.max_steps} sig={len(signal_groups)}/{len(wave_tasks)}({sig_pct:.0f}%) "
                    f"{k_item.label} effK={mean_k:.2f} pass={pass_rate:.2f} r={mean_r:.3f} "
                    f"turns={mean_t:.2f} tools={mean_tools:.2f} leaks={cot_leaks} "
                    f"pg={pg_loss_val:.4f} kl={step_metrics.get('kl_div', 0.0):.4f}(b={kl_controller.beta:.3f}) "
                    f"tim={step_metrics.get('kl_rollout_train', 0.0):+.4f} ent={wave_diag['rollout_entropy']:.2f} "
                    f"uniq={wave_diag['unique_resp_ratio']:.2f} "
                    f"clip={step_metrics.get('clip_frac', 0.0):.2f} rep={rep_loss_val:.4f} "
                    f"lrx={lr_scale:.2f} vram={vram_gib:.2f}GiB elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

            if step % args.save_every == 0 or step == args.max_steps:
                _save_rl_checkpoint(
                    engine,
                    optimizer,
                    sampler,
                    args.out_dir,
                    step,
                    bridge_parent=bridge_parent,
                    warp_anchor=warp_anchor,
                    kl_controller=kl_controller,
                    keep_last=args.keep_last_checkpoints,
                    rng=rng,
                )

        if args.export_pareto_dir is not None and warp_anchor is not None:
            warp_anchor.apply_final_pareto_slerp(engine, alpha=args.export_pareto_alpha)
            n_exp = _export_414_safetensors(
                engine,
                args.export_pareto_dir,
                step=args.max_steps,
                bridge_parent=bridge_parent,
                extra_meta={
                    "pareto_slerp_alpha": args.export_pareto_alpha,
                    "source_run": str(args.out_dir),
                },
            )
            print(
                f"[export-pareto] {args.export_pareto_dir} ({n_exp} tensors, alpha={args.export_pareto_alpha})",
                flush=True,
            )
    finally:
        if warp_anchor is not None:
            warp_anchor.close()
        resources.close()
        close_all_lean_lsp_workers()


if __name__ == "__main__":
    main()

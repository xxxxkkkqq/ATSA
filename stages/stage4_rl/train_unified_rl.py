# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stage 4 Modular RL v3 Trainer (Strict {0,1} SAPO / Turn-GSPO + HMR/R3 + TIS/MIS + WARP + Adaptive-K).

Replaces the legacy monolithic single-tool RL script with a modular, multi-environment
post-training framework backed by ``src/rl_v3/``:
  1. **Stratified 6-Track Competence-Edge Curriculum** (``StratifiedCompetenceRLSampler``):
     Balances ``math_tir``, ``code_algo``, ``swe_workspace``, ``lean4_formal``,
     ``agentic_ood_harness``, and ``stem_logic_long`` with online estimates of
     pass rate and within-prompt reward variance across five success bands.
  2. **Stateful Multi-Tool `/dev/shm` `bwrap` Sandboxes** (``EpisodeEnvSession``):
     Persistent per-episode `/workspace` with ``run_python``, ``search_knowledge`` (FTS5),
     ``check_lean4`` (interactive Lean 4 + Mathlib LSP compiler diagnostics + kernel axiom audit),
     SWE repo tools (``list_files``, ``read_file``, ``edit_file``, ``run_tests``), and OOD harnesses.
  3. **Strict `{0, 1}` SAPO / Calibrated Turn-GSPO + TIS/MIS + HMR/R3 + WARP Anchor KL**:
     Strictly binary ``{0.0, 1.0}`` outcome-only rewards (zero process shaping, zero positive
     advantage on failed episodes), Dr. GRPO unbiased RLOO + A-HPO sparse-regime damping,
     fixed-scale trajectory gradients & dynamic sampling, Training-Inference Mismatch
     (TIM) TIS/MIS guards, Adaptive-K Halting-Mask Replay (HMR) & MoE Routing Replay (R3),
     frozen ``.expert_bias``, conservative MoE router LR, and pinned-host ``HostWARPAnchorBuffer``.
  4. **Full 414-Tensor SFT v3 Compatibility, Default SM120 Acceleration & Micro-Batch Splitting**:
     Preserves all 6 SFT v3 loop-specialization tensors + FP32 gates + 28 multimodal bridge
     tensors, runs O(T) batched ``repeat_interleave(G)`` + ``append_tokens`` TITO rollouts with
     default-enabled extended Triton kernels and gradient-equivalent oversized-group splitting.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
import hashlib
from itertools import pairwise
import json
import math
import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from pathlib import Path
import random
import re
import shutil
import signal
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from safetensors.torch import load_file, save_file
import torch
from transformers import AutoTokenizer

from src.agentic_rl import DEFAULT_KNOWLEDGE_DB
from src.core.blocks import VOCAB, build_packed_metadata
from src.core.ce_loss import build_sweep2_schedule, sharded_tied_ce_loss
from src.cpt_streams import (
    DEFAULT_EOS_ID,
    SFTv3ReplayStream,
    ShardTokenStream,
    build_eos_isolated_pt_batch,
)
from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS, OmniLanguageEngine
from src.omni_data import _extract_episode_targets
from src.rl_v3.envs import (
    DEFAULT_MAX_TRUNCATION_RETRIES,
    TRUNCATION_RETRY_LIMITS,
    SharedRLToolResources,
    build_track_prompt_ids,
    has_unverified_code_signature,
    validate_rl_tokenizer,
)
from src.rl_v3.general_replay import GeneralReplayFilter, file_sha256
from src.rl_v3.goedel_quarantine import GoedelReplayFilter
from src.rl_v3.objectives import (
    DEFAULT_MIS_THRESHOLD,
    DEFAULT_SAPO_TAU_NEG,
    DEFAULT_SAPO_TAU_POS,
    DEFAULT_TIS_CAP,
    SUPPORTED_RL_LOSS_MODES,
    AdaptiveKLController,
    compute_turn_credit_advantages,
    cosine_warmup_lr_scale,
    resolve_clip_bounds,
    sharded_selected_logprobs_any,
    sharded_turn_gspo_kl_loss,
)
from src.rl_v3.online_replay import (
    REPLAY_METADATA_FIELDS,
    base_task_id,
    replay_eligible,
    replay_metadata,
    retention_victim,
    sample_stratified,
)
from src.rl_v3.replay_quality import assess_replay, validate_replay_entry
from src.rl_v3.rollout import (
    BUDGET_HIT_FIELDS,
    PYTHON_EVENTS,
    SWE_EVENTS,
    TURN_BUDGET_POLICIES,
    configure_rl_v3_optimizer,
    load_and_configure_rl_v3_engine,
    max_prompt_tokens,
    parse_k_schedule,
    rollout_multiplexed_wave,
    task_turn_tokens,
)
from src.rl_v3.targeted_replay import REPLAY_LIMIT, TargetedReplay
from src.rl_v3.tasks import (
    DEFAULT_AGENTIC_TASKS_PATH,
    DEFAULT_TRACK_WEIGHTS,
    RL_V3_TRACKS,
    ReplayPractice,
    SUCCESS_BAND_WEIGHTS,
    StratifiedCompetenceRLSampler,
    TieredRLTaskSampler,
    classify_rl_task_track,
)
from src import runtime_config as runtime
from src.rlvr_core import HostWARPAnchorBuffer
from src.rlvr_verifiers import (
    close_all_lean_lsp_workers,
    evict_idle_lean_lsp_workers,
    resolve_lean4_target,
)

DEFAULT_RL_DIR = runtime.RL_DIR
DEFAULT_SFT_V3_DIR = runtime.SFT_V3_DIR
DEFAULT_CPT_DIR = runtime.CPT_DIR
DEFAULT_TOKENIZER_DIR = runtime.DONOR_DIR
DEFAULT_OUT_DIR = runtime.RL_V3_OUT_DIR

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


def _truncation_flags(episode: dict[str, Any]) -> tuple[bool, bool]:
    token_cut = bool(episode.get("truncated") or any(episode.get("turn_truncated", ())))
    return token_cut, bool(episode.get("budget_exhausted"))


def _episode_was_truncated(episode: dict[str, Any]) -> bool:
    """Include recovered turn cuts and exhausted tool budgets, as in fixed evaluation."""
    return any(_truncation_flags(episode))


def _record_turn_usage(
    group: list[dict[str, Any]], track: dict[str, int], budget: dict[str, int],
    *others: dict[str, Any],
) -> None:
    """Count completed rollouts once, including unsuccessful and recovered cuts."""
    totals = {key: sum(ep[key] for ep in group) for key in (*BUDGET_HIT_FIELDS, "tool_calls")}
    totals["tokens"] = sum(sum(ep["turn_token_counts"]) for ep in group)
    totals["cut_tokens"] = sum(
        length for ep in group
        for length, cut in zip(ep["turn_token_counts"], ep["turn_truncated"], strict=True) if cut
    )
    retried = [ep for ep in group if any(ep["turn_truncated"][:-1])]
    totals["cut_retries"] = len(retried)
    totals["cut_retry_correct"] = sum(int(ep["reward"]) for ep in retried)
    totals["consecutive_cut_episodes"] = sum(
        any(first and second for first, second in pairwise(ep["turn_truncated"])) for ep in retried
    )
    longest = max((max(ep["turn_token_counts"]) for ep in group if ep["reward"]), default=0)
    for summary in (track, budget, *others):
        for key, value in totals.items():
            summary[key] = summary.get(key, 0) + value
        summary["longest_correct_turn"] = max(summary.get("longest_correct_turn", 0), longest)


def _curriculum_group_detail(
    task: dict[str, Any], mode: str, turn_limit: int, practice: ReplayPractice | None,
) -> dict[str, Any] | None:
    """Log ordinary advanced math draws too, without adding them to the practice queue."""
    source = task.get("source_kind")
    tracked = practice is not None and source in practice.candidates
    if "curriculum_band" not in task or (source != "advanced_math" and not tracked):
        return None
    return {
        "task_id": task["task_id"], "template_id": task["template_id"],
        "source_kind": source, "band": task["curriculum_band"], "mode": mode,
        "turn_token_limit": turn_limit,
        "in_replay": practice is not None and task["task_id"] in practice.covered,
        "scheduled": bool(task.get("replay_practice")),
        "replayed_templates": task.get("replay_practice", []),
    }


def _record_behavior(group: list[dict[str, Any]], track: str, *summaries: dict[str, Any]) -> None:
    """Count calls by outcome, then trajectories with each event and its intersection with reward."""
    totals = {
        "truncated": sum(_episode_was_truncated(ep) for ep in group),
        "truncated_tool": sum(
            (ep.get("truncated", False) or ep.get("budget_exhausted", False)) and ep.get("ended_on_tool_call", False)
            for ep in group
        ),
        "budget_exhausted": sum(ep.get("budget_exhausted", False) for ep in group),
        "ended_on_tool_call": sum(ep.get("ended_on_tool_call", False) for ep in group),
        "protocol_errors": sum(ep.get("protocol_errors", 0) for ep in group),
    }
    if track in ("math_tir", "stem_logic_long"):
        # Rejected protocol attempts do not dispatch a tool. Search alone is not Python.
        unassisted = [ep for ep in group if not ep["tool_calls"]]
        totals["no_tool_episodes"] = len(unassisted)
        totals["no_tool_correct"] = sum(int(ep["reward"]) for ep in unassisted)
        totals["python_called"] = sum(ep.get("python_called", False) for ep in group)
        results = Counter(result for ep in group for result in ep.get("python_results", ()) if result is not None)
        totals["python_executions"] = results.total()
        totals["python_single_value_outputs"] = results.pop("single_value", 0)
        totals["python_other_outputs"] = results.pop("other_output", 0)
        totals["python_errors"] = results.total()
        for kind, count in results.items():
            totals[f"python_error_{kind}"] = count
        events = PYTHON_EVENTS
    elif track == "swe_workspace":
        for key in ("workspace_edited", "tested_after_edit", "public_pass_after_edit"):
            totals[key] = sum(ep.get(key, False) for ep in group)
        totals["swe_modules_changed"] = sum(ep.get("swe_modules_changed", 0) for ep in group)
        errors = Counter(kind for ep in group for kind in ep.get("swe_edit_errors", ()) if kind is not None)
        totals["swe_edit_errors"] = errors.total()
        for kind, count in errors.items():
            totals[f"swe_edit_error_{kind}"] = count
        events = SWE_EVENTS
    else:
        events = ()
    for event in events:
        matches = [ep for ep in group if ep.get(event)]
        totals[event] = len(matches)
        totals[event + "_correct"] = sum(int(ep["reward"]) for ep in matches)
    for summary in summaries:
        for key, count in totals.items():
            summary[key] = summary.get(key, 0) + count


def _compute_wave_diversity_and_drift_metrics(episodes: list[dict[str, Any]]) -> dict[str, float]:
    """Compute RAGEN-2 cross-prompt response diversity, truncation rate, and Lean waterfall rate."""
    if not episodes:
        return {
            "unique_resp_ratio": 1.0,
            "trunc_rate": 0.0,
            "token_trunc_rate": 0.0,
            "budget_exhausted_rate": 0.0,
            "rollout_entropy": 0.0,
            "lean_waterfall_rate": 0.0,
        }
    norm_resps: list[str] = []
    n_trunc = 0
    n_token_trunc = 0
    n_exhausted = 0
    ent_sum = 0.0
    lean_total = 0
    lean_wf = 0
    for ep in episodes:
        txt = str(ep.get("final_answer_text") or "").strip()
        if txt:
            norm_resps.append(re.sub(r"\s+", " ", txt[:160]))
        token_cut, exhausted = _truncation_flags(ep)
        n_trunc += token_cut or exhausted
        n_token_trunc += token_cut
        n_exhausted += exhausted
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
        "token_trunc_rate": n_token_trunc / len(episodes),
        "budget_exhausted_rate": n_exhausted / len(episodes),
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
    sampling_lp_parts: list[torch.Tensor] = []
    all_have_roll_lp = True
    turn_id_list: list[int] = []
    turn_adv_list: list[float] = []
    turn_weight_list: list[float] = []
    lengths: list[int] = []

    for ep, ep_turn_advs in entries:
        # Rollouts arrive as host lists. Align and compact them here before
        # transferring the packed tensors, avoiding per-episode CUDA syncs.
        ids = torch.as_tensor(ep["input_ids"], device="cpu", dtype=torch.long)
        mask = torch.as_tensor(ep["target_mask"], device="cpu", dtype=torch.bool)
        if ids.ndim != 1 or ids.shape != mask.shape:
            raise ValueError("input tokens and target mask must be aligned vectors")
        pm = mask[1:]
        n_sup = int(pm.sum().item())
        if not n_sup:
            continue
        has_roll = bool(ep.get("has_rollout_logprobs", False))
        raw_beh = ep.get("behavior_logprobs")
        if require_behavior_logprobs or has_roll:
            behavior_lp = torch.as_tensor(raw_beh, device="cpu", dtype=torch.float32)
            aligned_lp = _align_behavior_logprobs(mask, behavior_lp)
            if require_behavior_logprobs:
                old_lp_parts.append(aligned_lp)
            if has_roll:
                roll_lp_parts.append(aligned_lp)
                sampled = ep.get("sampling_logprobs")
                sampling_lp = aligned_lp if sampled is None else torch.as_tensor(
                    sampled, device="cpu", dtype=torch.float32
                )
                if sampling_lp.shape != aligned_lp.shape:
                    raise ValueError("sampling logprobs must align with assistant targets")
                sampling_lp_parts.append(sampling_lp)
        if not has_roll:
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

    pred_mask = torch.cat(pm_parts, dim=0)
    packed = build_packed_metadata(lengths, dev)
    if dev.type == "cuda":
        schedule = build_sweep2_schedule(
            packed, pred_mask.to(dev, non_blocking=True), target_mask_cpu=pred_mask.numpy()
        )
    else:
        schedule = build_sweep2_schedule(packed, pred_mask)
    return {
        "inp": torch.cat(inp_parts).to(dev, non_blocking=True),
        "sup_tgt": torch.cat(tgt_parts)[pred_mask].to(dev, non_blocking=True),
        "packed": packed,
        "schedule": schedule,
        "old_logprobs": torch.cat(old_lp_parts).to(dev, non_blocking=True) if old_lp_parts else None,
        "rollout_logprobs": (
            torch.cat(roll_lp_parts).to(dev, non_blocking=True) if all_have_roll_lp else None
        ),
        "sampling_logprobs": torch.cat(sampling_lp_parts).to(dev, non_blocking=True) if all_have_roll_lp else None,
        "anchor_logprobs": None,
        "sweep2_replay": None,
        "train_mean_loops": 0.0,
        "turn_ids": torch.tensor(turn_id_list, device=dev, dtype=torch.long),
        "turn_advs": torch.tensor(turn_adv_list, device=dev, dtype=torch.float32),
        "turn_weights": torch.tensor(turn_weight_list, device=dev, dtype=torch.float32),
        "episode_count": len(lengths),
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


class VerifiedTrajectoryReplayBuffer:
    """Online CE replay. The default preserves the original FIFO and draw sequence.

    Stratified mode admits audited CE masks only. Inherited six-field entries
    retain their checkpoint order until retirement and never enter a draw.
    """

    _FIFO_FIELDS = frozenset({"key", "track", "prompt_style", "tool_calls", "input_ids", "target_mask"})
    _AUDITED_FIELDS = _FIFO_FIELDS | REPLAY_METADATA_FIELDS | {"evidence"}

    def __init__(
        self, capacity: int = 128, max_episode_tokens: int = runtime.RL_MAX_EPISODE_TOKENS, *,
        stratified: bool = False, tokenizer: Any = None, train_tasks: list[dict[str, Any]] | None = None,
    ) -> None:
        self.capacity = max(1, int(capacity))
        self.max_episode_tokens = max(256, int(max_episode_tokens))
        self.stratified = stratified
        self.tokenizer = tokenizer
        self._tasks = None
        if stratified and train_tasks is not None:
            self._tasks = {task["task_id"]: task for task in train_tasks if task.get("split") == "train"}
            if len(self._tasks) != len(train_tasks):
                raise ValueError("online replay requires unique training task IDs")
        self._entries: dict[str, dict[str, Any]] = {}
        self._decisions: Counter[str] = Counter()
        self._quarantined_by_track: dict[str, Counter[str]] = {}
        self._quarantined_by_source: dict[str, Counter[str]] = {}
        self._retention: Counter[str] = Counter()
        self._draws: list[dict[str, Any]] = []
        self._admitted: Counter[str] = Counter()

    def __len__(self) -> int:
        return len(self._entries)

    def has_candidates(self) -> bool:
        if self.stratified:
            return any(replay_eligible(entry) for entry in self._entries.values())
        return bool(self._entries)

    @staticmethod
    def _task_key(task: dict[str, Any]) -> str:
        tid = str(task.get("task_id") or task.get("item_id") or "").strip()
        style = int(task.get("prompt_style") or 0)
        mode = "direct" if task.get("direct_answer") else "tools"
        if tid:
            return f"{tid}:{mode}:s{style}"
        raw_p = re.sub(r"\s+", " ", str(task.get("prompt") or "").strip())
        digest = hashlib.blake2b(raw_p.encode("utf-8"), digest_size=8).hexdigest()
        return f"p_{digest}:{mode}:s{style}"

    @staticmethod
    def _priority(entry: dict[str, Any]) -> tuple[int, int]:
        is_tool = 1 if int(entry.get("tool_calls", 0)) > 0 else 0
        is_informal = 1 if int(entry.get("prompt_style", 0)) in (1, 2) else 0
        return (is_tool * 2 + is_informal, -len(entry["input_ids"]))

    def consider_group(
        self, task: dict[str, Any], episodes: list[dict[str, Any]], *, step: int = 0, rollout_round: int = 0,
    ) -> bool:
        if self.stratified:
            return self._consider_audited_group(task, episodes, step, rollout_round)
        best: dict[str, Any] | None = None
        style = int(task.get("prompt_style") or 0)
        track = str(task.get("rl_track") or classify_rl_task_track(task))
        for ep in episodes:
            if float(ep.get("reward", 0.0)) != 1.0:
                continue
            if (
                _episode_was_truncated(ep)
                or bool(ep.get("cot_leaked"))
                or bool(ep.get("ended_on_tool_call"))
                or int(ep.get("protocol_errors", 0)) > 0
            ):
                continue
            ids = list(ep.get("input_ids") or [])
            mask = [bool(x) for x in (ep.get("target_mask") or [])]
            if len(ids) < 4 or len(ids) != len(mask) or len(ids) > self.max_episode_tokens:
                continue
            if sum(mask[1:]) < 2:
                continue
            cand = {
                "key": self._task_key(task),
                "track": track,
                "prompt_style": style,
                "tool_calls": int(ep.get("tool_calls", 0)),
                "input_ids": ids,
                "target_mask": mask,
            }
            if best is None or self._priority(cand) > self._priority(best):
                best = cand
        if best is None:
            return False
        key = best["key"]
        if key in self._entries:
            if self._priority(best) > self._priority(self._entries[key]):
                self._entries[key] = best
                return True
            return False
        if len(self._entries) >= self.capacity:
            del self._entries[next(iter(self._entries))]
        self._entries[key] = best
        return True

    @staticmethod
    def _source(task: dict[str, Any]) -> str:
        if isinstance(task.get("template_id"), str) and ReplayPractice._is_module_task(task):
            return "generated_multifile"
        source = task.get("source_kind") or task.get("source_dataset")
        return source if isinstance(source, str) and source else task["rl_track"]

    @staticmethod
    def _matches_training_task(task: dict[str, Any], original: dict[str, Any]) -> bool:
        # The sampler varies prompt style, harness and curriculum labels. Bind the
        # actual problem and grading data to the release, including on practice draws.
        if task.get("source_kind") != original.get("source_kind"):
            if task.get("source_kind") != "generated_multifile" or not ReplayPractice._is_module_task(original):
                return False
        fields = (
            "task_id", "split", "rl_track", "difficulty_tier", "template_id", "source_id", "source_dataset",
            "prompt", "ground_truth", "verifier_type", "verifier_payload", "generation",
        )
        return all(task.get(field) == original.get(field) for field in fields)

    def _valid_audited_entry(self, entry: dict[str, Any]) -> bool:
        if (
            entry.keys() != self._AUDITED_FIELDS
            or not validate_replay_entry(entry)
            or not replay_eligible(entry)
            or len(entry["input_ids"]) > self.max_episode_tokens
        ):
            return False
        if self._tasks is None:
            return True
        task = self._tasks.get(base_task_id(entry["key"]))
        return (
            task is not None
            and entry["track"] == task["rl_track"]
            and entry["tier"] == task["difficulty_tier"]
            and entry["family"] == task["template_id"]
        )

    @staticmethod
    def _quality(entry: dict[str, Any]) -> tuple[bool, bool, bool]:
        return "evidence" in entry, entry.get("recovered", False), entry.get("verified_process", False)

    def _consider_audited_group(
        self, task: dict[str, Any], episodes: list[dict[str, Any]], step: int, rollout_round: int,
    ) -> bool:
        if self.tokenizer is None:
            raise ValueError("stratified online replay admission requires a tokenizer")
        task_id = task.get("task_id")
        original = task
        if self._tasks is not None:
            original = self._tasks.get(task_id) if isinstance(task_id, str) else None
        valid_source = original is not None and self._matches_training_task(task, original)
        track = task.get("rl_track") if task.get("rl_track") in RL_V3_TRACKS else "unknown"
        source = self._source(original) if valid_source and track != "unknown" else "unknown"

        def reject(reason: str) -> None:
            self._decisions[reason] += 1
            self._quarantined_by_track.setdefault(track, Counter())[reason] += 1
            self._quarantined_by_source.setdefault(source, Counter())[reason] += 1

        best = None
        for ep in episodes:
            if ep.get("reward") != 1.0 or isinstance(ep["reward"], bool):
                self._decisions["unsolved"] += 1
                continue
            if not valid_source:
                reject("invalid_source")
                continue
            decision = assess_replay(
                task, ep, self.tokenizer, max_episode_tokens=self.max_episode_tokens,
                step=step, rollout_round=rollout_round,
            )
            if not decision.accepted:
                reject(decision.reason)
                continue
            candidate = {
                "key": self._task_key(task), "track": task["rl_track"],
                "prompt_style": int(task.get("prompt_style") or 0), "tool_calls": ep["tool_calls"],
                "input_ids": ep["input_ids"].copy(), "target_mask": decision.target_mask,
                "evidence": decision.evidence,
            }
            candidate.update(replay_metadata(
                task, candidate, step=step, rollout_round=rollout_round,
                recovered=decision.recovery, verified_process=decision.verified_process,
            ))
            if not self._valid_audited_entry(candidate):
                reject("invalid_entry")
                continue
            self._decisions["accepted"] += 1
            self._admitted[source] += 1
            if best is not None:
                self._retention["within_group_duplicate"] += 1
            if best is None or self._quality(candidate) > self._quality(best):
                best = candidate
        if best is None:
            return False

        key = best["key"]
        existing = self._entries.get(key)
        if existing is not None and self._quality(best) <= self._quality(existing):
            self._retention["kept_existing"] += 1
            return False

        contenders = self._entries
        if existing is not None:
            # Replacing a key frees its slot, but upgrading a FIFO row can add a
            # third audited style. Compete against the other audited rows first.
            contenders = {k: row for k, row in self._entries.items() if k != key and "evidence" in row}
        victim = retention_victim(contenders, best, self.capacity)
        if victim == key:
            self._retention["rejected"] += 1
            return False

        self._retention["replaced" if existing is not None else "inserted"] += 1
        retirements = [key] if existing is not None else []
        if victim is not None:
            retirements.append(victim)
        for retired_key in retirements:
            retired = self._entries.pop(retired_key)
            self._retention["audited_retired" if "evidence" in retired else "legacy_retired"] += 1
        self._entries[key] = best
        return True

    def take_round_metrics(self) -> dict[str, Any]:
        eligible = [row for row in self._entries.values() if replay_eligible(row)]
        metrics = {
            "decisions": dict(self._decisions), "accepted_by_source": dict(self._admitted),
            "quarantined_by_track": self._quarantined_by_track,
            "quarantined_by_source": self._quarantined_by_source,
            "retention": dict(self._retention), "legacy": len(self) - len(eligible),
            "eligible": len(eligible), "distinct_tasks": len({base_task_id(row["key"]) for row in eligible}),
            "recovered": sum(row["recovered"] for row in eligible), "draws": self._draws,
        }
        self._decisions.clear()
        self._quarantined_by_track = {}
        self._quarantined_by_source = {}
        self._admitted.clear()
        self._retention.clear()
        self._draws = []
        return metrics

    def sample_batch(
        self,
        rng: random.Random,
        dev: torch.device,
        *,
        seq_len: int | None = None,
        exclude_answer_only: bool = False,
        stats: dict[str, float] | None = None,
    ) -> tuple[torch.Tensor, Any, Any, torch.Tensor] | None:
        if seq_len is None:
            seq_len = self.max_episode_tokens
        pool = list(self._entries.values())
        if self.stratified:
            # Process-checked math/STEM is eligible even alongside transfer replay.
            pool = [row for row in pool if replay_eligible(row) and len(row["input_ids"]) <= seq_len]
            chosen = sample_stratified(pool, rng, seq_len)
            for row in chosen:
                task_id = base_task_id(row["key"])
                source = self._source(self._tasks[task_id]) if self._tasks is not None else row["track"]
                self._draws.append({
                    "task_hash": hashlib.blake2b(task_id.encode(), digest_size=8).hexdigest(),
                    "track": row["track"], "source": source, "family": row["family"],
                    "tier": row["tier"], "length_bin": row["length_bin"], "step": row["step"],
                    "rollout_round": row["rollout_round"], "recovered": row["recovered"],
                    "verified_process": row["verified_process"], "kind": row["evidence"]["kind"],
                    "masked_turns": len(row["evidence"]["masked_turns"]),
                    "targets": sum(row["target_mask"][1:]),
                })
            if stats is not None:
                stats["online_candidates"] = len(pool)
        else:
            # Transfer replay supplies checked math/STEM demonstrations separately.
            if exclude_answer_only:
                pool = [entry for entry in pool if entry["track"] not in {"math_tir", "stem_logic_long"}]
            remaining = seq_len
            chosen = []
            for draw in range(2):
                pool = [entry for entry in pool if len(entry["input_ids"]) <= remaining]
                if draw == 0 and stats is not None:
                    stats["online_candidates"] = len(pool)
                if not pool:
                    break
                weights = [1 + self._priority(entry)[0] for entry in pool]
                index = rng.choices(range(len(pool)), weights=weights, k=1)[0]
                selected = pool.pop(index)
                chosen.append(selected)
                remaining -= len(selected["input_ids"])
        if stats is not None:
            stats["online_sampled"] = len(chosen)
        if not chosen:
            return None

        ep_ids = [torch.tensor(e["input_ids"], dtype=torch.long) for e in chosen]
        ep_masks = [torch.tensor(e["target_mask"], dtype=torch.bool) for e in chosen]
        lengths = [int(t.numel()) for t in ep_ids]
        flat_ids = torch.cat(ep_ids, dim=0)
        flat_mask = torch.cat(ep_masks, dim=0)
        cu = [0]
        for ln in lengths:
            cu.append(cu[-1] + ln)
        pred_mask, targets = _extract_episode_targets(flat_ids, flat_mask, cu)
        if targets.numel() == 0:
            return None
        inp_gpu = flat_ids.to(dev, dtype=torch.long)
        pred_gpu = pred_mask.to(dev, dtype=torch.bool)
        tgt_gpu = targets.to(dev, dtype=torch.long)
        packed_b = build_packed_metadata(lengths, dev)
        schedule_b = build_sweep2_schedule(
            packed_b, pred_gpu, target_mask_cpu=pred_mask.numpy()
        )
        return inp_gpu, packed_b, schedule_b, tgt_gpu

    def state_dict(self) -> list[dict[str, Any]]:
        rows = list(self._entries.values())
        return deepcopy(rows) if self.stratified else rows

    def load_state_dict(
        self, state: Any, *, strict: bool = False, step: int | None = None, rollout_round: int | None = None,
    ) -> None:
        restored: dict[str, dict[str, Any]] = {}
        audited_by_task: Counter[str] = Counter()
        strict = strict or self.stratified
        if not isinstance(state, list):
            if strict:
                raise ValueError("missing verified replay checkpoint")
            self._entries.clear()
            return
        if not self.stratified and any(
            isinstance(item, dict) and ("evidence" in item or REPLAY_METADATA_FIELDS.intersection(item))
            for item in state
        ):
            raise ValueError("annotated online replay cannot be restored as FIFO")
        if strict and len(state) > self.capacity:
            raise ValueError("verified replay would lose entries on resume; check capacity")
        for item in state[-self.capacity :]:
            if not isinstance(item, dict):
                continue
            if self.stratified and item.keys() != self._FIFO_FIELDS:
                if (
                    not self._valid_audited_entry(item)
                    or (step is not None and item["step"] > step)
                    or (rollout_round is not None and item["rollout_round"] > rollout_round)
                ):
                    raise ValueError("invalid verified replay entry, evidence, training source or clock")
                task_id = base_task_id(item["key"])
                audited_by_task[task_id] += 1
                if audited_by_task[task_id] > 2:
                    raise ValueError("more than two audited online replay entries for one task")
                restored[item["key"]] = deepcopy(item)
                continue
            key = str(item.get("key") or "")
            ids = item.get("input_ids")
            mask = item.get("target_mask")
            if self.stratified and (
                not isinstance(item["key"], str) or not item["key"].strip()
                or item["track"] not in RL_V3_TRACKS
                or type(item["prompt_style"]) is not int or item["prompt_style"] not in (0, 1, 2)
                or type(item["tool_calls"]) is not int or item["tool_calls"] < 0
                or not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < VOCAB for i in ids)
                or not isinstance(mask, list) or any(type(flag) is not bool for flag in mask)
            ):
                raise ValueError("invalid legacy online replay entry")
            if (
                key
                and isinstance(ids, list)
                and isinstance(mask, list)
                and 4 <= len(ids) == len(mask) <= self.max_episode_tokens
                and sum(bool(flag) for flag in mask[1:]) >= 2
            ):
                restored[key] = {
                    "key": key,
                    "track": str(item.get("track") or "math_tir"),
                    "prompt_style": int(item.get("prompt_style") or 0),
                    "tool_calls": int(item.get("tool_calls") or 0),
                    "input_ids": [int(x) for x in ids],
                    "target_mask": [bool(x) for x in mask],
                }
        if strict and len(restored) != len(state):
            raise ValueError("verified replay would lose entries on resume; check capacity, budget and masks")
        self._entries = restored

    def check_eval_disjoint(self, eval_path: Path) -> None:
        """Check legacy replay identities in addition to release-wide decontamination."""
        replay_ids = {key.rsplit(":", 2)[0] for key in self._entries}
        with eval_path.open(encoding="utf-8") as stream:
            for line in stream:
                task = json.loads(line)
                for record in (task, {"prompt": task["prompt"]}):
                    if self._task_key(record).rsplit(":", 2)[0] in replay_ids:
                        raise ValueError(f"fixed evaluation task overlaps verified replay: {task['task_id']}")


def _build_kl_probes(
    episodes: list[dict[str, Any]],
    *,
    dev: torch.device,
    seed: int,
    positions_per_prompt: int = 4,
) -> list[dict[str, Any]]:
    """Sample assistant decision states without inspecting outcomes or consuming rollout RNG."""
    rng = random.Random(seed)
    probes = []
    for ep in episodes:
        # The state at input index t-1 predicts the sampled action at t.
        actions = [i for i, active in enumerate(ep["target_mask"]) if active and i > 0]
        if not actions:
            continue
        selected = rng.sample(actions, min(len(actions), positions_per_prompt))
        last = max(selected)
        inp = torch.tensor(ep["input_ids"][:last], device=dev, dtype=torch.long)
        mask = torch.zeros(last, device=dev, dtype=torch.bool)
        mask[[i - 1 for i in selected]] = True
        packed = build_packed_metadata([last], dev)
        schedule = build_sweep2_schedule(packed, mask)
        probes.append({"inp": inp, "packed": packed, "schedule": schedule})
    return probes


def _probe_logprobs(engine: OmniLanguageEngine, probe: dict[str, Any]) -> torch.Tensor:
    """Project only the sampled states, retaining the complete categorical distributions."""
    engine.configure_long_context_chunking(probe["inp"].numel() > runtime.DENSE_TOKEN_LIMIT)
    schedule = probe["schedule"]
    hidden = engine.forward_packed(probe["packed"], schedule, input_ids=probe["inp"])
    weight = engine.core.embed_tokens.weight
    selected = hidden[schedule.loss_subindices].to(weight.dtype)
    return torch.nn.functional.linear(selected, weight).float().log_softmax(dim=-1)


@torch.no_grad()
def _measure_probe_kl(engine: OmniLanguageEngine, probes: list[dict[str, Any]]) -> float:
    """Mean per-prompt KL(live || anchor) after the update, with native routing and halting."""
    was_training = engine.training
    engine.eval()
    try:
        values = []
        for probe in probes:
            live = _probe_logprobs(engine, probe)
            kl = (live.exp() * (live - probe["reference_lp"])).sum(dim=-1)
            values.append(kl.mean())
        return float(torch.stack(values).mean().clamp_min(0).item())
    finally:
        engine.train(was_training)


def _populate_wave_reference_logprobs(
    engine: OmniLanguageEngine,
    packed_groups: list[dict[str, Any]],
    *,
    warp_anchor: HostWARPAnchorBuffer | None,
    kl_beta: float,
    compute_old_logprobs: bool,
    kl_probes: list[dict[str, Any]] | None = None,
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
                    engine.configure_long_context_chunking(pg["inp"].numel() > runtime.DENSE_TOKEN_LIMIT)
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
                        engine.configure_long_context_chunking(pg["inp"].numel() > runtime.DENSE_TOKEN_LIMIT)
                        h_anc = engine.forward_packed(pg["packed"], pg["schedule"], input_ids=pg["inp"])
                        pg["anchor_logprobs"] = sharded_selected_logprobs_any(
                            h_anc[pg["schedule"].loss_subindices], pg["sup_tgt"], weight
                        )
                    for probe in kl_probes or ():
                        probe["reference_lp"] = _probe_logprobs(engine, probe)
                finally:
                    warp_anchor.restore_live_policy(engine)
            else:
                for pg in packed_groups:
                    pg["anchor_logprobs"] = pg["old_logprobs"]
                for probe in kl_probes or ():
                    probe["reference_lp"] = _probe_logprobs(engine, probe)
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
    targeted_replay: TargetedReplay | None = None,
    verified_replay: VerifiedTrajectoryReplayBuffer | None = None,
    verified_replay_weight: float = 0.0,
    replay_rng: random.Random | None = None,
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
    policy_reference_tokens: int = 640,
    kl_probe_episodes: list[dict[str, Any]] | None = None,
    kl_probe_seed: int = 0,
    sapo_tau_pos: float = DEFAULT_SAPO_TAU_POS,
    sapo_tau_neg: float = DEFAULT_SAPO_TAU_NEG,
    tis_cap: float = DEFAULT_TIS_CAP,
    mis_threshold: float = DEFAULT_MIS_THRESHOLD,
    max_pack_tokens: int = runtime.RL_MAX_PACK_TOKENS,
    enable_hmr: bool = True,
    replay_moe: bool = True,
    policy_tokens_by_group: list[int] | None = None,
) -> tuple[float, float, float, bool, dict[str, float]]:
    """Run policy epochs with sampled-action k3 regularization and independent full-KL control probes."""
    if policy_tokens_by_group is not None:
        policy_tokens_by_group[:] = [0] * len(signal_groups)
    packed_groups: list[dict[str, Any]] = []
    for group_index, (eps, ep_advs, t_advs) in enumerate(signal_groups):
        mbs = _build_packed_microbatches(
            eps,
            ep_advs,
            dev=dev,
            turn_advantages=t_advs,
            require_behavior_logprobs=not use_packed_old_logprobs,
            max_pack_tokens=max_pack_tokens,
        )
        for mb in mbs:
            mb["group_index"] = group_index
            packed_groups.append(mb)

    stratified_online = verified_replay is not None and verified_replay.stratified
    online_enabled = verified_replay is not None and verified_replay_weight > 0.0 and verified_replay.has_candidates()
    replay_enabled = (
        (sft_replay is not None and sft_replay_weight > 0.0)
        or (cpt_replay is not None and cpt_replay_weight > 0.0)
        or online_enabled
    )
    online_stats = {"online_candidates": 0.0, "online_sampled": 0.0} if stratified_online else {}
    if not packed_groups and not replay_enabled:
        return 0.0, 0.0, 0.0, False, online_stats

    if packed_groups and policy_reference_tokens <= 0:
        raise ValueError("policy_reference_tokens must be positive")
    kl_probes = _build_kl_probes(kl_probe_episodes or [], dev=dev, seed=kl_probe_seed) if packed_groups else []
    if packed_groups:
        _populate_wave_reference_logprobs(
            engine,
            packed_groups,
            warp_anchor=warp_anchor,
            kl_beta=kl_beta,
            compute_old_logprobs=use_packed_old_logprobs,
            kl_probes=kl_probes,
            enable_hmr=enable_hmr,
            replay_moe=replay_moe,
        )

    eff_clip_low, eff_clip_high = resolve_clip_bounds(loss_mode, clip_low, clip_high)
    n_epochs = max(1, int(ppo_epochs)) if packed_groups else 1
    did_any_update = False
    last_pg_loss = 0.0
    total_policy_toks = float(sum(int(pg["sup_tgt"].numel()) for pg in packed_groups))
    # Local loss is a token mean and mb_w restores the wave-wide token mean.
    # Cancel that random denominator for the policy term only, across all splits.
    n_episodes = sum(pg["episode_count"] for pg in packed_groups)
    policy_scale = (
        total_policy_toks / (n_episodes * policy_reference_tokens)
        if packed_groups else 1.0
    )
    replay_ce: dict[str, float] = {}
    agg_metrics: dict[str, float] = dict(online_stats)
    if packed_groups:
        agg_metrics["policy_scale"] = policy_scale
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
        kept_by_group = [0] * len(signal_groups)
        epoch_halt_flip = 0.0
        epoch_train_loops = 0.0

        if packed_groups:
            weight = engine.core.embed_tokens.weight
            for pg in packed_groups:
                mb_toks = float(pg["sup_tgt"].numel())
                mb_w = mb_toks / max(1.0, total_policy_toks)
                engine.configure_long_context_chunking(pg["inp"].numel() > runtime.DENSE_TOKEN_LIMIT)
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
                    sampling_logprobs=pg.get("sampling_logprobs"),
                    policy_scale=policy_scale,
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
                mis_drop = float(m_g.get("mis_drop_frac", 0.0))
                epoch_mis_drop += mis_drop * mb_w
                # Turn weights are token counts. Recover integer keep counts
                # and count each source prompt once across all its microbatches.
                kept_tokens = round((1.0 - mis_drop) * mb_toks)
                kept_by_group[pg["group_index"]] += kept_tokens
                epoch_halt_flip += float(getattr(engine, "last_sweep2_halt_flip_rate", 0.0)) * mb_w
                epoch_train_loops += float(pg.get("train_mean_loops", 0.0)) * mb_w
                has_obj = True

        # A wave fully rejected by MIS must not consume replay data or an update.
        if packed_groups and not any(kept_by_group):
            optimizer.zero_grad(set_to_none=True)
            if did_any_update:
                break
            return 0.0, 0.0, 0.0, False, {**online_stats, "mis_drop_frac": 1.0, "effective_groups": 0.0}

        # Apply anti-forgetting SFT/CPT replay once per wave (on PPO epoch 0)
        if ep_i == 0:
            # Replay only contributes CE. Skip unused vocabulary accuracy
            # reductions and their host synchronizations in CUDA kernels.
            ce_options = {"compute_accuracy": False} if dev.type == "cuda" else {}
            # Resolve the mix after MIS rejection and once per wave. Ordinary
            # stream cursors advance only when their batches are consumed.
            pair = targeted_replay.next_pair(dev) if targeted_replay is not None else None
            if sft_replay is not None and sft_replay_weight > 0.0:
                inp_r, packed_r, sched_r, tgt_r = (
                    pair[0] if pair is not None else sft_replay.next_batch(dev, seq_len=4096)
                )
                if tgt_r.numel() > 0:
                    engine.configure_long_context_chunking(inp_r.numel() > runtime.DENSE_TOKEN_LIMIT)
                    h_r = engine.forward_packed(packed_r, sched_r, input_ids=inp_r)
                    rloss, _ = sharded_tied_ce_loss(
                        h_r[sched_r.loss_subindices], tgt_r, engine.core.embed_tokens.weight, **ce_options
                    )
                    (rloss * sft_replay_weight).backward()
                    replay_ce["sft_ce"] = float(rloss.item())
                    has_obj = True

            if cpt_replay is not None and cpt_replay_weight > 0.0:
                arr = pair[1] if pair is not None else cpt_replay.next_chunk()
                arr_t = torch.from_numpy(arr).to(device=dev, dtype=torch.long)
                inp_c, tgt_c = arr_t[:-1], arr_t[1:]
                packed_c, pm_c = build_eos_isolated_pt_batch(inp_c, eos_id, dev)
                if bool(pm_c.any()):
                    engine.configure_long_context_chunking(inp_c.numel() > runtime.DENSE_TOKEN_LIMIT)
                    sched_c = build_sweep2_schedule(packed_c, pm_c)
                    h_c = engine.forward_packed(packed_c, sched_c, input_ids=inp_c)
                    closs, _ = sharded_tied_ce_loss(
                        h_c[sched_c.loss_subindices], tgt_c[pm_c], engine.core.embed_tokens.weight, **ce_options
                    )
                    (closs * cpt_replay_weight).backward()
                    replay_ce["cpt_ce"] = float(closs.item())
                    has_obj = True

            if online_enabled:
                sample_options = {}
                if stratified_online:
                    sample_options = {"stats": agg_metrics}
                elif getattr(targeted_replay, "has_transfer", False) is True:
                    sample_options = {"exclude_answer_only": True, "stats": agg_metrics}
                v_batch = verified_replay.sample_batch(
                    replay_rng or random.Random(kl_probe_seed),
                    dev,
                    **sample_options,
                )
                if v_batch is not None:
                    inp_v, packed_v, sched_v, tgt_v = v_batch
                    if tgt_v.numel() > 0:
                        engine.configure_long_context_chunking(inp_v.numel() > runtime.DENSE_TOKEN_LIMIT)
                        h_v = engine.forward_packed(packed_v, sched_v, input_ids=inp_v)
                        vloss, _ = sharded_tied_ce_loss(
                            h_v[sched_v.loss_subindices], tgt_v, engine.core.embed_tokens.weight, **ce_options
                        )
                        (vloss * verified_replay_weight).backward()
                        replay_ce["online_ce"] = float(vloss.item())
                        has_obj = True

        if has_obj:
            trainable = [p for p in engine.parameters() if p.requires_grad]
            gn = torch.nn.utils.clip_grad_norm_(trainable, grad_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            # Hard MoE RL stability invariant (M1): NEVER mutate `.expert_bias` during RL updates!
            if engine.sweep2_moe is not None and hasattr(engine.sweep2_moe, "reset_step_stats"):
                engine.sweep2_moe.reset_step_stats()
            did_any_update = True
            last_pg_loss = epoch_pg
            # Match the aggregate metrics: count the last accepted epoch once,
            # even when a prompt spans multiple microbatches or PPO epochs.
            if policy_tokens_by_group is not None:
                policy_tokens_by_group[:] = kept_by_group
            grad_norm = float(gn.item()) if torch.is_tensor(gn) else float(gn)
            if ep_i == 0:
                agg_metrics["first_grad_norm"] = grad_norm
            agg_metrics.update({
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
                "effective_groups": float(sum(n > 0 for n in kept_by_group)),
                "effective_tokens": float(sum(kept_by_group)),
                "halt_flip_rate": epoch_halt_flip,
                "train_mean_loops": epoch_train_loops,
                "microbatches": float(len(packed_groups)),
                "grad_norm": grad_norm,
                "ppo_epochs_run": float(ep_i + 1),
            })
            if kl_probes:
                control_kl = _measure_probe_kl(engine, kl_probes)
                agg_metrics["control_kl"] = control_kl
                if kl_target > 0.0 and control_kl > 3.0 * kl_target:
                    break

    if replay_ce:
        agg_metrics.update(replay_ce)
        agg_metrics["weighted_replay_ce"] = (
            sft_replay_weight * replay_ce.get("sft_ce", 0.0)
            + cpt_replay_weight * replay_ce.get("cpt_ce", 0.0)
            + verified_replay_weight * replay_ce.get("online_ce", 0.0)
        )
    return last_pg_loss, total_policy_toks, sum(replay_ce.values(), 0.0), did_any_update, agg_metrics


def _prune_old_step_checkpoints(out_dir: Path, *, keep_last: int) -> None:
    """Keep at most `keep_last` recent `step-XXXXXX` directories to bound disk usage."""
    if keep_last <= 0:
        return
    ckpts = []
    for path in out_dir.iterdir():
        match = re.fullmatch(r"step-([0-9]+)(?:-round-([0-9]+))?", path.name)
        if match and path.is_dir():
            step, round_id = match.groups()
            ckpts.append((int(step), int(round_id or 0), path))
    for _, _, stale in sorted(ckpts)[:-keep_last]:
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


def _export_pareto_atomically(
    engine: OmniLanguageEngine,
    warp_anchor: HostWARPAnchorBuffer,
    export_dir: Path,
    *,
    step: int,
    bridge_parent: Path | None,
    alpha: float,
    source_run: Path,
) -> int:
    """Publish a complete Pareto checkpoint by atomically renaming a sibling staging directory."""
    export_dir.parent.mkdir(parents=True, exist_ok=True)
    if export_dir.exists():
        raise FileExistsError(f"Pareto export destination already exists: {export_dir}")

    with tempfile.TemporaryDirectory(prefix=f".{export_dir.name}-", dir=export_dir.parent) as temporary:
        staging = Path(temporary)
        warp_anchor.apply_final_pareto_slerp(engine, alpha=alpha)
        n_tensors = _export_414_safetensors(
            engine,
            staging,
            step=step,
            bridge_parent=bridge_parent,
            extra_meta={
                "pareto_slerp_alpha": alpha,
                "source_run": str(source_run),
            },
        )
        staging.rename(export_dir)
    return n_tensors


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
    rollout_round: int | None = None,
    sft_replay: SFTv3ReplayStream | None = None,
    cpt_replay: ShardTokenStream | None = None,
    round_state: dict[str, Any] | None = None,
) -> Path:
    name = f"step-{step:06d}"
    if rollout_round is not None:
        name += f"-round-{rollout_round:06d}"
    ckpt_dir = out_dir / name
    if ckpt_dir.exists():
        raise FileExistsError(f"RL checkpoint already exists: {ckpt_dir}")

    sampler_bytes = json.dumps(sampler.state_dict(), separators=(",", ":")).encode("utf-8")
    train_state = {
        "step": int(step),
        "rollout_round": step if rollout_round is None else rollout_round,
        "round_state": round_state,
        "sft_replay": sft_replay.state_dict() if sft_replay is not None else None,
        "cpt_replay": cpt_replay.state_dict() if cpt_replay is not None else None,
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
            "sampler_state_sha256": hashlib.sha256(sampler_bytes).hexdigest(),
        },
    }
    with tempfile.TemporaryDirectory(prefix=f".{ckpt_dir.name}-", dir=out_dir) as temporary:
        staging = Path(temporary)
        manifest_meta = {"sampler": type(sampler).__name__, "rollout_round": train_state["rollout_round"]}
        manifest_meta.update(_replay_filter_metadata(train_state))
        if (round_state or {}).get("verified_replay_config", {}).get("stratified_online_replay"):
            manifest_meta["stratified_online_replay"] = True
        n_tensors = _export_414_safetensors(
            engine,
            staging,
            step=step,
            bridge_parent=bridge_parent,
            extra_meta=manifest_meta,
        )
        (staging / "sampler_state.json").write_bytes(sampler_bytes)
        if warp_anchor is not None:
            save_file(warp_anchor.state_dict_tensors(), str(staging / "warp_state.safetensors"))
        torch.save(train_state, staging / "train_state.pt")
        staging.rename(ckpt_dir)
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


def _build_task_sampler(
    args: argparse.Namespace,
    resume_state: dict[str, Any] | None,
) -> StratifiedCompetenceRLSampler | TieredRLTaskSampler:
    """Resolve the curriculum and validate its lineage before allocating the model."""
    tiers = tuple(int(x.strip()) for x in args.tiers.split(",") if x.strip())
    admitted = args.admitted_rl_dir is not None
    if args.sampler == "stratified":
        sampler: StratifiedCompetenceRLSampler | TieredRLTaskSampler = StratifiedCompetenceRLSampler(
            args.admitted_rl_dir if admitted else args.rl_dir,
            admitted=admitted,
            tiers=tiers,
            agentic_tasks_path=args.agentic_tasks_path,
            track_weights=_parse_track_weights(args.track_weights),
            parametric_math_prob=args.parametric_math_prob,
            seed=args.seed,
        )
    else:
        sampler = TieredRLTaskSampler(args.rl_dir, tiers=tiers, seed=args.seed)
    if resume_state is None:
        return sampler

    raw = (args.resume_checkpoint / "sampler_state.json").read_bytes()
    metadata = resume_state.get("metadata", {})
    expected_digest = metadata.get("sampler_state_sha256")
    if expected_digest is not None and hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError("sampler state does not belong to this training checkpoint")
    saved = json.loads(raw)
    source = sampler
    if args.migrate_curriculum:
        # An admitted source already contains its workspace tasks. Opening it
        # as a legacy corpus would add a second task stream and lose its cursors.
        source = StratifiedCompetenceRLSampler(
            args.rl_dir,
            admitted=saved.get("config", {}).get("admitted", False),
            tiers=tuple(metadata["tiers"]),
            agentic_tasks_path=args.agentic_tasks_path,
            seed=args.seed,
        )
    source.load_state_dict(saved)
    if admitted:
        if (
            metadata["sampler_type"] != type(source).__name__
            or metadata["task_count"] != len(source.tasks)
            or metadata["seed"] != source.seed
            or args.seed != source.seed
            or tuple(metadata["tiers"]) != source.tiers
        ):
            raise ValueError("sampler source, seed or tiers differ from the training checkpoint")
        if source.admitted and expected_digest is None:
            raise ValueError("verified checkpoint is missing its sampler state digest")
        if args.migrate_curriculum:
            sampler.migrate_curriculum(source)
    return sampler


def _resolve_stratified_online_replay(args: argparse.Namespace, round_state: dict[str, Any]) -> bool:
    """Old checkpoints can opt in. Once enabled, the admission policy is sticky."""
    config = round_state.get("verified_replay_config", {})
    if not isinstance(config, dict):
        raise ValueError("invalid verified replay configuration")
    if "verified_replay_config" in round_state:
        fields = {"capacity", "max_episode_tokens"}
        if (
            config.keys() not in (fields, fields | {"stratified_online_replay"})
            or type(config["capacity"]) is not int or config["capacity"] <= 0
            or type(config["max_episode_tokens"]) is not int or config["max_episode_tokens"] < 256
            or type(config.get("stratified_online_replay", False)) is not bool
        ):
            raise ValueError("invalid verified replay configuration")
    saved = config.get("stratified_online_replay", False)
    requested = getattr(args, "stratified_online_replay", None)
    if saved and requested is False:
        raise ValueError("cannot disable stratified online replay on resume")
    rows = round_state.get("verified_replay", [])
    if not isinstance(rows, list):
        raise ValueError("invalid verified replay checkpoint")
    if not saved and any(
        isinstance(row, dict) and ("evidence" in row or REPLAY_METADATA_FIELDS.intersection(row)) for row in rows
    ):
        raise ValueError("annotated online replay entries require the saved stratified replay configuration")
    return saved or requested is True


def _replay_filter_metadata(state: dict[str, Any]) -> dict[str, Any]:
    """Derive the manifest fields from the same stream states that will be restored."""
    metadata = {}
    saved = state.get("round_state") or {}
    if not isinstance(saved, dict):
        raise ValueError("invalid replay round state")
    general = saved.get("general_replay_filter")
    if "general_replay_filter" in saved:
        if (
            not isinstance(general, dict) or general.keys() != {"directory", "content_sha256"}
            or not isinstance(general["directory"], str) or not Path(general["directory"]).is_absolute()
            or not isinstance(general["content_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", general["content_sha256"])
        ):
            raise ValueError("invalid general replay filter checkpoint")
        metadata["general_replay_filter"] = general
    for name in ("sft_replay", "cpt_replay"):
        stream = state.get(name) or {}
        if not isinstance(stream, dict):
            raise ValueError(f"invalid {name} checkpoint")
        if general is not None or "general_replay_filter_sha256" in stream:
            if general is None or stream.get("general_replay_filter_sha256") != general["content_sha256"]:
                raise ValueError(f"{name} disagrees with saved general replay filter")
    targeted = saved.get("targeted_replay") or {}
    if not isinstance(targeted, dict):
        raise ValueError("invalid targeted replay checkpoint")
    if "max_failure_tokens" in targeted or "content_sha256" in targeted:
        limit = targeted.get("max_failure_tokens")
        digest = targeted.get("content_sha256")
        if (
            type(limit) is not int or not 1 <= limit <= REPLAY_LIMIT
            or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError("invalid targeted replay failure limit or checksum in checkpoint")
        metadata.update(targeted_max_failure_tokens=limit, targeted_content_sha256=digest)
    return metadata


def _check_replay_filter_resume(
    args: argparse.Namespace, state: dict[str, Any], metadata: dict[str, Any],
) -> None:
    expected = _replay_filter_metadata(state)
    fields = ("general_replay_filter", "targeted_max_failure_tokens", "targeted_content_sha256")
    actual = {key: metadata[key] for key in fields if key in metadata}
    if actual != expected or type(actual.get("targeted_max_failure_tokens", 0)) is not int:
        raise ValueError("RL checkpoint manifest disagrees with replay filter configuration")
    directory = getattr(args, "general_replay_filter", None)
    migrating = getattr(args, "migrate_curriculum", False) or getattr(args, "extend_general_replay_filter", False)
    if directory is not None and "general_replay_filter" in expected and not migrating:
        if str(directory.resolve()) != expected["general_replay_filter"]["directory"]:
            raise ValueError("general replay filter directory changed across resume")
    limit = getattr(args, "targeted_max_failure_tokens", None)
    if limit is not None and limit != expected.get("targeted_max_failure_tokens", limit):
        raise ValueError("targeted replay failure limit changed across resume")


def _check_advanced_replay_references(
    references: dict[str, Any], admitted: Path, replay: TargetedReplay,
) -> None:
    sources, counts = references["sources"], references["unique_texts"]
    expected = {"v7_train": 348, "v7_holdout": 36, "r14": 56}
    if (sources["v7"]["advanced_train"] != expected["v7_train"]
            or sources["v7"]["holdout"]["rows"] != expected["v7_holdout"]
            or sources["r14"]["advanced_demos"] != expected["r14"]
            or counts.get("r14_document") != expected["r14"]
            or any(counts.get(group + suffix) != n for group, n in expected.items() for suffix in ("_prompt", "_question"))):
        raise ValueError("incomplete advanced math prompt or demonstration audit")
    if file_sha256(admitted / "advanced_math_holdout.jsonl") != sources["v7"]["holdout"]["sha256"]:
        raise ValueError("advanced math holdout changed since the general replay overlap audit")
    targeted = json.loads((replay.directory / "manifest.json").read_bytes())
    if (targeted.get("parent") != {"content_sha256": sources["r12"]["content_sha256"]}
            or Path(targeted["eval_jsonl"]).resolve() != (admitted / "eval.jsonl").resolve()):
        raise ValueError("R14 replay points to a different parent or evaluation release")


def _load_general_replay_filter(
    args: argparse.Namespace, round_state: dict[str, Any], targeted_replay: TargetedReplay | None = None,
) -> tuple[GeneralReplayFilter | None, dict[str, str] | None]:
    saved = round_state.get("general_replay_filter")
    directory = getattr(args, "general_replay_filter", None)
    admitted = getattr(args, "admitted_rl_dir", None)
    extend = getattr(args, "extend_general_replay_filter", False)
    if extend and (
        saved is None or directory is None or directory.resolve() == Path(saved["directory"]).resolve()
        or getattr(args, "resume_checkpoint", None) is None or getattr(args, "migrate_curriculum", False)
        or getattr(args, "extend_targeted_replay", False) or admitted is None or args.rl_dir.resolve() != admitted.resolve()
        or targeted_replay is None
        or (round_state.get("targeted_replay") or {}).get("content_sha256") != targeted_replay.content_sha256
    ):
        raise ValueError("--extend-general-replay-filter requires a new index on the same V7/R14 checkpoint")
    if directory is None and saved is not None:
        directory = Path(saved["directory"])
    if directory is None:
        return None, None
    if args.sft_replay_weight <= 0 or args.cpt_replay_weight <= 0 or args.eos_id != DEFAULT_EOS_ID:
        raise ValueError("general replay filter requires positive SFT and CPT replay weights and EOS 248044")
    directory = directory.resolve()
    if not (directory / "manifest.json").is_file():
        raise ValueError(f"general replay filter manifest missing under {directory}")
    corpus = dict(sft_dir=args.sft_v3_dir, cpt_dir=args.cpt_dir, tokenizer_dir=args.tokenizer_dir)
    filter_type = GoedelReplayFilter if extend else GeneralReplayFilter
    replay_filter = filter_type.load(directory, **corpus)
    references = replay_filter.manifest["references"]
    sources = references["sources"]
    advanced = "v7" in sources
    if advanced != ("r14" in sources) or advanced != ("parent_content_sha256" in references):
        raise ValueError("incomplete advanced math replay references")
    rl_key, targeted_key = ("v7", "r14") if advanced else ("v6", "r12")
    if (targeted_replay is not None
            and targeted_replay.content_sha256 != sources[targeted_key]["content_sha256"]):
        raise ValueError("targeted replay changed since the general replay overlap audit")
    if admitted is not None and file_sha256(admitted / "manifest.json") != sources[rl_key]["manifest_sha256"]:
        raise ValueError("admitted RL tasks changed since the general replay overlap audit")
    if advanced:
        if admitted is None or targeted_replay is None or (saved is None and getattr(args, "resume_checkpoint", None)):
            raise ValueError("advanced math replay requires V7, R14 and the previous filter on resume")
        _check_advanced_replay_references(references, admitted, targeted_replay)
    if (file_sha256(args.sft_v3_dir / "val.jsonl") != references["validation"]["sft_sha256"]
            or file_sha256(args.cpt_dir / "val_000.bin") != references["validation"]["cpt_sha256"]):
        raise ValueError("validation data changed since the general replay overlap audit")
    config = {"directory": str(directory), "content_sha256": replay_filter.content_sha256}
    if extend:
        previous = GeneralReplayFilter.load(Path(saved["directory"]), **corpus)
        if previous.content_sha256 != saved["content_sha256"]:
            raise ValueError("Goedel quarantine parent changed since the checkpoint")
        replay_filter.verify_quarantine(previous)
    elif saved is not None and saved != config:
        if not advanced or not getattr(args, "migrate_curriculum", False) or saved["directory"] == str(directory):
            raise ValueError("general replay filter content changed across resume")
        previous = GeneralReplayFilter.load(Path(saved["directory"]), **corpus)
        if (previous.content_sha256 != saved["content_sha256"]
                or file_sha256(args.rl_dir / "manifest.json") != sources["v6"]["manifest_sha256"]
                or (round_state.get("targeted_replay") or {}).get("content_sha256") != sources["r12"]["content_sha256"]):
            raise ValueError("general replay migration requires the audited V6 and R12 parent checkpoint")
        replay_filter.verify_extension(previous)
    return replay_filter, config


def _check_verified_resume(args: argparse.Namespace, state: dict[str, Any]) -> None:
    """A weights-only or partial recovery would change the learning trajectory."""
    required = ["step", "rollout_round", "optimizer", "kl_controller", "python_rng", "torch_rng", "metadata"]
    if args.sft_replay_weight > 0.0:
        required.append("sft_replay")
    if args.cpt_replay_weight > 0.0:
        required.append("cpt_replay")
    missing = [key for key in required if state.get(key) is None]
    round_state = state.get("round_state") or {}
    for key in ("empty_rounds", "k_schedule_index", "kl_probe_episodes", "verified_replay", "verified_replay_rng"):
        if round_state.get(key) is None:
            missing.append(f"round_state.{key}")
    if torch.cuda.is_available() and not state.get("cuda_rng"):
        missing.append("cuda_rng")
    if not args.no_warp_anchor and args.kl_beta > 0 and not (args.resume_checkpoint / "warp_state.safetensors").is_file():
        missing.append("warp_state.safetensors")
    if missing:
        raise ValueError(f"incomplete RL resume state: {', '.join(missing)}")
    manifest = json.loads((args.resume_checkpoint / "manifest.json").read_text(encoding="utf-8"))
    metadata = manifest.get("metadata", {})
    # Older checkpoints recorded the round in train_state.pt only.
    if (
        manifest.get("schema") != CHECKPOINT_SCHEMA
        or manifest.get("model", {}).get("file") != "model.safetensors"
        or manifest.get("step") != state["step"]
        or metadata.get("sampler") != state["metadata"]["sampler_type"]
        or metadata.get("rollout_round", state["rollout_round"]) != state["rollout_round"]
    ):
        raise ValueError("RL checkpoint manifest disagrees with the training state")
    _check_replay_filter_resume(args, state, metadata)
    _resolve_stratified_online_replay(args, round_state)
    replay_config = round_state.get("verified_replay_config", {})
    if metadata.get("stratified_online_replay", False) is not replay_config.get("stratified_online_replay", False):
        raise ValueError("RL checkpoint manifest disagrees with stratified online replay configuration")
    if replay_config and (
        replay_config["capacity"] != args.verified_rl_buffer_size
        or replay_config["max_episode_tokens"] != args.max_episode_tokens
    ):
        raise ValueError("verified replay capacity or episode budget changed on resume")


def _sample_intact_prompts(
    sampler: StratifiedCompetenceRLSampler | TieredRLTaskSampler,
    tok: Any,
    count: int,
    limit: int,
    *,
    rng: random.Random,
    direct_answer_prob: float,
    task_budget: tuple[int, int] | None = None,
    turn_budget_policy: str = "task",
) -> tuple[list[dict[str, Any]], list[list[int]], int]:
    """Draw complete prompts. Out-of-budget tasks supply no reward or competence observation."""
    tasks = []
    prompts = []
    skipped = 0
    for _ in range(count * 64):
        original = sampler.next_task()
        track = classify_rl_task_track(original)
        if track == "lean4_formal" and resolve_lean4_target(original) is None:
            skipped += 1
            continue
        if track == "code_algo" and has_unverified_code_signature(original):
            skipped += 1
            continue
        # Draw once per prompt so all G samples share the same conditioning
        # and leave-one-out baseline. Workspace and harness tasks need tools.
        direct = (
            track in {"math_tir", "code_algo", "lean4_formal", "stem_logic_long"}
            and direct_answer_prob > 0.0
            and rng.random() < direct_answer_prob
        )
        prompt_style = rng.choices((0, 1, 2), weights=(0.4, 0.3, 0.3), k=1)[0]
        if original.get("replay_practice"):
            # Use the same tool-enabled prompt as the demonstration. Keep the
            # ordinary RNG draws above so later groups keep their prompt styles.
            direct, prompt_style = False, 0
        task = {
            **original,
            "rl_track": track,
            "direct_answer": direct,
            "prompt_style": prompt_style,
        }
        ids = build_track_prompt_ids(tok, task)
        prompt_limit = limit
        if task_budget is not None:
            episode_limit, ceiling = task_budget
            prompt_limit = max_prompt_tokens(episode_limit, task_turn_tokens(task, ceiling, turn_budget_policy))
        if not ids or len(ids) > prompt_limit:
            skipped += 1
            continue
        tasks.append(task)
        prompts.append(ids)
        if len(tasks) == count:
            return tasks, prompts, skipped
    raise RuntimeError(
        f"Only {len(tasks)} of {count} prompts fit the configured budgets after {skipped} skips. "
        "Increase the episode budget or select shorter tasks."
    )


def _rollout_by_length(
    engine: OmniLanguageEngine,
    tok: Any,
    tasks: list[dict[str, Any]],
    prompts: list[list[int]],
    resources: SharedRLToolResources,
    *,
    args: argparse.Namespace,
    eos_ids: frozenset[int],
    dev: torch.device,
    seed: int,
    timing: dict[str, float] | None = None,
) -> list[list[dict[str, Any]]]:
    """Keep the usual batched fast path and isolate long prompts to bound decode KV usage."""
    limits = [task_turn_tokens(task, args.max_turn_tokens, args.turn_budget_policy) for task in tasks]
    grouped = [[] for _ in tasks]

    def generate(indices: list[int], group_size: int, budget: int, turn_limits: list[int]) -> None:
        results = rollout_multiplexed_wave(
            engine, tok, [tasks[i] for i in indices], resources,
            prompt_ids=[prompts[i] for i in indices],
            group_size=group_size,
            max_turns=args.max_turns,
            max_turn_tokens=max(turn_limits),
            turn_token_limits=turn_limits,
            max_truncation_retries=getattr(args, "max_truncation_retries", DEFAULT_MAX_TRUNCATION_RETRIES),
            adaptive_graph_stop=args.adaptive_graph_stop,
            adaptive_graph_stop_k3=getattr(args, "adaptive_graph_stop_k3", False),
            overlap_grading=getattr(args, "overlap_grading", False),
            timing=timing,
            max_episode_tokens=budget,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            eos_ids=eos_ids,
            dev=dev,
            compute_decode_logprobs=True,
            sandbox_timeout=args.sandbox_timeout,
            partial_test_scale=args.partial_test_scale,
            loop_efficiency_bonus=args.loop_efficiency_bonus,
            seed=seed + indices[0] * 97 + len(grouped[indices[0]]),
        )
        for index, episodes in zip(indices, results, strict=True):
            if len(episodes) != group_size:
                raise RuntimeError("incomplete rollout group")
            grouped[index].extend(episodes)

    short = [i for i, ids in enumerate(prompts) if len(ids) <= args.max_episode_tokens - limits[i]]
    if short:
        generate(short, args.group_size, args.max_episode_tokens, [limits[i] for i in short])

    # Long inputs get up to one standard episode of additional generation space.
    # Finish all G draws under the same weights before computing one RLOO baseline.
    wave_tokens = args.tasks_per_step * args.group_size * args.max_episode_tokens
    for i, ids in enumerate(prompts):
        if len(ids) <= args.max_episode_tokens - limits[i]:
            continue
        turn_limit = limits[i]
        if args.turn_budget_policy == "fixed":
            turn_limit = max(turn_limit, args.long_turn_tokens)
        budget = min(args.max_long_episode_tokens, len(ids) + max(args.max_episode_tokens, turn_limit))
        slots = max(1, wave_tokens // budget)
        for offset in range(0, args.group_size, slots):
            generate([i], min(slots, args.group_size - offset), budget, [turn_limit])
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4 RL v3 trainer with binary outcome rewards, SAPO and Adaptive-K."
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
        "--admitted-rl-dir", type=Path,
        help="Use only this verified release's train split, disabling external tasks and runtime variants.",
    )
    parser.add_argument(
        "--migrate-curriculum", action="store_true",
        help="Transfer the curriculum from --rl-dir to a verified release. Verified sources keep their family cursors.",
    )
    parser.add_argument(
        "--fixed-eval-every", type=int,
        help="Save and evaluate every N policy updates (0 disables, defaults to the saved setting or 0).",
    )
    parser.add_argument("--fixed-eval-out", type=Path, help="Defaults to <out-dir>/fixed-eval.")
    parser.add_argument(
        "--fixed-eval-on-resume", action="store_true",
        help="Evaluate the incoming full checkpoint before the first rollout, even off the periodic schedule.",
    )
    parser.add_argument(
        "--fixed-eval-per-track", type=int,
        help="Fixed evaluation subset per track (0 runs all, defaults to the saved setting or 0).",
    )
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
    parser.add_argument(
        "--direct-answer-prob", type=float, default=0.5,
        help="Probability of a single-turn user-only prompt for each stateless task group.",
    )
    parser.add_argument("--sft-v3-dir", type=Path, default=DEFAULT_SFT_V3_DIR)
    parser.add_argument("--sft-replay-weight", type=float, default=0.10)
    parser.add_argument("--cpt-dir", type=Path, default=DEFAULT_CPT_DIR)
    parser.add_argument("--cpt-replay-weight", type=float, default=0.05)
    parser.add_argument(
        "--general-replay-filter", type=Path, metavar="DIR",
        help="Filter ordinary SFT/CPT replay. Inherited on resume unless explicitly migrated or extended.",
    )
    parser.add_argument(
        "--extend-general-replay-filter", action="store_true",
        help="Apply the reviewed Goedel SFT exclusions once when resuming the same V7/R14 curriculum.",
    )
    parser.add_argument(
        "--targeted-replay-dir", type=Path,
        help="Use prepared weak-domain examples in half of the existing SFT and CPT replay batches.",
    )
    parser.add_argument(
        "--targeted-max-failure-tokens", type=int,
        help="Skip targeted examples exceeding this masked failure token budget. Inherited on resume.",
    )
    parser.add_argument(
        "--extend-targeted-replay", action="store_true",
        help="Continue existing replay cursors on an append-only release without changing the RL curriculum.",
    )
    parser.add_argument(
        "--replay-practice", action=argparse.BooleanOptionalAction, default=None,
        help="Practice unseen-in-replay training examples on alternate lowest-band draws after targeted SFT.",
    )
    parser.add_argument(
        "--verified-rl-replay-weight",
        type=float,
        default=0.05,
        help="CE replay weight on online kernel/sandbox-verified RL trajectories (0 disables).",
    )
    parser.add_argument(
        "--stratified-online-replay", action=argparse.BooleanOptionalAction, default=None,
        help="Audit new online CE trajectories and stratify retention and draws. Inherited on resume.",
    )
    parser.add_argument(
        "--verified-rl-buffer-size",
        type=int,
        default=128,
        help="Maximum deduplicated verified RL trajectories retained for replay.",
    )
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
    parser.add_argument("--max-turns", type=int, default=runtime.RL_MAX_TURNS)
    parser.add_argument("--max-turn-tokens", type=int, help="Per-turn ceiling (saved setting or 2048).")
    parser.add_argument(
        "--max-truncation-retries", type=int, choices=TRUNCATION_RETRY_LIMITS,
        help="Training retries after consecutive turn cuts (saved setting or 2). A complete turn resets the count.",
    )
    parser.add_argument(
        "--adaptive-graph-stop", action="store_true",
        help="Split training and fixed evaluation decode at K=2. Skip the remaining loops when all rows converge.",
    )
    parser.add_argument(
        "--adaptive-graph-stop-k3", action="store_true",
        help="With --adaptive-graph-stop, split Adaptive-K training decode (K_max=4) into three CUDA graphs "
             "to also skip K=4 when all rows converge by K=3. Fixed evaluation uses two graphs.",
    )
    parser.add_argument(
        "--overlap-grading", action="store_true",
        help="Grade completed stateless training answers while other episodes decode later turns.",
    )
    parser.add_argument(
        "--turn-budget-policy", choices=TURN_BUDGET_POLICIES,
        help="Use one fixed cap or allocate 512–4096 per task group, bounded by --max-turn-tokens. "
             "task-v2 also caps single-module Git training tasks up to 1536 UTF-8 bytes at 1024 tokens. "
             "Defaults to the saved policy or fixed. Fixed evaluation uses its original protocol.",
    )
    parser.add_argument("--max-episode-tokens", type=int, default=runtime.RL_MAX_EPISODE_TOKENS)
    parser.add_argument("--max-long-episode-tokens", type=int, default=49152,
                        help="Total budget for isolated long prompts (0 disables the long bucket).")
    parser.add_argument("--long-turn-tokens", type=int, default=2560,
                        help="Minimum turn budget for isolated long inputs under the fixed policy only.")
    parser.add_argument("--policy-reference-tokens", type=int, default=640,
                        help="Fixed per-trajectory divisor for the policy term across all microbatches.")
    parser.add_argument("--sandbox-timeout", type=float, default=3.5)
    parser.add_argument("--sandbox-workers", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0, help="0 samples the full vocabulary before top-p.")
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
        default=1.0,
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
    parser.add_argument("--max-steps", type=int, default=10000, help="Number of effective RL batches, each with up to --ppo-epochs optimizer steps.")
    parser.add_argument(
        "--time-limit-hours", type=float, default=None,
        help="End at a rollout boundary and save a checkpoint after this many wall-clock hours.",
    )
    parser.add_argument("--max-empty-rounds", type=int, default=32,
                        help="Stop with a diagnostic after this many consecutive rounds without a policy update (0 disables).")
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument(
        "--save-every-rounds", type=int, default=0,
        help="Also checkpoint after this many rollout rounds, including replay-only rounds (0 disables).",
    )
    parser.add_argument("--keep-last-checkpoints", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()

    if args.admitted_rl_dir is not None and args.sampler != "stratified":
        parser.error("--admitted-rl-dir requires --sampler stratified")
    if args.migrate_curriculum and (args.resume_checkpoint is None or args.admitted_rl_dir is None):
        parser.error("--migrate-curriculum requires --resume-checkpoint and --admitted-rl-dir")
    if args.extend_targeted_replay and (args.resume_checkpoint is None or args.targeted_replay_dir is None):
        parser.error("--extend-targeted-replay requires --resume-checkpoint and --targeted-replay-dir")
    if args.targeted_max_failure_tokens is not None and not 1 <= args.targeted_max_failure_tokens <= REPLAY_LIMIT:
        parser.error(f"--targeted-max-failure-tokens must be between 1 and {REPLAY_LIMIT}")
    if (args.fixed_eval_every or 0) < 0 or (args.fixed_eval_per_track or 0) < 0:
        parser.error("--fixed-eval-every and --fixed-eval-per-track must be nonnegative")
    if args.fixed_eval_on_resume and args.resume_checkpoint is None:
        parser.error("--fixed-eval-on-resume requires --resume-checkpoint")
    if args.adaptive_graph_stop_k3 and not args.adaptive_graph_stop:
        parser.error("--adaptive-graph-stop-k3 requires --adaptive-graph-stop")
    k_schedule = parse_k_schedule(
        args.pass2_loops,
        default_adaptive_loops=args.adaptive_max_loops,
        default_early_stop_eps=args.early_stop_eps,
    )
    if args.adaptive_graph_stop_k3 and not any(
        item.num_loops == 4 and item.early_stop_eps > 0 for item in k_schedule
    ):
        parser.error("--adaptive-graph-stop-k3 requires an Adaptive-K schedule entry with K_max=4 and eps > 0")
    if any(not math.isfinite(w) or w < 0 for w in (
        args.sft_replay_weight, args.cpt_replay_weight, args.verified_rl_replay_weight,
    )):
        parser.error("replay weights must be finite and non-negative")
    if args.verified_rl_buffer_size < 1:
        parser.error("--verified-rl-buffer-size must be positive")
    if args.sft_replay_weight > 0.0 and not (args.sft_v3_dir / "manifest.json").is_file():
        parser.error(f"SFT replay requested but corpus manifest is missing under: {args.sft_v3_dir}")
    if args.cpt_replay_weight > 0.0 and not (args.cpt_dir / "manifest.json").is_file():
        parser.error(f"CPT replay requested but corpus manifest is missing under: {args.cpt_dir}")
    if args.group_size < 2 or args.max_steps <= 0 or args.save_every <= 0:
        parser.error("group-size must be >=2; max-steps and save-every must be positive")
    if args.save_every_rounds < 0:
        parser.error("--save-every-rounds must be nonnegative")
    if args.time_limit_hours is not None and (
        not math.isfinite(args.time_limit_hours) or args.time_limit_hours <= 0.0
    ):
        parser.error("--time-limit-hours must be finite and positive")
    if not 0.0 <= args.direct_answer_prob <= 1.0:
        parser.error("--direct-answer-prob must be in [0, 1]")
    if not math.isfinite(args.temperature) or args.temperature <= 0.0 or not (0.0 < args.top_p <= 1.0) or args.top_k < 0:
        parser.error("--temperature must be > 0, --top-p in (0, 1], and --top-k >= 0")
    if args.tasks_per_step < 1 or args.max_turns < 1 or args.log_every < 1 or args.max_empty_rounds < 0:
        parser.error("tasks-per-step, max-turns and log-every must be positive, max-empty-rounds non-negative")
    if args.policy_reference_tokens < 1 or args.long_turn_tokens < 1 or args.max_long_episode_tokens < 0:
        parser.error("policy-reference-tokens and long-turn-tokens must be positive, max-long-episode-tokens non-negative")
    if not 0.0 < args.ahpo_neg_scale_min <= 1.0:
        parser.error("--ahpo-neg-scale-min must be in (0, 1]")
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
    if args.export_pareto_dir is not None and args.export_pareto_dir.exists():
        parser.error("--export-pareto-dir must be a new directory")
    if args.resume_checkpoint is not None and not (args.resume_checkpoint / "train_state.pt").is_file():
        parser.error(
            f"full resume state is missing under: {args.resume_checkpoint}; "
            "use --init-checkpoint for a weights-only start"
        )

    state = None
    round_state: dict[str, Any] = {}
    if args.resume_checkpoint is not None:
        if not (args.resume_checkpoint / "sampler_state.json").is_file():
            parser.error(f"sampler state is missing from {args.resume_checkpoint}")
        if args.migrate_curriculum and args.out_dir.resolve() == args.resume_checkpoint.parent.resolve():
            print("[migration] source checkpoint shares this run's retention policy", flush=True)
        state = torch.load(args.resume_checkpoint / "train_state.pt", map_location="cpu", weights_only=False)
        if args.admitted_rl_dir is not None:
            _check_verified_resume(args, state)
        else:
            manifest_path = args.resume_checkpoint / "manifest.json"
            manifest = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {}
            _check_replay_filter_resume(args, state, manifest.get("metadata", {}))
        round_state = state.get("round_state") or {}

    args.stratified_online_replay = _resolve_stratified_online_replay(args, round_state)
    if args.stratified_online_replay and args.admitted_rl_dir is None:
        parser.error("--stratified-online-replay requires a verified training split via --admitted-rl-dir")
    migrate_online_replay = (
        args.resume_checkpoint is not None
        and args.stratified_online_replay
        and not round_state.get("verified_replay_config", {}).get("stratified_online_replay", False)
    )

    saved_budget = round_state.get("turn_budget", {})
    if args.turn_budget_policy is None:
        args.turn_budget_policy = saved_budget.get("policy", "fixed")
    if args.max_turn_tokens is None:
        args.max_turn_tokens = saved_budget.get("ceiling", runtime.RL_MAX_TURN_TOKENS)
    if args.max_truncation_retries is None:
        args.max_truncation_retries = saved_budget.get("max_truncation_retries", DEFAULT_MAX_TRUNCATION_RETRIES)
    if type(args.max_truncation_retries) is not int or args.max_truncation_retries not in TRUNCATION_RETRY_LIMITS:
        parser.error("invalid max_truncation_retries in checkpoint, expected 0, 1 or 2")
    if args.turn_budget_policy not in TURN_BUDGET_POLICIES or type(args.max_turn_tokens) is not int:
        parser.error("invalid turn budget in checkpoint")
    try:
        short_limit = max_prompt_tokens(args.max_episode_tokens, args.max_turn_tokens)
    except ValueError as exc:
        parser.error(str(exc))
    task_budget = None
    if args.turn_budget_policy != "fixed":
        episode_limit = max(args.max_episode_tokens, args.max_long_episode_tokens)
        task_budget = (episode_limit, args.max_turn_tokens)
        prompt_limit = episode_limit - args.max_turn_tokens
    else:
        long_turn_limit = max(args.long_turn_tokens, args.max_turn_tokens)
        prompt_limit = max(short_limit, args.max_long_episode_tokens - long_turn_limit)

    if args.extend_targeted_replay and not round_state.get("targeted_replay"):
        parser.error("cannot extend a checkpoint without targeted replay state")
    targeted_replay = TargetedReplay.restore(
        args.targeted_replay_dir, round_state.get("targeted_replay"), args.eos_id,
        extend=args.migrate_curriculum or args.extend_targeted_replay,
        max_failure_tokens=args.targeted_max_failure_tokens,
    )
    if targeted_replay is not None:
        if args.sft_replay_weight <= 0 or args.cpt_replay_weight <= 0:
            parser.error("targeted replay requires positive SFT and CPT replay weights")
        status = f"[targeted replay] {targeted_replay.directory} draws={targeted_replay.draws}"
        if getattr(targeted_replay, "max_failure_tokens", None) is not None:
            status += (
                f" max_failure_tokens={targeted_replay.max_failure_tokens}"
                f" content_sha256={targeted_replay.content_sha256}"
                f" excluded={sum(map(len, targeted_replay.excluded_indices.values()))}"
            )
        print(status, flush=True)
    replay_filter, filter_config = _load_general_replay_filter(args, round_state, targeted_replay)
    if replay_filter is not None:
        print(f"[general replay filter] {json.dumps(filter_config)}", flush=True)
    migrate_replay_filters = state is not None and (
        args.extend_general_replay_filter
        or (replay_filter is not None and "general_replay_filter" not in round_state)
        or (
            args.targeted_max_failure_tokens is not None
            and "max_failure_tokens" not in (round_state.get("targeted_replay") or {})
        )
    )

    eval_state = round_state.get("fixed_eval") or {}
    if args.fixed_eval_every is None:
        args.fixed_eval_every = int(eval_state.get("every", 0))
    if args.fixed_eval_per_track is None:
        args.fixed_eval_per_track = int(eval_state.get("per_track", 0))
    if args.fixed_eval_out is None:
        args.fixed_eval_out = Path(eval_state.get("out_dir", args.out_dir / "fixed-eval"))
    eval_enabled = args.fixed_eval_every > 0 or args.fixed_eval_on_resume
    if eval_enabled and args.admitted_rl_dir is None:
        parser.error("fixed evaluation requires --admitted-rl-dir")
    sampler = _build_task_sampler(args, state)
    practice = None
    saved_practice = round_state.get("replay_practice")
    if args.replay_practice is None:
        args.replay_practice = saved_practice is not None
    if args.replay_practice:
        if not isinstance(sampler, StratifiedCompetenceRLSampler) or not sampler.admitted or targeted_replay is None:
            parser.error("--replay-practice requires a verified stratified curriculum and targeted replay")
        practice = sampler.enable_replay_practice(targeted_replay.pools, saved_practice)
    runtime.configure_torch(torch)
    bridge_parent = args.omni_bridge_parent or args.init_checkpoint
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    sft_replay = (
        SFTv3ReplayStream(args.sft_v3_dir, args.tokenizer_dir, seed=args.seed, replay_filter=replay_filter)
        if args.sft_replay_weight > 0.0 and args.sft_v3_dir.is_dir()
        else None
    )
    cpt_replay = (
        ShardTokenStream(args.cpt_dir, split="train", seq_len=4096, replay_filter=replay_filter)
        if args.cpt_replay_weight > 0.0 and (args.cpt_dir / "manifest.json").is_file()
        else None
    )
    if state is not None:
        if sft_replay is not None and state.get("sft_replay") is not None:
            sft_replay.load_state_dict(state["sft_replay"])
        if cpt_replay is not None and state.get("cpt_replay") is not None:
            cpt_replay.load_state_dict(state["cpt_replay"])
    tok = sft_replay.tok if sft_replay is not None else AutoTokenizer.from_pretrained(
        str(args.tokenizer_dir), trust_remote_code=True, local_files_only=True,
    )
    validate_rl_tokenizer(tok, args.tokenizer_dir)
    verified_replay = VerifiedTrajectoryReplayBuffer(
        capacity=args.verified_rl_buffer_size, max_episode_tokens=args.max_episode_tokens,
        stratified=args.stratified_online_replay, tokenizer=tok,
        train_tasks=sampler.tasks if args.stratified_online_replay else None,
    )
    verified_replay.load_state_dict(
        round_state.get("verified_replay", []), strict=args.admitted_rl_dir is not None,
        step=state["step"] if state is not None else None,
        rollout_round=state.get("rollout_round") if state is not None else None,
    )
    if args.admitted_rl_dir is not None and len(verified_replay):
        verified_replay.check_eval_disjoint(args.admitted_rl_dir / "eval.jsonl")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"

    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = frozenset({int(x) for x in (tok.eos_token_id, im_end_id) if x is not None and int(x) >= 0})
    evaluator = None
    if eval_enabled:
        from src.rl_v3.evaluation import FixedRLEvaluator

        evaluator = FixedRLEvaluator(
            data_dir=args.admitted_rl_dir,
            out_dir=args.fixed_eval_out,
            tok=tok,
            per_track=args.fixed_eval_per_track,
            knowledge_db=args.knowledge_db,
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

    start_step = 0
    rollout_round = 0
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        if isinstance(state.get("kl_controller"), dict):
            kl_controller.load_state_dict(state["kl_controller"])
        start_step = int(state["step"])
        rollout_round = int(state.get("rollout_round", start_step))
        rng.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if state.get("cuda_rng") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        warp_path = args.resume_checkpoint / "warp_state.safetensors"
        if warp_anchor is not None and warp_path.is_file():
            warp_anchor.load_state_dict_tensors(load_file(str(warp_path), device="cpu"))
        print(
            f"[resume] {args.resume_checkpoint} at step {start_step}, round {rollout_round} "
            f"(kl_beta={kl_controller.beta:.4f}, verified_replay={len(verified_replay)})",
            flush=True,
        )

        del state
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
        f"sampling=(T={args.temperature:g},p={args.top_p:g},k={args.top_k}) "
        f"adaptive_graph_stop={args.adaptive_graph_stop} "
        f"adaptive_graph_stop_k3={args.adaptive_graph_stop_k3} "
        f"overlap_grading={args.overlap_grading} "
        f"reference_tokens={args.policy_reference_tokens} prompt_limit={'per-task' if task_budget else prompt_limit} "
        f"hmr={enable_hmr} r3={replay_moe} router_lrx={args.router_lr_scale:g} "
        f"max_pack={args.max_pack_tokens} warp={warp_anchor is not None} "
        f"wave={args.tasks_per_step}x{args.group_size}={args.tasks_per_step * args.group_size} "
        f"direct_answer_prob={args.direct_answer_prob} max_turns={args.max_turns} "
        f"turn_budget_policy={args.turn_budget_policy} max_turn_tokens={args.max_turn_tokens} "
        f"max_truncation_retries={args.max_truncation_retries} "
        f"max_episode_tokens={args.max_episode_tokens} "
        f"ppo_epochs={args.ppo_epochs} k_schedule={[k.label for k in k_schedule]} bptt={args.bptt_loops}",
        flush=True,
    )
    if isinstance(sampler, StratifiedCompetenceRLSampler):
        print(f"[RL v3 curriculum] {json.dumps(sampler.track_summary())}", flush=True)

    t0 = time.monotonic()
    deadline = math.inf if args.time_limit_hours is None else t0 + args.time_limit_hours * 3600.0
    step = start_step
    start_round = rollout_round
    last_saved_round = rollout_round
    empty_rounds = int(round_state.get("empty_rounds", 0))
    k_item = k_schedule[int(round_state.get("k_schedule_index", 0))]
    engine.sweep2_num_loops = k_item.num_loops
    engine.sweep2_early_stop_eps = k_item.early_stop_eps
    tasks_per_step = args.tasks_per_step
    use_kl_probes = args.kl_beta > 0.0 and args.kl_target > 0.0
    kl_probe_episodes: list[dict[str, Any]] = round_state.get("kl_probe_episodes", [])
    verified_replay_rng = random.Random(args.seed + 31337 + rollout_round)
    if "verified_replay_rng" in round_state:
        verified_replay_rng.setstate(round_state["verified_replay_rng"])
    total_generated = int(round_state.get("total_generated", 0))
    total_effective = int(round_state.get("total_effective", 0))
    last_eval_step = int(eval_state.get("last_completed_step", -1))
    del round_state
    stop_requested = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    def save_progress() -> Path:
        nonlocal last_saved_round
        checkpoint = _save_rl_checkpoint(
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
            rollout_round=rollout_round,
            sft_replay=sft_replay,
            cpt_replay=cpt_replay,
            round_state={
                "empty_rounds": empty_rounds,
                "k_schedule_index": k_schedule.index(k_item),
                "kl_probe_episodes": [
                    {"input_ids": ep["input_ids"], "target_mask": ep["target_mask"]}
                    for ep in kl_probe_episodes
                ] if empty_rounds else [],
                "verified_replay": verified_replay.state_dict(),
                "verified_replay_rng": verified_replay_rng.getstate(),
                **({"general_replay_filter": filter_config} if filter_config is not None else {}),
                "targeted_replay": targeted_replay.state_dict() if targeted_replay is not None else None,
                "replay_practice": practice.state_dict() if practice is not None else None,
                "turn_budget": {
                    "policy": args.turn_budget_policy,
                    "ceiling": args.max_turn_tokens,
                    "max_truncation_retries": args.max_truncation_retries,
                },
                "verified_replay_config": {
                    "capacity": verified_replay.capacity,
                    "max_episode_tokens": verified_replay.max_episode_tokens,
                    **({"stratified_online_replay": True} if verified_replay.stratified else {}),
                },
                "total_generated": total_generated,
                "total_effective": total_effective,
                "fixed_eval": {
                    "every": args.fixed_eval_every,
                    "per_track": args.fixed_eval_per_track,
                    "out_dir": str(args.fixed_eval_out.resolve()),
                    "last_completed_step": last_eval_step,
                },
            },
        )
        last_saved_round = rollout_round
        return checkpoint

    def evaluation_due() -> bool:
        return (
            args.fixed_eval_every > 0
            and step > 0
            and step % args.fixed_eval_every == 0
            and step > last_eval_step
            and empty_rounds == 0
        )

    def evaluate_checkpoint(checkpoint: Path) -> None:
        nonlocal last_eval_step
        if evaluator is None or stop_requested or time.monotonic() >= deadline:
            return
        result = evaluator.evaluate(
            checkpoint=checkpoint,
            engine=engine,
            resources=resources,
            dev=dev,
            adaptive_graph_stop=args.adaptive_graph_stop,
            should_stop=lambda: stop_requested or time.monotonic() >= deadline,
        )
        if result is not None:
            last_eval_step = step
            print(f"[fixed-eval] step={step} {json.dumps(result['overall'])}", flush=True)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

    previous_handler = signal.signal(signal.SIGTERM, request_stop)
    try:
        # Evaluation is idempotent for a given checkpoint. A stop after the
        # atomic save but before publication of its report resumes here.
        if args.resume_checkpoint is not None and (args.fixed_eval_on_resume or evaluation_due()):
            evaluate_checkpoint(args.resume_checkpoint)
        while step < args.max_steps and not stop_requested and time.monotonic() < deadline:
            round_start = time.monotonic()
            rollout_round += 1
            lr_scale = cosine_warmup_lr_scale(
                step + 1, args.max_steps, warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio
            )

            if empty_rounds == 0:
                k_item = rng.choice(k_schedule)
                engine.sweep2_num_loops = k_item.num_loops
                engine.sweep2_early_stop_eps = k_item.early_stop_eps
                kl_probe_episodes = []

            signal_groups: list[tuple[list[dict[str, Any]], list[float], list[list[float]]]] = []
            all_wave_eps: list[dict[str, Any]] = []
            wave_tasks: list[dict[str, Any]] = []
            by_track: dict[str, dict[str, int]] = {}
            by_source: dict[str, dict[str, int]] = {}
            by_turn_budget: dict[str, dict[str, int]] = {}
            practice_groups: list[dict[str, Any]] = []
            timing: dict[str, float] = {}
            signal_stats = []
            band_groups = [0] * len(SUCCESS_BAND_WEIGHTS)
            band_mixed = [0] * len(SUCCESS_BAND_WEIGHTS)
            skipped_prompts = 0
            long_prompts = 0
            attempts = 0
            max_attempts = 1 + max(0, int(args.max_resample_attempts))
            target_sig = (
                min(tasks_per_step, int(args.min_signal_groups))
                if int(args.min_signal_groups) > 0
                else max(1, tasks_per_step // 2)
            )

            for attempt in range(max_attempts):
                attempts = attempt + 1
                batch_tasks, prompts, skipped = _sample_intact_prompts(
                    sampler, tok, tasks_per_step, prompt_limit,
                    rng=rng, direct_answer_prob=args.direct_answer_prob,
                    task_budget=task_budget, turn_budget_policy=args.turn_budget_policy,
                )
                skipped_prompts += skipped
                grouped_eps = _rollout_by_length(
                    engine, tok, batch_tasks, prompts, resources,
                    args=args,
                    eos_ids=eos_ids,
                    dev=dev,
                    seed=args.seed + rollout_round * 1009 + attempt * 131,
                    timing=timing,
                )
                if use_kl_probes and not kl_probe_episodes:
                    # Commit to one draw from each original prompt before reward filtering.
                    # Keep these probes across empty rounds, even if every draw failed.
                    kl_probe_episodes = [grp[0] for grp in grouped_eps]
                wave_tasks.extend(batch_tasks)
                for t_obj, grp in zip(batch_tasks, grouped_eps):
                    all_wave_eps.extend(grp)
                    rew = [float(ep["reward"]) for ep in grp]
                    sampler.record_outcome(t_obj, rew)
                    if targeted_replay is not None:
                        targeted_replay.record_outcome(t_obj, rew)
                    verified_replay.consider_group(t_obj, grp, step=step, rollout_round=rollout_round)
                    ep_advs, turn_advs, sig = compute_turn_credit_advantages(
                        rew,
                        grp,
                        turn_credit_beta=args.turn_credit_beta,
                        ahpo_neg_scale_min=args.ahpo_neg_scale_min,
                    )
                    source = t_obj.get("source_dataset") or t_obj.get("source_id") or "unknown"
                    source_counts = by_source.setdefault(source, {})
                    if "curriculum_band" in t_obj:
                        # Use the pre-outcome band; the EMA may have just moved.
                        band = t_obj["curriculum_band"]
                        band_groups[band] += 1
                        band_mixed[band] += int(sig)
                    mode = "direct" if t_obj["direct_answer"] else "tools"
                    counts = by_track.setdefault(f"{t_obj['rl_track']}:{mode}", {})
                    cap = grp[0]["turn_token_limit"]
                    long_prompts += int(grp[0]["prompt_tokens"] + cap > args.max_episode_tokens)
                    budget_counts = by_turn_budget.setdefault(str(cap), {})
                    breakdown = (counts, budget_counts, source_counts)
                    detail = _curriculum_group_detail(t_obj, mode, cap, practice)
                    if detail is not None:
                        practice_groups.append(detail)
                        breakdown += (detail,)
                    if sig:
                        signal_groups.append((grp, ep_advs, turn_advs))
                        signal_stats.append(breakdown)
                    for summary in breakdown:
                        summary["groups"] = summary.get("groups", 0) + 1
                        summary["mixed"] = summary.get("mixed", 0) + int(sig)
                        summary["all_wrong"] = summary.get("all_wrong", 0) + int(not any(rew))
                        summary["episodes"] = summary.get("episodes", 0) + len(grp)
                        summary["correct"] = summary.get("correct", 0) + int(sum(rew))
                        summary.setdefault("effective_groups", 0)
                        summary.setdefault("policy_tokens", 0)
                    _record_turn_usage(grp, *breakdown)
                    _record_behavior(grp, t_obj["rl_track"], *breakdown)
                if len(signal_groups) >= target_sig or stop_requested or time.monotonic() >= deadline:
                    break

            timing["rollout_s"] = time.monotonic() - round_start
            _set_optimizer_lr_scale(optimizer, base_lrs, lr_scale)

            cur_kl_beta = kl_controller.beta if args.kl_beta > 0.0 else 0.0
            policy_tokens_by_group: list[int] = []
            pg_loss_val, policy_toks, rep_loss_val, did_update, step_metrics = _run_wave_ppo_updates(
                engine,
                optimizer,
                signal_groups,
                sft_replay=sft_replay,
                sft_replay_weight=args.sft_replay_weight,
                cpt_replay=cpt_replay,
                cpt_replay_weight=args.cpt_replay_weight,
                targeted_replay=targeted_replay,
                policy_tokens_by_group=policy_tokens_by_group,
                verified_replay=verified_replay,
                verified_replay_weight=args.verified_rl_replay_weight,
                replay_rng=verified_replay_rng,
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
                policy_reference_tokens=args.policy_reference_tokens,
                kl_probe_episodes=kl_probe_episodes,
                kl_probe_seed=args.seed + step,
                sapo_tau_pos=args.sapo_tau_pos,
                sapo_tau_neg=args.sapo_tau_neg,
                tis_cap=args.tis_cap,
                mis_threshold=args.mis_threshold,
                max_pack_tokens=args.max_pack_tokens,
                enable_hmr=enable_hmr,
                replay_moe=replay_moe,
            )
            # All PPO epochs have finished. Release gradient storage before
            # allocating the next rollout or fixed evaluation's decode caches.
            optimizer.zero_grad(set_to_none=True)

            for stats, tokens in zip(signal_stats, policy_tokens_by_group, strict=True):
                for summary in stats:
                    summary["effective_groups"] += int(tokens > 0)
                    summary["policy_tokens"] += tokens
            policy_updated = did_update and policy_toks > 0.0
            if policy_updated:
                step += 1
                empty_rounds = 0
                if "control_kl" in step_metrics:
                    kl_controller.update(step_metrics["control_kl"])
            else:
                empty_rounds += 1

            if did_update and warp_anchor is not None:
                warp_anchor.update_ema(engine, async_cpu=True)
                if policy_updated and args.warp_refresh_every > 0 and step % args.warp_refresh_every == 0:
                    warp_anchor.refresh_slerp_anchor()

            if rollout_round % 25 == 0:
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
            generated_tokens = sum(bucket["tokens"] for bucket in by_track.values())
            effective_groups = int(step_metrics.get("effective_groups", 0)) if policy_updated else 0
            total_generated += generated_tokens
            total_effective += effective_groups
            round_s = time.monotonic() - round_start
            timing["update_s"] = round_s - timing["rollout_s"]
            log_rec = {
                "step": step,
                "rollout_round": rollout_round,
                "turn_budget_policy": args.turn_budget_policy,
                "max_truncation_retries": args.max_truncation_retries,
                "consecutive_cut_episodes": sum(bucket["consecutive_cut_episodes"] for bucket in by_track.values()),
                "adaptive_graph_stop": args.adaptive_graph_stop,
                "adaptive_graph_stop_k3": args.adaptive_graph_stop_k3,
                "overlap_grading": args.overlap_grading,
                "by_turn_budget": by_turn_budget,
                "timing": {key: round(value, 4) for key, value in timing.items()},
                "empty_rounds": empty_rounds,
                "long_prompts": long_prompts,
                "skipped_prompts": skipped_prompts,
                "generated_tokens": generated_tokens,
                "signal_groups_per_mtok": round(1e6 * len(signal_groups) / max(1, generated_tokens), 4),
                "effective_groups": effective_groups,
                "effective_groups_per_mtok": round(1e6 * effective_groups / max(1, generated_tokens), 4),
                "effective_policy_tokens": int(step_metrics.get("effective_tokens", 0)),
                "total_generated": total_generated,
                "total_effective": total_effective,
                "total_effective_groups_per_mtok": round(1e6 * total_effective / max(1, total_generated), 4),
                "round_s": round(round_s, 3),
                "generated_tokens_per_second": round(generated_tokens / max(round_s, 1e-6), 2),
                "tracks": tracks_seen,
                "by_track": by_track,
                "by_source": by_source,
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
                "updated": int(policy_updated),
                "replay_only_update": int(did_update and not policy_updated),
                "turns": round(mean_t, 2),
                "tools": round(mean_tools, 2),
                "protocol_errors": sum(ep["protocol_errors"] for ep in all_wave_eps),
                "ended_on_tool_call": sum(ep["ended_on_tool_call"] for ep in all_wave_eps),
                "policy_toks": int(policy_toks),
                "verified_buffer": len(verified_replay),
                "microbatches": int(step_metrics.get("microbatches", 0)),
                "pg_loss": round(pg_loss_val, 5),
                "rep_loss": round(rep_loss_val, 5),
                "kl": round(step_metrics.get("kl_div", 0.0), 5),
                "control_kl": step_metrics.get("control_kl"),
                "kl_beta_used": cur_kl_beta,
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
                "token_trunc_rate": round(wave_diag["token_trunc_rate"], 4),
                "budget_exhausted_rate": round(wave_diag["budget_exhausted_rate"], 4),
                "lean_waterfall_rate": round(wave_diag["lean_waterfall_rate"], 4),
                "ppo_ep": int(step_metrics.get("ppo_epochs_run", 0)),
                "lr_scale": round(lr_scale, 4),
                "gnorm": round(step_metrics.get("grad_norm", 0.0), 3),
                "vram_gib": round(vram_gib, 2),
                "elapsed_s": round(time.monotonic() - t0, 1),
            }
            for name in ("policy_scale", "first_grad_norm", "sft_ce", "cpt_ce", "online_ce", "weighted_replay_ce"):
                if name in step_metrics:
                    log_rec[name] = round(step_metrics[name], 7)
            if "online_candidates" in step_metrics:
                log_rec["online_candidates"] = int(step_metrics["online_candidates"])
                log_rec["online_sampled"] = int(step_metrics["online_sampled"])
            if verified_replay.stratified:
                log_rec["online_replay"] = verified_replay.take_round_metrics()
            if replay_filter is not None:
                log_rec["general_replay_filter"] = {
                    "content_sha256": replay_filter.content_sha256,
                    "used": "sft_ce" in step_metrics and (targeted_replay is None or not targeted_replay.last_batch),
                    "sft_rows_skipped": sft_replay.rows_skipped,
                    "sft_failed_turns_masked": sft_replay.failed_turns_masked,
                    "short_dialogue_rows_skipped": sft_replay.short_dialogue_rows_skipped,
                    "cpt_tokens_skipped": cpt_replay.tokens_skipped,
                }
                sft_replay.rows_skipped = 0
                sft_replay.failed_turns_masked = 0
                sft_replay.short_dialogue_rows_skipped = 0
                cpt_replay.tokens_skipped = 0
            if targeted_replay is not None and did_update:
                log_rec["targeted_replay"] = targeted_replay.last_batch
                if practice is not None and "sft_ce" in step_metrics:
                    practice.record_sft(targeted_replay.last_sft_records)
            if isinstance(sampler, StratifiedCompetenceRLSampler):
                log_rec["curriculum"] = {
                    "target": list(SUCCESS_BAND_WEIGHTS),
                    "groups": band_groups,
                    "mixed": band_mixed,
                    "available_buckets": sampler.band_counts(),
                }
                if practice is not None or practice_groups:
                    log_rec["curriculum"]["practice"] = practice_groups
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(log_rec) + "\n")

            if rollout_round % args.log_every == 0 or rollout_round == start_round + 1:
                sig_pct = 100.0 * (step - start_step) / (rollout_round - start_round)
                control_kl = step_metrics.get("control_kl")
                control_kl_text = "n/a" if control_kl is None else f"{control_kl:.4f}"
                print(
                    f"step={step}/{args.max_steps} round={rollout_round} updated={sig_pct:.0f}% "
                    f"sig={len(signal_groups)}/{len(wave_tasks)} effective={effective_groups} "
                    f"skipped={skipped_prompts} long={long_prompts} "
                    f"{k_item.label} effK={mean_k:.2f} pass={pass_rate:.2f} r={mean_r:.3f} "
                    f"graph_skipped_tails={timing.get('graph_skipped_tails', 0)} "
                    f"graph_skipped_k4={timing.get('graph_skipped_k4', 0)} "
                    f"turns={mean_t:.2f} tools={mean_tools:.2f} leaks={cot_leaks} "
                    f"pg={pg_loss_val:.4f} kl={step_metrics.get('kl_div', 0.0):.4f}(b={kl_controller.beta:.3f}) "
                    f"control_kl={control_kl_text} "
                    f"tim={step_metrics.get('kl_rollout_train', 0.0):+.4f} ent={wave_diag['rollout_entropy']:.2f} "
                    f"uniq={wave_diag['unique_resp_ratio']:.2f} "
                    f"clip={step_metrics.get('clip_frac', 0.0):.2f} rep={rep_loss_val:.4f} "
                    f"lrx={lr_scale:.2f} vram={vram_gib:.2f}GiB elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )

            if args.max_empty_rounds and empty_rounds >= args.max_empty_rounds:
                save_progress()
                raise RuntimeError(
                    f"No effective policy update for {empty_rounds} rounds at step {step}. "
                    f"Check sig_groups, mis_drop_frac and trunc_rate in {metrics_path}."
                )
            save_by_step = policy_updated and (step == 1 or step % args.save_every == 0)
            save_by_round = args.save_every_rounds > 0 and rollout_round - last_saved_round >= args.save_every_rounds
            first_migrated_round = rollout_round == start_round + 1 and (
                args.migrate_curriculum or args.extend_targeted_replay or migrate_online_replay or migrate_replay_filters
            )
            save_for_eval = policy_updated and evaluation_due()
            if save_by_step or save_by_round or first_migrated_round or save_for_eval:
                checkpoint = save_progress()
                if save_for_eval:
                    evaluate_checkpoint(checkpoint)

        if rollout_round > last_saved_round:
            save_progress()
        reason = "signal" if stop_requested else ("max_steps" if step >= args.max_steps else "time_limit")
        print(f"[stop] reason={reason} step={step} round={rollout_round}", flush=True)

        if args.export_pareto_dir is not None and warp_anchor is not None and step >= args.max_steps:
            n_exp = _export_pareto_atomically(
                engine,
                warp_anchor,
                args.export_pareto_dir,
                step=step,
                bridge_parent=bridge_parent,
                alpha=args.export_pareto_alpha,
                source_run=args.out_dir,
            )
            print(
                f"[export-pareto] {args.export_pareto_dir} ({n_exp} tensors, alpha={args.export_pareto_alpha})",
                flush=True,
            )
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        if warp_anchor is not None:
            warp_anchor.close()
        resources.close()
        close_all_lean_lsp_workers()


if __name__ == "__main__":
    main()

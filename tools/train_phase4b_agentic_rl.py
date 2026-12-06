"""Dedicated Phase 4B Zero-Idle Async Sandbox & Harness-Randomized Agentic RL trainer.

Standalone implementation (zero coupling to `tools/train_omni_modal.py` or `tools/train_phase4_rlvr.py`):
  - Multiplexed In-Flight Multi-Turn Rollouts: Steps all GPU-ready trajectories while
    other trajectories execute isolated Python inside `/dev/shm` via `AsyncMicroSandboxPool`
    (`forkserver`), eliminating GPU idle stalls.
  - Protocol & OS Harness Randomization (`src.agentic_rl.HarnessSpec`): Randomizes
    `json_function` | `xml_tag` | `fenced_directive` tool schemas and `linux_posix` |
    `windows_powershell` (`C:\\Users\\Agent\\workspace`) path/error semantics per RLOO group.
  - Parametric Anti-Memorization & Sub-ms Knowledge Retrieval: Pairs `ParametricVariantGenerator`
    (adaptive competence-edge difficulty `1..3`) + optional closed-form math tasks with
    `OfflineKnowledgeSearch` (`11,049` theorem/API docs in SQLite FTS5, `< 1 ms` lookup).
  - Game-Theoretic Non-Negative Search-Toll RLOO (`score_agentic_episode`): Zeroes lazy
    abstention, multi-submit brute-forcing, and `<think>` leaks while charging a small
    conditional search toll (`0.02`) only on verified correct solutions.
  - Action-Only `Sweep2Gather` Masking + Full 3-Shield Anti-Forgetting Stack (Pinned Host
    WARP Slerp + Asymmetric Clip-Higher & Schulman KL + SFT/CPT Co-Training + Pillar-4
    Workspace Parameter Isolation) and `376`-tensor `exported-parent/` publication.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, wait
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agentic_rl import (  # noqa: E402
    DEFAULT_KNOWLEDGE_DB,
    AsyncMicroSandboxPool,
    HarnessSpec,
    OfflineKnowledgeSearch,
    ParametricVariantGenerator,
    parse_harness_action,
    render_harness_system_prompt,
    sample_harness_spec,
    score_agentic_episode,
    update_curriculum_difficulty,
)
from src.phase_trainer_common import (  # noqa: E402
    DEFAULT_DONOR_DIR,
    DEFAULT_PARENT_MANIFEST,
    DEFAULT_WHISPER_DIR,
    append_progress,
    build_omni_modal_model,
    build_optimizer,
    compute_supervised_replay_loss,
    export_filtered_parent_checkpoint,
    load_warmstart_model_weights,
    prune_old_checkpoints,
    resolve_recorded_checkpoint,
    sample_top_p,
)
from src.rlvr_core import (  # noqa: E402
    HostWARPAnchorBuffer,
    compute_rloo_advantages,
    configure_phase4_rlvr_parameters,
    sharded_rloo_kl_loss,
    sharded_selected_logprobs,
)
from src.rlvr_verifiers import has_explicit_cot_leak  # noqa: E402
from tools import resource_guard  # noqa: E402

DEFAULT_TASKS_JSONL = Path(
    "/data/turing-language-lab/omni-modal/prepared-v3/phase-4b-agentic/tasks.jsonl"
)
FALLBACK_TASKS_JSONL = Path(
    "/data/turing-language-lab/omni-modal/prepared-v3/phase-4-rlvr/tasks.jsonl"
)
DEFAULT_SFT_REPLAY_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-2")
DEFAULT_CPT_REPLAY_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-2b-32k")
FROZEN_OMNI_ENCODER_PREFIXES = (
    "vision.patch_embed.",
    "vision.pos_embed",
    "vision.blocks.",
    "audio.encoder.",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("start", "resume"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--init-from-checkpoint",
        type=Path,
        default=None,
        help="Base Omni parent checkpoint (e.g. parents/phase4-rlvr-final or parents/phase2b-agent-2500).",
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--knowledge-db", type=Path, default=DEFAULT_KNOWLEDGE_DB)
    parser.add_argument("--tasks-jsonl", type=Path, default=DEFAULT_TASKS_JSONL)
    parser.add_argument(
        "--parametric-ratio",
        type=float,
        default=0.35,
        help="Fraction of prompt groups drawn from ParametricVariantGenerator vs curated Phase 4B agentic tasks.",
    )
    parser.add_argument("--sft-replay-dir", type=Path, default=DEFAULT_SFT_REPLAY_DIR)
    parser.add_argument("--cpt-replay-dir", type=Path, default=DEFAULT_CPT_REPLAY_DIR)
    parser.add_argument("--parent-manifest", type=Path, default=DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=DEFAULT_WHISPER_DIR)
    parser.add_argument("--max-updates", type=int, default=1500)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--prompts-per-step", type=int, default=2)
    parser.add_argument(
        "--oversubscribe-groups",
        type=int,
        default=2,
        help="Extra concurrent groups in flight so GPU keeps generating while sandboxes execute.",
    )
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--max-turn-tokens", type=int, default=256)
    parser.add_argument("--max-episode-tokens", type=int, default=3072)
    parser.add_argument("--sandbox-workers", type=int, default=6)
    parser.add_argument("--sandbox-timeout", type=float, default=2.0)
    parser.add_argument("--search-toll", type=float, default=0.02)
    parser.add_argument("--min-correct-reward", type=float, default=0.70)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=1.5e-6)
    parser.add_argument("--source-lr-scale", type=float, default=0.2)
    parser.add_argument("--lexical-lr-scale", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eps-low", type=float, default=0.20)
    parser.add_argument("--eps-high", type=float, default=0.28)
    parser.add_argument("--kl-beta", type=float, default=0.03)
    parser.add_argument("--sft-replay-weight", type=float, default=0.15)
    parser.add_argument("--cpt-replay-weight", type=float, default=0.05)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--slerp-alpha", type=float, default=0.50)
    parser.add_argument("--anchor-refresh-interval", type=int, default=150)
    parser.add_argument("--final-pareto-alpha", type=float, default=0.75)
    parser.add_argument("--replay-batch-tokens", type=int, default=4096)
    parser.add_argument("--max-image-dim", type=int, default=640)
    parser.add_argument("--optimizer", choices=("adamw8bit", "adamw"), default="adamw8bit")
    parser.add_argument("--save-interval", type=int, default=300)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--unit", type=str, default=None)
    parser.add_argument("--maximum", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> None:
    def fail(msg: str) -> None:
        if parser is not None:
            parser.error(msg)
        raise ValueError(msg)

    if (args.unit is None) != (args.maximum is None):
        fail("--unit and --maximum must be provided together")
    if args.maximum is not None and args.maximum <= 0:
        fail("--maximum must be positive")
    if args.mode == "start" and args.init_from_checkpoint is None and not args.dry_run:
        fail("--mode start requires --init-from-checkpoint")
    if args.mode == "resume" and args.checkpoint_dir is None:
        fail("--mode resume requires --checkpoint-dir")
    if args.group_size < 2:
        fail("--group-size must be >= 2 for RLOO")
    if args.prompts_per_step < 1 or args.oversubscribe_groups < 0:
        fail("--prompts-per-step >= 1 and --oversubscribe-groups >= 0 required")
    if not (0.0 <= args.parametric_ratio <= 1.0):
        fail("--parametric-ratio must be in [0, 1]")
    if args.max_turns < 1 or args.max_turn_tokens < 16 or args.max_episode_tokens < 128:
        fail("invalid multi-turn token/step budgets")
    if args.sandbox_workers < 1 or args.sandbox_timeout <= 0.0:
        fail("--sandbox-workers >= 1 and --sandbox-timeout > 0 required")
    if args.temperature <= 0.0 or not (0.0 < args.top_p <= 1.0):
        fail("--temperature > 0 and --top-p in (0, 1] required")
    if args.lr <= 0.0 or args.source_lr_scale < 0.0 or args.lexical_lr_scale < 0.0:
        fail("invalid learning rate scales")
    if not (0.0 <= args.ema_decay < 1.0) or not (0.0 <= args.slerp_alpha <= 1.0):
        fail("invalid WARP EMA/Slerp parameters")
    if not (0.0 <= args.final_pareto_alpha <= 1.0):
        fail("--final-pareto-alpha must be in [0, 1]")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def resolve_init_checkpoint(args: argparse.Namespace) -> Path | None:
    return resolve_recorded_checkpoint(
        args.init_from_checkpoint,
        mode=args.mode,
        resume_checkpoint_dir=args.checkpoint_dir,
        contract_keys=("init_from_checkpoint",),
    )


def build_phase4b_contract(args: argparse.Namespace, init_ckpt: Path | None) -> dict[str, Any]:
    return {
        "schema": "omni-phase4b-agentic-rl-contract-v1",
        "phase": "4b",
        "init_from_checkpoint": str(init_ckpt) if init_ckpt is not None else None,
        "knowledge_db": str(args.knowledge_db),
        "tasks_jsonl": str(args.tasks_jsonl),
        "parametric_ratio": float(args.parametric_ratio),
        "group_size": int(args.group_size),
        "prompts_per_step": int(args.prompts_per_step),
        "oversubscribe_groups": int(args.oversubscribe_groups),
        "max_turns": int(args.max_turns),
        "max_turn_tokens": int(args.max_turn_tokens),
        "max_episode_tokens": int(args.max_episode_tokens),
        "search_toll": float(args.search_toll),
        "min_correct_reward": float(args.min_correct_reward),
        "lr": float(args.lr),
        "source_lr_scale": float(args.source_lr_scale),
        "lexical_lr_scale": float(args.lexical_lr_scale),
        "eps_low": float(args.eps_low),
        "eps_high": float(args.eps_high),
        "kl_beta": float(args.kl_beta),
        "sft_replay_weight": float(args.sft_replay_weight),
        "cpt_replay_weight": float(args.cpt_replay_weight),
        "ema_decay": float(args.ema_decay),
        "slerp_alpha": float(args.slerp_alpha),
        "anchor_refresh_interval": int(args.anchor_refresh_interval),
        "final_pareto_alpha": float(args.final_pareto_alpha),
    }


def build_multiturn_supervision_arrays(
    seqs: list[list[int]],
    assistant_spans_per_ep: list[list[tuple[int, int]]],
    advantages: list[float],
) -> tuple[list[int], list[bool], list[int], list[float]]:
    """Build flat packed `input_ids`, `pred_mask`, `targets`, and `token_advantages`.

    For each assistant span `(start, end)` (`0 < start < end <= len(seq)`):
      - Positions `[start - 1 .. end - 2]` within that episode have `pred_mask = True`.
      - Supervised targets are `seq[start : end]`.
      - System prompts, user prompts, and `[Observation]` blocks remain `pred_mask = False`.
    """
    if not (len(seqs) == len(assistant_spans_per_ep) == len(advantages)):
        raise ValueError("mismatched trajectory count in build_multiturn_supervision_arrays")
    flat_ids: list[int] = []
    pred_mask: list[bool] = []
    targets: list[int] = []
    token_advs: list[float] = []

    for seq, spans, adv in zip(seqs, assistant_spans_per_ep, advantages):
        ln = len(seq)
        ep_mask = [False] * ln
        prev_end = 0
        for start, end in spans:
            if not (0 < start < end <= ln) or start < prev_end:
                raise ValueError(f"invalid or overlapping assistant span {(start, end)} for len={ln}")
            for pos in range(start - 1, end - 1):
                ep_mask[pos] = True
            seg = seq[start:end]
            targets.extend(seg)
            token_advs.extend([float(adv)] * len(seg))
            prev_end = end
        flat_ids.extend(seq)
        pred_mask.extend(ep_mask)

    return flat_ids, pred_mask, targets, token_advs


@dataclass
class _InFlightEpisode:
    group_idx: int
    rollout_idx: int
    harness: HarnessSpec
    verifier: str
    gold_answer: str
    test_code: str
    family: str
    seq: list[int]
    cur_turn_start: int
    cur_turn_tokens: int = 0
    turn_count: int = 0
    num_searches: int = 0
    assistant_spans: list[tuple[int, int]] = field(default_factory=list)
    assistant_turns: list[str] = field(default_factory=list)
    submitted_answers: list[str] = field(default_factory=list)
    state: str = "ready_gen"  # "ready_gen" | "waiting_sandbox" | "done"
    sandbox_future: Future[str] | None = None
    verify_future: Future[bool] | None = None
    code_passed: bool | None = None


def format_initial_agentic_prefix(
    tokenizer: Any,
    harness: HarnessSpec,
    problem_prompt: str,
) -> list[int]:
    from tools.prepare_omni_dataset import IM_END, IM_START

    sys_text = render_harness_system_prompt(harness)
    chat = (
        f"{IM_START}system\n{sys_text}{IM_END}\n"
        f"{IM_START}user\n{problem_prompt.strip()}{IM_END}\n"
        f"{IM_START}assistant\n"
    )
    return tokenizer.encode(chat, add_special_tokens=False)


def append_observation_turn(
    tokenizer: Any,
    ep: _InFlightEpisode,
    header: str,
    body: str,
    *,
    max_episode_tokens: int,
) -> None:
    from tools.prepare_omni_dataset import IM_END, IM_START

    obs_block = f"\n{IM_START}user\n[{header}]\n{body.strip()}{IM_END}\n{IM_START}assistant\n"
    obs_ids = tokenizer.encode(obs_block, add_special_tokens=False)
    if len(ep.seq) + len(obs_ids) + 16 >= max_episode_tokens:
        ep.state = "done"
        return
    ep.seq.extend(obs_ids)
    ep.cur_turn_start = len(ep.seq)
    ep.cur_turn_tokens = 0
    ep.state = "ready_gen"


def rollout_multiplexed_agentic_groups(
    omni: Any,
    tokenizer: Any,
    group_specs: list[dict[str, Any]],
    sandbox_pool: AsyncMicroSandboxPool,
    kb: OfflineKnowledgeSearch | None,
    *,
    group_size: int,
    max_turns: int,
    max_turn_tokens: int,
    max_episode_tokens: int,
    sandbox_timeout: float,
    search_toll: float,
    min_correct_reward: float,
    temperature: float,
    top_p: float,
    device: Any,
) -> list[dict[str, Any]]:
    """Execute `len(group_specs) * group_size` multi-turn episodes with zero-idle sandbox multiplexing."""
    import torch
    import torch.nn.functional as F
    from src.omni_core import build_packed_metadata, build_sweep2_schedule

    eos_id = int(tokenizer.eos_token_id)
    lm_weight = omni.engine.core.lm_head.weight

    episodes: list[_InFlightEpisode] = []
    for g_idx, g_spec in enumerate(group_specs):
        harness: HarnessSpec = g_spec["harness"]
        prefix_ids = format_initial_agentic_prefix(tokenizer, harness, g_spec["prompt"])
        for r_idx in range(group_size):
            episodes.append(
                _InFlightEpisode(
                    group_idx=g_idx,
                    rollout_idx=r_idx,
                    harness=harness,
                    verifier=str(g_spec.get("verifier") or "math"),
                    gold_answer=str(g_spec.get("gold_answer") or ""),
                    test_code=str(g_spec.get("test_code") or ""),
                    family=str(g_spec["family"]),
                    seq=list(prefix_ids),
                    cur_turn_start=len(prefix_ids),
                )
            )

    def _harvest_completed_sandboxes(block_if_none_ready: bool) -> None:
        waiting = [e for e in episodes if e.state == "waiting_sandbox" and e.sandbox_future is not None]
        if not waiting:
            return
        if block_if_none_ready:
            futs = [e.sandbox_future for e in waiting if e.sandbox_future is not None]
            wait(futs, return_when=FIRST_COMPLETED)
        for ep in waiting:
            fut = ep.sandbox_future
            if fut is not None and fut.done():
                ep.sandbox_future = None
                try:
                    obs_out = fut.result()
                except Exception as exc:  # pragma: no cover
                    obs_out = f"SandboxRuntimeError: {exc}"
                if ep.turn_count >= max_turns:
                    ep.state = "done"
                else:
                    append_observation_turn(
                        tokenizer,
                        ep,
                        "Sandbox Output",
                        obs_out,
                        max_episode_tokens=max_episode_tokens,
                    )

    with torch.no_grad():
        omni.eval()
        while True:
            _harvest_completed_sandboxes(block_if_none_ready=False)
            ready = [e for e in episodes if e.state == "ready_gen"]
            if not ready:
                if any(e.state == "waiting_sandbox" for e in episodes):
                    _harvest_completed_sandboxes(block_if_none_ready=True)
                    ready = [e for e in episodes if e.state == "ready_gen"]
                if not ready:
                    break

            lengths = [len(e.seq) for e in ready]
            flat_ids = torch.tensor(
                [tok for e in ready for tok in e.seq], dtype=torch.long, device=device
            )
            packed = build_packed_metadata(lengths, device)
            last_mask = torch.zeros(flat_ids.numel(), dtype=torch.bool, device=device)
            offset = 0
            for ln in lengths:
                last_mask[offset + ln - 1] = True
                offset += ln
            schedule = build_sweep2_schedule(packed, last_mask)
            hidden = omni.forward_packed(
                flat_ids,
                packed,
                schedule,
                vision_output=None,
                audio_output=None,
            )
            last_h = hidden[schedule.loss_subindices]
            logits = F.linear(last_h, lm_weight)
            next_tokens = sample_top_p(logits, temperature=temperature, top_p=top_p).tolist()

            for ep, nt_raw in zip(ready, next_tokens):
                nt = int(nt_raw)
                ep.seq.append(nt)
                ep.cur_turn_tokens += 1

                hit_eos = nt == eos_id
                hit_turn_cap = ep.cur_turn_tokens >= max_turn_tokens
                hit_ep_cap = len(ep.seq) >= max_episode_tokens
                if not (hit_eos or hit_turn_cap or hit_ep_cap):
                    continue

                span_end = len(ep.seq)
                if span_end > ep.cur_turn_start:
                    ep.assistant_spans.append((ep.cur_turn_start, span_end))
                body_slice = (
                    ep.seq[ep.cur_turn_start : span_end - 1]
                    if hit_eos
                    else ep.seq[ep.cur_turn_start : span_end]
                )
                turn_text = tokenizer.decode(body_slice, skip_special_tokens=False)
                ep.assistant_turns.append(turn_text)
                ep.turn_count += 1

                if not hit_eos:
                    ep.seq.append(eos_id)

                if hit_ep_cap:
                    ep.state = "done"
                    continue

                parsed = parse_harness_action(turn_text, ep.harness)
                if parsed.kind == "submit_answer":
                    ep.submitted_answers.append(parsed.payload)
                    if (
                        ep.verifier == "code_test"
                        and len(ep.submitted_answers) == 1
                        and ep.test_code
                        and not any(has_explicit_cot_leak(t) for t in ep.assistant_turns)
                    ):
                        ep.verify_future = sandbox_pool.submit_code_verification(
                            parsed.payload,
                            ep.test_code,
                            timeout_seconds=max(sandbox_timeout, 2.5),
                        )
                    ep.state = "done"
                elif parsed.kind == "run_python":
                    if ep.turn_count >= max_turns:
                        ep.state = "done"
                    else:
                        ep.sandbox_future = sandbox_pool.submit_python(
                            parsed.payload,
                            ep.harness,
                            timeout_seconds=sandbox_timeout,
                        )
                        ep.state = "waiting_sandbox"
                elif parsed.kind == "search_docs":
                    ep.num_searches += 1
                    if ep.turn_count >= max_turns:
                        ep.state = "done"
                    else:
                        if kb is not None:
                            hits = kb.search(parsed.payload, top_k=3)
                            obs_txt = (
                                "\n\n".join(
                                    f"[{h['domain']}] {h['title']}: {h['snippet']}" for h in hits
                                )
                                if hits
                                else "No matching reference entries found."
                            )
                        else:
                            obs_txt = "Offline knowledge search unavailable."
                        append_observation_turn(
                            tokenizer,
                            ep,
                            "Reference Docs",
                            obs_txt,
                            max_episode_tokens=max_episode_tokens,
                        )
                else:
                    if ep.turn_count >= max_turns:
                        ep.state = "done"
                    else:
                        append_observation_turn(
                            tokenizer,
                            ep,
                            "Protocol Error",
                            parsed.error or "Invalid tool format; follow the active harness specification.",
                            max_episode_tokens=max_episode_tokens,
                        )

        for ep in episodes:
            if ep.verify_future is not None:
                try:
                    ep.code_passed = bool(ep.verify_future.result())
                except Exception:  # pragma: no cover
                    ep.code_passed = False
                ep.verify_future = None

        results: list[dict[str, Any]] = []
        for g_idx, g_spec in enumerate(group_specs):
            g_eps = [e for e in episodes if e.group_idx == g_idx]
            rewards: list[float] = []
            cot_leaks = 0
            total_searches = 0
            total_turns = 0
            for ep in g_eps:
                if any(has_explicit_cot_leak(t) for t in ep.assistant_turns):
                    cot_leaks += 1
                total_searches += ep.num_searches
                total_turns += ep.turn_count
                r_val = score_agentic_episode(
                    submitted_answers=ep.submitted_answers,
                    gold_answer=ep.gold_answer,
                    num_searches=ep.num_searches,
                    assistant_turns=ep.assistant_turns,
                    verifier=ep.verifier,
                    test_code=ep.test_code,
                    code_passed=ep.code_passed,
                    sandbox_timeout=max(sandbox_timeout, 2.5),
                    search_toll=search_toll,
                    min_correct_reward=min_correct_reward,
                )
                rewards.append(r_val)

            advantages_t, has_signal = compute_rloo_advantages(rewards)
            if not has_signal or any(len(ep.assistant_spans) == 0 for ep in g_eps):
                results.append(
                    {
                        "has_signal": False,
                        "family": g_spec["family"],
                        "is_parametric": bool(g_spec["is_parametric"]),
                        "rewards": rewards,
                        "mean_reward": sum(rewards) / len(rewards),
                        "cot_leaks": cot_leaks,
                        "mean_searches": total_searches / len(g_eps),
                        "mean_turns": total_turns / len(g_eps),
                    }
                )
                continue

            seqs = [ep.seq for ep in g_eps]
            spans = [ep.assistant_spans for ep in g_eps]
            adv_list = [float(a) for a in advantages_t.tolist()]
            flat_list, mask_list, target_list, token_adv_list = build_multiturn_supervision_arrays(
                seqs, spans, adv_list
            )

            lengths = [len(s) for s in seqs]
            flat_dev = torch.tensor(flat_list, dtype=torch.long, device=device)
            mask_dev = torch.tensor(mask_list, dtype=torch.bool, device=device)
            targets_dev = torch.tensor(target_list, dtype=torch.long, device=device)
            token_adv_dev = torch.tensor(token_adv_list, dtype=torch.float32, device=device)
            packed = build_packed_metadata(lengths, device)
            schedule = build_sweep2_schedule(packed, mask_dev)

            hidden_old = omni.forward_packed(
                flat_dev,
                packed,
                schedule,
                vision_output=None,
                audio_output=None,
            )
            sup_h_old = hidden_old[schedule.loss_subindices]
            old_logprobs = sharded_selected_logprobs(sup_h_old, targets_dev, lm_weight)

            results.append(
                {
                    "has_signal": True,
                    "family": g_spec["family"],
                    "is_parametric": bool(g_spec["is_parametric"]),
                    "rewards": rewards,
                    "mean_reward": sum(rewards) / len(rewards),
                    "cot_leaks": cot_leaks,
                    "mean_searches": total_searches / len(g_eps),
                    "mean_turns": total_turns / len(g_eps),
                    "input_ids": flat_dev,
                    "packed": packed,
                    "schedule": schedule,
                    "targets": targets_dev,
                    "token_advantages": token_adv_dev,
                    "old_logprobs": old_logprobs,
                }
            )
        return results


def forward_agentic_pack(omni: Any, pack: dict[str, Any]) -> Any:
    hidden = omni.forward_packed(
        pack["input_ids"],
        pack["packed"],
        pack["schedule"],
        vision_output=None,
        audio_output=None,
    )
    return hidden[pack["schedule"].loss_subindices]


def load_curated_agentic_pool(tasks_jsonl: Path | None) -> list[dict[str, str]]:
    target_path = Path(tasks_jsonl) if tasks_jsonl is not None else None
    if target_path is None or not target_path.is_file():
        if target_path == DEFAULT_TASKS_JSONL and FALLBACK_TASKS_JSONL.is_file():
            target_path = FALLBACK_TASKS_JSONL
        else:
            return []
    pool: list[dict[str, str]] = []
    for line in target_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("media_refs"):
            continue
        vkind = str(row.get("verifier") or "")
        fam = str(row.get("agentic_family") or row.get("source_id") or f"curated_{vkind}")
        if vkind == "math" and row.get("gold_answer"):
            pool.append(
                {
                    "prompt": str(row["prompt"]),
                    "verifier": "math",
                    "gold_answer": str(row["gold_answer"]),
                    "test_code": "",
                    "family": fam,
                }
            )
        elif vkind == "code_test" and row.get("test_code"):
            pool.append(
                {
                    "prompt": str(row["prompt"]),
                    "verifier": "code_test",
                    "gold_answer": "",
                    "test_code": str(row["test_code"]),
                    "family": fam,
                }
            )
    return pool


def train_phase4b_agentic(args: argparse.Namespace) -> int:
    if args.unit is not None:
        resource_guard.verify_membership(args.unit, args.maximum)

    init_ckpt = resolve_init_checkpoint(args)
    contract = build_phase4b_contract(args, init_ckpt)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "contract": contract}, sort_keys=True))
        return 0

    if init_ckpt is None or not init_ckpt.is_dir():
        raise ValueError(
            "Phase 4B requires a valid base Omni checkpoint directory "
            "(pass --init-from-checkpoint or resume from a checkpoint with recorded contract)"
        )

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from safetensors.torch import load_file, save_file
    from src.omni_checkpoint import load_omni_checkpoint, save_omni_checkpoint
    from src.omni_data import OmniShardDataset
    from tools.prepare_omni_dataset import load_omni_tokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 4B Agentic RL requires a BF16-capable CUDA GPU")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = args.output_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "progress.jsonl"

    tokenizer = load_omni_tokenizer(args.donor_dir)
    omni = build_omni_modal_model(
        parent_manifest=args.parent_manifest,
        donor_dir=args.donor_dir,
        whisper_dir=args.whisper_dir,
        device=device,
        long_context_chunking=True,
    )

    loaded_parent_tensors = load_warmstart_model_weights(init_ckpt, omni)
    param_groups, trainable_params = configure_phase4_rlvr_parameters(
        omni,
        None,
        lr=args.lr,
        source_lr_scale=args.source_lr_scale,
        lexical_lr_scale=args.lexical_lr_scale,
    )
    optimizer = build_optimizer(param_groups, args.optimizer, args.weight_decay)

    warp_buffer = HostWARPAnchorBuffer(
        omni,
        ema_decay=args.ema_decay,
        slerp_alpha=args.slerp_alpha,
        pin_memory=True,
    )

    step = 0
    family_difficulties: dict[str, int] = {
        fam: 2 for fam in ParametricVariantGenerator.FAMILIES
    }
    if args.mode == "resume":
        assert args.checkpoint_dir is not None
        manifest = load_omni_checkpoint(args.checkpoint_dir, omni, optimizer)
        step = int(manifest["cursor"]["step"])
        saved_diffs = manifest["cursor"].get("family_difficulties")
        if isinstance(saved_diffs, dict):
            for k, v in saved_diffs.items():
                if k in family_difficulties and v in (1, 2, 3):
                    family_difficulties[k] = int(v)
        warp_state_path = args.checkpoint_dir / "warp_state.safetensors"
        if warp_state_path.is_file():
            warp_buffer.load_state_dict_tensors(load_file(str(warp_state_path), device="cpu"))

    kb = (
        OfflineKnowledgeSearch(args.knowledge_db)
        if args.knowledge_db is not None and Path(args.knowledge_db).is_file()
        else None
    )
    variant_gen = ParametricVariantGenerator()
    curated_pool = load_curated_agentic_pool(args.tasks_jsonl)
    rng = random.Random(args.seed + step * 7919)

    sft_ds: OmniShardDataset | None = None
    cpt_ds: OmniShardDataset | None = None
    sft_iter = None
    cpt_iter = None
    if args.sft_replay_weight > 0.0 and args.sft_replay_dir.is_dir():
        sft_ds = OmniShardDataset(
            args.sft_replay_dir,
            split="train",
            max_batch_tokens=args.replay_batch_tokens,
            max_batch_images=8,
            max_batch_videos=2,
            max_batch_audios=8,
            max_batch_episodes=16,
            max_image_dim=args.max_image_dim,
            whisper_dir=args.whisper_dir,
            seed=args.seed + step,
        )
        sft_iter = sft_ds.iter_batches(device, shuffle=True, infinite=True, prefetch=1)
    if args.cpt_replay_weight > 0.0 and args.cpt_replay_dir.is_dir():
        cpt_ds = OmniShardDataset(
            args.cpt_replay_dir,
            split="train",
            max_batch_tokens=args.replay_batch_tokens,
            max_batch_images=4,
            max_batch_videos=1,
            max_batch_audios=4,
            max_batch_episodes=16,
            max_image_dim=args.max_image_dim,
            whisper_dir=args.whisper_dir,
            seed=args.seed + 999 + step,
        )
        cpt_iter = cpt_ds.iter_batches(device, shuffle=True, infinite=True, prefetch=1)

    sandbox_pool = AsyncMicroSandboxPool(
        max_workers=args.sandbox_workers, python_bin=sys.executable
    )
    variant_counter = step * 100

    append_progress(
        log_path,
        event="ready",
        step=step,
        phase="4b",
        mode=args.mode,
        max_updates=args.max_updates,
        loaded_parent_tensors=loaded_parent_tensors,
        trainable_tensors=len(trainable_params),
        knowledge_db_loaded=kb is not None,
        curated_agentic_pool=len(curated_pool),
    )

    try:
        while step < args.max_updates:
            step_t0 = time.monotonic()
            total_groups = args.prompts_per_step + args.oversubscribe_groups
            group_specs: list[dict[str, Any]] = []
            for _ in range(total_groups):
                variant_counter += 1
                harness = sample_harness_spec(rng)
                use_param = (not curated_pool) or (rng.random() < args.parametric_ratio)
                if use_param:
                    fam = rng.choice(ParametricVariantGenerator.FAMILIES)
                    diff = family_difficulties[fam]
                    prob = variant_gen.generate(
                        args.seed * 1_000_003 + variant_counter,
                        family=fam,
                        difficulty=diff,
                    )
                    group_specs.append(
                        {
                            "harness": harness,
                            "prompt": prob.prompt,
                            "verifier": "math",
                            "gold_answer": prob.gold_answer,
                            "test_code": "",
                            "family": fam,
                            "is_parametric": True,
                        }
                    )
                else:
                    picked = rng.choice(curated_pool)
                    group_specs.append(
                        {
                            "harness": harness,
                            "prompt": picked["prompt"],
                            "verifier": picked["verifier"],
                            "gold_answer": picked["gold_answer"],
                            "test_code": picked["test_code"],
                            "family": picked["family"],
                            "is_parametric": False,
                        }
                    )

            group_results = rollout_multiplexed_agentic_groups(
                omni,
                tokenizer,
                group_specs,
                sandbox_pool,
                kb,
                group_size=args.group_size,
                max_turns=args.max_turns,
                max_turn_tokens=args.max_turn_tokens,
                max_episode_tokens=args.max_episode_tokens,
                sandbox_timeout=args.sandbox_timeout,
                search_toll=args.search_toll,
                min_correct_reward=args.min_correct_reward,
                temperature=args.temperature,
                top_p=args.top_p,
                device=device,
            )

            for res in group_results:
                if res["is_parametric"] and res["family"] in family_difficulties:
                    fam = res["family"]
                    next_diff, _ = update_curriculum_difficulty(
                        family_difficulties[fam], res["rewards"]
                    )
                    family_difficulties[fam] = next_diff

            all_rewards = [r for res in group_results for r in res["rewards"]]
            cot_leaks = sum(int(res["cot_leaks"]) for res in group_results)
            mean_searches = sum(float(res["mean_searches"]) for res in group_results) / max(
                len(group_results), 1
            )
            mean_turns = sum(float(res["mean_turns"]) for res in group_results) / max(
                len(group_results), 1
            )
            active_packs = [res for res in group_results if res["has_signal"]][
                : args.prompts_per_step
            ]

            if not active_packs:
                append_progress(
                    log_path,
                    event="zero_variance_round",
                    step=step,
                    phase="4b",
                    mean_reward=sum(all_rewards) / max(len(all_rewards), 1),
                    cot_leaks=cot_leaks,
                    mean_searches=mean_searches,
                    mean_turns=mean_turns,
                    difficulties=dict(family_difficulties),
                )
                continue

            warp_buffer.swap_in_anchor(omni)
            try:
                omni.eval()
                with torch.no_grad():
                    lm_w = omni.engine.core.lm_head.weight
                    for pack in active_packs:
                        sup_h_anc = forward_agentic_pack(omni, pack)
                        pack["anchor_logprobs"] = sharded_selected_logprobs(
                            sup_h_anc, pack["targets"], lm_w
                        )
            finally:
                warp_buffer.restore_live_policy(omni)

            omni.train()
            omni.vision.patch_embed.eval()
            omni.vision.pos_embed.eval()
            omni.vision.blocks.eval()
            omni.audio.encoder.eval()
            optimizer.zero_grad(set_to_none=True)

            total_policy_loss = 0.0
            total_kl = 0.0
            total_clip = 0.0
            rl_tokens = 0
            scale_pack = 1.0 / len(active_packs)
            for pack in active_packs:
                sup_h = forward_agentic_pack(omni, pack)
                rl_loss, rl_metrics = sharded_rloo_kl_loss(
                    sup_h,
                    pack["targets"],
                    omni.engine.core.lm_head.weight,
                    pack["old_logprobs"],
                    pack["anchor_logprobs"],
                    pack["token_advantages"],
                    eps_low=args.eps_low,
                    eps_high=args.eps_high,
                    kl_beta=args.kl_beta,
                )
                (rl_loss * scale_pack).backward()
                total_policy_loss += rl_metrics["policy_loss"] * scale_pack
                total_kl += rl_metrics["kl_div"] * scale_pack
                total_clip += rl_metrics["clip_frac"] * scale_pack
                rl_tokens += int(pack["targets"].numel())
                del sup_h, rl_loss

            sft_loss_val = 0.0
            if sft_iter is not None and args.sft_replay_weight > 0.0:
                sft_batch = next(sft_iter)
                sft_loss = compute_supervised_replay_loss(omni, sft_batch, device)
                sft_loss_val = float(sft_loss.item())
                (sft_loss * args.sft_replay_weight).backward()
                del sft_batch, sft_loss

            cpt_loss_val = 0.0
            if cpt_iter is not None and args.cpt_replay_weight > 0.0:
                cpt_batch = next(cpt_iter)
                cpt_loss = compute_supervised_replay_loss(omni, cpt_batch, device)
                cpt_loss_val = float(cpt_loss.item())
                (cpt_loss * args.cpt_replay_weight).backward()
                del cpt_batch, cpt_loss

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item()
            )
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite Phase 4B grad_norm at step {step + 1}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            warp_buffer.update_ema(omni)
            step += 1
            if step % args.anchor_refresh_interval == 0:
                warp_buffer.refresh_slerp_anchor()

            elapsed = max(time.monotonic() - step_t0, 1e-9)
            if step <= 4 or step % args.log_interval == 0 or step == args.max_updates:
                append_progress(
                    log_path,
                    event="agentic_rl_step",
                    step=step,
                    phase="4b",
                    mean_reward=sum(all_rewards) / max(len(all_rewards), 1),
                    cot_leaks=cot_leaks,
                    mean_searches=mean_searches,
                    mean_turns=mean_turns,
                    policy_loss=total_policy_loss,
                    kl_div=total_kl,
                    clip_frac=total_clip,
                    sft_replay_loss=sft_loss_val,
                    cpt_replay_loss=cpt_loss_val,
                    grad_norm=grad_norm,
                    rl_tokens=rl_tokens,
                    difficulties=dict(family_difficulties),
                    step_seconds=elapsed,
                )

            if step == 1 or step % args.save_interval == 0 or step == args.max_updates:
                if step == args.max_updates and args.final_pareto_alpha > 0.0:
                    warp_buffer.apply_final_pareto_slerp(omni, alpha=args.final_pareto_alpha)
                ckpt_dir = ckpt_root / f"step-{step:08d}"
                save_omni_checkpoint(
                    ckpt_dir,
                    omni,
                    optimizer,
                    cursor={"step": step, "family_difficulties": dict(family_difficulties)},
                    phase="phase-4b-agentic-rl",
                    contract=contract,
                )
                warp_tmp = ckpt_dir / ".warp_state.tmp"
                save_file(warp_buffer.state_dict_tensors(), str(warp_tmp))
                os.replace(warp_tmp, ckpt_dir / "warp_state.safetensors")
                prune_old_checkpoints(ckpt_root, keep_last=2)
                append_progress(
                    log_path,
                    event="checkpoint",
                    step=step,
                    phase="4b",
                    checkpoint_dir=str(ckpt_dir),
                )

                if step == args.max_updates:
                    exported = export_filtered_parent_checkpoint(
                        args.output_dir / "exported-parent",
                        omni,
                        step=step,
                        phase="phase-4b-agentic-rl",
                        contract=contract,
                        exclude_prefixes=FROZEN_OMNI_ENCODER_PREFIXES,
                    )
                    append_progress(
                        log_path,
                        event="exported_parent",
                        step=step,
                        phase="4b",
                        exported_dir=str(exported),
                    )
    finally:
        sandbox_pool.close()
        if kb is not None:
            kb.close()
        if sft_ds is not None:
            sft_ds.close()
        if cpt_ds is not None:
            cpt_ds.close()

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return train_phase4b_agentic(args)


if __name__ == "__main__":
    raise SystemExit(main())

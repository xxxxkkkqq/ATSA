"""Dedicated Phase 4B Zero-Idle Async Sandbox & Harness-Randomized Agentic RL trainer.

Standalone implementation:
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
from collections import deque
from concurrent.futures import Future, wait
from dataclasses import dataclass, field
import json
import math
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agentic_rl import (  # noqa: E402
    DEFAULT_KNOWLEDGE_DB,
    AsyncMicroSandboxPool,
    HarnessSpec,
    OfflineKnowledgeSearch,
    ParametricVariantGenerator,
    format_harness_action,
    format_search_serp,
    generate_protocol_warmup_episode,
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
    resolve_chat_stop_ids,
    resolve_recorded_checkpoint,
)
from src.rlvr_core import (  # noqa: E402
    HostWARPAnchorBuffer,
    compute_rloo_advantages,
    configure_phase4_rlvr_parameters,
    sharded_rloo_kl_loss,
    sharded_selected_logprobs,
)
from src.rlvr_verifiers import has_explicit_cot_leak  # noqa: E402
from src.omni_curriculum import CoverageFirstTaskSampler  # noqa: E402
from src.rlvr_training_state import (  # noqa: E402
    checkpoint_name,
    coverage_fields,
    load_coverage_state,
    save_rl_training_checkpoint,
    training_complete,
)

DEFAULT_TASKS_JSONL = Path(
    "/data/turing-language-lab/omni-modal/prepared-v3/phase-4b-agentic/tasks.jsonl"
)
FALLBACK_TASKS_JSONL = Path(
    "/data/turing-language-lab/omni-modal/prepared-v3/phase-4-rlvr/tasks.jsonl"
)
DEFAULT_SFT_REPLAY_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-2")
DEFAULT_CPT_REPLAY_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-2b-32k")
DEFAULT_MATH_TIR_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-4b-math-tir")
DEFAULT_MATH_TIR_DEMOS_JSONL = DEFAULT_MATH_TIR_DIR / "tir_multiturn_demos.jsonl"
DEFAULT_MATH_SFT_REPLAY_DIR = DEFAULT_MATH_TIR_DIR / "clean_math_sft_shards"
DEFAULT_EXTRA_TASKS_JSONL = DEFAULT_MATH_TIR_DIR / "tasks_2025_comp_math.jsonl"
FROZEN_OMNI_ENCODER_PREFIXES = (
    "vision.patch_embed.",
    "vision.pos_embed",
    "vision.blocks.",
    "audio.encoder.",
)
DEFAULT_EVAL_HARNESS = HarnessSpec(
    protocol="json_function",
    os_persona="linux_posix",
    run_tool_name="run_python",
    search_tool_name="web_search",
    submit_tool_name="submit_answer",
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
    parser.add_argument(
        "--math-tir-demos-jsonl",
        type=Path,
        default=DEFAULT_MATH_TIR_DEMOS_JSONL,
        help="Optional sandbox-verified multi-turn Python/SymPy TIR demos for protocol warmup.",
    )
    parser.add_argument(
        "--math-sft-replay-dir",
        type=Path,
        default=DEFAULT_MATH_SFT_REPLAY_DIR,
        help="Optional packed clean zero-<think> math derivation SFT shards for replay rotation.",
    )
    parser.add_argument(
        "--extra-tasks-jsonl",
        type=Path,
        default=DEFAULT_EXTRA_TASKS_JSONL,
        help="Optional extra verified Stage 4B tasks (e.g. 2025 MathArena comp_math) appended in memory.",
    )
    parser.add_argument("--parent-manifest", type=Path, default=DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=DEFAULT_WHISPER_DIR)
    parser.add_argument("--max-updates", type=int, default=1500)
    parser.add_argument("--coverage-epochs", type=int, default=0,
                        help="Score every curated task this many times; replaces the update stop cap.")
    parser.add_argument("--eval-tasks-jsonl", type=Path, default=DEFAULT_TASKS_JSONL.with_name("tasks-eval.jsonl"))
    parser.add_argument("--final-eval-tasks", type=int, default=0,
                        help="Final greedy task count; 0 evaluates the complete held-out task file.")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--prompts-per-step", type=int, default=2)
    parser.add_argument(
        "--oversubscribe-groups",
        type=int,
        default=4,
        help="Extra concurrent groups in flight so GPU keeps generating while sandboxes execute.",
    )
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--max-turn-tokens", type=int, default=384)
    parser.add_argument("--max-episode-tokens", type=int, default=3072)
    parser.add_argument("--sandbox-workers", type=int, default=12)
    parser.add_argument("--sandbox-timeout", type=float, default=2.0)
    parser.add_argument("--curriculum", choices=("staircase", "uniform"), default="staircase")
    parser.add_argument(
        "--protocol-warmup-steps",
        type=int,
        default=192,
        help="Cold-start multi-turn protocol & Math-TIR SFT steps on --mode start (0 disables).",
    )
    parser.add_argument("--protocol-warmup-lr", type=float, default=1.2e-5)
    parser.add_argument("--search-toll", type=float, default=0.02)
    parser.add_argument("--min-correct-reward", type=float, default=0.70)
    parser.add_argument(
        "--format-shaping-until-step",
        type=int,
        default=150,
        help="Apply <=0.15 protocol-compliance shaping only while step < this threshold (0 disables completely).",
    )
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=1.5e-6)
    parser.add_argument("--source-lr-scale", type=float, default=0.2)
    parser.add_argument("--lexical-lr-scale", type=float, default=0.0)
    parser.add_argument("--moe-lr-scale", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eps-low", type=float, default=0.20)
    parser.add_argument("--eps-high", type=float, default=0.28)
    parser.add_argument("--kl-beta", type=float, default=0.03)
    parser.add_argument("--sft-replay-weight", type=float, default=0.15)
    parser.add_argument("--cpt-replay-weight", type=float, default=0.05)
    parser.add_argument("--math-sft-replay-weight", type=float, default=0.05)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--slerp-alpha", type=float, default=0.50)
    parser.add_argument("--anchor-refresh-interval", type=int, default=150)
    parser.add_argument("--final-pareto-alpha", type=float, default=0.75)
    parser.add_argument("--replay-batch-tokens", type=int, default=2048)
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
    if args.coverage_epochs < 0 or args.final_eval_tasks < 0 or args.max_updates < 1:
        fail("coverage/evaluation counts must be non-negative and max-updates positive")
    if args.protocol_warmup_steps < 0 or args.protocol_warmup_lr <= 0.0:
        fail("--protocol-warmup-steps must be >= 0 and --protocol-warmup-lr > 0")
    if args.format_shaping_until_step < 0:
        fail("--format-shaping-until-step must be >= 0")
    if args.sft_replay_weight < 0.0 or args.cpt_replay_weight < 0.0 or args.math_sft_replay_weight < 0.0:
        fail("replay weights must be non-negative")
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
    if (
        args.lr <= 0.0
        or args.source_lr_scale < 0.0
        or args.lexical_lr_scale < 0.0
        or args.moe_lr_scale < 0.0
    ):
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
        "coverage_epochs": int(args.coverage_epochs),
        "eval_tasks_jsonl": str(args.eval_tasks_jsonl),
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
        "moe_lr_scale": float(args.moe_lr_scale),
        "eps_low": float(args.eps_low),
        "eps_high": float(args.eps_high),
        "kl_beta": float(args.kl_beta),
        "sft_replay_weight": float(args.sft_replay_weight),
        "cpt_replay_weight": float(args.cpt_replay_weight),
        "math_sft_replay_weight": float(args.math_sft_replay_weight),
        "math_tir_demos_jsonl": str(args.math_tir_demos_jsonl) if args.math_tir_demos_jsonl is not None else None,
        "math_sft_replay_dir": str(args.math_sft_replay_dir) if args.math_sft_replay_dir is not None else None,
        "extra_tasks_jsonl": str(args.extra_tasks_jsonl) if args.extra_tasks_jsonl is not None else None,
        "ema_decay": float(args.ema_decay),
        "slerp_alpha": float(args.slerp_alpha),
        "anchor_refresh_interval": int(args.anchor_refresh_interval),
        "final_pareto_alpha": float(args.final_pareto_alpha),
        "curriculum": str(args.curriculum),
        "protocol_warmup_steps": int(args.protocol_warmup_steps),
        "protocol_warmup_lr": float(args.protocol_warmup_lr),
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
    valid_tool_calls: int = 0
    assistant_spans: list[tuple[int, int]] = field(default_factory=list)
    assistant_turns: list[str] = field(default_factory=list)
    assistant_turn_ids: list[list[int]] = field(default_factory=list)
    submitted_answers: list[str] = field(default_factory=list)
    state: str = "ready_gen"  # "ready_gen" | "waiting_sandbox" | "done"
    sandbox_future: Future[str] | None = None
    verify_future: Future[bool] | None = None
    code_passed: bool | None = None


def episode_has_cot_leak(
    assistant_turns: list[str],
    assistant_turn_ids: list[list[int]] | None = None,
) -> bool:
    """Detect explicit `<think>`/`</think>` leaks in both decoded turn text and raw token IDs."""
    if assistant_turn_ids is not None:
        n_paired = min(len(assistant_turns), len(assistant_turn_ids))
        for idx in range(n_paired):
            if has_explicit_cot_leak(assistant_turns[idx], assistant_turn_ids[idx]):
                return True
        for tids in assistant_turn_ids[n_paired:]:
            if has_explicit_cot_leak("", tids):
                return True
        for txt in assistant_turns[n_paired:]:
            if has_explicit_cot_leak(txt):
                return True
        return False
    return any(has_explicit_cot_leak(t) for t in assistant_turns)


def score_inflight_episode(
    ep: _InFlightEpisode,
    *,
    sandbox_timeout: float,
    search_toll: float,
    min_correct_reward: float,
    allow_format_shaping: bool = True,
) -> tuple[float, bool]:
    """Score a Stage 4B episode while enforcing token-ID-aware explicit CoT leak zeroing."""
    cot_leak = episode_has_cot_leak(ep.assistant_turns, ep.assistant_turn_ids)
    if cot_leak:
        return 0.0, True
    r_val = score_agentic_episode(
        submitted_answers=ep.submitted_answers,
        gold_answer=ep.gold_answer,
        num_searches=ep.num_searches,
        assistant_turns=ep.assistant_turns,
        verifier=ep.verifier,
        test_code=ep.test_code,
        code_passed=ep.code_passed,
        sandbox_timeout=sandbox_timeout,
        search_toll=search_toll,
        min_correct_reward=min_correct_reward,
        valid_tool_calls=ep.valid_tool_calls,
        allow_format_shaping=allow_format_shaping,
    )
    return r_val, False


def format_initial_agentic_prefix(
    tokenizer: Any,
    harness: HarnessSpec,
    problem_prompt: str,
    *,
    max_prompt_tokens: int | None = None,
) -> list[int]:
    from tools.prepare_omni_dataset import IM_END, IM_START

    sys_text = render_harness_system_prompt(harness)
    header = f"{IM_START}system\n{sys_text}{IM_END}\n{IM_START}user\n"
    footer = f"{IM_END}\n{IM_START}assistant\n"
    if max_prompt_tokens is None:
        return tokenizer.encode(header + problem_prompt.strip() + footer, add_special_tokens=False)
    h_ids = tokenizer.encode(header, add_special_tokens=False)
    f_ids = tokenizer.encode(footer, add_special_tokens=False)
    body_ids = tokenizer.encode(problem_prompt.strip(), add_special_tokens=False)
    budget = max(32, int(max_prompt_tokens) - len(h_ids) - len(f_ids))
    if len(body_ids) > budget:
        head_keep = budget // 2
        tail_keep = budget - head_keep
        body_ids = body_ids[:head_keep] + body_ids[-tail_keep:] if tail_keep > 0 else body_ids[:budget]
    return h_ids + body_ids + f_ids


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


def _advance_episode_token(
    ep: _InFlightEpisode,
    nt: int,
    *,
    stop_ids: set[int],
    im_end_id: int,
    max_turn_tokens: int,
    max_episode_tokens: int,
    max_turns: int,
    sandbox_timeout: float,
    tokenizer: Any,
    sandbox_pool: AsyncMicroSandboxPool,
    kb: OfflineKnowledgeSearch | None,
) -> bool:
    """Append sampled token `nt`; return True once the current assistant turn terminates."""
    ep.seq.append(nt)
    ep.cur_turn_tokens += 1

    hit_eos = nt in stop_ids
    hit_turn_cap = ep.cur_turn_tokens >= max_turn_tokens
    hit_ep_cap = len(ep.seq) >= max_episode_tokens
    if not (hit_eos or hit_turn_cap or hit_ep_cap):
        return False

    span_end = len(ep.seq)
    if span_end > ep.cur_turn_start:
        ep.assistant_spans.append((ep.cur_turn_start, span_end))
    turn_token_ids = list(ep.seq[ep.cur_turn_start:span_end])
    body_slice = (
        ep.seq[ep.cur_turn_start : span_end - 1]
        if hit_eos
        else ep.seq[ep.cur_turn_start : span_end]
    )
    turn_text = tokenizer.decode(body_slice, skip_special_tokens=False)
    ep.assistant_turns.append(turn_text)
    ep.assistant_turn_ids.append(turn_token_ids)
    ep.turn_count += 1

    parsed = parse_harness_action(turn_text, ep.harness)
    if parsed.kind == "submit_answer":
        ep.submitted_answers.append(parsed.payload)
        if (
            ep.verifier == "code_test"
            and len(ep.submitted_answers) == 1
            and ep.test_code
            and not episode_has_cot_leak(ep.assistant_turns, ep.assistant_turn_ids)
        ):
            ep.verify_future = sandbox_pool.submit_code_verification(
                parsed.payload,
                ep.test_code,
                timeout_seconds=max(sandbox_timeout, 2.5),
            )
        ep.state = "done"
        return True

    if hit_ep_cap:
        ep.state = "done"
        return True

    if not hit_eos:
        ep.seq.append(im_end_id)

    if parsed.kind == "run_python":
        ep.valid_tool_calls += 1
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
        ep.valid_tool_calls += 1
        ep.num_searches += 1
        if ep.turn_count >= max_turns:
            ep.state = "done"
        else:
            if kb is not None:
                hits = kb.search(parsed.payload, top_k=3)
                obs_txt = format_search_serp(parsed.payload, hits)
            else:
                obs_txt = "Search service temporarily unavailable."
            append_observation_turn(
                tokenizer,
                ep,
                "Search Results",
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
    return True


@dataclass
class _EpisodeCacheSnapshot:
    gdn_conv: dict[str, Any]
    gdn_state: dict[str, Any]
    stem_k: Any | None
    stem_v: Any | None
    stem_len: int
    src_len: int
    swp_len: int
    cache_row: int
    memory_state: Any


def snapshot_cache_slot(cache: Any, slot: int) -> _EpisodeCacheSnapshot:
    """Snapshot one live episode's exact recurrent Source + MemoryCell + archive-cursor state."""
    src = cache.source
    swp = cache.sweeps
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


def restore_cache_from_snapshots(cache: Any, snaps: list[_EpisodeCacheSnapshot]) -> None:
    """Reassemble continuing multi-turn episodes into `cache` at their exact pre-stop positions."""
    import torch

    if not snaps:
        raise ValueError("restore_cache_from_snapshots requires at least one snapshot")
    device = cache.device
    src = cache.source
    swp = cache.sweeps
    bsz = len(snaps)

    src.batch_size = bsz
    src.lengths = torch.tensor([s.src_len for s in snaps], dtype=torch.long, device=device)
    for name in list(src.gdn_state.keys()):
        src.gdn_conv[name] = torch.stack([s.gdn_conv[name] for s in snaps], dim=0).contiguous()
        src.gdn_state[name] = torch.stack([s.gdn_state[name] for s in snaps], dim=0).contiguous()
    if src.stem_k is not None:
        src.stem_k = torch.stack([s.stem_k for s in snaps], dim=0).contiguous()
        src.stem_v = torch.stack([s.stem_v for s in snaps], dim=0).contiguous()
        src.stem_lengths = torch.tensor(
            [s.stem_len for s in snaps], dtype=torch.int32, device=device
        )

    swp.lengths = torch.tensor([s.swp_len for s in snaps], dtype=torch.int32, device=device)
    swp.cache_rows = torch.tensor([s.cache_row for s in snaps], dtype=torch.int32, device=device)
    swp.memory_state = torch.stack([s.memory_state for s in snaps], dim=0).contiguous()
    swp._maximum_length = max(s.swp_len for s in snaps)


def decode_turn_with_snapshots(
    cache: Any,
    init_logits: Any,
    *,
    ep_budgets: list[int],
    stop_ids: set[int] | tuple[int, ...] | list[int],
    temperature: float,
    top_p: float,
    capture_snapshots: bool,
    use_cuda_graph: bool = True,
    compact_interval: int = 16,
) -> tuple[list[list[int]], list[_EpisodeCacheSnapshot | None]]:
    """Decode one assistant turn across `cache`, snapshotting each slot at its exact stop step."""
    import torch
    from src.omni_decode import (
        CudaGraphGreedyDecode,
        CudaGraphTopPSampleDecode,
        sample_top_p_logits,
    )

    total_batch = int(init_logits.shape[0])
    if total_batch == 0 or not ep_budgets:
        return [[] for _ in range(total_batch)], [None] * total_batch
    wave_budget = max(ep_budgets)
    if wave_budget < 1:
        return [[] for _ in range(total_batch)], [None] * total_batch

    device = cache.device
    stop_t = torch.tensor(sorted(stop_ids), dtype=torch.long, device=device)
    ep_budgets_t = torch.tensor(ep_budgets, dtype=torch.long, device=device)
    token_buf = torch.zeros((total_batch, wave_budget), dtype=torch.long, device=device)
    gen_lens = torch.ones((total_batch,), dtype=torch.long, device=device)
    snapshots: list[_EpisodeCacheSnapshot | None] = [None] * total_batch

    next_tok = sample_top_p_logits(init_logits, temperature=temperature, top_p=top_p)
    token_buf[:, 0] = next_tok
    done_active = torch.isin(next_tok, stop_t) | (ep_budgets_t <= 1)

    if bool(done_active.any().item()):
        if capture_snapshots:
            for slot in torch.nonzero(done_active, as_tuple=False).flatten().tolist():
                s_idx = int(slot)
                snapshots[s_idx] = snapshot_cache_slot(cache, s_idx)
        if wave_budget == 1 or bool(done_active.all().item()):
            tok_cpu = token_buf[:, :1].tolist()
            return [[row[0]] for row in tok_cpu], snapshots

    active_orig = torch.arange(total_batch, dtype=torch.long, device=device)
    ep_budgets_active = ep_budgets_t.clone()
    cur_tok = next_tok

    def _build_graph(tok: Any, remaining_steps: int) -> Any:
        if not use_cuda_graph or int(tok.numel()) < 8 or remaining_steps < 48:
            return None
        if temperature <= 1e-5:
            return CudaGraphGreedyDecode(cache, tok)
        return CudaGraphTopPSampleDecode(cache, tok, temperature=temperature, top_p=top_p)

    graph_runner = _build_graph(cur_tok, wave_budget - 1)
    try:
        for step_idx in range(1, wave_budget):
            if compact_interval > 0 and (step_idx % compact_interval == 0):
                alive_mask = ~done_active
                n_alive = int(alive_mask.sum().item())
                if n_alive == 0:
                    break
                remaining = wave_budget - step_idx
                cur_bsz = int(active_orig.numel())
                if n_alive <= cur_bsz // 2 and (remaining >= 24 or graph_runner is None):
                    keep_local = torch.nonzero(alive_mask, as_tuple=False).squeeze(-1)
                    cache.select(keep_local)
                    active_orig = active_orig.index_select(0, keep_local)
                    ep_budgets_active = ep_budgets_active.index_select(0, keep_local)
                    cur_tok = cur_tok.index_select(0, keep_local)
                    done_active = torch.zeros((n_alive,), dtype=torch.bool, device=device)
                    graph_runner = _build_graph(cur_tok, remaining)

            if graph_runner is not None:
                sampled = graph_runner.step(cur_tok).clone()
            else:
                logits = cache.step(cur_tok)
                sampled = sample_top_p_logits(logits, temperature=temperature, top_p=top_p)

            still_alive = ~done_active
            cur_tok = torch.where(still_alive, sampled, cur_tok)
            token_buf[active_orig, step_idx] = torch.where(still_alive, sampled, 0)
            gen_lens[active_orig] += still_alive.to(torch.long)
            step_stop = torch.isin(sampled, stop_t) | ((step_idx + 1) >= ep_budgets_active)
            if capture_snapshots:
                newly_done = still_alive & step_stop
                if bool(newly_done.any().item()):
                    done_active = done_active | step_stop
                    for local_slot in torch.nonzero(newly_done, as_tuple=False).flatten().tolist():
                        l_idx = int(local_slot)
                        orig_i = int(active_orig[l_idx].item())
                        snapshots[orig_i] = snapshot_cache_slot(cache, l_idx)
                    if bool(done_active.all().item()):
                        break
            else:
                done_active = done_active | step_stop
                if compact_interval <= 0 and bool(done_active.all().item()):
                    break
    finally:
        del graph_runner

    max_len_taken = int(gen_lens.max().item())
    tok_cpu = token_buf[:, :max_len_taken].tolist()
    len_cpu = gen_lens.tolist()
    return [tok_cpu[i][: len_cpu[i]] for i in range(total_batch)], snapshots


def compute_superpacked_old_logprobs(
    omni: Any,
    packs: list[dict[str, Any]],
    device: Any,
) -> None:
    """Populate `old_logprobs` in-place under `no_grad` for packs buffered across optimizer steps."""
    import torch
    from src.omni_core import build_packed_metadata, build_sweep2_schedule

    if not packs:
        return

    chunks: list[list[dict[str, Any]]] = []
    cur_c: list[dict[str, Any]] = []
    cur_n = 0
    for pack in packs:
        n_tok = int(pack["input_ids"].numel())
        if cur_c and cur_n + n_tok > SUPER_PACK_MAX_TOKENS:
            chunks.append(cur_c)
            cur_c = [pack]
            cur_n = n_tok
        else:
            cur_c.append(pack)
            cur_n += n_tok
    if cur_c:
        chunks.append(cur_c)

    prev_training = bool(getattr(omni, "training", False))
    prev_ckpt = omni.engine.gradient_checkpointing
    omni.engine.gradient_checkpointing = False
    try:
        omni.eval()
        with torch.no_grad():
            lm_weight = omni.engine.core.lm_head.weight
            for chunk in chunks:
                if len(chunk) == 1:
                    single = chunk[0]
                    c_flat = single["input_ids"]
                    c_targets = single["targets"]
                    c_packed = single["packed"]
                    c_sched = single["schedule"]
                else:
                    c_lengths: list[int] = []
                    for item in chunk:
                        c_lengths.extend(item["lengths"])
                    c_flat = torch.cat([item["input_ids"] for item in chunk], dim=0)
                    c_mask = torch.cat([item["pred_mask"] for item in chunk], dim=0)
                    c_targets = torch.cat([item["targets"] for item in chunk], dim=0)
                    c_packed = build_packed_metadata(c_lengths, device)
                    c_sched = build_sweep2_schedule(c_packed, c_mask)
                hidden_old = omni.forward_packed(
                    c_flat,
                    c_packed,
                    c_sched,
                    vision_output=None,
                    audio_output=None,
                )
                sup_h_old = hidden_old[c_sched.loss_subindices]
                c_old_lp = sharded_selected_logprobs(sup_h_old, c_targets, lm_weight)
                t_off = 0
                for item in chunk:
                    n_t = int(item["targets"].numel())
                    item["old_logprobs"] = c_old_lp[t_off : t_off + n_t].clone()
                    t_off += n_t
    finally:
        omni.engine.gradient_checkpointing = prev_ckpt
        omni.train(prev_training)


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
    max_active_groups: int | None = None,
    compute_old_logprobs: bool = False,
    allow_format_shaping: bool = True,
) -> list[dict[str, Any]]:
    """Execute `len(group_specs) * group_size` multi-turn episodes with stateful incremental KV reuse."""
    import torch
    from src.omni_core import build_packed_metadata, build_sweep2_schedule
    from src.omni_decode import IncrementalDecodeCache

    if not group_specs:
        return []
    if device.type != "cuda":
        raise ValueError("Stage 4B multi-turn incremental KV rollout requires a CUDA device")

    stop_ids, im_end_id = resolve_chat_stop_ids(tokenizer)
    max_init_tokens = max(96, max_episode_tokens - max_turn_tokens - 32)

    prompts: list[list[int]] = []
    episodes: list[_InFlightEpisode] = []
    for g_idx, g_spec in enumerate(group_specs):
        harness: HarnessSpec = g_spec["harness"]
        prefix_ids = format_initial_agentic_prefix(
            tokenizer,
            harness,
            g_spec["prompt"],
            max_prompt_tokens=max_init_tokens,
        )
        prompts.append(prefix_ids)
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

    def _finalize_turn_token(ep: _InFlightEpisode, nt: int) -> bool:
        return _advance_episode_token(
            ep,
            nt,
            stop_ids=stop_ids,
            im_end_id=im_end_id,
            max_turn_tokens=max_turn_tokens,
            max_episode_tokens=max_episode_tokens,
            max_turns=max_turns,
            sandbox_timeout=sandbox_timeout,
            tokenizer=tokenizer,
            sandbox_pool=sandbox_pool,
            kb=kb,
        )

    prev_ckpt = omni.engine.gradient_checkpointing
    omni.engine.gradient_checkpointing = False
    try:
        with torch.no_grad():
            omni.eval()
            cache_extra = max(max_episode_tokens, max_turn_tokens * max_turns + 512)
            cache = IncrementalDecodeCache(
                omni,
                max_new_tokens=cache_extra,
                logits_dtype="bf16",
                fused_norms=True,
            )
            turn_init_logits = cache.prefill_grouped(prompts, group_size)
            live_eps: list[_InFlightEpisode] = list(episodes)

            for turn_idx in range(max_turns):
                if not live_eps:
                    break
                is_final_turn = turn_idx >= (max_turns - 1)
                ep_budgets = [
                    min(max_turn_tokens, max(1, max_episode_tokens - len(ep.seq)))
                    for ep in live_eps
                ]
                turn_gen_ids, snapshots = decode_turn_with_snapshots(
                    cache,
                    turn_init_logits,
                    ep_budgets=ep_budgets,
                    stop_ids=stop_ids,
                    temperature=temperature,
                    top_p=top_p,
                    capture_snapshots=not is_final_turn,
                    use_cuda_graph=True,
                    compact_interval=16,
                )

                for ep, gen_ids in zip(live_eps, turn_gen_ids):
                    for nt in gen_ids:
                        if _finalize_turn_token(ep, int(nt)):
                            break

                waiting_eps = [
                    ep
                    for ep in live_eps
                    if ep.state == "waiting_sandbox" and ep.sandbox_future is not None
                ]
                if waiting_eps:
                    pending_futs = [
                        ep.sandbox_future for ep in waiting_eps if ep.sandbox_future is not None
                    ]
                    wait(pending_futs)
                    for ep in waiting_eps:
                        fut = ep.sandbox_future
                        ep.sandbox_future = None
                        if fut is None:
                            continue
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

                if is_final_turn:
                    break

                continuing = [
                    (idx, ep)
                    for idx, ep in enumerate(live_eps)
                    if ep.state == "ready_gen" and len(ep.seq) < max_episode_tokens
                ]
                if not continuing:
                    break

                cont_snaps: list[_EpisodeCacheSnapshot] = []
                obs_chunks: list[list[int]] = []
                next_live_eps: list[_InFlightEpisode] = []
                for idx, ep in continuing:
                    snap = snapshots[idx]
                    assert snap is not None
                    cont_snaps.append(snap)
                    obs_chunks.append(ep.seq[snap.src_len :])
                    next_live_eps.append(ep)

                restore_cache_from_snapshots(cache, cont_snaps)
                turn_init_logits = cache.append_tokens(obs_chunks)
                live_eps = next_live_eps

            del cache, turn_init_logits

            # Submit any remaining unverified single-submit code_test episodes concurrently before harvesting
            for ep in episodes:
                if (
                    ep.verify_future is None
                    and ep.code_passed is None
                    and ep.verifier == "code_test"
                    and ep.test_code
                    and len(ep.submitted_answers) == 1
                    and not episode_has_cot_leak(ep.assistant_turns, ep.assistant_turn_ids)
                ):
                    raw_sub = ep.submitted_answers[0]
                    if raw_sub:
                        ep.verify_future = sandbox_pool.submit_code_verification(
                            raw_sub,
                            ep.test_code,
                            timeout_seconds=max(sandbox_timeout, 2.5),
                        )

            verify_futs = [ep.verify_future for ep in episodes if ep.verify_future is not None]
            if verify_futs:
                wait(verify_futs)
            for ep in episodes:
                if ep.verify_future is not None:
                    try:
                        ep.code_passed = bool(ep.verify_future.result())
                    except Exception:  # pragma: no cover
                        ep.code_passed = False
                    ep.verify_future = None

            results: list[dict[str, Any]] = []
            signal_packs: list[dict[str, Any]] = []
            for g_idx, g_spec in enumerate(group_specs):
                g_eps = [e for e in episodes if e.group_idx == g_idx]
                rewards: list[float] = []
                cot_leak_flags: list[bool] = []
                rollout_records: list[dict[str, Any]] = []
                total_searches = 0
                total_turns = 0
                for ep in g_eps:
                    total_searches += ep.num_searches
                    total_turns += ep.turn_count
                    r_val, leak_flag = score_inflight_episode(
                        ep,
                        sandbox_timeout=max(sandbox_timeout, 2.5),
                        search_toll=search_toll,
                        min_correct_reward=min_correct_reward,
                        allow_format_shaping=allow_format_shaping,
                    )
                    rewards.append(r_val)
                    cot_leak_flags.append(leak_flag)
                    rollout_records.append(
                        {
                            "rollout_idx": ep.rollout_idx,
                            "reward": r_val,
                            "cot_leak": leak_flag,
                            "assistant_turns": list(ep.assistant_turns),
                            "assistant_turn_ids": [list(tids) for tids in ep.assistant_turn_ids],
                            "submitted_answers": list(ep.submitted_answers),
                            "num_searches": ep.num_searches,
                            "turn_count": ep.turn_count,
                        }
                    )

                cot_leaks = sum(1 for fl in cot_leak_flags if fl)
                if len(rewards) < 2:
                    has_signal = False
                    advantages_t = None
                else:
                    advantages_t, has_signal = compute_rloo_advantages(rewards)
                if not has_signal or advantages_t is None or any(len(ep.assistant_spans) == 0 for ep in g_eps):
                    results.append(
                        {
                            "has_signal": False,
                            "family": g_spec["family"],
                            "is_parametric": bool(g_spec.get("is_parametric", False)),
                            "difficulty_tier": int(g_spec.get("difficulty_tier", 2)),
                            "rewards": rewards,
                            "mean_reward": sum(rewards) / len(rewards),
                            "cot_leaks": cot_leaks,
                            "cot_leak_flags": cot_leak_flags,
                            "assistant_turn_ids": [
                                [list(tids) for tids in ep.assistant_turn_ids] for ep in g_eps
                            ],
                            "rollouts": rollout_records,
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
                p_meta = build_packed_metadata(lengths, device)
                p_sched = build_sweep2_schedule(p_meta, mask_dev)

                pack_entry: dict[str, Any] = {
                    "has_signal": True,
                    "family": g_spec["family"],
                    "is_parametric": bool(g_spec.get("is_parametric", False)),
                    "difficulty_tier": int(g_spec.get("difficulty_tier", 2)),
                    "rewards": rewards,
                    "mean_reward": sum(rewards) / len(rewards),
                    "cot_leaks": cot_leaks,
                    "cot_leak_flags": cot_leak_flags,
                    "assistant_turn_ids": [
                        [list(tids) for tids in ep.assistant_turn_ids] for ep in g_eps
                    ],
                    "rollouts": rollout_records,
                    "mean_searches": total_searches / len(g_eps),
                    "mean_turns": total_turns / len(g_eps),
                    "lengths": lengths,
                    "pred_mask": mask_dev,
                    "input_ids": flat_dev,
                    "packed": p_meta,
                    "schedule": p_sched,
                    "targets": targets_dev,
                    "token_advantages": token_adv_dev,
                    "old_logprobs": None,
                }
                signal_packs.append(pack_entry)
                results.append(pack_entry)

            if compute_old_logprobs and signal_packs:
                target_b1 = (
                    signal_packs[:max_active_groups]
                    if max_active_groups is not None
                    else signal_packs
                )
                compute_superpacked_old_logprobs(omni, target_b1, device)
            return results
    finally:
        omni.engine.gradient_checkpointing = prev_ckpt


SUPER_PACK_MAX_TOKENS = 8192


def merge_agentic_packs(
    packs: list[dict[str, Any]],
    device: Any,
    *,
    max_tokens: int = SUPER_PACK_MAX_TOKENS,
) -> list[dict[str, Any]]:
    """Merge multiple active agentic rollout packs into GPU super-packs with exact per-pack weights."""
    import torch
    from src.omni_core import build_packed_metadata, build_sweep2_schedule

    if not packs:
        return []
    total_packs = len(packs)
    if total_packs == 1:
        p = packs[0]
        n_tok = int(p["targets"].numel())
        p_copy = dict(p)
        if "packed" not in p_copy or "schedule" not in p_copy:
            p_meta = build_packed_metadata(p_copy["lengths"], device)
            p_copy["packed"] = p_meta
            p_copy["schedule"] = build_sweep2_schedule(p_meta, p_copy["pred_mask"])
        p_copy["old_lp_known_mask"] = None
        p_copy["token_weights"] = torch.full(
            (n_tok,), 1.0 / max(n_tok, 1), dtype=torch.float32, device=device
        )
        return [p_copy]

    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_toks = 0
    for p in packs:
        p_toks = int(p["input_ids"].numel())
        if cur and cur_toks + p_toks > max_tokens:
            chunks.append(cur)
            cur = [p]
            cur_toks = p_toks
        else:
            cur.append(p)
            cur_toks += p_toks
    if cur:
        chunks.append(cur)

    merged_list: list[dict[str, Any]] = []
    for chunk in chunks:
        all_lengths: list[int] = []
        weights_parts: list[torch.Tensor] = []
        has_any_old = any(p.get("old_logprobs") is not None for p in chunk)
        has_all_old = all(p.get("old_logprobs") is not None for p in chunk)
        old_parts: list[torch.Tensor] = []
        known_parts: list[torch.Tensor] = []
        for p in chunk:
            all_lengths.extend(p["lengths"])
            n_t = int(p["targets"].numel())
            weights_parts.append(
                torch.full(
                    (n_t,),
                    1.0 / float(total_packs * max(n_t, 1)),
                    dtype=torch.float32,
                    device=device,
                )
            )
            if has_all_old:
                old_parts.append(p["old_logprobs"])
            elif has_any_old:
                p_old = p.get("old_logprobs")
                if p_old is not None:
                    old_parts.append(p_old)
                    known_parts.append(torch.ones((n_t,), dtype=torch.bool, device=device))
                else:
                    old_parts.append(torch.zeros((n_t,), dtype=torch.float32, device=device))
                    known_parts.append(torch.zeros((n_t,), dtype=torch.bool, device=device))
        flat_ids = torch.cat([p["input_ids"] for p in chunk], dim=0)
        pred_mask = torch.cat([p["pred_mask"] for p in chunk], dim=0)
        packed = build_packed_metadata(all_lengths, device)
        schedule = build_sweep2_schedule(packed, pred_mask)
        if has_all_old:
            merged_old_lp: torch.Tensor | None = torch.cat(old_parts, dim=0)
            known_mask: torch.Tensor | None = None
        elif has_any_old:
            merged_old_lp = torch.cat(old_parts, dim=0)
            known_mask = torch.cat(known_parts, dim=0)
        else:
            merged_old_lp = None
            known_mask = None
        merged: dict[str, Any] = {
            "has_signal": True,
            "lengths": all_lengths,
            "pred_mask": pred_mask,
            "input_ids": flat_ids,
            "packed": packed,
            "schedule": schedule,
            "targets": torch.cat([p["targets"] for p in chunk], dim=0),
            "token_advantages": torch.cat([p["token_advantages"] for p in chunk], dim=0),
            "old_logprobs": merged_old_lp,
            "old_lp_known_mask": known_mask,
            "token_weights": torch.cat(weights_parts, dim=0),
        }
        if all("anchor_logprobs" in p for p in chunk):
            merged["anchor_logprobs"] = torch.cat([p["anchor_logprobs"] for p in chunk], dim=0)
        merged_list.append(merged)
    return merged_list


def forward_agentic_pack(omni: Any, pack: dict[str, Any]) -> Any:
    hidden = omni.forward_packed(
        pack["input_ids"],
        pack["packed"],
        pack["schedule"],
        vision_output=None,
        audio_output=None,
    )
    return hidden[pack["schedule"].loss_subindices]


def load_curated_agentic_pool(tasks_jsonl: Path | None) -> list[dict[str, Any]]:
    target_path = Path(tasks_jsonl) if tasks_jsonl is not None else None
    if target_path is None or not target_path.is_file():
        if target_path == DEFAULT_TASKS_JSONL and FALLBACK_TASKS_JSONL.is_file():
            target_path = FALLBACK_TASKS_JSONL
        else:
            return []
    pool: list[dict[str, Any]] = []
    for idx, line in enumerate(target_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("media_refs"):
            continue
        vkind = str(row.get("verifier") or "")
        fam = str(row.get("agentic_family") or row.get("source_id") or f"curated_{vkind}")
        task_id = str(row.get("task_id") or f"agentic_{idx}")
        try:
            tier = int(row.get("difficulty_tier", 2))
        except (TypeError, ValueError):
            tier = 2
        tier = tier if tier in (1, 2, 3) else 2
        try:
            dscore = float(row.get("difficulty_score", 0.5))
        except (TypeError, ValueError):
            dscore = 0.5
        if vkind == "math" and row.get("gold_answer"):
            pool.append(
                {
                    "task_id": task_id,
                    "prompt": str(row["prompt"]),
                    "verifier": "math",
                    "gold_answer": str(row["gold_answer"]),
                    "test_code": "",
                    "family": fam,
                    "difficulty_tier": tier,
                    "difficulty_score": dscore,
                }
            )
        elif vkind == "code_test" and row.get("test_code"):
            pool.append(
                {
                    "task_id": task_id,
                    "prompt": str(row["prompt"]),
                    "verifier": "code_test",
                    "gold_answer": "",
                    "test_code": str(row["test_code"]),
                    "family": fam,
                    "difficulty_tier": tier,
                    "difficulty_score": dscore,
                }
            )
    return pool


def merge_extra_curated_tasks(
    curated_pool: list[dict[str, Any]],
    extra_jsonl: Path | None,
) -> int:
    """Append deduplicated verified tasks from `extra_jsonl` into `curated_pool` in place."""
    if extra_jsonl is None or not Path(extra_jsonl).is_file():
        return 0
    extra = load_curated_agentic_pool(extra_jsonl)
    if not extra:
        return 0
    seen_ids = {str(item.get("task_id") or "") for item in curated_pool}
    seen_prompts = {" ".join(str(item.get("prompt") or "").lower().split()) for item in curated_pool}
    added = 0
    for item in extra:
        tid = str(item.get("task_id") or "")
        pkey = " ".join(str(item.get("prompt") or "").lower().split())
        if (tid and tid in seen_ids) or (pkey and pkey in seen_prompts):
            continue
        if tid:
            seen_ids.add(tid)
        if pkey:
            seen_prompts.add(pkey)
        curated_pool.append(item)
        added += 1
    return added


def load_math_tir_demos(path: Path | None) -> list[dict[str, Any]]:
    """Load sandbox-verified multi-turn Math-TIR demonstrations (strictly zero-`<think>`)."""
    if path is None or not Path(path).is_file():
        return []
    demos: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            problem = str(row.get("problem") or "").strip()
            gold = str(row.get("gold_answer") or "").strip()
            turns = row.get("code_turns") or []
            if not problem or not gold or not isinstance(turns, list) or not turns:
                continue
            if has_explicit_cot_leak(problem) or has_explicit_cot_leak(gold):
                continue
            clean_turns: list[dict[str, str]] = []
            valid = True
            for t in turns:
                if not isinstance(t, dict):
                    valid = False
                    break
                code = str(t.get("code") or "").strip()
                out = str(t.get("sandbox_out") or "(no output)").strip()
                if not code or has_explicit_cot_leak(code) or has_explicit_cot_leak(out):
                    valid = False
                    break
                clean_turns.append({"code": code, "sandbox_out": out})
            if not valid or not clean_turns:
                continue
            demos.append(
                {
                    "demo_id": str(row.get("demo_id") or f"tir:{len(demos)}"),
                    "problem": problem,
                    "gold_answer": gold,
                    "code_turns": clean_turns,
                    "has_error_recovery": bool(row.get("has_error_recovery")),
                }
            )
    return demos


def render_tir_demo_episode(demo: dict[str, Any], spec: HarnessSpec) -> dict[str, Any]:
    """Render a protocol-agnostic sandbox-verified Math-TIR trajectory into `spec`'s harness syntax."""
    prompt = (
        f"{demo['problem']}\n\n"
        "You may write Python/SymPy scripts to compute and verify your calculation, "
        "then submit the exact final value."
    )
    turns: list[tuple[str, str | None, str | None]] = []
    for t in demo["code_turns"]:
        code = str(t["code"]).strip()
        obs = str(t.get("sandbox_out") or "(no output)").strip()
        if spec.os_persona == "windows_powershell" and "/workspace/" in obs:
            obs = obs.replace("/workspace/", f"{spec.workspace_root}\\")
        turns.append((format_harness_action("run_python", code, spec), "Sandbox Output", obs))
    gold = str(demo["gold_answer"]).strip()
    turns.append((format_harness_action("submit_answer", gold, spec), None, None))
    return {
        "prompt": prompt,
        "turns": turns,
        "gold_answer": gold,
        "submitted_answer": gold,
        "verifier": "math",
        "test_code": "",
        "has_error_recovery": bool(demo.get("has_error_recovery")),
    }


def run_agentic_eval(
    omni: Any,
    tokenizer: Any,
    eval_tasks: list[dict[str, Any]],
    *,
    kb: OfflineKnowledgeSearch | None,
    sandbox_pool: AsyncMicroSandboxPool,
    max_turns: int,
    max_turn_tokens: int,
    max_episode_tokens: int,
    sandbox_timeout: float,
    device: Any,
    eval_batch_size: int = 16,
    harness: HarnessSpec = DEFAULT_EVAL_HARNESS,
) -> dict[str, Any]:
    """Evaluate greedy multi-turn agentic `pass@1` without format-only shaping rewards."""
    if not eval_tasks:
        return {}
    bsz = max(1, int(eval_batch_size))
    scores: list[float] = []
    by_family: dict[str, list[float]] = {}
    total_turns = 0.0
    total_searches = 0.0
    total_leaks = 0

    for start in range(0, len(eval_tasks), bsz):
        chunk = eval_tasks[start : start + bsz]
        group_specs = [
            {
                "harness": harness,
                "prompt": item["prompt"],
                "verifier": item["verifier"],
                "gold_answer": item.get("gold_answer", ""),
                "test_code": item.get("test_code", ""),
                "family": item.get("family") or item.get("agentic_family") or item["verifier"],
                "difficulty_tier": int(item.get("difficulty_tier", 2)),
                "is_parametric": False,
            }
            for item in chunk
        ]
        chunk_res = rollout_multiplexed_agentic_groups(
            omni,
            tokenizer,
            group_specs,
            sandbox_pool,
            kb,
            group_size=1,
            max_turns=max_turns,
            max_turn_tokens=max_turn_tokens,
            max_episode_tokens=max_episode_tokens,
            sandbox_timeout=sandbox_timeout,
            search_toll=0.0,
            min_correct_reward=1.0,
            temperature=0.0,
            top_p=1.0,
            device=device,
            compute_old_logprobs=False,
            allow_format_shaping=False,
        )
        for res in chunk_res:
            sc = float(res["rewards"][0]) if res["rewards"] else 0.0
            scores.append(sc)
            by_family.setdefault(str(res["family"]), []).append(sc)
            total_turns += float(res["mean_turns"])
            total_searches += float(res["mean_searches"])
            total_leaks += int(res["cot_leaks"])

    n = len(scores)
    summary: dict[str, Any] = {
        "eval_count": n,
        "eval_pass1": sum(scores) / n,
        "eval_cot_leak_rate": total_leaks / n,
        "eval_mean_turns": total_turns / n,
        "eval_mean_searches": total_searches / n,
    }
    for fam, vals in sorted(by_family.items()):
        summary[f"eval_{fam}_pass1"] = sum(vals) / len(vals)
    return summary


class CuratedAgenticStaircaseIndex:
    """Per-family + per-tier staircase sampler for curated multi-turn agentic tasks."""

    def __init__(self, pool: list[dict[str, Any]], rng: random.Random) -> None:
        self.pool = list(pool)
        self.rng = rng
        self.by_family_tier: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self.by_tier: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: []}
        families_set: list[str] = []
        for item in self.pool:
            fam = str(item["family"])
            tier = int(item.get("difficulty_tier", 2))
            if tier not in (1, 2, 3):
                tier = 2
            if fam not in families_set:
                families_set.append(fam)
            self.by_family_tier.setdefault((fam, tier), []).append(item)
            self.by_tier[tier].append(item)
        self.families: tuple[str, ...] = tuple(sorted(families_set))
        self._cursors: dict[tuple[str, int], int] = {}
        for key, items in self.by_family_tier.items():
            self.rng.shuffle(items)
            self._cursors[key] = 0
        for t in (1, 2, 3):
            self.rng.shuffle(self.by_tier[t])
        self._tier_cursors = {1: 0, 2: 0, 3: 0}

    def sample(
        self,
        *,
        step: int,
        max_updates: int,
        family_difficulties: dict[str, int],
        mode: str = "staircase",
    ) -> dict[str, Any]:
        if mode == "uniform" or not self.families:
            return self.rng.choice(self.pool)
        fam = self.rng.choice(self.families)
        # Combine adaptive per-family competence edge with global staircase ceiling/floor
        progress = min(max(step / float(max(max_updates, 1)), 0.0), 1.0)
        if progress < 0.30:
            stair_probs = {1: 0.70, 2: 0.25, 3: 0.05}
        elif progress < 0.70:
            stair_probs = {1: 0.20, 2: 0.55, 3: 0.25}
        else:
            stair_probs = {1: 0.10, 2: 0.30, 3: 0.60}
        # 50% adaptive per-family competence-edge tier, 50% global staircase mix
        if self.rng.random() < 0.50 and fam in family_difficulties:
            target_tier = int(family_difficulties[fam])
        else:
            target_tier = self.rng.choices([1, 2, 3], weights=[stair_probs[1], stair_probs[2], stair_probs[3]], k=1)[0]

        for candidate_tier in (target_tier, 2, 1, 3):
            bucket = self.by_family_tier.get((fam, candidate_tier))
            if bucket:
                key = (fam, candidate_tier)
                idx = self._cursors[key]
                if idx >= len(bucket):
                    self.rng.shuffle(bucket)
                    idx = 0
                self._cursors[key] = idx + 1
                return bucket[idx]
        for candidate_tier in (target_tier, 2, 1, 3):
            bucket = self.by_tier[candidate_tier]
            if bucket:
                idx = self._tier_cursors[candidate_tier]
                if idx >= len(bucket):
                    self.rng.shuffle(bucket)
                    idx = 0
                self._tier_cursors[candidate_tier] = idx + 1
                return bucket[idx]
        return self.rng.choice(self.pool)


def run_protocol_warmup(
    omni: Any,
    tokenizer: Any,
    *,
    kb: OfflineKnowledgeSearch | None,
    sft_iter: Any,
    math_sft_iter: Any = None,
    tir_demos: list[dict[str, Any]] | None = None,
    steps: int,
    base_lr: float,
    source_lr_scale: float,
    lexical_lr_scale: float,
    moe_lr_scale: float,
    optimizer_name: str,
    weight_decay: float,
    grad_clip: float,
    seed: int,
    device: Any,
    batch_size: int = 4,
    sft_replay_weight: float = 0.5,
    max_episode_tokens: int = 2048,
) -> dict[str, float]:
    """Brief SFT warmup teaching tool, Math-TIR error-recovery & `submit_answer` across all 3 protocols."""
    import torch
    from src.omni_core import CE_SHARD_ROWS, build_packed_metadata, build_sweep2_schedule, sharded_tied_ce_loss
    from tools.prepare_omni_dataset import IM_END, IM_START

    if steps <= 0:
        return {"steps": 0, "mean_ce": 0.0, "last_ce": 0.0, "wall_s": 0.0, "tir_episodes": 0.0}

    _, im_end_id = resolve_chat_stop_ids(tokenizer)
    param_groups, trainable_params = configure_phase4_rlvr_parameters(
        omni,
        None,
        lr=base_lr,
        source_lr_scale=source_lr_scale,
        lexical_lr_scale=lexical_lr_scale,
        moe_lr_scale=moe_lr_scale,
    )
    group_base_lrs = [float(g["lr"]) for g in param_groups]
    warmup_opt = build_optimizer(param_groups, optimizer_name, weight_decay)
    rng = random.Random(seed + 4_200_001)
    tir_list = list(tir_demos) if tir_demos else []
    err_rec_demos = [d for d in tir_list if d.get("has_error_recovery")]
    clean_tir_demos = [d for d in tir_list if not d.get("has_error_recovery")]

    prev_ckpt = omni.engine.gradient_checkpointing
    omni.engine.gradient_checkpointing = True
    omni.train()
    ce_vals: list[float] = []
    tir_episodes_used = 0
    t0 = time.monotonic()

    def _encode_demo_episode(spec: HarnessSpec, demo: dict[str, Any]) -> tuple[list[int], list[tuple[int, int]]]:
        seq = format_initial_agentic_prefix(tokenizer, spec, demo["prompt"])
        spans: list[tuple[int, int]] = []
        for asst_txt, obs_hdr, obs_body in demo["turns"]:
            start = len(seq)
            asst_ids = tokenizer.encode(asst_txt, add_special_tokens=False) + [im_end_id]
            seq.extend(asst_ids)
            spans.append((start, len(seq)))
            if obs_hdr is not None and obs_body is not None:
                obs_txt = f"\n{IM_START}user\n[{obs_hdr}]\n{obs_body.strip()}{IM_END}\n{IM_START}assistant\n"
                seq.extend(tokenizer.encode(obs_txt, add_special_tokens=False))
        return seq, spans

    try:
        for w_step in range(1, steps + 1):
            frac = float(w_step - 1) / float(max(steps - 1, 1))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))
            for grp, grp_base in zip(warmup_opt.param_groups, group_base_lrs):
                lr_val = grp_base * lr_mult
                if isinstance(grp["lr"], torch.Tensor):
                    grp["lr"].fill_(lr_val)
                else:
                    grp["lr"] = lr_val

            seqs: list[list[int]] = []
            spans_list: list[list[tuple[int, int]]] = []
            for b_i in range(batch_size):
                ep_seed = seed * 1009 + w_step * 97 + b_i
                spec = (
                    sample_harness_spec(rng, step=50, max_updates=100, curriculum="staircase")
                    if (b_i % 2 == 0)
                    else sample_harness_spec(rng, curriculum="uniform")
                )
                used_tir = False
                if tir_list and rng.random() >= 0.35:
                    if err_rec_demos and rng.random() < 0.45:
                        raw_demo = rng.choice(err_rec_demos)
                    else:
                        raw_demo = rng.choice(clean_tir_demos or tir_list)
                    demo = render_tir_demo_episode(raw_demo, spec)
                    seq, spans = _encode_demo_episode(spec, demo)
                    if len(seq) <= max_episode_tokens:
                        used_tir = True
                    else:
                        demo = generate_protocol_warmup_episode(ep_seed, spec, kb=kb)
                        seq, spans = _encode_demo_episode(spec, demo)
                else:
                    demo = generate_protocol_warmup_episode(ep_seed, spec, kb=kb)
                    seq, spans = _encode_demo_episode(spec, demo)
                if used_tir:
                    tir_episodes_used += 1
                seqs.append(seq)
                spans_list.append(spans)

            flat_ids, mask_list, target_list, _ = build_multiturn_supervision_arrays(
                seqs, spans_list, [1.0] * len(seqs)
            )
            lengths = [len(s) for s in seqs]
            flat_dev = torch.tensor(flat_ids, dtype=torch.long, device=device)
            mask_dev = torch.tensor(mask_list, dtype=torch.bool, device=device)
            targets_dev = torch.tensor(target_list, dtype=torch.long, device=device)
            packed = build_packed_metadata(lengths, device)
            schedule = build_sweep2_schedule(packed, mask_dev)

            warmup_opt.zero_grad(set_to_none=True)
            hidden = omni.forward_packed(
                flat_dev, packed, schedule, vision_output=None, audio_output=None
            )
            sup_h = hidden[schedule.loss_subindices]
            del hidden
            ce_loss, _ = sharded_tied_ce_loss(
                sup_h, targets_dev, omni.engine.core.lm_head.weight, shard_rows=CE_SHARD_ROWS
            )
            ce_val = float(ce_loss.detach().item())
            ce_loss.backward()
            del ce_loss, sup_h, flat_dev, mask_dev, targets_dev, packed, schedule

            warmup_replay_iter = None
            if sft_iter is not None and math_sft_iter is not None:
                warmup_replay_iter = sft_iter if (w_step % 2 == 1) else math_sft_iter
            elif sft_iter is not None:
                warmup_replay_iter = sft_iter
            elif math_sft_iter is not None:
                warmup_replay_iter = math_sft_iter

            if warmup_replay_iter is not None and sft_replay_weight > 0.0:
                sft_batch = next(warmup_replay_iter)
                sft_loss = compute_supervised_replay_loss(omni, sft_batch, device)
                (float(sft_replay_weight) * sft_loss).backward()
                del sft_loss, sft_batch

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
            warmup_opt.step()
            warmup_opt.zero_grad(set_to_none=True)
            if omni.engine.sweep2_moe is not None:
                omni.engine.sweep2_moe.reset_step_stats()
            ce_vals.append(ce_val)
    finally:
        omni.engine.gradient_checkpointing = prev_ckpt
        del warmup_opt
        torch.cuda.empty_cache()

    return {
        "steps": float(steps),
        "mean_ce": sum(ce_vals) / max(len(ce_vals), 1),
        "last_ce": ce_vals[-1] if ce_vals else 0.0,
        "wall_s": time.monotonic() - t0,
        "tir_episodes": float(tir_episodes_used),
    }


def train_phase4b_agentic(args: argparse.Namespace) -> int:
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
    from safetensors.torch import load_file
    from src.omni_checkpoint import load_omni_checkpoint
    from src.omni_data import OmniShardDataset
    from tools.prepare_omni_dataset import load_omni_tokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 4B Agentic RL requires a BF16-capable CUDA GPU")

    torch.set_num_threads(8)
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

    step = 0
    init_tier = 1 if args.curriculum == "staircase" else 2
    family_difficulties: dict[str, int] = {
        fam: init_tier for fam in ParametricVariantGenerator.FAMILIES
    }
    curated_pool = load_curated_agentic_pool(args.tasks_jsonl)
    extra_tasks_added = merge_extra_curated_tasks(curated_pool, args.extra_tasks_jsonl)
    eval_pool = (
        load_curated_agentic_pool(args.eval_tasks_jsonl)
        if args.eval_tasks_jsonl is not None and Path(args.eval_tasks_jsonl).is_file()
        else []
    )
    if args.coverage_epochs and not curated_pool:
        raise ValueError("Full coverage requires a non-empty curated task bank")
    coverage = (
        CoverageFirstTaskSampler(
            curated_pool, epochs=args.coverage_epochs, seed=args.seed,
            task_keys=[f"{args.tasks_jsonl}:{i}:{row.get('task_id', i)}" for i, row in enumerate(curated_pool)],
        ) if args.coverage_epochs else None
    )
    for item in curated_pool:
        family_difficulties.setdefault(str(item["family"]), init_tier)

    kb = (
        OfflineKnowledgeSearch(args.knowledge_db)
        if args.knowledge_db is not None and Path(args.knowledge_db).is_file()
        else None
    )
    variant_gen = ParametricVariantGenerator()

    sft_ds: OmniShardDataset | None = None
    cpt_ds: OmniShardDataset | None = None
    math_sft_ds: OmniShardDataset | None = None
    sft_iter = None
    cpt_iter = None
    math_sft_iter = None
    replay_ep_cap = max(4096, args.replay_batch_tokens * 2)
    if (args.sft_replay_weight > 0.0 or (args.mode == "start" and args.protocol_warmup_steps > 0)) and args.sft_replay_dir.is_dir():
        sft_ds = OmniShardDataset(
            args.sft_replay_dir,
            split="train",
            max_batch_tokens=args.replay_batch_tokens,
            max_episode_tokens=replay_ep_cap,
            max_batch_images=8,
            max_batch_videos=2,
            max_batch_audios=8,
            max_batch_episodes=16,
            max_image_dim=args.max_image_dim,
            whisper_dir=args.whisper_dir,
            seed=args.seed,
        )
        sft_iter = sft_ds.iter_batches(
            device, shuffle=True, infinite=True, prefetch=0, decode_workers=1
        )
    if args.cpt_replay_weight > 0.0 and args.cpt_replay_dir.is_dir():
        cpt_ds = OmniShardDataset(
            args.cpt_replay_dir,
            split="train",
            max_batch_tokens=args.replay_batch_tokens,
            max_episode_tokens=replay_ep_cap,
            max_batch_images=4,
            max_batch_videos=1,
            max_batch_audios=4,
            max_batch_episodes=16,
            max_image_dim=args.max_image_dim,
            whisper_dir=args.whisper_dir,
            seed=args.seed + 999,
        )
        cpt_iter = cpt_ds.iter_batches(
            device, shuffle=True, infinite=True, prefetch=0, decode_workers=1
        )
    if (
        (args.math_sft_replay_weight > 0.0 or (args.mode == "start" and args.protocol_warmup_steps > 0))
        and args.math_sft_replay_dir is not None
        and (Path(args.math_sft_replay_dir) / "manifest.json").is_file()
    ):
        math_sft_ds = OmniShardDataset(
            args.math_sft_replay_dir,
            split="train",
            max_batch_tokens=args.replay_batch_tokens,
            max_episode_tokens=replay_ep_cap,
            max_batch_images=0,
            max_batch_videos=0,
            max_batch_audios=0,
            max_batch_episodes=16,
            max_image_dim=args.max_image_dim,
            whisper_dir=args.whisper_dir,
            seed=args.seed + 1999,
        )
        math_sft_iter = math_sft_ds.iter_batches(
            device, shuffle=True, infinite=True, prefetch=0, decode_workers=1
        )

    math_tir_demos = (
        load_math_tir_demos(args.math_tir_demos_jsonl)
        if args.mode == "start" and args.protocol_warmup_steps > 0
        else []
    )
    if args.mode == "start" and args.protocol_warmup_steps > 0:
        warmup_stats = run_protocol_warmup(
            omni,
            tokenizer,
            kb=kb,
            sft_iter=sft_iter,
            math_sft_iter=math_sft_iter,
            tir_demos=math_tir_demos,
            steps=args.protocol_warmup_steps,
            base_lr=args.protocol_warmup_lr,
            source_lr_scale=args.source_lr_scale,
            lexical_lr_scale=args.lexical_lr_scale,
            moe_lr_scale=args.moe_lr_scale,
            optimizer_name=args.optimizer,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            seed=args.seed,
            device=device,
            max_episode_tokens=min(args.max_episode_tokens, 2048),
        )
        append_progress(
            log_path,
            event="protocol_warmup_done",
            step=0,
            phase="4b",
            warmup_steps=int(warmup_stats["steps"]),
            warmup_tir_episodes=int(warmup_stats.get("tir_episodes", 0)),
            warmup_tir_pool=len(math_tir_demos),
            warmup_mean_ce=round(float(warmup_stats["mean_ce"]), 4),
            warmup_last_ce=round(float(warmup_stats["last_ce"]), 4),
            warmup_wall_s=round(float(warmup_stats["wall_s"]), 2),
        )

    param_groups, trainable_params = configure_phase4_rlvr_parameters(
        omni,
        None,
        lr=args.lr,
        source_lr_scale=args.source_lr_scale,
        lexical_lr_scale=args.lexical_lr_scale,
        moe_lr_scale=args.moe_lr_scale,
    )
    optimizer = build_optimizer(param_groups, args.optimizer, args.weight_decay)

    warp_buffer = HostWARPAnchorBuffer(
        omni,
        ema_decay=args.ema_decay,
        slerp_alpha=args.slerp_alpha,
        pin_memory=True,
    )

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
        load_coverage_state(args.checkpoint_dir, coverage)

    rng = random.Random(args.seed + step * 7919)
    curated_index = (
        CuratedAgenticStaircaseIndex(curated_pool, rng) if curated_pool else None
    )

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
        curriculum=args.curriculum,
        max_updates=args.max_updates,
        loaded_parent_tensors=loaded_parent_tensors,
        trainable_tensors=len(trainable_params),
        knowledge_db_loaded=kb is not None,
        curated_agentic_pool=len(curated_pool),
        extra_tasks_loaded=extra_tasks_added,
        math_tir_demos_loaded=len(math_tir_demos),
        math_sft_replay_loaded=math_sft_iter is not None,
        eval_task_count=len(eval_pool),
        **coverage_fields(coverage),
    )

    last_saved_scored = coverage.coverage_metrics()["scored"] if coverage is not None else 0
    last_saved_key: tuple[int, int] | None = None

    def save_training_state() -> None:
        nonlocal last_saved_scored, last_saved_key
        ckpt_dir = ckpt_root / checkpoint_name(step, coverage)
        save_rl_training_checkpoint(
            ckpt_dir, omni, optimizer, warp_buffer,
            cursor={"step": step, "family_difficulties": dict(family_difficulties)},
            phase="phase-4b-agentic-rl", contract=contract, coverage=coverage,
        )
        last_saved_scored = coverage.coverage_metrics()["scored"] if coverage is not None else 0
        last_saved_key = (step, last_saved_scored)
        prune_old_checkpoints(ckpt_root, keep_last=2)
        append_progress(log_path, event="checkpoint", step=step, phase="4b",
                        checkpoint_dir=str(ckpt_dir), **coverage_fields(coverage))

    max_buffer_lag = 3
    max_waves = 3
    signal_group_buffer: deque[dict[str, Any]] = deque(
        maxlen=max(12, args.prompts_per_step * 6)
    )
    zero_var_streak = 0

    try:
        step_wall_t0 = time.monotonic()
        while not training_complete(step, args.max_updates, coverage):
            while (
                signal_group_buffer
                and (step - int(signal_group_buffer[0]["produced_step"])) > max_buffer_lag
            ):
                signal_group_buffer.popleft()

            active_packs: list[dict[str, Any]] = []
            while signal_group_buffer and len(active_packs) < args.prompts_per_step:
                buf_pack = signal_group_buffer.popleft()
                buf_pack["lag"] = step - int(buf_pack["produced_step"])
                active_packs.append(buf_pack)
            used_buffered_groups = len(active_packs)

            surplus_on_policy_packs: list[dict[str, Any]] = []
            round_results: list[dict[str, Any]] = list(active_packs)
            waves_tried = 0
            eff_temp = args.temperature

            t_rollout_start = time.monotonic()
            for wave_idx in range(max_waves):
                needed = args.prompts_per_step - len(active_packs)
                if needed <= 0:
                    break
                waves_tried += 1
                total_groups = needed + args.oversubscribe_groups
                eff_temp = min(
                    1.25,
                    args.temperature + 0.05 * float(min(zero_var_streak + wave_idx, 6)),
                )
                group_specs: list[dict[str, Any]] = []
                coverage_batch = coverage.sample_batch(total_groups) if coverage is not None else []
                if coverage is not None and not coverage_batch:
                    break
                for group_i in range(len(coverage_batch) if coverage is not None else total_groups):
                    variant_counter += 1
                    harness_step = (
                        int(round(coverage.coverage_metrics()["coverage_fraction"] * 1000))
                        if coverage is not None
                        else step
                    )
                    harness_max = 1000 if coverage is not None else args.max_updates
                    harness = sample_harness_spec(
                        rng,
                        step=harness_step,
                        max_updates=harness_max,
                        curriculum=args.curriculum,
                    )
                    use_param = coverage is None and (
                        (curated_index is None) or (rng.random() < args.parametric_ratio)
                    )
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
                                "difficulty_tier": diff,
                                "is_parametric": True,
                            }
                        )
                    else:
                        assert curated_index is not None
                        picked = (
                            coverage_batch[group_i].row if coverage is not None
                            else curated_index.sample(
                                step=step, max_updates=args.max_updates,
                                family_difficulties=family_difficulties, mode=args.curriculum,
                            )
                        )
                        group_specs.append(
                            {
                                "harness": harness,
                                "prompt": picked["prompt"],
                                "verifier": picked["verifier"],
                                "gold_answer": picked["gold_answer"],
                                "test_code": picked["test_code"],
                                "family": picked["family"],
                                "difficulty_tier": int(picked.get("difficulty_tier", 2)),
                                "is_parametric": False,
                            }
                        )

                use_format_shaping = (
                    args.format_shaping_until_step > 0 and step < args.format_shaping_until_step
                )
                wave_results = rollout_multiplexed_agentic_groups(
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
                    temperature=eff_temp,
                    top_p=args.top_p,
                    device=device,
                    compute_old_logprobs=False,
                    allow_format_shaping=use_format_shaping,
                )
                round_results.extend(wave_results)
                if coverage is not None:
                    if len(wave_results) != len(coverage_batch):
                        raise RuntimeError("Coverage rollout returned fewer scored groups than queued")
                    for sample, res in zip(coverage_batch, wave_results):
                        coverage.record_outcome(sample, res["rewards"], has_signal=res["has_signal"])

                for res in wave_results:
                    fam = res["family"]
                    if fam in family_difficulties:
                        next_diff, _ = update_curriculum_difficulty(
                            family_difficulties[fam], res["rewards"]
                        )
                        family_difficulties[fam] = next_diff
                    if res["has_signal"]:
                        res["produced_step"] = step
                        if len(active_packs) < args.prompts_per_step:
                            res["lag"] = 0
                            active_packs.append(res)
                        else:
                            surplus_on_policy_packs.append(res)
            t_rollout = time.monotonic() - t_rollout_start

            all_rewards = [r for res in round_results for r in res["rewards"]]
            cot_leaks = sum(int(res["cot_leaks"]) for res in round_results)
            mean_searches = sum(float(res["mean_searches"]) for res in round_results) / max(
                len(round_results), 1
            )
            mean_turns = sum(float(res["mean_turns"]) for res in round_results) / max(
                len(round_results), 1
            )

            if not active_packs:
                zero_var_streak += 1
                append_progress(
                    log_path,
                    event="zero_variance_round",
                    step=step,
                    phase="4b",
                    waves_tried=waves_tried,
                    zero_var_streak=zero_var_streak,
                    temperature=round(eff_temp, 3),
                    mean_reward=sum(all_rewards) / max(len(all_rewards), 1),
                    cot_leaks=cot_leaks,
                    mean_searches=mean_searches,
                    mean_turns=mean_turns,
                    difficulties=dict(family_difficulties),
                    **coverage_fields(coverage),
                )
                if coverage is not None and (
                    coverage.coverage_complete
                    or coverage.coverage_metrics()["scored"] - last_saved_scored >= max(500, args.save_interval * 2)
                ):
                    save_training_state()
                continue

            zero_var_streak = 0
            super_packs = merge_agentic_packs(active_packs, device)

            t_b2_start = time.monotonic()
            warp_buffer.swap_in_anchor(omni)
            prev_ckpt_anc = omni.engine.gradient_checkpointing
            omni.engine.gradient_checkpointing = False
            try:
                omni.eval()
                with torch.no_grad():
                    lm_w_anc = omni.engine.core.lm_head.weight
                    for sp in super_packs:
                        sup_h_anc = forward_agentic_pack(omni, sp)
                        sp["anchor_logprobs"] = sharded_selected_logprobs(
                            sup_h_anc, sp["targets"], lm_w_anc
                        )
            finally:
                omni.engine.gradient_checkpointing = prev_ckpt_anc
                warp_buffer.restore_live_policy(omni)
            t_b2 = time.monotonic() - t_b2_start

            t_b3_start = time.monotonic()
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
            lm_w = omni.engine.core.lm_head.weight
            for sp in super_packs:
                sup_h = forward_agentic_pack(omni, sp)
                known_mask = sp.get("old_lp_known_mask")
                if sp.get("old_logprobs") is None:
                    old_lp = sharded_selected_logprobs(
                        sup_h.detach(), sp["targets"], lm_w.detach()
                    )
                elif known_mask is not None:
                    miss_idx = torch.nonzero(~known_mask, as_tuple=False).squeeze(-1)
                    miss_lp = sharded_selected_logprobs(
                        sup_h.detach().index_select(0, miss_idx),
                        sp["targets"].index_select(0, miss_idx),
                        lm_w.detach(),
                    )
                    old_lp = sp["old_logprobs"].clone()
                    old_lp.index_copy_(0, miss_idx, miss_lp)
                else:
                    old_lp = sp["old_logprobs"]
                rl_loss, rl_metrics = sharded_rloo_kl_loss(
                    sup_h,
                    sp["targets"],
                    lm_w,
                    old_lp,
                    sp["anchor_logprobs"],
                    sp["token_advantages"],
                    eps_low=args.eps_low,
                    eps_high=args.eps_high,
                    kl_beta=args.kl_beta,
                    token_weights=sp["token_weights"],
                )
                rl_loss.backward()
                total_policy_loss += rl_metrics["policy_loss"]
                total_kl += rl_metrics["kl_div"]
                total_clip += rl_metrics["clip_frac"]
                rl_tokens += int(sp["targets"].numel())
                del sup_h, rl_loss
            t_b3 = time.monotonic() - t_b3_start

            t_replay_start = time.monotonic()
            sft_loss_val = 0.0
            cpt_loss_val = 0.0
            math_sft_loss_val = 0.0
            active_replays: list[tuple[str, Any, float]] = []
            if sft_iter is not None and args.sft_replay_weight > 0.0:
                active_replays.append(("sft", sft_iter, float(args.sft_replay_weight)))
            if cpt_iter is not None and args.cpt_replay_weight > 0.0:
                active_replays.append(("cpt", cpt_iter, float(args.cpt_replay_weight)))
            if math_sft_iter is not None and args.math_sft_replay_weight > 0.0:
                active_replays.append(("math_sft", math_sft_iter, float(args.math_sft_replay_weight)))
            if active_replays:
                r_name, r_iter, r_weight = active_replays[step % len(active_replays)]
                r_scale = r_weight * float(len(active_replays))
                r_batch = next(r_iter)
                r_loss = compute_supervised_replay_loss(omni, r_batch, device)
                r_val = float(r_loss.item())
                (r_loss * r_scale).backward()
                del r_batch, r_loss
                if r_name == "sft":
                    sft_loss_val = r_val
                elif r_name == "cpt":
                    cpt_loss_val = r_val
                else:
                    math_sft_loss_val = r_val
            t_replay = time.monotonic() - t_replay_start

            # Compute exact pre-step `old_logprobs` only for surplus `has_signal` groups entering `signal_group_buffer`
            t_buf_start = time.monotonic()
            if surplus_on_policy_packs:
                buf_cap = signal_group_buffer.maxlen or len(surplus_on_policy_packs)
                surplus_to_keep = surplus_on_policy_packs[:buf_cap]
                compute_superpacked_old_logprobs(omni, surplus_to_keep, device)
                for s_pack in surplus_to_keep:
                    signal_group_buffer.append(s_pack)
            t_b1_buf = time.monotonic() - t_buf_start

            t_opt_start = time.monotonic()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item()
            )
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite Phase 4B grad_norm at step {step + 1}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if omni.engine.sweep2_moe is not None:
                omni.engine.sweep2_moe.reset_step_stats()

            warp_buffer.update_ema(omni)
            step += 1
            if step % args.anchor_refresh_interval == 0:
                warp_buffer.refresh_slerp_anchor()
            t_opt_warp = time.monotonic() - t_opt_start

            finished = training_complete(step, args.max_updates, coverage)
            elapsed = max(time.monotonic() - step_wall_t0, 1e-9)
            if step <= 4 or step % args.log_interval == 0 or finished:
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
                    math_sft_replay_loss=math_sft_loss_val,
                    grad_norm=grad_norm,
                    rl_tokens=rl_tokens,
                    used_buffered_groups=used_buffered_groups,
                    buffered_groups=len(signal_group_buffer),
                    difficulties=dict(family_difficulties),
                    step_seconds=elapsed,
                    t_rollout=round(t_rollout, 3),
                    t_b1_buf=round(t_b1_buf, 3),
                    t_b2=round(t_b2, 3),
                    t_b3=round(t_b3, 3),
                    t_replay=round(t_replay, 3),
                    t_opt_warp=round(t_opt_warp, 3),
                    task_success_rate=sum(r >= args.min_correct_reward for r in all_rewards) / max(len(all_rewards), 1),
                    format_only_rate=sum(0 < r < args.min_correct_reward for r in all_rewards) / max(len(all_rewards), 1),
                    format_shaping_active=(
                        args.format_shaping_until_step > 0 and (step - 1) < args.format_shaping_until_step
                    ),
                    **coverage_fields(coverage),
                )

            if (
                step == 1
                or step % args.save_interval == 0
                or finished
                or (
                    coverage is not None
                    and coverage.coverage_metrics()["scored"] - last_saved_scored
                    >= max(500, args.save_interval * 2)
                )
            ):
                save_training_state()
            step_wall_t0 = time.monotonic()

        # Resumable checkpoint stays live. Only the separately exported parent is blended.
        final_scored = coverage.coverage_metrics()["scored"] if coverage is not None else 0
        if last_saved_key != (step, final_scored) or not (ckpt_root / checkpoint_name(step, coverage)).is_dir():
            save_training_state()
        if args.final_pareto_alpha > 0.0:
            warp_buffer.apply_final_pareto_slerp(omni, alpha=args.final_pareto_alpha)
        if eval_pool:
            selected_eval = (
                eval_pool[: args.final_eval_tasks] if args.final_eval_tasks > 0 else eval_pool
            )
            final_metrics = run_agentic_eval(
                omni,
                tokenizer,
                selected_eval,
                kb=kb,
                sandbox_pool=sandbox_pool,
                max_turns=args.max_turns,
                max_turn_tokens=args.max_turn_tokens,
                max_episode_tokens=args.max_episode_tokens,
                sandbox_timeout=args.sandbox_timeout,
                device=device,
            )
            append_progress(
                log_path,
                event="final_validation",
                step=step,
                phase="4b",
                policy_variant="exported",
                **final_metrics,
                **coverage_fields(coverage),
            )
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
            **coverage_fields(coverage),
        )
    finally:
        warp_buffer.close()
        sandbox_pool.close()
        if kb is not None:
            kb.close()
        if sft_ds is not None:
            sft_ds.close()
        if cpt_ds is not None:
            cpt_ds.close()
        if math_sft_ds is not None:
            math_sft_ds.close()

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return train_phase4b_agentic(args)


if __name__ == "__main__":
    raise SystemExit(main())

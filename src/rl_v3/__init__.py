# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Modular Stage 4 RL v3 framework for ATSA OmniLanguageEngine.

Submodules:
  - ``tasks``: Stratified 6-track competence-edge task curriculum & O(1)-resumable samplers.
  - ``envs``: Stateful `/dev/shm` multi-tool environments (Python TIR, SWE workspace, Lean 4 LSP, FTS5 search, OOD harnesses).
  - ``objectives``: Strict binary ``{0,1}`` SAPO, calibrated Turn-GSPO, Dual-Clip DAPO, A-HPO damping, TIS/MIS TIM guard, and WARP KL.
  - ``rollout``: Batched incremental multi-turn decode (`EngineDecodeCache`), Adaptive-K scheduling, and 414-tensor engine setup.
"""

from src.rl_v3.envs import (
    EpisodeEnvSession,
    ParsedToolCall,
    SharedRLToolResources,
    build_track_prompt_ids,
    inspect_lean4_proof_diagnostics,
    parse_chatml_tool_call,
    parse_python_tool_call,
    seed_deterministic_bug,
    split_public_and_heldout_tests,
)
from src.rl_v3.objectives import (
    AdaptiveKLController,
    compute_turn_credit_advantages,
    cosine_warmup_lr_scale,
    has_repetition_collapse,
    score_rl_v3_episode,
    sharded_selected_logprobs_any,
    sharded_turn_gspo_kl_loss,
)
from src.rl_v3.rollout import (
    EngineDecodeCache,
    configure_rl_v3_optimizer,
    load_and_configure_rl_v3_engine,
    parse_k_schedule,
    rollout_group_batched,
    rollout_multiplexed_wave,
    sample_tokens_with_logprobs,
)
from src.rl_v3.sandbox import (
    build_bwrap_command,
    is_bwrap_available,
    run_sandboxed_python,
)
from src.rl_v3.tasks import (
    DEFAULT_TRACK_WEIGHTS,
    RL_V3_TRACKS,
    StratifiedCompetenceRLSampler,
    TieredRLTaskSampler,
    classify_rl_task_track,
)

__all__ = [
    "DEFAULT_TRACK_WEIGHTS",
    "RL_V3_TRACKS",
    "EngineDecodeCache",
    "EpisodeEnvSession",
    "ParsedToolCall",
    "SharedRLToolResources",
    "StratifiedCompetenceRLSampler",
    "TieredRLTaskSampler",
    "build_track_prompt_ids",
    "classify_rl_task_track",
    "compute_turn_credit_advantages",
    "configure_rl_v3_optimizer",
    "inspect_lean4_proof_diagnostics",
    "load_and_configure_rl_v3_engine",
    "parse_chatml_tool_call",
    "parse_k_schedule",
    "parse_python_tool_call",
    "rollout_group_batched",
    "sample_tokens_with_logprobs",
    "score_rl_v3_episode",
    "seed_deterministic_bug",
    "sharded_selected_logprobs_any",
    "sharded_turn_gspo_kl_loss",
    "split_public_and_heldout_tests",
]

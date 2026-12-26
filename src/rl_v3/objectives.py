# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stage 4 RL v3 Objectives: Strict Binary Outcome-Only SAPO / Turn-GSPO / DAPO, TIS/MIS, & Sharded WARP KL.

Key algorithmic components:
  1. ``score_rl_v3_episode``: Strictly binary ``{0.0, 1.0}`` outcome-only verifier with
     hard ``<think>``/CoT-leak, incomplete-tool, and repetition-collapse gates. ZERO partial
     credit, ZERO process rewards, ZERO efficiency bonuses, ZERO search/protocol tolls.
  2. ``compute_turn_credit_advantages``: Pure outcome-based Dr. GRPO / RLOO episode
     advantages derived solely from binary ``{0.0, 1.0}`` rewards (no ``1/std(R)`` bias),
     with optional A-HPO sparse-regime negative-advantage damping (preserving strict
     non-positive advantage on all ``R=0`` turns and zero turn-level shaping).
  3. ``sharded_turn_gspo_kl_loss``: Supports **SAPO** (Qwen Soft Adaptive Policy Optimization,
     smooth asymmetric sigmoid gating ``tau_pos < tau_neg``), calibrated **Turn-GSPO**
     (``eps_low=3e-4, eps_high=4e-4`` on length-normalized geometric-mean turn ratios),
     **Token-DAPO** (Clip-Higher ``0.20/0.28`` + Dual-Clip), and **RLOO**, paired with
     **TIS/MIS** Training-Inference Mismatch guards and numerically safe Schulman ``k3`` KL
     against ``HostWARPAnchorBuffer``.
"""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from io import StringIO
import tokenize
from typing import Any

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from src.core.blocks import CE_SHARD_ROWS, HIDDEN, VOCAB
from src.omni_triton_kernels import triton_ce_bwd_inplace_vec, triton_ce_logprobs
from src.rl_v3.envs import EpisodeEnvSession
from src.rl_v3.tasks import classify_rl_task_track
from src.rlvr_core import _use_extended_triton, compute_rloo_advantages
from src.rlvr_verifiers import (
    _CODE_BLOCK_RE,
    has_explicit_cot_leak,
    score_verifiable_task,
)

import math
import re
from dataclasses import dataclass

DEFAULT_GSPO_EPS_LOW: float = 3e-4
DEFAULT_GSPO_EPS_HIGH: float = 4e-4
DEFAULT_TOKEN_EPS_LOW: float = 0.20
DEFAULT_TOKEN_EPS_HIGH: float = 0.28
DEFAULT_SAPO_TAU_POS: float = 1.0
DEFAULT_SAPO_TAU_NEG: float = 1.05
DEFAULT_TIS_CAP: float = 2.0
DEFAULT_MIS_THRESHOLD: float = 0.5
SUPPORTED_RL_LOSS_MODES: tuple[str, ...] = ("sapo", "turn_gspo", "token_dapo", "rloo")


def resolve_clip_bounds(
    loss_mode: str,
    eps_low: float | None = None,
    eps_high: float | None = None,
) -> tuple[float, float]:
    """Return calibrated trust-region clip bounds matched to the ratio granularity of `loss_mode`."""
    if loss_mode == "turn_gspo":
        lo = DEFAULT_GSPO_EPS_LOW if eps_low is None else float(eps_low)
        hi = DEFAULT_GSPO_EPS_HIGH if eps_high is None else float(eps_high)
    else:
        lo = DEFAULT_TOKEN_EPS_LOW if eps_low is None else float(eps_low)
        hi = DEFAULT_TOKEN_EPS_HIGH if eps_high is None else float(eps_high)
    return lo, hi


_SHORT_STUCK_RE = re.compile(r"([^\s\-=*#_`~|])\1{23,}|(..)\2{11,}|(...)\3{8,}|(....)\4{6,}")
_INCREMENTING_ID_RE = re.compile(r"(?:^|[\s\"'`(/])(#[ \t]*|[A-Za-z_][A-Za-z0-9_.-]*?)(\d{1,5})\b", re.M)


def _has_incrementing_ids(text: str) -> bool:
    inc_runs: dict[str, tuple[int, int]] = {}
    for match in _INCREMENTING_ID_RE.finditer(text):
        prefix, num_s = match.group(1), match.group(2)
        val = int(num_s)
        prev = inc_runs.get(prefix)
        run_len = (prev[1] + 1) if (prev is not None and val == prev[0] + 1) else 1
        if run_len >= 8:
            return True
        inc_runs[prefix] = (val, run_len)
    return False


def has_repetition_collapse(text: str, *, min_block: int = 24, min_repeats: int = 6) -> bool:
    """Detect degenerate repetitive loops (even when followed by a final `\\boxed{...}` tail)."""
    s = (text or "").strip()
    if not s:
        return False
    tail = s[-2048:]
    # The two- to four-character patterns also match aligned code indentation.
    # Keep checking subsequent matches so whitespace cannot hide a real loop.
    if any(match[0].strip() for match in _SHORT_STUCK_RE.finditer(tail)):
        return True
    # Detect repeated identical CLI flags or arguments within a local window (e.g. `--include=*.mdc`)
    long_toks = [tok for tok in tail.split() if len(tok) >= 8 and any(c.isalnum() for c in tok)]
    if len(long_toks) >= 8:
        for i in range(0, max(1, len(long_toks) - 7), 4):
            win = long_toks[i : i + 24]
            for tok in set(win):
                if win.count(tok) >= 8:
                    return True
    # Detect incrementing number hallucinations (`# 114 # 115 ...`, `sweep3.py ... sweep12.py`)
    if _has_incrementing_ids(tail):
        return True
    if len(s) < min_block * min_repeats:
        return False
    # Check strided anchor substrings so loops occurring before a short closing answer are caught
    for block_len in (min_block, min_block * 2, min_block * 4):
        if len(tail) < block_len * min_repeats:
            continue
        stride = max(block_len, len(tail) // 16)
        for pos in range(0, len(tail) - block_len + 1, stride):
            pat = tail[pos : pos + block_len]
            if pat.strip() and tail.count(pat) >= min_repeats:
                return True
        pat_end = tail[-block_len:]
        if pat_end.strip() and tail.count(pat_end) >= min_repeats:
            return True
    # Also detect identical non-empty lines repeated consecutively >= min_repeats times
    lines = [ln.strip() for ln in tail.splitlines() if len(ln.strip()) >= 12]
    run = 1
    for i in range(1, len(lines)):
        if lines[i] == lines[i - 1]:
            run += 1
            if run >= min_repeats:
                return True
        else:
            run = 1
    return False


def has_code_repetition(code: str, *, patch: bool) -> bool:
    """Allow shared expression prefixes while checking repeated statements and prose."""
    if patch:
        code = re.sub(r"^[+\- ]", "", code, flags=re.MULTILINE)
    fragments: Counter[tuple[str, ...]] = Counter()
    prose: list[str] = []
    for raw in code.splitlines():
        line = raw.strip()
        if not line:
            continue
        if has_repetition_collapse(line):
            return True
        # Hunks can start or end inside a Python expression. Tokenize each line
        # independently so spacing and trailing comments cannot disguise repeats.
        statement: list[str] = []
        words_only = True
        try:
            for token in tokenize.generate_tokens(StringIO(line).readline):
                if token.type == tokenize.COMMENT:
                    prose.append(token.string)
                    fragments[("#", *token.string[1:].split())] += 1
                elif token.type == tokenize.OP and token.string == ";":
                    if statement:
                        fragments[tuple(statement)] += 1
                        statement.clear()
                elif token.string:
                    statement.append(token.string)
                    if token.type == tokenize.STRING:
                        prose.append(token.string)
                    if token.type not in (tokenize.NAME, tokenize.NUMBER):
                        words_only = False
        except (tokenize.TokenError, SyntaxError):
            prose.append(line)
        if statement:
            fragments[tuple(statement)] += 1
            if words_only:
                prose.append(" ".join(statement))
    return (
        any(count >= 6 for count in fragments.values())
        or _has_incrementing_ids(code)
        or has_repetition_collapse("\n".join(prose))
    )


@dataclass
class AdaptiveKLController:
    """Schulman / DeepMind adaptive KL beta controller preventing policy drift or freezing."""

    beta: float = 0.02
    target_kl: float = 0.04
    min_beta: float = 0.005
    max_beta: float = 0.15
    horizon: float = 40.0
    ema_kl: float = 0.0
    updates: int = 0

    def update(self, kl_value: float) -> float:
        kl = max(0.0, float(kl_value))
        self.updates += 1
        alpha = 0.2 if self.updates > 1 else 1.0
        self.ema_kl = (1.0 - alpha) * self.ema_kl + alpha * kl
        if self.target_kl <= 0.0:
            return self.beta
        prop_err = max(-0.2, min(0.2, (kl - self.target_kl) / self.target_kl))
        mult = 1.0 + prop_err / max(1.0, self.horizon / 10.0)
        self.beta = max(self.min_beta, min(self.max_beta, self.beta * mult))
        return self.beta

    def state_dict(self) -> dict[str, Any]:
        return {
            "beta": self.beta,
            "target_kl": self.target_kl,
            "min_beta": self.min_beta,
            "max_beta": self.max_beta,
            "horizon": self.horizon,
            "ema_kl": self.ema_kl,
            "updates": self.updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.beta = float(state.get("beta", self.beta))
        self.target_kl = float(state.get("target_kl", self.target_kl))
        self.min_beta = float(state.get("min_beta", self.min_beta))
        self.max_beta = float(state.get("max_beta", self.max_beta))
        self.horizon = float(state.get("horizon", self.horizon))
        self.ema_kl = float(state.get("ema_kl", self.ema_kl))
        self.updates = int(state.get("updates", self.updates))


def cosine_warmup_lr_scale(
    step: int,
    total_steps: int,
    *,
    warmup_steps: int = 50,
    min_lr_ratio: float = 0.25,
) -> float:
    """Smooth linear warmup + cosine decay multiplier for multi-day RL stability."""
    s = max(1, int(step))
    tot = max(s, int(total_steps))
    w = max(0, int(warmup_steps))
    if w > 0 and s <= w:
        return float(s) / float(w)
    if tot <= w:
        return 1.0
    progress = min(1.0, max(0.0, float(s - w) / float(max(1, tot - w))))
    return float(min_lr_ratio) + 0.5 * (1.0 - float(min_lr_ratio)) * (1.0 + math.cos(math.pi * progress))


def score_rl_v3_episode(
    task: dict[str, Any],
    session: EpisodeEnvSession,
    *,
    mean_loops: float = 1.0,
    max_loops: int = 4,
    partial_test_scale: float = 0.0,
    loop_efficiency_bonus: float = 0.0,
) -> float:
    """Compute strictly binary `{0.0, 1.0}` outcome-only return for an ``EpisodeEnvSession``.

    Hard invariants:
      - Returns ``1.0`` if and only if the final answer/solution passes 100% of verified
        ground-truth checks AND has zero ``<think>``/CoT leaks AND zero repetition collapse.
      - Otherwise returns strictly ``0.0``.
      - Zero partial credit, zero process rewards, zero loop-efficiency bonuses, and zero
        protocol/search shaping tolls. Passing nonzero ``partial_test_scale`` or
        ``loop_efficiency_bonus`` raises ``ValueError``.
    """
    del mean_loops, max_loops
    if float(partial_test_scale) != 0.0 or float(loop_efficiency_bonus) != 0.0:
        raise ValueError(
            "RL v3 enforces strictly binary {0.0, 1.0} outcome-only rewards: "
            "partial_test_scale and loop_efficiency_bonus must be 0.0"
        )

    if session.cot_leaked or session.ended_on_tool_call or session.truncated:
        return 0.0
    if getattr(session, "had_repetition_collapse", False):
        return 0.0
    if has_explicit_cot_leak(session.final_answer_text, session.final_answer_token_ids):
        return 0.0
    if has_repetition_collapse(session.final_answer_text):
        return 0.0

    track = session.track or classify_rl_task_track(task)
    vt = str(task.get("verifier_type") or task.get("verifier") or "math").strip().lower()
    payload = task.get("verifier_payload") or {}
    eval_task = {**task, "continuous_shaping": False} if task.get("continuous_shaping") else task

    if track == "agentic_ood_harness":
        if len(session.submitted_answers) != 1:
            return 0.0
        raw_ans = session.submitted_answers[0].strip()
        if (
            not raw_ans
            or has_explicit_cot_leak(raw_ans, session.final_answer_token_ids)
            or has_repetition_collapse(raw_ans)
        ):
            return 0.0
        if payload.get("tool_job"):
            return float(session.check_tool_job(raw_ans))
        if vt == "code_test":
            fenced = raw_ans if "```" in raw_ans else f"```python\n{raw_ans}\n```"
            term = float(score_verifiable_task(eval_task, fenced, session.final_answer_token_ids))
        else:
            term = float(score_verifiable_task(eval_task, raw_ans, session.final_answer_token_ids))
        return 1.0 if term >= 1.0 else 0.0

    final_txt = session.final_answer_text.strip()
    if not final_txt:
        return 0.0

    if track == "swe_workspace":
        if "starter_files" in payload:
            return float(session.check_workspace_modules())
        has_fenced = bool(_CODE_BLOCK_RE.search(final_txt))
        ws_sol = session.read_workspace_solution().strip()
        if has_fenced:
            term = float(score_verifiable_task(eval_task, final_txt, session.final_answer_token_ids))
        elif session.workspace_edited and ws_sol:
            ws_wrapped = f"```python\n{ws_sol}\n```"
            term = float(score_verifiable_task(eval_task, ws_wrapped, session.final_answer_token_ids))
        else:
            term = 0.0
    else:
        term = float(score_verifiable_task(eval_task, final_txt, session.final_answer_token_ids))

    return 1.0 if term >= 1.0 else 0.0


def compute_turn_credit_advantages(
    rewards: list[float] | torch.Tensor,
    episodes: list[dict[str, Any]],
    *,
    turn_credit_beta: float = 0.0,
    ahpo_neg_scale_min: float = 1.0,
) -> tuple[list[float], list[list[float]], bool]:
    """Compute strictly outcome-only Dr. GRPO / RLOO advantages from binary `{0.0, 1.0}` rewards.

    Guarantees:
      - Rejects any non-binary reward outside ``{0.0, 1.0}`` and any nonzero ``turn_credit_beta``.
      - Never divides by ``std(R)`` (eliminates Dr. GRPO difficulty bias).
      - Optional A-HPO sparse-regime negative-advantage damping (``ahpo_neg_scale_min < 1.0``)
        scales negative advantages by ``eta = max(min_scale, min(1.0, sqrt(n_pos / n_neg)))``
        when ``0 < n_pos < n_neg``, while strictly preserving ``A_i <= 0`` on all ``R_i = 0``
        episodes and identical advantages across all turns within each episode.
    """
    if float(turn_credit_beta) != 0.0:
        raise ValueError(
            "RL v3 enforces strict outcome-only advantages with zero turn-level shaping: "
            f"turn_credit_beta must be 0.0, got {turn_credit_beta!r}"
        )
    neg_min = float(ahpo_neg_scale_min)
    if not (0.0 < neg_min <= 1.0):
        raise ValueError(f"ahpo_neg_scale_min must lie in (0.0, 1.0], got {ahpo_neg_scale_min!r}")

    reward_vals = (
        [float(x) for x in rewards.detach().cpu().tolist()]
        if torch.is_tensor(rewards)
        else [float(x) for x in rewards]
    )
    for r in reward_vals:
        if r not in (0.0, 1.0):
            raise ValueError(
                f"RL v3 requires strictly binary {{0.0, 1.0}} episode rewards; got {r!r}"
            )

    adv_t, has_signal = compute_rloo_advantages(reward_vals)
    ep_advs = [float(x) for x in adv_t.tolist()]
    if len(ep_advs) != len(episodes):
        raise ValueError("rewards and episodes must have matching lengths")

    if has_signal and neg_min < 1.0:
        n_pos = sum(1 for r in reward_vals if r >= 0.5)
        n_neg = len(reward_vals) - n_pos
        if 0 < n_pos < n_neg:
            neg_scale = max(neg_min, min(1.0, math.sqrt(float(n_pos) / float(n_neg))))
            ep_advs = [a * neg_scale if a < 0.0 else a for a in ep_advs]

    per_ep_turn_advs: list[list[float]] = []
    for adv_i, ep in zip(ep_advs, episodes):
        turn_counts = list(ep.get("turn_token_counts") or [])
        n_turns = max(1, len(turn_counts))
        per_ep_turn_advs.append([adv_i] * n_turns)

    return ep_advs, per_ep_turn_advs, has_signal


@torch.no_grad()
def sharded_selected_logprobs_any(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    *,
    shard_rows: int = CE_SHARD_ROWS,
) -> torch.Tensor:
    """Compute exact FP32 ``log pi(targets[t] | hidden[t])`` on either CUDA (Triton) or CPU."""
    if hidden.ndim != 2 or weight.ndim != 2 or hidden.shape[1] != weight.shape[1]:
        raise ValueError("hidden [N, D] and weight [V, D] must have matching feature dim D")
    if targets.ndim != 1 or targets.shape[0] != hidden.shape[0]:
        raise ValueError("targets must have shape [N] matching hidden rows")
    n_rows = int(hidden.shape[0])
    out = torch.empty((n_rows,), dtype=torch.float32, device=hidden.device)
    if n_rows == 0:
        return out

    use_triton_lp = (
        hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and hidden.shape[1] == HIDDEN
        and weight.shape[0] == VOCAB
        and _use_extended_triton(hidden)
        and not torch.cuda.is_current_stream_capturing()
    )
    if use_triton_lp:
        eff_rows = max(int(shard_rows), 1024)
        logits_buf = torch.empty(
            (min(eff_rows, n_rows), weight.shape[0]), dtype=hidden.dtype, device=hidden.device
        )
        w_t = weight.t()
        for start in range(0, n_rows, eff_rows):
            end = min(start + eff_rows, n_rows)
            logits_c = logits_buf[: end - start]
            torch.matmul(hidden[start:end], w_t, out=logits_c)
            logp_c, _ = triton_ce_logprobs(logits_c, targets[start:end])
            out[start:end].copy_(logp_c)
        return out

    step = max(1, int(shard_rows))
    for start in range(0, n_rows, step):
        end = min(start + step, n_rows)
        hc = hidden[start:end]
        wc = weight if hc.dtype == weight.dtype else weight.to(dtype=hc.dtype)
        logits = F.linear(hc, wc).float()
        out[start:end].copy_(-F.cross_entropy(logits, targets[start:end], reduction="none"))
    return out


def _turn_surrogate_from_logprobs(
    lp_var: torch.Tensor,
    old_lp: torch.Tensor,
    anc_lp: torch.Tensor,
    turn_ids: torch.Tensor,
    turn_advs: torch.Tensor,
    turn_weights: torch.Tensor,
    *,
    loss_mode: str,
    eps_low: float,
    eps_high: float,
    dual_clip_c: float,
    kl_beta: float,
    sapo_tau_pos: float = DEFAULT_SAPO_TAU_POS,
    sapo_tau_neg: float = DEFAULT_SAPO_TAU_NEG,
    roll_lp: torch.Tensor | None = None,
    sampling_lp: torch.Tensor | None = None,
    policy_scale: float = 1.0,
    tis_cap: float = DEFAULT_TIS_CAP,
    mis_threshold: float = DEFAULT_MIS_THRESHOLD,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable 1D `[N]` vector objective coupling tokens within turns across shards."""
    n_turns = int(turn_advs.shape[0])
    turn_counts = torch.bincount(turn_ids, minlength=n_turns).clamp_min(1).to(dtype=torch.float32)
    tok_weights = turn_weights[turn_ids] / turn_counts[turn_ids]
    delta_tok = (lp_var - old_lp).clamp(-20.0, 20.0)

    # Compare the two raw model distributions for TIM/MIS. The sampling transform
    # (temperature, top-k, nucleus) is deliberate and belongs only in the IS ratio.
    if roll_lp is not None:
        raw_tim_diff = roll_lp - old_lp
        kl_rollout_train = float((raw_tim_diff * tok_weights).sum().detach().item())
        abs_tim_diff = float((raw_tim_diff.abs() * tok_weights).sum().detach().item())
        max_tim_diff = float(raw_tim_diff.abs().max().detach().item())
        if mis_threshold > 0.0:
            turn_tim_sum = torch.zeros_like(turn_counts)
            turn_tim_sum.scatter_add_(0, turn_ids, raw_tim_diff.clamp(-10.0, 10.0))
            turn_tim_mean = turn_tim_sum / turn_counts
            mis_turn_keep = (turn_tim_mean.abs() <= float(mis_threshold)).to(dtype=torch.float32)
            mis_drop_frac = float(((1.0 - mis_turn_keep) * turn_weights).sum().detach().item())
        else:
            mis_turn_keep = torch.ones((n_turns,), dtype=torch.float32, device=lp_var.device)
            mis_drop_frac = 0.0
    else:
        kl_rollout_train = 0.0
        abs_tim_diff = 0.0
        max_tim_diff = 0.0
        mis_drop_frac = 0.0
        mis_turn_keep = torch.ones_like(turn_counts)

    # Older rollouts only have raw decode log-probabilities. With truncation,
    # importance weights can correct mass only on the sampled support.
    behavior_lp = sampling_lp if sampling_lp is not None else roll_lp
    tis_turn = mis_turn_keep
    keep_tok = mis_turn_keep[turn_ids]
    tis_tok = keep_tok
    if behavior_lp is not None and tis_cap > 0.0:
        log_rho = (old_lp - behavior_lp).clamp(-10.0, 10.0)
        if loss_mode == "turn_gspo":
            turn_sum = torch.zeros_like(turn_counts).scatter_add_(0, turn_ids, log_rho)
            tis_turn = (turn_sum / turn_counts).exp().clamp(max=tis_cap) * mis_turn_keep
        else:
            tis_tok = log_rho.exp().clamp(max=tis_cap) * tis_tok

    if loss_mode == "sapo":
        adv_tok = turn_advs[turn_ids]
        ratio_tok = torch.exp(delta_tok.clamp(-10.0, 10.0))
        tau_tok = torch.where(
            adv_tok >= 0.0,
            torch.full_like(adv_tok, float(sapo_tau_pos)),
            torch.full_like(adv_tok, float(sapo_tau_neg)),
        )
        gate_sig = torch.sigmoid(tau_tok * (ratio_tok - 1.0))
        soft_ratio = (4.0 / tau_tok) * gate_sig
        surr_loss = -(soft_ratio * adv_tok * tis_tok * tok_weights).sum()
        eff_gate = 4.0 * gate_sig * (1.0 - gate_sig)
        is_att = eff_gate < 0.5
        clip_frac = float((is_att.float() * tok_weights).sum().detach().item())
        clip_low_frac = float(((is_att & (ratio_tok < 1.0)).float() * tok_weights).sum().detach().item())
        clip_high_frac = float(((is_att & (ratio_tok > 1.0)).float() * tok_weights).sum().detach().item())
        mean_ratio = float((ratio_tok * tok_weights).sum().detach().item())
        max_ratio = float(ratio_tok.max().detach().item())
    elif loss_mode == "turn_gspo":
        turn_delta_sum = torch.zeros((n_turns,), dtype=torch.float32, device=lp_var.device)
        turn_delta_sum.scatter_add_(0, turn_ids, delta_tok)
        turn_mean_delta = (turn_delta_sum / turn_counts).clamp(-10.0, 10.0)
        ratio = torch.exp(turn_mean_delta)
        clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
        unclipped_obj = ratio * turn_advs
        clipped_obj = clipped * turn_advs
        ppo_min = torch.minimum(unclipped_obj, clipped_obj)
        if dual_clip_c > 1.0:
            ppo_obj = torch.where(
                turn_advs < 0.0,
                torch.maximum(ppo_min, dual_clip_c * turn_advs),
                ppo_min,
            )
        else:
            ppo_obj = ppo_min
        surr_loss = -(ppo_obj * tis_turn * turn_weights).sum()
        is_clipped = clipped_obj < unclipped_obj
        clip_frac = float((is_clipped.float() * turn_weights).sum().detach().item())
        clip_low_frac = float(
            ((is_clipped & (ratio < (1.0 - eps_low))).float() * turn_weights).sum().detach().item()
        )
        clip_high_frac = float(
            ((is_clipped & (ratio > (1.0 + eps_high))).float() * turn_weights).sum().detach().item()
        )
        mean_ratio = float((ratio * turn_weights).sum().detach().item())
        max_ratio = float(ratio.max().detach().item())
    elif loss_mode in ("token_dapo", "rloo"):
        adv_tok = turn_advs[turn_ids]
        ratio_tok = torch.exp(delta_tok.clamp(-10.0, 10.0))
        clipped_tok = torch.clamp(ratio_tok, 1.0 - eps_low, 1.0 + eps_high)
        unclipped_obj = ratio_tok * adv_tok
        clipped_obj = clipped_tok * adv_tok
        ppo_min = torch.minimum(unclipped_obj, clipped_obj)
        if dual_clip_c > 1.0:
            ppo_obj = torch.where(
                adv_tok < 0.0,
                torch.maximum(ppo_min, dual_clip_c * adv_tok),
                ppo_min,
            )
        else:
            ppo_obj = ppo_min
        surr_loss = -(ppo_obj * tis_tok * tok_weights).sum()
        is_clipped = clipped_obj < unclipped_obj
        clip_frac = float((is_clipped.float() * tok_weights).sum().detach().item())
        clip_low_frac = float(
            ((is_clipped & (ratio_tok < (1.0 - eps_low))).float() * tok_weights).sum().detach().item()
        )
        clip_high_frac = float(
            ((is_clipped & (ratio_tok > (1.0 + eps_high))).float() * tok_weights).sum().detach().item()
        )
        mean_ratio = float((ratio_tok * tok_weights).sum().detach().item())
        max_ratio = float(ratio_tok.max().detach().item())
    else:
        raise ValueError(
            f"unsupported RL v3 loss_mode {loss_mode!r}; expected one of {SUPPORTED_RL_LOSS_MODES}"
        )

    # Numerically safe sampled-action Schulman k3 KL. This is a Monte Carlo
    # regularizer over rollout actions, while the independent full-categorical
    # probe in the trainer is used to calibrate the adaptive beta controller.
    # Clamp [-10, 10] to prevent exp(20)=4.85e8 gradient explosions.
    log_ref = (anc_lp - lp_var).clamp(-10.0, 10.0)
    kl_tok = torch.expm1(log_ref) - log_ref
    # Rejected turns contribute no gradient, even with a nonzero KL penalty.
    # Retain the wave denominator so splitting a batch cannot change its loss.
    kl_loss = (kl_tok * tok_weights * keep_tok).sum()
    mc_entropy = float(((-lp_var) * tok_weights).sum().detach().item())
    # The policy gradient sums actions per trajectory. Keep the KL penalty and
    # all diagnostics in per-token units even when the trajectory scale changes.
    surr_loss = surr_loss * policy_scale
    total_loss = surr_loss + kl_beta * kl_loss

    metrics = {
        "policy_loss": float(surr_loss.detach().item()),
        "kl_div": float(kl_loss.detach().item()),
        "clip_frac": clip_frac,
        "clip_low_frac": clip_low_frac,
        "clip_high_frac": clip_high_frac,
        "mean_ratio": mean_ratio,
        "max_ratio": max_ratio,
        "mc_entropy": mc_entropy,
        "kl_rollout_train": kl_rollout_train,
        "abs_tim_diff": abs_tim_diff,
        "max_tim_diff": max_tim_diff,
        "mis_drop_frac": mis_drop_frac,
    }
    return total_loss, metrics


def sharded_turn_gspo_kl_loss(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    old_logprobs: torch.Tensor,
    anchor_logprobs: torch.Tensor,
    turn_ids: torch.Tensor,
    turn_advantages: torch.Tensor,
    *,
    turn_weights: torch.Tensor | None = None,
    loss_mode: str = "sapo",
    eps_low: float | None = None,
    eps_high: float | None = None,
    dual_clip_c: float = 3.0,
    kl_beta: float = 0.02,
    sapo_tau_pos: float = DEFAULT_SAPO_TAU_POS,
    sapo_tau_neg: float = DEFAULT_SAPO_TAU_NEG,
    rollout_logprobs: torch.Tensor | None = None,
    sampling_logprobs: torch.Tensor | None = None,
    policy_scale: float = 1.0,
    tis_cap: float = DEFAULT_TIS_CAP,
    mis_threshold: float = DEFAULT_MIS_THRESHOLD,
    shard_rows: int = CE_SHARD_ROWS,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Memory-sharded SAPO / calibrated Turn-GSPO / Dual-Clip DAPO + TIS/MIS + Schulman `k3` KL.

    Computes exact cross-shard turn-coupled gradients while materializing at most
    ``[shard_rows, vocab]`` logits at a time. Uses single-pass Triton backward kernels
    by default on CUDA BF16 ``[N, 1024] x [248320, 1024]`` (when ``USE_EXTENDED_TRITON_KERNELS``
    is active), and exact chunked PyTorch autograd on CPU or custom test dimensions.
    """
    if hidden.ndim != 2 or weight.ndim != 2 or hidden.shape[1] != weight.shape[1]:
        raise ValueError("hidden [N, D] and weight [V, D] must have matching feature dim D")
    n_rows = int(hidden.shape[0])
    if n_rows == 0:
        zero = hidden.sum() * 0.0
        return zero, {
            "policy_loss": 0.0,
            "kl_div": 0.0,
            "clip_frac": 0.0,
            "clip_low_frac": 0.0,
            "clip_high_frac": 0.0,
            "mean_ratio": 1.0,
            "max_ratio": 1.0,
            "mc_entropy": 0.0,
            "kl_rollout_train": 0.0,
            "abs_tim_diff": 0.0,
            "max_tim_diff": 0.0,
            "mis_drop_frac": 0.0,
        }
    if (
        targets.shape != (n_rows,)
        or old_logprobs.shape != (n_rows,)
        or anchor_logprobs.shape != (n_rows,)
        or turn_ids.shape != (n_rows,)
    ):
        raise ValueError("targets, old_logprobs, anchor_logprobs, and turn_ids must have shape [N]")
    if rollout_logprobs is not None and rollout_logprobs.shape != (n_rows,):
        raise ValueError("rollout_logprobs must have shape [N] matching targets")
    if sampling_logprobs is not None and sampling_logprobs.shape != (n_rows,):
        raise ValueError("sampling_logprobs must have shape [N] matching targets")
    if not math.isfinite(policy_scale) or policy_scale <= 0:
        raise ValueError("policy_scale must be finite and positive")
    if turn_advantages.ndim != 1 or turn_advantages.numel() == 0:
        raise ValueError("turn_advantages must be a non-empty 1D tensor [U]")
    n_turns = int(turn_advantages.numel())
    if int(turn_ids.min().item()) < 0 or int(turn_ids.max().item()) >= n_turns:
        raise ValueError("turn_ids entries must lie in [0, len(turn_advantages))")

    eff_eps_low, eff_eps_high = resolve_clip_bounds(loss_mode, eps_low, eps_high)
    if eff_eps_low <= 0.0 or eff_eps_high <= 0.0 or kl_beta < 0.0:
        raise ValueError("eps_low and eps_high must be > 0 and kl_beta >= 0")
    if sapo_tau_pos <= 0.0 or sapo_tau_neg <= 0.0:
        raise ValueError("sapo_tau_pos and sapo_tau_neg must be > 0")

    dev = hidden.device
    old_lp = old_logprobs.detach().to(device=dev, dtype=torch.float32)
    anc_lp = anchor_logprobs.detach().to(device=dev, dtype=torch.float32)
    roll_lp = (
        rollout_logprobs.detach().to(device=dev, dtype=torch.float32)
        if rollout_logprobs is not None
        else None
    )
    sampling_lp = (
        sampling_logprobs.detach().to(device=dev, dtype=torch.float32)
        if sampling_logprobs is not None
        else None
    )
    t_ids = turn_ids.detach().to(device=dev, dtype=torch.long)
    t_adv = turn_advantages.detach().to(device=dev, dtype=torch.float32)
    if turn_weights is None:
        # DAPO / Dr. GRPO unbiased token-level weighting by default
        t_counts = torch.bincount(t_ids, minlength=n_turns).to(dtype=torch.float32)
        t_wt = t_counts / float(max(1, n_rows))
    else:
        if turn_weights.shape != (n_turns,):
            raise ValueError("turn_weights must match turn_advantages shape [U]")
        raw_wt = turn_weights.detach().to(device=dev, dtype=torch.float32).clamp_min(0.0)
        wt_sum = float(raw_wt.sum().item())
        t_wt = raw_wt / wt_sum if wt_sum > 0.0 else torch.full_like(raw_wt, 1.0 / float(n_turns))

    metrics_holder: dict[str, float] = {}
    step = max(1, int(shard_rows))

    if not (torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad)):
        with torch.no_grad():
            lp_all = sharded_selected_logprobs_any(hidden, targets, weight, shard_rows=step)
            loss_val, m = _turn_surrogate_from_logprobs(
                lp_all,
                old_lp,
                anc_lp,
                t_ids,
                t_adv,
                t_wt,
                loss_mode=loss_mode,
                eps_low=eff_eps_low,
                eps_high=eff_eps_high,
                dual_clip_c=dual_clip_c,
                kl_beta=kl_beta,
                sapo_tau_pos=sapo_tau_pos,
                sapo_tau_neg=sapo_tau_neg,
                roll_lp=roll_lp,
                sampling_lp=sampling_lp,
                policy_scale=policy_scale,
                tis_cap=tis_cap,
                mis_threshold=mis_threshold,
            )
            return loss_val, m

    use_triton_fast = (
        hidden.is_cuda
        and hidden.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and hidden.shape[1] == HIDDEN
        and weight.shape[0] == VOCAB
        and _use_extended_triton(hidden)
        and not torch.cuda.is_current_stream_capturing()
    )

    if use_triton_fast:
        eff_rows = max(step, 1024)

        class _TritonTurnGSPOFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, h_in: torch.Tensor, w_in: torch.Tensor):
                need_h = bool(h_in.requires_grad)
                need_w = bool(w_in.requires_grad)
                lp_all = torch.empty((n_rows,), dtype=torch.float32, device=dev)
                lse_all = torch.empty((n_rows,), dtype=torch.float32, device=dev)
                logits_buf = torch.empty(
                    (min(eff_rows, n_rows), VOCAB), dtype=h_in.dtype, device=dev
                )
                w_t = w_in.t()
                with torch.no_grad():
                    for s in range(0, n_rows, eff_rows):
                        e = min(s + eff_rows, n_rows)
                        logits_c = logits_buf[: e - s]
                        torch.matmul(h_in[s:e], w_t, out=logits_c)
                        lp_c, lse_c = triton_ce_logprobs(logits_c, targets[s:e])
                        lp_all[s:e].copy_(lp_c)
                        lse_all[s:e].copy_(lse_c)

                with torch.enable_grad():
                    lp_var = lp_all.detach().requires_grad_(True)
                    total_loss, m = _turn_surrogate_from_logprobs(
                        lp_var,
                        old_lp,
                        anc_lp,
                        t_ids,
                        t_adv,
                        t_wt,
                        loss_mode=loss_mode,
                        eps_low=eff_eps_low,
                        eps_high=eff_eps_high,
                        dual_clip_c=dual_clip_c,
                        kl_beta=kl_beta,
                        sapo_tau_pos=sapo_tau_pos,
                        sapo_tau_neg=sapo_tau_neg,
                        roll_lp=roll_lp,
                        sampling_lp=sampling_lp,
                        policy_scale=policy_scale,
                        tis_cap=tis_cap,
                        mis_threshold=mis_threshold,
                    )
                    (d_lp,) = torch.autograd.grad(total_loss, lp_var)

                grad_h = torch.empty_like(h_in) if need_h else None
                grad_w = torch.zeros_like(w_in) if need_w else None
                with torch.no_grad():
                    if need_h or need_w:
                        for s in range(0, n_rows, eff_rows):
                            e = min(s + eff_rows, n_rows)
                            hc = h_in[s:e]
                            yc = targets[s:e]
                            logits_c = logits_buf[: e - s]
                            torch.matmul(hc, w_t, out=logits_c)
                            row_scales = (-d_lp[s:e].detach()).contiguous()
                            dlogits = triton_ce_bwd_inplace_vec(
                                logits_c, yc, lse_all[s:e], row_scales
                            )
                            if grad_h is not None:
                                torch.matmul(dlogits, w_in, out=grad_h[s:e])
                            if grad_w is not None:
                                grad_w.addmm_(dlogits.t(), hc)
                del logits_buf, lp_all, lse_all, d_lp
                ctx._grad_h = grad_h
                ctx._grad_w = grad_w
                metrics_holder.update(m)
                return total_loss.detach()

            @staticmethod
            @once_differentiable
            def backward(ctx, grad_out: torch.Tensor):
                gh = ctx._grad_h
                gw = ctx._grad_w
                ctx._grad_h = None
                ctx._grad_w = None
                out_h = None
                out_w = None
                if bool(ctx.needs_input_grad[0]) and gh is not None:
                    gh.mul_(grad_out.to(dtype=gh.dtype))
                    out_h = gh
                if bool(ctx.needs_input_grad[1]) and gw is not None:
                    gw.mul_(grad_out.to(dtype=gw.dtype))
                    out_w = gw
                return out_h, out_w

        loss = _TritonTurnGSPOFn.apply(hidden, weight)
        return loss, metrics_holder

    class _ChunkedTurnGSPOFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, h_in: torch.Tensor, w_in: torch.Tensor):
            with torch.no_grad():
                lp_all = sharded_selected_logprobs_any(h_in, targets, w_in, shard_rows=step)
            with torch.enable_grad():
                lp_var = lp_all.detach().requires_grad_(True)
                total_loss, m = _turn_surrogate_from_logprobs(
                    lp_var,
                    old_lp,
                    anc_lp,
                    t_ids,
                    t_adv,
                    t_wt,
                    loss_mode=loss_mode,
                    eps_low=eff_eps_low,
                    eps_high=eff_eps_high,
                    dual_clip_c=dual_clip_c,
                    kl_beta=kl_beta,
                    sapo_tau_pos=sapo_tau_pos,
                    sapo_tau_neg=sapo_tau_neg,
                    roll_lp=roll_lp,
                    sampling_lp=sampling_lp,
                    policy_scale=policy_scale,
                    tis_cap=tis_cap,
                    mis_threshold=mis_threshold,
                )
                (d_lp,) = torch.autograd.grad(total_loss, lp_var)
            ctx.save_for_backward(h_in, w_in, d_lp.detach())
            metrics_holder.update(m)
            return total_loss.detach()

        @staticmethod
        @once_differentiable
        def backward(ctx, grad_out: torch.Tensor):
            h_in, w_in, d_lp = ctx.saved_tensors
            dev_ctx = torch.cuda.device(h_in.device) if h_in.is_cuda else nullcontext()
            with dev_ctx:
                need_h = bool(ctx.needs_input_grad[0])
                need_w = bool(ctx.needs_input_grad[1])
                grad_h = torch.empty_like(h_in) if need_h else None
                grad_w = torch.zeros_like(w_in) if need_w else None
                scaled_dlp = d_lp * grad_out.float()
                for s in range(0, n_rows, step):
                    e = min(s + step, n_rows)
                    hc = h_in[s:e].detach().requires_grad_(need_h)
                    wc = w_in.detach().requires_grad_(need_w) if need_w else w_in.detach()
                    with torch.enable_grad():
                        w_cast = wc if hc.dtype == wc.dtype else wc.to(dtype=hc.dtype)
                        logits = F.linear(hc, w_cast).float()
                        lp_c = -F.cross_entropy(logits, targets[s:e], reduction="none")
                        chunk_scalar = (lp_c * scaled_dlp[s:e]).sum()
                    inputs = [t for t, want in ((hc, need_h), (wc, need_w)) if want]
                    if inputs:
                        grads = torch.autograd.grad(chunk_scalar, inputs)
                        g_idx = 0
                        if need_h and grad_h is not None:
                            grad_h[s:e].copy_(grads[g_idx])
                            g_idx += 1
                        if need_w and grad_w is not None:
                            grad_w.add_(grads[g_idx])
                return grad_h, grad_w

    loss = _ChunkedTurnGSPOFn.apply(hidden, weight)
    return loss, metrics_holder

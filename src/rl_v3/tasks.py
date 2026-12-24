# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stratified multi-domain competence-edge task curriculum for Stage 4 RL v3.

Addresses the severe domain imbalance in flat RL sampling (where math comprises ~78%
of raw rows) by partitioning verifiable tasks into 6 specialized tracks:
  1. ``math_tir``: Competition/Olympiad/Frontier math + dynamic ``ParametricVariantGenerator``.
  2. ``code_algo``: Competitive programming (``code_lcb``) & algorithmic unit-test synthesis.
  3. ``swe_workspace``: Stateful multi-turn bug repair (``bugfix_repair``) & scientific engineering (``scientific_bcb``).
  4. ``lean4_formal``: Compiler-verified Lean 4 + Mathlib theorem proving with interactive diagnostics.
  5. ``agentic_ood_harness``: Multi-protocol (JSON/XML/Fenced) & dual-OS (Linux/Windows) tool-use episodes.
  6. ``stem_logic_long``: TPTP first-order logic, ``graphwalks_set`` long-context graphs, & frontier STEM QA.

Within each track, tier priorities follow an EMA of within-prompt reward variance.
Differences in success rate between prompts contribute no group-relative signal.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import random
from typing import Any

from src import runtime_config as runtime
from src.agentic_rl import ParametricVariantGenerator, sample_harness_spec

TIER_FILES: dict[int, str] = {
    1: "rl_tier1_competition_entry.jsonl",
    2: "rl_tier2_hard_olympiad_grad.jsonl",
    3: "rl_tier3_hle_phd_frontier.jsonl",
    4: "rl_tier4_research_frontier_2026.jsonl",
}

DEFAULT_AGENTIC_TASKS_PATH = runtime.AGENTIC_TASKS_PATH

RL_V3_TRACKS: tuple[str, ...] = (
    "math_tir",
    "code_algo",
    "swe_workspace",
    "lean4_formal",
    "agentic_ood_harness",
    "stem_logic_long",
)

DEFAULT_TRACK_WEIGHTS: dict[str, float] = {
    "math_tir": 0.25,
    "code_algo": 0.22,
    "swe_workspace": 0.20,
    "lean4_formal": 0.15,
    "agentic_ood_harness": 0.10,
    "stem_logic_long": 0.08,
}


def classify_rl_task_track(rec: dict[str, Any]) -> str:
    """Assign a task record to its canonical RL v3 training track."""
    explicit = str(rec.get("rl_track") or "").strip()
    if explicit in RL_V3_TRACKS:
        return explicit

    family = str(rec.get("agentic_family") or "").strip().lower()
    vt = str(rec.get("verifier_type") or rec.get("verifier") or "math").strip().lower()

    if family in ("bugfix_repair", "scientific_bcb"):
        return "swe_workspace"
    if vt in ("lean4", "lean4_v4331", "lean4_v4341"):
        return "lean4_formal"
    if vt in ("code_lcb", "livecodebench"):
        return "code_algo"
    if vt == "code_test":
        vp = rec.get("verifier_payload") or {}
        ref = str(rec.get("reference_solution") or vp.get("reference_solution") or "")
        if ref and family in ("bugfix_repair", "scientific_bcb"):
            return "swe_workspace"
        return "code_algo"
    if vt in ("tptp", "graphwalks_set", "mcq", "short_qa", "livebench"):
        return "stem_logic_long"
    return "math_tir"


class TieredRLTaskSampler:
    """Lightweight O(1)-state tier-aware coverage sampler over ``master-corpus-v1/rl/``."""

    def __init__(
        self,
        rl_dir: Path,
        tiers: tuple[int, ...] = (1, 2, 3, 4),
        exclude_verifiers: frozenset[str] = frozenset({"docker_swe_test"}),
        seed: int = 20261215,
    ) -> None:
        self.rl_dir = Path(rl_dir)
        self.seed = int(seed)
        self.tiers = tuple(int(t) for t in tiers)
        self.epoch = 0
        self.cursor = 0
        self.tasks: list[dict[str, Any]] = []
        for t in self.tiers:
            fname = TIER_FILES.get(int(t))
            if not fname:
                continue
            p = self.rl_dir / fname
            if not p.is_file():
                continue
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    vt = str(rec.get("verifier_type") or rec.get("verifier") or "math").lower()
                    if vt in exclude_verifiers:
                        continue
                    rec.setdefault("difficulty_tier", int(t))
                    self.tasks.append(rec)
        if not self.tasks:
            raise FileNotFoundError(f"No RL tasks loaded from {self.rl_dir} for tiers={tiers}")
        self._order = list(range(len(self.tasks)))
        self._shuffle_epoch(0)

    def _shuffle_epoch(self, epoch: int) -> None:
        rng = random.Random(self.seed + epoch * 7919)
        self._order = list(range(len(self.tasks)))
        rng.shuffle(self._order)

    def next_task(self) -> dict[str, Any]:
        if self.cursor >= len(self._order):
            self.epoch += 1
            self.cursor = 0
            self._shuffle_epoch(self.epoch)
        idx = self._order[self.cursor]
        self.cursor += 1
        return self.tasks[idx]

    def record_outcome(self, task: dict[str, Any], rewards: list[float]) -> None:
        """No-op hook keeping sampler interface uniform with ``StratifiedCompetenceRLSampler``."""
        del task, rewards

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "order": self._order.copy(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        order = state.get("order")
        if order is None:
            self._shuffle_epoch(self.epoch)
        else:
            self._order = [int(idx) for idx in order]
            if len(self._order) != len(self.tasks) or set(self._order) != set(range(len(self.tasks))):
                raise ValueError("sampler checkpoint order is invalid for the current task set")
        if not 0 <= self.cursor <= len(self._order):
            raise ValueError("sampler checkpoint cursor is out of range")


class _ShuffleBucket:
    """Deterministic epoch-shuffled index cursor for one ``(track, tier)`` bucket."""

    def __init__(self, indices: list[int], seed: int) -> None:
        self.base_indices = list(indices)
        self.seed = int(seed)
        self.epoch = 0
        self.cursor = 0
        self.order: list[int] = []
        self._reshuffle(0)

    def _reshuffle(self, epoch: int) -> None:
        rng = random.Random(self.seed + epoch * 104729)
        self.order = list(self.base_indices)
        rng.shuffle(self.order)

    def pop_next(self) -> int:
        if not self.base_indices:
            raise IndexError("cannot draw from an empty _ShuffleBucket")
        if self.cursor >= len(self.order):
            self.epoch += 1
            self.cursor = 0
            self._reshuffle(self.epoch)
        val = self.order[self.cursor]
        self.cursor += 1
        return val

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "order": list(self.order),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        raw_order = state.get("order")
        if raw_order is None:
            self._reshuffle(self.epoch)
        else:
            order = [int(x) for x in raw_order]
            if len(order) != len(self.base_indices) or set(order) != set(self.base_indices):
                raise ValueError("bucket checkpoint order does not match current bucket indices")
            self.order = order
        if not 0 <= self.cursor <= len(self.order):
            raise ValueError("bucket checkpoint cursor out of range")


class StratifiedCompetenceRLSampler:
    """6-track balanced sampler with online competence-edge tier adaptation.

    Features:
      - Eliminates the 78.4% math skew in raw ``master-corpus-v1/rl`` by enforcing explicit
        domain track budgets across math, competitive algorithms, stateful SWE bug repair,
        Lean 4 formal proving, OOD protocol/OS tool harnesses, and STEM/logic/graph reasoning.
      - Enriches ``swe_workspace`` and ``agentic_ood_harness`` from local verified
        ``phase-4b-agentic/tasks.jsonl`` (``bugfix_repair``, ``scientific_bcb``, ``algo_public_hidden``)
        when available, and converts multi-test ``code_test`` problems into SWE workspace repairs
        even when ``phase-4b-agentic`` is omitted.
      - Injects anti-memorization ``ParametricVariantGenerator`` symbolic variants into ``math_tir``.
      - Prioritizes tiers by four times the sample variance within each prompt group,
        with a minimum exploration weight and a separate pass-rate EMA for reporting.
    """

    def __init__(
        self,
        rl_dir: Path,
        *,
        tiers: tuple[int, ...] = (1, 2, 3, 4),
        agentic_tasks_path: Path | None = DEFAULT_AGENTIC_TASKS_PATH,
        track_weights: dict[str, float] | None = None,
        exclude_verifiers: frozenset[str] = frozenset({"docker_swe_test"}),
        parametric_math_prob: float = 0.12,
        ema_alpha: float = 0.08,
        min_tier_weight: float = 0.12,
        seed: int = 20261215,
    ) -> None:
        self.rl_dir = Path(rl_dir)
        self.tiers = tuple(sorted({int(t) for t in tiers}))
        self.seed = int(seed)
        self.parametric_math_prob = float(max(0.0, min(0.5, parametric_math_prob)))
        self.ema_alpha = float(max(0.001, min(0.5, ema_alpha)))
        self.min_tier_weight = float(max(0.02, min(0.5, min_tier_weight)))
        self._rng = random.Random(self.seed)
        self._param_gen = ParametricVariantGenerator()
        self._param_counter = 0
        self._step_counter = 0

        raw_weights = dict(DEFAULT_TRACK_WEIGHTS if track_weights is None else track_weights)
        for k in raw_weights:
            if k not in RL_V3_TRACKS:
                raise ValueError(f"unknown RL v3 track {k!r}; expected subset of {RL_V3_TRACKS}")
        self.requested_track_weights = {
            t: float(max(0.0, raw_weights.get(t, 0.0))) for t in RL_V3_TRACKS
        }

        self.tasks: list[dict[str, Any]] = []
        bucket_lists: dict[tuple[str, int], list[int]] = {}
        ood_candidates_by_tier: dict[int, list[int]] = {}
        swe_fallback_by_tier: dict[int, list[int]] = {}

        # 1. Load primary RL v3 tier JSONLs
        for t in self.tiers:
            fname = TIER_FILES.get(t)
            if not fname:
                continue
            p = self.rl_dir / fname
            if not p.is_file():
                continue
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    vt = str(rec.get("verifier_type") or rec.get("verifier") or "math").strip().lower()
                    if vt in exclude_verifiers:
                        continue
                    rec["difficulty_tier"] = int(rec.get("difficulty_tier") or t)
                    track = classify_rl_task_track(rec)
                    rec["rl_track"] = track
                    idx = len(self.tasks)
                    self.tasks.append(rec)
                    tier_clamped = max(1, min(4, int(rec["difficulty_tier"])))
                    bucket_lists.setdefault((track, tier_clamped), []).append(idx)
                    if vt in ("math", "code_test"):
                        ood_candidates_by_tier.setdefault(tier_clamped, []).append(idx)
                    if vt == "code_test":
                        swe_fallback_by_tier.setdefault(tier_clamped, []).append(idx)

        # 2. Load local stateful SWE / agentic tasks (`phase-4b-agentic/tasks.jsonl`) when present
        if agentic_tasks_path is not None and Path(agentic_tasks_path).is_file():
            allowed_tiers = set(self.tiers)
            with Path(agentic_tasks_path).open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("media_refs"):
                        continue
                    vt = str(rec.get("verifier_type") or rec.get("verifier") or "math").strip().lower()
                    if vt in exclude_verifiers:
                        continue
                    raw_tier = max(1, min(4, int(rec.get("difficulty_tier") or 2)))
                    tier_key = raw_tier if raw_tier in allowed_tiers else self.tiers[min(len(self.tiers) - 1, raw_tier - 1)]
                    rec["difficulty_tier"] = tier_key
                    fam = str(rec.get("agentic_family") or "").strip().lower()
                    if fam in ("bugfix_repair", "scientific_bcb"):
                        rec["rl_track"] = "swe_workspace"
                        idx = len(self.tasks)
                        self.tasks.append(rec)
                        bucket_lists.setdefault(("swe_workspace", tier_key), []).append(idx)
                        ood_candidates_by_tier.setdefault(tier_key, []).append(idx)
                    elif fam in ("algo_public_hidden", "comp_math"):
                        idx = len(self.tasks)
                        rec["rl_track"] = "agentic_ood_harness"
                        self.tasks.append(rec)
                        bucket_lists.setdefault(("agentic_ood_harness", tier_key), []).append(idx)

        if not self.tasks:
            raise FileNotFoundError(f"No RL tasks loaded from {self.rl_dir} for tiers={self.tiers}")

        # 3. Ensure `swe_workspace` and `agentic_ood_harness` have coverage even on minimal test dirs
        has_swe = any(bucket_lists.get(("swe_workspace", t)) for t in range(1, 5))
        if not has_swe:
            for t_key, idxs in swe_fallback_by_tier.items():
                if idxs:
                    bucket_lists[("swe_workspace", t_key)] = list(idxs)

        has_ood = any(bucket_lists.get(("agentic_ood_harness", t)) for t in range(1, 5))
        if not has_ood:
            for t_key, idxs in ood_candidates_by_tier.items():
                if idxs:
                    bucket_lists[("agentic_ood_harness", t_key)] = list(idxs)

        self._buckets: dict[str, dict[int, _ShuffleBucket]] = {}
        self.pass_rate_ema: dict[str, float] = {}
        self.scaled_variance_ema: dict[str, float] = {}
        self.bucket_counts: dict[str, int] = {}
        for t_idx, track in enumerate(RL_V3_TRACKS):
            t_map: dict[int, _ShuffleBucket] = {}
            for tier in range(1, 5):
                b_indices = bucket_lists.get((track, tier), [])
                if b_indices:
                    b_seed = self.seed + (t_idx + 1) * 1009 + tier * 9173
                    t_map[tier] = _ShuffleBucket(b_indices, b_seed)
                    key = f"{track}:tier{tier}"
                    init_p = {1: 0.55, 2: 0.48, 3: 0.38, 4: 0.30}.get(tier, 0.45)
                    self.pass_rate_ema[key] = init_p
                    self.scaled_variance_ema[key] = 1.0
                    self.bucket_counts[key] = len(b_indices)
            if t_map:
                self._buckets[track] = t_map

        active_tracks = [
            t for t in RL_V3_TRACKS if t in self._buckets and self.requested_track_weights.get(t, 0.0) > 0.0
        ]
        if not active_tracks:
            active_tracks = list(self._buckets.keys())
            self.active_track_weights = {t: 1.0 / len(active_tracks) for t in active_tracks}
        else:
            w_sum = sum(self.requested_track_weights[t] for t in active_tracks)
            self.active_track_weights = {
                t: self.requested_track_weights[t] / w_sum for t in active_tracks
            }

    def _tier_competence_weight(self, track: str, tier: int) -> float:
        return max(self.min_tier_weight, self.scaled_variance_ema[f"{track}:tier{tier}"])

    def _sample_parametric_math_task(self, tier: int) -> dict[str, Any]:
        diff = 1 if tier <= 1 else (2 if tier == 2 else 3)
        self._param_counter += 1
        prob_seed = self.seed * 131 + self._param_counter * 9973 + self._rng.randrange(1, 100000)
        variant = self._param_gen.generate(prob_seed, difficulty=diff)
        return {
            "task_id": f"param_{variant.variant_id}",
            "verifier_type": "math",
            "rl_track": "math_tir",
            "difficulty_tier": int(tier),
            "prompt": variant.prompt,
            "ground_truth": variant.gold_answer,
            "parametric_family": variant.family,
        }

    def next_task(self, *, force_track: str | None = None) -> dict[str, Any]:
        """Draw the next stratified competence-weighted RL task descriptor."""
        self._step_counter += 1
        if force_track is not None and force_track in self._buckets:
            chosen_track = force_track
        else:
            tracks = list(self.active_track_weights.keys())
            weights = [self.active_track_weights[t] for t in tracks]
            chosen_track = self._rng.choices(tracks, weights=weights, k=1)[0]

        tier_map = self._buckets[chosen_track]
        tiers = sorted(tier_map.keys())
        t_weights = [self._tier_competence_weight(chosen_track, t) for t in tiers]
        chosen_tier = self._rng.choices(tiers, weights=t_weights, k=1)[0]

        if chosen_track == "math_tir" and self._rng.random() < self.parametric_math_prob:
            return self._sample_parametric_math_task(chosen_tier)

        raw_idx = tier_map[chosen_tier].pop_next()
        task = copy.copy(self.tasks[raw_idx])
        task["rl_track"] = chosen_track
        task["difficulty_tier"] = int(chosen_tier)

        if chosen_track == "agentic_ood_harness":
            harness = sample_harness_spec(self._rng, curriculum="uniform")
            task["ood_harness"] = {
                "protocol": harness.protocol,
                "os_persona": harness.os_persona,
                "run_tool_name": harness.run_tool_name,
                "search_tool_name": harness.search_tool_name,
                "submit_tool_name": harness.submit_tool_name,
            }
        return task

    def record_outcome(self, task: dict[str, Any], rewards: list[float]) -> None:
        """Record one prompt group, including unanimous groups with zero variance."""
        if not rewards:
            return
        track = str(task.get("rl_track") or classify_rl_task_track(task))
        tier = max(1, min(4, int(task.get("difficulty_tier") or 1)))
        key = f"{track}:tier{tier}"
        if key not in self.pass_rate_ema:
            return
        group_size = len(rewards)
        successes = sum(float(r) >= 0.95 for r in rewards)
        pass_frac = successes / group_size
        prev = self.pass_rate_ema[key]
        self.pass_rate_ema[key] = (1.0 - self.ema_alpha) * prev + self.ema_alpha * pass_frac
        if group_size >= 2:
            # Unbiased for 4*p_x*(1-p_x) under independent draws. A finite sample can exceed 1.
            scaled_variance = 4 * successes * (group_size - successes) / (group_size * (group_size - 1))
            prev = self.scaled_variance_ema[key]
            self.scaled_variance_ema[key] = (1.0 - self.ema_alpha) * prev + self.ema_alpha * scaled_variance

    def track_summary(self) -> dict[str, Any]:
        return {
            "active_track_weights": dict(self.active_track_weights),
            "bucket_counts": dict(self.bucket_counts),
            "pass_rate_ema": {k: round(v, 4) for k, v in sorted(self.pass_rate_ema.items())},
            "scaled_variance_ema": {k: round(v, 4) for k, v in sorted(self.scaled_variance_ema.items())},
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "sampler_type": "StratifiedCompetenceRLSampler",
            "seed": self.seed,
            "param_counter": self._param_counter,
            "step_counter": self._step_counter,
            "rng_state": self._rng.getstate(),
            "pass_rate_ema": dict(self.pass_rate_ema),
            "scaled_variance_ema": dict(self.scaled_variance_ema),
            "buckets": {
                track: {str(tier): b.state_dict() for tier, b in t_map.items()}
                for track, t_map in self._buckets.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("sampler_type") not in (None, "StratifiedCompetenceRLSampler"):
            raise ValueError(f"incompatible sampler_type: {state.get('sampler_type')!r}")
        self.seed = int(state["seed"])
        self._param_counter = int(state.get("param_counter", 0))
        self._step_counter = int(state.get("step_counter", 0))
        rng_state = state.get("rng_state")
        if rng_state is not None:
            # JSON serialization converts tuples to lists; restore nested tuples recursively
            self._rng.setstate(_restore_rng_tuple(rng_state))
        saved_ema = state.get("pass_rate_ema") or {}
        for k, v in saved_ema.items():
            if k in self.pass_rate_ema:
                self.pass_rate_ema[k] = float(v)
        # Older checkpoints contain only tier means. Start those tiers with equal priority.
        saved_variance = state.get("scaled_variance_ema") or {}
        for key in self.scaled_variance_ema:
            self.scaled_variance_ema[key] = float(saved_variance.get(key, 1.0))
        saved_buckets = state.get("buckets") or {}
        for track, t_map in self._buckets.items():
            sb_track = saved_buckets.get(track)
            if not isinstance(sb_track, dict):
                raise ValueError(f"missing track {track!r} in sampler checkpoint")
            for tier, bucket in t_map.items():
                sb_tier = sb_track.get(str(tier))
                if not isinstance(sb_tier, dict):
                    raise ValueError(f"missing bucket {track}:tier{tier} in sampler checkpoint")
                bucket.load_state_dict(sb_tier)


def _restore_rng_tuple(obj: Any) -> Any:
    if isinstance(obj, list):
        return tuple(_restore_rng_tuple(x) for x in obj)
    return obj

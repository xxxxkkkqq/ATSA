# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Coverage-first task sampling and competence-edge staircase curricula for RLVR and Agentic RL."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, is_dataclass
import json
import math
import random
from typing import Any


@dataclass(frozen=True)
class StaircaseStage:
    name: str
    end_fraction: float
    tier_weights: tuple[float, float, float]


DEFAULT_STAIRCASE_SCHEDULE: tuple[StaircaseStage, ...] = (
    StaircaseStage("foundation", 0.30, (0.70, 0.25, 0.05)),
    StaircaseStage("competence", 0.70, (0.25, 0.55, 0.20)),
    StaircaseStage("frontier", 1.00, (0.15, 0.35, 0.50)),
)


def normalize_curriculum_tier(tier: int | str | None, default: int = 1) -> int:
    """Normalize integer (`1..3`) or string (`'T1'..'T3'`) difficulty tier labels into `{1, 2, 3}`."""
    if tier is None:
        return default
    if isinstance(tier, int):
        return min(3, max(1, tier))
    s = str(tier).strip().upper()
    if s.startswith("TIER"):
        s = s[4:].strip()
    elif s.startswith("T"):
        s = s[1:].strip()
    try:
        return min(3, max(1, int(s)))
    except ValueError:
        return default


def extract_task_domain(item: Any) -> str:
    """Extract canonical domain label from a task dict or dataclass instance."""
    if isinstance(item, dict):
        dom = item.get("domain") or item.get("family")
        if dom:
            return str(dom).lower()
        if item.get("media_refs"):
            return "multimodal"
        return str(item.get("verifier") or "general").lower()
    dom = getattr(item, "domain", None) or getattr(item, "family", None)
    if dom:
        return str(dom).lower()
    if getattr(item, "media_refs", None):
        return "multimodal"
    return str(getattr(item, "verifier", None) or "general").lower()


def extract_task_tier(item: Any) -> int:
    if isinstance(item, dict):
        raw = item.get("difficulty_tier", item.get("difficulty", 1))
    else:
        raw = getattr(item, "difficulty_tier", getattr(item, "difficulty", 1))
    return normalize_curriculum_tier(raw, default=1)


def extract_task_id(item: Any, fallback_idx: int = 0) -> str:
    if isinstance(item, dict):
        tid = item.get("task_id")
    else:
        tid = getattr(item, "task_id", None)
    if tid is not None and str(tid):
        return str(tid)
    return f"task_{fallback_idx}"


@dataclass(frozen=True)
class CoverageSample:
    """A queued coverage obligation; both ``epoch`` and ``row_index`` are zero-based."""

    row_index: int
    epoch: int
    row: Any


class CoverageFirstTaskSampler:
    """Finite, shuffled, without-replacement coverage, independent of competence/cooldown.

    ``sample_batch`` queues lightweight handles referencing the original rows. Only
    ``record_outcome`` or ``mark_scored`` completes an (epoch, row_index) obligation;
    scoring a group counts even when every reward is zero. No policy gradients are
    manufactured here. Adaptive resampling belongs to a separate sampler, after
    ``coverage_complete`` (or as extra draws that are never marked here).

    Batches may span epochs. An empty batch means no *unqueued* work remains, not
    necessarily that queued scoring has finished. On checkpoint restore all pending
    work is replayed before new work; ``requeue_pending`` also permits in-process
    retries after rollout/verifier failures. Repeated acknowledgements are harmless.

    Rows must remain unchanged during a run. Default checkpoint keys are canonical
    full-row JSON (also supporting dataclasses), so duplicate task IDs and same-size
    data revisions are safe. To reduce checkpoint size or use non-JSON rows, supply
    short, stable ``task_keys`` identifying row content/version, not just task_id.
    Changed data/order/epoch targets require a new sampler, not loading old state.
    """

    def __init__(
        self,
        rows: list[Any],
        *,
        epochs: int = 1,
        seed: int = 42,
        task_keys: list[str] | None = None,
    ) -> None:
        if epochs < 1 or int(epochs) != epochs:
            raise ValueError("epochs must be a positive integer")
        self.rows = tuple(rows)
        self.epochs = int(epochs)
        self._total = len(self.rows)
        if task_keys is None:
            self._task_keys = [
                json.dumps(
                    asdict(row) if is_dataclass(row) else row,
                    sort_keys=True,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                for row in self.rows
            ]
        else:
            if len(task_keys) != self._total or not all(isinstance(k, str) for k in task_keys):
                raise ValueError("task_keys must contain one stable string per row")
            self._task_keys = list(task_keys)
        self._rng = random.Random(seed)
        self._order = list(range(self._total))
        self._rng.shuffle(self._order)
        self._epoch = 0
        self._cursor = 0
        self._scored = bytearray(self._total * self.epochs)
        self._unique_scored = bytearray(self._total)
        self._scored_count = 0
        self._unique_count = 0
        self._scored_per_epoch = [0] * self.epochs
        self._pending: dict[int, None] = {}
        self._replay: deque[int] = deque()
        self._zero_variance_scored = 0
        self._all_wrong_scored = 0

    def _sample(self, index: int) -> CoverageSample:
        epoch, row_index = divmod(index, self._total)
        return CoverageSample(row_index=row_index, epoch=epoch, row=self.rows[row_index])

    def sample_batch(self, n: int) -> list[CoverageSample]:
        """Queue at most n obligations, replaying interrupted scoring first; never clone rows."""
        picked: list[CoverageSample] = []
        if not self._total:
            return picked
        while len(picked) < max(0, int(n)):
            if self._replay:
                index = self._replay.popleft()
                if index in self._pending:
                    picked.append(self._sample(index))
                continue
            if self._cursor == self._total:
                if self._epoch + 1 == self.epochs:
                    break
                self._epoch += 1
                self._cursor = 0
                self._order = list(range(self._total))
                self._rng.shuffle(self._order)
            row_index = self._order[self._cursor]
            self._cursor += 1
            index = self._epoch * self._total + row_index
            self._pending[index] = None
            picked.append(self._sample(index))
        return picked

    def mark_scored(self, sample: CoverageSample, *, has_signal: bool | None = None) -> bool:
        """Acknowledge completed scoring, even all-wrong groups; return False for duplicates."""
        if not (0 <= sample.row_index < self._total and 0 <= sample.epoch < self.epochs):
            raise ValueError("Coverage sample is outside this dataset/epoch range")
        index = sample.epoch * self._total + sample.row_index
        if self._scored[index]:
            return False
        if index not in self._pending:
            raise ValueError("Coverage sample has not been queued")
        del self._pending[index]
        self._scored[index] = 1
        self._scored_count += 1
        self._scored_per_epoch[sample.epoch] += 1
        if not self._unique_scored[sample.row_index]:
            self._unique_scored[sample.row_index] = 1
            self._unique_count += 1
        if has_signal is not None and not has_signal:
            self._zero_variance_scored += 1
        return True

    def record_outcome(
        self,
        sample: CoverageSample,
        rewards: list[float] | tuple[float, ...],
        *,
        has_signal: bool | None = None,
        pass_threshold: float = 0.5,
    ) -> bool:
        """Record a real, finite scored group; empty/failed scoring stays pending for retry."""
        values = [float(r) for r in rewards]
        if not values or not all(math.isfinite(r) for r in values):
            raise ValueError("Coverage outcomes require a nonempty group of finite rewards")
        signal = (max(values) - min(values)) > 1e-7 if has_signal is None else has_signal
        added = self.mark_scored(sample, has_signal=signal)
        if added and all(r < pass_threshold for r in values):
            self._all_wrong_scored += 1
        return added

    def requeue_pending(self) -> None:
        """Retry all outstanding work, once each, before drawing new coverage obligations."""
        self._replay = deque(self._pending)

    @property
    def coverage_complete(self) -> bool:
        return self._scored_count == self._total * self.epochs

    def coverage_metrics(self) -> dict[str, int | float]:
        """Report unique rows separately from scored epoch-row obligations and queued work."""
        target = self._total * self.epochs
        return {
            "total": self._total,
            "unique_scored": self._unique_count,
            "scored": self._scored_count,
            "remaining": target - self._scored_count,
            "coverage_fraction": self._scored_count / target if target else 1.0,
            "epochs": self.epochs,
            "epochs_completed": sum(count == self._total for count in self._scored_per_epoch),
            "pending": len(self._pending),
            "zero_variance_scored": self._zero_variance_scored,
            "all_wrong_scored": self._all_wrong_scored,
        }

    def state_dict(self) -> dict[str, Any]:
        rng_state = self._rng.getstate()
        return {
            "num_rows": self._total,
            "epochs": self.epochs,
            "task_keys": list(self._task_keys),
            "epoch": self._epoch,
            "order": list(self._order),
            "cursor": self._cursor,
            "scored": self._scored.hex(),
            "pending": list(self._pending),
            "zero_variance_scored": self._zero_variance_scored,
            "all_wrong_scored": self._all_wrong_scored,
            "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact draw/RNG state, replaying every queued but unscored obligation."""
        if state["num_rows"] != self._total or state["task_keys"] != self._task_keys:
            raise ValueError("Coverage dataset/order changed; start a new sampler to reset coverage")
        if state["epochs"] != self.epochs:
            raise ValueError("Coverage epoch target changed; start a new sampler to reset coverage")
        order = list(state["order"])
        epoch, cursor = int(state["epoch"]), int(state["cursor"])
        scored = bytearray.fromhex(state["scored"])
        pending = dict.fromkeys(state["pending"])
        if (
            sorted(order) != list(range(self._total))
            or not 0 <= epoch < self.epochs
            or not 0 <= cursor <= self._total
            or len(scored) != self._total * self.epochs
            or any(value not in (0, 1) for value in scored)
            or any(not 0 <= i < len(scored) or scored[i] for i in pending)
        ):
            raise ValueError("Invalid coverage order/cursor/scoring state")
        raw_rng = state["rng_state"]
        rng = random.Random()
        rng.setstate((raw_rng[0], tuple(raw_rng[1]), raw_rng[2]))
        self._rng = rng
        self._order, self._epoch, self._cursor = order, epoch, cursor
        self._scored, self._pending = scored, pending
        self._scored_count = sum(scored)
        self._unique_scored = bytearray(self._total)
        self._scored_per_epoch = [0] * self.epochs
        for index, done in enumerate(scored):
            if done:
                e, row_index = divmod(index, self._total)
                self._unique_scored[row_index] = 1
                self._scored_per_epoch[e] += 1
        self._unique_count = sum(self._unique_scored)
        self._zero_variance_scored = int(state["zero_variance_scored"])
        self._all_wrong_scored = int(state["all_wrong_scored"])
        self.requeue_pending()


class StaircaseCurriculumSampler:
    """Closed-loop competence-edge sampler over difficulty tiers 1, 2, 3 and task domains.

    Combines a progressive staircase schedule prior with real-time per-tier/per-domain EMA
    pass-rate feedback AND per-task competence & exponential cooldown tracking:
      - Gates tier promotion (`T1 -> T2 -> T3`) by observed competence EMAs so unsolvable
        frontier tasks do not cause zero-variance RLOO waste.
      - Tracks per-`task_id` statistics (`n_seen`, `pass_ema`, `zero_streak`, `full_streak`,
        `cooldown_until_step`) and places repeated zero-variance tasks (`zero_streak >= 2` or
        `full_streak >= 2`) on exponential cooldown (`min(400, 40 * 2**(streak - 2))` steps).
      - Scans candidate windows within `(domain, tier)` pools to prioritize non-cooldown tasks
        inside the competence zone `[0.10, 0.88]` alongside unseen exploration tasks.
      - Provides `sample_competence_fallback()` to recover immediately from zero-variance waves.
    """

    SCAN_WINDOW = 24

    def __init__(
        self,
        rows: list[Any] | None = None,
        *,
        max_updates: int = 1000,
        seed: int = 42,
        mode: str = "staircase",
        ema_alpha: float = 0.08,
        schedule: tuple[StaircaseStage, ...] = DEFAULT_STAIRCASE_SCHEDULE,
    ) -> None:
        if mode not in ("staircase", "uniform"):
            raise ValueError(f"Unsupported curriculum mode: {mode!r}")
        self.max_updates = max(1, int(max_updates))
        self.seed = int(seed)
        self.mode = mode
        self.ema_alpha = float(ema_alpha)
        self.schedule = schedule
        self._rng = random.Random(self.seed)
        self._step = 0

        self.buckets: dict[int, list[Any]] = {1: [], 2: [], 3: []}
        self.domain_tier_pools: dict[tuple[str, int], list[Any]] = {}
        self._pool_task_ids: dict[tuple[str, int], list[str]] = {}
        self._pool_orders: dict[tuple[str, int], list[int]] = {}
        self._pool_cursors: dict[tuple[str, int], int] = {}
        self._task_by_id: dict[str, Any] = {}
        self._task_tier_by_id: dict[str, int] = {}
        self._uniform_order: list[int] = []
        self._uniform_rows: list[Any] = []
        self._uniform_ids: list[str] = []
        self._uniform_cursor = 0
        self._total_rows = 0

        if rows:
            for idx, item in enumerate(rows):
                tier = extract_task_tier(item)
                domain = extract_task_domain(item)
                tid = extract_task_id(item, idx)
                self.buckets[tier].append(item)
                key = (domain, tier)
                self.domain_tier_pools.setdefault(key, []).append(item)
                self._pool_task_ids.setdefault(key, []).append(tid)
                self._task_by_id[tid] = item
                self._task_tier_by_id[tid] = tier
                self._uniform_rows.append(item)
                self._uniform_ids.append(tid)
            self._total_rows = len(rows)
            self._uniform_order = list(range(self._total_rows))
            self._rng.shuffle(self._uniform_order)

        self.domains: tuple[str, ...] = tuple(sorted({d for d, _ in self.domain_tier_pools}))

        self._orders: dict[int, list[int]] = {}
        self._cursors: dict[int, int] = {}
        for tier in (1, 2, 3):
            order = list(range(len(self.buckets[tier])))
            if order:
                self._rng.shuffle(order)
            self._orders[tier] = order
            self._cursors[tier] = 0

        for key, pool in self.domain_tier_pools.items():
            p_order = list(range(len(pool)))
            has_diff_score = any(
                (isinstance(it, dict) and it.get("difficulty_score") is not None)
                or (not isinstance(it, dict) and getattr(it, "difficulty_score", None) is not None)
                for it in pool
            )
            if has_diff_score:
                def _score_of(idx_i: int) -> float:
                    it = pool[idx_i]
                    raw_s = (
                        it.get("difficulty_score")
                        if isinstance(it, dict)
                        else getattr(it, "difficulty_score", None)
                    )
                    base_s = 0.25 if raw_s is None else float(raw_s)
                    return base_s + self._rng.uniform(-0.035, 0.035)
                p_order.sort(key=_score_of)
            else:
                self._rng.shuffle(p_order)
            self._pool_orders[key] = p_order
            self._pool_cursors[key] = 0

        # Per-tier closed-loop EMA trackers (indexed by tier 1, 2, 3)
        self.tier_pass_ema: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self.tier_signal_ema: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self.tier_counts: dict[int, int] = {1: 0, 2: 0, 3: 0}

        # Closed-loop tier unlock state (`T1 -> T2 -> T3`)
        lowest_populated = next((t for t in (1, 2, 3) if self.buckets[t]), 1)
        self.unlocked_tiers: set[int] = {lowest_populated}

        # Per-(domain, tier) closed-loop EMA trackers (neutral prior so domains start balanced)
        self.domain_tier_pass_ema: dict[tuple[str, int], float] = {
            key: 0.20 for key in self.domain_tier_pools
        }
        self.domain_tier_signal_ema: dict[tuple[str, int], float] = {
            key: 0.25 for key in self.domain_tier_pools
        }
        self.domain_tier_counts: dict[tuple[str, int], int] = {
            key: 0 for key in self.domain_tier_pools
        }
        self._domain_rr_cursor: dict[int, int] = {1: 0, 2: 0, 3: 0}

        # Per-task competence & exponential cooldown stats
        self.task_stats: dict[str, dict[str, Any]] = {}
        self._competence_frontier: set[str] = set()

    def update_step(self, step: int) -> None:
        self._step = max(0, int(step))
        self._maybe_promote_tiers()

    def _maybe_promote_tiers(self) -> None:
        frac = float(self._step) / float(self.max_updates)
        if 2 not in self.unlocked_tiers:
            if (self.tier_counts[1] >= 12 and self.tier_pass_ema[1] >= 0.20) or (
                frac >= 0.30 and self.tier_counts[1] >= 6 and self.tier_pass_ema[1] >= 0.12
            ) or not self.buckets[1]:
                if not self._total_rows or self.buckets[2]:
                    self.unlocked_tiers.add(2)
        if 3 not in self.unlocked_tiers and (2 in self.unlocked_tiers or not self.buckets[2]):
            if (self.tier_counts[2] >= 12 and self.tier_pass_ema[2] >= 0.20) or (
                frac >= 0.70 and self.tier_counts[2] >= 6 and self.tier_pass_ema[2] >= 0.12
            ) or (not self.buckets[1] and not self.buckets[2]):
                if not self._total_rows or self.buckets[3]:
                    self.unlocked_tiers.add(3)

    def record_outcome(
        self,
        domain: Any = None,
        tier: Any = None,
        rewards: list[float] | tuple[float, ...] | None = None,
        *,
        task_id: str | None = None,
        step: int | None = None,
        has_signal: bool | None = None,
        pass_threshold: float = 0.5,
    ) -> None:
        """Update closed-loop tier/domain competence EMAs and per-task exponential cooldown state.

        Backward-compatible with both:
          - `record_outcome(domain, tier, rewards, task_id=..., step=...)`
          - `record_outcome(tier, rewards, has_signal=...)`
        """
        if rewards is None and isinstance(tier, (list, tuple)):
            rewards = tier
            tier = domain
            domain = None
        if rewards is None:
            rewards = []

        if step is not None:
            self._step = max(0, int(step))

        t = normalize_curriculum_tier(tier, default=1)
        rew_list = [float(r) for r in rewards]
        if rew_list:
            pass_rate = sum(1.0 for r in rew_list if r >= pass_threshold) / float(len(rew_list))
            mean_reward = sum(rew_list) / float(len(rew_list))
            inferred_signal = (max(rew_list) - min(rew_list)) > 1e-7
        else:
            pass_rate = 0.0
            mean_reward = 0.0
            inferred_signal = False

        sig_bool = inferred_signal if has_signal is None else bool(has_signal)
        sig_val = 1.0 if sig_bool else 0.0

        a = self.ema_alpha
        if self.tier_counts[t] == 0:
            a = max(a, 0.25)
        self.tier_pass_ema[t] = (1.0 - a) * self.tier_pass_ema[t] + a * pass_rate
        self.tier_signal_ema[t] = (1.0 - a) * self.tier_signal_ema[t] + a * sig_val
        self.tier_counts[t] += 1

        if domain is not None:
            d_key = (str(domain).lower(), t)
            d_cnt = self.domain_tier_counts.get(d_key, 0)
            da = max(self.ema_alpha, 0.25) if d_cnt == 0 else self.ema_alpha
            prev_p = self.domain_tier_pass_ema.get(d_key, self.tier_pass_ema[t])
            prev_s = self.domain_tier_signal_ema.get(d_key, self.tier_signal_ema[t])
            self.domain_tier_pass_ema[d_key] = (1.0 - da) * prev_p + da * pass_rate
            self.domain_tier_signal_ema[d_key] = (1.0 - da) * prev_s + da * sig_val
            self.domain_tier_counts[d_key] = d_cnt + 1

        if task_id is not None and str(task_id):
            tid = str(task_id)
            st = self.task_stats.get(tid)
            if st is None:
                st = {
                    "n_seen": 0,
                    "pass_ema": mean_reward,
                    "zero_streak": 0,
                    "full_streak": 0,
                    "cooldown_until_step": 0,
                    "last_seen_step": self._step,
                }
                self.task_stats[tid] = st
            prev_seen = int(st["n_seen"])
            st["n_seen"] = prev_seen + 1
            st["last_seen_step"] = self._step
            if prev_seen == 0:
                st["pass_ema"] = mean_reward
            else:
                st["pass_ema"] = 0.65 * float(st["pass_ema"]) + 0.35 * mean_reward

            if rew_list and all(r <= 0.05 for r in rew_list):
                st["zero_streak"] = int(st["zero_streak"]) + 1
                st["full_streak"] = 0
            elif rew_list and all(r >= 0.95 for r in rew_list):
                st["full_streak"] = int(st["full_streak"]) + 1
                st["zero_streak"] = 0
            else:
                st["zero_streak"] = 0
                st["full_streak"] = 0

            streak = max(int(st["zero_streak"]), int(st["full_streak"]))
            if streak >= 2:
                cooldown = min(400, 40 * (2 ** (streak - 2)))
                st["cooldown_until_step"] = self._step + int(cooldown)
            else:
                st["cooldown_until_step"] = 0

            p_now = float(st["pass_ema"])
            if 0.10 <= p_now <= 0.88 and int(st["cooldown_until_step"]) <= self._step:
                self._competence_frontier.add(tid)
            else:
                self._competence_frontier.discard(tid)

        self._maybe_promote_tiers()

    def _schedule_stage(self) -> StaircaseStage:
        frac = min(1.0, max(0.0, float(self._step) / float(self.max_updates)))
        for st in self.schedule:
            if frac <= st.end_fraction:
                return st
        return self.schedule[-1]

    @staticmethod
    def _competence_score(pass_ema: float, signal_ema: float) -> float:
        # Bell-shaped preference centered around pass_rate ~ 0.30..0.65 (peak RLOO variance)
        if pass_ema < 0.05:
            band = 0.20 + 3.0 * pass_ema
        elif pass_ema <= 0.65:
            band = 1.0
        else:
            band = max(0.20, 1.0 - 2.0 * (pass_ema - 0.65))
        return band * (0.35 + 0.65 * signal_ema)

    def effective_weights(self) -> tuple[float, float, float]:
        base = self._schedule_stage().tier_weights
        if self.mode == "uniform":
            return base

        total_obs = self.tier_counts[1] + self.tier_counts[2] + self.tier_counts[3]
        if total_obs < 6:
            masked_base = [
                (base[t - 1] if t in self.unlocked_tiers else 0.0) for t in (1, 2, 3)
            ]
            s_mb = sum(masked_base)
            if s_mb <= 0.0:
                return (1.0, 0.0, 0.0)
            return (masked_base[0] / s_mb, masked_base[1] / s_mb, masked_base[2] / s_mb)

        scores = [
            self._competence_score(self.tier_pass_ema[t], self.tier_signal_ema[t])
            for t in (1, 2, 3)
        ]
        if self.tier_counts[1] >= 4 and self.tier_pass_ema[1] < 0.20:
            scores[0] *= 1.65
            scores[1] *= 0.60
            scores[2] *= 0.30
        elif self.tier_counts[1] >= 4 and self.tier_pass_ema[1] > 0.75:
            scores[0] *= 0.55
            scores[1] *= 1.35
            if 3 in self.unlocked_tiers and self.tier_counts[2] >= 4 and self.tier_pass_ema[2] >= 0.35:
                scores[2] *= 1.40

        if self.tier_counts[2] >= 4 and self.tier_pass_ema[2] < 0.15:
            scores[2] *= 0.40

        raw = [
            ((0.40 * b + 0.60 * s) if t in self.unlocked_tiers else 0.0)
            for t, b, s in zip((1, 2, 3), base, scores)
        ]
        s_raw = sum(raw)
        if s_raw <= 0.0:
            return (1.0, 0.0, 0.0)
        normed = [v / s_raw for v in raw]
        # Enforce >= 8% anchor/probe floor only on unlocked tiers
        floored = [
            (max(0.08, v) if t in self.unlocked_tiers else 0.0)
            for t, v in zip((1, 2, 3), normed)
        ]
        s_fl = sum(floored) or 1.0
        return (floored[0] / s_fl, floored[1] / s_fl, floored[2] / s_fl)

    def current_stage(self) -> StaircaseStage:
        st = self._schedule_stage()
        return StaircaseStage(st.name, st.end_fraction, self.effective_weights())

    def sample_tier(self) -> int:
        weights = self.effective_weights()
        populated = [
            (t, weights[t - 1])
            for t in (1, 2, 3)
            if not self._total_rows or self.buckets[t]
        ]
        total_w = sum(w for _, w in populated)
        r = self._rng.random() * total_w
        acc = 0.0
        chosen = populated[-1][0]
        for t, w in populated:
            acc += w
            if r <= acc:
                chosen = t
                break
        return chosen

    def _sample_domain_for_tier(self, tier: int) -> str:
        avail = [d for d in self.domains if self.domain_tier_pools.get((d, tier))]
        if not avail:
            return "general"
        if len(avail) == 1:
            return avail[0]

        weights: list[float] = []
        for d in avail:
            key = (d, tier)
            p_ema = self.domain_tier_pass_ema.get(key, 0.20)
            s_ema = self.domain_tier_signal_ema.get(key, 0.25)
            # Blend competence score with a 0.10 probe floor so high-signal domains dominate early
            weights.append(0.10 + 0.90 * self._competence_score(p_ema, s_ema))

        tot = sum(weights)
        r = self._rng.random() * tot
        acc = 0.0
        for d, w in zip(avail, weights):
            acc += w
            if r <= acc:
                return d
        return avail[-1]

    def _candidate_rank(
        self,
        tid: str,
        avoid_ids: set[str],
    ) -> tuple[int, float]:
        """Rank a candidate task (higher tuple is better).

        Priority tiers:
          3: Not on cooldown, not duplicate in batch, discovered competence zone `[0.10, 0.88]`
          2: Not on cooldown, not duplicate in batch, unseen (`n_seen == 0`)
          1: Not on cooldown, not duplicate in batch, seen outside `[0.10, 0.88]` (cooldown expired)
          0: On cooldown or duplicate in current batch (never deadlocks; prefers earliest cooldown expiry)
        """
        is_dup = tid in avoid_ids
        st = self.task_stats.get(tid)
        if st is None or int(st["n_seen"]) == 0:
            if is_dup:
                return (0, -1.0)
            return (2, 0.0)

        cd_until = int(st.get("cooldown_until_step", 0))
        on_cooldown = cd_until > self._step
        p_ema = float(st["pass_ema"])
        edge_closeness = -abs(p_ema - 0.48)

        if on_cooldown or is_dup:
            penalty = float(max(0, cd_until - self._step)) + (1000.0 if is_dup else 0.0)
            return (0, -penalty + 0.01 * edge_closeness)
        if 0.10 <= p_ema <= 0.88:
            return (3, edge_closeness)
        return (1, edge_closeness)

    def _draw_from_pool(
        self,
        domain: str,
        tier: int,
        avoid_ids: set[str],
    ) -> tuple[Any, str]:
        key = (domain, tier)
        pool = self.domain_tier_pools[key]
        tids = self._pool_task_ids[key]
        order = self._pool_orders[key]
        m = len(order)
        cur = self._pool_cursors[key]
        if cur >= m:
            self._rng.shuffle(order)
            cur = 0

        scan_n = min(m - cur, self.SCAN_WINDOW)
        if scan_n <= 0:
            self._rng.shuffle(order)
            cur = 0
            scan_n = min(m, self.SCAN_WINDOW)

        best_pos = cur
        best_rank: tuple[int, float] | None = None
        for off in range(scan_n):
            pos = cur + off
            idx = order[pos]
            tid = tids[idx]
            rk = self._candidate_rank(tid, avoid_ids)
            if best_rank is None or rk > best_rank:
                best_rank = rk
                best_pos = pos
                # Fast exit on high-signal competence-zone hit close to 0.5
                if rk[0] == 3 and rk[1] >= -0.20:
                    break

        # If remaining tail `< SCAN_WINDOW` had only cooldown items, also check wrapped head without deadlocking
        if best_rank is not None and best_rank[0] == 0 and scan_n < min(m, self.SCAN_WINDOW):
            extra = min(m, self.SCAN_WINDOW) - scan_n
            for pos in range(extra):
                idx = order[pos]
                rk = self._candidate_rank(tids[idx], avoid_ids)
                if rk > best_rank:
                    best_rank = rk
                    best_pos = pos

        chosen_idx = order[best_pos]
        if best_pos >= cur:
            order[cur], order[best_pos] = order[best_pos], order[cur]
            self._pool_cursors[key] = cur + 1
        else:
            self._pool_cursors[key] = cur
        return pool[chosen_idx], tids[chosen_idx]

    def _draw_uniform(self, avoid_ids: set[str]) -> tuple[Any, str]:
        m = self._total_rows
        cur = self._uniform_cursor
        if cur >= m:
            self._rng.shuffle(self._uniform_order)
            cur = 0
        scan_n = min(m - cur, self.SCAN_WINDOW)
        best_pos = cur
        best_rank: tuple[int, float] | None = None
        for off in range(scan_n):
            pos = cur + off
            idx = self._uniform_order[pos]
            rk = self._candidate_rank(self._uniform_ids[idx], avoid_ids)
            if best_rank is None or rk > best_rank:
                best_rank = rk
                best_pos = pos
                if rk[0] >= 2:
                    break
        chosen_idx = self._uniform_order[best_pos]
        self._uniform_order[cur], self._uniform_order[best_pos] = (
            self._uniform_order[best_pos],
            self._uniform_order[cur],
        )
        self._uniform_cursor = cur + 1
        return self._uniform_rows[chosen_idx], self._uniform_ids[chosen_idx]

    def sample_batch(self, batch_size: int, step: int | None = None) -> list[Any]:
        """Sample `batch_size` tasks preferring non-cooldown competence-edge `[0.10, 0.88]` candidates."""
        if self._total_rows == 0:
            raise StopIteration("StaircaseCurriculumSampler initialized without task rows")
        if step is not None:
            self.update_step(step)
        n = max(0, int(batch_size))
        if n == 0:
            return []

        picked: list[Any] = []
        picked_ids: set[str] = set()

        # Mix up to 50% active competence-frontier tasks (separated by >= 6 steps) for high signal yield
        if self.mode == "staircase" and n >= 2 and self._competence_frontier:
            allowed_tiers = set(self.unlocked_tiers) | {1}
            frontier_cands: list[tuple[float, str]] = []
            for tid in sorted(self._competence_frontier):
                st = self.task_stats.get(tid)
                if st is None or tid not in self._task_by_id:
                    continue
                if self._task_tier_by_id.get(tid, 1) not in allowed_tiers:
                    continue
                if int(st.get("cooldown_until_step", 0)) > self._step:
                    continue
                last_seen = int(st.get("last_seen_step", -999))
                if (self._step - last_seen) < 6:
                    continue
                p_ema = float(st["pass_ema"])
                if not (0.10 <= p_ema <= 0.88):
                    continue
                score = -abs(p_ema - 0.48) + self._rng.uniform(-0.06, 0.06)
                frontier_cands.append((score, tid))
            if frontier_cands:
                frontier_cands.sort(reverse=True)
                take_f = min(n // 2, len(frontier_cands))
                for _, tid in frontier_cands[:take_f]:
                    picked.append(self._task_by_id[tid])
                    picked_ids.add(tid)

        while len(picked) < n:
            if self.mode == "uniform":
                item, tid = self._draw_uniform(picked_ids)
            else:
                tier = self.sample_tier()
                domain = self._sample_domain_for_tier(tier)
                item, tid = self._draw_from_pool(domain, tier, picked_ids)
            picked.append(item)
            picked_ids.add(tid)
        return picked

    def sample_competence_fallback(self, batch_size: int, step: int | None = None) -> list[Any]:
        """Draw known high-signal tasks (`0.10 <= pass_ema <= 0.90`) across unlocked tiers or `T1`."""
        if self._total_rows == 0:
            raise StopIteration("StaircaseCurriculumSampler initialized without task rows")
        if step is not None:
            self.update_step(step)
        n = max(0, int(batch_size))
        if n == 0:
            return []

        allowed_tiers = set(self.unlocked_tiers) | {1}
        ready_cands: list[tuple[float, str]] = []
        cooldown_cands: list[tuple[int, float, str]] = []
        for tid, st in self.task_stats.items():
            if int(st.get("n_seen", 0)) <= 0 or tid not in self._task_by_id:
                continue
            t_tier = self._task_tier_by_id.get(tid, 1)
            if t_tier not in allowed_tiers:
                continue
            p_ema = float(st["pass_ema"])
            if not (0.10 <= p_ema <= 0.90):
                continue
            score = -abs(p_ema - 0.50) + self._rng.uniform(-0.08, 0.08)
            cd_until = int(st.get("cooldown_until_step", 0))
            if cd_until <= self._step:
                ready_cands.append((score, tid))
            else:
                cooldown_cands.append((cd_until, score, tid))

        ready_cands.sort(reverse=True)
        picked: list[Any] = []
        picked_ids: set[str] = set()
        for _, tid in ready_cands:
            if len(picked) >= n:
                break
            picked.append(self._task_by_id[tid])
            picked_ids.add(tid)

        if len(picked) < n:
            fallback_tier = next((t for t in (1, 2, 3) if self.buckets[t]), 1)
            while len(picked) < n:
                domain = self._sample_domain_for_tier(fallback_tier)
                item, tid = self._draw_from_pool(domain, fallback_tier, picked_ids)
                picked.append(item)
                picked_ids.add(tid)
        return picked

    def __iter__(self) -> StaircaseCurriculumSampler:
        return self

    def __next__(self) -> Any:
        return self.sample_batch(1)[0]

    @staticmethod
    def _encode_rng_state(rng_state: Any) -> list[Any]:
        return [rng_state[0], list(rng_state[1]), rng_state[2]]

    @staticmethod
    def _decode_rng_state(raw: Any) -> tuple[Any, ...]:
        if isinstance(raw, (list, tuple)) and len(raw) == 3:
            return (raw[0], tuple(raw[1]), raw[2])
        raise ValueError("Invalid serialized RNG state")

    def state_dict(self) -> dict[str, Any]:
        compact_tasks = {
            tid: [
                int(st["n_seen"]),
                round(float(st["pass_ema"]), 6),
                int(st["zero_streak"]),
                int(st["full_streak"]),
                int(st["cooldown_until_step"]),
                int(st.get("last_seen_step", 0)),
            ]
            for tid, st in self.task_stats.items()
            if int(st.get("n_seen", 0)) > 0
        }
        return {
            "step": self._step,
            "mode": self.mode,
            "unlocked_tiers": sorted(int(t) for t in self.unlocked_tiers),
            "cursors": {str(k): int(v) for k, v in self._cursors.items()},
            "orders": {str(k): list(v) for k, v in self._orders.items()},
            "pool_cursors": {f"{d}|{t}": int(v) for (d, t), v in self._pool_cursors.items()},
            "pool_orders": {f"{d}|{t}": list(v) for (d, t), v in self._pool_orders.items()},
            "uniform_cursor": int(self._uniform_cursor),
            "uniform_order": list(self._uniform_order),
            "tier_pass_ema": {str(k): float(v) for k, v in self.tier_pass_ema.items()},
            "tier_signal_ema": {str(k): float(v) for k, v in self.tier_signal_ema.items()},
            "tier_counts": {str(k): int(v) for k, v in self.tier_counts.items()},
            "domain_tier_pass_ema": {
                f"{d}|{t}": float(v) for (d, t), v in self.domain_tier_pass_ema.items()
            },
            "domain_tier_signal_ema": {
                f"{d}|{t}": float(v) for (d, t), v in self.domain_tier_signal_ema.items()
            },
            "domain_tier_counts": {
                f"{d}|{t}": int(v) for (d, t), v in self.domain_tier_counts.items()
            },
            "task_stats": compact_tasks,
            "rng_state": self._encode_rng_state(self._rng.getstate()),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._step = int(state.get("step", self._step))
        if "unlocked_tiers" in state and state["unlocked_tiers"]:
            self.unlocked_tiers = {normalize_curriculum_tier(t) for t in state["unlocked_tiers"]}

        for k, v in state.get("cursors", {}).items():
            tier = int(k)
            if tier in self._cursors:
                self._cursors[tier] = int(v)
        for k, v in state.get("orders", {}).items():
            tier = int(k)
            if tier in self._orders and len(v) == len(self._orders[tier]):
                self._orders[tier] = [int(x) for x in v]

        for k_str, v in state.get("pool_cursors", {}).items():
            if "|" in k_str:
                dom, t_str = k_str.rsplit("|", 1)
                key = (dom, int(t_str))
                if key in self._pool_cursors:
                    self._pool_cursors[key] = int(v)
        for k_str, v in state.get("pool_orders", {}).items():
            if "|" in k_str:
                dom, t_str = k_str.rsplit("|", 1)
                key = (dom, int(t_str))
                if key in self._pool_orders and len(v) == len(self._pool_orders[key]):
                    self._pool_orders[key] = [int(x) for x in v]

        if "uniform_cursor" in state:
            self._uniform_cursor = int(state["uniform_cursor"])
        if "uniform_order" in state and len(state["uniform_order"]) == len(self._uniform_order):
            self._uniform_order = [int(x) for x in state["uniform_order"]]

        for k, v in state.get("tier_pass_ema", {}).items():
            self.tier_pass_ema[int(k)] = float(v)
        for k, v in state.get("tier_signal_ema", {}).items():
            self.tier_signal_ema[int(k)] = float(v)
        for k, v in state.get("tier_counts", {}).items():
            self.tier_counts[int(k)] = int(v)

        for k_str, v in state.get("domain_tier_pass_ema", {}).items():
            if "|" in k_str:
                dom, t_str = k_str.rsplit("|", 1)
                self.domain_tier_pass_ema[(dom, int(t_str))] = float(v)
        for k_str, v in state.get("domain_tier_signal_ema", {}).items():
            if "|" in k_str:
                dom, t_str = k_str.rsplit("|", 1)
                self.domain_tier_signal_ema[(dom, int(t_str))] = float(v)
        for k_str, v in state.get("domain_tier_counts", {}).items():
            if "|" in k_str:
                dom, t_str = k_str.rsplit("|", 1)
                self.domain_tier_counts[(dom, int(t_str))] = int(v)

        raw_tasks = state.get("task_stats")
        if isinstance(raw_tasks, dict):
            self.task_stats = {}
            self._competence_frontier = set()
            for tid, entry in raw_tasks.items():
                tid_s = str(tid)
                if isinstance(entry, (list, tuple)) and len(entry) >= 5:
                    st_loaded = {
                        "n_seen": int(entry[0]),
                        "pass_ema": float(entry[1]),
                        "zero_streak": int(entry[2]),
                        "full_streak": int(entry[3]),
                        "cooldown_until_step": int(entry[4]),
                        "last_seen_step": int(entry[5]) if len(entry) >= 6 else 0,
                    }
                    self.task_stats[tid_s] = st_loaded
                elif isinstance(entry, dict):
                    st_loaded = {
                        "n_seen": int(entry.get("n_seen", 0)),
                        "pass_ema": float(entry.get("pass_ema", 0.0)),
                        "zero_streak": int(entry.get("zero_streak", 0)),
                        "full_streak": int(entry.get("full_streak", 0)),
                        "cooldown_until_step": int(entry.get("cooldown_until_step", 0)),
                        "last_seen_step": int(entry.get("last_seen_step", 0)),
                    }
                    self.task_stats[tid_s] = st_loaded
                else:
                    continue
                if (
                    int(st_loaded["n_seen"]) > 0
                    and 0.10 <= float(st_loaded["pass_ema"]) <= 0.88
                    and int(st_loaded["cooldown_until_step"]) <= self._step
                ):
                    self._competence_frontier.add(tid_s)

        if "rng_state" in state:
            self._rng.setstate(self._decode_rng_state(state["rng_state"]))
        self._maybe_promote_tiers()

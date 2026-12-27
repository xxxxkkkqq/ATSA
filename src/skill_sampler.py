# SPDX-License-Identifier: Apache-2.0

"""Whole-episode, budget-balanced sampling with transactional curriculum progress."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import heapq
from itertools import accumulate
import json
import random
import re
from types import MappingProxyType

if __package__:
    from .skill_replay_step import Sample, _count, _digest, _name, _weights
else:
    from skill_replay_step import Sample, _count, _digest, _name, _weights


@dataclass(frozen=True, slots=True)
class Item:
    """A task and its optional assisted variant. Digests bind complete tokens and masks."""

    base: Sample
    skill: str
    digest: str
    assisted: Sample | None = None
    assisted_digest: str | None = None

    def __post_init__(self):
        _name(self.skill)
        if self.base.assisted or not re.fullmatch('[0-9a-f]{64}', _name(self.digest)):
            raise ValueError("Expected an unassisted item with a SHA-256 digest")
        if self.assisted is None:
            if self.assisted_digest is not None:
                raise ValueError("Digest without an assisted example")
            return
        expected = replace(self.base, assisted=True, input_tokens=self.assisted.input_tokens)
        if (self.assisted != expected or self.assisted_digest == self.digest
                or not re.fullmatch('[0-9a-f]{64}', _name(self.assisted_digest))):
            raise ValueError("Assistance must preserve the task and target metadata")


@dataclass(frozen=True)
class Stage:
    name: str
    steps: int
    weights: Mapping[str, float]
    budgets: Mapping[str, int]

    def __post_init__(self):
        _name(self.name)
        _count(self.steps, 1)
        if self.weights.keys() != self.budgets.keys():
            raise ValueError("Each source needs a weight and target budget")
        budgets = {name: _count(n, 1) for name, n in self.budgets.items()}
        object.__setattr__(self, "weights", MappingProxyType(_weights(self.weights)))
        object.__setattr__(self, "budgets", MappingProxyType(budgets))


@dataclass(frozen=True)
class Plan:
    step: int
    stage: str
    phase: int
    percent: int
    weights: Mapping[str, float]
    balances: Mapping[str, int]
    batches: tuple[tuple[Sample, ...], ...]
    digests: tuple[str, ...]
    digest: str

    @property
    def samples(self):
        return tuple(sample for batch in self.batches for sample in batch)


def _phase(index, steps, phases):
    if steps == 1:
        return phases - 1
    if steps < phases:
        # Spread short schedules over both endpoints, rounding ties up.
        return (2 * index * (phases - 1) + steps - 1) // (2 * (steps - 1))
    return ((index + 1) * phases - 1) // steps


class Sampler:
    """Reserve one deterministic step. Commit its cursor only after a successful update.

    Each bucket's priority is target volume divided by its hierarchical share,
    then least-recent use. Only touched buckets move in a normal step. Per-bucket
    order, schedule and data bindings are regenerated and verified on restore.
    """

    def __init__(self, items, stages, *, seed, micro_tokens, fade_sources,
                 percentages, length_bounds=(256, 1024, 4096)):
        self._stages = tuple(stages)
        if not self._stages or len({s.name for s in self._stages}) != len(self._stages):
            raise ValueError("Expected uniquely named stages")
        self._sources = tuple(sorted(self._stages[0].weights))
        if any(tuple(sorted(s.weights)) != self._sources for s in self._stages):
            raise ValueError("All stages must cover the same sources")
        self._ends = list(accumulate(s.steps for s in self._stages))
        self._limit = _count(micro_tokens, 2)
        self._fade = frozenset(fade_sources)
        if not self._fade.issubset(self._sources):
            raise ValueError("Unknown assisted source")
        self._rates = tuple(_count(rate) for rate in percentages)
        if (not self._rates or self._rates[0] > 100 or self._rates[-1] != 0
                or tuple(sorted(self._rates, reverse=True)) != self._rates):
            raise ValueError("Expected descending percentages ending at zero")
        bounds = tuple(_count(n, 1) for n in length_bounds)
        if tuple(sorted(set(bounds))) != bounds:
            raise ValueError("Expected increasing length bounds")
        config = dict(version=1, seed=_count(seed), micro_tokens=micro_tokens, bounds=bounds,
                      percentages=self._rates, fade=sorted(self._fade),
                      stages=[(s.name, s.steps, dict(s.weights), dict(s.budgets)) for s in self._stages])
        self._buckets = defaultdict(list)
        seen = {source: set() for source in self._sources}
        self._maximum = Counter()
        minimum = dict.fromkeys(self._sources, micro_tokens)
        for item in items:
            sample = item.base
            source = sample.source
            if source not in seen or sample.task_id in seen[source]:
                raise ValueError("Unplanned source or duplicate source task")
            seen[source].add(sample.task_id)
            if source in self._fade and item.assisted is None:
                raise ValueError("Missing assisted variant")
            length = max(sample.input_tokens, item.assisted.input_tokens if item.assisted else 0)
            if length > self._limit:
                raise ValueError("Episode exceeds the microbatch limit")
            key = (source, item.skill, sample.family, bisect_left(bounds, length))
            self._buckets[key].append(item)
            self._maximum[source] = max(self._maximum[source], sample.targets)
            minimum[source] = min(minimum[source], sample.targets)
        if not all(seen.values()):
            raise ValueError("Missing training source")
        del seen
        if any(stage.budgets[s] < minimum[s] for stage in self._stages for s in self._sources):
            raise ValueError("Target budget below the shortest episode in a source")
        self._keys = sorted(self._buckets)
        self._multipliers = {}
        self._identity = self._prepare(config)
        self._step = 0
        self._draws = Counter()
        self._balances = Counter()
        self._hints = Counter()
        self._positions = {key: (0, 0, 0) for key in self._keys}
        self._reset_heaps()

    def _prepare(self, config):
        skills = Counter()
        families = Counter()
        lengths = Counter()
        for key in self._keys:
            if not lengths[key[:3]]:
                if not families[key[:2]]:
                    skills[key[0]] += 1
                families[key[:2]] += 1
            lengths[key[:3]] += 1
        identity = hashlib.sha256(_digest(config).encode())
        for key in self._keys:
            self._multipliers[key] = skills[key[0]] * families[key[:2]] * lengths[key[:3]]
            bucket = self._buckets[key]
            bucket.sort(key=lambda item: item.base.task_id)
            rng = random.Random(json.dumps([config["seed"], *key], separators=(",", ":")))
            rng.shuffle(bucket)
            for item in bucket:
                info = [key, vars(item.base), item.digest, item.assisted_digest,
                        item.assisted.input_tokens if item.assisted else None]
                identity.update(_digest(info).encode())
        return identity.hexdigest()

    def _priority(self, key, draws, volume, last):
        return (volume * self._multipliers[key], last, key, draws)

    def _reset_heaps(self):
        self._heaps = {s: [] for s in self._sources}
        for key, position in self._positions.items():
            self._heaps[key[0]].append(self._priority(key, *position))
        for heap in self._heaps.values():
            heapq.heapify(heap)
        self._pending = None

    @property
    def step(self):
        return self._step

    def _location(self, index):
        stage_index = bisect_right(self._ends, index)
        stage = self._stages[stage_index]
        local = index - (self._ends[stage_index] - stage.steps)
        return stage, _phase(local, stage.steps, len(self._rates))

    def _reserve(self):
        stage, phase = self._location(self.step)
        rate = self._rates[phase]
        reset = self.step == 0 or (stage, phase) != self._location(self.step - 1)
        hints = Counter()
        draws = self._draws.copy()
        positions = {}
        balances = {}
        batches, pack, digests, identities = [], [], [], []
        used = 0
        for source in self._sources:
            remaining = stage.budgets[source] + self._balances[source]
            heap = self._heaps[source]
            while True:
                priority, _, key, count = heap[0]
                bucket = self._buckets[key]
                item = bucket[count % len(bucket)]
                sample, digest = item.base, item.digest
                if source in self._fade:
                    group = key[:2]
                    n = hints[group] + (0 if reset else self._hints[group])
                    # Difference of consecutive cumulative half-up roundings.
                    if ((n + 1) * rate + 50) // 100 > (n * rate + 50) // 100:
                        sample, digest = item.assisted, item.assisted_digest
                    hints[group] += 1
                if used + sample.input_tokens > self._limit:
                    batches.append(tuple(pack))
                    pack, used = [], 0
                pack.append(sample)
                used += sample.input_tokens
                digests.append(digest)
                identities.append((source, sample.task_id, digest))
                draws[source] += 1
                volume = priority // self._multipliers[key] + sample.targets
                positions[key] = (count + 1, volume, draws[source])
                heapq.heapreplace(heap, self._priority(key, *positions[key]))
                remaining -= sample.targets
                if remaining <= 0:
                    break
            if remaining <= -self._maximum[source]:
                raise ValueError("Unbounded prepayment risk: adjust the source budget or buckets")
            balances[source] = remaining
        batches.append(tuple(pack))
        fingerprint = _digest([self._identity, self.step + 1, identities, balances])
        plan = Plan(self.step + 1, stage.name, phase, rate, stage.weights, MappingProxyType(balances),
                    tuple(batches), tuple(digests), fingerprint)
        return plan, positions, draws, hints, reset

    def plan(self):
        """Reserve without consuming. Repeated calls return the same immutable plan."""
        if self.step == self._ends[-1]:
            raise StopIteration
        if self._pending is None:
            try:
                self._pending = self._reserve()
            except Exception:
                self._reset_heaps()
                raise
        return self._pending[0]

    def commit(self, plan, apply=None):
        """Invoke apply() once, advancing only on success. Persist all external state together."""
        if self._pending is None or self._pending[0] is not plan:
            raise ValueError("Missing, stale or already committed plan")
        if apply is not None and apply() is False:
            raise ValueError("Update was not applied")
        _, positions, self._draws, hints, reset = self._pending
        self._positions.update(positions)
        self._balances = plan.balances
        if reset:
            self._hints.clear()
        self._hints.update(hints)
        self._step = plan.step
        self._pending = None

    def state_dict(self):
        """Snapshot committed positions, omitting uncommitted reservations."""
        payload = dict(identity=self._identity, step=self.step,
                       positions=[list(self._positions[key]) for key in self._keys],
                       hints=[[*key, count] for key, count in sorted(self._hints.items())])
        return dict(payload=payload, sha256=_digest(payload))

    def _restore(self, state):
        payload = state["payload"]
        if state["sha256"] != _digest(payload) or payload["identity"] != self._identity:
            raise ValueError("Sampler state, data or configuration changed")
        step = _count(payload["step"])
        if step > self._ends[-1] or len(payload["positions"]) != len(self._keys):
            raise ValueError("Invalid sampler step or bucket count")
        positions = {}
        draws, balances, skill_draws = Counter(), Counter(), Counter()
        seen = defaultdict(set)
        for key, row in zip(self._keys, payload["positions"], strict=True):
            count, volume, last = map(_count, row)
            source = key[0]
            bucket = self._buckets[key]
            cycles, tail = divmod(count, len(bucket))
            expected = cycles * sum(item.base.targets for item in bucket)
            expected += sum(bucket[i].base.targets for i in range(tail))
            if expected != volume or last < count or bool(last) != bool(count):
                raise ValueError("Inconsistent bucket consumption")
            if last:
                if last in seen[source]:
                    raise ValueError("Conflicting bucket positions")
                seen[source].add(last)
                draws[source] += count
                balances[source] -= volume
                skill_draws[key[:2]] += count
            positions[key] = count, volume, last
        for source in self._sources:
            if draws[source] < step or max(seen[source], default=0) != draws[source]:
                raise ValueError("Inconsistent source draws")
            left = step
            for stage in self._stages:
                size = min(left, stage.steps)
                balances[source] += size * stage.budgets[source]
                left -= size
            if not -self._maximum[source] < balances[source] <= 0:
                raise ValueError("Invalid target balance")
        hints = Counter()
        for source, skill, count in payload["hints"]:
            group = (source, skill)
            if source not in self._fade or group in hints or _count(count, 1) > skill_draws[group]:
                raise ValueError("Invalid assistance counts")
            hints[group] = count
        if step and {s for s, _ in hints} != self._fade:
            raise ValueError("Missing assistance counts")
        return step, positions, draws, balances, hints

    def load_state_dict(self, state):
        """Validate in isolation. A valid restore also discards any pending plan."""
        try:
            restored = self._restore(state)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Malformed sampler state") from exc
        self._step, self._positions, self._draws, self._balances, self._hints = restored
        self._reset_heaps()

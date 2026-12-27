# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Retention and sampling for the stratified online trajectory buffer."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from math import fsum, prod, ulp
import random
import re


REPLAY_METADATA_FIELDS = frozenset({
    "family", "tier", "length_bin", "step", "rollout_round", "recovered", "verified_process",
})
_PROMPT_SUFFIX = re.compile(r":(?:tools|direct):s[0-9]+\Z")
_MAX_AGE_STEPS = 256


def base_task_id(key: str) -> str:
    """Task IDs can themselves contain colons, including in old checkpoints."""
    return _PROMPT_SUFFIX.sub("", key)


def _length_bin(entry: dict) -> str:
    mask = entry.get("target_mask")
    if not isinstance(mask, list):
        raise ValueError("missing online replay target mask")
    # Position zero has no predictor within its own packed episode.
    targets = sum(bool(flag) for flag in mask[1:])
    if targets == 0:
        raise ValueError("online replay needs at least one predictable target")
    if targets <= 16:
        return "1-16"
    if targets <= 64:
        return "17-64"
    if targets <= 256:
        return "65-256"
    return "257+"


def replay_metadata(
    task: dict, entry: dict, *, step: int, rollout_round: int, recovered: bool, verified_process: bool,
) -> dict:
    family = task.get("template_id") or task.get("source_kind") or task.get("source_dataset") or entry["track"]
    tier = task.get("difficulty_tier")
    return {
        "family": family,
        "tier": tier if type(tier) is int and 1 <= tier <= 4 else 0,
        "length_bin": _length_bin(entry),
        "step": step,
        "rollout_round": rollout_round,
        "recovered": recovered,
        "verified_process": verified_process,
    }


def validate_replay_metadata(entry: dict) -> None:
    """Allow unannotated FIFO entries, but reject partial or inconsistent annotations."""
    if REPLAY_METADATA_FIELDS.isdisjoint(entry):
        return
    if not REPLAY_METADATA_FIELDS.issubset(entry):
        raise ValueError("incomplete online replay metadata")
    if not isinstance(entry["family"], str) or not entry["family"].strip():
        raise ValueError("invalid online replay family")
    if type(entry["tier"]) is not int or not 0 <= entry["tier"] <= 4:
        raise ValueError("invalid online replay tier")
    for field in ("step", "rollout_round"):
        if type(entry[field]) is not int or entry[field] < 0:
            raise ValueError(f"invalid online replay {field}")
    for field in ("recovered", "verified_process"):
        if type(entry[field]) is not bool:
            raise ValueError(f"invalid online replay {field}")
    if entry["length_bin"] != _length_bin(entry):
        raise ValueError("online replay length_bin disagrees with the target mask")


def replay_eligible(entry: dict) -> bool:
    """Only annotated entries can be drawn. Math and STEM also require a process check."""
    return REPLAY_METADATA_FIELDS.issubset(entry) and (
        entry["track"] not in ("math_tir", "stem_logic_long") or entry["verified_process"] is True
    )


def _frequencies(pool: Sequence[dict]) -> tuple[dict[str, tuple[int, int]], int]:
    """Return per-key (task multiplicity, marginal product) and the number of varying axes."""
    strata = {
        row["key"]: (row["track"], row["family"], row["tier"], row["length_bin"], row["step"] // 32)
        for row in pool
    }
    tasks = Counter(base_task_id(key) for key in strata)
    counts = [Counter(column) for column in zip(*strata.values())]
    # Equal frequencies contribute the same factor to every row. Including
    # them in the geometric mean would dilute the correction on other axes.
    varying = [(i, count) for i, count in enumerate(counts) if len(set(count.values())) > 1]
    frequencies = {}
    for key, values in strata.items():
        density = prod(count[values[i]] for i, count in varying)
        frequencies[key] = tasks[base_task_id(key)], density
    return frequencies, len(varying)


def retention_victim(entries: Mapping[str, dict], candidate: dict, capacity: int) -> str | None:
    """Choose one key to drop for a new key. Returning the candidate rejects it."""
    key = candidate["key"]
    task_id = base_task_id(key)
    siblings = [row for k, row in entries.items() if base_task_id(k) == task_id]
    if len(siblings) > 2:
        # A FIFO checkpoint may already exceed the cap. Let other tasks retire its excess.
        return key
    if len(siblings) == 2:
        victims = siblings
    elif len(entries) >= capacity:
        victims = list(entries.values())
    else:
        return None

    for row in victims:
        if "step" not in row:
            return row["key"]
    victims.append(candidate)
    oldest = min(victims, key=lambda row: row["step"])
    # An age of exactly 256 steps still competes on diversity.
    if candidate["step"] - oldest["step"] > _MAX_AGE_STEPS:
        return oldest["key"]

    annotated = [row for row in entries.values() if "step" in row]
    frequencies, _ = _frequencies([*annotated, candidate])

    def priority(row: dict) -> tuple[int, int, bool, int]:
        multiplicity, density = frequencies[row["key"]]
        return multiplicity, density, not row["recovered"], -row["step"]

    return max(victims, key=priority)["key"]


def _capped_weights(weights: list[float]) -> list[float]:
    """Cap each draw probability at 4/N, sharing the rest in the original proportions."""
    n = len(weights)
    if n <= 4 or max(weights) / sum(weights) <= 4 / n:
        return weights

    # Reserve a rounding margin for the cumulative additions in Random.choices.
    limit = (4 / n) * (1 - n * ulp(1.0))
    ranked = sorted(weights, reverse=True)
    capped = 1
    while True:
        # The remaining rows share 1 - capped * limit probability mass.
        ceiling = limit * fsum(ranked[capped:]) / (1 - capped * limit)
        if ranked[capped] <= ceiling:
            return [min(weight, ceiling) for weight in weights]
        capped += 1


def sample_stratified(pool: Sequence[dict], rng: random.Random, seq_len: int) -> list[dict]:
    """Draw up to two whole episodes, recomputing frequencies after each draw."""
    remaining = seq_len
    available = [row for row in pool if replay_eligible(row)]
    chosen = []
    for _ in range(2):
        available = [row for row in available if len(row["input_ids"]) <= remaining]
        if not available:
            break
        frequencies, axes = _frequencies(available)
        weights = []
        for row in available:
            multiplicity, density = frequencies[row["key"]]
            bonus = 1.25 if row["recovered"] else 1.0
            weights.append(bonus / (multiplicity * density ** (1 / max(1, axes))))
        selected = rng.choices(available, weights=_capped_weights(weights), k=1)[0]
        chosen.append(selected)
        remaining -= len(selected["input_ids"])
        task_id = base_task_id(selected["key"])
        available = [row for row in available if base_task_id(row["key"]) != task_id]
    return chosen

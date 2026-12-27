# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Check online retention and sampling against a direct list-based calculation."""

import json
import math
import random
from statistics import geometric_mean

import pytest

from src.rl_v3 import online_replay as replay


def _entry(task, step, targets=2, *, style=0, track="code_algo", family="f", tier=1,
           recovered=False, verified=False, direct=False):
    # A true mask at position zero must not affect the target count or length bin.
    length = next(name for limit, name in ((16, "1-16"), (64, "17-64"), (256, "65-256"),
                                          (math.inf, "257+")) if targets <= limit)
    mode = "direct" if direct else "tools"
    return {
        "key": f"{task}:{mode}:s{style}", "prompt_style": style, "tool_calls": int(recovered) * 2,
        "input_ids": [step, 0] + [1] * targets, "target_mask": [True, False] + [True] * targets,
        "track": track, "family": family, "tier": tier, "step": step, "rollout_round": step + 23,
        "length_bin": length, "recovered": recovered, "verified_process": verified,
    }


def _legacy(entry):
    return {k: entry[k] for k in ("key", "track", "prompt_style", "tool_calls", "input_ids", "target_mask")}


def _task(row):
    return row["key"].rsplit(":", 2)[0]


def _marginals(rows):
    """For each varying axis count a row's peers by scanning the whole column."""
    columns = [[row[field] for row in rows] for field in ("track", "family", "tier", "length_bin")]
    columns.append([row["step"] // 32 for row in rows])
    counts = [[column.count(value) for value in column] for column in columns]
    informative = [column for column in counts if min(column) != max(column)]
    tasks = [_task(row) for row in rows]
    return {row["key"]: (tasks.count(tasks[i]), [column[i] for column in informative])
            for i, row in enumerate(rows)}


def _victim(rows, candidate, capacity):
    siblings = [row for row in rows if _task(row) == _task(candidate)]
    if len(siblings) > 2:
        return candidate["key"]
    if len(siblings) < 2 and len(rows) < capacity:
        return None
    choices = siblings if len(siblings) == 2 else rows
    for row in choices:
        if "step" not in row:
            return row["key"]
    oldest = min(choices, key=lambda row: row["step"])
    if candidate["step"] - oldest["step"] > 256:
        return oldest["key"]
    counts = _marginals([row for row in rows if "step" in row] + [candidate])

    def keep_order(row):
        repeats, frequencies = counts[row["key"]]
        return -repeats, -math.prod(frequencies), row["recovered"], row["step"]

    return min([*choices, candidate], key=keep_order)["key"]


def _probabilities(weights):
    """Assign one saturated row at a time and redistribute its excess."""
    limit = min(1, 4 / len(weights))
    remaining = list(range(len(weights)))
    result = [0.0] * len(weights)
    while remaining:
        mass = 1 - math.fsum(result)
        total = math.fsum(weights[i] for i in remaining)
        shares = {i: mass * (weights[i] / total) for i in remaining}
        for i, share in shares.items():
            if share > limit:
                result[i] = limit
                remaining.remove(i)
                break
        else:
            for i, share in shares.items():
                result[i] = share
            break
    return result


def _normalized(weights):
    assert all(math.isfinite(weight) and weight > 0 for weight in weights)
    total = math.fsum(weights)
    probabilities = [weight / total for weight in weights]
    assert max(probabilities) <= min(1, 4 / len(weights))
    return probabilities


class _RecordingRandom(random.Random):
    """Inspect what the sampler gives Random.choices without changing the RNG stream."""

    def __init__(self, seed):
        super().__init__(seed)
        self.calls = []

    def choices(self, population, weights, *, k):
        assert k == 1
        self.calls.append((population, _normalized(weights)))
        return super().choices(population, weights, k=k)


def _draw(rows, rng, budget, calls):
    selected = []
    for _ in range(2):
        available = [row for row in rows if "step" in row and len(row["input_ids"]) <= budget
                     and (row["track"] not in ("math_tir", "stem_logic_long") or row["verified_process"])
                     and all(_task(row) != _task(other) for other in selected)]
        if not available:
            break
        counts = _marginals(available)
        weights = []
        for row in available:
            repeats, frequencies = counts[row["key"]]
            weight = (1.25 if row["recovered"] else 1.0) / repeats
            weights.append(weight / geometric_mean(frequencies) if frequencies else weight)
        probabilities = _probabilities(weights)
        calls.append((available, probabilities))
        # Invert the CDF explicitly, independent of the production weighted sampler.
        ticket = rng.random()
        for row, probability in zip(available, probabilities, strict=True):
            ticket -= probability
            if ticket < 0 or row is available[-1]:
                selected.append(row)
                budget -= len(row["input_ids"])
                break
    return selected


def _check_draw(rows, actual, reference, budget):
    actual.calls.clear()
    selected = replay.sample_stratified(rows, actual, budget)
    expected_calls = []
    assert selected == _draw(rows, reference, budget, expected_calls)
    assert actual.getstate() == reference.getstate()
    for (pool, observed), (expected_pool, expected) in zip(actual.calls, expected_calls, strict=True):
        assert pool == expected_pool
        assert all(math.isclose(p, q, rel_tol=1e-12) for p, q in zip(observed, expected, strict=True))
    return selected


@pytest.mark.parametrize("targets", [2, 16, 17, 64, 65, 256, 257])
def test_metadata_counts_predictable_targets_and_validates_old_and_new_entries(targets):
    entry = _entry("a:tools:s3", 45, targets, recovered=True, tier=4)
    assert replay.base_task_id(entry["key"]) == "a:tools:s3"
    assert replay.base_task_id("a:direct:s0:1") == "a:direct:s0:1"
    task = {"template_id": "f", "source_kind": "kind", "source_dataset": "data", "difficulty_tier": 4}
    old = _legacy(entry)
    replay.validate_replay_metadata(old)
    metadata = replay.replay_metadata(task, old, step=45, rollout_round=68, recovered=True, verified_process=False)
    assert {**old, **metadata} == entry
    replay.validate_replay_metadata(entry)
    for field in metadata:
        with pytest.raises(ValueError):
            replay.validate_replay_metadata({k: v for k, v in entry.items() if k != field})
    for field, invalid in (("step", False), ("rollout_round", -1), ("tier", 5), ("family", " "),
                           ("verified_process", 1), ("recovered", 0), ("length_bin", "wrong")):
        with pytest.raises(ValueError):
            replay.validate_replay_metadata({**entry, field: invalid})


def test_retention_repeated_task_beats_density_ties_even_for_recovered_variants():
    # Multiplying repetition by density ties all three at 4, rejecting the only new task.
    first = _entry("A", 1, 2, recovered=True)
    second = _entry("A", 33, 17, style=1, recovered=True)
    entries = {row["key"]: row for row in (first, second)}
    assert replay.retention_victim(entries, _entry("B", 34, 2), 2) == first["key"]


def test_retention_legacy_and_strict_age_boundary():
    rare = _entry("rare", 31, 65, family="other", recovered=True)
    common = _entry("common", 282)
    entries = {row["key"]: row for row in (rare, common)}
    assert replay.retention_victim(entries, _entry("new", 287), 2) == common["key"]
    assert replay.retention_victim(entries, _entry("new", 288), 2) == rare["key"]
    entries[common["key"]] = _legacy(common)
    assert replay.retention_victim(entries, _entry("new", 288), 2) == common["key"]


def test_retention_rejects_an_inferior_duplicate_and_retires_a_stale_sibling():
    first = _entry("task:one", 1, recovered=True)
    second = _entry("task:one", 2, style=1, recovered=True)
    other = _entry("task:two", 0)
    entries = {row["key"]: row for row in (other, first, second)}
    candidate = _entry("task:one", 3, direct=True)
    assert replay.retention_victim(entries, candidate, 4) == candidate["key"]
    # A third variant can only displace a sibling, even when another task is older.
    assert replay.retention_victim(entries, _entry("task:one", 258, direct=True), 3) == first["key"]
    entries[candidate["key"]] = _legacy(candidate)
    fourth = _entry("task:one", 259, style=2)
    assert replay.retention_victim(entries, fourth, 5) == fourth["key"]


@pytest.mark.parametrize("capacity", [1, 2, 3, 7, 17])
def test_retention_and_draw_match_explicit_marginals_across_resume(capacity):
    gen = random.Random(931 + capacity)
    actual = _RecordingRandom(207)
    reference = random.Random(207)
    entries = {}
    for index in range(200):
        task = f"part:{gen.randrange(capacity + 1)}"
        row = _entry(task, index * 3, gen.choice([2, 3, 16, 17, 64, 65, 257]),
                     style=index, direct=bool(index % 2), recovered=gen.random() < .3,
                     track=gen.choice(["code_algo", "swe_workspace", "math_tir"]),
                     family=gen.choice("aaaabc"), tier=gen.randrange(5), verified=True)
        expected = _victim(list(entries.values()), row, capacity)
        assert replay.retention_victim(entries, row, capacity) == expected
        entries[row["key"]] = row
        if expected is not None:
            del entries[expected]
        pool = list(entries.values())
        assert len(pool) <= capacity
        assert all(sum(_task(other) == _task(item) for other in pool) <= 2 for item in pool)
        budget = gen.choice([0, 3, 4, 8, 33, 66, 259, 518, gen.randrange(600)])
        _check_draw(pool, actual, reference, budget)
        if index == 99:
            entries = json.loads(json.dumps(entries))
            state = actual.getstate()
            actual = _RecordingRandom(0)
            actual.setstate(state)


def test_budget_and_evidence_filters_precede_both_draws():
    pool = [_legacy(_entry("old", 1)), _entry("math", 2, track="math_tir"),
            _entry("stem", 3, track="stem_logic_long"), _entry("A", 4, recovered=True),
            _entry("A", 5, style=2, direct=True), _entry("B", 6, 3, track="math_tir", verified=True),
            _entry("C", 32, 4, track="stem_logic_long", verified=True), _entry("long", 62, 257)]
    actual = _RecordingRandom(311)
    reference = random.Random(311)
    assert _check_draw(pool[:3], actual, reference, 999) == []
    for budget in [3, 4, 7, 8, 9, 10, 11, 259, 263, 265] * 30:
        selected = _check_draw(pool, actual, reference, budget)
        assert len({_task(row) for row in selected}) == len(selected)
        assert sum(len(row["input_ids"]) for row in selected) <= budget


def test_rare_recovered_row_is_capped_in_both_draws_at_age_256():
    rare = _entry("rare", 31, 257, family="rare", recovered=True)
    rows = [rare] + [_entry(f"ordinary{i}", 287) for i in range(127)]
    actual = _RecordingRandom(207)
    _check_draw(rows, actual, random.Random(207), 518)
    for (pool, probabilities), size in zip(actual.calls, (128, 127), strict=True):
        assert len(pool) == size and pool[0] == rare
        assert probabilities[0] == pytest.approx(4 / size, rel=1e-12)
        assert probabilities[1:] == pytest.approx([(1 - 4 / size) / (size - 1)] * (size - 1), rel=1e-12)


def test_second_cap_uses_count_after_sibling_and_budget_exclusions():
    first = _entry("a:b", 1, 65, family="special", recovered=True)
    rows = [first, _entry("a:b", 1, style=1), _entry("rare", 1, family="rare", recovered=True)]
    rows.extend(_entry(f"short{i}", 1) for i in range(7))
    rows.extend(_entry(f"large{i}", 1, 3) for i in range(118))
    actual = _RecordingRandom(31)
    assert _check_draw(rows, actual, random.Random(31), 71)[0] == first
    assert len(actual.calls[0][0]) == 128
    pool, probabilities = actual.calls[1]
    assert pool == rows[2:10]
    assert probabilities[0] == pytest.approx(4 / 8, rel=1e-12)


@pytest.mark.parametrize("weights", [
    [1.0], [1e-60, 1, 5, 1e60], [1e80] + [1.0] * 4,
    [1e120, 1e90, 1e60] + [1, 2, 3] * 5,
    [1e-120, 1e120, 1e-30] + [1e50, 2e50, 3e50] * 42,
])
def test_extreme_weights_redistribute_remaining_mass_proportionally(weights):
    probabilities = _normalized(replay._capped_weights(weights))
    expected = _probabilities(weights)
    assert probabilities == pytest.approx(expected, rel=1e-12, abs=0)

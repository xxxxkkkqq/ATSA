# SPDX-License-Identifier: Apache-2.0
"""CPU oracle for whole-record sampling, assistance quotas and recoverable planning."""

from dataclasses import replace
from fractions import Fraction
import hashlib
import json
import math
import random

import pytest

from src.skill_replay_step import Sample
from src.skill_sampler import Item, Sampler, Stage


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fixture(rng, lengths, n_sources=3):
    sources = [f"s{i}" for i in range(n_sources)]
    fade = sources[::2]
    items = []
    for key in sources:
        for index in range(rng.randint(8, 20)):
            name = f"{key}/item-{index}"
            size = rng.randint(8, 34)
            base = Sample(key, name, f"family{index % 4}", size, rng.randint(1, 6))
            skill = f"topic{index % 3}"
            if key in fade:
                assisted = replace(base, input_tokens=size + rng.randint(1, 7), assisted=True)
                items.append(Item(base, skill, digest(name), assisted, digest(name + "+")))
            else:
                items.append(Item(base, skill, digest(name)))
    rng.shuffle(items)
    stages = []
    for i, length in enumerate(lengths):
        raw = {key: rng.randint(1, 25) for key in reversed(sources)}
        weights = {key: x / sum(raw.values()) for key, x in raw.items()}
        budgets = {key: rng.randint(6, 17) for key in sources}
        stages.append(Stage(f"step-group-{i}", length, weights, budgets))
    return dict(items=items, stages=stages, seed=rng.randint(0, 100_000), micro_tokens=72,
                fade_sources=fade, length_bounds=(12, 21, 31, 72), percentages=(100, 89, 62, 41, 13, 0))


def phase_order(steps, count):
    if steps == 1:
        return [count - 1]
    if steps < count:
        # Choose the nearest evenly spaced index, preferring the later one on a tie.
        positions = [Fraction(i * (count - 1), steps - 1) for i in range(steps)]
        return [min(range(count), key=lambda j: (abs(r - j), -j)) for r in positions]
    order = []
    for phase in range(count):
        end = math.floor(Fraction((phase + 1) * steps, count))
        order.extend([phase] * (end - len(order)))
    return order


def bucket_reference(items, length_bounds, seed):
    buckets = {}
    for item in items:
        base = item.base
        length = max(base.input_tokens, (item.assisted or base).input_tokens)
        bucket = sum(length > upper for upper in length_bounds)
        key = (base.source, item.skill, base.family, bucket)
        buckets.setdefault(key, []).append(item)
    shares = {}
    for key, records in buckets.items():
        # Product of equal conditional probabilities for skill, family and length.
        shares[key] = Fraction(1)
        for i in range(1, 4):
            choices = {other[i] for other in buckets if other[:i] == key[:i]}
            shares[key] /= len(choices)
        records.sort(key=lambda item: item.base.task_id)
        generator = random.Random(json.dumps([seed, *key], separators=(",", ":")))
        for i in reversed(range(1, len(records))):
            j = generator.randrange(i + 1)
            records[i], records[j] = records[j], records[i]
    return buckets, shares


def reference(items, stages, seed, micro_tokens, fade_sources, length_bounds, percentages):
    """Rescan the history of actual draws to compute each candidate's priority."""
    buckets, shares = bucket_reference(items, length_bounds, seed)
    history = {key: [] for key in stages[0].weights}
    planned = {key: 0 for key in history}
    for stage in stages:
        seen = {}
        for phase in phase_order(stage.steps, len(percentages)):
            percent = percentages[phase]
            batches, digests, balances = [], [], {}
            for source in sorted(history):
                draws = history[source]
                planned[source] += stage.budgets[source]
                candidates = [key for key in buckets if key[0] == source]
                while True:
                    priorities = {}
                    for key in candidates:
                        visits = [(i, count) for i, (past, count) in enumerate(draws, 1) if past == key]
                        exposure = sum(count for _, count in visits)
                        last = visits[-1][0] if visits else 0
                        priorities[key] = exposure / shares[key], last, key
                    choice = min(priorities, key=priorities.get)
                    previous = sum(past == choice for past, _ in draws)
                    ordered = buckets[choice]
                    item = ordered[previous % len(ordered)]
                    record, fingerprint = item.base, item.digest
                    if source in fade_sources:
                        group = phase, source, item.skill
                        n, assisted = seen.get(group, (0, 0))
                        quota = math.floor(Fraction((n + 1) * percent, 100) + Fraction(1, 2))
                        if assisted < quota:
                            record, fingerprint = item.assisted, item.assisted_digest
                        seen[group] = n + 1, quota
                    if not batches or sum(s.input_tokens for s in batches[-1]) + record.input_tokens > micro_tokens:
                        batches.append([])
                    batches[-1].append(record)
                    digests.append(fingerprint)
                    draws.append((choice, record.targets))
                    balances[source] = planned[source] - sum(count for _, count in draws)
                    if balances[source] <= 0:
                        break
            yield stage, phase, percent, tuple(tuple(batch) for batch in batches), tuple(digests), balances


def snapshot(sampler):
    return json.loads(json.dumps(sampler.state_dict(), allow_nan=False))


def check_schedule(config, interruptions):
    sampler = Sampler(**config)
    counts = dict(steps=0, items=0, targets=0, assisted=0, restarts=0)
    for i, expected in enumerate(reference(**config), 1):
        stage, phase, percent, batches, digests, balances = expected
        if i in interruptions:
            previous = snapshot(sampler)
            discarded = sampler.plan()
            assert sampler.step == i - 1 and snapshot(sampler) == previous
            sampler = Sampler(**{**config, "items": list(reversed(config["items"]))})
            sampler.load_state_dict(previous)
            assert sampler.plan() == discarded
            counts["restarts"] += 1
        plan = sampler.plan()
        assert (plan.step, plan.stage, plan.phase, plan.percent) == (i, stage.name, phase, percent)
        assert plan.weights == stage.weights and plan.balances == balances
        assert plan.batches == batches and plan.digests == digests
        assert plan.samples == tuple(sample for batch in batches for sample in batch)
        assert sampler.plan().digest == plan.digest
        counts["steps"] += 1
        counts["items"] += len(plan.samples)
        counts["targets"] += sum(sample.targets for sample in plan.samples)
        counts["assisted"] += sum(sample.assisted for sample in plan.samples)
        sampler.commit(plan)
        assert sampler.step == i
    with pytest.raises(StopIteration):
        sampler.plan()
    return counts


def test_reordered_inventory_and_restarts_across_short_phases():
    config = fixture(random.Random(44), (1, 2, 3, 4, 5, 6, 11), 5)
    check_schedule(config, {1, 2, 4, 5, 7, 11, 14, 16, 17, 32})


def test_sampler_does_not_advance_on_failed_or_stale_update():
    sampler = Sampler(**fixture(random.Random(1), [6]))
    before = snapshot(sampler)
    plan = sampler.plan()

    def fail():
        raise OSError("injected interruption")

    with pytest.raises(OSError):
        sampler.commit(plan, apply=fail)
    with pytest.raises((ValueError, RuntimeError)):
        sampler.commit(plan, apply=lambda: False)
    for invalid in (replace(plan, step=2), replace(plan, batches=()), replace(plan, digest="0" * 64)):
        with pytest.raises(ValueError):
            sampler.commit(invalid, apply=lambda: pytest.fail("accepted a changed plan"))
    assert snapshot(sampler) == before and sampler.plan() == plan
    calls = []
    sampler.commit(plan, apply=lambda: calls.append(1))
    after = snapshot(sampler)
    with pytest.raises(ValueError):
        sampler.commit(plan, apply=lambda: calls.append(2))
    assert calls == [1] and sampler.step == 1 and snapshot(sampler) == after


def test_restore_binds_inventory_masks_and_scheduling_parameters():
    config = fixture(random.Random(22), (1, 8))
    sampler = Sampler(**config)
    sampler.commit(sampler.plan())
    state = snapshot(sampler)
    items = config["items"]
    first = config["stages"][0]
    edited = [replace(items[0], digest=digest("changed mask")), *items[1:]]
    for change in (dict(items=edited), dict(seed=config["seed"] + 1), dict(micro_tokens=75),
                   dict(stages=[replace(first, steps=2), config["stages"][1]]),
                   dict(length_bounds=(20, 31, 72)), dict(percentages=(100, 55, 13, 0))):
        other = Sampler(**{**config, **change})
        with pytest.raises(ValueError):
            other.load_state_dict(state)
        assert other.step == 0
    corrupt = snapshot(sampler)
    corrupt.pop(next(iter(corrupt)))
    with pytest.raises(ValueError):
        sampler.load_state_dict(corrupt)
    assert snapshot(sampler) == state


def test_sampler_validates_input_before_planning():
    config = fixture(random.Random(3), (3, 9))
    items = config["items"]
    missing = [item for item in items if item.base.source != "s0"]
    bare = [Item(item.base, item.skill, item.digest) for item in items]
    for change in (dict(items=[]), dict(items=missing), dict(items=bare),
                   dict(items=items + items[:1]), dict(micro_tokens=1), dict(stages=[])):
        with pytest.raises(ValueError):
            Sampler(**{**config, **change})


def test_unpayable_single_record_budget_stops_the_plan():
    # One mandatory record contains three targets but the step only budgets two.
    item = Item(Sample("s", "id", "f", 5, 3), "a", digest("item"))
    with pytest.raises(ValueError):
        Sampler([item], [Stage("A", 5, {"s": 1.0}, {"s": 2})],
                seed=13, micro_tokens=5, fade_sources=(), percentages=(0,))


def test_seed_changes_only_the_permutation_within_identical_buckets():
    items = [Item(Sample("s", str(i), "f", 8, 3), "topic", digest(str(i))) for i in range(8)]
    config = dict(items=items, stages=[Stage("A", 16, {"s": 1.0}, {"s": 3})],
                  micro_tokens=8, fade_sources=(), length_bounds=(8,), percentages=(100, 89, 62, 41, 13, 0))
    orders = []
    for seed in (0, 71):
        sampler = Sampler(seed=seed, **config)
        current = []
        for _ in range(16):
            plan = sampler.plan()
            current.append(plan.samples[0].task_id)
            sampler.commit(plan)
        assert len(set(current[:8])) == 8 and current[:8] == current[8:]
        orders.append(current)
        check_schedule({**config, "seed": seed}, {1, 8, 9, 16})
    assert orders[0] != orders[1]


def test_excess_prepayment_rolls_back_all_pending_sources():
    items = [Item(Sample(k, str(i), "f", 6, n), "topic", digest(f"{k}{i}"))
             for k in ("a", "b") for i, n in enumerate((1, 4))]
    stage = Stage("A", 8, {"a": 0.5, "b": 0.5}, {"a": 4, "b": 1})
    sampler = Sampler(items, [stage], seed=13, micro_tokens=6, fade_sources=(), percentages=(0,))
    for _ in range(4):
        before = snapshot(sampler)
        try:
            plan = sampler.plan()
        except ValueError:
            assert sampler.step in (2, 3)
            assert snapshot(sampler) == before
            with pytest.raises(ValueError):
                sampler.plan()
            assert snapshot(sampler) == before
            return
        sampler.commit(plan)
    pytest.fail("mandatory draws caused unbounded prepayment")


def test_assisted_variant_must_fit_and_keep_valid_targets():
    base = Sample("a", "task", "family", 6, 2)
    longer = replace(base, input_tokens=7, assisted=True)
    item = Item(base, "skill", digest("base"), longer, digest("assisted"))
    stage = Stage("A", 3, {"a": 1.0}, {"a": 2})
    with pytest.raises(ValueError):
        Sampler([item], [stage], seed=5, micro_tokens=6, fade_sources=("a",), percentages=(100, 0))
    for invalid in (replace(longer, targets=3), replace(longer, task_id="other"), base):
        with pytest.raises(ValueError):
            replace(item, assisted=invalid)
    with pytest.raises(ValueError):
        replace(item, assisted_digest=item.digest)

# SPDX-License-Identifier: Apache-2.0
"""Independent CPU references for source weighting, packed gradients and replay history."""

from collections import Counter
from dataclasses import replace
import json
import math
import random

import pytest
import torch
import torch.nn.functional as F

from src import skill_replay_step as replay
from src.omni_data import _extract_episode_targets


SOURCES = tuple(f"s{i}" for i in range(5))
WINDOWS = (1, 5, 17, 97)
TOL = 1e-11


def source_weights(rng):
    raw = [rng.randint(1, 50) for _ in SOURCES]
    return {key: value / sum(raw) for key, value in zip(SOURCES, raw, strict=True)}


def token_reference(rows, weights, table):
    """Use scalar arithmetic for each active next token, including both tied-weight paths."""
    pairs = {key: [] for key in weights}
    for source, ids, mask in rows:
        for index in range(1, len(ids)):
            if mask[index]:
                pairs[source].append((ids[index - 1], ids[index]))
    grad = [[0.0] * len(row) for row in table]
    metrics = {}
    for key, targets in pairs.items():
        factor = weights[key] / len(targets)
        nll = 0.0
        for previous, target in targets:
            x = table[previous]
            scores = [sum(a * b for a, b in zip(x, row, strict=True)) for row in table]
            maximum = max(scores)
            probabilities = [math.exp(score - maximum) for score in scores]
            total = sum(probabilities)
            nll += maximum - scores[target] + math.log(total)
            for predicted, mass in enumerate(probabilities):
                delta = factor * (mass / total - (predicted == target))
                for k, value in enumerate(x):
                    grad[predicted][k] += delta * value
                    grad[previous][k] += delta * table[predicted][k]
        metrics[key] = dict(targets=len(targets), ce=nll / len(targets),
                            coefficient=weights[key], weighted_ce=factor * nll)
    return metrics, torch.tensor(grad, dtype=torch.float64)


def cpu_head(hidden, labels, weight, *, compute_accuracy):
    assert not compute_accuracy
    return F.cross_entropy(F.linear(hidden, weight), labels), 0


def run_packed(rows, weights, table, batch_size, max_norm):
    samples = [replay.Sample.from_mask(key, str(i), "family", mask)
               for i, (key, _, mask) in enumerate(rows)]
    batches = [samples[i:i + batch_size] for i in range(0, len(samples), batch_size)]
    step = replay.StepLoss(weights, batches)
    assert step.samples == tuple(samples)
    model = torch.tensor(table, dtype=torch.float64, requires_grad=True)
    losses = []
    for batch in batches:
        ids, mask, ends, spans = [], [], [0], []
        for sample in batch:
            key, tokens, active = rows[int(sample.task_id)]
            ids.extend(tokens)
            mask.extend(active)
            ends.append(len(ids))
            if spans and key == spans[-1][0]:
                spans[-1] = key, spans[-1][1] + sum(active)
            else:
                spans.append((key, sum(active)))
        tokens = torch.tensor(ids)
        predictors, labels = _extract_episode_targets(tokens, torch.tensor(mask), ends)
        loss = step.loss(model[tokens[predictors]], labels, model, spans, cpu_head)
        losses.append(loss.item())
        loss.backward()
    metrics = step.finish()
    before = model.grad.clone()
    norm, scale = replay.clip_gradients([model], max_norm)
    return metrics, sum(losses), before, norm, scale, model.grad


def check_random_step(rng):
    weights = source_weights(rng)
    scale = rng.choice([0.05, 1.0, 4.0])
    table = [[rng.uniform(-scale, scale) for _ in range(3)] for _ in range(6)]
    rows = []
    for key in weights:
        for _ in range(rng.randint(1, 3)):
            ids = [rng.randrange(len(table)) for _ in range(rng.randint(2, 16))]
            mask = [False] + [rng.choice([False, True]) for _ in ids[1:]]
            mask[rng.randrange(1, len(mask))] = True
            rows.append((key, ids, mask))
    expected, gradient = token_reference(rows, weights, table)
    mean_loss = sum(row["weighted_ce"] for row in expected.values())
    norm = math.sqrt(sum(x * x for x in gradient.flatten().tolist()))
    limit = rng.choice([0.01, 0.5, 10.0])
    clip = min(1.0, limit / (norm + 1e-6))
    errors = Counter()
    for size in (len(rows), rng.randint(2, len(rows) - 1), 1):
        metrics, loss, grad, length, factor, clipped = run_packed(rows, weights, table, size, limit)
        assert torch.isfinite(grad).all() and torch.isfinite(clipped).all()
        assert all(math.isfinite(x) for x in (loss, length, factor))
        assert set(metrics) == set(expected)
        for key, values in expected.items():
            assert metrics[key]["targets"] == values["targets"]
            for field in ("ce", "coefficient", "weighted_ce"):
                assert math.isfinite(metrics[key][field])
                errors[field] = max(errors[field], abs(metrics[key][field] - values[field]))
        errors["loss"] = max(errors["loss"], abs(loss - mean_loss))
        errors["gradient"] = max(errors["gradient"], (grad - gradient).abs().max().item())
        errors["norm"] = max(errors["norm"], abs(length - norm))
        errors["clip"] = max(errors["clip"], abs(factor - clip))
        errors["clipped"] = max(errors["clipped"], (clipped - gradient * clip).abs().max().item())
        assert all(error <= TOL for error in errors.values()), errors
        rng.shuffle(rows)
    return dict(errors), sum(row["targets"] for row in expected.values()), clip < 1


def test_random_packing_and_accumulated_gradient():
    rng = random.Random(946)
    for _ in range(12):
        check_random_step(rng)


def make_step(rng, step, stage, weights):
    records, metrics, skipped = [], {}, {}
    for key, coefficient in weights.items():
        targets = 0
        for index in rng.sample(range(12), rng.randint(1, 3)):
            failed = int(index % 4 == 0)
            count = 1 + index
            targets += count
            records.append(replay.Sample(key, f"{key}.{index}", str(index % 4), count + 5,
                                         count, failed, failed * 2, bool(step % 3)))
        ce = rng.random() * 2
        metrics[key] = dict(targets=targets, ce=ce, coefficient=coefficient,
                            weighted_ce=coefficient * ce)
        skipped[key] = rng.randrange(3)
    rng.shuffle(records)
    return dict(step=step, stage=stage, weights=weights, samples=records, metrics=metrics,
                lr=rng.uniform(0.001, 0.1), clip=rng.uniform(0.01, 1.0), skipped=skipped)


def window_reference(history):
    """Rescan all samples in the selected interval without retaining counters or cursors."""
    samples = [record for step in history for record in step["samples"]]
    total = sum(record.targets for record in samples)
    sources = {}
    for key in SOURCES:
        rows = [record for record in samples if record.source == key]
        unique = len({row.task_id for row in rows})
        targets = sum(row.targets for row in rows)
        sources[key] = dict(
            planned=sum(step["weights"][key] for step in history),
            coefficient=sum(step["metrics"][key]["coefficient"] for step in history),
            targets=targets, target_share=targets / total,
            input_tokens=sum(row.input_tokens for row in rows), episodes=len(rows),
            unique=unique, families=len({row.family for row in rows}), repeats=len(rows) - unique,
            max_gap=0,  # Every planned source is mandatory at every successful step.
            masked_actions=sum(row.masked_actions for row in rows),
            masked_tokens=sum(row.masked_tokens for row in rows),
            assisted=sum(row.assisted for row in rows),
            skipped=sum(step["skipped"][key] for step in history),
            lr_clip_weight=sum(step["weights"][key] * step["lr"] * step["clip"] for step in history),
        )
    scale = sum(step["lr"] * step["clip"] for step in history)
    for entry in sources.values():
        entry["lr_clip_share"] = entry["lr_clip_weight"] / scale if scale else None
    return dict(start=history[0]["step"], end=history[-1]["step"], steps=len(history), sources=sources)


def check_windows(windows, history):
    assert set(windows) == set(WINDOWS)
    max_error = 0.0
    for width, window in windows.items():
        reference = window_reference(history[-width:])
        for name in ("start", "end", "steps"):
            assert window[name] == reference[name]
        assert set(window["sources"]) == set(SOURCES)
        for key, values in reference["sources"].items():
            actual = window["sources"][key]
            for name, expected in values.items():
                delta = abs(actual[name] - expected)
                assert delta <= TOL, (window["end"], width, key, name, actual[name], expected)
                max_error = max(max_error, delta)
    return max_error


def check_history(rng, lengths, restart_at):
    audit = replay.ReplayAudit(SOURCES, WINDOWS)
    uninterrupted = replay.ReplayAudit(SOURCES, WINDOWS)
    history = []
    max_error = 0.0
    for number, length in enumerate(lengths):
        weights = source_weights(rng)
        for _ in range(length):
            step = make_step(rng, len(history) + 1, f"phase{number}", weights)
            history.append(step)
            windows = audit.commit(**step)
            assert windows == uninterrupted.commit(**step)
            max_error = max(max_error, check_windows(windows, history))
            if len(history) in restart_at:
                state = json.loads(json.dumps(audit.state_dict(), allow_nan=False))
                audit = replay.ReplayAudit.load_state_dict(state)
                assert audit.tails() == uninterrupted.tails()
        max_error = max(max_error, check_windows(audit.tails(), history[-length:]))
    return max_error


def test_windows_across_source_mix_changes_and_restore():
    check_history(random.Random(42), (4, 94, 6), {1, 4, 5, 16, 17, 96, 97, 98})


def test_masks_and_failed_action_boundaries():
    mask = (False, False, False, True, True)
    sample = replay.Sample.from_mask("a", "task", "family", mask, failed_spans=[(1, 3)])
    assert (sample.input_tokens, sample.targets, sample.masked_actions, sample.masked_tokens) == (5, 2, 1, 2)
    for spans in ([(1, 4)], [(1, 3), (2, 3)], [(2, 2)], [(-1, 2)], [(1, 6)]):
        with pytest.raises(ValueError):
            replay.Sample.from_mask("a", "task", "family", mask, failed_spans=spans)
    for invalid in ((), (False,), (False, False), (True, True), (False, 1)):
        with pytest.raises(ValueError):
            replay.Sample.from_mask("a", "task", "family", invalid)


def test_reject_incomplete_or_inconsistent_loss():
    a = replay.Sample("a", "first", "f", 4, 2)
    b = replay.Sample("b", "second", "g", 3, 1)
    weights = {"a": 0.6, "b": 0.4}
    hidden = torch.ones((3, 2), requires_grad=True)
    labels = torch.tensor([0, 1, 1])
    head = torch.eye(2)
    spans = [("a", 2), ("b", 1)]
    for invalid in ([], [[]], [[a]], [[b]], [[a], [replace(b, source="c")]]):
        with pytest.raises(ValueError):
            replay.StepLoss(weights, invalid)
    for amount in (0.0, math.nan, math.inf, -1.0, 0.5):
        with pytest.raises(ValueError):
            replay.StepLoss({"a": amount, "b": 0.4}, [[a, b]])
    for wrong in ([("a", 1), ("b", 2)], list(reversed(spans)), [("a", 3)], [("a", 2)]):
        with pytest.raises(ValueError):
            replay.StepLoss(weights, [[a, b]]).loss(hidden, labels, head, wrong, cpu_head)
    with pytest.raises(ValueError):
        replay.StepLoss(weights, [[a, b]]).loss(hidden, labels[:-1], head, spans, cpu_head)
    with pytest.raises((FloatingPointError, ValueError)):
        step = replay.StepLoss(weights, [[a, b]])
        step.loss(hidden * math.nan, labels, head, spans, cpu_head)
        step.finish()
    step = replay.StepLoss(weights, [[a], [b]])
    step.loss(hidden[:2], labels[:2], head, spans[:1], cpu_head)
    with pytest.raises(ValueError):
        step.finish()
    head.grad = torch.full_like(head, math.inf)
    with pytest.raises((FloatingPointError, ValueError, RuntimeError)):
        replay.clip_gradients([head], 1.0)


def test_failed_commit_is_atomic_and_retry_is_counted_once():
    rng = random.Random(427)
    weights = source_weights(rng)
    audit = replay.ReplayAudit(SOURCES, WINDOWS)
    first = make_step(rng, 1, "A", weights)
    second = make_step(rng, 2, "B", source_weights(rng))
    audit.commit(**first)
    saved = json.dumps(audit.state_dict(), sort_keys=True)

    def fail(*args):
        raise OSError("injected failure")

    with pytest.raises(OSError):
        audit.commit(**second, check=fail)
    assert json.dumps(audit.state_dict(), sort_keys=True) == saved
    with pytest.raises(OSError):
        audit.commit(**second, apply=fail)
    with pytest.raises(ValueError):
        audit.commit(**second, check=lambda _: False, apply=lambda: pytest.fail("applied rejected step"))
    with pytest.raises((RuntimeError, ValueError)):
        audit.commit(**second, apply=lambda: False)
    assert json.dumps(audit.state_dict(), sort_keys=True) == saved
    key = SOURCES[0]
    bad_metrics = []
    for change in (dict(targets=0), dict(ce=math.nan), dict(weighted_ce=1e4), dict(coefficient=0.0)):
        metrics = second["metrics"]
        bad_metrics.append(dict(metrics={**metrics, key: {**metrics[key], **change}}))
    invalid = [dict(step=1), dict(step=3), dict(lr=math.inf), dict(clip=1.1),
               dict(samples=second["samples"][1:]), dict(metrics={}), *bad_metrics]
    for change in invalid:
        with pytest.raises((ValueError, FloatingPointError)):
            audit.commit(**{**second, **change})
        assert json.dumps(audit.state_dict(), sort_keys=True) == saved
    state = json.loads(saved)
    state["payload"]["rows"][0]["samples"][0]["task_id"] += ".changed"
    with pytest.raises(ValueError):
        replay.ReplayAudit.load_state_dict(state)
    state = json.loads(saved)
    state.pop(next(iter(state)))
    with pytest.raises(ValueError):
        replay.ReplayAudit.load_state_dict(state)
    restored = replay.ReplayAudit.load_state_dict(json.loads(saved))
    windows = audit.commit(**second)
    assert windows == restored.commit(**second)
    check_windows(windows, [first, second])
    with pytest.raises(ValueError):
        audit.commit(**second)
    assert audit.state_dict() == restored.state_dict()


def test_a_detached_source_cannot_disappear_from_backward():
    samples = [replay.Sample(key, key, "f", 2, 1) for key in ("a", "b")]
    step = replay.StepLoss({"a": 0.5, "b": 0.5}, [samples])
    table = torch.eye(2, requires_grad=True)

    def faulty_head(hidden, labels, weight, *, compute_accuracy):
        loss, _ = cpu_head(hidden, labels, weight, compute_accuracy=compute_accuracy)
        return (loss.detach() if labels.item() == 0 else loss), 0

    with pytest.raises((RuntimeError, ValueError)):
        step.loss(table, torch.tensor([0, 1]), table, [("a", 1), ("b", 1)], faulty_head)
    with pytest.raises(ValueError):
        step.finish()

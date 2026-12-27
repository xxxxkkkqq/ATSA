# SPDX-License-Identifier: Apache-2.0
"""CPU checkpoint checks with a live optimizer, replay state and an independent event clock."""

from dataclasses import replace
import hashlib
import json
import math
import random
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from src.skill_checkpoint import EvaluationClock, restore_checkpoint, save_checkpoint
from src.skill_replay_step import ReplayAudit, Sample, StepLoss, clip_gradients
from src.skill_sampler import Item, Sampler, Stage


def check_periods(step_limit, time_limit, events, restart):
    clock = EvaluationClock(step_limit, time_limit)
    elapsed = []
    counts = dict(light=0, fade=0, level=0)
    for step, (seconds, fade_end, level_end) in enumerate(events, 1):
        elapsed.append(seconds)
        expected = None
        if len(elapsed) >= step_limit or sum(elapsed) >= time_limit:
            expected = "light"
        if fade_end:
            expected = "fade"
        if level_end:
            expected = "level"
        observed = clock.advance(step, seconds, fade_end=fade_end, level_end=level_end)
        assert observed == expected and clock.step == step
        if step in restart:
            clock = EvaluationClock.load_state_dict(json.loads(json.dumps(clock.state_dict())))
        assert clock.pending == expected
        if expected:
            before = json.dumps(clock.state_dict(), sort_keys=True)
            with pytest.raises(ValueError):
                clock.advance(step + 1, 1.0)
            with pytest.raises(ValueError):
                clock.complete(step - 1, expected, passed=True)
            wrong = "level" if expected == "light" else "light"
            with pytest.raises(ValueError):
                clock.complete(step, wrong, passed=True)
            with pytest.raises(ValueError):
                clock.complete(step, expected, passed=False)
            assert json.dumps(clock.state_dict(), sort_keys=True) == before
            clock.complete(step, expected, passed=True)
            assert clock.pending is None
            with pytest.raises(ValueError):
                clock.complete(step, expected, passed=True)
            elapsed.clear()
            counts[expected] += 1
    return counts


def test_clock_uses_first_boundary_and_requires_matching_pass():
    events = [(1, False, False), (1, False, False), (1, False, False), (7.5, False, False),
              (3.5, False, False), (4, True, False), (9, True, True), (0.25, False, False),
              (0.5, False, True), (10, False, False), (1, True, False)]
    counts = check_periods(3, 7.5, events, set(range(1, len(events) + 1)))
    assert counts == dict(light=3, fade=2, level=2)
    clock = EvaluationClock(2, 10)
    for step, duration in ((2, 1), (1, -1), (1, math.nan), (1, math.inf)):
        with pytest.raises(ValueError):
            clock.advance(step, duration)
        assert clock.step == 0 and clock.pending is None


@pytest.fixture(autouse=True)
def preserve_random_streams():
    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    random.seed(79)
    torch.random.default_generator.manual_seed(41)
    try:
        yield
    finally:
        random.setstate(python_state)
        torch.set_rng_state(torch_state)


def tiny_run(path, seed=17):
    sources = [f"s{i}" for i in range(5)]
    weights = dict.fromkeys(sources, 1 / len(sources))
    stages = [Stage("a", 7, weights, dict.fromkeys(sources, 2)),
              Stage("b", 6, weights, dict.fromkeys(sources, 3))]
    items = []
    for name in sources:
        for index in range(3):
            task = f"{name}_{index}"
            base = Sample(name, task, "family", 4, 1 + index % 2)
            assisted = replace(base, assisted=True, input_tokens=6)
            items.append(Item(base, "skill", hashlib.sha256(task.encode()).hexdigest(),
                              assisted, hashlib.sha256((task + "+").encode()).hexdigest()))
    sampler = Sampler(items, stages, seed=seed, micro_tokens=16, fade_sources=sources[:2],
                      percentages=(100, 58, 0))
    model = torch.nn.Embedding(4, 3, dtype=torch.float64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.7)
    return SimpleNamespace(model=model, optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                           audit=ReplayAudit(sources, (1, 3, 11)), clock=EvaluationClock(3, 7.5),
                           log_path=path, plan_digest=None)


def head(hidden, labels, weight, *, compute_accuracy):
    return F.cross_entropy(F.linear(hidden, weight), labels), 0


def update(run):
    assert run.clock.pending is None
    plan = run.sampler.plan()
    step = StepLoss(plan.weights, plan.batches)
    run.optimizer.zero_grad(set_to_none=True)
    for batch in plan.batches:
        spans = [(s.source, s.targets) for s in batch]
        positions = [int(s.task_id[-1]) for s in batch for _ in range(s.targets)]
        labels = torch.tensor(positions)
        hidden = run.model(labels) + random.random() * torch.randn(len(labels), 3, dtype=torch.float64)
        step.loss(hidden, (labels + 1) % 4, run.model.weight, spans, head).backward()
    _, clip = clip_gradients(run.model.parameters(), 0.8)
    metrics = step.finish()

    def apply():
        run.optimizer.step()
        run.scheduler.step()

    def commit():
        return run.audit.commit(plan.step, plan.stage, plan.weights, plan.samples, metrics,
                                lr=run.optimizer.param_groups[0]["lr"], clip=clip, apply=apply)

    run.sampler.commit(plan, apply=commit)
    run.plan_digest = plan.digest
    run.clock.advance(plan.step, 1.125, fade_end=plan.step == 4, level_end=plan.step in (7, 13))
    row = dict(step=plan.step, plan_digest=plan.digest, metrics=metrics)
    with run.log_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def approve(run):
    if run.clock.pending:
        run.clock.complete(run.clock.step, run.clock.pending, passed=True)


def save(path, run):
    return save_checkpoint(path, **vars(run))


def restore(path, run):
    result = restore_checkpoint(path, model=run.model, optimizer=run.optimizer, scheduler=run.scheduler,
                                sampler=run.sampler, log_path=run.log_path)
    run.audit, run.clock, run.plan_digest = result.audit, result.clock, result.plan_digest
    assert result.step == run.clock.step == run.sampler.step == run.audit.step
    return result


def equal_state(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_state(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        for left, right in zip(a, b, strict=True):
            equal_state(left, right)
    else:
        assert a == b


def test_resume_at_pending_and_completed_boundary_replays_identical_updates(tmp_path):
    root = tmp_path / "states"
    log = tmp_path / "train.jsonl"
    original = tiny_run(log)
    for _ in range(3):
        update(original)
        approve(original)
    update(original)
    assert original.clock.pending == "fade"
    pending = save(root, original)
    offset = log.stat().st_size
    rng = random.getstate(), torch.get_rng_state()
    with pytest.raises(FileExistsError):
        save(root, original)
    approve(original)
    for _ in range(9):
        update(original)
        approve(original)
    expected = log.read_bytes()
    expected_rng = random.getstate(), torch.get_rng_state()

    restarted = tiny_run(log)
    point = restore(root, restarted)
    assert point.path == pending and point.step == 4 and point.log_offset == offset
    assert point.clock.pending == "fade" and not point.skipped
    equal_state(rng, (random.getstate(), torch.get_rng_state()))
    assert log.read_bytes() == expected
    with log.open("r+b") as stream:
        stream.truncate(point.log_offset)
    with pytest.raises(ValueError):
        restarted.clock.complete(4, "fade", passed=False)
    assert restarted.clock.pending == "fade"
    approve(restarted)
    completed = save(root, restarted)
    assert completed != pending
    with pytest.raises(FileExistsError):
        save(root, restarted)
    resumed = tiny_run(log)
    point = restore(root, resumed)
    assert point.path == completed and point.step == 4 and point.clock.pending is None
    for _ in range(9):
        update(resumed)
        approve(resumed)
    assert log.read_bytes() == expected
    for key in ("model", "optimizer", "scheduler", "sampler", "audit", "clock"):
        equal_state(getattr(original, key).state_dict(), getattr(resumed, key).state_dict())
    equal_state(expected_rng, (random.getstate(), torch.get_rng_state()))


def test_failed_write_retry_and_fallback_from_incomplete_snapshots(tmp_path, monkeypatch):
    root = tmp_path / "states"
    log = tmp_path / "steps.jsonl"
    run = tiny_run(log)
    first = update(run)
    complete = save(root, run)
    size = log.stat().st_size
    update(run)
    real_save = torch.save

    def fail(*args, **kwargs):
        real_save(*args, **kwargs)
        raise OSError("injected failure after state write")

    with monkeypatch.context() as fault:
        fault.setattr(torch, "save", fail)
        with pytest.raises(OSError):
            save(root, run)
    assert restore(root, tiny_run(log)).path == complete
    damaged = save(root, run)
    (damaged / "state.pt").write_bytes(b"truncated")
    update(run)
    incomplete = save(root, run)
    (incomplete / "manifest.json").unlink()
    with log.open("ab") as stream:
        stream.write(b"{partial")
    point = restore(root, tiny_run(log))
    assert point.step == 1 and point.path == complete and point.log_offset == size
    assert point.plan_digest == first["plan_digest"]
    assert damaged in point.skipped and incomplete in point.skipped
    assert (damaged / "state.pt").read_bytes() == b"truncated"
    assert not (incomplete / "manifest.json").exists()


def test_reject_incompatible_inventory_and_unbound_log_prefix(tmp_path):
    root = tmp_path / "states"
    log = tmp_path / "steps.jsonl"
    run = tiny_run(log)
    update(run)
    update(run)
    valid = log.read_bytes()
    log.write_bytes(valid[:-1])
    with pytest.raises(ValueError):
        save(root, run)
    log.write_bytes(valid)
    save(root, run)
    with pytest.raises(ValueError):
        restore(root, tiny_run(log, seed=99))
    log.write_bytes(valid.replace(b'"ce"', b'"xx"', 1))
    with pytest.raises(ValueError):
        restore(root, tiny_run(log))
    log.write_bytes(valid[:-1])
    with pytest.raises(ValueError):
        restore(root, tiny_run(log))


def test_reject_invalid_journal_history_and_mismatched_cursor(tmp_path):
    root = tmp_path / "states"
    log = tmp_path / "steps.jsonl"
    run = tiny_run(log)
    first = update(run)
    second = update(run)
    for rows in ([second], [first, first, second], [{"step": 1}, second],
                 [{**first, "plan_digest": "x" * 64}, second], [first, {**second, "plan_digest": first["plan_digest"]}]):
        log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with pytest.raises(ValueError):
            save(root, run)
    run.plan_digest = first["plan_digest"]
    with pytest.raises(ValueError):
        save(root, run)
    run.clock = EvaluationClock(3, 7.5)
    with pytest.raises(ValueError):
        save(root, run)


def test_reject_nonfinite_weights_and_optimizer_tensors(tmp_path):
    root = tmp_path / "states"
    run = tiny_run(tmp_path / "steps.jsonl")
    update(run)
    for tensor in (run.model.weight, run.optimizer.state[run.model.weight]["exp_avg"]):
        with torch.no_grad():
            before = tensor.clone()
            tensor[0, 0] = math.inf
            with pytest.raises((ValueError, FloatingPointError)):
                save(root, run)
            tensor.copy_(before)
    save(root, run)


def test_config_mismatch_and_changed_pending_state_fail_closed(tmp_path):
    root = tmp_path / "states"
    log = tmp_path / "steps.jsonl"
    run = tiny_run(log)
    for _ in range(3):
        update(run)
    assert run.clock.pending == "light"
    pending = save(root, run)
    incompatible = tiny_run(log)
    incompatible.optimizer = torch.optim.SGD(incompatible.model.parameters(), lr=0.01)
    incompatible.scheduler = torch.optim.lr_scheduler.StepLR(incompatible.optimizer, 1)
    weights = incompatible.model.weight.detach().clone()
    with pytest.raises(ValueError):
        restore(root, incompatible)
    assert torch.equal(incompatible.model.weight, weights) and incompatible.sampler.step == 0
    resumed = tiny_run(log)
    restore(root, resumed)
    approve(resumed)
    with torch.no_grad():
        resumed.model.weight[0, 0] += 1.0
    with pytest.raises((FileExistsError, ValueError)):
        save(root, resumed)
    assert restore(root, tiny_run(log)).path == pending


def quantized_run(log, *, populate=False, block_size=256, bf16_stochastic_round=True):
    """Exercise the real CPU wrapper tensors without compiling optimizer kernels."""
    adam = pytest.importorskip("torchao.optim").AdamW8bit
    run = tiny_run(log)
    if populate:
        # Build a matching pending clock, sampler, audit and journal.
        for _ in range(3):
            update(run)
        assert run.clock.pending == "light"
    run.model = torch.nn.Embedding(64, 128, dtype=torch.bfloat16)
    run.optimizer = adam(run.model.parameters(), block_size=block_size,
                         bf16_stochastic_round=bf16_stochastic_round)
    run.scheduler = torch.optim.lr_scheduler.StepLR(run.optimizer, step_size=2)
    if populate:
        weight = run.model.weight
        state = run.optimizer.state[weight]
        state["step"] = torch.tensor(float(run.clock.step))
        for name, signed in (("exp_avg", True), ("exp_avg_sq", False)):
            buffer = run.optimizer._new_buffer(weight, signed)
            assert buffer.codes.numel() == 8192
            buffer.codes.copy_(torch.arange(weight.numel()).reshape_as(weight) % 256)
            buffer.scale.copy_(torch.linspace(0.125, 0.5, buffer.scale.numel()))
            state[name] = buffer
    return run


def test_quantized_moments_resume_and_evaluation_receipt(tmp_path):
    root = tmp_path / "states"
    log = tmp_path / "train.jsonl"
    original = quantized_run(log, populate=True)
    pending = save(root, original)
    restored = quantized_run(log)
    assert restore(root, restored).path == pending
    approve(restored)
    changed = restored.optimizer.state[restored.model.weight]["exp_avg"]
    changed.codes[0, 0] = 1
    with pytest.raises((ValueError, FileExistsError)):
        save(root, restored)
    changed.codes[0, 0] = 0
    completed = save(root, restored)
    assert completed != pending
    resumed = quantized_run(log)
    assert restore(root, resumed).path == completed
    assert resumed.clock.pending is None and resumed.clock.step == 3
    assert torch.equal(resumed.model.weight, original.model.weight)
    expected = original.optimizer.state[original.model.weight]
    observed = resumed.optimizer.state[resumed.model.weight]
    assert torch.equal(observed["step"], expected["step"])
    for name in ("exp_avg", "exp_avg_sq"):
        left, right = expected[name], observed[name]
        assert type(left) is type(right)
        assert (left.signed, left.block_size, left.dtype) == (right.signed, right.block_size, right.dtype)
        for field in ("codes", "scale", "qmap"):
            assert torch.equal(getattr(left, field), getattr(right, field))


@pytest.mark.parametrize("field", ["scale", "qmap"])
def test_reject_nonfinite_quantization_components(tmp_path, field):
    run = quantized_run(tmp_path / "train.jsonl", populate=True)
    state = run.optimizer.state[run.model.weight]["exp_avg_sq"]
    getattr(state, field)[-1] = math.nan
    root = tmp_path / "states"
    with pytest.raises((ValueError, FloatingPointError)):
        save(root, run)
    assert not list(root.glob("step-*"))


@pytest.mark.parametrize("changed", [{"block_size": 128}, {"bf16_stochastic_round": False}])
def test_quantized_optimizer_settings_bound_before_lazy_initialization(tmp_path, changed):
    root = tmp_path / "states"
    log = tmp_path / "train.jsonl"
    original = quantized_run(log, populate=True)
    # Optimizer settings matter even before a parameter first receives a gradient.
    original.optimizer.state.clear()
    save(root, original)
    altered = quantized_run(log, **changed)
    before = altered.model.weight.detach().clone()
    with pytest.raises(ValueError):
        restore(root, altered)
    assert torch.equal(altered.model.weight, before) and altered.sampler.step == 0

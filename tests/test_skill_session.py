# SPDX-License-Identifier: Apache-2.0
"""CPU acceptance tests for the training loop, evaluation barriers and journal repair."""

import errno
import json
import random
import shutil

import pytest
import torch
from torch.nn import functional as F

from src.skill_checkpoint import EvaluationClock
from src.skill_replay_step import ReplayAudit
from src.skill_sampler import Sampler, Stage
from src.skill_session import run_session
from src.skill_training import encode_cpt


DURATIONS = (1, 0.25, 0.25, 0.75, 2, 1, 0.5, 2.5, 1, 1, 1, 2.5, 1, 1, 3, 0.125, 1, 3)
EXPECTED = [(3, "light"), (4, "fade"), (6, "light"), (8, "fade"), (11, "light"), (12, "level"),
            (14, "fade"), (15, "light"), (16, "fade"), (18, "level")]


@pytest.fixture(autouse=True)
def preserve_rng():
    original = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(original)


class Tokenizer:
    def decode(self, ids, *, skip_special_tokens):
        return " ".join(str(i) for i in ids)


def forward(model, batch):
    active = model(batch.ids[batch.predictors])
    return active + torch.randn_like(active) * random.random(), model.weight


def ce(hidden, labels, weight, *, compute_accuracy):
    return F.cross_entropy(hidden @ weight.T, labels), 0


def inputs(events, *, start=0, durations=DURATIONS, fail=None):
    records = {}
    for source in ("a", "b"):
        for index in range(3):
            name = source + str(index)
            ids = [1, index + 2, 6]
            records[source, name] = encode_cpt(Tokenizer(), ids, source=source, task_id=name,
                                               family="simple", skill="doc", split="train", eos_id=6)
    stages = [Stage("first", 12, {"a": 0.3, "b": 0.7}, {"a": 2, "b": 4}),
              Stage("last", 6, {"a": 0.8, "b": 0.2}, {"a": 4, "b": 2})]
    sampler = Sampler([r.item for r in records.values()], stages, seed=103, micro_tokens=6,
                      fade_sources=(), percentages=(100, 50, 0))
    random.seed(19)
    torch.random.default_generator.manual_seed(201)
    engine = torch.nn.Embedding(7, 3, dtype=torch.float64)
    optimizer = torch.optim.AdamW(engine.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 4, gamma=0.7)
    timestamps = iter(value for i, seconds in enumerate(durations[start:])
                      for value in (10 * i, 10 * i + seconds))

    def evaluate(model, step, kind):
        assert not model.training and torch.is_inference_mode_enabled()
        events.append((step, kind))
        # Evaluation consumes both streams. Training must resume at the saved positions.
        random.random()
        torch.rand(2)
        return {"passed": step != fail, "metrics": {"score": 1}}

    return dict(engine=engine, optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                audit=ReplayAudit(("a", "b"), (1, 5)), records=records, clock=EvaluationClock(3, 3),
                check=lambda _: True, evaluate=evaluate, config={"test": 1}, max_norm=0.5,
                save_every=5, forward_fn=forward, ce_fn=ce, now=lambda: next(timestamps))


def assert_same_training(left, right):
    assert torch.equal(left["engine"].weight, right["engine"].weight)
    assert left["scheduler"].state_dict() == right["scheduler"].state_dict()
    assert left["sampler"].state_dict() == right["sampler"].state_dict()
    left_state = left["optimizer"].state_dict()
    right_state = right["optimizer"].state_dict()
    assert left_state["param_groups"] == right_state["param_groups"]
    for key, state in left_state["state"].items():
        for name, value in state.items():
            assert torch.equal(value, right_state["state"][key][name])


def test_restart_reconciles_log_tail_and_matches_continuous_run(tmp_path):
    full, split = tmp_path / "full", tmp_path / "split"
    events = []
    continuous = inputs(events)
    expected = run_session(full, **continuous)
    assert events == EXPECTED
    events = []
    first = run_session(split, **inputs(events), until_step=7)
    assert first["step"] == 7 and events == EXPECTED[:3]
    damaged = b'{"step":8}\n{"partial"'
    with (split / "metrics.jsonl").open("ab") as log:
        log.write(damaged)
    restarted = inputs(events, start=7)
    result = run_session(split, **restarted, resume=True)
    assert events == EXPECTED and result["step"] == 18
    assert result["tail"].read_bytes() == damaged
    assert result["clock"].state_dict() == expected["clock"].state_dict()
    assert result["audit"].state_dict() == expected["audit"].state_dict()
    assert_same_training(continuous, restarted)
    expected_log = (full / "metrics.jsonl").read_bytes()
    assert (split / "metrics.jsonl").read_bytes() == expected_log
    assert [json.loads(line)["step"] for line in expected_log.splitlines()] == list(range(1, 19))
    repeated = run_session(split, **inputs(events, start=18), resume=True)
    assert repeated["step"] == 18 and events == EXPECTED
    assert (split / "metrics.jsonl").read_bytes() == expected_log


def test_failed_evaluation_retries_same_checkpoint_before_next_update(tmp_path):
    root = tmp_path / "run"
    events = []
    with pytest.raises(ValueError):
        run_session(root, **inputs(events, fail=4))
    assert events == EXPECTED[:2]
    log = root / "metrics.jsonl"
    before = log.read_bytes()
    assert len(before.splitlines()) == 4
    retry = run_session(root, **inputs(events, start=4), resume=True, until_step=4)
    assert events == [*EXPECTED[:2], (4, "fade")]
    assert retry["clock"].pending is None and retry["clock"].last_passed == 4
    assert log.read_bytes() == before
    run_session(root, **inputs(events, start=4), resume=True, until_step=6)
    assert events[-1] == (6, "light") and len(events) == 4


def test_reject_mismatched_protocol_before_touching_journal(tmp_path):
    root = tmp_path / "run"
    run_session(root, **inputs([]), until_step=2)
    log = root / "metrics.jsonl"
    before = log.read_bytes()
    for key, value in (("config", {"test": 2}), ("clock", EvaluationClock(4, 3)),
                       ("audit", ReplayAudit(("a", "b"), (1, 7))), ("max_norm", 0.9)):
        options = inputs([], start=2)
        options[key] = value
        with pytest.raises(ValueError):
            run_session(root, **options, resume=True)
        assert log.read_bytes() == before and options["sampler"].step == 0


def test_mismatched_or_empty_evaluation_receipt_prevents_progress(tmp_path):
    root = tmp_path / "run"
    run_session(root, **inputs([]), until_step=3)
    evidence = root / "evaluations.jsonl"
    receipt = json.loads(evidence.read_text())
    for field, value in (("kind", "level"), ("metrics", {}), ("checkpoint", "absent")):
        evidence.write_text(json.dumps(dict(receipt, **{field: value})) + chr(10))
        attempts = []
        with pytest.raises(ValueError):
            run_session(root, **inputs(attempts, start=3), resume=True, until_step=4)
        assert not attempts and len((root / "metrics.jsonl").read_bytes().splitlines()) == 3


def checkpoint_steps(root):
    return sorted(int(path.name.split("-")[1]) for path in (root / "checkpoints").glob("step-*"))


def test_retention_is_bound_to_a_new_run(tmp_path):
    root = tmp_path / "all"
    for count in (True, 1, 2.5):
        with pytest.raises(ValueError):
            run_session(root, **inputs([]), keep_steps=count)
    assert not root.exists()
    run_session(root, **inputs([]), until_step=6)
    assert checkpoint_steps(root) == [3, 3, 4, 4, 5, 6, 6]
    with pytest.raises(ValueError):
        run_session(root, **inputs([], start=6), resume=True, keep_steps=2)
    bounded = tmp_path / "bounded"
    run_session(bounded, **inputs([]), until_step=6, keep_steps=2)
    for count in (None, 3):
        with pytest.raises(ValueError):
            run_session(bounded, **inputs([], start=6), resume=True, keep_steps=count)
    assert checkpoint_steps(bounded) == [4, 4, 5, 6, 6]


def test_rotation_retains_distinct_steps_and_two_passed_pairs(tmp_path):
    root = tmp_path / "bounded"
    control = inputs([])
    run_session(tmp_path / "control", **control)
    events = []
    passed = []
    for step in range(1, 19):
        options = inputs(events, start=step - 1)
        options["save_every"] = 1
        run_session(root, **options, keep_steps=2, resume=step > 1, until_step=step)
        if step in dict(EXPECTED):
            passed.append(step)
        recent = set(range(max(1, step - 1), step + 1)) | set(passed[-2:])
        assert checkpoint_steps(root) == sorted([*recent, *passed[-2:]])
    assert events == EXPECTED
    assert_same_training(control, options)


def test_pending_save_survives_rejection_and_insufficient_space(tmp_path, monkeypatch):
    root = tmp_path / "retry"
    events = []
    with pytest.raises(ValueError, match="unsuccessful evaluation"):
        run_session(root, **inputs(events, fail=11), keep_steps=2)
    assert checkpoint_steps(root) == [6, 6, 8, 8, 10, 11]
    before = (root / "metrics.jsonl").read_bytes()
    with monkeypatch.context() as fault:
        full = shutil.disk_usage(root)._replace(free=0)
        fault.setattr(shutil, "disk_usage", lambda _: full)
        with pytest.raises(OSError) as error:
            run_session(root, **inputs(events, start=11), keep_steps=2, resume=True)
        assert error.value.errno == errno.ENOSPC
    assert checkpoint_steps(root) == [6, 6, 8, 8, 10, 11]
    assert (root / "metrics.jsonl").read_bytes() == before
    run_session(root, **inputs(events, start=11), resume=True, until_step=11, keep_steps=2)
    assert checkpoint_steps(root) == [8, 8, 10, 11, 11]
    assert events[-3:] == [(11, "light")] * 3


def test_rotation_does_not_claim_unrelated_files_or_damaged_state(tmp_path):
    root = tmp_path / "run"
    other = run_session(tmp_path / "other", **inputs([]), until_step=2, keep_steps=2)
    first = run_session(root, **inputs([]), until_step=1, keep_steps=2)["checkpoint"]
    second = run_session(root, **inputs([], start=1), until_step=2, resume=True,
                         keep_steps=2)["checkpoint"]
    (first / "state.pt").write_bytes(b"damaged")
    (second / "note").write_bytes(b"keep")
    foreign = shutil.copytree(other["checkpoint"], first.parent / other["checkpoint"].name)
    link = first.parent / "step-foreign"
    link.symlink_to(other["checkpoint"], target_is_directory=True)
    run_session(root, **inputs([], start=2), resume=True, keep_steps=2)
    assert (first / "state.pt").read_bytes() == b"damaged"
    assert (second / "note").read_bytes() == b"keep"
    assert link.is_symlink() and (link / "state.pt").read_bytes() == (foreign / "state.pt").read_bytes()


def test_corrupt_last_pair_replays_from_an_earlier_step(tmp_path):
    continuous = inputs([])
    run_session(tmp_path / "control", **continuous)
    root = tmp_path / "bounded"
    run_session(root, **inputs([]), until_step=11, keep_steps=2)
    for path in (root / "checkpoints").glob("step-000000000011-*"):
        (path / "state.pt").write_bytes(b"truncated")
    events = []
    options = inputs(events, start=10)
    result = run_session(root, **options, resume=True, keep_steps=2)
    assert len(result["skipped"]) == 2
    assert all((path / "state.pt").read_bytes() == b"truncated" for path in result["skipped"])
    assert events == EXPECTED[4:]
    assert_same_training(continuous, options)

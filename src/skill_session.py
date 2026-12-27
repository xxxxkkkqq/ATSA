# SPDX-License-Identifier: Apache-2.0

"""Single-writer training loop with durable evaluation gates and log recovery."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

import torch

from src.core.ce_loss import sharded_tied_ce_loss
from src.skill_checkpoint import _binding, _directory, _name_for, restore_checkpoint, save_checkpoint
from src.skill_replay_step import _count, _digest, _number
from src.skill_training import forward_packed, train_step


def _write(path, row, mode="ab"):
    line = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with path.open(mode) as handle:
        handle.write((line + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())


def _reconcile(path, offset):
    """Back up a speculative suffix durably before removing it from the live log."""
    if path.stat().st_size == offset:
        return None
    with path.open("r+b") as handle:
        handle.seek(offset)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".tail-",
                                         delete=False) as backup:
            shutil.copyfileobj(handle, backup)
            backup.flush()
            os.fsync(backup.fileno())
        with _directory(path.parent) as parent:
            os.fsync(parent)
        handle.truncate(offset)
        os.fsync(handle.fileno())
        return Path(backup.name)


def _json_snapshot(value):
    # Numeric window widths become strings in JSON. Hash their on-disk form so
    # sorting keys after a restart cannot invalidate a legitimate receipt.
    return json.loads(json.dumps(value, allow_nan=False))


def _receipt(path, row):
    _write(path, dict(row, sha256=_digest(row)))


def _check_receipts(path, clock, identity, metrics):
    # The pending checkpoint commits the exact training prefix. Ignore attempts
    # from abandoned branches when matching receipts to the restored history.
    expected = set()
    checksum = hashlib.sha256()
    with metrics.open("rb") as handle:
        for _ in range(clock.last_passed):
            line = handle.readline()
            checksum.update(line)
            row = json.loads(line)
            if row["pending"]:
                expected.add((row["step"], row["pending"], row["plan_digest"], checksum.hexdigest()))
    if clock.last_passed and not any(item[0] == clock.last_passed for item in expected):
        raise ValueError("Last passed step has no scheduled evaluation")

    offset = 0
    with path.open("rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                break
            receipt = json.loads(line)
            digest = receipt.pop("sha256", None)
            if digest != _digest(receipt) or receipt["protocol"] != identity:
                raise ValueError("Changed evaluation receipt or protocol")
            if receipt["passed"] is True:
                meta = receipt["manifest"]
                kind = meta["clock"]["payload"]["pending"]
                if (not isinstance(receipt.get("metrics"), dict) or not receipt["metrics"]
                        or _name_for(meta) != receipt["checkpoint"]
                        or meta["step"] != receipt["step"] or kind != receipt["kind"]):
                    raise ValueError("Invalid evaluation evidence or pending checkpoint")
                expected.discard((meta["step"], kind, meta["plan_digest"], meta["log_sha256"]))
            offset += len(line)
    if expected:
        raise ValueError("Missing evidence for a passed evaluation")
    _reconcile(path, offset)


def _evaluate(engine, evaluate, clock, path, identity, checkpoint, include_cuda):
    kind = clock.pending
    before = random.getstate()
    modes = [(module, module.training) for module in engine.modules()]
    meta = json.loads((checkpoint / "manifest.json").read_bytes())
    if (_name_for(meta) != checkpoint.name or meta["clock"] != clock.state_dict()
            or meta["step"] != clock.step):
        raise ValueError("Evaluation checkpoint does not match its pending clock")
    record = dict(protocol=identity, step=clock.step, kind=kind, checkpoint=checkpoint.name,
                  manifest=meta)
    try:
        with torch.random.fork_rng(devices=None if include_cuda else []), torch.inference_mode():
            engine.eval()
            result = evaluate(engine, clock.step, kind)
        if (not isinstance(result, dict) or type(result.get("passed")) is not bool
                or not isinstance(result.get("metrics"), dict) or not result["metrics"]):
            raise ValueError("Evaluation requires metrics and an explicit pass decision")
        evidence = _json_snapshot(result["metrics"])
    except Exception as exc:
        _receipt(path, dict(record, passed=False, error=type(exc).__name__))
        raise
    finally:
        random.setstate(before)
        for module, mode in modes:
            module.training = mode
    _receipt(path, dict(record, passed=result["passed"], metrics=evidence))
    clock.complete(clock.step, kind, passed=result["passed"])


def _runtime(include_cuda):
    settings = dict(torch=str(torch.__version__), threads=torch.get_num_threads(),
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                    workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    if include_cuda:
        matmul = torch.backends.cuda.matmul
        cudnn = torch.backends.cudnn
        settings.update(cuda=torch.version.cuda, visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
                        matmul=matmul.fp32_precision, cudnn=cudnn.fp32_precision,
                        bf16_reduction=matmul.allow_bf16_reduced_precision_reduction,
                        cudnn_deterministic=cudnn.deterministic, benchmark=cudnn.benchmark,
                        tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"))
    return settings


def _protocol(config, sampler, audit, clock, engine, optimizer, scheduler, max_norm,
              save_every, include_cuda):
    if not isinstance(config, dict) or not config:
        raise ValueError("An explicit nonempty session configuration is required")
    if sampler.step or audit.step or clock.step or clock.pending:
        raise ValueError("Start a session with fresh training cursors")
    if not _number(max_norm) or type(include_cuda) is not bool:
        raise ValueError("Invalid session settings")
    if include_cuda and not torch.cuda.is_available():
        raise ValueError("CUDA RNG checkpointing requires an available device")
    if not include_cuda and any(param.is_cuda for param in engine.parameters()):
        raise ValueError("CUDA training requires CUDA RNG checkpointing")
    return dict(version=1, config=_json_snapshot(config),
                sampler=sampler.state_dict()["payload"]["identity"],
                audit=audit.state_dict(), clock=clock.state_dict(), max_norm=max_norm,
                save_every=_count(save_every, 1), include_cuda=include_cuda,
                runtime=_runtime(include_cuda), binding=_binding(engine, optimizer, scheduler))


def run_session(directory, *, engine, optimizer, scheduler, sampler, audit, records, clock,
                check, evaluate, config, max_norm, save_every, resume=False, until_step=None,
                include_cuda=False, forward_fn=forward_packed, ce_fn=sharded_tied_ce_loss,
                now=time.monotonic):
    """Run up to an absolute step, using freshly constructed objects on restart.

    The caller records data, parent, code, optimizer, scheduler and evaluation
    identities in config. check(reports) gates each update. evaluate(engine,
    step, kind) must return a boolean 'passed' and a nonempty 'metrics' dict.
    A failed or interrupted evaluation remains pending on disk. After any
    exception discard the live objects and restore from a complete checkpoint.
    """
    if not callable(check) or not callable(evaluate) or type(resume) is not bool:
        raise ValueError("Window and evaluation gates are required")
    protocol = _protocol(config, sampler, audit, clock, engine, optimizer, scheduler,
                         max_norm, save_every, include_cuda)
    identity = _digest(protocol)
    end = sampler._ends[-1] if until_step is None else _count(until_step, 1)
    if end > sampler._ends[-1]:
        raise ValueError("Requested step exceeds the schedule")
    root = Path(directory)
    protocol_path = root / "protocol.json"
    metrics = root / "metrics.jsonl"
    evaluations = root / "evaluations.jsonl"
    checkpoints = root / "checkpoints"
    state = dict(model=engine, optimizer=optimizer, scheduler=scheduler, sampler=sampler,
                 log_path=metrics, include_cuda=include_cuda)
    if not resume:
        root.mkdir(parents=True, exist_ok=True)
    with _directory(root) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint, skipped, tail = None, (), None
        if resume:
            if _digest(json.loads(protocol_path.read_bytes())) != identity:
                raise ValueError("Session configuration changed")
            with metrics.open("rb") as handle:
                if json.loads(handle.readline())["protocol"] != identity:
                    raise ValueError("Session does not match the training log")
            restored = restore_checkpoint(checkpoints, **state)
            audit, clock, checkpoint = restored.audit, restored.clock, restored.path
            plan_digest, skipped = restored.plan_digest, restored.skipped
            if clock.step > end:
                raise ValueError("Requested step precedes the checkpoint")
            _check_receipts(evaluations, clock, identity, metrics)
            tail = _reconcile(metrics, restored.log_offset)
            if skipped:
                # A checkpoint with a damaged log prefix may still have intact
                # tensor files. Preserve it outside the publication namespace.
                archive = Path(tempfile.mkdtemp(prefix="skipped-", dir=checkpoints))
                skipped = tuple(path.rename(archive / path.name) for path in skipped)
                with _directory(archive) as archive_fd, _directory(checkpoints) as parent:
                    os.fsync(archive_fd)
                    os.fsync(parent)
        else:
            if any(path.exists() for path in (protocol_path, metrics, evaluations, checkpoints)):
                raise FileExistsError("Use a fresh directory or resume an existing session")
            _write(protocol_path, protocol, mode="xb")
            evaluations.touch(exist_ok=False)
            metrics.touch(exist_ok=False)
            os.fsync(fd)

        while clock.pending or clock.step < end:
            if clock.pending:
                _evaluate(engine, evaluate, clock, evaluations, identity, checkpoint, include_cuda)
                if _runtime(include_cuda) != protocol["runtime"]:
                    raise ValueError("Evaluation changed the training runtime settings")
                checkpoint = save_checkpoint(checkpoints, **state, audit=audit, clock=clock,
                                             plan_digest=plan_digest)
                continue

            start = now()
            plan = sampler.plan()
            row = train_step(engine, optimizer, sampler, audit, records, max_norm=max_norm,
                             check=check, forward_fn=forward_fn, ce_fn=ce_fn)
            if scheduler is not None:
                scheduler.step()
            seconds = now() - start
            step, plan_digest = row["step"], row["plan_digest"]
            level_end = step in sampler._ends
            fade_end = not level_end and plan.phase != sampler._location(step)[1]
            clock.advance(step, seconds, fade_end=fade_end, level_end=level_end)
            row.update(protocol=identity, seconds=seconds, pending=clock.pending,
                       samples=[(s.source, s.task_id, s.assisted) for s in plan.samples])
            _write(metrics, row)
            if clock.pending or step == end or step % save_every == 0:
                checkpoint = save_checkpoint(checkpoints, **state, audit=audit, clock=clock,
                                             plan_digest=plan_digest)
        return dict(step=clock.step, audit=audit, clock=clock, checkpoint=checkpoint,
                    skipped=skipped, tail=tail)

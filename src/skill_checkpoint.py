# SPDX-License-Identifier: Apache-2.0

"""Single-writer training checkpoints and a resumable, update-based evaluation gate."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
import fcntl
import hashlib
import json
import math
import pickle
import re
import os
from pathlib import Path
import random
import shutil
import stat
import tempfile

import torch

if __package__:
    from .skill_replay_step import ReplayAudit, _count, _digest, _number
else:
    from skill_replay_step import ReplayAudit, _count, _digest, _number


class EvaluationClock:
    """Count successful updates and active training seconds since the last passed check."""

    def __init__(self, every_steps, every_seconds):
        self.every_steps = _count(every_steps, 1)
        if not _number(every_seconds):
            raise ValueError("Expected a positive evaluation interval")
        self.every_seconds = every_seconds
        self.step = self.last_passed = 0
        self.pending = None
        self._elapsed = Decimal(0)

    def _due(self):
        return (self.step - self.last_passed >= self.every_steps
                or self._elapsed >= Decimal(str(self.every_seconds)))

    def advance(self, step, seconds, *, fade_end=False, level_end=False):
        if self.pending or _count(step, 1) != self.step + 1:
            raise ValueError("Unfinished evaluation or nonconsecutive update")
        if type(fade_end) is not bool or type(level_end) is not bool:
            raise ValueError("Expected boolean boundary flags")
        self._elapsed += Decimal(str(_number(seconds)))
        self.step = step
        if level_end:
            self.pending = "level"
        elif fade_end:
            self.pending = "fade"
        elif self._due():
            self.pending = "light"
        return self.pending

    def complete(self, step, kind, *, passed):
        if (not self.pending or self.pending != kind or self.step != _count(step, 1)
                or passed is not True):
            raise ValueError("Missing, stale or unsuccessful evaluation")
        self.last_passed = step
        self._elapsed = Decimal(0)
        self.pending = None

    def state_dict(self):
        payload = dict(every_steps=self.every_steps, every_seconds=self.every_seconds,
                       step=self.step, last_passed=self.last_passed, elapsed=str(self._elapsed),
                       pending=self.pending)
        return dict(payload=payload, sha256=_digest(payload))

    @classmethod
    def load_state_dict(cls, state):
        try:
            data = state["payload"]
            if _digest(data) != state["sha256"]:
                raise ValueError("Corrupt evaluation clock")
            clock = cls(data["every_steps"], data["every_seconds"])
            clock.step = _count(data["step"])
            clock.last_passed = _count(data["last_passed"])
            clock.pending = data["pending"]
            clock._elapsed = Decimal(data["elapsed"])
            if (clock.pending not in (None, "light", "fade", "level")
                    or not clock._elapsed.is_finite() or clock._elapsed < 0
                    or not 0 <= clock.step - clock.last_passed <= clock.every_steps
                    or (clock.step == clock.last_passed and (clock.pending or clock._elapsed))
                    or (clock.pending is None and clock._due())
                    or (clock.pending == "light" and not clock._due())):
                raise ValueError("Inconsistent evaluation boundaries")
            return clock
        except (KeyError, TypeError, ArithmeticError) as exc:
            raise ValueError("Malformed evaluation clock") from exc


@dataclass(frozen=True)
class Restored:
    step: int
    path: Path
    audit: ReplayAudit
    clock: EvaluationClock
    plan_digest: str
    log_offset: int
    skipped: tuple[Path, ...]


@contextmanager
def _directory(path, *, lock=False):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if lock:
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def _log_prefix(path, step, digest, offset=None):
    checksum = hashlib.sha256()
    previous = 0
    with open(path, "rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                raise ValueError("Incomplete log line")
            row = json.loads(line)
            current = _count(row["step"], 1)
            if not isinstance(row.get("plan_digest"), str) or not re.fullmatch("[0-9a-f]{64}", row["plan_digest"]):
                raise ValueError("Invalid plan digest in training log")
            if current != previous + 1:
                raise ValueError("Repeated or skipped log entry")
            previous = current
            checksum.update(line)
            if offset is not None and handle.tell() >= offset:
                break
        size = handle.tell()
        if offset is None:
            os.fsync(handle.fileno())
    if (previous != step or row["plan_digest"] != digest
            or (offset is not None and size != offset)):
        raise ValueError("Log boundary does not match the committed plan")
    return size, checksum.hexdigest()


def _check_plan(sampler, audit_state, digest):
    # Reconstruct only the final plan. Cross-check variant metadata and the ordered
    # token/mask digests against the audit, independently of the log entry.
    row = audit_state["payload"]["rows"][-1]
    stage, _ = sampler._location(sampler.step - 1)
    if stage.name != row["stage"] or stage.weights != row["weights"]:
        raise ValueError("Audit and sampler stages disagree")
    chosen = {(s["source"], s["task_id"]) for s in row["samples"]}
    lookup = {}
    for bucket in sampler._buckets.values():
        for item in bucket:
            key = (item.base.source, item.base.task_id)
            if key in chosen:
                lookup[key] = item
    identities = []
    for sample in row["samples"]:
        key = sample["source"], sample["task_id"]
        if key not in lookup:
            raise ValueError("Unknown audited task")
        item = lookup[key]
        variant = item.assisted if sample["assisted"] else item.base
        if variant is None or vars(variant) != sample:
            raise ValueError("Audited sample differs from the reserved variant")
        identities.append((*key, item.assisted_digest if sample["assisted"] else item.digest))
    if digest != _digest([sampler._identity, sampler.step, identities, dict(sampler._balances)]):
        raise ValueError("Plan digest does not match the committed samples")


def _binding(model, optimizer, scheduler):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    classes = [f"{type(obj).__module__}.{type(obj).__qualname__}" for obj in (model, optimizer, scheduler)]
    if getattr(scheduler, "optimizer", optimizer) is not optimizer:
        raise ValueError("Scheduler belongs to another optimizer")
    # These TorchAO options affect future updates but are absent from state_dict().
    # Preserve the original binding for optimizers with no external options.
    options = {key: getattr(optimizer, key)
               for key in ("bf16_stochastic_round", "block_size", "is_adamw")
               if hasattr(optimizer, key)}
    if options:
        return classes, groups, options
    return classes, groups


def _state_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _owned(path, session):
    # A different run may have exactly the same model, config and metric prefix.
    # Check the run-specific binding before following or moving any candidate.
    try:
        if not stat.S_ISDIR(path.lstat().st_mode):
            return False
        for name in ("manifest.json", "state.pt"):
            if not stat.S_ISREG((path / name).lstat().st_mode):
                return False
        meta = json.loads((path / "manifest.json").read_bytes())
        return meta["session"] == session and _name_for(meta) == path.name
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _candidates(root, session=None):
    paths = root.glob("step-*")
    if session is None:
        return sorted((path for path in paths if path.is_dir()), reverse=True)
    return sorted((path for path in paths if _owned(path, session)), reverse=True)


def _name_for(metadata):
    revision = int(metadata["clock"]["payload"]["pending"] is None)
    return f"step-{metadata['step']:012d}-{revision}-{_digest(metadata)}"


def _read(path):
    meta = json.loads((path / "manifest.json").read_bytes())
    if meta["version"] != 1 or _name_for(meta) != path.name:
        raise ValueError("Invalid checkpoint manifest")
    clock = EvaluationClock.load_state_dict(meta["clock"])
    binary = path / "state.pt"
    if (clock.step != _count(meta["step"], 1) or binary.stat().st_size != meta["bytes"]
            or _state_hash(binary) != meta["sha256"]):
        raise ValueError("Damaged checkpoint")
    return meta, clock


def _isolated(path):
    if {file.name for file in path.iterdir()} != {"state.pt", "manifest.json"}:
        return False
    return all((path / name).lstat().st_nlink == 1 for name in ("state.pt", "manifest.json"))


def _retained_steps(clocks, keep_steps):
    steps, passed = set(), set()
    for clock in clocks:
        steps.add(clock.step)
        if clock.step == clock.last_passed:
            passed.add(clock.step)
    return set(sorted(steps, reverse=True)[:keep_steps]) | set(sorted(passed, reverse=True)[:2])


def _rotate(root, current, log_path, session, keep_steps):
    """Retire only intact, owned publications on the current log branch."""
    _count(keep_steps, 2)
    if not isinstance(session, str) or not re.fullmatch("[0-9a-f]{64}", session) or root.is_symlink():
        raise ValueError("Rotation requires a dedicated session and checkpoint directory")
    with _directory(root, lock=True) as root_fd:
        valid = {}
        for path in _candidates(root, session):
            try:
                meta, clock = _read(path)
                _, checksum = _log_prefix(log_path, clock.step, meta["plan_digest"],
                                          _count(meta["log_offset"], 1))
                if checksum == meta["log_sha256"]:
                    valid[path] = clock
            except (OSError, ValueError, TypeError, KeyError):
                continue
        if current not in valid:
            raise ValueError("Newest checkpoint failed verification before rotation")
        keep = _retained_steps(valid.values(), keep_steps)
        for path, clock in valid.items():
            if clock.step in keep or path == current:
                continue
            if not _owned(path, session) or not _isolated(path):
                continue
            # Never recursively remove an unknown file. Unlink the large binary
            # first so even an interrupted retirement leaves little disk usage.
            with _directory(path) as fd:
                (path / "state.pt").unlink()
                (path / "manifest.json").unlink()
                os.fsync(fd)
            path.rmdir()
            os.fsync(root_fd)


def _wrapper_state(tensor):
    # Compare stored quantized values and metadata without dequantizing. Tensor
    # wrappers may not implement torch.equal, reshape or split themselves.
    names, metadata = tensor.__tensor_flatten__()
    return (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, metadata,
            {name: getattr(tensor, name) for name in names})


def _same_state(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        if hasattr(left, "__tensor_flatten__"):
            return _same_state(_wrapper_state(left), _wrapper_state(right))
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_state(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_same_state(a, b) for a, b in zip(left, right))
    return left == right


def _check_finite(value):
    if isinstance(value, torch.Tensor) and hasattr(value, "__tensor_flatten__"):
        _check_finite(_wrapper_state(value))
    elif isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex()):
        for chunk in value.reshape(-1).split(1 << 20):
            if not bool(torch.isfinite(chunk).all()):
                raise ValueError("Non-finite model or optimizer tensor")
    elif isinstance(value, dict):
        for item in value.values():
            _check_finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_finite(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite model or optimizer scalar")


def _load_binary(binary, include_cuda):
    state = torch.load(binary, weights_only=True, map_location="cpu", mmap=True)
    _check_finite(state["model"])
    _check_finite(state["optimizer"])
    random.Random().setstate(state["python_rng"])
    torch.Generator().set_state(state["cpu_rng"])
    cuda_rng = state["cuda_rng"]
    if (cuda_rng is not None) != include_cuda:
        raise ValueError("Changed CUDA RNG configuration")
    if include_cuda:
        if not cuda_rng or len(cuda_rng) != torch.cuda.device_count():
            raise ValueError("Missing or changed CUDA device count")
        for index, rng in enumerate(cuda_rng):
            if not isinstance(rng, torch.Tensor) or rng.dtype != torch.uint8 or rng.ndim != 1:
                raise ValueError("Invalid CUDA RNG state")
            torch.Generator(device=f"cuda:{index}").set_state(rng)
    return state


def _check_publication(root, meta, state):
    matched_pending = False
    for path in _candidates(root, meta.get("session")):
        if path.name < f"step-{meta['step']:012d}-":
            break
        try:
            previous, clock = _read(path)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        # The only valid second publication at an update is the evaluation receipt.
        if previous["step"] == meta["step"] and clock.pending:
            clock.complete(clock.step, clock.pending, passed=True)
            # torch.save byte layout can change after load_state_dict. Compare
            # every logical value, keeping two independent files for rollback.
            expected = dict(previous, clock=clock.state_dict(), nonce=meta["nonce"],
                            sha256=meta["sha256"], bytes=meta["bytes"])
            if expected == meta:
                original = torch.load(path / "state.pt", weights_only=True, map_location="cpu", mmap=True)
                if _same_state(original, state):
                    matched_pending = True
                    continue
        raise FileExistsError(f"Conflicting checkpoint at {path.name}")
    if "session" in meta and meta["clock"]["payload"]["last_passed"] == meta["step"] and not matched_pending:
        raise ValueError("Missing intact pending checkpoint for this evaluation")


def save_checkpoint(root, *, model, optimizer, scheduler, sampler, audit, clock,
                    plan_digest, log_path, include_cuda=False, session=None):
    """Publish a new immutable directory after flushing the log and all checkpoint files.

    Call with the training loop quiescent, at a committed update. For a second
    publication recording a passed evaluation, isolate all evaluation RNG and
    restore training mode so only the clock differs from the pending checkpoint.
    """
    step = _count(sampler.step, 1)
    if step != audit.step or step != clock.step or step >= 10**12:
        raise ValueError("Mismatched training state")
    if not include_cuda and any(p.is_cuda for p in model.parameters()):
        raise ValueError("CUDA training requires CUDA RNG state")
    audit_state = audit.state_dict()
    _check_plan(sampler, audit_state, plan_digest)
    clock_state = clock.state_dict()
    EvaluationClock.load_state_dict(clock_state)
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=None if scheduler is None else scheduler.state_dict(),
                 modes={name: module.training for name, module in model.named_modules()},
                 binding=_binding(model, optimizer, scheduler), sampler=sampler.state_dict(),
                 audit=audit_state, python_rng=random.getstate(), cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if include_cuda else None)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with _directory(root.parent) as parent_fd:
        os.fsync(parent_fd)
    with _directory(root, lock=True) as root_fd:
        offset, log_sha = _log_prefix(log_path, step, plan_digest)
        with _directory(Path(log_path).parent) as log_fd:
            os.fsync(log_fd)
        staging = Path(tempfile.mkdtemp(prefix=".writing-", dir=root))
        try:
            binary = staging / "state.pt"
            with binary.open("xb") as handle:
                torch.save(state, handle)
                handle.flush()
                os.fsync(handle.fileno())
            # Verify this optimizer and scheduler support restricted loading before publication.
            checked = _load_binary(binary, include_cuda)
            meta = dict(version=1, step=step, clock=clock_state, plan_digest=plan_digest,
                        log_offset=offset, log_sha256=log_sha, bytes=binary.stat().st_size,
                        sha256=_state_hash(binary), nonce=staging.name)
            if session is not None:
                meta["session"] = session
            _check_publication(root, meta, checked)
            with (staging / "manifest.json").open("x") as handle:
                json.dump(meta, handle, sort_keys=True, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            with _directory(staging) as fd:
                os.fsync(fd)
            final = root / _name_for(meta)
            if final.exists():
                raise FileExistsError(final)
            os.rename(staging, final)
            os.fsync(root_fd)
            return final
        finally:
            if staging.exists():
                shutil.rmtree(staging)


def _validate(path, log_path, model, optimizer, scheduler, sampler, include_cuda):
    meta, clock = _read(path)
    step, digest = meta["step"], meta["plan_digest"]
    offset, checksum = _log_prefix(log_path, step, digest, _count(meta["log_offset"], 1))
    if checksum != meta["log_sha256"]:
        raise ValueError("Checkpoint log prefix changed")
    state = _load_binary(path / "state.pt", include_cuda)
    if state["binding"] != _binding(model, optimizer, scheduler):
        raise ValueError("Model, optimizer groups or scheduler changed")
    current = model.state_dict()
    if current.keys() != state["model"].keys() or dict(model.named_modules()).keys() != state["modes"].keys():
        raise ValueError("Model structure changed")
    for name, value in current.items():
        stored = state["model"][name]
        if value.shape != stored.shape or value.dtype != stored.dtype:
            raise ValueError("Model parameter metadata changed")
    audit = ReplayAudit.load_state_dict(state["audit"])
    position = sampler._restore(state["sampler"])
    if audit.step != step or position[0] != step:
        raise ValueError("Inconsistent update number")
    return state, audit, clock, digest, offset


def restore_checkpoint(root, *, model, optimizer, scheduler, sampler, log_path,
                       include_cuda=False, session=None):
    """Restore the newest intact state. Reconcile the log to log_offset before appending.

    Corrupt candidates are skipped before mutating live objects. A failure inside
    a live load hook requires discarding those objects and retrying with fresh ones.
    """
    skipped = []
    root = Path(root)
    if not root.is_dir():
        raise ValueError("Missing checkpoint root")
    with _directory(root, lock=True):
        for path in _candidates(root, session):
            try:
                state, audit, clock, digest, offset = _validate(
                    path, log_path, model, optimizer, scheduler, sampler, include_cuda)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError,
                    AttributeError, pickle.UnpicklingError):
                if session is None or _isolated(path):
                    skipped.append(path)
                continue
            model.load_state_dict(state["model"], strict=True)
            for name, module in model.named_modules():
                module.training = state["modes"][name]
            optimizer.load_state_dict(state["optimizer"])
            if scheduler is not None:
                scheduler.load_state_dict(state["scheduler"])
            optimizer.zero_grad(set_to_none=True)
            sampler.load_state_dict(state["sampler"])
            random.setstate(state["python_rng"])
            torch.set_rng_state(state["cpu_rng"])
            if include_cuda:
                torch.cuda.set_rng_state_all(state["cuda_rng"])
            return Restored(clock.step, path, audit, clock, digest, offset, tuple(skipped))
    raise ValueError("No complete matching checkpoint")

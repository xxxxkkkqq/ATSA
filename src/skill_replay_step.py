# SPDX-License-Identifier: Apache-2.0

"""Per-update normalization of packed source spans and resumable exposure audits."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
from itertools import groupby
import json
import math

import torch


def _name(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty identifier")
    return value


def _count(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Expected an integer >= {minimum}")
    return value


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative scalar")
    return value


def _weights(weights):
    result = {_name(source): _number(w) for source, w in weights.items()}
    if not all(result.values()) or not math.isclose(
        math.fsum(result.values()), 1.0, rel_tol=0, abs_tol=1e-10
    ):
        raise ValueError("All source weights must be positive and sum to one")
    return result


@dataclass(frozen=True)
class Sample:
    """Metadata for one intact episode, with only effective targets counted."""

    source: str
    task_id: str
    family: str
    input_tokens: int
    targets: int
    masked_actions: int = 0
    masked_tokens: int = 0
    assisted: bool = False

    def __post_init__(self):
        for value in (self.source, self.task_id, self.family):
            _name(value)
        _count(self.input_tokens, 2)
        _count(self.targets, 1)
        _count(self.masked_tokens)
        _count(self.masked_actions)
        if self.targets + self.masked_tokens >= self.input_tokens:
            raise ValueError("No room for the initial context token")
        if (self.masked_actions > self.masked_tokens
                or bool(self.masked_actions) != bool(self.masked_tokens)):
            raise ValueError("Inconsistent failed-action mask counts")
        if type(self.assisted) is not bool:
            raise ValueError("Expected a boolean assistance flag")

    @classmethod
    def from_mask(cls, source, task_id, family, mask, *, failed_spans=(), assisted=False):
        """Use the target-token mask before shifting. Failed spans include closing tokens."""
        bits = tuple(mask)
        if not bits or any(type(bit) is not bool for bit in bits) or bits[0]:
            raise ValueError("The initial episode token cannot be a causal target")
        actions = tokens = 0
        previous_end = 1
        for start, end in failed_spans:
            if not previous_end <= _count(start) < _count(end) <= len(bits) or any(bits[start:end]):
                raise ValueError("Invalid, overlapping or supervised failed action")
            actions += 1
            tokens += end - start
            previous_end = end
        return cls(source, task_id, family, len(bits), sum(bits), actions, tokens, assisted)


def _merge_spans(spans):
    return tuple(
        (source, sum(_count(n, 1) for _, n in group))
        for source, group in groupby(spans, key=lambda pair: _name(pair[0]))
    )


class StepLoss:
    """Prepare all counts first. Call loss(...).backward() once per planned pack.

    The CE callback consumes one nonempty source span and returns (mean CE, hits).
    The caller owns gradient clearing, one final clip and the optimizer transaction.
    Discard the entire step, including accumulated gradients, after any exception.
    """

    def __init__(self, weights: Mapping[str, float], batches: Sequence[Sequence[Sample]]):
        self._weights = _weights(weights)
        packs = tuple(tuple(pack) for pack in batches)
        if not packs or not all(packs):
            raise ValueError("Expected nonempty microbatches")
        self.samples = tuple(sample for pack in packs for sample in pack)
        self._counts = Counter()
        for sample in self.samples:
            if not isinstance(sample, Sample):
                raise ValueError("Invalid sample metadata")
            self._counts[sample.source] += sample.targets
        if self._counts.keys() != self._weights.keys():
            raise ValueError("Step must cover exactly the planned sources")
        self._spans = deque(_merge_spans((s.source, s.targets) for s in pack) for pack in packs)
        self._seen = Counter()
        self._nll = Counter()
        self._failed = False

    def loss(self, hidden, labels, weight, spans, ce_fn):
        if self._failed or not self._spans:
            self._failed = True
            raise ValueError("Unexpected microbatch or previously failed step")
        self._failed = True
        expected = self._spans[0]
        if _merge_spans(spans) != expected or labels.shape != (sum(n for _, n in expected),):
            raise ValueError("Source spans do not cover the planned shifted targets")
        if hidden.ndim != 2 or weight.ndim != 2 or hidden.shape != (labels.numel(), weight.shape[1]):
            raise ValueError("Invalid hidden states or tied vocabulary projection")
        if labels.dtype != torch.long or bool(((labels < 0) | (labels >= weight.shape[0])).any()):
            raise ValueError("Expected active in-vocabulary labels only")

        start = 0
        means, terms = [], []
        for source, size in expected:
            end = start + size
            mean, _ = ce_fn(hidden[start:end], labels[start:end], weight, compute_accuracy=False)
            if mean.ndim != 0 or not mean.is_floating_point():
                raise ValueError("Expected a scalar mean loss")
            if torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad) and not mean.requires_grad:
                raise ValueError("Detached source loss during gradient accumulation")
            means.append(mean.detach())
            terms.append(mean * (self._weights[source] * size / self._counts[source]))
            start = end
        total = torch.stack(terms).sum()
        values = torch.stack([total.detach(), *means]).tolist()
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise FloatingPointError("Invalid cross entropy")
        for (source, size), value in zip(expected, values[1:], strict=True):
            self._nll[source] += value * size
            self._seen[source] += size
        self._spans.popleft()
        self._failed = False
        return total

    def finish(self):
        if self._failed or self._spans or self._seen != self._counts:
            raise ValueError("Incomplete or failed update")
        metrics = {}
        for source, coefficient in self._weights.items():
            count = self._seen[source]
            ce = _number(self._nll[source] / count)
            metrics[source] = dict(targets=count, ce=ce, coefficient=coefficient,
                                   weighted_ce=ce * coefficient)
        return metrics


def clip_gradients(parameters, max_norm):
    """Clip once after accumulation and return the original norm and scalar multiplier."""
    if not _number(max_norm):
        raise ValueError("Expected a positive norm limit")
    active = [p for p in parameters if p.grad is not None]
    if not active:
        raise ValueError("Missing gradients")
    norm = torch.nn.utils.clip_grad_norm_(active, max_norm, error_if_nonfinite=True)
    return float(norm), float(torch.clamp(max_norm / (norm + 1e-6), max=1.0))


def _record(step, stage, weights, samples, metrics, lr, clip, skipped, sources):
    weights = _weights(weights)
    skipped = {} if skipped is None else dict(skipped)
    if weights.keys() != sources or metrics.keys() != sources or not skipped.keys() <= sources:
        raise ValueError("Inconsistent source sets")
    if not 0 < _number(clip) <= 1:
        raise ValueError("Invalid clipping multiplier")
    samples = tuple(samples)
    counts = Counter()
    for sample in samples:
        if not isinstance(sample, Sample):
            raise ValueError("Invalid sample metadata")
        counts[sample.source] += sample.targets
    if counts.keys() != sources:
        raise ValueError("Missing or unplanned samples")
    verified = {}
    for source, coefficient in weights.items():
        row = metrics[source]
        if not isinstance(row, Mapping) or not {"ce", "targets", "coefficient", "weighted_ce"} <= row.keys():
            raise ValueError("Incomplete source metrics")
        ce = _number(row["ce"])
        if (_count(row["targets"], 1) != counts[source]
                or _number(row["coefficient"]) != coefficient
                or not math.isclose(_number(row["weighted_ce"]), ce * coefficient, rel_tol=1e-10)):
            raise ValueError("Recorded loss or exposure differs from the plan")
        _count(skipped.get(source, 0))
        verified[source] = dict(targets=counts[source], ce=ce, coefficient=coefficient,
                                weighted_ce=row["weighted_ce"])
    return dict(step=_count(step, 1), stage=_name(stage), weights=weights, samples=samples,
                metrics=verified, lr=_number(lr), clip=clip, skipped=skipped)


def _window(rows):
    sources = rows[0]["weights"]
    report = {source: dict(planned=0.0, coefficient=0.0, targets=0, input_tokens=0,
                           episodes=0, masked_actions=0, masked_tokens=0, assisted=0,
                           skipped=0, max_gap=0, lr_clip_weight=0.0) for source in sources}
    tasks = {source: set() for source in sources}
    families = {source: set() for source in sources}
    gaps = Counter()
    for row in rows:
        scale = row["lr"] * row["clip"]
        for source, totals in report.items():
            observed = row["metrics"][source]
            totals["planned"] += row["weights"][source]
            totals["coefficient"] += observed["coefficient"]
            totals["lr_clip_weight"] += scale * observed["coefficient"]
            totals["targets"] += observed["targets"]
            totals["skipped"] += row["skipped"].get(source, 0)
            gaps[source] = 0 if observed["targets"] else gaps[source] + 1
            totals["max_gap"] = max(totals["max_gap"], gaps[source])
        for sample in row["samples"]:
            totals = report[sample.source]
            totals["episodes"] += 1
            totals["input_tokens"] += sample.input_tokens
            totals["assisted"] += sample.assisted
            totals["masked_actions"] += sample.masked_actions
            totals["masked_tokens"] += sample.masked_tokens
            tasks[sample.source].add(sample.task_id)
            families[sample.source].add(sample.family)
    count = sum(row["targets"] for row in report.values())
    scalar = math.fsum(row["lr_clip_weight"] for row in report.values())
    for source, totals in report.items():
        unique = len(tasks[source])
        totals.update(unique=unique, families=len(families[source]), repeats=totals["episodes"] - unique,
                      target_share=totals["targets"] / count,
                      lr_clip_share=totals["lr_clip_weight"] / scalar if scalar else None)
    return dict(start=rows[0]["step"], end=rows[-1]["step"], steps=len(rows), sources=report)


def _digest(payload):
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


class ReplayAudit:
    """Keep bounded history across stages. Window lengths count committed updates."""

    def __init__(self, sources: Sequence[str], windows: Sequence[int]):
        self._sources = tuple(_name(s) for s in sources)
        self._windows = tuple(_count(width, 1) for width in windows)
        if not self._sources or len(set(self._sources)) != len(self._sources):
            raise ValueError("Expected distinct sources")
        if not self._windows or len(set(self._windows)) != len(self._windows):
            raise ValueError("Expected distinct positive window sizes")
        self._rows = deque(maxlen=max(self._windows))

    @property
    def step(self):
        return self._rows[-1]["step"] if self._rows else 0

    def _summaries(self, rows):
        return {width: _window(rows[-width:]) for width in self._windows}

    def commit(self, step, stage, weights, samples, metrics, *, lr, clip, skipped=None,
               check=None, apply=None):
        """Validate and gate before applying an update. Advance only after apply succeeds.

        check(reports) and apply() must raise or return False on failure. A
        prefix has steps < width. A failing apply may have changed external state:
        restore the last consistent optimizer checkpoint before retrying it.
        """
        if step != self.step + 1:
            raise ValueError("Expected the next uncommitted update")
        row = _record(step, stage, weights, samples, metrics, lr, clip, skipped, set(self._sources))
        reports = self._summaries([*self._rows, row])
        if check is not None and check(reports) is False:
            raise ValueError("Window check rejected the update")
        if apply is not None and apply() is False:
            raise ValueError("Update was not applied")
        self._rows.append(row)
        return reports

    def tails(self):
        """Summarize the suffix of the current stage without resetting global windows."""
        if not self._rows:
            return {}
        rows = []
        for row in reversed(self._rows):
            if row["stage"] != self._rows[-1]["stage"]:
                break
            rows.append(row)
        return self._summaries(rows[::-1])

    def state_dict(self):
        rows = [dict(row, samples=[vars(sample) for sample in row["samples"]]) for row in self._rows]
        # The snapshot must not share nested objects with the live audit.
        payload = json.loads(json.dumps(dict(version=1, sources=self._sources, windows=self._windows,
                                            step=self.step, rows=rows), allow_nan=False))
        return dict(payload=payload, sha256=_digest(payload))

    @classmethod
    def load_state_dict(cls, state):
        """Verify the serialized tail, including order, source sets and counts."""
        try:
            payload = state["payload"]
            if state["sha256"] != _digest(payload) or payload["version"] != 1:
                raise ValueError("Incompatible or corrupted replay state")
            audit = cls(payload["sources"], payload["windows"])
            step = _count(payload["step"])
            rows = payload["rows"]
            if len(rows) != min(step, audit._rows.maxlen):
                raise ValueError("Incomplete rolling history")
            for index, row in enumerate(rows, start=step - len(rows) + 1):
                if row["step"] != index:
                    raise ValueError("Nonconsecutive replay state")
                samples = tuple(Sample(**sample) for sample in row["samples"])
                audit._rows.append(_record(**dict(row, samples=samples), sources=set(audit._sources)))
            return audit
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Malformed replay state") from exc

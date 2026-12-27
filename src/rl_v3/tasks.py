# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stratified multi-domain competence-edge task curriculum for Stage 4 RL v3.

Addresses the severe domain imbalance in flat RL sampling (where math comprises ~78%
of raw rows) by partitioning verifiable tasks into 6 specialized tracks:
  1. ``math_tir``: Competition/Olympiad/Frontier math + dynamic ``ParametricVariantGenerator``.
  2. ``code_algo``: Competitive programming (``code_lcb``) & algorithmic unit-test synthesis.
  3. ``swe_workspace``: Stateful multi-turn bug repair (``bugfix_repair``) & scientific engineering (``scientific_bcb``).
  4. ``lean4_formal``: Compiler-verified Lean 4 + Mathlib theorem proving with interactive diagnostics.
  5. ``agentic_ood_harness``: Multi-protocol (JSON/XML/Fenced) & dual-OS (Linux/Windows) tool-use episodes.
  6. ``stem_logic_long``: TPTP first-order logic, ``graphwalks_set`` long-context graphs, & frontier STEM QA.

Global difficulty quotas follow empirical pass rates. Within a band we balance
tracks, then use within-prompt reward variance to select a task family.
"""

from __future__ import annotations

from bisect import bisect_right
import copy
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from src import runtime_config as runtime
from src.agentic_rl import ParametricVariantGenerator, sample_harness_spec

TIER_FILES: dict[int, str] = {
    1: "rl_tier1_competition_entry.jsonl",
    2: "rl_tier2_hard_olympiad_grad.jsonl",
    3: "rl_tier3_hle_phd_frontier.jsonl",
    4: "rl_tier4_research_frontier_2026.jsonl",
}

DEFAULT_AGENTIC_TASKS_PATH = runtime.AGENTIC_TASKS_PATH

RL_V3_TRACKS: tuple[str, ...] = (
    "math_tir",
    "code_algo",
    "swe_workspace",
    "lean4_formal",
    "agentic_ood_harness",
    "stem_logic_long",
)

DEFAULT_TRACK_WEIGHTS: dict[str, float] = {
    "math_tir": 0.25,
    "code_algo": 0.22,
    "swe_workspace": 0.20,
    "lean4_formal": 0.15,
    "agentic_ood_harness": 0.10,
    "stem_logic_long": 0.08,
}

SUCCESS_BAND_EDGES = (0.05, 0.20, 0.60, 0.90)
SUCCESS_BAND_WEIGHTS = (0.10, 0.25, 0.45, 0.15, 0.05)
MODEL_CHECK_KINDS = ("model_check", "model_confirm")
PAIRED_REPLAY_KINDS = ("program_repair", *MODEL_CHECK_KINDS)


def success_band(pass_rate: float) -> int:
    """Left-inclusive success bands, with 100% included in the last band."""
    if not 0.0 <= pass_rate <= 1.0:
        raise ValueError(f"invalid success rate: {pass_rate!r}")
    return bisect_right(SUCCESS_BAND_EDGES, pass_rate)


def load_admitted_manifest(data_dir: Path) -> dict[str, Any]:
    """Validate the complete train/eval release before using either split."""
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "atsa-verified-rl-v1":
        raise ValueError(f"unsupported verified RL schema under {data_dir}")
    files = manifest["files"]
    expected = {f"train/{name}": tier for tier, name in TIER_FILES.items()}
    expected["eval.jsonl"] = 0
    seen_ids: set[str] = set()
    for name, tier in expected.items():
        if name not in files:
            raise ValueError(f"missing file in verified RL manifest: {name}")
        split = "train" if tier else "eval"
        digest = hashlib.sha256()
        rows = 0
        with (data_dir / name).open("rb") as stream:
            for rows, line in enumerate(stream, start=1):
                digest.update(line)
                rec = json.loads(line)
                task_id = rec.get("task_id")
                if not task_id or task_id in seen_ids:
                    raise ValueError(f"missing or duplicate task_id in {name} at row {rows}")
                seen_ids.add(task_id)
                if (
                    rec.get("split") != split
                    or rec.get("rl_track") not in RL_V3_TRACKS
                    or not rec.get("template_id")
                    or (tier and rec.get("difficulty_tier") != tier)
                ):
                    raise ValueError(f"invalid split, track, template or tier in {name} at row {rows}")
        if digest.hexdigest() != files[name]["sha256"] or rows != files[name]["rows"]:
            raise ValueError(f"verified RL file does not match its manifest: {name}")
        if not tier and not rows:
            raise ValueError("empty fixed RL evaluation set")
    return manifest


def classify_rl_task_track(rec: dict[str, Any]) -> str:
    """Assign a task record to its canonical RL v3 training track."""
    explicit = str(rec.get("rl_track") or "").strip()
    if explicit in RL_V3_TRACKS:
        return explicit

    family = str(rec.get("agentic_family") or "").strip().lower()
    vt = str(rec.get("verifier_type") or rec.get("verifier") or "math").strip().lower()

    if family in ("bugfix_repair", "scientific_bcb"):
        return "swe_workspace"
    if vt in ("lean4", "lean4_v4331", "lean4_v4341"):
        return "lean4_formal"
    if vt in ("code_lcb", "livecodebench", "code_test"):
        return "code_algo"
    if vt in ("tptp", "graphwalks_set", "mcq", "short_qa", "livebench"):
        return "stem_logic_long"
    return "math_tir"


class TieredRLTaskSampler:
    """Lightweight O(1)-state tier-aware coverage sampler over ``master-corpus-v1/rl/``."""

    def __init__(
        self,
        rl_dir: Path,
        tiers: tuple[int, ...] = (1, 2, 3, 4),
        exclude_verifiers: frozenset[str] = frozenset({"docker_swe_test"}),
        seed: int = 20261215,
    ) -> None:
        self.rl_dir = Path(rl_dir)
        self.seed = int(seed)
        self.tiers = tuple(int(t) for t in tiers)
        self.epoch = 0
        self.cursor = 0
        self.tasks: list[dict[str, Any]] = []
        for t in self.tiers:
            fname = TIER_FILES.get(int(t))
            if not fname:
                continue
            p = self.rl_dir / fname
            if not p.is_file():
                continue
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    vt = str(rec.get("verifier_type") or rec.get("verifier") or "math").lower()
                    if vt in exclude_verifiers:
                        continue
                    rec.setdefault("difficulty_tier", int(t))
                    self.tasks.append(rec)
        if not self.tasks:
            raise FileNotFoundError(f"No RL tasks loaded from {self.rl_dir} for tiers={tiers}")
        self._order = list(range(len(self.tasks)))
        self._shuffle_epoch(0)

    def _shuffle_epoch(self, epoch: int) -> None:
        rng = random.Random(self.seed + epoch * 7919)
        self._order = list(range(len(self.tasks)))
        rng.shuffle(self._order)

    def next_task(self) -> dict[str, Any]:
        if self.cursor >= len(self._order):
            self.epoch += 1
            self.cursor = 0
            self._shuffle_epoch(self.epoch)
        idx = self._order[self.cursor]
        self.cursor += 1
        return self.tasks[idx]

    def record_outcome(self, task: dict[str, Any], rewards: list[float]) -> None:
        """No-op hook keeping sampler interface uniform with ``StratifiedCompetenceRLSampler``."""
        del task, rewards

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "order": self._order.copy(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        order = state.get("order")
        if order is None:
            self._shuffle_epoch(self.epoch)
        else:
            self._order = [int(idx) for idx in order]
            if len(self._order) != len(self.tasks) or set(self._order) != set(range(len(self.tasks))):
                raise ValueError("sampler checkpoint order is invalid for the current task set")
        if not 0 <= self.cursor <= len(self._order):
            raise ValueError("sampler checkpoint cursor is out of range")


class _ShuffleBucket:
    """Deterministic epoch-shuffled index cursor for one ``(track, tier)`` bucket."""

    def __init__(self, indices: list[int], seed: int) -> None:
        self.base_indices = list(indices)
        self.seed = int(seed)
        self.epoch = 0
        self.cursor = 0
        self.order: list[int] = []
        self._reshuffle(0)

    def _reshuffle(self, epoch: int) -> None:
        rng = random.Random(self.seed + epoch * 104729)
        self.order = list(self.base_indices)
        rng.shuffle(self.order)

    def pop_next(self, eligible: set[int] | None = None) -> int:
        if not self.base_indices:
            raise IndexError("cannot draw from an empty _ShuffleBucket")
        if self.cursor >= len(self.order):
            self.epoch += 1
            self.cursor = 0
            self._reshuffle(self.epoch)
        if eligible is not None:
            # Swap within the remaining permutation. The displaced item will
            # still be drawn exactly once this epoch, including across resume.
            pos = next(i for i in range(self.cursor, len(self.order)) if self.order[i] in eligible)
            self.order[self.cursor], self.order[pos] = self.order[pos], self.order[self.cursor]
        val = self.order[self.cursor]
        self.cursor += 1
        return val

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "order": list(self.order),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        raw_order = state.get("order")
        if self.epoch < 0:
            raise ValueError("bucket checkpoint epoch out of range")
        if raw_order is None:
            self._reshuffle(self.epoch)
        else:
            order = [int(x) for x in raw_order]
            if len(order) != len(self.base_indices) or set(order) != set(self.base_indices):
                raise ValueError("bucket checkpoint order does not match current bucket indices")
            self.order = order
        if not 0 <= self.cursor <= len(self.order):
            raise ValueError("bucket checkpoint cursor out of range")


class ReplayPractice:
    """One pending turn per source, triggered by actual SFT batches only."""

    _GIT_DRAW_INTERVAL = 24
    _CALCULATION_KINDS = (
        "exact_tool", "checked_calculation", "correct_calculation", "python_short", "python_retry", *PAIRED_REPLAY_KINDS,
    )
    _MODULE_TEMPLATES = frozenset({
        "swe_workspace.shipping", "swe_workspace.quota", "swe_workspace.orders", "swe_workspace.ranking",
    })
    _TRANSFER_TEMPLATES = frozenset({
        "swe_workspace.coverage", "swe_workspace.ledger", "swe_workspace.labels", "swe_workspace.fields",
    })
    _TRIGGERS = (
        ("sft_quantitative", _CALCULATION_KINDS, "derived_quantitative"),
        ("sft_science", _CALCULATION_KINDS, "derived_science"),
        ("sft_edit", ("git_first_fix", "git_contract"), "upstream_git_fix"),
        ("sft_retry", ("git_contract_retry",), "upstream_git_fix"),
        ("sft_edit", ("module_transfer_clean",), "generated_multifile"),
        ("sft_retry", ("module_edit_retry", "module_partial_retry", "module_transfer_retry"), "generated_multifile"),
    )

    @classmethod
    def _is_module_task(cls, task: dict) -> bool:
        """The original generated tasks predate source_kind. Verify their training identity."""
        template = task.get("template_id")
        if (template not in cls._MODULE_TEMPLATES or task.get("split") != "train"
                or task.get("rl_track") != "swe_workspace" or task.get("source_kind") is not None):
            return False
        generation = task.get("generation")
        if not isinstance(generation, dict) or generation.get("seed") != 20261225:
            return False
        index = generation.get("index")
        return (type(index) is int and index >= 0 and task.get("source_dataset") == f"atsa/verified-v1/{template}"
                and task.get("source_id") == task.get("task_id") == f"verified-v1:{template}:20261225:{index}")

    def __init__(self, sampler: StratifiedCompetenceRLSampler, pools: dict, state: dict | None) -> None:
        self.covered = {
            row[key] for rows in pools.values() for row in rows
            for key in ("instance", "sample_id") if row.get(key)
        }
        self.demos: dict[str, tuple[str, dict]] = {}
        self.candidates: dict[str, dict[tuple[str, str], set[int]]] = {}
        self.git_singletons: dict[tuple[str, str], str] = {}
        self.module_ids: set[str] = set()
        for pool, kinds, source in self._TRIGGERS:
            # Earlier releases had no practice or reporting channel for generated projects.
            if source == "generated_multifile" and not any(
                row.get("recovery_kind") in kinds for row in pools.get(pool, ())
            ):
                continue
            self.candidates.setdefault(source, {})
            for row in pools.get(pool, ()):
                if row.get("recovery_kind") in kinds:
                    if row["sample_id"] in self.demos or not row.get("template_id"):
                        raise ValueError("duplicate or incomplete practice demonstration")
                    if source == "generated_multifile":
                        transfer = row["recovery_kind"].startswith("module_transfer_")
                        allowed = self._TRANSFER_TEMPLATES if transfer else self._MODULE_TEMPLATES
                        if row["template_id"] not in allowed:
                            raise ValueError("invalid two-module practice template")
                    self.demos[row["sample_id"]] = (source, row)
        for track, buckets in sampler._buckets.items():
            for label, bucket in buckets.items():
                for index in bucket.base_indices:
                    task = sampler.tasks[index]
                    source = task.get("source_kind")
                    if source == "generated_multifile":
                        raise ValueError("generated_multifile is a derived practice label")
                    if "generated_multifile" in self.candidates and self._is_module_task(task):
                        source = "generated_multifile"
                        self.module_ids.add(task["task_id"])
                    options = self.candidates.get(source)
                    if options is None or task["split"] != "train":
                        continue
                    if len(bucket.base_indices) == 1 and source == "upstream_git_fix":
                        self.git_singletons[track, label] = task["task_id"]
                    if task["task_id"] not in self.covered:
                        options.setdefault((track, label), set()).add(index)

        self.pending: dict[str, list[str]] = {}
        self.recent_git: dict[str, int] = {}
        if state is not None:
            if not isinstance(state, dict) or not isinstance(state.get("pending"), list):
                raise ValueError("invalid replay practice queue")
            known = {(source, row["template_id"]) for source, row in self.demos.values()}
            for entry in state["pending"]:
                if not isinstance(entry, list) or len(entry) != 2:
                    raise ValueError("invalid replay practice entry")
                source, templates = entry
                if (
                    not isinstance(source, str) or source in self.pending
                    or not isinstance(templates, list) or not templates
                    or any(not isinstance(t, str) or (source, t) not in known for t in templates)
                    or templates != sorted(set(templates))
                ):
                    raise ValueError("invalid replay practice source or templates")
                self.pending[source] = templates.copy()
            recent = state.get("recent_git", {})
            if not isinstance(recent, dict) or any(
                task_id not in self.git_singletons.values() or type(draw) is not int or not 0 < draw <= sampler._step_counter
                for task_id, draw in recent.items()
            ):
                raise ValueError("invalid Git practice history")
            self.recent_git = recent.copy()

    def state_dict(self) -> dict[str, Any]:
        # Serialize FIFO order explicitly, independent of JSON key ordering.
        return {
            "pending": [[source, templates.copy()] for source, templates in self.pending.items()],
            "recent_git": self.recent_git.copy(),
        }

    def available(self, by_track: dict[str, list[str]], draw: int) -> dict[str, list[str]]:
        """Avoid letting a singleton monopolize a band once it starts to score."""
        self.recent_git = {
            task_id: last for task_id, last in self.recent_git.items() if draw - last < self._GIT_DRAW_INTERVAL
        }
        if not self.recent_git:
            return by_track
        available = {}
        for track, labels in by_track.items():
            keep = [label for label in labels if self.git_singletons.get((track, label)) not in self.recent_git]
            if keep:
                available[track] = keep
        # A band containing only recent singletons must still get its quota.
        return available or by_track

    def record_sft(self, records: list[dict[str, Any]]) -> None:
        batch: dict[str, set[str]] = {}
        paired: dict[str, set[str]] = {}
        for row in records:
            demo = self.demos.get(row.get("sample_id"))
            if demo is not None and row == demo[1]:
                # Replay preserves adjacency across batches and resume. Only the
                # second model check target completes the demonstrated pair.
                kind = row["recovery_kind"]
                if kind in MODEL_CHECK_KINDS and row["target_index"] != 1:
                    continue
                batch.setdefault(demo[0], set()).add(row["template_id"])
                if kind in PAIRED_REPLAY_KINDS:
                    paired.setdefault(demo[0], set()).add(row["template_id"])
        for source, templates in batch.items():
            # Prefer the paired targets within this batch, keeping older requests in place.
            self.pending.setdefault(source, sorted(paired.get(source, templates)))

    def take(
        self, by_track: dict[str, list[str]], buckets: dict[str, dict[str, _ShuffleBucket]],
    ) -> tuple[str, str, set[int], list[str]] | None:
        if not self.pending:
            return None
        # Expire unavailable requests so they cannot block the other sources.
        source = next(iter(self.pending))
        templates = self.pending.pop(source)
        choices = []
        for (track, label), eligible in self.candidates[source].items():
            if label not in by_track.get(track, ()):
                continue
            bucket = buckets[track][label]
            # At end of epoch pop_next will start with a fresh permutation.
            if bucket.cursor < len(bucket.order) and eligible.isdisjoint(bucket.order[bucket.cursor:]):
                continue
            draws = bucket.epoch * len(bucket.order) + bucket.cursor
            choices.append((label.partition(":")[2] not in templates, draws, track, label))
        if not choices:
            return None
        _, _, track, label = min(choices)
        return track, label, self.candidates[source][track, label], templates


class StratifiedCompetenceRLSampler:
    """6-track balanced sampler with online competence-edge tier adaptation.

    Features:
      - Eliminates the 78.4% math skew in raw ``master-corpus-v1/rl`` by enforcing explicit
        domain track budgets across math, competitive algorithms, stateful SWE bug repair,
        Lean 4 formal proving, OOD protocol/OS tool harnesses, and STEM/logic/graph reasoning.
      - Enriches ``swe_workspace`` and ``agentic_ood_harness`` from local verified
        ``phase-4b-agentic/tasks.jsonl`` (``bugfix_repair``, ``scientific_bcb``, ``algo_public_hidden``)
        when available, and converts multi-test ``code_test`` problems into SWE workspace repairs
        even when ``phase-4b-agentic`` is omitted.
      - Injects anti-memorization ``ParametricVariantGenerator`` symbolic variants into ``math_tir``.
      - Samples global success bands by quota and tracks by configured share.
        Prioritizes families within a track and band by four times the sample
        variance within each prompt group, with a minimum exploration weight.
      - An admitted release is self-contained. Its fixed evaluation split and
        unvalidated external generators never enter the training buckets.
    """

    def __init__(
        self,
        rl_dir: Path,
        *,
        tiers: tuple[int, ...] = (1, 2, 3, 4),
        agentic_tasks_path: Path | None = DEFAULT_AGENTIC_TASKS_PATH,
        track_weights: dict[str, float] | None = None,
        exclude_verifiers: frozenset[str] = frozenset({"docker_swe_test"}),
        parametric_math_prob: float = 0.12,
        ema_alpha: float = 0.08,
        min_tier_weight: float = 0.12,
        seed: int = 20261215,
        admitted: bool = False,
    ) -> None:
        self.admitted = bool(admitted)
        self.rl_dir = Path(rl_dir) / "train" if admitted else Path(rl_dir)
        self._eval_identity = None
        corpus_digest = hashlib.sha256()
        if admitted:
            manifest = load_admitted_manifest(rl_dir)
            self._eval_identity = manifest["files"]["eval.jsonl"]
            corpus_digest.update(json.dumps(manifest["files"], sort_keys=True).encode())
            agentic_tasks_path = None
            parametric_math_prob = 0.0
        self.tiers = tuple(sorted({int(t) for t in tiers}))
        if not self.tiers or not set(self.tiers).issubset(TIER_FILES):
            raise ValueError(f"invalid RL tiers: {tiers}")
        self.seed = int(seed)
        self.parametric_math_prob = float(max(0.0, min(0.5, parametric_math_prob)))
        self.ema_alpha = float(max(0.001, min(0.5, ema_alpha)))
        self.min_tier_weight = float(max(0.02, min(0.5, min_tier_weight)))
        self._rng = random.Random(self.seed)
        self._param_gen = ParametricVariantGenerator()
        self._param_counter = 0
        self._step_counter = 0
        self.band_draws = [0] * len(SUCCESS_BAND_WEIGHTS)
        self.band_credit = [0.0] * len(SUCCESS_BAND_WEIGHTS)
        self.migration: dict[str, Any] | None = None
        self.practice: ReplayPractice | None = None

        self.tasks: list[dict[str, Any]] = []
        bucket_lists: dict[tuple[str, int], list[int]] = {}
        ood_candidates_by_tier: dict[int, list[int]] = {}
        swe_fallback_by_tier: dict[int, list[int]] = {}

        # 1. Load primary RL v3 tier JSONLs
        for t in self.tiers:
            fname = TIER_FILES.get(t)
            if not fname:
                continue
            p = self.rl_dir / fname
            if not p.is_file():
                continue
            corpus_digest.update(fname.encode())
            file_digest = hashlib.sha256()
            with p.open("rb") as f:
                for line in f:
                    file_digest.update(line)
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    vt = str(rec.get("verifier_type") or rec.get("verifier") or "math").strip().lower()
                    if vt in exclude_verifiers:
                        continue
                    rec["difficulty_tier"] = int(rec.get("difficulty_tier") or t)
                    track = classify_rl_task_track(rec)
                    rec["rl_track"] = track
                    idx = len(self.tasks)
                    self.tasks.append(rec)
                    tier_clamped = max(1, min(4, int(rec["difficulty_tier"])))
                    bucket_lists.setdefault((track, tier_clamped), []).append(idx)
                    if vt in ("math", "code_test"):
                        ood_candidates_by_tier.setdefault(tier_clamped, []).append(idx)
                    if vt == "code_test":
                        swe_fallback_by_tier.setdefault(tier_clamped, []).append(idx)
            if admitted and file_digest.hexdigest() != manifest["files"][f"train/{fname}"]["sha256"]:
                raise ValueError(f"verified RL data changed while loading: {fname}")
            corpus_digest.update(file_digest.digest())

        # 2. Load local stateful SWE / agentic tasks (`phase-4b-agentic/tasks.jsonl`) when present
        if agentic_tasks_path is not None and Path(agentic_tasks_path).is_file():
            allowed_tiers = set(self.tiers)
            corpus_digest.update(b"agentic")
            with Path(agentic_tasks_path).open("rb") as f:
                for line in f:
                    corpus_digest.update(line)
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("media_refs"):
                        continue
                    vt = str(rec.get("verifier_type") or rec.get("verifier") or "math").strip().lower()
                    if vt in exclude_verifiers:
                        continue
                    raw_tier = max(1, min(4, int(rec.get("difficulty_tier") or 2)))
                    tier_key = raw_tier if raw_tier in allowed_tiers else self.tiers[min(len(self.tiers) - 1, raw_tier - 1)]
                    rec["difficulty_tier"] = tier_key
                    fam = str(rec.get("agentic_family") or "").strip().lower()
                    if fam in ("bugfix_repair", "scientific_bcb"):
                        rec["rl_track"] = "swe_workspace"
                        idx = len(self.tasks)
                        self.tasks.append(rec)
                        bucket_lists.setdefault(("swe_workspace", tier_key), []).append(idx)
                        ood_candidates_by_tier.setdefault(tier_key, []).append(idx)
                    elif fam in ("algo_public_hidden", "comp_math"):
                        idx = len(self.tasks)
                        rec["rl_track"] = "agentic_ood_harness"
                        self.tasks.append(rec)
                        bucket_lists.setdefault(("agentic_ood_harness", tier_key), []).append(idx)

        if not self.tasks:
            raise FileNotFoundError(f"No RL tasks loaded from {self.rl_dir} for tiers={self.tiers}")
        self.data_sha256 = corpus_digest.hexdigest()

        # 3. Ensure `swe_workspace` and `agentic_ood_harness` have coverage even on minimal test dirs
        has_swe = any(bucket_lists.get(("swe_workspace", t)) for t in range(1, 5))
        if not admitted and not has_swe:
            for t_key, idxs in swe_fallback_by_tier.items():
                if idxs:
                    bucket_lists[("swe_workspace", t_key)] = list(idxs)

        has_ood = any(bucket_lists.get(("agentic_ood_harness", t)) for t in range(1, 5))
        if not admitted and not has_ood:
            for t_key, idxs in ood_candidates_by_tier.items():
                if idxs:
                    bucket_lists[("agentic_ood_harness", t_key)] = list(idxs)

        self._buckets: dict[str, dict[str, _ShuffleBucket]] = {}
        self.pass_rate_ema: dict[str, float] = {}
        self.scaled_variance_ema: dict[str, float] = {}
        self.bucket_counts: dict[str, int] = {}
        for t_idx, track in enumerate(RL_V3_TRACKS):
            t_map: dict[str, _ShuffleBucket] = {}
            for tier in range(1, 5):
                b_indices = bucket_lists.get((track, tier), [])
                if not b_indices:
                    continue
                tier_key = f"{track}:tier{tier}"
                self.pass_rate_ema[tier_key] = {1: 0.55, 2: 0.48, 3: 0.38, 4: 0.30}[tier]
                self.scaled_variance_ema[tier_key] = 1.0
                families: dict[str, list[int]] = {}
                for index in b_indices:
                    family = str(self.tasks[index].get("template_id") or "")
                    label = f"{tier}:{family}" if family else str(tier)
                    families.setdefault(label, []).append(index)
                # Rows without a template keep the original tier label and seed,
                # including the exact index permutation from pre-curriculum runs.
                seed_base = self.seed + (t_idx + 1) * 1009 + tier * 9173
                for ordinal, (label, indices) in enumerate(sorted(families.items())):
                    t_map[label] = _ShuffleBucket(indices, seed_base + ordinal * 65537)
                    key = f"{track}:tier{label}"
                    self.pass_rate_ema[key] = self.pass_rate_ema[tier_key]
                    self.scaled_variance_ema[key] = 1.0
                    self.bucket_counts[key] = len(indices)
            if t_map:
                self._buckets[track] = t_map
        self.observations = dict.fromkeys(self.pass_rate_ema, 0)
        self.requested_track_weights, self.active_track_weights = self._track_weights(
            DEFAULT_TRACK_WEIGHTS if track_weights is None else track_weights
        )

    def enable_replay_practice(self, pools: dict, state: dict | None = None) -> ReplayPractice:
        if not self.admitted:
            raise ValueError("replay practice requires admitted training data")
        self.practice = ReplayPractice(self, pools, state)
        return self.practice

    def _track_weights(self, raw: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
        for track, weight in raw.items():
            if track not in RL_V3_TRACKS:
                raise ValueError(f"unknown RL v3 track {track!r}; expected subset of {RL_V3_TRACKS}")
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(f"invalid track weight: {track}={weight}")
        requested = {t: float(raw.get(t, 0.0)) for t in RL_V3_TRACKS}
        active = {t: requested[t] for t in self._buckets if requested[t] > 0.0}
        if not active:
            active = dict.fromkeys(self._buckets, 1.0)
        total = sum(active.values())
        return requested, {track: weight / total for track, weight in active.items()}

    def _tier_competence_weight(self, track: str, tier: int | str) -> float:
        return max(self.min_tier_weight, self.scaled_variance_ema[f"{track}:tier{tier}"])

    def _band_candidates(self, force_track: str | None = None) -> list[dict[str, list[str]]]:
        # Work is proportional to the number of template families, independent
        # of how many tasks each family contains. Track order is deterministic.
        bands: list[dict[str, list[str]]] = [{} for _ in SUCCESS_BAND_WEIGHTS]
        tracks = [force_track] if force_track in self._buckets else self.active_track_weights
        for track in tracks:
            for label in self._buckets[track]:
                band = success_band(self.pass_rate_ema[f"{track}:tier{label}"])
                bands[band].setdefault(track, []).append(label)
        return bands

    def _choose_band(self, candidates: list[dict[str, list[str]]]) -> int:
        # Smooth weighted round robin. Missing bands accrue no debt. Their
        # budget is shared proportionally across the currently feasible bands.
        available = [b for b, choices in enumerate(candidates) if choices]
        total = sum(SUCCESS_BAND_WEIGHTS[b] for b in available)
        for b in available:
            self.band_credit[b] += SUCCESS_BAND_WEIGHTS[b] / total
        band = max(available, key=self.band_credit.__getitem__)
        self.band_credit[band] -= 1.0
        self.band_draws[band] += 1
        return band

    def _sample_parametric_math_task(self, tier: int) -> dict[str, Any]:
        diff = 1 if tier <= 1 else (2 if tier == 2 else 3)
        self._param_counter += 1
        prob_seed = self.seed * 131 + self._param_counter * 9973 + self._rng.randrange(1, 100000)
        variant = self._param_gen.generate(prob_seed, difficulty=diff)
        return {
            "task_id": f"param_{variant.variant_id}",
            "verifier_type": "math",
            "rl_track": "math_tir",
            "difficulty_tier": int(tier),
            "prompt": variant.prompt,
            "ground_truth": variant.gold_answer,
            "parametric_family": variant.family,
        }

    def next_task(self, *, force_track: str | None = None) -> dict[str, Any]:
        """Draw the next stratified competence-weighted RL task descriptor."""
        self._step_counter += 1
        candidates = self._band_candidates(force_track)
        band = self._choose_band(candidates)
        by_track = candidates[band]
        practice = self.practice if force_track is None else None
        if practice is not None:
            by_track = practice.available(by_track, self._step_counter)
        tracks = list(by_track)
        weights = [self.active_track_weights.get(t, 1.0) for t in tracks]
        chosen_track = self._rng.choices(tracks, weights=weights, k=1)[0]
        labels = by_track[chosen_track]
        priorities = [self._tier_competence_weight(chosen_track, label) for label in labels]
        chosen = self._rng.choices(labels, weights=priorities, k=1)[0]
        # Spend at most every second band-zero slot. The saved band counter
        # supplies the phase, and ordinary draws still use the same RNG stream.
        eligible = None
        templates = None
        if practice is not None and band == 0 and self.band_draws[0] % 2 == 0:
            selection = practice.take(by_track, self._buckets)
            if selection is not None:
                chosen_track, chosen, eligible, templates = selection
        chosen_tier = int(chosen.partition(":")[0])
        if chosen_track == "math_tir" and ":" not in chosen and self._rng.random() < self.parametric_math_prob:
            task = self._sample_parametric_math_task(chosen_tier)
        else:
            raw_idx = self._buckets[chosen_track][chosen].pop_next(eligible)
            task = copy.copy(self.tasks[raw_idx])
            task["rl_track"] = chosen_track
            task["difficulty_tier"] = chosen_tier
        task.pop("replay_practice", None)
        if practice is not None and task["task_id"] in practice.module_ids:
            # Publish the same reporting label on ordinary and scheduled draws, on the copy only.
            task["source_kind"] = "generated_multifile"
        if templates:
            task["replay_practice"] = templates
        if practice is not None and (chosen_track, chosen) in practice.git_singletons:
            practice.recent_git[task["task_id"]] = self._step_counter
        task["curriculum_band"] = band
        task["curriculum_pass_rate"] = self.pass_rate_ema[f"{chosen_track}:tier{chosen}"]

        if chosen_track == "agentic_ood_harness":
            harness = sample_harness_spec(self._rng, curriculum="uniform")
            task["ood_harness"] = {
                "protocol": harness.protocol,
                "os_persona": harness.os_persona,
                "run_tool_name": harness.run_tool_name,
                "search_tool_name": harness.search_tool_name,
                "submit_tool_name": harness.submit_tool_name,
            }
        return task

    def record_outcome(self, task: dict[str, Any], rewards: list[float]) -> None:
        """Record one prompt group, including unanimous groups with zero variance."""
        if not rewards:
            return
        track = str(task.get("rl_track") or classify_rl_task_track(task))
        tier = max(1, min(4, int(task.get("difficulty_tier") or 1)))
        tier_key = f"{track}:tier{tier}"
        if tier_key not in self.pass_rate_ema:
            return
        group_size = len(rewards)
        if any(r not in (0.0, 1.0) for r in rewards):
            raise ValueError("RL curriculum requires binary rewards")
        successes = sum(rewards)
        pass_frac = successes / group_size
        keys = [tier_key]
        family_key = f"{tier_key}:{task.get('template_id')}"
        if family_key in self.pass_rate_ema:
            keys.append(family_key)
        for key in keys:
            self.observations[key] += 1
            alpha = self.ema_alpha
            if key != tier_key:
                # A tier prior allocates cold starts. New families use actual
                # group means until there are enough observations for the EMA.
                alpha = max(alpha, 1.0 / self.observations[key])
            prev = self.pass_rate_ema[key]
            self.pass_rate_ema[key] = (1.0 - alpha) * prev + alpha * pass_frac
            if group_size >= 2:
                # Four times unbiased within-prompt sample variance can exceed 1.
                variance = 4 * successes * (group_size - successes) / (group_size * (group_size - 1))
                prev = self.scaled_variance_ema[key]
                self.scaled_variance_ema[key] = (1.0 - alpha) * prev + alpha * variance

    def band_counts(self) -> list[int]:
        return [sum(map(len, tracks.values())) for tracks in self._band_candidates()]

    def track_summary(self) -> dict[str, Any]:
        return {
            "active_track_weights": dict(self.active_track_weights),
            "data_sha256": self.data_sha256,
            "migration": self.migration,
            "band_weights": list(SUCCESS_BAND_WEIGHTS),
            "band_counts": self.band_counts(),
            "band_draws": list(self.band_draws),
            "bucket_counts": dict(self.bucket_counts),
            "pass_rate_ema": {k: round(v, 4) for k, v in sorted(self.pass_rate_ema.items())},
            "scaled_variance_ema": {k: round(v, 4) for k, v in sorted(self.scaled_variance_ema.items())},
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "sampler_type": "StratifiedCompetenceRLSampler",
            "curriculum_version": 1,
            "data_sha256": self.data_sha256,
            "migration": self.migration,
            "config": {
                "admitted": self.admitted,
                "tiers": list(self.tiers),
                "track_weights": dict(self.requested_track_weights),
                "ema_alpha": self.ema_alpha,
                "min_tier_weight": self.min_tier_weight,
                "parametric_math_prob": self.parametric_math_prob,
                "band_edges": list(SUCCESS_BAND_EDGES),
                "band_weights": list(SUCCESS_BAND_WEIGHTS),
            },
            "seed": self.seed,
            "param_counter": self._param_counter,
            "step_counter": self._step_counter,
            "band_draws": list(self.band_draws),
            "band_credit": list(self.band_credit),
            "rng_state": self._rng.getstate(),
            "pass_rate_ema": dict(self.pass_rate_ema),
            "scaled_variance_ema": dict(self.scaled_variance_ema),
            "observations": dict(self.observations),
            "buckets": {
                track: {label: b.state_dict() for label, b in t_map.items()}
                for track, t_map in self._buckets.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Validate all identities and cursors before changing the active stream."""
        if state.get("sampler_type") not in (None, "StratifiedCompetenceRLSampler"):
            raise ValueError(f"incompatible sampler_type: {state.get('sampler_type')!r}")
        version = state.get("curriculum_version")
        if version is None and self.admitted:
            raise ValueError("an old checkpoint needs an explicit curriculum migration to verified data")
        if version not in (None, 1):
            raise ValueError(f"unsupported curriculum version: {version}")
        seed = int(state["seed"])
        rng = random.Random(seed)
        if state.get("rng_state") is not None:
            rng.setstate(_restore_rng_tuple(state["rng_state"]))
        param_counter = int(state.get("param_counter", 0))
        step_counter = int(state.get("step_counter", 0))
        band_draws = [0] * len(SUCCESS_BAND_WEIGHTS)
        credit = [0.0] * len(SUCCESS_BAND_WEIGHTS)
        observations = dict.fromkeys(self.pass_rate_ema, 0)
        requested, active = self.requested_track_weights, self.active_track_weights
        alpha, floor, param_prob = self.ema_alpha, self.min_tier_weight, self.parametric_math_prob
        if version == 1:
            config = state["config"]
            if (
                state["data_sha256"] != self.data_sha256
                or config["admitted"] != self.admitted
                or tuple(config["tiers"]) != self.tiers
            ):
                raise ValueError("curriculum checkpoint does not match this task set")
            if (
                tuple(config["band_edges"]) != SUCCESS_BAND_EDGES
                or tuple(config["band_weights"]) != SUCCESS_BAND_WEIGHTS
            ):
                raise ValueError("incompatible curriculum success bands")
            requested, active = self._track_weights(config["track_weights"])
            alpha = float(config["ema_alpha"])
            floor = float(config["min_tier_weight"])
            param_prob = float(config["parametric_math_prob"])
            if not (0.001 <= alpha <= 0.5 and 0.02 <= floor <= 0.5 and 0.0 <= param_prob <= 0.5):
                raise ValueError("invalid curriculum configuration")
            if self.admitted and param_prob:
                raise ValueError("unverified parametric tasks are disabled for admitted releases")
            band_draws = [int(v) for v in state["band_draws"]]
            credit = [float(v) for v in state["band_credit"]]
            observations = {key: int(value) for key, value in state["observations"].items()}
            if (
                len(band_draws) != len(SUCCESS_BAND_WEIGHTS)
                or len(credit) != len(band_draws)
                or not all(math.isfinite(v) for v in credit)
                or min(band_draws) < 0
                or observations.keys() != self.pass_rate_ema.keys()
                or min(observations.values()) < 0
                or min(param_counter, step_counter) < 0
                or state.get("rng_state") is None
            ):
                raise ValueError("invalid curriculum counters or RNG state")

        saved_ema = state["pass_rate_ema"]
        saved_variance = state.get("scaled_variance_ema") or {}
        if saved_ema.keys() != self.pass_rate_ema.keys():
            raise ValueError("incompatible pass rate EMA keys")
        if (saved_variance or self.admitted) and saved_variance.keys() != saved_ema.keys():
            raise ValueError("incompatible reward variance EMA keys")
        means = {key: float(v) for key, v in saved_ema.items()}
        variances = {key: float(saved_variance.get(key, 1.0)) for key in means}
        if not all(0.0 <= v <= 1.0 for v in means.values()) or not all(0.0 <= v <= 2.0 for v in variances.values()):
            raise ValueError("invalid curriculum EMA values")
        saved_buckets = state["buckets"]
        if saved_buckets.keys() != self._buckets.keys():
            raise ValueError("incompatible sampler checkpoint tracks")
        restored: dict[str, dict[str, _ShuffleBucket]] = {}
        for track, t_map in self._buckets.items():
            if saved_buckets[track].keys() != t_map.keys():
                raise ValueError(f"incompatible sampler checkpoint buckets for {track}")
            restored[track] = {}
            for label, bucket in t_map.items():
                candidate = copy.copy(bucket)
                candidate.load_state_dict(saved_buckets[track][label])
                restored[track][label] = candidate
        self.seed, self._rng = seed, rng
        self._param_counter, self._step_counter = param_counter, step_counter
        self.requested_track_weights, self.active_track_weights = requested, active
        self.ema_alpha, self.min_tier_weight, self.parametric_math_prob = alpha, floor, param_prob
        self.pass_rate_ema, self.scaled_variance_ema = means, variances
        self.observations, self.band_draws, self.band_credit = observations, band_draws, credit
        self.migration = state.get("migration")
        self._buckets = restored

    def _extend_verified_buckets(self, previous: StratifiedCompetenceRLSampler) -> None:
        """Remap saved permutations by task identity when a release adds training rows."""
        if self.tiers != previous.tiers or self._eval_identity != previous._eval_identity:
            raise ValueError("a verified extension must preserve tiers and the fixed evaluation split")
        new_index = {task["task_id"]: i for i, task in enumerate(self.tasks)}
        remap = []
        for task in previous.tasks:
            idx = new_index.get(task["task_id"])
            if idx is None or self.tasks[idx] != task:
                raise ValueError(f"existing training task changed or disappeared: {task['task_id']}")
            remap.append(idx)

        for track, buckets in previous._buckets.items():
            for label, old in buckets.items():
                current = self._buckets[track][label]
                # Preserve consumed and pending draws in order, then expose new rows.
                order = [remap[index] for index in old.order]
                if len(order) < len(current.order):
                    existing = set(order)
                    order.extend(index for index in current.order if index not in existing)
                current.load_state_dict({**old.state_dict(), "order": order})
        self.band_draws = previous.band_draws.copy()
        self.band_credit = previous.band_credit.copy()
        self.requested_track_weights, self.active_track_weights = self._track_weights(
            previous.requested_track_weights,
        )

    def migrate_curriculum(self, previous: StratifiedCompetenceRLSampler) -> None:
        """Transfer tier priors from legacy data or extend a verified population in place."""
        if not self.admitted or previous.data_sha256 == self.data_sha256 or self._step_counter:
            raise ValueError("migration requires a fresh, distinct verified RL release")
        if self.seed != previous.seed:
            raise ValueError("curriculum migration must preserve the training seed")
        if previous.admitted:
            self._extend_verified_buckets(previous)
        self._rng.setstate(previous._rng.getstate())
        self._param_counter = previous._param_counter
        self._step_counter = previous._step_counter
        self.ema_alpha = previous.ema_alpha
        self.min_tier_weight = previous.min_tier_weight
        for key in self.pass_rate_ema:
            tier_key = ":".join(key.split(":", 2)[:2])
            prior = key if previous.admitted and key in previous.pass_rate_ema else tier_key
            if prior in previous.pass_rate_ema:
                self.pass_rate_ema[key] = previous.pass_rate_ema[prior]
                self.scaled_variance_ema[key] = previous.scaled_variance_ema[prior]
                if key == prior:
                    self.observations[key] = previous.observations[prior]
        self.migration = {
            "from_data_sha256": previous.data_sha256,
            "from_task_count": len(previous.tasks),
            "at_draw": self._step_counter,
        }


def _restore_rng_tuple(obj: Any) -> Any:
    if isinstance(obj, list):
        return tuple(_restore_rng_tuple(x) for x in obj)
    return obj

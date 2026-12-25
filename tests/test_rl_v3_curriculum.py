# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Independent arithmetic and checkpoint oracles for the RL difficulty curriculum."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from types import SimpleNamespace

import pytest

from src.rl_v3.tasks import (
    RL_V3_TRACKS,
    TIER_FILES,
    StratifiedCompetenceRLSampler,
    success_band,
)


def _band(rate: float) -> int:
    if rate < 0.05:
        return 0
    if rate < 0.20:
        return 1
    if rate < 0.60:
        return 2
    if rate < 0.90:
        return 3
    return 4


def _task(name, track="math_tir", *, split="train", tier=1):
    return {
        "task_id": name,
        "source_dataset": "fixture",
        "source_id": name,
        "template_id": name,
        "rl_track": track,
        "difficulty_tier": tier,
        "split": split,
        "verifier_type": "math",
        "verifier_payload": {},
        "prompt": f"Compute the value of {name}.",
        "ground_truth": "2",
    }


def _release(root: Path, rows: list[dict]) -> None:
    (root / "train").mkdir(parents=True, exist_ok=True)
    parts = {
        f"train/{name}": [row for row in rows if row["difficulty_tier"] == tier]
        for tier, name in TIER_FILES.items()
    }
    parts["eval.jsonl"] = [_task(f"holdout-{track}", track, split="eval") for track in RL_V3_TRACKS]
    files = {}
    for name, records in parts.items():
        data = "".join(json.dumps(row) + "\n" for row in records).encode()
        (root / name).write_bytes(data)
        files[name] = {"rows": len(records), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = {"schema": "atsa-verified-rl-v1", "files": files}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_exact_success_boundaries_and_random_rates():
    rng = random.Random(412)
    rates = [0.0, 1.0] + [rng.random() for _ in range(1500)]
    for edge in (0.05, 0.20, 0.60, 0.90):
        rates.extend([math.nextafter(edge, 0.0), edge, math.nextafter(edge, 1.0)])
    for rate in rates:
        assert success_band(rate) == _band(rate)
    for rate in (math.nan, math.inf, -0.001, 1.001):
        with pytest.raises(ValueError):
            success_band(rate)


def test_global_quota_for_every_nonempty_subset_of_bands(tmp_path):
    # Count integer tickets directly. No floating-point weighted sampler in the oracle.
    weights = [10, 25, 45, 15, 5]
    hits = [0, 2, 8, 15, 20]
    for mask in range(1, 32):
        active = [i for i in range(5) if mask & (1 << i)]
        rows = [_task(f"family-{i}") for i in active]
        _release(tmp_path, rows)
        sampler = StratifiedCompetenceRLSampler(tmp_path, admitted=True, seed=mask)
        expected = Counter()
        for row, i in zip(rows, active, strict=True):
            sampler.record_outcome(row, [1] * hits[i] + [0] * (20 - hits[i]))
            expected[i] = 4 * weights[i]
        observed = Counter()
        for _ in range(expected.total()):
            draw = sampler.next_task()
            family_index = int(draw["template_id"].split("-")[-1])
            assert draw["curriculum_band"] == family_index
            assert draw["curriculum_pass_rate"] == pytest.approx(hits[family_index] / 20)
            observed[family_index] += 1
        assert observed == expected


def test_online_mean_variance_and_json_continuation(tmp_path):
    rng = random.Random(2315)
    rows = []
    for index in range(60):
        track = RL_V3_TRACKS[index % len(RL_V3_TRACKS)]
        row = _task(f"task-{index}", track, tier=1 + (index // 6) % 2)
        row["template_id"] = f"family-{index % 12}"
        rows.append(row)
    _release(tmp_path, rows)
    alpha = 0.17
    sampler = StratifiedCompetenceRLSampler(tmp_path, admitted=True, ema_alpha=alpha, seed=47)
    means = dict(sampler.pass_rate_ema)
    variances = dict(sampler.scaled_variance_ema)
    counts = Counter()
    clone = None
    for iteration in range(800):
        if iteration == 357:
            clone = StratifiedCompetenceRLSampler(tmp_path, admitted=True, seed=990)
            clone.load_state_dict(json.loads(json.dumps(sampler.state_dict())))
        row = sampler.next_task()
        if clone is not None:
            assert clone.next_task() == row
        assert row["split"] == "train"
        tier = f"{row['rl_track']}:tier{row['difficulty_tier']}"
        family = f"{tier}:{row['template_id']}"
        assert row["curriculum_pass_rate"] == pytest.approx(means[family], abs=1e-12)
        assert row["curriculum_band"] == _band(means[family])
        probability = rng.choice((0.0, 0.02, 0.11, 0.42, 0.80, 1.0))
        rewards = [int(rng.random() < probability) for _ in range(rng.randint(2, 10))]
        # Compute sample variance by explicitly summing squared residuals, including
        # the all-equal groups. Between-prompt variance never belongs in this EMA.
        mean = statistics.mean(rewards)
        variance = sum((value - mean) ** 2 for value in rewards) / (len(rewards) - 1)
        for key in (tier, family):
            counts[key] += 1
            rate = alpha if key == tier else max(alpha, 1 / counts[key])
            means[key] += rate * (mean - means[key])
            variances[key] += rate * (4 * variance - variances[key])
        sampler.record_outcome(row, rewards)
        if clone is not None:
            clone.record_outcome(row, rewards)
        for key in (tier, family):
            assert sampler.pass_rate_ema[key] == pytest.approx(means[key], abs=1e-12)
            assert sampler.scaled_variance_ema[key] == pytest.approx(variances[key], abs=1e-12)
    assert clone.state_dict() == sampler.state_dict()


def test_legacy_resume_and_explicit_release_change(tmp_path):
    old = tmp_path / "v0"
    old.mkdir()
    old_path = old / TIER_FILES[1]
    old_path.write_text('{"task_id":"old","prompt":"1+2"}\n', encoding="utf-8")
    previous = StratifiedCompetenceRLSampler(old, agentic_tasks_path=None, seed=127)
    previous.record_outcome(previous.next_task(force_track="math_tir"), [0] * 6)
    # Recreate exactly the fields available before the versioned curriculum.
    keys = ("sampler_type", "seed", "param_counter", "step_counter", "rng_state",
            "pass_rate_ema", "scaled_variance_ema", "buckets")
    legacy = {key: previous.state_dict()[key] for key in keys}
    restored = StratifiedCompetenceRLSampler(old, agentic_tasks_path=None)
    restored.load_state_dict(json.loads(json.dumps(legacy)))
    release = tmp_path / "v1"
    _release(release, [_task("new")])
    current = StratifiedCompetenceRLSampler(release, admitted=True, seed=127)
    with pytest.raises(ValueError):
        current.load_state_dict(legacy)
    current.migrate_curriculum(restored)
    assert current.pass_rate_ema["math_tir:tier1"] == previous.pass_rate_ema["math_tir:tier1"]
    assert current.scaled_variance_ema["math_tir:tier1"] == previous.scaled_variance_ema["math_tir:tier1"]
    assert {current.next_task()["task_id"] for _ in range(50)} == {"new"}
    state = current.state_dict()
    path = release / "train" / TIER_FILES[1]
    path.write_text(path.read_text().replace("Compute", "Recompute"), encoding="utf-8")
    with pytest.raises(ValueError):
        StratifiedCompetenceRLSampler(release, admitted=True)
    _release(release, [{**_task("new"), "prompt": "New content with the same ID and row count"}])
    changed = StratifiedCompetenceRLSampler(release, admitted=True)
    with pytest.raises(ValueError):
        changed.load_state_dict(state)


def test_verified_extension_preserves_cursors_and_family_history(tmp_path):
    from stages.stage4_rl.train_unified_rl import _build_task_sampler

    base, extended = tmp_path / "v3", tmp_path / "v4"
    rows = [dict(_task(f"old{i}"), template_id="addition") for i in range(5)]
    _release(base, rows)
    previous = StratifiedCompetenceRLSampler(base, admitted=True, seed=127)
    for _ in range(7):  # Already partway through the second permutation.
        previous.record_outcome(previous.next_task(), [1, 0, 0, 0, 0, 0])
    saved = previous.state_dict()
    raw = json.dumps(saved).encode()
    (tmp_path / "sampler_state.json").write_bytes(raw)
    state = {"metadata": {
        "sampler_type": type(previous).__name__, "task_count": len(rows),
        "tiers": previous.tiers, "seed": previous.seed,
        "sampler_state_sha256": hashlib.sha256(raw).hexdigest(),
    }}
    args = SimpleNamespace(
        seed=127, sampler="stratified", tiers="1,2,3,4", rl_dir=base,
        admitted_rl_dir=extended, track_weights=None, parametric_math_prob=0.0,
        agentic_tasks_path=None, resume_checkpoint=tmp_path, migrate_curriculum=True,
    )
    additions = [_task("new-family"), dict(_task("new-example"), template_id="addition")]
    _release(extended, additions + rows[::-1])
    current = _build_task_sampler(args, state)
    migrated = current.state_dict()
    for key in ("rng_state", "step_counter", "band_draws", "band_credit"):
        assert migrated[key] == saved[key]
    for key in ("observations", "pass_rate_ema", "scaled_variance_ema"):
        for family, value in saved[key].items():
            assert migrated[key][family] == value
    assert migrated["observations"]["math_tir:tier1:new-family"] == 0
    old_bucket = saved["buckets"]["math_tir"]["1:addition"]
    new_bucket = migrated["buckets"]["math_tir"]["1:addition"]
    assert new_bucket["epoch"] == old_bucket["epoch"] == 1
    assert new_bucket["cursor"] == old_bucket["cursor"] == 2
    expected = [rows[i]["task_id"] for i in old_bucket["order"]] + ["new-example"]
    assert [current.tasks[i]["task_id"] for i in new_bucket["order"]] == expected
    clone = StratifiedCompetenceRLSampler(extended, admitted=True, seed=127)
    clone.load_state_dict(json.loads(json.dumps(migrated)))
    assert [clone.next_task() for _ in range(80)] == [current.next_task() for _ in range(80)]

    _release(extended, additions + rows[1:])
    with pytest.raises(ValueError, match="disappeared"):
        _build_task_sampler(args, state)


def test_resume_rejects_crossed_model_and_training_snapshots(tmp_path):
    from src.omni_checkpoint import CHECKPOINT_SCHEMA
    from stages.stage4_rl.train_unified_rl import _check_verified_resume

    args = SimpleNamespace(
        resume_checkpoint=tmp_path, sft_replay_weight=0.1, cpt_replay_weight=0.05,
        no_warp_anchor=False, kl_beta=0.02,
    )
    sampler_type = StratifiedCompetenceRLSampler.__name__
    state = {
        "step": 131, "rollout_round": 156, "metadata": {"sampler_type": sampler_type},
        "optimizer": {}, "kl_controller": {}, "sft_replay": {}, "cpt_replay": {},
        "python_rng": (), "torch_rng": [], "cuda_rng": [[]],
        "round_state": {
            "empty_rounds": 0, "k_schedule_index": 0, "kl_probe_episodes": [],
            "verified_replay": [], "verified_replay_rng": (),
        },
    }
    (tmp_path / "warp_state.safetensors").write_bytes(b"fixture")
    manifest = {
        "schema": CHECKPOINT_SCHEMA, "step": 131, "model": {"file": "model.safetensors"},
        "metadata": {"sampler": sampler_type},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))  # Historical checkpoints have no round in the manifest.
    _check_verified_resume(args, state)
    manifest["metadata"]["rollout_round"] = 156
    path.write_text(json.dumps(manifest))
    _check_verified_resume(args, state)
    for field in ("step", "rollout_round"):
        with pytest.raises(ValueError, match="manifest disagrees"):
            _check_verified_resume(args, {**state, field: state[field] + 1})

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Check the training-only practice policy against exhaustive per-draw selection."""

from collections import Counter
import json
import random
import sys
from types import SimpleNamespace

import pytest
import torch

from src.agentic_rl import sample_harness_spec
from src.rl_v3.tasks import StratifiedCompetenceRLSampler
from stages.stage4_rl import train_unified_rl as trainer
from tests.test_rl_v3_curriculum import _band, _release, _task
from tests.test_rl_v3_evaluation import _checkpoint, _PromptTokenizer
from tools.build_verified_rl_tasks import generated_task


QUANTITY = "derived_quantitative"
SCIENCE = "derived_science"
GIT = "upstream_git_fix"
MODULES = "generated_multifile"


def _weighted_draw(rng, weights):
    ticket = rng.random() * sum(weights.values())
    for key, weight in weights.items():
        ticket -= weight
        if ticket < 0:
            return key
    raise AssertionError("empty weight distribution")


class Reference:
    """Keep a plain FIFO and inspect each remaining task when a ticket comes due."""

    def __init__(self, sampler, pools, *, project_ids=()):
        state = sampler.state_dict()
        self.tasks = sampler.tasks
        self.project_ids = set(project_ids)
        self.steps = state["step_counter"]
        self.bands = state["band_draws"]
        self.credit = state["band_credit"]
        self.rng = random.Random()
        self.rng.setstate(state["rng_state"])
        self.buckets = state["buckets"]
        self.covered = set()
        self.demos = []
        for pool, rows in pools.items():
            for row in rows:
                self.covered.update((row.get("instance"), row.get("sample_id")))
                kind = row.get("recovery_kind")
                if pool == "sft_edit" and kind == "git_first_fix":
                    self.demos.append((GIT, row))
                if pool == "sft_retry" and kind in ("module_edit_retry", "module_partial_retry"):
                    self.demos.append((MODULES, row))
                if kind in ("exact_tool", "checked_calculation", "correct_calculation", "python_short", "python_retry"):
                    if pool == "sft_quantitative":
                        self.demos.append((QUANTITY, row))
                    if pool == "sft_science":
                        self.demos.append((SCIENCE, row))
        self.waiting = []
        self.last = {}
        self.swaps = self.expired = self.fallbacks = self.scheduled = 0

    def replay(self, records):
        for record in records:
            for source, demo in self.demos:
                if demo != record or any(entry[0] == source for entry in self.waiting):
                    continue
                templates = {row["template_id"] for kind, row in self.demos if kind == source and row in records}
                self.waiting.append([source, sorted(templates)])

    def _pick_bucket(self, sampler, forced):
        tracks = [forced] if forced is not None else sampler.active_track_weights
        by_band = [[] for _ in range(5)]
        for track in tracks:
            for label in self.buckets[track]:
                rate = sampler.pass_rate_ema[f"{track}:tier{label}"]
                by_band[_band(rate)].append((track, label))
        weights = [10, 25, 45, 15, 5]
        active = [i for i in range(5) if by_band[i]]
        for i in active:
            self.credit[i] += weights[i] / sum(weights[j] for j in active)
        band = max(active, key=lambda i: self.credit[i])
        self.credit[band] -= 1
        self.bands[band] += 1
        options = by_band[band]
        if forced is None:
            self.last = {key: pos for key, pos in self.last.items() if self.steps - pos < 24}
            available = []
            for track, label in options:
                order = self.buckets[track][label]["order"]
                if len(order) > 1 or self.tasks[order[0]]["task_id"] not in self.last:
                    available.append((track, label))
            if not available:
                self.fallbacks += 1
            options = available or options
        # Ordinary selection consumes both random draws even if later superseded.
        track = _weighted_draw(self.rng, {t: sampler.active_track_weights.get(t, 1.0) for t, _ in options})
        label = _weighted_draw(self.rng, {
            key: max(sampler.min_tier_weight, sampler.scaled_variance_ema[f"{track}:tier{key}"])
            for t, key in options if t == track
        })
        if forced is None and band == 0 and self.bands[0] % 2 == 0 and self.waiting:
            source, templates = self.waiting.pop(0)
            candidates = []
            for t, key in options:
                bucket = self.buckets[t][key]
                draws = bucket["epoch"] * len(bucket["order"]) + bucket["cursor"]
                for pos, index in enumerate(self._remaining(bucket)):
                    row = self.tasks[index]
                    origin = MODULES if row["task_id"] in self.project_ids else row.get("source_kind")
                    if (origin == source and row["split"] == "train"
                            and row["task_id"] not in self.covered):
                        candidates.append((row["template_id"] not in templates, draws, t, key, pos))
            if candidates:
                self.scheduled += 1
                _, _, track, label, pos = min(candidates)
                self.swaps += int(pos != 0)
                return band, track, label, pos, templates
            self.expired += 1
        return band, track, label, 0, None

    @staticmethod
    def _remaining(bucket):
        rest = bucket["order"][bucket["cursor"]:]
        if not rest:
            rest = sorted(bucket["order"])
            random.Random(bucket["seed"] + (bucket["epoch"] + 1) * 104729).shuffle(rest)
        return rest

    def check_draw(self, sampler, forced=None):
        self.steps += 1
        band, track, label, pos, templates = self._pick_bucket(sampler, forced)
        bucket = self.buckets[track][label]
        if bucket["cursor"] == len(bucket["order"]):
            bucket["order"] = self._remaining(bucket)
            bucket["epoch"] += 1
            bucket["cursor"] = 0
        cursor, order = bucket["cursor"], bucket["order"]
        index = order[cursor + pos]
        order[cursor + pos] = order[cursor]
        order[cursor] = index
        bucket["cursor"] += 1
        expected = self.tasks[index]
        if forced is None and len(order) == 1 and expected.get("source_kind") == GIT:
            self.last[expected["task_id"]] = self.steps
        if track == "agentic_ood_harness":
            sample_harness_spec(self.rng, curriculum="uniform")

        actual = sampler.next_task(force_track=forced)
        assert actual["task_id"] == expected["task_id"]
        if expected["task_id"] in self.project_ids:
            assert "source_kind" not in expected
            assert actual.get("source_kind") == (MODULES if forced is None else None)
        else:
            assert actual.get("source_kind") == expected.get("source_kind")
        assert actual["curriculum_band"] == band
        assert actual.get("replay_practice") == templates
        assert sampler.band_draws == self.bands
        assert sampler.practice.state_dict() == {"pending": self.waiting, "recent_git": self.last}
        return actual


def _fixture(tmp_path):
    rows = []
    pools = {"cpt_math": []}
    for pool, source, track in [
        ("sft_quantitative", QUANTITY, "math_tir"),
        ("sft_science", SCIENCE, "stem_logic_long"),
        ("sft_edit", GIT, "swe_workspace"),
    ]:
        pools[pool] = []
        for family in range(4):
            template = f"{source}.{family}"
            for index in range(1 if source == GIT else 5):
                row = _task(f"{template}/{index}", track, tier=family + 1)
                rows.append(dict(row, source_kind=source, template_id=template))
            if source == GIT and family > 0:
                continue
            pools[pool].append({
                "sample_id": f"demo-{template}", "instance": f"{template}/0", "template_id": template,
                "recovery_kind": "git_first_fix" if source == GIT else "exact_tool",
            })
            pools["cpt_math"].append({"sample_id": f"{template}/1", "instance": f"{template}/2"})
    _release(tmp_path, rows)
    sampler = StratifiedCompetenceRLSampler(tmp_path, admitted=True, seed=20261226)
    for row in rows:
        sampler.record_outcome(row, [0] * 6)
    return sampler, pools


def test_exhaustive_candidate_scan_randomized_resume_and_fallback(tmp_path):
    sampler, pools = _fixture(tmp_path)
    sampler.enable_replay_practice(pools)
    oracle = Reference(sampler, pools)
    rng = random.Random(312)
    records = [row for rows in pools.values() for row in rows]
    for draw in range(1200):
        if draw % 23 == 0:
            checkpoint = json.loads(json.dumps([sampler.state_dict(), sampler.practice.state_dict()]))
            sampler = StratifiedCompetenceRLSampler(tmp_path, admitted=True)
            sampler.load_state_dict(checkpoint[0])
            sampler.enable_replay_practice(pools, checkpoint[1])
        batch = rng.choices(records, k=rng.randrange(10))
        oracle.replay(batch)
        sampler.practice.record_sft(batch)
        forced = rng.choice(list(sampler.active_track_weights)) if draw % 11 == 0 else None
        row = oracle.check_draw(sampler, forced)
        # Periodically move random families across the exact band cutoffs.
        if draw % 45 == 0:
            for key in sampler.bucket_counts:
                sampler.pass_rate_ema[key] = rng.choice([0, 0, 0.049, 0.05, 0.2, 0.6, 0.9])
        assert sampler.state_dict()["buckets"] == oracle.buckets
        if row.get("replay_practice"):
            assert row["task_id"] not in oracle.covered
    assert oracle.swaps and oracle.expired and oracle.fallbacks
    assert sampler.state_dict()["rng_state"] == oracle.rng.getstate()


def test_fourth_practice_source_and_python_retries_restore_original_fifo(tmp_path):
    sampler, pools = _fixture(tmp_path)
    projects = [
        generated_task("train", "swe_workspace", family, index, 20261225)
        for family in ("shipping", "quota", "orders", "ranking") for index in range(8)
    ]
    project_ids = {task["task_id"] for task in projects}
    _release(tmp_path, sampler.tasks + projects)
    sampler = StratifiedCompetenceRLSampler(tmp_path, admitted=True, seed=421)
    for task in sampler.tasks:
        sampler.record_outcome(task, [0] * 6)
    old = sampler.enable_replay_practice(pools)
    assert set(old.candidates) == {QUANTITY, SCIENCE, GIT}
    old.record_sft([pools["sft_science"][0], pools["sft_edit"][0]])
    saved = old.state_dict()
    pools["sft_retry"] = []
    pools["cpt_patch"] = []
    for task in projects:
        index = task["generation"]["index"]
        if index < 2:
            kind = ("module_partial_retry", "module_edit_retry")[index]
            pools["sft_retry"].append(dict(
                recovery_kind=kind, template_id=task["template_id"], instance=task["task_id"],
                sample_id=f"{kind}:{task['task_id']}",
            ))
        elif index == 2:
            pools["cpt_patch"].append(dict(instance=task["task_id"], recovery_kind="module_check_cpt"))
    for name in ("sft_science", "sft_quantitative"):
        for index, row in enumerate(pools[name]):
            row["recovery_kind"] = ("python_short", "python_retry")[index % 2]
    sampler.enable_replay_practice(pools, saved)
    assert sampler.practice.state_dict() == saved
    oracle = Reference(sampler, pools, project_ids=project_ids)
    oracle.waiting = saved["pending"]
    records = [row for rows in pools.values() for row in rows]
    rng = random.Random(613)
    scheduled = Counter()
    for draw in range(640):
        if draw % 17 == 0:
            checkpoint = json.loads(json.dumps([sampler.state_dict(), sampler.practice.state_dict()]))
            sampler = StratifiedCompetenceRLSampler(tmp_path, admitted=True)
            sampler.load_state_dict(checkpoint[0])
            sampler.enable_replay_practice(pools, checkpoint[1])
        batch = rng.choices(records, k=rng.randrange(8))
        oracle.replay(batch)
        sampler.practice.record_sft(batch)
        task = oracle.check_draw(sampler)
        if task.get("replay_practice"):
            assert task["task_id"] not in oracle.covered
            scheduled[task["source_kind"]] += 1
        sampler.record_outcome(task, [int(rng.random() < 0.01) for _ in range(6)])
    assert set(scheduled) == {QUANTITY, SCIENCE, GIT, MODULES}
    assert sampler.state_dict()["buckets"] == oracle.buckets
    assert sampler.state_dict()["rng_state"] == oracle.rng.getstate()


def test_quota_and_tool_prompt_with_preserved_prompt_rng(tmp_path):
    sampler, pools = _fixture(tmp_path)
    for family, rate in enumerate([0.05, 0.2, 0.6, 0.9]):
        sampler.pass_rate_ema[f"stem_logic_long:tier{family + 1}:{SCIENCE}.{family}"] = rate
    sampler.enable_replay_practice(pools)
    rng = random.Random(828)
    expected_rng = random.Random(828)
    draws = Counter()
    scheduled = 0
    for _ in range(400):
        sampler.practice.record_sft(pools["sft_quantitative"])
        tasks, prompts, skipped = trainer._sample_intact_prompts(
            sampler, _PromptTokenizer(), 1, 4096, rng=rng, direct_answer_prob=1.0,
        )
        assert skipped == 0
        row, = tasks
        draws[row["curriculum_band"]] += 1
        if row["rl_track"] != "swe_workspace":
            expected_rng.random()
        expected_rng.random()
        if row.get("replay_practice"):
            assert row["curriculum_band"] == 0 and draws[0] % 2 == 0
            assert row["direct_answer"] is False and row["prompt_style"] == 0
            assert b"run_python" in bytes(prompts[0])
            scheduled += 1
        elif row["rl_track"] != "swe_workspace":
            assert row["direct_answer"] is True
    assert rng.getstate() == expected_rng.getstate()
    assert draws == dict(enumerate([40, 100, 180, 60, 20]))
    assert 0 < scheduled <= 20


def test_singleton_interval_counts_global_draws_but_never_blocks_a_band(tmp_path):
    git = dict(_task("known-fix", "swe_workspace"), source_kind=GIT)
    _release(tmp_path, [git, _task("math")])
    sampler = StratifiedCompetenceRLSampler(
        tmp_path, admitted=True, track_weights={"swe_workspace": 1.0, "math_tir": 1e-8}, seed=321,
    )
    pools = {"cpt_patch": [{"instance": "known-fix"}]}
    sampler.enable_replay_practice(pools)
    assert sampler.next_task()["task_id"] == "known-fix"
    assert sampler.next_task(force_track="swe_workspace")["task_id"] == "known-fix"
    assert [sampler.next_task()["task_id"] for _ in range(22)] == ["math"] * 22
    assert sampler.next_task()["task_id"] == "known-fix"
    # If the alternative moves up a band, the original band's share is still owed.
    sampler.record_outcome(git, [0] * 6)
    assert [sampler.next_task()["task_id"] for _ in range(110)].count("known-fix") == 20


def test_replay_fifo_and_invalid_restore(tmp_path):
    sampler, pools = _fixture(tmp_path)
    science = pools["sft_science"][0]
    quantities = pools["sft_quantitative"]
    practice = sampler.enable_replay_practice(pools, {"pending": []})
    practice.record_sft([dict(science, recovery_kind="ordinary"), {}, *pools["cpt_math"]])
    assert not practice.state_dict()["pending"]
    practice.record_sft([science, quantities[2], quantities[0], quantities[0]])
    practice.record_sft(quantities)
    saved = practice.state_dict()
    assert saved["pending"] == [
        [SCIENCE, [science["template_id"]]],
        [QUANTITY, [quantities[0]["template_id"], quantities[2]["template_id"]]],
    ]
    for invalid in (
        {}, {"pending": ["malformed"]}, {"pending": saved["pending"] * 2},
        {"pending": [[GIT, [science["template_id"]]]]}, {"pending": [[QUANTITY, []]]},
        {"pending": [], "recent_git": {"missing": 1}}, {"pending": [], "recent_git": {f"{GIT}.1/0": 1}},
    ):
        with pytest.raises(ValueError):
            sampler.enable_replay_practice(pools, invalid)
        assert sampler.practice.state_dict() == saved
    sampler.next_task()
    assert sampler.next_task()["source_kind"] == SCIENCE
    assert len(saved["pending"]) == 2 and len(practice.state_dict()["pending"]) == 1


@pytest.mark.parametrize("saved, override, enabled", [
    (False, None, False), (False, "--replay-practice", True),
    (True, None, True), (True, "--no-replay-practice", False),
])
def test_cli_legacy_resume_and_explicit_toggle(tmp_path, monkeypatch, saved, override, enabled):
    sampler, pools = _fixture(tmp_path)
    cp = _checkpoint(tmp_path / "model", 1)
    (cp / "sampler_state.json").write_text("{}")
    pending = [[GIT, [pools["sft_edit"][0]["template_id"]]]]
    state = {"replay_practice": {"pending": pending}} if saved else {}
    torch.save({"round_state": state}, cp / "train_state.pt")
    argv = [
        "train_unified_rl.py", "--init-checkpoint", str(cp), "--resume-checkpoint", str(cp),
        "--out-dir", str(tmp_path / "run"), "--sft-v3-dir", str(tmp_path), "--cpt-dir", str(tmp_path),
    ]
    if override:
        argv.append(override)
    replay = SimpleNamespace(pools=pools, directory=tmp_path, draws=0)
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(trainer.TargetedReplay, "restore", lambda *a, **kw: replay)
    monkeypatch.setattr(trainer, "_build_task_sampler", lambda args, state: sampler)

    class BeforeModelAllocation(Exception):
        pass

    def stop(torch):
        raise BeforeModelAllocation

    monkeypatch.setattr(trainer.runtime, "configure_torch", stop)
    with pytest.raises(BeforeModelAllocation):
        trainer.main()
    assert (sampler.practice is not None) == enabled
    if enabled:
        assert sampler.practice.state_dict()["pending"] == (pending if saved else [])

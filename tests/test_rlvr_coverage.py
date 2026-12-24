# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU coverage accounting tests; importing these tests does not import torch."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import unittest

from src.omni_curriculum import (
    CoverageFirstTaskSampler,
    CoverageSample,
    StaircaseCurriculumSampler,
)


def _rows(n: int) -> list[dict]:
    return [
        {"task_id": f"task-{i}", "domain": "math", "difficulty_tier": 1, "prompt": str(i)}
        for i in range(n)
    ]


def _keys(batch: list[CoverageSample]) -> list[tuple[int, int]]:
    return [(sample.epoch, sample.row_index) for sample in batch]


class CoverageFirstTaskSamplerTests(unittest.TestCase):
    def test_every_tier_and_rare_domain_is_scored_even_when_all_wrong(self) -> None:
        rows = _rows(100) + [
            {"task_id": "rare-code", "domain": "code_test", "difficulty_tier": 2},
            {"task_id": "rare-lean", "domain": "lean4", "difficulty_tier": 3},
            {"task_id": "rare-bbox", "domain": "bbox", "difficulty_tier": 3},
        ]
        sampler = CoverageFirstTaskSampler(rows, seed=14)
        seen: list[int] = []
        while not sampler.coverage_complete:
            batch = sampler.sample_batch(7)
            self.assertTrue(batch)
            for sample in batch:
                self.assertIs(sample.row, rows[sample.row_index])
                seen.append(sample.row_index)
                sampler.record_outcome(sample, [0.0] * 8)
        self.assertEqual(Counter(seen), Counter(range(len(rows))))
        metrics = sampler.coverage_metrics()
        self.assertEqual(metrics["total"], 103)
        self.assertEqual(metrics["unique_scored"], 103)
        self.assertEqual(metrics["zero_variance_scored"], 103)
        self.assertEqual(metrics["all_wrong_scored"], 103)
        self.assertEqual(metrics["remaining"], 0)
        self.assertEqual(metrics["coverage_fraction"], 1.0)
        self.assertEqual(sampler.sample_batch(7), [])

    def test_full_44059_row_epoch_is_actually_scored_despite_colliding_task_ids(self) -> None:
        rows = _rows(44_059)
        for i, row in enumerate(rows):
            row["task_id"] = f"collision-{i % 97}"
            row["difficulty_tier"] = i % 3 + 1
        sampler = CoverageFirstTaskSampler(
            rows, task_keys=[f"fixture-v1:{i}" for i in range(len(rows))]
        )
        seen = bytearray(len(rows))
        while not sampler.coverage_complete:
            batch = sampler.sample_batch(256)
            self.assertTrue(batch)
            for sample in batch:
                self.assertFalse(seen[sample.row_index])
                seen[sample.row_index] = 1
                sampler.record_outcome(sample, [0.0] * 8)
        self.assertEqual(sum(seen), 44_059)
        metrics = sampler.coverage_metrics()
        self.assertEqual(metrics["unique_scored"], 44_059)
        self.assertEqual(metrics["scored"], 44_059)
        self.assertEqual(metrics["all_wrong_scored"], 44_059)
        self.assertEqual(metrics["remaining"], 0)
        self.assertEqual(metrics["epochs_completed"], 1)

    def test_only_scoring_counts_and_zero_variance_is_not_a_gradient_signal(self) -> None:
        sampler = CoverageFirstTaskSampler(_rows(3))
        batch = sampler.sample_batch(10)
        self.assertEqual(sampler.coverage_metrics()["unique_scored"], 0)
        self.assertEqual(sampler.coverage_metrics()["pending"], 3)
        self.assertFalse(sampler.coverage_complete)
        self.assertEqual(sampler.sample_batch(1), [])
        sampler.record_outcome(batch[0], [0.0, 0.0], has_signal=False)
        sampler.record_outcome(batch[1], [1.0, 1.0])
        sampler.record_outcome(batch[2], [0.0, 1.0])
        metrics = sampler.coverage_metrics()
        self.assertTrue(sampler.coverage_complete)
        self.assertEqual(metrics["zero_variance_scored"], 2)
        self.assertEqual(metrics["all_wrong_scored"], 1)
        self.assertEqual(metrics["pending"], 0)
        self.assertFalse(sampler.record_outcome(batch[0], [0.0, 0.0]))
        self.assertFalse(sampler.mark_scored(batch[1], has_signal=False))
        self.assertEqual(sampler.coverage_metrics(), metrics)

    def test_batches_cross_epochs_without_losing_or_repeating_epoch_rows(self) -> None:
        sampler = CoverageFirstTaskSampler(_rows(5), epochs=2, seed=8)
        first = sampler.sample_batch(7)
        self.assertEqual([s.epoch for s in first], [0] * 5 + [1] * 2)
        for sample in first:
            sampler.mark_scored(sample)
        metrics = sampler.coverage_metrics()
        self.assertEqual(metrics["total"], 5)
        self.assertEqual(metrics["unique_scored"], 5)
        self.assertEqual(metrics["scored"], 7)
        self.assertEqual(metrics["remaining"], 3)
        self.assertEqual(metrics["epochs_completed"], 1)
        self.assertEqual(metrics["coverage_fraction"], 0.7)
        self.assertFalse(sampler.coverage_complete)
        tail = sampler.sample_batch(99)
        self.assertEqual(len(tail), 3)
        for sample in tail:
            sampler.mark_scored(sample)
        self.assertEqual(
            Counter(_keys(first + tail)), Counter((e, i) for e in range(2) for i in range(5))
        )
        self.assertTrue(sampler.coverage_complete)
        self.assertEqual(sampler.coverage_metrics()["epochs"], 2)
        self.assertEqual(sampler.coverage_metrics()["epochs_completed"], 2)
        self.assertEqual(sampler.sample_batch(99), [])

    def test_restore_replays_all_and_only_unscored_work_before_new_draws(self) -> None:
        rows = _rows(9)
        sampler = CoverageFirstTaskSampler(rows, epochs=2, seed=16)
        batch = sampler.sample_batch(7)
        for index in (1, 5):
            sampler.record_outcome(batch[index], [0.0, 1.0])
        unfinished = [s for i, s in enumerate(batch) if i not in (1, 5)]
        state = json.loads(json.dumps(sampler.state_dict()))
        restored = CoverageFirstTaskSampler(rows, epochs=2, seed=999)
        restored.load_state_dict(state)
        self.assertEqual(restored.coverage_metrics(), sampler.coverage_metrics())
        replay = restored.sample_batch(2) + restored.sample_batch(3)
        self.assertEqual(_keys(replay), _keys(unfinished))
        self.assertFalse(restored.mark_scored(batch[1]))
        for sample in replay:
            restored.record_outcome(sample, [0.0, 0.0])
        remainder = restored.sample_batch(100)
        self.assertFalse(set(_keys(batch)) & set(_keys(remainder)))
        for sample in remainder:
            restored.mark_scored(sample)
        self.assertTrue(restored.coverage_complete)
        self.assertEqual(restored.coverage_metrics()["scored"], 18)
        self.assertEqual(restored.coverage_metrics()["unique_scored"], 9)

    def test_mid_epoch_order_and_future_shuffle_rng_restore_exactly(self) -> None:
        rows = _rows(7)
        sampler = CoverageFirstTaskSampler(rows, epochs=4, seed=123)
        for sample in sampler.sample_batch(4):
            sampler.record_outcome(sample, [1.0, 0.0])
        restored = CoverageFirstTaskSampler(rows, epochs=4, seed=456)
        restored.load_state_dict(json.loads(json.dumps(sampler.state_dict())))
        for n in (1, 8, 2, 20):
            original_batch = sampler.sample_batch(n)
            restored_batch = restored.sample_batch(n)
            self.assertEqual(_keys(original_batch), _keys(restored_batch))
            for sample in original_batch:
                sampler.mark_scored(sample)
            for sample in restored_batch:
                restored.mark_scored(sample)
            self.assertEqual(sampler.coverage_metrics(), restored.coverage_metrics())
        self.assertTrue(restored.coverage_complete)

    def test_pending_replay_checkpoint_and_rng_are_deterministic(self) -> None:
        rows = _rows(6)
        sampler = CoverageFirstTaskSampler(rows, epochs=3, seed=24)
        batch = sampler.sample_batch(5)
        sampler.mark_scored(batch[2])
        restored = CoverageFirstTaskSampler(rows, epochs=3, seed=0)
        restored.load_state_dict(json.loads(json.dumps(sampler.state_dict())))
        sampler.requeue_pending()
        for n in (2, 5, 100):
            a, b = sampler.sample_batch(n), restored.sample_batch(n)
            self.assertEqual(_keys(a), _keys(b))
            for sample in a:
                sampler.mark_scored(sample)
            for sample in b:
                restored.mark_scored(sample)
        self.assertEqual(sampler.state_dict(), restored.state_dict())
        self.assertTrue(restored.coverage_complete)

    def test_duplicate_task_ids_and_even_repeated_object_references_are_distinct_rows(self) -> None:
        a = {"task_id": "same", "prompt": "first"}
        b = {"task_id": "same", "prompt": "second"}
        sampler = CoverageFirstTaskSampler([a, b, a], epochs=2)
        batch = sampler.sample_batch(100)
        self.assertEqual(len(batch), 6)
        for sample in batch:
            sampler.record_outcome(sample, [0.0, 0.0])
        self.assertEqual(sampler.coverage_metrics()["unique_scored"], 3)
        self.assertEqual(sampler.coverage_metrics()["scored"], 6)
        self.assertTrue(sampler.coverage_complete)

    def test_empty_singleton_and_nonpositive_batches_terminate(self) -> None:
        empty = CoverageFirstTaskSampler([], epochs=3)
        self.assertTrue(empty.coverage_complete)
        self.assertEqual(empty.sample_batch(100), [])
        self.assertEqual(empty.coverage_metrics()["coverage_fraction"], 1.0)
        restored = CoverageFirstTaskSampler([], epochs=3)
        restored.load_state_dict(json.loads(json.dumps(empty.state_dict())))
        self.assertEqual(restored.coverage_metrics(), empty.coverage_metrics())
        sampler = CoverageFirstTaskSampler(_rows(1), epochs=3)
        before = sampler.state_dict()
        self.assertEqual(sampler.sample_batch(0), [])
        self.assertEqual(sampler.sample_batch(-4), [])
        self.assertEqual(sampler.state_dict(), before)
        batch = sampler.sample_batch(100)
        self.assertEqual(_keys(batch), [(0, 0), (1, 0), (2, 0)])
        for sample in batch:
            sampler.mark_scored(sample)
        for _ in range(3):
            self.assertEqual(sampler.sample_batch(1), [])
        self.assertTrue(sampler.coverage_complete)

    def test_failed_scoring_remains_pending_and_can_be_retried_in_process(self) -> None:
        sampler = CoverageFirstTaskSampler(_rows(1))
        sample = sampler.sample_batch(1)[0]
        for rewards in ([], [float("nan")], [float("inf")], [0.0, float("-inf")]):
            with self.subTest(rewards=rewards), self.assertRaises(ValueError):
                sampler.record_outcome(sample, rewards)
        self.assertEqual(sampler.coverage_metrics()["scored"], 0)
        self.assertEqual(sampler.coverage_metrics()["remaining"], 1)
        sampler.requeue_pending()
        replay = sampler.sample_batch(2)
        self.assertEqual(_keys(replay), _keys([sample]))
        sampler.record_outcome(replay[0], [0.0] * 8)
        self.assertTrue(sampler.coverage_complete)

    def test_unqueued_handles_cannot_claim_coverage(self) -> None:
        rows = _rows(2)
        sampler = CoverageFirstTaskSampler(rows)
        with self.assertRaises(ValueError):
            sampler.mark_scored(CoverageSample(row_index=0, epoch=0, row=rows[0]))
        with self.assertRaises(ValueError):
            sampler.mark_scored(CoverageSample(row_index=2, epoch=0, row=rows[0]))
        self.assertEqual(sampler.coverage_metrics()["unique_scored"], 0)

    def test_changed_data_order_count_and_epoch_target_require_explicit_reset(self) -> None:
        rows = [{"task_id": "same", "prompt": "a"}, {"task_id": "same", "prompt": "b"}]
        sampler = CoverageFirstTaskSampler(rows)
        sampler.mark_scored(sampler.sample_batch(1)[0])
        state = json.loads(json.dumps(sampler.state_dict()))
        changed = [{"task_id": "same", "prompt": "new"}, rows[1]]
        for replacement in (rows[:1], changed, rows[::-1]):
            with self.subTest(rows=replacement):
                new = CoverageFirstTaskSampler(replacement)
                with self.assertRaisesRegex(ValueError, "new sampler"):
                    new.load_state_dict(state)
                self.assertEqual(new.coverage_metrics()["scored"], 0)
        with self.assertRaisesRegex(ValueError, "epoch target"):
            CoverageFirstTaskSampler(rows, epochs=2).load_state_dict(state)

    def test_explicit_short_versioned_keys_keep_state_free_of_full_rows(self) -> None:
        rows = [{"task_id": "same", "prompt": "large prompt " * 1000} for _ in range(4)]
        keys = [f"data-v3/tasks.jsonl:{i}:same" for i in range(4)]
        sampler = CoverageFirstTaskSampler(rows, task_keys=keys)
        queued = sampler.sample_batch(1)[0]
        state = json.loads(json.dumps(sampler.state_dict()))
        self.assertNotIn("large prompt", json.dumps(state))
        restored = CoverageFirstTaskSampler(rows, task_keys=keys)
        restored.load_state_dict(state)
        self.assertEqual(_keys(restored.sample_batch(1)), _keys([queued]))
        with self.assertRaisesRegex(ValueError, "dataset/order"):
            revised = CoverageFirstTaskSampler(
                rows, task_keys=[k.replace("v3", "v4") for k in keys]
            )
            revised.load_state_dict(state)
        objects = [object(), object()]
        opaque = CoverageFirstTaskSampler(objects, task_keys=["v1:0", "v1:1"])
        for sample in opaque.sample_batch(2):
            self.assertIs(sample.row, objects[sample.row_index])

    def test_dataclass_rows_and_default_keys_roundtrip(self) -> None:
        @dataclass
        class Task:
            task_id: str
            prompt: str

        rows = [Task("same", "one"), Task("same", "two")]
        sampler = CoverageFirstTaskSampler(rows)
        state = json.loads(json.dumps(sampler.state_dict()))
        restored = CoverageFirstTaskSampler(rows)
        restored.load_state_dict(state)
        self.assertEqual(_keys(sampler.sample_batch(2)), _keys(restored.sample_batch(2)))

    def test_adaptive_resamples_do_not_count_toward_coverage(self) -> None:
        rows = _rows(5)
        coverage = CoverageFirstTaskSampler(rows)
        adaptive = StaircaseCurriculumSampler(rows, seed=3)
        before = coverage.coverage_metrics()
        for step in range(4):
            for row in adaptive.sample_batch(3, step=step):
                adaptive.record_outcome("math", 1, [0.0, 1.0], task_id=row["task_id"])
        self.assertEqual(coverage.coverage_metrics(), before)
        self.assertFalse(coverage.coverage_complete)

    def test_staircase_original_interfaces_and_state_are_unchanged(self) -> None:
        rows = _rows(6) + [{"task_id": "hard", "domain": "lean4", "difficulty_tier": 3}]
        sampler = StaircaseCurriculumSampler(rows, max_updates=100, seed=13)
        self.assertEqual(sampler.unlocked_tiers, {1})
        sampler.update_step(4)
        sampler.record_outcome(1, [0.0, 1.0], has_signal=True)
        for step in (5, 6):
            sampler.record_outcome("math", 1, [0.0, 0.0], task_id="task-0", step=step)
        self.assertEqual(sampler.task_stats["task-0"]["cooldown_until_step"], 46)
        self.assertEqual(len(sampler.sample_batch(3, step=7)), 3)
        self.assertEqual(len(sampler.sample_competence_fallback(2)), 2)
        restored = StaircaseCurriculumSampler(rows, max_updates=100, seed=999)
        restored.load_state_dict(json.loads(json.dumps(sampler.state_dict())))
        self.assertEqual(sampler.sample_batch(8, step=8), restored.sample_batch(8, step=8))
        uniform = StaircaseCurriculumSampler(rows, mode="uniform")
        self.assertIs(iter(uniform), uniform)
        self.assertIn(next(uniform), rows)
        self.assertEqual(uniform.sample_batch(0), [])

    def test_checkpoint_ordering_pruning_and_stage4_pipeline_coverage_dry_run(self) -> None:
        from pathlib import Path
        import shutil
        import subprocess
        import sys
        import tempfile

        from src.phase_trainer_common import prune_old_checkpoints
        from src.rlvr_training_state import checkpoint_name, parse_checkpoint_sort_key, training_complete
        from stages.stage4_rl.run_stage4_pipeline import _latest_step_checkpoint

        cov = CoverageFirstTaskSampler(_rows(3))
        self.assertFalse(training_complete(100, 10, cov))
        self.assertEqual(checkpoint_name(2, cov), "step-00000002-coverage-00000000")
        for sample in cov.sample_batch(3):
            cov.mark_scored(sample)
        self.assertTrue(training_complete(0, 10, cov))
        self.assertEqual(checkpoint_name(2, cov), "step-00000002-coverage-00000003")

        names = [
            "step-00000009-coverage-00000100",
            "step-00000010-coverage-00000120",
            "step-00000010-coverage-00000200",
            "step-00000010",
            "step-00000011-coverage-00000210",
        ]
        ordered = sorted(names, key=parse_checkpoint_sort_key)
        self.assertEqual(
            ordered,
            [
                "step-00000009-coverage-00000100",
                "step-00000010",
                "step-00000010-coverage-00000120",
                "step-00000010-coverage-00000200",
                "step-00000011-coverage-00000210",
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_root = Path(tmp) / "checkpoints"
            ckpt_root.mkdir()
            for name in ordered:
                d = ckpt_root / name
                d.mkdir()
                (d / "manifest.json").write_text("{}", encoding="utf-8")
                (d / "model.safetensors").write_bytes(b"ok")
                (d / "training_state.safetensors").write_bytes(b"ok")
                (d / "warp_state.safetensors").write_bytes(b"ok")
                if "-coverage-" in name:
                    (d / "coverage_state.json").write_text("{}", encoding="utf-8")
            self.assertEqual(_latest_step_checkpoint(ckpt_root).name, "step-00000011-coverage-00000210")
            incomplete = ckpt_root / "step-00000012-coverage-00000220"
            incomplete.mkdir()
            (incomplete / "manifest.json").write_text("{}", encoding="utf-8")
            (incomplete / "model.safetensors").write_bytes(b"ok")
            (incomplete / "training_state.safetensors").write_bytes(b"ok")
            (incomplete / "warp_state.safetensors").write_bytes(b"ok")
            self.assertEqual(_latest_step_checkpoint(ckpt_root).name, "step-00000011-coverage-00000210")
            shutil.rmtree(incomplete)
            prune_old_checkpoints(ckpt_root, keep_last=2)
            remaining = sorted(p.name for p in ckpt_root.iterdir())
            self.assertEqual(
                remaining,
                ["step-00000010-coverage-00000200", "step-00000011-coverage-00000210"],
            )

        root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [
                sys.executable,
                str(root / "stages/stage4_rl/run_stage4_pipeline.py"),
                "--dry-run",
                "--stage4a-dir",
                "/tmp/atsa-test-stage4a-v2",
                "--stage4a-parent",
                "/tmp/atsa-test-parent-4a-v2",
                "--stage4b-dir",
                "/tmp/atsa-test-stage4b-v2",
                "--stage4b-parent",
                "/tmp/atsa-test-parent-4b-v2",
                "--coverage-epochs-4a",
                "1",
                "--coverage-epochs-4b",
                "1",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["coverage_epochs_4a"], 1)
        self.assertEqual(payload["coverage_epochs_4b"], 1)
        self.assertIn("--coverage-epochs", payload["cmd_4a"])
        self.assertIn("--coverage-epochs", payload["cmd_4b"])
        self.assertTrue(payload["status_path"].endswith("atsa-test-stage4a-v2-pipeline-status.json"))


if __name__ == "__main__":
    unittest.main()

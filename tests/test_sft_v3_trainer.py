from __future__ import annotations

import json
import py_compile
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from stages.stage2_omni_sft.train_sft_v3_var_k import (
    BinarySFTBucketReader,
    DIFFICULTY_TIER_STAGES,
    LENGTH_STAGES,
    _load_sft_language_state,
    _record_checkpoint_validation,
    _sft_resume_config,
    _sft_resume_config_matches,
    curriculum_stage,
    prepare_shifted_sft_tensors,
    resolve_training_loop_schedule,
    resolve_training_loop_schedules,
    schedule_microbatch_loops,
    select_scheduled_targets,
    token_weighted_micro_scales,
    validation_batch_window,
    validation_chunk_group,
)
from src.omni_optimizer import resume_config_with_rounding
from src.sft_curriculum import assign_sft_splits, sft_stage_cohort


def _save_identity_arrays(root: Path, name: str, count: int) -> dict[str, str]:
    source_path = root / f"{name}.source_rows.npy"
    window_path = root / f"{name}.window_indices.npy"
    count_path = root / f"{name}.window_counts.npy"
    np.save(source_path, np.arange(count, dtype=np.int64))
    np.save(window_path, np.zeros(count, dtype=np.int32))
    np.save(count_path, np.ones(count, dtype=np.int32))
    return {
        "source_rows_file": source_path.name,
        "window_indices_file": window_path.name,
        "window_counts_file": count_path.name,
    }


def test_token_weighted_micro_scales_exact_unbiased_reduction() -> None:
    scales = token_weighted_micro_scales([100, 300, 600])
    assert abs(sum(scales) - 1.0) < 1e-12
    assert abs(scales[0] - 0.1) < 1e-12
    assert abs(scales[1] - 0.3) < 1e-12
    assert abs(scales[2] - 0.6) < 1e-12
    assert token_weighted_micro_scales([0, 0]) == [0.0, 0.0]


def test_binary_sft_bucket_reader_and_shifted_tensors() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ep1_ids = np.arange(10, 4106, dtype=np.uint32)
        ep1_mask = np.zeros(ep1_ids.size, dtype=np.uint8)
        ep1_mask[-3:] = 1
        ep2_ids = np.arange(20000, 24096, dtype=np.uint32)
        ep2_mask = np.zeros(ep2_ids.size, dtype=np.uint8)
        ep2_mask[1:4] = 1

        np.concatenate([ep1_ids, ep2_ids]).tofile(root / "b_8k.ids.bin")
        np.concatenate([ep1_mask, ep2_mask]).tofile(root / "b_8k.mask.bin")
        np.save(root / "b_8k.offsets.npy", np.array([0, 4096, 8192], dtype=np.int64))
        np.save(root / "b_8k.difficulty.npy", np.asarray([0, 0], dtype=np.int64))
        identity = _save_identity_arrays(root, "b_8k", 2)
        (root / "manifest.json").write_text(__import__("json").dumps({
            "difficulty_curriculum_version": 3,
            "buckets": {"b_8k": {
                "ids_file": "b_8k.ids.bin", "mask_file": "b_8k.mask.bin",
                "offsets_file": "b_8k.offsets.npy", "difficulty_file": "b_8k.difficulty.npy", **identity
            }}
        }))

        reader = BinarySFTBucketReader(root, buckets=("b_8k",), max_pack_tokens=8192, seed=42)
        assert len(reader) == 2
        lengths, ids_np, mask_np = reader.next_packed_batch()
        assert sum(lengths) == 8192
        inp, tgt, pm, out_lens = prepare_shifted_sft_tensors(
            lengths, ids_np, mask_np, torch.device("cpu")
        )
        assert out_lens == [n - 1 for n in lengths]
        assert inp.numel() == tgt.numel() == pm.numel() == 8190
        assert int(pm.sum().item()) == 6
        # Only these targets should be paired with schedule-selected hidden rows.
        sup_targets = tgt[pm]
        assert sup_targets.tolist() == [4103, 4104, 4105, 20001, 20002, 20003]
        # A schedule exposes fewer hidden rows than full next-token targets;
        # production must select matching targets before the CE call.
        assert sup_targets.numel() == int(pm.sum().item())
        assert sup_targets.numel() != tgt.numel()
        # The production selector also handles coalesced active spans with gaps.
        active = torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.long)
        subidx = torch.tensor([0, 2, 3, 5], dtype=torch.long)
        full_targets = torch.tensor([30, 31, 32, 33, 34, 35, 36], dtype=torch.long)
        assert select_scheduled_targets(full_targets, active, subidx).tolist() == [30, 32, 34, 36]


def test_k_schedule_is_saved_per_microbatch_and_cursor_advances_exactly() -> None:
    assigned, cursor = schedule_microbatch_loops((1, 2, 4, 2), 3, 8)
    assert assigned == (2, 1, 2, 4, 2, 1, 2, 4)
    assert cursor == 11
    assigned2, cursor2 = schedule_microbatch_loops((1, 2, 4, 2), cursor, 4)
    assert assigned2 == (2, 1, 2, 4)
    assert cursor2 == 15


def test_microbatch_targets_are_selected_with_their_own_shifted_masks() -> None:
    # Distinct microbatch masks must select targets locally, not reuse the final batch mask.
    ids_a = np.asarray([10, 11, 12, 13], dtype=np.uint32)
    mask_a = np.asarray([0, 0, 1, 1], dtype=np.uint8)
    ids_b = np.asarray([20, 21, 22, 23, 24], dtype=np.uint32)
    mask_b = np.asarray([0, 1, 0, 1, 0], dtype=np.uint8)
    _, targets_a, pred_a, _ = prepare_shifted_sft_tensors([4], ids_a, mask_a, torch.device("cpu"))
    _, targets_b, pred_b, _ = prepare_shifted_sft_tensors([5], ids_b, mask_b, torch.device("cpu"))
    assert targets_a[pred_a].tolist() == [12, 13]
    assert targets_b[pred_b].tolist() == [21, 23]
    assert token_weighted_micro_scales([int(pred_a.sum()), int(pred_b.sum())]) == [0.5, 0.5]


def test_binary_reader_state_roundtrip_preserves_next_batch_and_rejects_inventory_changes() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ids = np.asarray([10, 11, 12, 13, 20, 21, 22, 23, 24, 30, 31, 32], dtype=np.uint32)
        masks = np.asarray([0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1], dtype=np.uint8)
        ids.tofile(root / "b_2k.ids.bin")
        masks.tofile(root / "b_2k.mask.bin")
        np.save(root / "b_2k.offsets.npy", np.asarray([0, 4, 9, 12], dtype=np.int64))
        np.save(root / "b_2k.domains.npy", np.asarray([0, 1, 1], dtype=np.uint16))
        np.save(root / "b_2k.difficulty.npy", np.asarray([0, 1, 2], dtype=np.int64))
        identity_2k = _save_identity_arrays(root, "b_2k", 3)
        np.asarray([40, 41, 42, 43, 44], dtype=np.uint32).tofile(root / "b_8k.ids.bin")
        np.asarray([0, 1, 1, 1, 1], dtype=np.uint8).tofile(root / "b_8k.mask.bin")
        np.save(root / "b_8k.offsets.npy", np.asarray([0, 5], dtype=np.int64))
        np.save(root / "b_8k.difficulty.npy", np.asarray([0], dtype=np.int64))
        identity_8k = _save_identity_arrays(root, "b_8k", 1)
        np.asarray([50, 51, 52, 53, 54, 55], dtype=np.uint32).tofile(root / "b_16k.ids.bin")
        np.asarray([0, 1, 1, 1, 1, 1], dtype=np.uint8).tofile(root / "b_16k.mask.bin")
        np.save(root / "b_16k.offsets.npy", np.asarray([0, 6], dtype=np.int64))
        np.save(root / "b_16k.difficulty.npy", np.asarray([2], dtype=np.int64))
        identity_16k = _save_identity_arrays(root, "b_16k", 1)
        (root / "manifest.json").write_text(
            __import__("json").dumps(
                {
                    "difficulty_curriculum_version": 3,
                    "domain_vocab": ["lean4_formal", "code"],
                    "buckets": {
                        "b_2k": {
                            "ids_file": "b_2k.ids.bin",
                            "mask_file": "b_2k.mask.bin",
                            "offsets_file": "b_2k.offsets.npy",
                            "domains_file": "b_2k.domains.npy",
                            "difficulty_file": "b_2k.difficulty.npy",
                            **identity_2k,
                        },
                        "b_8k": {
                            "ids_file": "b_8k.ids.bin",
                            "mask_file": "b_8k.mask.bin",
                            "offsets_file": "b_8k.offsets.npy",
                            "difficulty_file": "b_8k.difficulty.npy",
                            **identity_8k,
                        },
                        "b_16k": {
                            "ids_file": "b_16k.ids.bin",
                            "mask_file": "b_16k.mask.bin",
                            "offsets_file": "b_16k.offsets.npy",
                            "difficulty_file": "b_16k.difficulty.npy",
                            **identity_16k,
                        },
                    },
                }
            )
        )
        first = BinarySFTBucketReader(
            root, buckets=("b_2k", "b_8k", "b_16k"), max_pack_tokens=8192, seed=17
        )
        first.next_packed_batch()
        saved = first.state_dict()
        expected = first.next_packed_batch()

        # A fresh process starts at a larger stage; exact resume restores both
        # the original bucket inventory and saved curriculum cap.
        restored = BinarySFTBucketReader(
            root, buckets=("b_2k", "b_8k", "b_16k"), max_pack_tokens=8192, seed=17
        )
        restored.load_state_dict(saved)
        assert restored.max_pack_tokens == 8192
        actual = restored.next_packed_batch()
        assert expected[0] == actual[0]
        np.testing.assert_array_equal(expected[1], actual[1])
        np.testing.assert_array_equal(expected[2], actual[2])

        bad = dict(saved)
        bad["inventory"] = {"b_2k": {"0": 999}}
        try:
            restored.load_state_dict(bad)
        except ValueError as exc:
            assert "inventory" in str(exc)
        else:
            raise AssertionError("changed SFT inventory must fail closed")


def test_legacy_v2_cursor_survives_length_stage_transition(tmp_path: Path) -> None:
    root = tmp_path
    specs = {
        "b_2k": (np.arange(8, dtype=np.uint32) + 1, [0, 4, 8], [0, 2 << 42]),
        "b_8k": (np.arange(8, dtype=np.uint32) + 11, [0, 4, 8], [0, 2 << 42]),
        "b_16k": (np.arange(8, dtype=np.uint32) + 21, [0, 4, 8], [0, 2 << 42]),
        "b_32k": (np.arange(8, dtype=np.uint32) + 31, [0, 4, 8], [0, 2 << 42]),
        "b_64k": (np.arange(8, dtype=np.uint32) + 41, [0, 4, 8], [0, 2 << 42]),
        "b_128k": (np.arange(8, dtype=np.uint32) + 51, [0, 4, 8], [0, 2 << 42]),
        "b_256k": (np.arange(8, dtype=np.uint32) + 61, [0, 4, 8], [0, 2 << 42]),
    }
    buckets = {}
    for name, (ids, offsets, difficulty) in specs.items():
        ids.tofile(root / f"{name}.ids.bin")
        np.ones(len(ids), dtype=np.uint8).tofile(root / f"{name}.mask.bin")
        np.save(root / f"{name}.offsets.npy", np.asarray(offsets, dtype=np.int64))
        np.save(root / f"{name}.difficulty.npy", np.asarray(difficulty, dtype=np.int64))
        buckets[name] = {
            "ids_file": f"{name}.ids.bin", "mask_file": f"{name}.mask.bin",
            "offsets_file": f"{name}.offsets.npy", "difficulty_file": f"{name}.difficulty.npy",
        }
    (root / "manifest.json").write_text(__import__("json").dumps({
        "schema": "atsa-sft-v3-bin-v3", "difficulty_curriculum_version": 2,
        "buckets": buckets, "val": {},
    }), encoding="utf-8")
    reader = BinarySFTBucketReader(root, max_pack_tokens=8192, seed=3)
    reader.load_state_dict({
        "curriculum_version": 2,
        "buckets": list(specs),
        "inventory": {name: 2 for name in specs},
        "bucket_cursors": {name: 0 for name in specs},
        "bucket_epochs": {name: 0 for name in specs},
        "active_buckets": ["b_2k", "b_8k", "b_16k", "b_32k", "b_64k"],
        "repeat_difficulty_tier": 0,
        "max_pack_tokens": 65536,
        "max_difficulty_tier": 2,
        "source_manifest_hash": reader._source_manifest_hash,
        "source_file_fingerprints": reader._source_file_fingerprints,
        "seed": 3,
    })
    reader.set_curriculum(65536, 2)
    reader.bucket_cursors["b_64k"] = 1
    saved_position = reader.bucket_cursors["b_64k"]
    reader.set_curriculum(131072, 2)
    assert reader.bucket_cursors["b_64k"] == saved_position
    expected_new_bucket_start = int(np.searchsorted(
        reader.difficulty_scores["b_128k"], 2 << 42, side="left"
    ))
    assert reader.bucket_cursors["b_128k"] == expected_new_bucket_start
    assert reader.active_buckets == set(specs)
    assert 1 in reader.eligible_indices["b_64k"]
    assert 1 in reader.eligible_indices["b_128k"]
    lengths, ids, masks = reader.next_packed_batch()
    assert 46 in ids.tolist()  # next row of 64K bucket is preserved, not replayed
    assert 57 in ids.tolist()  # newly active 128K bucket seeks to tier boundary
    # The checkpoint's post-batch state must be restorable without shifting that order.
    state_after = reader.state_dict()
    state_after["curriculum_version"] = 2
    state_after.pop("cohort_inventory", None)
    restored = BinarySFTBucketReader(root, max_pack_tokens=8192, seed=3)
    restored.load_state_dict(state_after)
    restored.set_curriculum(131072, 2)
    expected = reader.next_packed_batch()
    actual = restored.next_packed_batch()
    assert expected[0] == actual[0]
    np.testing.assert_array_equal(expected[1], actual[1])
    np.testing.assert_array_equal(expected[2], actual[2])


def test_binary_reader_rejects_changed_source_files(tmp_path: Path) -> None:
    root = tmp_path
    (root / "b_2k.ids.bin").write_bytes(np.asarray([10, 11, 12], dtype=np.uint32).tobytes())
    (root / "b_2k.mask.bin").write_bytes(np.asarray([0, 1, 1], dtype=np.uint8).tobytes())
    np.save(root / "b_2k.offsets.npy", np.asarray([0, 3], dtype=np.int64))
    np.save(root / "b_2k.difficulty.npy", np.asarray([0], dtype=np.int64))
    identity = _save_identity_arrays(root, "b_2k", 1)
    (root / "manifest.json").write_text(
        __import__("json").dumps({"difficulty_curriculum_version": 3, "buckets": {"b_2k": {
            "ids_file": "b_2k.ids.bin", "mask_file": "b_2k.mask.bin",
            "offsets_file": "b_2k.offsets.npy", "difficulty_file": "b_2k.difficulty.npy", **identity
        }}}), encoding="utf-8"
    )
    saved = BinarySFTBucketReader(root, buckets=("b_2k",), max_pack_tokens=8192).state_dict()
    (root / "b_2k.ids.bin").write_bytes(np.asarray([10, 99, 12], dtype=np.uint32).tobytes())
    changed = BinarySFTBucketReader(root, buckets=("b_2k",), max_pack_tokens=8192)
    try:
        changed.load_state_dict(saved)
    except ValueError as exc:
        assert "source files changed" in str(exc)
    else:
        raise AssertionError("changed SFT source files must fail closed")


def test_reader_does_not_recurse_when_current_tier_has_no_eligible_rows(tmp_path: Path) -> None:
    root = tmp_path
    np.asarray([1, 2, 3], dtype=np.uint32).tofile(root / "b_2k.ids.bin")
    np.asarray([0, 1, 1], dtype=np.uint8).tofile(root / "b_2k.mask.bin")
    np.save(root / "b_2k.offsets.npy", np.asarray([0, 3], dtype=np.int64))
    np.save(root / "b_2k.difficulty.npy", np.asarray([1 << 42], dtype=np.int64))
    identity = _save_identity_arrays(root, "b_2k", 1)
    (root / "manifest.json").write_text(
        __import__("json").dumps({"difficulty_curriculum_version": 3, "buckets": {"b_2k": {
            "ids_file": "b_2k.ids.bin", "mask_file": "b_2k.mask.bin",
            "offsets_file": "b_2k.offsets.npy", "difficulty_file": "b_2k.difficulty.npy", **identity
        }}}), encoding="utf-8"
    )
    reader = BinarySFTBucketReader(root, buckets=("b_2k",), max_pack_tokens=8192)
    with __import__("pytest").raises(RuntimeError, match="No real SFT windows"):
        reader.set_curriculum(8192, max_difficulty_tier=0)


def test_sft_resume_config_captures_training_semantics(tmp_path: Path) -> None:
    original = Namespace(
        start_step=500, resume_checkpoint=None, weights_only_resume=False,
        out_dir=tmp_path / "run", max_steps=9000, stage_steps=1500,
        lr=1.2e-5, seed=20261216, adaptive_k=False, early_stop_eps=0.0, bf16_stochastic_round=True,
    )
    config = _sft_resume_config(original)
    resumed = Namespace(
        start_step=1000, resume_checkpoint=tmp_path / "run" / "step-000500",
        weights_only_resume=False, out_dir=tmp_path / "run", max_steps=9000,
        stage_steps=1500, lr=1.2e-5, seed=20261216,
        adaptive_k=False, early_stop_eps=0.0, bf16_stochastic_round=True,
    )
    assert config == _sft_resume_config(resumed)
    resumed.max_steps = 10000
    assert not _sft_resume_config_matches(config, resumed)
    resumed.max_steps = 9000
    resumed.adaptive_k = True
    assert not _sft_resume_config_matches(config, resumed)
    resumed.adaptive_k = False
    resumed.early_stop_eps = 0.025
    assert not _sft_resume_config_matches(config, resumed)
    legacy_fields = {"adaptive_k", "early_stop_eps", "bf16_stochastic_round"}
    legacy_config = resume_config_with_rounding({k: v for k, v in config.items() if k not in legacy_fields})
    assert not _sft_resume_config_matches(legacy_config, resumed)
    resumed.bf16_stochastic_round = False
    assert _sft_resume_config_matches(legacy_config, resumed)
    resumed.max_steps = 10000
    assert not _sft_resume_config_matches(legacy_config, resumed)


def test_completed_validation_clears_pending_step_except_for_exported_parents(tmp_path, monkeypatch) -> None:
    from src import runtime_config

    parents = tmp_path / "parents"
    monkeypatch.setattr(runtime_config, "PARENTS_ROOT", parents)
    pending = {"step": 10, "validation_pending_step": 10}
    for checkpoint in (tmp_path / "run", parents / "export"):
        checkpoint.mkdir(parents=True)
        manifest = checkpoint / "manifest.json"
        manifest.write_text(json.dumps(pending))
        _record_checkpoint_validation(checkpoint, {"loss": 1.0})
        result = json.loads(manifest.read_text())
        if checkpoint.parent == parents:
            assert result == pending
        else:
            assert result == {"step": 10, "validation_pending_step": 0, "validation_metrics": {"loss": 1.0}}


def test_sft_load_promotes_fp32_gates_before_checkpoint_copy() -> None:
    from torch import nn

    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Parameter(torch.zeros(3, dtype=torch.bfloat16))
            self.body = nn.Parameter(torch.zeros(3, dtype=torch.bfloat16))

        def promote_precision_gates_fp32(self) -> int:
            self.gate.data = self.gate.data.float()
            return self.gate.numel()

    model = Tiny()
    state = {
        "gate": torch.tensor([1.0 / 3.0, 1.0 / 7.0, 1.0 / 11.0], dtype=torch.float32),
        "body": torch.ones(3, dtype=torch.bfloat16),
    }
    assert not torch.equal(state["gate"], state["gate"].bfloat16().float())
    assert _load_sft_language_state(model, state) == (3, [])
    assert model.gate.dtype == torch.float32
    assert torch.equal(model.gate, state["gate"])
    assert torch.equal(model.body, state["body"])
    partial = {"body": state["body"]}
    assert _load_sft_language_state(Tiny(), partial) == (3, ["gate"])
    with pytest.raises(RuntimeError, match="gate"):
        _load_sft_language_state(Tiny(), partial, exact_resume=True)


def test_exact_resume_rejects_pre_curriculum_optimizer_checkpoint() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    source = (repo_root / "stages/stage2_omni_sft/train_sft_v3_var_k.py").read_text(encoding="utf-8")
    assert 'candidate.get("version", 0)) < 3' in source
    assert "optimizer checkpoint predates the joint difficulty curriculum" in source


def test_curriculum_stages_and_adaptive_k_schedule_stay_within_bptt_depth() -> None:
    assert DIFFICULTY_TIER_STAGES == (0, 1, 2, 3, 3, 3)
    assert [curriculum_stage(step, 1500) for step in (1, 1500, 1501, 9000)] == [0, 0, 1, 5]
    fixed_cycle, fixed_eps = resolve_training_loop_schedule(
        adaptive_k=False, bptt_loops=4, max_loops=8, early_stop_eps=None
    )
    assert fixed_cycle == (1, 2, 4, 2)
    assert fixed_eps == 0.0
    adap_cycle, adap_eps = resolve_training_loop_schedule(
        adaptive_k=True, bptt_loops=4, max_loops=8, early_stop_eps=None
    )
    assert adap_cycle == (1, 4, 4, 4)
    assert max(adap_cycle) <= 4
    assert adap_eps == 0.025


def test_sft_adaptive_schedule_changes_depth_at_64k_and_keeps_cycle_cursor() -> None:
    args = Namespace(
        adaptive_k=True, bptt_loops=4, bptt_loops_64k=2, max_loops=3, early_stop_eps=0.01,
    )
    short, long, eps = resolve_training_loop_schedules(args)
    assert short == (1, 3, 3, 3)
    assert long == (1, 2, 2, 2)
    assert eps == 0.01
    _, cursor = schedule_microbatch_loops(short, cursor=1, count=2)
    assert schedule_microbatch_loops(long, cursor, count=4) == ((2, 1, 2, 2), 7)


def test_difficulty_reader_merges_length_buckets_without_regressing_order(tmp_path: Path) -> None:
    root = tmp_path
    specs = {
        "b_2k": ([1, 2, 3], [0, 1, 1], [0]),
        "b_8k": ([4, 5], [0, 1], [0]),
    }
    buckets = {}
    for name, (ids, masks, scores) in specs.items():
        np.asarray(ids, dtype=np.uint32).tofile(root / f"{name}.ids.bin")
        np.asarray(masks, dtype=np.uint8).tofile(root / f"{name}.mask.bin")
        np.save(root / f"{name}.offsets.npy", np.asarray([0, len(ids)], dtype=np.int64))
        np.save(root / f"{name}.difficulty.npy", np.asarray(scores, dtype=np.int64))
        identity = _save_identity_arrays(root, name, len(scores))
        buckets[name] = {
            "ids_file": f"{name}.ids.bin",
            "mask_file": f"{name}.mask.bin",
            "offsets_file": f"{name}.offsets.npy",
            "difficulty_file": f"{name}.difficulty.npy",
            **identity,
        }
    (root / "manifest.json").write_text(
        __import__("json").dumps({"difficulty_curriculum_version": 3, "buckets": buckets}),
        encoding="utf-8",
    )

    reader = BinarySFTBucketReader(root, buckets=tuple(specs), max_pack_tokens=8192)
    reader.set_curriculum(8192, max_difficulty_tier=0)
    lengths, ids, _mask = reader.next_packed_batch()
    assert ids.tolist() == [1, 2, 3, 4, 5]
    assert lengths == [3, 2]
    state = reader.state_dict()
    restored = BinarySFTBucketReader(root, buckets=tuple(specs), max_pack_tokens=8192)
    restored.load_state_dict(state)
    with __import__("pytest").raises(ValueError, match="difficulty curriculum"):
        restored.load_state_dict({**state, "curriculum_version": 1})


def test_sft_splits_are_identity_stable_and_stage_cohorts_require_real_context() -> None:
    assert sft_stage_cohort(3, 32769, 3)
    assert not sft_stage_cohort(3, 32768, 3)
    assert not sft_stage_cohort(3, 65536, 4)
    source_rows = [
        {
            "row_index": index,
            "source_dataset": "source",
            "sample_id": f"sample-{index}",
            "max_window_stage": 3,
            "max_difficulty_tier": 3,
        }
        for index in range(1000)
    ]
    assignments = assign_sft_splits(source_rows)
    assert set(assignments.values()) == {"train", "val", "test"}
    assert sum(split == "val" for split in assignments.values()) == 100
    assert sum(split == "test" for split in assignments.values()) == 100


def test_validation_cohort_filters_binary_windows_by_real_length_and_tier(tmp_path: Path) -> None:
    from stages.stage2_omni_sft.train_sft_v3_var_k import BinarySFTBucketReader

    ids = np.arange(1, 11, dtype=np.uint32)
    mask = np.ones(10, dtype=np.uint8)
    offsets = np.asarray([0, 4, 7, 10], dtype=np.int64)
    difficulty = np.asarray([(0 << 42) | 1, (1 << 42) | 1, (3 << 42) | 1], dtype=np.int64)
    for name in ("val_b_2k",):
        ids.tofile(tmp_path / f"{name}.ids.bin")
        mask.tofile(tmp_path / f"{name}.mask.bin")
        np.save(tmp_path / f"{name}.offsets.npy", offsets)
        np.save(tmp_path / f"{name}.difficulty.npy", difficulty)
        np.save(tmp_path / f"{name}.domains.npy", np.zeros(3, dtype=np.uint16))
        np.save(tmp_path / f"{name}.source_rows.npy", np.asarray([10, 11, 12], dtype=np.int64))
        np.save(tmp_path / f"{name}.window_indices.npy", np.asarray([0, 0, 0], dtype=np.int32))
        np.save(tmp_path / f"{name}.window_counts.npy", np.ones(3, dtype=np.int32))
    (tmp_path / "manifest.json").write_text(
        __import__("json").dumps(
            {
                "difficulty_curriculum_version": 3,
                "buckets": {
                    "b_2k": {
                        "ids_file": "val_b_2k.ids.bin",
                        "mask_file": "val_b_2k.mask.bin",
                        "offsets_file": "val_b_2k.offsets.npy",
                        "difficulty_file": "val_b_2k.difficulty.npy",
                        "domains_file": "val_b_2k.domains.npy",
                        "source_rows_file": "val_b_2k.source_rows.npy",
                        "window_indices_file": "val_b_2k.window_indices.npy",
                        "window_counts_file": "val_b_2k.window_counts.npy",
                        "episodes": 3,
                    }
                },
                "validation": {"validation_b_2k": {
                    "episodes": 3,
                    "ids_file": "val_b_2k.ids.bin",
                    "mask_file": "val_b_2k.mask.bin",
                    "offsets_file": "val_b_2k.offsets.npy",
                    "difficulty_file": "val_b_2k.difficulty.npy",
                    "domains_file": "val_b_2k.domains.npy",
                    "source_rows_file": "val_b_2k.source_rows.npy",
                    "window_indices_file": "val_b_2k.window_indices.npy",
                    "window_counts_file": "val_b_2k.window_counts.npy",
                }},
                "test": {"test_b_2k": {
                    "episodes": 3,
                    "ids_file": "val_b_2k.ids.bin",
                    "mask_file": "val_b_2k.mask.bin",
                    "offsets_file": "val_b_2k.offsets.npy",
                    "difficulty_file": "val_b_2k.difficulty.npy",
                    "domains_file": "val_b_2k.domains.npy",
                    "source_rows_file": "val_b_2k.source_rows.npy",
                    "window_indices_file": "val_b_2k.window_indices.npy",
                    "window_counts_file": "val_b_2k.window_counts.npy",
                }},
            }
        ),
        encoding="utf-8",
    )
    reader = BinarySFTBucketReader(tmp_path, buckets=("b_2k",), max_pack_tokens=8192)
    batches = reader.evaluation_batches(0, "validation")
    assert [batch[2] for batch in batches] == [[4]]
    assert batches[0][4][0]["source_row"] == 10
    test_batches = reader.evaluation_batches(0, "test")
    assert [batch[2] for batch in test_batches] == [[4]]
    assert test_batches[0][4][0]["source_row"] == 10


def test_validation_batches_pack_up_to_stage_seq_len_without_cross_episode_leak(tmp_path: Path) -> None:
    from stages.stage2_omni_sft.train_sft_v3_var_k import BinarySFTBucketReader

    ep1 = np.arange(100, 3100, dtype=np.uint32)   # 3000 tokens
    ep2 = np.arange(5000, 9500, dtype=np.uint32)  # 4500 tokens -> packs with ep1 (7500 <= 8192)
    ep3 = np.arange(10000, 12000, dtype=np.uint32)  # 2000 tokens -> spills to batch 2 (9500 > 8192)
    ids = np.concatenate([ep1, ep2, ep3])
    mask = np.zeros(ids.size, dtype=np.uint8)
    mask[2998:3000] = 1
    mask[3000] = 1  # first token of ep2 (must NOT be predicted by last token of ep1!)
    mask[3002:3005] = 1
    mask[7501:7504] = 1
    offsets = np.asarray([0, 3000, 7500, 9500], dtype=np.int64)
    difficulty = np.asarray([0, 0, 0], dtype=np.int64)
    ids.tofile(tmp_path / "val_pack.ids.bin")
    mask.tofile(tmp_path / "val_pack.mask.bin")
    np.save(tmp_path / "val_pack.offsets.npy", offsets)
    np.save(tmp_path / "val_pack.difficulty.npy", difficulty)
    np.save(tmp_path / "val_pack.domains.npy", np.zeros(3, dtype=np.uint16))
    np.save(tmp_path / "val_pack.source_rows.npy", np.asarray([1, 2, 3], dtype=np.int64))
    np.save(tmp_path / "val_pack.window_indices.npy", np.zeros(3, dtype=np.int32))
    np.save(tmp_path / "val_pack.window_counts.npy", np.ones(3, dtype=np.int32))
    entry = {
        "episodes": 3,
        "ids_file": "val_pack.ids.bin",
        "mask_file": "val_pack.mask.bin",
        "offsets_file": "val_pack.offsets.npy",
        "difficulty_file": "val_pack.difficulty.npy",
        "domains_file": "val_pack.domains.npy",
        "source_rows_file": "val_pack.source_rows.npy",
        "window_indices_file": "val_pack.window_indices.npy",
        "window_counts_file": "val_pack.window_counts.npy",
    }
    (tmp_path / "manifest.json").write_text(
        __import__("json").dumps(
            {
                "difficulty_curriculum_version": 3,
                "buckets": {"b_8k": entry},
                "validation": {"validation_b_8k": entry},
                "test": {"test_b_8k": entry},
            }
        ),
        encoding="utf-8",
    )
    reader = BinarySFTBucketReader(tmp_path, buckets=("b_8k",), max_pack_tokens=8192)
    batches = reader.evaluation_batches(0, "validation")
    assert [batch[2] for batch in batches] == [[3000, 4500], [2000]]
    assert int(batches[0][0].numel()) == 7500 <= 8192
    # Boundary token 2999 (end of ep1) must never predict token 3000 (start of ep2)
    assert not bool(batches[0][1][2999].item())
    assert batches[0][3].tolist() == [3098, 3099, 5002, 5003, 5004]


def test_sft_packer_builds_identity_disjoint_splits_and_window_metadata(tmp_path: Path, monkeypatch) -> None:
    from tools import pack_sft_v3_tokens as packer

    class CharTokenizer:
        def encode(self, text, *, add_special_tokens=False):
            return [ord(character) for character in text]

    monkeypatch.setattr(packer, "_init_worker", lambda _tokenizer_dir, _max_tokens: None)
    monkeypatch.setattr(packer, "_WORKER_TOK", CharTokenizer())
    monkeypatch.setattr(packer, "_WORKER_MAX_TOKENS", 262144)
    source_dir = tmp_path / "candidate"
    output_dir = tmp_path / "packed"
    source_dir.mkdir()
    rows = [
        {
            "source_dataset": "unit-test",
            "sample_id": f"sample-{index}",
            "domain": "formal_logic",
            "messages": [
                {"role": "system", "content": "Answer directly."},
                {"role": "user", "content": f"Question {index} asks for a short result."},
                {"role": "assistant", "content": f"Result {index}."},
            ],
        }
        for index in range(100)
    ]
    (source_dir / "episodes.jsonl").write_text(
        "\n".join(__import__("json").dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    manifest = packer.pack_sft_v3(
        source_dir, output_dir, tmp_path / "unused-tokenizer", workers=1
    )

    assert manifest["split_rows"] == {"train": 80, "val": 10, "test": 10}
    source_samples = [
        __import__("json").loads(line)
        for line in (output_dir / "source_samples.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(source_samples) == 100
    assert {sample["split"] for sample in source_samples} == {"train", "val", "test"}
    train_ids = {
        __import__("json").loads(line)["sample_id"]
        for line in (output_dir / "train_b_2k.jsonl").read_text(encoding="utf-8").splitlines()
    }
    val_ids = {
        __import__("json").loads(line)["sample_id"]
        for line in (output_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()
    }
    test_ids = {
        __import__("json").loads(line)["sample_id"]
        for line in (output_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert len(train_ids) == 80 and len(val_ids) == 10 and len(test_ids) == 10
    assert not train_ids & val_ids and not train_ids & test_ids and not val_ids & test_ids
    val_meta = manifest["validation"]["b_2k"]
    assert val_meta["episodes"] == 10
    assert val_meta["source_rows_file"] == "val_b_2k.source_rows.npy"
    source_windows = np.load(output_dir / val_meta["source_rows_file"])
    np.testing.assert_array_equal(np.sort(source_windows), np.asarray(sorted(
        sample["row_index"] for sample in source_samples if sample["split"] == "val"
    )))


def test_split_sft_windows_keep_tools_without_a_repeated_anchor() -> None:
    from tools.pack_sft_v3_tokens import split_ultra_long_messages_on_turn_boundaries

    class CharTokenizer:
        def encode(self, text, *, add_special_tokens=False):
            return [ord(character) for character in text]

    messages = [{"role": "user", "content": "A long question " + "x" * 180}]
    messages.extend({"role": "assistant", "content": f"Reply {index}"} for index in range(12))
    windows = split_ultra_long_messages_on_turn_boundaries(
        CharTokenizer(), messages, "TOOL_SCHEMA", 256,
    )
    assert len(windows) > 1
    for ids, mask, _n_asst, _n_tool in windows:
        assert "TOOL_SCHEMA" in "".join(chr(token) for token in ids)
        assert "TOOL_SCHEMA" not in "".join(chr(token) for token in ids[mask.astype(bool)])


def test_windowed_replies_match_naive_supervision_once_even_at_capacity() -> None:
    from tools.pack_sft_v3_tokens import split_ultra_long_messages_on_turn_boundaries

    class CharTokenizer:
        def encode(self, text, *, add_special_tokens=False):
            return list(map(ord, text))

    rng = np.random.default_rng(872)
    for _ in range(64):
        budget = int(rng.integers(160, 480))
        tools = "TOOL_SCHEMA"
        schema = f"<|im_start|>system\n<tools>\n{tools}\n</tools><|im_end|>\n"
        header = "<|im_start|>assistant\n"
        end = "<|im_end|>"
        capacity = budget - len(schema + header + end + "\n")
        messages = [{"role": "system", "content": "S" * 90}]
        expected = ""
        for i in range(15):
            role = "user" if i % 3 == 0 else "tool"
            messages.append({"role": role, "content": "X" * int(rng.integers(1, budget + 20))})
            size = capacity if i % 4 == 0 else int(rng.integers(1, capacity))
            text = chr(97 + i) * size
            supervise = i % 5 != 2
            messages.append({"role": "assistant", "content": text, "loss": supervise})
            if supervise:
                expected += text + end
        windows = split_ultra_long_messages_on_turn_boundaries(CharTokenizer(), messages, tools, budget)
        actual = ""
        for ids, mask, _, _ in windows:
            assert len(ids) <= budget
            assert tools in "".join(map(chr, ids))
            actual += "".join(map(chr, ids[mask.astype(bool)]))
        assert actual == expected


def test_sft_v3_scripts_compile_and_no_heldout_in_phase2b() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    py_compile.compile(str(repo_root / "tools/pack_sft_v3_tokens.py"), doraise=True)
    py_compile.compile(str(repo_root / "stages/stage2_omni_sft/train_sft_v3_var_k.py"), doraise=True)

    from tools.phase2b_sources import PHASE2B_SFT_SOURCE_IDS

    for forbidden in ("arxivmath-0626", "arxivmath-1026", "arxivlean-0926"):
        assert forbidden not in PHASE2B_SFT_SOURCE_IDS

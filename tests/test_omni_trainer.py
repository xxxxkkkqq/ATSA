# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Host-only unit and contract tests for tools/train_omni_modal.py."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from safetensors.torch import save_file
import torch
from torch import nn

from src.omni_audio import AudioMerger
from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.omni_core import OmniLanguageEngine
from src.omni_model import OmniModalModel
from src.omni_talker import RVQ_BOOKS, RVQ_VOCAB, TalkerBlock
from src.omni_vision import OmniVisionBranch
from tools import train_omni_modal as trainer
from tools import train_phase2b_curriculum as curriculum


def _build_meta_omni_and_talker() -> tuple[OmniModalModel, nn.Module]:
    """Construct exact OmniModalModel and SpeechTalker parameter trees on meta device."""
    with torch.device("meta"):
        engine = OmniLanguageEngine()
        vision = OmniVisionBranch()

        audio = nn.Module()
        audio.encoder = nn.Linear(8, 8, dtype=torch.bfloat16)
        audio.merger = AudioMerger()

        omni = OmniModalModel(engine=engine, vision=vision, audio=audio)

        talker = nn.Module()
        talker.cond_proj = nn.Linear(1024, 768, bias=False, dtype=torch.bfloat16)
        talker.code_embeds = nn.ModuleList(
            [nn.Embedding(RVQ_VOCAB + 2, 768, dtype=torch.bfloat16) for _ in range(RVQ_BOOKS)]
        )
        talker.blocks = nn.ModuleList([TalkerBlock(768) for _ in range(2)])
        talker.depth_mlp = nn.ModuleList(
            [nn.Linear(768, RVQ_VOCAB, bias=False, dtype=torch.bfloat16) for _ in range(RVQ_BOOKS)]
        )
        talker.norm = nn.RMSNorm(768, eps=1e-6, dtype=torch.bfloat16)
        talker.mimi = nn.Linear(8, 8, dtype=torch.float32)

    return omni, talker


def _trainable_names(module: nn.Module) -> set[str]:
    return {name for name, param in module.named_parameters() if param.requires_grad}


class OmniTrainerPhaseInvariantTest(unittest.TestCase):
    def test_phase1_freezes_thinker_and_encoders_trains_mergers_and_readers(self):
        omni, talker = _build_meta_omni_and_talker()
        param_groups, trainable = trainer.configure_phase_parameters(
            omni, talker, phase=1, lr=1e-4, thinker_lr=0.0
        )

        self.assertEqual(len(param_groups), 1)
        self.assertEqual(param_groups[0]["lr"], 1e-4)

        omni_trainable = _trainable_names(omni)
        expected_omni_trainable = (
            {f"vision.merger.{n}" for n, _ in omni.vision.merger.named_parameters()}
            | {f"audio.merger.{n}" for n, _ in omni.audio.merger.named_parameters()}
            | {f"reader_sweep1.{n}" for n, _ in omni.reader_sweep1.named_parameters()}
            | {f"reader_sweep2.{n}" for n, _ in omni.reader_sweep2.named_parameters()}
        )
        self.assertEqual(omni_trainable, expected_omni_trainable)
        self.assertEqual(_trainable_names(talker), set())
        self.assertEqual(len(trainable), len(expected_omni_trainable))

        # Encoders and Thinker must remain frozen
        self.assertFalse(any(p.requires_grad for p in omni.engine.parameters()))
        self.assertFalse(any(p.requires_grad for p in omni.vision.patch_embed.parameters()))
        self.assertFalse(any(p.requires_grad for p in omni.vision.pos_embed.parameters()))
        self.assertFalse(any(p.requires_grad for p in omni.vision.blocks.parameters()))
        self.assertFalse(any(p.requires_grad for p in omni.audio.encoder.parameters()))
        self.assertFalse(any(p.requires_grad for p in talker.mimi.parameters()))

    def test_phase1_supports_configurable_positive_thinker_lr(self):
        omni, talker = _build_meta_omni_and_talker()
        param_groups, _ = trainer.configure_phase_parameters(
            omni, talker, phase=1, lr=1e-4, thinker_lr=1e-6
        )
        self.assertEqual(len(param_groups), 2)
        self.assertEqual(param_groups[0]["lr"], 1e-4)
        self.assertEqual(param_groups[1]["lr"], 1e-6)
        self.assertTrue(all(p.requires_grad for p in omni.engine.parameters()))
        self.assertFalse(any(p.requires_grad for p in omni.vision.blocks.parameters()))
        self.assertFalse(any(p.requires_grad for p in omni.audio.encoder.parameters()))

    def test_phase2_trains_thinker_mergers_and_readers_keeps_encoders_frozen(self):
        omni, talker = _build_meta_omni_and_talker()
        param_groups, trainable = trainer.configure_phase_parameters(
            omni, talker, phase=2, lr=1e-5, thinker_lr=5e-6
        )

        self.assertEqual(len(param_groups), 2)
        self.assertEqual(param_groups[0]["lr"], 1e-5)
        self.assertEqual(param_groups[1]["lr"], 5e-6)

        omni_trainable = _trainable_names(omni)
        expected_omni_trainable = (
            {f"engine.{n}" for n, _ in omni.engine.named_parameters()}
            | {f"vision.merger.{n}" for n, _ in omni.vision.merger.named_parameters()}
            | {f"audio.merger.{n}" for n, _ in omni.audio.merger.named_parameters()}
            | {f"reader_sweep1.{n}" for n, _ in omni.reader_sweep1.named_parameters()}
            | {f"reader_sweep2.{n}" for n, _ in omni.reader_sweep2.named_parameters()}
        )
        self.assertEqual(omni_trainable, expected_omni_trainable)
        self.assertEqual(_trainable_names(talker), set())
        self.assertEqual(len(trainable), len(expected_omni_trainable))

        self.assertFalse(any(p.requires_grad for p in omni.vision.patch_embed.parameters()))
        self.assertFalse(any(p.requires_grad for p in omni.vision.pos_embed.parameters()))
        self.assertFalse(any(p.requires_grad for p in omni.vision.blocks.parameters()))
        self.assertFalse(any(p.requires_grad for p in omni.audio.encoder.parameters()))
        self.assertFalse(any(p.requires_grad for p in talker.mimi.parameters()))

    def test_phase3_trains_only_talker_excluding_mimi_and_freezes_omni(self):
        omni, talker = _build_meta_omni_and_talker()
        param_groups, trainable = trainer.configure_phase_parameters(
            omni, talker, phase=3, lr=2e-5, thinker_lr=0.0
        )

        self.assertEqual(len(param_groups), 1)
        self.assertEqual(param_groups[0]["lr"], 2e-5)
        self.assertEqual(_trainable_names(omni), set())

        talker_trainable = _trainable_names(talker)
        expected_talker_trainable = {
            n for n, _ in talker.named_parameters() if not n.startswith("mimi.")
        }
        self.assertEqual(talker_trainable, expected_talker_trainable)
        self.assertEqual(len(trainable), len(expected_talker_trainable))
        self.assertFalse(any(p.requires_grad for p in talker.mimi.parameters()))


class OmniTrainerCliAndHostTest(unittest.TestCase):
    def test_cli_validation_rejects_invalid_combinations(self):
        base = ["--phase", "1", "--mode", "start", "--output-dir", "/tmp/omni-test"]
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                trainer.parse_args(["--phase", "4", "--mode", "start", "--output-dir", "/tmp/x"])
            with self.assertRaises(SystemExit):
                trainer.parse_args(["--phase", "1", "--mode", "resume", "--output-dir", "/tmp/x"])
            with self.assertRaises(SystemExit):
                trainer.parse_args([*base, "--unit", "tll-native-omni.service"])
            with self.assertRaises(SystemExit):
                trainer.parse_args([*base, "--maximum", "1073741824"])
            with self.assertRaises(SystemExit):
                trainer.parse_args(
                    ["--phase", "3", "--mode", "start", "--output-dir", "/tmp/x", "--thinker-lr", "1e-5"]
                )
            with self.assertRaises(SystemExit):
                trainer.parse_args([*base, "--max-updates", "0"])
            with self.assertRaises(SystemExit):
                trainer.parse_args([*base, "--lr", "0"])
            with self.assertRaises(SystemExit):
                trainer.parse_args(
                    [
                        "--phase",
                        "2",
                        "--mode",
                        "resume",
                        "--checkpoint-dir",
                        "/tmp/c1",
                        "--init-from-checkpoint",
                        "/tmp/c0",
                        "--output-dir",
                        "/tmp/out",
                    ]
                )

    def test_dry_run_host_config_check_and_resource_guard_hook(self):
        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            with (
                mock.patch("tools.resource_guard.verify_membership") as verify_mock,
                contextlib.redirect_stdout(stdout),
            ):
                rc = trainer.main(
                    [
                        "--phase",
                        "2",
                        "--mode",
                        "start",
                        "--output-dir",
                        tmp,
                        "--lr",
                        "1e-5",
                        "--thinker-lr",
                        "5e-6",
                        "--unit",
                        "tll-native-omni-test.service",
                        "--maximum",
                        "4294967296",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc, 0)
            verify_mock.assert_called_once_with("tll-native-omni-test.service", 4294967296)
            payload = json.loads(stdout.getvalue())
            self.assertTrue(payload["dry_run"])
            contract = payload["contract"]
            self.assertEqual(contract["schema"], "omni-training-contract-v1")
            self.assertEqual(contract["phase"], 2)
            self.assertEqual(contract["lr"], 1e-5)
            self.assertEqual(contract["thinker_lr"], 5e-6)
            self.assertEqual(contract["optimizer"], "adamw8bit")
            self.assertEqual(contract["grad_clip"], 1.0)

    def test_checkpoint_cadence_and_bounded_progress_log(self):
        self.assertFalse(trainer.should_save_checkpoint(0, 15000))
        self.assertTrue(trainer.should_save_checkpoint(1, 15000))
        self.assertFalse(trainer.should_save_checkpoint(2, 15000))
        self.assertTrue(trainer.should_save_checkpoint(2000, 15000))
        self.assertTrue(trainer.should_save_checkpoint(4000, 15000))
        self.assertTrue(trainer.should_save_checkpoint(10000, 15000))
        self.assertTrue(trainer.should_save_checkpoint(15000, 15000))
        self.assertFalse(trainer.should_save_checkpoint(14999, 15000))

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "progress.jsonl"
            trainer.append_progress(
                log_path,
                event="step",
                step=1,
                phase=1,
                loss=2.5,
                grad_norm=0.42,
                lr=1e-5,
                tokens_per_s=1234.5,
            )
            row = json.loads(log_path.read_text(encoding="utf-8").strip())
            self.assertEqual(row["step"], 1)
            self.assertEqual(row["phase"], 1)
            self.assertEqual(row["loss"], 2.5)
            self.assertEqual(row["grad_norm"], 0.42)
            self.assertEqual(row["lr"], 1e-5)
            self.assertEqual(row["tokens_per_s"], 1234.5)

    def test_warmstart_loads_subset_model_weights_cleanly(self):
        target = nn.Module()
        target.merger = nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
        target.backbone = nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
        nn.init.zeros_(target.merger.weight)
        nn.init.ones_(target.backbone.weight)

        expected_merger = torch.full((3, 4), 2.5, dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "step-00020000"
            ckpt.mkdir()
            save_file({"merger.weight": expected_merger}, str(ckpt / "model.safetensors"))
            (ckpt / "manifest.json").write_text(
                json.dumps({"schema": CHECKPOINT_SCHEMA, "phase": "phase-1"}),
                encoding="utf-8",
            )
            loaded = trainer.load_warmstart_model_weights(ckpt, target)
            self.assertEqual(loaded, 1)
            self.assertTrue(torch.equal(target.merger.weight, expected_merger))
            self.assertTrue(torch.equal(target.backbone.weight, torch.ones_like(target.backbone.weight)))

    def test_phase2b_curriculum_dry_run_and_stage_resume_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "phase2b-curriculum"
            s1_final = out_root / "stage1-32k/checkpoints/step-00006000"
            s1_final.mkdir(parents=True)
            (s1_final / "manifest.json").write_text(
                json.dumps({"schema": CHECKPOINT_SCHEMA, "cursor": {"step": 6000}}),
                encoding="utf-8",
            )
            (s1_final / "model.safetensors").write_bytes(b"ok")

            s2_mid = out_root / "stage2-64k/checkpoints/step-00002000"
            s2_mid.mkdir(parents=True)
            (s2_mid / "manifest.json").write_text(
                json.dumps({"schema": CHECKPOINT_SCHEMA, "cursor": {"step": 2000}}),
                encoding="utf-8",
            )
            (s2_mid / "model.safetensors").write_bytes(b"ok")

            stdout = io.StringIO()
            with (
                mock.patch("tools.resource_guard.verify_membership") as verify_mock,
                contextlib.redirect_stdout(stdout),
            ):
                rc = curriculum.main(
                    [
                        "--output-root",
                        str(out_root),
                        "--unit",
                        "tll-native-omni-phase2b-curriculum.service",
                        "--maximum",
                        "4294967296",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc, 0)
            verify_mock.assert_called_once_with(
                "tll-native-omni-phase2b-curriculum.service", 4294967296
            )
            payload = json.loads(stdout.getvalue())
            stages = payload["stages"]
            self.assertEqual([s["action"] for s in stages], ["skip", "resume", "start"])
            self.assertEqual(stages[1]["resume_checkpoint_dir"], str(s2_mid))
            self.assertEqual(
                stages[2]["init_from_checkpoint"],
                str(out_root / "stage2-64k/checkpoints/step-00004000"),
            )


if __name__ == "__main__":
    unittest.main()

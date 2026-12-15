# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Host and CUDA integration tests for src/omni_data.py and end-to-end Phase 1 training."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image
import torch

from src.omni_data import OmniShardDataset, _extract_episode_targets, decode_image_bytes
from src.omni_vision import IMAGE_PAD_ID
from tools.prepare_omni_dataset import (
    EncodedEpisode,
    write_packed_dataset,
)
from src.phase_trainer_common import append_progress


class OmniDataHostTest(unittest.TestCase):
    def test_extract_episode_targets_shifts_within_episode_boundaries(self):
        flat_ids = torch.tensor([10, 11, 12, 13, 20, 21, 22], dtype=torch.long)
        flat_mask = torch.tensor([False, False, True, True, False, True, True], dtype=torch.bool)
        pred_mask, targets = _extract_episode_targets(flat_ids, flat_mask, [0, 4, 7])
        self.assertEqual(pred_mask.tolist(), [False, True, True, False, True, True, False])
        self.assertEqual(targets.tolist(), [12, 13, 21, 22])

    def test_append_progress_rotates_when_exceeding_max_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "progress.jsonl"
            from src import phase_trainer_common as trainer

            orig_cap = trainer.MAX_LOG_BYTES
            try:
                trainer.MAX_LOG_BYTES = 200
                for step in range(1, 6):
                    append_progress(log_path, event="step", step=step, loss=1.5)
                self.assertTrue(log_path.exists())
                self.assertTrue(log_path.with_suffix(".jsonl.1").exists())
            finally:
                trainer.MAX_LOG_BYTES = orig_cap


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for OmniDataCudaTest")
class OmniDataCudaTest(unittest.TestCase):
    def test_cross_shard_packing_respects_image_and_episode_caps_with_prefetch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "dataset"
            grounded_dir = tmp_path / "grounded"
            grounded_dir.mkdir(parents=True, exist_ok=True)

            # Create a tiny grounded-epoch sqlite + images.pack with 1 PNG image
            import sqlite3

            buf = io.BytesIO()
            Image.new("RGB", (64, 64), color=(10, 200, 30)).save(buf, format="PNG")
            img_bytes = buf.getvalue()
            (grounded_dir / "images.pack").write_bytes(img_bytes)
            conn = sqlite3.connect(grounded_dir / "epoch.sqlite")
            conn.execute("CREATE TABLE assets (id INTEGER PRIMARY KEY, pos INTEGER, size INTEGER)")
            conn.execute("INSERT INTO assets (id, pos, size) VALUES (1, 0, ?)", (len(img_bytes),))
            conn.commit()
            conn.close()

            # Build 5 episodes across 2 shards (max_pack_tokens=60 forces multiple shards)
            episodes = []
            for i in range(5):
                ids = tuple([100, 101] + [IMAGE_PAD_ID] * 16 + [102, 103, 104, 105])
                mask = tuple([False] * 18 + [True] * 4)
                episodes.append(
                    EncodedEpisode(
                        episode_id=f"ep-{i}",
                        source_id="grounded-epoch",
                        item_id=f"item-{i}",
                        split="train",
                        modality="image",
                        input_ids=ids,
                        target_mask=mask,
                        supervised_ranges=((18, 22),),
                        image_anchors=16,
                        video_anchors=0,
                        audio_anchors=0,
                        media_refs=({"type": "image", "kind": "grounded-epoch", "asset_id": 1},),
                    )
                )
            write_packed_dataset(data_dir, episodes, phase=1, max_pack_tokens=60)

            ds = OmniShardDataset(
                data_dir,
                split="train",
                max_batch_tokens=8192,
                max_batch_images=2,
                max_batch_episodes=3,
                grounded_dir=grounded_dir,
            )
            try:
                self.assertGreaterEqual(len(ds.shards), 2)
                batches = list(
                    ds.iter_batches(
                        torch.device("cuda:0"),
                        shuffle=False,
                        infinite=False,
                        prefetch=2,
                        decode_workers=2,
                    )
                )
                # 5 episodes with max_batch_images=2 -> batches of [2, 2, 1] across shard boundaries
                self.assertEqual(
                    [b["packed"].cu_seqlens_i32.numel() - 1 for b in batches], [2, 2, 1]
                )
                for b in batches:
                    self.assertLessEqual(len(b["vision_inputs"]["videos_or_images"]), 2)
                    self.assertLessEqual(b["packed"].cu_seqlens_i32.numel() - 1, 3)

                # Verify early generator close cleans up prefetch thread cleanly
                gen = ds.iter_batches(
                    torch.device("cuda:0"), shuffle=True, infinite=True, prefetch=2
                )
                first = next(gen)
                self.assertIn("input_ids", first)
                gen.close()
            finally:
                ds.close()
    def test_decode_image_bytes_produces_valid_bf16_cuda_tensor(self):
        buf = io.BytesIO()
        Image.new("RGB", (100, 70), color=(120, 40, 200)).save(buf, format="PNG")
        tensor = decode_image_bytes(buf.getvalue(), device=torch.device("cuda:0"))
        self.assertEqual(tensor.device.type, "cuda")
        self.assertEqual(tensor.dtype, torch.bfloat16)
        self.assertEqual(tensor.ndim, 4)
        self.assertEqual(tensor.shape[:2], (3, 2))
        self.assertEqual(tensor.shape[2] % 32, 0)
        self.assertEqual(tensor.shape[3] % 32, 0)
        self.assertLessEqual(max(tensor.shape[2:]), 896)

    def test_shard_dataset_loads_real_image_video_audio_and_trains(self):
        with tempfile.TemporaryDirectory() as tmp:
            prep_dir = Path(tmp) / "prepared"
            out_dir = Path(tmp) / "run"

            prep_cmd = [
                sys.executable,
                "tools/prepare_omni_dataset.py",
                "--phase",
                "1",
                "--sources",
                "grounded-epoch,cauldron-ai2d,nextqa-mc,esc50-audio",
                "--max-per-source",
                "6",
                "--output-dir",
                str(prep_dir),
            ]
            res = subprocess.run(prep_cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            phase_dir = prep_dir / "phase-1"
            ds = OmniShardDataset(phase_dir, split="train", max_batch_tokens=4096)
            try:
                batches = list(ds.iter_batches(torch.device("cuda:0"), shuffle=False, infinite=False))
                self.assertGreaterEqual(len(batches), 1)
                first = batches[0]
                self.assertIsNotNone(first["vision_inputs"])
                self.assertIsNotNone(first["audio_inputs"])
                self.assertEqual(
                    first["targets"].numel(),
                    int(first["schedule"].loss_subindices.numel()),
                )
            finally:
                ds.close()

            # Run 2 real Stage 1 perception training steps end-to-end on CUDA
            train_cmd = [
                sys.executable,
                "stages/stage1_perception/train_stage1_perception.py",
                "--phase",
                "1",
                "--mode",
                "start",
                "--data-dir",
                str(phase_dir),
                "--output-dir",
                str(out_dir),
                "--max-updates",
                "2",
                "--val-interval",
                "2",
                "--lr",
                "1e-5",
            ]
            tres = subprocess.run(train_cmd, capture_output=True, text=True, check=False)
            self.assertEqual(tres.returncode, 0, msg=tres.stderr)
            lines = [
                json.loads(line)
                for line in (out_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            events = [row["event"] for row in lines]
            self.assertIn("ready", events)
            self.assertIn("step", events)
            self.assertIn("checkpoint", events)
            step_rows = [row for row in lines if row["event"] == "step"]
            self.assertEqual(len(step_rows), 2)
            self.assertTrue(all(row["loss"] > 0.0 for row in step_rows))


if __name__ == "__main__":
    unittest.main()

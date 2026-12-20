# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Host tests for the ATSA code-only private GitHub snapshot exporter."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from tools.sync_private_code_repo import build_code_snapshot


class SyncPrivateCodeRepoTests(unittest.TestCase):
    def test_snapshot_includes_nested_code_and_excludes_all_docs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "snapshot"
            dest.mkdir()
            files = build_code_snapshot(dest)
            file_set = set(files)

            # Nested packages and stage trainers must be present
            self.assertIn("pyproject.toml", file_set)
            self.assertIn("src/core/blocks.py", file_set)
            self.assertIn("src/omni_core.py", file_set)
            self.assertIn("stages/stage1_perception/train_stage1_perception.py", file_set)
            self.assertIn("stages/stage2_omni_sft/train_frontier_cpt_var_k.py", file_set)
            self.assertIn("stages/stage2_omni_sft/train_sft_v3_var_k.py", file_set)
            self.assertIn("stages/stage4_rl/train_unified_rl.py", file_set)
            self.assertIn("src/rl_v3/sandbox.py", file_set)
            self.assertIn("tools/sync_private_code_repo.py", file_set)
            self.assertIn("tests/test_omni_trainer.py", file_set)

            # Deprecated Stage 2B pilot script and internal checkpoint manifest must stay excluded
            self.assertNotIn("stages/stage2_omni_sft/train_2b_curriculum.py", file_set)
            self.assertNotIn("models/parent-manifest.json", file_set)

            # Zero documentation, paper, or binary weight files
            for rel in files:
                p = Path(rel)
                self.assertNotIn(p.suffix.lower(), {".md", ".tex", ".pdf", ".safetensors", ".bin", ".sqlite"})
                self.assertNotIn(p.parts[0], {"docs", "paper", "legacy-archive", ".scratch"})
            self.assertNotIn("README.md", file_set)
            self.assertNotIn("PROGRESS.md", file_set)
            self.assertNotIn("AGENTS.md", file_set)

            # Project metadata must reflect ATSA rename
            pyproject_txt = (dest / "pyproject.toml").read_text(encoding="utf-8")
            self.assertIn('name = "atsa"', pyproject_txt)
            notice_txt = (dest / "NOTICE").read_text(encoding="utf-8")
            self.assertTrue(notice_txt.startswith("ATSA"))


if __name__ == "__main__":
    unittest.main()

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unit and CUDA integration tests for Stage 2C Sparse MoE Upcycling (`SubstepSwiGLUMoEBank` + planner + harness)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from src.omni_decode import CudaGraphGreedyDecode, IncrementalDecodeCache
from src.omni_inference import inference_context, next_token_logits
from src.omni_substep_moe import SubstepSwiGLUMoEBank
from stages.stage2_omni_sft import eval_harness as harness
from stages.stage2_omni_sft import planner
from tests.test_omni_decode import LanguageOnlyOmni
from tests.test_omni_long_context import _build_compact_cuda_engine

ROOT = Path(__file__).resolve().parents[1]


class MoePlannerAndHarnessHostTest(unittest.TestCase):
    def test_three_stage_curriculum_and_c0_continuous_cosine_schedule(self):
        self.assertEqual(
            [s.name for s in planner.STAGES],
            ["stage1-u1-32k", "stage2-u2-64k", "stage3-u3-256k"],
        )
        # C0 continuity at U1 -> U2 and U2 -> U3 boundaries
        s1, s2, s3 = planner.STAGES
        self.assertAlmostEqual(s1.base_lr_end, s2.base_lr_start, places=12)
        self.assertAlmostEqual(s2.base_lr_end, s3.base_lr_start, places=12)
        self.assertAlmostEqual(s1.moe_lr_end, s2.moe_lr_start, places=12)
        self.assertAlmostEqual(s2.moe_lr_end, s3.moe_lr_start, places=12)

        base_end, ctrl_end, moe_end = planner.cosine_stage_lrs(s1, 1000, 1000)
        self.assertAlmostEqual(base_end, s1.base_lr_end, places=12)
        self.assertAlmostEqual(ctrl_end, s1.ctrl_lr_end, places=12)
        self.assertAlmostEqual(moe_end, s1.moe_lr_end, places=12)

    def test_eval_task_deduplication_and_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            rows = [
                {"task_id": "m1", "source_id": "s", "verifier": "math", "prompt": "Solve this problem: What is 2+2? Put your final answer in \\boxed{}.", "media_refs": []},
                {"task_id": "m1_dup", "source_id": "s", "verifier": "math", "prompt": "What is 2+2?", "media_refs": []},
                {"task_id": "m2", "source_id": "s", "verifier": "math", "prompt": "What is 3+5?", "media_refs": []},
                {"task_id": "c1", "source_id": "s", "verifier": "code_test", "prompt": "Write def add(a,b): ...", "media_refs": []},
                {"task_id": "c2", "source_id": "s", "verifier": "code_test", "prompt": "Write def mul(a,b): ...", "media_refs": []},
            ]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            selected = harness.select_eval_tasks(path, count=2, seed=42)
            self.assertEqual(len(selected), 4)
            harness.validate_eval_tasks(selected, 2)

    def test_stage2c_moe_upcycle_dry_run_plans_full_760m_epoch(self):
        if not (planner.STAGES[0] and Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-2b-32k").is_dir()):
            self.skipTest("prepared-v3 phase-2b shards not mounted")
        with tempfile.TemporaryDirectory() as tmp:
            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "stages/stage2_omni_sft/train_2c_moe_upcycle.py"),
                    "--output-root",
                    str(Path(tmp) / "dry-out"),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(res.stdout)
            self.assertTrue(payload["dry_run"])
            self.assertGreater(payload["grand_total_input_tokens"], 750_000_000)
            self.assertEqual(len(payload["stages"]), 3)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for SubstepSwiGLUMoEBank tests")
class SubstepMoeCudaTest(unittest.TestCase):
    def test_zero_init_identity_wakeup_and_incremental_decode_parity(self):
        device = torch.device("cuda:0")
        engine = _build_compact_cuda_engine(device, seed=20261208)
        omni = LanguageOnlyOmni(engine)
        prompts = [list(range(1, 20)), list(range(30, 44))]

        with inference_context(omni):
            dense_logits = next_token_logits(omni, prompts, logits_dtype="fp32")

        bank: SubstepSwiGLUMoEBank = engine.attach_sweep2_moe(
            num_experts=8, top_k=2, expert_dim=64, route_scale=2.0, bias_lr=1e-2, seed=20261208
        )
        # Zero-init down_proj preserves exact functional equivalence at step 0
        with inference_context(omni):
            zero_moe_logits = next_token_logits(omni, prompts, logits_dtype="fp32")
        torch.testing.assert_close(zero_moe_logits, dense_logits, rtol=0.0, atol=0.0)

        # Wake up experts with non-zero down_proj and well-separated bias margin, then verify decode parity
        with torch.no_grad():
            margin = torch.linspace(-1.5, 1.5, bank.num_experts, device=device)
            for blk in bank.blocks:
                blk.substep_bias.copy_(margin.unsqueeze(0).expand_as(blk.substep_bias))
                blk.down_proj.normal_(mean=0.0, std=0.03)

        with inference_context(omni):
            cache = IncrementalDecodeCache(omni, max_new_tokens=8, logits_dtype="fp32", fused_norms=True)
            graph_cache = IncrementalDecodeCache(omni, max_new_tokens=8, logits_dtype="fp32", fused_norms=True)
            seqs = [list(p) for p in prompts]
            prefill_logits = cache.prefill(seqs)
            graph_cache.prefill(seqs)
            ref_prefill = next_token_logits(omni, seqs, logits_dtype="fp32")
            torch.testing.assert_close(prefill_logits, ref_prefill, rtol=0.05, atol=0.05)

            toks = torch.tensor([55, 66], dtype=torch.long, device=device)
            graph = CudaGraphGreedyDecode(graph_cache, toks)
            for s, t in zip(seqs, [55, 66], strict=True):
                s.append(t)
            eager_step = cache.step(toks)
            graph_top1 = graph.step(toks)
            ref_step = next_token_logits(omni, seqs, logits_dtype="fp32")
            torch.testing.assert_close(eager_step, ref_step, rtol=0.05, atol=0.05)
            torch.testing.assert_close(graph_top1, eager_step.argmax(-1), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

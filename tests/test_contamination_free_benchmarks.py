# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CPU-only unit & integration tests for contamination-free external benchmark suite."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from src.contamination_free_benchmarks import (
    DEFAULT_PREPARED_BENCHMARKS_DIR,
    IMAGE_ANCHOR_SPAN,
    OOD_AGENTIC_HARNESSES,
    SUITE_FILENAMES,
    _format_mmmu_pro_prompt_and_refs,
    encode_lcb_cases_compact,
    extract_gsm_symbolic_gold,
    extract_verina_lean4_header_and_template,
    summarize_gsm_symbolic_scores,
)
from src.omni_data import MediaResolver
from src.rlvr_verifiers import (
    score_verifiable_task,
    verify_livebench_task,
    verify_livecodebench_task,
    verify_short_qa_or_mcq,
)
from tools.eval_contamination_free import main as eval_cf_main, render_contamination_free_markdown


class ContaminationFreeBenchmarksTest(unittest.TestCase):
    def test_mcq_10_options_without_pronoun_false_positives(self) -> None:
        self.assertEqual(verify_short_qa_or_mcq("\\boxed{H}", "H"), 1.0)
        self.assertEqual(verify_short_qa_or_mcq("(J) Rise of religious conflicts", "J"), 1.0)
        self.assertEqual(
            verify_short_qa_or_mcq("I think we can eliminate B; the final answer is G.", "G"),
            1.0,
        )
        # Must NOT false-match leading pronoun 'I' or article 'A'
        self.assertEqual(verify_short_qa_or_mcq("I think the correct answer is G.", "I"), 0.0)
        self.assertEqual(verify_short_qa_or_mcq("A careful check shows the choice: D", "A"), 0.0)
        self.assertEqual(verify_short_qa_or_mcq("A careful check shows the choice: D", "D"), 1.0)
        # Explicit <think> leak must always score 0.0 for Latent-CoT
        self.assertEqual(verify_short_qa_or_mcq("<think>let us check</think> \\boxed{H}", "H"), 0.0)

    def test_livebench_subtask_verifiers(self) -> None:
        self.assertEqual(
            verify_livebench_task(
                "After checking constraints:\n<solution>1, filmmaking, police-officer, journalist</solution>",
                "1, filmmaking, police-officer, journalist",
                subtask="zebra_puzzle",
            ),
            1.0,
        )
        self.assertEqual(
            verify_livebench_task(
                "Therefore the truth assignments are **no, yes, yes**.",
                "no, yes, yes",
                subtask="web_of_lies_v2",
            ),
            1.0,
        )
        self.assertEqual(
            verify_livebench_task(
                "Counting regions after the cuts yields **14**.",
                "14",
                subtask="spatial",
            ),
            1.0,
        )
        self.assertEqual(
            verify_livebench_task(
                "Matching each blank:\nAnswer: 1, 6, 7, 2, 3, 4, 5",
                "1,6,7,2,3,4,5",
                subtask="olympiad",
            ),
            1.0,
        )
        self.assertEqual(
            verify_livebench_task(
                "The remainder modulo 1000 is 025",
                "025",
                subtask="math_comp",
            ),
            1.0,
        )

    def test_livecodebench_stdin_and_functional_verifiers(self) -> None:
        stdin_cases = encode_lcb_cases_compact(
            [
                {"input": "3 5\n", "output": "8\n", "testtype": "stdin"},
                {"input": "10 -4\n", "output": "6\n", "testtype": "stdin"},
            ]
        )
        good_stdin = (
            "```python\nimport sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n```"
        )
        bad_stdin = (
            "```python\nimport sys\na, b = map(int, sys.stdin.read().split())\nprint(a - b)\n```"
        )
        self.assertEqual(verify_livecodebench_task(good_stdin, stdin_cases, timeout_seconds=5.0), 1.0)
        self.assertEqual(verify_livecodebench_task(bad_stdin, stdin_cases, timeout_seconds=5.0), 0.0)

        func_cases = encode_lcb_cases_compact(
            [
                {"input": "[[1, 2], [3, 4]]", "output": "[1, 4]", "testtype": "functional"},
                {"input": "[[5, 6, 7]]", "output": "[5, 7]", "testtype": "functional"},
            ]
        )
        good_func = (
            "```python\nclass Solution:\n"
            "    def zigzagTraversal(self, grid: List[List[int]]) -> List[int]:\n"
            "        flat = []\n"
            "        for r, row in enumerate(grid):\n"
            "            flat.extend(row if r % 2 == 0 else row[::-1])\n"
            "        return flat[::2]\n```"
        )
        task_obj = {
            "verifier": "livecodebench",
            "func_name": "zigzagTraversal",
            "lcb_test_cases": func_cases,
            "timeout_seconds": 5.0,
        }
        self.assertEqual(score_verifiable_task(task_obj, good_func), 1.0)

    def test_verina_lean4_template_and_kernel_verification(self) -> None:
        # Includes `-- !benchmark @start proof_aux` BEFORE `-- !benchmark @start proof`
        sample_verina = (
            "-- !benchmark @start import type=solution\n"
            "-- !benchmark @end import\n"
            "def doubleNat (n : Nat) : Nat := n + n\n"
            "@[reducible]\n"
            "def doubleNat_postcond (n : Nat) (res : Nat) : Prop := res = 2 * n\n"
            "-- !benchmark @start proof_aux\n"
            "-- !benchmark @end proof_aux\n"
            "theorem doubleNat_spec_satisfied (n : Nat) : doubleNat_postcond n (doubleNat n) := by\n"
            "  -- !benchmark @start proof\n"
            "  sorry\n"
            "  -- !benchmark @end proof\n"
        )
        parsed = extract_verina_lean4_header_and_template(sample_verina)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        req_header, template = parsed
        self.assertNotIn("-- !benchmark", req_header)
        self.assertTrue(req_header.endswith(":= by"))
        self.assertTrue(template.endswith("sorry"))

        lean_bin = Path("/home/xkq/.elan/toolchains/leanprover--lean4---v4.33.1/bin/lean")
        if lean_bin.is_file():
            task = {"verifier": "lean4", "required_header": req_header, "timeout_seconds": 12.0}
            valid_proof = (
                f"```lean4\n{req_header}\n  simp [doubleNat, doubleNat_postcond, Nat.two_mul]\n```"
            )
            sorry_proof = f"```lean4\n{req_header}\n  sorry\n```"
            forged_header = (
                "```lean4\ndef doubleNat (n : Nat) : Nat := 0\n"
                "theorem doubleNat_spec_satisfied (n : Nat) : True := by trivial\n```"
            )
            self.assertEqual(score_verifiable_task(task, valid_proof), 1.0)
            self.assertEqual(score_verifiable_task(task, sorry_proof), 0.0)
            self.assertEqual(score_verifiable_task(task, forged_header), 0.0)

    def test_gsm_symbolic_extraction_and_variance_summary(self) -> None:
        self.assertEqual(extract_gsm_symbolic_gold("Step 1: 42 / 210 = 0.2\n\n#### 20%"), "20")
        self.assertEqual(extract_gsm_symbolic_gold("Total = $1,250\n#### $1,250"), "1250")

        tasks = [
            {"subset": "gsm_symbolic_main", "template_id": 1, "instance_id": 0},
            {"subset": "gsm_symbolic_main", "template_id": 1, "instance_id": 1},
            {"subset": "gsm_symbolic_p2", "template_id": 1, "instance_id": 0},
            {"subset": "gsm_symbolic_p2", "template_id": 1, "instance_id": 1},
        ]
        scores = [1.0, 1.0, 1.0, 0.0]
        rob = summarize_gsm_symbolic_scores(tasks, scores)
        self.assertAlmostEqual(rob["main"]["mean_pass1"], 1.0)
        self.assertAlmostEqual(rob["p2"]["mean_pass1"], 0.5)
        self.assertAlmostEqual(rob["drop_main_to_p2"], 0.5)
        self.assertAlmostEqual(rob["p2"]["mean_within_template_std"], 0.5)

    def test_parquet_column_media_resolver_and_mmmu_pro_formatting(self) -> None:
        fake_png = b"\x89PNG\r\n\x1a\nfake_image_bytes"
        with tempfile.TemporaryDirectory() as tmp:
            pq_file = Path(tmp) / "mini_vision.parquet"
            table = pa.table(
                {
                    "image_1": [{"bytes": fake_png, "path": "1.png"}],
                    "image_2": [{"bytes": fake_png + b"_2", "path": "2.png"}],
                }
            )
            pq.write_table(table, pq_file)

            omni_p, hf_txt, refs = _format_mmmu_pro_prompt_and_refs(
                "Compare <image 2> against <image 1>.",
                "['OptA', 'OptB', 'OptC', 'OptD', 'OptE', 'OptF', 'OptG', 'OptH', 'OptI', 'OptJ']",
                ["image_1", "image_2"],
                pq_file,
                0,
            )
            self.assertEqual(omni_p.count(IMAGE_ANCHOR_SPAN), 2)
            self.assertIn("(J) OptJ", omni_p)
            self.assertNotIn("<|vision_start|>", hf_txt)
            self.assertEqual([r["column"] for r in refs], ["image_2", "image_1"])

            resolver = MediaResolver()
            try:
                self.assertEqual(resolver.fetch_image_bytes(refs[0]), fake_png + b"_2")
                self.assertEqual(resolver.fetch_image_bytes(refs[1]), fake_png)
            finally:
                resolver.close()

    def test_prepared_suites_and_eval_dry_run(self) -> None:
        manifest_path = DEFAULT_PREPARED_BENCHMARKS_DIR / "manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertGreater(manifest["total_tasks"], 7000)
        self.assertGreaterEqual(manifest["suites"]["lean4_verina_2026"]["count"], 180)
        for s_name in SUITE_FILENAMES:
            self.assertGreater(manifest["suites"][s_name]["count"], 0)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = eval_cf_main(
                [
                    "--dry-run",
                    "--max-per-subset",
                    "4",
                    "--run-agentic-ood",
                    "--run-memory-probe",
                ]
            )
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["dry_run"])
        self.assertEqual(set(out["suite_counts"].keys()), set(SUITE_FILENAMES.keys()))
        self.assertEqual(set(out["agentic_harnesses"]), set(OOD_AGENTIC_HARNESSES.keys()))

        md = render_contamination_free_markdown(
            [
                {
                    "label": "omni-stage4b",
                    "suites": {
                        s: {
                            "count": 4,
                            "pass1": 0.75,
                            "mean_gen_tokens": 42.0,
                            "cot_leak_rate": 0.0,
                        }
                        for s in SUITE_FILENAMES
                    },
                    "agentic_ood": {k: {"pass1": 0.6} for k in OOD_AGENTIC_HARNESSES},
                }
            ],
            list(SUITE_FILENAMES.keys()),
        )
        self.assertIn("omni-stage4b", md)
        self.assertIn("OOD Retention", md)


if __name__ == "__main__":
    unittest.main()

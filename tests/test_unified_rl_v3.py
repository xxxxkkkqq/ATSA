# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RL v3 verifier schema alignment, TPTP verifier, and Unified Pure-Text RL trainer."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.rlvr_verifiers import score_verifiable_task, verify_tptp_sufficiency
from stages.stage4_rl.train_unified_rl import TieredRLTaskSampler, parse_python_tool_call


class TestUnifiedRLv3(unittest.TestCase):
    def test_verify_tptp_sufficiency(self) -> None:
        self.assertEqual(verify_tptp_sufficiency("Final Answer: True", "True"), 1.0)
        self.assertEqual(verify_tptp_sufficiency("The axioms are insufficient. \\boxed{False}", "False"), 1.0)
        self.assertEqual(verify_tptp_sufficiency("Final Answer: False", "True"), 0.0)
        self.assertEqual(verify_tptp_sufficiency("<think>check</think>True", "True"), 0.0)

    def test_rl_v3_schema_dispatch_all_verifier_types(self) -> None:
        # 1. math (RL v3 uses verifier_type + ground_truth)
        self.assertEqual(
            score_verifiable_task({"verifier_type": "math", "ground_truth": "42"}, "\\boxed{42}"),
            1.0,
        )
        # 2. mcq
        self.assertEqual(
            score_verifiable_task({"verifier_type": "mcq", "ground_truth": "E"}, "Answer: E"),
            1.0,
        )
        # 3. tptp
        self.assertEqual(
            score_verifiable_task({"verifier_type": "tptp", "ground_truth": "True"}, "Final Answer: True"),
            1.0,
        )
        # 4. graphwalks_set
        self.assertEqual(
            score_verifiable_task(
                {"verifier_type": "graphwalks_set", "verifier_payload": {"answer_nodes": ["n1", "n2"]}},
                "Final Answer: [n2, n1]",
            ),
            1.0,
        )
        # 5. code_test with verifier_payload['test_code']
        self.assertEqual(
            score_verifiable_task(
                {
                    "verifier_type": "code_test",
                    "verifier_payload": {"test_code": "assert add(2, 3) == 5"},
                },
                "```python\ndef add(a, b):\n    return a + b\n```",
            ),
            1.0,
        )
        # 6. code_lcb with verifier_payload['tests_io']
        self.assertEqual(
            score_verifiable_task(
                {
                    "verifier_type": "code_lcb",
                    "verifier_payload": {"tests_io": {"inputs": ["2 3\n"], "outputs": ["5\n"]}, "fn_name": ""},
                },
                "```python\na, b = map(int, input().split())\nprint(a + b)\n```",
            ),
            1.0,
        )
        # 7. docker_swe_test explicitly signals container requirement
        with self.assertRaises(NotImplementedError):
            score_verifiable_task({"verifier_type": "docker_swe_test"}, "done")

    def test_parse_python_tool_call(self) -> None:
        code = parse_python_tool_call(
            'Checking with Python:\n<tool_call>\n{"name": "run_python", "arguments": {"code": "print(2+2)"}}\n</tool_call>'
        )
        self.assertEqual(code, "print(2+2)")
        self.assertIsNone(parse_python_tool_call("The final answer is \\boxed{4}."))

    def test_tiered_sampler_o1_state_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [
                {"task_id": f"t{i}", "verifier_type": "math", "prompt": f"Solve {i}+1", "ground_truth": str(i + 1)}
                for i in range(6)
            ]
            rows.append({"task_id": "swe1", "verifier_type": "docker_swe_test", "prompt": "Fix bug"})
            (root / "rl_tier1_competition_entry.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            s1 = TieredRLTaskSampler(root, tiers=(1,), seed=123)
            self.assertEqual(len(s1.tasks), 6)  # docker_swe_test excluded
            first_two = [s1.next_task()["task_id"], s1.next_task()["task_id"]]
            st = s1.state_dict()
            self.assertEqual(set(st.keys()), {"seed", "epoch", "cursor"})
            expected_next = s1.next_task()["task_id"]

            s2 = TieredRLTaskSampler(root, tiers=(1,), seed=999)
            s2.load_state_dict(st)
            self.assertEqual(s2.next_task()["task_id"], expected_next)
            self.assertEqual(len(first_two), 2)


if __name__ == "__main__":
    unittest.main()

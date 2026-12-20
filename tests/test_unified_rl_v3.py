# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RL v3 verifier schema alignment, TPTP verifier, and Unified Pure-Text RL trainer."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.rlvr_verifiers import score_verifiable_task, verify_tptp_sufficiency
from stages.stage4_rl.train_unified_rl import TieredRLTaskSampler, parse_python_tool_call, rollout_unified_episode


class TestUnifiedRLv3(unittest.TestCase):
    def test_replay_updates_without_reward_variance(self) -> None:
        import numpy as np
        import torch
        from stages.stage4_rl.train_unified_rl import _run_optimizer_update

        class Engine(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([1.0]))
                self.core = SimpleNamespace(
                    embed_tokens=SimpleNamespace(weight=self.weight), controller=SimpleNamespace()
                )
                self.sweep2_moe = None

            def configure_long_context_chunking(self, enabled: bool) -> None:
                self.chunking_enabled = enabled

            def forward_packed(self, packed: object, schedule: object, *, input_ids: torch.Tensor) -> torch.Tensor:
                return self.weight.reshape(1, 1)

        class SFTReplay:
            calls = 0

            def next_batch(self, dev: torch.device, *, seq_len: int) -> tuple[torch.Tensor, object, object, torch.Tensor]:
                self.calls += 1
                return (
                    torch.tensor([1], device=dev),
                    object(),
                    SimpleNamespace(loss_subindices=torch.tensor([0], device=dev)),
                    torch.tensor([1], device=dev),
                )

        class CPTReplay:
            calls = 0

            def next_chunk(self) -> np.ndarray:
                self.calls += 1
                return np.array([1, 2, 3], dtype=np.uint32)

        engine = Engine()
        optimizer = torch.optim.SGD(engine.parameters(), lr=0.1)
        sft_replay = SFTReplay()
        cpt_replay = CPTReplay()
        schedule = SimpleNamespace(loss_subindices=torch.tensor([0]))

        with (
            patch("stages.stage4_rl.train_unified_rl._policy_loss_for_group") as policy_loss,
            patch(
                "stages.stage4_rl.train_unified_rl.sharded_tied_ce_loss",
                side_effect=lambda hidden, targets, weight: (hidden.square().mean(), 0.0),
            ),
            patch(
                "stages.stage4_rl.train_unified_rl.build_eos_isolated_pt_batch",
                return_value=(torch.tensor([1, 2]), torch.tensor([True, True])),
            ),
            patch("stages.stage4_rl.train_unified_rl.build_sweep2_schedule", return_value=schedule),
        ):
            pg_loss, policy_tokens, replay_loss, did_update = _run_optimizer_update(
                engine,
                optimizer,
                episodes=[],
                advantages=[],
                has_signal=False,
                sft_replay=sft_replay,
                sft_replay_weight=0.1,
                cpt_replay=cpt_replay,
                cpt_replay_weight=0.2,
                eos_id=248044,
                clip_low=0.2,
                clip_high=0.28,
                dev=torch.device("cpu"),
            )

        policy_loss.assert_not_called()
        self.assertEqual(sft_replay.calls, 1)
        self.assertEqual(cpt_replay.calls, 1)
        self.assertEqual(policy_tokens, 0.0)
        self.assertEqual(float(pg_loss.item()), 0.0)
        self.assertEqual(replay_loss, 2.0)
        self.assertTrue(did_update)
        torch.testing.assert_close(engine.weight, torch.tensor([0.94]))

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

    def test_sampled_logprob_gathers_token_axis(self) -> None:
        import torch
        from stages.stage4_rl.train_unified_rl import _sampled_token_logprob

        probs = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.float32)
        for token_id, expected in ((0, 0.1), (3, 0.4)):
            selected = torch.tensor([[token_id]], dtype=torch.long)
            actual = _sampled_token_logprob(probs, selected)
            torch.testing.assert_close(actual, torch.tensor([expected]).log())
        with self.assertRaisesRegex(ValueError, "probabilities and sampled token IDs"):
            _sampled_token_logprob(probs.squeeze(0), torch.tensor([[3]], dtype=torch.long))
        class Tokenizer:
            def __init__(self) -> None:
                self.responses = iter([
                    '<tool_call>\n{"name":"run_python","arguments":{"code":"print(2+2)"}}\n</tool_call>',
                    "Final Answer: 4",
                ])

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [10, 11]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return next(self.responses)

        class Sandbox:
            def execute_batch(self, codes: list[str]) -> list[str]:
                return ["4"]

        task = {"verifier_type": "math", "ground_truth": "4", "prompt": "Compute 2+2"}
        with patch("stages.stage4_rl.train_unified_rl._generate_turn_tokens", side_effect=[([1], [-0.2]), ([2], [-0.1])]):
            episode = rollout_unified_episode(
                object(), Tokenizer(), task, Sandbox(), max_turns=3, max_turn_tokens=8,
                temperature=1.0, top_p=1.0, eos_ids=frozenset(), dev=None,
            )
        self.assertEqual(episode["reward"], 1.0)
        self.assertEqual(episode["behavior_logprobs"], [-0.2, -0.1])
        with patch("stages.stage4_rl.train_unified_rl._generate_turn_tokens", return_value=([1], [-0.2])):
            incomplete = rollout_unified_episode(
                object(), Tokenizer(), task, Sandbox(), max_turns=1, max_turn_tokens=8,
                temperature=1.0, top_p=1.0, eos_ids=frozenset(), dev=None,
            )
        self.assertEqual(incomplete["reward"], 0.0)

    def test_parse_python_tool_call(self) -> None:
        code = parse_python_tool_call(
            'Checking with Python:\n<tool_call>\n{"name": "run_python", "arguments": {"code": "print(2+2)"}}\n</tool_call>'
        )
        self.assertEqual(code, "print(2+2)")
        self.assertIsNone(parse_python_tool_call("The final answer is \\boxed{4}."))

    def test_behavior_logprobs_are_compact_generated_token_sequence(self) -> None:
        import torch
        from stages.stage4_rl.train_unified_rl import _align_behavior_logprobs

        full_mask = torch.tensor([False, False, True, True, False, False, True, True])
        behavior = torch.tensor([-0.7, -0.2, -1.1, -0.3], dtype=torch.float32)
        aligned = _align_behavior_logprobs(full_mask, behavior)
        torch.testing.assert_close(aligned, behavior)
        with self.assertRaisesRegex(ValueError, "shifted assistant target"):
            _align_behavior_logprobs(full_mask, behavior[:3])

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
            self.assertEqual(set(st.keys()), {"seed", "epoch", "cursor", "order"})
            expected_next = s1.next_task()["task_id"]

            s2 = TieredRLTaskSampler(root, tiers=(1,), seed=999)
            s2.load_state_dict(st)
            self.assertEqual(s2.next_task()["task_id"], expected_next)
            self.assertEqual(len(first_two), 2)
            bad_state = dict(st, order=[999] * len(s2.tasks))
            with self.assertRaisesRegex(ValueError, "order is invalid"):
                s2.load_state_dict(bad_state)


if __name__ == "__main__":
    unittest.main()

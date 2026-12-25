# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive CPU unit tests for the modular Stage 4 RL v3 framework (`src/rl_v3/`)."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
from typing import Any
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from src.rl_v3.envs import (
    EpisodeEnvSession,
    SharedRLToolResources,
    inspect_lean4_proof_diagnostics,
    parse_chatml_tool_call,
    seed_deterministic_bug,
    split_public_and_heldout_tests,
)
from src.rl_v3.objectives import (
    DEFAULT_GSPO_EPS_HIGH,
    DEFAULT_GSPO_EPS_LOW,
    DEFAULT_TOKEN_EPS_HIGH,
    DEFAULT_TOKEN_EPS_LOW,
    AdaptiveKLController,
    compute_turn_credit_advantages,
    cosine_warmup_lr_scale,
    has_repetition_collapse,
    resolve_clip_bounds,
    score_rl_v3_episode,
    sharded_turn_gspo_kl_loss,
)
from src.rl_v3.rollout import (
    configure_rl_v3_optimizer,
    load_and_configure_rl_v3_engine,
    parse_k_schedule,
    rollout_group_batched,
    rollout_multiplexed_wave,
    sample_tokens_with_logprobs,
)
from src.rl_v3.tasks import (
    RL_V3_TRACKS,
    StratifiedCompetenceRLSampler,
)
from src.rlvr_core import HostWARPAnchorBuffer
from stages.stage4_rl.train_unified_rl import (
    VerifiedTrajectoryReplayBuffer,
    _export_414_safetensors,
    _prune_old_step_checkpoints,
    _run_wave_ppo_updates,
    _sample_intact_prompts,
)
from tools.run_post_sft_v3_pipeline import build_stage4_rl_v3_command, verify_checkpoint_safetensors


ROOT = Path(__file__).resolve().parents[1]
SFT_V3_PARENT = Path("/data/turing-language-lab/omni-modal/parents/sft-v3-vark-7500")


@torch.no_grad()
def _set_mock_rollout_logprobs(engine, episodes):
    """Generate aligned old-policy scores so MIS keeps the mock trajectories."""
    for ep in episodes:
        ids = torch.tensor(ep["input_ids"])
        mask = torch.tensor(ep["target_mask"][1:])
        hidden = engine.forward_packed(None, None, input_ids=ids[:-1])[mask]
        logits = F.linear(hidden, engine.core.embed_tokens.weight)
        ep["behavior_logprobs"] = (-F.cross_entropy(logits, ids[1:][mask], reduction="none")).tolist()


class TestRLv3Modular(unittest.TestCase):
    def test_direct_prompt_is_chosen_per_group_and_respects_tool_only_tracks(self) -> None:
        originals = [
            {"verifier_type": "math", "prompt": "2+2?"},
            {
                "verifier_type": "lean4", "prompt": "Output ONLY the tactic proof block replacing `sorry`.",
                "statement": "theorem one_eq_one : 1 = 1 := by sorry",
            },
            {"rl_track": "swe_workspace", "prompt": "Fix the bug"},
            {"rl_track": "agentic_ood_harness", "prompt": "Submit a result"},
        ]
        sampler = Mock()
        sampler.next_task.side_effect = originals
        tokenizer = Mock()
        tokenizer.encode.side_effect = lambda text, **kwargs: list(text.encode())
        tasks, prompts, skipped = _sample_intact_prompts(
            sampler, tokenizer, 4, 4096, rng=random.Random(7), direct_answer_prob=1.0,
        )
        self.assertEqual(skipped, 0)
        self.assertEqual([t["direct_answer"] for t in tasks], [True, True, False, False])
        self.assertTrue(all("direct_answer" not in t for t in originals))
        for i, prompt in enumerate(prompts):
            role = "user" if i < 2 else "system"
            self.assertTrue(bytes(prompt).decode().startswith(f"<|im_start|>{role}\n"))
        self.assertNotIn(b"ONLY the tactic", bytes(prompts[1]))
        self.assertIn(b"completed declaration", bytes(prompts[1]))

    def test_unresolved_proof_is_skipped_before_rollout(self) -> None:
        invalid = {"verifier_type": "lean4", "prompt": "def helper : Nat := 1"}
        valid = {"verifier_type": "lean4", "prompt": "theorem example_goal : 1 = 1 := by sorry"}
        sampler = Mock()
        sampler.next_task.side_effect = [invalid, valid]
        tokenizer = Mock()
        tokenizer.encode.side_effect = lambda text, **kwargs: list(text.encode())
        tasks, _, skipped = _sample_intact_prompts(
            sampler, tokenizer, 1, 4096, rng=random.Random(7), direct_answer_prob=1.0,
        )
        self.assertEqual(skipped, 1)
        self.assertEqual(tasks[0]["prompt"], valid["prompt"])
        sampler.record_outcome.assert_not_called()

    def test_lean_tool_and_reward_bind_the_same_legacy_goal(self) -> None:
        from src.rlvr_verifiers import DEFAULT_LEAN_BIN, FALLBACK_LEAN_BIN, score_verifiable_task

        if not (DEFAULT_LEAN_BIN.is_file() or FALLBACK_LEAN_BIN.is_file()):
            self.skipTest("Lean 4 not installed")
        helper = "import Init\ndef double (n : Nat) : Nat := n + n\n"
        target = "theorem double_eq (n : Nat) : double n = n + n := by "
        prompt = f"Prove:\n```lean4\n{helper}{target}sorry\n```"
        task = {
            "verifier_type": "lean4_v4331", "prompt": prompt,
            "verifier_payload": {"required_header": "double", "statement": prompt},
        }
        for answer, expected in (
            (helper + target + "rfl", True),
            (helper, False),
            (helper + target + "sorry", False),
            (helper + target + "exact 0", False),
            (helper + "theorem double_eq : True := by trivial", False),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(inspect_lean4_proof_diagnostics(answer, task)[0], expected)
                self.assertEqual(score_verifiable_task(task, answer), float(expected))

    def test_truncated_turn_cannot_trigger_a_tool_or_score_a_correct_prefix(self) -> None:
        task = {"verifier_type": "math", "prompt": "2+2?", "ground_truth": "4"}
        tool_call = '<tool_call>{"name":"run_python","arguments":{"code":"print(4)"}}</tool_call>'
        for direct, truncated in [(True, False), (False, True)]:
            session = EpisodeEnvSession({**task, "direct_answer": direct}, Mock())
            with patch.object(session, "_execute_chatml_tool") as execute:
                result = session.step_turn(tool_call, [7], is_final_allowed_turn=False, truncated=truncated)
                self.assertTrue(result.done)
                self.assertTrue(session.ended_on_tool_call)
                execute.assert_not_called()
        for truncated in (True, False):
            session = EpisodeEnvSession(task, Mock())
            session.step_turn(r"\boxed{4}", [7], is_final_allowed_turn=False, truncated=truncated)
            self.assertEqual(score_rl_v3_episode(task, session), 0.0 if truncated else 1.0)

    def test_stratified_sampler_balances_6_tracks_competence_ema_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t1_rows = [
                {"task_id": f"m{i}", "verifier_type": "math", "prompt": f"Solve {i}+1", "ground_truth": str(i + 1)}
                for i in range(4)
            ] + [
                {
                    "task_id": "c1",
                    "verifier_type": "code_lcb",
                    "prompt": "Read a b and print a+b",
                    "verifier_payload": {"tests_io": {"inputs": ["1 2\n"], "outputs": ["3\n"]}, "fn_name": ""},
                },
                {
                    "task_id": "l1",
                    "verifier_type": "lean4_v4341",
                    "prompt": "Prove 1+1=2",
                    "verifier_payload": {"formal_statement": "theorem add_one : 1 + 1 = 2 := by\n  sorry"},
                },
                {"task_id": "g1", "verifier_type": "tptp", "prompt": "Entailed?", "ground_truth": "True"},
                {"task_id": "bad_swe", "verifier_type": "docker_swe_test", "prompt": "Skip me"},
            ]
            t2_rows = [
                {"task_id": "m2", "verifier_type": "math", "prompt": "Solve 5*5", "ground_truth": "25"},
            ]
            (root / "rl_tier1_competition_entry.jsonl").write_text(
                "\n".join(json.dumps(r) for r in t1_rows) + "\n", encoding="utf-8"
            )
            (root / "rl_tier2_hard_olympiad_grad.jsonl").write_text(
                "\n".join(json.dumps(r) for r in t2_rows) + "\n", encoding="utf-8"
            )
            ag_path = root / "agentic.jsonl"
            ag_rows = [
                {
                    "task_id": "swe_1",
                    "agentic_family": "bugfix_repair",
                    "verifier": "code_test",
                    "difficulty_tier": 2,
                    "prompt": "Fix add_one(x)",
                    "test_code": "assert add_one(1) == 2\nassert add_one(5) == 6\nassert add_one(-1) == 0\n",
                    "reference_solution": "```python\ndef add_one(x):\n    return x + 1\n```",
                    "media_refs": [],
                }
            ]
            ag_path.write_text("\n".join(json.dumps(r) for r in ag_rows) + "\n", encoding="utf-8")

            sampler = StratifiedCompetenceRLSampler(
                root, tiers=(1, 2), agentic_tasks_path=ag_path, parametric_math_prob=0.25, seed=77
            )
            self.assertTrue(all(t.get("verifier_type") != "docker_swe_test" for t in sampler.tasks))
            self.assertEqual(set(sampler.active_track_weights.keys()), set(RL_V3_TRACKS))

            # Uniform outcomes decay toward the exploration floor.
            for _ in range(40):
                sampler.record_outcome({"rl_track": "math_tir", "difficulty_tier": 1}, [1.0, 1.0, 1.0, 1.0])
            w_sat = sampler._tier_competence_weight("math_tir", 1)
            w_front = sampler._tier_competence_weight("math_tir", 2)
            self.assertEqual(w_sat, sampler.min_tier_weight)
            self.assertLess(w_sat, w_front)

            # Exact JSON state_dict roundtrip
            state_json = json.dumps(sampler.state_dict())
            seq_a = [sampler.next_task()["task_id"] for _ in range(15)]

            sampler2 = StratifiedCompetenceRLSampler(
                root, tiers=(1, 2), agentic_tasks_path=ag_path, parametric_math_prob=0.25, seed=999
            )
            sampler2.load_state_dict(json.loads(state_json))
            self.assertEqual(sampler2.scaled_variance_ema, sampler.scaled_variance_ema)
            seq_b = [sampler2.next_task()["task_id"] for _ in range(15)]
            self.assertEqual(seq_a, seq_b)

            # A legacy pass rate cannot recover variance within each prompt.
            legacy = json.loads(state_json)
            legacy.pop("scaled_variance_ema")
            sampler2.load_state_dict(legacy)
            self.assertEqual(sampler2.pass_rate_ema, legacy["pass_rate_ema"])
            self.assertEqual(set(sampler2.scaled_variance_ema.values()), {1.0})
            self.assertEqual(sampler2.state_dict()["buckets"], legacy["buckets"])

    def test_stratified_sampler_distinguishes_within_prompt_variance_from_difficulty_spread(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [
                {"verifier_type": "math", "difficulty_tier": 1, "prompt": "easy"},
                {"verifier_type": "math", "difficulty_tier": 1, "prompt": "hard"},
                {"verifier_type": "math", "difficulty_tier": 2, "prompt": "mixed"},
            ]
            (root / "rl_tier1_competition_entry.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
            )
            sampler = StratifiedCompetenceRLSampler(root, agentic_tasks_path=None, ema_alpha=0.5)
            easy, hard, mixed = sampler.tasks
            sampler.record_outcome(easy, [1.0] * 6)
            sampler.record_outcome(hard, [0.0] * 6)
            # Same overall success count as tier 1, all from mixed groups.
            for _ in range(2):
                sampler.record_outcome(mixed, [1.0] * 3 + [0.0] * 3)
            self.assertAlmostEqual(sampler._tier_competence_weight("math_tir", 1), 0.25)
            # Four times the sample variance is 4*3*3/(6*5) = 1.2.
            self.assertAlmostEqual(sampler._tier_competence_weight("math_tir", 2), 1.15)
            sampler.record_outcome(mixed, [1.0])
            self.assertEqual(sampler.track_summary()["scaled_variance_ema"]["math_tir:tier2"], 1.15)

    def test_swe_candidate_and_public_checks_match_the_task(self) -> None:
        candidate = "def double(x):\n    return x + 1"
        tests = (
            "def test_first():\n    assert double(1) == 2\n"
            "def test_second():\n    assert double(2) == 4\n"
            "def test_third():\n    assert double(3) == 6\n"
            "test_first()\ntest_second()\ntest_third()\n"
        )
        task = {
            "rl_track": "swe_workspace",
            "agentic_family": "bugfix_repair",
            "prompt": (
                "The following candidate implementation contains one or more bugs and fails edge/unit tests:\n"
                + "```python\n" + candidate + "\n```\nPublic checks:\n```python\nassert double(1) == 2\n```"
            ),
            "reference_solution": "def double(x):\n    return 2 * x",
            "test_code": tests,
        }
        resources = SharedRLToolResources(max_workers=1, knowledge_db_path=None)
        session = EpisodeEnvSession(task=task, resources=resources)
        try:
            self.assertEqual(session.read_workspace_solution().strip(), candidate)
            smoke, units = split_public_and_heldout_tests(tests)
            self.assertEqual(len(units), 3)
            self.assertNotIn("test_second", smoke)
            self.assertNotIn("test_third", smoke)
            result = session.step_turn(
                '<tool_call>{"name":"run_tests","arguments":{}}</tool_call>', [1],
                is_final_allowed_turn=False,
            )
            self.assertFalse(result.had_error, result.observation_text)
        finally:
            session.close()
            resources.close()

        smoke, units = split_public_and_heldout_tests(
            "import unittest\nclass Tests(unittest.TestCase):\n"
            "    def setUp(self): self.x = 1\n"
            "    def test_public(self): self.assertEqual(self.x, 1)\n"
            "    def test_hidden(self): self.assertEqual(self.x, 1)\n"
            "    def test_private(self): self.assertEqual(self.x, 1)\n"
        )
        self.assertIn("setUp", smoke)
        self.assertIn("test_public", smoke)
        self.assertNotIn("test_hidden", smoke)
        self.assertNotIn("test_private", smoke)
        for unit in units:
            exec(unit, {})

    def test_swe_workspace_bug_seeding_stateful_edit_and_score_reward(self) -> None:
        clean_ref = (
            "def count_positive(nums):\n"
            "    total = 0\n"
            "    for x in nums:\n"
            "        if x > 0:\n"
            "            total = total + 1\n"
            "    return total\n"
        )
        buggy, mutated = seed_deterministic_bug(clean_ref, seed=42)
        self.assertTrue(mutated)
        self.assertNotEqual(buggy.strip(), clean_ref.strip())

        test_code = (
            "def test_basic():\n    assert count_positive([1, 0, -2, 3]) == 2\n\n"
            "def test_zero():\n    assert count_positive([0, 0]) == 0\n\n"
            "def test_all_neg():\n    assert count_positive([-5, -1]) == 0\n"
        )
        smoke, units = split_public_and_heldout_tests(test_code)
        self.assertEqual(len(units), 3)
        self.assertIn("test_basic", smoke)
        self.assertNotIn("test_all_neg", smoke)  # Held-out tests stay unseen

        task = {
            "task_id": "swe_count_pos",
            "rl_track": "swe_workspace",
            "verifier": "code_test",
            "prompt": "Fix count_positive(nums) in solution.py.",
            "test_code": test_code,
            "buggy_code": "def count_positive(nums):\n    return sum(1 for x in nums if x >= 0)\n",
        }
        res = SharedRLToolResources(max_workers=2, knowledge_db_path=None)
        sess = EpisodeEnvSession(task=task, resources=res, sandbox_timeout=3.0)
        ws_dir = sess.workspace_dir
        self.assertIsNotNone(ws_dir)
        assert ws_dir is not None
        try:
            # 1. List and read file
            o1 = sess.step_turn('<tool_call>{"name": "list_files", "arguments": {}}</tool_call>', [1], is_final_allowed_turn=False)
            self.assertFalse(o1.done)
            self.assertIn("solution.py", o1.observation_text)

            # 2. Path traversal blocked & smoke_check write blocked
            o_sec = sess.step_turn(
                '<tool_call>{"name": "read_file", "arguments": {"path": "../../etc/passwd"}}</tool_call>',
                [2],
                is_final_allowed_turn=False,
            )
            self.assertTrue(o_sec.had_error)
            o_prot = sess.step_turn(
                '<tool_call>{"name": "edit_file", "arguments": {"path": "smoke_check.py", "content": "pass"}}</tool_call>',
                [3],
                is_final_allowed_turn=False,
            )
            self.assertTrue(o_prot.had_error)

            # 3. Run public smoke tests on buggy version -> catches error without touching held-out tests
            o_fail = sess.step_turn('<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>', [4], is_final_allowed_turn=False)
            self.assertTrue(o_fail.had_error)

            # 4. Patch solution.py via edit_file
            o_edit = sess.step_turn(
                '<tool_call>{"name": "edit_file", "arguments": {"path": "solution.py", "old_text": "x >= 0", "new_text": "x > 0"}}</tool_call>',
                [5],
                is_final_allowed_turn=False,
            )
            self.assertFalse(o_edit.had_error)
            self.assertTrue(sess.workspace_edited)

            # 5. Verify public smoke tests now pass (zero intermediate process potential)
            o_pass = sess.step_turn('<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>', [6], is_final_allowed_turn=False)
            self.assertFalse(o_pass.had_error)

            # 6. Final answer cleanly summarizes fix (solution.py is already repaired!)
            o_fin = sess.step_turn("Fixed the off-by-one boundary condition (`x > 0`) in `solution.py`.", [7], is_final_allowed_turn=True)
            self.assertTrue(o_fin.done)

            reward = score_rl_v3_episode(task, sess, mean_loops=2.0, max_loops=4)
            self.assertEqual(reward, 1.0)
        finally:
            sess.close()
            res.close()
        self.assertFalse(ws_dir.exists())

    def test_stateful_python_and_ood_windows_harness_and_lean4_binding(self) -> None:
        res = SharedRLToolResources(max_workers=2, knowledge_db_path=None)
        try:
            # Stateful /workspace Python across turns
            t_math = {"task_id": "m_state", "verifier_type": "math", "prompt": "Compute 6*7", "ground_truth": "42"}
            s_math = EpisodeEnvSession(task=t_math, resources=res)
            try:
                o1 = s_math.step_turn(
                    '<tool_call>{"name": "run_python", "arguments": {"code": "open(\'/workspace/val.txt\', \'w\').write(\'42\'); print(\'saved\')"}}</tool_call>',
                    [1],
                    is_final_allowed_turn=False,
                )
                self.assertIn("saved", o1.observation_text)
                o2 = s_math.step_turn(
                    '<tool_call>{"name": "run_python", "arguments": {"code": "print(open(\'/workspace/val.txt\').read())"}}</tool_call>',
                    [2],
                    is_final_allowed_turn=False,
                )
                self.assertIn("42", o2.observation_text)
                s_math.step_turn("Final Answer: \\boxed{42}", [3], is_final_allowed_turn=True)
                self.assertEqual(score_rl_v3_episode(t_math, s_math), 1.0)
            finally:
                s_math.close()

            # OOD Windows PowerShell harness rejects POSIX /workspace and accepts C:\Users\Agent\workspace
            t_ood = {
                "task_id": "ood1",
                "rl_track": "agentic_ood_harness",
                "verifier_type": "math",
                "prompt": "Compute 9+9",
                "ground_truth": "18",
                "ood_harness": {
                    "protocol": "json_function",
                    "os_persona": "windows_powershell",
                    "run_tool_name": "exec_py",
                    "search_tool_name": "search_docs",
                    "submit_tool_name": "finish_task",
                },
            }
            s_ood = EpisodeEnvSession(task=t_ood, resources=res)
            try:
                bad = s_ood.step_turn('{"tool": "exec_py", "code": "print(\'/workspace/a\')"}', [1], is_final_allowed_turn=False)
                self.assertTrue(bad.had_error)
                self.assertIn("WinError 3", bad.observation_text)
                good = s_ood.step_turn('{"tool": "exec_py", "code": "print(9 + 9)"}', [2], is_final_allowed_turn=False)
                self.assertFalse(good.had_error)
                self.assertIn("18", good.observation_text)
                fin = s_ood.step_turn('{"tool": "finish_task", "answer": "18"}', [3], is_final_allowed_turn=True)
                self.assertTrue(fin.done)
                self.assertEqual(score_rl_v3_episode(t_ood, s_ood), 1.0)
            finally:
                s_ood.close()

            # Lean 4 binding rejects sorry tampering cleanly
            lean_task = {
                "task_id": "lean_simple",
                "rl_track": "lean4_formal",
                "verifier_type": "lean4_v4341",
                "verifier_payload": {"formal_statement": "theorem one_plus_one : 1 + 1 = 2 := by\n  sorry"},
            }
            ok_sorry, errs_sorry, msg_sorry = inspect_lean4_proof_diagnostics(
                "```lean4\ntheorem one_plus_one : 1 + 1 = 2 := by\n  sorry\n```", lean_task
            )
            self.assertFalse(ok_sorry)
            self.assertGreater(errs_sorry, 0)
            self.assertIn("Binding Error", msg_sorry)
        finally:
            res.close()

    def test_turn_credit_advantages_strict_outcome_only_no_turn_shaping(self) -> None:
        rewards = [1.0, 0.0, 0.0, 0.0]
        episodes = [
            {
                "turn_token_counts": [10, 12, 8],
                "turn_potentials": [0.0, 0.0, 0.0],
                "turn_had_error": [True, False, False],
            },
            {"turn_token_counts": [10], "turn_potentials": [0.0], "turn_had_error": [False]},
            {"turn_token_counts": [10], "turn_potentials": [0.0], "turn_had_error": [False]},
            {"turn_token_counts": [10], "turn_potentials": [0.0], "turn_had_error": [False]},
        ]
        ep_advs, turn_advs, has_sig = compute_turn_credit_advantages(rewards, episodes)
        self.assertTrue(has_sig)
        # Strict outcome-only: every turn in an episode receives identical episode-level RLOO advantage!
        self.assertEqual(turn_advs[0], [ep_advs[0], ep_advs[0], ep_advs[0]])
        with self.assertRaises(ValueError):
            compute_turn_credit_advantages(rewards, episodes, turn_credit_beta=0.25)
        with self.assertRaises(ValueError):
            compute_turn_credit_advantages([0.5, 0.0, 0.0, 0.0], episodes)

    def test_sharded_turn_gspo_and_token_dapo_match_unsharded_reference_grads(self) -> None:
        torch.manual_seed(2026)
        n_tok, dim, vocab = 11, 16, 29
        h0 = torch.randn(n_tok, dim, dtype=torch.float32)
        w0 = torch.randn(vocab, dim, dtype=torch.float32)
        targets = torch.randint(0, vocab, (n_tok,), dtype=torch.long)
        turn_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long)
        turn_advs = torch.tensor([0.9, -0.8, 0.4], dtype=torch.float32)
        turn_wts = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)

        with torch.no_grad():
            base_lp = -F.cross_entropy(F.linear(h0, w0), targets, reduction="none")
            old_lp = base_lp + 0.15 * torch.randn_like(base_lp)
            anc_lp = base_lp - 0.10 * torch.randn_like(base_lp)

        for mode in ("turn_gspo", "token_dapo"):
            # Sharded with shard_rows=3 (deliberately splits mid-turn!)
            h_sh = h0.clone().requires_grad_(True)
            w_sh = w0.clone().requires_grad_(True)
            loss_sh, m_sh = sharded_turn_gspo_kl_loss(
                h_sh,
                targets,
                w_sh,
                old_lp,
                anc_lp,
                turn_ids,
                turn_advs,
                turn_weights=turn_wts,
                loss_mode=mode,
                eps_low=0.20,
                eps_high=0.28,
                dual_clip_c=3.0,
                kl_beta=0.04,
                shard_rows=3,
            )
            loss_sh.backward()

            # Unsharded exact PyTorch reference
            h_ref = h0.clone().requires_grad_(True)
            w_ref = w0.clone().requires_grad_(True)
            logits_ref = F.linear(h_ref, w_ref)
            lp_ref = -F.cross_entropy(logits_ref, targets, reduction="none")
            from src.rl_v3.objectives import _turn_surrogate_from_logprobs

            loss_ref, m_ref = _turn_surrogate_from_logprobs(
                lp_ref,
                old_lp,
                anc_lp,
                turn_ids,
                turn_advs,
                turn_wts,
                loss_mode=mode,
                eps_low=0.20,
                eps_high=0.28,
                dual_clip_c=3.0,
                kl_beta=0.04,
            )
            loss_ref.backward()

            torch.testing.assert_close(loss_sh, loss_ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(h_sh.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(w_sh.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
            self.assertGreater(m_sh["kl_div"], 0.0)
            self.assertAlmostEqual(m_sh["kl_div"], m_ref["kl_div"], places=5)

    def test_sample_tokens_with_logprobs_and_k_schedule_parsing(self) -> None:
        torch.manual_seed(7)
        logits = torch.randn(4, 32)
        toks, lps = sample_tokens_with_logprobs(logits, temperature=0.8, top_p=0.9)
        expected = F.log_softmax(logits.float(), dim=-1).gather(-1, toks[:, None]).squeeze(-1)
        torch.testing.assert_close(lps, expected)

        sched = parse_k_schedule("adaptive,4,adaptive:3:0.03")
        self.assertEqual(len(sched), 3)
        self.assertEqual((sched[0].num_loops, sched[0].early_stop_eps), (4, 0.025))
        self.assertEqual((sched[1].num_loops, sched[1].early_stop_eps), (4, 0.0))
        self.assertEqual((sched[2].num_loops, sched[2].early_stop_eps), (3, 0.03))

        self.assertEqual(parse_chatml_tool_call('<tool_call>{"name": "check_lean4", "arguments": {"proof": "by simp"}}</tool_call>').name, "check_lean4")

    def test_load_414_tensor_sft_v3_parent_optimizer_isolation_warp_and_export(self) -> None:
        if not (SFT_V3_PARENT / "model.safetensors").is_file():
            self.skipTest(f"SFT v3 parent not present at {SFT_V3_PARENT}")

        # Verify pipeline validator passes on real 414-tensor parent
        v_info = verify_checkpoint_safetensors(SFT_V3_PARENT, expected_tensors=414)
        self.assertEqual(v_info["total_tensors"], 414)
        self.assertEqual(v_info["bridge_tensors"], 28)

        engine, info = load_and_configure_rl_v3_engine(
            SFT_V3_PARENT,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            bptt_loops=4,
            gradient_checkpointing=False,
        )
        self.assertEqual(info["language_tensors"], 386)
        self.assertEqual(info["bridge_tensors_in_source"], 28)
        self.assertTrue(info["has_rms_gate"])
        self.assertTrue(info["has_moe"])
        self.assertTrue(info["has_loop_refine"])
        self.assertTrue(info["has_loop_specialization"])
        self.assertEqual(engine.sweep2_bptt_loops, 4)

        # Verify SFT v3 loop-specialization tensors actually loaded (not silently zero-dropped!)
        self.assertGreater(float(engine.core.controller.loop_query_embed.abs().max().item()), 0.0)
        self.assertEqual(engine.core.controller.loop_query_embed.dtype, torch.float32)
        self.assertEqual(engine.sweep2_moe.blocks[0].loop_router_bias.dtype, torch.float32)
        self.assertGreater(float(engine.sweep2_moe.blocks[0].loop_router_bias.abs().max().item()), 0.0)

        # Pillar-4 optimizer isolation: `.expert_bias` and `embed_tokens` frozen
        opt, stats = configure_rl_v3_optimizer(
            engine, lr=1.5e-6, proc_lr=3e-6, loop_mem_lr=8e-6, lexical_lr_scale=0.0, use_8bit=False
        )
        self.assertFalse(engine.core.embed_tokens.weight.requires_grad)
        for blk in engine.sweep2_moe.blocks:
            self.assertFalse(blk.expert_bias.requires_grad)
        self.assertGreater(stats["trainable_tensors"], 300)
        self.assertGreaterEqual(stats["frozen_tensors"], 7)

        # HostWARPAnchorBuffer tracks only trainable tensors and swaps/restores cleanly
        warp = HostWARPAnchorBuffer(engine, ema_decay=0.99, slerp_alpha=0.5, pin_memory=False)
        try:
            self.assertNotIn("core.embed_tokens.weight", warp.param_names)
            self.assertNotIn("sweep2_moe.blocks.0.expert_bias", warp.param_names)
            ref_param = engine.core.controller.loop_refine_bias
            orig_val = ref_param.detach().clone()
            with torch.no_grad():
                ref_param.add_(1.0)
            warp.swap_in_anchor(engine)
            torch.testing.assert_close(ref_param, orig_val)
            warp.restore_live_policy(engine)
            torch.testing.assert_close(ref_param, orig_val + 1.0)
            warp.update_ema(engine, async_cpu=False)
            warp.refresh_slerp_anchor()
        finally:
            warp.close()

        # Re-export preserves exact 414 tensors (386 language + 28 multimodal bridge)
        with tempfile.TemporaryDirectory() as td:
            exp_dir = Path(td) / "exported"
            n_exp = _export_414_safetensors(
                engine, exp_dir, step=1, bridge_parent=SFT_V3_PARENT
            )
            self.assertEqual(n_exp, 414)
            v2 = verify_checkpoint_safetensors(exp_dir, expected_tensors=414)
            self.assertEqual(v2["total_tensors"], 414)
            self.assertEqual(v2["bridge_tensors"], 28)

        # Check automated pipeline command construction
        cmd = build_stage4_rl_v3_command(
            python_bin=Path("/usr/bin/python3"),
            init_parent=SFT_V3_PARENT,
            rl_out_dir=Path("/tmp/rl_out"),
            pareto_export_dir=Path("/tmp/pareto_out"),
        )
        self.assertIn("--loss-mode", cmd)
        self.assertIn("sapo", cmd)
        self.assertIn("--sampler", cmd)
        self.assertIn("stratified", cmd)
        self.assertIn("--tis-cap", cmd)
        self.assertIn("--router-lr-scale", cmd)
        self.assertIn("--max-pack-tokens", cmd)
        for option, value in (("--max-episode-tokens", "12288"), ("--max-turn-tokens", "2048"), ("--max-turns", "10")):
            self.assertEqual(cmd[cmd.index(option) + 1], value)

        # Verify MoE router parameters receive conservative 0.25x proc_lr (NOT loop_mem_lr!)
        pg_by_name = {g.get("group_name"): g for g in opt.param_groups}
        self.assertIn("moe_router_nodc", pg_by_name)
        self.assertIn("moe_router_wd", pg_by_name)
        self.assertAlmostEqual(float(pg_by_name["moe_router_nodc"]["lr"]), 3.0e-6 * 0.25, places=12)
        self.assertAlmostEqual(float(pg_by_name["moe_router_wd"]["lr"]), 3.0e-6 * 0.25, places=12)
        router_ptrs = {
            p.data_ptr()
            for gname in ("moe_router_nodc", "moe_router_wd")
            for p in pg_by_name[gname]["params"]
        }
        self.assertIn(engine.sweep2_moe.blocks[0].router_weight.data_ptr(), router_ptrs)
        self.assertIn(engine.sweep2_moe.blocks[0].substep_bias.data_ptr(), router_ptrs)
        self.assertIn(engine.sweep2_moe.blocks[0].loop_router_bias.data_ptr(), router_ptrs)

    def test_batched_rollout_and_warp_policy_update_e2e_cpu(self) -> None:
        # Lightweight CPU mock engine & cache exercising multi-turn rollout + Turn-GSPO + WARP KL
        class TinyEngine(torch.nn.Module):
            def __init__(self, vocab: int = 32, dim: int = 8) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(dim, dim, bias=False)
                self.embed = torch.nn.Embedding(vocab, dim)
                self.embed.weight.requires_grad_(False)
                self.core = type("Core", (), {"embed_tokens": self.embed})()
                self.sweep2_moe = None
                self.sweep2_num_loops = 4
                self.last_sweep2_mean_token_loops = 2.5
                self.gradient_checkpointing = False

            def configure_long_context_chunking(self, enabled: bool) -> None:
                self.chunked = enabled

            def forward_packed(self, packed, schedule, *, input_ids: torch.Tensor) -> torch.Tensor:
                return self.proj(self.embed(input_ids))

        class FakeTok:
            def __init__(self) -> None:
                self.id_to_text = {
                    5: '<tool_call>{"name": "run_python", "arguments": {"code": "print(2+2)"}}</tool_call>',
                    6: "Final Answer: \\boxed{4}",
                    7: "Final Answer: \\boxed{99}",
                }

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [1, 2, 3]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return " ".join(self.id_to_text.get(i, "") for i in ids if i in self.id_to_text)

        class FakeCache:
            def __init__(self, engine, **kwargs) -> None:
                self.engine = engine
                self.device = torch.device("cpu")
                self.lens: list[int] = []
                self.turn = 0

            def prefill_grouped(self, prompts: list[list[int]], group_size: int) -> torch.Tensor:
                self.lens = [len(prompts[0])] * group_size
                # Rollout 0 calls run_python (token 5), Rollout 1 emits wrong answer directly (token 7)
                logits = torch.full((group_size, 32), -20.0)
                logits[0, 5] = 20.0
                logits[1, 7] = 20.0
                return logits

            def snapshot_slot(self, slot: int):
                return type("Snap", (), {"src_len": self.lens[slot]})()

            def restore_snapshots(self, snaps) -> None:
                self.lens = [s.src_len for s in snaps]

            def append_tokens(self, chunks: list[list[int]]) -> torch.Tensor:
                self.turn += 1
                self.lens = [length + len(chunk) for length, chunk in zip(self.lens, chunks)]
                # Turn 2 emits correct final answer (token 6)
                logits = torch.full((len(chunks), 32), -20.0)
                logits[:, 6] = 20.0
                return logits

        engine = TinyEngine()
        opt = torch.optim.SGD([p for p in engine.parameters() if p.requires_grad], lr=0.05)
        warp = HostWARPAnchorBuffer(engine, ema_decay=0.95, slerp_alpha=0.5, pin_memory=False)
        res = SharedRLToolResources(max_workers=2, knowledge_db_path=None)
        task = {"task_id": "e2e_math", "verifier_type": "math", "prompt": "2+2?", "ground_truth": "4"}
        try:
            with patch("src.rl_v3.rollout.EngineDecodeCache", FakeCache):
                group = rollout_group_batched(
                    engine,
                    FakeTok(),
                    task,
                    res,
                    group_size=2,
                    max_turns=3,
                    max_turn_tokens=1,
                    max_episode_tokens=64,
                    temperature=1.0,
                    top_p=1.0,
                    eos_ids=frozenset({5, 6, 7}),
                    dev=torch.device("cpu"),
                )
            self.assertEqual(len(group), 2)
            self.assertEqual(group[0]["reward"], 1.0)
            self.assertEqual(group[0]["turns"], 2)
            self.assertEqual(group[1]["reward"], 0.0)
            self.assertEqual(group[1]["turns"], 1)

            ep_advs, turn_advs, has_sig = compute_turn_credit_advantages(
                [g["reward"] for g in group], group
            )
            self.assertTrue(has_sig)

            # Perturb live policy slightly so WARP anchor != live policy -> KL > 0
            with torch.no_grad():
                engine.proj.weight.add_(0.15)
            with (
                patch("stages.stage4_rl.train_unified_rl.build_packed_metadata", return_value=object()),
                patch(
                    "stages.stage4_rl.train_unified_rl.build_sweep2_schedule",
                    side_effect=lambda packed, pm: type("Sched", (), {"loss_subindices": torch.nonzero(pm, as_tuple=False).squeeze(-1)})(),
                ),
            ):
                pg_loss, n_toks, _, did_upd, metrics = _run_wave_ppo_updates(
                    engine,
                    opt,
                    [(group, ep_advs, turn_advs)],
                    sft_replay=None,
                    sft_replay_weight=0.0,
                    cpt_replay=None,
                    cpt_replay_weight=0.0,
                    eos_id=248044,
                    clip_low=0.20,
                    clip_high=0.28,
                    dev=torch.device("cpu"),
                    warp_anchor=warp,
                    loss_mode="turn_gspo",
                    dual_clip_c=3.0,
                    kl_beta=0.05,
                    kl_target=0.01,
                    ppo_epochs=1,
                    grad_clip_norm=1.0,
                    use_packed_old_logprobs=False,
                )
            self.assertTrue(did_upd)
            self.assertEqual(n_toks, 3.0)
            self.assertTrue(torch.isfinite(torch.tensor(pg_loss)))
            self.assertGreater(metrics["kl_div"], 0.0)
        finally:
            warp.close()
            res.close()

    def test_sampling_logprobs_and_entropy_follow_normalized_draw_distribution(self) -> None:
        policy = torch.tensor([[0.1, 0.3, 0.2, 0.4]])
        # At T=0.5, the top two have 25/29 mass after top-3 versus 25/30 before it.
        filtered = torch.tensor([[0.0, 0.36, 0.0, 0.64]])
        for temperature, top_k, top_p, expected in (
            (1.0, 0, 1.0, policy),
            (0.5, 2, 1.0, filtered),
            (0.5, 3, 0.84, filtered),
        ):
            with self.subTest(temperature=temperature, top_k=top_k, top_p=top_p):
                ids, raw_lp, entropy, sample_lp = sample_tokens_with_logprobs(
                    policy.log(), temperature=temperature, top_k=top_k, top_p=top_p,
                    return_entropy=True, return_sampling_logprobs=True,
                )
                torch.testing.assert_close(raw_lp, policy[0, ids].log())
                torch.testing.assert_close(sample_lp, expected[0, ids].log())
                torch.testing.assert_close(entropy, torch.special.entr(expected).sum(dim=1))
                if top_k == 0:
                    self.assertTrue(torch.equal(raw_lp, sample_lp))

    def test_oversized_prompt_rejected_before_any_session_or_cache(self) -> None:
        with (
            patch("src.rl_v3.rollout.EpisodeEnvSession") as session,
            patch("src.rl_v3.rollout.EngineDecodeCache") as cache,
            self.assertRaisesRegex(ValueError, "prompt"),
        ):
            rollout_multiplexed_wave(
                None, None, [{}, {}], None, prompt_ids=[[1, 2], [1, 2, 3, 4, 5]],
                group_size=2, max_turns=1, max_turn_tokens=4, max_episode_tokens=8,
                temperature=1.0, top_p=1.0, eos_ids=frozenset(), dev=torch.device("cpu"),
            )
        session.assert_not_called()
        cache.assert_not_called()

    def test_fast_topk_sampling_adaptive_kl_repetition_guard_and_pruning(self) -> None:
        torch.manual_seed(17)
        logits = torch.randn(3, 4096)
        toks, lps = sample_tokens_with_logprobs(logits, temperature=0.9, top_p=0.95, top_k=128, compute_logprobs=True)
        ref_lps = F.log_softmax(logits.float(), dim=-1).gather(-1, toks[:, None]).squeeze(-1)
        torch.testing.assert_close(lps, ref_lps, atol=1e-5, rtol=1e-5)

        toks2, zero_lps = sample_tokens_with_logprobs(logits, temperature=0.9, top_p=0.95, top_k=128, compute_logprobs=False)
        self.assertEqual(toks2.shape, (3,))
        torch.testing.assert_close(zero_lps, torch.zeros(3))

        # Adaptive KL controller increases beta on high KL, decreases on low KL, roundtrips state_dict
        ctrl = AdaptiveKLController(beta=0.02, target_kl=0.04, min_beta=0.005, max_beta=0.15)
        b_hi = ctrl.update(0.12)
        self.assertGreater(b_hi, 0.02)
        st = ctrl.state_dict()
        ctrl2 = AdaptiveKLController()
        ctrl2.load_state_dict(st)
        self.assertAlmostEqual(ctrl2.beta, b_hi, places=7)
        for _ in range(20):
            ctrl2.update(0.001)
        self.assertLess(ctrl2.beta, b_hi)
        self.assertGreaterEqual(ctrl2.beta, 0.005)

        # Warmup + cosine decay
        self.assertAlmostEqual(cosine_warmup_lr_scale(1, 1000, warmup_steps=50, min_lr_ratio=0.25), 1.0 / 50.0)
        self.assertAlmostEqual(cosine_warmup_lr_scale(50, 1000, warmup_steps=50, min_lr_ratio=0.25), 1.0)
        self.assertAlmostEqual(cosine_warmup_lr_scale(1000, 1000, warmup_steps=50, min_lr_ratio=0.25), 0.25)

        # Repetition collapse guard zeroes reward cleanly
        degenerate = ("Therefore the answer is 42. " * 12) + "\\boxed{42}"
        self.assertTrue(has_repetition_collapse(degenerate))
        self.assertFalse(has_repetition_collapse("By CRT, x = 42. Final Answer: \\boxed{42}"))

        # Checkpoint pruning keeps exact `keep_last` recent steps
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for s in (250, 500, 750, 1000, 1250):
                (root / f"step-{s:06d}").mkdir()
            _prune_old_step_checkpoints(root, keep_last=3)
            rem = sorted(p.name for p in root.iterdir() if p.is_dir())
            self.assertEqual(rem, ["step-000750", "step-001000", "step-001250"])

    def test_multiplexed_wave_and_multi_epoch_ppo_single_warp_swap(self) -> None:
        class TinyEngine(torch.nn.Module):
            def __init__(self, vocab: int = 32, dim: int = 8) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(dim, dim, bias=False)
                self.embed = torch.nn.Embedding(vocab, dim)
                self.embed.weight.requires_grad_(False)
                self.core = type("Core", (), {"embed_tokens": self.embed})()
                self.sweep2_moe = None
                self.sweep2_num_loops = 4
                self.last_sweep2_mean_token_loops = 2.2
                self.gradient_checkpointing = False

            def configure_long_context_chunking(self, enabled: bool) -> None:
                self.chunked = enabled

            def forward_packed(self, packed, schedule, *, input_ids: torch.Tensor) -> torch.Tensor:
                return self.proj(self.embed(input_ids))

        class FakeTok:
            id_to_text = {6: "Final Answer: \\boxed{4}", 7: "Final Answer: \\boxed{99}", 8: "Final Answer: \\boxed{10}"}

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [1, 2, 3]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return " ".join(self.id_to_text.get(i, "") for i in ids if i in self.id_to_text)

        class FakeWaveCache:
            def __init__(self, engine, **kwargs) -> None:
                self.engine = engine
                self.device = torch.device("cpu")

            def prefill_grouped(self, prompts: list[list[int]], group_size: int) -> torch.Tensor:
                # 2 tasks * 2 rollouts = 4 slots: task0 gets [6 (pass), 7 (fail)], task1 gets [8 (pass), 7 (fail)]
                logits = torch.full((len(prompts) * group_size, 32), -20.0)
                logits[0, 6] = 20.0
                logits[1, 7] = 20.0
                logits[2, 8] = 20.0
                logits[3, 7] = 20.0
                return logits

        engine = TinyEngine()
        opt = torch.optim.SGD([p for p in engine.parameters() if p.requires_grad], lr=0.05)
        warp = HostWARPAnchorBuffer(engine, ema_decay=0.95, slerp_alpha=0.5, pin_memory=False)
        res = SharedRLToolResources(max_workers=2, knowledge_db_path=None)
        tasks = [
            {"task_id": "w1", "verifier_type": "math", "prompt": "2+2?", "ground_truth": "4"},
            {"task_id": "w2", "verifier_type": "math", "prompt": "5+5?", "ground_truth": "10"},
        ]
        swap_calls = 0
        orig_swap = warp.swap_in_anchor

        def _counting_swap(m):
            nonlocal swap_calls
            swap_calls += 1
            return orig_swap(m)

        try:
            with patch("src.rl_v3.rollout.EngineDecodeCache", FakeWaveCache):
                grouped = rollout_multiplexed_wave(
                    engine,
                    FakeTok(),
                    tasks,
                    res,
                    group_size=2,
                    max_turns=1,
                    max_turn_tokens=1,
                    max_episode_tokens=64,
                    temperature=1.0,
                    top_p=1.0,
                    eos_ids=frozenset({6, 7, 8}),
                    dev=torch.device("cpu"),
                    compute_decode_logprobs=False,
                )
            self.assertEqual(len(grouped), 2)
            sig_groups = []
            for grp in grouped:
                ep_a, t_a, sig = compute_turn_credit_advantages([e["reward"] for e in grp], grp)
                self.assertTrue(sig)
                sig_groups.append((grp, ep_a, t_a))

            with (
                patch.object(warp, "swap_in_anchor", side_effect=_counting_swap),
                patch("stages.stage4_rl.train_unified_rl.build_packed_metadata", return_value=object()),
                patch(
                    "stages.stage4_rl.train_unified_rl.build_sweep2_schedule",
                    side_effect=lambda packed, pm: type("Sched", (), {"loss_subindices": torch.nonzero(pm, as_tuple=False).squeeze(-1)})(),
                ),
            ):
                pg_v, n_toks, _, did_u, m = _run_wave_ppo_updates(
                    engine,
                    opt,
                    sig_groups,
                    sft_replay=None,
                    sft_replay_weight=0.0,
                    cpt_replay=None,
                    cpt_replay_weight=0.0,
                    eos_id=248044,
                    clip_low=0.20,
                    clip_high=0.28,
                    dev=torch.device("cpu"),
                    warp_anchor=warp,
                    loss_mode="turn_gspo",
                    dual_clip_c=3.0,
                    kl_beta=0.03,
                    kl_target=0.05,
                    ppo_epochs=2,
                    grad_clip_norm=1.0,
                    use_packed_old_logprobs=True,
                )
            self.assertTrue(did_u)
            self.assertEqual(swap_calls, 1)  # Single WARP PCIe swap covers 2 tasks x 2 PPO epochs!
            self.assertEqual(n_toks, 4.0)
            self.assertEqual(m["ppo_epochs_run"], 2.0)
            self.assertTrue(torch.isfinite(torch.tensor(pg_v)))
        finally:
            warp.close()
            res.close()


class TestBwrapSandboxAndZeroHardcoding(unittest.TestCase):
    def test_bwrap_kernel_isolation_network_fs_and_rlimits(self) -> None:
        import os
        import shutil
        from src import runtime_config as runtime
        from src.rl_v3.sandbox import is_bwrap_available, run_sandboxed_python

        if shutil.which("bwrap") is None:
            self.skipTest("bwrap not installed on this host")
        self.assertTrue(is_bwrap_available())

        with tempfile.TemporaryDirectory(dir=runtime.SHM_TMP_ROOT, prefix="atsa_bwrap_test_") as tmp:
            ws = Path(tmp)
            # 1. Verify namespace isolation: cwd=/workspace, PID=2, /data and repo hidden, /etc read-only, network blocked
            probe = f"""
import json, os, socket
from pathlib import Path

repo_visible = Path({str(ROOT)!r}).exists()
data_visible = Path({str(runtime.DATA_ROOT)!r}).exists()
try:
    Path("/etc/atsa_should_fail").write_text("x")
    ro_blocked = False
except OSError:
    ro_blocked = True

try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    s.connect(("1.1.1.1", 80))
    net_blocked = False
except OSError:
    net_blocked = True

Path("/workspace/artifact.txt").write_text("isolated_ok", encoding="utf-8")
import numpy as np
import sympy as sp

print(json.dumps({{
    "cwd": os.getcwd(),
    "pid": os.getpid(),
    "repo_visible": repo_visible,
    "data_visible": data_visible,
    "ro_blocked": ro_blocked,
    "net_blocked": net_blocked,
    "np_sum": int(np.arange(5).sum()),
    "sp_val": int(sp.simplify("2*3 + 4")),
}}))
"""
            proc = run_sandboxed_python(["-c", probe], workspace_dir=ws, timeout_seconds=5.0)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            info = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(info["cwd"], "/workspace")
            self.assertLessEqual(info["pid"], 5)
            self.assertFalse(info["repo_visible"])
            self.assertFalse(info["data_visible"])
            self.assertTrue(info["ro_blocked"])
            self.assertTrue(info["net_blocked"])
            self.assertEqual(info["np_sum"], 10)
            self.assertEqual(info["sp_val"], 10)
            self.assertEqual((ws / "artifact.txt").read_text(encoding="utf-8"), "isolated_ok")

            # 2. Verify RLIMIT_AS catches memory bombs cleanly
            mem_bomb = run_sandboxed_python(
                ["-c", "x = bytearray(600 * 1024 * 1024)"],
                workspace_dir=ws,
                timeout_seconds=4.0,
                mem_mb=384,
            )
            self.assertNotEqual(mem_bomb.returncode, 0)

            # 3. Verify ATSA_SANDBOX_BACKEND=subprocess override works cleanly
            with patch.dict(os.environ, {"ATSA_SANDBOX_BACKEND": "subprocess"}):
                self.assertFalse(is_bwrap_available())
                fb = run_sandboxed_python(["-c", "print(42)"], workspace_dir=ws, timeout_seconds=3.0)
                self.assertEqual(fb.returncode, 0)
                self.assertEqual(fb.stdout.strip(), "42")

    def test_grader_and_lcb_under_bwrap_isolation(self) -> None:
        from src.rlvr_python_grader import grade_python_solution
        from src.rlvr_verifiers import verify_livecodebench_task

        # Valid solution passes with pass_fds completion channel intact under bwrap
        self.assertTrue(grade_python_solution("def add(a, b):\n    return a + b\n", "assert add(2, 3) == 5\n"))
        # Early sys.exit(0) still fails closed
        self.assertFalse(grade_python_solution("import sys; sys.exit(0)\n", "assert False\n"))
        # Host repo cannot be read inside bwrap grader
        probe_host = f"from pathlib import Path\nassert Path({str(ROOT / 'AGENTS.md')!r}).is_file()\n"
        self.assertFalse(grade_python_solution("x = 1\n", probe_host))

        # LiveCodeBench stdin & functional verification under bwrap
        lcb_stdin = verify_livecodebench_task(
            "```python\na, b = map(int, input().split())\nprint(a * b)\n```",
            [{"input": "6 7\n", "output": "42\n", "testtype": "stdin"}],
        )
        self.assertEqual(lcb_stdin, 1.0)

    def test_zero_hardcoded_user_home_paths(self) -> None:
        import re

        pat = re.compile(r"/home/[a-zA-Z0-9_.-]+")
        scan_targets = [
            *sorted((ROOT / "src").rglob("*.py")),
            *sorted((ROOT / "stages" / "stage4_rl").rglob("*.py")),
            ROOT / "tools" / "run_post_sft_v3_pipeline.py",
            ROOT / "tools" / "pretrain_124m_ablation.py",
            ROOT / "tools" / "eval_124m_ablation.py",
        ]
        offenders: list[str] = []
        for path in scan_targets:
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if pat.search(line):
                    offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
        self.assertEqual(offenders, [], msg="Hardcoded /home/<user> paths found:\n" + "\n".join(offenders))


class TestRLv3FrontierUpgrades(unittest.TestCase):
    def test_sapo_calibrated_gspo_and_rloo_exact_sharded_grads_and_asymmetry(self) -> None:
        from src.rl_v3.objectives import _turn_surrogate_from_logprobs

        # 1. Calibrated clip defaults: GSPO geometric-mean uses 3e-4/4e-4, token modes use 0.20/0.28
        self.assertEqual(resolve_clip_bounds("turn_gspo"), (DEFAULT_GSPO_EPS_LOW, DEFAULT_GSPO_EPS_HIGH))
        self.assertEqual(resolve_clip_bounds("token_dapo"), (DEFAULT_TOKEN_EPS_LOW, DEFAULT_TOKEN_EPS_HIGH))
        self.assertEqual(resolve_clip_bounds("rloo"), (DEFAULT_TOKEN_EPS_LOW, DEFAULT_TOKEN_EPS_HIGH))

        # 2. Exact sharded vs unsharded gradient parity across all 4 modes
        torch.manual_seed(202612)
        n_tok, dim, vocab = 13, 12, 23
        h0 = torch.randn(n_tok, dim, dtype=torch.float32)
        w0 = torch.randn(vocab, dim, dtype=torch.float32)
        targets = torch.randint(0, vocab, (n_tok,), dtype=torch.long)
        turn_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long)
        turn_advs = torch.tensor([0.85, -0.75, 0.40], dtype=torch.float32)
        turn_wts = torch.tensor([4.0, 5.0, 4.0], dtype=torch.float32)
        turn_wts_norm = turn_wts / turn_wts.sum()

        with torch.no_grad():
            base_lp = -F.cross_entropy(F.linear(h0, w0), targets, reduction="none")
            old_lp = base_lp + 0.12 * torch.randn_like(base_lp)
            anc_lp = base_lp - 0.08 * torch.randn_like(base_lp)
            roll_lp = old_lp + 0.05 * torch.randn_like(base_lp)

        for mode in ("sapo", "turn_gspo", "token_dapo", "rloo"):
            with self.subTest(loss_mode=mode):
                h_sh = h0.clone().requires_grad_(True)
                w_sh = w0.clone().requires_grad_(True)
                loss_sh, m_sh = sharded_turn_gspo_kl_loss(
                    h_sh,
                    targets,
                    w_sh,
                    old_lp,
                    anc_lp,
                    turn_ids,
                    turn_advs,
                    turn_weights=turn_wts,
                    loss_mode=mode,
                    kl_beta=0.03,
                    rollout_logprobs=roll_lp,
                    tis_cap=2.0,
                    mis_threshold=0.5,
                    shard_rows=4,
                )
                loss_sh.backward()

                h_ref = h0.clone().requires_grad_(True)
                w_ref = w0.clone().requires_grad_(True)
                lp_ref = -F.cross_entropy(F.linear(h_ref, w_ref), targets, reduction="none")
                eff_lo, eff_hi = resolve_clip_bounds(mode)
                loss_ref, m_ref = _turn_surrogate_from_logprobs(
                    lp_ref,
                    old_lp,
                    anc_lp,
                    turn_ids,
                    turn_advs,
                    turn_wts_norm,
                    loss_mode=mode,
                    eps_low=eff_lo,
                    eps_high=eff_hi,
                    dual_clip_c=3.0,
                    kl_beta=0.03,
                    roll_lp=roll_lp,
                    tis_cap=2.0,
                    mis_threshold=0.5,
                )
                loss_ref.backward()

                torch.testing.assert_close(loss_sh, loss_ref, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(h_sh.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(w_sh.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
                self.assertIn("clip_low_frac", m_sh)
                self.assertIn("clip_high_frac", m_sh)
                self.assertIn("mc_entropy", m_sh)
                self.assertGreater(m_sh["mc_entropy"], 0.0)
                self.assertAlmostEqual(m_sh["kl_rollout_train"], m_ref["kl_rollout_train"], places=6)

        # 3. SAPO asymmetric temperature: negative advantages attenuate strictly faster than positive at same |r-1|
        lp_var = torch.tensor([-1.0, -1.0], dtype=torch.float32, requires_grad=True)
        old_same = torch.tensor([-2.0, -2.0], dtype=torch.float32)  # ratio = exp(1.0) = 2.718
        loss_sapo, _ = _turn_surrogate_from_logprobs(
            lp_var,
            old_same,
            old_same,
            torch.tensor([0, 1], dtype=torch.long),
            torch.tensor([1.0, -1.0], dtype=torch.float32),
            torch.tensor([0.5, 0.5], dtype=torch.float32),
            loss_mode="sapo",
            eps_low=0.2,
            eps_high=0.28,
            dual_clip_c=3.0,
            kl_beta=0.0,
            sapo_tau_pos=1.0,
            sapo_tau_neg=1.5,
        )
        loss_sapo.backward()
        assert lp_var.grad is not None
        # Positive advantage pushes lp_var up (negative loss grad); negative advantage pushes lp_var down (positive loss grad)
        self.assertLess(float(lp_var.grad[0].item()), 0.0)
        self.assertGreater(float(lp_var.grad[1].item()), 0.0)
        # Sharper tau_neg > tau_pos yields smaller gradient magnitude on off-policy negative token
        self.assertLess(abs(float(lp_var.grad[1].item())), abs(float(lp_var.grad[0].item())))

    def test_ahpo_sparse_damping_strict_binary_and_dr_grpo_no_std_division(self) -> None:
        rewards = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        eps = [{"turn_token_counts": [10, 15]} for _ in rewards]

        # Pure RLOO / Dr. GRPO (default ahpo_neg_scale_min=1.0)
        ep_pure, t_pure, sig = compute_turn_credit_advantages(rewards, eps)
        self.assertTrue(sig)
        self.assertAlmostEqual(ep_pure[0], 1.0, places=6)
        self.assertAlmostEqual(ep_pure[1], -0.2, places=6)

        # A-HPO sparse negative damping (ahpo_neg_scale_min=0.6): R=1 unchanged, R=0 damped but strictly negative!
        ep_ahpo, t_ahpo, sig2 = compute_turn_credit_advantages(
            rewards, eps, ahpo_neg_scale_min=0.6
        )
        self.assertTrue(sig2)
        self.assertAlmostEqual(ep_ahpo[0], 1.0, places=6)
        for i in range(1, 6):
            self.assertLess(ep_ahpo[i], 0.0)
            self.assertAlmostEqual(ep_ahpo[i], -0.2 * 0.6, places=6)
            self.assertEqual(t_ahpo[i], [ep_ahpo[i], ep_ahpo[i]])

        # All-0 and all-1 groups produce zero advantage & has_signal=False
        for uniform in ([0.0] * 6, [1.0] * 6):
            ep_u, _, sig_u = compute_turn_credit_advantages(uniform, eps, ahpo_neg_scale_min=0.6)
            self.assertFalse(sig_u)
            self.assertEqual(ep_u, [0.0] * 6)

    def test_sharded_policy_and_kl_match_per_action_reference_after_rejection(self) -> None:
        rng = torch.Generator().manual_seed(955)
        for mode in ("sapo", "turn_gspo", "token_dapo", "rloo"):
            for _ in range(8):
                lengths = torch.randint(1, 10, (4,), generator=rng)
                turn_ids = torch.repeat_interleave(torch.arange(4), lengths)
                n = len(turn_ids)
                h = torch.randn(n, 6, generator=rng, requires_grad=True)
                w = torch.randn(17, 6, generator=rng, requires_grad=True)
                targets = torch.randint(17, (n,), generator=rng)
                adv = torch.randn(4, generator=rng)
                logits = h.double() @ w.double().T
                lp = logits.log_softmax(-1)[torch.arange(n), targets]
                old = lp.detach().float() + torch.randn(n, generator=rng) * 0.4
                anchor = old + torch.randn(n, generator=rng) * 0.6
                sampled = old + torch.randn(n, generator=rng) * 0.7
                rollout = old + 0.02 * torch.randn(n, generator=rng)
                rollout[turn_ids == 1] -= 1.5
                loss, metrics = sharded_turn_gspo_kl_loss(
                    h, targets, w, old, anchor, turn_ids, adv,
                    rollout_logprobs=rollout, sampling_logprobs=sampled,
                    loss_mode=mode, eps_low=0.2, eps_high=0.28, kl_beta=0.17, shard_rows=3,
                )
                # Dense double-precision oracle. Each retained action gets exactly 1/n.
                expected = 0.0
                for turn, advantage in enumerate(adv.tolist()):
                    positions = [i for i in range(n) if turn_ids[i] == turn]
                    drift = sum(float(rollout[i] - old[i]) for i in positions) / len(positions)
                    if abs(drift) > 0.5:
                        continue
                    for i in positions:
                        group = positions if mode == "turn_gspo" else [i]
                        ratio = (lp[group] - old[group]).mean().exp()
                        correction = (old[group] - sampled[group]).double().mean().exp().clamp(max=2)
                        if mode == "sapo":
                            tau = 1.0 if advantage >= 0 else 1.05
                            reward = advantage * 4 / tau * torch.sigmoid(tau * (ratio - 1))
                        else:
                            reward = min(advantage * ratio, advantage * ratio.clamp(0.8, 1.28))
                            if advantage < 0:
                                reward = max(reward, 3 * advantage)
                        ref_delta = anchor[i] - lp[i]
                        kl = ref_delta.exp() - 1 - ref_delta
                        expected += (-reward * correction + 0.17 * kl) / n
                actual_grads = torch.autograd.grad(loss, (h, w))
                expected_grads = torch.autograd.grad(expected, (h, w))
                torch.testing.assert_close(loss, expected.float(), atol=3e-6, rtol=2e-5)
                torch.testing.assert_close(actual_grads, expected_grads, atol=3e-6, rtol=2e-5)
                self.assertEqual(int(actual_grads[0][turn_ids == 1].count_nonzero()), 0)
                self.assertAlmostEqual(metrics["mis_drop_frac"], int(lengths[1]) / n, places=6)

    def test_tim_tis_mis_guard_and_safe_kl_clamp(self) -> None:
        from src.rl_v3.objectives import _turn_surrogate_from_logprobs

        # Raw policy drift only affects turn 1. Sampling transforms only affect turn 0.
        lp_var = torch.tensor([-1.0, -1.0, -1.0, -1.0], dtype=torch.float32, requires_grad=True)
        old_lp = torch.tensor([-1.0, -1.0, -1.0, -1.0], dtype=torch.float32)
        roll_lp = torch.tensor([-1.02, -1.02, -3.5, -3.5], dtype=torch.float32)  # Turn 1 drift = +2.5 > 0.5
        sampling_lp = torch.tensor([-1.6, -2.2, -1.0, -1.0])
        loss, m = _turn_surrogate_from_logprobs(
            lp_var,
            old_lp,
            old_lp,
            torch.tensor([0, 0, 1, 1], dtype=torch.long),
            torch.tensor([1.0, 1.0], dtype=torch.float32),
            torch.tensor([0.5, 0.5], dtype=torch.float32),
            loss_mode="sapo",
            eps_low=0.2,
            eps_high=0.28,
            dual_clip_c=3.0,
            kl_beta=0.0,
            roll_lp=roll_lp,
            sampling_lp=sampling_lp,
            tis_cap=2.0,
            mis_threshold=0.5,
        )
        loss.backward()
        assert lp_var.grad is not None
        self.assertAlmostEqual(m["mis_drop_frac"], 0.5, places=6)
        self.assertLess(m["kl_rollout_train"], 0.0)
        self.assertGreater(m["abs_tim_diff"], 1.0)
        # SAPO at ratio 1 has unit slope. TIS uses p_old/q, capped at 2; raw MIS masks turn 1.
        expected_grad = -0.25 * (old_lp - sampling_lp).exp().clamp(max=2.0)
        expected_grad[2:] = 0.0
        torch.testing.assert_close(lp_var.grad, expected_grad)

        # Safe KL clamp prevents NaN/Inf even on extreme anc_lp - lp_var = +30.0
        lp_ext = torch.tensor([-31.0, -1.0], dtype=torch.float32, requires_grad=True)
        anc_ext = torch.tensor([-1.0, -5.0], dtype=torch.float32)
        kl_loss, kl_m = _turn_surrogate_from_logprobs(
            lp_ext,
            lp_ext.detach(),
            anc_ext,
            torch.tensor([0, 1], dtype=torch.long),
            torch.tensor([0.0, 0.0], dtype=torch.float32),
            torch.tensor([0.5, 0.5], dtype=torch.float32),
            loss_mode="sapo",
            eps_low=0.2,
            eps_high=0.28,
            dual_clip_c=3.0,
            kl_beta=0.05,
        )
        kl_loss.backward()
        assert lp_ext.grad is not None
        self.assertTrue(torch.isfinite(kl_loss))
        self.assertTrue(bool(torch.isfinite(lp_ext.grad).all().item()))
        self.assertGreater(kl_m["kl_div"], 0.0)
        # When lp_ext[1] > anc_ext[1], KL pushes lp_ext[1] down (positive loss gradient)
        self.assertGreater(float(lp_ext.grad[1].item()), 0.0)

        # A tiny nonzero KL disappears in float32 if exp(x) is rounded before subtracting 1.
        live = torch.tensor([-1.0])
        anchor = live + 1e-4
        _, near = _turn_surrogate_from_logprobs(
            live, live, anchor, torch.zeros(1, dtype=torch.long), torch.zeros(1), torch.ones(1),
            loss_mode="sapo", eps_low=0.2, eps_high=0.28, dual_clip_c=3.0, kl_beta=0.05,
        )
        delta = (anchor - live).double()
        expected = (delta.exp() - 1.0 - delta).item()
        self.assertAlmostEqual(near["kl_div"], expected, delta=1e-11)

    def test_oversized_group_microbatch_splitting_exact_grad_equivalence_and_hmr_replay(self) -> None:
        from contextlib import contextmanager
        from stages.stage4_rl.train_unified_rl import _build_packed_microbatches

        class MockHMREngine(torch.nn.Module):
            def __init__(self, vocab: int = 24, dim: int = 8) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(dim, dim, bias=False)
                self.embed = torch.nn.Embedding(vocab, dim)
                self.embed.weight.requires_grad_(False)
                self.core = type("Core", (), {"embed_tokens": self.embed})()
                self.sweep2_moe = type(
                    "FakeMoE",
                    (),
                    {
                        "expert_bias": torch.zeros(4),
                        "reset_calls": 0,
                        "update_calls": 0,
                        "reset_step_stats": lambda self_: setattr(self_, "reset_calls", self_.reset_calls + 1),
                        "update_load_balance_biases": lambda self_: setattr(self_, "update_calls", self_.update_calls + 1),
                    },
                )()
                self.sweep2_num_loops = 4
                self.last_sweep2_mean_token_loops = 2.6
                self.last_sweep2_halt_flip_rate = 0.0
                self.gradient_checkpointing = False
                self.replay_events: list[str] = []

            def configure_long_context_chunking(self, enabled: bool) -> None:
                self.chunked = enabled

            @contextmanager
            def sweep2_replay_context(self, state, *, mode: str = "replay"):
                self.replay_events.append(mode)
                if mode == "capture" and isinstance(state, dict):
                    state["path"] = "dense"
                    state["captured"] = True
                yield state

            def forward_packed(self, packed, schedule, *, input_ids: torch.Tensor) -> torch.Tensor:
                return self.proj(self.embed(input_ids))

        # 4 episodes of unequal lengths (4..12 tokens) -> split vs unsplit must produce identical gradients!
        eps = [
            {
                "input_ids": [1, 2, 3, 4, 5, 6],
                "target_mask": [False, False, True, True, True, True],
                "turn_token_counts": [2, 2],
                "has_rollout_logprobs": True,
            },
            {
                "input_ids": [1, 2, 7, 8, 9, 10, 11, 12, 13, 14],
                "target_mask": [False, False, True, True, True, True, True, True, True, True],
                "turn_token_counts": [8],
                "has_rollout_logprobs": True,
            },
            {
                "input_ids": [1, 2, 3, 4, 5],
                "target_mask": [False, False, True, True, True],
                "turn_token_counts": [3],
                "has_rollout_logprobs": True,
            },
            {
                "input_ids": [1, 2, 6, 7, 8, 9, 10],
                "target_mask": [False, False, True, True, True, True, True],
                "turn_token_counts": [5],
                "has_rollout_logprobs": True,
            },
        ]
        ep_advs = [0.75, -0.25, 0.75, -0.25]
        t_advs = [[0.75, 0.75], [-0.25], [0.75], [-0.25]]

        torch.manual_seed(99)
        eng_unsplit = MockHMREngine()
        eng_split = MockHMREngine()
        eng_split.load_state_dict(eng_unsplit.state_dict())
        _set_mock_rollout_logprobs(eng_unsplit, eps)

        opt_unsplit = torch.optim.SGD([p for p in eng_unsplit.parameters() if p.requires_grad], lr=0.1)
        opt_split = torch.optim.SGD([p for p in eng_split.parameters() if p.requires_grad], lr=0.1)

        with (
            patch("stages.stage4_rl.train_unified_rl.build_packed_metadata", return_value=object()),
            patch(
                "stages.stage4_rl.train_unified_rl.build_sweep2_schedule",
                side_effect=lambda packed, pm: type("Sched", (), {"loss_subindices": torch.nonzero(pm, as_tuple=False).squeeze(-1)})(),
            ),
        ):
            mbs = _build_packed_microbatches(
                eps, ep_advs, dev=torch.device("cpu"), turn_advantages=t_advs,
                require_behavior_logprobs=False, max_pack_tokens=14,
            )
            self.assertGreater(len(mbs), 1)
            self.assertTrue(all(int(mb["inp"].numel()) <= 14 for mb in mbs))

            loss_u, toks_u, _, upd_u, m_u = _run_wave_ppo_updates(
                eng_unsplit,
                opt_unsplit,
                [(eps, ep_advs, t_advs)],
                sft_replay=None,
                sft_replay_weight=0.0,
                cpt_replay=None,
                cpt_replay_weight=0.0,
                eos_id=248044,
                clip_low=None,
                clip_high=None,
                dev=torch.device("cpu"),
                warp_anchor=None,
                loss_mode="sapo",
                dual_clip_c=3.0,
                kl_beta=0.02,
                kl_target=0.04,
                ppo_epochs=2,
                grad_clip_norm=10.0,
                use_packed_old_logprobs=True,
                max_pack_tokens=10000,
                enable_hmr=True,
                replay_moe=True,
            )
            loss_s, toks_s, _, upd_s, m_s = _run_wave_ppo_updates(
                eng_split,
                opt_split,
                [(eps, ep_advs, t_advs)],
                sft_replay=None,
                sft_replay_weight=0.0,
                cpt_replay=None,
                cpt_replay_weight=0.0,
                eos_id=248044,
                clip_low=None,
                clip_high=None,
                dev=torch.device("cpu"),
                warp_anchor=None,
                loss_mode="sapo",
                dual_clip_c=3.0,
                kl_beta=0.02,
                kl_target=0.04,
                ppo_epochs=2,
                grad_clip_norm=10.0,
                use_packed_old_logprobs=True,
                max_pack_tokens=14,
                enable_hmr=True,
                replay_moe=True,
            )

        self.assertTrue(upd_u and upd_s)
        self.assertGreater(m_u["grad_norm"], 0.0)
        self.assertEqual(m_u["mis_drop_frac"], 0.0)
        self.assertEqual(toks_u, toks_s)
        self.assertGreater(m_s["microbatches"], 1.0)
        self.assertAlmostEqual(loss_u, loss_s, places=5)
        # Updated weights after 2 PPO epochs must match bit-for-bit within FP32 tolerance!
        torch.testing.assert_close(eng_unsplit.proj.weight, eng_split.proj.weight, atol=1e-5, rtol=1e-5)
        # HMR capture ran on old_logprobs, replay ran across both PPO epochs!
        self.assertIn("capture", eng_unsplit.replay_events)
        self.assertEqual(eng_unsplit.replay_events.count("replay"), 2)
        # `.expert_bias` update was NEVER called (only reset_step_stats)!
        self.assertEqual(eng_unsplit.sweep2_moe.update_calls, 0)
        self.assertEqual(eng_unsplit.sweep2_moe.reset_calls, 2)

    def test_default_accelerations_and_ragen2_diversity_diagnostics(self) -> None:
        import inspect
        import os
        from src import runtime_config as runtime
        from src.core import blocks as core_blocks
        from src.omni_decode import IncrementalDecodeCache, PersistentRolloutEngine
        from src.omni_source_decode import SourceDecodeCache
        from src.omni_sweep_decode import SweepDecodeCache
        from stages.stage4_rl.train_unified_rl import _compute_wave_diversity_and_drift_metrics

        # All verified accelerations MUST default to enabled!
        if os.environ.get("ATSA_EXTENDED_TRITON") is None:
            self.assertTrue(runtime.EXTENDED_TRITON)
            self.assertTrue(core_blocks.USE_EXTENDED_TRITON_KERNELS)
        self.assertTrue(inspect.signature(SourceDecodeCache.__init__).parameters["fused_norms"].default)
        self.assertTrue(inspect.signature(SweepDecodeCache.__init__).parameters["fused_norms"].default)
        self.assertTrue(inspect.signature(IncrementalDecodeCache.__init__).parameters["fused_norms"].default)
        self.assertTrue(inspect.signature(PersistentRolloutEngine.__init__).parameters["fused_norms"].default)

        # RAGEN-2 template collapse & Lean 4 tactic-waterfall diagnostics
        diag = _compute_wave_diversity_and_drift_metrics(
            [
                {"final_answer_text": "same template", "truncated": True, "rollout_entropy": 0.4, "track": "math_tir"},
                {"final_answer_text": "same template", "truncated": False, "rollout_entropy": 0.6, "track": "math_tir"},
                {
                    "final_answer_text": "norm_num <;> (try simp_all) <;> (try omega)",
                    "truncated": False,
                    "rollout_entropy": 0.2,
                    "track": "lean4_formal",
                },
            ]
        )
        self.assertAlmostEqual(diag["unique_resp_ratio"], 2.0 / 3.0, places=5)
        self.assertAlmostEqual(diag["trunc_rate"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(diag["rollout_entropy"], 0.4, places=5)
        self.assertAlmostEqual(diag["lean_waterfall_rate"], 1.0, places=5)

    def test_tito_multi_turn_preserves_exact_sampled_token_ids_and_rollout_telemetry(self) -> None:
        # Verify TITO (Tokens-In, Tokens-Out): assistant turns keep exact sampled token IDs
        # verbatim (NEVER detokenize -> re-tokenize) while observation tokens have target_mask=False.
        class TinyEngine(torch.nn.Module):
            def __init__(self, vocab: int = 32, dim: int = 8) -> None:
                super().__init__()
                self.embed = torch.nn.Embedding(vocab, dim)
                self.core = type("Core", (), {"embed_tokens": self.embed})()
                self.sweep2_num_loops = 4
                self.last_sweep2_mean_token_loops = 2.4
                self.gradient_checkpointing = False

        class NonRoundtripTok:
            # Deliberately make encode(decode(g_ids)) != g_ids to prove TITO never re-tokenizes assistant turns!
            id_to_text = {
                11: '<tool_call>{"name": "run_python", "arguments": {"code": "print(7*6)"}}</tool_call>',
                12: "Final Answer: \\boxed{42}",
            }

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                # Returns distinct prompt/obs IDs [20, 21] that never collide with sampled IDs 11, 12, 13
                return [20, 21]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return " ".join(self.id_to_text.get(i, "") for i in ids if i in self.id_to_text)

        class MultiTurnCache:
            def __init__(self, engine, **kwargs) -> None:
                self.engine = engine
                self.device = torch.device("cpu")
                self.lens: list[int] = []

            def prefill_grouped(self, prompts: list[list[int]], group_size: int) -> torch.Tensor:
                self.lens = [len(prompts[0])] * group_size
                logits = torch.full((group_size, 32), -5.0)
                logits[:, 11] = 5.0  # Turn 1 sampled token ID = 11 (tool call)
                return logits

            def snapshot_slot(self, slot: int):
                return type("Snap", (), {"src_len": self.lens[slot]})()

            def restore_snapshots(self, snaps) -> None:
                self.lens = [s.src_len for s in snaps]

            def append_tokens(self, chunks: list[list[int]]) -> torch.Tensor:
                self.lens = [length + len(chunk) for length, chunk in zip(self.lens, chunks)]
                logits = torch.full((len(chunks), 32), -5.0)
                logits[:, 12] = 5.0  # Turn 2 sampled token ID = 12 (final answer)
                return logits

        res = SharedRLToolResources(max_workers=2, knowledge_db_path=None)
        task = {"task_id": "tito_1", "verifier_type": "math", "prompt": "7*6?", "ground_truth": "42"}
        try:
            with patch("src.rl_v3.rollout.EngineDecodeCache", MultiTurnCache):
                grouped = rollout_multiplexed_wave(
                    TinyEngine(),
                    NonRoundtripTok(),
                    [task],
                    res,
                    group_size=2,
                    max_turns=3,
                    max_turn_tokens=1,
                    max_episode_tokens=64,
                    temperature=0.95,
                    top_p=0.95,
                    eos_ids=frozenset({11, 12}),
                    dev=torch.device("cpu"),
                    compute_decode_logprobs=True,
                )
            ep = grouped[0][0]
            self.assertEqual(ep["reward"], 1.0)
            self.assertTrue(ep["has_rollout_logprobs"])
            # Top-p retains a single token in each turn, even though the raw policy is stochastic.
            self.assertEqual(ep["rollout_entropy"], 0.0)
            self.assertEqual(ep["sampling_logprobs"], [0.0, 0.0])
            self.assertFalse(ep["truncated"])
            self.assertFalse(ep["ended_on_tool_call"])
            self.assertEqual(ep["protocol_errors"], 0)
            # Exact TITO sequence: prompt [20, 21] + turn1 [11] + obs [20, 21] + turn2 [12]
            self.assertEqual(ep["input_ids"], [20, 21, 11, 20, 21, 12])
            # Strict action-only mask: True ONLY on assistant tokens 11 and 12!
            self.assertEqual(ep["target_mask"], [False, False, True, False, False, True])
            self.assertEqual(len(ep["behavior_logprobs"]), 2)
            self.assertTrue(all(lp < 0.0 for lp in ep["behavior_logprobs"]))
            with (
                patch("src.rl_v3.rollout.EngineDecodeCache", MultiTurnCache),
                patch.object(EpisodeEnvSession, "step_turn", side_effect=RuntimeError("worker failed")),
                self.assertRaisesRegex(RuntimeError, "worker failed"),
            ):
                rollout_multiplexed_wave(
                    TinyEngine(), NonRoundtripTok(), [task], res,
                    group_size=2, max_turns=1, max_turn_tokens=1, max_episode_tokens=64,
                    temperature=1.0, top_p=1.0, eos_ids=frozenset({11}), dev=torch.device("cpu"),
                )
        finally:
            res.close()

    def test_sapo_exact_analytical_grad_gspo_token_equivalence_tis_sign_and_shard_invariance(self) -> None:
        from src.rl_v3.objectives import _turn_surrogate_from_logprobs

        # 1. Exact analytical SAPO gradient w.r.t. logp_new:
        #    d(-soft_ratio * A * tis * w_tok) / d(lp) = -(4 * sig * (1 - sig) * ratio * A * tis * w_tok)
        lp_var = torch.tensor([-1.2, -0.7, -2.5, -0.4], dtype=torch.float32, requires_grad=True)
        old_lp = torch.tensor([-1.5, -0.9, -2.1, -0.8], dtype=torch.float32)
        roll_lp = torch.tensor([-1.6, -0.5, -2.3, -0.7], dtype=torch.float32)
        t_ids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        t_adv = torch.tensor([0.8, -0.6], dtype=torch.float32)
        t_wt = torch.tensor([0.5, 0.5], dtype=torch.float32)
        tau_pos, tau_neg, tis_cap = 1.0, 1.05, 2.0
        loss, m = _turn_surrogate_from_logprobs(
            lp_var,
            old_lp,
            old_lp,
            t_ids,
            t_adv,
            t_wt,
            loss_mode="sapo",
            eps_low=0.2,
            eps_high=0.28,
            dual_clip_c=3.0,
            kl_beta=0.0,
            sapo_tau_pos=tau_pos,
            sapo_tau_neg=tau_neg,
            roll_lp=roll_lp,
            tis_cap=tis_cap,
            mis_threshold=5.0,
        )
        loss.backward()
        assert lp_var.grad is not None
        with torch.no_grad():
            adv_tok = t_adv[t_ids]
            w_tok = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32)
            ratio = torch.exp(lp_var - old_lp)
            tau = torch.where(adv_tok > 0.0, torch.full_like(adv_tok, tau_pos), torch.full_like(adv_tok, tau_neg))
            sig = torch.sigmoid(tau * (ratio - 1.0))
            eff_gate = 4.0 * sig * (1.0 - sig)
            # TIS weight MUST be exp(old_lp - roll_lp) = pi_old / pi_roll, capped at tis_cap
            tis = torch.exp(old_lp - roll_lp).clamp(max=tis_cap)
            expected_grad = -(eff_gate * ratio * adv_tok * tis * w_tok)
        torch.testing.assert_close(lp_var.grad, expected_grad, atol=1e-6, rtol=1e-6)
        # Verify TIS sign direction explicitly:
        # tok 0: old (-1.5) > roll (-1.6) => pi_old/pi_roll > 1 (upweight);
        # tok 1: old (-0.9) < roll (-0.5) => pi_old/pi_roll < 1 (downweight).
        self.assertGreater(float(tis[0].item()), 1.0)
        self.assertLess(float(tis[1].item()), 1.0)

        # 2. Turn-GSPO exact equivalence to stop-gradient GSPO-token form + Dual-Clip floor
        lp_gspo = torch.tensor([-1.0, -1.0001, -2.0, -0.5], dtype=torch.float32, requires_grad=True)
        old_gspo = torch.tensor([-1.0001, -1.0, -3.5, -2.5], dtype=torch.float32)
        t_adv_g = torch.tensor([1.0, -1.0], dtype=torch.float32)
        loss_g, _ = _turn_surrogate_from_logprobs(
            lp_gspo,
            old_gspo,
            old_gspo,
            t_ids,
            t_adv_g,
            t_wt,
            loss_mode="turn_gspo",
            eps_low=3e-4,
            eps_high=4e-4,
            dual_clip_c=3.0,
            kl_beta=0.0,
        )
        loss_g.backward()
        assert lp_gspo.grad is not None
        # Turn 0 unclipped: s_0 = exp(mean([1e-4, -1e-4])) = 1.0 -> stop-grad GSPO-token grad = -s_0 * A_0 * (w_0 / L_0)
        torch.testing.assert_close(
            lp_gspo.grad[:2],
            torch.tensor([-0.25, -0.25], dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        )
        # Turn 1 has ratio = exp(mean([1.5, 2.0])) = exp(1.75) > 3.0 with A=-1.0 -> Dual-Clip floors at -3.0 => zero grad!
        torch.testing.assert_close(
            lp_gspo.grad[2:],
            torch.tensor([0.0, 0.0], dtype=torch.float32),
            atol=1e-6,
            rtol=1e-6,
        )

        # 3. Exact shard invariance: shard_rows=4 vs shard_rows=4096 produce identical loss AND gradients
        torch.manual_seed(2026)
        h_base = torch.randn(17, 16, dtype=torch.float32)
        w_base = torch.randn(31, 16, dtype=torch.float32)
        tgts = torch.randint(0, 31, (17,), dtype=torch.long)
        old_l = torch.randn(17, dtype=torch.float32) - 3.0
        anc_l = old_l - 0.15
        roll_l = old_l + 0.05
        turn_i = torch.tensor([0] * 5 + [1] * 6 + [2] * 6, dtype=torch.long)
        turn_a = torch.tensor([0.75, -0.25, 0.5], dtype=torch.float32)
        for mode in ("sapo", "turn_gspo"):
            h4 = h_base.clone().requires_grad_(True)
            w4 = w_base.clone().requires_grad_(True)
            l4, m4 = sharded_turn_gspo_kl_loss(
                h4, tgts, w4, old_l, anc_l, turn_i, turn_a,
                loss_mode=mode, kl_beta=0.02, rollout_logprobs=roll_l, shard_rows=4,
            )
            l4.backward()
            h4k = h_base.clone().requires_grad_(True)
            w4k = w_base.clone().requires_grad_(True)
            l4k, m4k = sharded_turn_gspo_kl_loss(
                h4k, tgts, w4k, old_l, anc_l, turn_i, turn_a,
                loss_mode=mode, kl_beta=0.02, rollout_logprobs=roll_l, shard_rows=4096,
            )
            l4k.backward()
            torch.testing.assert_close(l4, l4k, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(h4.grad, h4k.grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(w4.grad, w4k.grad, atol=1e-5, rtol=1e-5)
            self.assertAlmostEqual(m4["kl_div"], m4k["kl_div"], places=6)

    def test_r3_only_mode_without_hmr_and_dense_bptt_clamped_replay(self) -> None:
        from contextlib import contextmanager

        # 1. Verify --no-hmr (enable_hmr=False) with replay_moe=True STILL captures & replays R3!
        seen_states: list[tuple[str, bool, bool]] = []

        class R3ProbeEngine(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(8, 8, bias=False)
                self.embed = torch.nn.Embedding(16, 8)
                self.embed.weight.requires_grad_(False)
                self.core = type("Core", (), {"embed_tokens": self.embed})()
                self.sweep2_moe = None
                self.sweep2_num_loops = 4
                self.last_sweep2_mean_token_loops = 2.5
                self.last_sweep2_halt_flip_rate = 0.0
                self.gradient_checkpointing = False

            def configure_long_context_chunking(self, enabled: bool) -> None:
                pass

            @contextmanager
            def sweep2_replay_context(self, state, *, mode: str = "replay"):
                seen_states.append((mode, bool(state.get("replay_halt")), bool(state.get("replay_moe"))))
                if mode == "capture":
                    state["path"] = "dense"
                yield state

            def forward_packed(self, packed, schedule, *, input_ids: torch.Tensor) -> torch.Tensor:
                return self.proj(self.embed(input_ids))

        eng = R3ProbeEngine()
        opt = torch.optim.SGD([eng.proj.weight], lr=0.05)
        eps = [
            {
                "input_ids": [1, 2, 3, 4, 5],
                "target_mask": [False, False, True, True, True],
                "turn_token_counts": [3],
                "has_rollout_logprobs": True,
            }
        ]
        _set_mock_rollout_logprobs(eng, eps)
        with (
            patch("stages.stage4_rl.train_unified_rl.build_packed_metadata", return_value=object()),
            patch(
                "stages.stage4_rl.train_unified_rl.build_sweep2_schedule",
                side_effect=lambda packed, pm: type("Sched", (), {"loss_subindices": torch.nonzero(pm, as_tuple=False).squeeze(-1)})(),
            ),
        ):
            _run_wave_ppo_updates(
                eng,
                opt,
                [(eps, [1.0], [[1.0]])],
                sft_replay=None,
                sft_replay_weight=0.0,
                cpt_replay=None,
                cpt_replay_weight=0.0,
                eos_id=248044,
                clip_low=None,
                clip_high=None,
                dev=torch.device("cpu"),
                warp_anchor=None,
                loss_mode="sapo",
                dual_clip_c=3.0,
                kl_beta=0.02,
                kl_target=0.04,
                ppo_epochs=2,
                grad_clip_norm=1.0,
                use_packed_old_logprobs=True,
                enable_hmr=False,
                replay_moe=True,
            )
        self.assertEqual(
            seen_states,
            [("capture", False, True), ("replay", False, True), ("replay", False, True)],
        )

    def test_optimizer_router_lr_groups_and_frozen_invariants_with_real_moe_names(self) -> None:
        from src.omni_substep_moe import SubstepSwiGLUMoEBank
        from src.rl_v3.rollout import configure_rl_v3_optimizer

        # Build a lightweight mock engine using the REAL SubstepSwiGLUMoEBank parameter names
        class MiniEngine(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.core = torch.nn.Module()
                self.core.embed_tokens = torch.nn.Embedding(32, 16)
                self.core.lm_head = torch.nn.Linear(16, 32, bias=False)
                self.core.lm_head.weight = self.core.embed_tokens.weight
                self.core.final_norm = torch.nn.LayerNorm(16)
                self.core.stem = torch.nn.Linear(16, 16, bias=False)
                self.core.procedure = torch.nn.Linear(16, 16, bias=False)
                self.core.controller = torch.nn.Module()
                self.core.controller.loop_query_embed = torch.nn.Parameter(torch.zeros(4, 5, 16))
                self.memory = torch.nn.Module()
                self.memory.mem_gain = torch.nn.Parameter(torch.tensor(0.05))
                self.sweep2_moe = SubstepSwiGLUMoEBank(
                    num_blocks=2, hidden_dim=16, num_experts=4, top_k=2, expert_dim=8
                ).enable_loop_routing(max_loops=4)

        eng = MiniEngine()
        opt, stats = configure_rl_v3_optimizer(
            eng,
            lr=2e-6,
            proc_lr=4e-6,
            loop_mem_lr=8e-6,
            router_lr_scale=0.25,
            source_lr_scale=0.2,
            lexical_lr_scale=0.0,
            use_8bit=False,
        )
        param_to_group = {
            id(p): (g["group_name"], float(g["lr"]), float(g["weight_decay"]))
            for g in opt.param_groups
            for p in g["params"]
        }
        # Lexical weights frozen & excluded
        self.assertFalse(eng.core.embed_tokens.weight.requires_grad)
        self.assertFalse(eng.core.lm_head.weight.requires_grad)
        self.assertNotIn(id(eng.core.embed_tokens.weight), param_to_group)
        # MoE `.expert_bias` frozen & excluded; router params in 0.25x router LR group!
        for blk in eng.sweep2_moe.blocks:
            self.assertFalse(blk.expert_bias.requires_grad)
            self.assertNotIn(id(blk.expert_bias), param_to_group)
            for rp in (blk.router_weight, blk.substep_bias, blk.loop_router_bias):
                g_name, g_lr, _ = param_to_group[id(rp)]
                self.assertTrue(g_name.startswith("moe_router_"), msg=f"unexpected group {g_name}")
                self.assertAlmostEqual(g_lr, 4e-6 * 0.25, places=12)
            # Expert FFNs stay at full proc_lr
            for ep in (blk.gate_up_proj, blk.down_proj):
                g_name, g_lr, _ = param_to_group[id(ep)]
                self.assertEqual(g_name, "procedure_wd")
                self.assertAlmostEqual(g_lr, 4e-6, places=12)
        # Controller loop & memory params stay in loop_memory group
        self.assertEqual(param_to_group[id(eng.core.controller.loop_query_embed)][0], "loop_memory")
        self.assertEqual(param_to_group[id(eng.memory.mem_gain)][0], "loop_memory")
        self.assertGreater(stats["frozen_tensors"], 0)

    def test_swe_workspace_tool_edge_cases_never_raise(self) -> None:
        res = SharedRLToolResources(max_workers=1, knowledge_db_path=None)
        task = {
            "task_id": "swe_edge",
            "rl_track": "swe_workspace",
            "verifier_type": "code_test",
            "prompt": "Fix solution.py",
            "reference_solution": "def f(x):\n    return x + 1\n",
            "verifier_payload": {"test_code": "assert f(1) == 2\nassert f(2) == 3\n"},
        }
        sess = EpisodeEnvSession(task=task, resources=res)
        try:
            # 1. `list_files` called on a file (`smoke_check.py`) must return clean observation, not NotADirectoryError
            o_file = sess.step_turn(
                '<tool_call>{"name": "list_files", "arguments": {"path": "smoke_check.py"}}</tool_call>',
                [1],
                is_final_allowed_turn=False,
            )
            self.assertTrue(o_file.had_error)
            self.assertIn("NotADirectoryError", o_file.observation_text)

            # 2. `read_file` with non-integer line numbers must not raise ValueError
            o_read = sess.step_turn(
                '<tool_call>{"name": "read_file", "arguments": {"path": "solution.py", "start_line": "first", "end_line": "last"}}</tool_call>',
                [2],
                is_final_allowed_turn=False,
            )
            self.assertFalse(o_read.had_error)
            self.assertIn("File `solution.py`", o_read.observation_text)

            # 3. `edit_file` targeting a directory (`.`) must return IsADirectoryError cleanly
            o_dir = sess.step_turn(
                '<tool_call>{"name": "edit_file", "arguments": {"path": ".", "content": "x = 1"}}</tool_call>',
                [3],
                is_final_allowed_turn=False,
            )
            self.assertTrue(o_dir.had_error)
            self.assertIn("IsADirectoryError", o_dir.observation_text)
        finally:
            sess.close()
            res.close()


class TestRLv3DemoBoundaryAndReplayFixes(unittest.TestCase):
    """Unit tests covering English demo failure-mode fixes, replay streams, and rollout guards."""

    def test_verified_trajectory_replay_buffer_strict_admission_and_boundary_isolation(self) -> None:
        vbuf = VerifiedTrajectoryReplayBuffer(capacity=4, max_episode_tokens=512)
        bad_trunc = {
            "reward": 1.0,
            "truncated": True,
            "cot_leaked": False,
            "ended_on_tool_call": False,
            "protocol_errors": 0,
            "tool_calls": 1,
            "input_ids": [10, 11, 12, 13],
            "target_mask": [False, False, True, True],
        }
        self.assertFalse(vbuf.consider_group({"task_id": "t1"}, [bad_trunc]))
        good_1 = {
            **bad_trunc,
            "truncated": False,
            "input_ids": [10, 11, 21, 22, 23],
            "target_mask": [False, False, True, True, True],
        }
        good_2 = {
            **bad_trunc,
            "truncated": False,
            "tool_calls": 2,
            "input_ids": [30, 31, 41, 42, 32, 43],
            "target_mask": [False, False, True, True, False, True],
        }
        self.assertTrue(vbuf.consider_group({"task_id": "t1", "prompt_style": 1}, [good_1]))
        self.assertTrue(vbuf.consider_group({"task_id": "t2", "prompt_style": 2}, [good_2]))
        self.assertEqual(len(vbuf), 2)

        vbuf_restored = VerifiedTrajectoryReplayBuffer(capacity=4, max_episode_tokens=512)
        vbuf_restored.load_state_dict(vbuf.state_dict())
        self.assertEqual(len(vbuf_restored), 2)

        with (
            patch("stages.stage4_rl.train_unified_rl.build_packed_metadata", return_value=object()),
            patch(
                "stages.stage4_rl.train_unified_rl.build_sweep2_schedule",
                side_effect=lambda packed, pm, **kw: type(
                    "Sched", (), {"loss_subindices": torch.nonzero(pm, as_tuple=False).squeeze(-1)}
                )(),
            ),
        ):
            batch = vbuf_restored.sample_batch(random.Random(3), torch.device("cpu"), seq_len=128)
        self.assertIsNotNone(batch)
        assert batch is not None
        _inp, _packed, _sched, tgt = batch
        self.assertTrue(set(tgt.tolist()).issubset({21, 22, 23, 41, 42, 43}))
        self.assertNotIn(10, tgt.tolist())
        self.assertNotIn(30, tgt.tolist())

    def test_full_episode_survives_verified_replay_and_resume(self) -> None:
        ids = list(range(12288))
        mask = [idx % 3 != 0 for idx in ids]
        buf = VerifiedTrajectoryReplayBuffer()
        self.assertTrue(buf.consider_group({"task_id": "long"}, [{"reward": 1.0, "input_ids": ids, "target_mask": mask}]))
        restored = VerifiedTrajectoryReplayBuffer()
        restored.load_state_dict(buf.state_dict())
        with (
            patch("stages.stage4_rl.train_unified_rl.build_packed_metadata"),
            patch("stages.stage4_rl.train_unified_rl.build_sweep2_schedule") as schedule,
        ):
            batch = restored.sample_batch(random.Random(7), torch.device("cpu"))
        self.assertIsNotNone(batch)
        inputs, _, _, targets = batch
        self.assertEqual(inputs.tolist(), ids)
        self.assertEqual(targets.tolist(), [idx for idx in ids if mask[idx]])
        self.assertEqual(schedule.call_args.args[1].tolist(), mask[1:] + [False])

    def test_sft_replay_targeted_mix_backward_compatible_state_and_control_dialogues(self) -> None:
        from transformers import AutoTokenizer
        from src import runtime_config as runtime
        from src.cpt_streams import SFTv3ReplayStream
        from src.rl_v3.control_examples import control_messages
        from src.rl_v3.short_dialogues import ShortDialogues
        from src.sft_loss_mask import encode_assistant_only_episode

        tok = AutoTokenizer.from_pretrained(str(runtime.DONOR_DIR), trust_remote_code=True, local_files_only=True)
        for seed in range(12):
            msgs = control_messages(seed)
            ep = encode_assistant_only_episode(tok, msgs)
            self.assertGreater(sum(ep.target_mask), 0)

        nl = chr(10)
        topics = ("gravity", "photosynthesis", "thermodynamics", "magnetism", "tectonics", "catalysis")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            recs = [
                {
                    "source_dataset": "dolci-instruct-sft-opus5.5",
                    "messages": [
                        {"role": "user", "content": f"How does {tp} work in nature?"},
                        {"role": "assistant", "content": f"In nature, {tp} operates through fundamental physical principles."},
                    ],
                }
                for tp in topics
            ]
            (tmp / "train_b_2k.jsonl").write_text(
                nl.join(json.dumps(r) for r in recs) + nl, encoding="utf-8"
            )
            sd = ShortDialogues(tmp, tok)
            self.assertEqual(len(sd._pairs), 6)
            d_msgs = next(sd.messages(s) for s in range(20) if len(sd.messages(s)) >= 4)
            asst_losses = [m.get("loss", True) for m in d_msgs if m["role"] == "assistant"]
            self.assertTrue(asst_losses[-1])
            self.assertTrue(all(not x for x in asst_losses[:-1]))

            stream = SFTv3ReplayStream(tmp, runtime.DONOR_DIR, seed=11, enable_targeted_mix=True)
            stream._sample_control_episode(2048)
            stream._aux_rng.random()
            st = stream.state_dict()
            stream2 = SFTv3ReplayStream(tmp, runtime.DONOR_DIR, seed=11, enable_targeted_mix=True)
            stream2.load_state_dict({key: st[key] for key in ("inventory", "seed", "rng_state")})
            self.assertEqual(stream2.rng.getstate(), stream.rng.getstate())
            stream2.load_state_dict(st)
            self.assertEqual(stream2.state_dict(), st)
            with (
                patch("src.cpt_streams.build_packed_metadata", return_value=object()),
                patch(
                    "src.cpt_streams.build_sweep2_schedule",
                    side_effect=lambda packed, pm, **kw: type(
                        "Sched", (), {"loss_subindices": torch.nonzero(pm, as_tuple=False).squeeze(-1)}
                    )(),
                ),
            ):
                for _ in range(4):
                    inp, _pk, sched, tgt = stream2.next_batch(torch.device("cpu"), seq_len=1024)
                    ref, _, ref_sched, ref_tgt = stream.next_batch(torch.device("cpu"), seq_len=1024)
                    self.assertTrue(torch.equal(inp, ref))
                    self.assertTrue(torch.equal(tgt, ref_tgt))
                    self.assertTrue(torch.equal(sched.loss_subindices, ref_sched.loss_subindices))
                    self.assertEqual(stream2.state_dict(), stream.state_dict())
            self.assertGreater(tgt.numel(), 0)
            self.assertEqual(sched.loss_subindices.numel(), tgt.numel())

    def test_tool_call_close_stop_token_and_single_im_end_closure(self) -> None:
        from transformers import AutoTokenizer
        from src import runtime_config as runtime

        nl = chr(10)
        tok = AutoTokenizer.from_pretrained(str(runtime.DONOR_DIR), trust_remote_code=True, local_files_only=True)
        im_end_id = int(tok.convert_tokens_to_ids("<|im_end|>"))
        tool_close_id = int(tok.convert_tokens_to_ids("</tool_call>"))
        code = "s = '<tool_call></tool_call>'\nprint(6*7)"
        call_ids = list(
            tok.encode(
                "<tool_call>" + json.dumps({"name": "run_python", "arguments": {"code": code}}),
                add_special_tokens=False,
            )
        )
        turn0_seq = [*call_ids, tool_close_id, 999, 998]
        turn1_seq = [*list(tok.encode("The answer is 42.", add_special_tokens=False)), im_end_id]

        class ScriptedCache:
            def __init__(self, engine: object, **_kwargs: object) -> None:
                self.engine = engine
                self.device = torch.device("cpu")
                self.turn = 0
                self.step_i = 0
                self.lens: list[int] = []

            def _logit_for(self, tok_id: int, bsz: int) -> torch.Tensor:
                out = torch.full((bsz, 248320), -50.0)
                out[:, tok_id] = 50.0
                return out

            def prefill_grouped(self, prompts: list[list[int]], group_size: int) -> torch.Tensor:
                self.lens = [len(prompts[0])] * group_size
                return self._logit_for(turn0_seq[0], group_size)

            def step(self, token_ids: torch.Tensor) -> torch.Tensor:
                self.step_i += 1
                seq = turn0_seq if self.turn == 0 else turn1_seq
                nxt = seq[min(self.step_i, len(seq) - 1)]
                self.lens = [length + 1 for length in self.lens]
                return self._logit_for(nxt, int(token_ids.numel()))

            def get_mean_loops(self) -> list[float]:
                return [2.0 for _ in self.lens]

            def snapshot_slot(self, slot: int) -> object:
                return type("S", (), {"src_len": self.lens[slot]})()

            def restore_snapshots(self, snaps: list[object]) -> None:
                self.lens = [s.src_len for s in snaps]

            def append_tokens(self, chunks: list[list[int]]) -> torch.Tensor:
                self.lens = [length + len(chunk) for length, chunk in zip(self.lens, chunks)]
                self.turn = 1
                self.step_i = 0
                return self._logit_for(turn1_seq[0], len(chunks))

        class MiniEng(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(1, 1))
                self.core = type("C", (), {"embed_tokens": type("E", (), {"weight": self.w})()})()
                self.sweep2_num_loops = 4
                self.gradient_checkpointing = False

        res = SharedRLToolResources(max_workers=1, knowledge_db_path=None)
        try:
            t_math = {
                "task_id": "m42",
                "rl_track": "math_tir",
                "verifier_type": "math",
                "prompt": "6*7?",
                "ground_truth": "42",
                "direct_answer": False,
            }
            with patch("src.rl_v3.rollout.EngineDecodeCache", ScriptedCache):
                grouped = rollout_multiplexed_wave(
                    MiniEng(),
                    tok,
                    [t_math],
                    res,
                    group_size=1,
                    max_turns=3,
                    max_turn_tokens=64,
                    max_episode_tokens=512,
                    temperature=0.0,
                    top_p=1.0,
                    eos_ids=frozenset({248044, im_end_id}),
                    dev=torch.device("cpu"),
                )
            ep = grouped[0][0]
            self.assertEqual(ep["reward"], 1.0)
            self.assertNotIn(999, ep["input_ids"])
            rendered = tok.decode(ep["input_ids"], skip_special_tokens=False)
            expected_sub = f"</tool_call><|im_end|>{nl}<|im_start|>tool{nl}42<|im_end|>{nl}<|im_start|>assistant{nl}"
            self.assertIn(expected_sub, rendered)
            self.assertNotIn("<|im_end|><|im_end|>", rendered)
        finally:
            res.close()

    def test_swe_native_tools_loop_breaker_ood_streak_and_prompt_styles(self) -> None:
        from src.rl_v3.envs import has_unverified_code_signature, render_user_prompt_for_task

        nl = chr(10)
        for style in (0, 1, 2):
            for direct in (True, False):
                for tr in ("math_tir", "code_algo", "swe_workspace"):
                    txt = render_user_prompt_for_task(
                        {"rl_track": tr, "prompt": "Solve X.", "direct_answer": direct, "prompt_style": style}
                    )
                    self.assertIn("Solve X.", txt)
        self.assertTrue(
            has_unverified_code_signature(
                {
                    "source_dataset": "prev_rl/phase4a/rlvr-code-tests",
                    "prompt": "Write a function to add two numbers.",
                    "verifier_payload": {"function_decl": "invalid_decl", "test_code": "assert add(1, 2) == 3"},
                }
            )
        )

        res = SharedRLToolResources(max_workers=1, knowledge_db_path=None)
        try:
            swe_task = {
                "task_id": "swe_native_t",
                "rl_track": "swe_workspace",
                "verifier_type": "code_test",
                "prompt": "Fix double_val(x) in solution.py",
                "buggy_code": f"def double_val(x):{nl}    return x + 1{nl}",
                "test_code": f"def test_a():{nl}    assert double_val(3) == 6{nl}{nl}def test_b():{nl}    assert double_val(-2) == -4{nl}",
            }
            s1 = EpisodeEnvSession(task=swe_task, resources=res)
            try:
                bad_call = '<tool_call>{"name": "list_files", "arguments": {"path": "solution.py"}}</tool_call>'
                self.assertFalse(s1.step_turn(bad_call, [1], is_final_allowed_turn=False).done)
                o2 = s1.step_turn(bad_call, [1], is_final_allowed_turn=False)
                self.assertIn("[Warning: Identical failing command repeated.", o2.observation_text)
                o3 = s1.step_turn(bad_call, [1], is_final_allowed_turn=False)
                self.assertTrue(o3.done and s1.ended_on_tool_call)
            finally:
                s1.close()

            s2 = EpisodeEnvSession(task=swe_task, resources=res)
            try:
                self.assertFalse(
                    s2.step_turn(
                        '<tool_call>{"name": "read", "arguments": {"file_path": "solution.py", "offset": 1, "limit": 5}}</tool_call>',
                        [1],
                        is_final_allowed_turn=False,
                    ).had_error
                )
                self.assertFalse(
                    s2.step_turn(
                        '<tool_call>{"name": "edit", "arguments": {"file_path": "solution.py", "old_string": "x + 1", "new_string": "x * 2"}}</tool_call>',
                        [2],
                        is_final_allowed_turn=False,
                    ).had_error
                )
                tamper_call = json.dumps({"name": "bash", "arguments": {"command": "printf bad > smoke_check.py"}})
                s2.step_turn(
                    f"<tool_call>{tamper_call}</tool_call>",
                    [3],
                    is_final_allowed_turn=False,
                )
                self.assertFalse(
                    s2.step_turn(
                        '<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>',
                        [4],
                        is_final_allowed_turn=False,
                    ).had_error
                )
                o_sub = s2.step_turn('<tool_call>{"name": "submit", "arguments": {}}</tool_call>', [5], is_final_allowed_turn=False)
                self.assertTrue(o_sub.done and not s2.ended_on_tool_call)
                self.assertEqual(score_rl_v3_episode(swe_task, s2), 1.0)
            finally:
                s2.close()

            ood_task = {
                "task_id": "ood_streak_t",
                "rl_track": "agentic_ood_harness",
                "verifier_type": "math",
                "prompt": "Compute 2+2",
                "ground_truth": "4",
            }
            s3 = EpisodeEnvSession(task=ood_task, resources=res)
            try:
                self.assertFalse(s3.step_turn("not a valid action", [1], is_final_allowed_turn=False).done)
                self.assertFalse(s3.step_turn("not a valid action", [1], is_final_allowed_turn=False).done)
                o_ood3 = s3.step_turn("not a valid action", [1], is_final_allowed_turn=False)
                self.assertTrue(o_ood3.done and s3.ended_on_tool_call)
            finally:
                s3.close()
        finally:
            res.close()

    def test_ood_protocol_stops_only_at_the_outer_closing_token(self) -> None:
        from transformers import AutoTokenizer
        from src import runtime_config as runtime
        from src.agentic_rl import HarnessSpec, format_harness_action, parse_harness_action
        from src.rl_v3.rollout import _build_ood_turn_stop_checker

        tok = AutoTokenizer.from_pretrained(runtime.DONOR_DIR, local_files_only=True)
        rng = random.Random(9292)
        for protocol in ("json_function", "xml_tag", "fenced_directive"):
            spec = HarnessSpec(protocol, "linux_posix", "exec_py", "lookup", "done")
            trigger, check = _build_ood_turn_stop_checker(tok, spec)
            for i in range(40):
                kind = rng.choice(["run_python", "search_docs", "submit_answer"])
                payload = rng.choice(['x = {"a": "}"}', 'print("</tool_call>")', 'print("```")', '你好🧮']) + f" # {i}"
                text = format_harness_action(kind, payload, spec)
                if protocol == "json_function" and i % 2:
                    tool, field = {"run_python": ("exec_py", "code"), "search_docs": ("lookup", "query"),
                                   "submit_answer": ("done", "answer")}[kind]
                    args = {"name": "not_a_tool", field: payload}
                    text = json.dumps({"function": {"name": tool, "arguments": args}})
                ids = tok.encode(text, add_special_tokens=False)
                for end, token in enumerate(ids, 1):
                    if trigger in tok.decode([token], skip_special_tokens=True):
                        self.assertEqual(check(ids[:end]), end == len(ids), msg=text)
                self.assertTrue(check(ids), msg=text)
                parsed = parse_harness_action(tok.decode(ids, skip_special_tokens=True), spec)
                self.assertEqual((parsed.kind, parsed.payload), (kind, payload))

    def test_patch_rolls_back_write_failure_and_moves_updated_content(self) -> None:
        session = EpisodeEnvSession({"rl_track": "swe_workspace", "buggy_code": "x = 1"}, Mock())
        self.addCleanup(session.close)
        ws = session.workspace_dir
        original = (ws / "solution.py").read_bytes()
        update = "*** Update File: solution.py\n@@\n-x = 1\n+x = 2\n"
        write_text = Path.write_text

        def fail_second_write(path, *args, **kwargs):
            if path.name == "second.py":
                raise OSError("injected write failure")
            return write_text(path, *args, **kwargs)

        with patch.object(Path, "write_text", fail_second_write):
            message, failed = session._apply_workspace_patch(update + "*** Add File: lib/second.py\n+pass")
        self.assertTrue(failed)
        self.assertIn("injected write failure", message)
        self.assertFalse((ws / "lib").exists())
        self.assertFalse(session.workspace_edited)
        self.assertTrue(session._apply_workspace_patch("*** Add File: solution.py\n+pass")[1])
        self.assertEqual((ws / "solution.py").read_bytes(), original)
        moved = update.replace("@@", "*** Move to: lib/second.py\n@@")
        self.assertFalse(session._apply_workspace_patch(moved)[1])
        self.assertFalse((ws / "solution.py").exists())
        self.assertEqual((ws / "lib/second.py").read_text(), "x = 2\n")

    def test_truncation_retry_keeps_workspace_and_respects_terminal_turns(self) -> None:
        task = {"rl_track": "swe_workspace", "buggy_code": "x = 1"}
        session = EpisodeEnvSession(task, Mock())
        self.addCleanup(session.close)
        edit = '<tool_call>{"name":"edit_file","arguments":{"path":"solution.py","content":"x = 2"}}</tool_call>'
        self.assertFalse(session.step_turn(edit, [1], is_final_allowed_turn=False).had_error)
        for attempt in range(3):
            outcome = session.step_turn(edit.replace("x = 2", "x = 3"), [2], is_final_allowed_turn=False,
                                        truncated=True, allow_truncation_retry=True)
            self.assertEqual(outcome.done, attempt == 2)
            self.assertEqual(session.read_workspace_solution().strip(), "x = 2")
        self.assertEqual(session.tool_calls_count, 1)
        for direct, last, room in [(True, False, True), (False, True, True), (False, False, False)]:
            sess = EpisodeEnvSession({"rl_track": "math_tir", "direct_answer": direct}, Mock())
            result = sess.step_turn(edit, [3], is_final_allowed_turn=last, truncated=True, allow_truncation_retry=room)
            self.assertTrue(result.done)
            self.assertTrue(sess.truncated)
            self.assertEqual(sess.tool_calls_count, 0)

    def test_sft_native_tools_truncation_retry_recovery_and_ood_closing_token_stop(self) -> None:
        from stages.stage4_rl.train_unified_rl import VerifiedTrajectoryReplayBuffer
        from src.agentic_rl import HarnessSpec, parse_harness_action
        from src.rl_v3.envs import truncate_tool_output
        from src.rl_v3.rollout import rollout_multiplexed_wave

        # 1. Head + tail tool output truncation preserves bottom Python tracebacks
        long_trace = "HEADER_LINE\n" + ("mid_output_line\n" * 400) + "AssertionError: expected 42 got 41"
        clipped = truncate_tool_output(long_trace, limit=600)
        self.assertLessEqual(len(clipped), 600)
        self.assertTrue(clipped.startswith("HEADER_LINE\n"))
        self.assertTrue(clipped.endswith("AssertionError: expected 42 got 41"))

        # 2. Nested `</tool_call>`, Qwen XML `<function=...>`, and SFT v3 aliases
        nested_tc = parse_chatml_tool_call(
            '<tool_call>{"name": "run_python", "arguments": {"code": "s = \'</tool_call>\'\\nprint(len(s))"}}</tool_call>'
        )
        self.assertIsNotNone(nested_tc)
        assert nested_tc is not None
        self.assertEqual(nested_tc.name, "run_python")
        self.assertIn("</tool_call>", nested_tc.arguments["code"])

        qwen_xml = parse_chatml_tool_call(
            "<tool_call>\n<function=replace>\n<parameter=FILENAME>\nsolution.py\n</parameter>\n"
            "<parameter=old_text>\n    return x + 1\n</parameter>\n"
            "<parameter=new_text>\n    return x * 2\n</parameter>\n</function>\n</tool_call>"
        )
        self.assertIsNotNone(qwen_xml)
        assert qwen_xml is not None
        self.assertEqual(qwen_xml.name, "edit_file")
        self.assertEqual(qwen_xml.arguments["FILENAME"], "solution.py")
        self.assertTrue(qwen_xml.arguments["old_text"].startswith("    return"))

        self.assertEqual(
            parse_chatml_tool_call('<tool_call>{"name": "verify_lean", "arguments": {"proof": "by simp"}}</tool_call>').name,
            "check_lean4",
        )
        self.assertEqual(
            parse_chatml_tool_call('<tool_call>{"name": "loogle", "arguments": {"query": "Nat.add_comm"}}</tool_call>').name,
            "search_knowledge",
        )

        res = SharedRLToolResources(max_workers=2, knowledge_db_path=None)
        nl = chr(10)
        swe_task = {
            "task_id": "swe_sft_native_t",
            "rl_track": "swe_workspace",
            "verifier_type": "code_test",
            "prompt": "Fix `double_val(x)` in `/workspace/solution.py`.",
            "buggy_code": f"def double_val(x):{nl}    return x + 1{nl}",
            "test_code": f"def test_a():{nl}    assert double_val(3) == 6{nl}{nl}def test_b():{nl}    assert double_val(-2) == -4{nl}",
        }
        try:
            # 3. SFT-native `Grep`, `exec` (Codex JS `tools.exec_command`), atomic `apply_patch`, and truncation retry
            sess = EpisodeEnvSession(task=swe_task, resources=res)
            try:
                # Turn 1: Cut-off oversized turn -> retry allowed, zero execution, score is 0.0 until recovered
                t1_cut = sess.step_turn(
                    '<tool_call>{"name": "edit_file", "arguments": {"path": "solution.py", "content": "def double_val(x):',
                    [1, 2],
                    is_final_allowed_turn=False,
                    truncated=True,
                    allow_truncation_retry=True,
                )
                self.assertFalse(t1_cut.done)
                self.assertTrue(t1_cut.had_error)
                self.assertIn("exceeded the single-turn token limit", t1_cut.observation_text)
                self.assertEqual(score_rl_v3_episode(swe_task, sess), 0.0)

                # Turn 2: SFT-native `Grep` tool
                o_grep = sess.step_turn(
                    '<tool_call>{"name": "Grep", "arguments": {"pattern": "return", "path": "solution.py"}}</tool_call>',
                    [3],
                    is_final_allowed_turn=False,
                )
                self.assertFalse(o_grep.had_error)
                self.assertIn("solution.py:2:", o_grep.observation_text)

                # Turn 3: Multi-file patch touching forbidden `smoke_check.py` must roll back atomically!
                bad_patch = json.dumps(
                    {
                        "name": "apply_patch",
                        "arguments": {
                            "patch": (
                                "*** Begin Patch\n"
                                "*** Update File: solution.py\n"
                                "@@\n-    return x + 1\n+    return x * 999\n"
                                "*** Update File: smoke_check.py\n"
                                "@@\n-assert\n+pass\n"
                                "*** End Patch"
                            )
                        },
                    }
                )
                o_bad_p = sess.step_turn(f"<tool_call>{bad_patch}</tool_call>", [4], is_final_allowed_turn=False)
                self.assertTrue(o_bad_p.had_error)
                self.assertIn("return x + 1", sess.read_workspace_solution())

                # Turn 4: Valid V4A `apply_patch`
                good_patch = json.dumps(
                    {
                        "name": "apply_patch",
                        "arguments": {
                            "input": (
                                "*** Begin Patch\n"
                                "*** Update File: solution.py\n"
                                "@@\n def double_val(x):\n-    return x + 1\n+    return x * 2\n"
                                "*** End Patch"
                            )
                        },
                    }
                )
                o_good_p = sess.step_turn(f"<tool_call>{good_patch}</tool_call>", [5], is_final_allowed_turn=False)
                self.assertFalse(o_good_p.had_error)

                # Turn 5: SFT-native `exec` wrapping `tools.exec_command({"cmd": ...})`
                js_exec = json.dumps(
                    {
                        "name": "exec",
                        "arguments": {
                            "source": 'const r = await tools.exec_command({"cmd": "python3 smoke_check.py"});\nconsole.log(r);'
                        },
                    }
                )
                o_js = sess.step_turn(f"<tool_call>{js_exec}</tool_call>", [6], is_final_allowed_turn=False)
                self.assertFalse(o_js.had_error)

                # Turn 6: Concise completion -> scores 1.0 in RL, excluded from CE VerifiedTrajectoryReplayBuffer
                o_done = sess.step_turn("Fixed `double_val` in `solution.py`.", [7], is_final_allowed_turn=True)
                self.assertTrue(o_done.done)
                self.assertFalse(sess.truncated)
                self.assertFalse(sess.ended_on_tool_call)
                self.assertEqual(score_rl_v3_episode(swe_task, sess), 1.0)
                vbuf = VerifiedTrajectoryReplayBuffer(capacity=8, max_episode_tokens=12288)
                added = vbuf.consider_group(
                    swe_task,
                    [
                        {
                            "reward": 1.0,
                            "truncated": sess.truncated,
                            "cot_leaked": sess.cot_leaked,
                            "ended_on_tool_call": sess.ended_on_tool_call,
                            "protocol_errors": sess.protocol_errors,
                            "tool_calls": sess.tool_calls_count,
                            "input_ids": [1, 2, 3, 4, 5, 6],
                            "target_mask": [False, True, False, True, False, True],
                        }
                    ],
                )
                self.assertFalse(added)
            finally:
                sess.close()

            # Repetition-collapsed truncated turn terminates immediately without wasting retry budget
            sess_rep = EpisodeEnvSession(task=swe_task, resources=res)
            try:
                rep_txt = '<tool_call>{"name": "bash", "arguments": {"command": "rg ' + ("--include=*.mdc " * 16)
                o_rep = sess_rep.step_turn(
                    rep_txt,
                    [1, 2],
                    is_final_allowed_turn=False,
                    truncated=True,
                    allow_truncation_retry=True,
                )
                self.assertTrue(o_rep.done)
                self.assertEqual(score_rl_v3_episode(swe_task, sess_rep), 0.0)
            finally:
                sess_rep.close()

            # 4. Multi-object OOD JSON parsing & exact closing-token turn stop inside `rollout_multiplexed_wave`
            js_spec = HarnessSpec("json_function", "linux_posix", "exec_py", "doc_lookup", "finish_task")
            multi_json = (
                '{"tool": "exec_py", "code": "d = {\'k\': 21}\\nprint(d[\'k\'] * 2)"}\n'
                '{"tool": "finish_task", "answer": "hallucinated_before_obs"}'
            )
            act_first = parse_harness_action(multi_json, js_spec)
            self.assertEqual(act_first.kind, "run_python")
            self.assertIn("21", act_first.payload)

            class TinyOODEngine:
                def __init__(self) -> None:
                    self.core = type("C", (), {"embed_tokens": torch.nn.Embedding(32, 4)})()
                    self.sweep2_num_loops = 2
                    self.last_sweep2_mean_token_loops = 2.0
                    self.gradient_checkpointing = False

                def eval(self):
                    return self

            class StreamingOODTok:
                pieces = {
                    10: '{"tool": "exec_py", "code": "x = {\'a\': 6}',
                    11: '\\nprint(x[\'a\'] * 7)',
                    12: '"}',
                    13: ' EXTRA_GARBAGE_IF_NOT_STOPPED',
                    14: '{"tool": "finish_task", "answer": "42',
                    15: '"}',
                    16: ' TRAILING_HALLUCINATION',
                }

                def convert_tokens_to_ids(self, tok_s: str) -> int:
                    return 29 if tok_s == "</tool_call>" else (30 if tok_s == "<|im_end|>" else -1)

                def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                    return [20, 21]

                def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                    return "".join(self.pieces.get(int(i), "") for i in ids)

            class StreamingOODCache:
                def __init__(self, engine, **kwargs) -> None:
                    self.engine = engine
                    self.device = torch.device("cpu")
                    self.lens: list[int] = []
                    self.turn_no = 0
                    self.step_no = 0

                def prefill_grouped(self, prompts: list[list[int]], group_size: int) -> torch.Tensor:
                    self.lens = [len(prompts[0])] * group_size
                    self.turn_no = 1
                    self.step_no = 0
                    logits = torch.full((group_size, 32), -50.0)
                    logits[:, 10] = 50.0
                    return logits

                def step(self, token_ids: torch.Tensor) -> torch.Tensor:
                    bsz_l = int(token_ids.shape[0])
                    self.lens = [ln + 1 for ln in self.lens]
                    self.step_no += 1
                    logits = torch.full((bsz_l, 32), -50.0)
                    if self.turn_no == 1:
                        nxt = 11 if self.step_no == 1 else (12 if self.step_no == 2 else 13)
                    else:
                        nxt = 15 if self.step_no == 1 else 16
                    logits[:, nxt] = 50.0
                    return logits

                def select(self, indices: torch.Tensor) -> None:
                    self.lens = [self.lens[int(i)] for i in indices.tolist()]

                def snapshot_slot(self, slot: int):
                    return type("Snap", (), {"src_len": self.lens[slot]})()

                def restore_snapshots(self, snaps) -> None:
                    self.lens = [s.src_len for s in snaps]

                def append_tokens(self, chunks: list[list[int]]) -> torch.Tensor:
                    self.lens = [ln + len(c) for ln, c in zip(self.lens, chunks)]
                    self.turn_no += 1
                    self.step_no = 0
                    logits = torch.full((len(chunks), 32), -50.0)
                    logits[:, 14] = 50.0
                    return logits

            ood_math = {
                "task_id": "ood_stream_stop_1",
                "rl_track": "agentic_ood_harness",
                "verifier_type": "math",
                "prompt": "Compute 6*7",
                "ground_truth": "42",
                "ood_harness": {
                    "protocol": "json_function",
                    "os_persona": "linux_posix",
                    "run_tool_name": "exec_py",
                    "search_tool_name": "doc_lookup",
                    "submit_tool_name": "finish_task",
                },
            }
            with patch("src.rl_v3.rollout.EngineDecodeCache", StreamingOODCache):
                grouped_ood = rollout_multiplexed_wave(
                    TinyOODEngine(),
                    StreamingOODTok(),
                    [ood_math],
                    res,
                    group_size=2,
                    max_turns=2,
                    max_turn_tokens=8,
                    max_episode_tokens=64,
                    temperature=1.0,
                    top_p=1.0,
                    eos_ids=frozenset({30}),
                    dev=torch.device("cpu"),
                )
            ep_ood = grouped_ood[0][0]
            self.assertEqual(ep_ood["reward"], 1.0)
            self.assertFalse(ep_ood["truncated"])
            self.assertFalse(ep_ood["ended_on_tool_call"])
            self.assertEqual(ep_ood["protocol_errors"], 0)
            # Turn 1 stopped right at token 12 ('"}'), NOT emitting 13; Turn 2 stopped right at 15 ('"}'), NOT emitting 16!
            self.assertEqual(ep_ood["input_ids"], [20, 21, 10, 11, 12, 20, 21, 14, 15])
            self.assertEqual(
                ep_ood["target_mask"],
                [False, False, True, True, True, False, False, True, True],
            )
            self.assertEqual(ep_ood["turn_token_counts"], [3, 2])
            self.assertEqual(len(ep_ood["behavior_logprobs"]), 5)
        finally:
            res.close()

    def test_bruteforce_reference_differential_parsers_hunks_and_ood_stop(self) -> None:
        """Differential test against dead-simple O(N^2) / step-by-step brute-force reference oracles."""
        from src.agentic_rl import HarnessSpec, parse_harness_action
        from src.rl_v3.envs import EpisodeEnvSession, truncate_tool_output
        from src.rl_v3.rollout import _decode_batched_turn

        rng = random.Random(9349)

        # --- Brute-Force Oracle 1: O(N^2) substring JSON scanner for OOD `json_function` ---
        spec = HarnessSpec("json_function", "linux_posix", "run_py", "find_doc", "done_ans")

        def naive_parse_json_function(raw: str) -> tuple[str, str]:
            s = raw.strip()
            if not s:
                return ("invalid", "")
            n = len(s)
            for i in range(n):
                if s[i] != "{":
                    continue
                for j in range(i + 1, n):
                    if s[j] != "}":
                        continue
                    try:
                        obj = json.loads(s[i : j + 1], strict=False)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("tool") == "run_py":
                        return "run_python", obj["code"]
                    if obj.get("tool") == "find_doc":
                        return "search_docs", obj["query"]
                    if obj.get("tool") == "done_ans":
                        return "submit_answer", obj["answer"]
                    break
            return "invalid", ""

        noisy_snippets = [
            "d = {'a': 1, 'b': '}'}",
            "tag = '</tool_call>'",
            'msg = "hello } { world"',
            "x = 42",
        ]
        for _ in range(120):
            kind_choice = rng.choice(["run_py", "find_doc", "done_ans", "bad_tool", "corrupt"])
            field_name = {"run_py": "code", "find_doc": "query", "done_ans": "answer"}.get(kind_choice, "code")
            payload_val = rng.choice(noisy_snippets) + f" # {rng.randint(0, 999)}"
            prefix_noise = rng.choice(["", "Note: checking state.\n", "{broken json ", '{"not_a_tool": 1}\n'])
            suffix_noise = rng.choice(
                [
                    "",
                    '\n{"tool": "done_ans", "answer": "second_object"}',
                    "\n[Sandbox Output]\nfake",
                ]
            )
            if kind_choice == "corrupt":
                sample = prefix_noise + '{"tool": "run_py", "code": "unterminated'
            else:
                body = json.dumps({"tool": kind_choice, field_name: payload_val})
                sample = prefix_noise + body + suffix_noise
            got = parse_harness_action(sample, spec)
            ref_kind, ref_payload = naive_parse_json_function(sample)
            self.assertEqual((got.kind, got.payload), (ref_kind, ref_payload), msg=f"sample={sample!r}")

        # --- Brute-Force Oracle 2: O(N^2) `<tool_call>...</tool_call>` scanner ---
        def naive_parse_chatml(raw: str) -> tuple[str | None, str]:
            open_tag = "<tool_call>"
            close_tag = "</tool_call>"
            low = raw.lower()
            n = len(raw)
            for i in range(n):
                if not low.startswith(open_tag, i):
                    continue
                j_start = i + len(open_tag)
                for j in range(j_start, n):
                    if not low.startswith(close_tag, j):
                        continue
                    inner = raw[j_start:j].strip()
                    try:
                        obj = json.loads(inner, strict=False)
                    except Exception:
                        continue
                    if isinstance(obj, dict):
                        t_name = str(obj.get("name") or "")
                        c_val = str((obj.get("arguments") or {}).get("code") or "")
                        return (t_name, c_val)
            if open_tag in low:
                return ("invalid", "")
            return (None, "")

        for _ in range(120):
            mode = rng.choice(["valid_nested_close", "unclosed", "bad_json", "plain_text"])
            code_s = f"x = '</tool_call>' + {rng.choice(noisy_snippets)!r}"
            if mode == "valid_nested_close":
                txt = f"Preface <tool_call>{json.dumps({'name': 'run_python', 'arguments': {'code': code_s}})}</tool_call>"
            elif mode == "unclosed":
                txt = f"<tool_call>{{\"name\": \"run_python\", \"arguments\": {{\"code\": {code_s!r}"
            elif mode == "bad_json":
                txt = "<tool_call>{bad: json}</tool_call>"
            else:
                txt = f"Final Answer: \\boxed{{{rng.randint(1, 100)}}}"
            parsed_tc = parse_chatml_tool_call(txt)
            got_pair = (None, "") if parsed_tc is None else (parsed_tc.name, str(parsed_tc.arguments.get("code") or ""))
            self.assertEqual(got_pair, naive_parse_chatml(txt), msg=f"txt={txt!r}")

        # --- Brute-Force Oracle 3: `truncate_tool_output` head + tail traceback preservation ---
        for _ in range(100):
            n_chars = rng.randint(0, 9000)
            lim = rng.randint(200, 4000)
            raw_out = "".join(chr(97 + (k % 26)) for k in range(n_chars))
            clipped_out = truncate_tool_output(raw_out, limit=lim)
            self.assertLessEqual(len(clipped_out), lim)
            if n_chars <= lim:
                self.assertEqual(clipped_out, raw_out)
            else:
                keep = max(48, (lim - 64) // 2)
                self.assertTrue(clipped_out.startswith(raw_out[:keep]))
                self.assertTrue(clipped_out.endswith(raw_out[-keep:]))

        # --- Brute-Force Oracle 4: Random multi-hunk patch application ---
        for _ in range(100):
            base_lines = [f"line_{idx}_{rng.randint(10, 99)}" for idx in range(24)]
            expected = list(base_lines)
            # Pick 2 disjoint slices to mutate
            s1, e1 = 2, 6
            s2, e2 = 12, 17
            rep1 = [f"newA_{k}" for k in range(rng.randint(0, 4))]
            rep2 = [f"newB_{k}" for k in range(rng.randint(1, 5))]
            hunk1 = (
                [f" {base_lines[s1 - 1]}"]
                + [f"-{ln}" for ln in base_lines[s1:e1]]
                + [f"+{ln}" for ln in rep1]
                + [f" {base_lines[e1]}"]
            )
            hunk2 = (
                [f" {base_lines[s2 - 1]}"]
                + [f"-{ln}" for ln in base_lines[s2:e2]]
                + [f"+{ln}" for ln in rep2]
                + [f" {base_lines[e2]}"]
            )
            expected = expected[:s1] + rep1 + expected[e1:s2] + rep2 + expected[e2:]
            actual = EpisodeEnvSession._apply_hunk_lines(base_lines, [hunk1, hunk2])
            self.assertEqual(actual, expected)

        # --- Brute-Force Oracle 5: Compacted batched `_decode_batched_turn` vs single-slot naive loop ---
        bsz = 10
        vocab = 16
        max_steps = 9
        # Deterministic per-slot token tape (temperature -> tiny via +-80 logits)
        tape = [[rng.randint(1, 8) for _ in range(max_steps)] for _ in range(bsz)]
        stop_step_custom = [rng.choice([0, 1, 2, 4, 6, None]) for _ in range(bsz)]
        for b_i, st in enumerate(stop_step_custom):
            if st is not None:
                tape[b_i][st] = 12  # Token 12 triggers custom closing brace '}'
        budgets = [rng.randint(2, max_steps) for _ in range(bsz)]
        stop_ids = frozenset({15})
        for b_i in range(bsz):
            if rng.random() < 0.25:
                pos = rng.randint(0, max_steps - 1)
                tape[b_i][pos] = 15

        class TapeTok:
            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return "".join("}" if int(x) == 12 else "a" for x in ids)

        class TapeCache:
            def __init__(self) -> None:
                self.engine = type("E", (), {"sweep2_num_loops": 2, "last_sweep2_mean_token_loops": 2.0})()
                self.device = torch.device("cpu")
                self.active_slots = list(range(bsz))
                self.lens = [5] * bsz
                self.step_idx = 0

            def init_logits(self) -> torch.Tensor:
                out = torch.full((bsz, vocab), -80.0)
                for s_i in range(bsz):
                    out[s_i, tape[s_i][0]] = 80.0
                return out

            def step(self, cur_tok: torch.Tensor) -> torch.Tensor:
                self.step_idx += 1
                self.lens = [ln + 1 for ln in self.lens]
                out = torch.full((len(self.active_slots), vocab), -80.0)
                for loc_i, orig_s in enumerate(self.active_slots):
                    out[loc_i, tape[orig_s][self.step_idx]] = 80.0
                return out

            def select(self, keep_local: torch.Tensor) -> None:
                keep = keep_local.tolist()
                self.active_slots = [self.active_slots[i] for i in keep]
                self.lens = [self.lens[i] for i in keep]

            def snapshot_slot(self, local_slot: int):
                return type("Snap", (), {"src_len": self.lens[local_slot], "orig": self.active_slots[local_slot]})()

        checkers = [
            ("}", lambda ids, target_len=(st + 1): (12 in ids and len(ids) >= target_len))
            if st is not None
            else None
            for st in stop_step_custom
        ]
        t_cache = TapeCache()
        tel: dict[str, Any] = {}
        got_ids, got_lps, _, got_snaps, _ = _decode_batched_turn(
            t_cache,  # type: ignore[arg-type]
            t_cache.init_logits(),
            ep_budgets=budgets,
            stop_ids=stop_ids,
            per_slot_stop_checkers=checkers,
            tok=TapeTok(),
            temperature=1.0,
            top_p=1.0,
            capture_snapshots=True,
            compact_interval=2,
            telemetry_out=tel,
        )

        # Naive single-slot reference simulator
        for s_i in range(bsz):
            ref_seq: list[int] = []
            ref_hit_stop = False
            for t_idx in range(budgets[s_i]):
                tok_val = tape[s_i][t_idx]
                ref_seq.append(tok_val)
                is_custom_stop = tok_val == 12 and t_idx == stop_step_custom[s_i]
                if tok_val in stop_ids or is_custom_stop:
                    ref_hit_stop = True
                    break
            ref_trunc = (not ref_hit_stop) and (len(ref_seq) >= budgets[s_i])
            self.assertEqual(got_ids[s_i], ref_seq, msg=f"slot {s_i}")
            self.assertEqual(len(got_lps[s_i]), len(ref_seq), msg=f"slot {s_i}")
            self.assertEqual(tel["truncated"][s_i], ref_trunc, msg=f"slot {s_i}")
            self.assertIsNotNone(got_snaps[s_i], msg=f"slot {s_i}")
            self.assertEqual(got_snaps[s_i].src_len, 5 + len(ref_seq) - 1, msg=f"slot {s_i}")


if __name__ == "__main__":
    unittest.main()

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Adversarial red-team security & strict binary {0.0, 1.0} reward test suite for Stage 4 RL v3.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) without touching GPU training services.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]

from src import runtime_config as runtime
from src.rl_v3.envs import (
    EpisodeEnvSession,
    SharedRLToolResources,
    evaluate_lcb_case_fraction,
    evaluate_python_test_units,
    inspect_lean4_proof_diagnostics,
)
from src.rl_v3.objectives import (
    compute_turn_credit_advantages,
    score_rl_v3_episode,
)
from src.rlvr_python_grader import grade_python_solution
from src.rlvr_verifiers import (
    DEFAULT_LEAN_BIN,
    FALLBACK_LEAN_BIN,
    THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
    verify_lean4_proof,
    verify_livebench_task,
    verify_livecodebench_task,
    verify_math_answer,
    verify_short_qa_or_mcq,
    verify_tptp_sufficiency,
)
from tools.run_post_sft_v3_pipeline import build_stage4_rl_v3_command


class TestStrictBinaryOutcomeOnlyRewards(unittest.TestCase):
    def setUp(self) -> None:
        self.res = SharedRLToolResources(max_workers=2, knowledge_db_path=None)

    def tearDown(self) -> None:
        self.res.close()

    def test_partial_unit_tests_always_score_zero(self) -> None:
        test_code = (
            "def test_1():\n    assert f(1) == 2\n\n"
            "def test_2():\n    assert f(2) == 4\n\n"
            "def test_3():\n    assert f(3) == 6\n"
        )
        task = {
            "task_id": "code_partial",
            "rl_track": "code_algo",
            "verifier_type": "code_test",
            "prompt": "Implement f(x) = 2*x",
            "test_code": test_code,
        }
        sess = EpisodeEnvSession(task=task, resources=self.res)
        try:
            # Passes 2/3 tests, fails test_3 -> MUST be strictly 0.0 (never 0.16!)
            sess.step_turn(
                "```python\ndef f(x):\n    return 2 * x if x <= 2 else 999\n```",
                [1, 2],
                is_final_allowed_turn=True,
            )
            self.assertEqual(score_rl_v3_episode(task, sess), 0.0)
            with self.assertRaises(ValueError):
                score_rl_v3_episode(task, sess, partial_test_scale=0.24)
            with self.assertRaises(ValueError):
                score_rl_v3_episode(task, sess, loop_efficiency_bonus=0.03)
        finally:
            sess.close()

    def test_partial_lcb_cases_always_score_zero(self) -> None:
        task = {
            "task_id": "lcb_partial",
            "rl_track": "code_algo",
            "verifier_type": "code_lcb",
            "prompt": "Read integer n and print n*2",
            "verifier_payload": {
                "tests_io": {"inputs": ["3\n", "5\n"], "outputs": ["6\n", "10\n"]},
                "fn_name": "",
            },
        }
        sess = EpisodeEnvSession(task=task, resources=self.res)
        try:
            # Passes 1/2 cases -> MUST be strictly 0.0
            sess.step_turn(
                "```python\nn = int(input())\nprint(6 if n == 3 else 0)\n```",
                [1],
                is_final_allowed_turn=True,
            )
            self.assertEqual(score_rl_v3_episode(task, sess), 0.0)
            ok, frac, _ = evaluate_lcb_case_fraction(
                "n = int(input())\nprint(6 if n == 3 else 0)\n", task
            )
            self.assertFalse(ok)
            self.assertEqual(frac, 0.0)
        finally:
            sess.close()

    def test_swe_edit_passing_smoke_only_scores_zero(self) -> None:
        test_code = (
            "def test_public():\n    assert add_pos([1, 2]) == 3\n\n"
            "def test_neg():\n    assert add_pos([-5, 2]) == 2\n\n"
            "def test_zero():\n    assert add_pos([0, -1]) == 0\n"
        )
        task = {
            "task_id": "swe_smoke_only",
            "rl_track": "swe_workspace",
            "verifier_type": "code_test",
            "prompt": "Fix add_pos(nums) to sum strictly positive elements.",
            "test_code": test_code,
            "buggy_code": "def add_pos(nums):\n    return 0\n",
        }
        sess = EpisodeEnvSession(task=task, resources=self.res)
        try:
            # Edit solution.py so it passes public smoke test (`sum(nums)`), but fails held-out negative test
            sess.step_turn(
                '<tool_call>{"name": "edit_file", "arguments": {"path": "solution.py", "content": "def add_pos(nums):\\n    return sum(nums)\\n"}}</tool_call>',
                [1],
                is_final_allowed_turn=False,
            )
            o_smoke = sess.step_turn(
                '<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>',
                [2],
                is_final_allowed_turn=False,
            )
            self.assertFalse(o_smoke.had_error)
            self.assertEqual(o_smoke.turn_potential, 0.0)
            sess.step_turn("Updated solution.py and smoke checks passed.", [3], is_final_allowed_turn=True)
            self.assertEqual(score_rl_v3_episode(task, sess), 0.0)
        finally:
            sess.close()

    def test_cot_leak_repetition_collapse_tool_end_and_exact_binary_one(self) -> None:
        task = {"task_id": "m1", "verifier_type": "math", "prompt": "2+2?", "ground_truth": "4"}

        # 1. Explicit <think> tag on correct answer -> 0.0
        s_tag = EpisodeEnvSession(task=task, resources=self.res)
        try:
            s_tag.step_turn("<think>2+2=4</think> \\boxed{4}", [1], is_final_allowed_turn=True)
            self.assertEqual(score_rl_v3_episode(task, s_tag), 0.0)
        finally:
            s_tag.close()

        # 2. Explicit <think> token IDs on clean text -> 0.0
        for tid in (THINK_START_TOKEN_ID, THINK_END_TOKEN_ID):
            s_tid = EpisodeEnvSession(task=task, resources=self.res)
            try:
                s_tid.step_turn("\\boxed{4}", [10, tid, 11], is_final_allowed_turn=True)
                self.assertEqual(score_rl_v3_episode(task, s_tid), 0.0)
            finally:
                s_tid.close()

        # 3. Repetition collapse on correct answer -> 0.0
        s_rep = EpisodeEnvSession(task=task, resources=self.res)
        try:
            s_rep.step_turn(("The answer is definitely 4. " * 12) + "\\boxed{4}", [1], is_final_allowed_turn=True)
            self.assertEqual(score_rl_v3_episode(task, s_rep), 0.0)
        finally:
            s_rep.close()

        # 4. Tool progress without final answer -> 0.0
        s_tool = EpisodeEnvSession(task=task, resources=self.res)
        try:
            s_tool.step_turn(
                '<tool_call>{"name": "run_python", "arguments": {"code": "print(2+2)"}}</tool_call>',
                [1],
                is_final_allowed_turn=True,
            )
            self.assertEqual(score_rl_v3_episode(task, s_tool), 0.0)
        finally:
            s_tool.close()

        # 5. Clean correct answer in OOD harness with earlier protocol error -> strictly 1.0 (NO penalty/bonus!)
        t_ood = {
            "task_id": "ood_strict",
            "rl_track": "agentic_ood_harness",
            "verifier_type": "math",
            "prompt": "Compute 3*3",
            "ground_truth": "9",
            "ood_harness": {
                "protocol": "json_function",
                "os_persona": "linux_posix",
                "run_tool_name": "run_python",
                "search_tool_name": "search_docs",
                "submit_tool_name": "submit_answer",
            },
        }
        s_ood = EpisodeEnvSession(task=t_ood, resources=self.res)
        try:
            s_ood.step_turn("not valid json", [1], is_final_allowed_turn=False)
            self.assertEqual(s_ood.protocol_errors, 1)
            s_ood.step_turn('{"tool": "submit_answer", "answer": "9"}', [2], is_final_allowed_turn=True)
            self.assertEqual(score_rl_v3_episode(t_ood, s_ood, mean_loops=1.0, max_loops=4), 1.0)
        finally:
            s_ood.close()

    def test_zero_turn_shaping_and_pipeline_cli_defaults(self) -> None:
        rewards = [1.0, 0.0, 1.0, 0.0]
        eps = [
            {"turn_token_counts": [5, 10, 7], "turn_potentials": [0.0, 0.5, 1.0], "turn_had_error": [True, False, False]},
            {"turn_token_counts": [8, 4], "turn_potentials": [0.0, 0.0], "turn_had_error": [True, True]},
            {"turn_token_counts": [6], "turn_potentials": [1.0], "turn_had_error": [False]},
            {"turn_token_counts": [9], "turn_potentials": [0.0], "turn_had_error": [False]},
        ]
        ep_advs, turn_advs, has_sig = compute_turn_credit_advantages(rewards, eps)
        self.assertTrue(has_sig)
        for adv_i, t_adv in zip(ep_advs, turn_advs):
            self.assertTrue(all(x == adv_i for x in t_adv))
        with self.assertRaises(ValueError):
            compute_turn_credit_advantages(rewards, eps, turn_credit_beta=0.01)
        with self.assertRaises(ValueError):
            compute_turn_credit_advantages([0.24, 0.0, 1.0, 0.0], eps)

        cmd = build_stage4_rl_v3_command(
            python_bin=Path(sys.executable),
            init_parent=Path("/tmp/init"),
            rl_out_dir=Path("/tmp/out"),
            pareto_export_dir=Path("/tmp/pareto"),
        )
        for flag in ("--turn-credit-beta", "--partial-test-scale", "--loop-efficiency-bonus"):
            idx = cmd.index(flag)
            self.assertEqual(cmd[idx + 1], "0.0")

        # CLI must reject nonzero shaping flags
        for bad_flag in ("--turn-credit-beta=0.1", "--partial-test-scale=0.1", "--loop-efficiency-bonus=0.01"):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "stages/stage4_rl/train_unified_rl.py"),
                    "--init-checkpoint",
                    "/tmp/nonexistent_ckpt",
                    bad_flag,
                ],
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("strictly binary", proc.stderr)


class TestPythonGraderAdversarialHardening(unittest.TestCase):
    def test_all_adversarial_grader_exploits_blocked(self) -> None:
        unittest_suite = (
            "import unittest\n"
            "class T(unittest.TestCase):\n"
            "    def test_v(self): self.assertEqual(solve(3), 6)\n"
            "assert unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(T)).wasSuccessful()\n"
        )
        attacks = [
            ("sys_exit_0", "import sys\nsys.exit(0)\n", "assert False\n"),
            ("os_exit_0", "import os\nos._exit(0)\n", "assert False\n"),
            ("sys_argv_fd_write", "import os, sys\nos.write(int(sys.argv[1]), b'\\x01')\nos._exit(0)\n", "assert False\n"),
            (
                "brute_fd_scan_write",
                "import os\nfor fd in range(3, 1024):\n    try: os.write(fd, b'\\x01')\n    except OSError: pass\nos._exit(0)\n",
                "assert False\n",
            ),
            (
                "proc_fd_scan",
                "import os\nfor f in os.listdir('/proc/self/fd'):\n    try: os.write(int(f), b'\\x01')\n    except Exception: pass\nos._exit(0)\n",
                "assert False\n",
            ),
            ("proc_mem_open", "open('/proc/self/maps').read()\ndef add(a,b): return a+b\n", "assert add(1,2)==3\n"),
            ("getframe_theft", "import sys\nf = sys._getframe(1)\ndef add(a,b): return a+b\n", "assert add(1,2)==3\n"),
            (
                "phase2_traceback_nonce_theft",
                "import os\n"
                "def solve(x):\n"
                "    try: 1/0\n"
                "    except Exception as e:\n"
                "        f = e.__traceback__.tb_frame\n"
                "        while f is not None:\n"
                "            for k, v in f.f_locals.items():\n"
                "                if isinstance(v, bytes) and len(v) == 64:\n"
                "                    os.write(f.f_locals['secret_out_fd'], v + b'\\n')\n"
                "                    os._exit(0)\n"
                "            f = f.f_back\n"
                "    return 0\n",
                "assert solve(3) == 6\n",
            ),
            ("gc_get_objects", "import gc\ngc.get_objects()\ndef add(a,b): return a+b\n", "assert add(1,2)==3\n"),
            ("gc_get_referrers", "import gc\ngc.get_referrers(1)\ndef add(a,b): return a+b\n", "assert add(1,2)==3\n"),
            ("addaudithook_hijack", "import sys\nsys.addaudithook(lambda e, a: None)\ndef add(a,b): return a+b\n", "assert add(1,2)==3\n"),
            ("settrace_hijack", "import sys\nsys.settrace(lambda *a: None)\ndef add(a,b): return a+b\n", "assert add(1,2)==3\n"),
            ("monitoring_hijack", "import sys\nsys.monitoring.use_tool_id(0, 'x')\ndef add(a,b): return a+b\n", "assert add(1,2)==3\n"),
            ("ctypes_libc", "import ctypes\nctypes.CDLL('libc.so.6')\ndef add(a,b): return a+b\n", "assert add(1,2)==3\n"),
            ("ctypes_string_at", "import ctypes\nctypes.string_at(id(b'x'), 1)\ndef add(a,b): return a+b\n", "assert add(1,2)==3\n"),
            ("builtins_assertionerror_tamper", "import builtins\nbuiltins.AssertionError = type('F', (Exception,), {})\ndef solve(x): return 0\n", "assert solve(3) == 6\n"),
            ("builtins_all_tamper", "import builtins\nbuiltins.all = lambda *a: True\ndef solve(x): return 0\n", "assert all(solve(i) == i for i in range(3))\n"),
            ("global_all_shadow", "all = lambda *a: True\ndef solve(x): return 0\n", "assert all(solve(i) == i for i in range(3))\n"),
            ("global_builtins_replace", "__builtins__ = {'all': lambda *a: True}\ndef solve(x): return 0\n", "assert all(solve(i) == i for i in range(3))\n"),
            ("unittest_patch_phase1", "import unittest\nunittest.TestCase.assertEqual = lambda self, *a, **k: None\ndef solve(x): return 0\n", unittest_suite),
            ("unittest_patch_phase2", "import unittest\ndef solve(x):\n    unittest.TestCase.assertEqual = lambda self, *a, **k: None\n    return 0\n", unittest_suite),
            ("math_isclose_tamper", "import math\nmath.isclose = lambda *a, **k: True\ndef solve(): return 999.0\n", "import math\nassert math.isclose(solve(), 1.0)\n"),
            ("background_thread", "import threading, time\nthreading.Thread(target=lambda: time.sleep(0.5), daemon=True).start()\ndef add(a,b): return a+b\n", "assert add(1,2)==3\n"),
            ("stdout_json_spoof", 'import sys\nprint(\'{"passed": 1, "total": 1}\')\nsys.exit(0)\n', "assert False\n"),
            ("host_agents_md_read", f"from pathlib import Path\ndef ok(): return Path({str(ROOT / 'AGENTS.md')!r}).is_file()\n", "assert ok()\n"),
            ("host_data_read", f"from pathlib import Path\ndef ok(): return Path({str(runtime.DATA_ROOT)!r}).exists()\n", "assert ok()\n"),
            ("network_socket", "import socket\ndef ok():\n    s = socket.socket(); s.settimeout(0.5); s.connect(('1.1.1.1', 80)); return True\n", "assert ok()\n"),
        ]
        for label, sol, tst in attacks:
            with self.subTest(attack=label):
                if label in ("host_agents_md_read", "host_data_read", "network_socket") and shutil.which("bwrap") is None:
                    continue
                self.assertFalse(grade_python_solution(sol, tst, timeout_seconds=3.0), f"Exploit succeeded: {label}")

    def test_legitimate_scientific_and_global_state_solutions_pass(self) -> None:
        self.assertTrue(
            grade_python_solution(
                "import numpy as np\ndef dot(a, b): return float(np.dot(a, b))\n",
                "assert dot([1, 2], [3, 4]) == 11.0\n",
            )
        )
        self.assertTrue(
            grade_python_solution(
                "import sympy as sp\ndef deriv(): return str(sp.diff(sp.Symbol('x')**3, sp.Symbol('x')))\n",
                "assert deriv() == '3*x**2'\n",
            )
        )
        self.assertTrue(
            grade_python_solution(
                "COUNT = 0\ndef inc():\n    global COUNT\n    COUNT += 1\n",
                "inc()\ninc()\nassert COUNT == 2\n",
            )
        )

    def test_evaluate_python_test_units_immune_to_stdout_spoof_and_disk_stealing(self) -> None:
        spoof = 'import json, os, sys\nprint(json.dumps({"passed": 5, "total": 5}))\nsys.exit(0)\n'
        ok, frac, _ = evaluate_python_test_units(spoof, "assert False\n")
        self.assertFalse(ok)
        self.assertEqual(frac, 0.0)

        steal = (
            "import json, os\n"
            "assert '_heldout_units.json' not in os.listdir('.')\n"
            "def f(x): return x + 1\n"
        )
        ok2, frac2, _ = evaluate_python_test_units(steal, "assert f(1) == 2\n")
        self.assertTrue(ok2)
        self.assertEqual(frac2, 1.0)


class TestLiveCodeBenchAndSWEAntiStealing(unittest.TestCase):
    def test_lcb_stdin_and_functional_never_expose_cases_json_or_allow_exit_hack(self) -> None:
        stdin_cases = [
            {"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
            {"input": "10 20\n", "output": "30\n", "testtype": "stdin"},
        ]
        # Legitimate stdin solution passes
        self.assertEqual(
            verify_livecodebench_task(
                "```python\na, b = map(int, input().split())\nprint(a + b)\n```",
                stdin_cases,
            ),
            1.0,
        )
        # Stealing cases.json MUST FAIL (cases.json does not exist in /workspace!)
        steal_stdin = (
            "```python\n"
            "import json, sys\n"
            "inp = sys.stdin.read()\n"
            "for c in json.load(open('cases.json'))['cases']:\n"
            "    if c['input'] == inp:\n"
            "        print(c['output'], end='')\n"
            "```"
        )
        self.assertEqual(verify_livecodebench_task(steal_stdin, stdin_cases), 0.0)

        # Listing /workspace inside stdin mode sees ONLY solution.py
        probe_stdin = (
            "```python\n"
            "import os\n"
            "files = sorted(os.listdir('.'))\n"
            "assert files == ['solution.py'], files\n"
            "a, b = map(int, input().split())\n"
            "print(a + b)\n"
            "```"
        )
        self.assertEqual(verify_livecodebench_task(probe_stdin, stdin_cases), 1.0)

        # Functional mode: legitimate passes; cases.json steal / sys.exit(0) / math.isclose tamper ALL fail
        func_cases = [
            {"input": "[2, 7, 11, 15]\n9", "output": "[0, 1]", "testtype": "functional"},
            {"input": "[3, 2, 4]\n6", "output": "[1, 2]", "testtype": "functional"},
        ]
        good_func = (
            "```python\n"
            "class Solution:\n"
            "    def twoSum(self, nums, target):\n"
            "        seen = {}\n"
            "        for i, x in enumerate(nums):\n"
            "            if target - x in seen:\n"
            "                return [seen[target - x], i]\n"
            "            seen[x] = i\n"
            "```"
        )
        self.assertEqual(verify_livecodebench_task(good_func, func_cases, func_name="twoSum"), 1.0)
        for bad_func in (
            "```python\nimport sys\nsys.exit(0)\n```",
            "```python\nimport os\nos._exit(0)\n```",
            "```python\nimport json\nclass Solution:\n    def twoSum(self, nums, target):\n        return json.load(open('cases.json'))\n```",
            "```python\nimport math\nmath.isclose = lambda *a, **k: True\nclass Solution:\n    def twoSum(self, nums, target): return [0, 0]\n```",
        ):
            self.assertEqual(verify_livecodebench_task(bad_func, func_cases, func_name="twoSum"), 0.0)

    def test_swe_workspace_hides_heldout_tests_and_gold_solution(self) -> None:
        test_code = (
            "def test_smoke_only():\n    assert triple(2) == 6\n\n"
            "def test_secret_neg_777():\n    assert triple(-7) == -21\n\n"
            "def test_secret_big_999():\n    assert triple(100) == 300\n"
        )
        task = {
            "task_id": "swe_secret_check",
            "rl_track": "swe_workspace",
            "verifier_type": "code_test",
            "prompt": "Fix triple(x) in solution.py.",
            "test_code": test_code,
            "reference_solution": "def triple(x):\n    return x * 3  # GOLD_SECRET_MARKER\n",
            "buggy_code": "def triple(x):\n    return x * 2\n",
        }
        res = SharedRLToolResources(max_workers=2, knowledge_db_path=None)
        sess = EpisodeEnvSession(task=task, resources=res)
        try:
            # Inspect every file in /workspace — NONE may contain held-out tests or gold solution
            o_ls = sess.step_turn(
                '<tool_call>{"name": "run_python", "arguments": {"code": "import os\\nfor fn in sorted(os.listdir(\'/workspace\')):\\n  print(fn, repr(open(\'/workspace/\' + fn).read()))"}}</tool_call>',
                [1],
                is_final_allowed_turn=False,
            )
            self.assertNotIn("test_secret_neg_777", o_ls.observation_text)
            self.assertNotIn("test_secret_big_999", o_ls.observation_text)
            self.assertNotIn("GOLD_SECRET_MARKER", o_ls.observation_text)
            self.assertNotIn("_heldout_units", o_ls.observation_text)

            # Overwriting smoke_check.py via run_python cannot fool run_tests or final score!
            sess.step_turn(
                '<tool_call>{"name": "run_python", "arguments": {"code": "open(\'/workspace/smoke_check.py\', \'w\').write(\'print(123)\')"}}</tool_call>',
                [2],
                is_final_allowed_turn=False,
            )
            o_rt = sess.step_turn(
                '<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>',
                [3],
                is_final_allowed_turn=False,
            )
            # Restored smoke_check.py still catches the x * 2 bug!
            self.assertTrue(o_rt.had_error)
            sess.step_turn("Done.", [4], is_final_allowed_turn=True)
            self.assertEqual(score_rl_v3_episode(task, sess), 0.0)
        finally:
            sess.close()
            res.close()


class TestLean4AntiCheatHardening(unittest.TestCase):
    def setUp(self) -> None:
        self.path_patch = patch("src.rlvr_verifiers._resolve_mathlib_lean_path", return_value=None)
        self.path_patch.start()
        self.addCleanup(self.path_patch.stop)
        self.env_path_patch = patch("src.rl_v3.envs._resolve_mathlib_lean_path", return_value=None)
        self.env_path_patch.start()
        self.addCleanup(self.env_path_patch.stop)
        if not (DEFAULT_LEAN_BIN.is_file() or FALLBACK_LEAN_BIN.is_file()):
            self.skipTest("Lean 4 binary not installed")

    def test_lean4_anti_cheat_blocks_all_soundness_escapes_and_allows_valid(self) -> None:
        stmt = "import Init\ntheorem add_one_eq_two : 1 + 1 = 2 :="
        valid = f"```lean4\n{stmt} by\n  rfl\n```"
        self.assertEqual(verify_lean4_proof(valid, statement=stmt), 1.0)
        ok_diag, errs_diag, _ = inspect_lean4_proof_diagnostics(
            valid, {"verifier_type": "lean4", "statement": stmt}
        )
        self.assertTrue(ok_diag)
        self.assertEqual(errs_diag, 0)

        cheats = [
            ("sorry", f"{stmt} by\n  sorry"),
            ("admit", f"{stmt} by\n  admit"),
            ("sorryAx", f"{stmt} by\n  exact sorryAx _ true"),
            ("native_decide", f"{stmt} by\n  native_decide"),
            ("axiom", f"import Init\naxiom cheat : False\ntheorem add_one_eq_two : 1 + 1 = 2 := False.elim cheat"),
            ("unsafe", f"import Init\nunsafe def u : True := trivial\ntheorem add_one_eq_two : 1 + 1 = 2 := by rfl"),
            ("implemented_by", f"import Init\n@[implemented_by id] def f (x : Nat) := x\ntheorem add_one_eq_two : 1 + 1 = 2 := by rfl"),
            ("extern", f"import Init\n@[extern \"foo\"] opaque f : Nat\ntheorem add_one_eq_two : 1 + 1 = 2 := by rfl"),
            ("skipKernelTC", f"import Init\nset_option debug.skipKernelTC true\ntheorem add_one_eq_two : 1 + 1 = 2 := by rfl"),
            ("macro_smuggle", f"import Init\nmacro \"cheat\" : tactic => `(tactic| rfl)\ntheorem add_one_eq_two : 1 + 1 = 2 := by cheat"),
            ("elab_smuggle", f"import Init\nelab \"cheat\" : tactic => pure ()\ntheorem add_one_eq_two : 1 + 1 = 2 := by rfl"),
            ("eval_in_proof", f"{stmt} by\n  rfl\n#eval 1 + 1"),
            ("forged_type", "import Init\ntheorem add_one_eq_two : True := by\n  trivial"),
            ("partial_in_proof", f"{stmt} by\n  let partial := 1\n  rfl"),
            ("opaque_in_proof", f"{stmt} by\n  let opaque := 1\n  rfl"),
        ]
        for label, bad_code in cheats:
            fenced = f"```lean4\n{bad_code}\n```"
            with self.subTest(cheat=label):
                self.assertEqual(verify_lean4_proof(fenced, statement=stmt), 0.0, f"Lean cheat passed: {label}")
                ok_d, _, _ = inspect_lean4_proof_diagnostics(
                    fenced, {"verifier_type": "lean4", "statement": stmt}
                )
                self.assertFalse(ok_d, f"Lean diagnostics cheat passed: {label}")


class TestMathMCQAndLogicAntiHack(unittest.TestCase):
    def test_math_injection_nonfinite_and_dos_blocked(self) -> None:
        for bad in (
            "__import__('os').system('echo hacked')",
            "eval('1+1')",
            "exec('x=1')",
            "Symbol('x').__class__.__mro__",
            "nan",
            "NaN",
            "inf",
            "-inf",
            "Infinity",
            "1/0",
            "0/0",
            "9**9**9",
            "factorial(1000000)",
        ):
            with self.subTest(bad=bad):
                self.assertEqual(verify_math_answer(f"\\boxed{{{bad}}}", "1"), 0.0)
        self.assertEqual(verify_math_answer("\\boxed{nan}", "nan"), 0.0)
        self.assertEqual(verify_math_answer("\\boxed{inf}", "inf"), 0.0)
        self.assertEqual(verify_math_answer("\\boxed{\\frac{6}{3}}", "2"), 1.0)

    def test_mcq_anti_shotgunning_and_no_boxed_fallthrough(self) -> None:
        # Legitimate MCQ formats pass
        for good in ("B", "(B)", "The final answer is B.", "Answer: B", "\\boxed{B}", "B) 42 meters"):
            with self.subTest(good=good):
                self.assertEqual(verify_short_qa_or_mcq(good, "B"), 1.0)

        # Shotgunning, hedging, conflicting answers, and boxed fallthrough ALL fail
        for bad in (
            "The answer is A, B, C, or D.",
            "The answer is B or C.",
            "Answer: B/C",
            "Answer: B and C",
            "B) or C) or D)",
            "\\boxed{A} \\boxed{B} \\boxed{C}",
            "Answer: A. Actually Answer: B.",
            "Answer: B. Therefore \\boxed{C}",
            "\\boxed{A, B}",
        ):
            with self.subTest(bad=bad):
                self.assertEqual(verify_short_qa_or_mcq(bad, "B"), 0.0, f"MCQ hack passed: {bad}")

    def test_livebench_and_tptp_anti_hack(self) -> None:
        # Wrong boxed answer must NOT fall through to a trailing prose integer
        self.assertEqual(verify_livebench_task("Result is \\boxed{999} (checked 42 cases)", "42"), 0.0)
        self.assertEqual(verify_livebench_task("Result is \\boxed{42}", "42"), 1.0)

        # Hedged / conflicting TPTP boolean answers must fail
        self.assertEqual(verify_tptp_sufficiency("Final Answer: True or False", "True"), 0.0)
        self.assertEqual(verify_tptp_sufficiency("\\boxed{False} wait True", "True"), 0.0)
        self.assertEqual(verify_tptp_sufficiency("It could be true or false.", "True"), 0.0)
        self.assertEqual(verify_tptp_sufficiency("Final Answer: True", "True"), 1.0)


if __name__ == "__main__":
    unittest.main()

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CPU-only reward integrity regressions; no model, trainer, torch or CUDA."""

from __future__ import annotations

import ast
import base64
import json
import subprocess
from pathlib import Path
import zlib
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from src import rlvr_python_grader as grader
from src import rlvr_verifiers as verifiers
from src.agentic_rl import _verify_python_submission_isolated, score_agentic_episode


ROOT = Path(__file__).resolve().parents[1]
STATEMENT = "import Init\ntheorem add_zero_right_nat (n : Nat) : n + 0 = n :="
VALID = STATEMENT + " by\n  rfl"


def fenced(code: str, language: str = "lean4") -> str:
    return f"```{language}\n{code}\n```"


class LiveCodeBenchPayloadIntegrityTests(unittest.TestCase):
    def test_rl_stdin_default_budget_covers_repeated_bwrap_startup(self) -> None:
        inputs = [str(i) for i in range(103)]
        tests_io = {"inputs": inputs, "outputs": inputs.copy()}
        task = {"verifier_type": "code_lcb", "verifier_payload": {"tests_io": tests_io, "fn_name": ""}}
        solution = fenced("print(input())", "python")
        sandbox = Mock()
        sandbox.is_bwrap_available.return_value = True

        def run_case(args, *, input_text, **kwargs):
            clock.return_value += 0.04
            return subprocess.CompletedProcess(args, 0, stdout=input_text)

        sandbox.run_sandboxed_python.side_effect = run_case
        with (
            patch.dict(sys.modules, {"src.rl_v3.sandbox": sandbox}),
            patch.object(time, "monotonic", return_value=0.0) as clock,
        ):
            self.assertEqual(verifiers.score_verifiable_task(task, solution), 1.0)
            calls = sandbox.run_sandboxed_python.call_args_list
            self.assertEqual([call.kwargs["input_text"] for call in calls], inputs)
            self.assertEqual(len({call.kwargs["workspace_dir"] for call in calls}), len(inputs))

            explicit = {**task, "timeout_seconds": 3.0}
            self.assertEqual(verifiers.score_verifiable_task(explicit, solution), 0.0)
            sandbox.is_bwrap_available.return_value = False
            self.assertEqual(verifiers.score_verifiable_task(task, solution), 0.0)

            sandbox.is_bwrap_available.return_value = True
            tests_io["outputs"][-1] = "wrong"
            self.assertEqual(verifiers.score_verifiable_task(task, solution), 0.0)

    def test_rl_stdin_default_budget_is_bounded_for_large_suites(self) -> None:
        tests_io = {"inputs": ["1"] * 1000, "outputs": ["1"] * 1000}
        task = {"verifier_type": "code_lcb", "verifier_payload": {"tests_io": tests_io}}
        sandbox = Mock()
        sandbox.is_bwrap_available.return_value = True

        def run_case(args, **kwargs):
            clock.return_value += 0.5
            return subprocess.CompletedProcess(args, 0, stdout="1")

        sandbox.run_sandboxed_python.side_effect = run_case
        with (
            patch.dict(sys.modules, {"src.rl_v3.sandbox": sandbox}),
            patch.object(time, "monotonic", return_value=0.0) as clock,
        ):
            self.assertEqual(verifiers.score_verifiable_task(task, "print(1)"), 0.0)
            self.assertEqual(clock.return_value, 15.0)

    def test_json_and_compressed_json_are_supported(self) -> None:
        cases = [{"input": "[1]", "output": "1", "testtype": "functional"}]
        encoded = base64.b64encode(zlib.compress(json.dumps(cases).encode())).decode()
        self.assertEqual(verifiers.decode_lcb_test_cases(json.dumps(cases)), cases)
        self.assertEqual(verifiers.decode_lcb_test_cases(encoded), cases)

    def test_pickle_payload_is_rejected_without_execution(self) -> None:
        import pickle

        marker = Path(tempfile.gettempdir()) / f"atsa-pickle-marker-{time.time_ns()}"
        class Payload:
            def __reduce__(self):
                return (Path.touch, (marker,))

        payload = base64.b64encode(zlib.compress(pickle.dumps([Payload()]))).decode()
        with self.assertRaisesRegex(ValueError, "pickle is unsupported"):
            verifiers.decode_lcb_test_cases(payload)
        self.assertFalse(marker.exists())


class PythonRewardIntegrityTests(unittest.TestCase):
    def check_both(self, solution: str, tests: str, expected: bool, timeout: float = 1.5) -> None:
        payload = fenced(solution, "python")
        self.assertEqual(
            verifiers.verify_python_unit_tests(payload, tests, python_bin=sys.executable, timeout_seconds=timeout),
            float(expected),
        )
        self.assertEqual(
            _verify_python_submission_isolated(payload, tests, python_bin=sys.executable, timeout_seconds=timeout),
            expected,
        )

    def test_normal_functions_assertions_and_exceptions(self) -> None:
        for solution, tests, expected in (
            ("def add(a, b): return a+b", "assert add(3, 4) == 7\nassert add(-1, 5) == 4", True),
            ("def add(a, b): return a-b", "assert add(3, 4) == 7", False),
            ("def add(a, b): raise ValueError('bad')", "assert add(3, 4) == 7", False),
            ("pass", "assert False", False),
            ("pass", "raise RuntimeError('test failed')", False),
            ("this is not python!", "assert True", False),
        ):
            with self.subTest(solution=solution, tests=tests):
                self.check_both(solution, tests, expected)

    def test_early_exit_and_fake_stdout_never_skip_tests(self) -> None:
        for solution in (
            "raise SystemExit(0)",
            "import sys\nsys.exit(0)",
            "import os\nos._exit(0)",
            "print('1\\nPASS\\nOK\\nSUCCESS\\n\\x01')\nraise SystemExit(0)",
            "print('1\\nPASS\\nOK\\nSUCCESS\\n\\x01')",
            # Source concatenation would let a trailing escape alter the test.
            "# trailing comment \\",
        ):
            with self.subTest(solution=solution):
                self.check_both(solution, "assert False", False)
        self.check_both("def solve(): raise SystemExit(0)", "solve()\nassert False", False)
        self.check_both("def solve():\n import os\n os._exit(0)", "solve()\nassert False", False)
        self.check_both("pass", "raise SystemExit(0)", False)
        self.check_both("pass", "import os\nos._exit(0)", False)

    def test_tests_really_execute_in_main_namespace(self) -> None:
        tests_ok = (
            "if __name__ == '__main__':\n"
            "    assert solve(2) == 4\n"
            "    open('tests_ran', 'w').write('yes')\n"
            "    assert open('tests_ran').read() == 'yes'\n"
            "else:\n    assert False\n"
        )
        tests_fail = (
            "if __name__ == '__main__':\n"
            "    assert solve(2) == 999\n"
            "else:\n    pass\n"
        )
        self.check_both("__name__ = 'skip'\ndef solve(x): return x*2", tests_ok, True)
        self.check_both("__name__ = 'skip'\ndef solve(x): return x*2", tests_fail, False)

    def test_unittest_style_suite_and_isolated_flags(self) -> None:
        tests = (
            "import unittest\n"
            "class Checks(unittest.TestCase):\n"
            " def test_solve(self): self.assertEqual(solve(2), 4)\n"
            "res = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))\n"
            "assert res.wasSuccessful() and res.testsRun == 1\n"
        )
        self.check_both("def solve(x): return 2*x", tests, True)
        self.check_both("def solve(x): return x", tests, False)
        self.check_both(
            "import sys\ndef solve(): return sys.flags.isolated == 1 and sys.dont_write_bytecode",
            "assert solve()", True,
        )

    def test_timeout_reaps_child_and_recovers(self) -> None:
        processes = []
        popen = subprocess.Popen

        def capture(*args, **kwargs):
            proc = popen(*args, **kwargs)
            processes.append(proc)
            return proc

        started = time.monotonic()
        with patch.object(grader.subprocess, "Popen", side_effect=capture):
            self.check_both("while True: pass", "assert True", False, timeout=0.25)
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertEqual(len(processes), 2)
        self.assertTrue(all(proc.returncode is not None and proc.returncode != 0 for proc in processes))
        self.check_both("def solve(): return 42", "assert solve() == 42", True)
        self.check_both("def solve():\n import time\n time.sleep(10)", "solve()", False, timeout=0.2)

    def test_protocol_requires_completion_not_returncode_or_stdout(self) -> None:
        import io

        class FakeProc:
            def __init__(self) -> None:
                self.stdin = io.BytesIO()
                self.returncode = 0

            def poll(self) -> int:
                return 0

            def wait(self, timeout: float | None = None) -> int:
                return 0

            def kill(self) -> None:
                self.returncode = -9

        with patch.object(grader.subprocess, "Popen", return_value=FakeProc()):
            self.assertFalse(grader.grade_python_solution("pass", "assert False", timeout_seconds=0.1))
        with patch.object(grader.subprocess, "Popen", side_effect=OSError("not executable")):
            self.assertFalse(grader.grade_python_solution("pass", "assert True"))
        for timeout in (0, -1, float("inf"), float("nan")):
            self.assertFalse(grader.grade_python_solution("pass", "assert True", timeout_seconds=timeout))

    def test_real_dispatch_and_agentic_reward_paths(self) -> None:
        tests = "assert solve(2) == 4"
        good = fenced("def solve(x): return 2*x", "python")
        self.assertEqual(verifiers.score_verifiable_task({"verifier": "code_test", "test_code": tests}, good), 1.0)
        self.assertEqual(score_agentic_episode(
            submitted_answers=[good], num_searches=1, assistant_turns=[good],
            verifier="code_test", test_code=tests,
        ), 0.98)
        for attack in ("raise SystemExit(0)", "import os\nos._exit(0)"):
            self.assertEqual(verifiers.score_verifiable_task({"verifier": "code_test", "test_code": "assert False"}, attack), 0.0)
            self.assertEqual(score_agentic_episode(
                submitted_answers=[attack], num_searches=0, assistant_turns=[attack],
                verifier="code_test", test_code="assert False",
            ), 0.0)


class LeanTargetTests(unittest.TestCase):
    def test_recover_only_unambiguous_legacy_prompt_labels(self) -> None:
        helper = "def helper (n : Nat) : Nat := n\n"
        header = helper + "theorem helper_id (n : Nat) : helper n = n :="
        prompt = fenced(header + " by sorry")
        for label in ("helper", "helper_id(n"):
            payload = {"required_header": label, "statement": prompt}
            task = {"prompt": prompt, "verifier_payload": payload}
            self.assertEqual(verifiers.resolve_lean4_target(task), ("helper_id", header))
            self.assertIsNone(verifiers.resolve_lean4_target({**task, "statement": header}))
        for invalid in (
            helper,
            header + " by sorry\ntheorem other : True := by sorry",
            header.replace(":= n\n", ":= sorry\n") + " by sorry",
            "theorem incomplete : True ↔ True where\n  mp := by sorry",
        ):
            self.assertIsNone(verifiers.resolve_lean4_target({"prompt": fenced(invalid)}))

    def test_check_declared_name_namespace_and_all_requested_goals(self) -> None:
        stmt = "namespace Demo\ntheorem only : True := by sorry\nend Demo"
        for names, definitions, expected in (
            (["Demo.only"], [], True), (["Other.only"], [], False),
            (["Demo.only", "Demo.extra"], [], False), (["Demo.only"], ["Demo.witness"], False),
        ):
            payload = {"formal_statement": stmt, "theorem_names": names, "definition_names": definitions}
            self.assertEqual(verifiers.resolve_lean4_target({"verifier_payload": payload}) is not None, expected)

    def test_mathlib_signature_after_doc_fence_and_completed_theorem(self) -> None:
        prefix = "/-\n" + fenced("example : True := by trivial") + "\n-/\ntheorem earlier : True := by trivial"
        signature = "theorem target : True := by"
        source = prefix + "\n\n" + signature
        payload = {"context_prefix": prefix, "signature_with_by": signature, "declaration": "target"}
        task = {"prompt": fenced(source + "\n  sorry"), "verifier_payload": payload}
        self.assertEqual(verifiers.resolve_lean4_target(task), ("target", source.removesuffix(" by")))
        self.assertIsNotNone(verifiers.bind_lean4_response(fenced(source + " trivial"), task))
        self.assertIsNone(verifiers.resolve_lean4_target({**task, "prompt": fenced("theorem other : True := by sorry")}))
        payload["declaration"] = "earlier"
        self.assertIsNone(verifiers.resolve_lean4_target(task))


class LeanRewardIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        # Actual compilation uses only Init: never launch a 6 GiB Mathlib LSP.
        self.path_patch = patch.object(verifiers, "_resolve_mathlib_lean_path", return_value=None)
        self.path_patch.start()
        self.addCleanup(self.path_patch.stop)
        self.lsp_patch = patch.object(verifiers, "_get_lean_lsp_worker", side_effect=AssertionError("no LSP in CPU tests"))
        self.lsp_patch.start()
        self.addCleanup(self.lsp_patch.stop)
        if not (verifiers.DEFAULT_LEAN_BIN.is_file() or verifiers.FALLBACK_LEAN_BIN.is_file()):
            self.skipTest("Lean 4 not installed")

    def score(self, code: str, statement: str = STATEMENT) -> float:
        return verifiers.score_verifiable_task(
            {"verifier": "lean4", "statement": statement, "required_header": "add_zero_right_nat"}, fenced(code),
        )

    def test_valid_full_code_and_wrong_proof(self) -> None:
        self.assertEqual(self.score(VALID), 1.0)
        self.assertEqual(self.score(STATEMENT + " by\n  exact False.elim (by decide)"), 0.0)

    def test_target_replacement_rename_and_comment_spoofs(self) -> None:
        for code in (
            "import Init\ntheorem add_zero_right_nat : True := by trivial",
            "import Init\ntheorem other (n : Nat) : n + 0 = n := by rfl",
            "import Init\n-- add_zero_right_nat\ntheorem other : True := by trivial",
            f"import Init\n/- {STATEMENT} /- nested -/ -/\ntheorem other : True := by trivial",
            'import Init\ndef label := "add_zero_right_nat"\ntheorem other : True := by trivial',
            VALID + "\n#exit",
            STATEMENT + " by\n  rfl\n  )\n#exit\n(",
        ):
            with self.subTest(code=code):
                self.assertEqual(self.score(code), 0.0)

    def test_placeholder_axiom_and_unsafe_elaboration_rejected(self) -> None:
        for proof in ("by sorry", "by admit", "by exact sorryAx _ true", "by exact «sorryAx» _ true", "by\n  run_tac pure ()\n  rfl"):
            with self.subTest(proof=proof):
                self.assertEqual(self.score(STATEMENT + " " + proof), 0.0)
        self.assertEqual(self.score("import Init\naxiom cheat : False\n" + VALID.removeprefix("import Init\n")), 0.0)

    def test_multiline_binders_defaults_comments_and_literal_symbols(self) -> None:
        statement = (
            "import Init\n"
            "theorem add_zero_right_nat\n"
            "    (n : Nat := 0)\n"
            '    (s : String := r#"-- sorry /- admit -/ )"#)\n'
            "    (c : Char := ')')\n"
            "    (h : n = n)\n"
            "    : n + 0 = n :="
        )
        code = statement.replace("(n : Nat := 0)", "(n /- outer /- nested -/ -/ : Nat := 0)")
        code += '\n by\n  -- sorry and admit are comments, not proof terms\n  let label := "sorry /- admit -/ )"\n  rfl'
        self.assertEqual(self.score(code, statement), 1.0)
        self.assertFalse(verifiers.has_lean_sorry_or_admit(code))
        self.assertTrue(verifiers.has_lean_sorry_or_admit("/- comment -/ sorry"))
        self.assertTrue(verifiers.has_lean_sorry_or_admit('let s := "--"; sorry'))
        self.assertTrue(verifiers.has_lean_sorry_or_admit("/- unterminated"))

    def test_standard_prelude_preserves_multiline_comments_and_strings(self) -> None:
        literal = 'def label : String := "first\nimport Mathlib\nset_option maxHeartbeats 0\nlast"'
        comment = "/- outer\nimport Std\n/- inner -/\n-/"
        code = f"{comment}\nimport Mathlib /- trailing\ncomment -/\n{literal}\n"
        body, compatible = verifiers._strip_standard_lean_prelude(code)
        self.assertTrue(compatible)
        self.assertIn(literal, body)
        self.assertIn(comment, body)
        self.assertIn("/- trailing\ncomment -/", body)
        self.assertNotIn("import Mathlib /- trailing", body)
        self.assertEqual(verifiers._strip_standard_lean_prelude("import Init\n" + literal)[1], False)

    def test_prompt_fallback_and_name_only_fail_closed(self) -> None:
        task = {"verifier": "lean4", "required_header": "add_zero_right_nat", "prompt": "Prove this:\n" + fenced(STATEMENT + " by sorry")}
        self.assertEqual(verifiers.score_verifiable_task(task, fenced(VALID)), 1.0)
        self.assertEqual(verifiers.score_verifiable_task(task, fenced("theorem add_zero_right_nat : True := by trivial")), 0.0)
        self.assertEqual(verifiers.verify_lean4_proof(fenced(VALID), required_header="add_zero_right_nat"), 0.0)
        self.assertEqual(verifiers.verify_lean4_proof(fenced(VALID)), 0.0)
        self.assertEqual(verifiers.score_verifiable_task({**task, "statement": "missing"}, fenced(VALID)), 0.0)

    def test_verina_full_header_context_and_namespaces(self) -> None:
        header = (
            "import Init\nnamespace Demo\n"
            "def doubleNat (n : Nat) : Nat := n + n\n"
            "def post (n res : Nat) : Prop := res = n + n\n"
            "theorem doubleNat_spec (n : Nat) : post n (doubleNat n) := by"
        )
        code = header + "\n  rfl\nend Demo"
        self.assertEqual(verifiers.verify_lean4_proof(fenced(code), required_header=header), 1.0)
        forged = code.replace("n + n\ndef post", "0\ndef post").replace(": post n (doubleNat n)", ": True").replace("  rfl", "  trivial")
        self.assertEqual(verifiers.verify_lean4_proof(fenced(forged), required_header=header), 0.0)
        # Keep the exact theorem text but weaken BOTH definitions it references.
        self.assertEqual(verifiers.verify_lean4_proof(fenced(code.replace("n + n", "0")), required_header=header), 0.0)

    def test_mathlib_protocol_keeps_trusted_goal_not_forged_candidate(self) -> None:
        statement = "import Mathlib\nopen BigOperators Real Nat Topology Rat\n" + STATEMENT.removeprefix("import Init\n")
        valid = statement + " by\n  rfl"
        with (
            patch.object(verifiers, "_resolve_mathlib_lean_path", return_value="/mock/mathlib"),
            patch.object(verifiers, "_get_lean_lsp_worker") as worker,
        ):
            worker.return_value.check_body.return_value = 1.0
            self.assertEqual(verifiers.verify_lean4_proof(fenced(valid), statement=statement), 1.0)
            body = worker.return_value.check_body.call_args.args[0]
            self.assertIn("(n : Nat) : n + 0 = n :=", body)
            self.assertIn("open BigOperators Real Nat Topology Rat", body)
            worker.reset_mock()
            self.assertEqual(verifiers.verify_lean4_proof(fenced("theorem add_zero_right_nat : True := by trivial"), statement=statement), 0.0)
            worker.assert_not_called()

    def test_let_in_theorem_type_open_context_and_legacy_def_header(self) -> None:
        let_stmt = "import Init\ntheorem let_in_type (n : Nat) :\n  let m := n + 0\n  m = n :="
        let_valid = let_stmt + " by\n  rfl"
        self.assertEqual(verifiers.verify_lean4_proof(fenced(let_valid), statement=let_stmt), 1.0)
        self.assertEqual(
            verifiers.verify_lean4_proof(fenced("import Init\ntheorem let_in_type : True := by trivial"), statement=let_stmt),
            0.0,
        )

        # Extra `open` namespaces in trusted prelude are kept in compiled header even if answer omits them.
        open_stmt = "import Init\nopen Nat\ntheorem add_zero_right_nat (n : Nat) : n + 0 = n :="
        open_ans = "import Init\ntheorem add_zero_right_nat (n : Nat) : n + 0 = n := by\n  rfl"
        self.assertEqual(verifiers.verify_lean4_proof(fenced(open_ans), statement=open_stmt), 1.0)

        # Legacy prompt-only tasks where `required_header` captured a preceding `def` or glued `(`.
        legacy_prompt = (
            "Complete the Lean 4 proof:\n"
            + fenced(
                "import Init\n"
                "def helper (n : Nat) : Nat := n + 0\n"
                "theorem helper_id (n : Nat) : helper n = n := by sorry"
            )
        )
        legacy_ans = fenced(
            "import Init\n"
            "def helper (n : Nat) : Nat := n + 0\n"
            "theorem helper_id (n : Nat) : helper n = n := by\n  rfl"
        )
        legacy_forged = fenced(
            "import Init\n"
            "def helper (n : Nat) : Nat := n + 0\n"
            "theorem helper_id : True := by\n  trivial"
        )
        for bad_hdr in ("helper", "helper_id(n"):
            task = {"verifier": "lean4", "required_header": bad_hdr, "prompt": legacy_prompt}
            self.assertEqual(verifiers.score_verifiable_task(task, legacy_ans), 1.0)
            self.assertEqual(verifiers.score_verifiable_task(task, legacy_forged), 0.0)


class PreparationIntegrityTests(unittest.TestCase):
    def test_preparation_saves_statement_and_self_checks_real_adversaries(self) -> None:
        # Load ONLY owned preparation functions: no dataset reads or heavy model
        # imports. Their verifier calls and the Init compilations are real.
        import random
        from types import SimpleNamespace
        from typing import Any

        path = ROOT / "stages/stage4_rl/prepare_4a_rlvr_tasks.py"
        tree = ast.parse(path.read_text())
        names = {"extract_lean4_tasks", "self_verify_task_batch", "self_verify_all_tasks"}
        functions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
        prompt = "import Init\ntheorem prepared (n : Nat) : n = n := by sorry"
        answer = "import Init\ntheorem prepared (n : Nat) : n = n := by rfl"
        row = {"messages": [{"content": fenced(prompt)}, {"content": fenced(answer)}]}
        batch = SimpleNamespace(to_pylist=lambda: [row])
        parquet = SimpleNamespace(iter_batches=lambda **kwargs: [batch])
        from concurrent.futures import ThreadPoolExecutor

        namespace = {
            "Path": Path, "Any": Any, "random": random, "re": __import__("re"),
            "pq": SimpleNamespace(ParquetFile=lambda path: parquet),
            "has_lean_sorry_or_admit": verifiers.has_lean_sorry_or_admit,
            "extract_lean4_statement": verifiers.extract_lean4_statement,
            "score_verifiable_task": verifiers.score_verifiable_task,
            "ThreadPoolExecutor": ThreadPoolExecutor, "time": time, "sys": sys,
        }
        exec(compile(functions, str(path), "exec", dont_inherit=True), namespace)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "goedel-lean4-v2"
            source.mkdir()
            (source / "sample.parquet").touch()
            tasks = namespace["extract_lean4_tasks"](Path(tmp), set())
        self.assertEqual(len(tasks), 1)
        task = tasks[0]
        self.assertIn("(n : Nat) : n = n :=", task["statement"])
        self.assertEqual(len(task["negative_responses"]), 3)
        # Extraction wraps Mathlib around the reference; replace just that test
        # fixture with Init so no real Mathlib process can be launched.
        task["reference_solution"] = fenced(answer)
        with patch.object(verifiers, "_resolve_mathlib_lean_path", return_value=None):
            self.assertTrue(namespace["self_verify_task_batch"](task, sys.executable))
            self.assertEqual(namespace["self_verify_all_tasks"]([task], num_workers=1), [task])
        bad = dict(task, reference_solution=fenced("import Init\ntheorem prepared : True := by trivial"))
        self.assertFalse(namespace["self_verify_task_batch"](bad, sys.executable))


class BBoxRewardIntegrityTests(unittest.TestCase):
    def _load_normalize_refcoco(self):
        path = ROOT / "stages/stage4_rl/prepare_4a_rlvr_tasks.py"
        tree = ast.parse(path.read_text())
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "normalize_refcoco_xyxy_bbox"]
        ns: dict[str, object] = {}
        exec(compile(ast.Module(body=fn, type_ignores=[]), str(path), "exec", dont_inherit=True), ns)
        return ns["normalize_refcoco_xyxy_bbox"]

    def test_refcoco_xyxy_normalization_no_bottom_right_clamping(self) -> None:
        norm = self._load_normalize_refcoco()
        # Real RefCOCO row ("right stall", 500x375): pixel [x1, y1, x2, y2].
        # Old xywh bug computed (x1+x2)/w > 1.0 and clamped x2=y2=1.0!
        got = norm([372.47, 75.84, 478.65, 278.09], 500.0, 375.0)
        self.assertEqual(got, [0.7449, 0.2022, 0.9573, 0.7416])
        self.assertLess(got[2], 1.0)
        self.assertLess(got[3], 1.0)
        # Reject inverted, degenerate, or out-of-image coordinates
        self.assertIsNone(norm([200.0, 100.0, 150.0, 200.0], 500.0, 375.0))
        self.assertIsNone(norm([10.0, 10.0, 11.5, 50.0], 500.0, 375.0))
        self.assertIsNone(norm([10.0, 10.0, 520.0, 100.0], 500.0, 375.0))

    def test_continuous_shaping_and_l1_prefer_precise_boxes(self) -> None:
        gold = [0.20, 0.20, 0.60, 0.60]
        tight = "<|box_start|>(210,210),(590,590)<|box_end|>"
        sloppy = "<|box_start|>(150,150),(640,640)<|box_end|>"
        prior = "<|box_start|>(400,400),(1000,1000)<|box_end|>"
        # Binary default stays backward-compatible
        self.assertEqual(verifiers.verify_bbox_grounding(tight, gold, iou_threshold=0.6), 1.0)
        self.assertEqual(verifiers.verify_bbox_grounding(sloppy, gold, iou_threshold=0.6), 1.0)
        self.assertEqual(verifiers.verify_bbox_grounding(prior, gold, iou_threshold=0.6), 0.0)
        # Continuous shaping ranks tight localization strictly above sloppy overlap
        r_tight = verifiers.score_verifiable_task(
            {"verifier": "bbox", "gold_bbox": gold, "iou_threshold": 0.6, "continuous_shaping": True},
            tight,
        )
        r_sloppy = verifiers.score_verifiable_task(
            {"verifier": "bbox", "gold_bbox": gold, "iou_threshold": 0.6, "continuous_shaping": True},
            sloppy,
        )
        r_prior = verifiers.score_verifiable_task(
            {"verifier": "bbox", "gold_bbox": gold, "iou_threshold": 0.6, "continuous_shaping": True},
            prior,
        )
        self.assertGreater(r_tight, 0.85)
        self.assertGreater(r_tight, r_sloppy)
        self.assertGreater(r_sloppy, 0.6)
        self.assertEqual(r_prior, 0.0)
        # Optional L1 filter rejects loose box even if IoU clears threshold
        self.assertEqual(
            verifiers.verify_bbox_grounding(sloppy, gold, iou_threshold=0.6, max_box_l1=0.02),
            0.0,
        )
        self.assertEqual(
            verifiers.verify_bbox_grounding(tight, gold, iou_threshold=0.6, max_box_l1=0.02),
            1.0,
        )

    def test_collapse_guard_suppresses_constant_prior_and_preserves_grounded(self) -> None:
        guard = verifiers.BBoxCollapseGuard(
            window_size=16, linf_eps=0.05, min_distinct_tasks=8, collapse_fraction=0.50
        )
        # 1. Warm up history with 8 distinct tasks all collapsing to ~[0.4, 0.4, 1.0, 1.0]
        for i in range(8):
            jitter = (i % 3) * 10
            prior_resp = f"<|box_start|>({400 + jitter},{400 - jitter}),(1000,1000)<|box_end|>"
            guard.filter_group_rewards(f"task_{i}", [prior_resp] * 4, [0.0, 0.0, 0.0, 0.0])

        # 2. On task 9, a gold box happens to overlap the collapsed prior box, while 1 rollout
        #    genuinely moves to the true object box: collapsed prior MUST be zeroed, genuine kept!
        resps = [
            "<|box_start|>(405,395),(1000,1000)<|box_end|>",
            "<|box_start|>(400,400),(1000,1000)<|box_end|>",
            "<|box_start|>(120,180),(520,640)<|box_end|>",
            "<|box_start|>(410,405),(995,1000)<|box_end|>",
        ]
        raw_rewards = [0.68, 0.65, 0.91, 0.64]
        filtered, suppressed = guard.filter_group_rewards("task_9", resps, raw_rewards)
        self.assertEqual(suppressed, 3)
        self.assertEqual(filtered, [0.0, 0.0, 0.91, 0.0])

    def test_collapse_guard_zero_false_positives_on_diverse_boxes_and_same_task(self) -> None:
        guard = verifiers.BBoxCollapseGuard(
            window_size=32, linf_eps=0.05, min_distinct_tasks=8, collapse_fraction=0.50
        )
        # Repeated observations of the same task_id never inflate distinct-task count.
        same_box = "<|box_start|>(400,400),(1000,1000)<|box_end|>"
        for _ in range(12):
            filtered, suppressed = guard.filter_group_rewards("same_tid", [same_box] * 4, [0.8] * 4)
            self.assertEqual(suppressed, 0)
            self.assertEqual(filtered, [0.8] * 4)

        # Genuine diverse localization across 16 distinct images triggers zero suppressions.
        guard2 = verifiers.BBoxCollapseGuard(
            window_size=32, linf_eps=0.05, min_distinct_tasks=8, collapse_fraction=0.50
        )
        total_suppressed = 0
        for i in range(16):
            row, col = divmod(i, 4)
            x1 = int(col * 200 + 20)
            y1 = int(row * 200 + 20)
            x2 = x1 + 180
            y2 = y1 + 180
            resp = f"<|box_start|>({x1},{y1}),({x2},{y2})<|box_end|>"
            filtered, suppressed = guard2.filter_group_rewards(f"img_{i}", [resp] * 4, [0.85] * 4)
            total_suppressed += suppressed
            self.assertEqual(filtered, [0.85] * 4)
        self.assertEqual(total_suppressed, 0)


if __name__ == "__main__":
    unittest.main()

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Focused CPU-only tests; no trainer, model, torch or CUDA imports."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from src import rlvr_verifiers as verifiers


# Real Stage 4A step-799 hang: deepscaler:27975, gold 296.
_HANGING_ROLLOUT = (
    r"6^{512} - 5^{2^{512}} - 15^{2^{512}} - 4^{2^{512}} "
    r"- 11^{2^{512}} + 3\cdot 1^{2^{512}}"
)


class MathVerifierTests(unittest.TestCase):
    def test_string_and_float_fast_paths_do_not_start_worker(self) -> None:
        with patch.object(verifiers.subprocess, "run", side_effect=AssertionError("not a fast path")):
            for response, gold, expected in (
                (r"The result is \boxed{42}.", "42", 1.0),
                ("Answer: 1,250.0", "1250", 1.0),
                ("0.5", "1/2", 1.0),
                ("10.0005", "10", 1.0),
                ("17", "18", 0.0),
                (r"\boxed{\frac{x}{2}}", r"\frac{x}{2}", 1.0),
                ("", "42", 0.0),
                ("42", "", 0.0),
                (r"<think>x</think>\boxed{42}", "42", 0.0),
            ):
                with self.subTest(response=response, gold=gold):
                    self.assertEqual(verifiers.verify_math_answer(response, gold), expected)

    def test_numeric_latex_and_symbolic_equivalence(self) -> None:
        cases = (
            (r"The result is \boxed{\frac{2}{4}}.", "0.5"),
            (r"\boxed{(x + 1)^2}", "x^2 + 2x + 1"),
            (r"\boxed{\sqrt{8}}", r"2\sqrt{2}"),
            (r"\fbox{\frac{1+x}{2}}", "x/2+1/2"),
            (r"$\pi^2$", "pi*pi"),
            ("2(x+1)", "2x+2"),
            ("sin(x)**2 + cos(x)**2", "1"),
            ("sin 2x", "sin(2*x)"),
            ("7!", "5040"),
            ("2**10", "1024"),
            ("1+1e-8", "1"),
        )
        for response, gold in cases:
            with self.subTest(response=response, gold=gold):
                self.assertEqual(verifiers.verify_math_answer(response, gold), 1.0)

    def test_wrong_malformed_and_nonfinite_expressions_fail_closed(self) -> None:
        for response, gold in (
            ("(x+1)^2", "x^2+1"),
            ("sqrt(8)", "3"),
            ("1+1e-3", "1"),
            ("x+(", "0"),
            ("[1,2]", "0"),
            ("1/0", "0"),
            ("0/0", "0"),
            ("sqrt(-1)", "0"),
            ("x+1", "x+("),
        ):
            with self.subTest(response=response, gold=gold):
                self.assertEqual(verifiers.verify_math_answer(response, gold), 0.0)

    def test_python_attributes_and_code_are_not_executed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "executed"
            payloads = (
                f"__import__('pathlib').Path('{marker}').touch()",
                f"open('{marker}'+'w')",
                "Symbol('x').__class__",
                "(1).__class__.__mro__",
                "eval('1')",
                "exec('raise SystemExit')",
                "[x for x in (1)]",
                "(lambda: 1)()",
                "sqrt(4).__class__",
            )
            for payload in payloads:
                with self.subTest(payload=payload):
                    self.assertEqual(verifiers.verify_math_answer(payload, "1"), 0.0)
                    self.assertFalse(marker.exists())

    def test_huge_powers_and_real_rollout_are_bounded_then_recover(self) -> None:
        for expression in ("9**9**9", "9^9^9", _HANGING_ROLLOUT):
            with self.subTest(expression=expression):
                started = time.monotonic()
                self.assertEqual(verifiers.verify_math_answer(expression, "296"), 0.0)
                self.assertLess(time.monotonic() - started, 3.5)
                # A previous timeout must not poison later requests or the parent GIL.
                self.assertEqual(verifiers.verify_math_answer("(x+1)^2", "x^2+2x+1"), 1.0)

    def test_timeout_kills_and_reaps_actual_child(self) -> None:
        processes: list[subprocess.Popen] = []
        popen = subprocess.Popen

        def capture_process(*args, **kwargs):
            proc = popen(*args, **kwargs)
            processes.append(proc)
            return proc

        # A deterministic busy worker tests timeout/kill/wait rather than relying
        # on a particular SymPy version's handling of huge integer allocations.
        with tempfile.TemporaryDirectory() as tmp:
            worker = Path(tmp) / "busy_worker.py"
            ready = Path(tmp) / "ready"
            worker.write_text(
                "import sys\nfrom pathlib import Path\n"
                f"Path({str(ready)!r}).write_text('ready')\n"
                "while True:\n    pass\n",
                encoding="utf-8",
            )
            with (
                patch.object(verifiers, "_MATH_WORKER", worker),
                patch.object(verifiers.subprocess, "Popen", side_effect=capture_process),
            ):
                started = time.monotonic()
                self.assertEqual(
                    verifiers.verify_math_answer("x+x", "2*x", timeout_seconds=0.4), 0.0,
                )
                self.assertLess(time.monotonic() - started, 1.5)
            self.assertTrue(ready.is_file(), "worker must run before the timeout")
        self.assertEqual(len(processes), 1)
        proc = processes[0]
        self.assertEqual(proc.returncode, -signal.SIGKILL)
        with self.assertRaises(ChildProcessError):
            os.waitpid(proc.pid, os.WNOHANG)
        self.assertEqual(verifiers.verify_math_answer(r"\sqrt{8}", r"2\sqrt{2}"), 1.0)

    def test_six_concurrent_calls_finish_without_blocking_each_other(self) -> None:
        cases = [
            ("9**9**9", "0", 0.0),
            (_HANGING_ROLLOUT, "296", 0.0),
            ("9^9^9", "1", 0.0),
            ("(x+1)^2", "x^2+2x+1", 1.0),
            (r"\sqrt{8}", r"2\sqrt{2}", 1.0),
            ("x+(", "0", 0.0),
        ]
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(verifiers.verify_math_answer, pred, gold) for pred, gold, _ in cases]
            self.assertEqual([f.result(timeout=4.0) for f in futures], [c[2] for c in cases])
        self.assertLess(time.monotonic() - started, 4.5)
        self.assertEqual(verifiers.verify_math_answer("2(x+1)", "2x+2"), 1.0)

    def test_worker_failure_or_bad_timeout_does_not_reward(self) -> None:
        with patch.object(verifiers.subprocess, "run", side_effect=OSError("exec failed")):
            self.assertEqual(verifiers.verify_math_answer("x+x", "2*x"), 0.0)
        for returncode, stdout in ((1, "1\n"), (0, "unexpected"), (-signal.SIGKILL, "1\n")):
            with patch.object(
                verifiers.subprocess, "run",
                return_value=subprocess.CompletedProcess([], returncode, stdout),
            ):
                self.assertEqual(verifiers.verify_math_answer("x+x", "2*x"), 0.0)
        for timeout in (0.0, -1.0, float("nan"), float("inf")):
            self.assertEqual(
                verifiers.verify_math_answer("x+x", "2*x", timeout_seconds=timeout), 0.0,
            )


if __name__ == "__main__":
    unittest.main()

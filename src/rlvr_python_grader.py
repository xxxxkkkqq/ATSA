# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Shared Python test runner with a separate, non-stdout completion channel.

This is process isolation, NOT a hostile-code OS sandbox: code runs under the
same UID and can introspect Python objects/file descriptors or access the host.
The pipe detects early exit and output spoofing, not arbitrary interpreter/OS
compromise. Trusted tests must invoke their checks and return normally.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def grade_python_solution(
    solution: str,
    test_code: str,
    *,
    python_bin: str | None = None,
    timeout_seconds: float = 4.0,
) -> bool:
    """Require both normal test completion and a successful isolated interpreter."""
    if not solution.strip() or not test_code.strip():
        return False
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        return False
    shm = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "MPLBACKEND": "Agg",
    }
    read_fd, write_fd = os.pipe()
    try:
        # Nonblocking read also fails closed if a submission leaves a descendant
        # holding the pipe open. No completion is ever parsed from stdout.
        os.set_blocking(read_fd, False)
        with tempfile.TemporaryDirectory(dir=shm, prefix="atsa_grade_") as tmp:
            try:
                proc = subprocess.run(
                    [python_bin or sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(write_fd)],
                    input=json.dumps([solution, test_code]),
                    text=True,
                    cwd=tmp,
                    env=env,
                    pass_fds=(write_fd,),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=timeout_seconds,
                )
            except (subprocess.TimeoutExpired, OSError):
                return False
        os.close(write_fd)
        write_fd = -1
        try:
            completed = os.read(read_fd, 2)
        except BlockingIOError:
            return False
        return proc.returncode == 0 and completed == b"\x01"
    finally:
        os.close(read_fd)
        if write_fd != -1:
            os.close(write_fd)


def _run_tests(completion_fd: int) -> int:
    # Capture runner primitives and compile BOTH inputs before executing the
    # submission. Separate compilation prevents future imports or source tricks
    # in the candidate from changing how the trusted tests are compiled.
    execute, write, close = exec, os.write, os.close
    try:
        solution, tests = json.load(sys.stdin)
        candidate = compile(solution, "<candidate>", "exec", dont_inherit=True, optimize=0)
        checks = compile(tests, "<trusted-tests>", "exec", dont_inherit=True, optimize=0)
        namespace = {"__name__": "__main__"}
        execute(candidate, namespace)
        namespace["__name__"] = "__main__"
        execute(checks, namespace)
    except BaseException:
        # SystemExit(0), KeyboardInterrupt and assertion/test errors all fail.
        return 1
    write(completion_fd, b"\x01")
    close(completion_fd)
    return 0


if __name__ == "__main__":
    sys.exit(_run_tests(int(sys.argv[1])))

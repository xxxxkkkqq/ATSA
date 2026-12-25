# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Workspace artifacts for two-stage tool jobs and multi-module repair tasks."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
import json
import os
from pathlib import Path
import re
import stat
import struct

from src.rl_v3.sandbox import is_bwrap_available
from src.rlvr_python_grader import grade_python_solution


def run_with_read_check(
    path: Path, execute: Callable[[str], tuple[str, bool]], code: str,
) -> tuple[str, bool, bool]:
    """Observe a read of the actual task input across the Linux bwrap bind mount."""
    if path.is_symlink() or not path.is_file():
        return f"Missing task input {path.name}.", True, False
    # A Python snippet mentioning a path or printing candidate values is not
    # evidence of a read. Observe the file from outside the sandbox instead.
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "inotify_init1") or not hasattr(libc, "inotify_add_watch"):
        raise RuntimeError("File-based RL tools require Linux inotify support")
    fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "Cannot create inotify instance for RL tool input")
    try:
        in_access, in_dont_follow = 0x00000001, 0x02000000
        if libc.inotify_add_watch(fd, os.fsencode(path), in_access | in_dont_follow) < 0:
            raise OSError(ctypes.get_errno(), f"Cannot watch RL tool input {path.name}")
        out, error = execute(code)
        # A watch on one file has no variable-length filename. Removal can
        # also queue IN_IGNORED, which does not count as reading the input.
        try:
            _, mask, _, _ = struct.unpack("iIII", os.read(fd, 16))
        except BlockingIOError:
            mask = 0
        return out, error, bool(mask & in_access) and not error
    finally:
        os.close(fd)


def read_artifact(workspace: Path, name: str, limit: int = 131_072) -> str | None:
    """Only read regular files directly inside the episode workspace."""
    if not name or Path(name).name != name:
        return None
    path = workspace / name
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None


def valid_modules(files: dict[str, str]) -> bool:
    return (
        isinstance(files, dict)
        and "solution.py" in files
        and "smoke_check.py" not in files
        and "_turn_exec.py" not in files
        and 1 <= len(files) <= 16
        and all(
            isinstance(name, str)
            and re.fullmatch(r"[A-Za-z_]\w*\.py", name)
            and isinstance(code, str)
            and code.strip()
            and len(code.encode()) <= 131_072
            for name, code in files.items()
        )
    )


def grade_modules(files: dict[str, str], tests: str, *, timeout: float = 3.0) -> bool:
    """Rebuild only the submitted modules in a fresh sandbox before sending tests."""
    if not valid_modules(files) or not tests.strip() or not is_bwrap_available():
        return False
    bootstrap = (
        "import os, sys\n"
        f"for name, code in {files!r}.items():\n"
        "    with open(name, 'x', encoding='utf-8') as f:\n"
        "        f.write(code)\n"
        "sys.path.insert(0, os.getcwd())\n"
        "from solution import *\n"
    )
    # The grader resets sys.path between candidate import and testing. Restore
    # the isolated project path for tests and for lazy imports inside functions.
    checks = "import os, sys\nsys.path.insert(0, os.getcwd())\n" + tests
    return grade_python_solution(bootstrap, checks, timeout_seconds=timeout)


def advance_tool_job(
    workspace: Path, job: dict, *, stage_ready: bool, answer: str
) -> tuple[bool, bool, str, bool]:
    """Commit a stage only on a correct artifact. Never reveal its expected value."""
    first = read_artifact(workspace, "stage.txt", 128)
    if first is None:
        if stage_ready or (workspace / "stage.txt").exists():
            return stage_ready, False, "Invalid stage.txt. Replace it with one integer.", True
        return False, False, "", False
    if first.strip() != job["stage"]:
        return stage_ready, False, "Incorrect stage.txt. Recheck input.json and retry.", True
    if not stage_ready:
        try:
            path = workspace / "update.json"
            path.unlink(missing_ok=True)
            with path.open("x", encoding="utf-8") as stream:
                json.dump(job["update"], stream)
            (workspace / "report.txt").unlink(missing_ok=True)
        except OSError:
            return False, False, "Clear update.json and report.txt, then retry.", True
        return True, False, "Stage accepted. Read update.json and write report.txt.", False

    final = read_artifact(workspace, "report.txt", 128)
    if final is None and not (workspace / "report.txt").exists():
        return True, False, "", False
    if final is None or final.strip() != answer:
        return True, False, "Incorrect report.txt. Recheck the update and retry.", True
    return True, True, "Report accepted. Submit its value.", False

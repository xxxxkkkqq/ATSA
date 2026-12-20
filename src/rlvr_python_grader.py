# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Hardened Python test grader with two-phase cryptographic completion authentication.

Security architecture (defense in depth against reward hacking and answer stealing):
  1. Linux kernel namespace isolation (`bwrap`: `--unshare-net --unshare-pid --unshare-ipc
     --new-session --die-with-parent`, read-only OS/Python runtime, rw `/workspace` only)
     plus POSIX `RLIMIT_AS` / `RLIMIT_CPU` / `RLIMIT_FSIZE` caps.
  2. Two-phase parent-child pipe protocol with independent 256-bit cryptographic secrets:
     - Phase 1 sends ONLY `solution` and `phase1_ack` (neither `test_code` nor `phase2_nonce`
       exists in the child process's memory while `solution` executes).
     - Phase 2 sends `(test_code, phase2_nonce)` ONLY after `solution` completes normally and
       passes runtime integrity verification.
  3. Cross-thread execution isolation: untrusted `candidate` and `checks` run in dedicated
     C-level worker threads (`_thread.start_new_thread`), so the main thread's `_run_tests`
     stack frame (holding relocated FDs and nonces) is NEVER on the worker's traceback chain
     (`e.__traceback__.tb_frame.f_back` terminates at the worker thread root).
  4. FD relocation & `sys.argv` wiping: control and stdin pipes are duplicated to random high
     FDs with `FD_CLOEXEC`, original FDs are closed / redirected to `/dev/null`, and `sys.argv`
     is wiped before candidate execution.
  5. Pre-registered CPython audit hook (`sys.addaudithook`) permanently vetoing:
     - `sys.addaudithook`, `sys.settrace`, `sys.setprofile`
     - `sys._getframe` (outside trusted stdlib/site-packages), `sys._current_frames`,
       `sys._current_exceptions`
     - `gc.get_objects`, `gc.get_referrers`, `gc.get_referents`
     - `ctypes.dlsym`, `ctypes.call_function`, `ctypes.string_at`, `ctypes.wstring_at`,
       `ctypes.cdata`, `ctypes.cdata/buffer`, non-None `ctypes.dlopen`
     - `/proc` inspection (`open`, `os.listdir`, `os.scandir`, `os.stat`, `os.lstat`, `os.readlink`)
       and raw integer-FD `open(fd)`
     - `os.fork`, `os.forkpty`, `os.posix_spawn`, `subprocess.Popen`, `os.system`, `os.kill`
  6. Pre- and post-execution runtime integrity verification: ensures zero stray threads,
     no active `sys.monitoring` / trace / profile hooks, untampered `builtins`, `math`,
     `unittest.TestCase` / `TestResult` / `TextTestRunner`, pristine `sys.modules` and
     `sys.path`, and strips any builtin/module shadowing from the candidate namespace.
"""

from __future__ import annotations

import _thread
import ast
import builtins
import fcntl
import hmac
import json
import math
import os
from pathlib import Path
import random
import resource
import secrets
import select
import subprocess
import sys
import tempfile
import time
import types
from typing import Any
import unittest


def _read_pipe_line_bounded(fd: int, *, max_bytes: int, deadline: float) -> bytes:
    """Read up to a newline (or `max_bytes`) from `fd` without blocking past `deadline`."""
    buf = bytearray()
    while len(buf) < max_bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        try:
            rdy, _, _ = select.select([fd], [], [], min(remaining, 0.25))
        except (OSError, ValueError):
            break
        if not rdy:
            continue
        try:
            chunk = os.read(fd, max_bytes - len(buf))
        except BlockingIOError:
            continue
        except OSError:
            break
        if not chunk:
            break
        buf.extend(chunk)
        if b"\n" in chunk:
            break
    return bytes(buf)


def _ensure_test_code_invokes_tests(test_code: str) -> str:
    """Ensure pytest-style `def test_*()` or bare `unittest.TestCase` suites actually execute.

    If `test_code` already calls its test functions or runs `unittest` explicitly, returns
    `test_code` unchanged. Otherwise appends explicit invocations so uncalled test definitions
    can never silently pass with 0 assertions executed.
    """
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return test_code

    def_tests: list[str] = []
    cls_tests: list[str] = []
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name.startswith("test")
            and len(node.args.posonlyargs) + len(node.args.args) - len(node.args.defaults) == 0
            and not node.args.kwonlyargs
        ):
            def_tests.append(node.name)
        elif isinstance(node, ast.ClassDef):
            has_methods = any(
                isinstance(m, ast.FunctionDef) and m.name.startswith("test") for m in node.body
            )
            if has_methods:
                cls_tests.append(node.name)

    appended: list[str] = []
    if def_tests:
        called_names = {
            n.func.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        if not any(name in called_names for name in def_tests):
            appended.extend(f"{name}()" for name in def_tests)

    if cls_tests and not any(
        tok in test_code for tok in ("unittest.main", "TextTestRunner", "loadTests", ".debug()")
    ):
        appended.append("import unittest as _atsa_ut")
        for cls_name in cls_tests:
            appended.append(
                f"_atsa_res = _atsa_ut.TextTestRunner().run("
                f"_atsa_ut.defaultTestLoader.loadTestsFromTestCase({cls_name}))\n"
                f"assert _atsa_res.wasSuccessful() and _atsa_res.testsRun > 0"
            )

    if not appended:
        return test_code
    return test_code.rstrip() + "\n\n" + "\n".join(appended) + "\n"


def grade_python_solution(
    solution: str,
    test_code: str,
    *,
    python_bin: str | None = None,
    timeout_seconds: float = 4.0,
) -> bool:
    """Execute `solution` + `test_code` under bwrap + two-phase cryptographic authentication."""
    if not solution.strip() or not test_code.strip():
        return False
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        return False
    effective_tests = _ensure_test_code_invokes_tests(test_code)

    # Lazy imports so running this file directly via `python -I -B <path> <fd>` inside
    # bwrap does not require repository imports on `sys.path`.
    from src import runtime_config as runtime
    from src.rl_v3.sandbox import prepare_sandboxed_python_invocation

    grader_path = Path(__file__).resolve()
    ctrl_r, ctrl_w = os.pipe()
    proc: subprocess.Popen[bytes] | None = None
    try:
        os.set_blocking(ctrl_r, False)
        phase1_ack = secrets.token_hex(32).encode("ascii")
        phase2_nonce = secrets.token_hex(32).encode("ascii")
        expected_p1 = phase1_ack + b"\n"
        expected_p2 = phase2_nonce + b"\n"

        with tempfile.TemporaryDirectory(dir=runtime.SHM_TMP_ROOT, prefix="atsa_grade_") as tmp:
            cmd, popen_kwargs = prepare_sandboxed_python_invocation(
                [str(grader_path), str(ctrl_w)],
                workspace_dir=Path(tmp),
                python_bin=python_bin,
                timeout_seconds=timeout_seconds,
                ro_extra_paths=(grader_path,),
            )
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    pass_fds=(ctrl_w,),
                    **popen_kwargs,
                )
            except OSError:
                return False

            os.close(ctrl_w)
            ctrl_w = -1

            deadline = time.monotonic() + float(timeout_seconds)
            if proc.stdin is None:
                return False

            # Phase 1: send ONLY `solution` and `phase1_ack` (NO `test_code`, NO `phase2_nonce`).
            p1_msg = (
                json.dumps(
                    {"solution": solution, "ack": phase1_ack.decode("ascii")},
                    ensure_ascii=False,
                ).encode("utf-8")
                + b"\n"
            )
            try:
                proc.stdin.write(p1_msg)
                proc.stdin.flush()
            except OSError:
                return False

            got_p1 = _read_pipe_line_bounded(ctrl_r, max_bytes=len(expected_p1) + 4, deadline=deadline)
            if not hmac.compare_digest(got_p1, expected_p1):
                return False

            # Phase 2: only after candidate completed cleanly & passed integrity checks,
            # send trusted `test_code` and `phase2_nonce`.
            p2_msg = (
                json.dumps(
                    {"tests": effective_tests, "nonce": phase2_nonce.decode("ascii")},
                    ensure_ascii=False,
                ).encode("utf-8")
                + b"\n"
            )
            try:
                proc.stdin.write(p2_msg)
                proc.stdin.flush()
                proc.stdin.close()
            except OSError:
                return False

            got_p2 = _read_pipe_line_bounded(ctrl_r, max_bytes=len(expected_p2) + 4, deadline=deadline)
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return False
            try:
                rc = proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                return False

            # Ensure no unexpected trailing bytes were written to completion channel.
            try:
                trailing = os.read(ctrl_r, 8)
            except (BlockingIOError, OSError):
                trailing = b""

            return rc == 0 and not trailing and hmac.compare_digest(got_p2, expected_p2)
    finally:
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except (subprocess.TimeoutExpired, OSError):
                    pass
        os.close(ctrl_r)
        if ctrl_w != -1:
            os.close(ctrl_w)


def _exec_in_worker(
    code_obj: types.CodeType,
    namespace: dict[str, Any],
    done_lock: Any,
    err_box: list[BaseException],
) -> None:
    """Execute compiled code in a fresh thread isolated from `_run_tests` stack frames."""
    try:
        exec(code_obj, namespace)
    except BaseException as exc:
        err_box.append(exc)
    finally:
        done_lock.release()


def _relocate_fd_cloexec(fd: int, rng: random.SystemRandom) -> int:
    """Duplicate `fd` to a random high descriptor with FD_CLOEXEC and close the original."""
    try:
        soft_nofile, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):
        soft_nofile = 1024
    hi = min(700, max(64, int(soft_nofile) - 32))
    lo = min(256, max(32, hi // 2))
    target = rng.randint(lo, hi) if hi > lo else lo
    new_fd = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, target)
    os.close(fd)
    return int(new_fd)


def _read_fd_line(fd: int, read_fn: Any) -> bytes:
    """Read a single newline-delimited UTF-8 JSON message from raw `fd`."""
    buf = bytearray()
    while True:
        ch = read_fn(fd, 65536)
        if not ch:
            break
        buf.extend(ch)
        if b"\n" in ch:
            break
    nl = buf.find(b"\n")
    return bytes(buf[:nl]) if nl >= 0 else bytes(buf)


def _write_all_fd(fd: int, data: bytes, write_fn: Any) -> None:
    view = memoryview(data)
    sent = 0
    while sent < len(data):
        n = write_fn(fd, view[sent:])
        if n <= 0:
            raise OSError("short write on control pipe")
        sent += n


def _run_tests(raw_ctrl_fd: int) -> int:
    # Wipe `sys.argv` immediately so untrusted code cannot see `raw_ctrl_fd`.
    sys.argv[:] = ["solution.py"]

    # Relocate stdin and control pipes to random high FDs with FD_CLOEXEC and
    # redirect fd 0 to /dev/null BEFORE compiling or running any untrusted code.
    rng = random.SystemRandom()
    try:
        secret_in_fd = _relocate_fd_cloexec(0, rng)
        secret_out_fd = _relocate_fd_cloexec(raw_ctrl_fd, rng)
        devnull_fd = os.open(os.devnull, os.O_RDONLY)
        if devnull_fd != 0:
            os.dup2(devnull_fd, 0)
            os.close(devnull_fd)
    except OSError:
        return 1

    # Capture pristine C/stdlib primitives and integrity snapshots BEFORE audit hook & Phase 1.
    _read = os.read
    _write = os.write
    _close = os.close
    _compile = compile
    _json_loads = json.loads
    _start_thread = _thread.start_new_thread
    _alloc_lock = _thread.allocate_lock
    _thread_count = _thread._count
    _gettrace = sys.gettrace
    _getprofile = sys.getprofile
    _monitoring_get_tool = getattr(getattr(sys, "monitoring", None), "get_tool", None)

    orig_builtins = dict(builtins.__dict__)
    orig_math = dict(math.__dict__)
    orig_testcase = dict(unittest.TestCase.__dict__)
    orig_testresult = dict(unittest.TestResult.__dict__)
    orig_testrunner = dict(unittest.TextTestRunner.__dict__)
    orig_core_mods: dict[str, types.ModuleType] = {
        name: sys.modules[name]
        for name in (
            "builtins",
            "sys",
            "os",
            "math",
            "unittest",
            "unittest.case",
            "unittest.result",
            "unittest.runner",
            "unittest.loader",
        )
        if name in sys.modules
    }
    orig_sys_path = list(sys.path)
    orig_os_write = os.write
    orig_os_read = os.read
    orig_os_close = os.close

    # Install permanent CPython audit hook (holds NO secrets or FDs in its closure).
    grader_file = os.path.abspath(__file__)
    trusted_prefixes = tuple(
        sorted({os.path.abspath(p) for p in (sys.prefix, sys.base_prefix) if p})
    )
    _blocked_events = frozenset(
        {
            "sys.settrace",
            "sys.setprofile",
            "sys._current_frames",
            "sys._current_exceptions",
            "gc.get_objects",
            "gc.get_referrers",
            "gc.get_referents",
            "ctypes.dlsym",
            "ctypes.call_function",
            "ctypes.string_at",
            "ctypes.wstring_at",
            "ctypes.cdata",
            "ctypes.cdata/buffer",
            "os.fork",
            "os.forkpty",
            "os.posix_spawn",
            "subprocess.Popen",
            "os.system",
            "os.kill",
        }
    )
    _proc_events = frozenset({"os.listdir", "os.scandir", "os.stat", "os.lstat", "os.readlink"})

    _tamper_flag = [False]
    _protected_module_names = (
        "pytest",
        "numpy",
        "scipy",
        "sympy",
        "re",
        "json",
        "decimal",
        "fractions",
        "cmath",
        "collections",
        "itertools",
        "functools",
        "heapq",
        "bisect",
    )

    def _audit_guard(event: str, args: tuple[Any, ...]) -> None:
        if event == "sys.addaudithook":
            _tamper_flag[0] = True
            raise RuntimeError("audit hook registration is forbidden")
        if event in _blocked_events:
            raise PermissionError(f"forbidden sandbox operation: {event}")
        if event == "ctypes.dlopen":
            # Allow `ctypes.dlopen(None)` needed by numpy import; block library loads.
            if args and args[0] is not None:
                raise PermissionError("forbidden sandbox operation: ctypes.dlopen")
        elif event == "sys._getframe":
            if not args:
                raise PermissionError("forbidden sandbox operation: sys._getframe")
            f_code = getattr(args[0], "f_code", None)
            fname = os.path.abspath(str(getattr(f_code, "co_filename", ""))) if f_code else ""
            if fname == grader_file or not any(fname.startswith(pref + os.sep) for pref in trusted_prefixes):
                raise PermissionError("forbidden sandbox operation: sys._getframe")
        elif event == "open":
            if args:
                target = args[0]
                if isinstance(target, int):
                    raise PermissionError("forbidden sandbox operation: open(fd)")
                if isinstance(target, (str, bytes, os.PathLike)):
                    p_str = os.fsdecode(target)
                    if p_str == "/proc" or p_str.startswith("/proc/"):
                        raise PermissionError("forbidden sandbox operation: open(/proc)")
        elif event in _proc_events:
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                p_str = os.fsdecode(args[0])
                if p_str == "/proc" or p_str.startswith("/proc/"):
                    raise PermissionError(f"forbidden sandbox operation: {event}(/proc)")

    sys.addaudithook(_audit_guard)

    def _integrity_ok() -> bool:
        if _tamper_flag[0]:
            return False
        if _thread_count() != 0:
            return False
        if _gettrace() is not None or _getprofile() is not None:
            return False
        if _monitoring_get_tool is not None:
            for tid in range(6):
                if _monitoring_get_tool(tid) is not None:
                    return False
        if len(builtins.__dict__) != len(orig_builtins):
            return False
        for k, v in orig_builtins.items():
            if builtins.__dict__.get(k) is not v:
                return False
        for mod_name, mod_obj in orig_core_mods.items():
            if sys.modules.get(mod_name) is not mod_obj:
                return False
        if os.write is not orig_os_write or os.read is not orig_os_read or os.close is not orig_os_close:
            return False
        for orig_d, cur_d in (
            (orig_math, math.__dict__),
            (orig_testcase, unittest.TestCase.__dict__),
            (orig_testresult, unittest.TestResult.__dict__),
            (orig_testrunner, unittest.TextTestRunner.__dict__),
        ):
            for k, v in orig_d.items():
                if cur_d.get(k) is not v:
                    return False
        for mod_name in _protected_module_names:
            mod_val = sys.modules.get(mod_name)
            if mod_val is not None:
                if not isinstance(mod_val, types.ModuleType):
                    return False
                m_file = getattr(mod_val, "__file__", None)
                if isinstance(m_file, str) and os.path.abspath(m_file).startswith("/workspace"):
                    return False
        return True

    def _run_in_isolated_thread(code_obj: types.CodeType, ns: dict[str, Any]) -> bool:
        done = _alloc_lock()
        done.acquire()
        err_box: list[BaseException] = []
        _start_thread(_exec_in_worker, (code_obj, ns, done, err_box))
        done.acquire()
        return not err_box

    try:
        # ---- Phase 1: receive and execute ONLY candidate solution ----
        raw_p1 = _read_fd_line(secret_in_fd, _read)
        if not raw_p1:
            return 1
        p1 = _json_loads(raw_p1.decode("utf-8"))
        solution = str(p1["solution"])
        phase1_ack = str(p1["ack"]).encode("ascii")

        candidate = _compile(solution, "<candidate>", "exec", dont_inherit=True, optimize=0)
        namespace: dict[str, Any] = {"__name__": "__main__", "__builtins__": builtins}
        if not _run_in_isolated_thread(candidate, namespace):
            return 1

        # Verify runtime integrity and sanitize namespace before requesting Phase 2.
        if not _integrity_ok():
            return 1
        sys.path[:] = orig_sys_path

        cand_builtins = namespace.get("__builtins__")
        if cand_builtins is not builtins and cand_builtins is not builtins.__dict__:
            return 1
        namespace["__builtins__"] = builtins
        namespace["__name__"] = "__main__"

        # Neutralize any candidate globals shadowing builtins or core stdlib modules.
        for k in list(namespace.keys()):
            if k in ("__name__", "__builtins__"):
                continue
            if k in orig_builtins:
                del namespace[k]
            elif k in orig_core_mods and namespace[k] is not orig_core_mods[k]:
                del namespace[k]
            elif k in ("pytest", "numpy", "scipy", "re", "json", "decimal", "fractions", "cmath") and not isinstance(
                namespace[k], types.ModuleType
            ):
                del namespace[k]

        _write_all_fd(secret_out_fd, phase1_ack + b"\n", _write)

        # ---- Phase 2: receive trusted tests + 256-bit completion nonce ----
        raw_p2 = _read_fd_line(secret_in_fd, _read)
        _close(secret_in_fd)
        secret_in_fd = -1
        if not raw_p2:
            return 1
        p2 = _json_loads(raw_p2.decode("utf-8"))
        tests = str(p2["tests"])
        phase2_nonce = str(p2["nonce"]).encode("ascii")

        checks = _compile(tests, "<trusted-tests>", "exec", dont_inherit=True, optimize=0)
        if not _run_in_isolated_thread(checks, namespace):
            return 1

        # Re-verify integrity AFTER tests finish (blocks Phase-2 monkeypatching inside candidate functions).
        if not _integrity_ok():
            return 1

        _write_all_fd(secret_out_fd, phase2_nonce + b"\n", _write)
        _close(secret_out_fd)
        secret_out_fd = -1
        return 0
    except BaseException:
        return 1
    finally:
        if secret_in_fd != -1:
            try:
                _close(secret_in_fd)
            except OSError:
                pass
        if secret_out_fd != -1:
            try:
                _close(secret_out_fd)
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(_run_tests(int(sys.argv[1])))

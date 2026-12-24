# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unprivileged Linux kernel namespace sandbox (`bwrap`) + OS resource caps for RL execution.

Zero hardcoded paths: discovers `bwrap` and Python runtime prefixes dynamically, mounts the
host OS & Python environment read-only, mounts ONLY the episode's temporary workspace as
`/workspace` (rw), unshares network/PID/IPC namespaces (`--unshare-net --unshare-pid
--unshare-ipc --die-with-parent`), and enforces `RLIMIT_AS`, `RLIMIT_CPU`, and `RLIMIT_FSIZE`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
from typing import Any

from src import runtime_config as runtime

_BWRAP_PROBE_CACHE: dict[str, bool] = {}

_OS_RO_DIRS: tuple[str, ...] = (
    "/usr",
    "/lib",
    "/lib64",
    "/lib32",
    "/bin",
    "/sbin",
    "/etc",
)


def resolve_bwrap_bin() -> str | None:
    """Locate `bwrap` dynamically via `ATSA_BWRAP_BIN` or `PATH`."""
    override = os.environ.get("ATSA_BWRAP_BIN", "").strip()
    if override:
        return override if Path(override).is_file() else None
    return shutil.which("bwrap")


def _discover_python_ro_roots(python_bin: str) -> list[str]:
    """Derive minimal read-only host prefixes required for `python_bin` & its stdlib/site-packages."""
    exe = Path(python_bin)
    roots: list[Path] = []
    for candidate in (exe, exe.resolve()):
        # Typically `<env>/bin/python` -> `<env>`
        if candidate.parent.name == "bin" and candidate.parent.parent != Path("/"):
            env_root = candidate.parent.parent
            roots.append(env_root)
            # If nested inside `<conda_base>/envs/<name>`, include `<conda_base>` for shared libs/pkgs
            if env_root.parent.name == "envs" and env_root.parent.parent != Path("/"):
                roots.append(env_root.parent.parent)
        elif candidate.parent != Path("/"):
            roots.append(candidate.parent)

    # Deduplicate and drop paths already covered by standard OS read-only binds or parent prefixes
    os_roots = {Path(d).resolve() for d in _OS_RO_DIRS if Path(d).exists()}
    unique: list[Path] = []
    for r in sorted({p.resolve() for p in roots if p.exists()}, key=lambda p: len(p.parts)):
        if r in os_roots or any(o in r.parents for o in os_roots):
            continue
        if any(prev == r or prev in r.parents for prev in unique):
            continue
        unique.append(r)
    return [str(p) for p in unique]


def _sandbox_backend_mode() -> str:
    env_mode = os.environ.get("ATSA_SANDBOX_BACKEND", "").strip().lower()
    return env_mode or runtime.SANDBOX_BACKEND


def is_bwrap_available(python_bin: str | None = None) -> bool:
    """Return True if `bwrap` kernel namespace isolation is enabled and verified functional."""
    mode = _sandbox_backend_mode()
    if mode in ("subprocess", "none", "off", "disabled"):
        return False
    bwrap = resolve_bwrap_bin()
    if not bwrap:
        if mode == "bwrap":
            raise FileNotFoundError("ATSA_SANDBOX_BACKEND=bwrap requested, but `bwrap` was not found in PATH")
        return False

    exe = python_bin or sys.executable
    cache_key = f"{bwrap}::{exe}"
    if cache_key in _BWRAP_PROBE_CACHE:
        return _BWRAP_PROBE_CACHE[cache_key]

    cmd = build_bwrap_command(
        [exe, "-I", "-B", "-c", "pass"],
        workspace_dir=Path(runtime.SHM_TMP_ROOT or "/tmp"),
        python_bin=exe,
        bwrap_bin=bwrap,
        workspace_readonly=True,
    )
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        ok = res.returncode == 0
    except (subprocess.SubprocessError, OSError):
        ok = False
    if not ok and mode == "bwrap":
        raise RuntimeError(f"ATSA_SANDBOX_BACKEND=bwrap failed health probe with {bwrap}")
    _BWRAP_PROBE_CACHE[cache_key] = ok
    return ok


def build_bwrap_command(
    inner_cmd: list[str],
    *,
    workspace_dir: Path,
    python_bin: str | None = None,
    bwrap_bin: str | None = None,
    ro_extra_paths: tuple[Path, ...] = (),
    workspace_mount: str = "/workspace",
    workspace_readonly: bool = False,
) -> list[str]:
    """Construct a Bubblewrap command mounting ONLY `workspace_dir` rw at `/workspace`."""
    bwrap = bwrap_bin or resolve_bwrap_bin()
    if not bwrap:
        raise FileNotFoundError("bwrap binary not found")
    exe = python_bin or sys.executable

    cmd: list[str] = [bwrap]
    for sys_dir in _OS_RO_DIRS:
        if os.path.exists(sys_dir):
            cmd.extend(["--ro-bind", sys_dir, sys_dir])

    for py_root in _discover_python_ro_roots(exe):
        cmd.extend(["--ro-bind", py_root, py_root])

    # Set up the private /tmp before binding trusted files from a checkout there.
    cmd.extend(["--tmpfs", "/tmp"])
    for extra in ro_extra_paths:
        p_str = str(Path(extra).resolve())
        if os.path.exists(p_str):
            cmd.extend(["--ro-bind", p_str, p_str])

    ws_resolved = str(Path(workspace_dir).resolve())
    bind_flag = "--ro-bind" if workspace_readonly else "--bind"
    cmd.extend([bind_flag, ws_resolved, workspace_mount])
    cmd.extend(
        [
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--chdir",
            workspace_mount,
            "--unshare-net",
            "--unshare-pid",
            "--unshare-ipc",
            "--new-session",
            "--die-with-parent",
            "--",
        ]
    )
    cmd.extend(inner_cmd)
    return cmd


def _make_rlimit_preexec(
    *,
    cpu_seconds: float,
    mem_mb: int,
    fsize_mb: int,
):
    """Apply hard POSIX memory, CPU, and file-size limits inside the forked child before exec."""
    cpu_cap = max(2, int(math.ceil(cpu_seconds)) + 1)
    mem_bytes = max(256, int(mem_mb)) * 1024 * 1024 if mem_mb > 0 else 0
    fsize_bytes = max(4, int(fsize_mb)) * 1024 * 1024 if fsize_mb > 0 else 0

    def _apply() -> None:
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
            new_hard = min(hard, cpu_cap) if hard != resource.RLIM_INFINITY else cpu_cap
            resource.setrlimit(resource.RLIMIT_CPU, (min(cpu_cap, new_hard), new_hard))
        except (OSError, ValueError):
            pass
        if mem_bytes > 0:
            try:
                soft, hard = resource.getrlimit(resource.RLIMIT_AS)
                new_hard = min(hard, mem_bytes) if hard != resource.RLIM_INFINITY else mem_bytes
                resource.setrlimit(resource.RLIMIT_AS, (min(mem_bytes, new_hard), new_hard))
            except (OSError, ValueError):
                pass
        if fsize_bytes > 0:
            try:
                soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
                new_hard = min(hard, fsize_bytes) if hard != resource.RLIM_INFINITY else fsize_bytes
                resource.setrlimit(resource.RLIMIT_FSIZE, (min(fsize_bytes, new_hard), new_hard))
            except (OSError, ValueError):
                pass

    return _apply


def sandboxed_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Minimal deterministic single-threaded environment safe for parallel RL sandboxes."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/workspace",
        "TMPDIR": "/tmp",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    if extra_env:
        env.update(extra_env)
    return env


def prepare_sandboxed_python_invocation(
    python_args: list[str],
    *,
    workspace_dir: Path,
    python_bin: str | None = None,
    timeout_seconds: float = 3.5,
    mem_mb: int | None = None,
    fsize_mb: int | None = None,
    ro_extra_paths: tuple[Path, ...] = (),
    workspace_readonly: bool = False,
    extra_env: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Build `(cmd, popen_kwargs)` for executing Python inside `bwrap` (with safe fallback)."""
    exe = python_bin or sys.executable
    eff_mem = runtime.SANDBOX_MEM_MB if mem_mb is None else int(mem_mb)
    eff_fsize = runtime.SANDBOX_FSIZE_MB if fsize_mb is None else int(fsize_mb)
    inner_cmd = [exe, "-I", "-B", *python_args]
    use_bwrap = is_bwrap_available(exe)

    if use_bwrap:
        cmd = build_bwrap_command(
            inner_cmd,
            workspace_dir=workspace_dir,
            python_bin=exe,
            ro_extra_paths=ro_extra_paths,
            workspace_readonly=workspace_readonly,
        )
        run_cwd: str | None = None
    else:
        cmd = inner_cmd
        run_cwd = str(workspace_dir)

    env = sandboxed_env(extra_env)
    if not use_bwrap:
        env["HOME"] = str(workspace_dir)

    popen_kwargs: dict[str, Any] = {
        "cwd": run_cwd,
        "env": env,
        "preexec_fn": _make_rlimit_preexec(
            cpu_seconds=timeout_seconds, mem_mb=eff_mem, fsize_mb=eff_fsize
        ),
    }
    return cmd, popen_kwargs


def run_sandboxed_python(
    python_args: list[str],
    *,
    workspace_dir: Path,
    python_bin: str | None = None,
    timeout_seconds: float = 3.5,
    mem_mb: int | None = None,
    fsize_mb: int | None = None,
    ro_extra_paths: tuple[Path, ...] = (),
    workspace_readonly: bool = False,
    input_text: str | None = None,
    pass_fds: tuple[int, ...] = (),
    capture_output: bool = True,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute Python inside an isolated `bwrap` kernel namespace (with safe fallback if unavailable)."""
    cmd, kwargs = prepare_sandboxed_python_invocation(
        python_args,
        workspace_dir=workspace_dir,
        python_bin=python_bin,
        timeout_seconds=timeout_seconds,
        mem_mb=mem_mb,
        fsize_mb=fsize_mb,
        ro_extra_paths=ro_extra_paths,
        workspace_readonly=workspace_readonly,
        extra_env=extra_env,
    )
    kwargs["text"] = True
    kwargs["timeout"] = float(timeout_seconds)
    if input_text is not None:
        kwargs["input"] = input_text
    else:
        kwargs["stdin"] = subprocess.DEVNULL
    if capture_output:
        kwargs["capture_output"] = True
    else:
        kwargs["stdout"] = subprocess.DEVNULL
        kwargs["stderr"] = subprocess.DEVNULL
    if pass_fds:
        kwargs["pass_fds"] = pass_fds

    return subprocess.run(cmd, **kwargs)


def run_sandboxed_shell(
    command: str,
    *,
    workspace_dir: Path,
    python_bin: str | None = None,
    timeout_seconds: float = 3.5,
    mem_mb: int | None = None,
    fsize_mb: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a shell command strictly inside an isolated `bwrap` `/workspace` namespace.

    Fails closed when `bwrap` kernel isolation is unavailable so arbitrary shell commands
    never execute directly on the host filesystem.
    """
    exe = python_bin or sys.executable
    if not is_bwrap_available(exe):
        return subprocess.CompletedProcess(
            args=["bash", "-c", command],
            returncode=126,
            stdout="",
            stderr=(
                "SandboxError: shell execution requires bwrap kernel namespace isolation; "
                "use structured workspace tools (`read_file`, `edit_file`, `run_tests`, `run_python`)."
            ),
        )
    eff_mem = runtime.SANDBOX_MEM_MB if mem_mb is None else int(mem_mb)
    eff_fsize = runtime.SANDBOX_FSIZE_MB if fsize_mb is None else int(fsize_mb)
    py_dir = str(Path(exe).resolve().parent)
    base_path = os.environ.get("PATH", "/usr/bin:/bin")
    env = sandboxed_env({"PATH": f"{py_dir}:{base_path}", "LC_ALL": "C"})
    cmd = build_bwrap_command(
        ["/bin/bash", "-c", command],
        workspace_dir=workspace_dir,
        python_bin=exe,
    )
    return subprocess.run(
        cmd,
        env=env,
        preexec_fn=_make_rlimit_preexec(
            cpu_seconds=timeout_seconds, mem_mb=eff_mem, fsize_mb=eff_fsize
        ),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=float(timeout_seconds),
    )

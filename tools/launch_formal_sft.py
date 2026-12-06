# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Externally own one finite SFT process with the existing real resource policy.

No profiler or process-tree receipts are written. One overwritten status and bounded
trainer progress/output files suffice; the supervisor never restarts training.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import resource_guard as guard  # noqa: E402

PYTHON = "/home/xkq/miniconda3/envs/train/bin/python"
CACHE_ROOT = ROOT / ".scratch/training-performance"
COMPILERS = frozenset({"gcc", "g++", "cc", "c++", "clang", "clang++", "nvcc"})


def retained_bytes() -> int:
    total = 0
    for base in (CACHE_ROOT, ROOT / ".scratch/runtime", ROOT / ".scratch/formal-math-training"):
        for folder, _directories, names in os.walk(base):
            for name in names:
                path = Path(folder) / name
                try:
                    total += path.lstat().st_size
                except FileNotFoundError:
                    continue
    return total


def environment() -> dict:
    return {
        "PYTHONPATH": str(ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
        "USE_HUB_KERNELS": "0",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "TORCHINDUCTOR_CACHE_DIR": str(CACHE_ROOT / "cache/inductor"),
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "TRITON_CACHE_DIR": str(CACHE_ROOT / "cache/triton"),
        "CUDA_CACHE_PATH": str(CACHE_ROOT / "cache/cuda"),
        "XDG_CACHE_HOME": str(CACHE_ROOT / "cache"),
        "HF_HOME": str(CACHE_ROOT / "cache/hf"),
        "TMPDIR": str(CACHE_ROOT / "tmp"),
    }


def write_status(path: Path, value: dict):
    payload = json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n"
    if len(payload.encode()) > 8192:
        raise RuntimeError("resource status exceeds its bound")
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        stream.write(payload)
    os.replace(temporary, path)


def resource_summary(policy: guard.PressureGuard) -> dict:
    return {key: value for key, value in policy.receipt().items() if key != "recent_samples"}


def supervise(arguments):
    guard.verify_membership(arguments.unit, arguments.maximum)
    process = None
    descriptor = None
    output = arguments.output / "process.log"
    status = arguments.output / "resource-status.json"
    policy = guard.PressureGuard(arguments.maximum)
    starting = guard.sample(guard.cgroup_of(), ROOT)
    if policy.observe(starting) or retained_bytes() >= guard.RETAINED_MAX_BYTES:
        raise RuntimeError("resource preflight no longer holds")
    with output.open("xb") as stream:
        process = subprocess.Popen(
            [
                PYTHON,
                "-B",
                arguments.entry,
                *arguments.training_arguments,
                "--unit",
                arguments.unit,
                "--maximum",
                str(arguments.maximum),
            ],
            stdout=stream,
            stderr=stream,
            cwd=ROOT,
            env={**os.environ, **environment()},
            start_new_session=True,
        )
        pid = process.pid
        group = guard.cgroup_of()
        descriptor = os.pidfd_open(pid)
        next_status = next_size = 0.0
        reason = None
        try:
            while process.poll() is None:
                value = guard.sample(guard.cgroup_of(), ROOT)
                reason = policy.observe(value)
                active = guard.process_tree(guard.cgroup_of())
                if sum(row["comm"] in COMPILERS for row in active) > 1:
                    reason = reason or "compiler-concurrency"
                now = time.monotonic()
                if now >= next_size:
                    if retained_bytes() >= guard.RETAINED_MAX_BYTES:
                        reason = reason or "scratch-bound"
                    next_size = now + 30
                if now >= next_status:
                    write_status(
                        status,
                        {
                            "at": datetime.now().astimezone().isoformat(),
                            "unit": arguments.unit,
                            "trainer_pid": process.pid,
                            "maximum": arguments.maximum,
                            "host_available": value["host_available"],
                            "task_memory": value["current"],
                            "task_swap": value["swap_current"],
                            "active_compilers": sum(row["comm"] in COMPILERS for row in active),
                            "status": "running",
                        },
                    )
                    next_status = now + 30
                if reason:
                    # The descriptor and unreaped child pin this exact owned process/session.
                    if guard.cgroup_of(pid) != group:
                        raise RuntimeError("owned trainer containment changed")
                    signal.pidfd_send_signal(descriptor, signal.SIGTERM)
                    select.select([descriptor], [], [], 2)
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=5)
                    break
                select.select([descriptor], [], [], guard.SAMPLE_SECONDS)
        finally:
            if process.poll() is None:
                signal.pidfd_send_signal(descriptor, signal.SIGKILL)
                process.wait(timeout=5)
            os.close(descriptor)
    final = guard.sample(guard.cgroup_of(), ROOT)
    write_status(
        status,
        {
            "at": datetime.now().astimezone().isoformat(),
            "unit": arguments.unit,
            "trainer_pid": process.pid,
            "status": "ended",
            "exit_code": process.returncode,
            "reason": reason,
            "maximum": arguments.maximum,
            "host_available": final["host_available"],
            "task_swap": final["swap_current"],
            "resource_summary": resource_summary(policy),
        },
    )
    return process.returncode if reason is None else 1


def launch(arguments):
    if not arguments.unit.startswith("tll-native-") or not arguments.unit.endswith(".service"):
        raise ValueError("launch must use the project-owned unit prefix")
    if arguments.output.exists():
        raise RuntimeError("launch output directory already exists")
    available, total = guard.host_available(), guard.host_total()
    maximum = guard.launch_maximum(available, total)
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if gpu:
        raise RuntimeError("CUDA is occupied; no unrelated process is stopped")
    disk = os.statvfs(ROOT)
    if (
        disk.f_bavail * disk.f_frsize < guard.DISK_FLOOR_BYTES
        or retained_bytes() >= guard.RETAINED_MAX_BYTES
    ):
        raise RuntimeError("disk/scratch preflight failed")
    arguments.output.mkdir(parents=True)
    argv = [
        "systemd-run",
        "--user",
        "--service-type=exec",
        "--unit=" + arguments.unit,
        "--working-directory=" + str(ROOT),
        "--property=MemoryHigh=infinity",
        "--property=MemoryMax=" + str(maximum),
        "--property=MemorySwapMax=0",
        "--property=OOMPolicy=kill",
        "--property=KillMode=control-group",
        "--property=TasksMax=512",
        "--property=Restart=no",
        "--property=StandardOutput=null",
        "--property=StandardError=append:" + str(arguments.output / "supervisor.log"),
        "/usr/bin/python3",
        "-B",
        str(Path(__file__).resolve()),
        "supervise",
        "--unit",
        arguments.unit,
        "--maximum",
        str(maximum),
        "--output",
        str(arguments.output),
        "--entry",
        arguments.entry,
        "--",
        *arguments.training_arguments,
    ]
    subprocess.run(argv, check=True, timeout=60)
    submission = {
        "unit": arguments.unit,
        "maximum": maximum,
        "host_available_at_launch": available,
        "reserve": guard.RESERVE_BYTES,
        "output": str(arguments.output),
        "entry": arguments.entry,
        "training_arguments": arguments.training_arguments,
        "no_automatic_restart": True,
    }
    with (arguments.output / "launch.json").open("x") as stream:
        json.dump(submission, stream, separators=(",", ":"))
        stream.write("\n")
    print(json.dumps(submission, sort_keys=True))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "supervise"))
    parser.add_argument("--unit", required=True)
    parser.add_argument("--maximum", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--entry", default=str(ROOT / "tools/train_formal_sft.py"))
    inputs = list(sys.argv[1:] if argv is None else argv)
    split = inputs.index("--") if "--" in inputs else len(inputs)
    training_arguments = inputs[split + 1 :] if split < len(inputs) else []
    arguments = parser.parse_args(inputs[:split])
    arguments.training_arguments = training_arguments
    if arguments.command == "supervise" and arguments.maximum is None:
        parser.error("external supervision requires the exact cgroup budget")
    return launch(arguments) if arguments.command == "launch" else supervise(arguments)


if __name__ == "__main__":
    raise SystemExit(main())

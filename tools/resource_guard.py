# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Bounded task-local resource decisions; this module never imports numerical code.

The launch budget is the real host availability minus a fixed reserve rather than a
constant cap: 5 GiB of *available* host RAM stays with the system and ordinary
programming work, and training may use the rest of what is actually free now. Host
``MemTotal`` minus that reserve is only a ceiling, because other processes already hold
part of it, so the smaller of the two decides the budget.

Memory pressure (PSI) is measured and reported as bounded diagnostic evidence only. It
never stops a healthy run and never vetoes a launch: a checkpoint that serializes
tensors while the reserve still holds is doing required work, not failing. Real safety
stays enforceable through the exact cgroup budget, the available-RAM reserve, zero task
swap, memory events, the disk and retained-scratch bounds, and the compiler, process and
output limits that ``tools.check_runner`` audits.
"""

from collections import deque
import errno
import os
from pathlib import Path
import time

GIB = 1024**3
MIB = 1024**2
CGROUP_ROOT = Path("/sys/fs/cgroup")
PARENT_GROUP = "/user.slice/user-1000.slice/user@1000.service"
SAMPLE_SECONDS = 0.25
RESERVE_BYTES = 5 * GIB
SMALL_MAXIMUM_BYTES = 4 * GIB
MINIMUM_BUDGET_BYTES = 1 * GIB
DIAGNOSTIC_PRESSURE_FRACTION = 0.10
DISK_FLOOR_BYTES = 60 * GIB
RETAINED_MAX_BYTES = 12 * GIB


def cgroup_of(pid="self"):
    lines = Path(f"/proc/{pid}/cgroup").read_text().splitlines()
    return next(line.split(":", 2)[2] for line in lines if line.startswith("0::"))


def pressure(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        label, *values = line.split()
        rows[label] = {
            key: float(value) if key.startswith("avg") else int(value)
            for key, value in (item.split("=", 1) for item in values)
        }
    return rows


def meminfo_bytes(label):
    """One ``/proc/meminfo`` size in bytes; the kernel reports these in KiB."""
    value = next(
        line.split()[1]
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith(label + ":")
    )
    return int(value) * 1024


def host_available():
    return meminfo_bytes("MemAvailable")


def host_total():
    return meminfo_bytes("MemTotal")


def launch_maximum(available=None, total=None):
    """Native launch budget: the real free memory minus the fixed 5 GiB reserve.

    ``min(MemAvailable, MemTotal) - RESERVE_BYTES``, rounded down to a whole MiB so the
    propagated cgroup control is a conventional value. Existing processes are already
    excluded because ``MemAvailable`` is an estimate of what a new workload can claim,
    not the total the machine was bought with. Insufficient availability raises instead
    of silently falling back to a smaller or older cap.
    """
    available = host_available() if available is None else available
    total = host_total() if total is None else total
    for label, value in (("available", available), ("total", total)):
        if type(value) is not int or value <= 0:
            raise RuntimeError(f"host {label} memory is unusable: {value!r}")
    budget = (min(available, total) - RESERVE_BYTES) // MIB * MIB
    if budget < MINIMUM_BUDGET_BYTES:
        raise RuntimeError(
            f"insufficient real host memory: {available} bytes available leaves {budget} "
            f"bytes after the {RESERVE_BYTES}-byte reserve"
        )
    return budget


def sample(group, root):
    folder = CGROUP_ROOT / group.lstrip("/")
    disk = os.statvfs(root)
    return {
        "monotonic": time.monotonic(),
        "cgroup": group,
        "current": int((folder / "memory.current").read_text()),
        "peak": int((folder / "memory.peak").read_text()),
        "swap_current": int((folder / "memory.swap.current").read_text()),
        "events": dict(
            (key, int(value))
            for key, value in (
                line.split() for line in (folder / "memory.events").read_text().splitlines()
            )
        ),
        "task_pressure": pressure(folder / "memory.pressure"),
        "parent_pressure": pressure(CGROUP_ROOT / PARENT_GROUP.lstrip("/") / "memory.pressure"),
        "host_pressure": pressure("/proc/pressure/memory"),
        "host_available": host_available(),
        "disk_free": disk.f_bavail * disk.f_frsize,
    }


def controls(group):
    folder = CGROUP_ROOT / group.lstrip("/")
    return {
        name: (folder / name).read_text().strip()
        for name in ("memory.high", "memory.max", "memory.swap.max", "memory.oom.group")
    }


def verify_membership(unit, maximum):
    if not unit.startswith("tll-native-") or not unit.endswith(".service"):
        raise RuntimeError("not an owned task service name")
    expected = PARENT_GROUP + "/app.slice/" + unit
    actual = cgroup_of()
    if actual != expected:
        raise RuntimeError(f"containment mismatch before heavy imports: {actual} != {expected}")
    actual_controls = controls(actual)
    if actual_controls != {
        "memory.high": "max",
        "memory.max": str(maximum),
        "memory.swap.max": "0",
        "memory.oom.group": "1",
    }:
        raise RuntimeError("effective containment controls differ: " + repr(actual_controls))
    return {
        "cgroup": actual,
        "controls": actual_controls,
        "pid": os.getpid(),
        "maximum": maximum,
        "heavy_imports_started": False,
    }


def process_tree(group):
    folder = CGROUP_ROOT / group.lstrip("/")
    pids = set()
    for entry in (folder, *folder.rglob("*")):
        if entry.is_dir():
            try:
                pids.update(int(value) for value in (entry / "cgroup.procs").read_text().split())
            except OSError as error:
                if error.errno not in (errno.ENOENT, errno.ENODEV):
                    raise
    if len(pids) > 64:
        raise RuntimeError("task process count exceeds the bounded audit size")
    rows = []
    for pid in sorted(pids):
        try:
            actual = cgroup_of(pid)
            command = (
                Path(f"/proc/{pid}/cmdline")
                .read_bytes()[:4096]
                .replace(b"\0", b" ")
                .decode(errors="replace")
            )
            name = Path(f"/proc/{pid}/comm").read_text().strip()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if actual != group and not actual.startswith(group + "/"):
            raise RuntimeError("task descendant escaped its containment")
        rows.append({"pid": pid, "comm": name, "command": command, "cgroup": actual})
    return rows


class PressureGuard:
    """Real memory safety only; stall/pressure stays bounded diagnostic evidence.

    A stop needs one of: the task exceeding its exact cgroup budget, host available RAM
    falling below the 5 GiB reserve, live task swap, growth of an audited memory event,
    or the disk floor. Sustained pressure with the reserve intact is recorded and
    summarised, never acted on -- that was the historical pressure-only stop this policy
    replaces.
    """

    def __init__(self, maximum, *, reserve=RESERVE_BYTES):
        if type(maximum) is not int or maximum <= 0:
            raise ValueError("the hard task budget must be a positive integer")
        if type(reserve) is not int or reserve < 0:
            raise ValueError("the host reserve must be a non-negative integer")
        self.maximum = maximum
        self.reserve = reserve
        self.previous = None
        self.recent = deque(maxlen=16)
        self.samples = 0
        self.pressure_alerts = 0
        self.maximum_current = self.maximum_peak = 0
        self.minimum_available = self.minimum_disk = None
        self.maximum_stall_fraction = {
            "task_pressure": 0.0,
            "parent_pressure": 0.0,
            "host_pressure": 0.0,
        }
        self.maximum_pressure_avg10 = {
            "task_pressure": 0.0,
            "parent_pressure": 0.0,
            "host_pressure": 0.0,
        }

    def thresholds(self):
        return {
            "sample_seconds": SAMPLE_SECONDS,
            "hard_max_bytes": self.maximum,
            "host_reserve_bytes": self.reserve,
            "disk_free_floor_bytes": DISK_FLOOR_BYTES,
            "retained_artifact_max_bytes": RETAINED_MAX_BYTES,
            "diagnostic_pressure_fraction": DIAGNOSTIC_PRESSURE_FRACTION,
            "diagnostic_pressure_avg10_percent": DIAGNOSTIC_PRESSURE_FRACTION * 100,
            "memory_event_increase_stop": ["oom", "oom_kill", "oom_group_kill"],
            "swap_current_stop_bytes": 0,
            "pressure_is_diagnostic_only": True,
            "bounded_recent_samples": self.recent.maxlen,
            "observed_parent_oomd": {"stall_percent": 50, "duration_seconds": 20},
        }

    def observe(self, value):
        previous = self.previous
        self.samples += 1
        self.maximum_current = max(self.maximum_current, value["current"])
        self.maximum_peak = max(self.maximum_peak, value["peak"])
        self.minimum_available = min(
            value["host_available"], self.minimum_available or value["host_available"]
        )
        self.minimum_disk = min(value["disk_free"], self.minimum_disk or value["disk_free"])
        fractions, averages = {}, {}
        for key in self.maximum_stall_fraction:
            delta = value["monotonic"] - previous["monotonic"] if previous else 0
            fractions[key] = (
                max(0, value[key]["some"]["total"] - previous[key]["some"]["total"])
                / (delta * 1e6)
                if delta > 0
                else 0.0
            )
            averages[key] = float(value[key]["some"]["avg10"])
            self.maximum_stall_fraction[key] = max(
                self.maximum_stall_fraction[key], fractions[key]
            )
            self.maximum_pressure_avg10[key] = max(self.maximum_pressure_avg10[key], averages[key])
        if any(
            fractions[key] >= DIAGNOSTIC_PRESSURE_FRACTION
            or averages[key] >= DIAGNOSTIC_PRESSURE_FRACTION * 100
            for key in fractions
        ):
            self.pressure_alerts += 1
        self.recent.append({**value, "stall_fractions": fractions})
        self.previous = value
        if value["current"] > self.maximum:
            return "task-hard-budget"
        if value["host_available"] < self.reserve:
            return "host-reserve"
        if value["disk_free"] < DISK_FLOOR_BYTES:
            return "disk-floor"
        if value["swap_current"]:
            return "task-swap"
        for event in ("oom", "oom_kill", "oom_group_kill"):
            if value["events"].get(event, 0) > (
                previous["events"].get(event, 0) if previous else 0
            ):
                return "memory-event-" + event
        return None

    def receipt(self):
        return {
            "thresholds": self.thresholds(),
            "samples": self.samples,
            "pressure_alerts": self.pressure_alerts,
            "maximum_current_bytes": self.maximum_current,
            "maximum_peak_bytes": self.maximum_peak,
            "minimum_host_available_bytes": self.minimum_available,
            "minimum_disk_free_bytes": self.minimum_disk,
            "maximum_stall_fraction": self.maximum_stall_fraction,
            "maximum_pressure_avg10": self.maximum_pressure_avg10,
            "pressure_is_diagnostic_only": True,
            "recent_samples": list(self.recent),
        }

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Read-only progress display for an already running trainer.

This module observes; it never starts, wraps, signals, moves or restarts anything. It is
given an explicitly supplied trainer PID together with that process's kernel start-time
identity and a plain trainer progress JSONL file. Each refresh reads a bounded tail of that
file (64 KiB by default), ignores an incomplete trailing line, and reports only what the
parsed rows actually contain. Missing, empty, partially written, already exited and
identity-mismatched inputs are reported as such; no progress value is ever inferred.

One optional atomic status file (8 KiB cap, replaced in place) may be written for another
reader. Nothing here creates a log, cache, service or receipt collection.
"""

import argparse
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import stat
import sys
import time

STATUS_LIMIT_BYTES = 8 * 1024
TAIL_LIMIT_BYTES = 64 * 1024
REFRESH_SECONDS = 30.0
PROC_STAT_FIELDS_BEFORE_STARTTIME = 19


def now():
    return datetime.now().astimezone().isoformat()


def process_start_time(pid):
    """Kernel start-time field of one PID, or None when the process is gone.

    Field 22 of /proc/<pid>/stat counts clock ticks since boot, so (pid, start_time) is a
    stable identity: a recycled PID gets a different value. The comm field may legally
    contain spaces and parentheses, so parsing starts after its final ')'.
    """
    if type(pid) is not int or pid <= 0:
        raise ValueError("a monitor needs a positive integer PID")
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except FileNotFoundError:
        return None
    except OSError as error:
        raise RuntimeError(f"cannot read the process identity of {pid}: {error}") from error
    tail = raw[raw.rfind(")") + 2 :].split()
    if len(tail) <= PROC_STAT_FIELDS_BEFORE_STARTTIME:
        raise RuntimeError(f"unexpected /proc/{pid}/stat layout")
    if tail[0] in ("Z", "X"):
        return None
    return tail[PROC_STAT_FIELDS_BEFORE_STARTTIME]


def identity_state(pid, expected_start_time):
    """Compare the live identity with the supplied one without ever touching the process."""
    actual = process_start_time(pid)
    if actual is None:
        return {"state": "exited", "pid": pid, "expected_start_time": expected_start_time}
    if expected_start_time is None:
        return {"state": "observed", "pid": pid, "start_time": actual}
    if actual != expected_start_time:
        return {
            "state": "identity-mismatch",
            "pid": pid,
            "expected_start_time": expected_start_time,
            "actual_start_time": actual,
        }
    return {"state": "observed", "pid": pid, "start_time": actual}


def tail_lines(path, limit_bytes=TAIL_LIMIT_BYTES):
    """Read at most ``limit_bytes`` from the end of ``path`` and split it into lines.

    Returns the complete lines, whether the window began at the file start, and the number
    of bytes actually read. A window that starts mid-file necessarily starts mid-line; that
    first fragment is dropped so a truncated JSON object can never be parsed as a row.
    """
    if type(limit_bytes) is not int or limit_bytes <= 0:
        raise ValueError("the tail window must be a positive byte count")
    source = Path(path)
    try:
        with source.open("rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise RuntimeError("the progress input must be a regular file")
            size = info.st_size
            start = max(0, size - limit_bytes)
            stream.seek(start)
            payload = stream.read(size - start)
    except FileNotFoundError:
        return {
            "lines": [],
            "from_start": False,
            "partial_trailing_line": False,
            "bytes_read": 0,
            "size": None,
            "missing": True,
        }
    except OSError as error:
        raise RuntimeError(f"cannot read the progress file: {error}") from error
    text = payload.decode("utf-8", errors="replace")
    from_start = start == 0
    partial = bool(text and not text.endswith("\n"))
    lines = text.split("\n")[:-1]
    if not from_start and lines:
        lines = lines[1:]
    return {
        "lines": lines,
        "from_start": from_start,
        "partial_trailing_line": partial,
        "bytes_read": len(payload),
        "size": size,
        "missing": False,
    }


def parse_rows(lines):
    """Parse JSON object rows, keeping order and counting the ones that do not parse."""
    rows, bad = [], 0
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(value, dict):
            rows.append(value)
        else:
            bad += 1
    return rows, bad


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return value


def progress_rate(updates, seconds):
    """Updates per second from the measured per-update durations in this window.

    Only rows that actually recorded a duration contribute, and the count must cover every
    update row so a partially instrumented window cannot inflate the rate.
    """
    if not seconds or len(seconds) != len(updates) or any(value <= 0 for value in seconds):
        return None
    total = sum(seconds)
    if total <= 0:
        return None
    return len(seconds) / total


def progress(rows, from_start, total_updates=None):
    """Latest real trainer progress, or None when no update row has been written yet."""
    updates = []
    for row in rows:
        update = row.get("update")
        if type(update) is int:
            updates.append(row)
    if not updates:
        return None
    latest = updates[-1]
    counts = latest.get("counts") if isinstance(latest.get("counts"), dict) else {}
    targets = _number(counts.get("targets"))
    sampled_targets = 0
    for row in updates:
        row_counts = row.get("counts") if isinstance(row.get("counts"), dict) else {}
        value = _number(row_counts.get("targets"))
        if value is not None:
            sampled_targets += int(value)
    seconds = [
        value for value in (_number(row.get("seconds")) for row in updates) if value is not None
    ]
    last_update = updates[-1]["update"]
    measured_seconds = sum(seconds) if seconds else None
    measured_rate = progress_rate(updates, seconds)
    eta_seconds = None
    if measured_rate and total_updates:
        remaining = total_updates - last_update
        eta_seconds = remaining / measured_rate if remaining > 0 else 0.0
    return {
        "latest_update": last_update,
        "completed_updates": last_update,
        "latest_loss_per_target": _number(latest.get("loss_per_target")),
        "learning_rate": _number(latest.get("rate")),
        "latest_health": latest.get("health"),
        "latest_supervised_targets": int(targets) if targets is not None else None,
        "sampled_updates": len(updates),
        "sampled_supervised_targets": sampled_targets,
        "sampled_supervised_targets_complete": bool(from_start),
        "sampled_measured_seconds": measured_seconds,
        "measured_updates_per_second": measured_rate,
        "total_updates": total_updates,
        "eta_seconds": eta_seconds,
        "latest_at": latest.get("at"),
        "rows_before_latest_in_window": len(updates) - 1,
    }


def snapshot(pid, expected_start_time, log_path, limit_bytes=TAIL_LIMIT_BYTES, total_updates=None):
    """One read-only observation: identity, bounded tail, parsed rows, no inference."""
    identity = identity_state(pid, expected_start_time)
    result = {"at": now(), "identity": identity, "log": str(Path(log_path))}

    def finish():
        if identity["state"] == "exited":
            result["log_state"] = result["state"]
            result["state"] = "exited"
        return result

    if identity["state"] == "identity-mismatch":
        result["state"] = "identity-mismatch"
        return result
    tail = tail_lines(log_path, limit_bytes)
    result["tail"] = {
        "bytes_read": tail["bytes_read"],
        "limit_bytes": limit_bytes,
        "from_start": tail["from_start"],
        "size": tail["size"],
        "partial_trailing_line": tail["partial_trailing_line"],
    }
    if tail["missing"]:
        result["state"] = "log-missing"
        return finish()
    if tail["size"] == 0:
        result["state"] = "empty"
        return finish()
    rows, bad = parse_rows(tail["lines"])
    result["parsed_rows"] = len(rows)
    result["unparsed_lines"] = bad
    latest = progress(rows, tail["from_start"], total_updates)
    if latest is None:
        result["state"] = "unparsed" if bad else "no-update-yet"
        return finish()
    result["state"] = "observed"
    result["progress"] = latest
    return finish()


def render(observation):
    """One bounded human-readable line, or a short reason when nothing was measured."""
    state = observation["state"]
    identity = observation["identity"]
    if state == "identity-mismatch":
        return (
            f"pid {identity['pid']} is not the observed process "
            f"(expected start {identity['expected_start_time']}, "
            f"actual {identity['actual_start_time']})"
        )
    if state == "exited" and "progress" not in observation:
        return f"pid {identity['pid']} · exited · {observation.get('log_state', 'no progress')}"
    if state == "log-missing":
        return f"pid {identity['pid']} · progress file {observation['log']} does not exist"
    if state == "empty":
        return f"pid {identity['pid']} · progress file is empty"
    if state == "unparsed":
        return f"pid {identity['pid']} · no parseable progress row in the last window"
    if state == "no-update-yet":
        return f"pid {identity['pid']} · no completed update recorded yet"
    item = observation["progress"]
    parts = [f"pid {identity['pid']}", f"update {item['latest_update']}"]
    if item["total_updates"]:
        parts.append(f"of {item['total_updates']}")
    if item["latest_supervised_targets"] is not None:
        parts.append(f"targets {item['latest_supervised_targets']}")
    if item["latest_loss_per_target"] is not None:
        parts.append(f"loss/target {item['latest_loss_per_target']:.4f}")
    if item["learning_rate"] is not None:
        parts.append(f"lr {item['learning_rate']:.3e}")
    if item["measured_updates_per_second"]:
        parts.append(f"{item['measured_updates_per_second']:.3f} updates/s")
    if item["eta_seconds"] is not None:
        parts.append(f"eta {timedelta(seconds=round(item['eta_seconds']))}")
    if item["sampled_supervised_targets_complete"]:
        parts.append(f"targets summed {item['sampled_supervised_targets']}")
    else:
        parts.append(f"targets at least {item['sampled_supervised_targets']} (window only)")
    parts.append(state)
    return " · ".join(parts)


def write_status(path, observation, limit_bytes=STATUS_LIMIT_BYTES):
    """Atomically replace one small status file; refuse to exceed the declared cap."""
    target = Path(path)
    payload = json.dumps(observation, ensure_ascii=False, allow_nan=False, sort_keys=True)
    encoded = (payload + "\n").encode("utf-8")
    if len(encoded) > limit_bytes:
        raise RuntimeError(f"status payload {len(encoded)} exceeds the {limit_bytes} byte limit")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(payload)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)
    return {"path": str(target), "bytes": len(encoded), "limit_bytes": limit_bytes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--start-time", default=None, help="kernel start-time identity of --pid")
    parser.add_argument("--log", required=True, help="plain trainer progress JSONL")
    parser.add_argument("--status", default=None, help="optional atomic status JSON path")
    parser.add_argument("--total-updates", type=int, default=None)
    parser.add_argument("--refresh", type=float, default=REFRESH_SECONDS)
    parser.add_argument("--max-bytes", type=int, default=TAIL_LIMIT_BYTES)
    parser.add_argument("--once", action="store_true", help="one observation, then exit")
    parser.add_argument("--iterations", type=int, default=None, help="bounded refreshes")
    parser.add_argument(
        "--print-interval",
        type=float,
        default=300.0,
        help="minimum seconds between lines when stdout is not a terminal",
    )
    parser.add_argument("--quiet", action="store_true")
    arguments = parser.parse_args(argv)

    if arguments.refresh <= 0 or not math.isfinite(arguments.refresh):
        raise SystemExit("--refresh must be positive and finite")
    if not 0 < arguments.max_bytes <= TAIL_LIMIT_BYTES:
        raise SystemExit("--max-bytes must be between 1 and 65536")
    if arguments.total_updates is not None and arguments.total_updates <= 0:
        raise SystemExit("--total-updates must be positive")
    if arguments.iterations is not None and arguments.iterations <= 0:
        raise SystemExit("--iterations must be positive")
    expected_start = arguments.start_time
    if expected_start is None:
        expected_start = process_start_time(arguments.pid)
    interactive = sys.stdout.isatty()
    previous_print = 0.0
    count = 0
    while True:
        observation = snapshot(
            arguments.pid,
            expected_start,
            arguments.log,
            arguments.max_bytes,
            arguments.total_updates,
        )
        if arguments.status:
            write_status(arguments.status, observation)
        message = render(observation)
        elapsed = time.monotonic() - previous_print
        if not arguments.quiet and (
            interactive
            or arguments.once
            or observation["state"] in ("exited", "identity-mismatch")
            or elapsed >= arguments.print_interval
        ):
            print(message, flush=True)
            previous_print = time.monotonic()
        if observation["state"] == "identity-mismatch":
            return 2
        if observation["identity"]["state"] == "exited":
            return 0
        count += 1
        if arguments.once or (arguments.iterations is not None and count >= arguments.iterations):
            return 0
        time.sleep(arguments.refresh)


if __name__ == "__main__":
    raise SystemExit(main())

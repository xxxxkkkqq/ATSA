# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Host checks for the read-only trainer progress display.

These tests use only a self-owned short-lived natural process and small temporary JSONL
files: no trainer, no GPU, no sandboxed program and no large log. Every temporary file lives
under the standard temporary directory and is removed in a finally block.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from tools import monitor_training as monitor


def update_row(number, *, targets=8, loss=1.5, rate=4.999999873689376e-06, seconds=2.0):
    return {
        "at": "2026-11-24T22:00:00+08:00",
        "update": number,
        "counts": {"episodes": 4, "targets": targets},
        "loss_per_target": loss,
        "loss_sum": loss * targets,
        "rate": rate,
        "health": "continue",
        "seconds": seconds,
    }


class TempDirectoryTest(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.directory = Path(self._directory.name)

    def tearDown(self):
        self._directory.cleanup()

    def write_log(self, name, rows, *, trailing=""):
        path = self.directory / name
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
            stream.write(trailing)
        return path


class IdentityTest(unittest.TestCase):
    def test_own_process_identity_is_read(self):
        start_time = monitor.process_start_time(os.getpid())
        self.assertIsNotNone(start_time)
        self.assertEqual(monitor.identity_state(os.getpid(), start_time)["state"], "observed")

    def test_missing_process_is_reported_not_invented(self):
        # PID 1 belongs to init and always exists; a huge PID does not.
        self.assertIsNone(monitor.process_start_time(2**22 + 12345))
        state = monitor.identity_state(2**22 + 12345, "1")
        self.assertEqual(state["state"], "exited")
        self.assertEqual(
            monitor.identity_state(os.getpid(), "definitely-not-this-process")["state"],
            "identity-mismatch",
        )

    def test_invalid_pid_is_refused(self):
        for value in (0, -1):
            with self.assertRaisesRegex(ValueError, "positive integer PID"):
                monitor.process_start_time(value)
        with self.assertRaisesRegex(ValueError, "positive integer PID"):
            monitor.process_start_time("123")

    def test_identity_mismatch_yields_no_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "progress.jsonl"
            log.write_text(json.dumps(update_row(7)) + "\n", encoding="utf-8")
            observation = monitor.snapshot(os.getpid(), "wrong-start-time", log)
            self.assertEqual(observation["state"], "identity-mismatch")
            self.assertNotIn("progress", observation)
            self.assertIn("not the observed process", monitor.render(observation))


class NaturalExitTest(unittest.TestCase):
    def test_a_real_self_owned_process_exit_is_observed(self):
        child = subprocess.Popen(
            [sys.executable, "-B", "-c", "import time; time.sleep(0.05)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            start_time = monitor.process_start_time(child.pid)
            self.assertIsNotNone(start_time)
            self.assertEqual(monitor.identity_state(child.pid, start_time)["state"], "observed")
            child.wait(timeout=30)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=30)
        self.assertIsNone(monitor.process_start_time(child.pid))
        self.assertEqual(monitor.identity_state(child.pid, start_time)["state"], "exited")


class TailTest(TempDirectoryTest):
    def test_partial_last_line_is_ignored(self):
        path = self.directory / "progress.jsonl"
        complete = json.dumps(update_row(9))
        path.write_text(complete + "\n" + '{"update": 10, "counts": {', encoding="utf-8")
        tail = monitor.tail_lines(path)
        self.assertEqual(tail["lines"], [complete])
        rows, bad = monitor.parse_rows(tail["lines"])
        self.assertEqual(bad, 0)
        self.assertEqual(monitor.progress(rows, tail["from_start"])["latest_update"], 9)

    def test_a_truncated_first_line_in_the_window_is_dropped(self):
        path = self.directory / "progress.jsonl"
        written = [json.dumps(update_row(number)) for number in range(1, 40)]
        path.write_text("\n".join(written) + "\n", encoding="utf-8")
        # Wide enough for several whole rows, too narrow to reach the file start.
        tail = monitor.tail_lines(path, limit_bytes=900)
        self.assertLess(tail["bytes_read"], path.stat().st_size)
        self.assertFalse(tail["from_start"])
        self.assertGreater(len(tail["lines"]), 2)
        rows, bad = monitor.parse_rows(tail["lines"])
        self.assertEqual(bad, 0)
        self.assertTrue(all(row["update"] in range(1, 40) for row in rows))
        self.assertEqual(rows[-1]["update"], 39)
        # The dropped fragment is the tail of a real row, so the first kept row is whole.
        self.assertEqual(rows[0], json.loads(tail["lines"][0]))

    def test_a_large_file_is_read_only_within_the_window(self):
        path = self.directory / "progress.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for number in range(1, 3001):
                stream.write(json.dumps(update_row(number)) + "\n")
        size = path.stat().st_size
        self.assertGreater(size, 4 * monitor.TAIL_LIMIT_BYTES)
        tail = monitor.tail_lines(path)
        self.assertLessEqual(tail["bytes_read"], monitor.TAIL_LIMIT_BYTES)
        self.assertEqual(tail["size"], size)
        rows, _bad = monitor.parse_rows(tail["lines"])
        self.assertGreater(len(rows), 0)
        self.assertLess(len(rows), 3001)

    def test_complete_json_without_newline_is_not_committed(self):
        path = self.directory / "progress.jsonl"
        path.write_text(json.dumps(update_row(8)), encoding="utf-8")
        tail = monitor.tail_lines(path)
        self.assertTrue(tail["partial_trailing_line"])
        self.assertEqual(tail["lines"], [])

    def test_missing_and_empty_logs_do_not_report_progress(self):
        missing = monitor.snapshot(
            os.getpid(), monitor.process_start_time(os.getpid()), self.directory / "absent.jsonl"
        )
        self.assertEqual(missing["state"], "log-missing")
        empty_path = self.directory / "empty.jsonl"
        empty_path.write_text("", encoding="utf-8")
        empty = monitor.snapshot(os.getpid(), monitor.process_start_time(os.getpid()), empty_path)
        self.assertEqual(empty["state"], "empty")
        self.assertNotIn("progress", empty)

    def test_header_or_validation_rows_alone_are_not_progress(self):
        path = self.write_log(
            "progress.jsonl",
            [
                {"at": "t", "header": {"command": "start"}},
                {"at": "t", "validation": {"nll": 1.8}, "completed_updates": 0},
            ],
        )
        observation = monitor.snapshot(os.getpid(), monitor.process_start_time(os.getpid()), path)
        self.assertEqual(observation["state"], "no-update-yet")
        self.assertNotIn("progress", observation)

    def test_window_limit_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "positive byte count"):
            monitor.tail_lines(self.directory / "x.jsonl", limit_bytes=0)


class ProgressTest(TempDirectoryTest):
    def test_latest_values_come_from_the_real_rows(self):
        path = self.write_log(
            "progress.jsonl",
            [update_row(1, targets=4, loss=2.0), update_row(2, targets=6, loss=1.25)],
        )
        observation = monitor.snapshot(os.getpid(), monitor.process_start_time(os.getpid()), path)
        self.assertEqual(observation["state"], "observed")
        progress = observation["progress"]
        self.assertEqual(progress["latest_update"], 2)
        self.assertEqual(progress["completed_updates"], 2)
        self.assertAlmostEqual(progress["latest_loss_per_target"], 1.25)
        self.assertEqual(progress["latest_supervised_targets"], 6)
        self.assertEqual(progress["sampled_supervised_targets"], 10)
        self.assertTrue(progress["sampled_supervised_targets_complete"])
        # two rows, 2.0 s each => 2 / 4.0 s
        self.assertAlmostEqual(progress["measured_updates_per_second"], 0.5)

    def test_no_eta_without_a_declared_total(self):
        path = self.write_log("progress.jsonl", [update_row(3), update_row(4)])
        observation = monitor.snapshot(os.getpid(), monitor.process_start_time(os.getpid()), path)
        self.assertIsNone(observation["progress"]["eta_seconds"])
        self.assertNotIn("eta", monitor.render(observation))

    def test_eta_uses_a_supplied_total_and_measured_rate(self):
        path = self.write_log("progress.jsonl", [update_row(1), update_row(2)])
        observation = monitor.snapshot(
            os.getpid(), monitor.process_start_time(os.getpid()), path, total_updates=12
        )
        # two measured updates of 2.0 s each => 0.5 updates/s, ten remaining => 20 s
        self.assertAlmostEqual(observation["progress"]["eta_seconds"], 20.0)
        self.assertIn("eta 0:00:20", monitor.render(observation))

    def test_a_window_missing_the_file_start_does_not_claim_a_total(self):
        path = self.directory / "progress.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for number in range(1, 400):
                stream.write(json.dumps(update_row(number)) + "\n")
        observation = monitor.snapshot(
            os.getpid(), monitor.process_start_time(os.getpid()), path, limit_bytes=600
        )
        self.assertFalse(observation["progress"]["sampled_supervised_targets_complete"])
        self.assertIn("at least", monitor.render(observation))


class StatusTest(TempDirectoryTest):
    def test_status_is_replaced_in_place_and_stays_small(self):
        path = self.write_log("progress.jsonl", [update_row(5)])
        status = self.directory / "status.json"
        observation = monitor.snapshot(os.getpid(), monitor.process_start_time(os.getpid()), path)
        first = monitor.write_status(status, observation)
        self.assertLessEqual(first["bytes"], monitor.STATUS_LIMIT_BYTES)
        monitor.write_status(status, observation)
        self.assertTrue(status.is_file())
        self.assertEqual([p.name for p in self.directory.glob("status*")], ["status.json"])

    def test_oversized_status_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "exceeds"):
            monitor.write_status(self.directory / "status.json", {"pad": "x" * (9 * 1024)})

    def test_status_limit_counts_the_terminating_newline(self):
        value = {"state": "observed"}
        limit = len(json.dumps(value, sort_keys=True).encode("utf-8"))
        with self.assertRaisesRegex(RuntimeError, "exceeds"):
            monitor.write_status(self.directory / "status.json", value, limit_bytes=limit)

    def test_status_limit_is_eight_kib(self):
        self.assertEqual(monitor.STATUS_LIMIT_BYTES, 8 * 1024)
        self.assertEqual(monitor.TAIL_LIMIT_BYTES, 64 * 1024)


class CliTest(TempDirectoryTest):
    ROOT = str(Path(__file__).resolve().parents[1])

    def run_monitor(self, *arguments):
        return subprocess.run(
            [sys.executable, "-B", "tools/monitor_training.py", *arguments],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=self.ROOT,
        )

    def test_once_returns_zero_and_prints_a_bounded_line(self):
        path = self.write_log("progress.jsonl", [update_row(11)])
        start_time = monitor.process_start_time(os.getpid())
        result = self.run_monitor(
            "--pid",
            str(os.getpid()),
            "--start-time",
            start_time,
            "--log",
            str(path),
            "--once",
            "--print-interval",
            "0",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("update 11", result.stdout)
        self.assertLess(len(result.stdout), 400)

    def test_identity_mismatch_exits_nonzero_without_reading_progress(self):
        path = self.write_log("progress.jsonl", [update_row(1)])
        result = self.run_monitor(
            "--pid",
            str(os.getpid()),
            "--start-time",
            "wrong",
            "--log",
            str(path),
            "--once",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("not the observed process", result.stdout)
        self.assertNotIn("update 1", result.stdout)

    def test_exited_identity_still_prints_the_last_recorded_update(self):
        path = self.write_log("progress.jsonl", [update_row(44)])
        child = subprocess.Popen([sys.executable, "-B", "-c", "pass"])
        child.wait(timeout=30)
        result = self.run_monitor(
            "--pid",
            str(child.pid),
            "--log",
            str(path),
            "--once",
            "--print-interval",
            "0",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("update 44", result.stdout)
        self.assertIn("exited", result.stdout)

    def test_dead_process_without_any_progress_returns_immediately(self):
        path = self.directory / "absent.jsonl"
        child = subprocess.Popen([sys.executable, "-B", "-c", "pass"])
        child.wait(timeout=30)
        result = self.run_monitor("--pid", str(child.pid), "--log", str(path), "--refresh", "0.01")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("exited", result.stdout)

    def test_bounded_iterations_stop_on_their_own(self):
        path = self.write_log("progress.jsonl", [update_row(2)])
        started = time.monotonic()
        result = self.run_monitor(
            "--pid",
            str(os.getpid()),
            "--start-time",
            monitor.process_start_time(os.getpid()),
            "--log",
            str(path),
            "--iterations",
            "2",
            "--refresh",
            "0.01",
            "--quiet",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(time.monotonic() - started, 30)
        self.assertEqual(result.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from tools.build_master_rl import _prompt_fingerprints, load_all_benchmark_fingerprints


class TestMasterRLFingerprints(unittest.TestCase):
    def test_loads_jsonl_and_parquet_prompt_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            benchmark_root = Path(directory)
            json_prompt = "A sufficiently detailed held-out question from JSONL."
            parquet_prompt = "A sufficiently detailed held-out problem from Parquet."
            (benchmark_root / "json.jsonl").write_text(
                json.dumps({"question": json_prompt}) + "\n",
                encoding="utf-8",
            )
            parquet_path = benchmark_root / "parquet.parquet"
            pq.write_table(pa.table({"problem": [parquet_prompt]}), parquet_path)

            fingerprints = load_all_benchmark_fingerprints(benchmark_root)

        self.assertTrue(set(_prompt_fingerprints(json_prompt)).issubset(fingerprints))
        self.assertTrue(set(_prompt_fingerprints(parquet_prompt)).issubset(fingerprints))

    def test_malformed_jsonl_fails_with_path_and_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            benchmark_root = Path(directory)
            malformed_path = benchmark_root / "broken.jsonl"
            malformed_path.write_text('{"question":\n', encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, r"broken\.jsonl at line 1"):
                load_all_benchmark_fingerprints(benchmark_root)

    def test_unreadable_parquet_fails_with_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            benchmark_root = Path(directory)
            malformed_path = benchmark_root / "broken.parquet"
            malformed_path.write_bytes(b"not parquet data")

            with self.assertRaisesRegex(RuntimeError, r"broken\.parquet"):
                load_all_benchmark_fingerprints(benchmark_root)

    def test_missing_benchmark_files_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "No JSONL or Parquet"):
                load_all_benchmark_fingerprints(Path(directory))


if __name__ == "__main__":
    unittest.main()

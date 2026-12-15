"""Host checks for fair decode comparison, complete prompts and visible mismatch reports."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import benchmark_omni_decode as benchmark


class OmniDecodeBenchmarkTest(unittest.TestCase):
    def test_length_batching_keeps_long_prompts_in_full_and_input_order_within_batch(self):
        cases = [{"case_id": str(index), "prompt_token_ids": list(range(length))}
                 for index, length in enumerate((2, 3, 20, 4, 4))]
        batches = benchmark.batch_cases(cases, batch_size=3, token_budget=8)
        self.assertEqual([[row["case_id"] for row in batch] for batch in batches], [["0", "1"], ["2"], ["3", "4"]])
        self.assertEqual(batches[1][0]["prompt_token_ids"], list(range(20)))

    def test_token_comparison_reports_first_difference_and_early_end(self):
        result = benchmark.compare_tokens([[1, 2], [3], [4, 5]], [[1, 9], [], [4, 5]], ["a", "b", "c"])
        self.assertFalse(result["tokens_match_reference"])
        self.assertEqual(result["different_cases"][0]["first_difference"], 1)
        self.assertEqual(result["different_cases"][1]["candidate_token"], None)
        with self.assertRaises(ValueError):
            benchmark.compare_tokens([[1]], [], ["a"])

    def test_cli_records_actual_recipe_without_loading_cuda(self):
        stream = io.StringIO()
        with redirect_stdout(stream):
            benchmark.main(["--prompt", "2+2?", "--max-new-tokens", "32", "--repeats", "2", "--include-streamed", "--dry-run"])
        config = json.loads(stream.getvalue())["config"]
        self.assertEqual(config["max_new_tokens"], 32)
        self.assertEqual(config["repeats"], 2)
        self.assertEqual(config["decode_cache"], "none")
        self.assertEqual(config["forward"], "OmniModalModel.forward_packed")
        self.assertEqual(config["verify_margin"], 0.0625)

    def test_cli_explicit_incremental_matrix_records_distinct_cache_and_stop_policies(self):
        args = benchmark.parse_args([
            "--prompt", "q", "--batch-sizes", "1", "4", "16", "4",
            "--include-incremental", "--forced-decode",
        ])
        config = benchmark.experiment_config(args)
        self.assertEqual(config["batch_size_limits"], [1, 4, 16])
        self.assertEqual(config["decode_cache"], "per_variant")
        self.assertIsNone(config["context_recomputed"])
        self.assertEqual([row["decode_cache"] for row in config["variants"]], ["none", "none", "incremental"])
        self.assertEqual(config["stopping_policy"], "forced full budget, EOS ignored")

    def test_request_metrics_distinguish_actual_completion_from_batch_upper_bound(self):
        cases = [{"case_id": "a", "prompt_token_ids": [1]}, {"case_id": "b", "prompt_token_ids": [1, 2]}]
        result = {"token_ids": [[5, 99], [6, 7, 8]], "total_seconds": 2.0}
        bounds = benchmark.request_metrics(cases, result, {99})
        self.assertEqual(bounds[0]["completion_seconds_upper_bound"], 2.0)
        self.assertEqual(bounds[0]["output_tokens_per_s_lower_bound"], 1.0)
        self.assertNotIn("completion_seconds", bounds[0])
        actual = benchmark.request_metrics(cases, {**result, "request_seconds": [1.0, 2.0]}, {99})
        self.assertEqual(actual[0]["completion_seconds"], 1.0)
        self.assertEqual(actual[0]["output_tokens_per_s"], 2.0)
        self.assertTrue(actual[0]["stopped"])
        self.assertFalse(actual[1]["stopped"])
        with self.assertRaises(ValueError):
            benchmark.request_metrics(cases, {**result, "request_seconds": [1.0]}, {99})

    def test_end_to_end_summary_includes_teardown_without_relabelling_inner_speed(self):
        def run(variant, inner, wall):
            return {
                "variant": variant, "total_seconds": inner, "wall_seconds": wall,
                "prefill_seconds": 0.2, "decode_seconds": inner - 0.2,
                "generated_tokens": 4, "decode_tokens": 3, "token_ids": [[1, 2, 3, 4]],
                "peak_allocated_bytes": 123, "peak_reserved_bytes": 456,
                "tokens_match_reference": True,
            }

        summary = benchmark.summarize([{
            "batch_size_limit": 1, "runs": [run("reference", 2.0, 3.0), run("incremental_cuda_graph", 1.0, 2.0)],
        }])["variants"]
        reference, graph = summary["reference"], summary["incremental_cuda_graph"]
        self.assertEqual(reference["generated_tokens_per_s"], 2.0)
        self.assertAlmostEqual(reference["end_to_end_generated_tokens_per_s"], 4 / 3)
        self.assertEqual(graph["total_seconds"], 1.0)
        self.assertEqual(graph["wall_seconds"], 2.0)
        self.assertEqual(graph["generated_tokens_per_s"], 4.0)
        self.assertEqual(graph["end_to_end_generated_tokens_per_s"], 2.0)
        self.assertEqual(graph["reference_seconds_divided_by_candidate_seconds"], 2.0)
        self.assertEqual(graph["end_to_end_speedup_over_reference"], 1.5)
        self.assertTrue(graph["speedup_valid_for_same_outputs"])

    def test_cuda_graph_variant_is_independent_and_records_measured_capture_scope(self):
        args = benchmark.parse_args(["--prompt", "q", "--include-cuda-graph"])
        config = benchmark.experiment_config(args)
        self.assertFalse(args.include_incremental)
        self.assertEqual(config["decode_cache"], "per_variant")
        self.assertIsNone(config["context_recomputed"])
        self.assertEqual([row["name"] for row in config["variants"]],
                         ["reference", "optimized", "incremental_cuda_graph"])
        self.assertEqual([row["cuda_graph"] for row in config["variants"]], [False, False, True])
        self.assertEqual(config["variants"][-1]["decode_cache"], "incremental")
        self.assertIn("first decode and total elapsed time", config["cuda_graph_setup_scope"])
        both = benchmark.parse_args(["--prompt", "q", "--include-incremental", "--include-cuda-graph"])
        self.assertEqual([row[0] for row in benchmark.benchmark_variants(both)],
                         ["reference", "optimized", "incremental", "incremental_cuda_graph"])

    def test_eval_cases_exclude_missing_problems_and_preserve_full_selected_prompts(self):
        rows = [
            {"task_id": "bad", "verifier": "math", "prompt": "Solve the following math problem step by step.\nPut your final answer in \\boxed{}."},
            {"task_id": "math", "verifier": "math", "prompt": "What is 12 + 30?"},
            {"task_id": "code", "verifier": "code_test", "prompt": "Write a function computing x multiplied by x."},
        ]
        tokenizer = SimpleNamespace(encode=lambda text, **_: list(text.encode("utf-8")))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            args = benchmark.parse_args(["--eval-tasks", str(path), "--eval-per-domain", "1"])
            cases, census = benchmark.prepare_cases(args, tokenizer)
            repeated, _ = benchmark.prepare_cases(args, tokenizer)
        self.assertEqual(cases, repeated)
        self.assertEqual([case["case_id"] for case in cases], ["math", "code"])
        self.assertEqual(census["excluded_counts"], {"instruction_only_without_problem": 1})
        self.assertEqual(cases[1]["prompt"], rows[2]["prompt"])
        self.assertEqual(bytes(cases[1]["prompt_token_ids"]).decode(), benchmark.serialize_prompt(rows[2]["prompt"]))

    def test_comparison_saves_mismatched_tokens_and_rotates_measured_order(self):
        calls = []

        def generate(_omni, prompts, **kwargs):
            calls.append((kwargs["optimize"], kwargs["dense_token_limit"]))
            self.assertFalse(kwargs["cuda_graph"])
            token = 8 if kwargs["optimize"] else 7
            return {"token_ids": [[token, 99] for _ in prompts], "total_seconds": 1.0 if kwargs["optimize"] else 2.0,
                    "prefill_seconds": 0.25, "decode_seconds": 0.75,
                    "generated_tokens": 2 * len(prompts), "decode_tokens": len(prompts),
                    "context_recomputed": True, "decode_cache": "none"}

        cuda = SimpleNamespace(empty_cache=lambda: None, synchronize=lambda _: None,
                               reset_peak_memory_stats=lambda _: None,
                               max_memory_allocated=lambda _: 123, max_memory_reserved=lambda _: 456)
        fake_torch = SimpleNamespace(device=lambda value: value, cuda=cuda)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            args = benchmark.parse_args(["--prompt", "q", "--warmup", "0", "--repeats", "2", "--output", str(path)])
            cases = [{"case_id": "q", "prompt_token_ids": [1, 2]}]
            report = {"status": "partial", "batches": []}
            with patch.dict(sys.modules, {"torch": fake_torch, "src.omni_inference": SimpleNamespace(generate_batch=generate)}), redirect_stdout(io.StringIO()):
                benchmark.run_benchmark(args, object(), cases, {99}, report)
            saved = json.loads(path.read_text())
        self.assertEqual(calls, [(False, 0), (True, 8192), (True, 8192), (False, 0)])
        self.assertEqual(saved["status"], "complete")
        self.assertFalse(saved["summary"]["all_tokens_match_reference"])
        self.assertEqual(saved["batches"][0]["runs"][1]["token_ids"], [[8, 99]])
        summary = saved["summary"]["variants"]["optimized"]
        self.assertEqual(summary["reference_seconds_divided_by_candidate_seconds"], 2.0)
        self.assertFalse(summary["speedup_valid_for_same_outputs"])

    def test_incremental_matrix_keeps_single_request_and_batch_throughputs_separate(self):
        calls = []

        def generate(_omni, prompts, **kwargs):
            calls.append({"batch": len(prompts), **kwargs})
            incremental = kwargs["decode_cache"] == "incremental"
            return {
                "token_ids": [[99, 7] for _ in prompts], "total_seconds": 0.5 if incremental else 1.0,
                "prefill_seconds": 0.1, "decode_seconds": 0.4 if incremental else 0.9,
                "generated_tokens": 2 * len(prompts), "decode_tokens": len(prompts),
                "context_recomputed": not incremental, "decode_cache": kwargs["decode_cache"],
                "request_seconds": [0.5 if incremental else 1.0 for _ in prompts],
            }

        cuda = SimpleNamespace(empty_cache=lambda: None, synchronize=lambda _: None,
                               reset_peak_memory_stats=lambda _: None,
                               max_memory_allocated=lambda _: 123, max_memory_reserved=lambda _: 456)
        fake_torch = SimpleNamespace(device=lambda value: value, cuda=cuda)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            args = benchmark.parse_args([
                "--prompt", "q", "--warmup", "0", "--repeats", "1", "--max-new-tokens", "2",
                "--batch-sizes", "1", "4", "--forced-decode", "--include-incremental", "--output", str(path),
            ])
            cases = [{"case_id": str(i), "prompt_token_ids": [1, 2]} for i in range(2)]
            report = {"status": "partial", "batches": []}
            with patch.dict(sys.modules, {"torch": fake_torch, "src.omni_inference": SimpleNamespace(generate_batch=generate)}), redirect_stdout(io.StringIO()):
                benchmark.run_benchmark(args, object(), cases, {99}, report)
            saved = json.loads(path.read_text())
        self.assertEqual(len(calls), 9)
        self.assertTrue(all(not call["stop_ids"] for call in calls))
        self.assertEqual({call["decode_cache"] for call in calls}, {"none", "incremental"})
        self.assertNotIn("variants", saved["summary"])
        single = saved["summary"]["batch_sizes"]["1"]["variants"]["incremental"]
        batch = saved["summary"]["batch_sizes"]["4"]["variants"]["incremental"]
        self.assertEqual(single["generated_tokens_per_s"], 4.0)
        self.assertEqual(batch["generated_tokens_per_s"], 8.0)
        self.assertEqual(single["mean_request_output_tokens_per_s"], 4.0)
        self.assertEqual(batch["mean_request_output_tokens_per_s"], 4.0)
        self.assertEqual(single["actual_batch_sizes"], [1])
        self.assertEqual(batch["actual_batch_sizes"], [2])
        self.assertTrue(batch["speedup_valid_for_same_outputs"])
        self.assertFalse(saved["batches"][0]["runs"][0]["per_request"][0]["stopped"])

    def test_cuda_graph_dispatch_uses_incremental_cache_and_keeps_mismatch_visible(self):
        calls = []

        def generate(_omni, prompts, **kwargs):
            calls.append((kwargs["decode_cache"], kwargs["cuda_graph"]))
            return {
                "token_ids": [[8 if kwargs["cuda_graph"] else 7] for _ in prompts],
                "total_seconds": 1.0, "prefill_seconds": 0.3, "decode_seconds": 0.7,
                "generated_tokens": len(prompts), "decode_tokens": 0,
                "request_seconds": [1.0 for _ in prompts],
                "decode_cache": kwargs["decode_cache"], "cuda_graph": kwargs["cuda_graph"],
            }

        cuda = SimpleNamespace(empty_cache=lambda: None, synchronize=lambda _: None,
                               reset_peak_memory_stats=lambda _: None,
                               max_memory_allocated=lambda _: 123, max_memory_reserved=lambda _: 456)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            args = benchmark.parse_args([
                "--prompt", "q", "--warmup", "0", "--repeats", "1", "--include-cuda-graph",
                "--output", str(path),
            ])
            cases = [{"case_id": "q", "prompt_token_ids": [1]}]
            report = {"status": "partial", "batches": []}
            with patch.dict(sys.modules, {"torch": SimpleNamespace(device=lambda value: value, cuda=cuda),
                                         "src.omni_inference": SimpleNamespace(generate_batch=generate)}), redirect_stdout(io.StringIO()):
                benchmark.run_benchmark(args, object(), cases, {99}, report)
            saved = json.loads(path.read_text())
        self.assertEqual(calls, [("none", False), ("none", False), ("incremental", True)])
        row = saved["batches"][0]["runs"][-1]
        self.assertTrue(row["cuda_graph"])
        self.assertEqual(row["decode_cache"], "incremental")
        self.assertEqual(row["different_cases"][0]["first_difference"], 0)
        self.assertFalse(saved["summary"]["variants"]["incremental_cuda_graph"]["speedup_valid_for_same_outputs"])

    def test_precision_and_verification_dispatch_and_summary_keep_reference_policy_explicit(self):
        calls = []

        def generate(_omni, prompts, **kwargs):
            calls.append(kwargs)
            incremental = kwargs["decode_cache"] == "incremental"
            result = {
                "token_ids": [[7, 99] for _ in prompts], "total_seconds": 1.0,
                "prefill_seconds": 0.3, "decode_seconds": 0.7,
                "generated_tokens": 2 * len(prompts), "decode_tokens": len(prompts),
                "request_seconds": [1.0 for _ in prompts],
                "decode_cache": kwargs["decode_cache"], "cuda_graph": kwargs["cuda_graph"],
                "logits_dtype": kwargs["logits_dtype"],
            }
            if incremental:
                result.update(verification_seconds=0.25, verification_steps=2,
                              verified_tokens=4, corrected_tokens=1)
            return result

        cuda = SimpleNamespace(empty_cache=lambda: None, synchronize=lambda _: None,
                               reset_peak_memory_stats=lambda _: None,
                               max_memory_allocated=lambda _: 123, max_memory_reserved=lambda _: 456)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            args = benchmark.parse_args([
                "--prompt", "q", "--warmup", "0", "--repeats", "2",
                "--include-incremental", "--include-cuda-graph", "--logits-dtype", "fp32",
                "--fused-norms", "--verify-greedy", "adaptive", "--verify-margin", "0.125",
                "--output", str(path),
            ])
            config = benchmark.experiment_config(args)
            cases = [{"case_id": str(index), "prompt_token_ids": [1]} for index in range(2)]
            report = {"status": "partial", "batches": []}
            with patch.dict(sys.modules, {"torch": SimpleNamespace(device=lambda value: value, cuda=cuda),
                                         "src.omni_inference": SimpleNamespace(generate_batch=generate)}), redirect_stdout(io.StringIO()):
                benchmark.run_benchmark(args, object(), cases, {99}, report)
            saved = json.loads(path.read_text())

        self.assertEqual(len(calls), 8)
        for call in calls:
            self.assertEqual(call["logits_dtype"], "fp32")
            if call["decode_cache"] == "incremental":
                self.assertTrue(call["fused_norms"])
                self.assertEqual(call["verify_greedy"], "adaptive")
                self.assertEqual(call["verify_margin"], 0.125)
            else:
                self.assertNotIn("fused_norms", call)
                self.assertNotIn("verify_greedy", call)
                self.assertNotIn("verify_margin", call)
        for variant in config["variants"]:
            incremental = variant["decode_cache"] == "incremental"
            self.assertEqual(variant["logits_dtype"], "fp32")
            self.assertEqual(variant["fused_norms"], incremental)
            self.assertEqual(variant["verify_greedy"], "adaptive" if incremental else "none")
        self.assertEqual(saved["status"], "complete")
        self.assertTrue(saved["summary"]["all_tokens_match_reference"])
        for name, summary in saved["summary"]["variants"].items():
            incremental = name.startswith("incremental")
            self.assertEqual(summary["measured_invocations"], 2)
            self.assertEqual(summary["verification_seconds"], 0.5 if incremental else 0.0)
            self.assertEqual(summary["verification_steps"], 4 if incremental else 0)
            self.assertEqual(summary["verified_tokens"], 8 if incremental else 0)
            self.assertEqual(summary["corrected_tokens"], 2 if incremental else 0)
        incremental_rows = [row for row in saved["batches"][0]["runs"]
                            if row["decode_cache"] == "incremental"]
        self.assertEqual(len(incremental_rows), 4)
        self.assertTrue(all(row["corrected_tokens"] == 1 for row in incremental_rows))

    def test_precision_and_verification_cli_rejects_invalid_recipes_before_cuda_access(self):
        invalid = (
            ["--fused-norms"],
            ["--verify-greedy", "adaptive"],
            ["--verify-greedy", "always"],
            ["--include-incremental", "--verify-margin", "-0.01"],
            ["--include-cuda-graph", "--verify-margin", "nan"],
            ["--include-cuda-graph", "--verify-margin", "inf"],
            ["--logits-dtype", "float32"],
        )
        for options in invalid:
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                benchmark.parse_args(["--prompt", "q", *options])
        args = benchmark.parse_args(["--prompt", "q", "--logits-dtype", "fp32"])
        self.assertEqual(args.logits_dtype, "fp32")
        self.assertFalse(args.include_incremental)
        self.assertFalse(args.include_cuda_graph)


if __name__ == "__main__":
    unittest.main()

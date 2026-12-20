# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Compare real greedy decoding with the reference and optimized inference paths.

Both paths use the same loaded model, complete prompts, stop IDs and generation
budget. This measures generation, never training forward/backward throughput.
Completed batches are saved as they finish; an interrupted report stays partial.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.infer_omni_modal import (  # noqa: E402
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_DONOR_DIR,
    DEFAULT_PARENT_MANIFEST,
    DEFAULT_WHISPER_DIR,
    load_model,
    serialize_prompt,
)
from src.omni_inference import DEFAULT_VERIFY_MARGIN  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt", action="append", default=[])
    inputs.add_argument("--eval-tasks", type=Path)
    parser.add_argument("--eval-per-domain", type=int, default=8)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--parent-manifest", type=Path, default=DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=DEFAULT_WHISPER_DIR)
    parser.add_argument("--sweep2-workspaces", type=int, choices=(1, 3))
    parser.add_argument("--long-context-chunking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--source-checkpoint-group", type=int, default=4)
    parser.add_argument("--sweep1-token-chunk", type=int, default=8192)
    parser.add_argument("--memory-scan-chunk", type=int, default=16384)
    parser.add_argument("--dense-token-limit", type=int, default=8192)
    parser.add_argument("--include-streamed", action="store_true", help="Also measure optimized metadata with dense execution disabled.")
    parser.add_argument("--include-incremental", action="store_true", help="Also measure incremental Source/Sweep/Memory decoding using the same weights.")
    parser.add_argument("--include-prefix-speculative", action="store_true", help="Also measure exact complete-prefix verification of incremental draft blocks.")
    parser.add_argument("--speculative-block-size", type=int, default=8, help="Draft tokens per exact complete-prefix verification block.")
    parser.add_argument("--include-cuda-graph", action="store_true", help="Also measure greedy incremental CUDA-graph decoding, including per-generation capture/setup time.")
    parser.add_argument("--logits-dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--fused-norms", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--verify-greedy", choices=("none", "adaptive", "always"), default="none")
    parser.add_argument("--verify-margin", type=float, default=DEFAULT_VERIFY_MARGIN)
    parser.add_argument("--reference-backend", choices=("original", "shared_archive"), default="shared_archive")
    parser.add_argument("--packed-kv-projection", action=argparse.BooleanOptionalAction, default=True,
                        help="Pack the five incremental Sweep K/V projections into one batched GEMM.")
    batching = parser.add_mutually_exclusive_group()
    batching.add_argument("--batch-size", type=int, default=4)
    batching.add_argument("--batch-sizes", type=int, nargs="+", help="Measure each batch-size limit independently on the same prompts, e.g. 1 4 16.")
    parser.add_argument("--max-batch-tokens", type=int, default=8192, help="Prompt packing budget; a longer individual prompt is retained in full.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--forced-decode", action="store_true", help="Ignore EOS and generate the complete token budget; measures fixed-length execution, not normal EOS stopping.")
    parser.add_argument("--warmup", type=int, default=1, help="Untimed generations before each measured invocation.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--system")
    parser.add_argument("--raw-prompt", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("/tmp/omni-decode-benchmark.json"))
    parser.add_argument("--unit")
    parser.add_argument("--maximum", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if any(getattr(args, field) < 1 for field in (
        "eval_per_domain", "source_checkpoint_group", "sweep1_token_chunk", "memory_scan_chunk",
        "batch_size", "max_batch_tokens", "max_new_tokens", "repeats",
    )):
        parser.error("batch, chunk, generation, task and repeat counts must be positive")
    if args.warmup < 0 or args.dense_token_limit < 0:
        parser.error("warmup and dense token limit must be nonnegative")
    if not math.isfinite(args.verify_margin) or args.verify_margin < 0:
        parser.error("verify margin must be finite and nonnegative")
    if (args.fused_norms or args.verify_greedy != "none") and not (args.include_incremental or args.include_cuda_graph):
        parser.error("fused norms and greedy verification require an incremental variant")
    if args.speculative_block_size < 1:
        parser.error("speculative block size must be positive")
    if args.batch_sizes is not None:
        if any(size < 1 for size in args.batch_sizes):
            parser.error("batch sizes must be positive")
        args.batch_sizes = list(dict.fromkeys(args.batch_sizes))
    if (args.unit is None) != (args.maximum is None) or (args.maximum is not None and args.maximum <= 0):
        parser.error("--unit and a positive --maximum must be supplied together")
    if any(not text.strip() for text in args.prompt):
        parser.error("prompts must not be blank")
    return args


def experiment_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "forward": "OmniModalModel.forward_packed",
        "temperature": 0.0,
        "top_p": 1.0,
        "cuda_only": True,
        "dtype": "bfloat16",
        "context_recomputed": None if args.include_incremental or args.include_cuda_graph else True,
        "decode_cache": "per_variant" if args.include_incremental or args.include_cuda_graph else "none",
        "variants": [
            {"name": name, "optimize": optimize, "dense_token_limit": dense_limit,
             "decode_cache": cache, "cuda_graph": graph, "logits_dtype": args.logits_dtype,
             "fused_norms": args.fused_norms if cache == "incremental" else False,
             "verify_greedy": args.verify_greedy if cache == "incremental" else "none",
             "reference_backend": args.reference_backend if cache == "incremental" and args.verify_greedy != "none" else None,
             "packed_kv_projection": args.packed_kv_projection if cache == "incremental" else False}
            for name, optimize, dense_limit, cache, graph in benchmark_variants(args)
        ],
        "batch_size_limits": args.batch_sizes or [args.batch_size],
        "stopping_policy": "forced full budget, EOS ignored" if args.forced_decode else "normal EOS or token budget",
        "timing_scope": "Inner total_seconds measures same-prompt generation. Outer wall_seconds measures the synchronized generate_batch call, including cache/graph teardown; both exclude model loading, tokenization and benchmark warmup.",
        "decode_timing_scope": "decode_seconds sums next-token model/head/sampling intervals after prefill. Per-step Python bookkeeping and cache-selection CPU work can fall outside these intervals; this is not end-to-end request latency.",
        "end_to_end_speedup_scope": "Reference wall_seconds divided by candidate wall_seconds on the same prompts and budget. Legacy reference_seconds_divided_by_candidate_seconds continues to use inner total_seconds.",
        "batching": "Ascending prompt token length, task ID tie-break; never truncate prompts.",
        "warmup_scope": "Per measured invocation, after emptying unused CUDA allocator cache.",
        "cuda_graph_setup_scope": "Each generation creates a new cache; graph warmup/capture are included in its first decode and total elapsed time.",
    }


def benchmark_variants(args: argparse.Namespace) -> list[tuple[str, bool, int, str, bool]]:
    variants = [("reference", False, 0, "none", False),
                ("optimized", True, args.dense_token_limit, "none", False)]
    if args.include_streamed and args.dense_token_limit:
        variants.append(("optimized_streamed", True, 0, "none", False))
    if args.include_incremental:
        variants.append(("incremental", True, args.dense_token_limit, "incremental", False))
    if args.include_prefix_speculative:
        variants.append(("prefix_speculative", True, args.dense_token_limit, "prefix_speculative", False))
    if args.include_cuda_graph:
        variants.append(("incremental_cuda_graph", True, args.dense_token_limit, "incremental", True))
    return variants


def prepare_cases(args: argparse.Namespace, tokenizer: Any) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    census = None
    if args.eval_tasks is not None:
        raw_tasks = [
            json.loads(line)
            for line in Path(args.eval_tasks).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        def has_problem_statement(prompt: str) -> bool:
            normalized = " ".join(prompt.split()).lower()
            generic = (
                "solve the following math problem step by step",
                "put your final answer in \\boxed{}",
            )
            return bool(normalized) and not any(marker in normalized for marker in generic)

        selected_tasks = [task for task in raw_tasks if has_problem_statement(str(task.get("prompt") or ""))]
        excluded = len(raw_tasks) - len(selected_tasks)
        tasks = selected_tasks[: max(1, int(args.eval_per_domain) * 4)]
        census = {
            "total": len(raw_tasks),
            "selected": len(tasks),
            "excluded_counts": {"instruction_only_without_problem": excluded} if excluded else {},
        }
        cases = [
            {
                "case_id": str(task.get("task_id", idx)),
                "verifier": task.get("verifier", task.get("verifier_type", "unknown")),
                "prompt": task["prompt"],
            }
            for idx, task in enumerate(tasks)
        ]
    else:
        cases = [{"case_id": f"prompt-{index:04d}", "prompt": text} for index, text in enumerate(args.prompt)]
    for case in cases:
        text = case["prompt"] if args.raw_prompt else serialize_prompt(case["prompt"], args.system)
        case["prompt_token_ids"] = tokenizer.encode(text, add_special_tokens=False)
        if not case["prompt_token_ids"]:
            raise ValueError(f"prompt tokenization produced no tokens: {case['case_id']}")
        case["prompt_tokens"] = len(case["prompt_token_ids"])
    return sorted(cases, key=lambda case: (case["prompt_tokens"], case["case_id"])), census


def batch_cases(cases: list[dict[str, Any]], batch_size: int, token_budget: int) -> list[list[dict[str, Any]]]:
    batches, current, tokens = [], [], 0
    for case in cases:
        length = len(case["prompt_token_ids"])
        if current and (len(current) >= batch_size or tokens + length > token_budget):
            batches.append(current)
            current, tokens = [], 0
        current.append(case)
        tokens += length
    if current:
        batches.append(current)
    return batches


def compare_tokens(reference: list[list[int]], candidate: list[list[int]], case_ids: list[str]) -> dict[str, Any]:
    differences = []
    if len(reference) != len(case_ids) or len(candidate) != len(case_ids):
        raise ValueError("generation output count differs from prompt count")
    for case_id, expected, actual in zip(case_ids, reference, candidate, strict=True):
        if expected == actual:
            continue
        first = next((index for index, pair in enumerate(zip(expected, actual)) if pair[0] != pair[1]), min(len(expected), len(actual)))
        differences.append({
            "case_id": case_id, "first_difference": first,
            "reference_token": expected[first] if first < len(expected) else None,
            "candidate_token": actual[first] if first < len(actual) else None,
            "reference_tokens": len(expected), "candidate_tokens": len(actual),
        })
    return {"tokens_match_reference": not differences, "different_cases": differences}


def write_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def request_metrics(cases: list[dict[str, Any]], result: dict[str, Any], stop_ids: set[int]) -> list[dict[str, Any]]:
    """Report actual request completions when available, otherwise explicit bounds.

    Batch elapsed time bounds each individual completion latency from above. The
    corresponding per-request rate is a conservative lower bound, not a claim
    that aggregate batch throughput is one response's decode speed.
    """
    rows = []
    request_seconds = result.get("request_seconds")
    if request_seconds is not None and len(request_seconds) != len(cases):
        raise ValueError("request timing count differs from prompt count")
    for index, (case, tokens) in enumerate(zip(cases, result["token_ids"], strict=True)):
        row = {
            "case_id": case["case_id"], "prompt_tokens": len(case["prompt_token_ids"]),
            "generated_tokens": len(tokens), "stopped": bool(tokens and tokens[-1] in stop_ids),
            "completion_seconds_upper_bound": result["total_seconds"],
            "output_tokens_per_s_lower_bound": len(tokens) / result["total_seconds"] if result["total_seconds"] else None,
        }
        if request_seconds is not None:
            seconds = request_seconds[index]
            row.update({"completion_seconds": seconds,
                        "output_tokens_per_s": len(tokens) / seconds if seconds else None})
        rows.append(row)
    return rows


def _summarize_variants(batches: list[dict[str, Any]]) -> dict[str, Any]:
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for batch in batches:
        for run in batch["runs"]:
            by_variant.setdefault(run["variant"], []).append(run)
    summaries = {}
    for variant, runs in by_variant.items():
        total = sum(run["total_seconds"] for run in runs)
        wall = sum(run["wall_seconds"] for run in runs)
        decode = sum(run["decode_seconds"] for run in runs)
        requests = [request for run in runs for request in run.get("per_request", [])]
        exact = [request for request in requests if "completion_seconds" in request]
        summaries[variant] = {
            "measured_invocations": len(runs),
            "total_seconds": total,
            "wall_seconds": wall,
            "prefill_seconds": sum(run["prefill_seconds"] for run in runs),
            "decode_seconds": decode,
            "verification_seconds": sum(run.get("verification_seconds", 0.0) for run in runs),
            "verification_steps": sum(run.get("verification_steps", 0) for run in runs),
            "verified_tokens": sum(run.get("verified_tokens", 0) for run in runs),
            "corrected_tokens": sum(run.get("corrected_tokens", 0) for run in runs),
            "generated_tokens": sum(run["generated_tokens"] for run in runs),
            "generated_tokens_per_s": sum(run["generated_tokens"] for run in runs) / total if total else None,
            "end_to_end_generated_tokens_per_s": sum(run["generated_tokens"] for run in runs) / wall if wall else None,
            "decode_tokens_per_s": sum(run["decode_tokens"] for run in runs) / decode if decode else None,
            "peak_allocated_bytes": max(run["peak_allocated_bytes"] for run in runs),
            "peak_reserved_bytes": max(run["peak_reserved_bytes"] for run in runs),
            "tokens_match_reference": all(run["tokens_match_reference"] for run in runs),
            "measured_requests": len(requests),
            "actual_batch_sizes": sorted({len(run["token_ids"]) for run in runs}),
            "mean_request_completion_seconds_upper_bound": sum(request["completion_seconds_upper_bound"] for request in requests) / len(requests) if requests else None,
            "mean_request_output_tokens_per_s_lower_bound": sum(request["output_tokens_per_s_lower_bound"] or 0.0 for request in requests) / len(requests) if requests else None,
            "mean_request_completion_seconds": sum(request["completion_seconds"] for request in exact) / len(exact) if exact else None,
            "mean_request_output_tokens_per_s": sum(request["output_tokens_per_s"] or 0.0 for request in exact) / len(exact) if exact else None,
        }
    reference = summaries.get("reference")
    for variant, summary in summaries.items():
        if variant != "reference" and reference is not None:
            summary["reference_seconds_divided_by_candidate_seconds"] = reference["total_seconds"] / summary["total_seconds"] if summary["total_seconds"] else None
            summary["end_to_end_speedup_over_reference"] = reference["wall_seconds"] / summary["wall_seconds"] if summary["wall_seconds"] else None
            summary["speedup_valid_for_same_outputs"] = summary["tokens_match_reference"]
    return {"variants": summaries, "all_tokens_match_reference": all(summary["tokens_match_reference"] for summary in summaries.values())}


def summarize(batches: list[dict[str, Any]]) -> dict[str, Any]:
    by_size: dict[int, list[dict[str, Any]]] = {}
    for batch in batches:
        by_size.setdefault(batch["batch_size_limit"], []).append(batch)
    summaries = {str(size): _summarize_variants(rows) for size, rows in by_size.items()}
    payload: dict[str, Any] = {
        "batch_sizes": summaries,
        "all_tokens_match_reference": all(row["all_tokens_match_reference"] for row in summaries.values()),
    }
    if len(summaries) == 1:
        # Keep existing single-batch-size readers working; never combine rates
        # from batch 1 and batch 16 into an apparently comparable speed figure.
        payload["variants"] = next(iter(summaries.values()))["variants"]
    return payload


def run_benchmark(args: argparse.Namespace, omni: Any, cases: list[dict[str, Any]], stop_ids: set[int], report: dict[str, Any]) -> dict[str, Any]:
    import torch
    from src.omni_inference import generate_batch

    device = torch.device("cuda:0")
    variants = benchmark_variants(args)
    effective_stop_ids = set() if args.forced_decode else stop_ids
    work = [(size, batch) for size in (args.batch_sizes or [args.batch_size])
            for batch in batch_cases(cases, size, args.max_batch_tokens)]
    for batch_index, (size_limit, cases_in_batch) in enumerate(work):
        prompts = [case["prompt_token_ids"] for case in cases_in_batch]
        case_ids = [case["case_id"] for case in cases_in_batch]
        batch_report = {"batch": batch_index, "batch_size_limit": size_limit,
                        "case_ids": case_ids, "prompt_tokens": sum(map(len, prompts)), "runs": []}
        for repeat in range(args.repeats):
            shift = (batch_index + repeat) % len(variants)
            order = variants[shift:] + variants[:shift]
            measured = {}
            for variant, optimize, dense_limit, cache, graph in order:
                kwargs = dict(max_new_tokens=args.max_new_tokens, stop_ids=effective_stop_ids, temperature=0.0,
                              top_p=1.0, device=device, optimize=optimize, dense_token_limit=dense_limit,
                              decode_cache=cache, cuda_graph=graph,
                              packed_kv_projection=args.packed_kv_projection)
                if cache == "prefix_speculative":
                    from src.omni_inference import generate_prefix_speculative

                    speculative = lambda: generate_prefix_speculative(
                        omni, prompts, max_new_tokens=args.max_new_tokens,
                        stop_ids=effective_stop_ids, block_size=args.speculative_block_size,
                        device=device, reference_backend=args.reference_backend,
                        logits_dtype=args.logits_dtype,
                    )
                else:
                    speculative = None
                if args.logits_dtype != "bf16":
                    kwargs["logits_dtype"] = args.logits_dtype
                if cache == "incremental":
                    if args.fused_norms:
                        kwargs["fused_norms"] = True
                    if args.verify_greedy != "none":
                        kwargs.update(verify_greedy=args.verify_greedy, verify_margin=args.verify_margin,
                                      reference_backend=args.reference_backend)
                torch.cuda.empty_cache()
                for _ in range(args.warmup):
                    (speculative() if speculative is not None else generate_batch(omni, prompts, **kwargs))
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                started = time.perf_counter()
                result = speculative() if speculative is not None else generate_batch(omni, prompts, **kwargs)
                torch.cuda.synchronize(device)
                measured[variant] = {
                    **result, "variant": variant, "repeat": repeat,
                    "wall_seconds": time.perf_counter() - started,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                    "per_request": request_metrics(cases_in_batch, result, effective_stop_ids),
                    "stopping_policy": "forced_full_budget" if args.forced_decode else "eos_or_budget",
                }
            expected = measured["reference"]["token_ids"]
            for variant, _, _, _, _ in variants:
                row = measured[variant]
                row.update(compare_tokens(expected, row["token_ids"], case_ids))
                batch_report["runs"].append(row)
                print(json.dumps({"event": "decode_benchmark", "batch": batch_index, "batch_size_limit": size_limit, "variant": variant,
                                  "repeat": repeat, "seconds": row["total_seconds"], "wall_seconds": row["wall_seconds"],
                                  "tokens_match_reference": row["tokens_match_reference"]}), flush=True)
        report["batches"].append(batch_report)
        report["summary"] = summarize(report["batches"])
        write_report(args.output, report)
    report["status"] = "complete"
    write_report(args.output, report)
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = {"at": datetime.now().astimezone().isoformat(), "config": experiment_config(args), "status": "partial", "batches": []}
    if args.dry_run:
        print(json.dumps({"dry_run": True, **report}, ensure_ascii=False))
        return 0
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoTokenizer
    from src.phase_trainer_common import resolve_chat_stop_ids

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(str(args.donor_dir), trust_remote_code=True, local_files_only=True)
    cases, census = prepare_cases(args, tokenizer)
    stop_ids, _ = resolve_chat_stop_ids(tokenizer)
    report.update({"cases": cases, "eval_prompt_census": census, "stop_ids": sorted(stop_ids),
                   "effective_stop_ids": [] if args.forced_decode else sorted(stop_ids)})
    omni = load_model(args)
    report["config"].update({"sweep2_workspaces": omni.engine.sweep2_workspaces,
                             "torch_version": str(torch.__version__), "gpu": torch.cuda.get_device_name(0)})
    write_report(args.output, report)
    result = run_benchmark(args, omni, cases, stop_ids, report)
    print(json.dumps({"output": str(args.output), "status": result["status"], **result["summary"]}, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

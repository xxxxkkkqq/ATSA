# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Parameter grouping, telemetry, held-out dev, and RLVR generation harness for MoE upcycling."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import random
import re
import time
from typing import Any



def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_progress(path: Path, **row: Any) -> None:
    payload = {"at": datetime.now().astimezone().isoformat(), **row}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False), flush=True)


@contextmanager
def preserve_rng():
    import torch

    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all()
    python = random.getstate()
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state_all(cuda)
        random.setstate(python)


def build_moe_parameter_groups(omni: Any, lr: float, weight_decay: float) -> list[dict[str, Any]]:
    ordinary, workspace, moe_expert, moe_router = [], [], [], []
    for name, parameter in omni.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("engine.sweep2_moe."):
            if name.endswith(("gate_up_proj", "down_proj")):
                moe_expert.append(parameter)
            else:
                moe_router.append(parameter)
        elif name.startswith(("engine.core.controller.", "engine.memory.")):
            workspace.append(parameter)
        else:
            ordinary.append(parameter)
    if not ordinary or not workspace:
        raise ValueError("model must contain trainable shared and Controller/Memory parameters")
    if not moe_expert or not moe_router:
        raise ValueError("MoE upcycling requires trainable expert and router parameters")
    return [
        {"params": ordinary, "lr": lr, "weight_decay": weight_decay, "role": "ordinary"},
        {"params": workspace, "lr": lr, "weight_decay": weight_decay, "role": "workspace"},
        {"params": moe_expert, "lr": lr, "weight_decay": weight_decay, "role": "moe_expert"},
        {"params": moe_router, "lr": lr, "weight_decay": 0.0, "role": "moe_router"},
    ]


def set_learning_rates(optimizer: Any, base_lr: float, ctrl_lr: float, moe_lr: float) -> None:
    for group in optimizer.param_groups:
        role = group["role"]
        if role == "workspace":
            value = ctrl_lr
        elif role in ("moe_expert", "moe_router"):
            value = moe_lr
        else:
            value = base_lr
        entry = group["lr"]
        if hasattr(entry, "fill_"):
            entry.fill_(value)
        else:
            group["lr"] = value


def latest_checkpoint(root: Path) -> tuple[int, Path] | None:
    candidates = []
    if root.is_dir():
        for child in root.iterdir():
            if not child.is_dir() or not child.name.startswith("step-"):
                continue
            manifest = child / "manifest.json"
            if manifest.is_file() and (child / "training_state.safetensors").is_file():
                cursor = json.loads(manifest.read_text(encoding="utf-8"))["cursor"]
                candidates.append((int(cursor["step"]), child))
    return max(candidates, key=lambda item: item[0]) if candidates else None


def dev_batches(dataset: Any, device: Any, maximum: int, seed: int):
    original = dataset.shards
    order = list(original)
    random.Random(seed).shuffle(order)
    dataset.rng.seed(seed)
    try:
        for index in range(maximum):
            shard = order[index % len(order)]
            dataset.shards = [shard]
            iterator = dataset.iter_batches(device, shuffle=True, infinite=False, prefetch=0, decode_workers=1)
            try:
                batch = next(iterator, None)
                if batch is not None:
                    batch["validation_shard_id"] = int(shard["shard_id"])
                    yield batch
            finally:
                iterator.close()
    finally:
        dataset.shards = original


def process_resources(device: Any) -> dict[str, Any]:
    import torch

    status = Path("/proc/self/status").read_text()
    fields = {line.split(":", 1)[0]: line.split(":", 1)[1].strip() for line in status.splitlines() if ":" in line}
    meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
    avail_kib = 0
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            avail_kib = int(line.split()[1])
            break
    return {
        "host_available_bytes": avail_kib * 1024,
        "process_rss_kib": int(fields.get("VmRSS", "0 kB").split()[0]),
        "process_swap_kib": int(fields.get("VmSwap", "0 kB").split()[0]),
        "gpu_allocated_bytes": torch.cuda.memory_allocated(device),
        "gpu_reserved_bytes": torch.cuda.memory_reserved(device),
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
    }


def gate_metrics(omni: Any) -> dict[str, Any]:
    ctrl = omni.engine.core.controller
    out: dict[str, Any] = {
        "terminal_gate": float(ctrl.terminal_gate_logit.float().sigmoid().item()),
        "goal_gate_bias_sigmoid": float(ctrl.goal_gate_bias.float().sigmoid().item()),
        "memory_gate_bias_sigmoid": float(omni.engine.memory.gate_bias.float().sigmoid().item()),
        "sweep2_moe_enabled": bool(omni.engine.sweep2_moe is not None and omni.engine.enable_sweep2_moe),
    }
    if omni.engine.sweep2_moe is not None:
        out.update(omni.engine.sweep2_moe.telemetry())
    return out


def evaluate_stage_dev(
    omni: Any,
    dev_dataset: Any,
    *,
    max_val_batches: int,
    seed: int,
    device: Any,
) -> dict[str, Any]:
    from src.omni_inference import inference_context
    from src.phase_trainer_common import compute_phase12_loss

    omni.eval()
    total_loss, total_targets, total_correct = 0.0, 0, 0
    shard_ids: list[int] = []
    started = time.monotonic()
    with inference_context(omni):
        for batch in dev_batches(dev_dataset, device, max_val_batches, seed):
            loss, count, correct = compute_phase12_loss(omni, batch, device)
            total_loss += float(loss.item()) * count
            total_targets += count
            total_correct += int(correct)
            shard_ids.append(int(batch["validation_shard_id"]))
    if total_targets == 0:
        raise ValueError("held-out dev produced no supervised targets")
    return {
        "dev_loss": total_loss / total_targets,
        "dev_acc": total_correct / total_targets,
        "dev_targets": total_targets,
        "dev_seconds": time.monotonic() - started,
        "dev_shard_ids": shard_ids,
    }


def prompt_problem_body(prompt: str) -> str:
    text = prompt.strip()
    text = re.sub(
        r"^\s*Solve (?:the following|this) (?:math(?:ematics)? )?problem(?: step by step)?[.!:]?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s*Put your final answer in \\boxed\{\}[.!]?\s*$", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\s*Write a complete, self-contained Python function satisfying the specification\.\s*"
        r"Output the implementation enclosed in a single ```python\s*``` code block\.[\s]*$",
        "",
        text,
        flags=re.IGNORECASE,
    )
    if re.fullmatch(
        r"You are (?:a helpful assistant|an expert (?:math assistant|in mathematics))[.!]?",
        text,
        flags=re.IGNORECASE,
    ):
        return ""
    return text.strip()


def inspect_eval_tasks(path: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {"math": [], "code_test": []}
    report: dict[str, Any] = {
        "input_path": str(path),
        "total_rows": 0,
        "domains": {
            name: {"total": 0, "with_media": 0, "text_only": 0, "usable_unique_prompts": 0}
            for name in buckets
        },
        "sources": {},
        "excluded": [],
        "scope": "prompt completeness/template/duplicate screening",
    }
    seen: dict[tuple[str, str], str] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            report["total_rows"] += 1
            domain = row.get("verifier")
            if domain not in buckets:
                continue
            source = str(row.get("source_id") or "unknown")
            source_key = f"{domain}:{source}"
            counts = report["sources"].setdefault(
                source_key, {"total": 0, "text_only": 0, "usable_unique_prompts": 0}
            )
            counts["total"] += 1
            report["domains"][domain]["total"] += 1
            if row.get("media_refs"):
                report["domains"][domain]["with_media"] += 1
                continue
            counts["text_only"] += 1
            report["domains"][domain]["text_only"] += 1
            prompt = str(row.get("prompt") or "")
            body = prompt_problem_body(prompt)
            normalized = re.sub(r"\s+", " ", body).strip()
            reason = ""
            if not prompt.strip():
                reason = "blank_prompt"
            elif not body:
                reason = "instruction_only_without_problem"
            elif (domain, normalized) in seen:
                reason = "duplicate_problem_body"
            if reason:
                report["excluded"].append(
                    {
                        "task_id": str(row.get("task_id") or ""),
                        "source_id": source,
                        "verifier": domain,
                        "reason": reason,
                        "prompt": prompt,
                        "same_problem_as": seen.get((domain, normalized)),
                    }
                )
                continue
            seen[domain, normalized] = str(row["task_id"])
            buckets[domain].append(row)
            counts["usable_unique_prompts"] += 1
            report["domains"][domain]["usable_unique_prompts"] += 1
    report["excluded_counts"] = {
        reason: sum(row["reason"] == reason for row in report["excluded"])
        for reason in sorted({row["reason"] for row in report["excluded"]})
    }
    return buckets, report


def select_eval_tasks(
    path: Path, count: int, seed: int, *, report_path: Path | None = None
) -> list[dict[str, Any]]:
    buckets, report = inspect_eval_tasks(path)
    if report_path is not None:
        write_json(report_path, report)
    result = []
    for index, (name, rows) in enumerate(buckets.items()):
        if len(rows) < count:
            raise ValueError(
                f"held-out {name} has {len(rows)} usable unique text-only prompts, fewer than requested {count}"
            )
        random.Random(seed + index).shuffle(rows)
        result.extend(rows[:count])
    return result


def validate_eval_tasks(tasks: list[dict[str, Any]], count: int) -> None:
    ids = [str(task.get("task_id") or "") for task in tasks]
    if (
        len(tasks) != 2 * count
        or any(not task_id for task_id in ids)
        or len(ids) != len(set(ids))
        or any(task.get("media_refs") for task in tasks)
        or any(sum(task.get("verifier") == domain for task in tasks) != count for domain in ("math", "code_test"))
    ):
        raise ValueError("saved evaluation must contain the requested number of unique text-only tasks per domain")
    bodies = [
        (task["verifier"], re.sub(r"\s+", " ", prompt_problem_body(str(task.get("prompt") or ""))))
        for task in tasks
    ]
    if any(not body.strip() for _, body in bodies) or len(bodies) != len(set(bodies)):
        raise ValueError("saved evaluation contains missing problem statements or repeated problems")


def prepare_curriculum_eval_tasks(
    args: argparse.Namespace,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    if args.eval_per_domain == 0:
        return []
    task_path = args.output_root / "eval-tasks.jsonl"
    census_path = args.output_root / "eval-prompt-census.json"
    if task_path.is_file():
        tasks = [json.loads(line) for line in task_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        validate_eval_tasks(tasks, args.eval_per_domain)
        return tasks
    tasks = select_eval_tasks(args.eval_tasks, args.eval_per_domain, args.seed, report_path=census_path)
    validate_eval_tasks(tasks, args.eval_per_domain)
    tasks.sort(
        key=lambda task: (
            len(
                tokenizer.encode(
                    f"<|im_start|>user\n{task['prompt']}<|im_end|>\n<|im_start|>assistant\n",
                    add_special_tokens=False,
                )
            ),
            str(task["task_id"]),
        )
    )
    task_path.write_text("".join(json.dumps(task, ensure_ascii=False) + "\n" for task in tasks), encoding="utf-8")
    return tasks


def evaluate_generation(
    omni: Any,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    args: argparse.Namespace,
    device: Any,
    out_path: Path,
) -> dict[str, Any]:
    from src.omni_inference import generate_batch
    from src.phase_trainer_common import resolve_chat_stop_ids
    from src.rlvr_verifiers import score_verifiable_task

    stop_ids, _ = resolve_chat_stop_ids(tokenizer)
    expected_ids = [str(task["task_id"]) for task in tasks]
    if out_path.is_file():
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        if [row["task_id"] for row in saved["rows"]] != expected_ids or saved["max_new_tokens"] != args.max_new_tokens:
            raise ValueError(f"saved generation does not match the fixed evaluation: {out_path}")
        return {key: value for key, value in saved.items() if key != "rows"}

    parts = out_path.parent / (out_path.stem + ".batches")
    parts.mkdir(parents=True, exist_ok=True)
    progress_path = out_path.with_suffix(".progress.jsonl")
    complete: dict[int, dict[str, Any]] = {}
    pending: dict[int, tuple[Path, dict[str, Any], list[Any]]] = {}
    reused = 0
    started = time.monotonic()

    def collect_scored(*, wait: bool) -> None:
        for offset, (part_path, record, futures) in list(pending.items()):
            if not wait and not all(future.done() for future in futures):
                continue
            for row, future in zip(record["rows"], futures, strict=True):
                row["score"] = float(future.result())
                row["passed"] = row["score"] >= 1.0
            record["scored"] = True
            write_json(part_path, record)
            complete[offset] = record
            del pending[offset]
            append_progress(
                progress_path,
                event="generation_batch_scored",
                output=out_path.name,
                offset=offset,
                scored_tasks=sum(len(part["rows"]) for part in complete.values()),
                total_tasks=len(tasks),
            )

    with ThreadPoolExecutor(max_workers=args.verifier_workers) as pool:
        for offset in range(0, len(tasks), args.eval_batch_size):
            collect_scored(wait=False)
            chunk = tasks[offset : offset + args.eval_batch_size]
            part_path = parts / f"batch-{offset:06d}.json"
            if part_path.is_file():
                record = json.loads(part_path.read_text(encoding="utf-8"))
                if (
                    record["task_ids"] != [str(task["task_id"]) for task in chunk]
                    or record["max_new_tokens"] != args.max_new_tokens
                ):
                    raise ValueError(f"saved generation batch has different tasks: {part_path}")
                reused += 1
                if record["scored"]:
                    complete[offset] = record
                    continue
            else:
                prompts = [
                    tokenizer.encode(
                        f"<|im_start|>user\n{task['prompt']}<|im_end|>\n<|im_start|>assistant\n",
                        add_special_tokens=False,
                    )
                    for task in chunk
                ]
                result = generate_batch(
                    omni,
                    prompts,
                    max_new_tokens=args.max_new_tokens,
                    stop_ids=stop_ids,
                    temperature=0.0,
                    device=device,
                    optimize=args.optimize_generation,
                    dense_token_limit=args.dense_token_limit,
                    decode_cache=args.eval_decode_cache,
                    cuda_graph=args.eval_cuda_graph and args.eval_decode_cache == "incremental",
                    logits_dtype=args.eval_logits_dtype,
                    fused_norms=args.eval_fused_norms and args.eval_decode_cache == "incremental",
                    verify_greedy=args.eval_verify_greedy if args.eval_decode_cache == "incremental" else "none",
                    verify_margin=args.eval_verify_margin,
                )
                rows = []
                for task, prompt_ids, tokens in zip(chunk, prompts, result["token_ids"], strict=True):
                    body = tokens[:-1] if tokens and tokens[-1] in stop_ids else tokens
                    rows.append(
                        {
                            "task_id": str(task["task_id"]),
                            "verifier": task["verifier"],
                            "response": tokenizer.decode(body, skip_special_tokens=False),
                            "token_ids": tokens,
                            "prompt_tokens": len(prompt_ids),
                            "generated_tokens": len(tokens),
                            "stopped": bool(tokens and tokens[-1] in stop_ids),
                        }
                    )
                record = {
                    "task_ids": [str(task["task_id"]) for task in chunk],
                    "rows": rows,
                    "scored": False,
                    "max_new_tokens": args.max_new_tokens,
                    "timing": {key: value for key, value in result.items() if key != "token_ids"},
                }
                write_json(part_path, record)
                append_progress(
                    progress_path,
                    event="generation_batch_generated",
                    output=out_path.name,
                    offset=offset,
                    batch_tasks=len(chunk),
                    generated_tokens=result["generated_tokens"],
                    generation_seconds=result["total_seconds"],
                    decode_tokens_per_s=result.get("decode_tokens_per_s"),
                    corrected_tokens=result.get("corrected_tokens", 0),
                    total_tasks=len(tasks),
                )
            futures = [
                pool.submit(score_verifiable_task, task, row["response"], row["token_ids"])
                for task, row in zip(chunk, record["rows"], strict=True)
            ]
            pending[offset] = part_path, record, futures
        collect_scored(wait=True)

    ordered = [record for _, record in sorted(complete.items())]
    rows = [row for record in ordered for row in record["rows"]]
    total_seconds = sum(record["timing"]["total_seconds"] for record in ordered)
    prefill_seconds = sum(record["timing"]["prefill_seconds"] for record in ordered)
    decode_seconds = sum(record["timing"]["decode_seconds"] for record in ordered)
    generated = sum(record["timing"]["generated_tokens"] for record in ordered)
    decode_tokens = sum(record["timing"]["decode_tokens"] for record in ordered)
    verified_tokens = sum(record["timing"].get("verified_tokens", 0) for record in ordered)
    corrected_tokens = sum(record["timing"].get("corrected_tokens", 0) for record in ordered)
    counts: dict[str, dict[str, Any]] = {}
    for domain in ("math", "code_test"):
        domain_rows = [row for row in rows if row["verifier"] == domain]
        passed = sum(row["passed"] for row in domain_rows)
        counts[domain] = {"passed": passed, "total": len(domain_rows), "pass_at_1": passed / len(domain_rows)}
    summary = {
        "passed": sum(row["passed"] for row in rows),
        "total": len(rows),
        "pass_at_1": sum(row["passed"] for row in rows) / len(rows),
        "domains": counts,
        "generation_seconds": total_seconds,
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "decode_tokens": decode_tokens,
        "decode_tokens_per_s": decode_tokens / decode_seconds if decode_seconds else None,
        "generated_tokens": generated,
        "wall_seconds_this_invocation": time.monotonic() - started,
        "generated_tokens_per_s": generated / total_seconds if total_seconds else None,
        "verified_tokens": verified_tokens,
        "corrected_tokens": corrected_tokens,
        "reused_batches": reused,
        "decode_cache": args.eval_decode_cache,
        "cuda_graph": bool(args.eval_cuda_graph and args.eval_decode_cache == "incremental"),
        "fused_norms": bool(args.eval_fused_norms and args.eval_decode_cache == "incremental"),
        "logits_dtype": args.eval_logits_dtype,
        "verify_greedy": args.eval_verify_greedy if args.eval_decode_cache == "incremental" else "none",
        "max_new_tokens": args.max_new_tokens,
        "rows": rows,
    }
    write_json(out_path, summary)
    return {key: value for key, value in summary.items() if key != "rows"}

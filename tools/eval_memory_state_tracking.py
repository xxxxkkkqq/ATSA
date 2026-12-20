# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Probe MemoryCell on noisy, multi-hop register state tracking.

This uses the trained Omni CUDA/BF16 forward and normal attention. The three
conditions are full, alpha=0, and erasing the observed slowest slot's *state* at
read time. Teacher-forced answer NLL/accuracy and optional generated exact match
are reported separately. A failed full model makes the probe inconclusive.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runtime_config as runtime  # noqa: E402
from tools import infer_omni_modal as inference  # noqa: E402

MODES = ("full", "bypass_memory", "slow_slot_state_zero")
INSTRUCTIONS = (
    "Execute the register events in chronological order. SET x n assigns integer n "
    "to cell x. COPY x y copies the current value of y into x; later changes to y "
    "do not change that copy. SWAP x y exchanges their current values. ALIAS a x "
    "makes a a reference to x, not a value copy; references can point through "
    "other references. Reads and writes through a reference use the cell it "
    "currently names. CHECKPOINT lines only separate events. LOG lines are "
    "irrelevant telemetry and never update any cell. QUERY x y asks for the final "
    "values in that order. Reply with only those two integers separated by one "
    "space; do not explain.\n"
)
FILLER = (
    "The observatory records steady temperature, routine calibration, cloud "
    "coverage and ordinary maintenance. These observations change no registers. "
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=inference.DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--parent-manifest", type=Path, default=inference.DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=inference.DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=inference.DEFAULT_WHISPER_DIR)
    parser.add_argument("--output-dir", type=Path, default=runtime.DATA_ROOT / "memory-state-tracking-20261207")
    parser.add_argument("--contexts", nargs="+", type=int, default=[32768, 65536])
    parser.add_argument("--cases-per-length", type=int, default=16)
    parser.add_argument("--distractors-per-block", type=int, default=8)
    parser.add_argument("--generation-tokens", type=int, default=0,
                        help="0 runs teacher forcing only; positive values also measure greedy exact match.")
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--sweep2-workspaces", type=int, choices=(1,), default=None)
    parser.add_argument("--long-context-chunking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--source-checkpoint-group", type=int, default=4)
    parser.add_argument("--sweep1-token-chunk", type=int, default=8192)
    parser.add_argument("--memory-scan-chunk", type=int, default=16384)
    parser.add_argument("--unit", default=None)
    parser.add_argument("--maximum", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if any(value < 1 for value in args.contexts):
        parser.error("--contexts must contain positive token lengths")
    for name in ("cases_per_length", "distractors_per_block", "source_checkpoint_group",
                 "sweep1_token_chunk", "memory_scan_chunk"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.generation_tokens < 0:
        parser.error("--generation-tokens must be nonnegative")
    if (args.unit is None) != (args.maximum is None) or (args.maximum is not None and args.maximum < 1):
        parser.error("--unit and a positive --maximum must be supplied together")
    args.contexts = list(dict.fromkeys(args.contexts))
    return args


def execute_events(events: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, str]]:
    """Deterministic oracle; COPY snapshots values while ALIAS preserves references."""
    cells: dict[str, int] = {}
    aliases: dict[str, str] = {}

    def resolve(name: str) -> str:
        seen: set[str] = set()
        while name in aliases:
            if name in seen:
                raise ValueError("cyclic register alias")
            seen.add(name)
            name = aliases[name]
        return name

    for event in events:
        op, args = event["op"], event["args"]
        if op == "SET":
            cells[resolve(str(args[0]))] = int(args[1])
        elif op == "COPY":
            cells[resolve(str(args[0]))] = cells[resolve(str(args[1]))]
        elif op == "SWAP":
            left, right = resolve(str(args[0])), resolve(str(args[1]))
            cells[left], cells[right] = cells[right], cells[left]
        elif op == "ALIAS":
            name, target = map(str, args)
            if name in cells:
                raise ValueError("an alias cannot replace a real cell")
            old = aliases.get(name)
            aliases[name] = target
            try:
                resolved = resolve(name)
                if resolved not in cells:
                    raise ValueError("alias points to an undefined cell")
            except ValueError:
                if old is None:
                    del aliases[name]
                else:
                    aliases[name] = old
                raise
        else:
            raise ValueError(f"unknown register operation: {op}")
    return cells, aliases


def event(op: str, *args: Any, critical: bool = True) -> dict[str, Any]:
    return {"op": op, "args": list(args), "critical": critical}


def build_program(seed: int, distractors_per_block: int) -> tuple[list[list[dict[str, Any]]], list[str]]:
    rng = random.Random(seed)
    names = rng.sample(["cedar", "birch", "maple", "willow", "elm", "ash", "pine", "oak"], 6)
    a, b, c, d, e, f = names
    values = rng.sample(range(1, 10), 9)
    initial = [event("SET", name, value) for name, value in zip(names, values[:6], strict=True)]
    blocks = [
        initial,
        [event("SET", a, values[6]), event("COPY", e, a), event("ALIAS", "route_a", e)],
        [event("SWAP", a, b), event("COPY", c, e), event("SET", e, values[7])],
        [event("ALIAS", "route_b", "route_a"), event("COPY", d, c), event("SWAP", e, a)],
        [event("SET", c, values[8]), event("COPY", f, "route_b")],
        [event("SWAP", d, f), event("SET", e, values[5])],
    ]
    # Interference has real updates and overwrites, but uses disjoint cells. It
    # cannot supply the final answer or accidentally mutate the critical chain.
    distractors = [f"aux_{index}" for index in range(distractors_per_block)]
    for block_index, block in enumerate(blocks):
        noise = []
        for index in range(distractors_per_block):
            name = distractors[index]
            if block_index == 0 or rng.randrange(3) == 0:
                noise.append(event("SET", name, rng.randrange(10), critical=False))
            else:
                noise.append(event(rng.choice(["COPY", "SWAP"]), name,
                                   rng.choice(distractors), critical=False))
        # Initial definitions must precede any noise COPY/SWAP in later blocks.
        blocks[block_index] = block + noise
    query = [d, f]
    if rng.randrange(2):
        query.reverse()
    return blocks, query


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _noise_tokens(tokenizer: Any, length: int) -> list[int]:
    prefix, suffix = _encode(tokenizer, "\nLOG "), _encode(tokenizer, "\n")
    if length == 0:
        return []
    if length < len(prefix) + len(suffix):
        raise ValueError("context has insufficient room for a delimited noise segment")
    unit = _encode(tokenizer, FILLER)
    if not unit:
        raise ValueError("noise text tokenizes to an empty sequence")
    body_length = length - len(prefix) - len(suffix)
    return prefix + (unit * ((body_length + len(unit) - 1) // len(unit)))[:body_length] + suffix


def build_case(tokenizer: Any, *, context_tokens: int, seed: int,
               distractors_per_block: int = 8) -> dict[str, Any]:
    """Fill exact *model input* length, including teacher-forced answer prefix."""
    blocks, query = build_program(seed, distractors_per_block)
    events = [operation for block in blocks for operation in block]
    cells, aliases = execute_events(events)
    answer = " ".join(str(cells[name]) for name in query)
    answer_ids = _encode(tokenizer, answer)
    prefix = _encode(tokenizer, "<|im_start|>system\n" + INSTRUCTIONS +
                     "<|im_end|>\n<|im_start|>user\n")
    tail = _encode(tokenizer, f"\nQUERY {' '.join(query)}\n" +
                   "Return the two final integers in query order, separated by one space.\n" +
                   "<|im_end|>\n<|im_start|>assistant\n")
    encoded_blocks = []
    for block_index, block in enumerate(blocks):
        encoded_blocks.append([
            (None, _encode(tokenizer, f"\nCHECKPOINT {block_index + 1}\n")),
            *[(operation, _encode(tokenizer, operation["op"] + " " +
                                " ".join(map(str, operation["args"])) + "\n")) for operation in block],
        ])
    fixed = len(prefix) + len(tail) + len(answer_ids) - 1 + sum(
        len(tokens) for block in encoded_blocks for _, tokens in block
    )
    minimum_noise = len(_encode(tokenizer, "\nLOG ")) + len(_encode(tokenizer, "\n"))
    remaining = context_tokens - fixed
    if not answer_ids or remaining < len(blocks) * minimum_noise:
        raise ValueError(
            f"{context_tokens} tokens cannot fit this state program; need at least "
            f"{fixed + len(blocks) * minimum_noise} tokens"
        )
    gap, extra = divmod(remaining, len(blocks))
    prompt_ids = list(prefix)
    positions, noise_segments = [], []
    for block_index, block in enumerate(encoded_blocks):
        for operation, tokens in block:
            start = len(prompt_ids)
            prompt_ids.extend(tokens)
            if operation is not None:
                positions.append({**operation, "block": block_index + 1,
                                  "token_start": start, "token_end": len(prompt_ids)})
        start = len(prompt_ids)
        prompt_ids.extend(_noise_tokens(tokenizer, gap + int(block_index < extra)))
        noise_segments.append({"token_start": start, "token_end": len(prompt_ids)})
    query_start = len(prompt_ids)
    prompt_ids.extend(tail)
    for operation in positions:
        operation["distance_to_query_tokens"] = query_start - operation["token_end"]
    actual = len(prompt_ids) + len(answer_ids) - 1
    if actual != context_tokens:
        raise AssertionError("incorrect synthetic input token accounting")
    critical_positions = [row for row in positions if row["critical"]]
    return {
        "seed": seed, "family": "overwrite_copy_swap_dynamic_alias",
        "requested_input_tokens": context_tokens, "actual_input_tokens": actual,
        "prompt_tokens": len(prompt_ids), "answer": answer, "query": query,
        "answer_token_ids": answer_ids, "prompt_token_ids": prompt_ids,
        "critical_final_state": {name: cells[name] for name in query},
        "aliases": aliases, "events": positions, "noise_segments": noise_segments,
        "query_token_start": query_start,
        "earliest_critical_update_distance_tokens": max(row["distance_to_query_tokens"] for row in critical_positions),
        "last_critical_update_distance_tokens": min(row["distance_to_query_tokens"] for row in critical_positions),
    }


@dataclass
class BetaStatistics:
    tokens: int = 0
    sums: list[float] = field(default_factory=list)
    squares: list[float] = field(default_factory=list)
    minima: list[float] = field(default_factory=list)
    maxima: list[float] = field(default_factory=list)

    def add_block(self, count: int, sums: list[float], squares: list[float],
                  minima: list[float], maxima: list[float]) -> None:
        if count <= 0 or not sums or not all(len(value) == len(sums) for value in (squares, minima, maxima)):
            raise ValueError("invalid per-slot beta statistics")
        if not all(math.isfinite(value) for values in (sums, squares, minima, maxima) for value in values):
            raise FloatingPointError("non-finite memory beta")
        if not self.sums:
            self.sums, self.squares = [0.0] * len(sums), [0.0] * len(sums)
            self.minima, self.maxima = [math.inf] * len(sums), [-math.inf] * len(sums)
        if len(self.sums) != len(sums):
            raise ValueError("MemoryCell slot count changed inside a forward")
        self.tokens += count
        for index in range(len(sums)):
            self.sums[index] += sums[index]
            self.squares[index] += squares[index]
            self.minima[index] = min(self.minima[index], minima[index])
            self.maxima[index] = max(self.maxima[index], maxima[index])

    def observe(self, beta: Any) -> None:
        values = beta.detach().float()
        self.add_block(values.shape[0], values.sum(0).tolist(), values.square().sum(0).tolist(),
                       values.amin(0).tolist(), values.amax(0).tolist())

    def report(self) -> dict[str, Any]:
        if not self.tokens:
            raise ValueError("no MemoryCell writes were observed")
        means = [value / self.tokens for value in self.sums]
        slow = min(range(len(means)), key=lambda index: means[index])
        return {
            "tokens_observed": self.tokens,
            "slots": [{"slot": index, "mean": mean,
                       "std": math.sqrt(max(0.0, self.squares[index] / self.tokens - mean * mean)),
                       "min": self.minima[index], "max": self.maxima[index]}
                      for index, mean in enumerate(means)],
            "observed_slowest_slot": slow,
            "selection": "smallest token-weighted mean beta in this full teacher-forced input",
            "beta_is_dynamic": True,
        }


@contextmanager
def _temporary_method(owner: Any, name: str, replacement: Any) -> Iterator[None]:
    overridden = name in owner.__dict__
    previous = owner.__dict__.get(name)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if overridden:
            setattr(owner, name, previous)
        else:
            delattr(owner, name)


@contextmanager
def observe_writes(memory: Any, statistics: BetaStatistics) -> Iterator[None]:
    original = memory.writes

    def writes(roots):
        beta, payload = original(roots)
        statistics.observe(beta)
        return beta, payload

    with _temporary_method(memory, "writes", writes):
        yield


@contextmanager
def memory_intervention(engine: Any, mode: str, slow_slot: int | None = None) -> Iterator[None]:
    if mode not in MODES:
        raise ValueError(f"unknown memory condition: {mode}")
    original_alpha = engine.alpha
    patch = nullcontext()
    if mode == "bypass_memory":
        engine.alpha = 0.0
    elif mode == "slow_slot_state_zero":
        if slow_slot is None or slow_slot < 0:
            raise ValueError("slow-slot ablation needs an observed slot index")
        original_read = engine.memory.read

        def read(query, bank):
            if slow_slot >= bank.shape[1]:
                raise ValueError("observed slow slot exceeds memory bank shape")
            erased = bank.clone()
            erased[:, slow_slot, :].zero_()
            return original_read(query, erased)

        patch = _temporary_method(engine.memory, "read", read)
    try:
        with patch:
            yield
    finally:
        engine.alpha = original_alpha


def teacher_forced_metrics(omni: Any, case: dict[str, Any], statistics: BetaStatistics | None = None) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from src.omni_core import build_packed_metadata, build_sweep2_schedule
    from src.omni_inference import inference_context

    device = torch.device("cuda:0")
    prompt, answer = case["prompt_token_ids"], case["answer_token_ids"]
    sequence = prompt + answer[:-1]
    with inference_context(omni):
        ids = torch.tensor(sequence, dtype=torch.long, device=device)
        targets = torch.tensor(answer, dtype=torch.long, device=device)
        packed = build_packed_metadata([len(sequence)], device)
        mask = torch.zeros(len(sequence), dtype=torch.bool, device=device)
        mask[-len(answer):] = True
        schedule = build_sweep2_schedule(packed, mask)
        patch = observe_writes(omni.engine.memory, statistics) if statistics is not None else nullcontext()
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        with patch:
            hidden = omni.forward_packed(ids, packed, schedule)
        # Only the short answer uses the tied BF16 head, exactly as in the
        # shared inference helper; all sensitive reductions remain FP32.
        logits = F.linear(hidden[schedule.loss_subindices], omni.engine.core.lm_head.weight).float()
        nll = F.cross_entropy(logits, targets)
        prediction = logits.argmax(-1)
        correct = int((prediction == targets).sum().item())
        if not bool(torch.isfinite(nll)):
            raise FloatingPointError("non-finite state tracking answer NLL")
        torch.cuda.synchronize(device)
        return {
            "teacher_forced_nll": float(nll.item()),
            "teacher_forced_correct_tokens": correct, "answer_tokens": len(answer),
            "teacher_forced_token_accuracy": correct / len(answer),
            "teacher_forced_all_answer_tokens_correct": correct == len(answer),
            "teacher_forced_prediction_token_ids": prediction.tolist(),
            "forward_seconds": time.perf_counter() - started,
            "actual_input_tokens": len(sequence),
        }


def generated_metrics(omni: Any, tokenizer: Any, case: dict[str, Any], max_new_tokens: int) -> dict[str, Any]:
    from src.omni_inference import generate_batch
    from src.phase_trainer_common import resolve_chat_stop_ids

    stop_ids, _ = resolve_chat_stop_ids(tokenizer)
    result = generate_batch(omni, [case["prompt_token_ids"]], max_new_tokens=max_new_tokens,
                            stop_ids=stop_ids, temperature=0.0)
    ids = result["token_ids"][0]
    body = ids[:-1] if ids and ids[-1] in stop_ids else ids
    text = tokenizer.decode(body, skip_special_tokens=False)
    return {"generated_text": text, "generated_token_ids": ids,
            "generated_exact_match": text.strip() == case["answer"],
            "generation_seconds": result["total_seconds"],
            "generation_decode_cache": result["decode_cache"]}


def summarize_cases(rows: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = sorted({row["actual_input_tokens"] for row in rows})
    summary = {}
    for length in lengths:
        cases = [row for row in rows if row["actual_input_tokens"] == length]
        modes = {}
        for mode in MODES:
            metrics = [row["modes"][mode] for row in cases]
            tokens = sum(row["answer_tokens"] for row in metrics)
            exact = sum(row["teacher_forced_all_answer_tokens_correct"] for row in metrics)
            item = {
                "cases": len(metrics), "answer_tokens": tokens,
                "teacher_forced_mean_nll": sum(row["teacher_forced_nll"] * row["answer_tokens"] for row in metrics) / tokens,
                "teacher_forced_token_accuracy": sum(row["teacher_forced_correct_tokens"] for row in metrics) / tokens,
                "teacher_forced_all_answer_correct_cases": exact,
                "teacher_forced_all_answer_accuracy": exact / len(metrics),
            }
            if all("generated_exact_match" in row for row in metrics):
                item["generated_exact_match_accuracy"] = sum(row["generated_exact_match"] for row in metrics) / len(metrics)
            modes[mode] = item
        paired = {}
        for mode in MODES[1:]:
            paired[mode] = {
                "ablation_minus_full_mean_nll": modes[mode]["teacher_forced_mean_nll"] - modes["full"]["teacher_forced_mean_nll"],
                "full_only_all_answer_correct": sum(
                    row["modes"]["full"]["teacher_forced_all_answer_tokens_correct"] and
                    not row["modes"][mode]["teacher_forced_all_answer_tokens_correct"] for row in cases),
                "ablation_only_all_answer_correct": sum(
                    row["modes"][mode]["teacher_forced_all_answer_tokens_correct"] and
                    not row["modes"]["full"]["teacher_forced_all_answer_tokens_correct"] for row in cases),
            }
        failed_all = modes["full"]["teacher_forced_all_answer_correct_cases"] == 0
        summary[str(length)] = {
            "modes": modes, "paired": paired,
            "status": "inconclusive_full_model_failed_all_cases" if failed_all else "exploratory_paired_comparison",
            "interpretation": (
                "Full failed all cases: this probe cannot establish whether MemoryCell is useful; "
                "do not infer that the model lacks long-context memory."
                if failed_all else
                "Paired marginal contributions on this probe; teacher-forced accuracy is not generated pass@1."
            ),
        }
    return summary


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({
        "forward": "OmniModalModel.forward_packed", "normal_attention": True,
        "slow_slot_intervention": "zero only observed slowest slot bank state before read; retain learned slot_code and read gate",
        "teacher_forcing": "Later answer tokens see earlier gold answer tokens; this is not generated pass@1.",
        "sampling": "Same per-case seed/program at every length; six events blocks separated by exact-token noise.",
    })
    if args.dry_run:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return 0
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(str(args.donor_dir), trust_remote_code=True, local_files_only=True)
    omni = inference.load_model(args)
    config["sweep2_workspaces"] = omni.engine.sweep2_workspaces
    write_json(args.output_dir / "config.json", config)
    rows, case_paths = [], []
    for length in args.contexts:
        for index in range(args.cases_per_length):
            case = build_case(tokenizer, context_tokens=length, seed=args.seed + index,
                              distractors_per_block=args.distractors_per_block)
            row = {**case, "case_index": index, "modes": {}}
            statistics = BetaStatistics()
            row["modes"]["full"] = teacher_forced_metrics(omni, case, statistics)
            beta = statistics.report()
            if beta["tokens_observed"] != length:
                raise ValueError("MemoryCell write telemetry did not cover the input exactly once")
            row["beta"] = beta
            slow_slot = beta["observed_slowest_slot"]
            if args.generation_tokens:
                row["modes"]["full"].update(generated_metrics(omni, tokenizer, case, args.generation_tokens))
            for mode in MODES[1:]:
                with memory_intervention(omni.engine, mode, slow_slot):
                    row["modes"][mode] = teacher_forced_metrics(omni, case)
                    if args.generation_tokens:
                        row["modes"][mode].update(generated_metrics(omni, tokenizer, case, args.generation_tokens))
            path = args.output_dir / f"context-{length:08d}" / f"case-{index:04d}.json"
            write_json(path, row)
            rows.append(row)
            case_paths.append(str(path.relative_to(args.output_dir)))
            report = {"config": config, "summary": summarize_cases(rows),
                      "case_files": list(case_paths)}
            write_json(args.output_dir / "report.json", report)
            print(json.dumps({"event": "state_tracking_case", "length": length, "case": index,
                              "slow_slot": slow_slot, "beta_means": [slot["mean"] for slot in beta["slots"]],
                              "modes": row["modes"], "case_file": str(path)}, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unified evaluation harness for the 124M 3-way matched pretraining ablation.

Evaluates `transformer`, `hybrid`, and `atsa` 124M checkpoints identically on:
1. FineWeb-Edu held-out validation perplexity (exact uint16 shard cross-entropy)
2. WikiText-103 test perplexity (non-overlapping 2048-token windows)
3. Standard zero-shot small-model benchmarks via exact log-likelihood scoring:
   - HellaSwag (val, length-normalized accuracy)
   - PIQA (val, length-normalized accuracy)
   - ARC-Easy (test, length-normalized accuracy)
   - WinoGrande (val, option log-likelihood accuracy)
   - LAMBADA OpenAI (test, exact final-word greedy accuracy)
4. Deterministic synthetic State-Tracking & Multi-Hop Associative Recall probes
   at context lengths 256..1024 to test ATSA's exclusive FP32 prefix memory.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.pretrain_124m_ablation import (
    Base124MLM,
    Uint16ShardStream,
    chunked_tied_ce_loss,
    count_unique_parameters,
    load_124m_checkpoint,
)


@torch.no_grad()
def eval_fineweb_val_ppl(
    model: Base124MLM,
    val_shard: Path,
    device: torch.device,
    *,
    seq_len: int = 2048,
    batch_size: int = 8,
    max_batches: int = 128,
) -> dict[str, float]:
    stream = Uint16ShardStream([val_shard], seq_len=seq_len, batch_size=batch_size)
    n_batches = min(max_batches, max(1, (stream.total_tokens - 1) // (batch_size * seq_len)))
    total_nll = 0.0
    total_tok = 0
    for i in range(n_batches):
        x, y = stream.get_batch(i, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.forward_hidden(x)
            loss = chunked_tied_ce_loss(h, model.lm_head.weight, y)
        tok = int(y.numel())
        total_nll += float(loss.item()) * tok
        total_tok += tok
    mean_nll = total_nll / max(1, total_tok)
    return {"loss": round(mean_nll, 5), "ppl": round(math.exp(min(20.0, mean_nll)), 3), "tokens": total_tok}


@torch.no_grad()
def eval_wikitext103_ppl(
    model: Base124MLM, tokenizer, device: torch.device, *, seq_len: int = 2048
) -> dict[str, float]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    text = "\n\n".join(row["text"] for row in ds if row.get("text"))
    ids = tokenizer.encode(text, add_special_tokens=False)
    n_blocks = max(1, (len(ids) - 1) // seq_len)
    total_nll = 0.0
    total_tok = 0
    for b in range(n_blocks):
        s = b * seq_len
        chunk = ids[s : s + seq_len + 1]
        if len(chunk) < 2:
            break
        x = torch.tensor(chunk[:-1], dtype=torch.long, device=device).unsqueeze(0)
        y = torch.tensor(chunk[1:], dtype=torch.long, device=device).unsqueeze(0)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.forward_hidden(x)
            loss = chunked_tied_ce_loss(h, model.lm_head.weight, y)
        tok = int(y.numel())
        total_nll += float(loss.item()) * tok
        total_tok += tok
    mean_nll = total_nll / max(1, total_tok)
    return {"loss": round(mean_nll, 5), "ppl": round(math.exp(min(20.0, mean_nll)), 3), "tokens": total_tok}


@torch.no_grad()
def score_continuation_logprob(
    model: Base124MLM,
    tokenizer,
    context: str,
    continuation: str,
    device: torch.device,
    *,
    max_len: int = 2048,
    norm_by_chars: bool = True,
) -> float:
    ctx_ids = tokenizer.encode(context, add_special_tokens=False)
    cont_ids = tokenizer.encode(continuation, add_special_tokens=False)
    if not cont_ids:
        return -1e9
    full = (ctx_ids + cont_ids)[-max_len:]
    cont_len = min(len(cont_ids), len(full) - 1)
    if cont_len <= 0:
        return -1e9
    x = torch.tensor(full[:-1], dtype=torch.long, device=device).unsqueeze(0)
    y = torch.tensor(full[1:], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits = model(x)[0]  # [T, V]
    log_probs = F.log_softmax(logits[-cont_len:].float(), dim=-1)
    target = y[-cont_len:]
    ll = float(log_probs.gather(-1, target.unsqueeze(-1)).sum().item())
    if norm_by_chars:
        return ll / float(max(1, len(continuation)))
    return ll / float(cont_len)


def eval_mc_task(
    model: Base124MLM,
    tokenizer,
    items: list[tuple[str, list[str], int]],
    device: torch.device,
    *,
    norm_by_chars: bool = True,
) -> dict[str, float]:
    correct = 0
    total = len(items)
    for ctx, choices, label in items:
        scores = [
            score_continuation_logprob(model, tokenizer, ctx, c, device, norm_by_chars=norm_by_chars)
            for c in choices
        ]
        pred = max(range(len(scores)), key=lambda i: scores[i])
        if pred == label:
            correct += 1
    return {"acc": round(100.0 * correct / max(1, total), 2), "correct": correct, "total": total}


@torch.no_grad()
def eval_lambada(
    model: Base124MLM, tokenizer, device: torch.device, *, limit: int = 1000
) -> dict[str, float]:
    from datasets import load_dataset

    ds = load_dataset("EleutherAI/lambada_openai", "default", split="test")
    correct = 0
    total = 0
    for row in ds:
        if total >= limit:
            break
        text = row["text"].strip()
        idx = text.rfind(" ")
        if idx <= 0:
            continue
        ctx = text[:idx]
        target = text[idx:]  # includes leading space
        ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
        tgt_ids = tokenizer.encode(target, add_special_tokens=False)
        if not ctx_ids or not tgt_ids:
            continue
        full = (ctx_ids + tgt_ids)[-2048:]
        k = len(tgt_ids)
        if len(full) <= k:
            continue
        x = torch.tensor(full[:-1], dtype=torch.long, device=device).unsqueeze(0)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(x)[0]
        preds = logits[-k:].argmax(dim=-1).tolist()
        if preds == tgt_ids:
            correct += 1
        total += 1
    return {"acc": round(100.0 * correct / max(1, total), 2), "correct": correct, "total": total}


def build_synthetic_state_hop_suite(seed: int = 20261212, n_items: int = 200) -> list[tuple[str, list[str], int]]:
    """Deterministic in-context state-tracking & associative-recall probe (choice-based, zero leakage)."""
    rng = random.Random(seed)
    keys = [f"K{i:02d}" for i in range(40)]
    vals = [f"V{i:02d}" for i in range(40)]
    items: list[tuple[str, list[str], int]] = []
    for i in range(n_items):
        # Mix 50% long-range key-value overwrite tracking & 50% 2-hop pointer chasing
        if i % 2 == 0:
            chosen_keys = rng.sample(keys, 12)
            chosen_vals = rng.sample(vals, 16)
            target_k = chosen_keys[0]
            first_v = chosen_vals[0]
            final_v = chosen_vals[1]
            lines = [f"{target_k} = {first_v}"]
            for j in range(1, 10):
                lines.append(f"{chosen_keys[j]} = {chosen_vals[j + 2]}")
            # Overwrite target_k mid-sequence, then add distractors
            lines.append(f"{target_k} = {final_v}")
            for j in range(1, 10):
                lines.append(f"{chosen_keys[j]} = {chosen_vals[(j + 5) % len(chosen_vals)]}")
            ctx = "; ".join(lines) + f". Query: {target_k} ="
            choices = [f" {final_v}", f" {first_v}", f" {chosen_vals[3]}", f" {chosen_vals[4]}"]
            order = list(range(4))
            rng.shuffle(order)
            shuffled = [choices[idx] for idx in order]
            label = order.index(0)
            items.append((ctx, shuffled, label))
        else:
            # 2-hop pointer chain A -> B -> C buried among distractors
            a, b, d1, d2 = rng.sample(keys, 4)
            c, w1, w2, w3 = rng.sample(vals, 4)
            distractors = [f"{rng.choice(keys)} -> {rng.choice(vals)}" for _ in range(18)]
            facts = [f"{a} -> {b}", f"{b} -> {c}", f"{d1} -> {w1}", f"{d2} -> {w2}"] + distractors
            rng.shuffle(facts)
            ctx = "Facts: " + "; ".join(facts) + f". Starting at {a}, after two hops we reach"
            choices = [f" {c}", f" {w1}", f" {w2}", f" {w3}"]
            order = list(range(4))
            rng.shuffle(order)
            shuffled = [choices[idx] for idx in order]
            label = order.index(0)
            items.append((ctx, shuffled, label))
    return items


def eval_zero_shot_benchmarks(
    model: Base124MLM, tokenizer, device: torch.device, *, limit: int = 500
) -> dict[str, Any]:
    from datasets import load_dataset

    results: dict[str, Any] = {}

    # HellaSwag
    try:
        ds = load_dataset("Rowan/hellaswag", split="validation")
        items = []
        for row in ds:
            if len(items) >= limit:
                break
            ctx = f"{row['activity_label']}: {row['ctx']}"
            choices = [" " + e for e in row["endings"]]
            items.append((ctx, choices, int(row["label"])))
        results["hellaswag"] = eval_mc_task(model, tokenizer, items, device, norm_by_chars=True)
    except Exception as err:
        results["hellaswag"] = {"error": str(err)}

    # PIQA
    try:
        ds = load_dataset("baber/piqa", split="validation")
        items = []
        for row in ds:
            if len(items) >= limit:
                break
            ctx = f"Question: {row['goal']}\nAnswer:"
            choices = [" " + row["sol1"], " " + row["sol2"]]
            items.append((ctx, choices, int(row["label"])))
        results["piqa"] = eval_mc_task(model, tokenizer, items, device, norm_by_chars=True)
    except Exception as err:
        results["piqa"] = {"error": str(err)}

    # ARC-Easy
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        items = []
        for row in ds:
            if len(items) >= limit:
                break
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            if row["answerKey"] not in labels:
                continue
            ctx = f"Question: {row['question']}\nAnswer:"
            choices = [" " + t for t in texts]
            items.append((ctx, choices, labels.index(row["answerKey"])))
        results["arc_easy"] = eval_mc_task(model, tokenizer, items, device, norm_by_chars=True)
    except Exception as err:
        results["arc_easy"] = {"error": str(err)}

    # WinoGrande
    try:
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        items = []
        for row in ds:
            if len(items) >= limit:
                break
            sent = row["sentence"]
            if "_" not in sent:
                continue
            prefix, suffix = sent.split("_", 1)
            # Score the shared suffix conditioned on option1 vs option2
            opt1_ctx = prefix + row["option1"]
            opt2_ctx = prefix + row["option2"]
            s1 = score_continuation_logprob(model, tokenizer, opt1_ctx, suffix, device, norm_by_chars=False)
            s2 = score_continuation_logprob(model, tokenizer, opt2_ctx, suffix, device, norm_by_chars=False)
            pred = 0 if s1 >= s2 else 1
            label = int(row["answer"]) - 1
            items.append((pred, label))
        correct = sum(1 for p, y in items if p == y)
        results["winogrande"] = {"acc": round(100.0 * correct / max(1, len(items)), 2), "correct": correct, "total": len(items)}
    except Exception as err:
        results["winogrande"] = {"error": str(err)}

    # LAMBADA
    try:
        results["lambada"] = eval_lambada(model, tokenizer, device, limit=limit)
    except Exception as err:
        results["lambada"] = {"error": str(err)}

    # Synthetic State-Tracking / Multi-Hop Recall
    syn_items = build_synthetic_state_hop_suite(seed=20261212, n_items=200)
    results["state_hop"] = eval_mc_task(model, tokenizer, syn_items, device, norm_by_chars=False)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 124M 3-way matched pretraining checkpoints")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--val-shard",
        type=Path,
        default=Path("/data/turing-language-lab/omni-modal/pretrain-124m-fineweb/val_000.bin"),
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--tokenizer", type=str, default="gpt2")
    parser.add_argument("--limit", type=int, default=500, help="Max items per zero-shot benchmark")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    model, cfg, meta = load_124m_checkpoint(args.checkpoint, device=device)
    model.eval()

    report: dict[str, Any] = {
        "schema": "atsa-124m-eval-v1",
        "arch": cfg.arch,
        "params": count_unique_parameters(model),
        "tokens_seen": meta.get("tokens_seen"),
        "fineweb_val": eval_fineweb_val_ppl(model, args.val_shard, device) if args.val_shard.is_file() else None,
        "wikitext103": eval_wikitext103_ppl(model, tokenizer, device),
        "zero_shot": eval_zero_shot_benchmarks(model, tokenizer, device, limit=args.limit),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

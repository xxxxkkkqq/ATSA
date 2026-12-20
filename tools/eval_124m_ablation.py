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

from src import runtime_config as runtime
from tools.pretrain_124m_ablation import (
    ATSA124MLM,
    Base124MLM,
    Uint16ShardStream,
    batched_exclusive_affine_prefix_scan_fp32,
    chunked_tied_ce_loss,
    count_unique_parameters,
    load_124m_checkpoint,
    rms_norm_fp32,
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


@torch.no_grad()
def eval_extrapolation_4k(
    model: Base124MLM,
    val_shard: Path,
    device: torch.device,
    *,
    seq_len: int = 4096,
    batch_size: int = 2,
    max_batches: int = 64,
) -> dict[str, Any]:
    """Position-resolved PPL across 512-token bins up to 4096 (2x beyond 2048 training window)."""
    stream = Uint16ShardStream([val_shard], seq_len=seq_len, batch_size=batch_size)
    n_batches = min(max_batches, max(1, (stream.total_tokens - 1) // (batch_size * seq_len)))
    n_bins = seq_len // 512
    bin_nll = [0.0] * n_bins
    bin_tok = [0] * n_bins
    for i in range(n_batches):
        x, y = stream.get_batch(i, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = model.forward_hidden(x)  # [B, T, D]
            for b in range(n_bins):
                s, e = b * 512, (b + 1) * 512
                loss_b = chunked_tied_ce_loss(h[:, s:e], model.lm_head.weight, y[:, s:e])
                nt = int(y[:, s:e].numel())
                bin_nll[b] += float(loss_b.item()) * nt
                bin_tok[b] += nt
    bins = {}
    for b in range(n_bins):
        m = bin_nll[b] / max(1, bin_tok[b])
        bins[f"{b * 512}-{(b + 1) * 512}"] = round(math.exp(min(20.0, m)), 3)
    in_nll = sum(bin_nll[:4]) / max(1, sum(bin_tok[:4]))
    ex_nll = sum(bin_nll[4:]) / max(1, sum(bin_tok[4:]))
    return {
        "in_window_0_2048_ppl": round(math.exp(min(20.0, in_nll)), 3),
        "extrap_2048_4096_ppl": round(math.exp(min(20.0, ex_nll)), 3),
        "bins": bins,
        "tokens": sum(bin_tok),
    }


def build_mqar_fewshot_suite(
    seed: int = 20261214, n_items: int = 100, *, n_pairs: int = 16, n_filler_sentences: int = 12, overwrite: bool = False
) -> list[tuple[str, list[str], int]]:
    """Recency-unbiased 3-shot Multi-Query Associative Recall / State Overwrite probe for base LMs.

    - All 4 candidate cities appear verbatim in the passage (zero lexical prior bias).
    - Query position and distractors are sampled uniformly across the passage (zero recency bias).
    - Overwrite uses the exact same phrasing template so induction heads cannot be tricked by phrasing mismatch.
    """
    rng = random.Random(seed)
    names = [
        "Alice", "Bruno", "Clara", "David", "Elena", "Frank", "Grace", "Henry",
        "Irene", "Jacob", "Karen", "Lucas", "Maria", "Nolan", "Olive", "Peter",
        "Quinn", "Robin", "Sarah", "Tomas", "Ulric", "Vicky", "Wendy", "Xander",
        "Yasmine", "Zack", "Amber", "Blake", "Chloe", "Derek", "Emily", "Felix",
    ]
    cities = [
        "Paris", "Tokyo", "London", "Berlin", "Madrid", "Vienna", "Prague", "Lisbon",
        "Dublin", "Athens", "Warsaw", "Zurich", "Munich", "Boston", "Austin", "Denver",
        "Seattle", "Chicago", "Toronto", "Montreal", "Sydney", "Seoul", "Taipei", "Osaka",
        "Kyoto", "Milan", "Venice", "Naples", "Lyon", "Geneva", "Oslo", "Helsinki",
    ]
    filler_pool = [
        "The regional committee reviewed the annual archive and recorded routine maintenance notes for the winter schedule.",
        "Researchers compared soil temperature readings across stations and noted steady seasonal variations throughout the valley.",
        "Local libraries digitized older engineering manuals so students could inspect historical diagrams without damaging original bindings.",
        "Weather observers logged calm winds and clear skies along the northern ridge while updating calibration charts.",
        "Municipal planners discussed bridge inspections, transit timetables, and pedestrian lighting upgrades along the riverfront.",
        "Agricultural surveys summarized irrigation efficiency, grain storage capacity, and harvest timelines for neighboring districts.",
    ]
    items: list[tuple[str, list[str], int]] = []
    for _ in range(n_items):
        chosen_names = rng.sample(names, n_pairs)
        chosen_cities = rng.sample(cities, n_pairs + (1 if overwrite else 0))
        pairs = list(zip(chosen_names, chosen_cities[:n_pairs]))
        q_idx = rng.randrange(n_pairs)
        demo_indices = rng.sample([i for i in range(n_pairs) if i != q_idx], 3)
        q_name, q_city = pairs[q_idx]

        segments = []
        for idx, (nm, ct) in enumerate(pairs):
            segments.append(f"The city for {nm} is {ct}.")
            if n_filler_sentences > 0 and idx % max(1, n_pairs // max(1, n_filler_sentences)) == 0:
                segments.append(rng.choice(filler_pool))
        for _ in range(max(0, n_filler_sentences - len(segments) + n_pairs)):
            segments.append(rng.choice(filler_pool))

        if overwrite:
            new_city = chosen_cities[n_pairs]
            segments.append(rng.choice(filler_pool))
            segments.append(f"Latest update: The city for {q_name} is {new_city}.")
            segments.append(rng.choice(filler_pool))
            correct_city = new_city
            other_cities = [pairs[i][1] for i in range(n_pairs) if i not in (q_idx, *demo_indices)]
            distractor_cities = [q_city] + rng.sample(other_cities, 2)
        else:
            correct_city = q_city
            other_cities = [pairs[i][1] for i in range(n_pairs) if i not in (q_idx, *demo_indices)]
            distractor_cities = rng.sample(other_cities, 3)

        demo_lines = "\n".join(f"The city for {pairs[i][0]} is {pairs[i][1]}." for i in demo_indices)
        ctx = " ".join(segments) + f"\n\n{demo_lines}\nThe city for {q_name} is"
        choices = [f" {correct_city}"] + [f" {c}" for c in distractor_cities]
        order = list(range(len(choices)))
        rng.shuffle(order)
        shuffled = [choices[idx] for idx in order]
        label = order.index(0)
        items.append((ctx, shuffled, label))
    return items


@torch.no_grad()
def eval_atsa_causal_ablations(
    model: ATSA124MLM,
    val_shard: Path,
    tokenizer,
    device: torch.device,
    *,
    mqar_long_items: list[tuple[str, list[str], int]],
    overwrite_items: list[tuple[str, list[str], int]],
) -> dict[str, Any]:
    """Measure ATSA's w/o Memory, w/o Sweep-2 causal ablations and MemoryCell amplitude telemetry."""
    orig_alpha = model.alpha

    # 1. Val PPL with alpha = 0 (MemoryCell disabled)
    model.alpha = 0.0
    val_no_mem = eval_fineweb_val_ppl(model, val_shard, device)
    mqar_no_mem = eval_mc_task(model, tokenizer, mqar_long_items, device, norm_by_chars=False)
    overwrite_no_mem = eval_mc_task(model, tokenizer, overwrite_items, device, norm_by_chars=False)
    model.alpha = orig_alpha

    # 2. Val PPL with Sweep 2 bypassed (Sweep 1 terminal_read -> final_norm directly)
    stream = Uint16ShardStream([val_shard], seq_len=2048, batch_size=8)
    n_batches = min(128, max(1, (stream.total_tokens - 1) // (8 * 2048)))
    s1_nll, s1_tok = 0.0, 0
    rel_rms_vals, beta_vals, rate_vals = [], [], []
    for i in range(n_batches):
        x, y = stream.get_batch(i, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cos, sin = model._get_rope(x.shape[1], device)
            h = model.embed_tokens(x)
            for blk in model.source_layers:
                h = blk(h, cos, sin)
            ev = h
            archive = [blk.mixer.project_kv(blk.input_layernorm(ev), cos, sin) for blk in model.procedure]
            r1, g1, c1 = model.controller.initialize_root(ev)
            for idx in range(len(model.procedure)):
                ka, va = archive[idx]
                r1, g1, c1 = model._run_procedure_substep(idx, r1, g1, c1, ka, va, cos, sin, is_causal_full=True)
            roots1 = model.controller.terminal_read(r1, g1, c1)
            h_s1 = model.final_norm(roots1)
            loss_s1 = chunked_tied_ce_loss(h_s1, model.lm_head.weight, y)
            nt = int(y.numel())
            s1_nll += float(loss_s1.item()) * nt
            s1_tok += nt
            if i < 8:
                is_start = model._compute_is_start(x)
                beta, pay = model.memory.writes(roots1)
                prefix = batched_exclusive_affine_prefix_scan_fp32(beta, pay, is_start)
                mem_q = rms_norm_fp32(r1.float() + 0.1 * g1.float(), model.cfg.rms_eps)
                _, mem_rate = model.memory.read(mem_q, prefix)
                mem_contrib = model._compute_mem_contrib(r1, g1, prefix)
                r_norm = r1.float().norm(dim=-1).clamp_min(1e-6)
                m_norm = mem_contrib.float().norm(dim=-1)
                rel_rms_vals.append(float((m_norm / r_norm).mean().item()))
                beta_vals.append(float(beta.sum(dim=-1).mean().item()))
                rate_vals.append(float(mem_rate.mean().item()))

    s1_mean = s1_nll / max(1, s1_tok)
    out: dict[str, Any] = {
        "val_no_mem": val_no_mem,
        "val_no_sweep2": {"loss": round(s1_mean, 5), "ppl": round(math.exp(min(20.0, s1_mean)), 3), "tokens": s1_tok},
        "mqar_long_no_mem": mqar_no_mem,
        "overwrite_long_no_mem": overwrite_no_mem,
        "mean_mem_rel_norm_pct": round(100.0 * sum(rel_rms_vals) / max(1, len(rel_rms_vals)), 3),
        "mean_write_beta": round(sum(beta_vals) / max(1, len(beta_vals)), 4),
        "mean_read_rate": round(sum(rate_vals) / max(1, len(rate_vals)), 4),
    }
    if model.cfg.memory_rms_gate:
        g = model.memory.mem_gain.detach().float()
        out["mem_gain_abs_mean"] = round(float(g.abs().mean().item()), 4)
        out["mem_gain_abs_max"] = round(float(g.abs().max().item()), 4)
    return out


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

    # Synthetic State-Tracking / Multi-Hop Recall (v1 legacy + unbiased 3-shot MQAR / Overwrite)
    syn_items = build_synthetic_state_hop_suite(seed=20261212, n_items=200)
    results["state_hop"] = eval_mc_task(model, tokenizer, syn_items, device, norm_by_chars=False)
    mqar_short = build_mqar_fewshot_suite(seed=20261214, n_items=100, n_pairs=10, n_filler_sentences=4, overwrite=False)
    mqar_long = build_mqar_fewshot_suite(seed=20261215, n_items=100, n_pairs=20, n_filler_sentences=24, overwrite=False)
    overwrite_long = build_mqar_fewshot_suite(seed=20261216, n_items=100, n_pairs=16, n_filler_sentences=16, overwrite=True)
    results["mqar_short"] = eval_mc_task(model, tokenizer, mqar_short, device, norm_by_chars=False)
    results["mqar_long"] = eval_mc_task(model, tokenizer, mqar_long, device, norm_by_chars=False)
    results["overwrite_long"] = eval_mc_task(model, tokenizer, overwrite_long, device, norm_by_chars=False)
    return results


@torch.no_grad()
def eval_atsa_vark_multi_k(
    model: ATSA124MLM,
    val_shard: Path,
    device: torch.device,
    *,
    seq_len: int = 2048,
    batch_size: int = 8,
    max_batches: int = 64,
    early_stop_eps: float = 0.025,
) -> dict[str, Any]:
    """Evaluate `atsa_vark` across fixed K in {1, 2, 4} and calibrated Adaptive-K on FineWeb-Edu val."""
    stream = Uint16ShardStream([val_shard], seq_len=seq_len, batch_size=batch_size)
    n_batches = min(max_batches, max(1, (stream.total_tokens - 1) // (batch_size * seq_len)))
    orig_k = model.sweep2_num_loops
    orig_eps = model.sweep2_early_stop_eps
    out: dict[str, Any] = {}
    modes = [
        ("k1", 1, 0.0),
        ("k2", 2, 0.0),
        ("k4", 4, 0.0),
        (f"adaptive_eps{early_stop_eps:g}", 4, early_stop_eps),
    ]
    try:
        for label, k_val, eps_val in modes:
            model.sweep2_num_loops = k_val
            model.sweep2_early_stop_eps = eps_val
            total_nll = 0.0
            total_tok = 0
            hard_sum = 0.0
            hard_cnt = 0
            loop_sum = 0.0
            for i in range(n_batches):
                x, y = stream.get_batch(i, device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    h = model.forward_hidden(x)
                    logits = F.linear(h, model.lm_head.weight).float()
                    tok_nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
                tok = int(tok_nll.numel())
                total_nll += float(tok_nll.sum().item())
                total_tok += tok
                k_top = max(1, tok // 20)
                hard_sum += float(torch.topk(tok_nll, k_top).values.sum().item())
                hard_cnt += k_top
                loop_sum += float(model.last_mean_token_loops)
            mean_nll = total_nll / max(1, total_tok)
            out[label] = {
                "loss": round(mean_nll, 5),
                "ppl": round(math.exp(min(20.0, mean_nll)), 3),
                "top5pct_hard_nll": round(hard_sum / max(1, hard_cnt), 5),
                "mean_token_loops": round(loop_sum / max(1, n_batches), 3),
                "tokens": total_tok,
            }
    finally:
        model.sweep2_num_loops = orig_k
        model.sweep2_early_stop_eps = orig_eps
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 124M matched pretraining checkpoints")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--val-shard",
        type=Path,
        default=runtime.FINEWEB_124M_DIR / "val_000.bin",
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

    mqar_long = build_mqar_fewshot_suite(seed=20261215, n_items=100, n_pairs=20, n_filler_sentences=24, overwrite=False)
    overwrite_long = build_mqar_fewshot_suite(seed=20261216, n_items=100, n_pairs=16, n_filler_sentences=16, overwrite=True)

    report: dict[str, Any] = {
        "schema": "atsa-124m-eval-v2",
        "arch": cfg.arch,
        "params": count_unique_parameters(model),
        "tokens_seen": meta.get("tokens_seen"),
        "fineweb_val": eval_fineweb_val_ppl(model, args.val_shard, device) if args.val_shard.is_file() else None,
        "extrap_4k": eval_extrapolation_4k(model, args.val_shard, device) if args.val_shard.is_file() else None,
        "wikitext103": eval_wikitext103_ppl(model, tokenizer, device),
        "zero_shot": eval_zero_shot_benchmarks(model, tokenizer, device, limit=args.limit),
    }
    if isinstance(model, ATSA124MLM) and args.val_shard.is_file():
        report["atsa_ablations"] = eval_atsa_causal_ablations(
            model, args.val_shard, tokenizer, device, mqar_long_items=mqar_long, overwrite_items=overwrite_long
        )
        if cfg.loop_specialized:
            report["multi_k_ablation"] = eval_atsa_vark_multi_k(
                model,
                args.val_shard,
                device,
                early_stop_eps=float(cfg.early_stop_eps or 0.025),
            )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

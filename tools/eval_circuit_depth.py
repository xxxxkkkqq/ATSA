# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Circuit-complexity, high-entropy token NLL & variable-K fixed-point evaluation suite for ATSA-RMS.

Generates three deterministic, depth-controlled symbolic/algebraic tasks that
separate fixed-depth TC^0 circuits from variable-depth K-step iterative circuits:
  1. carry_mod_chain: multi-digit carry & modular arithmetic chains (depth D)
  2. s5_word_problem: NC^1-complete S_5 non-abelian permutation composition (depth D)
  3. prolog_horn_chain: D-step symbolic Horn-clause / Prolog resolution

When `--checkpoint-dir` is supplied, evaluates a live checkpoint on CUDA across
`K in (1, 2, 4, 8)`:
  - Stratified CPT val + SFT v3 assistant-only val NLL/PPL (All tokens vs Top-10%/5%/1% hardest tokens)
  - ATSA-RMS `MemoryCell` causal ablation (`full` vs `alpha=0` memory bypass)
  - Pass-2 fixed-point residual convergence curve `||r^(k) - r^(k-1)|| / ||r^(k)||`
  - 3 Circuit-Complexity Depth Probes (`D in (2, 4, 8)`) across `K in (1, 2, 4, 8)`
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runtime_config as runtime  # noqa: E402


@dataclass(frozen=True)
class CircuitTask:
    family: str
    depth: int
    prompt: str
    answer: str


def _compose_perm(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
    """Return (p o q)(i) = p[q[i]]."""
    return tuple(p[q[i]] for i in range(len(p)))


def generate_carry_mod_tasks(n: int, depth: int, seed: int = 101) -> list[CircuitTask]:
    rng = random.Random(seed + depth * 17)
    tasks: list[CircuitTask] = []
    for _ in range(n):
        mod = rng.choice([97, 101, 127, 251])
        x = rng.randint(10, mod - 1)
        ops = []
        cur = x
        for _ in range(depth):
            if rng.random() < 0.5:
                a = rng.randint(10, 99)
                ops.append(f"+ {a}")
                cur = (cur + a) % mod
            else:
                a = rng.randint(2, 9)
                ops.append(f"* {a}")
                cur = (cur * a) % mod
        expr = f"Start with x = {x}. Apply sequentially (mod {mod}): " + ", ".join(ops) + "."
        prompt = f"{expr}\nWhat is the final value of x? Answer with a single integer."
        tasks.append(CircuitTask("carry_mod_chain", depth, prompt, str(cur)))
    return tasks


def generate_s5_word_tasks(n: int, depth: int, seed: int = 202) -> list[CircuitTask]:
    """NC^1-complete S_5 permutation composition word problem."""
    rng = random.Random(seed + depth * 31)
    base = [0, 1, 2, 3, 4]
    tasks: list[CircuitTask] = []
    for _ in range(n):
        perms: list[tuple[int, ...]] = []
        acc = tuple(base)
        for _ in range(depth):
            p = list(base)
            rng.shuffle(p)
            pt = tuple(p)
            perms.append(pt)
            acc = _compose_perm(pt, acc)
        seq_str = " ; ".join(f"p{i+1}={list(p)}" for i, p in enumerate(perms))
        prompt = (
            f"Permutations on [0,1,2,3,4] act by p(v)[i] = p[v[i]]. "
            f"Starting from v0 = [0,1,2,3,4], apply in order: {seq_str}.\n"
            f"What is the final list? Answer in exact Python list format."
        )
        tasks.append(CircuitTask("s5_word_problem", depth, prompt, str(list(acc))))
    return tasks


def generate_prolog_horn_tasks(n: int, depth: int, seed: int = 303) -> list[CircuitTask]:
    """D-step Prolog Horn-clause resolution with distractors."""
    rng = random.Random(seed + depth * 53)
    tasks: list[CircuitTask] = []
    for idx in range(n):
        nodes = [f"p{i}" for i in range(depth + 3)]
        rng.shuffle(nodes)
        chain = nodes[: depth + 1]
        rules = [f"{chain[i+1]}(X) :- {chain[i]}(X)." for i in range(depth)]
        # Add 2 distractor rules
        rules.append(f"{nodes[-1]}(X) :- {nodes[-2]}(X).")
        rules.append(f"{nodes[-2]}(X) :- {chain[0]}(Y), fail.")
        rng.shuffle(rules)
        query_pos = idx % 2 == 0
        target_pred = chain[-1] if query_pos else nodes[-1]
        kb = f"{chain[0]}(a).\n" + "\n".join(rules)
        prompt = (
            f"Prolog knowledge base:\n{kb}\n"
            f"Query: ?- {target_pred}(a).\n"
            f"Does the query succeed? Answer strictly 'true' or 'false'."
        )
        tasks.append(CircuitTask("prolog_horn_chain", depth, prompt, "true" if query_pos else "false"))
    return tasks


def build_circuit_suite(per_cell: int = 20, depths: tuple[int, ...] = (2, 4, 8)) -> list[CircuitTask]:
    suite: list[CircuitTask] = []
    for d in depths:
        suite.extend(generate_carry_mod_tasks(per_cell, d))
        suite.extend(generate_s5_word_tasks(per_cell, d))
        suite.extend(generate_prolog_horn_tasks(per_cell, d))
    return suite


_INT_RE = re.compile(r"-?\d+")
_LIST5_RE = re.compile(r"\[\s*(\d)\s*,\s*(\d)\s*,\s*(\d)\s*,\s*(\d)\s*,\s*(\d)\s*\]")
_BOOL_RE = re.compile(r"\b(true|false)\b", re.IGNORECASE)


def score_circuit_response(task: CircuitTask, text: str) -> float:
    cleaned = text.strip()
    if task.family == "carry_mod_chain":
        nums = _INT_RE.findall(cleaned)
        return 1.0 if (nums and nums[-1] == task.answer) else 0.0
    if task.family == "s5_word_problem":
        matches = _LIST5_RE.findall(cleaned)
        if not matches:
            return 0.0
        pred = str([int(v) for v in matches[-1]])
        return 1.0 if pred == task.answer else 0.0
    if task.family == "prolog_horn_chain":
        matches = _BOOL_RE.findall(cleaned)
        return 1.0 if (matches and matches[-1].lower() == task.answer.lower()) else 0.0
    return 0.0


def run_live_checkpoint_eval(
    checkpoint_dir: Path,
    *,
    suite: list[CircuitTask],
    ks: tuple[int, ...],
    pt_shards_dir: Path,
    sft_val_jsonl: Path,
    max_new_tokens: int = 192,
    batch_size: int = 20,
    adaptive_eps: float = 0.025,
    adaptive_max_k: int = 4,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    import numpy as np
    import torch
    from src.core.blocks import build_packed_metadata
    from src.core.ce_loss import build_sweep2_schedule
    from src.omni_data import _extract_episode_targets
    from src.omni_inference import generate_batch
    from src.phase_trainer_common import (
        DEFAULT_DONOR_DIR,
        DEFAULT_PARENT_MANIFEST,
        DEFAULT_WHISPER_DIR,
        build_omni_modal_model,
        load_warmstart_model_weights,
        resolve_chat_stop_ids,
    )
    from src.rlvr_core import sharded_selected_logprobs
    from src.sft_loss_mask import encode_assistant_only_episode
    from src.cpt_streams import (
        DEFAULT_EOS_ID,
        build_eos_isolated_pt_batch,
    )
    from tools.infer_omni_modal import _maybe_attach_checkpoint_moe
    from tools.prepare_omni_dataset import load_omni_tokenizer

    dev = torch.device(device_str)
    tokenizer = load_omni_tokenizer()
    stop_ids, _ = resolve_chat_stop_ids(tokenizer)

    omni = build_omni_modal_model(
        parent_manifest=DEFAULT_PARENT_MANIFEST,
        donor_dir=DEFAULT_DONOR_DIR,
        whisper_dir=DEFAULT_WHISPER_DIR,
        device=dev,
        long_context_chunking=False,
    )
    _maybe_attach_checkpoint_moe(checkpoint_dir, omni.engine)
    n_loaded = load_warmstart_model_weights(checkpoint_dir, omni)
    omni.eval()
    engine = omni.engine
    weight = engine.core.embed_tokens.weight

    report: dict[str, Any] = {
        "checkpoint": str(checkpoint_dir),
        "tensors_loaded": n_loaded,
        "ks": list(ks),
    }

    # 1. CPT Validation Stratified NLL + Hard-Token Quantiles + Fixed-Point Convergence + Memory Ablation
    if (pt_shards_dir / "manifest.json").is_file():
        val_manifest = json.loads((pt_shards_dir / "manifest.json").read_text(encoding="utf-8"))
        val_mmap = np.memmap(pt_shards_dir / val_manifest["val_shard"]["file"], dtype=np.uint32, mode="r")
        eos_id = int(val_manifest.get("eos_id", DEFAULT_EOS_ID))
        val_total = len(val_mmap)
        n_chunks, seq_len = 8, 8192
        stride = max(1, (val_total - seq_len - 1) // n_chunks)
        chunks = [
            np.array(val_mmap[i * stride : i * stride + seq_len + 1], dtype=np.int64)
            for i in range(n_chunks)
        ]

        eval_modes: list[tuple[str, int, float]] = [(str(k), int(k), 0.0) for k in ks]
        if adaptive_eps > 0.0:
            eval_modes.append(("adaptive", int(adaptive_max_k), float(adaptive_eps)))

        nll_by_mode: dict[str, torch.Tensor] = {}
        deltas_by_mode: dict[str, list[float]] = {}
        mean_loops_by_mode: dict[str, float] = {}
        with torch.no_grad():
            for mode_label, k_lim, eps_val in eval_modes:
                engine.sweep2_num_loops = int(k_lim)
                engine.sweep2_early_stop_eps = float(eps_val)
                parts = []
                delta_acc: list[list[float]] = []
                tok_loop_weighted = 0.0
                tok_count_total = 0
                for arr in chunks:
                    inp = torch.from_numpy(arr[:-1]).to(dev, dtype=torch.long)
                    tgt = torch.from_numpy(arr[1:]).to(dev, dtype=torch.long)
                    packed, pred_mask = build_eos_isolated_pt_batch(inp, eos_id, dev)
                    sched = build_sweep2_schedule(packed, pred_mask)
                    h = engine.forward_packed(packed, sched, input_ids=inp)
                    nll = -sharded_selected_logprobs(h[sched.loss_subindices], tgt[pred_mask], weight)
                    parts.append(nll.cpu())
                    n_cur = int(nll.numel())
                    tok_loop_weighted += float(engine.last_sweep2_mean_token_loops) * n_cur
                    tok_count_total += n_cur
                    if engine.last_sweep2_loop_deltas:
                        delta_acc.append(list(engine.last_sweep2_loop_deltas))
                nll_by_mode[mode_label] = torch.cat(parts, dim=0)
                mean_loops_by_mode[mode_label] = round(tok_loop_weighted / max(tok_count_total, 1), 4)
                if delta_acc:
                    min_d = min(len(row) for row in delta_acc)
                    deltas_by_mode[mode_label] = [
                        round(sum(row[j] for row in delta_acc) / len(delta_acc), 6)
                        for j in range(min_d)
                    ]

            # MemoryCell causal ablation at K=2
            engine.sweep2_num_loops = 2 if 2 in ks else ks[0]
            engine.sweep2_early_stop_eps = 0.0
            saved_alpha = engine.alpha
            engine.alpha = 0.0
            bypass_parts = []
            for arr in chunks:
                inp = torch.from_numpy(arr[:-1]).to(dev, dtype=torch.long)
                tgt = torch.from_numpy(arr[1:]).to(dev, dtype=torch.long)
                packed, pred_mask = build_eos_isolated_pt_batch(inp, eos_id, dev)
                sched = build_sweep2_schedule(packed, pred_mask)
                h = engine.forward_packed(packed, sched, input_ids=inp)
                bypass_parts.append(
                    (-sharded_selected_logprobs(h[sched.loss_subindices], tgt[pred_mask], weight)).cpu()
                )
            engine.alpha = saved_alpha
            bypass_nll = float(torch.cat(bypass_parts, dim=0).mean().item())

        base_nll = nll_by_mode[str(ks[0])]
        n_tok = int(base_nll.numel())
        _, sorted_idx = torch.sort(base_nll, descending=True)
        top10_idx = sorted_idx[: max(1, n_tok // 10)]
        top5_idx = sorted_idx[: max(1, n_tok // 20)]
        top1_idx = sorted_idx[: max(1, n_tok // 100)]

        cpt_val_summary: dict[str, Any] = {"total_tokens": n_tok, "by_k": {}}
        for mode_label, _, _ in eval_modes:
            vec = nll_by_mode[mode_label]
            mean_all = float(vec.mean().item())
            cpt_val_summary["by_k"][mode_label] = {
                "all_nll": round(mean_all, 5),
                "all_ppl": round(math.exp(min(mean_all, 20.0)), 4),
                "top10pct_hard_nll": round(float(vec[top10_idx].mean().item()), 5),
                "top5pct_hard_nll": round(float(vec[top5_idx].mean().item()), 5),
                "top1pct_hard_nll": round(float(vec[top1_idx].mean().item()), 5),
                "mean_token_loops": mean_loops_by_mode[mode_label],
                "loop_residual_deltas": deltas_by_mode.get(mode_label, []),
            }
        ref_k = 2 if 2 in ks else ks[0]
        full_ref_nll = float(nll_by_mode[str(ref_k)].mean().item())
        cpt_val_summary["memory_ablation_at_k" + str(ref_k)] = {
            "full_nll": round(full_ref_nll, 5),
            "full_ppl": round(math.exp(min(full_ref_nll, 20.0)), 4),
            "bypass_alpha0_nll": round(bypass_nll, 5),
            "bypass_alpha0_ppl": round(math.exp(min(bypass_nll, 20.0)), 4),
            "delta_ppl_without_memory": round(
                math.exp(min(bypass_nll, 20.0)) - math.exp(min(full_ref_nll, 20.0)), 4
            ),
        }
        report["cpt_val_stratified"] = cpt_val_summary

    # 2. SFT v3 Val Assistant-Only Stratified NLL (before SFT v3 training baseline)
    if sft_val_jsonl.is_file():
        sft_batches: list[tuple[torch.Tensor, Any, Any, torch.Tensor]] = []
        ep_ids_acc: list[torch.Tensor] = []
        ep_masks_acc: list[torch.Tensor] = []
        lens_acc: list[int] = []
        cur_tot = 0
        with sft_val_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(sft_batches) >= 12:
                    break
                if not line.strip():
                    continue
                rec = json.loads(line)
                try:
                    ep = encode_assistant_only_episode(
                        tokenizer, rec.get("messages") or [], forbid_explicit_cot=True
                    )
                except Exception:
                    continue
                ln = len(ep.input_ids)
                if ln < 2 or ln > 8192 or not any(ep.target_mask):
                    continue
                if lens_acc and cur_tot + ln > 8192:
                    flat_ids = torch.cat(ep_ids_acc, dim=0)
                    flat_mask = torch.cat(ep_masks_acc, dim=0)
                    cu = [0]
                    for l_i in lens_acc:
                        cu.append(cu[-1] + l_i)
                    pm, tg = _extract_episode_targets(flat_ids, flat_mask, cu)
                    if tg.numel() > 0:
                        sft_batches.append((flat_ids, lens_acc, pm, tg))
                    ep_ids_acc, ep_masks_acc, lens_acc, cur_tot = [], [], [], 0
                ep_ids_acc.append(torch.tensor(ep.input_ids, dtype=torch.long))
                ep_masks_acc.append(torch.tensor(ep.target_mask, dtype=torch.bool))
                lens_acc.append(ln)
                cur_tot += ln

        if sft_batches:
            eval_modes_sft: list[tuple[str, int, float]] = [(str(k), int(k), 0.0) for k in ks]
            if adaptive_eps > 0.0:
                eval_modes_sft.append(("adaptive", int(adaptive_max_k), float(adaptive_eps)))
            sft_nll_by_mode: dict[str, torch.Tensor] = {}
            sft_loops_by_mode: dict[str, float] = {}
            with torch.no_grad():
                for mode_label, k_lim, eps_val in eval_modes_sft:
                    engine.sweep2_num_loops = int(k_lim)
                    engine.sweep2_early_stop_eps = float(eps_val)
                    parts = []
                    tok_loop_w = 0.0
                    tok_cnt = 0
                    for flat_ids, lens, pm, tg in sft_batches:
                        inp_g = flat_ids.to(dev, dtype=torch.long)
                        pm_g = pm.to(dev, dtype=torch.bool)
                        tg_g = tg.to(dev, dtype=torch.long)
                        pk = build_packed_metadata(lens, dev)
                        sc = build_sweep2_schedule(pk, pm_g)
                        h = engine.forward_packed(pk, sc, input_ids=inp_g)
                        nll_b = -sharded_selected_logprobs(h[sc.loss_subindices], tg_g, weight)
                        parts.append(nll_b.cpu())
                        n_c = int(nll_b.numel())
                        tok_loop_w += float(engine.last_sweep2_mean_token_loops) * n_c
                        tok_cnt += n_c
                    sft_nll_by_mode[mode_label] = torch.cat(parts, dim=0)
                    sft_loops_by_mode[mode_label] = round(tok_loop_w / max(tok_cnt, 1), 4)

            s_base = sft_nll_by_mode[str(ks[0])]
            s_ntok = int(s_base.numel())
            _, s_ord = torch.sort(s_base, descending=True)
            s_top5 = s_ord[: max(1, s_ntok // 20)]
            s_top1 = s_ord[: max(1, s_ntok // 100)]
            sft_summary: dict[str, Any] = {"supervised_assistant_tokens": s_ntok, "by_k": {}}
            for mode_label, _, _ in eval_modes_sft:
                vec = sft_nll_by_mode[mode_label]
                m_all = float(vec.mean().item())
                sft_summary["by_k"][mode_label] = {
                    "all_nll": round(m_all, 5),
                    "all_ppl": round(math.exp(min(m_all, 20.0)), 4),
                    "top5pct_hard_nll": round(float(vec[s_top5].mean().item()), 5),
                    "top1pct_hard_nll": round(float(vec[s_top1].mean().item()), 5),
                    "mean_token_loops": sft_loops_by_mode[mode_label],
                }
            report["sft_v3_val_assistant_only"] = sft_summary

    # 3. Circuit-Complexity Depth Probes across K + Adaptive-K
    engine.configure_long_context_chunking(True)
    prompt_ids_list = [
        tokenizer.encode(
            f"<|im_start|>user\n{t.prompt}<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        )
        for t in suite
    ]
    circuit_modes: list[tuple[str, int, float]] = [(str(k), int(k), 0.0) for k in ks]
    if adaptive_eps > 0.0:
        circuit_modes.append(("adaptive", int(adaptive_max_k), float(adaptive_eps)))
    circuit_by_k: dict[str, Any] = {}
    for mode_label, k_lim, eps_val in circuit_modes:
        engine.sweep2_num_loops = int(k_lim)
        engine.sweep2_early_stop_eps = float(eps_val)
        t0 = time.monotonic()
        scores_by_cell: dict[str, list[float]] = {}
        scores_by_fam: dict[str, list[float]] = {}
        all_scores: list[float] = []
        with torch.no_grad():
            for st in range(0, len(suite), batch_size):
                sub_tasks = suite[st : st + batch_size]
                sub_prompts = prompt_ids_list[st : st + batch_size]
                out = generate_batch(
                    omni,
                    sub_prompts,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    stop_ids=stop_ids,
                    decode_cache="incremental",
                )
                for task, g_ids in zip(sub_tasks, out["token_ids"]):
                    body = list(g_ids)
                    if body and body[-1] in stop_ids:
                        body = body[:-1]
                    txt = tokenizer.decode(body, skip_special_tokens=True)
                    sc = score_circuit_response(task, txt)
                    all_scores.append(sc)
                    scores_by_fam.setdefault(task.family, []).append(sc)
                    scores_by_cell.setdefault(f"{task.family}_d{task.depth}", []).append(sc)
        dt = time.monotonic() - t0
        circuit_by_k[mode_label] = {
            "overall_acc": round(sum(all_scores) / max(1, len(all_scores)), 4),
            "by_family": {
                f: round(sum(v) / len(v), 4) for f, v in sorted(scores_by_fam.items())
            },
            "by_cell": {
                c: round(sum(v) / len(v), 4) for c, v in sorted(scores_by_cell.items())
            },
            "elapsed_s": round(dt, 2),
        }
    engine.sweep2_early_stop_eps = 0.0
    report["circuit_probes"] = circuit_by_k
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Circuit-complexity depth benchmark generator/evaluator.")
    parser.add_argument("--self-test", action="store_true", help="Verify generators and print sample tasks.")
    parser.add_argument("--per-cell", type=int, default=20)
    parser.add_argument("--out-jsonl", type=str, default="")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--ks", type=str, default="1,2,4")
    parser.add_argument("--adaptive-eps", type=float, default=0.025)
    parser.add_argument("--adaptive-max-k", type=int, default=4)
    parser.add_argument(
        "--pt-shards-dir",
        type=Path,
        default=runtime.CPT_DIR,
    )
    parser.add_argument(
        "--sft-val-jsonl",
        type=Path,
        default=runtime.SFT_V3_DIR / "val.jsonl",
    )
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    suite = build_circuit_suite(per_cell=args.per_cell)
    if args.out_jsonl:
        with open(args.out_jsonl, "w", encoding="utf-8") as f:
            for t in suite:
                f.write(json.dumps(t.__dict__, ensure_ascii=False) + "\n")
        print(f"Wrote {len(suite)} circuit tasks to {args.out_jsonl}")

    if args.checkpoint_dir is not None:
        ks = tuple(int(x.strip()) for x in args.ks.split(",") if x.strip())
        rep = run_live_checkpoint_eval(
            args.checkpoint_dir,
            suite=suite,
            ks=ks,
            pt_shards_dir=args.pt_shards_dir,
            sft_val_jsonl=args.sft_val_jsonl,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            adaptive_eps=args.adaptive_eps,
            adaptive_max_k=args.adaptive_max_k,
        )
        txt = json.dumps(rep, indent=2, ensure_ascii=False)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return

    if args.self_test or not args.out_jsonl:
        by_fam: dict[str, int] = {}
        for t in suite:
            by_fam[t.family] = by_fam.get(t.family, 0) + 1
        print(f"Generated {len(suite)} tasks: {by_fam}")
        for fam in ("carry_mod_chain", "s5_word_problem", "prolog_horn_chain"):
            ex = next(t for t in suite if t.family == fam and t.depth == 4)
            print(f"\n--- Sample [{fam}, depth=4] ---")
            print(ex.prompt)
            print(f"Answer: {ex.answer}")


if __name__ == "__main__":
    main()

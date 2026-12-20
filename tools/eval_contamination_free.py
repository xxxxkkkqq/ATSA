# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unified contamination-free & architectural evaluation harness across Omni stages and Qwen3.5.

Evaluates `stage1`, `omni` (dense 376-tensor & MoE 401-tensor checkpoints), `hf_nothink`
(`Qwen/Qwen3.5-0.8B` `enable_thinking=False`), and `hf_think` (`Qwen/Qwen3.5-0.8B`
`enable_thinking=True`) under identical deterministic verifiers across:

  1. 2026 Math Competitions (`matharena_2026`: AIME 2026, HMMT Feb 2026, SmallMath 2026).
  2. Symbolic Perturbation Robustness (`gsm_symbolic`: `main` vs `p1` vs `p2` & template std).
  3. Dynamic Post-Cutoff Math & Reasoning (`livebench_postcutoff`).
  4. Post-Cutoff Code Generation (`livecodebench_v5_v6`: AtCoder `stdin` & LeetCode `functional`).
  5. Formal Lean 4 Verification (`lean4_verina_2026`: ICLR 2026 `sunblaze-ucb/verina`).
  6. Vision-Indispensable Multimodal Reasoning (`vision_indispensable`: MMStar, CharXiv, MMMU-Pro 10-opt).
  7. Multi-Turn Sandboxed Agentic Generalization (`phase-4b-agentic/tasks-eval.jsonl` across
     in-distribution and unseen OOD protocol x OS x tool-alias `HarnessSpec` environments).
  8. Architectural `MemoryCell` Noisy Multi-Hop State Tracking (`--run-memory-probe`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runtime_config as runtime  # noqa: E402
from src.agentic_rl import (  # noqa: E402
    DEFAULT_KNOWLEDGE_DB,
    AsyncMicroSandboxPool,
    HarnessSpec,
    OfflineKnowledgeSearch,
    format_search_serp,
    parse_harness_action,
    render_harness_system_prompt,
    score_agentic_episode,
)
from src.contamination_free_benchmarks import (  # noqa: E402
    DEFAULT_PREPARED_BENCHMARKS_DIR,
    OOD_AGENTIC_HARNESSES,
    SUITE_FILENAMES,
    summarize_gsm_symbolic_scores,
)
from src.phase_trainer_common import (  # noqa: E402
    DEFAULT_DONOR_DIR,
    DEFAULT_PARENT_MANIFEST,
    DEFAULT_WHISPER_DIR,
    build_omni_modal_model,
    load_warmstart_model_weights,
    resolve_chat_stop_ids,
)
from src.rlvr_verifiers import has_explicit_cot_leak  # noqa: E402
from stages.stage4_rl.train_4a_rlvr import encode_prompt_prefix, load_verifiable_tasks_jsonl  # noqa: E402
from tools.eval_stage_progression import (  # noqa: E402
    BOILERPLATE_OPENING_RE,
    DEFAULT_PHASE4B_EVAL,
    TargetModelSpec,
    _generate_omni_greedy,
    parse_model_spec,
    score_external_or_internal_task,
    strip_completed_think_prefix,
)
from tools.infer_omni_modal import _maybe_attach_checkpoint_moe  # noqa: E402


def load_benchmark_suites(
    benchmarks_dir: Path,
    suite_names: list[str],
    *,
    max_per_subset: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load selected prepared benchmark suites with optional deterministic per-subset cap."""
    loaded: dict[str, list[dict[str, Any]]] = {}
    for name in suite_names:
        if name not in SUITE_FILENAMES:
            raise ValueError(f"unknown suite {name!r}; expected one of {sorted(SUITE_FILENAMES)}")
        fpath = benchmarks_dir / SUITE_FILENAMES[name]
        if not fpath.is_file():
            raise FileNotFoundError(
                f"prepared benchmark suite missing: {fpath} "
                "(run tools/prepare_contamination_free_benchmarks.py first)"
            )
        buckets: dict[str, list[dict[str, Any]]] = {}
        with fpath.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                sub = str(row.get("subset") or name)
                buckets.setdefault(sub, []).append(row)
        selected: list[dict[str, Any]] = []
        for sub in sorted(buckets):
            rows = buckets[sub]
            selected.extend(rows[:max_per_subset] if max_per_subset is not None else rows)
        loaded[name] = selected
    return loaded


def _summarize_suite_generations(
    suite_name: str,
    raw_generations: list[tuple[dict[str, Any], str, list[int], float]],
    *,
    allow_explicit_think: bool,
    sample_per_subset: int,
    verifier_pool: ThreadPoolExecutor,
) -> dict[str, Any]:
    if not raw_generations:
        return {"count": 0, "pass1": 0.0, "by_subset": {}}

    futs = [
        verifier_pool.submit(
            score_external_or_internal_task,
            task,
            txt,
            g_ids,
            allow_explicit_think=allow_explicit_think,
        )
        for task, txt, g_ids, _ in raw_generations
    ]
    scores = [float(f.result()) for f in futs]

    by_subset: dict[str, list[float]] = {}
    samples_by_subset: dict[str, list[dict[str, Any]]] = {}
    leaks = 0
    boiler = 0
    total_toks = 0
    total_sec = 0.0

    for (task, txt, g_ids, dt), sc in zip(raw_generations, scores):
        sub = str(task.get("subset") or suite_name)
        by_subset.setdefault(sub, []).append(sc)
        if has_explicit_cot_leak(txt, g_ids):
            leaks += 1
        visible = strip_completed_think_prefix(txt) if allow_explicit_think else txt
        if BOILERPLATE_OPENING_RE.search(visible):
            boiler += 1
        total_toks += len(g_ids)
        total_sec += dt

        sub_samples = samples_by_subset.setdefault(sub, [])
        if len(sub_samples) < sample_per_subset:
            sub_samples.append(
                {
                    "task_id": task.get("task_id"),
                    "subset": sub,
                    "score": sc,
                    "gen_tokens": len(g_ids),
                    "latency_s": round(dt, 3),
                    "gold_preview": str(task.get("gold_answer") or "(formal/code)")[:100],
                    "response_preview": txt[:400],
                }
            )

    n = len(scores)
    summary: dict[str, Any] = {
        "count": n,
        "pass1": sum(scores) / n,
        "by_subset": {k: sum(v) / len(v) for k, v in sorted(by_subset.items())},
        "subset_counts": {k: len(v) for k, v in sorted(by_subset.items())},
        "mean_gen_tokens": total_toks / n,
        "mean_latency_s": total_sec / n,
        "cot_leak_rate": leaks / n,
        "boilerplate_rate": boiler / n,
        "samples": [s for _, items in sorted(samples_by_subset.items()) for s in items],
    }
    if suite_name == "gsm_symbolic":
        summary["symbolic_robustness"] = summarize_gsm_symbolic_scores(
            [t for t, _, _, _ in raw_generations], scores
        )
    return summary


def evaluate_omni_suite(
    omni: Any,
    tokenizer: Any,
    media: Any,
    suite_name: str,
    tasks: list[dict[str, Any]],
    *,
    batch_size: int,
    max_prompt_tokens: int,
    max_new_tokens: int,
    max_image_dim: int,
    sample_per_subset: int,
    device: Any,
    verifier_pool: ThreadPoolExecutor,
) -> dict[str, Any]:
    """Evaluate `OmniModalModel` using batched incremental decode for text and 3D-RoPE for vision."""
    import torch
    from src.omni_data import VISION_ANCHORS, decode_image_bytes
    from src.omni_inference import generate_batch
    from src.omni_vision import IMAGE_PAD_ID

    omni.eval()
    stop_ids, _ = resolve_chat_stop_ids(tokenizer)
    text_tasks = [t for t in tasks if not t.get("media_refs")]
    mm_tasks = [t for t in tasks if t.get("media_refs")]
    raw_generations: list[tuple[dict[str, Any], str, list[int], float]] = []

    with torch.no_grad():
        # Fast batched incremental W=1 SweepDecodeCache generation for text tasks
        bs = max(1, int(batch_size))
        for start in range(0, len(text_tasks), bs):
            chunk = text_tasks[start : start + bs]
            prompts = [encode_prompt_prefix(tokenizer, t["prompt"], max_prompt_tokens) for t in chunk]
            t0 = time.monotonic()
            gen_batch = generate_batch(
                omni,
                prompts,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                stop_ids=stop_ids,
                decode_cache="incremental",
            )
            per_item_dt = (time.monotonic() - t0) / max(len(chunk), 1)
            for task, gen_seq in zip(chunk, gen_batch["token_ids"]):
                gen_ids = list(gen_seq)
                body_ids = gen_ids[:-1] if (gen_ids and gen_ids[-1] in stop_ids) else gen_ids
                resp_txt = tokenizer.decode(body_ids, skip_special_tokens=False)
                raw_generations.append((task, resp_txt, gen_ids, per_item_dt))

        # Full 3D-RoPE sensory-reader forward for single- & multi-image vision tasks
        for task in mm_tasks:
            t0 = time.monotonic()
            prompt_ids = encode_prompt_prefix(tokenizer, task["prompt"], max_prompt_tokens)
            refs = [r for r in (task.get("media_refs") or []) if r.get("type") == "image"]
            prompt_t = torch.tensor(prompt_ids, dtype=torch.long)
            img_pads = torch.nonzero(prompt_t == IMAGE_PAD_ID, as_tuple=False).flatten()
            vision_out = None
            n_usable = min(len(refs), int(img_pads.numel()) // VISION_ANCHORS)
            if n_usable > 0:
                v_tensors = []
                v_eps = []
                v_fvis = []
                for idx in range(n_usable):
                    first_vis = int(img_pads[idx * VISION_ANCHORS].item())
                    raw_bytes = media.fetch_image_bytes(refs[idx])
                    v_tensors.append(decode_image_bytes(raw_bytes, device=device, max_dim=max_image_dim))
                    v_eps.append(0)
                    v_fvis.append(first_vis)
                vision_out = omni.vision.forward_items(
                    videos_or_images=v_tensors,
                    episode_ids=v_eps,
                    first_visible=v_fvis,
                )

            gen_ids = _generate_omni_greedy(
                omni,
                prompt_ids,
                vision_out=vision_out,
                max_new_tokens=max_new_tokens,
                stop_ids=stop_ids,
                device=device,
            )
            dt = time.monotonic() - t0
            body_ids = gen_ids[:-1] if (gen_ids and gen_ids[-1] in stop_ids) else gen_ids
            resp_txt = tokenizer.decode(body_ids, skip_special_tokens=False)
            raw_generations.append((task, resp_txt, gen_ids, dt))

    return _summarize_suite_generations(
        suite_name,
        raw_generations,
        allow_explicit_think=False,
        sample_per_subset=sample_per_subset,
        verifier_pool=verifier_pool,
    )


def load_hf_reference_model_and_processor(repo_or_dir: str, device: Any) -> tuple[Any, Any, Any]:
    """Load `Qwen/Qwen3.5-0.8B` (or any HF multimodal/causal baseline) once for all suites."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_or_dir)
    processor = None
    try:
        processor = AutoProcessor.from_pretrained(repo_or_dir)
        model = AutoModelForImageTextToText.from_pretrained(
            repo_or_dir,
            dtype=torch.bfloat16,
        ).to(device=device)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            repo_or_dir,
            dtype=torch.bfloat16,
        ).to(device=device)
    model.eval()
    return model, tok, processor


def evaluate_hf_suite(
    model: Any,
    tok: Any,
    processor: Any,
    media: Any,
    suite_name: str,
    tasks: list[dict[str, Any]],
    *,
    batch_size: int = 8,
    enable_thinking: bool,
    max_prompt_tokens: int,
    max_new_tokens: int,
    max_image_dim: int,
    sample_per_subset: int,
    device: Any,
    verifier_pool: ThreadPoolExecutor,
) -> dict[str, Any]:
    """Evaluate HF baseline (`hf_nothink` / `hf_think`) across batched text AND multimodal vision tasks."""
    from PIL import Image
    import torch

    stop_ids, _ = resolve_chat_stop_ids(tok)
    pad_id = int(tok.eos_token_id)
    raw_generations: list[tuple[dict[str, Any], str, list[int], float]] = []
    text_tasks = [
        t
        for t in tasks
        if not (processor is not None and any(r.get("type") == "image" for r in (t.get("media_refs") or [])))
    ]
    mm_tasks = [
        t
        for t in tasks
        if processor is not None and any(r.get("type") == "image" for r in (t.get("media_refs") or []))
    ]

    with torch.no_grad():
        bs = max(1, int(batch_size))
        for start in range(0, len(text_tasks), bs):
            chunk = text_tasks[start : start + bs]
            prompt_id_rows: list[list[int]] = []
            for task in chunk:
                msgs = [{"role": "user", "content": task["prompt"].strip()}]
                try:
                    rendered = tok.apply_chat_template(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                    p_ids = tok.encode(rendered, add_special_tokens=False)[-max_prompt_tokens:]
                except (TypeError, ValueError, RuntimeError):
                    p_ids = encode_prompt_prefix(tok, task["prompt"], max_prompt_tokens)
                prompt_id_rows.append(p_ids)

            max_p_len = max(len(r) for r in prompt_id_rows)
            inp_rows = [[pad_id] * (max_p_len - len(r)) + r for r in prompt_id_rows]
            attn_rows = [[0] * (max_p_len - len(r)) + [1] * len(r) for r in prompt_id_rows]
            inp = torch.tensor(inp_rows, dtype=torch.long, device=device)
            attn = torch.tensor(attn_rows, dtype=torch.long, device=device)

            t0 = time.monotonic()
            out = model.generate(
                input_ids=inp,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=sorted(stop_ids),
                pad_token_id=pad_id,
            )
            per_item_dt = (time.monotonic() - t0) / max(len(chunk), 1)
            for row_idx, task in enumerate(chunk):
                raw_row = out[row_idx, max_p_len:].tolist()
                stop_pos = next((i for i, tid in enumerate(raw_row) if tid in stop_ids), len(raw_row))
                gen_ids = raw_row[: stop_pos + 1] if stop_pos < len(raw_row) else raw_row
                body_ids = raw_row[:stop_pos]
                resp_txt = tok.decode(body_ids, skip_special_tokens=False)
                if enable_thinking and not resp_txt.lstrip().startswith("<think>"):
                    resp_txt = "<think>\n" + resp_txt
                raw_generations.append((task, resp_txt, gen_ids, per_item_dt))

        for task in mm_tasks:
            t0 = time.monotonic()
            refs = [r for r in (task.get("media_refs") or []) if r.get("type") == "image"]
            pil_images = []
            for ref in refs:
                img = Image.open(io.BytesIO(media.fetch_image_bytes(ref))).convert("RGB")
                if max(img.size) > max_image_dim:
                    img.thumbnail((max_image_dim, max_image_dim), Image.Resampling.BICUBIC)
                pil_images.append(img)
            user_text = str(task.get("hf_text") or task["prompt"]).strip()
            content: list[dict[str, Any]] = [{"type": "image"} for _ in pil_images]
            content.append({"type": "text", "text": user_text})
            msgs = [{"role": "user", "content": content}]
            rendered = processor.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            model_inputs = processor(
                text=[rendered],
                images=pil_images,
                return_tensors="pt",
            ).to(device=device)
            prompt_len = int(model_inputs["input_ids"].shape[1])
            out = model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=sorted(stop_ids),
                pad_token_id=pad_id,
            )
            raw_row = out[0, prompt_len:].tolist()
            stop_pos = next((i for i, tid in enumerate(raw_row) if tid in stop_ids), len(raw_row))
            gen_ids = raw_row[: stop_pos + 1] if stop_pos < len(raw_row) else raw_row
            body_ids = raw_row[:stop_pos]
            dt = time.monotonic() - t0
            resp_txt = tok.decode(body_ids, skip_special_tokens=False)
            if enable_thinking and not resp_txt.lstrip().startswith("<think>"):
                resp_txt = "<think>\n" + resp_txt
            raw_generations.append((task, resp_txt, gen_ids, dt))

    return _summarize_suite_generations(
        suite_name,
        raw_generations,
        allow_explicit_think=enable_thinking,
        sample_per_subset=sample_per_subset,
        verifier_pool=verifier_pool,
    )


def evaluate_agentic_with_harness(
    generate_turn_fn: Any,
    tasks: list[dict[str, Any]],
    harness: HarnessSpec,
    *,
    allow_explicit_think: bool,
    kb: OfflineKnowledgeSearch | None,
    sandbox_pool: AsyncMicroSandboxPool,
    max_turns: int = 5,
    generate_turns_batch_fn: Any | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate multi-turn tool-use episodes under any `HarnessSpec` (ID or unseen OOD)."""
    sys_text = render_harness_system_prompt(harness)
    per_family: dict[str, list[float]] = {}
    total_turns = 0
    total_runs = 0
    total_searches = 0
    leaks = 0

    if generate_turns_batch_fn is not None and batch_size > 1:
        bs = max(1, int(batch_size))
        for start in range(0, len(tasks), bs):
            wave_tasks = tasks[start : start + bs]
            states: list[dict[str, Any]] = [
                {
                    "task": task,
                    "messages": [
                        {"role": "system", "content": sys_text},
                        {"role": "user", "content": task["prompt"].strip()},
                    ],
                    "raw_turns": [],
                    "clean_turns": [],
                    "submitted": [],
                    "num_searches": 0,
                    "done": False,
                }
                for task in wave_tasks
            ]
            for turn_i in range(max_turns):
                active = [st for st in states if not st["done"]]
                if not active:
                    break
                turn_outputs = generate_turns_batch_fn([st["messages"] for st in active])
                pending_python: list[tuple[dict[str, Any], Any]] = []
                immediate_obs: list[tuple[dict[str, Any], str, str]] = []
                for st, turn_txt in zip(active, turn_outputs):
                    if turn_txt is None:
                        st["done"] = True
                        continue
                    st["raw_turns"].append(turn_txt)
                    action_txt = (
                        strip_completed_think_prefix(turn_txt) if allow_explicit_think else turn_txt
                    )
                    st["clean_turns"].append(action_txt)
                    st["messages"].append({"role": "assistant", "content": action_txt})

                    parsed = parse_harness_action(action_txt, harness)
                    if parsed.kind == "submit_answer":
                        st["submitted"].append(parsed.payload)
                        st["done"] = True
                    elif turn_i + 1 >= max_turns:
                        st["done"] = True
                    elif parsed.kind == "run_python":
                        total_runs += 1
                        fut = sandbox_pool.submit_python(
                            parsed.payload, harness, timeout_seconds=2.5
                        )
                        pending_python.append((st, fut))
                    elif parsed.kind == "search_docs":
                        st["num_searches"] += 1
                        hits = kb.search(parsed.payload, top_k=3) if kb is not None else []
                        obs_body = format_search_serp(parsed.payload, hits)
                        immediate_obs.append((st, "Search Results", obs_body))
                    else:
                        obs_body = parsed.error or "Invalid tool call."
                        immediate_obs.append((st, "Protocol Error", obs_body))

                for st, fut in pending_python:
                    immediate_obs.append((st, "Sandbox Output", fut.result(timeout=8.0)))
                for st, obs_hdr, obs_body in immediate_obs:
                    st["messages"].append(
                        {"role": "user", "content": f"[{obs_hdr}]\n{obs_body.strip()}"}
                    )

            for st in states:
                task = st["task"]
                raw_turns = st["raw_turns"]
                clean_turns = st["clean_turns"]
                if any(has_explicit_cot_leak(t) for t in raw_turns):
                    leaks += 1
                scored_turns = clean_turns if allow_explicit_think else raw_turns
                total_turns += len(raw_turns)
                total_searches += st["num_searches"]
                verifier_kind = str(task.get("verifier") or "math")
                score = score_agentic_episode(
                    submitted_answers=st["submitted"],
                    gold_answer=str(task.get("gold_answer") or ""),
                    num_searches=st["num_searches"],
                    assistant_turns=scored_turns,
                    verifier=verifier_kind,
                    test_code=str(task.get("test_code") or ""),
                    search_toll=0.0,
                    min_correct_reward=1.0,
                )
                fam = str(task.get("agentic_family") or verifier_kind)
                per_family.setdefault(fam, []).append(score)
    else:
        for task in tasks:
            messages: list[dict[str, str]] = [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": task["prompt"].strip()},
            ]
            raw_turns = []
            clean_turns = []
            submitted: list[str] = []
            num_searches = 0

            for turn_i in range(max_turns):
                turn_txt = generate_turn_fn(messages)
                if turn_txt is None:
                    break
                raw_turns.append(turn_txt)
                action_txt = (
                    strip_completed_think_prefix(turn_txt) if allow_explicit_think else turn_txt
                )
                clean_turns.append(action_txt)
                messages.append({"role": "assistant", "content": action_txt})

                parsed = parse_harness_action(action_txt, harness)
                if parsed.kind == "submit_answer":
                    submitted.append(parsed.payload)
                    break
                if turn_i + 1 >= max_turns:
                    break
                if parsed.kind == "run_python":
                    total_runs += 1
                    obs_body = sandbox_pool.submit_python(
                        parsed.payload, harness, timeout_seconds=2.5
                    ).result(timeout=6.0)
                    obs_hdr = "Sandbox Output"
                elif parsed.kind == "search_docs":
                    num_searches += 1
                    hits = kb.search(parsed.payload, top_k=3) if kb is not None else []
                    obs_body = format_search_serp(parsed.payload, hits)
                    obs_hdr = "Search Results"
                else:
                    obs_body = parsed.error or "Invalid tool call."
                    obs_hdr = "Protocol Error"

                messages.append({"role": "user", "content": f"[{obs_hdr}]\n{obs_body.strip()}"})

            if any(has_explicit_cot_leak(t) for t in raw_turns):
                leaks += 1
            scored_turns = clean_turns if allow_explicit_think else raw_turns
            total_turns += len(raw_turns)
            total_searches += num_searches
            verifier_kind = str(task.get("verifier") or "math")
            score = score_agentic_episode(
                submitted_answers=submitted,
                gold_answer=str(task.get("gold_answer") or ""),
                num_searches=num_searches,
                assistant_turns=scored_turns,
                verifier=verifier_kind,
                test_code=str(task.get("test_code") or ""),
                search_toll=0.0,
                min_correct_reward=1.0,
            )
            fam = str(task.get("agentic_family") or verifier_kind)
            per_family.setdefault(fam, []).append(score)

    all_scores = [s for vals in per_family.values() for s in vals]
    n = max(len(all_scores), 1)
    return {
        "count": len(all_scores),
        "pass1": sum(all_scores) / n,
        "by_family": {k: sum(v) / len(v) for k, v in sorted(per_family.items())},
        "mean_turns": total_turns / n,
        "mean_python_runs": total_runs / n,
        "mean_searches": total_searches / n,
        "cot_leak_rate": leaks / n,
    }


def render_contamination_free_markdown(
    results: list[dict[str, Any]],
    suite_names: list[str],
) -> str:
    """Render publication-ready Markdown tables across all evaluated pillars."""
    def _pct(val: float | None) -> str:
        return f"{val * 100:.1f}%" if val is not None else "—"

    lines = [
        "# Contamination-Free Post-Cutoff & Architectural Benchmark Report",
        "",
        "## 1. Main Contamination-Free Suite Scoreboard (`pass@1`)",
        "",
    ]
    hdr = ["Model"] + [f"`{s}`" for s in suite_names] + ["Avg Toks", "`<think>` Rate"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|---" + "|---:" * (len(hdr) - 1) + "|")

    for row in results:
        suites = row.get("suites") or {}
        cells = [f"`{row['label']}`"]
        tok_vals: list[float] = []
        leak_vals: list[float] = []
        for s in suite_names:
            st = suites.get(s)
            if st and st.get("count", 0) > 0:
                cells.append(_pct(st.get("pass1")))
                tok_vals.append(float(st.get("mean_gen_tokens", 0.0)))
                leak_vals.append(float(st.get("cot_leak_rate", 0.0)))
            else:
                cells.append("—")
        avg_tok = sum(tok_vals) / len(tok_vals) if tok_vals else 0.0
        avg_leak = sum(leak_vals) / len(leak_vals) if leak_vals else 0.0
        cells.append(f"{avg_tok:.1f}")
        cells.append(_pct(avg_leak))
        lines.append("| " + " | ".join(cells) + " |")

    if "gsm_symbolic" in suite_names:
        lines.extend(
            [
                "",
                "## 2. GSM-Symbolic Perturbation Robustness (Reasoning vs. Memorization)",
                "",
                "| Model | `main` | `p1` (+1 Clause) | `p2` (+2 Clauses) | `main -> p2` Drop | Within-Template Std |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in results:
            rob = ((row.get("suites") or {}).get("gsm_symbolic") or {}).get("symbolic_robustness") or {}
            if not rob:
                continue
            m_acc = (rob.get("main") or {}).get("mean_pass1")
            p1_acc = (rob.get("p1") or {}).get("mean_pass1")
            p2_acc = (rob.get("p2") or {}).get("mean_pass1")
            drop = rob.get("drop_main_to_p2")
            tstd = (rob.get("main") or {}).get("mean_within_template_std")
            lines.append(
                f"| `{row['label']}` | {_pct(m_acc)} | {_pct(p1_acc)} | {_pct(p2_acc)} | "
                f"{_pct(drop)} | {_pct(tstd)} |"
            )

    if any("agentic_ood" in r for r in results):
        harness_keys = list(OOD_AGENTIC_HARNESSES.keys())
        lines.extend(
            [
                "",
                "## 3. Multi-Turn Sandboxed Agentic Generalization (ID vs. Unseen OOD Harnesses)",
                "",
                "| Model | " + " | ".join(f"`{hk}`" for hk in harness_keys) + " | OOD Retention |",
                "|---" + "|---:" * (len(harness_keys) + 1) + "|",
            ]
        )
        for row in results:
            ag = row.get("agentic_ood") or {}
            if not ag:
                continue
            id_p = (ag.get("id_json_linux") or {}).get("pass1", 0.0)
            ood_vals = [
                (ag.get(hk) or {}).get("pass1", 0.0)
                for hk in harness_keys
                if hk != "id_json_linux" and hk in ag
            ]
            ood_mean = sum(ood_vals) / len(ood_vals) if ood_vals else 0.0
            retention = (ood_mean / id_p) if id_p > 1e-6 else None
            cells = [f"`{row['label']}`"] + [
                _pct((ag.get(hk) or {}).get("pass1")) for hk in harness_keys
            ]
            cells.append(_pct(retention))
            lines.append("| " + " | ".join(cells) + " |")

    if any("memory_probe" in r for r in results):
        lines.extend(
            [
                "",
                "## 4. `MemoryCell` Noisy Multi-Hop Register State-Tracking Probe",
                "",
                "| Model | Horizon | `full` Accuracy | `bypass_memory` | `slow_slot_state_zero` |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in results:
            mp = row.get("memory_probe") or {}
            for h_key, modes in sorted(mp.items()):
                lines.append(
                    f"| `{row['label']}` | `{h_key}` | "
                    f"{_pct((modes.get('full') or {}).get('accuracy'))} | "
                    f"{_pct((modes.get('bypass_memory') or {}).get('accuracy'))} | "
                    f"{_pct((modes.get('slow_slot_state_zero') or {}).get('accuracy'))} |"
                )

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        action="append",
        default=[],
        help=(
            "Model spec `label=kind:path` (repeatable). Kinds: `stage1`, `omni:/path/to/ckpt`, "
            "`hf_nothink:/path/to/qwen3.5-0.8b`, `hf_think:/path/to/qwen3.5-0.8b`."
        ),
    )
    p.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_PREPARED_BENCHMARKS_DIR)
    p.add_argument(
        "--suite",
        action="append",
        default=[],
        help=f"Suites to evaluate (repeatable; default: all {sorted(SUITE_FILENAMES)}).",
    )
    p.add_argument("--max-per-subset", type=int, default=None)
    p.add_argument("--sample-per-subset", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-prompt-tokens", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--hf-think-max-new-tokens", type=int, default=2048)
    p.add_argument("--max-image-dim", type=int, default=640)
    p.add_argument("--verifier-workers", type=int, default=6)
    p.add_argument("--run-agentic-ood", action="store_true")
    p.add_argument("--agentic-eval", type=Path, default=DEFAULT_PHASE4B_EVAL)
    p.add_argument("--max-agentic-per-family", type=int, default=25)
    p.add_argument("--knowledge-db", type=Path, default=DEFAULT_KNOWLEDGE_DB)
    p.add_argument("--run-memory-probe", action="store_true")
    p.add_argument("--memory-horizons", default="8192,32768")
    p.add_argument("--memory-episodes", type=int, default=16)
    p.add_argument("--parent-manifest", type=Path, default=DEFAULT_PARENT_MANIFEST)
    p.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR)
    p.add_argument("--whisper-dir", type=Path, default=DEFAULT_WHISPER_DIR)
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--output-md", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    default_qwen = str(ROOT / "models/qwen3.5-0.8b")
    raw_specs = args.model or [
        f"qwen3.5-0.8b-nothink=hf_nothink:{default_qwen}",
        f"qwen3.5-0.8b-think=hf_think:{default_qwen}",
        f"omni-stage2c=omni:{runtime.PARENTS_ROOT / 'phase2c-moe-upcycle'}",
    ]
    specs: list[TargetModelSpec] = [parse_model_spec(s) for s in raw_specs]
    suite_names = args.suite or list(SUITE_FILENAMES.keys())
    suites = load_benchmark_suites(
        args.benchmarks_dir,
        suite_names,
        max_per_subset=args.max_per_subset,
    )

    agentic_tasks: list[dict[str, Any]] = []
    if args.run_agentic_ood and args.agentic_eval.is_file():
        from tools.eval_stage_progression import select_stratified_tasks

        agentic_tasks = select_stratified_tasks(
            load_verifiable_tasks_jsonl(args.agentic_eval),
            args.max_agentic_per_family,
            include_multimodal=False,
        )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "models": [s.__dict__ for s in specs],
                    "suite_counts": {k: len(v) for k, v in suites.items()},
                    "agentic_ood_tasks": len(agentic_tasks),
                    "agentic_harnesses": list(OOD_AGENTIC_HARNESSES.keys()) if args.run_agentic_ood else [],
                    "run_memory_probe": bool(args.run_memory_probe),
                },
                sort_keys=True,
            )
        )
        return 0

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from src.omni_data import MediaResolver
    from tools.eval_memory_state_tracking import (
        MODES as MEMORY_PROBE_MODES,
        BetaStatistics,
        build_case as build_memory_probe_case,
        memory_intervention,
        summarize_cases as summarize_memory_probe_cases,
        teacher_forced_metrics as memory_teacher_forced_metrics,
    )
    from tools.prepare_omni_dataset import IM_END, IM_START, load_omni_tokenizer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not visible (wait until active training releases cuda:0 before live GPU eval)"
        )

    device = torch.device(args.device)
    tokenizer = load_omni_tokenizer()
    media = MediaResolver()
    kb = OfflineKnowledgeSearch(args.knowledge_db) if args.knowledge_db.is_file() else None
    horizons = [int(x.strip()) for x in args.memory_horizons.split(",") if x.strip()]
    all_results: list[dict[str, Any]] = []

    with (
        ThreadPoolExecutor(max_workers=args.verifier_workers) as verifier_pool,
        AsyncMicroSandboxPool(max_workers=4) as sandbox_pool,
    ):
        for spec in specs:
            row: dict[str, Any] = {
                "label": spec.label,
                "kind": spec.kind,
                "location": spec.location,
                "suites": {},
            }
            if spec.kind in ("stage1", "omni"):
                omni = build_omni_modal_model(
                    parent_manifest=args.parent_manifest,
                    donor_dir=args.donor_dir,
                    whisper_dir=args.whisper_dir,
                    device=device,
                    long_context_chunking=True,
                )
                if spec.kind == "omni":
                    ckpt_dir = Path(spec.location)
                    _maybe_attach_checkpoint_moe(ckpt_dir, omni.engine)
                    load_warmstart_model_weights(ckpt_dir, omni)
                omni.engine.sweep2_num_loops = int(spec.pass2_loops)
                omni.engine.sweep2_early_stop_eps = float(spec.early_stop_eps)
                row["pass2_loops"] = int(spec.pass2_loops)
                row["early_stop_eps"] = float(spec.early_stop_eps)

                stop_ids, _ = resolve_chat_stop_ids(tokenizer)
                for s_name in suite_names:
                    s_tasks = suites[s_name]
                    if spec.kind == "stage1":
                        s_tasks = [t for t in s_tasks if not t.get("media_refs")]
                    row["suites"][s_name] = evaluate_omni_suite(
                        omni,
                        tokenizer,
                        media,
                        s_name,
                        s_tasks,
                        batch_size=args.batch_size,
                        max_prompt_tokens=args.max_prompt_tokens,
                        max_new_tokens=args.max_new_tokens,
                        max_image_dim=args.max_image_dim,
                        sample_per_subset=args.sample_per_subset,
                        device=device,
                        verifier_pool=verifier_pool,
                    )

                if agentic_tasks:
                    from src.omni_inference import generate_batch

                    row["agentic_ood"] = {}

                    def _omni_turn_gen(messages: list[dict[str, str]]) -> str | None:
                        parts = [
                            f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in messages
                        ]
                        parts.append(f"{IM_START}assistant\n")
                        seq = tokenizer.encode("".join(parts), add_special_tokens=False)
                        if len(seq) >= 3072:
                            return None
                        gen_ids = _generate_omni_greedy(
                            omni,
                            seq,
                            vision_out=None,
                            max_new_tokens=min(512, args.max_new_tokens, 3072 - len(seq)),
                            stop_ids=stop_ids,
                            device=device,
                        )
                        body = gen_ids[:-1] if (gen_ids and gen_ids[-1] in stop_ids) else gen_ids
                        return tokenizer.decode(body, skip_special_tokens=False)

                    def _omni_turns_batch_gen(
                        messages_batch: list[list[dict[str, str]]]
                    ) -> list[str | None]:
                        seqs: list[list[int]] = []
                        valid_pos: list[int] = []
                        out: list[str | None] = [None] * len(messages_batch)
                        for idx, messages in enumerate(messages_batch):
                            parts = [
                                f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n"
                                for m in messages
                            ]
                            parts.append(f"{IM_START}assistant\n")
                            seq = tokenizer.encode("".join(parts), add_special_tokens=False)
                            if len(seq) < 3072:
                                valid_pos.append(idx)
                                seqs.append(seq)
                        if not seqs:
                            return out
                        budget = min(
                            512,
                            args.max_new_tokens,
                            max(1, 3072 - min(len(s) for s in seqs)),
                        )
                        batch_out = generate_batch(
                            omni,
                            seqs,
                            max_new_tokens=budget,
                            temperature=0.0,
                            stop_ids=stop_ids,
                            decode_cache="incremental",
                        )
                        for idx, seq, raw_gen in zip(valid_pos, seqs, batch_out["token_ids"]):
                            gen_ids = list(raw_gen)[: max(0, 3072 - len(seq))]
                            body = (
                                gen_ids[:-1] if (gen_ids and gen_ids[-1] in stop_ids) else gen_ids
                            )
                            out[idx] = tokenizer.decode(body, skip_special_tokens=False)
                        return out

                    for h_name, h_spec in OOD_AGENTIC_HARNESSES.items():
                        print(f"[agentic_ood:{spec.label}] running {h_name} ({len(agentic_tasks)} tasks)...", flush=True)
                        row["agentic_ood"][h_name] = evaluate_agentic_with_harness(
                            _omni_turn_gen,
                            agentic_tasks,
                            h_spec,
                            allow_explicit_think=False,
                            kb=kb,
                            sandbox_pool=sandbox_pool,
                            generate_turns_batch_fn=_omni_turns_batch_gen,
                            batch_size=max(args.batch_size, 16),
                        )

                if args.run_memory_probe:
                    probe_rows: list[dict[str, Any]] = []
                    for h_tok in horizons:
                        for ep_idx in range(args.memory_episodes):
                            p_case = build_memory_probe_case(
                                tokenizer,
                                context_tokens=h_tok,
                                seed=20261211 + ep_idx,
                                distractors_per_block=8,
                            )
                            p_entry: dict[str, Any] = {
                                **p_case,
                                "case_index": ep_idx,
                                "modes": {},
                            }
                            beta_stats = BetaStatistics()
                            p_entry["modes"]["full"] = memory_teacher_forced_metrics(
                                omni, p_case, beta_stats
                            )
                            slow_slot = beta_stats.report()["observed_slowest_slot"]
                            for m_mode in MEMORY_PROBE_MODES[1:]:
                                with memory_intervention(omni.engine, m_mode, slow_slot):
                                    p_entry["modes"][m_mode] = memory_teacher_forced_metrics(
                                        omni, p_case
                                    )
                            probe_rows.append(p_entry)
                    probe_summary = summarize_memory_probe_cases(probe_rows)
                    row["memory_probe"] = {
                        h_key: {
                            m_mode: {
                                **m_stats,
                                "accuracy": m_stats["teacher_forced_all_answer_accuracy"],
                            }
                            for m_mode, m_stats in h_info["modes"].items()
                        }
                        for h_key, h_info in probe_summary.items()
                    }

                del omni
                gc.collect()
                torch.cuda.empty_cache()
            else:
                enable_think = spec.kind == "hf_think"
                gen_budget = args.hf_think_max_new_tokens if enable_think else args.max_new_tokens
                hf_model, hf_tok, hf_proc = load_hf_reference_model_and_processor(
                    spec.location, device
                )
                hf_stop_ids, _ = resolve_chat_stop_ids(hf_tok)
                for s_name in suite_names:
                    row["suites"][s_name] = evaluate_hf_suite(
                        hf_model,
                        hf_tok,
                        hf_proc,
                        media,
                        s_name,
                        suites[s_name],
                        batch_size=args.batch_size,
                        enable_thinking=enable_think,
                        max_prompt_tokens=args.max_prompt_tokens,
                        max_new_tokens=gen_budget,
                        max_image_dim=args.max_image_dim,
                        sample_per_subset=args.sample_per_subset,
                        device=device,
                        verifier_pool=verifier_pool,
                    )
                    print(
                        f"[eval] {spec.label} | {s_name}: pass@1={row['suites'][s_name]['pass1']:.4f}",
                        file=sys.stderr,
                        flush=True,
                    )

                if agentic_tasks:
                    row["agentic_ood"] = {}
                    turn_budget = min(1280 if enable_think else 384, gen_budget)

                    def _hf_turn_gen(messages: list[dict[str, str]]) -> str | None:
                        rendered = hf_tok.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=enable_think,
                        )
                        p_ids = hf_tok.encode(rendered, add_special_tokens=False)
                        if len(p_ids) >= 3584:
                            return None
                        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
                        out = hf_model.generate(
                            input_ids=inp,
                            max_new_tokens=min(turn_budget, 4096 - len(p_ids)),
                            do_sample=False,
                            eos_token_id=sorted(hf_stop_ids),
                            pad_token_id=int(hf_tok.eos_token_id),
                        )
                        g_ids = out[0, len(p_ids) :].tolist()
                        body = g_ids[:-1] if (g_ids and g_ids[-1] in hf_stop_ids) else g_ids
                        txt = hf_tok.decode(body, skip_special_tokens=False)
                        if enable_think and not txt.lstrip().startswith("<think>"):
                            txt = "<think>\n" + txt
                        return txt

                    for h_name, h_spec in OOD_AGENTIC_HARNESSES.items():
                        row["agentic_ood"][h_name] = evaluate_agentic_with_harness(
                            _hf_turn_gen,
                            agentic_tasks,
                            h_spec,
                            allow_explicit_think=enable_think,
                            kb=kb,
                            sandbox_pool=sandbox_pool,
                        )

                del hf_model
                gc.collect()
                torch.cuda.empty_cache()

            all_results.append(row)
            if args.output_json is not None:
                args.output_json.parent.mkdir(parents=True, exist_ok=True)
                args.output_json.write_text(
                    json.dumps({"results": all_results}, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )

    media.close()
    if kb is not None:
        kb.close()

    md = render_contamination_free_markdown(all_results, suite_names)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps({"results": all_results}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md + "\n", encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

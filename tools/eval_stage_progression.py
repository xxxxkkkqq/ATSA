"""Unified verifiable benchmark & sample inspector across Omni stages and official Qwen baselines.

Evaluates real autoregressive generation (`pass@1`, `<think>` leak rate, anti-boilerplate rate,
mean generated tokens, latency, and side-by-side qualitative samples) on:
  1. Single-turn verifiable tasks (`phase-4-rlvr/tasks-eval.jsonl`: math, Python unit tests,
     Lean 4 formal proofs, ChartQA, and visual grounding IoU).
  2. Multi-turn sandboxed agentic tasks (`phase-4b-agentic/tasks-eval.jsonl`: `run_python` +
     SERP-virtualized `web_search` + `submit_answer`).
  3. Official HuggingFace reference models (e.g., `Qwen/Qwen3.5-0.8B` in both `no_think` and
     `think` modes) alongside `stage1` (`language-mixed-10000`) and any `OmniModalModel`
     checkpoint (`phase2a`, `phase2b`, `phase4`, `phase4b`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS  # noqa: E402
from src.phase_trainer_common import (  # noqa: E402
    DEFAULT_DONOR_DIR,
    DEFAULT_PARENT_MANIFEST,
    DEFAULT_WHISPER_DIR,
    build_omni_modal_model,
    load_warmstart_model_weights,
    resolve_chat_stop_ids,
)
from src import runtime_config as runtime  # noqa: E402
from src.rlvr_verifiers import has_explicit_cot_leak, score_verifiable_task  # noqa: E402
from stages.stage4_rl.train_4a_rlvr import encode_prompt_prefix, load_verifiable_tasks_jsonl  # noqa: E402
from tools.infer_omni_modal import _maybe_attach_checkpoint_moe  # noqa: E402

DEFAULT_PHASE4_EVAL = runtime.PREPARED_V3_DIR / "phase-4-rlvr/tasks-eval.jsonl"
DEFAULT_PHASE4B_EVAL = runtime.PREPARED_V3_DIR / "phase-4b-agentic/tasks-eval.jsonl"

BOILERPLATE_OPENING_RE = re.compile(
    r"^\s*(?:sure[!,.]|certainly[!,.]|of course[!,.]|great question[!,.]|"
    r"here(?:'s| is) (?:the|a) solution|as an ai\b)",
    re.IGNORECASE,
)

DEFAULT_EVAL_HARNESS = HarnessSpec(
    protocol="json_function",
    os_persona="linux_posix",
    run_tool_name="run_python",
    search_tool_name="web_search",
    submit_tool_name="submit_answer",
)


@dataclass(frozen=True)
class TargetModelSpec:
    label: str
    kind: str  # "stage1" | "omni" | "hf_nothink" | "hf_think"
    location: str
    pass2_loops: int = 1
    early_stop_eps: float = 0.0


def parse_model_spec(raw: str) -> TargetModelSpec:
    """Parse `label=kind[@k=K|adaptive[,eps=E]]:path_or_repo` or shorthand `stage1` / `omni:/path`."""
    text = raw.strip()
    if "=" in text and (":" not in text or text.index("=") < text.index(":")):
        label, rest = text.split("=", 1)
    else:
        label, rest = "", text

    if rest == "stage1" or rest.startswith("stage1@k="):
        kind, loc = rest, str(DEFAULT_PARENT_MANIFEST)
    elif ":" in rest:
        kind, loc = rest.split(":", 1)
    else:
        kind, loc = "omni", rest

    kind = kind.strip().lower()
    loops = 1
    early_stop_eps = 0.0
    if "@k=" in kind:
        kind, k_spec = kind.split("@k=", 1)
        parts = [p.strip() for p in k_spec.split(",") if p.strip()]
        head = parts[0] if parts else "1"
        if head == "adaptive":
            loops = 4
            early_stop_eps = DEFAULT_ADAPTIVE_STOP_EPS
        else:
            loops = max(1, int(head))
        for opt in parts[1:]:
            if opt.startswith("eps="):
                early_stop_eps = max(0.0, float(opt.split("=", 1)[1]))
    if kind not in {"stage1", "omni", "hf_nothink", "hf_think"}:
        raise ValueError(
            f"unsupported model spec kind {kind!r}; expected stage1, omni, hf_nothink, or hf_think"
        )
    if not label.strip():
        tail = Path(loc).name if loc else kind
        if early_stop_eps > 0.0:
            k_tag = f"@adaptive_k{loops}_eps{early_stop_eps:g}"
        elif loops != 1:
            k_tag = f"@k={loops}"
        else:
            k_tag = ""
        label = f"{kind}{k_tag}:{tail}" if kind != "stage1" else f"stage1-language-sft-10000{k_tag}"
    return TargetModelSpec(
        label=label.strip(),
        kind=kind,
        location=loc.strip(),
        pass2_loops=loops,
        early_stop_eps=early_stop_eps,
    )


def strip_completed_think_prefix(text: str) -> str:
    """Extract final answer body after `</think>` for external explicit-CoT baseline scoring."""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def score_external_or_internal_task(
    task: dict[str, Any],
    response_text: str,
    response_token_ids: list[int],
    *,
    allow_explicit_think: bool,
) -> float:
    """Score a task; only `hf_think` is permitted to emit `<think>...</think>` reasoning."""
    if allow_explicit_think:
        cleaned = strip_completed_think_prefix(response_text)
        if "<think>" in cleaned or "</think>" in cleaned:
            return 0.0
        return score_verifiable_task(task, cleaned, None)
    return score_verifiable_task(task, response_text, response_token_ids)


def select_stratified_tasks(
    tasks: list[dict[str, Any]],
    max_per_domain: int | None,
    *,
    include_multimodal: bool = True,
) -> list[dict[str, Any]]:
    """Select all or up to `max_per_domain` tasks per verifier/family deterministically."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        if not include_multimodal and t.get("media_refs"):
            continue
        key = str(t.get("agentic_family") or t.get("verifier") or "unknown")
        buckets.setdefault(key, []).append(t)
    selected: list[dict[str, Any]] = []
    for key in sorted(buckets):
        items = buckets[key]
        selected.extend(items[:max_per_domain] if max_per_domain is not None else items)
    return selected


def _generate_omni_greedy(
    omni: Any,
    prompt_ids: list[int],
    *,
    vision_out: Any,
    max_new_tokens: int,
    stop_ids: set[int],
    device: Any,
) -> list[int]:
    import torch
    import torch.nn.functional as F
    from src.omni_core import build_packed_metadata, build_sweep2_schedule
    from src.omni_inference import generate_batch

    if vision_out is None:
        batch_out = generate_batch(
            omni,
            [prompt_ids],
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            stop_ids=stop_ids,
            decode_cache="incremental",
        )
        return list(batch_out["token_ids"][0])

    seq = list(prompt_ids)
    lm_weight = omni.engine.core.lm_head.weight
    for _ in range(max_new_tokens):
        flat_ids = torch.tensor(seq, dtype=torch.long, device=device)
        packed = build_packed_metadata([len(seq)], device)
        last_mask = torch.zeros(len(seq), dtype=torch.bool, device=device)
        last_mask[-1] = True
        schedule = build_sweep2_schedule(packed, last_mask)
        hidden = omni.forward_packed(
            flat_ids,
            packed,
            schedule,
            vision_output=vision_out,
            audio_output=None,
        )
        last_h = hidden[schedule.loss_subindices]
        nt = int(F.linear(last_h, lm_weight).argmax(dim=-1).item())
        seq.append(nt)
        if nt in stop_ids:
            break
    return seq[len(prompt_ids) :]


def evaluate_omni_single_turn(
    omni: Any,
    tokenizer: Any,
    media: Any,
    tasks: list[dict[str, Any]],
    *,
    max_prompt_tokens: int,
    max_new_tokens: int,
    max_image_dim: int,
    sample_per_domain: int,
    device: Any,
    verifier_pool: ThreadPoolExecutor,
    batch_size: int = 16,
) -> dict[str, Any]:
    import torch
    from src.omni_data import VISION_ANCHORS, decode_image_bytes
    from src.omni_inference import generate_batch
    from src.omni_vision import IMAGE_PAD_ID

    omni.eval()
    stop_ids, _ = resolve_chat_stop_ids(tokenizer)
    raw_generations: list[tuple[dict[str, Any], str, list[int], float] | None] = [None] * len(tasks)
    text_indices: list[tuple[int, dict[str, Any], list[int]]] = []
    vision_indices: list[tuple[int, dict[str, Any], list[int], list[dict[str, Any]]]] = []
    for idx, task in enumerate(tasks):
        prompt_ids = encode_prompt_prefix(tokenizer, task["prompt"], max_prompt_tokens)
        refs = task.get("media_refs") or []
        img_refs = [r for r in refs if r.get("type") == "image"]
        if img_refs:
            vision_indices.append((idx, task, prompt_ids, img_refs))
        else:
            text_indices.append((idx, task, prompt_ids))

    t_start = time.monotonic()
    done = 0
    bs = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, len(text_indices), bs):
            chunk = text_indices[start : start + bs]
            t0 = time.monotonic()
            batch_out = generate_batch(
                omni,
                [p for _, _, p in chunk],
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                stop_ids=stop_ids,
                decode_cache="incremental",
            )
            dt_per = (time.monotonic() - t0) / max(len(chunk), 1)
            for (orig_idx, task, _), gen_ids in zip(chunk, batch_out["token_ids"]):
                g_list = list(gen_ids)
                body_ids = g_list[:-1] if (g_list and g_list[-1] in stop_ids) else g_list
                resp_txt = tokenizer.decode(body_ids, skip_special_tokens=False)
                raw_generations[orig_idx] = (task, resp_txt, g_list, dt_per)
            done += len(chunk)
            print(
                f"[single_turn] {done}/{len(tasks)} ({time.monotonic() - t_start:.1f}s)",
                flush=True,
            )

        for orig_idx, task, prompt_ids, img_refs in vision_indices:
            t0 = time.monotonic()
            prompt_t = torch.tensor(prompt_ids, dtype=torch.long)
            vision_out = None
            img_pads = torch.nonzero(prompt_t == IMAGE_PAD_ID, as_tuple=False).flatten()
            if img_pads.numel() == len(img_refs) * VISION_ANCHORS:
                v_tensors = []
                v_eps = []
                v_fvis = []
                for idx, ref in enumerate(img_refs):
                    first_vis = int(img_pads[idx * VISION_ANCHORS].item())
                    raw = media.fetch_image_bytes(ref)
                    v_tensors.append(
                        decode_image_bytes(raw, device=device, max_dim=max_image_dim)
                    )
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
            raw_generations[orig_idx] = (task, resp_txt, gen_ids, dt)
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(
                    f"[single_turn] {done}/{len(tasks)} ({time.monotonic() - t_start:.1f}s)",
                    flush=True,
                )

    ordered = [g for g in raw_generations if g is not None]
    return _summarize_single_turn_generations(
        ordered,
        allow_explicit_think=False,
        sample_per_domain=sample_per_domain,
        verifier_pool=verifier_pool,
    )


def evaluate_omni_agentic(
    omni: Any,
    tokenizer: Any,
    tasks: list[dict[str, Any]],
    *,
    kb: OfflineKnowledgeSearch | None,
    sandbox_pool: AsyncMicroSandboxPool,
    max_turns: int,
    max_turn_tokens: int,
    max_episode_tokens: int,
    sample_per_domain: int,
    device: Any,
    batch_size: int = 16,
) -> dict[str, Any]:
    import torch
    from src.omni_inference import generate_batch
    from tools.prepare_omni_dataset import IM_END, IM_START

    omni.eval()
    stop_ids, im_end_id = resolve_chat_stop_ids(tokenizer)
    sys_text = render_harness_system_prompt(DEFAULT_EVAL_HARNESS)
    per_family: dict[str, list[float]] = {}
    samples_by_family: dict[str, list[dict[str, Any]]] = {}
    total_turns = 0
    total_searches = 0
    total_runs = 0
    leaks = 0
    bs = max(1, int(batch_size))
    t_start = time.monotonic()

    with torch.no_grad():
        for start in range(0, len(tasks), bs):
            wave_tasks = tasks[start : start + bs]
            states: list[dict[str, Any]] = []
            for task in wave_tasks:
                chat = (
                    f"{IM_START}system\n{sys_text}{IM_END}\n"
                    f"{IM_START}user\n{task['prompt'].strip()}{IM_END}\n"
                    f"{IM_START}assistant\n"
                )
                states.append(
                    {
                        "task": task,
                        "seq": tokenizer.encode(chat, add_special_tokens=False),
                        "assistant_turns": [],
                        "submitted": [],
                        "num_searches": 0,
                        "done": False,
                    }
                )

            for turn_i in range(max_turns):
                active = [
                    st for st in states if not st["done"] and len(st["seq"]) < max_episode_tokens
                ]
                if not active:
                    break
                turn_budget = min(
                    max_turn_tokens,
                    max(1, max_episode_tokens - min(len(st["seq"]) for st in active)),
                )
                batch_out = generate_batch(
                    omni,
                    [st["seq"] for st in active],
                    max_new_tokens=turn_budget,
                    temperature=0.0,
                    stop_ids=stop_ids,
                    decode_cache="incremental",
                )
                pending_python: list[tuple[dict[str, Any], Any]] = []
                immediate_obs: list[tuple[dict[str, Any], str, str]] = []
                for st, raw_gen in zip(active, batch_out["token_ids"]):
                    rem_cap = max(0, max_episode_tokens - len(st["seq"]))
                    gen_ids = list(raw_gen)[:rem_cap]
                    st["seq"].extend(gen_ids)
                    hit_stop = bool(gen_ids and gen_ids[-1] in stop_ids)
                    body_ids = gen_ids[:-1] if hit_stop else gen_ids
                    if not hit_stop:
                        st["seq"].append(im_end_id)
                    turn_txt = tokenizer.decode(body_ids, skip_special_tokens=False)
                    st["assistant_turns"].append(turn_txt)

                    parsed = parse_harness_action(turn_txt, DEFAULT_EVAL_HARNESS)
                    if parsed.kind == "submit_answer":
                        st["submitted"].append(parsed.payload)
                        st["done"] = True
                    elif turn_i + 1 >= max_turns:
                        st["done"] = True
                    elif parsed.kind == "run_python":
                        total_runs += 1
                        fut = sandbox_pool.submit_python(
                            parsed.payload, DEFAULT_EVAL_HARNESS, timeout_seconds=2.5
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
                    obs_body = fut.result(timeout=8.0)
                    immediate_obs.append((st, "Sandbox Output", obs_body))

                for st, obs_hdr, obs_body in immediate_obs:
                    obs_block = (
                        f"\n{IM_START}user\n[{obs_hdr}]\n{obs_body.strip()}{IM_END}\n"
                        f"{IM_START}assistant\n"
                    )
                    obs_ids = tokenizer.encode(obs_block, add_special_tokens=False)
                    if len(st["seq"]) + len(obs_ids) + 16 >= max_episode_tokens:
                        st["done"] = True
                    else:
                        st["seq"].extend(obs_ids)

            for st in states:
                task = st["task"]
                assistant_turns = st["assistant_turns"]
                submitted = st["submitted"]
                num_searches = st["num_searches"]
                if any(has_explicit_cot_leak(t) for t in assistant_turns):
                    leaks += 1
                total_turns += len(assistant_turns)
                total_searches += num_searches
                verifier_kind = str(task.get("verifier") or "math")
                score = score_agentic_episode(
                    submitted_answers=submitted,
                    gold_answer=str(task.get("gold_answer") or ""),
                    num_searches=num_searches,
                    assistant_turns=assistant_turns,
                    verifier=verifier_kind,
                    test_code=str(task.get("test_code") or ""),
                    search_toll=0.0,
                    min_correct_reward=1.0,
                )
                fam = str(task.get("agentic_family") or verifier_kind)
                per_family.setdefault(fam, []).append(score)
                fam_samples = samples_by_family.setdefault(fam, [])
                if len(fam_samples) < sample_per_domain:
                    fam_samples.append(
                        {
                            "task_id": task.get("task_id"),
                            "family": fam,
                            "score": score,
                            "turns": assistant_turns,
                            "submitted": submitted,
                        }
                    )
            done_n = min(start + bs, len(tasks))
            cur_scores = [s for vals in per_family.values() for s in vals]
            print(
                f"[agentic] {done_n}/{len(tasks)} pass@1={100.0 * sum(cur_scores) / max(len(cur_scores), 1):.2f}% ({time.monotonic() - t_start:.1f}s)",
                flush=True,
            )

    all_scores = [s for vals in per_family.values() for s in vals]
    n = max(len(all_scores), 1)
    out: dict[str, Any] = {
        "agentic_count": len(all_scores),
        "agentic_pass1": sum(all_scores) / n,
        "agentic_mean_turns": total_turns / n,
        "agentic_mean_python_runs": total_runs / n,
        "agentic_mean_searches": total_searches / n,
        "agentic_cot_leak_rate": leaks / n,
        "agentic_by_family": {k: sum(v) / len(v) for k, v in sorted(per_family.items())},
        "agentic_samples": [s for _, items in sorted(samples_by_family.items()) for s in items],
    }
    return out


def evaluate_hf_single_turn(
    repo_or_dir: str,
    tasks: list[dict[str, Any]],
    *,
    enable_thinking: bool,
    max_prompt_tokens: int,
    max_new_tokens: int,
    sample_per_domain: int,
    device: Any,
    verifier_pool: ThreadPoolExecutor,
) -> dict[str, Any]:
    """Evaluate an external HuggingFace causal/multimodal model on text verifiable tasks."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_or_dir)
    model = AutoModelForCausalLM.from_pretrained(
        repo_or_dir,
        dtype=torch.bfloat16,
    ).to(device=device)
    model.eval()
    stop_ids, _ = resolve_chat_stop_ids(tok)
    text_tasks = [t for t in tasks if not t.get("media_refs")]
    raw_generations: list[tuple[dict[str, Any], str, list[int], float]] = []

    with torch.no_grad():
        for task in text_tasks:
            t0 = time.monotonic()
            msgs = [{"role": "user", "content": task["prompt"].strip()}]
            try:
                rendered = tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
                prompt_ids = tok.encode(rendered, add_special_tokens=False)[-max_prompt_tokens:]
            except (TypeError, ValueError, RuntimeError):
                prompt_ids = encode_prompt_prefix(tok, task["prompt"], max_prompt_tokens)

            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            out = model.generate(
                input_ids=inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=sorted(stop_ids),
                pad_token_id=int(tok.eos_token_id),
            )
            dt = time.monotonic() - t0
            gen_ids = out[0, len(prompt_ids) :].tolist()
            body_ids = gen_ids[:-1] if (gen_ids and gen_ids[-1] in stop_ids) else gen_ids
            resp_txt = tok.decode(body_ids, skip_special_tokens=False)
            if enable_thinking and not resp_txt.lstrip().startswith("<think>"):
                resp_txt = "<think>\n" + resp_txt
            raw_generations.append((task, resp_txt, gen_ids, dt))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return _summarize_single_turn_generations(
        raw_generations,
        allow_explicit_think=enable_thinking,
        sample_per_domain=sample_per_domain,
        verifier_pool=verifier_pool,
    )


def _summarize_single_turn_generations(
    raw_generations: list[tuple[dict[str, Any], str, list[int], float]],
    *,
    allow_explicit_think: bool,
    sample_per_domain: int,
    verifier_pool: ThreadPoolExecutor,
) -> dict[str, Any]:
    if not raw_generations:
        return {"eval_count": 0, "eval_pass1": 0.0}

    futs = [
        verifier_pool.submit(
            score_external_or_internal_task,
            t,
            txt,
            g_ids,
            allow_explicit_think=allow_explicit_think,
        )
        for t, txt, g_ids, _ in raw_generations
    ]
    scores = [float(f.result()) for f in futs]

    by_domain: dict[str, list[float]] = {}
    samples_by_domain: dict[str, list[dict[str, Any]]] = {}
    leaks = 0
    boilerplate_hits = 0
    total_gen_tokens = 0
    total_sec = 0.0

    for (task, txt, g_ids, dt), sc in zip(raw_generations, scores):
        dom = str(task.get("verifier") or "unknown")
        by_domain.setdefault(dom, []).append(sc)
        if has_explicit_cot_leak(txt, g_ids):
            leaks += 1
        visible = strip_completed_think_prefix(txt) if allow_explicit_think else txt
        if BOILERPLATE_OPENING_RE.search(visible):
            boilerplate_hits += 1
        total_gen_tokens += len(g_ids)
        total_sec += dt

        dom_samples = samples_by_domain.setdefault(dom, [])
        if len(dom_samples) < sample_per_domain:
            dom_samples.append(
                {
                    "task_id": task.get("task_id"),
                    "verifier": dom,
                    "score": sc,
                    "gen_tokens": len(g_ids),
                    "latency_s": round(dt, 3),
                    "prompt_preview": task["prompt"][:240],
                    "gold_preview": str(
                        task.get("gold_answer") or task.get("gold_bbox") or "(unit-test/lean4)"
                    )[:120],
                    "response": txt[:800],
                }
            )

    n = len(scores)
    return {
        "eval_count": n,
        "eval_pass1": sum(scores) / n,
        "eval_by_domain": {k: sum(v) / len(v) for k, v in sorted(by_domain.items())},
        "domain_counts": {k: len(v) for k, v in sorted(by_domain.items())},
        "mean_gen_tokens": total_gen_tokens / n,
        "mean_latency_s": total_sec / n,
        "cot_leak_rate": leaks / n,
        "boilerplate_rate": boilerplate_hits / n,
        "samples": [s for _, items in sorted(samples_by_domain.items()) for s in items],
    }


def render_markdown_report(results: list[dict[str, Any]]) -> str:
    """Render a concise side-by-side Markdown scoreboard + sample inspection sheet."""
    lines = [
        "# Stage Progression & Verifiable Benchmark Report",
        "",
        "## 1. Single-Turn Verifiable `pass@1` Summary (`phase-4-rlvr/tasks-eval.jsonl`)",
        "",
        "| Model | Overall `pass@1` | Math | Python Tests | Lean 4 | ChartQA | BBox IoU | Avg Toks | Avg Latency | `<think>` Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        st = row.get("single_turn") or {}
        dom = st.get("eval_by_domain") or {}

        def _pct(val: float | None) -> str:
            return f"{val * 100:.1f}%" if val is not None else "—"

        lines.append(
            f"| `{row['label']}` | {_pct(st.get('eval_pass1'))} | "
            f"{_pct(dom.get('math'))} | {_pct(dom.get('code_test'))} | "
            f"{_pct(dom.get('lean4'))} | {_pct(dom.get('chartqa'))} | {_pct(dom.get('bbox'))} | "
            f"{st.get('mean_gen_tokens', 0.0):.1f} | {st.get('mean_latency_s', 0.0):.2f}s | "
            f"{_pct(st.get('cot_leak_rate'))} |"
        )

    if any("agentic" in r for r in results):
        lines.extend(
            [
                "",
                "## 2. Multi-Turn Sandbox Agentic `pass@1` (`phase-4b-agentic/tasks-eval.jsonl`)",
                "",
                "| Model | Overall Agentic `pass@1` | Algo Hidden | Bugfix Repair | Comp Math | Scientific BCB | Avg Turns | Avg Python Runs |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in results:
            ag = row.get("agentic")
            if not ag:
                continue
            fam = ag.get("agentic_by_family") or {}

            def _pct2(val: float | None) -> str:
                return f"{val * 100:.1f}%" if val is not None else "—"

            lines.append(
                f"| `{row['label']}` | {_pct2(ag.get('agentic_pass1'))} | "
                f"{_pct2(fam.get('algo_public_hidden'))} | {_pct2(fam.get('bugfix_repair'))} | "
                f"{_pct2(fam.get('comp_math'))} | {_pct2(fam.get('scientific_bcb'))} | "
                f"{ag.get('agentic_mean_turns', 0.0):.2f} | "
                f"{ag.get('agentic_mean_python_runs', 0.0):.2f} |"
            )

    lines.extend(["", "## 3. Qualitative Generation Samples", ""])
    for row in results:
        lines.append(f"### `{row['label']}`")
        for samp in (row.get("single_turn") or {}).get("samples", []):
            lines.append(
                f"- **`[{samp['verifier']}]` `{samp['task_id']}`** "
                f"(`score={samp['score']}`, `{samp['gen_tokens']} toks`, `{samp['latency_s']}s`)"
            )
            lines.append(f"  - Gold: `{samp['gold_preview']}`")
            preview = samp["response"].replace("\n", " ⏎ ")
            lines.append(f"  - Output: `{preview[:360]}`")
        lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        action="append",
        default=[],
        help=(
            "Model spec `label=kind:path` (repeatable). Kinds: `stage1`, `omni:/path/to/ckpt`, "
            "`hf_nothink:Qwen/Qwen3.5-0.8B`, `hf_think:Qwen/Qwen3.5-0.8B`."
        ),
    )
    p.add_argument("--tasks-eval", type=Path, default=DEFAULT_PHASE4_EVAL)
    p.add_argument("--agentic-eval", type=Path, default=DEFAULT_PHASE4B_EVAL)
    p.add_argument("--run-agentic", action="store_true", help="Also run multi-turn Phase 4B eval.")
    p.add_argument(
        "--max-per-domain",
        type=int,
        default=None,
        help="Optional cap per domain for rapid sanity checks (default: full eval set).",
    )
    p.add_argument("--sample-per-domain", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-prompt-tokens", type=int, default=1536)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-turn-tokens", type=int, default=512)
    p.add_argument("--hf-think-max-new-tokens", type=int, default=2048)
    p.add_argument("--max-image-dim", type=int, default=640)
    p.add_argument("--verifier-workers", type=int, default=8)
    p.add_argument("--knowledge-db", type=Path, default=DEFAULT_KNOWLEDGE_DB)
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
    raw_specs = args.model or [
        "stage1=stage1",
        f"phase2a=omni:{runtime.PARENTS_ROOT / 'phase2a-joint-40000'}",
    ]
    specs = [parse_model_spec(s) for s in raw_specs]
    p4_tasks = select_stratified_tasks(
        load_verifiable_tasks_jsonl(args.tasks_eval), args.max_per_domain
    )
    p4b_tasks = (
        select_stratified_tasks(
            load_verifiable_tasks_jsonl(args.agentic_eval),
            args.max_per_domain,
            include_multimodal=False,
        )
        if args.run_agentic
        else []
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "models": [s.__dict__ for s in specs],
                    "single_turn_tasks": len(p4_tasks),
                    "agentic_tasks": len(p4b_tasks),
                },
                sort_keys=True,
            )
        )
        return 0

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from src.omni_data import MediaResolver
    from tools.prepare_omni_dataset import load_omni_tokenizer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not visible (wait until Phase 2B releases cuda:0 before running live eval)"
        )

    device = torch.device(args.device)
    tokenizer = load_omni_tokenizer()
    media = MediaResolver()
    kb = OfflineKnowledgeSearch(args.knowledge_db) if args.knowledge_db.is_file() else None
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
                    ckpt_path = Path(spec.location)
                    _maybe_attach_checkpoint_moe(ckpt_path, omni.engine)
                    load_warmstart_model_weights(ckpt_path, omni)
                    tasks_for_spec = p4_tasks
                else:
                    tasks_for_spec = [t for t in p4_tasks if not t.get("media_refs")]
                omni.engine.sweep2_num_loops = int(spec.pass2_loops)
                omni.engine.sweep2_early_stop_eps = float(spec.early_stop_eps)
                row["pass2_loops"] = int(spec.pass2_loops)
                row["early_stop_eps"] = float(spec.early_stop_eps)

                row["single_turn"] = evaluate_omni_single_turn(
                    omni,
                    tokenizer,
                    media,
                    tasks_for_spec,
                    max_prompt_tokens=args.max_prompt_tokens,
                    max_new_tokens=args.max_new_tokens,
                    max_image_dim=args.max_image_dim,
                    sample_per_domain=args.sample_per_domain,
                    device=device,
                    verifier_pool=verifier_pool,
                    batch_size=args.batch_size,
                )
                if p4b_tasks:
                    row["agentic"] = evaluate_omni_agentic(
                        omni,
                        tokenizer,
                        p4b_tasks,
                        kb=kb,
                        sandbox_pool=sandbox_pool,
                        max_turns=5,
                        max_turn_tokens=args.max_turn_tokens,
                        max_episode_tokens=3072,
                        sample_per_domain=args.sample_per_domain,
                        device=device,
                        batch_size=args.batch_size,
                    )
                del omni
                gc.collect()
                torch.cuda.empty_cache()
            else:
                enable_think = spec.kind == "hf_think"
                row["single_turn"] = evaluate_hf_single_turn(
                    spec.location,
                    p4_tasks,
                    enable_thinking=enable_think,
                    max_prompt_tokens=args.max_prompt_tokens,
                    max_new_tokens=(
                        args.hf_think_max_new_tokens if enable_think else args.max_new_tokens
                    ),
                    sample_per_domain=args.sample_per_domain,
                    device=device,
                    verifier_pool=verifier_pool,
                )
            all_results.append(row)

    media.close()
    if kb is not None:
        kb.close()

    md_report = render_markdown_report(all_results)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps({"results": all_results}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_report + "\n", encoding="utf-8")
    print(md_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

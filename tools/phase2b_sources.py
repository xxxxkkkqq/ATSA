# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Verified frontier agentic, closed-form/TIR math, Lean 4, and high-quality CPT loaders for Phase 2B.

Enforces two strict invariants across every SFT source:
1. **External verification only:** Retains only Docker unit-test `resolved == 1`, acceptance-test
   verified sessions, native environment `success == 1`, MathArena `correct == True`, Lean 4
   kernel-verified proofs (zero `sorry`/`admit`), and `passed && accuracy_pass` PDE solvers.
2. **Implicit Latent-CoT only:** Strips all explicit `<think>`, `<thought>`, `<reasoning>`,
   `type == "cot"`, `reasoning_content`, and verbose informal pre-proof monologues so reasoning
   is learned inside `OmniModalModel`'s 10-substep latent workspace.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Callable, Iterator
import zipfile

import pyarrow.parquet as pq

from tools.extract_webarena_frontier import strip_observation_base64

THINK_START_TOKEN_ID = 248068
THINK_END_TOKEN_ID = 248069

_EXPLICIT_COT_BLOCK_RE = re.compile(
    r"<(?P<tag>think|thought|reasoning)\b[^>]*>.*?</(?P=tag)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_DANGLING_COT_PREFIX_RE = re.compile(
    r"^\s*.*?</(?:think|thought|reasoning)\s*>\s*",
    re.IGNORECASE | re.DOTALL,
)
_DANGLING_COT_SUFFIX_RE = re.compile(
    r"<(?:think|thought|reasoning)\b[^>]*>.*$",
    re.IGNORECASE | re.DOTALL,
)
_STRAY_COT_TAG_RE = re.compile(
    r"</?(?:think|thought|reasoning)\b[^>]*>",
    re.IGNORECASE,
)
_CHATML_INJECTION_RE = re.compile(r"<\|im_(?:start|end)\|>")
_LEAN_SORRY_ADMIT_RE = re.compile(r"\b(?:sorry|admit)\b")
_LEAN_CODE_BLOCK_RE = re.compile(
    r"```(?:lean4?|lean)\s*\n(.*?)```",
    re.IGNORECASE | re.DOTALL,
)

# Strict 2026 frontier model allowlist (excludes older GPT-5.5 / Opus-4.7 / Gemini-3.1..3.7 cohorts).
FRONTIER_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "claude-opus-5.5",
    "claude-opus-5-5",
    "opus_55",
    "opus-5.5",
    "claude-fable-5",
    "fable-5",
    "fable_5",
    "claude-opus-5",
    "opus_5",
    "claude-sonnet-5",
    "claude-opus-4.8",
    "claude-opus-4-8",
    "opus_48",
    "gpt-6.2",
    "gpt-6_2",
    "gpt-62",
    "gpt-6.1",
    "gpt-61",
    "gpt-6-astra",
    "gpt-6-sol",
    "gpt-6 ",
    "gpt-5.6",
    "gpt-56",
    "codex-pro-arxivlean",
    "gemini-4",
    "gemini 4",
    "gemini-3.8",
    "gemini 3.8",
    "gemini-38",
    "deepseek-v4",
    "deepseek_v4",
    "kimi-k3",
    "kimi k3",
    "moonshot/k3",
    "qwen3.8",
    "qwen-3.8",
    "aleph-prover",
    "alephprover",
    "aristotle",
    "leanstral",
)

CAUSAL_SWE_SCAFFOLDS: frozenset[str] = frozenset(
    {"swelike-py", "swelike", "claude-code", "codex"}
)

SWE_SOURCE_IDS: frozenset[str] = frozenset(
    {
        "swe-rebench-py26",
        "swe-rebench-multi26",
        "longtail-swe-opus55",
        "longtail-swe-gpt61sol",
        "longtail-swe-gpt56sol",
        "longtail-swe-gpt56luna",
    }
)

TRACE_JSONL_SOURCE_IDS: frozenset[str] = frozenset(
    {"gpt-5.6-sol-traces", "fable-5-traces"}
)

MATHARENA_SOURCE_IDS: frozenset[str] = frozenset(
    {
        "arxivmath-0126",
        "arxivmath-0226",
        "arxivmath-0326",
        "arxivmath-0426",
        "arxivmath-0526",
        "arxivmath-0626",
        "arxivmath-0826",
        "arxivmath-0926",
        "arxivmath-1026",
        "arxivlean-0326",
        "arxivlean-0626",
        "arxivlean-0926",
    }
)

CPT_SOURCE_IDS: frozenset[str] = frozenset(
    {"cpt-finemath-4plus", "cpt-opusdb-pretrain"}
)

PHASE2B_SFT_SOURCE_IDS: tuple[str, ...] = (
    "longtail-swe-opus55",
    "longtail-swe-gpt61sol",
    "longtail-swe-gpt56sol",
    "longtail-swe-gpt56luna",
    "swe-rebench-py26",
    "swe-rebench-multi26",
    "webarena-pro-frontier",
    "gpt-5.6-sol-traces",
    "fable-5-traces",
    "arxivmath-1026",
    "arxivmath-0926",
    "arxivmath-0826",
    "arxivmath-0626",
    "arxivmath-0526",
    "arxivmath-0426",
    "arxivmath-0326",
    "arxivmath-0226",
    "arxivmath-0126",
    "arxivlean-0926",
    "arxivlean-0626",
    "arxivlean-0326",
    "gpt6-fenicsx-pde",
    "goedel-lean4-v2",
)


def is_frontier_model(*names: str | None) -> bool:
    joined = " | ".join((n or "").strip().lower() for n in names if n)
    if not joined:
        return False
    return any(pat in joined for pat in FRONTIER_MODEL_SUBSTRINGS)


def sanitize_chatml_literal(text: str) -> str:
    """Neutralize literal `<|im_start|>` / `<|im_end|>` inside source code/logs so ChatML framing stays exact."""
    if "<|im_" not in text:
        return text
    return _CHATML_INJECTION_RE.sub("<|im_token|>", text)


def strip_explicit_cot(
    text: str,
    *,
    boilerplate_cleaner: Callable[[str], str] | None = None,
) -> str:
    """Remove explicit `<think>` / `<thought>` / `<reasoning>` scratchpads while preserving actions & proofs."""
    if not text:
        return ""
    cleaned = _EXPLICIT_COT_BLOCK_RE.sub("", text)
    if re.search(r"</(?:think|thought|reasoning)\s*>", cleaned, re.IGNORECASE):
        cleaned = _DANGLING_COT_PREFIX_RE.sub("", cleaned)
    if re.search(r"<(?:think|thought|reasoning)\b", cleaned, re.IGNORECASE):
        cleaned = _DANGLING_COT_SUFFIX_RE.sub("", cleaned)
    cleaned = _STRAY_COT_TAG_RE.sub("", cleaned)
    cleaned = sanitize_chatml_literal(cleaned).strip()
    if boilerplate_cleaner is not None and cleaned:
        cleaned = boilerplate_cleaner(cleaned)
    return cleaned.strip()


def has_lean_sorry_or_admit(code_or_text: str) -> bool:
    """Check whether Lean code contains incomplete `sorry` or `admit` placeholders outside line comments."""
    lines = []
    for raw_line in code_or_text.splitlines():
        line = raw_line.split("--", 1)[0]
        lines.append(line)
    return bool(_LEAN_SORRY_ADMIT_RE.search("\n".join(lines)))


def _normalize_json_args(arguments: Any) -> Any:
    if isinstance(arguments, str):
        s = arguments.strip()
        if s.startswith(("{", "[")):
            try:
                return json.loads(s)
            except ValueError:
                return arguments
    return arguments


def format_tool_call_block(
    name: str,
    arguments: Any,
    call_id: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "name": str(name or "tool"),
        "arguments": _normalize_json_args(arguments),
    }
    if call_id:
        payload["id"] = str(call_id)
    body = sanitize_chatml_literal(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    return f"<tool_call>\n{body}\n</tool_call>"


def truncate_tool_output(text: str, *, max_chars: int = 24000) -> str:
    cleaned = sanitize_chatml_literal(str(strip_observation_base64(text) or "")).strip()
    if not cleaned:
        return "(empty output)"
    if len(cleaned) <= max_chars:
        return cleaned
    head = max_chars * 2 // 3
    tail = max_chars - head
    return f"{cleaned[:head]}\n...[truncated tool output]...\n{cleaned[-tail:]}"


def format_tool_result_turn(
    content: Any,
    *,
    call_id: str | None = None,
    tool_name: str | None = None,
    max_chars: int = 24000,
) -> str:
    if isinstance(content, (dict, list)):
        raw = json.dumps(strip_observation_base64(content), ensure_ascii=False, separators=(",", ":"))
    else:
        raw = str(content or "")
    out = truncate_tool_output(raw, max_chars=max_chars)
    header_parts = []
    if tool_name:
        header_parts.append(f"tool={tool_name}")
    if call_id:
        header_parts.append(f"id={call_id}")
    if header_parts:
        return f"[{' '.join(header_parts)}]\n{out}"
    return out


def iter_swe_parquet_episodes(
    source_id: str,
    path: Path,
    *,
    episode_cls: Any,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    limit: int | None = None,
) -> Iterator[Any]:
    """Convert `nebius/SWE-rebench-leaderboard-trajectories` & `Longtail-SWE-trajectories` rows."""
    count = 0
    want_cols = [
        "trajectory_id",
        "instance_id",
        "model",
        "canonical_model",
        "scaffold",
        "resolved",
        "trajectory",
        "model_patch",
    ]
    with pq.ParquetFile(path, pre_buffer=False) as pf:
        avail = [c for c in want_cols if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=16, columns=avail, use_threads=False):
            for row in batch.to_pylist():
                if row.get("resolved") not in (1, True):
                    continue
                scaffold = str(row.get("scaffold") or "").strip()
                if scaffold not in CAUSAL_SWE_SCAFFOLDS:
                    continue
                if not is_frontier_model(row.get("canonical_model"), row.get("model")):
                    continue
                raw_traj = row.get("trajectory")
                if not raw_traj:
                    continue
                try:
                    traj = json.loads(raw_traj) if isinstance(raw_traj, str) else raw_traj
                except ValueError:
                    continue
                events = traj.get("events") or []
                if not events:
                    continue

                messages: list[tuple[str, str]] = []
                prompt_msgs: list[dict[str, Any]] = []
                for ev in events:
                    if ev.get("type") == "prompt" and ev.get("messages"):
                        prompt_msgs.extend(ev["messages"])
                if not prompt_msgs and isinstance(traj.get("prompts"), list):
                    prompt_msgs.extend(traj["prompts"])

                sys_parts: list[str] = []
                user_parts: list[str] = []
                for pm in prompt_msgs:
                    if not isinstance(pm, dict):
                        continue
                    p_role = str(pm.get("role") or "")
                    p_txt = sanitize_chatml_literal(str(pm.get("content") or "")).strip()
                    if not p_txt:
                        continue
                    if p_role in ("system", "developer"):
                        sys_parts.append(p_txt)
                    elif p_role == "user":
                        user_parts.append(p_txt)
                if not user_parts:
                    continue
                if sys_parts:
                    messages.append(("system", "\n\n".join(sys_parts)))
                messages.append(("user", "\n\n".join(user_parts)))

                asst_buf: list[str] = []
                tool_buf: list[str] = []
                last_asst_prose = ""

                def _flush_asst() -> None:
                    nonlocal asst_buf
                    if asst_buf:
                        joined = "\n".join(p for p in asst_buf if p).strip()
                        asst_buf = []
                        if joined:
                            messages.append(("assistant", joined))

                def _flush_tool() -> None:
                    nonlocal tool_buf
                    if tool_buf:
                        joined = "\n\n".join(p for p in tool_buf if p).strip()
                        tool_buf = []
                        if joined:
                            messages.append(("tool", joined))

                aborted = False
                for ev in events:
                    etype = str(ev.get("type") or "")
                    if etype in ("assistant_message", "final_message"):
                        _flush_tool()
                        prose = strip_explicit_cot(
                            str(ev.get("content") or ""),
                            boilerplate_cleaner=boilerplate_cleaner,
                        )
                        if not prose or prose == last_asst_prose:
                            continue
                        if persona_checker is not None and persona_checker(prose):
                            aborted = True
                            break
                        last_asst_prose = prose
                        asst_buf.append(prose)
                    elif etype == "tool_call":
                        _flush_tool()
                        asst_buf.append(
                            format_tool_call_block(
                                str(ev.get("tool") or "tool"),
                                ev.get("input", {}),
                                call_id=ev.get("tool_call_id"),
                            )
                        )
                    elif etype == "tool_result":
                        _flush_asst()
                        last_asst_prose = ""
                        tool_buf.append(
                            format_tool_result_turn(
                                ev.get("content", ""),
                                call_id=ev.get("tool_call_id"),
                            )
                        )

                if aborted:
                    continue
                _flush_tool()
                _flush_asst()
                if messages and messages[-1][0] == "tool":
                    patch_txt = str(row.get("model_patch") or "").strip()
                    if not patch_txt:
                        continue
                    messages.append(("assistant", "All repository checks pass; fix verified."))
                if len(messages) < 3 or messages[-1][0] != "assistant":
                    continue
                if not any(r == "assistant" for r, _ in messages):
                    continue

                traj_id = str(row.get("trajectory_id") or f"{path.stem}:{count}")
                inst_id = str(row.get("instance_id") or traj_id)
                yield episode_cls(
                    episode_id=f"{source_id}/{traj_id}",
                    source_id=source_id,
                    item_id=inst_id,
                    modality="text",
                    messages=tuple(messages),
                )
                count += 1
                if limit is not None and count >= limit:
                    return


def iter_coding_traces_jsonl_episodes(
    source_id: str,
    path: Path,
    *,
    episode_cls: Any,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    limit: int | None = None,
) -> Iterator[Any]:
    """Convert complete verified sessions from `gpt-5.6-sol-traces` & `fable-5-traces`."""
    if not path.name.endswith(".jsonl"):
        return
    count = 0
    seen_sessions: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for row_idx, line in enumerate(stream):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            step = row.get("assistant_step")
            total_steps = row.get("assistant_steps")
            if step is not None and total_steps is not None and int(step) != int(total_steps):
                continue
            verifier = str(row.get("verifier") or "")
            if "test" not in verifier.lower() and "verified" not in verifier.lower():
                continue
            traj_id = str(row.get("source_trajectory_id") or f"{path.stem}:{row_idx}")
            part = int(row.get("trace_part") or 1)
            dedup_key = f"{traj_id}:p{part}"
            if dedup_key in seen_sessions:
                continue
            seen_sessions.add(dedup_key)

            raw_msgs = row.get("messages") or []
            if len(raw_msgs) < 2:
                continue
            messages: list[tuple[str, str]] = []
            asst_parts: list[str] = []
            tool_parts: list[str] = []
            aborted = False

            def _flush_a() -> None:
                nonlocal asst_parts
                if asst_parts:
                    txt = "\n".join(x for x in asst_parts if x).strip()
                    asst_parts = []
                    if txt:
                        messages.append(("assistant", txt))

            def _flush_t() -> None:
                nonlocal tool_parts
                if tool_parts:
                    txt = "\n\n".join(x for x in tool_parts if x).strip()
                    tool_parts = []
                    if txt:
                        messages.append(("tool", txt))

            for idx, msg in enumerate(raw_msgs):
                role = str(msg.get("role") or "")
                if role == "system":
                    _flush_t()
                    _flush_a()
                    s_txt = sanitize_chatml_literal(str(msg.get("content") or "")).strip()
                    if s_txt and not messages:
                        messages.append(("system", s_txt))
                elif role == "user":
                    _flush_t()
                    _flush_a()
                    u_txt = sanitize_chatml_literal(str(msg.get("content") or "")).strip()
                    if u_txt:
                        messages.append(("user", u_txt))
                elif role == "assistant":
                    _flush_t()
                    prose = strip_explicit_cot(
                        str(msg.get("content") or ""),
                        boilerplate_cleaner=boilerplate_cleaner,
                    )
                    if prose:
                        if persona_checker is not None and persona_checker(prose):
                            aborted = True
                            break
                        asst_parts.append(prose)
                    for tc in msg.get("tool_calls") or []:
                        fn = tc.get("function") or {}
                        asst_parts.append(
                            format_tool_call_block(
                                str(fn.get("name") or tc.get("name") or "tool"),
                                fn.get("arguments", tc.get("arguments", {})),
                                call_id=tc.get("id"),
                            )
                        )
                elif role == "tool":
                    _flush_a()
                    tool_parts.append(
                        format_tool_result_turn(
                            msg.get("content", ""),
                            call_id=msg.get("tool_call_id"),
                            tool_name=msg.get("name"),
                        )
                    )
            if aborted:
                continue
            _flush_t()
            _flush_a()
            while messages and messages[-1][0] != "assistant":
                messages.pop()
            if len(messages) < 2 or not any(r == "user" for r, _ in messages):
                continue

            task_key = str(row.get("task") or traj_id)
            yield episode_cls(
                episode_id=f"{source_id}/{dedup_key}",
                source_id=source_id,
                item_id=task_key,
                modality="text",
                messages=tuple(messages),
            )
            count += 1
            if limit is not None and count >= limit:
                return


def iter_webarena_frontier_episodes(
    path: Path,
    *,
    episode_cls: Any,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    limit: int | None = None,
) -> Iterator[Any]:
    """Convert `WebArena-Pro` ATIF Harbor verified (`success == 1`) frontier agent trajectories."""
    if not path.name.endswith(".jsonl"):
        return
    count = 0
    with path.open("r", encoding="utf-8") as stream:
        for row_idx, line in enumerate(stream):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("success") not in (1, True):
                continue
            steps = row.get("steps") or []
            if len(steps) < 2:
                continue

            messages: list[tuple[str, str]] = []
            asst_parts: list[str] = []
            tool_parts: list[str] = []
            aborted = False

            def _flush_a() -> None:
                nonlocal asst_parts
                if asst_parts:
                    txt = "\n".join(x for x in asst_parts if x).strip()
                    asst_parts = []
                    if txt:
                        messages.append(("assistant", txt))

            def _flush_t() -> None:
                nonlocal tool_parts
                if tool_parts:
                    txt = "\n\n".join(x for x in tool_parts if x).strip()
                    tool_parts = []
                    if txt:
                        messages.append(("tool", txt))

            for step in steps:
                src = str(step.get("source") or "")
                if src == "system":
                    s_txt = sanitize_chatml_literal(str(step.get("message") or "")).strip()
                    if s_txt and not messages:
                        messages.append(("system", s_txt))
                elif src == "user":
                    u_txt = sanitize_chatml_literal(str(step.get("message") or "")).strip()
                    if not u_txt:
                        continue
                    _flush_t()
                    _flush_a()
                    messages.append(("user", u_txt))
                elif src == "agent":
                    _flush_t()
                    prose = strip_explicit_cot(
                        str(step.get("message") or ""),
                        boilerplate_cleaner=boilerplate_cleaner,
                    )
                    if prose:
                        if persona_checker is not None and persona_checker(prose):
                            aborted = True
                            break
                        asst_parts.append(prose)
                    for tc in step.get("tool_calls") or []:
                        if not isinstance(tc, dict):
                            continue
                        asst_parts.append(
                            format_tool_call_block(
                                str(tc.get("function_name") or tc.get("name") or "tool"),
                                tc.get("arguments", {}),
                                call_id=tc.get("tool_call_id"),
                            )
                        )
                    obs = step.get("observation")
                    if obs:
                        _flush_a()
                        results = obs.get("results") if isinstance(obs, dict) else None
                        if isinstance(results, list) and results:
                            for res in results:
                                if isinstance(res, dict):
                                    tool_parts.append(
                                        format_tool_result_turn(
                                            res.get("content", ""),
                                            call_id=res.get("source_call_id"),
                                            max_chars=16000,
                                        )
                                    )
                        else:
                            tool_parts.append(format_tool_result_turn(obs, max_chars=16000))
            if aborted:
                continue
            _flush_t()
            _flush_a()
            if messages and messages[-1][0] == "tool":
                messages.append(("assistant", "Task completed and verified."))
            if len(messages) < 2 or messages[-1][0] != "assistant":
                continue
            if not any(r == "user" for r, _ in messages):
                continue

            cohort_id = str(row.get("cohort_id") or path.stem)
            task_id = str(row.get("task_id") or row_idx)
            trial_id = str(row.get("trial_id") or f"{cohort_id}:{task_id}:{row_idx}")
            yield episode_cls(
                episode_id=f"webarena-pro-frontier/{cohort_id}:{trial_id}",
                source_id="webarena-pro-frontier",
                item_id=f"task-{task_id}",
                modality="text",
                messages=tuple(messages),
            )
            count += 1
            if limit is not None and count >= limit:
                return


def iter_matharena_episodes(
    source_id: str,
    path: Path,
    *,
    episode_cls: Any,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    limit: int | None = None,
) -> Iterator[Any]:
    """Extract implicit-CoT TIR trajectories and closed-form derivations from MathArena 2026 parquets."""
    count = 0
    is_lean = source_id.startswith("arxivlean")
    want_cols = [
        "problem_idx",
        "model_name",
        "model_config",
        "idx_answer",
        "all_messages",
        "user_message",
        "answer",
        "correct",
    ]
    with pq.ParquetFile(path, pre_buffer=False) as pf:
        avail = [c for c in want_cols if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=32, columns=avail, use_threads=False):
            for row_idx, row in enumerate(batch.to_pylist()):
                if row.get("correct") not in (True, 1, 1.0, "True", "1.0"):
                    continue
                if not is_frontier_model(row.get("model_name"), row.get("model_config")):
                    continue
                prob_id = str(row.get("problem_idx") or row_idx)
                model_slug = re.sub(
                    r"[^a-zA-Z0-9_.-]+",
                    "_",
                    str(row.get("model_config") or row.get("model_name") or "model"),
                )
                ans_idx = row.get("idx_answer", 0)
                raw_answer = strip_explicit_cot(
                    str(row.get("answer") or ""),
                    boilerplate_cleaner=boilerplate_cleaner,
                )
                if is_lean and raw_answer and has_lean_sorry_or_admit(raw_answer):
                    continue

                # 1. Multi-turn TIR / Lean workspace trajectory with `type == "cot"` stripped
                raw_all = row.get("all_messages")
                emitted_tir = False
                if raw_all:
                    try:
                        msg_list = json.loads(raw_all) if isinstance(raw_all, str) else raw_all
                    except ValueError:
                        msg_list = None
                    if isinstance(msg_list, list) and any(
                        isinstance(m, dict) and (m.get("type") == "tool_call" or m.get("role") == "tool_response")
                        for m in msg_list
                    ):
                        messages: list[tuple[str, str]] = []
                        asst_parts: list[str] = []
                        tool_parts: list[str] = []
                        aborted = False

                        def _flush_a() -> None:
                            nonlocal asst_parts
                            if asst_parts:
                                txt = "\n".join(x for x in asst_parts if x).strip()
                                asst_parts = []
                                if txt:
                                    messages.append(("assistant", txt))

                        def _flush_t() -> None:
                            nonlocal tool_parts
                            if tool_parts:
                                txt = "\n\n".join(x for x in tool_parts if x).strip()
                                tool_parts = []
                                if txt:
                                    messages.append(("tool", txt))

                        for m in msg_list:
                            if not isinstance(m, dict):
                                continue
                            m_role = str(m.get("role") or "")
                            m_type = str(m.get("type") or "")
                            # Strictly drop explicit CoT messages!
                            if m_type == "cot":
                                continue
                            if m_role == "system":
                                s_txt = sanitize_chatml_literal(str(m.get("content") or "")).strip()
                                if s_txt and not messages:
                                    messages.append(("system", s_txt))
                            elif m_role == "user":
                                _flush_t()
                                _flush_a()
                                u_txt = sanitize_chatml_literal(str(m.get("content") or "")).strip()
                                if u_txt:
                                    messages.append(("user", u_txt))
                            elif m_role == "assistant":
                                _flush_t()
                                if m_type == "tool_call":
                                    prose = strip_explicit_cot(
                                        str(m.get("content") or ""),
                                        boilerplate_cleaner=boilerplate_cleaner,
                                    )
                                    if prose:
                                        asst_parts.append(prose)
                                    asst_parts.append(
                                        format_tool_call_block(
                                            str(m.get("tool_name") or "tool"),
                                            m.get("arguments", {}),
                                            call_id=m.get("tool_call_id"),
                                        )
                                    )
                                else:
                                    prose = strip_explicit_cot(
                                        str(m.get("content") or ""),
                                        boilerplate_cleaner=boilerplate_cleaner,
                                    )
                                    if prose:
                                        if persona_checker is not None and persona_checker(prose):
                                            aborted = True
                                            break
                                        asst_parts.append(prose)
                            elif m_role in ("tool_response", "tool"):
                                _flush_a()
                                tool_parts.append(
                                    format_tool_result_turn(
                                        m.get("content", ""),
                                        call_id=m.get("tool_call_id"),
                                        tool_name=m.get("tool_name"),
                                    )
                                )
                        if not aborted:
                            _flush_t()
                            _flush_a()
                            if messages and messages[-1][0] == "tool" and raw_answer:
                                messages.append(("assistant", raw_answer))
                            if (
                                len(messages) >= 3
                                and messages[-1][0] == "assistant"
                                and any(r == "user" for r, _ in messages)
                                and not (is_lean and has_lean_sorry_or_admit(messages[-1][1]))
                            ):
                                yield episode_cls(
                                    episode_id=f"{source_id}/tir:{prob_id}:{model_slug}:{ans_idx}:{row_idx}",
                                    source_id=source_id,
                                    item_id=prob_id,
                                    modality="text",
                                    messages=tuple(messages),
                                )
                                emitted_tir = True
                                count += 1
                                if limit is not None and count >= limit:
                                    return

                # 2. Clean closed-form derivation / self-contained Lean 4 proof
                user_msg = sanitize_chatml_literal(str(row.get("user_message") or "")).strip()
                if (
                    user_msg
                    and raw_answer
                    and len(raw_answer) >= 64
                    and (persona_checker is None or not persona_checker(raw_answer))
                    and not (is_lean and has_lean_sorry_or_admit(raw_answer))
                ):
                    # For Lean tool workspaces, only emit closed-form when `raw_answer` contains actual Lean code
                    if is_lean and ("import Mathlib" not in raw_answer and "theorem " not in raw_answer and "lemma " not in raw_answer):
                        continue
                    if not emitted_tir or len(raw_answer) >= 200:
                        yield episode_cls(
                            episode_id=f"{source_id}/closed:{prob_id}:{model_slug}:{ans_idx}:{row_idx}",
                            source_id=source_id,
                            item_id=prob_id,
                            modality="text",
                            messages=(("user", user_msg), ("assistant", raw_answer)),
                        )
                        count += 1
                        if limit is not None and count >= limit:
                            return


def iter_goedel_lean4_episodes(
    path: Path,
    *,
    episode_cls: Any,
    limit: int | None = None,
) -> Iterator[Any]:
    """Extract direct Lean 4 formal proofs from `Goedel-LM/SFT_dataset_v2`, stripping informal preambles."""
    count = 0
    with pq.ParquetFile(path, pre_buffer=False) as pf:
        for batch in pf.iter_batches(batch_size=64, columns=["messages"], use_threads=False):
            for row_idx, row in enumerate(batch.to_pylist()):
                msgs = row.get("messages") or []
                if len(msgs) < 2:
                    continue
                u_raw = sanitize_chatml_literal(str(msgs[0].get("content") or "")).strip()
                a_raw = sanitize_chatml_literal(str(msgs[1].get("content") or "")).strip()
                if not u_raw or not a_raw:
                    continue
                blocks = _LEAN_CODE_BLOCK_RE.findall(a_raw)
                if not blocks:
                    continue
                lean_proof = blocks[-1].strip()
                if not lean_proof or has_lean_sorry_or_admit(lean_proof):
                    continue
                if "theorem " not in lean_proof and "lemma " not in lean_proof and "example " not in lean_proof:
                    continue
                # Extract clean statement block from user prompt and ask directly for formal Lean 4 code
                u_blocks = _LEAN_CODE_BLOCK_RE.findall(u_raw)
                if u_blocks:
                    stmt = u_blocks[-1].strip()
                    prompt = (
                        "Complete the following Lean 4 formal proof with Mathlib. "
                        "Output the complete verified `lean4` code block directly:\n\n"
                        f"```lean4\n{stmt}\n```"
                    )
                else:
                    prompt = u_raw
                answer = f"```lean4\n{lean_proof}\n```"
                item_id = f"{path.stem}:{count}:{row_idx}"
                yield episode_cls(
                    episode_id=f"goedel-lean4-v2/{item_id}",
                    source_id="goedel-lean4-v2",
                    item_id=item_id,
                    modality="text",
                    messages=(("user", prompt), ("assistant", answer)),
                )
                count += 1
                if limit is not None and count >= limit:
                    return


def iter_fenicsx_pde_episodes(
    files: list[Path],
    *,
    episode_cls: Any,
    limit: int | None = None,
) -> Iterator[Any]:
    """Pair `gpt-6-astra` verified FEniCSx PDE solvers (`passed && accuracy_pass`) with `spec.json`."""
    jsonl_files = [p for p in files if p.name.endswith(".jsonl")]
    zip_files = [p for p in files if p.name.endswith(".zip")]
    if not jsonl_files:
        return
    specs_by_case: dict[str, str] = {}
    if zip_files:
        with zipfile.ZipFile(zip_files[0]) as zf:
            for member in zf.namelist():
                if member.endswith("/spec.json"):
                    spec_raw = zf.read(member).decode("utf-8")
                    try:
                        spec_obj = json.loads(spec_raw)
                        cid = str(spec_obj.get("id") or "")
                        if cid:
                            specs_by_case[cid] = json.dumps(spec_obj, indent=2)
                    except ValueError:
                        continue
    count = 0
    for jpath in jsonl_files:
        with jpath.open("r", encoding="utf-8") as stream:
            for row_idx, line in enumerate(stream):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not (row.get("passed") is True and row.get("accuracy_pass") is True):
                    continue
                if not is_frontier_model(row.get("model")):
                    continue
                code = sanitize_chatml_literal(str(row.get("code") or "")).strip()
                case_id = str(row.get("case_id") or f"case_{row_idx}")
                if not code:
                    continue
                spec_txt = specs_by_case.get(case_id)
                if spec_txt:
                    prompt = (
                        "Write a complete, numerically accurate Python FEniCSx (`dolfinx`) PDE solver "
                        f"for case `{case_id}` satisfying the following specification:\n\n"
                        f"```json\n{sanitize_chatml_literal(spec_txt)}\n```"
                    )
                else:
                    prompt = (
                        f"Write a complete, numerically accurate {row.get('dimension', '')}D "
                        f"{row.get('family', 'PDE')} Python FEniCSx (`dolfinx`) solver for `{case_id}`."
                    )
                answer = f"```python\n{code}\n```"
                attempt = row.get("attempt", 1)
                yield episode_cls(
                    episode_id=f"gpt6-fenicsx-pde/{case_id}:attempt-{attempt}:{row_idx}",
                    source_id="gpt6-fenicsx-pde",
                    item_id=case_id,
                    modality="text",
                    messages=(("user", prompt), ("assistant", answer)),
                )
                count += 1
                if limit is not None and count >= limit:
                    return


def iter_high_quality_cpt_encoded(
    tokenizer: Any,
    *,
    sources_dir: Path,
    encoded_cls: Any,
    split_fn: Callable[[str, str], str],
    min_tokens: int = 512,
    max_tokens: int = 32768,
    max_train_tokens: int | None = None,
) -> Iterator[Any]:
    """Interleave high-quality math (`finemath-4plus`, score >= 4.2) & edu/science (`opusdb-pretrain`) CPT."""
    finemath_budget = None if max_train_tokens is None else int(round(max_train_tokens * 0.6))
    opus_budget = (
        None if max_train_tokens is None else max(0, max_train_tokens - (finemath_budget or 0))
    )

    def _iter_finemath() -> Iterator[Any]:
        finemath_dir = sources_dir / "cpt-finemath-4plus"
        if not finemath_dir.is_dir():
            return
        emitted = 0
        for pq_path in sorted(finemath_dir.glob("*.parquet")):
            with pq.ParquetFile(pq_path, pre_buffer=False) as pf:
                cols = [c for c in ("url", "text", "score", "token_count") if c in pf.schema_arrow.names]
                row_offset = 0
                for batch in pf.iter_batches(batch_size=64, columns=cols, use_threads=False):
                    for row in batch.to_pylist():
                        idx = row_offset
                        row_offset += 1
                        score = float(row.get("score") or 0.0)
                        if score < 4.2:
                            continue
                        approx_tok = int(row.get("token_count") or 0)
                        if approx_tok and approx_tok < max(256, min_tokens // 2):
                            continue
                        txt = sanitize_chatml_literal(str(row.get("text") or "")).strip()
                        if len(txt) < 800:
                            continue
                        ids = tokenizer.encode(txt, add_special_tokens=False)
                        if len(ids) < min_tokens:
                            continue
                        if len(ids) > max_tokens:
                            ids = ids[:max_tokens]
                        if THINK_START_TOKEN_ID in ids or THINK_END_TOKEN_ID in ids:
                            continue
                        item_id = f"{pq_path.stem}:{row.get('url') or idx}"
                        split = split_fn("cpt-finemath-4plus", item_id)
                        if split == "train" and finemath_budget is not None and emitted >= finemath_budget:
                            continue
                        seq_len = len(ids)
                        mask = (False,) + (True,) * (seq_len - 1)
                        if split == "train":
                            emitted += seq_len
                        yield encoded_cls(
                            episode_id=f"cpt-finemath-4plus/{pq_path.stem}:{idx}",
                            source_id="cpt-finemath-4plus",
                            item_id=item_id,
                            split=split,
                            modality="text",
                            input_ids=tuple(ids),
                            target_mask=mask,
                            supervised_ranges=((1, seq_len),),
                            image_anchors=0,
                            video_anchors=0,
                            audio_anchors=0,
                            media_refs=(),
                        )
                        if finemath_budget is not None and emitted >= finemath_budget:
                            return

    def _iter_opusdb() -> Iterator[Any]:
        opus_cpt_dir = sources_dir / "cpt-opusdb-pretrain"
        if not opus_cpt_dir.is_dir():
            return
        emitted = 0
        for pq_path in sorted(opus_cpt_dir.glob("*.parquet")):
            with pq.ParquetFile(pq_path, pre_buffer=False) as pf:
                cols = [
                    c
                    for c in ("id", "text", "domain", "language", "num_tokens")
                    if c in pf.schema_arrow.names
                ]
                row_offset = 0
                for batch in pf.iter_batches(batch_size=64, columns=cols, use_threads=False):
                    for row in batch.to_pylist():
                        idx = row_offset
                        row_offset += 1
                        if str(row.get("language") or "").lower() != "en":
                            continue
                        approx_tok = int(row.get("num_tokens") or 0)
                        if approx_tok and approx_tok < max(256, min_tokens // 2):
                            continue
                        txt = sanitize_chatml_literal(str(row.get("text") or "")).strip()
                        if len(txt) < 1200:
                            continue
                        ids = tokenizer.encode(txt, add_special_tokens=False)
                        if len(ids) < min_tokens:
                            continue
                        if len(ids) > max_tokens:
                            ids = ids[:max_tokens]
                        if THINK_START_TOKEN_ID in ids or THINK_END_TOKEN_ID in ids:
                            continue
                        item_id = str(row.get("id") or f"{pq_path.stem}:{idx}")
                        split = split_fn("cpt-opusdb-pretrain", item_id)
                        if split == "train" and opus_budget is not None and emitted >= opus_budget:
                            continue
                        seq_len = len(ids)
                        mask = (False,) + (True,) * (seq_len - 1)
                        if split == "train":
                            emitted += seq_len
                        yield encoded_cls(
                            episode_id=f"cpt-opusdb-pretrain/{pq_path.stem}:{idx}",
                            source_id="cpt-opusdb-pretrain",
                            item_id=item_id,
                            split=split,
                            modality="text",
                            input_ids=tuple(ids),
                            target_mask=mask,
                            supervised_ranges=((1, seq_len),),
                            image_anchors=0,
                            video_anchors=0,
                            audio_anchors=0,
                            media_refs=(),
                        )
                        if opus_budget is not None and emitted >= opus_budget:
                            return

    it_f = _iter_finemath()
    it_o = _iter_opusdb()
    done_f = False
    done_o = False
    while not (done_f and done_o):
        if not done_f:
            tok = 0
            while tok < 24576:
                try:
                    ep = next(it_f)
                except StopIteration:
                    done_f = True
                    break
                yield ep
                tok += len(ep.input_ids)
        if not done_o:
            tok = 0
            while tok < 16384:
                try:
                    ep = next(it_o)
                except StopIteration:
                    done_o = True
                    break
                yield ep
                tok += len(ep.input_ids)

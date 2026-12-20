# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Verified Late-2026 GPT/Claude Plan-A SFT dataset parsers.

All parsers enforce ATSA's non-negotiable data invariants:
1. Strict Late-2026 OpenAI GPT (`GPT-6.3/6.2/6.1/6/5.6`) & Anthropic Claude
   (`Opus 5.5/5`, `Fable 5.2/5.1/5`, `Sonnet 5.5/5`) teacher verification.
2. External verification / score gating (`resolved == 1`, `success == 1`, `reward > 0`,
   `codegen_score_pct >= 90`, `testgen_validity_pct >= 90 & mutation >= 50`, etc.).
3. Implicit Latent-CoT ONLY: zero `<think>`, `<thought>`, `<reasoning>`, `thinking`,
   or `reasoning_content` blocks anywhere in assistant turns.
4. Strict assistant-only loss-mask compatibility: tool definitions live strictly in
   `system`, prompts in `user`, tool outputs/observations in `tool`, and ONLY genuine
   model-generated replies, tool calls, and self-corrections in `assistant` (never
   synthesizing fake closing prose).
"""

from __future__ import annotations

import ast
import csv
import gzip
import io
import json
from pathlib import Path
import re
import tarfile
from typing import Any, Callable, Iterator

import zstandard as zstd

from tools.phase2b_sources import (
    _inject_tools_into_system,
    format_tool_call_block,
    format_tool_result_turn,
    is_frontier_model,
    sanitize_chatml_literal,
    strip_explicit_cot,
)

# Exact 6 arXiv paper IDs in brokenarxiv-0626 that overlap with held-out arxivmath-0626!
BROKENARXIV_0626_HELDOUT_PAPER_IDS: frozenset[str] = frozenset(
    {
        "2606.05830",
        "2606.06945",
        "2606.08913",
        "2606.19095",
        "2606.21049",
        "2606.29216",
    }
)


def unwrap_structured_text(content: Any, *, drop_thinking: bool = True) -> str:
    """Extract plain text from string, JSON-encoded content-block list, or block list."""
    if content is None:
        return ""
    if isinstance(content, str):
        s = content.strip()
        if s.startswith("[{") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return unwrap_structured_text(parsed, drop_thinking=drop_thinking)
            except ValueError:
                try:
                    parsed = ast.literal_eval(s)
                    if isinstance(parsed, list):
                        return unwrap_structured_text(parsed, drop_thinking=drop_thinking)
                except (ValueError, SyntaxError):
                    pass
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item)
            elif isinstance(item, dict):
                itype = str(item.get("type") or "").lower()
                if drop_thinking and ("think" in itype or "reason" in itype):
                    continue
                if itype in ("text", "input_text", "output_text", "message", ""):
                    txt = item.get("text") if "text" in item else item.get("content", "")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt)
        return "\n".join(parts)
    if isinstance(content, dict):
        if "text" in content and isinstance(content["text"], str):
            return content["text"]
        if "content" in content:
            return unwrap_structured_text(content["content"], drop_thinking=drop_thinking)
        return json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    return str(content)


def normalize_chat_messages(
    raw_messages: list[dict[str, Any]],
    *,
    tools: Any = None,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    max_tool_chars: int = 16000,
) -> list[tuple[str, str]]:
    """Normalize OpenAI/Anthropic/Codex message lists into strict ATSA `(role, content)` turns.

    Guarantees:
      - `system`/`developer` + optional `tools` -> `system` (non-supervised)
      - `user` -> `user` (non-supervised); embedded Anthropic `tool_result` blocks -> `tool`
      - `assistant` -> `assistant` ONLY for model prose + `<tool_call>` blocks, stripping all
        explicit CoT / `thinking` / `reasoning_content` / `reasoning` blocks
      - `tool`/`tool_response`/`function`/`observation`/`environment` -> `tool` (non-supervised)
      - Trims trailing non-assistant turns so supervision ends on a real model action/reply.
    """
    messages: list[tuple[str, str]] = []
    asst_parts: list[str] = []
    tool_parts: list[str] = []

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

    for msg in raw_messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("type") or "").strip().lower()
        content = msg.get("content")

        if role in ("system", "developer"):
            _flush_t()
            _flush_a()
            s_txt = sanitize_chatml_literal(unwrap_structured_text(content, drop_thinking=True)).strip()
            if s_txt:
                if not messages:
                    messages.append(("system", s_txt))
                elif messages[0][0] == "system" and s_txt not in messages[0][1]:
                    messages[0] = ("system", f"{messages[0][1]}\n\n{s_txt}")

        elif role == "user":
            if isinstance(content, list):
                user_texts: list[str] = []
                for blk in content:
                    if isinstance(blk, str) and blk.strip():
                        user_texts.append(sanitize_chatml_literal(blk).strip())
                    elif isinstance(blk, dict):
                        btype = str(blk.get("type") or "").lower()
                        if btype == "tool_result":
                            _flush_a()
                            rc = unwrap_structured_text(blk.get("content", ""), drop_thinking=True)
                            tool_parts.append(
                                format_tool_result_turn(
                                    rc,
                                    call_id=blk.get("tool_use_id") or blk.get("call_id"),
                                    tool_name=blk.get("name"),
                                    max_chars=max_tool_chars,
                                )
                            )
                        elif btype in ("text", "input_text", ""):
                            t_s = sanitize_chatml_literal(str(blk.get("text") or blk.get("content") or "")).strip()
                            if t_s:
                                user_texts.append(t_s)
                if user_texts:
                    _flush_t()
                    _flush_a()
                    messages.append(("user", "\n\n".join(user_texts)))
            else:
                u_txt = sanitize_chatml_literal(unwrap_structured_text(content, drop_thinking=True)).strip()
                if u_txt:
                    _flush_t()
                    _flush_a()
                    messages.append(("user", u_txt))

        elif role in ("assistant", "model", "agent"):
            _flush_t()
            # Explicitly ignore `reasoning_content`, `reasoning`, `thinking` fields!
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, str):
                        prose = strip_explicit_cot(blk, boilerplate_cleaner=boilerplate_cleaner)
                        if prose:
                            if persona_checker is not None and persona_checker(prose):
                                return []
                            asst_parts.append(prose)
                    elif isinstance(blk, dict):
                        btype = str(blk.get("type") or "").lower()
                        if "think" in btype or "reason" in btype:
                            continue
                        if btype in ("text", "output_text", ""):
                            prose = strip_explicit_cot(
                                str(blk.get("text") or blk.get("content") or ""),
                                boilerplate_cleaner=boilerplate_cleaner,
                            )
                            if prose:
                                if persona_checker is not None and persona_checker(prose):
                                    return []
                                asst_parts.append(prose)
                        elif btype in ("tool_use", "tool_call", "function_call"):
                            asst_parts.append(
                                format_tool_call_block(
                                    str(blk.get("name") or blk.get("tool_name") or "tool"),
                                    blk.get("input", blk.get("arguments", {})),
                                    call_id=blk.get("id") or blk.get("call_id"),
                                )
                            )
            else:
                prose = strip_explicit_cot(
                    unwrap_structured_text(content, drop_thinking=True),
                    boilerplate_cleaner=boilerplate_cleaner,
                )
                if prose:
                    if persona_checker is not None and persona_checker(prose):
                        return []
                    asst_parts.append(prose)

            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                t_name = str(fn.get("name") or tc.get("name") or tc.get("function_name") or "tool")
                t_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments", tc.get("input", {}))
                t_id = tc.get("id") or tc.get("call_id") or tc.get("tool_call_id")
                asst_parts.append(format_tool_call_block(t_name, t_args, call_id=t_id))

        elif role in ("tool", "tool_response", "function", "observation", "environment"):
            _flush_a()
            raw_out = unwrap_structured_text(content, drop_thinking=True)
            tool_parts.append(
                format_tool_result_turn(
                    raw_out,
                    call_id=msg.get("tool_call_id") or msg.get("call_id") or msg.get("id"),
                    tool_name=msg.get("name") or msg.get("tool_name"),
                    max_chars=max_tool_chars,
                )
            )

    _flush_t()
    _flush_a()
    _inject_tools_into_system(messages, tools)

    while messages and messages[-1][0] != "assistant":
        messages.pop()
    if len(messages) < 2 or not any(r == "user" for r, _ in messages) or not any(r == "assistant" for r, _ in messages):
        return []
    return messages


def _all_session_models_frontier(md: dict[str, Any]) -> bool:
    """Require at least one recognized late-2026 GPT/Claude model and ZERO older/non-frontier mixed models."""
    raw_models = md.get("models")
    candidates: list[str] = []
    if isinstance(raw_models, list) and raw_models:
        candidates = [str(x).strip() for x in raw_models if str(x).strip()]
    else:
        m = str(md.get("model") or md.get("model_name") or "").strip()
        if m:
            candidates = [p.strip() for p in re.split(r"\s*\+\s*", m) if p.strip()]
    if not candidates:
        return False
    return all(is_frontier_model(c) for c in candidates)


def iter_share_codex_episodes(
    path: Path,
    *,
    source_id: str = "share-codex-2026",
    episode_cls: Any,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    limit: int | None = None,
) -> Iterator[Any]:
    """Convert `nmuendler/share-codex` strictly keeping late-2026 `gpt-5.6-sol` sessions ONLY."""
    if not path.name.endswith(".jsonl"):
        return
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for row_idx, line in enumerate(stream):
            if not line.strip():
                continue
            # Fast pre-filter before json.loads on 576 MB file
            if not any(k in line.lower() for k in ("gpt-5.6", "gpt-6", "opus-5", "fable-5", "sonnet-5")):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            md = row.get("metadata") or {}
            if not _all_session_models_frontier(md):
                continue
            raw_msgs = row.get("messages") or []
            if len(raw_msgs) < 3:
                continue
            messages = normalize_chat_messages(
                raw_msgs,
                tools=row.get("tools"),
                boilerplate_cleaner=boilerplate_cleaner,
                persona_checker=persona_checker,
                max_tool_chars=16000,
            )
            if len(messages) < 3:
                continue
            sid = str(row.get("id") or f"row_{row_idx}")
            yield episode_cls(
                episode_id=f"{source_id}/{sid}",
                source_id=source_id,
                item_id=sid,
                modality="text",
                messages=tuple(messages),
            )
            count += 1
            if limit is not None and count >= limit:
                return


def _load_testsuitebench_score_rows(repo_dir: Path) -> list[dict[str, Any]]:
    """Load per-instance score rows from `repo_dir/scores.csv` or `testsuitebench-meta/official_model_instance_scores.json`."""
    scores_path = repo_dir / "scores.csv"
    if scores_path.is_file():
        with scores_path.open("r", encoding="utf-8", errors="replace") as f:
            return list(csv.DictReader(f))

    # Fallback: resolve via sibling `testsuitebench-meta/{index.json,official_model_instance_scores.json}`
    meta_dir = repo_dir.parent / "testsuitebench-meta"
    scores_json = meta_dir / "official_model_instance_scores.json"
    if not scores_json.is_file():
        return []

    official = json.loads(scores_json.read_text(encoding="utf-8", errors="replace"))
    fields = official.get("fields") or []
    runs = official.get("runs") or {}
    if not fields or not runs:
        return []

    # Resolve run key from index.json (`repo_id` ending with `/{repo_dir.name}` -> `website_run_id`) or manifest.json
    run_key: str | None = None
    model_name = repo_dir.name
    idx_path = meta_dir / "index.json"
    if idx_path.is_file():
        idx_obj = json.loads(idx_path.read_text(encoding="utf-8", errors="replace"))
        for cfg in idx_obj.get("configurations") or []:
            rid = str(cfg.get("repo_id") or "")
            if rid.endswith("/" + repo_dir.name):
                wrun = str(cfg.get("website_run_id") or "")
                model_name = str(cfg.get("model") or model_name)
                if wrun in runs:
                    run_key = wrun
                    break

    if run_key is None and (repo_dir / "manifest.json").is_file():
        man = json.loads((repo_dir / "manifest.json").read_text(encoding="utf-8", errors="replace"))
        cid = str(man.get("configuration_id") or "")
        model_name = str(man.get("model") or model_name)
        if cid in runs:
            run_key = cid
        elif cid.endswith("_default") and cid.replace("_default", "_low") in runs:
            run_key = cid.replace("_default", "_low")

    if run_key is None or run_key not in runs:
        return []

    i_id = fields.index("instance_id")
    i_cg = fields.index("codegen_score_pct")
    i_tv = fields.index("testgen_validity_pct")
    i_tm = fields.index("testgen_mutation_score_pct")
    out: list[dict[str, Any]] = []
    for raw_row in runs[run_key].get("rows") or []:
        cg_val = raw_row[i_cg]
        tv_val = raw_row[i_tv]
        tm_val = raw_row[i_tm]
        out.append(
            {
                "model": model_name,
                "instance_id": str(raw_row[i_id]),
                "codegen_evaluation_status": "complete" if cg_val not in ("", None) else "",
                "codegen_score_pct": cg_val if cg_val not in ("", None) else 0.0,
                "testgen_evaluation_status": "complete" if (tv_val not in ("", None) and tm_val not in ("", None)) else "",
                "testgen_validity_pct": tv_val if tv_val not in ("", None) else 0.0,
                "testgen_mutation_score_pct": tm_val if tm_val not in ("", None) else 0.0,
            }
        )
    return out


def iter_testsuitebench_episodes(
    repo_dir: Path,
    *,
    source_id: str,
    episode_cls: Any,
    min_codegen_pct: float = 90.0,
    min_testgen_validity_pct: float = 90.0,
    min_testgen_mutation_pct: float = 50.0,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    limit: int | None = None,
) -> Iterator[Any]:
    """Convert verified high-scoring `Kazuki1450/pb-traj-*` codegen & testgen trajectories."""
    score_rows = _load_testsuitebench_score_rows(repo_dir)
    if not score_rows:
        return
    count = 0
    for row in score_rows:
        model_name = str(row.get("model") or row.get("model_label") or "")
        if not is_frontier_model(model_name, source_id):
            continue
        iid = str(row.get("instance_id") or "").strip()
        if not iid:
            continue

        tasks_to_emit: list[tuple[str, Path]] = []
        try:
            if (
                str(row.get("codegen_evaluation_status") or "").strip() == "complete"
                and float(row.get("codegen_score_pct") or 0.0) >= min_codegen_pct
            ):
                cg_dir = repo_dir / "codegen" / iid
                if cg_dir.is_dir():
                    for tp in sorted(cg_dir.glob("*traj*.json")):
                        tasks_to_emit.append(("codegen", tp))
                        break
        except ValueError:
            pass

        try:
            if (
                str(row.get("testgen_evaluation_status") or "").strip() == "complete"
                and float(row.get("testgen_validity_pct") or 0.0) >= min_testgen_validity_pct
                and float(row.get("testgen_mutation_score_pct") or 0.0) >= min_testgen_mutation_pct
            ):
                tg_dir = repo_dir / "testgen" / iid
                if tg_dir.is_dir():
                    for tp in sorted(tg_dir.glob("*traj*.json")):
                        tasks_to_emit.append(("testgen", tp))
                        break
        except ValueError:
            pass

        for mode, traj_path in tasks_to_emit:
            try:
                obj = json.loads(traj_path.read_text(encoding="utf-8", errors="replace"))
            except ValueError:
                continue
            raw_msgs = obj.get("messages") or []
            if len(raw_msgs) < 2:
                continue
            messages = normalize_chat_messages(
                raw_msgs,
                tools=obj.get("tools"),
                boilerplate_cleaner=boilerplate_cleaner,
                persona_checker=persona_checker,
                max_tool_chars=16000,
            )
            if len(messages) < 3:
                continue
            yield episode_cls(
                episode_id=f"{source_id}/{mode}:{iid}",
                source_id=source_id,
                item_id=f"{mode}:{iid}",
                modality="text",
                messages=tuple(messages),
            )
            count += 1
            if limit is not None and count >= limit:
                return


FRONTIERCS2_MODEL_CANONICAL: dict[str, str] = {
    "astra": "gpt-6-astra",
    "astra62": "gpt-6.2-astra",
    "sol": "gpt-6.1-sol",
    "sol62": "gpt-6.2-sol",
    "terra": "gpt-6.1-terra",
    "opus": "claude-opus-5.5",
    "fable51": "claude-fable-5.1",
    "sonnet55": "claude-sonnet-5.5",
}
FRONTIERCS2_ALLOWED_MODELS: frozenset[str] = frozenset(FRONTIERCS2_MODEL_CANONICAL.keys())

_CODEX_EXEC_STATUS_RE = re.compile(r"^ (?:succeeded|exited \d+) in [\d.]+(?:ms|s):$")
_CODEX_TOKENS_RE = re.compile(r"^[\d,]+$")

_FRONTIERCS2_DEFAULT_USER_PROMPT = (
    "Solve the evaluation task in /frontier/task/README.md.\n\n"
    "Before doing any task work, read that file completely. Work only in /workspace, "
    "verify your solution on train submissions, iterate to beat the reference on all metrics, "
    "and submit the final tar once passing."
)


def _parse_responses_api_sse_output(raw_bytes: bytes) -> list[dict[str, Any]]:
    """Extract the final `response.completed` output items from an OpenAI Responses API SSE response."""
    text = raw_bytes.decode("utf-8", errors="replace")
    completed_output: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except ValueError:
            continue
        if obj.get("type") == "response.completed":
            out = (obj.get("response") or {}).get("output")
            if isinstance(out, list):
                completed_output = out
    return completed_output


def _parse_frontiercs2_responses_api(
    tf: tarfile.TarFile,
    *,
    model_id: str,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    max_tool_chars: int = 16000,
) -> list[tuple[str, str]]:
    """Parse FrontierCS2 OpenAI Responses API traffic (`astra`, `sol`, `terra`)."""
    names = tf.getnames()
    reqs = sorted(n for n in names if "models/primary/traffic/" in n and n.endswith(".request.bin"))
    if not reqs:
        return []
    last_req_name = reqs[-1]
    last_resp_name = last_req_name[: -len(".request.bin")] + ".response.bin"
    try:
        req_obj = json.loads(tf.extractfile(last_req_name).read().decode("utf-8", errors="replace"))
    except Exception:
        return []
    req_model = str(req_obj.get("model") or "").strip()
    canonical_model = FRONTIERCS2_MODEL_CANONICAL.get(model_id, "")
    if req_model and req_model != "<redacted-alias>":
        if not is_frontier_model(req_model, canonical_model):
            return []
    elif not is_frontier_model(canonical_model):
        return []

    items: list[dict[str, Any]] = list(req_obj.get("input") or [])
    if last_resp_name in names:
        try:
            items.extend(_parse_responses_api_sse_output(tf.extractfile(last_resp_name).read()))
        except Exception:
            pass

    raw_msgs: list[dict[str, Any]] = []
    instr = str(req_obj.get("instructions") or "").strip()
    if instr:
        raw_msgs.append({"role": "system", "content": instr})

    for item in items:
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type") or "").lower()
        if "reason" in itype or "think" in itype or itype == "compaction":
            continue
        if itype == "message":
            role = str(item.get("role") or "").lower()
            raw_msgs.append({"role": role, "content": item.get("content")})
        elif itype == "function_call":
            raw_msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": item.get("call_id") or item.get("id"),
                            "name": item.get("name") or "tool",
                            "arguments": item.get("arguments", {}),
                        }
                    ],
                }
            )
        elif itype == "function_call_output":
            raw_msgs.append(
                {
                    "role": "tool",
                    "call_id": item.get("call_id") or item.get("id"),
                    "content": item.get("output", ""),
                }
            )

    return normalize_chat_messages(
        raw_msgs,
        tools=req_obj.get("tools"),
        boilerplate_cleaner=boilerplate_cleaner,
        persona_checker=persona_checker,
        max_tool_chars=max_tool_chars,
    )


def _parse_frontiercs2_claude_code(
    tf: tarfile.TarFile,
    *,
    model_id: str,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    max_tool_chars: int = 16000,
) -> list[tuple[str, str]]:
    """Parse FrontierCS2 Claude Code streams (`opus`, `fable51`, `sonnet55`)."""
    names = sorted(
        n for n in tf.getnames() if "agent-traces/claude-code/" in n and n.endswith(".bin")
    )
    if not names:
        return []
    buf = b"".join(tf.extractfile(n).read() for n in names)
    raw_msgs: list[dict[str, Any]] = []
    tools_list: list[str] | None = None
    verified_models: set[str] = set()

    for line in buf.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        etype = obj.get("type")
        if etype == "system" and obj.get("subtype") == "init":
            if tools_list is None and isinstance(obj.get("tools"), list):
                tools_list = [str(t) for t in obj["tools"] if t]
        elif etype in ("user", "assistant"):
            msg = obj.get("message")
            if not isinstance(msg, dict):
                continue
            if etype == "assistant":
                m_str = str(msg.get("model") or "").strip()
                if m_str == "<synthetic>":
                    continue
                if m_str:
                    if not is_frontier_model(m_str, model_id):
                        return []
                    verified_models.add(m_str)
            raw_msgs.append({"role": etype, "content": msg.get("content")})

    if not verified_models or not raw_msgs:
        return []

    messages = normalize_chat_messages(
        raw_msgs,
        tools=tools_list,
        boilerplate_cleaner=boilerplate_cleaner,
        persona_checker=persona_checker,
        max_tool_chars=max_tool_chars,
    )
    # Claude Code event logs omit the initial user prompt and begin with assistant reading README.md.
    if not messages:
        # Normalize without requiring an initial user message, then prepend the standard non-supervised user prompt.
        raw_with_user = [{"role": "user", "content": _FRONTIERCS2_DEFAULT_USER_PROMPT}] + raw_msgs
        messages = normalize_chat_messages(
            raw_with_user,
            tools=tools_list,
            boilerplate_cleaner=boilerplate_cleaner,
            persona_checker=persona_checker,
            max_tool_chars=max_tool_chars,
        )
    elif not any(r == "user" for r, _ in messages):
        insert_at = 1 if messages and messages[0][0] == "system" else 0
        messages.insert(insert_at, ("user", _FRONTIERCS2_DEFAULT_USER_PROMPT))
    return messages


def _parse_frontiercs2_codex_cli(
    tf: tarfile.TarFile,
    *,
    model_id: str,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    max_tool_chars: int = 16000,
) -> list[tuple[str, str]]:
    """Parse FrontierCS2 Codex CLI transcript (`sol62`, `astra62` -> `agent/log/command.stderr`)."""
    if "agent/log/command.stderr" not in tf.getnames():
        return []
    stderr = tf.extractfile("agent/log/command.stderr").read().decode("utf-8", errors="replace")
    lines = stderr.splitlines()
    if len(lines) < 10:
        return []

    # Verify model line in header between first and second `--------`
    header_model = ""
    sep_indices = [idx for idx, ln in enumerate(lines[:40]) if ln.strip() == "--------"]
    if len(sep_indices) < 2:
        return []
    for ln in lines[sep_indices[0] + 1 : sep_indices[1]]:
        if ln.lower().startswith("model:"):
            header_model = ln.split(":", 1)[1].strip()
            break
    if not is_frontier_model(header_model, model_id):
        return []

    # Helper to test if lines[idx] starts a genuine `exec` command block
    def _match_exec_at(idx: int) -> tuple[int, str, str] | None:
        if lines[idx] != "exec":
            return None
        for j in range(idx + 1, min(len(lines), idx + 25)):
            if _CODEX_EXEC_STATUS_RE.match(lines[j]):
                cmd_block = "\n".join(lines[idx + 1 : j]).strip()
                split_pos = cmd_block.rfind(" in /")
                if split_pos != -1:
                    cmd = cmd_block[:split_pos].strip()
                    workdir = cmd_block[split_pos + 4 :].strip()
                    return (j, cmd, workdir)
                return None
        return None

    # Walk lines after second `--------`
    raw_msgs: list[dict[str, Any]] = []
    tools_def = [
        {
            "type": "function",
            "function": {
                "name": "exec_command",
                "description": "Execute a shell command in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}, "workdir": {"type": "string"}},
                    "required": ["cmd"],
                },
            },
        }
    ]
    i = sep_indices[1] + 1
    mode: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        nonlocal buf
        text = "\n".join(buf).strip()
        buf = []
        if not text or mode in (None, "thinking", "tokens"):
            return
        if mode == "user":
            raw_msgs.append({"role": "user", "content": text})
        elif mode == "codex":
            raw_msgs.append({"role": "assistant", "content": text})
        elif mode == "tool":
            raw_msgs.append({"role": "tool", "name": "exec_command", "content": text})

    while i < len(lines):
        ln = lines[i]
        # Start of initial `user` section
        if mode is None and ln == "user":
            mode = "user"
            i += 1
            continue
        # End-of-run token usage footer
        if ln == "tokens used" and i + 1 < len(lines) and _CODEX_TOKENS_RE.match(lines[i + 1].strip()):
            _flush()
            mode = "tokens"
            break
        # Genuine `exec` invocation
        ex = _match_exec_at(i)
        if ex is not None:
            _flush()
            status_idx, cmd, workdir = ex
            raw_msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "name": "exec_command",
                            "arguments": {"cmd": cmd, "workdir": workdir},
                        }
                    ],
                }
            )
            mode = "tool"
            buf = [lines[status_idx].strip()]
            i = status_idx + 1
            continue
        # Genuine `codex` commentary header (only after blank line or initial user block)
        if ln == "codex" and (i == 0 or lines[i - 1] == "") and i + 1 < len(lines) and lines[i + 1].strip():
            _flush()
            mode = "codex"
            i += 1
            continue
        # Drop any explicit `thinking` block if present
        if ln == "thinking" and (i == 0 or lines[i - 1] == ""):
            _flush()
            mode = "thinking"
            i += 1
            continue
        buf.append(ln)
        i += 1

    _flush()
    return normalize_chat_messages(
        raw_msgs,
        tools=tools_def,
        boilerplate_cleaner=boilerplate_cleaner,
        persona_checker=persona_checker,
        max_tool_chars=max_tool_chars,
    )


def iter_frontiercs2_episodes(
    repo_dir: Path,
    *,
    source_id: str = "frontiercs2-2026",
    episode_cls: Any,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    limit: int | None = None,
) -> Iterator[Any]:
    """Convert verified `verdict == PASS` FrontierCS2 traces across all 8 late-2026 GPT/Claude models."""
    meta_path = repo_dir / "metadata" / "formal-results.json"
    if not meta_path.is_file():
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8", errors="replace"))
    count = 0
    for run in meta.get("runs") or []:
        if str(run.get("verdict") or "").upper() != "PASS":
            continue
        model_id = str(run.get("model_id") or "").strip()
        if model_id not in FRONTIERCS2_ALLOWED_MODELS:
            continue
        task = str(run.get("task") or "").strip()
        if not task:
            continue
        ev_path = repo_dir / "traces" / task / model_id / "evidence.tar.zst"
        if not ev_path.is_file():
            continue
        try:
            dctx = zstd.ZstdDecompressor()
            with ev_path.open("rb") as fh, dctx.stream_reader(fh) as reader:
                tar_bytes = reader.read()
            with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
                names = tf.getnames()
                if any("models/primary/traffic/" in n and n.endswith(".request.bin") for n in names):
                    messages = _parse_frontiercs2_responses_api(
                        tf,
                        model_id=model_id,
                        boilerplate_cleaner=boilerplate_cleaner,
                        persona_checker=persona_checker,
                    )
                elif any("agent-traces/claude-code/" in n and n.endswith(".bin") for n in names):
                    messages = _parse_frontiercs2_claude_code(
                        tf,
                        model_id=model_id,
                        boilerplate_cleaner=boilerplate_cleaner,
                        persona_checker=persona_checker,
                    )
                elif "agent/log/command.stderr" in names:
                    messages = _parse_frontiercs2_codex_cli(
                        tf,
                        model_id=model_id,
                        boilerplate_cleaner=boilerplate_cleaner,
                        persona_checker=persona_checker,
                    )
                else:
                    messages = []
        except Exception:
            continue

        if len(messages) < 3:
            continue
        yield episode_cls(
            episode_id=f"{source_id}/{task}:{model_id}",
            source_id=source_id,
            item_id=f"{task}:{model_id}",
            modality="text",
            messages=tuple(messages),
        )
        count += 1
        if limit is not None and count >= limit:
            return


def iter_terminal_bench_science_episodes(
    repo_dir: Path,
    *,
    source_id: str = "terminal-bench-science-2026",
    episode_cls: Any,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    limit: int | None = None,
) -> Iterator[Any]:
    """Convert verified `reward >= 1` late-2026 GPT/Claude ATIF-v1.7 trajectories from `terminal-bench-science`."""
    trials_csv = repo_dir / "analysis" / "trials.csv"
    if not trials_csv.is_file():
        return

    # Map raw_path -> set of passing frontier trial_ids (strictly late-2026 GPT/Claude, reward >= 1)
    wanted_by_file: dict[Path, dict[str, dict[str, str]]] = {}
    with trials_csv.open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            model = str(row.get("model") or "").strip()
            if not is_frontier_model(model):
                continue
            try:
                if float(row.get("reward") or 0.0) < 1.0:
                    continue
            except ValueError:
                continue
            rp_rel = str(row.get("raw_path") or "").strip()
            tid = str(row.get("trial_id") or "").strip()
            if not rp_rel or not tid:
                continue
            rp = repo_dir / rp_rel
            if not rp.is_file():
                continue
            wanted_by_file.setdefault(rp, {})[tid] = row

    count = 0
    for rp in sorted(wanted_by_file.keys()):
        wanted = wanted_by_file[rp]
        try:
            with gzip.open(rp, "rt", encoding="utf-8", errors="replace") as gf:
                for line in gf:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        continue
                    tid = str(obj.get("trial_id") or "").strip()
                    if tid not in wanted:
                        continue
                    trial = obj.get("trial") or {}
                    try:
                        if float(trial.get("reward") or 0.0) < 1.0:
                            continue
                    except ValueError:
                        continue
                    row_meta = wanted[tid]
                    m_trial = str(trial.get("model_name") or obj.get("model") or row_meta.get("model") or "")
                    if not is_frontier_model(m_trial, row_meta.get("model")):
                        continue

                    traj = obj.get("trajectory") or {}
                    steps = traj.get("steps") or []
                    if not steps:
                        continue

                    raw_msgs: list[dict[str, Any]] = []
                    bad_model = False
                    for st in steps:
                        if not isinstance(st, dict):
                            continue
                        src = str(st.get("source") or "").strip().lower()
                        if src == "system":
                            raw_msgs.append({"role": "system", "content": st.get("message") or ""})
                        elif src == "user":
                            raw_msgs.append({"role": "user", "content": st.get("message") or ""})
                        elif src == "agent":
                            st_model = str(st.get("model_name") or "").strip()
                            if st_model == "<synthetic>":
                                continue
                            if st_model and not is_frontier_model(st_model, m_trial):
                                bad_model = True
                                break
                            # Strictly ignore `reasoning_content` (Implicit Latent-CoT only!)
                            tcs = []
                            for tc in st.get("tool_calls") or []:
                                if not isinstance(tc, dict):
                                    continue
                                tcs.append(
                                    {
                                        "id": tc.get("tool_call_id") or tc.get("id"),
                                        "name": tc.get("function_name") or tc.get("name") or "tool",
                                        "arguments": tc.get("arguments", {}),
                                    }
                                )
                            raw_msgs.append(
                                {
                                    "role": "assistant",
                                    "content": st.get("message") or "",
                                    "tool_calls": tcs,
                                }
                            )
                            obs = st.get("observation")
                            if isinstance(obs, dict):
                                for res in obs.get("results") or []:
                                    if not isinstance(res, dict):
                                        continue
                                    raw_msgs.append(
                                        {
                                            "role": "tool",
                                            "call_id": res.get("source_call_id") or res.get("call_id"),
                                            "content": res.get("content", ""),
                                        }
                                    )
                    if bad_model:
                        continue

                    messages = normalize_chat_messages(
                        raw_msgs,
                        boilerplate_cleaner=boilerplate_cleaner,
                        persona_checker=persona_checker,
                        max_tool_chars=16000,
                    )
                    if len(messages) < 3:
                        continue
                    task_name = str(obj.get("task_name") or row_meta.get("task_name") or "task").replace("/", "_")
                    yield episode_cls(
                        episode_id=f"{source_id}/{task_name}:{tid}",
                        source_id=source_id,
                        item_id=f"{task_name}:{tid}",
                        modality="text",
                        messages=tuple(messages),
                    )
                    count += 1
                    if limit is not None and count >= limit:
                        return
        except Exception:
            continue


_PTB_TS_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s*")


def _parse_posttrainbench_solve_out(
    solve_out_path: Path,
    *,
    run_group: str,
    task_dir_name: str,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    max_tool_chars: int = 16000,
) -> list[tuple[str, str]]:
    """Parse PostTrainBench `solve_out.txt` (both Claude Code stream-json and Codex --json)."""
    is_claude = run_group.lower().startswith("claude")
    is_codex = run_group.lower().startswith("codex")
    if not (is_claude or is_codex):
        return []
    if not is_frontier_model(run_group):
        return []

    raw_msgs: list[dict[str, Any]] = []
    tools_list: Any = None
    verified_model = False

    user_prompt = (
        f"Post-train the base model on the workspace H100 GPU to maximize evaluation accuracy "
        f"for the PostTrainBench task `{task_dir_name}`. Inspect `evaluate.py` and workspace files first, "
        f"design contamination-safe training data and experiments, verify results through `evaluate.py`, "
        f"and export the winning checkpoint to `final_model/`."
    )
    raw_msgs.append({"role": "user", "content": user_prompt})

    if is_codex:
        tools_list = [
            {
                "type": "function",
                "function": {
                    "name": "exec_command",
                    "description": "Execute a bash command on the GPU workspace.",
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
                },
            }
        ]
        verified_model = True  # run_group already verified via is_frontier_model

    with solve_out_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            body = _PTB_TS_PREFIX_RE.sub("", line).strip()
            if not body.startswith("{"):
                continue
            try:
                obj = json.loads(body)
            except ValueError:
                continue

            if is_claude:
                etype = obj.get("type")
                if etype == "system" and obj.get("subtype") == "init":
                    m_init = str(obj.get("model") or "").strip()
                    if m_init:
                        if not is_frontier_model(m_init, run_group):
                            return []
                        verified_model = True
                    if tools_list is None and isinstance(obj.get("tools"), list):
                        tools_list = [str(t) for t in obj["tools"] if t]
                elif etype in ("user", "assistant"):
                    msg = obj.get("message")
                    if not isinstance(msg, dict):
                        continue
                    if etype == "assistant":
                        m_str = str(msg.get("model") or "").strip()
                        if m_str == "<synthetic>":
                            continue
                        if m_str:
                            if not is_frontier_model(m_str, run_group):
                                return []
                            verified_model = True
                    raw_msgs.append({"role": etype, "content": msg.get("content")})
            else:
                # Codex CLI --json stream
                if obj.get("type") != "item.completed":
                    continue
                item = obj.get("item")
                if not isinstance(item, dict):
                    continue
                itype = str(item.get("type") or "").lower()
                if itype == "reasoning":
                    continue  # Strictly strip explicit reasoning summaries!
                if itype == "agent_message":
                    txt = str(item.get("text") or "").strip()
                    if txt:
                        raw_msgs.append({"role": "assistant", "content": txt})
                elif itype == "command_execution":
                    cmd = str(item.get("command") or "").strip()
                    if cmd:
                        raw_msgs.append(
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": item.get("id"),
                                        "name": "exec_command",
                                        "arguments": {"cmd": cmd},
                                    }
                                ],
                            }
                        )
                        exit_code = item.get("exit_code")
                        out_txt = str(item.get("aggregated_output") or "")
                        prefix = f"Exit code: {exit_code}\n" if exit_code is not None else ""
                        raw_msgs.append(
                            {
                                "role": "tool",
                                "call_id": item.get("id"),
                                "name": "exec_command",
                                "content": prefix + out_txt,
                            }
                        )

    if not verified_model or len(raw_msgs) < 3:
        return []

    return normalize_chat_messages(
        raw_msgs,
        tools=tools_list,
        boilerplate_cleaner=boilerplate_cleaner,
        persona_checker=persona_checker,
        max_tool_chars=max_tool_chars,
    )


def iter_posttrainbench_episodes(
    repo_dir: Path,
    *,
    source_id: str = "posttrainbench-2026",
    episode_cls: Any,
    min_accuracy: float = 0.05,
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    limit: int | None = None,
) -> Iterator[Any]:
    """Convert verified positive-score (`accuracy >= min_accuracy`) Late-2026 GPT/Claude PostTrainBench runs."""
    if not repo_dir.is_dir():
        return
    count = 0
    for run_group_dir in sorted(p for p in repo_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        run_group = run_group_dir.name
        if not is_frontier_model(run_group):
            continue
        for task_dir in sorted(p for p in run_group_dir.iterdir() if p.is_dir()):
            metrics_p = task_dir / "metrics.json"
            solve_p = task_dir / "solve_out.txt"
            if not (metrics_p.is_file() and solve_p.is_file()):
                continue
            try:
                metrics = json.loads(metrics_p.read_text(encoding="utf-8", errors="replace"))
                acc = float(metrics.get("accuracy") or 0.0)
            except Exception:
                continue
            if acc < min_accuracy:
                continue

            messages = _parse_posttrainbench_solve_out(
                solve_p,
                run_group=run_group,
                task_dir_name=task_dir.name,
                boilerplate_cleaner=boilerplate_cleaner,
                persona_checker=persona_checker,
            )
            if len(messages) < 3:
                continue
            item_id = f"{run_group}/{task_dir.name}"
            yield episode_cls(
                episode_id=f"{source_id}/{item_id}",
                source_id=source_id,
                item_id=item_id,
                modality="text",
                messages=tuple(messages),
            )
            count += 1
            if limit is not None and count >= limit:
                return


_WEBARENA_DATA_URI_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{64,}")
_WEBARENA_JSON_DATA_RE = re.compile(r'"data"\s*:\s*"[A-Za-z0-9+/=\s]{200,}[^"]*"?')
_WEBARENA_LONG_B64_RE = re.compile(r"[A-Za-z0-9+/]{300,}={0,2}")


def _clean_webarena_obs_content(raw: Any) -> str:
    """Extract clean text/DOM observations from WebArena-Pro MCP payloads, stripping base64 screenshots."""

    def _scrub_str(s: str) -> str:
        s = _WEBARENA_DATA_URI_RE.sub("[image screenshot omitted]", s)
        s = _WEBARENA_JSON_DATA_RE.sub('"data": "[image screenshot omitted]"', s)
        s = _WEBARENA_LONG_B64_RE.sub("[base64 omitted]", s)
        return s

    def _clean_obj(obj: Any) -> str:
        if obj is None:
            return ""
        if isinstance(obj, str):
            stripped = obj.strip()
            if not stripped:
                return ""
            parts = [p.strip() for p in stripped.split("\n\n") if p.strip()]
            out_parts: list[str] = []
            for pt in parts:
                if (pt.startswith("{") and pt.endswith("}")) or (pt.startswith("[") and pt.endswith("]")):
                    try:
                        parsed = json.loads(pt)
                        cleaned = _clean_obj(parsed)
                        if cleaned:
                            out_parts.append(cleaned)
                        continue
                    except ValueError:
                        pass
                out_parts.append(_scrub_str(pt))
            return "\n\n".join(p for p in out_parts if p)
        if isinstance(obj, list):
            parts = [_clean_obj(item) for item in obj]
            return "\n\n".join(p for p in parts if p)
        if isinstance(obj, dict):
            otype = str(obj.get("type") or "").strip().lower()
            if otype in ("image", "input_image", "image_url"):
                return "[image screenshot omitted]"
            src = obj.get("source")
            if isinstance(src, dict) and str(src.get("type") or "").lower() == "base64":
                return "[image screenshot omitted]"
            if otype == "text" and isinstance(obj.get("text"), str):
                return _clean_obj(obj["text"])
            if otype == "tool_reference" and obj.get("tool_name"):
                return f"Tool loaded: {obj['tool_name']}"
            if isinstance(obj.get("content"), list):
                body = _clean_obj(obj["content"])
                if obj.get("isError"):
                    return f"[Tool Error]\n{body}" if body else "[Tool Error]"
                return body
            # Fallback: compact JSON after scrubbing any embedded base64 strings
            return _scrub_str(json.dumps(obj, ensure_ascii=False))
        return _scrub_str(str(obj))

    return _clean_obj(raw).strip()


def iter_webarena_coding_episodes(
    repo_dir: Path,
    *,
    source_id: str = "webarena-pro-coding-2026",
    episode_cls: Any,
    cohorts: tuple[str, ...] = ("claude-code-opus-5.5", "codex-gpt-6.1-sol"),
    boilerplate_cleaner: Callable[[str], str] | None = None,
    persona_checker: Callable[[str], bool] | None = None,
    max_tool_chars: int = 16000,
    limit: int | None = None,
) -> Iterator[Any]:
    """Stream verified `reward == 1.0, success == 1, terminal_grade` Opus 5.5 & GPT-6.1-Sol WebArena-Pro coding traces."""
    if not repo_dir.is_dir():
        return
    count = 0
    for cohort in cohorts:
        meta_path = repo_dir / "metadata" / f"{cohort}.jsonl"
        arch_path = repo_dir / "archives" / "test" / f"{cohort}.tar.zst"
        if not (meta_path.is_file() and arch_path.is_file()):
            continue

        wanted: dict[str, dict[str, Any]] = {}
        with meta_path.open("r", encoding="utf-8", errors="replace") as mf:
            for line in mf:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not row.get("accepted_outcome"):
                    continue
                if str(row.get("score_status") or "") != "terminal_grade":
                    continue
                try:
                    if float(row.get("reward") or 0.0) < 1.0 or int(row.get("success") or 0) != 1:
                        continue
                except (TypeError, ValueError):
                    continue
                row_model = str(row.get("model") or cohort).strip()
                if not is_frontier_model(row_model, cohort):
                    continue
                trial_dir = str(row.get("trial_dir") or "").strip().rstrip("/")
                if not trial_dir:
                    continue
                wanted[f"{trial_dir}/agent/trajectory.json"] = row

        if not wanted:
            continue

        dctx = zstd.ZstdDecompressor()
        with arch_path.open("rb") as fh, dctx.stream_reader(fh) as reader, tarfile.open(
            fileobj=reader, mode="r|"
        ) as tf:
            for member in tf:
                name = member.name.lstrip("./")
                row = wanted.get(name)
                if row is None or not member.isfile():
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                try:
                    traj = json.loads(fobj.read().decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                if not isinstance(traj, dict):
                    continue

                agent_info = traj.get("agent") if isinstance(traj.get("agent"), dict) else {}
                agent_model = str(agent_info.get("model_name") or row.get("model") or cohort).strip()
                if not is_frontier_model(agent_model, cohort):
                    continue

                steps = traj.get("steps") or []
                if not steps:
                    continue

                raw_msgs: list[dict[str, Any]] = []
                bad_model = False
                for st in steps:
                    if not isinstance(st, dict):
                        continue
                    src = str(st.get("source") or "").strip().lower()
                    if src == "system":
                        raw_msgs.append({"role": "system", "content": st.get("message") or ""})
                    elif src == "user":
                        raw_msgs.append({"role": "user", "content": st.get("message") or ""})
                    elif src == "agent":
                        st_model = str(st.get("model_name") or "").strip()
                        if st_model == "<synthetic>":
                            continue
                        if st_model and not is_frontier_model(st_model, agent_model):
                            bad_model = True
                            break
                        # Strictly ignore `reasoning_content` (Implicit Latent-CoT only!)
                        tcs = []
                        for tc in st.get("tool_calls") or []:
                            if not isinstance(tc, dict):
                                continue
                            tcs.append(
                                {
                                    "id": tc.get("tool_call_id") or tc.get("id"),
                                    "name": tc.get("function_name") or tc.get("name") or "tool",
                                    "arguments": tc.get("arguments", {}),
                                }
                            )
                        raw_msgs.append(
                            {
                                "role": "assistant",
                                "content": st.get("message") or "",
                                "tool_calls": tcs,
                            }
                        )
                        obs = st.get("observation")
                        if isinstance(obs, dict):
                            for res in obs.get("results") or []:
                                if not isinstance(res, dict):
                                    continue
                                cleaned_obs = _clean_webarena_obs_content(res.get("content", ""))
                                if cleaned_obs:
                                    raw_msgs.append(
                                        {
                                            "role": "tool",
                                            "call_id": res.get("source_call_id") or res.get("call_id"),
                                            "content": cleaned_obs,
                                        }
                                    )
                if bad_model:
                    continue

                messages = normalize_chat_messages(
                    raw_msgs,
                    boilerplate_cleaner=boilerplate_cleaner,
                    persona_checker=persona_checker,
                    max_tool_chars=max_tool_chars,
                )
                if len(messages) < 3:
                    continue
                task_id = row.get("task_id", "unknown")
                item_id = f"{cohort}/task-{task_id}"
                yield episode_cls(
                    episode_id=f"{source_id}/{item_id}",
                    source_id=f"{source_id}:{cohort}",
                    item_id=item_id,
                    modality="text",
                    messages=tuple(messages),
                )
                count += 1
                if limit is not None and count >= limit:
                    return

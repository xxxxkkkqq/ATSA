# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stateful domain-specialized `/dev/shm` environments for Stage 4 RL v3.

Supports 6 domain tracks with persistent per-episode workspaces:
  - ``math_tir`` & ``stem_logic_long``: ChatML ``<tool_call>`` with stateful ``run_python`` + ``search_knowledge``.
  - ``code_algo``: Stateful ``run_python`` + ``search_knowledge`` with binary unit/LCB verification.
  - ``swe_workspace``: Materialized `/workspace` repository (`solution.py`, `README_TASK.md`, `smoke_check.py`)
    with ``list_files``, ``read_file``, ``edit_file``, ``run_tests``, and ``run_python``.
  - ``lean4_formal``: Interactive Lean 4 + Mathlib compiler verification via ``check_lean4`` + ``search_knowledge``.
  - ``agentic_ood_harness``: Randomized ``HarnessSpec`` (JSON/XML/Fenced x Linux/Windows PowerShell) tool episodes.
"""

from __future__ import annotations

import ast
import builtins
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field
import fnmatch
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any

from src import runtime_config as runtime
from src.agentic_rl import (
    DEFAULT_KNOWLEDGE_DB,
    HarnessSpec,
    OfflineKnowledgeSearch,
    format_harness_action,
    format_search_serp,
    parse_harness_action,
    render_harness_system_prompt,
    virtualize_code_for_os,
)
from src.rl_v3.sandbox import is_bwrap_available, run_sandboxed_python, run_sandboxed_shell
from src.rl_v3.tasks import classify_rl_task_track
from src.rl_v3.workspace_tasks import (
    advance_tool_job, grade_modules, read_artifact, run_with_read_check, valid_modules,
)
from src.rlvr_verifiers import (
    DEFAULT_LEAN_BIN,
    FALLBACK_LEAN_BIN,
    _CODE_BLOCK_RE,
    _STD_LEAN_PRELUDE,
    _exact_final_value,
    _get_lean_lsp_worker,
    _lean_axioms_clean,
    _lean_tokens,
    _resolve_mathlib_lean_path,
    _strip_standard_lean_prelude,
    extract_code_block,
    bind_lean4_response,
    has_explicit_cot_leak,
)

DEFAULT_MAX_TRUNCATION_RETRIES = 2
TRUNCATION_RETRY_LIMITS = (0, 1, 2)

_OPEN_TOOL_CALL_RE = re.compile(r"<tool_call>", re.IGNORECASE)
_TOOL_PAYLOAD_RE = re.compile(r"<tool_call>\s*(?=\{|<function=)", re.IGNORECASE)
_QWEN_XML_FN_RE = re.compile(r"<function=([^\s>]+)>\s*", re.IGNORECASE)
_QWEN_XML_PARAM_RE = re.compile(
    r"<parameter=([^\s>]+)>(.*?)</parameter>\s*",
    re.DOTALL | re.IGNORECASE,
)
_QWEN_XML_END_RE = re.compile(r"</function>\s*</tool_call>", re.IGNORECASE)
_V4A_PATCH_BLOCK_RE = re.compile(
    r"(\*\*\*\s*Begin Patch\b.*?\*\*\*\s*End Patch)",
    re.DOTALL,
)


def _single_number(text: str, *, answer: bool = False) -> Fraction | None:
    """Conservative telemetry only. Never evaluate an expression or take a last number."""
    if len(text) > 256:
        return None
    value = text.strip().replace("−", "-")
    if answer:
        value = re.sub(r"^final answer:[ \t]*", "", value, flags=re.IGNORECASE)
        boxed = re.fullmatch(r"\\(?:boxed|fbox)\{(.*)\}", value)
        if boxed:
            value = boxed[1].strip()
        latex = re.fullmatch(r"([+-]?)\\[dt]?frac\{([+-]?[0-9]+)\}\{([0-9]+)\}", value)
        if latex:
            value = f"{latex[1]}{latex[2]}/{latex[3]}"
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:/[0-9]+|\.[0-9]*)?|\.[0-9]+)", value):
        return None
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


_PYTHON_ERROR_KINDS = {
    "SyntaxError": "syntax", "IndentationError": "syntax", "TabError": "syntax",
    "AssertionError": "assertion", "NameError": "name", "UnboundLocalError": "name",
    "TypeError": "type", "ValueError": "value", "IndexError": "index", "KeyError": "key",
    "ArithmeticError": "arithmetic", "ZeroDivisionError": "arithmetic", "OverflowError": "arithmetic",
    "FloatingPointError": "arithmetic", "ImportError": "import", "ModuleNotFoundError": "import",
    "TimeoutExpired": "timeout", "SandboxError": "sandbox",
}


def _python_error_kind(output: str) -> str:
    """Classify the final diagnostic line without recording arbitrary program output."""
    exception = output.rstrip().rpartition("\n")[2].partition(":")[0].strip()
    return _PYTHON_ERROR_KINDS.get(exception, "unknown")


def _edit_error_kind(message: str) -> str:
    if message.startswith(("EditError:", "PatchError: SEARCH block not found")):
        return "no_match"
    if message.startswith(("PatchError: invalid range or ambiguous", "PatchError: hunk context mismatch")):
        return "context"
    if message.startswith(("FileNotFoundError:", "FileExistsError:", "IsADirectoryError:", "PermissionError:",
                           "PatchError: conflicting file and directory paths")):
        return "path"
    if message.startswith(("ToolCallError:", "PatchError: empty patch")):
        return "arguments"
    return "patch" if message.startswith("PatchError:") else "unknown"


def truncate_tool_output(text: str, limit: int = 3600) -> str:
    """Preserve both leading context and trailing tracebacks when clipping tool output."""
    if limit < 128 or len(text) <= limit:
        return text[: max(0, limit)]
    marker_budget = 64
    keep = max(48, (limit - marker_budget) // 2)
    omitted = len(text) - 2 * keep
    if omitted <= 0:
        return text[:limit]
    return f"{text[:keep]}\n...[truncated {omitted} chars]...\n{text[-keep:]}"


def _parse_qwen_xml_call(text: str, start: int) -> dict[str, Any] | None:
    """Consume each parameter before looking for the outer closing tags."""
    opening = _QWEN_XML_FN_RE.match(text, start)
    if opening is None:
        return None
    args = {}
    pos = opening.end()
    while param := _QWEN_XML_PARAM_RE.match(text, pos):
        # A second action cannot supply a missing parameter terminator.
        inner_close = _QWEN_XML_END_RE.search(text, pos, param.end())
        if inner_close and _TOOL_PAYLOAD_RE.search(text, inner_close.end(), param.end()):
            return None
        args[param.group(1)] = re.sub(r"^\r?\n|\r?\n$", "", param.group(2))
        pos = param.end()
    closing = _QWEN_XML_END_RE.match(text, pos)
    if not closing or _TOOL_PAYLOAD_RE.search(text, closing.end()):
        return None
    return {"name": opening.group(1), "arguments": args}


def is_chatml_tool_close(text: str) -> bool:
    """A closing tag in ordinary text or inside a tool argument is literal."""
    opening = _TOOL_PAYLOAD_RE.search(text)
    if opening is None:
        return _OPEN_TOOL_CALL_RE.search(text) is not None
    if text[opening.end()] == "<":
        return _parse_qwen_xml_call(text, opening.end()) is not None
    try:
        json.JSONDecoder(strict=False).raw_decode(text, opening.end())
    except json.JSONDecodeError as exc:
        return not exc.msg.startswith("Unterminated string")
    return True


MATH_STEM_SYSTEM_PROMPT = (
    "You are an autonomous mathematical, scientific, and logical reasoning engine.\n"
    "You may answer directly when confident, OR invoke tools in standard ChatML `<tool_call>` blocks:\n"
    '- `<tool_call>{"name": "run_python", "arguments": {"code": "<python code>"}}</tool_call>` '
    "(each call starts a fresh Python process. Files in `/workspace` persist across turns.)\n"
    '- `<tool_call>{"name": "search_knowledge", "arguments": {"query": "<theorem or API query>"}}</tool_call>`\n'
    "When finished, present your clear final answer (`\\boxed{...}` or `Final Answer: ...`) with no `<tool_call>`."
)

CODE_ALGO_SYSTEM_PROMPT = (
    "You are an autonomous algorithmic software engineering engine.\n"
    "You may test implementations and edge cases in your stateful `/workspace` before answering:\n"
    '- `<tool_call>{"name": "run_python", "arguments": {"code": "<python code>"}}</tool_call>`\n'
    '- `<tool_call>{"name": "search_knowledge", "arguments": {"query": "<Python/NumPy/SciPy API query>"}}</tool_call>`\n'
    "When verified, output the complete self-contained solution inside a single ```python ... ``` block without calling further tools."
)

_SWE_WORKSPACE_TOOLS = (
    "You are an autonomous software engineering agent operating in a stateful `/workspace` repository.\n"
    "Inspect `solution.py`, localize and repair defects, verify with tests, and finish cleanly.\n"
    "Available ChatML `<tool_call>` tools (emit at most one `<tool_call>` per turn):\n"
    '- `<tool_call>{"name": "list_files", "arguments": {}}</tool_call>`\n'
    '- `<tool_call>{"name": "read_file", "arguments": {"path": "solution.py", "start_line": 1, "end_line": 200}}</tool_call>`\n'
    '- `<tool_call>{"name": "edit_file", "arguments": {"path": "solution.py", "old_text": "...", "new_text": "..."}}</tool_call>` '
    '(or `{"path": "solution.py", "content": "<full file>"}`)\n'
    '- `<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>`\n'
    '- `<tool_call>{"name": "run_python", "arguments": {"code": "<python snippet>"}}</tool_call>`\n'
    '- `<tool_call>{"name": "bash", "arguments": {"command": "<shell command in /workspace>"}}</tool_call>`\n'
)
SWE_WORKSPACE_SYSTEM_PROMPT = _SWE_WORKSPACE_TOOLS + (
    "Once `solution.py` passes your checks and handles edge cases, output your final ```python ... ``` solution (or final summary after updating `solution.py`) without any `<tool_call>`."
)

LEAN4_SYSTEM_PROMPT = (
    "You are an autonomous Lean 4 + Mathlib formal theorem-proving engine.\n"
    "Never use `sorry` or `admit`, and preserve the exact target theorem signature.\n"
    "You may verify candidate proofs interactively with the Lean 4 kernel before your final answer:\n"
    '- `<tool_call>{"name": "check_lean4", "arguments": {"proof": "<Lean 4 theorem + proof>"}}</tool_call>`\n'
    '- `<tool_call>{"name": "search_knowledge", "arguments": {"query": "<Mathlib lemma or tactic query>"}}</tool_call>`\n'
    "Once the Lean 4 check succeeds with 0 errors, output the complete verified proof inside a ```lean4 ... ``` block without any `<tool_call>`."
)


@dataclass(frozen=True)
class ParsedToolCall:
    """Normalized representation of a parsed ChatML `<tool_call>`."""

    name: str
    arguments: dict[str, Any]
    raw_name: str = ""
    parse_error: str = ""

    @property
    def dispatch_name(self) -> str:
        """Resolve the editor's read-only subcommand while preserving its recorded action name."""
        if self.name == "edit_file" and isinstance(self.arguments, dict):
            if str(self.arguments.get("command") or "").strip().lower() == "view":
                return "read_file"
        return self.name


def parse_chatml_tool_call(text: str) -> ParsedToolCall | None:
    """Parse a ChatML `<tool_call>{...}</tool_call>` into a canonical tool invocation."""
    obj: dict[str, Any] | None = None
    decoder = json.JSONDecoder(strict=False)
    for opening in _TOOL_PAYLOAD_RE.finditer(text):
        if text[opening.end()] == "<":
            obj = _parse_qwen_xml_call(text, opening.end())
            break
        try:
            cand_obj, end = decoder.raw_decode(text, opening.end())
        except json.JSONDecodeError:
            continue
        if isinstance(cand_obj, dict) and re.match(r"\s*</tool_call>", text[end:], re.IGNORECASE):
            obj = cand_obj
            break

    if obj is None:
        if not _OPEN_TOOL_CALL_RE.search(text):
            return None
        return ParsedToolCall(
            name="invalid",
            arguments={},
            parse_error="Malformed or unclosed `<tool_call>` JSON block.",
        )

    fn_sub = obj.get("function") if isinstance(obj.get("function"), dict) else None
    raw_name = str(
        obj.get("name") or obj.get("tool") or (fn_sub.get("name") if fn_sub else "") or ""
    ).strip()
    norm = raw_name.lower()

    raw_args = obj.get("arguments") if "arguments" in obj else (fn_sub.get("arguments") if fn_sub else None)
    if isinstance(raw_args, str):
        try:
            parsed_sub = json.loads(raw_args, strict=False)
            args = parsed_sub if isinstance(parsed_sub, dict) else {"value": raw_args}
        except ValueError:
            args = {"code": raw_args, "query": raw_args, "proof": raw_args}
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        args = {k: v for k, v in obj.items() if k not in ("name", "tool", "function", "arguments")}

    alias_map = {
        "exec": "exec",
        "run_python": "run_python",
        "python": "run_python",
        "execute_python": "run_python",
        "bash_python": "run_python",
        "code_interpreter": "run_python",
        "bash": "run_shell",
        "bash_terminal": "run_shell",
        "shell": "run_shell",
        "terminal": "run_shell",
        "run_command": "run_shell",
        "exec_command": "run_shell",
        "shell_command": "run_shell",
        "command_execution": "run_shell",
        "run_terminal_cmd": "run_shell",
        "search_knowledge": "search_knowledge",
        "search_docs": "search_knowledge",
        "web_search": "search_knowledge",
        "search": "search_knowledge",
        "loogle": "search_knowledge",
        "leansearch": "search_knowledge",
        "lean_search": "search_knowledge",
        "mathlib_search": "search_knowledge",
        "check_lean4": "check_lean4",
        "lean4_check": "check_lean4",
        "verify_lean4": "check_lean4",
        "verify_lean": "check_lean4",
        "lean_check": "check_lean4",
        "list_files": "list_files",
        "ls": "list_files",
        "glob": "list_files",
        "grep": "grep_files",
        "grep_search": "grep_files",
        "grep_files": "grep_files",
        "rg": "grep_files",
        "ripgrep": "grep_files",
        "read_file": "read_file",
        "read": "read_file",
        "cat": "read_file",
        "view_file": "read_file",
        "open_file": "read_file",
        "open": "read_file",
        "view": "read_file",
        "edit_file": "edit_file",
        "edit": "edit_file",
        "write": "edit_file",
        "write_file": "edit_file",
        "patch_file": "edit_file",
        "str_replace_editor": "edit_file",
        "str_replace": "edit_file",
        "create": "edit_file",
        "file_change": "edit_file",
        "replace": "edit_file",
        "apply_patch": "apply_patch",
        "patch": "apply_patch",
        "run_tests": "run_tests",
        "pytest": "run_tests",
        "test": "run_tests",
        "submit": "submit",
        "submit_answer": "submit",
        "finish": "submit",
        "taskstop": "submit",
    }
    canonical = alias_map.get(norm)
    if canonical == "run_shell":
        cmd_val = str(args.get("command") or args.get("cmd") or args.get("value") or "").strip()
        if cmd_val.lower() == "submit":
            canonical = "submit"
    if canonical is None:
        return ParsedToolCall(
            name="invalid",
            arguments=args,
            raw_name=raw_name,
            parse_error=f"Unknown tool {raw_name!r}. Use only tools listed in the system prompt.",
        )
    return ParsedToolCall(name=canonical, arguments=args, raw_name=raw_name)


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate tool call key")
    return obj


def _recheck_edit_repetition(text: str, call: ParsedToolCall) -> bool:
    """Reconsider only a single JSON action whose entire payload was dispatched."""
    from src.rl_v3.objectives import has_code_repetition, has_repetition_collapse

    if not text.startswith("<tool_call>") or not text.endswith("</tool_call>"):
        return True
    body = text.removeprefix("<tool_call>").removesuffix("</tool_call>")
    try:
        obj = json.loads(body, object_pairs_hook=_unique_json_object)
    except (ValueError, RecursionError):
        return True
    args = call.arguments
    if obj != {"name": call.name, "arguments": args}:
        return True

    paths = args.keys() & {"path", "file_path"}
    if len(paths) > 1:
        return True
    for key in paths:
        path = args[key]
        if not isinstance(path, str) or not path.strip() or has_repetition_collapse(path):
            return True

    fields = args.keys() - paths
    if call.name == "apply_patch":
        if len(fields) != 1 or not fields <= {"patch", "diff", "input", "content", "value"}:
            return True
    elif fields not in ({"patch"}, {"diff"}, {"content"}):
        if not isinstance(args.get("replace_all", False), bool):
            return True
        fields.discard("replace_all")
        if fields not in ({"old_text", "new_text"}, {"old_str", "new_str"}, {"old_string", "new_string"}):
            return True
    for key in fields:
        code = args[key]
        if not isinstance(code, str) or re.search(r"</?tool_call>", code, re.I):
            return True
        patch = call.name == "apply_patch" or key in ("patch", "diff") or (
            key == "content" and code.lstrip().startswith(("*** Begin Patch", "<<<<<<< SEARCH", ">>> SEARCH"))
        )
        if patch:
            # The editor tolerates unrelated prose around patches. Only recheck
            # complete patches and reject unused paths alongside named targets.
            raw = code.strip()
            if raw.startswith("*** Begin Patch\n"):
                if paths or not raw.endswith("\n*** End Patch"):
                    return True
            elif raw.startswith(("<<<<<<< SEARCH\n", ">>> SEARCH\n")):
                if not raw.endswith(("\n>>>>>>> REPLACE", "\n<<< REPLACE", "\n>>>>>>>")):
                    return True
            elif not raw.startswith(("--- ", "diff --git ", "@@ ")) or "*** End Patch" in raw:
                return True
            elif paths and not raw.startswith("@@ "):
                return True
        if has_code_repetition(code, patch=patch):
            return True
    return False


def parse_python_tool_call(text: str) -> str | None:
    """Backward-compatible helper extracting `run_python` code from a ChatML `<tool_call>`."""
    parsed = parse_chatml_tool_call(text)
    if parsed is None or parsed.name != "run_python":
        return None
    code = str(
        parsed.arguments.get("code")
        or parsed.arguments.get("script")
        or parsed.arguments.get("python")
        or parsed.arguments.get("value")
        or ""
    ).strip()
    return code if code else None


def seed_deterministic_bug(clean_code: str, seed: int = 0) -> tuple[str, bool]:
    """Create a realistic compilable buggy starter file from a clean Python reference solution.

    Applies one deterministic AST-guided operator/boundary mutation inside a function body
    so ``swe_workspace`` episodes require genuine bug localization, reproduction, and editing.
    Falls back to a clean signature + docstring stub (`NotImplementedError`) if no safe interior
    mutation site exists.
    """
    extracted = extract_code_block(clean_code) or clean_code.strip()
    if not extracted:
        return "def solve(*args, **kwargs):\n    raise NotImplementedError('TODO')\n", False

    try:
        tree = ast.parse(extracted)
    except SyntaxError:
        return extracted + "\n", False

    lines = extracted.splitlines(keepends=True)
    line_offsets = [0]
    for ln in lines:
        line_offsets.append(line_offsets[-1] + len(ln))

    def _span(node: ast.AST) -> tuple[int, int] | None:
        lineno = getattr(node, "lineno", None)
        end_lineno = getattr(node, "end_lineno", None)
        col = getattr(node, "col_offset", None)
        end_col = getattr(node, "end_col_offset", None)
        if None in (lineno, end_lineno, col, end_col):
            return None
        # Convert UTF-8 byte col_offset to Python str index per line
        start_line_bytes = lines[lineno - 1].encode("utf-8")
        end_line_bytes = lines[end_lineno - 1].encode("utf-8")
        s_idx = line_offsets[lineno - 1] + len(start_line_bytes[:col].decode("utf-8", errors="ignore"))
        e_idx = line_offsets[end_lineno - 1] + len(
            end_line_bytes[:end_col].decode("utf-8", errors="ignore")
        )
        return (s_idx, e_idx) if 0 <= s_idx < e_idx <= len(extracted) else None

    candidates: list[tuple[int, int, str]] = []
    func_nodes = [
        n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    search_roots: list[ast.AST] = func_nodes if func_nodes else [tree]

    for fn in search_roots:
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Compare) and len(sub.ops) == 1 and len(sub.comparators) == 1:
                sp_l = _span(sub.left)
                sp_r = _span(sub.comparators[0])
                if sp_l and sp_r and sp_l[1] < sp_r[0]:
                    op = sub.ops[0]
                    replacement_op = None
                    if isinstance(op, ast.Lt):
                        replacement_op = " <= "
                    elif isinstance(op, ast.LtE):
                        replacement_op = " < "
                    elif isinstance(op, ast.Gt):
                        replacement_op = " >= "
                    elif isinstance(op, ast.GtE):
                        replacement_op = " > "
                    elif isinstance(op, ast.Eq):
                        replacement_op = " != "
                    if replacement_op is not None:
                        candidates.append((sp_l[1], sp_r[0], replacement_op))

            elif isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Add, ast.Sub)):
                if isinstance(sub.right, ast.Constant) and isinstance(sub.right.value, int) and not isinstance(sub.right.value, bool):
                    sp_l = _span(sub.left)
                    sp_r = _span(sub.right)
                    if sp_l and sp_r and sp_l[1] < sp_r[0]:
                        new_op = " - " if isinstance(sub.op, ast.Add) else " + "
                        candidates.append((sp_l[1], sp_r[0], new_op))

            elif (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == "range"
                and len(sub.args) in (1, 2)
                and not sub.keywords
            ):
                stop_arg = sub.args[-1]
                sp_stop = _span(stop_arg)
                if sp_stop:
                    stop_txt = extracted[sp_stop[0] : sp_stop[1]]
                    candidates.append((sp_stop[0], sp_stop[1], f"max(0, ({stop_txt}) - 1)"))

    if candidates:
        rng = random.Random(seed)
        ordered = list(candidates)
        rng.shuffle(ordered)
        for s_idx, e_idx, repl in ordered:
            mutated = extracted[:s_idx] + repl + extracted[e_idx:]
            if mutated == extracted:
                continue
            try:
                compile(mutated, "<buggy_solution>", "exec")
                return mutated + "\n", True
            except SyntaxError:
                continue

    # Clean stub fallback preserving imports and function signatures
    stub_lines: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            sp = _span(stmt)
            if sp:
                stub_lines.append(extracted[sp[0] : sp[1]])
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig_line = lines[stmt.lineno - 1].rstrip()
            stub_lines.append(sig_line)
            if (
                stmt.body
                and isinstance(stmt.body[0], ast.Expr)
                and isinstance(stmt.body[0].value, ast.Constant)
                and isinstance(stmt.body[0].value.value, str)
            ):
                sp_doc = _span(stmt.body[0])
                if sp_doc:
                    stub_lines.append("    " + extracted[sp_doc[0] : sp_doc[1]].lstrip())
            stub_lines.append("    raise NotImplementedError('TODO: implement solution')")
            stub_lines.append("")
    if stub_lines:
        stub_src = "\n".join(stub_lines).strip() + "\n"
        try:
            compile(stub_src, "<stub_solution>", "exec")
            return stub_src, False
        except SyntaxError:
            pass
    return "def solve(*args, **kwargs):\n    raise NotImplementedError('TODO')\n", False


def split_public_and_heldout_tests(test_code: str) -> tuple[str, list[str]]:
    """Decompose `test_code` into non-leaking public smoke code and isolated held-out test units."""
    raw = (test_code or "").strip()
    if not raw:
        return "", []
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        return "", [raw]

    preamble_parts: list[str] = []
    units: list[str] = []
    test_names = {
        node.name for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test")
    }
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name in test_names:
            units.append(f"{ast.unparse(stmt)}\n\n{stmt.name}()\n")
        elif isinstance(stmt, ast.ClassDef):
            tests = [
                m for m in stmt.body
                if isinstance(m, ast.FunctionDef) and m.name.startswith("test")
            ]
            if not tests:
                preamble_parts.append(ast.unparse(stmt))
            for method in tests:
                # Keep fixtures and helpers, but never publish sibling test methods.
                case = copy(stmt)
                case.body = [m for m in stmt.body if m is method or m not in tests]
                units.append(f"{ast.unparse(case)}\n\n{stmt.name}({method.name!r}).debug()\n")
        elif isinstance(stmt, ast.Assert):
            units.append(ast.unparse(stmt) + "\n")
        elif isinstance(stmt, ast.If) and units:
            continue
        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id in test_names
        ):
            # The task builder appends calls to the entire suite after its definitions.
            continue
        else:
            preamble_parts.append(ast.unparse(stmt))

    preamble = "\n".join(preamble_parts).strip()
    ws_path_prelude = "import os as _os, sys as _sys\n_sys.path.insert(0, _os.getcwd())\n"
    if not units:
        return (
            ws_path_prelude
            + "# Public smoke check: verify module syntax & imports\nimport solution\nprint('Import OK')\n",
            [raw],
        )

    full_units = [(f"{preamble}\n\n{u}" if preamble else u) for u in units]
    # Only expose unit 0 in `smoke_check.py` if >= 3 total units exist (so >= 2 remain strictly unseen!)
    if len(full_units) >= 3:
        smoke = (
            ws_path_prelude
            + "from solution import *\n\n"
            + full_units[0]
            + "\nprint('Public smoke test passed.')\n"
        )
    else:
        smoke = (
            ws_path_prelude
            + "import solution\n"
            + "public_symbols = [k for k in dir(solution) if not k.startswith('_')]\n"
            + "print('Loaded solution symbols:', public_symbols)\n"
        )
    return smoke, full_units


def inspect_lean4_proof_diagnostics(
    candidate_text: str,
    task: dict[str, Any],
    *,
    timeout_seconds: float = 4.0,
) -> tuple[bool, int, str]:
    """Bind `candidate_text` to `task`'s immutable theorem statement and return Lean 4 diagnostics.

    Returns ``(passed, error_count, feedback_message)``.
    """
    bound_code = bind_lean4_response(candidate_text, task)
    if bound_code is None:
        return (
            False,
            4,
            "Lean 4 Binding Error: proof contains forbidden `sorry`/`admit`/axioms, syntax mismatch, "
            "or modified the target theorem signature. Keep the exact theorem statement and replace only the proof body.",
        )

    lean_bin = DEFAULT_LEAN_BIN if DEFAULT_LEAN_BIN.is_file() else FALLBACK_LEAN_BIN
    if not lean_bin.is_file():
        return False, 4, f"Lean 4 binary unavailable at {lean_bin}."

    try:
        code_tokens = _lean_tokens(bound_code)
    except ValueError as exc:
        return False, 3, f"Lean 4 lexical error: {exc}"

    needs_mathlib = any(
        word == "import" and idx + 1 < len(code_tokens) and code_tokens[idx + 1][0] in {"Mathlib", "Aesop"}
        for idx, (word, _, _) in enumerate(code_tokens)
    )
    lean_path = _resolve_mathlib_lean_path() if needs_mathlib else None

    if lean_path:
        body, can_use_server = _strip_standard_lean_prelude(bound_code)
        if can_use_server and body:
            worker = _get_lean_lsp_worker(lean_bin, lean_path)
            ok, diags = worker.check_body_diagnostics(body, timeout_seconds=min(timeout_seconds, 4.0))
            if ok:
                return True, 0, "Lean 4 Kernel Verified: 0 errors, 0 sorry. Proof is complete!"
            err_msgs: list[str] = []
            err_count = 0
            prelude_lines = _STD_LEAN_PRELUDE.count("\n")
            for d in diags:
                sev = int(d.get("severity") or 0)
                msg = str(d.get("message") or "").strip()
                if sev == 1 or "sorry" in msg:
                    err_count += 1
                    rng = (d.get("range") or {}).get("start") or {}
                    ln = max(1, int(rng.get("line", prelude_lines)) - prelude_lines + 1)
                    col = int(rng.get("character", 0))
                    err_msgs.append(f"Line {ln}:{col}: {msg}")
            err_count = max(1, err_count)
            rendered = "\n---\n".join(err_msgs[:4])[:2200]
            return False, err_count, f"Lean 4 Check Failed ({err_count} error(s)):\n{rendered}"

    env = dict(os.environ)
    if lean_path and needs_mathlib:
        env["LEAN_PATH"] = lean_path
    with tempfile.NamedTemporaryFile(
        "w", suffix=".lean", encoding="utf-8", dir=runtime.SHM_TMP_ROOT, delete=False
    ) as tmp:
        tmp.write(bound_code + "\n")
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [str(lean_bin), str(tmp_path)],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=min(timeout_seconds, 5.0),
        )
    except subprocess.TimeoutExpired:
        return False, 4, f"Lean 4 Timeout: kernel check exceeded {min(timeout_seconds, 5.0):.1f}s."
    finally:
        tmp_path.unlink(missing_ok=True)

    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    require_ax = "#print axioms " in bound_code
    if proc.returncode == 0 and _lean_axioms_clean(combined, require_axiom_report=require_ax):
        return True, 0, "Lean 4 Kernel Verified: 0 errors, 0 sorry, standard axioms only. Proof is complete!"
    cleaned = combined.replace(str(tmp_path), "proof.lean")
    n_err = max(1, cleaned.count(": error:"))
    return False, n_err, f"Lean 4 Check Failed ({n_err} error(s)):\n{cleaned[:2200]}"


class SharedRLToolResources:
    """Thread-safe shared tool execution pool + read-only SQLite FTS5 retriever."""

    def __init__(
        self,
        *,
        max_workers: int = 6,
        knowledge_db_path: Path | None = DEFAULT_KNOWLEDGE_DB,
        python_bin: str | None = None,
    ) -> None:
        self.executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="rlv3-env")
        self.python_bin = python_bin or sys.executable
        self._kb_path = Path(knowledge_db_path) if knowledge_db_path is not None else None
        self._tls = threading.local()

    def search_knowledge(self, query: str, *, top_k: int = 3) -> str:
        q = (query or "").strip()
        if not q:
            return "Search query cannot be empty."
        if self._kb_path is None or not self._kb_path.is_file():
            return f'Search results for "{q}":\nOffline documentation index not mounted.'
        kb: OfflineKnowledgeSearch | None = getattr(self._tls, "kb", None)
        if kb is None:
            kb = OfflineKnowledgeSearch(self._kb_path)
            self._tls.kb = kb
        hits = kb.search(q, top_k=top_k)
        return format_search_serp(q, hits)

    def close(self) -> None:
        self.executor.shutdown(wait=True)
        kb: OfflineKnowledgeSearch | None = getattr(self._tls, "kb", None)
        if kb is not None:
            kb.close()
            self._tls.kb = None


def resolve_task_harness(task: dict[str, Any]) -> HarnessSpec | None:
    raw = task.get("ood_harness")
    if isinstance(raw, HarnessSpec):
        return raw
    if isinstance(raw, dict):
        return HarnessSpec(
            protocol=str(raw.get("protocol", "json_function")),
            os_persona=str(raw.get("os_persona", "linux_posix")),
            run_tool_name=str(raw.get("run_tool_name", "run_python")),
            search_tool_name=str(raw.get("search_tool_name", "search_docs")),
            submit_tool_name=str(raw.get("submit_tool_name", "submit_answer")),
        )
    return None


def system_prompt_for_task(task: dict[str, Any]) -> str:
    track = classify_rl_task_track(task)
    if track == "agentic_ood_harness":
        harness = resolve_task_harness(task) or HarnessSpec(
            protocol="json_function",
            os_persona="linux_posix",
            run_tool_name="run_python",
            search_tool_name="web_search",
            submit_tool_name="submit_answer",
        )
        return render_harness_system_prompt(harness)
    if track == "swe_workspace":
        if (task.get("verifier_payload") or {}).get("starter_files"):
            return _SWE_WORKSPACE_TOOLS + (
                "Repair the files in place. When ready, send a short final summary. "
                "The submitted workspace is graded."
            )
        return SWE_WORKSPACE_SYSTEM_PROMPT
    if track == "lean4_formal":
        return LEAN4_SYSTEM_PROMPT
    if track == "code_algo":
        return CODE_ALGO_SYSTEM_PROMPT
    return MATH_STEM_SYSTEM_PROMPT


def _code_signature(task: dict[str, Any]) -> str | None:
    """Return a missing public declaration, '' for intact tasks, or None for ambiguous ones."""
    source = task.get("source_dataset")
    prompt = str(task.get("prompt") or "")
    payload = task.get("verifier_payload") or {}
    if source == "prev_rl/phase4a/rlvr-code-tests":
        declaration = str(payload.get("function_decl") or "").strip()
    elif source == "prev_rl/phase4b/rlvr-code-tests":
        match = re.search(r"Required function signature:\n```python\n([^\n]+)\n```", prompt)
        if not match:  # Repair prompts already provide the implementation.
            return ""
        declaration = match[1]
    else:
        return ""

    # Tests can veto a public signature, but never provide text for a prompt.
    if not re.fullmatch(r"def \w+\(.*\)(?: -> .+)?:", declaration):
        return None
    try:
        function = ast.parse(declaration + " pass").body[0]
        tests = ast.parse(str(payload.get("test_code") or ""))
    except (SyntaxError, ValueError):
        return None
    helpers = {node.name for node in ast.walk(tests) if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    calls = [
        node for node in ast.walk(tests)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in helpers
    ]
    matches = [call for call in calls if call.func.id == function.name]
    if not matches:
        # Some older metadata contains a placeholder even for explicit public class APIs.
        if source == "prev_rl/phase4a/rlvr-code-tests":
            public_names = {call.func.id for call in calls} - set(vars(builtins))
            if any(re.search(rf"\b{name}\s*\(|`{name}` class\b", prompt) for name in public_names):
                return ""
        return None

    args = function.args
    if args.vararg or args.kwarg or args.posonlyargs or args.kwonlyargs:
        return None
    names = [arg.arg for arg in args.args]
    required = set(names[:len(names) - len(args.defaults)])
    for call in matches:
        positional = len(call.args)
        if positional > len(names) or any(isinstance(arg, ast.Starred) for arg in call.args):
            return None
        keywords = {kw.arg for kw in call.keywords}
        if not keywords.issubset(names[positional:]) or not required.issubset(keywords.union(names[:positional])):
            return None
    if source == "prev_rl/phase4b/rlvr-code-tests" or declaration[4:-1] in prompt:
        return ""
    return declaration


def has_unverified_code_signature(task: dict[str, Any]) -> bool:
    return _code_signature(task) is None


# Only strip known dataset instructions on their own final line. Preserve all
# task-specific requirements, examples, signatures and input/output conventions.
_DIRECT_CODE_FOOTERS = {
    "Write a complete, self-contained Python function satisfying the specification. "
    "Output the implementation enclosed in a single ```python ``` code block.": "",
    "Implement `task_func` in Python. Output the implementation enclosed in a single ```python ``` code block.":
        "Implement `task_func` in Python.",
    "Verify your solution on sample and boundary inputs using Python execution, "
    "then submit the complete self-contained Python implementation.": "",
    "Run and debug the code in the Python sandbox, identify the root cause, "
    "and submit the complete fixed Python implementation.": "Find and fix the bug.",
    "Use the Python sandbox to test edge cases, then submit your complete implementation defining `solve_io`.":
        "Implement `solve_io`.",
    "You may test edge cases in Python or search library documentation before finishing. When ready, "
    "submit the complete self-contained Python implementation (including required imports and `task_func`).":
        "Include the required imports and `task_func`.",
    "Write a clean Python 3 solution inside a ```python``` code block.": "",
}
_MATH_TOOL_FOOTER = (
    "\nYou may write Python/SymPy scripts or search mathematical theorems to verify your calculation, "
    "then submit the exact final value."
)


def render_user_prompt_for_task(task: dict[str, Any]) -> str:
    base_prompt = str(task.get("prompt") or "").strip()
    track = classify_rl_task_track(task)
    direct = task.get("direct_answer")
    payload = task.get("verifier_payload") or {}
    if track == "agentic_ood_harness" and payload.get("tool_job"):
        harness = resolve_task_harness(task)
        if harness is not None:
            read = format_harness_action("run_python", "print(open('input.json').read())", harness)
            return f"{base_prompt}\nRead the file with one action, for example:\n{read}"
    if track == "swe_workspace" and payload.get("starter_files"):
        names = ", ".join(sorted(payload["starter_files"]))
        return f"{base_prompt}\nFiles: {names}. Run run_tests, fix the files in place and rerun."
    if track == "code_algo":
        if direct:
            body, newline, footer = base_prompt.rpartition("\n")
            if newline and footer in _DIRECT_CODE_FOOTERS:
                base_prompt = (body + "\n" + _DIRECT_CODE_FOOTERS[footer]).rstrip()
        declaration = _code_signature(task)
        if declaration:
            base_prompt += f"\n\nRequired function signature:\n```python\n{declaration}\n```"
    if track == "lean4_formal":
        # The verifier binds a complete declaration to the trusted, unmodified task.
        preamble, fence, code = base_prompt.partition("```")
        base_prompt = re.sub(
            r"Output ONLY the tactic proof block replacing `sorry`(?: \(or the completed declaration\(s\)\))?\.",
            "Output the completed declaration with its original signature.",
            preamble,
        ) + fence + code
        if "Output the complete verified `lean4` code block" in preamble:
            return base_prompt
    if direct:
        style = task.get("prompt_style", 0)
        if not isinstance(style, int) or style not in (1, 2):
            style = 0
        if track == "math_tir":
            base_prompt = base_prompt.removesuffix("\nPut your final answer in \\boxed{}.").rstrip()
            if base_prompt.endswith(_MATH_TOOL_FOOTER):
                base_prompt = base_prompt.removesuffix(_MATH_TOOL_FOOTER).rstrip() + "\nGive the exact final value."
            suffix = (
                r"Give a concise solution and put your final answer in \boxed{...}.",
                r"Solve briefly. Final answer in \boxed{...}.",
                r"Can you work this out briefly and put the answer in \boxed{...}?",
            )[style]
        elif track == "lean4_formal":
            suffix = (
                "Return the complete Lean 4 proof in a single ```lean4 code block. "
                "Preserve the theorem signature and do not use sorry or admit."
            )
        elif track == "code_algo":
            suffix = (
                "Return only the complete, self-contained Python 3 solution in a single ```python code block.",
                "Python 3, please. Just one ```python block with the full solution.",
                "Can you write this in Python 3? Just send the whole solution in one ```python block.",
            )[style]
        elif task.get("verifier_type") == "mcq":
            suffix = r"Give a concise solution and put the single correct option letter in \boxed{...}."
        else:
            suffix = "Return only the final answer in the requested format."
        return f"{base_prompt}\n\n{suffix}"
    style = task.get("prompt_style", 0)
    if not isinstance(style, int) or style not in (1, 2):
        style = 0
    if track == "swe_workspace":
        notice = (
            "[Workspace Notice: `/workspace/solution.py` contains the current starter/buggy implementation "
            "and `/workspace/smoke_check.py` provides basic smoke checks. Inspect, repair `solution.py`, "
            "verify with `run_tests`, and then provide the final clean implementation.]",
            "[Workspace: inspect and fix `/workspace/solution.py`, run `run_tests` (`smoke_check.py`), "
            "and finish once verified.]",
            "[Check `/workspace/solution.py` and `/workspace/smoke_check.py` — can you patch the bug, "
            "run the tests, and wrap up cleanly?]",
        )[style]
        return (
            f"{base_prompt}\n\n"
            f"{notice}"
        )
    if track == "code_algo" and style in (1, 2):
        hint = (
            "Test edge cases if needed, then output one self-contained ```python block.",
            "Feel free to test in `/workspace` first, then send the full solution in one ```python block.",
        )[style - 1]
        return f"{base_prompt}\n\n{hint}"
    if track == "math_tir" and style in (1, 2):
        hint = (
            r"Use tools only if needed; put the exact final answer in \boxed{...}.",
            r"Can you verify and put the final value in \boxed{...}?",
        )[style - 1]
        return f"{base_prompt}\n\n{hint}"
    return base_prompt


def validate_rl_tokenizer(tok: Any, directory: Path) -> None:
    """Catch config-only tokenizers that load but silently drop ordinary text."""
    from src.core.blocks import VOCAB
    from src.sft_loss_mask import IM_END, IM_START

    hint = (
        f"Invalid RL tokenizer in {directory}. Point --tokenizer-dir or ATSA_DONOR_DIR "
        "to the complete donor tokenizer including tokenizer.json."
    )
    # The runtime drops special tokens before parsing tool calls. A multi-token
    # opening tag is fine as long as the complete call survives decoding.
    for sample in ("Solve 2+3 = ? 计算\n", '<tool_call>{"name":"run_tests"}</tool_call>'):
        ids = tok.encode(sample, add_special_tokens=False)
        if (
            not ids or any(type(i) is not int or not 0 <= i < VOCAB for i in ids)
            or tok.decode(ids, skip_special_tokens=True) != sample
        ):
            raise ValueError(f"{hint} Text or tool call failed to round-trip.")
    if not getattr(tok, "eos_token", None) or tok.eos_token_id != tok.convert_tokens_to_ids(tok.eos_token):
        raise ValueError(f"{hint} Missing or inconsistent EOS.")
    for marker in (tok.eos_token, IM_START, IM_END, "</tool_call>"):
        token_id = tok.convert_tokens_to_ids(marker)
        if (
            type(token_id) is not int or not 0 <= token_id < VOCAB
            or tok.encode(marker, add_special_tokens=False) != [token_id]
            or tok.decode([token_id], skip_special_tokens=False) != marker
        ):
            raise ValueError(f"{hint} Invalid marker {marker!r}.")


def build_track_prompt_ids(tok: Any, task: dict[str, Any]) -> list[int]:
    """Render ChatML system + user prefix token IDs tailored to `task`'s RL v3 track."""
    system = "" if task.get("direct_answer") else f"<|im_start|>system\n{system_prompt_for_task(task)}<|im_end|>\n"
    user_prompt = render_user_prompt_for_task(task)
    rendered = (
        f"{system}<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return list(tok.encode(rendered, add_special_tokens=False))


@dataclass
class _UnifiedHunk:
    old_start: int
    new_start: int
    before: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    old_no_newline: bool = False
    new_no_newline: bool = False

    @classmethod
    def read(cls, header: str, lines: deque[str]) -> _UnifiedHunk:
        match = re.match(r"@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@", header)
        if not match:
            raise ValueError("invalid unified diff header")
        old_line, old_count, new_line, new_count = (int(n or 1) for n in match.groups())
        # A zero-length range names the line immediately before the insertion point.
        hunk = cls(old_line - int(old_count > 0), new_line - int(new_count > 0))
        if min(hunk.old_start, hunk.new_start) < 0 or old_count + new_count == 0:
            raise ValueError("invalid unified diff range")

        # Consume by count so removed '-- ' and added '++ ' aren't file headers.
        while len(hunk.before) < old_count or len(hunk.after) < new_count:
            if not lines or not lines[0].startswith((" ", "+", "-")):
                raise ValueError("incomplete unified diff hunk")
            line = lines.popleft()
            no_newline = bool(lines and lines[0] == r"\ No newline at end of file")
            if no_newline:
                lines.popleft()
            if line[0] != "+":
                if hunk.old_no_newline or len(hunk.before) == old_count:
                    raise ValueError("unexpected old line in unified diff")
                hunk.before.append(line[1:])
                hunk.old_no_newline = no_newline
            if line[0] != "-":
                if hunk.new_no_newline or len(hunk.after) == new_count:
                    raise ValueError("unexpected new line in unified diff")
                hunk.after.append(line[1:])
                hunk.new_no_newline = no_newline
        return hunk


def _apply_unified_hunks(source: str, hunks: list[_UnifiedHunk]) -> str | None:
    # Read from the immutable original. Earlier edits shift only the output.
    lines = source.splitlines()
    result: list[str] = []
    cursor = old_end = new_end = 0
    offset = 0
    no_newline = bool(source and not source.endswith("\n"))
    for hunk in hunks:
        gap = hunk.old_start - old_end
        if gap < 0 or hunk.new_start - new_end != gap:
            return None
        old_end = hunk.old_start + len(hunk.before)
        new_end = hunk.new_start + len(hunk.after)
        # Carry a relocated match into later hunks, including insertions without context.
        start = hunk.old_start + offset
        size = len(hunk.before)
        if start < cursor or start > len(lines) or lines[start : start + size] != hunk.before:
            # Allow stale coordinates only when the complete old text is unambiguous.
            if not size:
                return None
            matches = (i for i in range(cursor, len(lines) - size + 1) if lines[i : i + size] == hunk.before)
            match = next(matches, None)
            if match is None or next(matches, None) is not None:
                return None
            start = match
            offset = start - hunk.old_start
        result.extend(lines[cursor:start])
        result.extend(hunk.after)
        cursor = start + size
        if hunk.old_no_newline and (cursor != len(lines) or not no_newline):
            return None
        if hunk.new_no_newline and (cursor != len(lines) or hunk is not hunks[-1]):
            return None
        if cursor == len(lines) and (hunk.old_no_newline or not size or not hunk.after):
            no_newline = False
        if hunk.new_no_newline:
            no_newline = True
    result.extend(lines[cursor:])
    return "\n".join(result) + ("\n" if result and not no_newline else "")


@dataclass
class TurnStepOutcome:
    """Result of evaluating one assistant turn in ``EpisodeEnvSession``."""

    done: bool
    is_tool_call: bool
    observation_text: str = ""
    had_error: bool = False
    submitted_answer: str | None = None

    @property
    def rollout_observation(self) -> str:
        """Use identical visible feedback in rollouts and teacher demonstrations."""
        return truncate_tool_output((self.observation_text or "").strip(), 3600)


@dataclass
class EpisodeEnvSession:
    """Stateful per-rollout `/dev/shm` sandbox & multi-tool environment."""

    task: dict[str, Any]
    resources: SharedRLToolResources
    rollout_seed: int = 0
    sandbox_timeout: float = 3.0
    max_truncation_retries: int = DEFAULT_MAX_TRUNCATION_RETRIES
    track: str = field(init=False)
    harness: HarnessSpec | None = field(init=False)
    workspace_dir: Path | None = field(default=None, init=False)
    initial_solution_hash: str = field(default="", init=False)
    initial_smoke_src: str = field(default="", init=False)
    workspace_edited: bool = field(default=False, init=False)
    swe_actions: list[str] = field(default_factory=list, init=False)
    swe_edit_errors: list[str | None] = field(default_factory=list, init=False)
    swe_module_changes: list[int] = field(default_factory=list, init=False)
    _module_text: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _changed_modules: set[str] = field(default_factory=set, init=False, repr=False)
    swe_edited: bool = field(default=False, init=False)
    # A test was dispatched after an edit, even if it failed or a later edit followed.
    tested_after_edit: bool = field(default=False, init=False)
    public_pass_after_edit: bool = field(default=False, init=False)
    first_public_pass_after_edit: bool = field(default=False, init=False)
    python_called: bool = field(default=False, init=False)
    python_succeeded: bool = field(default=False, init=False)
    python_results: list[str | None] = field(default_factory=list, init=False)
    _last_python_value: Fraction | None = field(default=None, init=False, repr=False)
    tool_input_read: bool = field(default=False, init=False)
    tool_stage_ready: bool = field(default=False, init=False)
    tool_report_ready: bool = field(default=False, init=False)
    turns_used: int = field(default=0, init=False)
    tool_calls_count: int = field(default=0, init=False)
    had_execution_error: bool = field(default=False, init=False)
    protocol_errors: int = field(default=0, init=False)
    cot_leaked: bool = field(default=False, init=False)
    turn_had_error: list[bool] = field(default_factory=list, init=False)
    submitted_answers: list[str] = field(default_factory=list, init=False)
    final_answer_text: str = field(default="", init=False)
    final_answer_token_ids: list[int] = field(default_factory=list, init=False)
    ended_on_tool_call: bool = field(default=False, init=False)
    truncated: bool = field(default=False, init=False)
    had_repetition_collapse: bool = field(default=False, init=False)
    _last_tool_sig: str = field(default="", init=False, repr=False)
    _repeat_tool_streak: int = field(default=0, init=False, repr=False)
    _truncation_retries: int = field(default=0, init=False, repr=False)

    @property
    def python_answer_match(self) -> bool:
        """Compare the full submission with the most recent successful Python observation."""
        return (
            self._last_python_value is not None and not self.ended_on_tool_call
            and not self.truncated and not self.cot_leaked
            and _single_number(self.final_answer_text, answer=True) == self._last_python_value
        )

    def compare_python_final_value(self) -> bool | None:
        """Compare a unique final value with the last successful Python result, if both exist."""
        from src.rl_v3.objectives import has_repetition_collapse

        if (self._last_python_value is None or self.ended_on_tool_call or self.truncated
                or self.cot_leaked or self.had_repetition_collapse):
            return None
        answer = self.final_answer_text.strip()
        if has_explicit_cot_leak(answer, self.final_answer_token_ids) or has_repetition_collapse(answer):
            return None
        # The grader also falls back to a bare last line. Avoid accepting a list
        # of candidate numbers that happens to end in the Python observation.
        if len(answer.splitlines()) > 1 and not re.search(r"\\(?:boxed|fbox)\s*\{", answer):
            return None
        value = _single_number(_exact_final_value(answer), answer=True)
        return value == self._last_python_value if value is not None else None

    @property
    def swe_modules_changed(self) -> int:
        return len(self._changed_modules)

    def _observe_workspace_edit(self) -> None:
        """Observe actual text transitions, including edits of a secondary module and reversions."""
        if self.workspace_dir is None:
            return
        for name, previous in self._module_text.items():
            current = read_artifact(self.workspace_dir, name)
            if current is not None and current != previous:
                self._module_text[name] = current
                self._changed_modules.add(name)
                self.swe_module_changes[-1] += 1

    def __post_init__(self) -> None:
        if type(self.max_truncation_retries) is not int or self.max_truncation_retries not in TRUNCATION_RETRY_LIMITS:
            raise ValueError("max_truncation_retries must be 0, 1 or 2")
        self.track = classify_rl_task_track(self.task)
        self.harness = resolve_task_harness(self.task)
        if self.track == "agentic_ood_harness" and self.harness is None:
            self.harness = HarnessSpec(
                protocol="json_function",
                os_persona="linux_posix",
                run_tool_name="run_python",
                search_tool_name="web_search",
                submit_tool_name="submit_answer",
            )
        if self.track == "swe_workspace":
            try:
                self._ensure_workspace()
            except BaseException:
                self.close()
                raise

    def _ensure_workspace(self) -> Path:
        if self.workspace_dir is not None and self.workspace_dir.is_dir():
            return self.workspace_dir
        self.workspace_dir = Path(tempfile.mkdtemp(dir=runtime.SHM_TMP_ROOT, prefix="atsa_rlv3_ws_"))
        vp = self.task.get("verifier_payload") or {}
        job = vp.get("tool_job")
        if self.track == "agentic_ood_harness" and job:
            (self.workspace_dir / "input.json").write_text(json.dumps(job["input"]), encoding="utf-8")
        if self.track == "swe_workspace":
            modules = vp.get("starter_files")
            if modules is not None:
                if not valid_modules(modules):
                    raise ValueError("Invalid workspace module names or contents")
                for name, code in modules.items():
                    (self.workspace_dir / name).write_text(code, encoding="utf-8")
                    self._module_text[name] = code.replace("\r\n", "\n").replace("\r", "\n")
                self.initial_smoke_src = (
                    "import os, sys\nsys.path.insert(0, os.getcwd())\nfrom solution import *\n"
                    + vp["public_test_code"]
                )
                (self.workspace_dir / "smoke_check.py").write_text(self.initial_smoke_src, encoding="utf-8")
                return self.workspace_dir
            buggy_explicit = str(self.task.get("buggy_code") or vp.get("buggy_code") or "").strip()
            ref_code = str(self.task.get("reference_solution") or vp.get("reference_solution") or "").strip()
            test_code = str(self.task.get("test_code") or vp.get("test_code") or "")
            if not buggy_explicit and self.task.get("agentic_family") == "bugfix_repair":
                # Phase 4B stores the candidate in the prompt, before the public checks.
                candidate = str(self.task.get("prompt") or "").partition(
                    "The following candidate implementation contains one or more bugs and fails edge/unit tests:"
                )[2]
                match = _CODE_BLOCK_RE.match(candidate.lstrip())
                if match:
                    buggy_explicit = match.group(1)
            if buggy_explicit:
                starter_code = extract_code_block(buggy_explicit).rstrip() + "\n"
            elif ref_code:
                task_key = str(self.task.get("task_id") or self.task.get("prompt") or "0")
                task_seed = int.from_bytes(hashlib.blake2b(task_key.encode(), digest_size=4).digest())
                starter_code, _ = seed_deterministic_bug(ref_code, seed=task_seed)
            else:
                starter_code = "def solve(*args, **kwargs):\n    raise NotImplementedError('TODO')\n"

            sol_path = self.workspace_dir / "solution.py"
            sol_path.write_text(starter_code, encoding="utf-8")
            self._module_text["solution.py"] = starter_code.replace("\r\n", "\n").replace("\r", "\n")
            self.initial_solution_hash = hashlib.sha256(starter_code.encode("utf-8")).hexdigest()
            (self.workspace_dir / "README_TASK.md").write_text(
                str(self.task.get("prompt") or "").strip() + "\n", encoding="utf-8"
            )
            smoke_src, _ = split_public_and_heldout_tests(test_code)
            self.initial_smoke_src = smoke_src
            if smoke_src:
                (self.workspace_dir / "smoke_check.py").write_text(smoke_src, encoding="utf-8")
        return self.workspace_dir

    def _resolve_safe_path(self, rel_path: str) -> Path | None:
        ws = self._ensure_workspace().resolve()
        cleaned = (rel_path or "").strip()
        if cleaned.startswith("/workspace/"):
            cleaned = cleaned[len("/workspace/") :]
        elif cleaned == "/workspace":
            cleaned = "."
        cand = (ws / cleaned).resolve()
        if cand == ws or ws in cand.parents:
            return cand
        return None

    def _run_python_in_workspace(self, code: str) -> tuple[str, bool]:
        ws = self._ensure_workspace()
        use_bwrap = is_bwrap_available(self.resources.python_bin)
        # Inside bwrap, `ws` is literally mounted at `/workspace`; only rewrite when falling back to host subprocess.
        mapped = (
            code
            if use_bwrap
            else re.sub(r"(?<![a-zA-Z0-9_./\\])/workspace(?=/|['\"\s)\]}]|$)", str(ws), code)
        )
        script_path = ws / "_turn_exec.py"
        script_path.write_text(mapped + "\n", encoding="utf-8")
        try:
            proc = run_sandboxed_python(
                ["_turn_exec.py"],
                workspace_dir=ws,
                python_bin=self.resources.python_bin,
                timeout_seconds=self.sandbox_timeout,
            )
        except subprocess.TimeoutExpired:
            return f"TimeoutExpired: Python execution exceeded {self.sandbox_timeout:.1f}s.", True
        except OSError as exc:
            return f"SandboxError: {exc}", True
        finally:
            script_path.unlink(missing_ok=True)

        # Check if user script updated solution.py
        sol_p = ws / "solution.py"
        if sol_p.is_file() and self.initial_solution_hash:
            cur_h = hashlib.sha256(sol_p.read_bytes()).hexdigest()
            if cur_h != self.initial_solution_hash:
                self.workspace_edited = True

        out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        had_err = proc.returncode != 0 or "Traceback (most recent call last):" in out
        if not out:
            out = "(Execution succeeded with 0 stdout bytes.)" if proc.returncode == 0 else f"Exited with code {proc.returncode}."
        return truncate_tool_output(out, 3600), had_err

    def _run_shell_in_workspace(self, command: str) -> tuple[str, bool]:
        ws = self._ensure_workspace()
        try:
            proc = run_sandboxed_shell(
                command,
                workspace_dir=ws,
                python_bin=self.resources.python_bin,
                timeout_seconds=self.sandbox_timeout,
            )
        except subprocess.TimeoutExpired:
            return f"TimeoutExpired: command exceeded {self.sandbox_timeout:.1f}s.", True
        except OSError as exc:
            return f"SandboxError: {exc}", True
        sol_p = ws / "solution.py"
        if sol_p.is_file() and self.initial_solution_hash:
            cur_h = hashlib.sha256(sol_p.read_bytes()).hexdigest()
            if cur_h != self.initial_solution_hash:
                self.workspace_edited = True
        out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        had_err = proc.returncode != 0
        if proc.returncode != 0:
            out = f"[exit code {proc.returncode}]\n{out}".strip()
        elif not out:
            out = "(Command exited 0 with 0 stdout bytes.)"
        return truncate_tool_output(out, 3600), had_err

    @staticmethod
    def _apply_hunk_lines(cur_lines: list[str], hunks: list[list[str]]) -> list[str] | None:
        lines = list(cur_lines)
        search_pos = 0
        for hunk in hunks:
            old_chunk: list[str] = []
            new_chunk: list[str] = []
            for raw_ln in hunk:
                if raw_ln.startswith(("\\ No newline", "*** End of File")):
                    continue
                if raw_ln.startswith("-"):
                    old_chunk.append(raw_ln[1:])
                elif raw_ln.startswith("+"):
                    new_chunk.append(raw_ln[1:])
                elif raw_ln.startswith(" "):
                    old_chunk.append(raw_ln[1:])
                    new_chunk.append(raw_ln[1:])
                else:
                    old_chunk.append(raw_ln)
                    new_chunk.append(raw_ln)
            if not old_chunk:
                lines[search_pos:search_pos] = new_chunk
                search_pos += len(new_chunk)
                continue
            m_len = len(old_chunk)
            found = -1
            for start_from in (search_pos, 0):
                for idx in range(start_from, len(lines) - m_len + 1):
                    if lines[idx : idx + m_len] == old_chunk:
                        found = idx
                        break
                if found >= 0:
                    break
            if found < 0:
                stripped_old = [s.rstrip() for s in old_chunk]
                for idx in range(0, len(lines) - m_len + 1):
                    if [s.rstrip() for s in lines[idx : idx + m_len]] == stripped_old:
                        found = idx
                        break
            if found < 0:
                return None
            lines[found : found + m_len] = new_chunk
            search_pos = found + len(new_chunk)
        return lines

    def _write_patch_files(self, changes: dict[Path, str | None]) -> tuple[str, bool]:
        # Move originals aside on the same filesystem so a failed write can be rolled back.
        for path in changes:
            if path.is_dir() or any(parent in changes or parent.is_file() for parent in path.parents):
                return f"PatchError: conflicting file and directory paths at {path.name!r}.", True
        with tempfile.TemporaryDirectory(dir=self._ensure_workspace()) as tmp:
            backups: dict[Path, Path | None] = {}
            created_dirs: list[Path] = []
            try:
                for i, (path, content) in enumerate(changes.items()):
                    backups[path] = path.replace(Path(tmp) / str(i)) if path.exists() else None
                    if content is not None:
                        for parent in reversed(path.parents):
                            if not parent.exists():
                                parent.mkdir()
                                created_dirs.append(parent)
                        path.write_text(content, encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                for path, backup in reversed(backups.items()):
                    if backup is None:
                        path.unlink(missing_ok=True)
                    else:
                        backup.replace(path)
                for parent in reversed(created_dirs):
                    parent.rmdir()
                return f"PatchError: {exc}", True
        self.workspace_edited = True
        names = ", ".join(f"`{path.name}`" for path in changes)
        return f"Applied patch to {names}. Run `run_tests` to verify.", False

    def _apply_workspace_patch(self, patch_text: str, default_rel: str = "solution.py") -> tuple[str, bool]:
        # A single trailing space can be the last blank context line in a diff.
        raw = (patch_text or "").lstrip().rstrip("\r\n")
        if not raw:
            return "PatchError: empty patch payload.", True

        # Handle >>> SEARCH / ======= / <<< REPLACE blocks when present
        if "<<<<<<< SEARCH" in raw or ">>> SEARCH" in raw:
            sr_re = re.compile(
                r"(?:<<<<<<< SEARCH|>>> SEARCH)\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n(?:>>>>>>> REPLACE|<<< REPLACE|>>>>>>>)",
                re.DOTALL,
            )
            blocks = list(sr_re.finditer(raw))
            if not blocks:
                return "PatchError: malformed SEARCH/REPLACE block.", True
            target = self._resolve_safe_path(default_rel)
            if target is None or target.name == "smoke_check.py" or not target.is_file():
                return f"PermissionError: cannot patch {default_rel!r}.", True
            cur_src = target.read_text(encoding="utf-8", errors="replace")
            for blk in blocks:
                old_s, new_s = blk.group(1), blk.group(2)
                if old_s not in cur_src:
                    return f"PatchError: SEARCH block not found in `{target.name}`.", True
                cur_src = cur_src.replace(old_s, new_s, 1)
            return self._write_patch_files({target: cur_src})

        staged_writes: dict[Path, str | None] = {}
        cur_op: str | None = None
        cur_target: Path | None = None
        move_target: Path | None = None
        cur_rel: str = ""
        cur_hunks: list[list[str]] = []
        unified_hunks: list[_UnifiedHunk] = []
        cur_add_lines: list[str] = []

        def _flush_current() -> str | None:
            if cur_op is None or cur_target is None:
                return None
            exists = staged_writes[cur_target] is not None if cur_target in staged_writes else cur_target.exists()
            if cur_op == "delete":
                if not exists:
                    return f"FileNotFoundError: `{cur_rel}` does not exist."
                staged_writes[cur_target] = None
                return None
            if cur_op == "add":
                if exists:
                    return f"FileExistsError: {cur_rel!r} already exists."
                body = "\n".join(cur_add_lines)
                if body and not body.endswith("\n"):
                    body += "\n"
                staged_writes[cur_target] = body
                return None
            if cur_target in staged_writes:
                base_text = staged_writes[cur_target]
                if base_text is None:
                    return f"FileNotFoundError: {cur_rel!r} was already deleted."
            elif cur_target.is_file():
                base_text = cur_target.read_text(encoding="utf-8", errors="replace")
            else:
                return f"FileNotFoundError: `{cur_rel}` not found in `/workspace`."
            active_hunks = [h for h in cur_hunks if h]
            if not active_hunks and not unified_hunks and move_target is None:
                return f"PatchError: no diff hunks found for `{cur_rel}`."
            if unified_hunks:
                if active_hunks:
                    return "PatchError: unexpected content outside numbered diff hunks."
                updated = _apply_unified_hunks(base_text, unified_hunks)
                if updated is None:
                    return f"PatchError: invalid range or ambiguous hunk context in {cur_rel!r}."
                base_text = updated
            elif active_hunks:
                patched = self._apply_hunk_lines(base_text.splitlines(), active_hunks)
                if patched is None:
                    return f"PatchError: hunk context mismatch in `{cur_target.name}`. Call `read_file` first."
                base_text = "\n".join(patched) + ("\n" if patched else "")
            if move_target is not None:
                staged_writes[cur_target] = None
            staged_writes[move_target or cur_target] = base_text
            return None

        patch_lines = deque(raw.splitlines())
        while patch_lines:
            ln = patch_lines.popleft()
            if unified_hunks and (not ln or ln.startswith(("diff --git ", "index "))):
                continue
            if ln.startswith("*** Begin Patch") or ln.startswith("*** End Patch"):
                continue
            if ln.startswith("*** Move to:"):
                if cur_op != "update" or move_target is not None:
                    return "PatchError: Move to requires one Update File header.", True
                move_rel = ln[len("*** Move to:") :].strip()
                move_target = self._resolve_safe_path(move_rel)
                if move_target is None or move_target.name == "smoke_check.py":
                    return f"PermissionError: cannot move to {move_rel!r}.", True
                if move_target.exists() or move_target in staged_writes:
                    return f"FileExistsError: {move_rel!r} already exists.", True
                continue
            v4a_m = re.match(r"^\*\*\*\s+(Add|Update|Delete)\s+File:\s*(.+)$", ln)
            if v4a_m:
                err = _flush_current()
                if err is not None:
                    return err, True
                verb, rel_p = v4a_m.group(1).lower(), v4a_m.group(2).strip()
                t_path = self._resolve_safe_path(rel_p)
                if t_path is None or t_path.name == "smoke_check.py":
                    return f"PermissionError: cannot write to {rel_p!r}.", True
                cur_op = verb
                cur_target = t_path
                move_target = None
                cur_rel = rel_p
                cur_hunks = []
                unified_hunks = []
                cur_add_lines = []
                continue
            if ln.startswith("--- "):
                continue
            if ln.startswith("+++ "):
                err = _flush_current()
                if err is not None:
                    return err, True
                raw_p = ln[4:].split("\t", 1)[0].strip()
                if raw_p.startswith(("a/", "b/")):
                    raw_p = raw_p[2:]
                t_path = self._resolve_safe_path(raw_p)
                if t_path is None or t_path.name == "smoke_check.py":
                    return f"PermissionError: cannot write to {raw_p!r}.", True
                cur_op = "update"
                cur_target = t_path
                move_target = None
                cur_rel = raw_p
                cur_hunks = []
                unified_hunks = []
                cur_add_lines = []
                continue
            if cur_op is None and (ln.startswith("@@") or ln.startswith(("-", "+"))):
                t_path = self._resolve_safe_path(default_rel)
                if t_path is None or t_path.name == "smoke_check.py":
                    return f"PermissionError: cannot write to {default_rel!r}.", True
                cur_op = "update"
                cur_target = t_path
                cur_rel = default_rel
                cur_hunks = [[]]
            if cur_op == "add":
                cur_add_lines.append(ln[1:] if ln.startswith("+") else ln)
            elif cur_op == "update":
                if re.match(r"@@\s*-\d", ln):
                    try:
                        unified_hunks.append(_UnifiedHunk.read(ln, patch_lines))
                    except ValueError as exc:
                        return f"PatchError: {exc}.", True
                elif ln.startswith("@@"):
                    cur_hunks.append([])
                else:
                    if not cur_hunks:
                        cur_hunks.append([])
                    cur_hunks[-1].append(ln)

        err = _flush_current()
        if err is not None:
            return err, True
        if not staged_writes:
            return "PatchError: unrecognized patch format.", True
        return self._write_patch_files(staged_writes)

    def read_workspace_solution(self) -> str:
        if self.workspace_dir is None:
            return ""
        sol_p = self.workspace_dir / "solution.py"
        if not sol_p.is_file():
            return ""
        return sol_p.read_text(encoding="utf-8", errors="replace")

    def check_workspace_modules(self) -> bool:
        """Score declared Python files only. Use the original tests even after shell edits."""
        vp = self.task["verifier_payload"]
        if self.workspace_dir is None:
            return False
        files = {}
        for name in vp["starter_files"]:
            content = read_artifact(self.workspace_dir, name)
            if content is None:
                return False
            files[name] = content
        if files == vp["starter_files"]:
            return False
        checks = vp["public_test_code"] + "\n" + vp["test_code"]
        return grade_modules(files, checks, timeout=self.sandbox_timeout)

    def check_tool_job(self, answer: str) -> bool:
        """Check both the submitted value and the current artifacts after all retries."""
        job = self.task["verifier_payload"]["tool_job"]
        if not self.tool_report_ready or answer != self.task["ground_truth"]:
            return False
        if job["mode"] == "query":
            return True
        if self.workspace_dir is None or not self.tool_stage_ready:
            return False
        stage = read_artifact(self.workspace_dir, "stage.txt", 128)
        report = read_artifact(self.workspace_dir, "report.txt", 128)
        return (stage or "").strip() == job["stage"] and (report or "").strip() == answer

    def step_turn(
        self,
        turn_text: str,
        turn_token_ids: list[int],
        *,
        is_final_allowed_turn: bool,
        truncated: bool = False,
        allow_truncation_retry: bool = False,
    ) -> TurnStepOutcome:
        """Process one assistant turn, executing any requested tool in `/dev/shm`."""
        self.turns_used += 1
        if self.track == "swe_workspace":
            self.swe_actions.append("truncated" if truncated else "blocked")
            self.swe_edit_errors.append(None)
            self.swe_module_changes.append(0)
        elif self.track in ("math_tir", "stem_logic_long"):
            self.python_results.append(None)
        is_direct = bool(self.task.get("direct_answer"))
        is_final_allowed_turn = is_final_allowed_turn or is_direct
        text = (turn_text or "").strip()

        if has_explicit_cot_leak(text, turn_token_ids):
            self.truncated = bool(truncated)
            self.cot_leaked = True
            self.ended_on_tool_call = False
            self.final_answer_text = text
            self.final_answer_token_ids = list(turn_token_ids)
            self.turn_had_error.append(True)
            return TurnStepOutcome(done=True, is_tool_call=False, had_error=True)

        from src.rl_v3.objectives import has_repetition_collapse

        new_collapse = not self.had_repetition_collapse and has_repetition_collapse(text)
        if new_collapse:
            self.had_repetition_collapse = True

        # Never execute a cut-off tool call or score a truncated prefix.
        # When turns and episode budget remain on a non-collapsed tool episode,
        # return a concise truncation error observation so the policy can recover.
        if truncated:
            self.truncated = True
            self.final_answer_text = text
            self.final_answer_token_ids = list(turn_token_ids)
            attempted_tool = (self.track == "agentic_ood_harness") or (_OPEN_TOOL_CALL_RE.search(text) is not None)
            if (
                allow_truncation_retry
                and not is_final_allowed_turn
                and not self.had_repetition_collapse
                and self._truncation_retries < self.max_truncation_retries
            ):
                self._truncation_retries += 1
                self.ended_on_tool_call = True
                self.had_execution_error = True
                self.protocol_errors += 1
                self.turn_had_error.append(True)
                if self.harness is not None:
                    guidance = f"Emit one concise {self.harness.protocol} action using the tools in the system prompt."
                else:
                    guidance = "Use a targeted edit or one concise tool call, or give a short final answer."
                return TurnStepOutcome(
                    done=False,
                    is_tool_call=True,
                    observation_text=(
                        "ToolCallError: Response exceeded the single-turn token limit and was cut off before completion. "
                        + guidance
                    ),
                    had_error=True,
                )
            if attempted_tool:
                self.ended_on_tool_call = True
                self.had_execution_error = True
                if self.track == "agentic_ood_harness":
                    self.protocol_errors += 1
                else:
                    maybe_parsed = parse_chatml_tool_call(text)
                    if maybe_parsed is not None and maybe_parsed.name == "invalid":
                        self.protocol_errors += 1
                self.turn_had_error.append(True)
                return TurnStepOutcome(done=True, is_tool_call=True, had_error=True)
            self.ended_on_tool_call = False
            self.turn_had_error.append(True)
            return TurnStepOutcome(done=True, is_tool_call=False, had_error=True)

        self.truncated = False
        self._truncation_retries = 0

        if self.track == "agentic_ood_harness":
            return self._step_ood_harness_turn(text, turn_token_ids, is_final_allowed_turn=is_final_allowed_turn)

        parsed = parse_chatml_tool_call(text)
        if self.track == "swe_workspace":
            # Only canonical parser labels, including "invalid" for unknown names.
            self.swe_actions[-1] = parsed.name if parsed else "final"
        if parsed is None:
            self.final_answer_text = text
            self.final_answer_token_ids = list(turn_token_ids)
            self.ended_on_tool_call = False
            self.turn_had_error.append(False)
            return TurnStepOutcome(done=True, is_tool_call=False)

        if parsed.name == "submit" and not is_direct:
            s_args = parsed.arguments if isinstance(parsed.arguments, dict) else {}
            sub_ans = ""
            for key in ("answer", "final_answer", "solution", "code", "value"):
                value = s_args.get(key)
                if value is None or isinstance(value, bool):
                    continue
                if isinstance(value, (list, dict)) and not value:
                    continue
                sub_ans = str(value).strip()
                if sub_ans:
                    break
            if not sub_ans and self.track == "swe_workspace" and (self.workspace_edited or self.swe_edited):
                sub_ans = "Submitted updated workspace."
            if sub_ans:
                self.final_answer_text = sub_ans
                self.final_answer_token_ids = list(turn_token_ids)
                self.ended_on_tool_call = False
                self.turn_had_error.append(False)
                return TurnStepOutcome(
                    done=True,
                    is_tool_call=False,
                    submitted_answer=sub_ans,
                )

        if parsed.name == "invalid":
            self.protocol_errors += 1
            self.had_execution_error = True
        if is_final_allowed_turn:
            self.final_answer_text = text
            self.final_answer_token_ids = list(turn_token_ids)
            self.ended_on_tool_call = True
            self.turn_had_error.append(True)
            return TurnStepOutcome(done=True, is_tool_call=True, had_error=True)

        if parsed.name == "invalid":
            self.ended_on_tool_call = True
            self.turn_had_error.append(True)
            return TurnStepOutcome(
                done=False,
                is_tool_call=True,
                observation_text=f"ToolCallError: {parsed.parse_error}",
                had_error=True,
            )

        try:
            tool_sig = f"{parsed.name}:{json.dumps(parsed.arguments, sort_keys=True, default=str)}"
        except TypeError:
            tool_sig = f"{parsed.name}:{parsed.arguments!r}"
        if tool_sig == self._last_tool_sig:
            self._repeat_tool_streak += 1
        else:
            self._last_tool_sig = tool_sig
            self._repeat_tool_streak = 1
        if self._repeat_tool_streak >= 3:
            self.final_answer_text = text
            self.final_answer_token_ids = list(turn_token_ids)
            self.ended_on_tool_call = True
            self.had_execution_error = True
            self.turn_had_error.append(True)
            return TurnStepOutcome(done=True, is_tool_call=True, had_error=True)

        self.tool_calls_count += 1
        try:
            obs, had_err = self._execute_chatml_tool(parsed)
        except (OSError, ValueError, TypeError) as exc:
            obs, had_err = f"ToolExecutionError: {type(exc).__name__}: {exc}", True
        if parsed.name == "run_tests" and self.swe_edited:
            # Several files may need to change before the first public test.
            if not self.tested_after_edit:
                self.first_public_pass_after_edit = not had_err
            self.tested_after_edit = True
            self.public_pass_after_edit |= not had_err
        if self.track == "swe_workspace":
            dispatched = parsed.dispatch_name
            if had_err and dispatched in ("edit_file", "apply_patch"):
                self.swe_edit_errors[-1] = _edit_error_kind(obs)
            if dispatched in ("run_shell", "run_python", "exec", "apply_patch", "edit_file"):
                self._observe_workspace_edit()
            if (new_collapse and not had_err and self.swe_module_changes[-1]
                    and dispatched in ("apply_patch", "edit_file") and self.task.get("split") == "train"
                    and self.task.get("source_kind") == "upstream_git_fix"):
                self.had_repetition_collapse = _recheck_edit_repetition(text, parsed)
            # Keep the existing submission rule for declared and legacy workspaces.
            # In particular, workspace_edited itself affects scoring.
            modules = (self.task.get("verifier_payload") or {}).get("starter_files")
            self.swe_edited |= bool(self._changed_modules) if modules else self.workspace_edited
        if self._repeat_tool_streak == 2 and had_err:
            obs = (
                f"{obs}\n[Warning: Identical failing command repeated. "
                "Inspect the error above and change the command, path, or tool.]"
            )
        if had_err:
            self.had_execution_error = True
        self.ended_on_tool_call = True
        self.turn_had_error.append(had_err)
        return TurnStepOutcome(
            done=False,
            is_tool_call=True,
            observation_text=obs,
            had_error=had_err,
        )

    @staticmethod
    def _safe_int(val: Any, default: int) -> int:
        if val is None or isinstance(val, bool):
            return default
        try:
            return int(val)
        except (ValueError, TypeError):
            return default

    def _execute_chatml_tool(self, parsed: ParsedToolCall) -> tuple[str, bool]:
        args = parsed.arguments if isinstance(parsed.arguments, dict) else {}
        if parsed.name == "run_python":
            code = str(args.get("code") or args.get("script") or args.get("python") or args.get("value") or "").strip()
            if not code:
                return "ToolCallError: `run_python` requires a non-empty `code` argument.", True
            self.python_called = True
            if self.python_results:
                self.python_results[-1] = "unknown"  # Also covers a dispatch exception in step_turn.
            result, failed = self._run_python_in_workspace(code)
            if not failed:
                self.python_succeeded = True
                # A later successful non-numeric output invalidates an earlier value.
                self._last_python_value = _single_number(result)
            if self.python_results:
                if failed:
                    self.python_results[-1] = _python_error_kind(result)
                else:
                    self.python_results[-1] = "single_value" if self._last_python_value is not None else "other_output"
            return result, failed

        if parsed.name == "run_shell":
            command = str(args.get("command") or args.get("cmd") or args.get("value") or "").strip()
            if not command:
                return "ToolCallError: `bash` requires a non-empty `command` argument.", True
            return self._run_shell_in_workspace(command)

        if parsed.name == "exec":
            direct_cmd = str(args.get("command") or args.get("cmd") or "").strip()
            if direct_cmd:
                return self._run_shell_in_workspace(direct_cmd)
            direct_py = str(args.get("code") or args.get("script") or args.get("python") or "").strip()
            if direct_py:
                return self._run_python_in_workspace(direct_py)
            src_js = str(args.get("source") or args.get("js") or args.get("input") or "").strip()
            if src_js:
                outputs: list[str] = []
                any_err = False
                for pm in _V4A_PATCH_BLOCK_RE.finditer(src_js):
                    p_out, p_err = self._apply_workspace_patch(pm.group(1))
                    outputs.append(p_out)
                    any_err = any_err or p_err
                decoder = json.JSONDecoder(strict=False)
                extracted_cmds: list[str] = []
                for cm in re.finditer(r"exec_command\s*\(\s*(?=\{)", src_js):
                    try:
                        c_obj, _ = decoder.raw_decode(src_js, cm.end())
                    except json.JSONDecodeError:
                        continue
                    if isinstance(c_obj, dict):
                        c_str = str(c_obj.get("cmd") or c_obj.get("command") or "").strip()
                        if c_str:
                            extracted_cmds.append(c_str)
                if not extracted_cmds:
                    for sm in re.finditer(r"exec_command\s*\(\s*([\"'])((?:\\.|(?!\1).)+)\1\s*\)", src_js):
                        c_str = sm.group(2).encode("utf-8").decode("unicode_escape", errors="replace").strip()
                        if c_str:
                            extracted_cmds.append(c_str)
                for c_str in extracted_cmds[:4]:
                    c_out, c_err = self._run_shell_in_workspace(c_str)
                    outputs.append(c_out)
                    any_err = any_err or c_err
                if outputs:
                    return truncate_tool_output("\n".join(outputs), 3600), any_err
                return (
                    "ToolCallError: `exec` JS wrapper without `exec_command` or `*** Begin Patch` is unsupported; "
                    "call `bash`, `read_file`, `edit_file`, `apply_patch`, or `run_python` directly.",
                    True,
                )
            fallback_val = str(args.get("value") or "").strip()
            if fallback_val:
                return self._run_shell_in_workspace(fallback_val)
            return "ToolCallError: `exec` requires `command`, `code`, or `source`.", True

        if parsed.name == "grep_files":
            pattern = str(
                args.get("pattern") or args.get("query") or args.get("regex") or args.get("value") or ""
            ).strip()
            if not pattern:
                return "ToolCallError: `grep` requires a non-empty `pattern` argument.", True
            rel_path = str(
                args.get("path") or args.get("dir") or args.get("file_path") or args.get("FILENAME") or "."
            )
            target = self._resolve_safe_path(rel_path)
            if target is None or not target.exists():
                return "PathError: path outside `/workspace` or does not exist.", True
            inc = str(args.get("include") or args.get("glob") or "").strip()
            flags = re.IGNORECASE if bool(args.get("case_insensitive") or args.get("-i")) else 0
            try:
                rx = re.compile(pattern, flags)
            except re.error:
                rx = re.compile(re.escape(pattern), flags)
            ws_root = self._ensure_workspace().resolve()
            cand_files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
            matches: list[str] = []
            for fp in cand_files:
                if inc and not fnmatch.fnmatch(fp.name, inc):
                    continue
                try:
                    if fp.stat().st_size > 1_048_576:
                        continue
                    lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    continue
                rel_disp = fp.relative_to(ws_root).as_posix()
                for idx, line in enumerate(lines, start=1):
                    if rx.search(line):
                        matches.append(f"{rel_disp}:{idx}: {line[:240]}")
                        if len(matches) >= 80:
                            break
                if len(matches) >= 80:
                    break
            if not matches:
                return "No matches found.", False
            return truncate_tool_output("\n".join(matches), 3600), False

        if parsed.name == "apply_patch":
            patch_txt = str(
                args.get("patch")
                or args.get("input")
                or args.get("diff")
                or args.get("content")
                or args.get("value")
                or ""
            )
            def_rel = str(
                args.get("path")
                or args.get("file_path")
                or args.get("FILENAME")
                or args.get("filename")
                or "solution.py"
            )
            return self._apply_workspace_patch(patch_txt, default_rel=def_rel)

        if parsed.name == "search_knowledge":
            query = str(args.get("query") or args.get("q") or args.get("value") or "").strip()
            return self.resources.search_knowledge(query, top_k=3), False

        if parsed.name == "check_lean4":
            proof = str(args.get("proof") or args.get("code") or args.get("value") or "").strip()
            if not proof:
                return "ToolCallError: `check_lean4` requires a `proof` string.", True
            ok, _, feedback = inspect_lean4_proof_diagnostics(
                proof, self.task, timeout_seconds=min(self.sandbox_timeout, 4.0)
            )
            return feedback, not ok

        if parsed.name == "list_files":
            rel_path = str(args.get("path") or ".")
            target = self._resolve_safe_path(rel_path)
            if target is None or not target.exists():
                return "PathError: directory outside `/workspace` or does not exist.", True
            if not target.is_dir():
                return (
                    f"NotADirectoryError: `{target.name}` is a file ({target.stat().st_size}B), not a directory. "
                    "Use `read_file` to inspect it.",
                    True,
                )
            entries = sorted(p.name + ("/" if p.is_dir() else f" ({p.stat().st_size}B)") for p in target.iterdir())
            return "Files in `/workspace`:\n" + "\n".join(entries), False

        if parsed.dispatch_name == "read_file":
            raw_cmd = str(args.get("command") or "").strip()
            cmd_file = raw_cmd[5:].strip() if raw_cmd.lower().startswith("open ") else ""
            rel = str(
                args.get("path")
                or args.get("file_path")
                or args.get("filePath")
                or args.get("file")
                or args.get("FILENAME")
                or args.get("filename")
                or cmd_file
                or "solution.py"
            )
            target = self._resolve_safe_path(rel)
            if target is None or not target.is_file():
                return f"FileNotFoundError: {rel!r} not found in `/workspace`.", True
            all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            if not all_lines:
                return f"File `{target.name}` is empty (0 lines).", False
            raw_start = args.get("start_line") if "start_line" in args else args.get("offset")
            view_range = args.get("view_range")
            if raw_start is None and isinstance(view_range, (list, tuple)) and len(view_range) >= 1:
                raw_start = view_range[0]
            s_line = max(1, min(len(all_lines), self._safe_int(raw_start, 1)))
            if "end_line" in args:
                raw_end = self._safe_int(args.get("end_line"), min(len(all_lines), s_line + 199))
            elif isinstance(view_range, (list, tuple)) and len(view_range) >= 2:
                vr_end = self._safe_int(view_range[1], -1)
                raw_end = len(all_lines) if vr_end < 0 else vr_end
            elif "limit" in args:
                raw_end = s_line + max(1, self._safe_int(args.get("limit"), 200)) - 1
            else:
                raw_end = min(len(all_lines), s_line + 199)
            e_line = max(s_line, min(len(all_lines), raw_end))
            numbered = [f"{ln_no:4d}: {all_lines[ln_no - 1]}" for ln_no in range(s_line, e_line + 1)]
            return f"File `{target.name}` (lines {s_line}-{e_line} of {len(all_lines)}):\n" + "\n".join(numbered), False

        if parsed.name == "edit_file":
            sub_cmd = str(args.get("command") or "").strip().lower()
            rel = str(
                args.get("path")
                or args.get("file_path")
                or args.get("filePath")
                or args.get("file")
                or args.get("FILENAME")
                or args.get("filename")
                or "solution.py"
            )
            raw_patch = args.get("patch") or args.get("diff")
            if isinstance(raw_patch, str) and raw_patch.strip():
                return self._apply_workspace_patch(raw_patch, default_rel=rel)
            target = self._resolve_safe_path(rel)
            if target is None or target.name == "smoke_check.py":
                return f"PermissionError: cannot write to {rel!r}.", True
            if target.exists() and target.is_dir():
                return f"IsADirectoryError: {rel!r} is a directory.", True
            is_create = parsed.raw_name.lower() == "create" or sub_cmd == "create"
            if parsed.raw_name.lower() in ("write", "write_file") and "content" not in args and "new_string" in args:
                args = {**args, "content": args["new_string"]}
            if "content" not in args and "file_text" in args and (is_create or "old_str" not in args):
                args = {**args, "content": args["file_text"]}
            if is_create and "content" not in args:
                args = {**args, "content": args.get("new_str") or args.get("new_string") or ""}
            if "content" in args and args["content"] is not None:
                new_src = str(args["content"])
                if new_src.lstrip().startswith(("*** Begin Patch", "<<<<<<< SEARCH", ">>> SEARCH")):
                    return self._apply_workspace_patch(new_src, default_rel=rel)
                if not new_src.endswith("\n"):
                    new_src += "\n"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(new_src, encoding="utf-8")
                self.workspace_edited = True
                return f"Updated `{target.name}` ({len(new_src)} bytes). Run `run_tests` to verify.", False

            old_text = str(
                args.get("old_text")
                if "old_text" in args
                else (args.get("old_string") if "old_string" in args else (args.get("old_str") or ""))
            )
            new_text = str(
                args.get("new_text")
                if "new_text" in args
                else (args.get("new_string") if "new_string" in args else (args.get("new_str") or ""))
            )
            if not target.is_file():
                return f"FileNotFoundError: `{rel}` does not exist yet; pass `content` to create it.", True
            cur_src = target.read_text(encoding="utf-8", errors="replace")
            if not old_text or old_text not in cur_src:
                return f"EditError: `old_text` not found verbatim in `{target.name}`. Call `read_file` first.", True
            raw_ra = args.get("replace_all", False)
            replace_all = (
                raw_ra.strip().lower() in ("true", "1", "yes")
                if isinstance(raw_ra, str)
                else bool(raw_ra)
            )
            updated = cur_src.replace(old_text, new_text) if replace_all else cur_src.replace(old_text, new_text, 1)
            target.write_text(updated, encoding="utf-8")
            self.workspace_edited = True
            return f"Applied patch to `{target.name}`. Run `run_tests` to verify.", False

        if parsed.name == "run_tests":
            sol_src = self.read_workspace_solution()
            if not sol_src.strip():
                return "TestError: `solution.py` is empty or missing.", True
            # Strictly public smoke feedback ONLY: NEVER evaluate or leak held-out tests during rollout!
            ws = self._ensure_workspace()
            if self.initial_smoke_src:
                (ws / "smoke_check.py").write_text(self.initial_smoke_src, encoding="utf-8")
            smoke_path = ws / "smoke_check.py"
            if not smoke_path.is_file():
                return "SmokeCheckError: no public smoke checks available.", True
            try:
                proc = run_sandboxed_python(
                    ["smoke_check.py"],
                    workspace_dir=ws,
                    python_bin=self.resources.python_bin,
                    timeout_seconds=min(self.sandbox_timeout, 2.5),
                )
            except subprocess.TimeoutExpired:
                return f"TimeoutExpired: smoke check exceeded {min(self.sandbox_timeout, 2.5):.1f}s.", True
            except OSError as exc:
                return f"SandboxError: {exc}", True
            out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
            had_err = proc.returncode != 0 or "Traceback (most recent call last):" in out
            if not out:
                out = "Public smoke test passed." if not had_err else f"Smoke check exited with code {proc.returncode}."
            return truncate_tool_output(out, 3600), had_err

        return f"ToolCallError: unhandled tool {parsed.name!r}.", True

    def _step_ood_harness_turn(
        self,
        text: str,
        turn_token_ids: list[int],
        *,
        is_final_allowed_turn: bool,
    ) -> TurnStepOutcome:
        assert self.harness is not None
        parsed = parse_harness_action(text, self.harness)
        if parsed.kind == "submit_answer":
            self.submitted_answers.append(parsed.payload)
            self.final_answer_text = parsed.payload
            self.final_answer_token_ids = list(turn_token_ids)
            self.ended_on_tool_call = False
            self.turn_had_error.append(False)
            return TurnStepOutcome(
                done=True,
                is_tool_call=False,
                submitted_answer=parsed.payload,
            )

        if parsed.kind == "invalid":
            self.protocol_errors += 1
            self.had_execution_error = True
        if is_final_allowed_turn:
            self.ended_on_tool_call = True
            self.turn_had_error.append(True)
            return TurnStepOutcome(done=True, is_tool_call=True, had_error=True)

        # A correction can be as small as a changed argument at the end of a long action.
        ood_sig = f"ood_invalid:{text}" if parsed.kind == "invalid" else f"ood:{parsed.kind}:{parsed.payload}"
        if ood_sig == self._last_tool_sig:
            self._repeat_tool_streak += 1
        else:
            self._last_tool_sig = ood_sig
            self._repeat_tool_streak = 1
        if self._repeat_tool_streak >= 3:
            self.ended_on_tool_call = True
            self.had_execution_error = True
            self.turn_had_error.append(True)
            return TurnStepOutcome(done=True, is_tool_call=True, had_error=True)

        if parsed.kind == "invalid":
            self.ended_on_tool_call = True
            self.turn_had_error.append(True)
            return TurnStepOutcome(
                done=False,
                is_tool_call=True,
                observation_text=f"[Protocol Error]\n{parsed.error}",
                had_error=True,
            )

        self.tool_calls_count += 1
        if parsed.kind == "search_docs":
            serp = self.resources.search_knowledge(parsed.payload, top_k=3)
            self.ended_on_tool_call = True
            self.turn_had_error.append(False)
            return TurnStepOutcome(
                done=False,
                is_tool_call=True,
                observation_text=f"[Search Results]\n{serp}",
            )

        # `run_python` with OS path virtualization (`linux_posix` vs `windows_powershell`)
        ws = self._ensure_workspace()
        target_ws_str = "/workspace" if is_bwrap_available(self.resources.python_bin) else str(ws)
        mapped_code, os_err = virtualize_code_for_os(parsed.payload, self.harness, target_ws_str)
        if os_err is not None:
            self.had_execution_error = True
            self.ended_on_tool_call = True
            self.turn_had_error.append(True)
            return TurnStepOutcome(
                done=False,
                is_tool_call=True,
                observation_text=f"[Sandbox Output]\n{os_err}",
                had_error=True,
            )
        job = (self.task.get("verifier_payload") or {}).get("tool_job")
        input_name = "update.json" if self.tool_stage_ready else "input.json"
        if job and not self.tool_input_read:
            out, had_err, self.tool_input_read = run_with_read_check(
                ws / input_name, self._run_python_in_workspace, mapped_code or "",
            )
        else:
            out, had_err = self._run_python_in_workspace(mapped_code or "")
        if job and not had_err:
            if not self.tool_input_read:
                out += f"\nRead {input_name} before submitting a result."
                had_err = True
            elif job["mode"] == "query":
                # Never reveal whether a printed integer is correct. The final
                # submission is scored only after a read and a single output.
                valid = {
                    json.dumps(job["input"]), str(job["input"]),
                    str(job["input"][job["key"]]),
                }
                if out in valid or re.fullmatch(r"[+-]?[0-9]+", out):
                    self.tool_report_ready = True
                elif not self.tool_report_ready:
                    out += "\nPrint input.json, the requested field or the integer result on its own line."
                    had_err = True
            else:
                had_stage = self.tool_stage_ready
                self.tool_stage_ready, self.tool_report_ready, feedback, had_err = advance_tool_job(
                    ws, job, stage_ready=self.tool_stage_ready, answer=self.task["ground_truth"]
                )
                if self.tool_stage_ready and not had_stage:
                    self.tool_input_read = False  # The next stage has its own update.json.
                if feedback:
                    out += "\n" + feedback
        if had_err:
            self.had_execution_error = True
        self.ended_on_tool_call = True
        self.turn_had_error.append(had_err)
        return TurnStepOutcome(
            done=False,
            is_tool_call=True,
            observation_text=f"[Sandbox Output]\n{out}",
            had_error=had_err,
        )

    def close(self) -> None:
        if self.workspace_dir is not None:
            shutil.rmtree(self.workspace_dir, ignore_errors=True)
            self.workspace_dir = None

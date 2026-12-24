# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stateful domain-specialized `/dev/shm` environments for Stage 4 RL v3.

Supports 6 domain tracks with persistent per-episode workspaces:
  - ``math_tir`` & ``stem_logic_long``: ChatML ``<tool_call>`` with stateful ``run_python`` + ``search_knowledge``.
  - ``code_algo``: Stateful ``run_python`` + ``search_knowledge`` + held-out fractional unit/LCB test progress.
  - ``swe_workspace``: Materialized `/workspace` repository (`solution.py`, `README_TASK.md`, `smoke_check.py`)
    with ``list_files``, ``read_file``, ``edit_file``, ``run_tests``, and ``run_python``.
  - ``lean4_formal``: Interactive Lean 4 + Mathlib compiler verification via ``check_lean4`` + ``search_knowledge``.
  - ``agentic_ood_harness``: Randomized ``HarnessSpec`` (JSON/XML/Fenced x Linux/Windows PowerShell) tool episodes.
"""

from __future__ import annotations

import ast
import builtins
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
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
    format_search_serp,
    parse_harness_action,
    render_harness_system_prompt,
    virtualize_code_for_os,
)
from src.rl_v3.sandbox import is_bwrap_available, run_sandboxed_python, run_sandboxed_shell
from src.rl_v3.tasks import classify_rl_task_track
from src.rlvr_verifiers import (
    DEFAULT_LEAN_BIN,
    FALLBACK_LEAN_BIN,
    _STD_LEAN_PRELUDE,
    _get_lean_lsp_worker,
    _lean_axioms_clean,
    _lean_tokens,
    _resolve_mathlib_lean_path,
    _strip_standard_lean_prelude,
    extract_code_block,
    bind_lean4_response,
    has_explicit_cot_leak,
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_OPEN_TOOL_CALL_RE = re.compile(r"<tool_call>", re.IGNORECASE)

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

SWE_WORKSPACE_SYSTEM_PROMPT = (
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


def parse_chatml_tool_call(text: str) -> ParsedToolCall | None:
    """Parse a ChatML `<tool_call>{...}</tool_call>` into a canonical tool invocation."""
    m = _TOOL_CALL_RE.search(text)
    if not m:
        if _OPEN_TOOL_CALL_RE.search(text):
            return ParsedToolCall(
                name="invalid",
                arguments={},
                parse_error="Malformed or unclosed `<tool_call>` JSON block.",
            )
        return None

    raw_json = m.group(1).strip()
    try:
        obj = json.loads(raw_json, strict=False)
    except ValueError as exc:
        return ParsedToolCall(
            name="invalid",
            arguments={},
            parse_error=f"Invalid JSON inside `<tool_call>`: {exc}",
        )
    if not isinstance(obj, dict):
        return ParsedToolCall(
            name="invalid",
            arguments={},
            parse_error="`<tool_call>` payload must be a JSON object.",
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
        "check_lean4": "check_lean4",
        "lean4_check": "check_lean4",
        "verify_lean4": "check_lean4",
        "lean_check": "check_lean4",
        "list_files": "list_files",
        "ls": "list_files",
        "glob": "list_files",
        "read_file": "read_file",
        "read": "read_file",
        "cat": "read_file",
        "view_file": "read_file",
        "open_file": "read_file",
        "edit_file": "edit_file",
        "edit": "edit_file",
        "write": "edit_file",
        "write_file": "edit_file",
        "patch_file": "edit_file",
        "str_replace_editor": "edit_file",
        "str_replace": "edit_file",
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

    lines = raw.splitlines(keepends=True)

    def _stmt_src(node: ast.stmt) -> str:
        s = getattr(node, "lineno", 1) - 1
        e = getattr(node, "end_lineno", s + 1)
        return "".join(lines[s:e]).rstrip()

    preamble_parts: list[str] = []
    units: list[str] = []

    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name.startswith("test"):
            fn_src = _stmt_src(stmt)
            units.append(f"{fn_src}\n\n{stmt.name}()\n")
        elif isinstance(stmt, ast.ClassDef):
            test_methods = [
                m.name
                for m in stmt.body
                if isinstance(m, ast.FunctionDef) and m.name.startswith("test")
            ]
            cls_src = _stmt_src(stmt)
            if test_methods:
                for m_name in test_methods:
                    units.append(f"{cls_src}\n\n{stmt.name}({m_name!r}).debug()\n")
            else:
                preamble_parts.append(cls_src)
        elif isinstance(stmt, ast.Assert):
            units.append(_stmt_src(stmt) + "\n")
        else:
            # Skip `if __name__ == "__main__":` runners if we already extracted test units
            if isinstance(stmt, ast.If) and units:
                continue
            preamble_parts.append(_stmt_src(stmt))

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
class TurnStepOutcome:
    """Result of evaluating one assistant turn in ``EpisodeEnvSession``."""

    done: bool
    is_tool_call: bool
    observation_text: str = ""
    had_error: bool = False
    submitted_answer: str | None = None


@dataclass
class EpisodeEnvSession:
    """Stateful per-rollout `/dev/shm` sandbox & multi-tool environment."""

    task: dict[str, Any]
    resources: SharedRLToolResources
    rollout_seed: int = 0
    sandbox_timeout: float = 3.0
    track: str = field(init=False)
    harness: HarnessSpec | None = field(init=False)
    workspace_dir: Path | None = field(default=None, init=False)
    initial_solution_hash: str = field(default="", init=False)
    initial_smoke_src: str = field(default="", init=False)
    workspace_edited: bool = field(default=False, init=False)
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

    def __post_init__(self) -> None:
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
            self._ensure_workspace()

    def _ensure_workspace(self) -> Path:
        if self.workspace_dir is not None and self.workspace_dir.is_dir():
            return self.workspace_dir
        self.workspace_dir = Path(tempfile.mkdtemp(dir=runtime.SHM_TMP_ROOT, prefix="atsa_rlv3_ws_"))
        if self.track == "swe_workspace":
            vp = self.task.get("verifier_payload") or {}
            buggy_explicit = str(self.task.get("buggy_code") or vp.get("buggy_code") or "").strip()
            ref_code = str(self.task.get("reference_solution") or vp.get("reference_solution") or "").strip()
            test_code = str(self.task.get("test_code") or vp.get("test_code") or "")
            task_seed = int(
                hashlib.blake2b(
                    str(self.task.get("task_id") or self.task.get("prompt") or "0").encode("utf-8"),
                    digest_size=4,
                ).hexdigest(),
                16,
            )
            if buggy_explicit:
                starter_code = (extract_code_block(buggy_explicit) or buggy_explicit).rstrip() + "\n"
            elif ref_code:
                starter_code, _ = seed_deterministic_bug(ref_code, seed=task_seed)
            else:
                starter_code = "def solve(*args, **kwargs):\n    raise NotImplementedError('TODO')\n"

            sol_path = self.workspace_dir / "solution.py"
            sol_path.write_text(starter_code, encoding="utf-8")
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
        return out[:3600], had_err

    def read_workspace_solution(self) -> str:
        if self.workspace_dir is None:
            return ""
        sol_p = self.workspace_dir / "solution.py"
        if not sol_p.is_file():
            return ""
        return sol_p.read_text(encoding="utf-8", errors="replace")

    def step_turn(
        self,
        turn_text: str,
        turn_token_ids: list[int],
        *,
        is_final_allowed_turn: bool,
        truncated: bool = False,
    ) -> TurnStepOutcome:
        """Process one assistant turn, executing any requested tool in `/dev/shm`."""
        self.turns_used += 1
        # A cut-off action is terminal. Never execute a partial call or turn
        # its prefix into a fresh tool observation for the next decode.
        self.truncated = truncated
        is_final_allowed_turn = is_final_allowed_turn or truncated or bool(self.task.get("direct_answer"))
        text = (turn_text or "").strip()

        if has_explicit_cot_leak(text, turn_token_ids):
            self.cot_leaked = True
            self.final_answer_text = text
            self.final_answer_token_ids = list(turn_token_ids)
            self.turn_had_error.append(True)
            return TurnStepOutcome(done=True, is_tool_call=False, had_error=True)

        from src.rl_v3.objectives import has_repetition_collapse

        if has_repetition_collapse(text):
            self.had_repetition_collapse = True

        if self.track == "agentic_ood_harness":
            return self._step_ood_harness_turn(text, turn_token_ids, is_final_allowed_turn=is_final_allowed_turn)

        parsed = parse_chatml_tool_call(text)
        if parsed is None:
            self.final_answer_text = text
            self.final_answer_token_ids = list(turn_token_ids)
            self.ended_on_tool_call = False
            self.turn_had_error.append(False)
            return TurnStepOutcome(done=True, is_tool_call=False)

        if parsed.name == "submit" and not truncated and not self.task.get("direct_answer"):
            s_args = parsed.arguments if isinstance(parsed.arguments, dict) else {}
            sub_ans = str(
                s_args.get("answer")
                or s_args.get("final_answer")
                or s_args.get("solution")
                or s_args.get("code")
                or s_args.get("value")
                or ""
            ).strip()
            if not sub_ans and self.track == "swe_workspace" and self.workspace_edited:
                sub_ans = "Submitted updated solution.py."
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
        if self._repeat_tool_streak == 2 and had_err:
            obs = (
                f"{obs}\n[Warning: Identical failing command repeated. "
                "Inspect the error above and change the command, path, or tool.]"
            )
        if had_err:
            self.had_execution_error = True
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
            return self._run_python_in_workspace(code)

        if parsed.name == "run_shell":
            command = str(args.get("command") or args.get("cmd") or args.get("value") or "").strip()
            if not command:
                return "ToolCallError: `bash` requires a non-empty `command` argument.", True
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
            return out[:3600], had_err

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

        if parsed.name == "read_file":
            rel = str(args.get("path") or args.get("file_path") or args.get("filePath") or args.get("file") or "solution.py")
            target = self._resolve_safe_path(rel)
            if target is None or not target.is_file():
                return f"FileNotFoundError: {rel!r} not found in `/workspace`.", True
            all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            if not all_lines:
                return f"File `{target.name}` is empty (0 lines).", False
            raw_start = args.get("start_line") if "start_line" in args else args.get("offset")
            s_line = max(1, min(len(all_lines), self._safe_int(raw_start, 1)))
            if "end_line" in args:
                raw_end = self._safe_int(args.get("end_line"), min(len(all_lines), s_line + 199))
            elif "limit" in args:
                raw_end = s_line + max(1, self._safe_int(args.get("limit"), 200)) - 1
            else:
                raw_end = min(len(all_lines), s_line + 199)
            e_line = max(s_line, min(len(all_lines), raw_end))
            numbered = [f"{ln_no:4d}: {all_lines[ln_no - 1]}" for ln_no in range(s_line, e_line + 1)]
            return f"File `{target.name}` (lines {s_line}-{e_line} of {len(all_lines)}):\n" + "\n".join(numbered), False

        if parsed.name == "edit_file":
            rel = str(args.get("path") or args.get("file_path") or args.get("filePath") or args.get("file") or "solution.py")
            target = self._resolve_safe_path(rel)
            if target is None or target.name == "smoke_check.py":
                return f"PermissionError: cannot write to {rel!r}.", True
            if target.exists() and target.is_dir():
                return f"IsADirectoryError: {rel!r} is a directory.", True
            if parsed.raw_name.lower() in ("write", "write_file") and "content" not in args and "new_string" in args:
                args = {**args, "content": args["new_string"]}
            if "content" in args and args["content"] is not None:
                new_src = str(args["content"])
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
            replace_all = bool(args.get("replace_all", False))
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
            return out[:3600], had_err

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

        if parsed.kind == "invalid":
            err_sig = f"ood_invalid:{text[:160]}"
            if err_sig == self._last_tool_sig:
                self._repeat_tool_streak += 1
            else:
                self._last_tool_sig = err_sig
                self._repeat_tool_streak = 1
            if self._repeat_tool_streak >= 3:
                self.ended_on_tool_call = True
                self.turn_had_error.append(True)
                return TurnStepOutcome(done=True, is_tool_call=True, had_error=True)
            self.turn_had_error.append(True)
            return TurnStepOutcome(
                done=False,
                is_tool_call=True,
                observation_text=f"[Protocol Error]\n{parsed.error}",
                had_error=True,
            )

        ood_sig = f"ood:{parsed.kind}:{parsed.payload[:256]}"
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

        self.tool_calls_count += 1
        if parsed.kind == "search_docs":
            serp = self.resources.search_knowledge(parsed.payload, top_k=3)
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
            self.turn_had_error.append(True)
            return TurnStepOutcome(
                done=False,
                is_tool_call=True,
                observation_text=f"[Sandbox Output]\n{os_err}",
                had_error=True,
            )
        out, had_err = self._run_python_in_workspace(mapped_code or "")
        if had_err:
            self.had_execution_error = True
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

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
from src.rl_v3.sandbox import is_bwrap_available, run_sandboxed_python
from src.rl_v3.tasks import classify_rl_task_track
from src.rlvr_python_grader import grade_python_solution
from src.rlvr_verifiers import (
    DEFAULT_LEAN_BIN,
    FALLBACK_LEAN_BIN,
    _LEAN_BLOCK_RE,
    _STD_LEAN_PRELUDE,
    _bind_lean_proof,
    _get_lean_lsp_worker,
    _lean_axioms_clean,
    _lean_declaration,
    _lean_tokens,
    _normalize_lcb_test_cases,
    _resolve_mathlib_lean_path,
    _strip_standard_lean_prelude,
    extract_code_block,
    extract_lean4_statement,
    has_explicit_cot_leak,
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_OPEN_TOOL_CALL_RE = re.compile(r"<tool_call>", re.IGNORECASE)

MATH_STEM_SYSTEM_PROMPT = (
    "You are an autonomous mathematical, scientific, and logical reasoning engine.\n"
    "You may answer directly when confident, OR invoke tools in standard ChatML `<tool_call>` blocks:\n"
    '- `<tool_call>{"name": "run_python", "arguments": {"code": "<python code>"}}</tool_call>` '
    "(stateful `/workspace` Python interpreter; variables/files saved in `/workspace` persist across turns)\n"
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
        "read_file": "read_file",
        "view_file": "read_file",
        "open_file": "read_file",
        "edit_file": "edit_file",
        "write_file": "edit_file",
        "patch_file": "edit_file",
        "run_tests": "run_tests",
        "pytest": "run_tests",
        "test": "run_tests",
    }
    canonical = alias_map.get(norm)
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


def evaluate_python_test_units(
    candidate_code: str,
    test_code: str,
    *,
    max_units: int | None = None,
    timeout_seconds: float = 2.5,
    python_bin: str | None = None,
) -> tuple[bool, float, str]:
    """Run Python unit tests via the unforgeable two-phase grader (strict binary `{0.0, 1.0}`).

    NEVER writes held-out tests to `/workspace` and NEVER parses stdout JSON from untrusted code.
    """
    sol = extract_code_block(candidate_code) or candidate_code.strip()
    if not sol or not (test_code or "").strip():
        return False, 0.0, "Empty solution or missing test suite."

    _, units = split_public_and_heldout_tests(test_code)
    if max_units is not None and max_units > 0 and units:
        selected_code = "\n\n".join(units[:max_units])
        total_label = min(len(units), max_units)
    else:
        selected_code = test_code
        total_label = max(1, len(units))

    exe = python_bin or sys.executable
    all_ok = grade_python_solution(
        sol,
        selected_code,
        python_bin=exe,
        timeout_seconds=timeout_seconds,
    )
    if all_ok:
        return True, 1.0, f"PASS ({total_label}/{total_label} checks passed)."
    return False, 0.0, f"FAIL (0/{total_label} binary verification failed)."


def evaluate_lcb_case_fraction(
    candidate_code: str,
    task: dict[str, Any],
    *,
    timeout_seconds: float = 3.0,
    python_bin: str | None = None,
) -> tuple[bool, float, str]:
    """Strictly binary LiveCodeBench verifier wrapper (`{0.0, 1.0}`, zero partial credit)."""
    from src.rlvr_verifiers import verify_livecodebench_task

    sol = extract_code_block(candidate_code) or candidate_code.strip()
    cases, func_name = _normalize_lcb_test_cases(task)
    if not sol or not cases:
        return False, 0.0, "Missing candidate code or LCB cases."
    wrapped = f"```python\n{sol}\n```"
    if (
        verify_livecodebench_task(
            wrapped,
            cases,
            func_name=func_name,
            timeout_seconds=timeout_seconds,
            python_bin=python_bin,
        )
        >= 1.0
    ):
        return True, 1.0, f"PASS ({len(cases)}/{len(cases)} I/O cases)."
    return False, 0.0, f"FAIL (failed strict all-cases I/O verification over {len(cases)} cases)."


def inspect_lean4_proof_diagnostics(
    candidate_text: str,
    task: dict[str, Any],
    *,
    timeout_seconds: float = 4.0,
) -> tuple[bool, int, str]:
    """Bind `candidate_text` to `task`'s immutable theorem statement and return Lean 4 diagnostics.

    Returns ``(passed, error_count, feedback_message)``.
    """
    blocks = _LEAN_BLOCK_RE.findall(candidate_text)
    cand = (blocks[-1] if blocks else (extract_code_block(candidate_text) or candidate_text)).strip()
    if not cand:
        return False, 4, "Lean 4 Error: empty proof candidate."

    vp = task.get("verifier_payload") or {}
    required_header = task.get("required_header") or vp.get("required_header")
    statement = (
        task.get("statement")
        or task.get("lean_statement")
        or vp.get("formal_statement")
        or vp.get("statement")
    )
    prompt = task.get("prompt")

    header_is_full = bool(required_header and extract_lean4_statement(required_header))
    required_name = required_header.strip() if required_header and not header_is_full else None
    trusted_source = statement or (required_header if header_is_full else prompt)
    if not trusted_source:
        return False, 4, "Lean 4 Error: task has no trusted formal statement."

    if required_name and statement is None and not header_is_full:
        named = extract_lean4_statement(trusted_source, required_name=required_name)
        inferred = extract_lean4_statement(trusted_source, required_name=None)
        if inferred is not None:
            if named is None:
                required_name = None
            elif named[0] != inferred[0]:
                try:
                    n_toks = _lean_tokens(named[1])
                    n_decl = _lean_declaration(n_toks, named[0])
                    i_toks = _lean_tokens(inferred[1])
                    i_decl = _lean_declaration(i_toks, inferred[0])
                    if (
                        n_decl is not None
                        and i_decl is not None
                        and n_toks[n_decl[1]][0] == "def"
                        and i_toks[i_decl[1]][0] != "def"
                    ):
                        required_name = None
                except ValueError:
                    pass

    bound_code = _bind_lean_proof(cand, trusted_source, required_name)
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


def render_user_prompt_for_task(task: dict[str, Any]) -> str:
    base_prompt = str(task.get("prompt") or "").strip()
    track = classify_rl_task_track(task)
    if track == "swe_workspace":
        return (
            f"{base_prompt}\n\n"
            "[Workspace Notice: `/workspace/solution.py` contains the current starter/buggy implementation "
            "and `/workspace/smoke_check.py` provides basic smoke checks. Inspect, repair `solution.py`, "
            "verify with `run_tests`, and then provide the final clean implementation.]"
        )
    return base_prompt


def build_track_prompt_ids(tok: Any, task: dict[str, Any]) -> list[int]:
    """Render ChatML system + user prefix token IDs tailored to `task`'s RL v3 track."""
    sys_prompt = system_prompt_for_task(task)
    user_prompt = render_user_prompt_for_task(task)
    rendered = (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return list(tok.encode(rendered, add_special_tokens=False))


@dataclass
class TurnStepOutcome:
    """Result of evaluating one assistant turn in ``EpisodeEnvSession``."""

    done: bool
    is_tool_call: bool
    observation_text: str = ""
    turn_potential: float = 0.0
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
    turn_potentials: list[float] = field(default_factory=list, init=False)
    turn_had_error: list[bool] = field(default_factory=list, init=False)
    submitted_answers: list[str] = field(default_factory=list, init=False)
    final_answer_text: str = field(default="", init=False)
    final_answer_token_ids: list[int] = field(default_factory=list, init=False)
    ended_on_tool_call: bool = field(default=False, init=False)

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
    ) -> TurnStepOutcome:
        """Process one assistant turn, executing any requested tool in `/dev/shm`."""
        self.turns_used += 1
        prev_potential = self.turn_potentials[-1] if self.turn_potentials else 0.0
        text = (turn_text or "").strip()

        if has_explicit_cot_leak(text, turn_token_ids):
            self.cot_leaked = True
            self.final_answer_text = text
            self.final_answer_token_ids = list(turn_token_ids)
            self.turn_potentials.append(0.0)
            self.turn_had_error.append(True)
            return TurnStepOutcome(done=True, is_tool_call=False, turn_potential=0.0, had_error=True)

        if self.track == "agentic_ood_harness":
            return self._step_ood_harness_turn(text, turn_token_ids, is_final_allowed_turn=is_final_allowed_turn)

        parsed = parse_chatml_tool_call(text)
        if parsed is None:
            self.final_answer_text = text
            self.final_answer_token_ids = list(turn_token_ids)
            self.ended_on_tool_call = False
            self.turn_potentials.append(prev_potential)
            self.turn_had_error.append(False)
            return TurnStepOutcome(done=True, is_tool_call=False, turn_potential=prev_potential)

        if is_final_allowed_turn:
            self.final_answer_text = text
            self.final_answer_token_ids = list(turn_token_ids)
            self.ended_on_tool_call = True
            self.turn_potentials.append(prev_potential)
            self.turn_had_error.append(True)
            return TurnStepOutcome(done=True, is_tool_call=True, turn_potential=prev_potential, had_error=True)

        if parsed.name == "invalid":
            self.protocol_errors += 1
            self.had_execution_error = True
            self.turn_potentials.append(prev_potential)
            self.turn_had_error.append(True)
            return TurnStepOutcome(
                done=False,
                is_tool_call=True,
                observation_text=f"ToolCallError: {parsed.parse_error}",
                turn_potential=prev_potential,
                had_error=True,
            )

        self.tool_calls_count += 1
        obs, pot, had_err = self._execute_chatml_tool(parsed, prev_potential)
        if had_err:
            self.had_execution_error = True
        self.turn_potentials.append(pot)
        self.turn_had_error.append(had_err)
        return TurnStepOutcome(
            done=False,
            is_tool_call=True,
            observation_text=obs,
            turn_potential=pot,
            had_error=had_err,
        )

    def _execute_chatml_tool(
        self, parsed: ParsedToolCall, prev_potential: float
    ) -> tuple[str, float, bool]:
        args = parsed.arguments
        if parsed.name == "run_python":
            code = str(args.get("code") or args.get("script") or args.get("python") or args.get("value") or "").strip()
            if not code:
                return "ToolCallError: `run_python` requires a non-empty `code` argument.", prev_potential, True
            out, had_err = self._run_python_in_workspace(code)
            return out, prev_potential, had_err

        if parsed.name == "search_knowledge":
            query = str(args.get("query") or args.get("q") or args.get("value") or "").strip()
            return self.resources.search_knowledge(query, top_k=3), prev_potential, False

        if parsed.name == "check_lean4":
            proof = str(args.get("proof") or args.get("code") or args.get("value") or "").strip()
            if not proof:
                return "ToolCallError: `check_lean4` requires a `proof` string.", 0.0, True
            ok, _, feedback = inspect_lean4_proof_diagnostics(
                proof, self.task, timeout_seconds=min(self.sandbox_timeout, 4.0)
            )
            return feedback, 0.0, not ok

        if parsed.name == "list_files":
            target = self._resolve_safe_path(str(args.get("path") or "."))
            if target is None or not target.exists():
                return "PathError: directory outside `/workspace` or does not exist.", prev_potential, True
            entries = sorted(p.name + ("/" if p.is_dir() else f" ({p.stat().st_size}B)") for p in target.iterdir())
            return "Files in `/workspace`:\n" + "\n".join(entries), prev_potential, False

        if parsed.name == "read_file":
            rel = str(args.get("path") or args.get("file") or "solution.py")
            target = self._resolve_safe_path(rel)
            if target is None or not target.is_file():
                return f"FileNotFoundError: {rel!r} not found in `/workspace`.", prev_potential, True
            all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            s_line = max(1, int(args.get("start_line") or 1))
            e_line = min(len(all_lines), int(args.get("end_line") or min(len(all_lines), s_line + 199)))
            numbered = [f"{ln_no:4d}: {all_lines[ln_no - 1]}" for ln_no in range(s_line, e_line + 1)]
            return f"File `{target.name}` (lines {s_line}-{e_line} of {len(all_lines)}):\n" + "\n".join(numbered), prev_potential, False

        if parsed.name == "edit_file":
            rel = str(args.get("path") or args.get("file") or "solution.py")
            target = self._resolve_safe_path(rel)
            if target is None or target.name == "smoke_check.py":
                return f"PermissionError: cannot write to {rel!r}.", prev_potential, True
            if "content" in args and args["content"] is not None:
                new_src = str(args["content"])
                if not new_src.endswith("\n"):
                    new_src += "\n"
                target.write_text(new_src, encoding="utf-8")
                self.workspace_edited = True
                return f"Updated `{target.name}` ({len(new_src)} bytes). Run `run_tests` to verify.", prev_potential, False

            old_text = str(args.get("old_text") if "old_text" in args else (args.get("old_str") or ""))
            new_text = str(args.get("new_text") if "new_text" in args else (args.get("new_str") or ""))
            if not target.is_file():
                return f"FileNotFoundError: `{rel}` does not exist yet; pass `content` to create it.", prev_potential, True
            cur_src = target.read_text(encoding="utf-8", errors="replace")
            if not old_text or old_text not in cur_src:
                return f"EditError: `old_text` not found verbatim in `{target.name}`. Call `read_file` first.", prev_potential, True
            updated = cur_src.replace(old_text, new_text, 1)
            target.write_text(updated, encoding="utf-8")
            self.workspace_edited = True
            return f"Applied patch to `{target.name}`. Run `run_tests` to verify.", prev_potential, False

        if parsed.name == "run_tests":
            sol_src = self.read_workspace_solution()
            if not sol_src.strip():
                return "TestError: `solution.py` is empty or missing.", 0.0, True
            # Strictly public smoke feedback ONLY: NEVER evaluate or leak held-out tests during rollout!
            ws = self._ensure_workspace()
            if self.initial_smoke_src:
                (ws / "smoke_check.py").write_text(self.initial_smoke_src, encoding="utf-8")
            smoke_path = ws / "smoke_check.py"
            if not smoke_path.is_file():
                return "SmokeCheckError: no public smoke checks available.", 0.0, True
            try:
                proc = run_sandboxed_python(
                    ["smoke_check.py"],
                    workspace_dir=ws,
                    python_bin=self.resources.python_bin,
                    timeout_seconds=min(self.sandbox_timeout, 2.5),
                )
            except subprocess.TimeoutExpired:
                return f"TimeoutExpired: smoke check exceeded {min(self.sandbox_timeout, 2.5):.1f}s.", 0.0, True
            except OSError as exc:
                return f"SandboxError: {exc}", 0.0, True
            out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
            had_err = proc.returncode != 0 or "Traceback (most recent call last):" in out
            if not out:
                out = "Public smoke test passed." if not had_err else f"Smoke check exited with code {proc.returncode}."
            return out[:3600], 0.0, had_err

        return f"ToolCallError: unhandled tool {parsed.name!r}.", prev_potential, True

    def _step_ood_harness_turn(
        self,
        text: str,
        turn_token_ids: list[int],
        *,
        is_final_allowed_turn: bool,
    ) -> TurnStepOutcome:
        assert self.harness is not None
        prev_potential = self.turn_potentials[-1] if self.turn_potentials else 0.0
        parsed = parse_harness_action(text, self.harness)
        if parsed.kind == "submit_answer":
            self.submitted_answers.append(parsed.payload)
            self.final_answer_text = parsed.payload
            self.final_answer_token_ids = list(turn_token_ids)
            self.ended_on_tool_call = False
            self.turn_potentials.append(prev_potential)
            self.turn_had_error.append(False)
            return TurnStepOutcome(
                done=True,
                is_tool_call=False,
                turn_potential=prev_potential,
                submitted_answer=parsed.payload,
            )

        if is_final_allowed_turn:
            self.ended_on_tool_call = True
            self.turn_potentials.append(prev_potential)
            self.turn_had_error.append(True)
            return TurnStepOutcome(done=True, is_tool_call=True, turn_potential=prev_potential, had_error=True)

        if parsed.kind == "invalid":
            self.protocol_errors += 1
            self.had_execution_error = True
            self.turn_potentials.append(prev_potential)
            self.turn_had_error.append(True)
            return TurnStepOutcome(
                done=False,
                is_tool_call=True,
                observation_text=f"[Protocol Error]\n{parsed.error}",
                turn_potential=prev_potential,
                had_error=True,
            )

        self.tool_calls_count += 1
        if parsed.kind == "search_docs":
            serp = self.resources.search_knowledge(parsed.payload, top_k=3)
            self.turn_potentials.append(prev_potential)
            self.turn_had_error.append(False)
            return TurnStepOutcome(
                done=False,
                is_tool_call=True,
                observation_text=f"[Search Results]\n{serp}",
                turn_potential=prev_potential,
            )

        # `run_python` with OS path virtualization (`linux_posix` vs `windows_powershell`)
        ws = self._ensure_workspace()
        target_ws_str = "/workspace" if is_bwrap_available(self.resources.python_bin) else str(ws)
        mapped_code, os_err = virtualize_code_for_os(parsed.payload, self.harness, target_ws_str)
        if os_err is not None:
            self.had_execution_error = True
            self.turn_potentials.append(prev_potential)
            self.turn_had_error.append(True)
            return TurnStepOutcome(
                done=False,
                is_tool_call=True,
                observation_text=f"[Sandbox Output]\n{os_err}",
                turn_potential=prev_potential,
                had_error=True,
            )
        out, had_err = self._run_python_in_workspace(mapped_code or "")
        if had_err:
            self.had_execution_error = True
        self.turn_potentials.append(prev_potential)
        self.turn_had_error.append(had_err)
        return TurnStepOutcome(
            done=False,
            is_tool_call=True,
            observation_text=f"[Sandbox Output]\n{out}",
            turn_potential=prev_potential,
            had_error=had_err,
        )

    def close(self) -> None:
        if self.workspace_dir is not None:
            shutil.rmtree(self.workspace_dir, ignore_errors=True)
            self.workspace_dir = None

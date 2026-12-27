# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Deterministic zero-reward-hacking verifiers for Phase 4 Latent-CoT RLVR.

Supported domains (`R in [0.0, 1.0]`):
  1. `math` / `numeric`: `\boxed{...}` extraction + numeric tolerance + bounded SymPy equivalence.
  2. `mcq` / `short_qa` (ChartQA / TabMWP / AI2D / VQA): normalized exact/relaxed numeric & option match.
  3. `bbox` (visual grounding): `<|box_start|>(x1,y1),(x2,y2)<|box_end|>` IoU against gold box (`>= 0.5`).
  4. `code_test` (Python / SWE functions): sandboxed subprocess unit-test execution with hard timeout.
  5. `lean4` (formal proofs): zero `sorry`/`admit` check + direct `lean` kernel typecheck subprocess.
"""

from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

from src import runtime_config as runtime
from src.rlvr_python_grader import grade_python_solution

THINK_START_TOKEN_ID = 248068
THINK_END_TOKEN_ID = 248069
_LEAN_RAW_START = re.compile(r'r(#*)"')
_LEAN_CHAR = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)|[^\\'\n])'")


def _lean_tokens(code: str) -> list[tuple[str, int, int]]:
    """Lex significant tokens without modifying Lean symbols or literal contents.

    This is not a Lean parser. Nested comments, escaped/raw strings, character
    literals and quoted identifiers must be opaque to declaration/keyword checks.
    The Lean parser/kernel still checks the reconstructed proof term.
    """
    tokens: list[tuple[str, int, int]] = []
    i, size = 0, len(code)
    while i < size:
        start = i
        if code[i].isspace():
            i += 1
            continue
        if code.startswith("--", i):
            newline = code.find("\n", i + 2)
            i = size if newline < 0 else newline + 1
            continue
        if code.startswith("/-", i):
            depth, i = 1, i + 2
            while i < size and depth:
                if code.startswith("/-", i):
                    depth, i = depth + 1, i + 2
                elif code.startswith("-/", i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
            if depth:
                raise ValueError("unterminated Lean comment")
            continue
        raw = _LEAN_RAW_START.match(code, i)
        if raw:
            terminator = '"' + raw.group(1)
            end = code.find(terminator, raw.end())
            if end < 0:
                raise ValueError("unterminated raw Lean string")
            i = end + len(terminator)
        elif code[i] == '"':
            i += 1
            while i < size:
                if code[i] == "\\":
                    i += 2
                elif code[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            else:
                raise ValueError("unterminated Lean string")
        elif code[i] == "«":
            end = code.find("»", i + 1)
            if end < 0:
                raise ValueError("unterminated quoted Lean identifier")
            i = end + 1
        else:
            char = _LEAN_CHAR.match(code, i)
            if char:
                i = char.end()
            elif code[i].isalnum() or code[i] == "_":
                i += 1
                while i < size and (code[i].isalnum() or code[i] in "_'"):
                    i += 1
            elif code.startswith(":=", i):
                i += 2
            else:
                i += 1
        tokens.append((code[start:i], start, i))
    return tokens


def has_lean_sorry_or_admit(code_or_text: str) -> bool:
    """Reject incomplete terms outside comments/literals, including `sorryAx`."""
    try:
        return any(t.strip("«»") in {"sorry", "admit", "sorryAx"} for t, _, _ in _lean_tokens(code_or_text))
    except ValueError:
        return True


def _lean_declarations(
    tokens: list[tuple[str, int, int]], required_name: str | None = None,
) -> list[tuple[str, int, int]]:
    """Collect declaration headers, respecting multiline/default binders."""
    depth = 0
    declarations: list[tuple[str, int, int]] = []
    for pos, (word, _, _) in enumerate(tokens):
        if word in ("(", "[", "{"):
            depth += 1
        elif word in (")", "]", "}"):
            depth -= 1
        if depth != 0 or word not in {"theorem", "lemma", "example", "def"}:
            continue
        idx = pos + 1
        name = ""
        if word != "example" and idx < len(tokens):
            name = tokens[idx][0]
            idx += 1
            while idx + 1 < len(tokens) and tokens[idx][0] == "." and tokens[idx + 1][0] != "{":
                name += "." + tokens[idx + 1][0]
                idx += 2
        if required_name is not None and name != required_name:
            continue
        nesting, has_type, let_pending = 0, False, 0
        while idx < len(tokens):
            val = tokens[idx][0]
            if val in ("(", "[", "{"):
                nesting += 1
            elif val in (")", "]", "}"):
                nesting -= 1
            elif nesting == 0:
                if val == ":":
                    has_type = True
                elif has_type and val in {"let", "have", "letI", "haveI"}:
                    let_pending += 1
                elif val == ":=":
                    if let_pending > 0:
                        let_pending -= 1
                    else:
                        break
                elif val in {"theorem", "lemma", "example", "def", "where"}:
                    break
            idx += 1
        if has_type and (idx == len(tokens) or tokens[idx][0] == ":="):
            declarations.append((name, pos, idx))
    return declarations


def _lean_declaration(
    tokens: list[tuple[str, int, int]], required_name: str | None = None,
) -> tuple[str, int, int] | None:
    declarations = _lean_declarations(tokens, required_name)
    if not declarations:
        return None
    # A Verina prefix contains definitions followed by its specification theorem.
    theorems = [d for d in declarations if tokens[d[1]][0] != "def"]
    return (theorems or declarations)[-1]


def extract_lean4_statement(source: str, *, required_name: str | None = None) -> tuple[str, str] | None:
    """Extract the TRUSTED context + entire target header through `:=`.

    `source` must come from the task, never from its submitted answer. A bare
    theorem name is intentionally insufficient. Proofs/default binder values may
    span arbitrarily many lines; no line-based theorem regex is used.
    """
    blocks = _LEAN_BLOCK_RE.findall(source)
    code = (blocks[-1] if blocks else source).strip()
    try:
        tokens = _lean_tokens(code)
        declaration = _lean_declaration(tokens, required_name)
    except ValueError:
        return None
    if declaration is None:
        return None
    name, _, assign = declaration
    header = code[:tokens[assign][2]] if assign < len(tokens) else code + " :="
    return name, header


_LEAN_UNTRUSTED_COMMANDS = {
    "sorry",
    "admit",
    "sorryAx",
    "axiom",
    "constant",
    "unsafe",
    "implemented_by",
    "extern",
    "native_decide",
    "ofReduceBool",
    "trustCompiler",
    "lcProof",
    "lcErased",
    "skipKernelTC",
    "elab",
    "elab_rules",
    "macro",
    "macro_rules",
    "syntax",
    "declare_syntax_cat",
    "notation",
    "initialize",
    "builtin_initialize",
    "run_tac",
    "run_elab",
    "run_cmd",
    "run_meta",
}

_ALLOWED_LEAN_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
_LEAN_NO_AXIOMS_RE = re.compile(r"'[^']+'\s+does\s+not\s+depend\s+on\s+any\s+axioms")
_LEAN_DEPENDS_AXIOMS_RE = re.compile(r"'[^']+'\s+depends\s+on\s+axioms:\s*\[([^\]]*)\]")


def _lean_axioms_clean(output_text: str, *, require_axiom_report: bool = False) -> bool:
    """Verify Lean 4 kernel output contains zero `sorry` warnings and only standard axioms."""
    if "uses 'sorry'" in output_text or "uses `sorry`" in output_text:
        return False
    saw_report = bool(_LEAN_NO_AXIOMS_RE.search(output_text))
    for match in _LEAN_DEPENDS_AXIOMS_RE.finditer(output_text):
        saw_report = True
        axioms = [ax.strip() for ax in match.group(1).split(",") if ax.strip()]
        if any(ax not in _ALLOWED_LEAN_AXIOMS for ax in axioms):
            return False
    if require_axiom_report and not saw_report:
        return False
    return True


def _lean_scopes(prefix: str) -> list[tuple[str, str]]:
    """Track the open namespaces and sections surrounding a proof."""
    tokens = _lean_tokens(prefix)
    stack: list[tuple[str, str]] = []
    depth = 0
    for idx, (word, _, end) in enumerate(tokens):
        if word in ("(", "[", "{"):
            depth += 1
        elif word in (")", "]", "}"):
            depth -= 1
        if depth or word not in {"namespace", "section", "end"}:
            continue
        if word == "end":
            if stack:
                stack.pop()
            continue
        line_end = prefix.find("\n", end)
        line_end = len(prefix) if line_end < 0 else line_end
        stop = idx + 1
        while stop < len(tokens) and tokens[stop][1] < line_end:
            stop += 1
        stack.append((word, "".join(t[0] for t in tokens[idx + 1:stop])))
    return stack


def _lean_namespace_closers(prefix: str) -> str:
    """Close trusted namespace/section commands after the transplanted term."""
    return "\n".join(f"end {name}".rstrip() for _, name in reversed(_lean_scopes(prefix)))


def resolve_lean4_target(task: dict[str, Any]) -> tuple[str, str] | None:
    """Resolve a single provable target using only the trusted task fields."""
    vp = task.get("verifier_payload") or {}
    prompt = task.get("prompt")
    statement = task.get("statement") or task.get("lean_statement") or vp.get("formal_statement") or vp.get("statement")
    required = task.get("required_header") or vp.get("required_header")
    full_header = extract_lean4_statement(required) if required else None
    source = statement or (required if full_header else prompt)
    expected = full_header[0] if full_header else (required or "").strip()
    legacy = not full_header and (not statement or statement == prompt)
    names = vp.get("theorem_names")
    if vp.get("definition_names") or (names is not None and (not isinstance(names, list) or len(names) != 1)):
        return None
    if "signature_with_by" in vp:
        # The title can point at an earlier declaration in the same file.
        signature = vp["signature_with_by"]
        if not signature or not vp.get("declaration"):
            return None
        prefix = vp.get("context_prefix") or ""
        if "-- [Preceding local context]" in prefix:
            # This export splices an arbitrary file tail into the prefix.
            return None
        source = f"{prefix.rstrip()}\n\n{signature.strip()}\n  sorry".strip()
        if prompt and not prompt.strip().endswith(f"```lean4\n{source}\n```"):
            return None
        if statement and statement != source:
            return None
        legacy = False
    elif source:
        blocks = _LEAN_BLOCK_RE.findall(source)
        if len(blocks) > 1:
            return None
        source = (blocks[0] if blocks else source).strip()
    if not source:
        return None
    try:
        tokens = _lean_tokens(source)
        declarations = _lean_declarations(tokens)
        if not declarations:
            return None
        name, start, assign = declarations[-1]
        if tokens[start][0] == "def" or (vp.get("declaration") and vp["declaration"] != name):
            return None
        if any(t.strip("«»") in _LEAN_UNTRUSTED_COMMANDS for t, _, _ in tokens[:assign]):
            return None
        tail = [t for t, _, _ in tokens[assign + 1:]]
        if tail and tail[0] == "by":
            tail = tail[1:]
        hole = bool(tail and tail[0] == "sorry")
        if hole:
            tail = tail[1:]
        if tail:
            closers = _lean_namespace_closers(source[:tokens[start][1]])
            if tail != [t for t, _, _ in _lean_tokens(closers)]:
                return None
        if expected and name != expected:
            # Old prompts duplicated in statement may label a helper def or
            # include a binder in the name. Only one theorem with one hole
            # unambiguously identifies the goal in such data.
            goals = [pos for _, pos, _ in declarations if tokens[pos][0] != "def"]
            if not (legacy and hole and len(goals) == 1 and tokens[start][0] in {"theorem", "lemma"}):
                return None
        if names:
            scopes = _lean_scopes(source[:tokens[start][1]])
            path = [scope for kind, scope in scopes if kind == "namespace"]
            if names[0] != ".".join([*path, name]):
                return None
        header = source[:tokens[assign][2]] if assign < len(tokens) else source + " :="
        if full_header and header != full_header[1]:
            return None
        return name, header
    except ValueError:
        return None


def bind_lean4_response(response: str, task: dict[str, Any]) -> str | None:
    """Use the same trusted target for tool diagnostics and the final reward."""
    target = resolve_lean4_target(task)
    if target is None or has_explicit_cot_leak(response):
        return None
    name, header = target
    # Source files may contain fenced examples inside Lean doc comments.
    # A response that starts with the trusted source is already raw Lean.
    candidate = response.strip()
    if candidate.startswith(("```lean4\n" + header, "```lean\n" + header)) and candidate.endswith("\n```"):
        candidate = candidate.split("\n", 1)[1][:-4].strip()
    elif not candidate.startswith(header):
        blocks = _LEAN_BLOCK_RE.findall(candidate)
        candidate = (blocks[-1] if blocks else extract_code_block(candidate)).strip()
    return _bind_lean_proof(candidate, header, name)


def _bind_lean_proof(code: str, header: str, name: str) -> str | None:
    """Keep the trusted context/type and embed ONLY the candidate's proof term."""
    try:
        trusted, candidate = _lean_tokens(header), _lean_tokens(code)
        if any(t.strip("«»") in _LEAN_UNTRUSTED_COMMANDS for t, _, _ in trusted + candidate):
            return None
        target = _lean_declaration(trusted, name)
        submitted = _lean_declaration(candidate, name)
        if target is None or submitted is None:
            return None
        _, t_start, t_assign = target
        _, c_start, c_assign = submitted
        if t_assign != len(trusted) - 1 or c_assign == len(candidate):
            return None
        if [t[0] for t in trusted[t_start:t_assign]] != [t[0] for t in candidate[c_start:c_assign]]:
            return None
        # Standard Mathlib imports/options may be omitted/repeated by answers;
        # definitions and all nonstandard context must remain identical.
        t_context = _strip_standard_lean_prelude(header[:trusted[t_start][1]], for_context=True)[0]
        c_context = _strip_standard_lean_prelude(code[:candidate[c_start][1]], for_context=True)[0]
        if [t[0] for t in _lean_tokens(t_context)] != [t[0] for t in _lean_tokens(c_context)]:
            return None
        proof = code[candidate[c_assign][2]:].strip()
        suffix = _lean_namespace_closers(header[:trusted[t_start][1]])
        proof_tokens = _lean_tokens(proof)
        closing = _lean_tokens(suffix)
        if closing and [t[0] for t in proof_tokens[-len(closing):]] == [t[0] for t in closing]:
            proof = proof[:proof_tokens[-len(closing)][1]].rstrip()
            proof_tokens = _lean_tokens(proof)
        if not proof_tokens:
            return None
        # Parenthesizing a balanced term prevents escaping into new commands.
        # Comments/literals are opaque, so e.g. a string containing ')' is fine.
        stack: list[str] = []
        pairs = {")": "(", "]": "[", "}": "{"}
        forbidden_proof_words = {
            "theorem",
            "lemma",
            "example",
            "def",
            "opaque",
            "partial",
            "import",
            "namespace",
            "section",
            "end",
            "set_option",
            "attribute",
            "axiom",
            "unsafe",
            "extern",
            "implemented_by",
            "native_decide",
        }
        for idx, (word, _, _) in enumerate(proof_tokens):
            if word in ("(", "[", "{"):
                stack.append(word)
            elif word in pairs:
                if not stack or stack.pop() != pairs[word]:
                    return None
            if word.strip("«»") in forbidden_proof_words:
                return None
            if word == "#":
                return None
        if stack:
            return None
    except ValueError:
        return None
    indented = "\n".join("    " + line for line in proof.splitlines())
    axiom_check = f"\n#print axioms {name}" if name else ""
    return f"{header}\n  (\n{indented}\n  ){axiom_check}\n{suffix}\n"

_EXPLICIT_THINK_TAG_RE = re.compile(r"</?(?:think|thought|reasoning)\b", re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py|lean4?|lean)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_LEAN_BLOCK_RE = re.compile(r"```(?:lean4?|lean)\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_BOX_TAG_RE = re.compile(r"<\|box_start\|>\s*(.*?)\s*<\|box_end\|>", re.DOTALL)
_FLOAT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_MCQ_EXPLICIT_RE = re.compile(
    r"\b(?:final\s+)?(?:answer|option|choice)\s*(?:is|:)\s*\(?([A-J])\)?(?=\s|$|[.,:;!?)])",
    re.IGNORECASE,
)
_MCQ_PREFIX_RE = re.compile(r"^\s*(?:\(([A-J])\)|([A-J])[.):])(?=\s|$)", re.IGNORECASE)
_SOLUTION_TAG_RE = re.compile(r"<solution>\s*(.*?)\s*</solution>", re.IGNORECASE | re.DOTALL)
_BOLD_SPAN_RE = re.compile(r"\*\*([^*]+)\*\*")

DEFAULT_LEAN_BIN = runtime.LEAN_BIN
FALLBACK_LEAN_BIN = runtime.FALLBACK_LEAN_BIN
DEFAULT_MATHLIB_DIR = runtime.MATHLIB_DIR
_CACHED_LEAN_PATH: str | None = None

_MATH_WORKER = Path(__file__).with_name("rlvr_math_worker.py").resolve()


def has_explicit_cot_leak(text: str, token_ids: list[int] | tuple[int, ...] | None = None) -> bool:
    """Return True if explicit `<think>`/`</think>` tokens or tags leak into rollout output."""
    if token_ids is not None and (
        THINK_START_TOKEN_ID in token_ids or THINK_END_TOKEN_ID in token_ids
    ):
        return True
    return bool(_EXPLICIT_THINK_TAG_RE.search(text))


def extract_all_boxed(text: str) -> list[str]:
    """Extract all balanced `\\boxed{...}` and `\\fbox{...}` contents in order."""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        i1 = text.find("\\boxed{", pos)
        i2 = text.find("\\fbox{", pos)
        if i1 < 0 and i2 < 0:
            break
        idx = i1 if (i2 < 0 or (i1 >= 0 and i1 < i2)) else i2
        brace_start = text.find("{", idx)
        if brace_start < 0:
            break
        depth = 0
        end_pos = -1
        for cur in range(brace_start, n):
            ch = text[cur]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_pos = cur
                    break
        if end_pos < 0:
            break
        out.append(text[brace_start + 1 : end_pos].strip())
        pos = end_pos + 1
    return out


def extract_last_boxed(text: str) -> str | None:
    """Extract the balanced content inside the last `\\boxed{...}` or `\\fbox{...}` span."""
    spans = extract_all_boxed(text)
    return spans[-1] if spans else None


def _clean_latex_math(expr: str) -> str:
    s = expr.strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    for prefix in ("\\(", "\\["):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
    for suffix in ("\\)", "\\]"):
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\pi", "pi").replace("−", "-")
    # Convert simple \frac{a}{b} iteratively
    for _ in range(6):
        next_s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", s)
        next_s = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", next_s)
        if next_s == s:
            break
        s = next_s
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace(",", "").rstrip(".")
    return s.strip()


def _try_float(s: str) -> float | None:
    cleaned = s.replace(",", "").replace("%", "").strip()
    try:
        val = float(cleaned)
        return val if math.isfinite(val) else None
    except ValueError:
        if "/" in cleaned and cleaned.count("/") == 1:
            num_s, den_s = cleaned.split("/", 1)
            try:
                num, den = float(num_s.strip()), float(den_s.strip())
                if den != 0.0 and math.isfinite(num / den):
                    return num / den
            except ValueError:
                return None
    return None


def _exact_final_value(response: str) -> str:
    """Extract a single final answer without stripping commas, signs or units."""
    text = response.strip().removesuffix(".").strip()
    parts = re.split(r"\\(?:boxed|fbox)\s*\{", text, maxsplit=2)
    if len(parts) > 1:
        if len(parts) != 2:
            return ""
        match = re.fullmatch(r"(.*?)\}\s*(?:\${1,2}|\\[)\]])?", parts[1], re.DOTALL)
        return match[1].strip() if match else ""
    tail = text.rpartition("\n")[2].strip()
    tail = re.sub(
        r"^(?:the\s+)?(?:final\s+)?(?:answer|value|result)\s*(?:is\b|=|:)\s*",
        "", tail, flags=re.IGNORECASE,
    )
    for start, end in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if tail.startswith(start) and tail.endswith(end):
            return tail[len(start):-len(end)].strip()
    return tail


def _single_number_field(response: str) -> str:
    """Accept one complete numeric field, with an optional label and math markup."""
    value = re.sub(
        r"^(?:the\s+)?(?:final\s+)?(?:answer|value|result)\s*(?:is\b|=|:)\s*",
        "", response.strip().removesuffix(".").strip(), flags=re.IGNORECASE,
    )
    for start, end in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if value.startswith(start) and value.endswith(end):
            value = value[len(start):-len(end)].strip()
            break
    box = re.fullmatch(r"\\(?:boxed|fbox)\s*\{(.*)\}", value, re.DOTALL)
    return box[1].strip() if box else value


def _verify_exact_number(response: str, gold: str, *, integer: bool, single: bool = False) -> float:
    """Score integer literals or reduced p/q answers without float or symbolic fallback."""
    field = _single_number_field(response) if single else _exact_final_value(response)
    value = field.replace("−", "-")
    if not value or len(value) > 256:
        return 0.0
    if integer:
        if not re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", value):
            return 0.0
        if not re.fullmatch(r"[+-]?[0-9]{1,256}", gold):
            return 0.0
        return float(int(value.replace(",", "")) == int(gold))

    # The verified arithmetic prompts explicitly ask for coprime p and q.
    latex = re.fullmatch(r"([+-]?)\\[dt]?frac\s*\{\s*([+-]?[0-9]+)\s*\}\s*\{\s*([0-9]+)\s*\}", value)
    if latex:
        value = f"{latex[1]}{latex[2]}/{latex[3]}"
    fraction = re.fullmatch(r"([+-]?[0-9]+)\s*/\s*([0-9]+)", value)
    if not fraction or int(fraction[2]) == 0:
        return 0.0
    return float(f"{int(fraction[1])}/{int(fraction[2])}" == gold)


def verify_math_answer(
    response: str,
    gold_answer: str,
    *,
    rel_tol: float = 1e-4,
    timeout_seconds: float = 2.0,
) -> float:
    """Verify math; symbolic parsing/simplification has a hard subprocess wall timeout."""
    if has_explicit_cot_leak(response):
        return 0.0
    gold_box = extract_last_boxed(gold_answer)
    gold_raw = (gold_box if gold_box is not None else gold_answer).strip()
    if not gold_raw:
        return 0.0

    pred_raw = extract_last_boxed(response)
    if pred_raw is None:
        lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
        if not lines:
            return 0.0
        tail = lines[-1]
        m_tail = re.search(r"(?:answer\s*(?:is|=|:))\s*([^\n]+)$", tail, re.IGNORECASE)
        if m_tail:
            pred_raw = m_tail.group(1).strip()
        else:
            m_head = re.search(
                r"^(?:the\s+)?(?:final\s+answer|minimum\s+value|maximum\s+value|exact\s+value|answer|value|result)\s+(?:is|=|:)\s*([^\n]+)$",
                lines[0],
                re.IGNORECASE,
            )
            pred_raw = m_head.group(1).strip() if m_head else tail

    pred_clean = _clean_latex_math(pred_raw)
    gold_clean = _clean_latex_math(gold_raw)
    if not pred_clean or len(pred_clean) > 256:
        return 0.0
    if pred_clean.lower() in {"nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
        return 0.0
    if pred_clean.lower() == gold_clean.lower():
        return 1.0

    f_pred = _try_float(pred_clean)
    f_gold = _try_float(gold_clean)
    if f_pred is not None and f_gold is not None:
        if math.isclose(f_pred, f_gold, rel_tol=rel_tol, abs_tol=1e-6):
            return 1.0
        return 0.0

    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
        return 0.0
    # Exec a standalone interpreter, never a forked Python/multiprocessing worker:
    # callers are threads in a CUDA-initialized trainer. No preexec_fn or model imports.
    # subprocess.run kills AND waits for the child on timeout; it cannot retain the GIL.
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(_MATH_WORKER)],
            input=json.dumps([pred_clean, gold_clean]),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            cwd=_MATH_WORKER.parent,
            timeout=timeout_seconds,
        )
    except (subprocess.TimeoutExpired, OSError):
        return 0.0
    return 1.0 if proc.returncode == 0 and proc.stdout.strip() == "1" else 0.0


_MCQ_HEDGE_FOLLOW_RE = re.compile(
    r"^\s*(?:,|/|&|\bor\b|\band\b)\s*\(?([A-J])\)?(?=\s|$|[.,:;!?)])",
    re.IGNORECASE,
)


def verify_short_qa_or_mcq(
    response: str,
    gold_answer: str,
    *,
    numeric_rel_tol: float = 0.01,
) -> float:
    """Verify ChartQA / TabMWP / VQA / MCQ answers deterministically with anti-shotgunning."""
    if has_explicit_cot_leak(response):
        return 0.0
    gold = gold_answer.strip().rstrip(".")
    pred = (extract_last_boxed(response) or response).strip().rstrip(".")
    if not gold or not pred:
        return 0.0

    # Single-letter multiple-choice check (A-J, supporting 4/6/10-option benchmarks)
    if len(gold) == 1 and gold.upper() in "ABCDEFGHIJ":
        target_letter = gold.upper()
        all_boxed = extract_all_boxed(response)
        if all_boxed:
            # Boxed answers are authoritative: never fall through to prose, and reject multi-guess shotgunning.
            parsed_box_letters: list[str] = []
            for box in all_boxed:
                b_clean = box.strip().rstrip(".").strip("() ")
                if len(b_clean) == 1 and b_clean.upper() in "ABCDEFGHIJ":
                    parsed_box_letters.append(b_clean.upper())
                    continue
                m_box = _MCQ_PREFIX_RE.match(box)
                if m_box:
                    rest = box[m_box.end() :]
                    if _MCQ_HEDGE_FOLLOW_RE.match(rest):
                        return 0.0
                    parsed_box_letters.append((m_box.group(1) or m_box.group(2)).upper())
                    continue
                return 0.0
            unique_box = set(parsed_box_letters)
            if len(unique_box) != 1:
                return 0.0
            return 1.0 if next(iter(unique_box)) == target_letter else 0.0

        direct = pred.strip("(). ")
        if len(direct) == 1 and direct.upper() in "ABCDEFGHIJ":
            return 1.0 if direct.upper() == target_letter else 0.0

        explicit_matches = list(_MCQ_EXPLICIT_RE.finditer(response))
        if explicit_matches:
            letters: list[str] = []
            for m in explicit_matches:
                tail_after = response[m.end() :]
                if _MCQ_HEDGE_FOLLOW_RE.match(tail_after):
                    return 0.0
                letters.append(m.group(1).upper())
            if len(set(letters)) != 1:
                return 0.0
            return 1.0 if letters[-1] == target_letter else 0.0

        m_pre = _MCQ_PREFIX_RE.match(pred)
        if m_pre:
            tail_after = pred[m_pre.end() :]
            if _MCQ_HEDGE_FOLLOW_RE.match(tail_after):
                return 0.0
            return 1.0 if (m_pre.group(1) or m_pre.group(2)).upper() == target_letter else 0.0
        return 0.0

    norm_gold = re.sub(r"\s+", " ", gold.lower()).strip()
    norm_pred = re.sub(r"\s+", " ", pred.lower()).strip()
    if norm_pred == norm_gold:
        return 1.0

    fg = _try_float(norm_gold)
    fp = _try_float(norm_pred)
    if fg is not None and fp is not None:
        return 1.0 if math.isclose(fp, fg, rel_tol=numeric_rel_tol, abs_tol=1e-4) else 0.0
    return 0.0


def parse_predicted_bbox(
    text: str,
    *,
    image_width: float = 1000.0,
    image_height: float = 1000.0,
) -> tuple[float, float, float, float] | None:
    """Parse `[x1, y1, x2, y2]` from `<|box_start|>...<|box_end|>` or bracketed coordinates."""
    m = _BOX_TAG_RE.search(text)
    target_span = m.group(1) if m is not None else text
    nums = [float(x) for x in _FLOAT_RE.findall(target_span)]
    if len(nums) < 4:
        return None
    x1, y1, x2, y2 = nums[:4]
    # Normalize [0, 1000] Qwen-VL style coordinates into [0, 1] when appropriate
    if max(abs(v) for v in (x1, y1, x2, y2)) > 1.5:
        if image_width > 0 and image_height > 0 and (image_width != 1000.0 or image_height != 1000.0):
            x1, x2 = x1 / float(image_width), x2 / float(image_width)
            y1, y2 = y1 / float(image_height), y2 / float(image_height)
        else:
            x1, x2 = x1 / 1000.0, x2 / 1000.0
            y1, y2 = y1 / 1000.0, y2 / 1000.0
    if x2 <= x1 or y2 <= y1:
        return None
    return (
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
        max(0.0, min(1.0, x2)),
        max(0.0, min(1.0, y2)),
    )


def compute_box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def compute_box_l1(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    return sum(abs(a - b) for a, b in zip(box_a, box_b)) / 4.0


def compute_box_linf(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    return max(abs(a - b) for a, b in zip(box_a, box_b))


def verify_bbox_grounding(
    response: str,
    gold_box_norm: list[float] | tuple[float, float, float, float],
    *,
    iou_threshold: float = 0.5,
    continuous_shaping: bool = False,
    max_box_l1: float | None = None,
) -> float:
    """Verify grounded `<|box_start|>...<|box_end|>` prediction against `[0, 1]` normalized gold box."""
    if has_explicit_cot_leak(response) or len(gold_box_norm) != 4:
        return 0.0
    pred_box = parse_predicted_bbox(response)
    if pred_box is None:
        return 0.0
    gx1, gy1, gx2, gy2 = (float(v) for v in gold_box_norm)
    gold_box = (gx1, gy1, gx2, gy2)
    if max_box_l1 is not None and compute_box_l1(pred_box, gold_box) > float(max_box_l1):
        return 0.0
    iou = compute_box_iou(pred_box, gold_box)
    if continuous_shaping:
        return iou if iou >= iou_threshold else 0.0
    return 1.0 if iou >= iou_threshold else 0.0


class BBoxCollapseGuard:
    """Rolling cross-image detector that zeroes RLVR rewards for image-independent prior-box collapse."""

    def __init__(
        self,
        *,
        window_size: int = 32,
        linf_eps: float = 0.05,
        min_distinct_tasks: int = 8,
        collapse_fraction: float = 0.50,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self.linf_eps = float(linf_eps)
        self.min_distinct_tasks = max(1, int(min_distinct_tasks))
        self.collapse_fraction = float(collapse_fraction)
        self._history: deque[tuple[str, tuple[tuple[float, float, float, float], ...]]] = deque()

    def match_rate(
        self,
        pred_box: tuple[float, float, float, float],
        *,
        exclude_task_id: str | None = None,
    ) -> tuple[float, int]:
        """Return `(mean_per_task_match_rate, distinct_prior_tasks)` against the rolling window."""
        rates: list[float] = []
        eps = self.linf_eps
        for tid, boxes in self._history:
            if exclude_task_id is not None and tid == exclude_task_id:
                continue
            if not boxes:
                continue
            hits = sum(1 for b in boxes if compute_box_linf(pred_box, b) <= eps)
            rates.append(hits / len(boxes))
        if not rates:
            return 0.0, 0
        return sum(rates) / len(rates), len(rates)

    def is_collapsed(
        self,
        pred_box: tuple[float, float, float, float],
        *,
        exclude_task_id: str | None = None,
    ) -> bool:
        rate, n_tasks = self.match_rate(pred_box, exclude_task_id=exclude_task_id)
        return n_tasks >= self.min_distinct_tasks and rate >= self.collapse_fraction

    def record_task(
        self,
        task_id: str,
        boxes: list[tuple[float, float, float, float]] | tuple[tuple[float, float, float, float], ...],
    ) -> None:
        valid = tuple(boxes)
        if not valid:
            return
        # Deduplicate by task_id so repeated tasks never inflate distinct-task count.
        self._history = deque(
            (entry for entry in self._history if entry[0] != task_id),
            maxlen=self.window_size,
        )
        self._history.append((task_id, valid))

    def filter_group_rewards(
        self,
        task_id: str,
        responses: list[str],
        rewards: list[float],
    ) -> tuple[list[float], int]:
        """Zero rewards for collapsed prior-box predictions and update the rolling history."""
        parsed = [parse_predicted_bbox(resp) for resp in responses]
        filtered = list(rewards)
        suppressed = 0
        for idx, (box, rew) in enumerate(zip(parsed, filtered)):
            if box is not None and rew > 0.0 and self.is_collapsed(box, exclude_task_id=task_id):
                filtered[idx] = 0.0
                suppressed += 1
        self.record_task(task_id, [b for b in parsed if b is not None])
        return filtered, suppressed


def extract_code_block(response: str) -> str:
    blocks = _CODE_BLOCK_RE.findall(response)
    return blocks[-1].strip() if blocks else response.strip()


def verify_python_unit_tests(
    response: str,
    test_code: str,
    *,
    python_bin: str | None = None,
    timeout_seconds: float = 4.0,
) -> float:
    """Require normal completion of the trusted tests, not just exit status zero."""
    if has_explicit_cot_leak(response):
        return 0.0
    return float(grade_python_solution(
        extract_code_block(response), test_code,
        python_bin=python_bin, timeout_seconds=timeout_seconds,
    ))


def verify_livebench_task(
    response: str,
    gold_answer: str,
    *,
    subtask: str = "",
) -> float:
    """Deterministic verifier for LiveBench math & reasoning subtasks."""
    if has_explicit_cot_leak(response):
        return 0.0
    gold = gold_answer.strip()
    if not gold or not response.strip():
        return 0.0

    sub = subtask.strip().lower()
    if sub == "zebra_puzzle" or "<solution>" in response.lower():
        sol_hits = _SOLUTION_TAG_RE.findall(response)
        cand = sol_hits[-1] if sol_hits else (extract_last_boxed(response) or "")
        if not cand and "answer:" in response.lower():
            cand = response.rsplit(":", 1)[-1]
        if not cand:
            lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
            cand = lines[-1] if lines else ""
        g_parts = [p.strip().lower() for p in gold.split(",") if p.strip()]
        c_parts = [p.strip().strip("*").strip().lower() for p in cand.split(",") if p.strip()]
        return 1.0 if g_parts and c_parts == g_parts else 0.0

    if sub in ("spatial", "web_of_lies_v2"):
        bold_hits = _BOLD_SPAN_RE.findall(response)
        cand = bold_hits[-1] if bold_hits else (extract_last_boxed(response) or "")
        if not cand:
            lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
            cand = lines[-1] if lines else ""
        if sub == "web_of_lies_v2":
            g_words = [w.strip().lower() for w in gold.split(",") if w.strip()]
            c_words = re.findall(r"\b(?:yes|no)\b", cand.lower())
            if len(c_words) >= len(g_words) and g_words:
                return 1.0 if c_words[-len(g_words) :] == g_words else 0.0
            return 0.0
        return verify_math_answer(f"\\boxed{{{cand}}}", gold)

    if sub == "olympiad":
        cand = extract_last_boxed(response) or ""
        if not cand:
            m = re.findall(r"answer\s*:\s*([0-9,\s]+)", response, flags=re.IGNORECASE)
            if m:
                cand = m[-1]
            else:
                lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
                cand = lines[-1] if lines else ""
        g_nums = re.findall(r"-?\d+", gold)
        c_nums = re.findall(r"-?\d+", cand)
        return 1.0 if g_nums and c_nums == g_nums else 0.0

    # AMPS_Hard / math_comp / general mathematical equivalence
    if verify_math_answer(response, gold) == 1.0:
        return 1.0
    # LiveBench `math_comp` sometimes asks for 3 digits at the very end without `\boxed{}`
    if gold.isdigit() and extract_last_boxed(response) is None:
        nums = re.findall(r"\b\d+\b", response)
        if nums and int(nums[-1]) == int(gold):
            return 1.0
    return 0.0


def decode_lcb_test_cases(payload: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decode LiveCodeBench cases from lists, JSON, or base64+zlib JSON.

    Pickle is deliberately unsupported: task payloads may come from downloaded
    corpora, and unpickling them would execute arbitrary code in the trainer.
    """
    import base64
    import json
    import zlib

    if isinstance(payload, list):
        return payload
    text = str(payload).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    try:
        raw = zlib.decompress(base64.b64decode(text.encode("utf-8"), validate=True))
        parsed = json.loads(raw.decode("utf-8"))
    except (ValueError, zlib.error, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("LiveCodeBench payload must be JSON or base64+zlib JSON; pickle is unsupported") from exc
    if not isinstance(parsed, list):
        raise ValueError("LiveCodeBench test-case payload must decode to a list")
    return parsed


_LCB_PRELUDE = """\
from typing import *
from collections import *
from itertools import *
from functools import *
from heapq import *
from bisect import *
import math, re, sys
"""


def _lcb_tokens_match(got: str, exp: str) -> bool:
    g_lines = [ln.rstrip() for ln in got.strip().splitlines()]
    e_lines = [ln.rstrip() for ln in exp.strip().splitlines()]
    if g_lines == e_lines:
        return True
    g_toks = got.split()
    e_toks = exp.split()
    if len(g_toks) != len(e_toks):
        return False
    for gt, et in zip(g_toks, e_toks):
        if gt == et:
            continue
        try:
            fg, fe = float(gt), float(et)
            if not (math.isfinite(fg) and math.isfinite(fe)):
                return False
            if not math.isclose(fg, fe, rel_tol=1e-5, abs_tol=1e-6):
                return False
        except ValueError:
            return False
    return True


def _build_lcb_functional_test_code(cases: list[dict[str, Any]], func_name: str) -> str:
    """Build trusted in-memory Phase-2 test code for LiveCodeBench functional tasks.

    Never writes test cases to disk in `/workspace`; delivered strictly during Phase 2 of
    `grade_python_solution` after untrusted candidate code completes cleanly.
    """
    cases_json = json.dumps(cases, ensure_ascii=False)
    fn_json = json.dumps(func_name, ensure_ascii=False)
    return (
        "def _atsa_lcb_verify():\n"
        "    import json as _j, math as _m\n"
        "    def _vm(got, exp):\n"
        "        if isinstance(got, (int, float)) and isinstance(exp, (int, float)):\n"
        "            if isinstance(got, bool) != isinstance(exp, bool):\n"
        "                return False\n"
        "            fg, fe = float(got), float(exp)\n"
        "            if not (_m.isfinite(fg) and _m.isfinite(fe)):\n"
        "                return False\n"
        "            return _m.isclose(fg, fe, rel_tol=1e-5, abs_tol=1e-6)\n"
        "        if isinstance(got, (list, tuple)) and isinstance(exp, (list, tuple)) and len(got) == len(exp):\n"
        "            return all(_vm(a, b) for a, b in zip(got, exp))\n"
        "        return got == exp\n"
        f"    _cases = _j.loads({cases_json!r})\n"
        f"    _fn_name = _j.loads({fn_json!r})\n"
        "    _g = globals()\n"
        "    _fn = None\n"
        "    if 'Solution' in _g and hasattr(_g['Solution'], _fn_name):\n"
        "        _fn = getattr(_g['Solution'](), _fn_name)\n"
        "    elif _fn_name and _fn_name in _g:\n"
        "        _fn = _g[_fn_name]\n"
        "    assert _fn is not None, 'missing target function'\n"
        "    for _c in _cases:\n"
        "        _raw = [ln for ln in str(_c['input']).splitlines() if ln.strip() != '']\n"
        "        _args = [_j.loads(ln) for ln in _raw]\n"
        "        _exp = _j.loads(str(_c['output']).strip())\n"
        "        _got = _fn(*_args)\n"
        "        assert _vm(_got, _exp), 'LCB functional output mismatch'\n"
        "_atsa_lcb_verify()\n"
    )


def verify_livecodebench_task(
    response: str,
    test_cases: str | list[dict[str, Any]],
    *,
    func_name: str | None = None,
    python_bin: str | None = None,
    timeout_seconds: float = 8.0,
) -> float:
    """Verify LiveCodeBench competitive (`stdin`) and LeetCode (`functional`) tasks.

    Security invariants:
      - NEVER writes `cases.json` or any test inputs/expected outputs into `/workspace`.
      - `functional` tasks run through `grade_python_solution` (two-phase 256-bit nonce +
        cross-thread isolation + audit hook + builtins/math integrity checks).
      - `stdin` tasks execute `solution.py` inside a clean per-case `/workspace` containing
        ONLY `solution.py` and receiving ONLY that single case's stdin; expected outputs stay
        exclusively in the trusted parent process.
    """
    import time as _time
    from src.rl_v3.sandbox import run_sandboxed_python

    if has_explicit_cot_leak(response):
        return 0.0
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        return 0.0
    solution = extract_code_block(response)
    if not solution:
        return 0.0
    cases = decode_lcb_test_cases(test_cases)
    if not cases:
        return 0.0

    exe = python_bin or sys.executable
    first_type = str(cases[0].get("testtype") or ("functional" if func_name else "stdin")).strip().lower()
    if first_type == "functional" or func_name:
        fn = str(func_name or "")
        if not fn:
            return 0.0
        lcb_tests = _build_lcb_functional_test_code(cases, fn)
        ok = grade_python_solution(
            _LCB_PRELUDE + "\n" + solution,
            lcb_tests,
            python_bin=exe,
            timeout_seconds=timeout_seconds,
        )
        return 1.0 if ok else 0.0

    # `stdin` mode: host parent iterates cases; each sandboxed child sees ONLY `solution.py`
    # and one case's stdin — ZERO test cases or expected outputs ever exist in `/workspace`.
    sol_src = _LCB_PRELUDE + "\n" + solution + "\n"
    deadline = _time.monotonic() + float(timeout_seconds)
    per_case_cap = max(1.0, min(3.0, float(timeout_seconds) / max(len(cases), 1) * 2.0))
    with tempfile.TemporaryDirectory(dir=runtime.SHM_TMP_ROOT, prefix="atsa_lcb_") as tmp:
        root_p = Path(tmp)
        for idx, case in enumerate(cases):
            rem = deadline - _time.monotonic()
            if rem <= 0.05:
                return 0.0
            case_dir = root_p / f"c{idx}"
            case_dir.mkdir(parents=True, exist_ok=True)
            (case_dir / "solution.py").write_text(sol_src, encoding="utf-8")
            try:
                proc = run_sandboxed_python(
                    ["solution.py"],
                    workspace_dir=case_dir,
                    python_bin=exe,
                    timeout_seconds=min(per_case_cap, rem),
                    input_text=str(case["input"]),
                    capture_output=True,
                )
            except (subprocess.TimeoutExpired, OSError):
                return 0.0
            if proc.returncode != 0:
                return 0.0
            if not _lcb_tokens_match(proc.stdout or "", str(case["output"])):
                return 0.0
    return 1.0


def _resolve_mathlib_lean_path(mathlib_dir: Path = DEFAULT_MATHLIB_DIR) -> str | None:
    global _CACHED_LEAN_PATH
    if _CACHED_LEAN_PATH is not None:
        return _CACHED_LEAN_PATH or None
    lake_bin = runtime.LAKE_BIN
    if not lake_bin.is_file() or not (mathlib_dir / ".lake/build/lib/lean/Mathlib.olean").is_file():
        _CACHED_LEAN_PATH = ""
        return None
    try:
        res = subprocess.run(
            [str(lake_bin), "env", "printenv", "LEAN_PATH"],
            cwd=str(mathlib_dir),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        _CACHED_LEAN_PATH = res.stdout.strip() if res.returncode == 0 else ""
    except Exception:
        _CACHED_LEAN_PATH = ""
    return _CACHED_LEAN_PATH or None


_STD_LEAN_PRELUDE = (
    "import Mathlib\n"
    "import Aesop\n"
    "set_option maxHeartbeats 200000\n"
    "open BigOperators Real Nat Topology Rat\n\n"
)
_STD_LEAN_HEADER_LINE_RE = re.compile(
    r"^(?:import\s+(?:Mathlib|Aesop|Std)\b.*|set_option\s+maxHeartbeats\s+\d+\s*|open\s+BigOperators\s+Real\s+Nat\s+Topology\s+Rat\s*)$"
)
_LEAN_OPEN_LINE_RE = re.compile(r"^open(?:\s+scoped)?(?:\s+[A-Za-z0-9_.'`]+)+$")


def _strip_standard_lean_prelude(code: str, *, for_context: bool = False) -> tuple[str, bool]:
    """Remove actual prelude tokens, never lines inside comments or strings.

    Kernel input retains every `open`: even the common Mathlib open line changes
    name resolution. Context comparison may ignore `open` directives in the
    *answer* because only the trusted task's version is compiled.
    """
    try:
        tokens = _lean_tokens(code)
    except ValueError:
        return code, False
    spans: list[tuple[int, int]] = []
    compatible = True
    offset, cursor = 0, 0
    for raw in code.splitlines(keepends=True):
        end = offset + len(raw)
        start = cursor
        while cursor < len(tokens) and tokens[cursor][1] < end:
            cursor += 1
        line_tokens = tokens[start:cursor]
        # Multiline literals are opaque; keep their contents exactly as given.
        if line_tokens and all(offset <= t[1] < t[2] <= end for t in line_tokens):
            significant = " ".join(t[0] for t in line_tokens)
            is_std_header = bool(_STD_LEAN_HEADER_LINE_RE.fullmatch(significant))
            is_context_open = for_context and bool(_LEAN_OPEN_LINE_RE.fullmatch(significant))
            if (is_std_header and (for_context or line_tokens[0][0] != "open")) or is_context_open:
                spans.append((line_tokens[0][1], line_tokens[-1][2]))
            elif line_tokens[0][0] == "import":
                if not for_context:
                    return code, False
                compatible = False
        offset = end
    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        parts.extend((code[cursor:start], " "))
        cursor = end
    parts.append(code[cursor:])
    return "".join(parts).strip(), compatible


class _Lean4LSPWorker:
    """Persistent `lean --server` worker keeping `Mathlib + Aesop` pre-imported in RAM (~0.2s/check)."""

    def __init__(self, lean_bin: Path, lean_path: str | None, slot_id: int) -> None:
        import json as _json
        import threading as _threading

        self._json = _json
        self._lean_bin = lean_bin
        self._lean_path = lean_path
        lsp_root = runtime.SHM_TMP_ROOT or tempfile.gettempdir()
        self._uri = f"file://{lsp_root}/atsa_lean_lsp_{os.getpid()}_{slot_id}.lean"
        self._lock = _threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._last_used_mono: float = 0.0
        self._version = 1
        self._req_id = 10

    def _send(self, msg: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        payload = self._json.dumps(msg).encode("utf-8")
        header = f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
        self._proc.stdin.write(header + payload)
        self._proc.stdin.flush()

    def _recv(self, deadline: float) -> dict[str, Any]:
        import select as _select
        import time as _time

        assert self._proc is not None and self._proc.stdout is not None
        fd = self._proc.stdout.fileno()

        def _read_line() -> bytes:
            buf = bytearray()
            while True:
                rem = deadline - _time.monotonic()
                if rem <= 0:
                    raise TimeoutError("Lean 4 LSP read timed out")
                rdy, _, _ = _select.select([fd], [], [], min(rem, 0.5))
                if not rdy:
                    if self._proc is not None and self._proc.poll() is not None:
                        raise RuntimeError("Lean 4 LSP server exited")
                    continue
                ch = os.read(fd, 1)
                if not ch:
                    raise EOFError("Lean 4 LSP closed stdout")
                buf.extend(ch)
                if ch == b"\n":
                    return bytes(buf)

        headers: dict[str, str] = {}
        while True:
            raw_line = _read_line().decode("ascii", errors="replace")
            if raw_line in ("\r\n", "\n", ""):
                break
            if ":" in raw_line:
                k, v = raw_line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        n_bytes = int(headers["content-length"])
        chunks = bytearray()
        while len(chunks) < n_bytes:
            rem = deadline - _time.monotonic()
            if rem <= 0:
                raise TimeoutError("Lean 4 LSP payload timed out")
            rdy, _, _ = _select.select([fd], [], [], min(rem, 0.5))
            if not rdy:
                if self._proc is not None and self._proc.poll() is not None:
                    raise RuntimeError("Lean 4 LSP server exited")
                continue
            part = os.read(fd, n_bytes - len(chunks))
            if not part:
                raise EOFError("Lean 4 LSP EOF mid-payload")
            chunks.extend(part)
        return self._json.loads(chunks.decode("utf-8"))

    def _kill_locked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None

    def _wait_version_diagnostics(self, ver: int, deadline: float) -> list[dict[str, Any]]:
        diags: list[dict[str, Any]] = []
        while True:
            msg = self._recv(deadline)
            method = msg.get("method")
            if method == "textDocument/publishDiagnostics":
                p = msg.get("params") or {}
                if p.get("version") in (None, ver):
                    diags = p.get("diagnostics") or []
            elif method == "$/lean/fileProgress":
                p = msg.get("params") or {}
                td = p.get("textDocument") or {}
                if td.get("version") == ver and not p.get("processing"):
                    break
        self._req_id += 1
        req_id = self._req_id
        self._send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "textDocument/documentSymbol",
                "params": {"textDocument": {"uri": self._uri}},
            }
        )
        while True:
            msg = self._recv(deadline)
            if msg.get("method") == "textDocument/publishDiagnostics":
                p = msg.get("params") or {}
                if p.get("version") in (None, ver):
                    diags = p.get("diagnostics") or []
            elif msg.get("id") == req_id:
                break
        return diags

    def _ensure_started_locked(self) -> None:
        import time as _time

        if self._proc is not None and self._proc.poll() is None:
            return
        self._kill_locked()
        env = dict(os.environ)
        if self._lean_path:
            env["LEAN_PATH"] = self._lean_path
        self._proc = subprocess.Popen(
            [str(self._lean_bin), "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        init_deadline = _time.monotonic() + 45.0
        self._send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"processId": os.getpid(), "rootUri": None, "capabilities": {}},
            }
        )
        self._recv(init_deadline)
        self._send({"jsonrpc": "2.0", "method": "initialized", "params": {}})
        self._version = 1
        self._send(
            {
                "jsonrpc": "2.0",
                "method": "textDocument/didOpen",
                "params": {
                    "textDocument": {
                        "uri": self._uri,
                        "languageId": "lean4",
                        "version": self._version,
                        "text": _STD_LEAN_PRELUDE + "theorem _atsa_warm : 1 + 1 = 2 := by norm_num\n",
                    }
                },
            }
        )
        self._wait_version_diagnostics(self._version, init_deadline)

    def evict_if_idle(self, max_idle_seconds: float) -> bool:
        import time as _time

        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self._proc is None:
                return False
            if (_time.monotonic() - self._last_used_mono) >= max_idle_seconds:
                self._kill_locked()
                return True
            return False
        finally:
            self._lock.release()

    def check_body_diagnostics(
        self, body: str, timeout_seconds: float
    ) -> tuple[bool, list[dict[str, Any]]]:
        import time as _time

        with self._lock:
            try:
                self._ensure_started_locked()
                self._last_used_mono = _time.monotonic()
                self._version += 1
                ver = self._version
                deadline = _time.monotonic() + max(timeout_seconds, 4.0)
                self._send(
                    {
                        "jsonrpc": "2.0",
                        "method": "textDocument/didChange",
                        "params": {
                            "textDocument": {"uri": self._uri, "version": ver},
                            "contentChanges": [{"text": _STD_LEAN_PRELUDE + body + "\n"}],
                        },
                    }
                )
                diags = self._wait_version_diagnostics(ver, deadline)
                self._last_used_mono = _time.monotonic()
            except Exception as exc:
                self._kill_locked()
                return False, [{"severity": 1, "message": f"Lean 4 LSP error/timeout: {exc}"}]

        ok = True
        diag_messages: list[str] = []
        for d in diags:
            msg = str(d.get("message") or "")
            diag_messages.append(msg)
            if int(d.get("severity") or 0) == 1:
                ok = False
        require_ax = "#print axioms " in body
        if ok and not _lean_axioms_clean("\n".join(diag_messages), require_axiom_report=require_ax):
            ok = False
        return ok, diags

    def check_body(self, body: str, timeout_seconds: float) -> float:
        ok, _ = self.check_body_diagnostics(body, timeout_seconds)
        return 1.0 if ok else 0.0


_LEAN_LSP_POOL: list[_Lean4LSPWorker] = []
_LEAN_LSP_POOL_LOCK: Any = None
_LEAN_LSP_RR = 0


def evict_idle_lean_lsp_workers(max_idle_seconds: float = 60.0) -> int:
    """Release cached `lean --server` Mathlib processes when idle to reclaim 2-4 GiB host RAM."""
    if not _LEAN_LSP_POOL:
        return 0
    evicted = 0
    for worker in list(_LEAN_LSP_POOL):
        if worker.evict_if_idle(max_idle_seconds):
            evicted += 1
    return evicted


def close_all_lean_lsp_workers() -> int:
    """Terminate all cached `lean --server` processes immediately and clear the LSP worker pool."""
    if not _LEAN_LSP_POOL:
        return 0
    closed = 0
    if _LEAN_LSP_POOL_LOCK is not None:
        with _LEAN_LSP_POOL_LOCK:
            workers = list(_LEAN_LSP_POOL)
            _LEAN_LSP_POOL.clear()
    else:
        workers = list(_LEAN_LSP_POOL)
        _LEAN_LSP_POOL.clear()
    for worker in workers:
        with worker._lock:
            if worker._proc is not None:
                closed += 1
            worker._kill_locked()
    return closed


def _get_lean_lsp_worker(lean_bin: Path, lean_path: str | None) -> _Lean4LSPWorker:
    import atexit as _atexit
    import threading as _threading

    global _LEAN_LSP_POOL_LOCK, _LEAN_LSP_RR
    if _LEAN_LSP_POOL_LOCK is None:
        _LEAN_LSP_POOL_LOCK = _threading.Lock()
    with _LEAN_LSP_POOL_LOCK:
        if not _LEAN_LSP_POOL:
            num_lsp = max(1, min(4, int(os.environ.get("OMNI_LEAN_LSP_WORKERS", "1"))))
            for slot in range(num_lsp):
                _LEAN_LSP_POOL.append(_Lean4LSPWorker(lean_bin, lean_path, slot))
            _atexit.register(lambda: [w._kill_locked() for w in _LEAN_LSP_POOL])
        # Prefer an unlocked worker first so concurrent Lean proofs don't queue behind one busy slot
        n_pool = len(_LEAN_LSP_POOL)
        for offset in range(n_pool):
            cand = _LEAN_LSP_POOL[(_LEAN_LSP_RR + offset) % n_pool]
            if not cand._lock.locked():
                _LEAN_LSP_RR = (_LEAN_LSP_RR + offset + 1) % n_pool
                return cand
        worker = _LEAN_LSP_POOL[_LEAN_LSP_RR % n_pool]
        _LEAN_LSP_RR = (_LEAN_LSP_RR + 1) % n_pool
        return worker


def verify_lean4_proof(
    response: str,
    *,
    required_header: str | None = None,
    statement: str | None = None,
    prompt: str | None = None,
    timeout_seconds: float = 12.0,
) -> float:
    """Kernel-check a proof of the immutable task, never an answer-chosen target.

    Full Verina `required_header` remains supported. Name-only legacy tasks need
    their original prompt (or an explicit statement); otherwise fail closed.
    This guards proof integrity, not execution of arbitrary hostile Lean plugins.
    """
    task = {"required_header": required_header, "statement": statement, "prompt": prompt}
    return _verify_lean4_task(response, task, timeout_seconds=timeout_seconds)


def _verify_lean4_task(response: str, task: dict[str, Any], *, timeout_seconds: float) -> float:
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        return 0.0
    code = bind_lean4_response(response, task)
    if code is None:
        return 0.0

    lean_bin = DEFAULT_LEAN_BIN if DEFAULT_LEAN_BIN.is_file() else FALLBACK_LEAN_BIN
    if not lean_bin.is_file():
        raise FileNotFoundError(f"Lean 4 binary not found at {lean_bin}")

    code_tokens = _lean_tokens(code)
    needs_mathlib = any(
        word == "import" and idx + 1 < len(code_tokens) and code_tokens[idx + 1][0] in {"Mathlib", "Aesop"}
        for idx, (word, _, _) in enumerate(code_tokens)
    )
    lean_path = _resolve_mathlib_lean_path() if needs_mathlib else None
    if lean_path:
        body, can_use_server = _strip_standard_lean_prelude(code)
        if can_use_server and body:
            worker = _get_lean_lsp_worker(lean_bin, lean_path)
            return worker.check_body(body, timeout_seconds=min(timeout_seconds, 4.0))

    env = dict(os.environ)
    if lean_path and needs_mathlib:
        env["LEAN_PATH"] = lean_path

    with tempfile.NamedTemporaryFile(
        "w", suffix=".lean", encoding="utf-8", dir=runtime.SHM_TMP_ROOT, delete=False
    ) as tmp:
        tmp.write(code + "\n")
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
        return 0.0
    finally:
        tmp_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        return 0.0
    # Reject proofs with sorry warnings or any non-standard kernel axioms (e.g. sorryAx,
    # Lean.ofReduceBool / native_decide, Lean.trustCompiler, or custom axioms).
    combined_out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    require_ax = "#print axioms " in code
    if not _lean_axioms_clean(combined_out, require_axiom_report=require_ax):
        return 0.0
    return 1.0


def verify_graphwalks_set(response: str, gold_nodes: list[str] | str) -> float:
    """Strict binary set-equality verifier for `openai/graphwalks` (`Final Answer: [n1, n2, ...]`)."""
    if has_explicit_cot_leak(response):
        return 0.0
    if isinstance(gold_nodes, str):
        try:
            parsed_gold = json.loads(gold_nodes)
            gold_list = [str(x).strip() for x in parsed_gold] if isinstance(parsed_gold, list) else []
        except ValueError:
            gold_list = [x.strip() for x in re.split(r"[\s,]+", gold_nodes.strip("[] ")) if x.strip()]
    else:
        gold_list = [str(x).strip() for x in gold_nodes if str(x).strip()]
    gold_set = set(gold_list)
    m = re.findall(r"Final\s+Answer\s*:\s*\[([^\]]*)\]", response, flags=re.IGNORECASE)
    if not m:
        m = re.findall(r"\[([a-zA-Z0-9_,\s'\"-]*)\]", response)
    if not m:
        return 0.0
    raw = m[-1].strip()
    if not raw:
        pred_set: set[str] = set()
    else:
        pred_set = {
            tok.strip().strip("'\"")
            for tok in raw.split(",")
            if tok.strip().strip("'\"")
        }
    return 1.0 if pred_set == gold_set else 0.0


def _parse_tptp_dag_edges(text: str) -> set[tuple[str, frozenset[str]]]:
    edges: set[tuple[str, frozenset[str]]] = set()
    for m in re.finditer(r"(\w+)\s*<-\s*([^\n;]+)", text):
        child = m.group(1).strip()
        parents = frozenset(p.strip() for p in re.split(r"[,\s]+", m.group(2).strip()) if p.strip())
        if child and parents:
            edges.add((child, parents))
    return edges


def verify_tptp_sufficiency(response: str, gold_answer: str) -> float:
    """Deterministic verifier for `reasoning-core/tptp_fol` (boolean, premise-set, or resolution DAG)."""
    if has_explicit_cot_leak(response):
        return 0.0
    gold_raw = str(gold_answer or "").strip()
    gold_norm = gold_raw.lower()
    if gold_norm in ("true", "yes", "1", "sufficient", "entailed", "provable"):
        gold_bool = True
    elif gold_norm in ("false", "no", "0", "insufficient", "not entailed", "unprovable"):
        gold_bool = False
    elif "<-" in gold_raw:
        gold_edges = _parse_tptp_dag_edges(gold_raw)
        if not gold_edges:
            return verify_short_qa_or_mcq(response, gold_answer)
        pred_edges = _parse_tptp_dag_edges(response)
        return 1.0 if pred_edges == gold_edges else 0.0
    elif gold_raw.startswith("[") and gold_raw.endswith("]"):
        gold_set = set(re.findall(r"\d+", gold_raw))
        if not gold_set:
            return verify_short_qa_or_mcq(response, gold_answer)
        brackets = re.findall(r"\[[^\]]*\]", response)
        cand = brackets[-1] if brackets else response
        pred_set = set(re.findall(r"\d+", cand))
        return 1.0 if pred_set == gold_set else 0.0
    else:
        return verify_short_qa_or_mcq(response, gold_answer)
    # Check boxed / final answer line first, then last boolean token in response
    text = response.strip()
    boxed = extract_last_boxed(text)
    if boxed is not None:
        b_norm = boxed.strip().lower()
        if b_norm in ("true", "yes"):
            return 1.0 if gold_bool else 0.0
        if b_norm in ("false", "no"):
            return 1.0 if not gold_bool else 0.0
        return 0.0
    m_iter = list(
        re.finditer(
            r"(?:Final\s+Answer\s*:\s*|Answer\s*:\s*)\s*(true|false|yes|no)\b",
            text,
            flags=re.IGNORECASE,
        )
    )
    if m_iter:
        last_m = m_iter[-1]
        if re.match(r"^\s*(?:,|/|\bor\b|\band\b)\s*(?:true|false|yes|no)\b", text[last_m.end() :], flags=re.IGNORECASE):
            return 0.0
        pred_tok = last_m.group(1).strip().lower()
        pred_bool = pred_tok in ("true", "yes")
        return 1.0 if pred_bool == gold_bool else 0.0
    if re.search(r"\b(?:true|yes)\s*(?:/|\bor\b)\s*(?:false|no)\b|\b(?:false|no)\s*(?:/|\bor\b)\s*(?:true|yes)\b", text, flags=re.IGNORECASE):
        return 0.0
    m = re.findall(r"\b(true|false|yes|no)\b", text, flags=re.IGNORECASE)
    if not m:
        return 0.0
    pred_tok = m[-1].strip().lower()
    pred_bool = pred_tok in ("true", "yes")
    return 1.0 if pred_bool == gold_bool else 0.0


def _normalize_lcb_test_cases(task: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    """Normalize both legacy `lcb_test_cases` and RL v3 `verifier_payload['tests_io']`."""
    vp = task.get("verifier_payload") or {}
    func_name = task.get("func_name") or vp.get("fn_name") or None
    if func_name == "":
        func_name = None
    cases = task.get("lcb_test_cases")
    if isinstance(cases, str):
        try:
            cases = decode_lcb_test_cases(cases) if cases else None
        except (ValueError, TypeError):
            cases = None
    if isinstance(cases, list) and cases:
        return cases, func_name
    tests_io = vp.get("tests_io")
    if isinstance(tests_io, str):
        try:
            tests_io = json.loads(tests_io)
        except ValueError:
            tests_io = None
    if isinstance(tests_io, dict):
        ins = tests_io.get("inputs") or []
        outs = tests_io.get("outputs") or []
        norm = [
            {"input": str(i), "output": str(o), "testtype": "functional" if func_name else "stdin"}
            for i, o in zip(ins, outs)
        ]
        return norm, func_name
    if isinstance(tests_io, list):
        return tests_io, func_name
    return [], func_name


def score_verifiable_task(
    task: dict[str, Any],
    response_text: str,
    response_token_ids: list[int] | tuple[int, ...] | None = None,
) -> float:
    """Dispatch a prompt descriptor (`verifier` or RL v3 `verifier_type`) to its deterministic verifier."""
    if has_explicit_cot_leak(response_text, response_token_ids):
        return 0.0
    kind = str(task.get("verifier") or task.get("verifier_type") or "math").lower()
    vp = task.get("verifier_payload") or {}
    gold = task.get("gold_answer") if "gold_answer" in task else task.get("ground_truth", "")

    if kind in ("math", "numeric"):
        if vp.get("exact_integer") or vp.get("exact_fraction"):
            return _verify_exact_number(
                response_text, str(gold), integer=bool(vp.get("exact_integer")),
                single=vp.get("strict_single_answer") is True,
            )
        return verify_math_answer(response_text, str(gold or ""))
    if kind in ("mcq", "short_qa", "chartqa", "vqa"):
        return verify_short_qa_or_mcq(response_text, str(gold or ""))
    if kind == "tptp":
        return verify_tptp_sufficiency(response_text, str(gold or ""))
    if kind == "bbox":
        return verify_bbox_grounding(
            response_text,
            task["gold_bbox"],
            iou_threshold=float(task.get("iou_threshold", 0.5)),
            continuous_shaping=bool(task.get("continuous_shaping", False)),
            max_box_l1=task.get("max_box_l1"),
        )
    if kind == "code_test":
        test_code = str(task.get("test_code") or vp.get("test_code") or "")
        return verify_python_unit_tests(
            response_text,
            test_code,
            timeout_seconds=float(task.get("timeout_seconds", 1.5)),
        )
    if kind in ("lean4", "lean4_v4331", "lean4_v4341"):
        return _verify_lean4_task(response_text, task, timeout_seconds=float(task.get("timeout_seconds", 4.0)))
    if kind == "livebench":
        return verify_livebench_task(
            response_text,
            str(gold or ""),
            subtask=str(task.get("subtask") or ""),
        )
    if kind == "graphwalks_set":
        gw_gold = vp.get("answer_nodes") if "answer_nodes" in vp else gold
        return verify_graphwalks_set(response_text, gw_gold)
    if kind in ("livecodebench", "code_lcb"):
        cases, func_name = _normalize_lcb_test_cases(task)
        timeout_seconds = float(task.get("timeout_seconds", 3.0))
        if kind == "code_lcb" and "timeout_seconds" not in task and cases and not func_name:
            from src.rl_v3.sandbox import is_bwrap_available

            # Each stdin case starts a fresh sandbox and interpreter. Allow 80 ms
            # per case for large suites, bounded by a 15 s total wall-clock budget.
            first_type = str(cases[0].get("testtype") or "stdin").strip().lower()
            if first_type == "stdin" and is_bwrap_available():
                timeout_seconds = max(timeout_seconds, min(15.0, 0.08 * len(cases)))
        return verify_livecodebench_task(
            response_text,
            cases,
            func_name=func_name,
            timeout_seconds=timeout_seconds,
        )
    if kind == "docker_swe_test":
        raise NotImplementedError("docker_swe_test requires an isolated Docker SWE container runner")
    raise ValueError(f"unsupported RLVR verifier type: {kind!r}")

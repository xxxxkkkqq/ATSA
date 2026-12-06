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

import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from tools.phase2b_sources import THINK_END_TOKEN_ID, THINK_START_TOKEN_ID, has_lean_sorry_or_admit

_EXPLICIT_THINK_TAG_RE = re.compile(r"</?(?:think|thought|reasoning)\b", re.IGNORECASE)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py|lean4?|lean)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_LEAN_BLOCK_RE = re.compile(r"```(?:lean4?|lean)\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_BOX_TAG_RE = re.compile(r"<\|box_start\|>\s*(.*?)\s*<\|box_end\|>", re.DOTALL)
_FLOAT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_MCQ_LETTER_RE = re.compile(r"(?:^|\b(?:answer|option|choice)\s*(?:is|:)?\s*)\(?([A-F])\)?(?:\b|$)", re.IGNORECASE)

DEFAULT_LEAN_BIN = Path("/home/xkq/.elan/toolchains/leanprover--lean4---v4.33.1/bin/lean")
FALLBACK_LEAN_BIN = Path("/home/xkq/.elan/bin/lean")
DEFAULT_MATHLIB_DIR = Path("/home/xkq/mathlib_src")
_CACHED_LEAN_PATH: str | None = None

_SYMPY_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def has_explicit_cot_leak(text: str, token_ids: list[int] | tuple[int, ...] | None = None) -> bool:
    """Return True if explicit `<think>`/`</think>` tokens or tags leak into rollout output."""
    if token_ids is not None and (
        THINK_START_TOKEN_ID in token_ids or THINK_END_TOKEN_ID in token_ids
    ):
        return True
    return bool(_EXPLICIT_THINK_TAG_RE.search(text))


def extract_last_boxed(text: str) -> str | None:
    """Extract the balanced content inside the last `\\boxed{...}` or `\\fbox{...}` span."""
    idx = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if idx < 0:
        return None
    brace_start = text.find("{", idx)
    if brace_start < 0:
        return None
    depth = 0
    for pos in range(brace_start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : pos].strip()
    return None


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


def verify_math_answer(response: str, gold_answer: str, *, rel_tol: float = 1e-4) -> float:
    """Verify closed-form or numeric math response (`1.0` exact/equivalent, `0.0` wrong)."""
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
        m = re.search(r"(?:answer\s*(?:is|=|:))\s*([^\n]+)$", tail, re.IGNORECASE)
        pred_raw = m.group(1).strip() if m else tail

    pred_clean = _clean_latex_math(pred_raw)
    gold_clean = _clean_latex_math(gold_raw)
    if not pred_clean or len(pred_clean) > 256:
        return 0.0
    if pred_clean.lower() == gold_clean.lower():
        return 1.0

    f_pred = _try_float(pred_clean)
    f_gold = _try_float(gold_clean)
    if f_pred is not None and f_gold is not None:
        if math.isclose(f_pred, f_gold, rel_tol=rel_tol, abs_tol=1e-6):
            return 1.0
        return 0.0

    try:
        e_pred = parse_expr(pred_clean, transformations=_SYMPY_TRANSFORMS, evaluate=True)
        e_gold = parse_expr(gold_clean, transformations=_SYMPY_TRANSFORMS, evaluate=True)
        diff = sympy.simplify(e_pred - e_gold)
        if diff == 0:
            return 1.0
        if not diff.free_symbols:
            val = complex(diff.evalf())
            if abs(val) <= 1e-6:
                return 1.0
    except Exception:
        return 0.0
    return 0.0


def verify_short_qa_or_mcq(
    response: str,
    gold_answer: str,
    *,
    numeric_rel_tol: float = 0.01,
) -> float:
    """Verify ChartQA / TabMWP / VQA / MCQ answers deterministically."""
    if has_explicit_cot_leak(response):
        return 0.0
    gold = gold_answer.strip().rstrip(".")
    pred = (extract_last_boxed(response) or response).strip().rstrip(".")
    if not gold or not pred:
        return 0.0

    # Single-letter multiple-choice check (A-F)
    if len(gold) == 1 and gold.upper() in "ABCDEF":
        direct = pred.strip("(). ")
        if len(direct) == 1 and direct.upper() == gold.upper():
            return 1.0
        m = _MCQ_LETTER_RE.search(pred)
        if m and m.group(1).upper() == gold.upper():
            return 1.0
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
        if image_width > 0 and image_height > 0 and image_width != 1000.0:
            # Standard `<|box_start|>` uses [0, 1000] normalized grid
            x1, x2 = x1 / 1000.0, x2 / 1000.0
            y1, y2 = y1 / 1000.0, y2 / 1000.0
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


def verify_bbox_grounding(
    response: str,
    gold_box_norm: list[float] | tuple[float, float, float, float],
    *,
    iou_threshold: float = 0.5,
    continuous_shaping: bool = False,
) -> float:
    """Verify grounded `<|box_start|>...<|box_end|>` prediction against `[0, 1]` normalized gold box."""
    if has_explicit_cot_leak(response) or len(gold_box_norm) != 4:
        return 0.0
    pred_box = parse_predicted_bbox(response)
    if pred_box is None:
        return 0.0
    gx1, gy1, gx2, gy2 = (float(v) for v in gold_box_norm)
    iou = compute_box_iou(pred_box, (gx1, gy1, gx2, gy2))
    if continuous_shaping:
        return iou if iou >= iou_threshold else 0.0
    return 1.0 if iou >= iou_threshold else 0.0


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
    """Execute candidate Python solution + deterministic `test_code` in an isolated temp directory."""
    if has_explicit_cot_leak(response):
        return 0.0
    solution = extract_code_block(response)
    if not solution or not test_code.strip():
        return 0.0
    exe = python_bin or sys.executable
    with tempfile.TemporaryDirectory() as tmp:
        script_path = Path(tmp) / "check_solution.py"
        script_path.write_text(f"{solution}\n\n{test_code}\n", encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        try:
            proc = subprocess.run(
                [exe, "-I", "-B", str(script_path)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except (subprocess.TimeoutExpired, OSError):
            return 0.0
    return 1.0 if proc.returncode == 0 else 0.0


def _resolve_mathlib_lean_path(mathlib_dir: Path = DEFAULT_MATHLIB_DIR) -> str | None:
    global _CACHED_LEAN_PATH
    if _CACHED_LEAN_PATH is not None:
        return _CACHED_LEAN_PATH or None
    lake_bin = Path("/home/xkq/.elan/bin/lake")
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


def verify_lean4_proof(
    response: str,
    *,
    required_header: str | None = None,
    timeout_seconds: float = 12.0,
) -> float:
    """Verify Lean 4 proof via zero `sorry`/`admit` check + `lean` kernel typecheck."""
    if has_explicit_cot_leak(response):
        return 0.0
    blocks = _LEAN_BLOCK_RE.findall(response)
    code = (blocks[-1] if blocks else extract_code_block(response)).strip()
    if not code or has_lean_sorry_or_admit(code):
        return 0.0
    if not any(kw in code for kw in ("theorem ", "lemma ", "example ", "def ")):
        return 0.0
    if required_header and required_header.strip() not in code:
        return 0.0

    lean_bin = DEFAULT_LEAN_BIN if DEFAULT_LEAN_BIN.is_file() else FALLBACK_LEAN_BIN
    if not lean_bin.is_file():
        raise FileNotFoundError(f"Lean 4 binary not found at {lean_bin}")

    env = dict(os.environ)
    if "import Mathlib" in code or "import Aesop" in code:
        lean_path = _resolve_mathlib_lean_path()
        if lean_path:
            env["LEAN_PATH"] = lean_path

    with tempfile.NamedTemporaryFile("w", suffix=".lean", encoding="utf-8", delete=False) as tmp:
        tmp.write(code + "\n")
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [str(lean_bin), str(tmp_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return 0.0
    finally:
        tmp_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        return 0.0
    # Reject proofs that emit `declaration uses 'sorry'` warnings
    if "uses 'sorry'" in proc.stdout or "uses 'sorry'" in proc.stderr:
        return 0.0
    return 1.0


def score_verifiable_task(
    task: dict[str, Any],
    response_text: str,
    response_token_ids: list[int] | tuple[int, ...] | None = None,
) -> float:
    """Dispatch a prompt descriptor (`verifier` field) to its deterministic verifier."""
    if has_explicit_cot_leak(response_text, response_token_ids):
        return 0.0
    kind = str(task.get("verifier") or "math").lower()
    if kind in ("math", "numeric"):
        return verify_math_answer(response_text, str(task.get("gold_answer") or ""))
    if kind in ("mcq", "short_qa", "chartqa", "vqa"):
        return verify_short_qa_or_mcq(response_text, str(task.get("gold_answer") or ""))
    if kind == "bbox":
        return verify_bbox_grounding(
            response_text,
            task["gold_bbox"],
            iou_threshold=float(task.get("iou_threshold", 0.5)),
        )
    if kind == "code_test":
        return verify_python_unit_tests(
            response_text,
            str(task.get("test_code") or ""),
            timeout_seconds=float(task.get("timeout_seconds", 4.0)),
        )
    if kind == "lean4":
        return verify_lean4_proof(
            response_text,
            required_header=task.get("required_header"),
            timeout_seconds=float(task.get("timeout_seconds", 12.0)),
        )
    raise ValueError(f"unsupported RLVR verifier type: {kind!r}")

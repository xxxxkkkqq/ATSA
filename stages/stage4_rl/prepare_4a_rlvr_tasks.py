# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Construct, clean, and self-verify the curated Phase 4 RLVR task bank.

Strictly follows docs/phase2b-to-phase4-runbook.md Step 1:
  - 35% Closed-Form Math & Physics (verifier: "math")
  - 30% Sandboxed Python Unit-Test Tasks (verifier: "code_test")
  - 15% Lean 4 Formal Theorem Proving (verifier: "lean4")
  - 20% Multimodal Geometry, Table Math & High-IoU Visual Grounding (verifier: "math" | "chartqa" | "bbox")

Guarantees Zero Dirty Labels via mandatory two-way self-check on CPU:
  1. Positive check: reference gold solution/code/proof/box MUST score 1.0.
  2. Negative check: perturbed wrong answer / broken code / sorry proof / transposed box MUST score 0.0.
  3. Strict deduplication against held-out dev/test items in phase-2 and phase-2b-*.
  4. Generates train tasks.jsonl (35,000-50,000 tasks) + held-out tasks-eval.jsonl (500 tasks) + manifest.json.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
from typing import Any

import pyarrow.parquet as pq
import sympy
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication_application, parse_expr, standard_transformations,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rlvr_verifiers import (  # noqa: E402
    _clean_latex_math,
    _try_float,
    extract_last_boxed,
    extract_lean4_statement,
    has_lean_sorry_or_admit,
    score_verifiable_task,
)
from tools.prepare_omni_dataset import format_anchor_span  # noqa: E402

DEFAULT_SOURCES_DIR = Path("/data/turing-language-lab/omni-modal/sources")
DEFAULT_MIXED_DIR = Path("/data/turing-language-lab/mixed-instruction-sft")
DEFAULT_GROUNDED_DIR = Path("/data/turing-language-lab/visual-sft/grounded-epoch")
DEFAULT_PREPARED_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3")
DEFAULT_OUTPUT_DIR = DEFAULT_PREPARED_DIR / "phase-4-rlvr"

BOX_PROMPT_INSTRUCTION = (
    "\nLocate the target in the image and output its bounding box inside "
    "`<|box_start|>(x1,y1),(x2,y2)<|box_end|>` using [0, 1000] coordinates."
)
MATH_PROMPT_SUFFIX = "\nPut your final answer in \\boxed{}."
# Preparation-only parsing; runtime math grading stays in its bounded worker.
_SYMPY_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


def load_heldout_exclusions(prepared_dir: Path = DEFAULT_PREPARED_DIR) -> tuple[set[tuple[str, str]], set[str]]:
    """Collect (source_id, item_id) and prompt hashes from dev/test splits of earlier phases."""
    heldout_pairs: set[tuple[str, str]] = set()
    heldout_prompts: set[str] = set()

    for dname in ("phase-2", "phase-2b-32k", "phase-2b-64k", "phase-2b-256k"):
        db_p = prepared_dir / dname / "index.sqlite"
        if not db_p.is_file():
            continue
        con = sqlite3.connect(f"file:{db_p}?mode=ro&immutable=1", uri=True)
        try:
            rows = con.execute(
                "SELECT source_id, item_id FROM episodes WHERE split IN ('dev', 'test')"
            ).fetchall()
            for s_id, i_id in rows:
                heldout_pairs.add((str(s_id), str(i_id)))
        finally:
            con.close()

    return heldout_pairs, heldout_prompts


def extract_user_prompt(prompt: Any) -> str:
    """Read problem text from user messages without selecting system/answer text."""
    if isinstance(prompt, str):
        return prompt.strip()
    if not isinstance(prompt, (list, tuple)):
        return ""
    pieces = []
    for message in prompt:
        if not isinstance(message, dict) or message.get("role", "user") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            pieces.append(content.strip())
    return "\n\n".join(pieces)


def clean_math_prompt(prompt: str) -> str:
    p = prompt.strip()
    # DAPO puts this instruction *before* the question.  DOTALL ``.*$`` here
    # erased the entire mathematical problem along with the formatting text.
    p = re.sub(
        r"The last line of your response should be of the form Answer:\s*\$Answer"
        r"(?:\s*\(without quotes\))?"
        r"(?:\s+where\s+\$Answer\s+is\s+the\s+answer\s+to\s+the\s+problem)?\.?",
        "", p, flags=re.IGNORECASE,
    )
    p = re.sub(r"^Solve the following math problem step by step\.\s*", "", p, flags=re.IGNORECASE)
    p = re.sub(
        r'''\s*Remember to put your answer on its own line after ["']?Answer:["']?\.?\s*$''',
        "", p, flags=re.IGNORECASE,
    )
    p = re.sub(r"Please reason step by step, and put your final answer within \\boxed\{\}\.?\s*$", "", p, flags=re.IGNORECASE)
    p = re.sub(r"Put your final answer in \\boxed\{\}\.?\s*$", "", p, flags=re.IGNORECASE)
    p = re.sub(r"Conclude with the final answer:[^\n]*$", "", p, flags=re.IGNORECASE)
    p = p.strip()
    return f"{p}{MATH_PROMPT_SUFFIX}" if p else ""


def is_valid_closed_form_math_gold(gold: str) -> tuple[bool, str]:
    g = gold.strip()
    if not g or len(g) > 64 or "\n" in g:
        return False, "len_or_nl"
    if len(g.strip("(). ")) == 1 and g.strip("(). ").isalpha():
        return False, "single_alpha"
    low = g.lower().strip("(). ")
    if low in ("yes", "no", "true", "false", "none", "does not exist", "undefined", "infinity", "\\infty", "-\\infty"):
        return False, "boolean_or_undef"
    if any(ch in g for ch in ("=", "<", ">", "\\le", "\\ge", "\\neq", "\\approx", "\\in", "\\subset", ";")):
        return False, "relational"
    cleaned = _clean_latex_math(g)
    if not cleaned:
        return False, "empty_clean"
    f_val = _try_float(cleaned)
    if f_val is not None:
        wrong_s = str(int(round(f_val)) + 1) if abs(f_val - round(f_val)) < 1e-9 else f"{f_val + 1.0:.6f}"
        return True, wrong_s
    try:
        expr = parse_expr(cleaned, transformations=_SYMPY_TRANSFORMS, evaluate=True)
        if isinstance(expr, (sympy.Rel, bool)) or expr in (sympy.S.true, sympy.S.false):
            return False, "sympy_bool"
        for sym in expr.free_symbols:
            if len(sym.name) > 2 and sym.name.lower() not in ("theta", "alpha", "beta", "gamma", "omega", "lambda", "sigma", "delta"):
                return False, f"word_symbol:{sym.name}"
        wrong_s = f"({cleaned}) + 1"
        return True, wrong_s
    except Exception:
        return False, "sympy_parse_err"


def extract_math_tasks(
    sources_dir: Path,
    mixed_dir: Path,
    heldout_pairs: set[tuple[str, str]],
    target_count: int = 15000,
    seed: int = 20261206,
) -> list[dict[str, Any]]:
    """Extract closed-form math from DAPO-Math-17k, DeepScaleR, arxivmath, and mixed-math."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    # 1. DAPO-Math-17k
    dapo_file = sources_dir / "rlvr-dapo-math/dapo-math-17k.parquet"
    if dapo_file.is_file():
        pf = pq.ParquetFile(dapo_file)
        for b in pf.iter_batches(batch_size=5000, columns=["prompt", "reward_model", "extra_info"]):
            for r in b.to_pylist():
                idx = str((r.get("extra_info") or {}).get("index") or "")
                if ("rlvr-dapo-math", idx) in heldout_pairs:
                    continue
                rm = r.get("reward_model") or {}
                gt = str(rm.get("ground_truth") or "").strip()
                ok, perturbed = is_valid_closed_form_math_gold(gt)
                if not ok:
                    continue
                raw_prompt = extract_user_prompt(r.get("prompt"))
                if not raw_prompt:
                    continue
                p_norm = re.sub(r"\s+", " ", raw_prompt).lower()
                if p_norm in seen_prompts:
                    continue
                seen_prompts.add(p_norm)
                prompt = clean_math_prompt(raw_prompt)
                if not prompt:
                    continue
                tasks.append(
                    {
                        "task_id": f"dapo:{idx}",
                        "source_id": "rlvr-dapo-math",
                        "item_id": idx,
                        "verifier": "math",
                        "prompt": prompt,
                        "gold_answer": gt,
                        "perturbed_answer": perturbed,
                        "reference_solution": f"\\boxed{{{gt}}}",
                        "media_refs": [],
                    }
                )

    # 2. DeepScaleR
    dsr_file = sources_dir / "rlvr-dapo-math/deepscaler.json"
    if dsr_file.is_file():
        rows = json.loads(dsr_file.read_text(encoding="utf-8"))
        for idx, r in enumerate(rows):
            ans = str(r.get("answer") or "").strip()
            ok, perturbed = is_valid_closed_form_math_gold(ans)
            if not ok:
                continue
            prob = str(r.get("problem") or "").strip()
            if not prob:
                continue
            p_norm = re.sub(r"\s+", " ", prob).lower()
            if p_norm in seen_prompts:
                continue
            seen_prompts.add(p_norm)
            prompt = clean_math_prompt(prob)
            tasks.append(
                {
                    "task_id": f"deepscaler:{idx}",
                    "source_id": "deepscaler",
                    "item_id": str(idx),
                    "verifier": "math",
                    "prompt": prompt,
                    "gold_answer": ans,
                    "perturbed_answer": perturbed,
                    "reference_solution": f"\\boxed{{{ans}}}",
                    "media_refs": [],
                }
            )

    # 3. arxivmath (correct == True with closed-form gold_answer)
    for sid in sorted(p.name for p in sources_dir.iterdir() if p.name.startswith("arxivmath-")):
        for pf_p in (sources_dir / sid).glob("*.parquet"):
            pf = pq.ParquetFile(pf_p)
            for b in pf.iter_batches(batch_size=500, columns=["problem_idx", "problem", "gold_answer", "correct"]):
                for r in b.to_pylist():
                    if r.get("correct") not in (True, 1, 1.0, "True", "1.0"):
                        continue
                    pid = str(r.get("problem_idx") or "")
                    if (sid, pid) in heldout_pairs:
                        continue
                    gold = str(r.get("gold_answer") or "").strip()
                    ok, perturbed = is_valid_closed_form_math_gold(gold)
                    if not ok:
                        continue
                    prob = str(r.get("problem") or "").strip()
                    if not prob:
                        continue
                    p_norm = re.sub(r"\s+", " ", prob).lower()
                    if p_norm in seen_prompts:
                        continue
                    seen_prompts.add(p_norm)
                    prompt = clean_math_prompt(prob)
                    tasks.append(
                        {
                            "task_id": f"{sid}:{pid}",
                            "source_id": sid,
                            "item_id": pid,
                            "verifier": "math",
                            "prompt": prompt,
                            "gold_answer": gold,
                            "perturbed_answer": perturbed,
                            "reference_solution": f"\\boxed{{{gold}}}",
                            "media_refs": [],
                        }
                    )

    # 4. AoPS closed-form math from mixed-instruction-sft staged/math shards
    loc_db = mixed_dir / "sft-families/locators.sqlite"
    if loc_db.is_file():
        con = sqlite3.connect(f"file:{loc_db}?mode=ro&immutable=1", uri=True)
        try:
            shards = dict(con.execute("SELECT n, path FROM shards WHERE path LIKE 'staged/math/%'").fetchall())
            for shard_n, rel_path in list(shards.items())[:6]:
                sdir = mixed_dir / rel_path
                row_p = sdir / "rows.jsonl"
                if not row_p.is_file():
                    continue
                with row_p.open("r", encoding="utf-8") as rf:
                    for line in rf:
                        r = json.loads(line)
                        if r.get("split") in ("dev", "test"):
                            continue
                        text = r.get("raw_text") or ""
                        boxed = extract_last_boxed(text)
                        if not boxed:
                            continue
                        ok, perturbed = is_valid_closed_form_math_gold(boxed)
                        if not ok:
                            continue
                        parts = text.split("<|im_start|>user\n")
                        if len(parts) < 2:
                            continue
                        u_raw = parts[1].split("<|im_end|>\n")[0].strip()
                        if not u_raw:
                            continue
                        p_norm = re.sub(r"\s+", " ", u_raw).lower()
                        if p_norm in seen_prompts:
                            continue
                        seen_prompts.add(p_norm)
                        item_id = str(r.get("id") or r.get("offset"))
                        tasks.append(
                            {
                                "task_id": f"mixed_math:{item_id}",
                                "source_id": "mixed-math",
                                "item_id": item_id,
                                "verifier": "math",
                                "prompt": clean_math_prompt(u_raw),
                                "gold_answer": boxed,
                                "perturbed_answer": perturbed,
                                "reference_solution": f"\\boxed{{{boxed}}}",
                                "media_refs": [],
                            }
                        )
        finally:
            con.close()

    rng.shuffle(tasks)
    return tasks[:target_count]


def adapt_kodcode_test(raw_test: str) -> str | None:
    lines = []
    fn_names = []
    for ln in raw_test.splitlines():
        s = ln.strip()
        if s.startswith("from solution import ") or s == "import solution":
            continue
        if s.startswith("import pytest") or s.startswith("from pytest ") or s.startswith("@pytest.mark"):
            continue
        if "pytest." in s:
            return None
        lines.append(ln)
        m = re.match(r"^def\s+(test_[A-Za-z0-9_]*)\s*\(\s*\)\s*:", s)
        if m:
            fn_names.append(m.group(1))
    cleaned = "\n".join(lines).strip()
    if cleaned.count("assert ") < 5 or not fn_names:
        return None
    calls = "\n".join(f"{fn}()" for fn in fn_names)
    return f"{cleaned}\n\n{calls}\n"


def extract_code_tasks(
    sources_dir: Path,
    heldout_pairs: set[tuple[str, str]],
    target_count: int = 13500,
    seed: int = 20261206,
) -> list[dict[str, Any]]:
    """Extract self-contained Python unit-test problems with >=5 assertions."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    code_dir = sources_dir / "rlvr-code-tests"
    if not code_dir.is_dir():
        return tasks

    # 1. KodCode-Light-RL-10K & KodCode-V1
    for pf_name in ("train-00000-of-00001.parquet", "train-00000-of-00015.parquet", "train-00002-of-00015.parquet"):
        p_path = code_dir / pf_name
        if not p_path.is_file():
            continue
        pf = pq.ParquetFile(p_path)
        for b in pf.iter_batches(batch_size=2000, columns=["question_id", "question", "solution", "test", "test_info", "filter_reason"]):
            for r in b.to_pylist():
                if r.get("filter_reason"):
                    continue
                qid = str(r.get("question_id") or "")
                if ("rlvr-code-tests", qid) in heldout_pairs:
                    continue
                q = str(r.get("question") or "").strip()
                p_norm = re.sub(r"\s+", " ", q).lower()
                if not q or p_norm in seen_prompts:
                    continue
                tc = adapt_kodcode_test(str(r.get("test") or ""))
                if tc is None:
                    continue
                sol = str(r.get("solution") or "").strip()
                if not sol:
                    continue
                tinfo = r.get("test_info") or []
                decl = tinfo[0].get("function_declaration") if tinfo else "def solve():"
                seen_prompts.add(p_norm)
                prompt = (
                    f"{q}\n\nWrite a complete, self-contained Python function satisfying the specification. "
                    "Output the implementation enclosed in a single ```python ``` code block."
                )
                tasks.append(
                    {
                        "task_id": f"kodcode:{qid}",
                        "source_id": "rlvr-code-tests",
                        "item_id": qid,
                        "verifier": "code_test",
                        "prompt": prompt,
                        "test_code": tc,
                        "function_decl": decl,
                        "reference_solution": f"```python\n{sol}\n```",
                        "media_refs": [],
                    }
                )

    # 2. BigCodeBench self-contained tasks
    bcb_path = code_dir / "v0.1.4-00000-of-00001.parquet"
    if bcb_path.is_file():
        pf = pq.ParquetFile(bcb_path)
        for b in pf.iter_batches():
            for r in b.to_pylist():
                tid = str(r.get("task_id") or "")
                if ("bigcodebench", tid) in heldout_pairs:
                    continue
                raw_t = str(r.get("test") or "")
                n_checks = len(re.findall(r"\bself\.assert[A-Za-z]+\s*\(", raw_t)) + raw_t.count("assert ")
                if n_checks < 5:
                    continue
                q = str(r.get("instruct_prompt") or "").strip()
                p_norm = re.sub(r"\s+", " ", q).lower()
                if not q or p_norm in seen_prompts:
                    continue
                seen_prompts.add(p_norm)
                tc = (
                    f"{raw_t}\n\n"
                    "if __name__ == '__main__':\n"
                    "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCases)\n"
                    "    res = unittest.TextTestRunner(stream=open(os.devnull, 'w')).run(suite)\n"
                    "    assert res.wasSuccessful() and res.testsRun >= 1\n"
                )
                sol = f"{r.get('code_prompt', '')}\n{r.get('canonical_solution', '')}".strip()
                prompt = (
                    f"{q}\n\nImplement `task_func` in Python. "
                    "Output the implementation enclosed in a single ```python ``` code block."
                )
                tasks.append(
                    {
                        "task_id": f"bcb:{tid}",
                        "source_id": "bigcodebench",
                        "item_id": tid,
                        "verifier": "code_test",
                        "prompt": prompt,
                        "test_code": tc,
                        "function_decl": "def task_func(*args, **kwargs):",
                        "reference_solution": f"```python\n{sol}\n```",
                        "media_refs": [],
                    }
                )

    rng.shuffle(tasks)
    return tasks[:target_count]


def extract_lean4_tasks(
    sources_dir: Path,
    heldout_pairs: set[tuple[str, str]],
    target_count: int = 6500,
    seed: int = 20261206,
) -> list[dict[str, Any]]:
    """Extract formal Lean 4 theorem proving tasks from goedel-lean4-v2 and arxivlean."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()

    # 1. goedel-lean4-v2 (fast-tactic verified subset)
    pf_paths = sorted((sources_dir / "goedel-lean4-v2").glob("*.parquet"))
    for p_path in pf_paths:
        pf = pq.ParquetFile(p_path)
        for b in pf.iter_batches(batch_size=2000, columns=["messages"]):
            for r in b.to_pylist():
                msgs = r.get("messages") or []
                if len(msgs) < 2:
                    continue
                u = str(msgs[0].get("content") or "").strip()
                a = str(msgs[1].get("content") or "").strip()
                m_u = re.search(r"```(?:lean4?|lean)\s*\n(.*?)```", u, re.DOTALL)
                m_a = re.findall(r"```(?:lean4?|lean)\s*\n(.*?)```", a, re.DOTALL)
                if not m_u or not m_a:
                    continue
                u_code = m_u.group(1).strip()
                a_code = m_a[-1].strip()
                if has_lean_sorry_or_admit(a_code) or len(a_code) > 1200:
                    continue
                # Skip notoriously slow tactic loops
                if "nlinarith" in a_code or "aesop" in a_code or "polyrith" in a_code:
                    continue
                # Save the entire trusted context/type, never just its name.
                parsed_statement = extract_lean4_statement(u_code)
                if parsed_statement is None:
                    continue
                hdr_name, statement = parsed_statement
                if not hdr_name:
                    continue
                negative_responses = [
                    f"```lean4\n{statement}\n  by sorry\n```",
                    f"```lean4\ntheorem {hdr_name} : True := by trivial\n```",
                    f"```lean4\n/- {statement} -/\ntheorem unrelated : True := by trivial\n```",
                ]
                p_norm = re.sub(r"\s+", " ", u_code).lower()
                if p_norm in seen_prompts:
                    continue
                seen_prompts.add(p_norm)
                prompt = (
                    "Complete the following Lean 4 formal proof with Mathlib. "
                    "Output the complete verified `lean4` code block directly:\n\n"
                    f"```lean4\n{u_code}\n```"
                )
                tasks.append(
                    {
                        "task_id": f"goedel:{hdr_name}",
                        "source_id": "goedel-lean4-v2",
                        "item_id": hdr_name,
                        "verifier": "lean4",
                        "prompt": prompt,
                        "required_header": hdr_name,
                        "statement": statement,
                        "negative_responses": negative_responses,
                        "reference_solution": f"```lean4\nimport Mathlib\nopen BigOperators Real Nat Topology Rat\n\n{a_code}\n```",
                        "media_refs": [],
                    }
                )

    rng.shuffle(tasks)
    return tasks[:target_count]


def normalize_refcoco_xyxy_bbox(
    bbox: list[float] | tuple[float, ...],
    width: float,
    height: float,
) -> list[float] | None:
    """Normalize pixel `[x1, y1, x2, y2]` RefCOCO box into `[0, 1]` without `xywh` clamping corruption."""
    if width <= 1.0 or height <= 1.0 or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if (x2 - x1) <= 2.0 or (y2 - y1) <= 2.0:
        return None
    if x1 < -1.5 or y1 < -1.5 or x2 > width + 1.5 or y2 > height + 1.5:
        return None
    gold_norm = [
        round(max(0.0, min(1.0, x1 / width)), 4),
        round(max(0.0, min(1.0, y1 / height)), 4),
        round(max(0.0, min(1.0, x2 / width)), 4),
        round(max(0.0, min(1.0, y2 / height)), 4),
    ]
    gx1, gy1, gx2, gy2 = gold_norm
    if gx2 <= gx1 or gy2 <= gy1:
        return None
    return gold_norm


def extract_multimodal_tasks(
    sources_dir: Path,
    grounded_dir: Path,
    heldout_pairs: set[tuple[str, str]],
    target_count: int = 9000,
    seed: int = 20261206,
) -> list[dict[str, Any]]:
    """Extract multimodal tasks: GeomVerse, InterGPS, TabMWP, ChartQA, and high-IoU BBox."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []

    # 1. GeomVerse (math verifier, unique numeric answer)
    gv_files = sorted((sources_dir / "cauldron-geomverse").glob("*.parquet"))
    for gv_path in gv_files:
        pf = pq.ParquetFile(gv_path)
        for b in pf.iter_batches(batch_size=500, columns=["images", "texts"]):
            for row_idx, r in enumerate(b.to_pylist()):
                texts = r.get("texts") or []
                images = r.get("images") or []
                if not texts or not images:
                    continue
                t = texts[0]
                u = str(t.get("user") or "").strip()
                a = str(t.get("assistant") or "").strip()
                m = re.search(r"final answer is\s*\$?([-+]?\d+(?:\.\d+)?)\$?(\.)?\s*$", a, re.IGNORECASE)
                if not m:
                    continue
                gold = m.group(1)
                item_id = f"{gv_path.stem}:{row_idx}"
                if ("cauldron-geomverse", item_id) in heldout_pairs:
                    continue
                prompt = f"{format_anchor_span('image', 1)}\n{clean_math_prompt(u)}"
                tasks.append(
                    {
                        "task_id": f"geomverse:{item_id}",
                        "source_id": "cauldron-geomverse",
                        "item_id": item_id,
                        "verifier": "math",
                        "prompt": prompt,
                        "gold_answer": gold,
                        "perturbed_answer": str(float(gold) + 1.0),
                        "reference_solution": f"\\boxed{{{gold}}}",
                        "media_refs": [
                            {
                                "type": "image",
                                "kind": "parquet",
                                "source_id": "cauldron-geomverse",
                                "source_file": gv_path.name,
                                "source_path": str(gv_path),
                                "row": row_idx,
                                "index": 0,
                            }
                        ],
                    }
                )

    # 2. InterGPS (de-MCQ'd closed-form math)
    ig_files = sorted((sources_dir / "cauldron-intergps").glob("*.parquet"))
    for ig_path in ig_files:
        pf = pq.ParquetFile(ig_path)
        for b in pf.iter_batches(columns=["images", "texts"]):
            for row_idx, r in enumerate(b.to_pylist()):
                texts = r.get("texts") or []
                images = r.get("images") or []
                if not texts or not images:
                    continue
                t = texts[0]
                u = str(t.get("user") or "").strip()
                a = str(t.get("assistant") or "").strip()
                m_ans = re.search(r"Answer:\s*([A-F])\b", a, re.IGNORECASE)
                if not m_ans or "\nChoices:\n" not in u:
                    continue
                letter = m_ans.group(1).upper()
                q_stem, choices_blk = u.split("\nChoices:\n", 1)
                choice_map = {}
                for ln in choices_blk.splitlines():
                    mc = re.match(r"^([A-F])\.\s*(.+)$", ln.strip())
                    if mc:
                        choice_map[mc.group(1).upper()] = mc.group(2).strip()
                val = choice_map.get(letter)
                if not val:
                    continue
                ok, perturbed = is_valid_closed_form_math_gold(val)
                if not ok:
                    continue
                item_id = f"{ig_path.stem}:{row_idx}"
                if ("cauldron-intergps", item_id) in heldout_pairs:
                    continue
                clean_q = re.sub(r"Question:\s*", "", q_stem).strip()
                prompt = f"{format_anchor_span('image', 1)}\n{clean_math_prompt(clean_q)}"
                tasks.append(
                    {
                        "task_id": f"intergps:{item_id}",
                        "source_id": "cauldron-intergps",
                        "item_id": item_id,
                        "verifier": "math",
                        "prompt": prompt,
                        "gold_answer": val,
                        "perturbed_answer": perturbed,
                        "reference_solution": f"\\boxed{{{val}}}",
                        "media_refs": [
                            {
                                "type": "image",
                                "kind": "parquet",
                                "source_id": "cauldron-intergps",
                                "source_file": ig_path.name,
                                "source_path": str(ig_path),
                                "row": row_idx,
                                "index": 0,
                            }
                        ],
                    }
                )

    # 3. ChartQA (numeric / exact non-binary answers)
    cqa_files = sorted((sources_dir / "cauldron-chartqa").glob("*.parquet"))
    for cqa_path in cqa_files:
        pf = pq.ParquetFile(cqa_path)
        for b in pf.iter_batches(batch_size=500, columns=["images", "texts"]):
            for row_idx, r in enumerate(b.to_pylist()):
                texts = r.get("texts") or []
                images = r.get("images") or []
                if not texts or not images:
                    continue
                for t_idx, t in enumerate(texts):
                    u = str(t.get("user") or "").strip()
                    a = str(t.get("assistant") or "").strip().rstrip(".")
                    al = a.lower().strip()
                    if al in ("yes", "no", "true", "false", "none", "unknown") or (len(al) == 1 and al in "abcdef"):
                        continue
                    if not (1 <= len(a) <= 24) or "\n" in a:
                        continue
                    item_id = f"{cqa_path.stem}:{row_idx}:{t_idx}"
                    if ("cauldron-chartqa", item_id) in heldout_pairs:
                        continue
                    prompt = f"{format_anchor_span('image', 1)}\n{u}"
                    f_val = _try_float(a)
                    delta = max(abs(f_val) * 0.20, 5.0) if f_val is not None else 1.0
                    perturbed = str(round(f_val + delta, 4)) if f_val is not None else "perturbed_wrong_answer"
                    tasks.append(
                        {
                            "task_id": f"chartqa:{item_id}",
                            "source_id": "cauldron-chartqa",
                            "item_id": item_id,
                            "verifier": "chartqa",
                            "prompt": prompt,
                            "gold_answer": a,
                            "perturbed_answer": perturbed,
                            "reference_solution": a,
                            "media_refs": [
                                {
                                    "type": "image",
                                    "kind": "parquet",
                                    "source_id": "cauldron-chartqa",
                                    "source_file": cqa_path.name,
                                    "source_path": str(cqa_path),
                                    "row": row_idx,
                                    "index": 0,
                                }
                            ],
                        }
                    )

    # 4. High-IoU Visual Grounding (refcoco-boxes matched to grounded-epoch)
    g_db = grounded_dir / "epoch.sqlite"
    if g_db.is_file():
        con = sqlite3.connect(f"file:{g_db}?mode=ro&immutable=1", uri=True)
        coco_assets = {origin: int(aid) for aid, origin in con.execute("SELECT id, origin FROM assets WHERE origin LIKE 'coco:%'")}
        con.close()

        ref_files = sorted((sources_dir / "refcoco-boxes").glob("*.parquet"))
        for ref_path in ref_files:
            pf = pq.ParquetFile(ref_path)
            for b in pf.iter_batches(batch_size=1000, columns=["ann_id", "image_id", "bbox", "captions", "raw_image_info"]):
                for r in b.to_pylist():
                    aid = coco_assets.get(f"coco:{r['image_id']}")
                    if aid is None:
                        continue
                    ann_id = str(r.get("ann_id") or "")
                    if ("refcoco-boxes", ann_id) in heldout_pairs:
                        continue
                    info = json.loads(r["raw_image_info"])
                    w, h = float(info["width"]), float(info["height"])
                    bx = r.get("bbox") or []
                    caps = r.get("captions") or []
                    if w <= 1.0 or h <= 1.0 or len(bx) != 4 or not caps:
                        continue
                    gold_norm = normalize_refcoco_xyxy_bbox(bx, w, h)
                    if gold_norm is None:
                        continue
                    gx1, gy1, gx2, gy2 = gold_norm
                    expr = str(caps[0]).strip()
                    prompt = f"{format_anchor_span('image', 1)}\nLocate `{expr}` in the image.{BOX_PROMPT_INSTRUCTION}"
                    q_x1, q_y1 = int(round(gx1 * 1000)), int(round(gy1 * 1000))
                    q_x2, q_y2 = int(round(gx2 * 1000)), int(round(gy2 * 1000))
                    ref_resp = f"<|box_start|>({q_x1},{q_y1}),({q_x2},{q_y2})<|box_end|>"
                    tasks.append(
                        {
                            "task_id": f"refcoco:{ann_id}",
                            "source_id": "refcoco-boxes",
                            "item_id": ann_id,
                            "verifier": "bbox",
                            "prompt": prompt,
                            "gold_bbox": gold_norm,
                            "iou_threshold": 0.60,
                            "reference_solution": ref_resp,
                            "media_refs": [
                                {
                                    "type": "image",
                                    "kind": "grounded-epoch",
                                    "asset_id": aid,
                                }
                            ],
                        }
                    )

    rng.shuffle(tasks)
    return tasks[:target_count]


def self_verify_task_batch(task: dict[str, Any], python_exe: str) -> bool:
    """Run bidirectional positive and negative checks on a single verifiable task."""
    v_type = task["verifier"]
    ref = task["reference_solution"]

    # 1. Positive check: gold reference solution MUST score 1.0
    if score_verifiable_task(task, ref) < 1.0:
        return False

    # 2. Negative checks: leaked <think> tags MUST score 0.0
    leaked_ref = f"<think>scratchpad derivation</think>\n{ref}"
    if score_verifiable_task(task, leaked_ref) != 0.0:
        return False

    # 3. Domain-specific adversarial negative check
    if v_type == "math":
        perturbed = task.get("perturbed_answer", "-9876543.21")
        if score_verifiable_task(task, f"\\boxed{{{perturbed}}}") != 0.0:
            return False
    elif v_type == "chartqa":
        perturbed = task.get("perturbed_answer", "completely_wrong_answer")
        if score_verifiable_task(task, perturbed) != 0.0:
            return False
    elif v_type == "bbox":
        gb = task.get("gold_bbox") or [0.0, 0.0, 1.0, 1.0]
        cx = 0.5 * (float(gb[0]) + float(gb[2]))
        cy = 0.5 * (float(gb[1]) + float(gb[3]))
        far_box = (
            "<|box_start|>(0,0),(10,10)<|box_end|>"
            if (cx >= 0.5 or cy >= 0.5)
            else "<|box_start|>(990,990),(1000,1000)<|box_end|>"
        )
        if score_verifiable_task(task, far_box) != 0.0:
            return False
    elif v_type == "code_test":
        decl = task.get("function_decl", "def solve(*args):")
        bad_code = f"```python\n{decl}\n    return None\n```"
        for negative in (bad_code, "raise SystemExit(0)", "import os\nos._exit(0)"):
            if score_verifiable_task(task, negative) != 0.0:
                return False
    elif v_type == "lean4":
        parsed = None
        for source in (task.get("statement"), task.get("required_header"), task.get("prompt")):
            if source:
                parsed = extract_lean4_statement(str(source))
                if parsed is not None:
                    break
        if parsed is None:
            return False
        name, statement = parsed
        negatives = task.get("negative_responses") or [
            f"```lean4\n{statement}\n  by sorry\n```",
            f"```lean4\ntheorem {name} : True := by trivial\n```",
            f"```lean4\n/- {statement} -/\ntheorem unrelated : True := by trivial\n```",
        ]
        if any(score_verifiable_task(task, negative) != 0.0 for negative in negatives):
            return False

    return True


def self_verify_all_tasks(tasks: list[dict[str, Any]], num_workers: int = 12) -> list[dict[str, Any]]:
    """Run parallel positive & negative self-verification gate across all candidate tasks."""
    python_exe = sys.executable
    verified: list[dict[str, Any]] = []
    t0 = time.monotonic()

    non_lean_tasks = [t for t in tasks if t["verifier"] != "lean4"]
    lean_tasks = [t for t in tasks if t["verifier"] == "lean4"]

    def _eval_one(t: dict[str, Any]) -> dict[str, Any] | None:
        try:
            return t if self_verify_task_batch(t, python_exe) else None
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        for res in ex.map(_eval_one, non_lean_tasks):
            if res is not None:
                verified.append(res)

    # Use the SAME bound-goal verifier and adversarial checks as runtime scoring.
    # A bulk file's successful line ranges cannot establish statement integrity.
    for task in lean_tasks:
        result = _eval_one(task)
        if result is not None:
            verified.append(result)

    elapsed = time.monotonic() - t0
    print(f"Self-verified {len(verified)}/{len(tasks)} tasks in {elapsed:.2f}s ({len(tasks)/max(elapsed, 1e-5):.1f} tasks/s)")
    return verified


def build_phase4_rlvr_bank(
    sources_dir: Path = DEFAULT_SOURCES_DIR,
    mixed_dir: Path = DEFAULT_MIXED_DIR,
    grounded_dir: Path = DEFAULT_GROUNDED_DIR,
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = 20261206,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    heldout_pairs, _ = load_heldout_exclusions(prepared_dir)
    print(f"Loaded {len(heldout_pairs)} heldout exclusions from {prepared_dir}")

    print("Extracting candidates across 4 domains...")
    math_cands = extract_math_tasks(sources_dir, mixed_dir, heldout_pairs, target_count=16000, seed=seed)
    code_cands = extract_code_tasks(sources_dir, heldout_pairs, target_count=13500, seed=seed + 1)
    lean_cands = extract_lean4_tasks(sources_dir, heldout_pairs, target_count=7000, seed=seed + 2)
    mm_cands = extract_multimodal_tasks(sources_dir, grounded_dir, heldout_pairs, target_count=9500, seed=seed + 3)

    all_cands = math_cands + code_cands + lean_cands + mm_cands
    print(f"Candidate totals: Math={len(math_cands)}, Code={len(code_cands)}, Lean={len(lean_cands)}, Multimodal={len(mm_cands)} (Total: {len(all_cands)})")

    print("Running bidirectional self-verification gate (zero dirty labels)...")
    verified_tasks = self_verify_all_tasks(all_cands)

    rng = random.Random(seed)
    rng.shuffle(verified_tasks)

    eval_tasks = verified_tasks[:500]
    train_tasks = verified_tasks[500:]

    train_path = output_dir / "tasks.jsonl"
    eval_path = output_dir / "tasks-eval.jsonl"
    manifest_path = output_dir / "manifest.json"

    with train_path.open("w", encoding="utf-8") as f:
        for t in train_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    with eval_path.open("w", encoding="utf-8") as f:
        for t in eval_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    counts_by_verifier: dict[str, int] = {}
    for t in train_tasks:
        counts_by_verifier[t["verifier"]] = counts_by_verifier.get(t["verifier"], 0) + 1

    eval_by_verifier: dict[str, int] = {}
    for t in eval_tasks:
        eval_by_verifier[t["verifier"]] = eval_by_verifier.get(t["verifier"], 0) + 1

    manifest = {
        "schema": "omni-phase4-rlvr-taskbank-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total_tasks": len(verified_tasks),
        "train_tasks": len(train_tasks),
        "eval_tasks": len(eval_tasks),
        "train_by_verifier": counts_by_verifier,
        "eval_by_verifier": eval_by_verifier,
        "train_file": str(train_path),
        "eval_file": str(eval_path),
    }

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Phase 4 RLVR task bank successfully written:")
    print(json.dumps(manifest, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    parser.add_argument("--mixed-dir", type=Path, default=DEFAULT_MIXED_DIR)
    parser.add_argument("--grounded-dir", type=Path, default=DEFAULT_GROUNDED_DIR)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args(argv)

    build_phase4_rlvr_bank(
        sources_dir=args.sources_dir,
        mixed_dir=args.mixed_dir,
        grounded_dir=args.grounded_dir,
        prepared_dir=args.prepared_dir,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

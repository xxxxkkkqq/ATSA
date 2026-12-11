"""Construct, clean, and two-way self-verify the Phase 4B Multi-Turn Agentic RL task bank.

Tailored specifically for multi-turn sandbox execution (`run_python`), offline API/theorem
lookup (`search_docs` against `knowledge_fts5.sqlite`), traceback debugging, and final
single-shot submission (`submit_answer`) under `CUDA_VISIBLE_DEVICES=""`:

  1. `scientific_bcb` (`BigCodeBench`): Multi-library Python engineering (`numpy`, `scipy`,
     `pandas`, `sklearn`, `matplotlib` with `MPLBACKEND=Agg`, stdlib) where API lookup and
     sandbox dry-runs directly improve solve rate.
  2. `bugfix_repair`: Real algorithmic problems supplied with a deterministic buggy
     implementation that fails hidden unit tests (`score == 0.0`), training the agent to
     reproduce tracebacks/assertion failures in `run_python` and submit the fixed function.
  3. `algo_public_hidden`: Algorithmic & data-structure synthesis (`KodCode-V1`, `TACO`,
     `PrimeIntellect/verifiable-coding-problems`) exposing 1-2 public sample checks in the
     prompt while holding back >= 4 hidden assertions for `submit_answer` verification.
  4. `comp_math`: Computation-intensive number theory, combinatorics, and algebra from
     `DAPO-Math-17k` & `DeepScaleR` where exact Python/SymPy verification shines.

Enforces Zero Dirty Labels via two-way self-check inside `/dev/shm`:
  - Positive check: `reference_solution` / `gold_answer` MUST score `1.0` within `< 2.2 s`.
  - Negative check: buggy/broken/perturbed candidate MUST score `0.0`.
  - Strict deduplication against all held-out `dev`/`test` items from `phase-2`,
    `phase-2b-*`, and `phase-4-rlvr/tasks-eval.jsonl`.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agentic_rl import _verify_python_submission_isolated, score_agentic_episode  # noqa: E402
from stages.stage4_rl.prepare_4a_rlvr_tasks import (  # noqa: E402
    DEFAULT_MIXED_DIR,
    DEFAULT_PREPARED_DIR,
    DEFAULT_SOURCES_DIR,
    is_valid_closed_form_math_gold,
    load_heldout_exclusions,
)

DEFAULT_OUTPUT_DIR = DEFAULT_PREPARED_DIR / "phase-4b-agentic"
DEFAULT_PHASE4_EVAL = DEFAULT_PREPARED_DIR / "phase-4-rlvr/tasks-eval.jsonl"


def normalize_prompt_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()[:500]


def load_phase4_eval_exclusions(eval_jsonl: Path = DEFAULT_PHASE4_EVAL) -> tuple[set[str], set[str]]:
    task_ids: set[str] = set()
    prompt_keys: set[str] = set()
    if not eval_jsonl.is_file():
        return task_ids, prompt_keys
    for line in eval_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tid = str(row.get("task_id") or "")
        if tid:
            task_ids.add(tid)
        p = str(row.get("prompt") or "")
        if p:
            prompt_keys.add(normalize_prompt_key(p))
    return task_ids, prompt_keys


def inject_deterministic_bug(code: str) -> str | None:
    """Create a realistic syntactic-valid semantic bug (off-by-one, operator flip, boundary)."""
    mutations: list[tuple[str, str]] = [
        (" <= ", " < "),
        (" >= ", " > "),
        (" == ", " != "),
        (" + 1", " + 2"),
        (" - 1", " - 2"),
        ("range(1, ", "range(2, "),
        ("range(len(", "range(max(0, len("),
        ("True", "False"),
        ("return 0", "return 1"),
        (" + ", " - "),
        (" * ", " + "),
    ]
    lines = code.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith(("def ", "class ", "import ", "from ", "#", "@", '"""', "'''")):
            continue
        for src_pat, dst_pat in mutations:
            if src_pat in line:
                mutated_lines = list(lines)
                mutated_lines[idx] = line.replace(src_pat, dst_pat, 1)
                candidate = "\n".join(mutated_lines)
                if candidate != code:
                    try:
                        ast.parse(candidate)
                        return candidate
                    except SyntaxError:
                        continue
    return None


def split_kodcode_public_and_hidden(raw_test: str) -> tuple[list[str], str] | None:
    """Extract 1-2 public sample asserts and build full standalone `test_code` (>=5 asserts)."""
    lines: list[str] = []
    fn_names: list[str] = []
    public_asserts: list[str] = []
    for ln in raw_test.splitlines():
        s = ln.strip()
        if s.startswith("from solution import ") or s == "import solution":
            continue
        if s.startswith(("import pytest", "from pytest ", "@pytest.mark")):
            continue
        if "pytest." in s:
            return None
        lines.append(ln)
        m = re.match(r"^def\s+(test_[A-Za-z0-9_]*)\s*\(\s*\)\s*:", s)
        if m:
            fn_names.append(m.group(1))
        if s.startswith("assert ") and len(s) <= 140 and len(public_asserts) < 2:
            public_asserts.append(s)
    cleaned = "\n".join(lines).strip()
    if cleaned.count("assert ") < 6 or not fn_names:
        return None
    calls = "\n".join(f"{fn}()" for fn in fn_names)
    return public_asserts, f"{cleaned}\n\n{calls}\n"


def extract_bigcodebench_candidates(
    sources_dir: Path,
    heldout_pairs: set[tuple[str, str]],
    excluded_prompts: set[str],
) -> list[dict[str, Any]]:
    bcb_path = sources_dir / "rlvr-code-tests/v0.1.4-00000-of-00001.parquet"
    if not bcb_path.is_file():
        return []
    pf = pq.ParquetFile(bcb_path)
    candidates: list[dict[str, Any]] = []
    for b in pf.iter_batches():
        for r in b.to_pylist():
            tid = str(r.get("task_id") or "")
            if ("bigcodebench", tid) in heldout_pairs:
                continue
            q = str(r.get("instruct_prompt") or "").strip()
            if not q or normalize_prompt_key(q) in excluded_prompts:
                continue
            raw_t = str(r.get("test") or "").strip()
            if not raw_t or "unittest" not in raw_t:
                continue
            # Skip tasks requiring external internet access or missing heavy optional packages
            libs_raw = str(r.get("libs") or "")
            if any(bad in libs_raw for bad in ("cv2", "seaborn", "statsmodels", "tensorflow", "torch", "django", "flask")):
                continue
            if any(net_kw in raw_t for net_kw in ("http://", "https://", "socket.", "ftplib", "smtplib")):
                if "unittest.mock" not in raw_t and "patch(" not in raw_t:
                    continue
            tc = (
                "import os\n"
                "os.environ.setdefault('MPLBACKEND', 'Agg')\n"
                f"{raw_t}\n\n"
                "if __name__ == '__main__':\n"
                "    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCases)\n"
                "    res = unittest.TextTestRunner(stream=open(os.devnull, 'w')).run(suite)\n"
                "    assert res.wasSuccessful() and res.testsRun >= 1\n"
            )
            code_prompt = str(r.get("code_prompt") or "").rstrip()
            canon = str(r.get("canonical_solution") or "").rstrip()
            sol = f"{code_prompt}\n{canon}".strip()
            prompt = (
                f"{q}\n\n"
                "Starter signature & imports:\n"
                f"```python\n{code_prompt}\n```\n\n"
                "You may test edge cases in Python or search library documentation before finishing. "
                "When ready, submit the complete self-contained Python implementation (including required imports and `task_func`)."
            )
            broken = f"{code_prompt}\n    return None\n"
            candidates.append(
                {
                    "task_id": f"p4b_bcb:{tid}",
                    "source_id": "bigcodebench",
                    "item_id": tid,
                    "agentic_family": "scientific_bcb",
                    "verifier": "code_test",
                    "prompt": prompt,
                    "test_code": tc,
                    "reference_solution": f"```python\n{sol}\n```",
                    "negative_solution": f"```python\n{broken}\n```",
                    "media_refs": [],
                }
            )
    return candidates


def extract_kodcode_agentic_candidates(
    sources_dir: Path,
    heldout_pairs: set[tuple[str, str]],
    excluded_prompts: set[str],
    *,
    max_synth: int = 5500,
    max_bugfix: int = 3500,
    seed: int = 20261207,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    code_dir = sources_dir / "rlvr-code-tests"
    if not code_dir.is_dir():
        return []
    synth_pool: list[dict[str, Any]] = []
    bugfix_pool: list[dict[str, Any]] = []
    seen_keys = set(excluded_prompts)

    for pf_name in ("train-00000-of-00001.parquet", "train-00000-of-00015.parquet", "train-00002-of-00015.parquet"):
        p_path = code_dir / pf_name
        if not p_path.is_file():
            continue
        pf = pq.ParquetFile(p_path)
        cols = [c for c in ("question_id", "question", "solution", "test", "test_info", "gpt_difficulty", "subset", "filter_reason") if c in pf.schema_arrow.names]
        for b in pf.iter_batches(batch_size=2000, columns=cols):
            for r in b.to_pylist():
                if r.get("filter_reason"):
                    continue
                diff = str(r.get("gpt_difficulty") or "medium").lower()
                subset = str(r.get("subset") or "")
                # Prioritize medium/hard algorithmic, data-structure, package, and Leetcode/Apps problems
                if diff == "easy" and subset not in ("Package", "Leetcode", "Apps", "Codeforces", "Taco"):
                    continue
                qid = str(r.get("question_id") or "")
                if ("rlvr-code-tests", qid) in heldout_pairs:
                    continue
                q = str(r.get("question") or "").strip()
                pkey = normalize_prompt_key(q)
                if not q or pkey in seen_keys:
                    continue
                sol = str(r.get("solution") or "").strip()
                if not sol or len(sol) > 3500:
                    continue
                split_res = split_kodcode_public_and_hidden(str(r.get("test") or ""))
                if split_res is None:
                    continue
                pub_asserts, full_tc = split_res
                tinfo = r.get("test_info") or []
                decl = str(tinfo[0].get("function_declaration") or "").strip() if tinfo else ""
                if not decl:
                    m_def = re.search(r"^def\s+[A-Za-z0-9_]+\s*\([^)]*\)\s*(?:->\s*[^:]+)?:", sol, re.MULTILINE)
                    if not m_def:
                        continue
                    decl = m_def.group(0).strip()
                seen_keys.add(pkey)

                pub_block = (
                    "\nPublic sample checks:\n```python\n" + "\n".join(pub_asserts) + "\n```\n"
                    if pub_asserts
                    else "\n"
                )
                buggy = inject_deterministic_bug(sol)
                if buggy is not None and len(bugfix_pool) < max_bugfix * 2 and rng.random() < 0.42:
                    bug_prompt = (
                        f"{q}\n\n"
                        "The following candidate implementation contains one or more bugs and fails edge/unit tests:\n"
                        f"```python\n{buggy}\n```"
                        f"{pub_block}"
                        "Run and debug the code in the Python sandbox, identify the root cause, and submit the complete fixed Python implementation."
                    )
                    bugfix_pool.append(
                        {
                            "task_id": f"p4b_bugfix:{qid}",
                            "source_id": "rlvr-code-tests",
                            "item_id": qid,
                            "agentic_family": "bugfix_repair",
                            "verifier": "code_test",
                            "prompt": bug_prompt,
                            "test_code": full_tc,
                            "reference_solution": f"```python\n{sol}\n```",
                            "negative_solution": f"```python\n{buggy}\n```",
                            "media_refs": [],
                        }
                    )
                elif len(synth_pool) < max_synth * 2:
                    synth_prompt = (
                        f"{q}\n\n"
                        f"Required function signature:\n```python\n{decl}\n```"
                        f"{pub_block}"
                        "Verify your solution on sample and boundary inputs using Python execution, then submit the complete self-contained Python implementation."
                    )
                    synth_pool.append(
                        {
                            "task_id": f"p4b_kod:{qid}",
                            "source_id": "rlvr-code-tests",
                            "item_id": qid,
                            "agentic_family": "algo_public_hidden",
                            "verifier": "code_test",
                            "prompt": synth_prompt,
                            "test_code": full_tc,
                            "reference_solution": f"```python\n{sol}\n```",
                            "negative_solution": f"```python\n{decl}\n    return None\n```",
                            "media_refs": [],
                        }
                    )
            if len(synth_pool) >= max_synth * 2 and len(bugfix_pool) >= max_bugfix * 2:
                break

    rng.shuffle(synth_pool)
    rng.shuffle(bugfix_pool)
    return synth_pool[:max_synth] + bugfix_pool[:max_bugfix]


def extract_taco_and_prime_candidates(
    sources_dir: Path,
    heldout_pairs: set[tuple[str, str]],
    excluded_prompts: set[str],
    *,
    max_count: int = 1600,
    seed: int = 20261207,
) -> list[dict[str, Any]]:
    """Extract function-call & wrapped stdin/stdout competitive tasks from TACO and PrimeIntellect."""
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    seen_keys = set(excluded_prompts)

    taco_path = sources_dir / "rlvr-code-tests/train-00000-of-00009.parquet"
    if taco_path.is_file():
        pf = pq.ParquetFile(taco_path)
        row_idx = 0
        for b in pf.iter_batches(batch_size=500, columns=["question", "solutions", "starter_code", "input_output", "difficulty"]):
            for r in b.to_pylist():
                row_idx += 1
                if ("taco", str(row_idx)) in heldout_pairs:
                    continue
                q = str(r.get("question") or "").strip()
                pkey = normalize_prompt_key(q)
                if not q or len(q) > 3200 or pkey in seen_keys:
                    continue
                try:
                    io_obj = json.loads(r.get("input_output") or "{}")
                    sols = json.loads(r.get("solutions") or "[]")
                except Exception:
                    continue
                if not sols:
                    continue
                ins = io_obj.get("inputs") or []
                outs = io_obj.get("outputs") or []
                if len(ins) != len(outs) or len(ins) < 5:
                    continue
                # Pick shortest clean Python 3 reference solution without Python 2 print statements
                clean_sols = [
                    s.strip()
                    for s in sols
                    if isinstance(s, str)
                    and 20 <= len(s.strip()) <= 2500
                    and "raw_input" not in s
                    and "xrange" not in s
                ]
                if not clean_sols:
                    continue
                clean_sols.sort(key=len)
                sol = clean_sols[0]
                fn_name = str(io_obj.get("fn_name") or "").strip()
                if fn_name:
                    # Function-based TACO problem
                    cases = list(zip(ins[:10], outs[:10]))
                    if any(len(repr(c)) > 600 for c in cases):
                        continue
                    starter = str(r.get("starter_code") or f"def {fn_name}(*args):").strip()
                    pub_in, pub_out = cases[0]
                    tc_lines = ["import math"]
                    for c_in, c_out in cases:
                        if isinstance(c_in, list):
                            args_repr = ", ".join(repr(x) for x in c_in)
                        else:
                            args_repr = repr(c_in)
                        if "class Solution" in starter or "class Solution" in sol:
                            tc_lines.append(f"assert Solution().{fn_name}({args_repr}) == {repr(c_out)}")
                        else:
                            tc_lines.append(f"assert {fn_name}({args_repr}) == {repr(c_out)}")
                    seen_keys.add(pkey)
                    prompt = (
                        f"{q}\n\nStarter code:\n```python\n{starter}\n```\n"
                        f"Sample input/output: `{pub_in!r} -> {pub_out!r}`\n"
                        "Test your algorithm in Python and submit the complete implementation."
                    )
                    neg = (
                        f"{starter}\n        return None\n"
                        if "class Solution" in starter
                        else f"def {fn_name}(*args, **kwargs):\n    return None\n"
                    )
                    out.append(
                        {
                            "task_id": f"p4b_taco_fn:{row_idx}",
                            "source_id": "taco",
                            "item_id": str(row_idx),
                            "agentic_family": "algo_public_hidden",
                            "verifier": "code_test",
                            "prompt": prompt,
                            "test_code": "\n".join(tc_lines) + "\n",
                            "reference_solution": f"```python\n{sol}\n```",
                            "negative_solution": f"```python\n{neg}\n```",
                            "media_refs": [],
                        }
                    )
                else:
                    # Standard-IO competitive problem wrapped as `solve_io(stdin_str: str) -> str`
                    str_cases: list[tuple[str, str]] = []
                    for c_in, c_out in zip(ins[:8], outs[:8]):
                        s_in = "\n".join(map(str, c_in)) if isinstance(c_in, list) else str(c_in)
                        s_out = "\n".join(map(str, c_out)) if isinstance(c_out, list) else str(c_out)
                        if len(s_in) <= 500 and len(s_out) <= 500:
                            str_cases.append((s_in, s_out.strip()))
                    if len(str_cases) < 5:
                        continue
                    try:
                        ast.parse(sol)
                    except SyntaxError:
                        continue
                    indented = "\n".join("    " + ln if ln.strip() else "" for ln in sol.splitlines())
                    wrapped_ref = (
                        "import io, sys\n\n"
                        "def solve_io(stdin_data: str) -> str:\n"
                        "    _old_in, _old_out = sys.stdin, sys.stdout\n"
                        "    sys.stdin = io.StringIO(stdin_data)\n"
                        "    _buf = io.StringIO()\n"
                        "    sys.stdout = _buf\n"
                        "    try:\n"
                        "        _run_main()\n"
                        "    finally:\n"
                        "        sys.stdin, sys.stdout = _old_in, _old_out\n"
                        "    return _buf.getvalue().strip()\n\n"
                        f"def _run_main():\n{indented}\n"
                    )
                    tc_lines = [
                        "def _norm_ws(s: str) -> list[str]:\n    return [tok for tok in str(s).strip().split()]",
                    ]
                    for s_in, s_out in str_cases:
                        tc_lines.append(f"assert _norm_ws(solve_io({s_in!r})) == _norm_ws({s_out!r})")
                    seen_keys.add(pkey)
                    pub_in, pub_out = str_cases[0]
                    prompt = (
                        f"{q}\n\n"
                        "Implement `def solve_io(stdin_data: str) -> str:` in Python so that given the raw "
                        "standard-input string `stdin_data`, it returns the exact standard-output answer string.\n"
                        f"Public sample:\n- `stdin_data`: `{pub_in!r}`\n- expected output: `{pub_out!r}`\n\n"
                        "Use the Python sandbox to test edge cases, then submit your complete implementation defining `solve_io`."
                    )
                    out.append(
                        {
                            "task_id": f"p4b_taco_io:{row_idx}",
                            "source_id": "taco",
                            "item_id": str(row_idx),
                            "agentic_family": "algo_public_hidden",
                            "verifier": "code_test",
                            "prompt": prompt,
                            "test_code": "\n".join(tc_lines) + "\n",
                            "reference_solution": f"```python\n{wrapped_ref}\n```",
                            "negative_solution": "```python\ndef solve_io(stdin_data: str) -> str:\n    return ''\n```",
                            "media_refs": [],
                        }
                    )
                if len(out) >= max_count * 2:
                    break
            if len(out) >= max_count * 2:
                break

    rng.shuffle(out)
    return out[:max_count]


def extract_computational_math_candidates(
    sources_dir: Path,
    heldout_pairs: set[tuple[str, str]],
    excluded_prompts: set[str],
    *,
    max_count: int = 4500,
    seed: int = 20261207,
) -> list[dict[str, Any]]:
    """Select multi-step combinatorics, modular arithmetic, polynomial, and numeric problems."""
    rng = random.Random(seed)
    comp_keywords = re.compile(
        r"(remainder|modulo|\\pmod|divisible|prime|divisor|gcd|lcm|choose|\\binom|ways|arrange|"
        r"sequence|sum_\{|\\sum|product|\\prod|polynomial|roots|matrix|determinant|probability)",
        re.IGNORECASE,
    )
    pool: list[dict[str, Any]] = []
    seen_keys = set(excluded_prompts)

    dapo_file = sources_dir / "rlvr-dapo-math/dapo-math-17k.parquet"
    if dapo_file.is_file():
        pf = pq.ParquetFile(dapo_file)
        for b in pf.iter_batches(batch_size=5000, columns=["prompt", "reward_model", "extra_info"]):
            for r in b.to_pylist():
                idx = str((r.get("extra_info") or {}).get("index") or "")
                if ("rlvr-dapo-math", idx) in heldout_pairs:
                    continue
                gt = str((r.get("reward_model") or {}).get("ground_truth") or "").strip()
                ok, perturbed = is_valid_closed_form_math_gold(gt)
                if not ok:
                    continue
                raw_p = str((r.get("prompt") or [{}])[0].get("content") or "").strip()
                raw_p = re.sub(
                    r"Solve the following math problem step by step\..*?\n\n",
                    "",
                    raw_p,
                    flags=re.DOTALL,
                )
                raw_p = re.sub(
                    r"Remember to put your answer on its own line after \"Answer:\"\.?$",
                    "",
                    raw_p,
                    flags=re.DOTALL,
                ).strip()
                pkey = normalize_prompt_key(raw_p)
                if not raw_p or pkey in seen_keys or not comp_keywords.search(raw_p):
                    continue
                seen_keys.add(pkey)
                pool.append(
                    {
                        "task_id": f"p4b_dapo:{idx}",
                        "source_id": "rlvr-dapo-math",
                        "item_id": idx,
                        "agentic_family": "comp_math",
                        "verifier": "math",
                        "prompt": (
                            f"{raw_p}\n\n"
                            "You may write Python/SymPy scripts or search mathematical theorems to verify your calculation, "
                            "then submit the exact final value."
                        ),
                        "gold_answer": gt,
                        "perturbed_answer": perturbed,
                        "reference_solution": gt,
                        "media_refs": [],
                    }
                )

    dsr_file = sources_dir / "rlvr-dapo-math/deepscaler.json"
    if dsr_file.is_file():
        rows = json.loads(dsr_file.read_text(encoding="utf-8"))
        for idx, r in enumerate(rows):
            ans = str(r.get("answer") or "").strip()
            ok, perturbed = is_valid_closed_form_math_gold(ans)
            if not ok:
                continue
            prob = str(r.get("problem") or "").strip()
            pkey = normalize_prompt_key(prob)
            if not prob or pkey in seen_keys or not comp_keywords.search(prob):
                continue
            seen_keys.add(pkey)
            pool.append(
                {
                    "task_id": f"p4b_dsr:{idx}",
                    "source_id": "deepscaler",
                    "item_id": str(idx),
                    "agentic_family": "comp_math",
                    "verifier": "math",
                    "prompt": (
                        f"{prob}\n\n"
                        "You may write Python/SymPy scripts or search mathematical theorems to verify your calculation, "
                        "then submit the exact final value."
                    ),
                    "gold_answer": ans,
                    "perturbed_answer": perturbed,
                    "reference_solution": ans,
                    "media_refs": [],
                }
            )

    rng.shuffle(pool)
    return pool[:max_count]


def _two_way_verify_worker(task: dict[str, Any]) -> dict[str, Any] | None:
    """Verify positive (`1.0` in `< 2.2s`), negative (`0.0`), and CoT-leak (`0.0`) gates."""
    t0 = time.monotonic()
    kind = task["verifier"]
    if kind == "code_test":
        tc = task["test_code"]
        ref = task["reference_solution"]
        neg = task["negative_solution"]
        if not _verify_python_submission_isolated(ref, tc, timeout_seconds=2.2):
            return None
        if (time.monotonic() - t0) > 2.2:
            return None
        if _verify_python_submission_isolated(neg, tc, timeout_seconds=2.2):
            return None
        # Also check `score_agentic_episode` end-to-end including `<think>` rejection
        pos_score = score_agentic_episode(
            submitted_answers=[ref],
            num_searches=0,
            assistant_turns=[ref],
            verifier="code_test",
            test_code=tc,
            code_passed=True,
        )
        leak_score = score_agentic_episode(
            submitted_answers=[ref],
            num_searches=0,
            assistant_turns=[f"<think>plan</think>{ref}"],
            verifier="code_test",
            test_code=tc,
            code_passed=True,
        )
        if pos_score != 1.0 or leak_score != 0.0:
            return None
    elif kind == "math":
        gold = task["gold_answer"]
        pert = task["perturbed_answer"]
        pos_score = score_agentic_episode(
            submitted_answers=[gold],
            gold_answer=gold,
            num_searches=0,
            assistant_turns=[gold],
            verifier="math",
        )
        neg_score = score_agentic_episode(
            submitted_answers=[pert],
            gold_answer=gold,
            num_searches=0,
            assistant_turns=[pert],
            verifier="math",
        )
        if pos_score != 1.0 or neg_score != 0.0:
            return None
    else:
        return None

    cleaned = dict(task)
    cleaned.pop("negative_solution", None)
    cleaned.pop("perturbed_answer", None)
    return cleaned


def build_phase4b_task_bank(
    *,
    sources_dir: Path = DEFAULT_SOURCES_DIR,
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    eval_count: int = 300,
    workers: int = 12,
    seed: int = 20261207,
) -> dict[str, Any]:
    t_start = time.monotonic()
    heldout_pairs, _ = load_heldout_exclusions(prepared_dir)
    p4_eval_ids, p4_eval_prompts = load_phase4_eval_exclusions(DEFAULT_PHASE4_EVAL)
    print(
        f"[Phase 4B Prep] Loaded {len(heldout_pairs)} held-out pairs and {len(p4_eval_prompts)} Phase-4 eval prompts.",
        flush=True,
    )

    bcb = extract_bigcodebench_candidates(sources_dir, heldout_pairs, p4_eval_prompts)
    kod = extract_kodcode_agentic_candidates(sources_dir, heldout_pairs, p4_eval_prompts, seed=seed)
    taco = extract_taco_and_prime_candidates(sources_dir, heldout_pairs, p4_eval_prompts, seed=seed)
    math_cands = extract_computational_math_candidates(sources_dir, heldout_pairs, p4_eval_prompts, seed=seed)

    all_candidates = [
        c for c in (bcb + kod + taco + math_cands) if c["task_id"] not in p4_eval_ids
    ]
    raw_counts = Counter(c["agentic_family"] for c in all_candidates)
    print(
        f"[Phase 4B Prep] Candidate pool={len(all_candidates)} by family={dict(raw_counts)}; running two-way `/dev/shm` verification...",
        flush=True,
    )

    ctx = mp.get_context("forkserver")
    verified: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for idx, res in enumerate(pool.map(_two_way_verify_worker, all_candidates, chunksize=24), 1):
            if res is not None:
                verified.append(res)
            if idx % 2000 == 0 or idx == len(all_candidates):
                print(
                    f"  verified {idx}/{len(all_candidates)} -> kept {len(verified)} ({time.monotonic() - t_start:.1f}s)",
                    flush=True,
                )

    rng = random.Random(seed)
    rng.shuffle(verified)

    # Stratified eval split across families
    by_family: dict[str, list[dict[str, Any]]] = {}
    for item in verified:
        by_family.setdefault(item["agentic_family"], []).append(item)

    eval_tasks: list[dict[str, Any]] = []
    train_tasks: list[dict[str, Any]] = []
    total_verified = max(len(verified), 1)
    for fam, items in sorted(by_family.items()):
        take_eval = min(max(20, round(eval_count * len(items) / total_verified)), max(1, len(items) // 5))
        eval_tasks.extend(items[:take_eval])
        train_tasks.extend(items[take_eval:])

    rng.shuffle(train_tasks)
    rng.shuffle(eval_tasks)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "tasks.jsonl"
    eval_path = output_dir / "tasks-eval.jsonl"
    manifest_path = output_dir / "manifest.json"

    with train_path.open("w", encoding="utf-8") as f:
        for row in train_tasks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as f:
        for row in eval_tasks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "schema": "omni-phase4b-agentic-taskbank-v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "candidates_checked": len(all_candidates),
        "total_verified": len(verified),
        "train_tasks": len(train_tasks),
        "eval_tasks": len(eval_tasks),
        "train_by_family": dict(Counter(t["agentic_family"] for t in train_tasks)),
        "train_by_verifier": dict(Counter(t["verifier"] for t in train_tasks)),
        "eval_by_family": dict(Counter(t["agentic_family"] for t in eval_tasks)),
        "train_file": str(train_path),
        "eval_file": str(eval_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--eval-count", type=int, default=300)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    build_phase4b_task_bank(
        sources_dir=args.sources_dir,
        prepared_dir=args.prepared_dir,
        output_dir=args.output_dir,
        eval_count=args.eval_count,
        workers=args.workers,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

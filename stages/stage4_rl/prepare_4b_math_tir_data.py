# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Build strictly decontaminated, sandbox-verified Stage 4B Math-TIR & Clean Derivation data.

Produces three CPU-prepared artifacts under
`/data/turing-language-lab/omni-modal/prepared-v3/phase-4b-math-tir/`:

  1. `tir_multiturn_demos.jsonl`:
     Protocol-agnostic multi-turn Python/SymPy competition math trajectories parsed from
     `project-numina/NuminaMath-TIR` and RE-EXECUTED inside our isolated `/dev/shm` sandbox.
     Every kept trajectory has:
       - zero `<think>` / `<reasoning>` leaks,
       - valid closed-form gold answer,
       - verified sandbox execution (`< 1.8s`, real captured stdout / real error tracebacks),
       - final sandbox stdout mathematically agreeing with the gold answer.
  2. `clean_math_sft_shards/`:
     Native `OmniShardDataset` packed shards (`manifest.json` + `index.sqlite` + `.safetensors`)
     of concise, zero-`<think>` numerical/algebraic derivations from local `deepscaler.json`,
     `project-numina/NuminaMath-1.5` (`problem_is_valid=Yes`, `solution_is_valid=Yes`, non-proof),
     and `nvidia/OpenMathInstruct-2` for balanced anti-forgetting & calculation grounding.
  3. `tasks_2025_comp_math.jsonl`:
     Two-way verified 2025 competition math RL tasks from `MathArena/*_2025` (`aime_2025`,
     `hmmt_feb_2025`, `brumo_2025`, `smt_2025`, `cmimc_2025`, etc.) for Stage 4B `comp_math`.

All three outputs are strictly deduplicated against `phase-4-rlvr/tasks-eval.jsonl`,
`phase-4b-agentic/tasks-eval.jsonl`, `phase-2`/`phase-2b` held-out pairs, and every
post-cutoff benchmark in `/data/turing-language-lab/omni-modal/benchmarks/prepared-v1/`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import math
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

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from src.agentic_rl import (  # noqa: E402
    HarnessSpec,
    _execute_python_isolated,
    score_agentic_episode,
)
from src.contamination_free_benchmarks import (  # noqa: E402
    DEFAULT_PREPARED_BENCHMARKS_DIR,
    normalize_decontam_fingerprint,
)
from src.rlvr_verifiers import (  # noqa: E402
    _clean_latex_math,
    _try_float,
    extract_last_boxed,
    has_explicit_cot_leak,
    verify_math_answer,
)
from stages.stage4_rl.prepare_4a_rlvr_tasks import (  # noqa: E402
    DEFAULT_PREPARED_DIR,
    DEFAULT_SOURCES_DIR,
    load_heldout_exclusions,
)
from stages.stage4_rl.prepare_4b_agentic_tasks import normalize_prompt_key  # noqa: E402
from tools.phase2b_sources import sanitize_chatml_literal  # noqa: E402
from tools.prepare_omni_dataset import (  # noqa: E402
    OmniEpisode,
    encode_causal_episode,
    load_omni_tokenizer,
    strip_explicit_cot,
    write_packed_dataset,
)

DEFAULT_RAW_DIR = DEFAULT_SOURCES_DIR / "stage4b-math-tir"
DEFAULT_OUTPUT_DIR = DEFAULT_PREPARED_DIR / "phase-4b-math-tir"
DEFAULT_STAGE4A_EVAL = DEFAULT_PREPARED_DIR / "phase-4-rlvr/tasks-eval.jsonl"
DEFAULT_STAGE4B_EVAL = DEFAULT_PREPARED_DIR / "phase-4b-agentic/tasks-eval.jsonl"
DEFAULT_STAGE4B_TRAIN = DEFAULT_PREPARED_DIR / "phase-4b-agentic/tasks.jsonl"

_PYTHON_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_UNSAFE_CODE_RE = re.compile(
    r"\b(?:requests|urllib|socket|http\.client|subprocess|os\.system|shutil|open\s*\(|"
    r"input\s*\(|matplotlib|pyplot|seaborn|cv2|torch|tensorflow|scipy\.io|webbrowser)\b"
)
_LINUX_SANDBOX_SPEC = HarnessSpec(
    protocol="fenced_directive",
    os_persona="linux_posix",
    run_tool_name="run_python",
    search_tool_name="search_docs",
    submit_tool_name="submit_answer",
)
_SANDBOX_ERR_RE = re.compile(
    r"(?:Traceback \(most recent call last\)|SyntaxError:|NameError:|TypeError:|ValueError:|"
    r"ZeroDivisionError:|IndexError:|KeyError:|AttributeError:|ImportError:|ModuleNotFoundError:|"
    r"RecursionError:|OverflowError:|MemoryError:|TimeoutError:|Execution timed out)",
    re.IGNORECASE,
)


_SYMPY_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_HUGE_EXP_RE = re.compile(r"(?:\^|\*\*)\s*[\{\(]?\s*-?\d{4,}")


def safe_is_valid_closed_form_math_gold(gold: str) -> tuple[bool, str]:
    """Bounded O(1)-time closed-form math gold check (never evaluates huge powers in-process)."""
    g = gold.strip()
    if not g or len(g) > 64 or "\n" in g:
        return False, "len_or_nl"
    if len(g.strip("(). ")) == 1 and g.strip("(). ").isalpha():
        return False, "single_alpha"
    low = g.lower().strip("(). ")
    if low in (
        "yes",
        "no",
        "true",
        "false",
        "none",
        "does not exist",
        "undefined",
        "infinity",
        "\\infty",
        "-\\infty",
        "proof",
        "notfound",
    ):
        return False, "boolean_or_undef"
    if any(ch in g for ch in ("=", "<", ">", "\\le", "\\ge", "\\neq", "\\approx", "\\in", "\\subset", ";")):
        return False, "relational"
    if _HUGE_EXP_RE.search(g) or g.count("^") > 3 or g.count("!") > 2:
        return False, "huge_power_or_factorial"
    cleaned = _clean_latex_math(g)
    if not cleaned or len(cleaned) > 72:
        return False, "empty_clean"
    if _HUGE_EXP_RE.search(cleaned) or cleaned.count("**") > 3:
        return False, "huge_power_clean"
    f_val = _try_float(cleaned)
    if f_val is not None and math.isfinite(f_val):
        wrong_s = str(int(round(f_val)) + 1) if abs(f_val - round(f_val)) < 1e-9 else f"{f_val + 1.0:.6f}"
        return True, wrong_s
    try:
        # evaluate=False builds the AST in microseconds without ever materializing giant integers.
        expr = parse_expr(cleaned, transformations=_SYMPY_TRANSFORMS, evaluate=False)
        if isinstance(expr, (sympy.Rel, bool)) or expr in (sympy.S.true, sympy.S.false):
            return False, "sympy_bool"
        for sym in expr.free_symbols:
            if len(sym.name) > 2 and sym.name.lower() not in (
                "theta",
                "alpha",
                "beta",
                "gamma",
                "omega",
                "lambda",
                "sigma",
                "delta",
            ):
                return False, f"word_symbol:{sym.name}"
        wrong_s = f"({cleaned}) + 1"
        return True, wrong_s
    except Exception:
        return False, "sympy_parse_err"


def load_all_eval_exclusions(
    *,
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
    benchmarks_dir: Path = DEFAULT_PREPARED_BENCHMARKS_DIR,
) -> tuple[set[str], set[str]]:
    """Collect both normalized prompt keys and contamination fingerprints across all eval suites."""
    prompt_keys: set[str] = set()
    decontam_fps: set[str] = set()

    eval_files: list[Path] = [
        prepared_dir / "phase-4-rlvr/tasks-eval.jsonl",
        prepared_dir / "phase-4b-agentic/tasks-eval.jsonl",
    ]
    if benchmarks_dir.is_dir():
        eval_files.extend(sorted(benchmarks_dir.glob("*.jsonl")))

    for path in eval_files:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                for key in ("prompt", "problem", "question"):
                    val = str(row.get(key) or "").strip()
                    if val:
                        prompt_keys.add(normalize_prompt_key(val))
                        decontam_fps.add(normalize_decontam_fingerprint(val))
    return prompt_keys, decontam_fps


def _is_excluded(text: str, prompt_keys: set[str], decontam_fps: set[str]) -> bool:
    if not text or not text.strip():
        return True
    if normalize_prompt_key(text) in prompt_keys:
        return True
    if normalize_decontam_fingerprint(text) in decontam_fps:
        return True
    return False


def _stdout_agrees_with_gold(stdout: str, gold: str) -> bool:
    """Verify that the final sandbox output mathematically matches or confirms `gold`."""
    out = stdout.strip()
    if not out or out == "(no output)" or _SANDBOX_ERR_RE.search(out):
        return False

    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if not lines:
        return False
    tail = lines[-1]

    # Direct or symbolic match on last line or full stdout
    for cand in (tail, out):
        if len(cand) <= 180 and verify_math_answer(f"\\boxed{{{cand}}}", gold, timeout_seconds=1.2) >= 1.0:
            return True

    # Handle `Answer: 42`, `x = 42`, `(63, 400)`, or float approximation of exact fraction
    gold_clean = _clean_latex_math(gold)
    f_gold = _try_float(gold_clean)

    # Extract trailing token after `:` or `=`
    for sep in ("=", ":"):
        if sep in tail:
            rhs = tail.rsplit(sep, 1)[-1].strip()
            if rhs and len(rhs) <= 120:
                if verify_math_answer(f"\\boxed{{{rhs}}}", gold, timeout_seconds=1.0) >= 1.0:
                    return True

    if f_gold is not None:
        # Check any number or rational printed on the last two lines
        search_text = " ".join(lines[-2:])
        for tok in re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", search_text):
            f_tok = _try_float(tok)
            if f_tok is not None and math.isclose(f_tok, f_gold, rel_tol=1e-3, abs_tol=1e-5):
                return True

    # Normalized exact string match inside last line for symbolic/integer answers (len >= 2)
    if len(gold_clean) >= 2 and gold_clean.lower() in tail.replace(" ", "").lower():
        return True

    return False


def _verify_tir_candidate(cand: dict[str, Any]) -> dict[str, Any] | None:
    """Re-execute every Python turn inside `/dev/shm` and verify grounding against `gold_answer`."""
    codes: list[str] = cand["codes"]
    gold: str = cand["gold_answer"]
    if not codes or len(codes) > 3:
        return None

    executed_turns: list[dict[str, str]] = []
    has_error_recovery = False
    for idx, code in enumerate(codes):
        out = _execute_python_isolated(
            code,
            _LINUX_SANDBOX_SPEC,
            timeout_seconds=1.8,
            python_bin=sys.executable,
        )
        out_clean = sanitize_chatml_literal(out.strip())
        if len(out_clean) > 400:
            out_clean = out_clean[:400].rstrip() + "..."
        is_last = idx == len(codes) - 1
        is_err = bool(_SANDBOX_ERR_RE.search(out_clean))
        if is_err:
            if is_last:
                return None
            has_error_recovery = True
        if not out_clean:
            out_clean = "(no output)"
        executed_turns.append({"code": code, "sandbox_out": out_clean})

    final_out = executed_turns[-1]["sandbox_out"]
    if not _stdout_agrees_with_gold(final_out, gold):
        return None

    # Double-check end-to-end Stage 4B scoring gate (positive & zero CoT leak)
    score = score_agentic_episode(
        submitted_answers=[gold],
        gold_answer=gold,
        num_searches=0,
        assistant_turns=[t["code"] for t in executed_turns] + [gold],
        verifier="math",
    )
    if score < 1.0:
        return None

    return {
        "demo_id": cand["demo_id"],
        "source_id": cand["source_id"],
        "problem": cand["problem"],
        "gold_answer": gold,
        "code_turns": executed_turns,
        "num_code_turns": len(executed_turns),
        "has_error_recovery": has_error_recovery,
    }


def build_tir_multiturn_demos(
    raw_dir: Path,
    *,
    prompt_keys: set[str],
    decontam_fps: set[str],
    max_candidates: int = 28000,
    max_kept: int = 16000,
    workers: int = 10,
    seed: int = 20261212,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract and sandbox-verify real Python/SymPy multi-turn trajectories from NuminaMath-TIR."""
    tir_path = raw_dir / "numina_tir_train.parquet"
    if not tir_path.is_file():
        raise FileNotFoundError(f"Missing NuminaMath-TIR parquet: {tir_path}")

    rng = random.Random(seed)
    pf = pq.ParquetFile(tir_path)
    seen_keys: set[str] = set()
    multi_turn_cands: list[dict[str, Any]] = []
    single_turn_cands: list[dict[str, Any]] = []
    stats = Counter()

    row_idx = 0
    for batch in pf.iter_batches(batch_size=2000, columns=["problem", "solution"]):
        for r in batch.to_pylist():
            row_idx += 1
            stats["scanned"] += 1
            prob = sanitize_chatml_literal(str(r.get("problem") or "").strip())
            sol = sanitize_chatml_literal(str(r.get("solution") or "").strip())
            if not prob or not sol or len(prob) > 1800:
                stats["skip_len_or_empty"] += 1
                continue
            if has_explicit_cot_leak(prob) or has_explicit_cot_leak(sol):
                stats["skip_cot_leak"] += 1
                continue
            if _is_excluded(prob, prompt_keys, decontam_fps):
                stats["skip_eval_overlap"] += 1
                continue
            pkey = normalize_prompt_key(prob)
            if pkey in seen_keys:
                stats["skip_dup"] += 1
                continue

            gold = extract_last_boxed(sol)
            if not gold:
                stats["skip_no_boxed"] += 1
                continue
            ok_gold, _ = safe_is_valid_closed_form_math_gold(gold)
            if not ok_gold or len(gold) > 96:
                stats["skip_bad_gold"] += 1
                continue

            raw_blocks = [b.strip() for b in _PYTHON_BLOCK_RE.findall(sol) if b.strip()]
            if not (1 <= len(raw_blocks) <= 3):
                stats["skip_block_count"] += 1
                continue
            if any(len(b) > 1350 or _UNSAFE_CODE_RE.search(b) for b in raw_blocks):
                stats["skip_unsafe_or_long_code"] += 1
                continue
            if "print(" not in raw_blocks[-1]:
                stats["skip_no_print"] += 1
                continue

            seen_keys.add(pkey)
            cand = {
                "demo_id": f"numina_tir:{row_idx}",
                "source_id": "numina_math_tir",
                "problem": prob,
                "gold_answer": gold.strip(),
                "codes": raw_blocks,
            }
            if len(raw_blocks) >= 2:
                multi_turn_cands.append(cand)
            else:
                single_turn_cands.append(cand)

    rng.shuffle(multi_turn_cands)
    rng.shuffle(single_turn_cands)
    # Prioritize genuine multi-turn trajectories (including traceback recovery) alongside clean 1-turn TIR
    selected_cands = multi_turn_cands[: max_candidates // 2] + single_turn_cands[:max_candidates]
    selected_cands = selected_cands[:max_candidates]
    stats["candidates_submitted"] = len(selected_cands)
    stats["candidates_multiturn"] = sum(1 for c in selected_cands if len(c["codes"]) >= 2)

    print(
        f"[4B Math-TIR] Verifying {len(selected_cands)} TIR trajectories "
        f"({stats['candidates_multiturn']} multi-turn) across {workers} `/dev/shm` sandbox workers...",
        flush=True,
    )
    t0 = time.monotonic()
    ctx = mp.get_context("forkserver")
    verified: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for idx, res in enumerate(pool.map(_verify_tir_candidate, selected_cands, chunksize=32), 1):
            if res is not None:
                verified.append(res)
            if idx % 2000 == 0 or idx == len(selected_cands):
                print(
                    f"  checked {idx}/{len(selected_cands)} -> verified {len(verified)} "
                    f"(err_rec={sum(1 for v in verified if v['has_error_recovery'])}, "
                    f"multi={sum(1 for v in verified if v['num_code_turns'] >= 2)}) "
                    f"in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )

    rng.shuffle(verified)
    # Ensure all genuine error-recovery trajectories are retained first
    err_rec = [v for v in verified if v["has_error_recovery"]]
    multi_ok = [v for v in verified if not v["has_error_recovery"] and v["num_code_turns"] >= 2]
    single_ok = [v for v in verified if v["num_code_turns"] == 1]
    kept = (err_rec + multi_ok + single_ok)[:max_kept]
    rng.shuffle(kept)

    stats["verified_total"] = len(verified)
    stats["kept_total"] = len(kept)
    stats["kept_error_recovery"] = sum(1 for v in kept if v["has_error_recovery"])
    stats["kept_multiturn"] = sum(1 for v in kept if v["num_code_turns"] >= 2)
    return kept, dict(stats)


def build_clean_math_sft_shards(
    raw_dir: Path,
    sources_dir: Path,
    output_dir: Path,
    *,
    prompt_keys: set[str],
    decontam_fps: set[str],
    max_deepscaler: int = 7000,
    max_numina15: int = 8500,
    max_openmath2: int = 8500,
    max_episode_tokens: int = 768,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Pack concise, zero-`<think>` numerical/algebraic math derivations into OmniShardDataset."""
    tokenizer = load_omni_tokenizer()
    rng = random.Random(seed + 17)
    seen_keys: set[str] = set()
    raw_items: list[tuple[str, str, str, str]] = []  # (source_id, item_id, problem, solution)
    src_counts = Counter()

    def _try_add(source_id: str, item_id: str, prob_raw: str, sol_raw: str, expected_ans: str) -> bool:
        prob = sanitize_chatml_literal(prob_raw.strip())
        sol = strip_explicit_cot(sanitize_chatml_literal(sol_raw.strip()), clean_boilerplate=True)
        if not prob or not sol or len(prob) > 1800 or len(sol) > 2400:
            return False
        if has_explicit_cot_leak(prob) or has_explicit_cot_leak(sol):
            return False
        if _is_excluded(prob, prompt_keys, decontam_fps):
            return False
        pkey = normalize_prompt_key(prob)
        if pkey in seen_keys:
            return False
        # Require clean final \boxed{...} agreeing with gold answer
        if "\\boxed{" not in sol:
            sol = f"{sol}\n\nFinal answer: $\\boxed{{{expected_ans}}}$"
        elif expected_ans:
            boxed_sol = extract_last_boxed(sol)
            c_sol = _clean_latex_math(boxed_sol) if boxed_sol else ""
            c_exp = _clean_latex_math(expected_ans)
            if c_sol != c_exp:
                f_sol = _try_float(c_sol)
                f_exp = _try_float(c_exp)
                if not (
                    f_sol is not None
                    and f_exp is not None
                    and math.isfinite(f_sol)
                    and math.isfinite(f_exp)
                    and math.isclose(f_sol, f_exp, rel_tol=1e-5, abs_tol=1e-7)
                ):
                    if verify_math_answer(sol, expected_ans, timeout_seconds=0.8) < 1.0:
                        return False
        seen_keys.add(pkey)
        raw_items.append((source_id, item_id, prob, sol))
        src_counts[source_id] += 1
        return True

    # 1. Local DeepScaleR clean numbered solutions
    dsr_path = sources_dir / "rlvr-dapo-math/deepscaler.json"
    if dsr_path.is_file():
        rows = json.loads(dsr_path.read_text(encoding="utf-8"))
        idxs = list(range(len(rows)))
        rng.shuffle(idxs)
        for idx in idxs:
            if src_counts["deepscaler_clean"] >= max_deepscaler:
                break
            r = rows[idx]
            sol = str(r.get("solution") or "").strip()
            ans = str(r.get("answer") or "").strip()
            if not sol or not ans:
                continue
            ok, _ = safe_is_valid_closed_form_math_gold(ans)
            if not ok:
                continue
            _try_add("deepscaler_clean", str(idx), str(r.get("problem") or ""), sol, ans)

    # 2. NuminaMath-1.5 verified closed-form competition problems (non-proof)
    n15_path = raw_dir / "numina_15_part0.parquet"
    if n15_path.is_file():
        pf = pq.ParquetFile(n15_path)
        n15_priority: list[tuple[str, str, str, str]] = []
        n15_general: list[tuple[str, str, str, str]] = []
        row_idx = 0
        for batch in pf.iter_batches(
            batch_size=4000,
            columns=["problem", "solution", "answer", "problem_is_valid", "solution_is_valid", "source", "question_type"],
        ):
            for r in batch.to_pylist():
                row_idx += 1
                if str(r.get("problem_is_valid") or "") != "Yes":
                    continue
                if str(r.get("solution_is_valid") or "") != "Yes":
                    continue
                if str(r.get("question_type") or "").lower() == "proof":
                    continue
                ans = str(r.get("answer") or "").strip()
                if not ans or ans.lower() in ("proof", "notfound", "none"):
                    continue
                ok, _ = safe_is_valid_closed_form_math_gold(ans)
                if not ok:
                    continue
                prob = str(r.get("problem") or "").strip()
                sol = str(r.get("solution") or "").strip()
                if not prob or not sol or len(prob) > 1600 or len(sol) > 2200:
                    continue
                src_tag = str(r.get("source") or "").lower()
                item = (str(row_idx), prob, sol, ans)
                if src_tag in ("amc_aime", "olympiads", "aops_forum", "math"):
                    n15_priority.append(item)
                else:
                    n15_general.append(item)
        rng.shuffle(n15_priority)
        rng.shuffle(n15_general)
        for item_id, prob, sol, ans in n15_priority + n15_general:
            if src_counts["numina15_clean"] >= max_numina15:
                break
            _try_add("numina15_clean", item_id, prob, sol, ans)

    # 3. OpenMathInstruct-2 crisp algebra & arithmetic derivations
    om2_path = raw_dir / "openmath2_part0.parquet"
    if om2_path.is_file():
        pf = pq.ParquetFile(om2_path)
        om2_pool: list[tuple[str, str, str, str]] = []
        row_idx = 0
        for batch in pf.iter_batches(
            batch_size=4000,
            columns=["problem", "generated_solution", "expected_answer", "problem_source"],
        ):
            for r in batch.to_pylist():
                row_idx += 1
                ans = str(r.get("expected_answer") or "").strip()
                ok, _ = safe_is_valid_closed_form_math_gold(ans)
                if not ok:
                    continue
                prob = str(r.get("problem") or "").strip()
                sol = str(r.get("generated_solution") or "").strip()
                if not prob or not sol or len(prob) > 1500 or len(sol) > 2000:
                    continue
                om2_pool.append((str(row_idx), prob, sol, ans))
                if len(om2_pool) >= max_openmath2 * 4:
                    break
            if len(om2_pool) >= max_openmath2 * 4:
                break
        rng.shuffle(om2_pool)
        for item_id, prob, sol, ans in om2_pool:
            if src_counts["openmath2_clean"] >= max_openmath2:
                break
            _try_add("openmath2_clean", item_id, prob, sol, ans)

    rng.shuffle(raw_items)
    print(
        f"[4B Clean Math SFT] Encoding {len(raw_items)} concise derivations {dict(src_counts)}...",
        flush=True,
    )
    encoded_eps = []
    skipped_enc = 0
    for idx, (source_id, item_id, prob, sol) in enumerate(raw_items):
        split = "dev" if (idx % 50 == 0) else "train"
        user_msg = (
            f"{prob}\n\n"
            "Solve concisely and put your final answer inside `\\boxed{...}`."
        )
        ep = OmniEpisode(
            episode_id=f"{source_id}/{item_id}",
            source_id=source_id,
            item_id=item_id,
            modality="text",
            messages=(("user", user_msg), ("assistant", sol)),
            media_refs=(),
        )
        try:
            enc = encode_causal_episode(
                tokenizer,
                ep,
                split=split,
                max_tokens=max_episode_tokens,
                forbid_explicit_cot=True,
            )
            encoded_eps.append(enc)
        except Exception:
            skipped_enc += 1

    shards_dir = output_dir / "clean_math_sft_shards"
    manifest = write_packed_dataset(
        shards_dir,
        encoded_eps,
        phase=4,
        max_pack_tokens=32768,
    )
    return {
        "shards_dir": str(shards_dir),
        "raw_by_source": dict(src_counts),
        "encoded_episodes": len(encoded_eps),
        "skipped_encoding": skipped_enc,
        "splits": manifest["splits"],
        "num_shards": len(manifest["shards"]),
    }


def build_2025_comp_math_tasks(
    raw_dir: Path,
    *,
    prompt_keys: set[str],
    decontam_fps: set[str],
    stage4b_train_jsonl: Path = DEFAULT_STAGE4B_TRAIN,
) -> list[dict[str, Any]]:
    """Build two-way verified 2025 competition math RL tasks for Stage 4B `comp_math`."""
    existing_4b_keys: set[str] = set()
    if stage4b_train_jsonl.is_file():
        with stage4b_train_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    existing_4b_keys.add(normalize_prompt_key(str(row.get("prompt") or "")))

    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pq_path in sorted(raw_dir.glob("matharena_*_2025.parquet")):
        comp_name = pq_path.stem.replace("matharena_", "")
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(batch_size=256):
            for row_i, r in enumerate(batch.to_pylist()):
                prob = sanitize_chatml_literal(str(r.get("problem") or "").strip())
                ans = str(r.get("answer") or "").strip()
                pidx = str(r.get("problem_idx") if r.get("problem_idx") is not None else row_i)
                if not prob or not ans or has_explicit_cot_leak(prob):
                    continue
                ok, perturbed = safe_is_valid_closed_form_math_gold(ans)
                if not ok:
                    continue
                if _is_excluded(prob, prompt_keys, decontam_fps):
                    continue
                pkey = normalize_prompt_key(prob)
                if pkey in seen or pkey in existing_4b_keys:
                    continue

                # Two-way verifier gate
                pos = score_agentic_episode(
                    submitted_answers=[ans], gold_answer=ans, num_searches=0,
                    assistant_turns=[ans], verifier="math",
                )
                neg = score_agentic_episode(
                    submitted_answers=[perturbed], gold_answer=ans, num_searches=0,
                    assistant_turns=[perturbed], verifier="math",
                )
                leak = score_agentic_episode(
                    submitted_answers=[ans], gold_answer=ans, num_searches=0,
                    assistant_turns=[f"<think>try</think>{ans}"], verifier="math",
                )
                if pos != 1.0 or neg != 0.0 or leak != 0.0:
                    continue

                seen.add(pkey)
                tasks.append(
                    {
                        "task_id": f"p4b_ma2025:{comp_name}:{pidx}",
                        "source_id": f"matharena_{comp_name}",
                        "item_id": pidx,
                        "agentic_family": "comp_math",
                        "difficulty_tier": 3,
                        "verifier": "math",
                        "prompt": (
                            f"{prob}\n\n"
                            "You may write Python/SymPy scripts or search mathematical theorems to verify your calculation, "
                            "then submit the exact final value."
                        ),
                        "gold_answer": ans,
                        "reference_solution": ans,
                        "media_refs": [],
                    }
                )
    return tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_PREPARED_BENCHMARKS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tir-max-candidates", type=int, default=28000)
    parser.add_argument("--tir-max-kept", type=int, default=16000)
    parser.add_argument("--max-deepscaler", type=int, default=7000)
    parser.add_argument("--max-numina15", type=int, default=8500)
    parser.add_argument("--max-openmath2", type=int, default=8500)
    parser.add_argument("--max-episode-tokens", type=int, default=768)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    t_start = time.monotonic()

    prompt_keys, decontam_fps = load_all_eval_exclusions(
        prepared_dir=args.prepared_dir,
        benchmarks_dir=args.benchmarks_dir,
    )
    heldout_pairs, heldout_prompts = load_heldout_exclusions(args.prepared_dir)
    for hp in heldout_prompts:
        prompt_keys.add(normalize_prompt_key(hp))
        decontam_fps.add(normalize_decontam_fingerprint(hp))
    print(
        f"[4B Math-TIR Prep] Loaded {len(prompt_keys)} excluded eval prompt keys, "
        f"{len(decontam_fps)} decontam fingerprints, {len(heldout_pairs)} heldout pairs.",
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sandbox-verified TIR multi-turn demos
    tir_demos, tir_stats = build_tir_multiturn_demos(
        args.raw_dir,
        prompt_keys=prompt_keys,
        decontam_fps=decontam_fps,
        max_candidates=args.tir_max_candidates,
        max_kept=args.tir_max_kept,
        workers=args.workers,
        seed=args.seed,
    )
    tir_path = args.output_dir / "tir_multiturn_demos.jsonl"
    with tir_path.open("w", encoding="utf-8") as f:
        for row in tir_demos:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 2. Packed Clean Math Derivation SFT Replay shards
    sft_summary = build_clean_math_sft_shards(
        args.raw_dir,
        args.sources_dir,
        args.output_dir,
        prompt_keys=prompt_keys,
        decontam_fps=decontam_fps,
        max_deepscaler=args.max_deepscaler,
        max_numina15=args.max_numina15,
        max_openmath2=args.max_openmath2,
        max_episode_tokens=args.max_episode_tokens,
        seed=args.seed,
    )

    # 3. 2025 Competition Math RL tasks
    tasks_2025 = build_2025_comp_math_tasks(
        args.raw_dir,
        prompt_keys=prompt_keys,
        decontam_fps=decontam_fps,
    )
    tasks_2025_path = args.output_dir / "tasks_2025_comp_math.jsonl"
    with tasks_2025_path.open("w", encoding="utf-8") as f:
        for row in tasks_2025:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "schema": "omni-phase4b-math-tir-v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "excluded_eval_fingerprints": len(decontam_fps),
        "tir_demos_file": str(tir_path),
        "tir_stats": tir_stats,
        "clean_math_sft": sft_summary,
        "tasks_2025_file": str(tasks_2025_path),
        "tasks_2025_count": len(tasks_2025),
        "tasks_2025_by_source": dict(Counter(t["source_id"] for t in tasks_2025)),
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

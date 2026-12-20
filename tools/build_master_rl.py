# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Consolidate ALL previous + 2025/2026 HLE/Frontier RL datasets into master-corpus-v1/rl/.

Unifies:
  - Previous RLVR (phase-4-rlvr math/code/lean4 + deferred multimodal chartqa/bbox/geomverse)
  - Previous Agentic RL (phase-4b-agentic BigCodeBench/TACO/code_test/comp_math)
  - Previous 2025 Competition Math (phase-4b-math-tir/tasks_2025_comp_math: AIME/HMMT/BRUMO/CMIMC/SMT 2025)
  - Newest 2025/2026 HLE/PhD/Frontier verifiable RL:
      DeepMath-103K (difficulty >= 5.5), HARDMath2 (PhD applied math), SuperGPQA (10-opt PhD MCQ),
      Omni-MATH (1-10), UGPhysics (13 branches), TheoremQA, PrimeIntellect/INTELLECT-3-RL (math/science/code),
      Skywork-OR1 (DeepSeek-R1-32B calibrated), Putnam-AXIOM (rescued \\boxed{}), OlympiadBench,
      TPTP FOL proof reconstruction, 2026 ArXivMath (excl. held-out 0626/1026), Mathlib v4.33.1 leaf,
      and OpenAI 2026 ComparatorChallenges Lean 4.

Purges ALL junk (K-12 orca_math/cn_k12/gsm8k, gsm8k-prolog, MultiPL-E without runtimes, K&K toys,
trivial R1-1.5B==0/16 & DeepMath<5.5 items, prose/ambiguous answers) and strictly decontaminates
against EVERY held-out benchmark including OpenAI FrontierScience, MathArena 2026, LiveBench,
LiveCodeBench v5/v6, Verina 2026, and GSM-Symbolic.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runtime_config as runtime  # noqa: E402
from src.rlvr_verifiers import _clean_latex_math, _try_float, extract_last_boxed  # noqa: E402

HLE_SOURCES_DIR = runtime.SOURCES_DIR / "frontier-rl-hle"
LOCAL_SOURCES_DIR = runtime.SOURCES_DIR
STAGE4_RAW_DIR = runtime.DATA_ROOT / "datasets/stage4_rl/raw"
QUARANTINE_RL_DIR = Path(
    os.environ.get("ATSA_QUARANTINE_RL_DIR", str(ROOT.parent / "dataset-review-quarantine/data/datasets_clean/rl"))
)
PREV_RL_DIR = runtime.PREPARED_V3_DIR
BENCHMARKS_DIR = runtime.BENCHMARKS_ROOT
DEFAULT_OUT_DIR = runtime.RL_DIR

_BAD_PROSE_RE = re.compile(
    r"(?:\\text\{[^}]{12,}\}|\bprove\b|\bshow that\b|\btherefore\b|\bsince\b|\bbecause\b|\bfor all\b|\bwhere\b)",
    re.IGNORECASE,
)
_LHS_EQ_OR_SIM_RE = re.compile(
    r"^[a-zA-Z](?:_[a-zA-Z0-9{}]+)?(?:\([a-zA-Z0-9,\s]+\))?\s*(?:=|\\sim|\\approx)\s*"
)


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _prompt_fingerprints(prompt: str) -> tuple[str, str]:
    norm = _norm_text(prompt)
    h_full = hashlib.sha1(norm.encode("utf-8")).hexdigest()
    h_pref = hashlib.sha1(norm[:180].encode("utf-8")).hexdigest() if len(norm) >= 60 else h_full
    return h_full, h_pref


def load_all_benchmark_fingerprints(bench_dir: Path) -> set[str]:
    """Load fingerprints from EVERY held-out benchmark (incl. OpenAI FrontierScience!)."""
    if not bench_dir.is_dir():
        raise FileNotFoundError(f"Held-out benchmark directory does not exist: {bench_dir}")

    fps: set[str] = set()
    jsonl_files = sorted(bench_dir.rglob("*.jsonl"))
    parquet_files = sorted(bench_dir.rglob("*.parquet"))
    if not jsonl_files and not parquet_files:
        raise RuntimeError(f"No JSONL or Parquet held-out benchmarks found under {bench_dir}")

    for jf in jsonl_files:
        line_number = 0
        try:
            with jf.open("r", encoding="utf-8") as f:
                for line_number, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    for k in ("prompt", "question", "problem"):
                        val = obj.get(k)
                        if isinstance(val, str) and len(val.strip()) >= 20:
                            a, b = _prompt_fingerprints(val)
                            fps.add(a)
                            fps.add(b)
        except Exception as exc:
            location = f" at line {line_number}" if line_number else ""
            raise RuntimeError(f"Failed to load held-out JSONL benchmark {jf}{location}: {exc}") from exc

    for pf_p in parquet_files:
        try:
            pf = pq.ParquetFile(pf_p)
            cols = [c for c in ("problem", "question", "prompt", "turns") if c in pf.schema.names]
            if not cols:
                raise ValueError(f"no supported prompt columns in schema {pf.schema.names}")
            for row in pq.read_table(pf_p, columns=cols).to_pylist():
                for c in cols:
                    v = row.get(c)
                    if isinstance(v, list) and v:
                        v = str(v[0])
                    if isinstance(v, str) and len(v.strip()) >= 20:
                        a, b = _prompt_fingerprints(v)
                        fps.add(a)
                        fps.add(b)
        except Exception as exc:
            raise RuntimeError(f"Failed to load held-out Parquet benchmark {pf_p}: {exc}") from exc

    if not fps:
        raise RuntimeError(f"No text fingerprints extracted from held-out benchmarks under {bench_dir}")
    return fps


def extract_verifiable_math_gt(raw_gt: str, *, allow_lhs_strip: bool = False) -> tuple[bool, str]:
    s = str(raw_gt or "").strip()
    if not s:
        return False, ""
    boxed = extract_last_boxed(s)
    if boxed is not None:
        s = boxed.strip()
    for a, b in (("\\(", "\\)"), ("\\[", "\\]"), ("$$", "$$"), ("$", "$")):
        if s.startswith(a) and s.endswith(b) and len(s) > len(a) + len(b):
            s = s[len(a) : -len(b)].strip()
    if allow_lhs_strip:
        s2 = _LHS_EQ_OR_SIM_RE.sub("", s, count=1).strip()
        if s2 and "=" not in s2:
            s = s2
    if not s or len(s) > 96 or "\n" in s:
        return False, ""
    if _BAD_PROSE_RE.search(s):
        return False, ""
    low = s.lower().strip("(). ")
    if low in ("yes", "no", "true", "false", "none", "n/a", "null", "undefined", "does not exist"):
        return False, ""
    no_cmd = re.sub(r"\\[a-zA-Z]+", " ", s)
    if re.findall(r"[a-zA-Z]{5,}", no_cmd):
        return False, ""
    if "=" in s and not allow_lhs_strip:
        return False, ""
    cleaned = _clean_latex_math(s)
    if not cleaned:
        return False, ""
    if _try_float(cleaned) is not None:
        return True, s
    if re.search(r"[0-9a-zA-Z]", cleaned) and len(cleaned) <= 128:
        return True, s
    return False, ""


def format_mcq_prompt(question: str, options: list[str]) -> str:
    letters = "ABCDEFGHIJ"
    lines = [question.strip(), "", "Options:"]
    for i, opt in enumerate(options[: len(letters)]):
        lines.append(f"({letters[i]}) {str(opt).strip()}")
    lines.append("\nSelect the single best option and put its letter inside \\boxed{}.")
    return "\n".join(lines)


def format_math_prompt(problem: str, unit: str = "") -> str:
    p = problem.strip()
    p = re.sub(r"^Solve the following math problem step by step\.\s*", "", p, flags=re.IGNORECASE)
    p = re.sub(
        r"The last line of your response should be of the form Answer:\s*\$Answer[^\n]*",
        "", p, flags=re.IGNORECASE,
    ).strip()
    if unit and unit.lower() not in ("none", ""):
        p = f"{p}\nExpress your final numerical/symbolic answer in units of {unit}."
    if "\\boxed" not in p:
        p = f"{p}\nPut your final answer in \\boxed{{}}."
    return p


def main() -> None:
    parser = argparse.ArgumentParser(description="Consolidate ALL previous + 2026 HLE/Frontier RL into master-corpus-v1/rl/.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--max-tier1-skywork", type=int, default=5000)
    parser.add_argument("--max-tier2-skywork", type=int, default=12000)
    parser.add_argument("--max-tier1-supergpqa-mid", type=int, default=5000)
    parser.add_argument("--max-tptp-per-tier", type=int, default=2500)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/13] Loading ALL held-out eval benchmark fingerprints (incl. OpenAI FrontierScience)...")
    bench_fps = load_all_benchmark_fingerprints(BENCHMARKS_DIR)
    print(f"  Loaded {len(bench_fps):,} benchmark fingerprints.")

    seen_fps: set[str] = set()
    decontam_dropped = 0
    dedup_dropped = 0
    invalid_gt_dropped = 0

    records_by_tier: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: []}
    multimodal_records: list[dict[str, Any]] = []
    source_counts: collections.Counter[str] = collections.Counter()
    verifier_counts: collections.Counter[str] = collections.Counter()
    domain_counts: collections.Counter[str] = collections.Counter()

    tier_labels = {
        1: "competition_entry",
        2: "hard_olympiad_grad",
        3: "hle_phd_frontier",
        4: "research_frontier_2026",
    }

    def add_record(
        tier: int,
        task_id: str,
        domain: str,
        source_dataset: str,
        verifier_type: str,
        prompt: str,
        ground_truth: str,
        calibrated_difficulty: str,
        verifier_payload: dict[str, Any] | None = None,
    ) -> bool:
        nonlocal decontam_dropped, dedup_dropped
        p = prompt.strip()
        if len(p) < 15:
            return False
        h_full, h_pref = _prompt_fingerprints(p)
        if h_full in bench_fps or h_pref in bench_fps:
            decontam_dropped += 1
            return False
        if h_full in seen_fps:
            dedup_dropped += 1
            return False
        seen_fps.add(h_full)
        rec = {
            "task_id": task_id,
            "tier": tier,
            "difficulty_label": tier_labels[tier],
            "domain": domain,
            "source_dataset": source_dataset,
            "verifier_type": verifier_type,
            "prompt": p,
            "ground_truth": ground_truth,
            "calibrated_difficulty": calibrated_difficulty,
            "verifier_payload": verifier_payload or {},
        }
        records_by_tier[tier].append(rec)
        source_counts[f"T{tier}:{source_dataset}"] += 1
        verifier_counts[verifier_type] += 1
        domain_counts[domain] += 1
        return True

    # 2. Tier 4: 2026 ArXivMath (excl. held-out 0626 & 1026) + ArXivLean 1126 + Research Lean 4
    print("[2/14] Ingesting Tier 4: 2026 ArXivMath (0126..1126 excl. 0626/1026) + ArXivLean-1126 + Mathlib v4.33.1 + OpenAI 2026 Lean 4...")
    for month in ("0126", "0226", "0326", "0426", "0526", "0826", "0926", "1126"):
        mdir = LOCAL_SOURCES_DIR / f"arxivmath-{month}"
        if not mdir.is_dir():
            continue
        for pqp in sorted(mdir.rglob("*.parquet")):
            pf = pq.ParquetFile(pqp)
            cols = [c for c in ("problem_idx", "problem", "gold_answer", "source") if c in pf.schema.names]
            if "problem" not in cols or "gold_answer" not in cols:
                continue
            for r in pq.read_table(pqp, columns=cols).to_pylist():
                ok, gt = extract_verifiable_math_gt(str(r.get("gold_answer") or ""))
                if not ok:
                    invalid_gt_dropped += 1
                    continue
                add_record(
                    4, f"arxivmath_{month}:{r.get('problem_idx')}", "math",
                    f"MathArena/arxivmath-{month}", "math",
                    format_math_prompt(str(r.get("problem") or "")), gt,
                    f"arxiv_2026:{r.get('source')}", {"arxiv_id": str(r.get("source") or "")},
                )

    for month in ("0326", "0626", "1126"):
        aldir = LOCAL_SOURCES_DIR / f"arxivlean-{month}"
        if not aldir.is_dir():
            continue
        for pqp in sorted(aldir.rglob("*.parquet")):
            pf = pq.ParquetFile(pqp)
            cols = [c for c in ("problem_idx", "formal_statement", "submitted_lean", "correct", "source") if c in pf.schema.names]
            if "formal_statement" not in cols:
                continue
            for r in pq.read_table(pqp, columns=cols).to_pylist():
                if r.get("correct") not in (True, 1, 1.0, "True", "1.0"):
                    continue
                stmt = str(r.get("formal_statement") or "").strip()
                ref = str(r.get("submitted_lean") or "").strip()
                if len(stmt) < 40:
                    continue
                prompt = (
                    "Complete the following Lean 4 formal proof with Mathlib. "
                    "Output the complete verified `lean4` code block with zero `sorry` or `admit`:\n\n"
                    f"```lean4\n{stmt}\n```"
                )
                add_record(
                    4, f"arxivlean_{month}:{r.get('problem_idx')}", "lean4_formal",
                    f"MathArena/arxivlean-{month}", "lean4_v4341",
                    prompt, ref, f"arxivlean_2026:{r.get('source')}",
                    {"statement": stmt, "required_header": stmt, "arxiv_id": str(r.get("source") or "")},
                )

    p_hmath = QUARANTINE_RL_DIR / "high_math_rl.jsonl"
    if p_hmath.is_file():
        with p_hmath.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                obj = json.loads(line)
                src = str(obj.get("source_dataset") or "")
                prompt_raw = str(obj.get("prompt") or "")
                gt_raw = str(obj.get("ground_truth") or "")
                if "arxivmath" in src.lower():
                    ok, gt = extract_verifiable_math_gt(gt_raw)
                    if ok:
                        add_record(4, f"q_arxivmath:{idx}", "math", "MathArena/arxivmath", "math",
                                   format_math_prompt(prompt_raw), gt, "arxiv_research_2026", obj.get("verifier_payload") or {})
                    else:
                        invalid_gt_dropped += 1
                elif "putnam" in src.lower():
                    ok, gt = extract_verifiable_math_gt(gt_raw, allow_lhs_strip=True)
                    if ok:
                        add_record(3, f"putnam_axiom:{idx}", "math", "Putnam-AXIOM/ICML-2025", "math",
                                   format_math_prompt(prompt_raw), gt, "putnam_competition", {"subdomain": obj.get("subdomain", "")})
                    else:
                        invalid_gt_dropped += 1
                elif "olympiadbench" in src.lower():
                    ok, gt = extract_verifiable_math_gt(gt_raw)
                    if ok:
                        add_record(2, f"olympiadbench:{idx}", "math", "Hothan/OlympiadBench", "math",
                                   format_math_prompt(prompt_raw), gt, "olympiad_bench", {"subdomain": obj.get("subdomain", "")})
                    else:
                        invalid_gt_dropped += 1

    p_oai = QUARANTINE_RL_DIR / "openai_math_2026_rl.jsonl"
    if p_oai.is_file():
        with p_oai.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                obj = json.loads(line)
                add_record(4, str(obj.get("sample_id") or f"oai_lean26:{idx}"), "lean4_formal",
                           "openai/math:ComparatorChallenges", "lean4_v4341",
                           str(obj.get("prompt") or ""), str(obj.get("ground_truth") or ""),
                           f"openai_research_2026:{obj.get('subdomain', '')}", obj.get("verifier_payload") or {})

    tptp_short: list[dict[str, Any]] = []
    tptp_long: list[dict[str, Any]] = []
    p_logic = QUARANTINE_RL_DIR / "math_logic_rl.jsonl"
    if p_logic.is_file():
        with p_logic.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                obj = json.loads(line)
                vtype = str(obj.get("verifier_type") or "")
                if vtype == "lean4_compiler_v4331":
                    add_record(4, str(obj.get("sample_id") or f"mathlib_v4331:{idx}"), "lean4_formal",
                               "mathlib4:v4.33.1_leaf_holdout", "lean4_v4331",
                               str(obj.get("prompt") or ""), str(obj.get("ground_truth") or ""),
                               "mathlib4_leaf_holdout", obj.get("verifier_payload") or {})
                elif vtype == "tptp_prover_check":
                    ntok = int(obj.get("qwen3_tokens") or 0)
                    (tptp_long if ntok > 500 else tptp_short).append(obj)

    # 3. HARDMath2 (PhD applied math)
    print("[3/13] Ingesting HARDMath2 (Harvard Applied Math PhD ODE/PDE/WKB/Asymptotics)...")
    hm2_dir = HLE_SOURCES_DIR / "hardmath2" / "data"
    if hm2_dir.is_dir():
        for jf in sorted(hm2_dir.glob("*.jsonl")):
            with jf.open("r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    obj = json.loads(line)
                    ok, gt = extract_verifiable_math_gt(str(obj.get("solution") or ""), allow_lhs_strip=True)
                    if not ok:
                        invalid_gt_dropped += 1
                        continue
                    add_record(3, f"hardmath2:{jf.stem}:{idx}", "math", "JVRoggeveen/HARDMath2", "math",
                               format_math_prompt(str(obj.get("prompt") or "")), gt,
                               f"phd_applied_math:{obj.get('type', jf.stem)}",
                               {"parameters": obj.get("parameters", ""), "raw_solution": obj.get("solution", "")})

    # 4. SuperGPQA (PhD 10-option MCQ)
    print("[4/13] Ingesting SuperGPQA (PhD 10-option MCQ across 285 fields)...")
    sg_path = HLE_SOURCES_DIR / "supergpqa" / "SuperGPQA-all.jsonl"
    sg_mid_stem: list[dict[str, Any]] = []
    if sg_path.is_file():
        with sg_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                obj = json.loads(line)
                opts = obj.get("options") or []
                ans_l = str(obj.get("answer_letter") or "").strip().upper()
                if not opts or len(ans_l) != 1 or ans_l not in "ABCDEFGHIJ":
                    continue
                diff = str(obj.get("difficulty") or "").lower()
                disc = str(obj.get("discipline") or "")
                field = str(obj.get("field") or "")
                if diff == "hard":
                    add_record(3, f"supergpqa:{obj.get('uuid', idx)}", "science_phd", "m-a-p/SuperGPQA-Hard", "mcq",
                               format_mcq_prompt(str(obj.get("question") or ""), opts), ans_l,
                               f"phd_hard:{disc}/{field}",
                               {"discipline": disc, "field": field, "subfield": obj.get("subfield", "")})
                elif diff == "middle" and disc in {"Science", "Engineering"}:
                    sg_mid_stem.append(obj)
        rng.shuffle(sg_mid_stem)
        for idx, obj in enumerate(sg_mid_stem[: args.max_tier1_supergpqa_mid]):
            add_record(1, f"supergpqa_mid:{obj.get('uuid', idx)}", "science_phd", "m-a-p/SuperGPQA-STEM-Middle", "mcq",
                       format_mcq_prompt(str(obj.get("question") or ""), obj["options"]),
                       str(obj["answer_letter"]).strip().upper(),
                       f"phd_middle:{obj.get('discipline','')}/{obj.get('field','')}")

    # 5. DeepMath-103K (ONLY difficulty >= 5.5!)
    print("[5/13] Ingesting zwhe99/DeepMath-103K (strictly filtered difficulty >= 5.5)...")
    dm_dir = HLE_SOURCES_DIR / "deepmath_103k" / "data"
    if dm_dir.is_dir():
        for pqp in sorted(dm_dir.glob("*.parquet")):
            tb = pq.read_table(pqp, columns=["question", "final_answer", "difficulty", "topic"]).to_pylist()
            for idx, r in enumerate(tb):
                d_raw = r.get("difficulty")
                if d_raw is None:
                    continue
                d_val = float(d_raw)
                if d_val < 5.5:
                    continue  # drop easy/high-school math
                ok, gt = extract_verifiable_math_gt(str(r.get("final_answer") or ""))
                if not ok:
                    invalid_gt_dropped += 1
                    continue
                tier = 3 if d_val >= 7.5 else (2 if d_val >= 6.0 else 1)
                add_record(tier, f"deepmath:{pqp.stem}:{idx}", "math", "zwhe99/DeepMath-103K", "math",
                           format_math_prompt(str(r.get("question") or "")), gt,
                           f"deepmath_diff={d_val:.1f}:{r.get('topic', '')}", {"difficulty": d_val, "topic": r.get("topic", "")})

    # 6. Omni-MATH + UGPhysics + TheoremQA
    print("[6/13] Ingesting Omni-MATH, UGPhysics, and TheoremQA...")
    om_path = HLE_SOURCES_DIR / "omni_math" / "test.jsonl"
    if om_path.is_file():
        with om_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                obj = json.loads(line)
                ok, gt = extract_verifiable_math_gt(str(obj.get("answer") or ""))
                if not ok:
                    invalid_gt_dropped += 1
                    continue
                d_val = float(obj.get("difficulty") or 5.0)
                tier = 3 if d_val >= 7.0 else (2 if d_val >= 5.0 else 1)
                add_record(tier, f"omnimath:{idx}", "math", "KbsdJames/Omni-MATH", "math",
                           format_math_prompt(str(obj.get("problem") or "")), gt,
                           f"omnimath_diff={d_val:.2f}:{obj.get('source', '')}")

    ug_dir = HLE_SOURCES_DIR / "ugphysics"
    if ug_dir.is_dir():
        for jf in sorted(ug_dir.rglob("*en.jsonl")):
            with jf.open("r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    obj = json.loads(line)
                    if obj.get("is_multiple_answer") in (True, "True", "true"):
                        continue
                    ok, gt = extract_verifiable_math_gt(str(obj.get("answers") or ""), allow_lhs_strip=True)
                    if not ok:
                        invalid_gt_dropped += 1
                        continue
                    lvl = str(obj.get("level") or "")
                    subj = str(obj.get("subject") or jf.parent.name)
                    tier = 2 if ("Derivation" in lvl or subj in ("Quantum Mechanics", "Statistical Mechanics", "Electrodynamics", "Relativity", "Theoretical Mechanics")) else 1
                    add_record(tier, f"ugphysics:{jf.parent.name}:{obj.get('index', idx)}", "physics",
                               "UGPhysics/ugphysics", "math",
                               format_math_prompt(str(obj.get("problem") or ""), unit=str(obj.get("unit") or "")),
                               gt, f"ugphysics:{subj}:{lvl}", {"subject": subj, "unit": obj.get("unit", "")})

    for pqp in sorted((HLE_SOURCES_DIR / "theoremqa").rglob("*.parquet")):
        for idx, r in enumerate(pq.read_table(pqp).to_pylist()):
            if r.get("Picture") not in (None, "None", ""):
                continue
            atype = str(r.get("Answer_type") or "").lower()
            ans = str(r.get("Answer") or "").strip()
            if atype == "option":
                m = re.match(r"^\(?([A-J])\)?", ans, re.IGNORECASE)
                if m:
                    add_record(2, f"theoremqa:{idx}", "science_phd", "TIGER-Lab/TheoremQA", "mcq",
                               str(r.get("Question") or "") + "\nPut your final option letter in \\boxed{}.",
                               m.group(1).upper(), "graduate_theorem_qa")
            elif atype in ("integer", "float"):
                ok, gt = extract_verifiable_math_gt(ans)
                if ok:
                    add_record(2, f"theoremqa:{idx}", "math", "TIGER-Lab/TheoremQA", "math",
                               format_math_prompt(str(r.get("Question") or "")), gt, f"graduate_theorem_qa:{atype}")

    # 7. PrimeIntellect/INTELLECT-3-RL (Math + Science + Code)
    print("[7/13] Ingesting PrimeIntellect/INTELLECT-3-RL (Model-Calibrated Math + Science + Code)...")
    for pqp in sorted((HLE_SOURCES_DIR / "intellect3_rl" / "math").glob("*.parquet")):
        for idx, r in enumerate(pq.read_table(pqp).to_pylist()):
            ok, gt = extract_verifiable_math_gt(str(r.get("answer") or ""))
            if not ok:
                invalid_gt_dropped += 1
                continue
            avg_th = r.get("avg@8_qwen3_4b_thinking_2507")
            if avg_th is None or float(avg_th) > 0.75:
                continue
            p_th = float(avg_th)
            tier = 3 if p_th == 0.0 else (2 if p_th <= 0.375 else 1)
            add_record(tier, f"intellect3_math:{idx}", "math", "PrimeIntellect/INTELLECT-3-Math", "math",
                       format_math_prompt(str(r.get("question") or "")), gt, f"qwen3_4b_think_avg8={p_th:.3f}")

    for pqp in sorted((HLE_SOURCES_DIR / "intellect3_rl" / "science").glob("*.parquet")):
        for idx, r in enumerate(pq.read_table(pqp).to_pylist()):
            ok, gt = extract_verifiable_math_gt(str(r.get("answer") or ""))
            if not ok:
                invalid_gt_dropped += 1
                continue
            avg16 = r.get("avg@16_qwen3_4b_instruct_2507")
            if avg16 is None or float(avg16) > 0.75:
                continue
            p16 = float(avg16)
            tier = 3 if p16 == 0.0 else (2 if p16 <= 0.3125 else 1)
            info_raw = r.get("info") or {}
            if isinstance(info_raw, str):
                try:
                    info_raw = json.loads(info_raw)
                except Exception:
                    info_raw = {}
            dom = str(info_raw.get("domain") or "science")
            add_record(tier, f"intellect3_sci:{idx}", "physics" if "phys" in dom.lower() else "science_phd",
                       "PrimeIntellect/INTELLECT-3-Science", "math",
                       format_math_prompt(str(r.get("question") or "")), gt, f"qwen3_4b_sci_avg16={p16:.4f}:{dom}")

    for pqp in sorted((HLE_SOURCES_DIR / "intellect3_rl" / "code").glob("*.parquet")):
        for idx, r in enumerate(pq.read_table(pqp).to_pylist()):
            avg8 = r.get("avg@8_qwen3_4b_instruct_2507")
            if avg8 is None or float(avg8) > 0.75:
                continue
            p8 = float(avg8)
            info_s = r.get("info")
            if not info_s:
                continue
            try:
                info_d = json.loads(info_s) if isinstance(info_s, str) else info_s
                tests_raw = info_d.get("tests")
                tests_d = json.loads(tests_raw) if isinstance(tests_raw, str) else tests_raw
                if not isinstance(tests_d, dict) or not tests_d.get("inputs") or not tests_d.get("outputs"):
                    continue
            except Exception:
                continue
            tier = 3 if p8 == 0.0 else (2 if p8 <= 0.375 else 1)
            add_record(tier, f"intellect3_code:{idx}", "code", "PrimeIntellect/INTELLECT-3-Code", "code_lcb",
                       str(r.get("question") or "").strip() + "\nWrite a clean Python 3 solution inside a ```python``` code block.",
                       "", f"qwen3_4b_code_avg8={p8:.3f}", {"tests_io": tests_d, "fn_name": tests_d.get("fn_name", "")})

    # 8. Skywork-OR1-Math (R1-32B calibrated)
    print("[8/13] Ingesting Skywork-OR1-Math (DeepSeek-R1-32B calibrated)...")
    sky_t1: list[tuple[str, str, str, str]] = []
    sky_t2: list[tuple[str, str, str, str]] = []
    for pqp in sorted((HLE_SOURCES_DIR / "skywork_or1_math").rglob("*.parquet")):
        for idx, r in enumerate(pq.read_table(pqp).to_pylist()):
            md = (r.get("extra_info") or {}).get("model_difficulty") or {}
            f32, f15 = md.get("DeepSeek-R1-Distill-Qwen-32B"), md.get("DeepSeek-R1-Distill-Qwen-1.5B")
            if f32 is None or f15 is None:
                continue
            f32_i, f15_i = int(f32), int(f15)
            if f15_i == 0 and f32_i == 0:
                continue
            rm = r.get("reward_model") or {}
            gt_raw = rm.get("ground_truth")
            if isinstance(gt_raw, str) and gt_raw.startswith("["):
                try:
                    arr = json.loads(gt_raw)
                    gt_raw = arr[0] if arr else ""
                except Exception:
                    pass
            ok, gt = extract_verifiable_math_gt(str(gt_raw or ""))
            if not ok:
                invalid_gt_dropped += 1
                continue
            pr = r.get("prompt")
            pr = str(pr[0].get("content") or "") if isinstance(pr, list) and pr else str(pr or "")
            cal = f"r1_32b_fail={f32_i}/16,r1_1.5b_fail={f15_i}/16:{r.get('data_source', 'skywork')}"
            if f32_i >= 12:
                add_record(3, f"skywork_t3:{idx}", "math", "Skywork/OR1-R1-32B-Hard", "math", format_math_prompt(pr), gt, cal)
            elif f32_i >= 3 or f15_i >= 10:
                sky_t2.append((f"skywork_t2:{idx}", format_math_prompt(pr), gt, cal))
            elif f15_i >= 2:
                sky_t1.append((f"skywork_t1:{idx}", format_math_prompt(pr), gt, cal))
    rng.shuffle(sky_t2)
    for tid, pr, gt, cal in sky_t2[: args.max_tier2_skywork]:
        add_record(2, tid, "math", "Skywork/OR1-Olympiad-Hard", "math", pr, gt, cal)
    rng.shuffle(sky_t1)
    for tid, pr, gt, cal in sky_t1[: args.max_tier1_skywork]:
        add_record(1, tid, "math", "Skywork/OR1-Competition-Entry", "math", pr, gt, cal)

    # 9. Previous RL: 2025 Competition Math (AIME/HMMT/BRUMO/CMIMC/SMT 2025)
    print("[9/13] Ingesting Previous RL: 2025 Competition Math (AIME/HMMT/BRUMO/CMIMC/SMT 2025)...")
    p_2025 = PREV_RL_DIR / "phase-4b-math-tir" / "tasks_2025_comp_math.jsonl"
    if p_2025.is_file():
        with p_2025.open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                ok, gt = extract_verifiable_math_gt(str(obj.get("gold_answer") or ""))
                if not ok:
                    continue
                sid = str(obj.get("source_id") or "comp_math_2025")
                tier = 3 if ("hmmt" in sid.lower() or "aime" in sid.lower()) else 2
                add_record(tier, str(obj.get("task_id")), "math", f"prev_rl/{sid}", "math",
                           format_math_prompt(str(obj.get("prompt") or "")), gt, f"comp_2025:{sid}")

    # 10. Previous RL: Phase-4B Agentic (ALL verified BigCodeBench + TACO + hard code + comp math)
    print("[10/13] Ingesting Previous RL: Phase-4B Agentic (BigCodeBench + TACO + Code + CompMath)...")
    p_4b = PREV_RL_DIR / "phase-4b-agentic" / "tasks.jsonl"
    if p_4b.is_file():
        with p_4b.open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                v = str(obj.get("verifier") or "")
                sid = str(obj.get("source_id") or "phase4b")
                dt = int(obj.get("difficulty_tier") or 2)
                if v == "code_test":
                    tier = 3 if (sid in ("bigcodebench", "taco") and dt >= 3) else (2 if dt >= 2 else 1)
                    add_record(tier, str(obj.get("task_id")), "code", f"prev_rl/phase4b/{sid}", "code_test",
                               str(obj.get("prompt") or ""), str(obj.get("reference_solution") or ""),
                               f"phase4b_tier={dt}:{sid}", {
                                   "test_code": obj.get("test_code") or "",
                                   "agentic_family": obj.get("agentic_family") or "",
                                   "function_decl": obj.get("function_decl") or "",
                               })
                elif v == "math" and dt >= 2:
                    ok, gt = extract_verifiable_math_gt(str(obj.get("gold_answer") or ""))
                    if ok:
                        add_record(2, str(obj.get("task_id")), "math", f"prev_rl/phase4b/{sid}", "math",
                                   format_math_prompt(str(obj.get("prompt") or "")), gt, f"phase4b_math_tier={dt}:{sid}",
                                   {"agentic_family": obj.get("agentic_family") or "comp_math"})

    # 11. Previous RL: Phase-4 RLVR (ALL Lean 4 + hard Code + Math + Deferred Multimodal preserved cleanly!)
    print("[11/13] Ingesting Previous RL: Phase-4 RLVR (Lean4 + Code + Math + Multimodal preserved separately)...")
    p_4a = PREV_RL_DIR / "phase-4-rlvr" / "tasks.jsonl"
    if p_4a.is_file():
        with p_4a.open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                v = str(obj.get("verifier") or "")
                sid = str(obj.get("source_id") or "phase4a")
                dt = int(obj.get("difficulty_tier") or 1)
                media = obj.get("media_refs") or []
                if media or v in ("bbox", "chartqa") or "cauldron" in sid:
                    multimodal_records.append(obj)
                    continue
                if v == "lean4":
                    tier = 3 if dt >= 3 else (2 if dt == 2 else 1)
                    add_record(tier, str(obj.get("task_id")), "lean4_formal", f"prev_rl/{sid}", "lean4_v4331",
                               str(obj.get("prompt") or ""), str(obj.get("reference_solution") or ""),
                               f"lean4_tier={dt}", {
                                   "statement": obj.get("statement") or obj.get("prompt") or "",
                                   "required_header": obj.get("required_header") or "",
                               })
                elif v == "code_test" and dt >= 2:
                    add_record(2 if dt == 2 else 3, str(obj.get("task_id")), "code", f"prev_rl/phase4a/{sid}", "code_test",
                               str(obj.get("prompt") or ""), str(obj.get("reference_solution") or ""),
                               f"phase4a_code_tier={dt}", {
                                   "test_code": obj.get("test_code") or "",
                                   "function_decl": obj.get("function_decl") or "",
                               })
                elif v == "math" and dt >= 2:
                    ok, gt = extract_verifiable_math_gt(str(obj.get("gold_answer") or ""))
                    if ok:
                        add_record(2 if dt >= 3 else 1, str(obj.get("task_id")), "math", f"prev_rl/phase4a/{sid}", "math",
                                   format_math_prompt(str(obj.get("prompt") or "")), gt, f"phase4a_math_tier={dt}:{sid}")

    # 12. TPTP First-Order Logic Theorem Proving
    print("[12/13] Ingesting TPTP First-Order Logic Theorem Proving...")
    rng.shuffle(tptp_short)
    rng.shuffle(tptp_long)
    for idx, obj in enumerate(tptp_short[: args.max_tptp_per_tier]):
        add_record(1, str(obj.get("sample_id") or f"tptp_s:{idx}"), "logic_fol",
                   "reasoning-core/tptp_fol", "tptp", str(obj.get("prompt") or ""),
                   str(obj.get("ground_truth") or "").strip(), "tptp_fol_entry")
    for idx, obj in enumerate(tptp_long[: args.max_tptp_per_tier]):
        add_record(2, str(obj.get("sample_id") or f"tptp_l:{idx}"), "logic_fol",
                   "reasoning-core/tptp_fol", "tptp", str(obj.get("prompt") or ""),
                   str(obj.get("ground_truth") or "").strip(), "tptp_fol_deep")

    # 12b. Late-2026 Verified RL Additions: openai/graphwalks & HuggingFaceH4/Dolci-Instruct-RL-Math
    print("[13/14] Ingesting openai/graphwalks (<=100K chars long-context graph state tracking) & Dolci-Instruct-RL-Math...")
    gw_path = LOCAL_SOURCES_DIR / "openai-graphwalks" / "graphwalks_128k_and_shorter.parquet"
    if gw_path.is_file():
        for idx, r in enumerate(pq.read_table(gw_path).to_pylist()):
            pr = str(r.get("prompt") or "").strip()
            if not pr or len(pr) > 100_000:
                continue
            nodes = sorted(str(x).strip() for x in (r.get("answer_nodes") or []) if str(x).strip())
            ptype = str(r.get("problem_type") or "graph")
            tier = 3 if len(pr) >= 16_000 else 2
            add_record(
                tier, f"openai_graphwalks:{ptype}:{idx}", "long_context_graph",
                "openai/graphwalks", "graphwalks_set", pr,
                json.dumps(nodes, ensure_ascii=False),
                f"graphwalks:{ptype}:chars={len(pr)}",
                {"answer_nodes": nodes, "problem_type": ptype, "prompt_chars": len(pr)},
            )

    drl_dir = LOCAL_SOURCES_DIR / "dolci-instruct-rl-math"
    if drl_dir.is_dir():
        orz_pool: list[tuple[str, str, str, str]] = []
        for pqp in sorted(drl_dir.rglob("*.parquet")):
            tb = pq.read_table(pqp, columns=["id", "dataset_source", "prompt", "ground_truth"]).to_pylist()
            for idx, r in enumerate(tb):
                dsrc = str(r.get("dataset_source") or "")
                raw_pr = r.get("prompt")
                if isinstance(raw_pr, list) and raw_pr:
                    u_parts = [str(m.get("content") or "") for m in raw_pr if isinstance(m, dict) and m.get("role") == "user"]
                    pr_txt = "\n\n".join(x.strip() for x in u_parts if x.strip()) or str(raw_pr[0].get("content") or "")
                else:
                    pr_txt = str(raw_pr or "")
                raw_gt = r.get("ground_truth")
                if isinstance(raw_gt, list):
                    gt_s = str(raw_gt[0]) if raw_gt else ""
                else:
                    gt_s = str(raw_gt or "")
                ok, gt = extract_verifiable_math_gt(gt_s, allow_lhs_strip=True)
                if not ok:
                    invalid_gt_dropped += 1
                    continue
                tid = f"dolci_rl:{r.get('id') or idx}"
                pr_fmt = format_math_prompt(pr_txt)
                if "dapo" in dsrc.lower():
                    add_record(2, tid, "math", "HuggingFaceH4/Dolci-RL-DAPO", "math", pr_fmt, gt, "dolci_dapo_math")
                elif "polaris" in dsrc.lower():
                    add_record(2, tid, "math", "HuggingFaceH4/Dolci-RL-Polaris", "math", pr_fmt, gt, "dolci_polaris_math")
                elif "mathsub" in dsrc.lower():
                    add_record(2, tid, "math", "HuggingFaceH4/Dolci-RL-MathSub", "math", pr_fmt, gt, "dolci_mathsub_univ")
                elif "omega" in dsrc.lower():
                    add_record(2, tid, "math", "HuggingFaceH4/Dolci-RL-Omega", "math", pr_fmt, gt, "dolci_omega_symbolic")
                elif "orz" in dsrc.lower():
                    orz_pool.append((tid, pr_fmt, gt, "dolci_orz_comp"))
        rng.shuffle(orz_pool)
        for tid, pr_fmt, gt, cal in orz_pool[:10000]:
            add_record(1, tid, "math", "HuggingFaceH4/Dolci-RL-ORZ", "math", pr_fmt, gt, cal)

    # 13b. Verified Docker/Singularity SWE-RL Tasks: wAI-org/swerl-tmax-15k-solvable-gpt-5-6-terra (+ accepted repairs)
    print("[13b/14] Ingesting verified Docker SWE-RL tasks (swerl-tmax-15k-solvable-gpt56terra + accepted repairs)...")
    docker_swe_records: list[dict[str, Any]] = []
    solv_dir = STAGE4_RAW_DIR / "swerl-tmax-15k-solvable-gpt56terra"
    if not solv_dir.is_dir():
        solv_dir = LOCAL_SOURCES_DIR / "swerl-tmax-15k-solvable-gpt56terra"
    rep_dir = STAGE4_RAW_DIR / "swerl-tmax-15k-repairs-gpt56sol"
    if not rep_dir.is_dir():
        rep_dir = LOCAL_SOURCES_DIR / "swerl-tmax-15k-repairs-gpt56sol"
    if solv_dir.is_dir() and (solv_dir / "tasks.jsonl").is_file():
        verified_ids: set[str] = set()
        vid_path = solv_dir / "verified_task_ids.json"
        if vid_path.is_file():
            raw_vids = json.loads(vid_path.read_text(encoding="utf-8"))
            if isinstance(raw_vids, list):
                verified_ids = {str(x) for x in raw_vids}
            elif isinstance(raw_vids, dict):
                verified_ids = {str(k) for k in raw_vids.keys()}

        repairs_by_tid: dict[str, dict[str, Any]] = {}
        rep_file = rep_dir / "tmax15k-repairs.jsonl"
        if rep_file.is_file():
            with rep_file.open("r", encoding="utf-8") as rf:
                for line in rf:
                    if not line.strip():
                        continue
                    robj = json.loads(line)
                    rtid = str(robj.get("task_id") or "")
                    if not rtid or (verified_ids and rtid not in verified_ids):
                        continue
                    if robj.get("accepted") is True and not robj.get("superseded"):
                        repairs_by_tid[rtid] = {
                            "verify_label": str(robj.get("verify_label") or ""),
                            "verify_mechanism": str(robj.get("verify_mechanism") or ""),
                            "test_sh": str(robj.get("test_sh") or ""),
                            "setup_sh": str(robj.get("setup_sh") or ""),
                            "repair_model": str(robj.get("repair_model") or ""),
                        }

        seen_docker_tids: set[str] = set()
        with (solv_dir / "tasks.jsonl").open("r", encoding="utf-8") as sf:
            for idx, line in enumerate(sf):
                if not line.strip():
                    continue
                obj = json.loads(line)
                env_cfg = obj.get("env_config") or {}
                tid = str(env_cfg.get("task_id") or obj.get("ground_truth") or f"swerl_tmax:{idx}")
                if verified_ids and tid not in verified_ids:
                    continue
                if tid in seen_docker_tids:
                    continue
                msgs = obj.get("messages") or []
                u_parts = [str(m.get("content") or "").strip() for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
                s_parts = [str(m.get("content") or "").strip() for m in msgs if isinstance(m, dict) and m.get("role") == "system"]
                pr = "\n\n".join(x for x in u_parts if x).strip()
                if len(pr) < 20:
                    continue
                h_full, h_pref = _prompt_fingerprints(pr)
                if h_full in bench_fps or h_pref in bench_fps:
                    decontam_dropped += 1
                    continue
                seen_docker_tids.add(tid)
                payload: dict[str, Any] = {
                    "env_config": env_cfg,
                    "system_prompt": "\n\n".join(x for x in s_parts if x),
                    "source": str(obj.get("source") or ""),
                }
                if tid in repairs_by_tid:
                    payload["verified_repair"] = repairs_by_tid[tid]
                docker_swe_records.append(
                    {
                        "task_id": f"swerl_tmax:{tid}",
                        "tier": 4,
                        "difficulty_label": "docker_swe_verified_2026",
                        "domain": "swe_docker_agent",
                        "source_dataset": "wAI-org/swerl-tmax-15k-solvable-gpt-5-6-terra",
                        "verifier_type": "docker_swe_test",
                        "prompt": pr,
                        "ground_truth": tid,
                        "calibrated_difficulty": f"gpt56terra_solvable:{obj.get('source', 'tmax')}",
                        "verifier_payload": payload,
                    }
                )
        print(
            f"  Loaded {len(docker_swe_records):,} verified Docker SWE-RL tasks "
            f"({sum(1 for r in docker_swe_records if 'verified_repair' in r['verifier_payload']):,} with accepted test_sh repairs)."
        )

    # 14. Write all consolidated RL files + manifest
    print("[14/14] Writing master-corpus-v1/rl/ JSONL files + manifest.json...")
    tier_filenames = {
        1: "rl_tier1_competition_entry.jsonl",
        2: "rl_tier2_hard_olympiad_grad.jsonl",
        3: "rl_tier3_hle_phd_frontier.jsonl",
        4: "rl_tier4_research_frontier_2026.jsonl",
    }
    tier_counts: dict[str, int] = {}
    for tier in (1, 2, 3, 4):
        rows = records_by_tier[tier]
        rng.shuffle(rows)
        out_p = args.out_dir / tier_filenames[tier]
        with out_p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tier_counts[tier_filenames[tier]] = len(rows)

    docker_out = args.out_dir / "rl_docker_swe_verified.jsonl"
    rng.shuffle(docker_swe_records)
    with docker_out.open("w", encoding="utf-8") as f:
        for r in docker_swe_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mm_out = args.out_dir / "rl_multimodal_deferred.jsonl"
    with mm_out.open("w", encoding="utf-8") as f:
        for r in multimodal_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "schema": "atsa-master-rl-v3",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_text_reasoning_tasks": sum(len(v) for v in records_by_tier.values()),
        "total_docker_swe_verified_tasks": len(docker_swe_records),
        "total_multimodal_deferred_tasks": len(multimodal_records),
        "tier_counts": tier_counts,
        "docker_swe_file": "rl_docker_swe_verified.jsonl",
        "decontaminated_dropped": decontam_dropped,
        "dedup_dropped": dedup_dropped,
        "invalid_gt_dropped": invalid_gt_dropped,
        "by_domain": dict(domain_counts.most_common()),
        "by_verifier": dict(verifier_counts.most_common()),
        "by_tier_and_source": dict(source_counts.most_common()),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Contamination-free external benchmark adapters, training-set decontaminator, and metrics.

Compiles post-cutoff (2025-2026) and dynamically instantiated benchmarks into a unified
deterministic JSONL format compatible with both `OmniModalModel` (dense & MoE) and official
HuggingFace multimodal/text models (`Qwen/Qwen3.5-0.8B` in `no_think` and `think` modes):

  1. `matharena_2026`: `MathArena/aime_2026`, `MathArena/hmmt_feb_2026`, and deduplicated
     `MathArena/smallmath` (all 2026 competitions; strictly excludes `arxivmath-*` and
     `arxivlean-*` traces used during Stage 2B SFT).
  2. `gsm_symbolic`: `apple/GSM-Symbolic` (`main`, `p1`, `p2`) paired across symbolic
     instantiations `(original_id, instance)` to quantify reasoning stability vs memorization.
  3. `livebench_postcutoff`: `livebench/math` (`AMPS_Hard`, `math_comp`, `olympiad`) and
     `livebench/reasoning` (`zebra_puzzle`, `spatial`, `web_of_lies_v2`).
  4. `livecodebench_v5_v6`: `livecodebench/code_generation_lite` `test5.jsonl` & `test6.jsonl`
     (post-cutoff AtCoder & LeetCode problems with `stdin` and `functional` hidden test suites).
  5. `lean4_verina_2026`: `sunblaze-ucb/verina` (ICLR 2026 Lean 4 functional-correctness
     specification + formal theorem proving with preserved header enforcement).
  6. `vision_indispensable`: `Lin-Chen/MMStar` (1,500 vision-indispensable items),
     `princeton-nlp/CharXiv` (`val.parquet` scientific chart reasoning, excluding official
     erratum `images/0.jpg`), and `MMMU/MMMU_Pro` (`standard (10 options)`, A-J).
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import statistics
from typing import Any, Iterable
import zlib

import pyarrow.parquet as pq

from src import runtime_config as runtime
from src.agentic_rl import HarnessSpec
from src.rlvr_verifiers import decode_lcb_test_cases

DEFAULT_BENCHMARKS_ROOT = runtime.BENCHMARKS_ROOT
DEFAULT_RAW_DIR = DEFAULT_BENCHMARKS_ROOT / "raw"
DEFAULT_PREPARED_BENCHMARKS_DIR = DEFAULT_BENCHMARKS_ROOT / "prepared-v1"

VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"
VISION_ANCHORS = 16
IMAGE_ANCHOR_SPAN = VISION_START + (IMAGE_PAD * VISION_ANCHORS) + VISION_END

SUITE_FILENAMES: dict[str, str] = {
    "matharena_2026": "matharena_2026.jsonl",
    "gsm_symbolic": "gsm_symbolic.jsonl",
    "livebench_postcutoff": "livebench_postcutoff.jsonl",
    "livecodebench_v5_v6": "livecodebench_v5_v6.jsonl",
    "lean4_verina_2026": "lean4_verina_2026.jsonl",
    "vision_indispensable": "vision_indispensable.jsonl",
}

# Unseen / OOD protocol x OS x tool-alias harnesses for Stage 4B agentic generalization eval.
OOD_AGENTIC_HARNESSES: dict[str, HarnessSpec] = {
    "id_json_linux": HarnessSpec(
        protocol="json_function",
        os_persona="linux_posix",
        run_tool_name="run_python",
        search_tool_name="web_search",
        submit_tool_name="submit_answer",
    ),
    "ood_xml_powershell": HarnessSpec(
        protocol="xml_tag",
        os_persona="windows_powershell",
        run_tool_name="exec_py_kernel",
        search_tool_name="query_offline_kb",
        submit_tool_name="finalize_solution",
    ),
    "ood_fenced_linux_aliased": HarnessSpec(
        protocol="fenced_directive",
        os_persona="linux_posix",
        run_tool_name="sandbox_eval",
        search_tool_name="doc_lookup",
        submit_tool_name="commit_result",
    ),
}

_IMAGE_PLACEHOLDER_RE = re.compile(r"<image\s*(\d+)>", re.IGNORECASE)
_GSM_GOLD_RE = re.compile(r"####\s*([^\n]+)")


def normalize_decontam_fingerprint(text: str) -> str:
    """Canonical alphanumeric fingerprint for exact & near-exact prompt decontamination."""
    cleaned = text.replace(IMAGE_ANCHOR_SPAN, " ")
    cleaned = re.sub(r"put your final answer in \\boxed\{\}\.?", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    alnum = re.sub(r"[^a-z0-9]+", "", cleaned)
    key = alnum if len(alnum) >= 32 else cleaned
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def collect_training_fingerprints(paths: Iterable[Path]) -> set[str]:
    """Collect normalized SHA-256 prompt fingerprints across internal training JSONL files."""
    seen: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt = str(row.get("prompt") or "").strip()
                if prompt:
                    seen.add(normalize_decontam_fingerprint(prompt))
    return seen


def extract_gsm_symbolic_gold(answer_field: str) -> str:
    """Extract final numeric answer after `####` in GSM-Symbolic rows."""
    m = _GSM_GOLD_RE.search(answer_field)
    if not m:
        raise ValueError(f"missing '#### <answer>' delimiter in GSM-Symbolic answer: {answer_field!r}")
    return m.group(1).replace(",", "").replace("$", "").replace("%", "").strip()


def encode_lcb_cases_compact(cases: list[dict[str, Any]]) -> str:
    """Pack decoded LiveCodeBench test cases into a compact base64+zlib JSON string."""
    raw = json.dumps(cases, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=6)).decode("ascii")


def build_matharena_2026_tasks(raw_dir: Path = DEFAULT_RAW_DIR) -> list[dict[str, Any]]:
    """Load `aime_2026`, `hmmt_feb_2026`, and deduplicated 2026 `smallmath` problems."""
    tasks: list[dict[str, Any]] = []
    seen_fps: set[str] = set()

    primary_sets = [
        ("aime_2026", raw_dir / "MathArena__aime_2026/data/train-00000-of-00001.parquet"),
        ("hmmt_feb_2026", raw_dir / "MathArena__hmmt_feb_2026/data/train-00000-of-00001.parquet"),
    ]
    for subset, pq_path in primary_sets:
        if not pq_path.is_file():
            continue
        tb = pq.read_table(pq_path)
        for i in range(tb.num_rows):
            prob = str(tb["problem"][i].as_py() or "").strip()
            ans = str(tb["answer"][i].as_py() or "").strip()
            pidx = tb["problem_idx"][i].as_py()
            if not prob or not ans:
                continue
            fp = normalize_decontam_fingerprint(prob)
            seen_fps.add(fp)
            tasks.append(
                {
                    "task_id": f"matharena__{subset}__{pidx}",
                    "suite": "matharena_2026",
                    "subset": subset,
                    "verifier": "math",
                    "prompt": f"{prob}\n\nPut your final answer in \\boxed{{}}.",
                    "gold_answer": ans,
                }
            )

    small_path = raw_dir / "MathArena__smallmath/data/train-00000-of-00001.parquet"
    if small_path.is_file():
        tb = pq.read_table(small_path)
        for i in range(tb.num_rows):
            prob = str(tb["problem"][i].as_py() or "").strip()
            ans = str(tb["answer"][i].as_py() or "").strip()
            year = str(tb["source_year"][i].as_py() or "").strip()
            comp = str(tb["source_competition"][i].as_py() or "smallmath_2026").strip()
            sid = str(tb["stable_id"][i].as_py() or i)
            if not prob or not ans or year != "2026":
                continue
            comp_low = comp.lower()
            if "hmmt february 2026" in comp_low or "aime" in comp_low:
                continue
            fp = normalize_decontam_fingerprint(prob)
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            tasks.append(
                {
                    "task_id": f"matharena__smallmath_2026__{sid}",
                    "suite": "matharena_2026",
                    "subset": "smallmath_2026",
                    "competition": comp,
                    "verifier": "math",
                    "prompt": f"{prob}\n\nPut your final answer in \\boxed{{}}.",
                    "gold_answer": ans,
                }
            )
    return tasks


def build_gsm_symbolic_tasks(
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    max_templates: int = 100,
    instances_per_template: int = 5,
) -> list[dict[str, Any]]:
    """Build paired `(original_id, instance)` symbolic perturbation tasks across `main`, `p1`, `p2`."""
    tasks: list[dict[str, Any]] = []
    for variant in ("main", "p1", "p2"):
        jsonl_path = raw_dir / f"apple__GSM-Symbolic/{variant}/test.jsonl"
        if not jsonl_path.is_file():
            continue
        by_template: dict[int, list[dict[str, Any]]] = {}
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                tid = int(row.get("original_id", row.get("id", 0)))
                by_template.setdefault(tid, []).append(row)

        selected_tids = sorted(by_template)[:max_templates] if max_templates > 0 else sorted(by_template)
        for tid in selected_tids:
            inst_rows = sorted(by_template[tid], key=lambda r: int(r.get("instance", 0)))
            if instances_per_template > 0:
                inst_rows = inst_rows[:instances_per_template]
            for row in inst_rows:
                inst = int(row.get("instance", 0))
                question = str(row["question"]).strip()
                gold = extract_gsm_symbolic_gold(str(row["answer"]))
                tasks.append(
                    {
                        "task_id": f"gsm_symbolic__{variant}__t{tid}__i{inst}",
                        "suite": "gsm_symbolic",
                        "subset": f"gsm_symbolic_{variant}",
                        "template_id": tid,
                        "instance_id": inst,
                        "verifier": "math",
                        "prompt": f"{question}\n\nPut your final answer in \\boxed{{}}.",
                        "gold_answer": gold,
                    }
                )
    return tasks


def build_livebench_tasks(raw_dir: Path = DEFAULT_RAW_DIR) -> list[dict[str, Any]]:
    """Load LiveBench math and reasoning tasks with official subtask verifiers."""
    tasks: list[dict[str, Any]] = []
    sources = [
        ("livebench_math", raw_dir / "livebench__math/data/test-00000-of-00001.parquet"),
        ("livebench_reasoning", raw_dir / "livebench__reasoning/data/test-00000-of-00001.parquet"),
    ]
    for group_name, pq_path in sources:
        if not pq_path.is_file():
            continue
        tb = pq.read_table(pq_path)
        has_subtask = "subtask" in tb.column_names
        for i in range(tb.num_rows):
            qid = str(tb["question_id"][i].as_py() or i)
            turns = tb["turns"][i].as_py() or []
            if not turns:
                continue
            prompt = str(turns[0]).strip()
            gt = str(tb["ground_truth"][i].as_py() or "").strip()
            task_type = str(tb["task"][i].as_py() or "").strip()
            subtask_detail = str(tb["subtask"][i].as_py() or "").strip() if has_subtask else task_type
            if not prompt or not gt:
                continue
            tasks.append(
                {
                    "task_id": f"{group_name}__{task_type}__{qid}",
                    "suite": "livebench_postcutoff",
                    "subset": f"{group_name}:{task_type}",
                    "verifier": "livebench",
                    "subtask": task_type,
                    "subtask_detail": subtask_detail,
                    "prompt": prompt,
                    "gold_answer": gt,
                }
            )
    return tasks


def build_livecodebench_tasks(
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    splits: tuple[str, ...] = ("test6.jsonl", "test5.jsonl"),
    max_private_cases: int = 24,
) -> list[dict[str, Any]]:
    """Load LiveCodeBench `v5`/`v6` code generation problems (`stdin` and `functional`)."""
    tasks: list[dict[str, Any]] = []
    seen_qids: set[str] = set()
    lcb_dir = raw_dir / "livecodebench__code_generation_lite"
    for fname in splits:
        fpath = lcb_dir / fname
        if not fpath.is_file():
            continue
        release_tag = "v6" if "6" in fname else ("v5" if "5" in fname else fname.replace(".jsonl", ""))
        with fpath.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = str(row.get("question_id") or "")
                if not qid or qid in seen_qids:
                    continue
                seen_qids.add(qid)
                pub_cases = decode_lcb_test_cases(row.get("public_test_cases") or "[]")
                priv_cases = decode_lcb_test_cases(row.get("private_test_cases") or "[]")
                if max_private_cases > 0:
                    priv_cases = priv_cases[:max_private_cases]
                all_cases = pub_cases + priv_cases
                if not all_cases:
                    continue

                meta_raw = row.get("metadata") or "{}"
                meta = json.loads(meta_raw) if isinstance(meta_raw, str) and meta_raw.strip() else (
                    meta_raw if isinstance(meta_raw, dict) else {}
                )
                func_name = str(meta.get("func_name") or "").strip()
                starter = str(row.get("starter_code") or "").strip()
                content = str(row.get("question_content") or "").strip()
                title = str(row.get("question_title") or "").strip()

                if starter:
                    prompt = (
                        f"### {title}\n\n{content}\n\n"
                        f"Complete the following Python 3 starter code inside a ```python ... ``` block:\n"
                        f"```python\n{starter}\n```"
                    )
                else:
                    prompt = (
                        f"### {title}\n\n{content}\n\n"
                        "Write a complete Python 3 program that reads from standard input (`sys.stdin`) "
                        "and prints the answer to standard output (`print`). Wrap your code in a "
                        "```python ... ``` block."
                    )

                tasks.append(
                    {
                        "task_id": f"lcb_{release_tag}__{row.get('platform', 'code')}__{qid}",
                        "suite": "livecodebench_v5_v6",
                        "subset": f"lcb_{release_tag}",
                        "platform": str(row.get("platform") or ""),
                        "difficulty": str(row.get("difficulty") or ""),
                        "contest_date": str(row.get("contest_date") or ""),
                        "verifier": "livecodebench",
                        "func_name": func_name or None,
                        "prompt": prompt,
                        "lcb_test_cases": encode_lcb_cases_compact(all_cases),
                        "timeout_seconds": 8.0,
                    }
                )
    return tasks


_VERINA_PROOF_START_RE = re.compile(r"^[ \t]*--[ \t]*!benchmark[ \t]+@start[ \t]+proof[ \t]*$", re.MULTILINE)


def extract_verina_lean4_header_and_template(lean_code: str) -> tuple[str, str] | None:
    """Split Verina Lean 4 file into immutable specification prefix (`required_header`) and prompt."""
    m = _VERINA_PROOF_START_RE.search(lean_code)
    if m is None:
        return None
    prefix = lean_code[: m.start()].rstrip()
    # Strip internal benchmark marker comments so the Lean file is clean and readable
    clean_lines = [
        ln for ln in prefix.splitlines() if not ln.strip().startswith("-- !benchmark ")
    ]
    clean_header = "\n".join(clean_lines).strip()
    if not clean_header.endswith(":= by"):
        by_idx = clean_header.rfind(":= by")
        if by_idx < 0:
            return None
        clean_header = clean_header[: by_idx + len(":= by")].strip()
    template = f"{clean_header}\n  sorry"
    return clean_header, template


def build_verina_lean4_tasks(raw_dir: Path = DEFAULT_RAW_DIR) -> list[dict[str, Any]]:
    """Load `sunblaze-ucb/verina` (ICLR 2026) Lean 4 formal specification & theorem-proving tasks."""
    pq_path = raw_dir / "sunblaze-ucb__verina/data/train-00000-of-00001.parquet"
    if not pq_path.is_file():
        return []
    tb = pq.read_table(pq_path)
    tasks: list[dict[str, Any]] = []
    for i in range(tb.num_rows):
        vid = str(tb["id"][i].as_py() or f"verina_{i}")
        desc = str(tb["description"][i].as_py() or "").strip()
        lean_code = str(tb["lean_code"][i].as_py() or "")
        diff = str(tb["difficulty"][i].as_py() or "standard")
        parsed = extract_verina_lean4_header_and_template(lean_code)
        if parsed is None:
            continue
        req_header, template = parsed
        prompt = (
            "Prove the Lean 4 specification theorem below without modifying any definitions or "
            "the theorem signature, and without using `sorry` or `admit`. Return the complete "
            "valid Lean 4 file inside a ```lean4 ... ``` code block.\n\n"
            f"Problem Context:\n{desc[:1200]}\n\n"
            f"```lean4\n{template}\n```"
        )
        tasks.append(
            {
                "task_id": f"verina_lean4__{vid}",
                "suite": "lean4_verina_2026",
                "subset": f"verina_{diff}",
                "verifier": "lean4",
                "required_header": req_header,
                "prompt": prompt,
                "timeout_seconds": 15.0,
            }
        )
    return tasks


def _format_mmmu_pro_prompt_and_refs(
    question: str,
    options_raw: str,
    present_cols: list[str],
    pq_path: Path,
    row_idx: int,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Construct `<|vision_start|>...<|vision_end|>` prompt, clean text prompt, and `media_refs`."""
    try:
        opts = ast.literal_eval(options_raw) if isinstance(options_raw, str) else list(options_raw)
    except (SyntaxError, ValueError, TypeError):
        opts = [options_raw]
    letters = "ABCDEFGHIJ"
    opt_lines = [f"({letters[idx]}) { str(opt).strip() }" for idx, opt in enumerate(opts[:10])]
    options_block = "\n".join(opt_lines)

    col_by_num = {int(c.split("_")[1]): c for c in present_cols}
    ordered_cols: list[str] = []
    used_nums: set[int] = set()

    def _replace_tag(match: re.Match[str]) -> str:
        num = int(match.group(1))
        if num in col_by_num and num not in used_nums:
            used_nums.add(num)
            ordered_cols.append(col_by_num[num])
            return IMAGE_ANCHOR_SPAN
        return f"[Image {num}]"

    omni_q = _IMAGE_PLACEHOLDER_RE.sub(_replace_tag, question.strip())
    prefix_spans: list[str] = []
    for num in sorted(col_by_num):
        if num not in used_nums:
            ordered_cols.append(col_by_num[num])
            prefix_spans.append(IMAGE_ANCHOR_SPAN)

    prefix = ("\n".join(prefix_spans) + "\n") if prefix_spans else ""
    omni_prompt = (
        f"{prefix}{omni_q}\n\nOptions:\n{options_block}\n\n"
        "Answer with the single correct option letter (A-J) inside \\boxed{}."
    )
    clean_q = _IMAGE_PLACEHOLDER_RE.sub(lambda m: f"[Image {m.group(1)}]", question.strip())
    hf_text = (
        f"{clean_q}\n\nOptions:\n{options_block}\n\n"
        "Answer with the single correct option letter (A-J) inside \\boxed{}."
    )
    refs = [
        {
            "type": "image",
            "kind": "parquet_column",
            "source_path": str(pq_path),
            "column": col,
            "row": row_idx,
        }
        for col in ordered_cols
    ]
    return omni_prompt, hf_text, refs


def build_vision_indispensable_tasks(raw_dir: Path = DEFAULT_RAW_DIR) -> list[dict[str, Any]]:
    """Build MMStar (1,500), CharXiv-Val Reasoning (999), and MMMU-Pro 10-Option (1,730) tasks."""
    tasks: list[dict[str, Any]] = []

    # 1. MMStar (1,500 vision-indispensable items)
    mmstar_pq = raw_dir / "Lin-Chen__MMStar/mmstar.parquet"
    if mmstar_pq.is_file():
        pf = pq.ParquetFile(mmstar_pq, pre_buffer=False, memory_map=False)
        row_cursor = 0
        for rg in range(pf.num_row_groups):
            tb = pf.read_row_group(
                rg,
                columns=["index", "question", "answer", "category", "l2_category"],
                use_threads=False,
            )
            for i in range(tb.num_rows):
                q = str(tb["question"][i].as_py() or "").strip()
                ans = str(tb["answer"][i].as_py() or "").strip().upper()
                cat = str(tb["category"][i].as_py() or "mmstar").strip()
                idx_val = tb["index"][i].as_py()
                global_row = row_cursor + i
                if not q or not ans:
                    continue
                hf_text = f"{q}\n\nAnswer with the single correct option letter (A, B, C, or D) inside \\boxed{{}}."
                tasks.append(
                    {
                        "task_id": f"mmstar__{idx_val}",
                        "suite": "vision_indispensable",
                        "subset": "mmstar",
                        "category": cat,
                        "verifier": "mcq",
                        "prompt": f"{IMAGE_ANCHOR_SPAN}\n{hf_text}",
                        "hf_text": hf_text,
                        "gold_answer": ans,
                        "media_refs": [
                            {
                                "type": "image",
                                "kind": "parquet_column",
                                "source_path": str(mmstar_pq),
                                "column": "image",
                                "row": global_row,
                            }
                        ],
                    }
                )
            row_cursor += tb.num_rows
        pf.close()

    # 2. CharXiv validation reasoning split (exclude official erratum `images/0.jpg`)
    charxiv_pq = raw_dir / "princeton-nlp__CharXiv/val.parquet"
    if charxiv_pq.is_file():
        pf = pq.ParquetFile(charxiv_pq, pre_buffer=False, memory_map=False)
        row_cursor = 0
        for rg in range(pf.num_row_groups):
            tb = pf.read_row_group(
                rg,
                columns=["figure_path", "category", "original_id", "reasoning_q", "reasoning_a"],
                use_threads=False,
            )
            for i in range(tb.num_rows):
                fig_path = str(tb["figure_path"][i].as_py() or "")
                global_row = row_cursor + i
                if fig_path == "images/0.jpg":
                    continue
                rq = str(tb["reasoning_q"][i].as_py() or "").strip()
                ra = str(tb["reasoning_a"][i].as_py() or "").strip()
                cat = str(tb["category"][i].as_py() or "chart")
                oid = str(tb["original_id"][i].as_py() or global_row)
                if not rq or not ra:
                    continue
                hf_text = (
                    f"{rq}\n\nGive a concise exact answer (number, label, or short phrase) "
                    "and place your final answer inside \\boxed{}."
                )
                tasks.append(
                    {
                        "task_id": f"charxiv_val__{global_row}__{oid}",
                        "suite": "vision_indispensable",
                        "subset": "charxiv_reasoning",
                        "category": cat,
                        "verifier": "chartqa",
                        "prompt": f"{IMAGE_ANCHOR_SPAN}\n{hf_text}",
                        "hf_text": hf_text,
                        "gold_answer": ra,
                        "media_refs": [
                            {
                                "type": "image",
                                "kind": "parquet_column",
                                "source_path": str(charxiv_pq),
                                "column": "image",
                                "row": global_row,
                            }
                        ],
                    }
                )
            row_cursor += tb.num_rows
        pf.close()

    # 3. MMMU-Pro `standard (10 options)` across its 2 parquet shards (streamed row-group by row-group)
    mmmu_dir = raw_dir / "MMMU__MMMU_Pro/standard (10 options)"
    img_cols = [f"image_{k}" for k in range(1, 8)]
    for shard_path in sorted(mmmu_dir.glob("test-*.parquet")):
        pf = pq.ParquetFile(shard_path, pre_buffer=False, memory_map=False)
        row_cursor = 0
        for rg in range(pf.num_row_groups):
            meta_tb = pf.read_row_group(
                rg,
                columns=["id", "question", "options", "answer", "subject", "topic_difficulty"],
                use_threads=False,
            )
            # Probe non-null presence per image column one column at a time so peak RAM stays tiny
            non_null_by_col: dict[str, list[bool]] = {}
            for ic in img_cols:
                col_arr = pf.read_row_group(rg, columns=[ic], use_threads=False).column(ic)
                flags: list[bool] = []
                for j in range(meta_tb.num_rows):
                    val = col_arr[j].as_py()
                    has_bytes = bool(val.get("bytes")) if isinstance(val, dict) else bool(val)
                    flags.append(has_bytes)
                non_null_by_col[ic] = flags
                del col_arr

            for i in range(meta_tb.num_rows):
                mid = str(meta_tb["id"][i].as_py() or f"{shard_path.stem}_{row_cursor + i}")
                q = str(meta_tb["question"][i].as_py() or "").strip()
                opts_raw = str(meta_tb["options"][i].as_py() or "[]")
                ans = str(meta_tb["answer"][i].as_py() or "").strip().upper()
                subj = str(meta_tb["subject"][i].as_py() or "general")
                present = [ic for ic in img_cols if non_null_by_col[ic][i]]
                if not q or not ans or not present:
                    continue
                omni_p, hf_txt, refs = _format_mmmu_pro_prompt_and_refs(
                    q, opts_raw, present, shard_path, row_cursor + i
                )
                tasks.append(
                    {
                        "task_id": f"mmmu_pro_10opt__{mid}",
                        "suite": "vision_indispensable",
                        "subset": "mmmu_pro_10opt",
                        "category": subj,
                        "verifier": "mcq",
                        "prompt": omni_p,
                        "hf_text": hf_txt,
                        "gold_answer": ans,
                        "media_refs": refs,
                    }
                )
            row_cursor += meta_tb.num_rows
            del meta_tb
        pf.close()

    return tasks


def summarize_gsm_symbolic_scores(
    tasks: list[dict[str, Any]],
    scores: list[float],
) -> dict[str, Any]:
    """Compute GSM-Symbolic `main`, `p1`, `p2` accuracy + per-instance perturbation variance."""
    by_variant_inst: dict[str, dict[int, list[float]]] = {}
    by_variant_template: dict[str, dict[int, list[float]]] = {}
    by_variant_all: dict[str, list[float]] = {}

    for task, sc in zip(tasks, scores):
        sub = str(task.get("subset") or "")
        if not sub.startswith("gsm_symbolic_"):
            continue
        var = sub.replace("gsm_symbolic_", "")
        inst = int(task.get("instance_id", 0))
        tid = int(task.get("template_id", 0))
        by_variant_all.setdefault(var, []).append(float(sc))
        by_variant_inst.setdefault(var, {}).setdefault(inst, []).append(float(sc))
        by_variant_template.setdefault(var, {}).setdefault(tid, []).append(float(sc))

    out: dict[str, Any] = {}
    for var, vals in sorted(by_variant_all.items()):
        inst_means = [
            sum(iv) / len(iv) for _, iv in sorted(by_variant_inst[var].items()) if iv
        ]
        tmpl_stds = [
            statistics.pstdev(tv)
            for _, tv in sorted(by_variant_template[var].items())
            if len(tv) > 1
        ]
        out[var] = {
            "count": len(vals),
            "mean_pass1": sum(vals) / len(vals) if vals else 0.0,
            "instance_pass1_std": statistics.pstdev(inst_means) if len(inst_means) > 1 else 0.0,
            "instance_pass1_min": min(inst_means) if inst_means else 0.0,
            "instance_pass1_max": max(inst_means) if inst_means else 0.0,
            "mean_within_template_std": (
                sum(tmpl_stds) / len(tmpl_stds) if tmpl_stds else 0.0
            ),
        }
    if "main" in out and "p1" in out:
        out["drop_main_to_p1"] = out["main"]["mean_pass1"] - out["p1"]["mean_pass1"]
    if "main" in out and "p2" in out:
        out["drop_main_to_p2"] = out["main"]["mean_pass1"] - out["p2"]["mean_pass1"]
    return out

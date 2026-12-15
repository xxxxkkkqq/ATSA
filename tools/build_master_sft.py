# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Consolidate ALL forensically verified late-2026 GPT/Claude SFT + Lean 4 compiler-verified proofs into master-corpus-v1/sft/ (v3).

Strict Late-2026 Frontier Teacher Rule ("Garbage In = Garbage Model"):
  - Natural-language & agentic SFT: ONLY late-2026 OpenAI GPT (GPT-6.3/6.2/6.1/6/5.6) and
    Anthropic Claude (Claude Opus 5.5/5, Claude Fable 5.2/5.1/5, Claude Sonnet 5) traces.
  - Formal mathematical ground truth exception: Lean 4 compiler-verified zero-`sorry` proof bodies
    (OpenAI Lean v4.34.1, Mathlib v4.33.1, Goedel-Lean4-v2) + human expert FOLIO.
  - Strictly PURGED:
      * nvidia/Nemotron-SFT-Math-v4 (DeepSeek-V4-Pro teacher!)
      * All Gemini / DeepSeek / Qwen / Kimi / Grok / GLM / Mistral / 4.x rows in SWE-rebench, WebArena-Pro, ArXivMath/Lean/BrokenArXiv
      * 2024/2025 NuminaMath-1.5 prose, phase4b/numina_math_tir, Nemotron-Math-Proofs-v3-SFT
      * tasksource/proofwriter, hitachi-nlp/FLD.v2, gsm8k-prolog, old Lisp/Elisp/Rosetta cloze
      * ALL explicit <think>/<thought>/<reasoning>/reasoning_content/thinking blocks (Implicit Latent-CoT only!)
      * ALL held-out eval benchmarks (incl. OpenAI FrontierScience & MathArena 2026 0626/1026/0926)
"""

from __future__ import annotations

import argparse
import collections
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build_master_rl import BENCHMARKS_DIR, _prompt_fingerprints, load_all_benchmark_fingerprints  # noqa: E402
from tools.phase2b_sources import (  # noqa: E402
    has_lean_sorry_or_admit,
    iter_claude_code_session_episodes,
    iter_coding_traces_jsonl_episodes,
    iter_cursor_traces_episodes,
    iter_dolci_opus55_episodes,
    iter_fenicsx_pde_episodes,
    iter_goedel_lean4_episodes,
    iter_matharena_episodes,
    iter_swe_parquet_episodes,
    iter_webarena_frontier_episodes,
    sanitize_chatml_literal,
    strip_explicit_cot,
)
from tools.plan_a_sources import (  # noqa: E402
    BROKENARXIV_0626_HELDOUT_PAPER_IDS,
    iter_frontiercs2_episodes,
    iter_posttrainbench_episodes,
    iter_share_codex_episodes,
    iter_terminal_bench_science_episodes,
    iter_testsuitebench_episodes,
    iter_webarena_coding_episodes,
)

SOURCES_DIR = Path("/data/turing-language-lab/omni-modal/sources")
QUARANTINE_SFT_DIR = Path("/home/xkq/桌面/dataset-review-quarantine/data/datasets_clean/sft")
DEFAULT_OUT_DIR = Path("/data/turing-language-lab/omni-modal/master-corpus-v1/sft")

BUCKETS = (
    ("b_2k", 2048),
    ("b_8k", 8192),
    ("b_32k", 32768),
    ("b_long", 10**9),
)


@dataclass
class _SimpleEpisode:
    episode_id: str
    source_id: str
    item_id: str
    modality: str
    messages: tuple[tuple[str, str], ...]


def pick_bucket(n_tokens: int) -> str:
    for name, upper in BUCKETS:
        if n_tokens <= upper:
            return name
    return "b_long"


def est_tokens(messages: list[dict[str, str]], hint_tokens: int = 0) -> int:
    if hint_tokens > 0:
        return hint_tokens
    chars = sum(len(m.get("content", "")) for m in messages)
    return max(1, int(round(chars / 3.3)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Consolidate ALL verified 2026 Frontier SFT into master-corpus-v1/sft/.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--val-every", type=int, default=200)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/8] Loading ALL held-out benchmark fingerprints for strict decontamination...")
    bench_fps = load_all_benchmark_fingerprints(BENCHMARKS_DIR)
    print(f"  Loaded {len(bench_fps):,} benchmark fingerprints.")

    handles = {name: (args.out_dir / f"train_{name}.jsonl").open("w", encoding="utf-8") for name, _ in BUCKETS}
    val_handle = (args.out_dir / "val.jsonl").open("w", encoding="utf-8")

    bucket_stats = {name: {"samples": 0, "tokens": 0} for name, _ in BUCKETS}
    val_stats = {"samples": 0, "tokens": 0}
    source_stats: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"samples": 0, "tokens": 0})
    domain_stats: collections.Counter[str] = collections.Counter()

    seen_dedup: set[str] = set()
    decontam_dropped = 0
    dedup_dropped = 0
    invalid_dropped = 0
    global_idx = 0

    def emit(
        sample_id: str,
        source_dataset: str,
        domain: str,
        messages: list[dict[str, str]],
        hint_tokens: int = 0,
    ) -> bool:
        nonlocal decontam_dropped, dedup_dropped, invalid_dropped, global_idx
        if len(messages) < 2:
            invalid_dropped += 1
            return False
        # Final guarantee: strict ChatML roles ONLY (`system`/`user`/`assistant`/`tool`),
        # zero <think>/<thought>/<reasoning> tags anywhere in assistant turns (incl. tool args),
        # and reject any sample whose user/tool turns contain literal Qwen3.5 <think>/<thought> control tags.
        for m in messages:
            if m.get("role") not in ("system", "user", "assistant", "tool"):
                invalid_dropped += 1
                return False
            content_low = m.get("content", "").lower()
            if m.get("role") == "assistant" and ("think" in content_low or "thought" in content_low or "reasoning" in content_low):
                m["content"] = strip_explicit_cot(m["content"])
                content_low = m["content"].lower()
            if "<think>" in content_low or "</think>" in content_low or "<thought>" in content_low or "</thought>" in content_low:
                invalid_dropped += 1
                return False
        # Verify at least one user & assistant turn and no empty assistant tail
        if messages[-1]["role"] != "assistant" or not messages[-1]["content"].strip():
            invalid_dropped += 1
            return False
        first_user = next((m["content"] for m in messages if m["role"] == "user" and m["content"].strip()), "")
        if len(first_user) < 10:
            invalid_dropped += 1
            return False
        h_full, h_pref = _prompt_fingerprints(first_user)
        if h_full in bench_fps or h_pref in bench_fps:
            decontam_dropped += 1
            return False
        dedup_key = hashlib.sha1((h_full + "|" + messages[-1]["content"][-200:]).encode("utf-8")).hexdigest()
        if dedup_key in seen_dedup:
            dedup_dropped += 1
            return False
        seen_dedup.add(dedup_key)

        ntok = est_tokens(messages, hint_tokens)
        rec = {
            "sample_id": sample_id,
            "source_dataset": source_dataset,
            "domain": domain,
            "est_tokens": ntok,
            "messages": messages,
        }
        line = json.dumps(rec, ensure_ascii=False)
        global_idx += 1
        source_stats[source_dataset]["samples"] += 1
        source_stats[source_dataset]["tokens"] += ntok
        domain_stats[domain] += 1
        if (global_idx % args.val_every) == 0:
            val_handle.write(line + "\n")
            val_stats["samples"] += 1
            val_stats["tokens"] += ntok
        else:
            bname = pick_bucket(ntok)
            handles[bname].write(line + "\n")
            bucket_stats[bname]["samples"] += 1
            bucket_stats[bname]["tokens"] += ntok
        return True

    def emit_ep(ep: _SimpleEpisode, domain: str) -> None:
        msgs = [{"role": r, "content": c} for r, c in ep.messages]
        emit(ep.episode_id, ep.source_id, domain, msgs)

    try:
        # 2. Pure Late-2026 GPT/Claude SWE, Coding, Claude-Code, Cursor, WebArena & FEniCSx Agent Traces
        print("[2/8] Ingesting Pure Late-2026 GPT/Claude SWE & Agentic Traces (strict teacher allowlist)...")
        for sid in ("longtail-swe-opus55", "longtail-swe-gpt61sol", "longtail-swe-gpt56sol", "longtail-swe-gpt56luna", "swe-rebench-py26", "swe-rebench-multi26"):
            sdir = SOURCES_DIR / sid
            if not sdir.is_dir():
                continue
            for pqp in sorted(sdir.rglob("*.parquet")):
                for ep in iter_swe_parquet_episodes(sid, pqp, episode_cls=_SimpleEpisode):
                    emit_ep(ep, "swe_agent_2026")

        for sid in ("gpt-5.6-sol-traces", "fable-5-traces"):
            sdir = SOURCES_DIR / sid
            if not sdir.is_dir():
                continue
            for jf in sorted(sdir.rglob("*.jsonl")):
                for ep in iter_coding_traces_jsonl_episodes(sid, jf, episode_cls=_SimpleEpisode):
                    emit_ep(ep, "coding_agent_2026")

        cc_dir = SOURCES_DIR / "claude-fable-5-claude-code"
        if cc_dir.is_dir():
            for jf in sorted(cc_dir.glob("*.jsonl")):
                for ep in iter_claude_code_session_episodes(jf, episode_cls=_SimpleEpisode):
                    emit_ep(ep, "coding_agent_2026")

        cur_dir = SOURCES_DIR / "fable-5-cursor-traces"
        if cur_dir.is_dir():
            for jf in sorted(cur_dir.glob("*.jsonl")):
                for ep in iter_cursor_traces_episodes(jf, episode_cls=_SimpleEpisode):
                    emit_ep(ep, "coding_agent_2026")

        wa_dir = SOURCES_DIR / "webarena-pro-frontier"
        if wa_dir.is_dir():
            for jf in sorted(wa_dir.rglob("*.jsonl")):
                for ep in iter_webarena_frontier_episodes(jf, episode_cls=_SimpleEpisode):
                    emit_ep(ep, "web_agent_2026")

        pde_dir = SOURCES_DIR / "gpt6-fenicsx-pde"
        if pde_dir.is_dir():
            for ep in iter_fenicsx_pde_episodes(sorted(pde_dir.glob("*")), episode_cls=_SimpleEpisode):
                emit_ep(ep, "scientific_pde_2026")

        # Plan-A Verified Late-2026 Institutional Agentic Corpora
        sc_dir = SOURCES_DIR / "share-codex-2026"
        if sc_dir.is_dir():
            for jf in sorted(sc_dir.glob("*.jsonl")):
                for ep in iter_share_codex_episodes(jf, episode_cls=_SimpleEpisode):
                    emit_ep(ep, "coding_agent_2026")

        for pb_dir in sorted(SOURCES_DIR.glob("pb-traj-*")):
            if pb_dir.is_dir():
                for ep in iter_testsuitebench_episodes(pb_dir, source_id=pb_dir.name, episode_cls=_SimpleEpisode):
                    emit_ep(ep, "swe_agent_2026")

        fcs_dir = SOURCES_DIR / "frontiercs2-2026"
        if fcs_dir.is_dir():
            for ep in iter_frontiercs2_episodes(fcs_dir, episode_cls=_SimpleEpisode):
                emit_ep(ep, "frontier_cs_research_2026")

        tbs_dir = SOURCES_DIR / "terminal-bench-science-2026"
        if tbs_dir.is_dir():
            for ep in iter_terminal_bench_science_episodes(tbs_dir, episode_cls=_SimpleEpisode):
                emit_ep(ep, "scientific_agent_2026")

        ptb_dir = SOURCES_DIR / "posttrainbench-2026"
        if ptb_dir.is_dir():
            for ep in iter_posttrainbench_episodes(ptb_dir, episode_cls=_SimpleEpisode):
                emit_ep(ep, "ml_posttrain_research_2026")

        wac_dir = SOURCES_DIR / "webarena-pro-coding-2026"
        if wac_dir.is_dir():
            for ep in iter_webarena_coding_episodes(wac_dir, episode_cls=_SimpleEpisode):
                emit_ep(ep, "web_coding_agent_2026")
        print(f"  After 2026 SWE/Agentic/Research: total={global_idx:,} ({time.time()-t0:.1f}s)", flush=True)

        # 3. 2026 ArXivMath, BrokenArXiv & ArXivLean (ONLY GPT-6.3/6.2/6.1/6/5.6 & Claude-5+; EXCLUDING held-out 0626/1026/arxivlean-0926!)
        print("[3/8] Ingesting 2026 ArXivMath (0126..1126 excl. 0626/1026), BrokenArXiv (0426..1126 excl. 6 held-out 0626 IDs) & ArXivLean (0326/0626/1126)...")
        for sid in ("arxivmath-0126", "arxivmath-0226", "arxivmath-0326", "arxivmath-0426", "arxivmath-0526", "arxivmath-0826", "arxivmath-0926", "arxivmath-1126"):
            sdir = SOURCES_DIR / sid
            if sdir.is_dir():
                for pqp in sorted(sdir.rglob("*.parquet")):
                    for ep in iter_matharena_episodes(sid, pqp, episode_cls=_SimpleEpisode):
                        emit_ep(ep, "research_math_2026")
        for sid in ("brokenarxiv-0426", "brokenarxiv-0526", "brokenarxiv-0626", "brokenarxiv-0826", "brokenarxiv-0926", "brokenarxiv-1026", "brokenarxiv-1126"):
            sdir = SOURCES_DIR / sid
            excl = BROKENARXIV_0626_HELDOUT_PAPER_IDS if sid == "brokenarxiv-0626" else None
            if sdir.is_dir():
                for pqp in sorted(sdir.rglob("*.parquet")):
                    for ep in iter_matharena_episodes(sid, pqp, episode_cls=_SimpleEpisode, exclude_paper_ids=excl):
                        emit_ep(ep, "research_math_disproof_2026")
        for sid in ("arxivlean-0326", "arxivlean-0626", "arxivlean-1126"):
            sdir = SOURCES_DIR / sid
            if sdir.is_dir():
                for pqp in sorted(sdir.rglob("*.parquet")):
                    for ep in iter_matharena_episodes(sid, pqp, episode_cls=_SimpleEpisode):
                        emit_ep(ep, "lean4_formal")
        print(f"  After ArXiv/BrokenArXiv 2026: total={global_idx:,} ({time.time()-t0:.1f}s)", flush=True)

        # 4. Pure Claude Opus 5.5 Clean Instruction & Reasoning SFT (asparius/dolci-*-opus5.5, answer-only, zero <think>)
        print("[4/8] Ingesting Pure Claude Opus 5.5 Instruction & Reasoning SFT (asparius/dolci-*-opus5.5)...")
        for sid in ("dolci-instruct-sft-opus5.5", "dolci-think-sft-opus5.5"):
            sdir = SOURCES_DIR / sid
            if sdir.is_dir():
                for jf in sorted(sdir.glob("*.jsonl")):
                    for ep in iter_dolci_opus55_episodes(jf, source_id=sid, episode_cls=_SimpleEpisode):
                        emit_ep(ep, "opus55_general_reasoning")
        print(f"  After Claude Opus 5.5 SFT: total={global_idx:,} ({time.time()-t0:.1f}s)", flush=True)

        # 5. Compiler-Verified Formal Lean 4 Proofs (0 sorry, formal ground truth — Goedel-Lean4-v2 retained per user policy)
        print("[5/8] Ingesting Goedel-Lean4-v2 (compiler-verified formal Lean 4 code blocks, zero prose/sorry)...")
        gl_dir = SOURCES_DIR / "goedel-lean4-v2"
        if gl_dir.is_dir():
            for pqp in sorted(gl_dir.rglob("*.parquet")):
                for ep in iter_goedel_lean4_episodes(pqp, episode_cls=_SimpleEpisode):
                    emit_ep(ep, "lean4_formal")
        print(f"  After Goedel-Lean4-v2: total={global_idx:,} ({time.time()-t0:.1f}s)", flush=True)

        # 6. Clean Quarantine Formal Truth SFT (OpenAI Lean v4.34.1, Mathlib v4.33.1, Human FOLIO ONLY!)
        print("[6/8] Ingesting OpenAI Lean v4.34.1, Mathlib v4.33.1 & Human FOLIO (purging ALL non-GPT/Claude prose)...")
        allowed_q_sources = {
            "openai/math:lean_frontier_cloze": "lean4_formal",
            "leanprover-community/mathlib4:v4.33.1_cloze": "lean4_formal",
            "tasksource/folio": "formal_logic",
        }
        for jf in sorted(QUARANTINE_SFT_DIR.glob("*.jsonl")):
            with jf.open("r", encoding="utf-8", errors="replace") as f:
                for idx, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    src = str(obj.get("source_dataset") or "")
                    if src not in allowed_q_sources:
                        continue
                    dom = allowed_q_sources[src]
                    raw_msgs = obj.get("messages") or []
                    clean_msgs = []
                    bad_lean = False
                    for m in raw_msgs:
                        role = str(m.get("role") or "")
                        txt = str(m.get("content") or "")
                        if role == "assistant":
                            txt = strip_explicit_cot(txt)
                            if dom == "lean4_formal" and has_lean_sorry_or_admit(txt):
                                bad_lean = True
                                break
                        else:
                            txt = sanitize_chatml_literal(txt).strip()
                        if role in ("system", "user", "assistant", "tool") and txt:
                            clean_msgs.append({"role": role, "content": txt})
                    if bad_lean:
                        invalid_dropped += 1
                        continue
                    emit(str(obj.get("sample_id") or f"qsft:{jf.stem}:{idx}"), src, dom, clean_msgs, int(obj.get("qwen3_tokens") or 0))
        print(f"  After Formal Lean4 + FOLIO: total={global_idx:,} ({time.time()-t0:.1f}s)", flush=True)
        print("[7/8] Finalizing buckets and flushing files...")
    finally:
        for h in handles.values():
            h.close()
        val_handle.close()

    # 8. Manifest
    print("[8/8] Writing master-corpus-v1/sft/manifest.json...")
    manifest = {
        "schema": "atsa-master-sft-v3-pure-gpt-claude-2026",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "teacher_policy": (
            "Strict late-2026 OpenAI GPT (GPT-6.3/6.2/6.1/6/5.6) & Anthropic Claude "
            "(Opus 5.5/5, Fable 5.2/5.1/5, Sonnet 5) for natural-language/agentic SFT, "
            "plus Lean 4 compiler-verified zero-sorry formal proof bodies & human FOLIO."
        ),
        "total_train_samples": sum(v["samples"] for v in bucket_stats.values()),
        "total_train_est_tokens": sum(v["tokens"] for v in bucket_stats.values()),
        "val": val_stats,
        "buckets": bucket_stats,
        "decontaminated_dropped": decontam_dropped,
        "dedup_dropped": dedup_dropped,
        "invalid_dropped": invalid_dropped,
        "purged_junk_and_non_gpt_claude_sources": [
            "nvidia/Nemotron-SFT-Math-v4 (DeepSeek-V4-Pro teacher — quarantined)",
            "All Gemini-4/3.8, DeepSeek-V4, Qwen3.x, Kimi-K3, Grok-4.7, GLM, Mistral, 4.x rows in SWE-rebench, WebArena-Pro & MathArena",
            "nlile/NuminaMath-1.5-proofs-only-strict & phase4b/numina_math_tir (2024/2025 older models)",
            "nvidia/Nemotron-Math-Proofs-v3-SFT (non-GPT/Claude)",
            "tasksource/proofwriter (35k toy syllogisms) & hitachi-nlp/FLD.v2 (30k dummy-word logic)",
            "Thomas-X-Yang/gsm8k-prolog, old Lisp/Elisp/Racket cloze & rosetta-code",
            "Caught HF fakes rejected prior to download: MoreThought/Fable-5.1*, saidutta69, PrometheusML1256, KeremTT/FABLE-5.2, FlaneAI/*, FVLabs",
            "All explicit <think>/<thought>/<reasoning>/reasoning_content/thinking blocks",
        ],
        "by_domain": dict(domain_stats.most_common()),
        "by_source": dict(sorted(source_stats.items(), key=lambda kv: -kv[1]["tokens"])),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

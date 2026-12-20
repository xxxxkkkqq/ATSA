# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stream-extract verified frontier agent trajectories from WebArena-Pro tar.zst archives.

Streams `metadata/*.jsonl` and `archives/*.tar.zst` over `hf-mirror.com` with bounded RAM,
retaining ONLY `success == 1` verified multi-turn agent trajectories while dropping `.png`
browser dumps and stripping explicit `reasoning_content` scratchpads at ingest time.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import tarfile
import time
from typing import Any
import urllib.request
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runtime_config as runtime  # noqa: E402

OMNI_SOURCES = runtime.SOURCES_DIR
DEFAULT_OUT_DIR = OMNI_SOURCES / "webarena-pro-frontier"
HF_MIRROR = "https://hf-mirror.com/datasets"

FRONTIER_COHORTS: tuple[dict[str, Any], ...] = (
    {
        "cohort_id": "claude-opus-5.5",
        "repo": "WebArena-Pro/neurips_2026_traces_coding_agents",
        "revision": "e0736e66af0577acaf3a117ec1a065e4a98278bf",
        "metadata_path": "metadata/claude-code-opus-5.5.jsonl",
        "archives": ("archives/test/claude-code-opus-5.5.tar.zst",),
        "canonical_model": "claude-opus-5.5",
        "agent_scaffold": "claude-code",
        "license": "mit",
    },
    {
        "cohort_id": "gpt-6.1-sol",
        "repo": "WebArena-Pro/neurips_2026_traces_coding_agents",
        "revision": "e0736e66af0577acaf3a117ec1a065e4a98278bf",
        "metadata_path": "metadata/codex-gpt-6.1-sol.jsonl",
        "archives": ("archives/test/codex-gpt-6.1-sol.tar.zst",),
        "canonical_model": "gpt-6.1-sol",
        "agent_scaffold": "codex",
        "license": "mit",
    },
    {
        "cohort_id": "gpt-6.2-sol",
        "repo": "WebArena-Pro/traces_codex_gpt-6.2_sol_high",
        "revision": "3782609b34fa78c954e54e0829f34c8b293b77fa",
        "metadata_path": "metadata/selected.jsonl",
        "archives": tuple(f"archives/selected-0{i}.tar.zst" for i in range(6)),
        "canonical_model": "gpt-6.2-sol",
        "agent_scaffold": "codex",
        "license": "mit",
    },
    {
        "cohort_id": "gpt-6.2-astra",
        "repo": "WebArena-Pro/traces_codex_gpt-6.2_astra_high",
        "revision": "fe1c9f27ca6bd5e44dda6c74593a04df0fbf43e0",
        "metadata_path": "metadata/selected.jsonl",
        "archives": tuple(f"archives/selected-0{i}.tar.zst" for i in range(6)),
        "canonical_model": "gpt-6.2-astra",
        "agent_scaffold": "codex",
        "license": "mit",
    },
    {
        "cohort_id": "gemini-4-neon",
        "repo": "WebArena-Pro/traces_gemini_cli_gemini-4-neon_high",
        "revision": "e9d98c85b69a64dd8f897fa007eea423b4e7728b",
        "metadata_path": "metadata/selected.jsonl",
        "archives": tuple(f"archives/selected-0{i}.tar.zst" for i in range(6)),
        "canonical_model": "gemini-4-neon",
        "agent_scaffold": "gemini-cli",
        "license": "mit",
    },
    {
        "cohort_id": "gemini-4-carbon",
        "repo": "WebArena-Pro/traces_gemini_cli_gemini-4-carbon_high",
        "revision": "4b119c23c7157bc1eed2e9e1ceee426a6959d4c3",
        "metadata_path": "metadata/selected.jsonl",
        "archives": tuple(f"archives/selected-0{i}.tar.zst" for i in range(6)),
        "canonical_model": "gemini-4-carbon",
        "agent_scaffold": "gemini-cli",
        "license": "mit",
    },
)


def _open_url(url: str, timeout: int = 90):
    for attempt in range(8):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Turing-Language-Lab-omni-acquisition/1.0",
                    "Accept-Encoding": "identity",
                },
            )
            return urllib.request.urlopen(req, timeout=timeout)
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(30.0, 2.0 * (attempt + 1)))



_BASE64_JSON_IMG_RE = re.compile(
    r'\{\s*"type"\s*:\s*"image"[^}]*"(?:data|source|base64)"\s*:\s*"[^"]{128,}"[^}]*\}',
    re.DOTALL,
)
_BASE64_RAW_RE = re.compile(
    r"(?:data:image/[a-zA-Z0-9+.-]+;base64,|iVBORw0KGgo|/9j/4AAQSkZJRg)[A-Za-z0-9+/=\s]{128,}"
)


def strip_observation_base64(obs: Any) -> Any:
    """Remove embedded base64 screenshot blobs from Harbor tool observations while keeping text/DOM."""
    if isinstance(obs, dict):
        if obs.get("type") == "image":
            return {"type": "image", "omitted": True}
        return {
            k: strip_observation_base64(v)
            for k, v in obs.items()
            if k not in ("base64", "image_base64", "screenshot_base64")
        }
    if isinstance(obs, list):
        return [strip_observation_base64(x) for x in obs]
    if isinstance(obs, str):
        s = _BASE64_JSON_IMG_RE.sub('{"type":"image","omitted":true}', obs)
        return _BASE64_RAW_RE.sub("[image omitted]", s)
    return obs


def _sanitize_steps_implicit_cot(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip `reasoning_content` / explicit thought fields while keeping message, tool_calls, and observation."""
    cleaned: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        source = str(step.get("source") or "").strip()
        if source not in ("system", "user", "agent"):
            continue
        entry: dict[str, Any] = {
            "step_id": step.get("step_id"),
            "source": source,
            "message": str(step.get("message") or ""),
        }
        if step.get("tool_calls"):
            entry["tool_calls"] = step["tool_calls"]
        if step.get("observation"):
            entry["observation"] = strip_observation_base64(step["observation"])
        cleaned.append(entry)
    return cleaned


def extract_cohort(cohort: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    cohort_id = cohort["cohort_id"]
    dest_path = out_dir / f"{cohort_id}.jsonl"
    receipt_path = out_dir / f"{cohort_id}.jsonl.receipt.json"
    if dest_path.is_file() and receipt_path.is_file():
        meta = json.loads(receipt_path.read_text(encoding="utf-8"))
        print(json.dumps({"cohort": cohort_id, "status": "cached", "records": meta.get("records")}), flush=True)
        return meta

    repo = cohort["repo"]
    rev = cohort["revision"]
    meta_url = f"{HF_MIRROR}/{repo}/resolve/{rev}/{cohort['metadata_path']}"
    with _open_url(meta_url) as resp:
        meta_lines = [
            json.loads(line)
            for line in resp.read().decode("utf-8").splitlines()
            if line.strip()
        ]

    wanted_by_archive: dict[str, dict[str, dict[str, Any]]] = {}
    for row in meta_lines:
        if row.get("success") not in (1, True):
            continue
        if row.get("valid_grade") is False:
            continue
        archive = str(row.get("archive") or "")
        trial_dir = str(row.get("trial_dir") or "").rstrip("/")
        if not archive or not trial_dir:
            continue
        traj_member = f"{trial_dir}/agent/trajectory.json"
        wanted_by_archive.setdefault(archive, {})[traj_member] = row

    started = time.monotonic()
    tmp_path = out_dir / f"{cohort_id}.jsonl.tmp"
    extracted = 0
    archives_order = [a for a in cohort["archives"] if a in wanted_by_archive]
    for extra_arch in sorted(wanted_by_archive):
        if extra_arch not in archives_order:
            archives_order.append(extra_arch)

    with tmp_path.open("w", encoding="utf-8") as out_f:
        for arch_rel in archives_order:
            targets = dict(wanted_by_archive.get(arch_rel, {}))
            if not targets:
                continue
            arch_url = f"{HF_MIRROR}/{repo}/resolve/{rev}/{arch_rel}"
            print(
                json.dumps(
                    {
                        "cohort": cohort_id,
                        "archive": arch_rel,
                        "wanted_trajectories": len(targets),
                        "status": "streaming",
                    }
                ),
                flush=True,
            )
            found_in_arch = 0
            dctx = zstd.ZstdDecompressor()
            with _open_url(arch_url, timeout=120) as resp:
                with dctx.stream_reader(resp, read_size=1024 * 1024) as zreader:
                    with tarfile.open(fileobj=zreader, mode="r|") as tf:
                        for member in tf:
                            if not member.isfile():
                                continue
                            name = member.name.lstrip("./")
                            meta_row = targets.get(name)
                            if meta_row is None:
                                continue
                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            raw_traj = json.loads(fobj.read().decode("utf-8"))
                            steps = _sanitize_steps_implicit_cot(raw_traj.get("steps") or [])
                            if len(steps) < 2:
                                continue
                            record = {
                                "cohort_id": cohort_id,
                                "repo": repo,
                                "revision": rev,
                                "license": cohort["license"],
                                "canonical_model": cohort["canonical_model"],
                                "agent_scaffold": cohort["agent_scaffold"],
                                "task_id": str(meta_row.get("task_id")),
                                "trial_id": str(
                                    meta_row.get("trial")
                                    or raw_traj.get("session_id")
                                    or f"{cohort_id}:task-{meta_row.get('task_id')}"
                                ),
                                "success": 1,
                                "reward": float(meta_row.get("reward", 1.0)),
                                "steps": steps,
                            }
                            out_f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                            extracted += 1
                            found_in_arch += 1
                            if found_in_arch >= len(targets):
                                break
            out_f.flush()

    tmp_path.replace(dest_path)
    receipt = {
        "cohort_id": cohort_id,
        "repo": repo,
        "revision": rev,
        "license": cohort["license"],
        "canonical_model": cohort["canonical_model"],
        "agent_scaffold": cohort["agent_scaffold"],
        "records": extracted,
        "bytes": dest_path.stat().st_size,
        "seconds": round(time.monotonic() - started, 2),
        "extracted_at": datetime.now().astimezone().isoformat(),
        "implicit_cot_enforced": True,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"cohort": cohort_id, "status": "completed", **receipt}), flush=True)
    return receipt


def sanitize_existing_dir(out_dir: Path) -> list[dict[str, Any]]:
    """In-place stream-sanitize already extracted `*.jsonl` files to strip any embedded base64 blobs."""
    results: list[dict[str, Any]] = []
    for jsonl_path in sorted(out_dir.glob("*.jsonl")):
        tmp_path = jsonl_path.with_suffix(".jsonl.clean.tmp")
        before_bytes = jsonl_path.stat().st_size
        records = 0
        with jsonl_path.open("r", encoding="utf-8") as src, tmp_path.open(
            "w", encoding="utf-8"
        ) as dst:
            for line in src:
                if not line.strip():
                    continue
                row = json.loads(line)
                row["steps"] = _sanitize_steps_implicit_cot(row.get("steps") or [])
                dst.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                records += 1
        tmp_path.replace(jsonl_path)
        after_bytes = jsonl_path.stat().st_size
        receipt_path = out_dir / f"{jsonl_path.name}.receipt.json"
        if receipt_path.is_file():
            rec = json.loads(receipt_path.read_text(encoding="utf-8"))
            rec["bytes"] = after_bytes
            rec["base64_stripped"] = True
            receipt_path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        info = {
            "file": jsonl_path.name,
            "records": records,
            "before_bytes": before_bytes,
            "after_bytes": after_bytes,
        }
        print(json.dumps(info), flush=True)
        results.append(info)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cohort", action="append", default=[])
    parser.add_argument("--sanitize-existing", action="store_true")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.sanitize_existing:
        sanitize_existing_dir(args.output_dir)
        return 0
    selected = [
        c for c in FRONTIER_COHORTS if not args.cohort or c["cohort_id"] in args.cohort
    ]
    if not selected:
        raise ValueError("no matching frontier cohorts")

    summaries = [extract_cohort(c, args.output_dir) for c in selected]
    print(
        json.dumps(
            {
                "cohorts": len(summaries),
                "total_records": sum(int(s.get("records", 0)) for s in summaries),
                "total_bytes": sum(int(s.get("bytes", 0)) for s in summaries),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

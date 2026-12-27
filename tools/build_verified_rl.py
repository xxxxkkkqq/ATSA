# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Build or fully recheck a standalone six-track, execution-gated RL version."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from itertools import batched
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any
import unicodedata
import warnings

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from src import runtime_config as runtime  # noqa: E402
from src.agentic_rl import ParametricVariantGenerator  # noqa: E402
from src.rl_v3.envs import SharedRLToolResources  # noqa: E402
from src.rl_v3.sandbox import is_bwrap_available  # noqa: E402
from src.rl_v3.tasks import RL_V3_TRACKS, TIER_FILES  # noqa: E402
from tools.build_verified_rl_admission import (  # noqa: E402
    Rejected, legacy_task, require, validate_task,
)
from tools.build_verified_rl_tasks import (  # noqa: E402
    EVAL_FAMILIES, TRAIN_FAMILIES, generated_task,
)

SCHEMA = "atsa-verified-rl-v1"
FILES = [f"train/{name}" for name in TIER_FILES.values()] + ["eval.jsonl"]
ADVANCED_HOLDOUT = "advanced_math_holdout.jsonl"
_V6_MANIFEST_SHA256 = "310eb9140bbd1d0868a79e62b3f5fa38fc2ce94fda4bc0d0b204c281753d889f"
Key = tuple[str, str]
Task = dict[str, Any]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def require_v6_manifest(manifest: dict) -> None:
    """Pin all V6 metadata except the local name of its predecessor."""
    extension = manifest.get("extension", {}).copy()
    parent = extension.pop("base", None)
    normalized = {**manifest, "extension": extension}
    require(isinstance(parent, str) and parent and _digest(_canonical(normalized)) == _V6_MANIFEST_SHA256,
            "expected the complete V6 project training release")


def _problem_keys(prompt: str) -> set[Key]:
    # Undo family-specific wrappers that masked duplicates across phases 4A/4B.
    body = unicodedata.normalize("NFKC", prompt).casefold().strip()
    for suffix in (
        "required function signature:", "public sample checks:",
        "the following candidate implementation contains one or more bugs",
        "write a complete, self-contained python function satisfying the specification",
        "repair the implementation in solution.py.", "put your final answer in \\boxed",
        "you may write python/sympy scripts or search mathematical theorems",
        "use an integer for whole numbers, otherwise a reduced fraction p/q. omit units.",
    ):
        body = body.partition(suffix)[0]
    body = re.sub(r"\b(theorem|lemma)\s+[\w.']+", "theorem", body)
    body = re.sub(r"[\s`$]+", "", body).strip(".。")
    if not body:
        return set()
    mask = re.sub(r"[-+]?\d+(?:\.\d+)?", "#", body)
    return {("prompt", _digest(body)), ("template_shape", _digest(mask))}


def _tests_key(source: str) -> str:
    # Ignore Python whitespace, comments and test function renaming. Keep
    # literals, operators and the tested API, which distinguish test suites.
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return _digest("".join(source.split()))
    names = {node.name: f"case_{i}" for i,node in enumerate(module.body)
             if isinstance(node, ast.FunctionDef) and node.name.startswith("test")}
    for node in ast.walk(module):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.name = names[node.name]
        elif isinstance(node, ast.Name) and node.id in names:
            node.id = names[node.id]
    return _digest(ast.dump(module))


def fingerprints(row: Task) -> set[Key]:
    """Source identity, normalized question, explicit/inferred family and tests."""
    keys: set[Key] = set()
    if row.get("task_id"):
        keys.add(("id", _digest(str(row["task_id"]))))
    dataset = row.get("source_dataset") or row.get("source_id") or ""
    item = row.get("item_id") or (row.get("source_id") if row.get("source_dataset") else None)
    if dataset and item is not None:
        origin = f"{str(dataset).rsplit('/',1)[-1]}:{item}".casefold()
        keys.add(("source", _digest(origin)))
    if row.get("template_id") is not None:
        keys.add(("template_id",_digest(str(row["template_id"]).casefold())))
    for name in ("prompt","question","problem"):
        if isinstance(row.get(name),str):
            keys.update(_problem_keys(row[name]))
    payload = row.get("verifier_payload") or {}
    public = payload.get("public_test_code") or row.get("public_test_code") or ""
    private = payload.get("test_code") or row.get("test_code") or ""
    for suite in {public, private, f"{public}\n{private}".strip()}:
        if suite:
            keys.add(("tests",_tests_key(suite)))
    for encoded in (payload.get("tests_io"),row.get("lcb_test_cases")):
        if encoded:
            keys.add(("tests",_digest(_canonical(encoded))))
    return keys


def _read(path: Path, sources: dict[str,dict] | None = None, *, label: str = "") -> Iterator[Task]:
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if line.strip():
                count += 1
                yield json.loads(line)
    if sources is not None:
        require(count, f"empty_input:{path.name}")
        sources[label or path.name] = {"sha256":digest.hexdigest(), "rows":count}


def _raw_benchmark_prompts(sources: dict) -> Iterator[str]:
    """Include held-out originals and suites omitted from the prepared evaluation files."""
    import pyarrow.parquet as pq

    raw = runtime.BENCHMARKS_ROOT / "raw"
    columns = (
        "prompt", "question", "problem", "original_question", "original_problem",
        "question_content", "formal_statement", "description", "reasoning_q", "turns",
    )
    for path in sorted([*raw.rglob("*.jsonl"), *raw.rglob("*.parquet")]):
        label = f"heldout/raw/{path.relative_to(raw)}"
        if path.suffix == ".jsonl":
            rows = _read(path, sources, label=label)
        else:
            # Select text columns only, especially in multimodal datasets.
            with pq.ParquetFile(path) as parquet:
                names = [c for c in columns if c in parquet.schema_arrow.names]
                require(names, f"unsupported_benchmark:{label}")
                rows = parquet.read(columns=names).to_pylist()
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            sources[label] = {"sha256": digest, "rows": len(rows)}
        found = False
        for row in rows:
            for name in columns:
                value = row.get(name)
                if name == "turns" and isinstance(value, list) and value:
                    value = value[0]
                if isinstance(value, str) and value.strip():
                    found = True
                    yield value
        require(found, f"empty_benchmark:{label}")


def _historical_guards(sources: dict, wanted_eval: set[Key]) -> tuple[set[Key], set[Key]]:
    """Keep only intersections with the proposed eval pool when scanning old training rows."""
    prior_eval: set[Key] = set()
    prior_train: set[Key] = set()
    phase4 = runtime.PREPARED_V3_DIR / "phase-4-rlvr"
    fixed = [
        phase4 / "tasks-eval.jsonl", runtime.EVAL_TASKS,
        runtime.AGENTIC_TASKS_PATH.with_name("tasks-eval.jsonl"),
        *(runtime.BENCHMARKS_ROOT / "prepared-v1" / (name + ".jsonl") for name in (
            "matharena_2026", "livebench_postcutoff", "gsm_symbolic", "livecodebench_v5_v6",
            "lean4_verina_2026", "vision_indispensable",
        )),
    ]
    for path in fixed:
        for row in _read(path,sources,label=f"heldout/{path.parent.name}/{path.name}"):
            prior_eval.update(fingerprints(row))
    for prompt in _raw_benchmark_prompts(sources):
        prior_eval.update(_problem_keys(prompt))
    old = [*(runtime.RL_DIR / name for name in TIER_FILES.values()),
           phase4 / "tasks.jsonl", runtime.AGENTIC_TASKS_PATH,
           runtime.PREPARED_V3_DIR / "phase-4b-math-tir/tasks_2025_comp_math.jsonl"]
    for path in old:
        for row in _read(path,sources,label=f"train/{path.parent.name}/{path.name}"):
            prior_train.update(wanted_eval.intersection(fingerprints(row)))
    generator = ParametricVariantGenerator()
    for family in generator.FAMILIES:
        for difficulty in (1,2,3):
            example = generator.generate(20261225,family=family,difficulty=difficulty)
            prior_train.update(_problem_keys(example.prompt))
    # Only the user content in a supervised conversation is a candidate question.
    for path in sorted(runtime.SFT_V3_DIR.glob("*.jsonl")):
        heldout = path.name.startswith("val")
        for row in _read(path,sources,label=f"sft/{path.name}"):
            for message in row.get("messages",[]):
                if message.get("role") != "user" or not isinstance(message.get("content"),str):
                    continue
                keys = _problem_keys(message["content"])
                if heldout:
                    prior_eval.update(keys)
                else:
                    prior_train.update(wanted_eval.intersection(keys))
    return prior_train, prior_eval


def _within(keys: set[Key]) -> set[Key]:
    # Parameter variants of a family may coexist inside a single split only.
    return {item for item in keys if item[0] not in {"template_id", "template_shape"}}


def _check(row: Task, resources: SharedRLToolResources) -> str | None:
    try:
        validate_task(row, resources)
    except Rejected as exc:
        return str(exc)
    return None


def _validated(rows: Iterable[Task], workers: int) -> Iterator[tuple[Task,str | None]]:
    """Bound resident references and sandbox concurrency. Always yield in input order."""
    resources = SharedRLToolResources(max_workers=workers,knowledge_db_path=None)
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for group in batched(rows,workers * 4):
                pending = [executor.submit(_check,row,resources) for row in group]
                for row, result in zip(group,pending,strict=True):
                    yield row,result.result()
    finally:
        resources.close()


def _fixed_pool(seed: int, per_track: int) -> list[Task]:
    # Interleave domains and templates so a fixed prefix covers each domain.
    rows = []
    for offset in range(per_track * 3):
        for track in RL_V3_TRACKS:
            families = EVAL_FAMILIES[track]
            index, position = divmod(offset, len(families))
            rows.append(generated_task("eval",track,families[position],index,seed))
    return rows


def _select_eval(pool: list[Task], forbidden: set[Key], count: int,
                 excluded: Counter) -> tuple[list[Task], set[Key]]:
    selected: list[Task] = []
    keys: set[Key] = set()
    counts = Counter()
    for row in pool:
        track = row["rl_track"]
        if counts[track] == count:
            continue
        current = fingerprints(row)
        conflict = (current & forbidden) | (_within(current) & keys)
        if conflict:
            excluded[f"eval_overlap:{min(conflict)[0]}"] += 1
            continue
        keys.update(current)
        selected.append(row)
        counts[track] += 1
    require(all(counts[t] == count for t in RL_V3_TRACKS), f"insufficient disjoint eval pool {counts}")
    return selected,keys


# Limit repeated draws from small finite parameter spaces (e.g. permutations
# and induction). Duplicates are filtered independently of these ceilings.
_FAMILY_LIMITS = {
    "inversions":128, "forbidden":256, "necklaces":240, "draws":384,
    "rectangles":300, "spaced":220, "stairs":32, "gap":32, "longest":80,
    "quota":160, "ranking":160,
}
_TRACK_LIMITS = {"lean4_formal":160, "swe_workspace":256, "agentic_ood_harness":400, "code_algo":160}


def _procedural(seed:int, per_family:int) -> Iterator[Task]:
    for track in RL_V3_TRACKS:
        for family in TRAIN_FAMILIES[track]:
            bound = min(per_family,_TRACK_LIMITS.get(track,per_family),_FAMILY_LIMITS.get(family,per_family))
            for index in range(bound):
                yield generated_task("train",track,family,index,seed)


def _legacy(excluded:Counter, limit:int) -> Iterator[Task]:
    from tools.verified_rl_math_sources import convert_legacy_math

    for filename in TIER_FILES.values():
        for row in _read(runtime.RL_DIR / filename):
            result = convert_legacy_math(row)
            if result is not None:
                yield result
    # Prefer repairs before plain synthesis for the same source identity.
    paths = [runtime.AGENTIC_TASKS_PATH, runtime.PREPARED_V3_DIR / "phase-4-rlvr/tasks.jsonl"]
    for path in paths:
        processed = 0
        for raw in _read(path):
            if raw.get("source_id") != "rlvr-code-tests" or raw.get("verifier") != "code_test":
                continue
            if limit and processed >= limit:
                break
            processed += 1
            try:
                yield legacy_task(raw)
            except Rejected as exc:
                excluded[f"legacy:{exc}"] += 1


def _candidates(args: argparse.Namespace, upstream: list[Task], excluded: Counter) -> Iterator[Task]:
    for row in upstream:
        if row["split"] == "train":
            yield row
    yield from _procedural(args.seed,args.train_per_family)
    yield from _legacy(excluded,args.legacy_limit)


def _admit_training(
    rows: Iterable[Task], forbidden: set[Key], workers:int, excluded: Counter,
    *, existing: Iterable[Task] = (),
) -> list[Task]:
    accepted = list(existing)
    seen: set[Key] = set()
    for row in accepted:
        seen.update(_within(fingerprints(row)))

    def eligible() -> Iterator[Task]:
        for row in rows:
            require(row.get("split") == "train" and row.get("math_role", "train") == "train",
                    "non_training_candidate")
            keys = fingerprints(row)
            match = keys & forbidden
            if match:
                excluded[f"train_overlap:{min(match)[0]}"] += 1
                continue
            match = _within(keys) & seen
            if match:
                excluded[f"train_duplicate:{min(match)[0]}"] += 1
                continue
            yield row
    for row, reason in _validated(eligible(),workers):
        if reason is not None:
            if row.get("generation") or row.get("source_kind") in {
                "derived_science", "derived_graph", "derived_quantitative", "advanced_math",
            }:
                raise RuntimeError(f"generated reference failed: {row['task_id']} ({reason})")
            excluded[f"{row['source_kind']}:{reason}"] += 1
            continue
        # A pending row might duplicate a neighbor in its bounded worker batch.
        keys = _within(fingerprints(row))
        match = keys & seen
        if match:
            excluded[f"train_duplicate:{min(match)[0]}"] += 1
            continue
        seen.update(keys)
        accepted.append(row)
        if len(accepted)%1000 == 0:
            print(f"[admission] accepted={len(accepted)} last={row['task_id']}",flush=True)
    require({r["rl_track"] for r in accepted} == set(RL_V3_TRACKS), "incomplete training coverage")
    return accepted


def _statistics(rows: list[Task]) -> dict:
    return {
        "rows":len(rows),
        "by_track":dict(Counter(r["rl_track"] for r in rows)),
        "by_tier":dict(Counter(str(r["difficulty_tier"]) for r in rows)),
        "by_template":dict(Counter(r["template_id"] for r in rows)),
        "by_source":dict(Counter(r["source_dataset"] for r in rows)),
        "by_origin":dict(Counter(r.get("source_kind","generated") for r in rows)),
        "multi_module_projects":sum(len(r["verifier_payload"].get("starter_files",{}))>1 for r in rows),
        "staged_tool_jobs":sum(r["verifier_payload"].get("tool_job",{}).get("mode")=="staged" for r in rows),
    }


def _write_rows(path: Path, rows: Iterable[Task]) -> dict:
    digest = hashlib.sha256()
    count = 0
    with path.open("xb") as stream:
        for row in rows:
            line = (_canonical(row) + "\n").encode()
            digest.update(line)
            stream.write(line)
            count += 1
        stream.flush()
        os.fsync(stream.fileno())
    return {"sha256":digest.hexdigest(),"rows":count}


def _check_disjoint(train: list[Task], evaluation: list[Task], prior_train: set[Key],
                    prior_eval: set[Key]) -> None:
    seen: set[Key] = set()
    fixed: set[Key] = set()
    for row in evaluation:
        keys = fingerprints(row)
        require(not (keys & prior_train or keys & prior_eval), f"historical overlap: {row['task_id']}")
        require(not (_within(keys)&fixed), f"duplicate eval item: {row['task_id']}")
        fixed.update(keys)
    for row in train:
        keys = fingerprints(row)
        require(not (keys & fixed or keys & prior_eval), f"train/eval overlap: {row['task_id']}")
        require(not (_within(keys)&seen), f"duplicate train item: {row['task_id']}")
        seen.update(_within(keys))


def _holdout_summary(items: list[Task], file_info: dict) -> dict:
    return {"file": ADVANCED_HOLDOUT, **file_info,
            "by_level": dict(Counter(row["capability_level"] for row in items)),
            "by_template": dict(Counter(row["template_id"] for row in items))}


def read_advanced_math_holdout(path: Path, manifest: dict) -> list[Task]:
    """Keep the standalone probe outside both the sampler and fixed six-track evaluation."""
    from tools.verified_rl_advanced_math import advanced_math_holdout

    loaded = {}
    rows = list(_read(path / ADVANCED_HOLDOUT, loaded))
    require(_canonical(rows) == _canonical(list(advanced_math_holdout())), "advanced_math_holdout_changed")
    require(manifest.get("advanced_math_holdout") == _holdout_summary(rows, loaded[ADVANCED_HOLDOUT]),
            "advanced_math_holdout_manifest_mismatch")
    return rows


def _publish(path: Path, train: list[Task], evaluation:list[Task], metadata:dict,
             *, holdout: list[Task] | None = None) -> None:
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent,prefix=f".{path.name}.staging-") as tmp:
        staging = Path(tmp)
        (staging/"train").mkdir()
        files = {}
        for tier,name in TIER_FILES.items():
            filename = f"train/{name}"
            files[filename] = _write_rows(staging/filename, (r for r in train if r["difficulty_tier"]==tier))
        files["eval.jsonl"] = _write_rows(staging/"eval.jsonl",evaluation)
        metadata["files"] = files
        if holdout:
            summary = _write_rows(staging / ADVANCED_HOLDOUT, holdout)
            metadata["advanced_math_holdout"] = _holdout_summary(holdout, summary)
        with (staging/"manifest.json").open("x",encoding="utf-8") as stream:
            json.dump(metadata,stream,ensure_ascii=False,indent=2,sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        staging.rename(path)


def _upstream(args: argparse.Namespace,sources: dict) -> list[Task]:
    rows = list(_read(args.swe_input, sources, label="upstream_git_fix")) if args.swe_input else []
    for row in rows:
        require(row.get("source_kind") == "upstream_git_fix" and row.get("rl_track") == "swe_workspace",
                "bad_project_source")
        require(row.get("split") in ("train","eval"), "bad_project_split")
        require(row.get("source_commit") and row["source_commit"] == row.get("source_id")
                and row.get("source_url") and row.get("license_text"), "missing_project_provenance")
    if args.arithmetic_input:
        from tools.verified_rl_arithmetic import arithmetic_tasks

        rows.extend(arithmetic_tasks(args.arithmetic_input, sources))
    if args.science:
        from tools.verified_rl_science import SOURCE, SOURCE_DATE, science_tasks

        science = list(science_tasks(args.seed))
        sources[SOURCE] = {
            "rows": len(science), "seed": args.seed, "split": "train", "created_on": SOURCE_DATE,
        }
        rows.extend(science)
    if args.transfer:
        from tools import verified_rl_graph as graph, verified_rl_quantitative as quantitative

        for source, created, generate in (
            (graph.SOURCE, graph.SOURCE_DATE, graph.graph_tasks),
            (quantitative.SOURCE, quantitative.SOURCE_DATE, quantitative.quantitative_tasks),
        ):
            tasks = list(generate(args.seed))
            sources[source] = {
                "rows": len(tasks), "seed": args.seed, "split": "train", "created_on": created,
            }
            rows.extend(tasks)
    if getattr(args, "advanced_math_input", None):
        from tools import verified_rl_advanced_math as math

        advanced = list(math.advanced_math_tasks(args.advanced_math_input))
        require(len(advanced) == math.RL_COUNT, "incomplete_advanced_math_source")
        counts = Counter(row["source_dataset"] for row in advanced)
        sources[math.PUBLIC_SOURCE] = {
            "rows": counts[math.PUBLIC_SOURCE], "split": "train", "revision": math.PUBLIC_REVISION,
            "sha256": math.PUBLIC_SHA256, "subset": "counting_and_probability",
        }
        sources[math.SOURCE] = {
            "rows": counts[math.SOURCE], "split": "train", "created_on": "2026-12-27",
            "template_author": math.AUTHOR,
        }
        rows.extend(advanced)
    return rows


def _additions(upstream: list[Task], existing: list[Task]) -> Iterator[Task]:
    """Use the complete source snapshot but execute only the new training items."""
    imported = {r["task_id"]: r for r in existing if r.get("source_kind") in {
        "upstream_git_fix", "arithmetic_v2", "derived_science", "derived_graph", "derived_quantitative",
        "advanced_math",
    }}
    for row in upstream:
        if row["task_id"] in imported:
            require(imported.pop(row["task_id"]) == row, "changed_imported_task")
            continue
        require(row["split"] == "train", "extension_changed_eval")
        if row.get("source_kind") == "upstream_git_fix":
            for field in ("source_author_date", "source_date", "source_mainline_date"):
                stamp = datetime.fromisoformat(row[field])
                require(stamp.tzinfo and "2026-07-01" <= stamp.astimezone(timezone.utc).date().isoformat()
                        <= "2026-12-25", "git_fix_outside_2026_h2")
        yield row
    require(not imported, "missing_imported_tasks")


def build(args: argparse.Namespace) -> dict:
    if args.out_dir.exists() or args.out_dir.is_symlink():
        raise FileExistsError(args.out_dir)
    sources: dict = {}
    excluded = Counter()
    upstream = _upstream(args,sources)
    settings = {key: getattr(args, key) for key in ("seed", "train_per_family", "eval_per_track", "legacy_limit")}
    existing = []
    holdout = []
    demos = []
    advanced = []
    use_v6_snapshot = False
    if args.extend_dir:
        previous, existing, pool = _read_release(args.extend_dir)
        require(previous["settings"] == settings, "extension_changed_settings")
        if getattr(args, "advanced_math_input", None):
            from tools.verified_rl_advanced_math import advanced_math_demos, advanced_math_holdout

            require_v6_manifest(previous)
            holdout = list(advanced_math_holdout())
            demos = list(advanced_math_demos())
            advanced = [row for row in upstream if row.get("source_kind") == "advanced_math"]
            require(holdout and all(row["split"] == "eval" for row in holdout), "missing_math_holdout")
            # V6's source identities and per-shard digests are pinned above.
            # When raw V6 inputs are supplied, recheck the complete snapshot as usual.
            use_v6_snapshot = not any((args.swe_input, args.arithmetic_input, args.science, args.transfer))
            if use_v6_snapshot:
                for key, source in previous["sources"].items():
                    if not key.startswith(("train/", "heldout/", "sft/")):
                        sources[key] = source
    else:
        pool = [r for r in upstream if r["split"] == "eval"] + _fixed_pool(args.seed,args.eval_per_track)
    requested_keys = set().union(*(fingerprints(r) for r in pool))
    if holdout:
        probe_keys = set().union(*(fingerprints(r) for r in holdout))
        require(not requested_keys.intersection(probe_keys), "math_probe_overlaps_fixed_evaluation")
        requested_keys.update(probe_keys)
        for row, reason in _validated(holdout, args.workers):
            require(reason is None, f"invalid math probe {row['task_id']}: {reason}")
    print("[admission] checking archived training identities and held-out tasks",flush=True)
    advanced_keys = set().union(*(fingerprints(row) for row in advanced + demos))
    prior_train, prior_eval = _historical_guards(sources, requested_keys | advanced_keys)
    if advanced_keys:
        require(not advanced_keys.intersection(prior_train | prior_eval), "historical_advanced_math_overlap")
    if args.extend_dir:
        evaluation, fixed = pool, requested_keys
        candidates = upstream if use_v6_snapshot else _additions(upstream, existing + evaluation)
    else:
        evaluation, fixed = _select_eval(pool,prior_train|prior_eval,args.eval_per_track,excluded)
        for row, reason in _validated(evaluation,args.workers):
            require(reason is None, f"invalid fixed item {row['task_id']}: {reason}")
        candidates = _candidates(args, upstream, excluded)
    print(f"[admission] fixed={len(evaluation)} checks={len(prior_eval)}", flush=True)
    training = _admit_training(candidates, prior_eval | fixed, args.workers, excluded, existing=existing)
    _check_disjoint(training + demos, evaluation + holdout, prior_train, prior_eval)
    metadata = {
        "schema":SCHEMA,
        "settings": settings,
        "lean":subprocess.check_output([str(runtime.LEAN_BIN),"--version"],text=True).strip(),
        "sources":sources,
        "train":_statistics(training), "eval":_statistics(evaluation),
        "excluded":dict(excluded),
        "decontamination":{
            "train_eval_overlap":0, "external_eval_overlap":0, "historical_train_eval_overlap":0,
            "keys":["source","id","prompt","template_id","template_shape","tests"],
            "parametric_families":list(ParametricVariantGenerator.FAMILIES),
            "historical_eval_keys":len(prior_eval),
        },
    }
    if args.extend_dir:
        additions = training[len(existing):]
        require(additions, "empty_extension")
        if holdout:
            require(additions == advanced, f"incomplete_math_extension:{dict(excluded)}")
        metadata["extension"] = {
            "base": args.extend_dir.name, "base_files": previous["files"], "added": _statistics(additions),
        }
    _publish(args.out_dir, training, evaluation, metadata, holdout=holdout)
    return metadata


def _read_release(path: Path) -> tuple[dict, list[Task], list[Task]]:
    metadata = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    require(metadata["schema"] == SCHEMA and set(metadata["files"]) == set(FILES), "bad_manifest")
    loaded = {}
    training: list[Task] = []
    for tier,name in TIER_FILES.items():
        filename = f"train/{name}"
        for row in _read(path/filename,loaded,label=filename):
            require(row["split"] == "train" and row["difficulty_tier"] == tier, "incorrect_tier_file")
            training.append(row)
    evaluation = list(_read(path/"eval.jsonl",loaded))
    require(all(row["split"] == "eval" for row in evaluation), "invalid_eval_split")
    require(loaded == metadata["files"], "file_digest_mismatch")
    for label,items in (("train",training),("eval",evaluation)):
        require(_statistics(items) == metadata[label], f"incorrect_{label}_statistics")
        require(set(metadata[label]["by_track"]) == set(RL_V3_TRACKS), f"missing_{label}_domain")
    return metadata, training, evaluation


def verify(args: argparse.Namespace) -> dict:
    metadata, training, evaluation = _read_release(args.verify_dir)
    sources: dict = {}
    upstream = _upstream(args,sources)
    holdout = []
    demos = []
    advanced_keys = set()
    if metadata["train"]["by_origin"].get("advanced_math"):
        from tools.verified_rl_advanced_math import advanced_math_demos

        holdout = read_advanced_math_holdout(args.verify_dir, metadata)
        demos = list(advanced_math_demos())
        expected = {r["task_id"]: r for r in upstream if r.get("source_kind") == "advanced_math"}
        actual = {r["task_id"]: r for r in training if r.get("source_kind") == "advanced_math"}
        require(expected == actual, "advanced_math_input_changed_or_missing")
        advanced_keys = set().union(*(fingerprints(row) for row in [*actual.values(), *demos]))
    keys = set().union(*(fingerprints(r) for r in evaluation + holdout))
    prior_train, prior_eval = _historical_guards(sources, keys | advanced_keys)
    require(not advanced_keys.intersection(prior_train | prior_eval), "historical_advanced_math_overlap")
    require(sources == metadata["sources"],"source_version_changed_or_missing_swe_input")
    _check_disjoint(training + demos, evaluation + holdout, prior_train, prior_eval)
    imported = {r["task_id"]:r for r in training+evaluation if "generation" not in r}
    for row in upstream:
        if imported.get(row["task_id"]) == row:
            del imported[row["task_id"]]
    for row in _legacy(Counter(),metadata["settings"]["legacy_limit"]):
        if imported.get(row["task_id"]) == row:
            del imported[row["task_id"]]
    require(not imported, "unmatched_imported_references")
    for i,(row,reason) in enumerate(_validated(training + evaluation + holdout, args.workers),1):
        require(reason is None, f"failed revalidation {row['task_id']}: {reason}")
        if i % 1000 == 0:
            print(f"[verify] checked={i}", flush=True)
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out-dir",type=Path,help="New version directory, must not already exist")
    mode.add_argument("--verify-dir",type=Path,help="Rerun all checks and reference executables")
    parser.add_argument("--swe-input",type=Path,help="Adapted upstream Git projects with full source metadata")
    parser.add_argument("--extend-dir", type=Path,
                        help="Extend an admitted release with H2 training rows, keeping its evaluation and task IDs.")
    parser.add_argument("--arithmetic-input", type=Path, help="Pinned December v2 arithmetic training shard 0.")
    parser.add_argument("--advanced-math-input", type=Path,
                        help="Append checked math tasks to V6 using the pinned Hendrycks counting train Parquet. "
                             "Write a separate advanced_math_holdout.jsonl for the three unseen families.")
    parser.add_argument("--science", action="store_true", help="Add the quantitative science curriculum.")
    parser.add_argument("--transfer", action="store_true",
                        help="Add exact modeling and finite graph tasks with independent checks.")
    parser.add_argument("--seed",type=int,default=20261225)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--eval-per-track",type=int,default=12)
    parser.add_argument("--train-per-family",type=int,default=1024,help="Upper bound before deduplication")
    parser.add_argument("--legacy-limit",type=int,default=0,help="Old Python candidates per input (0 = all)")
    args = parser.parse_args(argv)
    if args.extend_dir and args.verify_dir:
        parser.error("--extend-dir requires --out-dir")
    if args.advanced_math_input and not (args.extend_dir or args.verify_dir):
        parser.error("--advanced-math-input requires --extend-dir or --verify-dir")
    if min(args.eval_per_track,args.train_per_family,args.workers) < 1 or args.legacy_limit < 0:
        parser.error("positive sizes and a nonnegative legacy limit required")
    if not is_bwrap_available():
        parser.error("bubblewrap sandbox is required")
    if args.out_dir:
        destination = args.out_dir.resolve()
        if runtime.PARENTS_ROOT.resolve() in (destination, *destination.parents):
            parser.error("choose a dataset directory outside the parent model store")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=SyntaxWarning,message="invalid escape sequence.*")
        metadata = verify(args) if args.verify_dir else build(args)
    print(json.dumps({"schema":SCHEMA, "train":metadata["train"]["by_track"],
                      "eval":metadata["eval"]["by_track"], "excluded":metadata["excluded"]},sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

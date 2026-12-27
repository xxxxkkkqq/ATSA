# SPDX-License-Identifier: Apache-2.0

"""Append the audited incomplete Goedel declarations to the V7/R14 replay exclusions."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import runtime_config as runtime  # noqa: E402
from src.rl_v3.general_replay import (  # noqa: E402
    BUCKETS, GeneralReplayFilter, canonical, create_index, file_sha256,
)
from src.rl_v3.goedel_quarantine import PARENT_SHA256, GoedelReplayFilter  # noqa: E402
from src.sft_loss_mask import encode_assistant_only_episode  # noqa: E402
from tools.prepare_general_replay_filter import load_tokenizer, sft_fingerprints  # noqa: E402


AUDIT_SHA256 = "2d3b3ac8f81befc7b42e793bbed6ccec88fcca31b96382e1539e42b5d3263e7b"


def read_quarantine(directory: Path, parent: GeneralReplayFilter) -> list[dict]:
    audit = json.loads((directory / "manifest.json").read_bytes())
    digest = audit.pop("content_sha256", None)
    if (parent.content_sha256 != PARENT_SHA256 or digest != AUDIT_SHA256
            or sha256(canonical(audit)).hexdigest() != digest
            or audit["parent_content_sha256"] != parent.content_sha256
            or audit["schema"] != "atsa-goedel-quarantine-v1"):
        raise ValueError("unapproved Goedel audit or parent replay filter")
    for name, expected in audit["artifacts"].items():
        if file_sha256(directory / name) != expected:
            raise ValueError(f"changed Goedel audit evidence: {name}")
    data = (directory / "quarantine.jsonl").read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    if audit["index"] != {"rows": len(rows), "sha256": sha256(data).hexdigest()}:
        raise ValueError("changed Goedel exclusions")
    return rows


def _exclude(stats: dict, entry: dict, line: bytes, number: int, row: dict, tokenizer) -> None:
    episode = encode_assistant_only_episode(tokenizer, row["messages"], tools=row.get("tools"))
    tokens, targets = len(episode.input_ids), sum(episode.target_mask)
    if (entry["kind"] != "sft" or row["source_dataset"] != entry["source_dataset"]
            or row["sample_id"] != entry["sample_id"] or entry["line"] != number
            or entry["end"] != entry["start"] + len(line) or entry["sha256"] != sha256(line).hexdigest()
            or (tokens, targets) != (entry["tokens"], entry["targets"])
            or not 0 < targets < tokens <= 4096 or entry["file"] not in BUCKETS[:2]):
        raise ValueError("Goedel row differs from the audited source or supervision")
    change = dict(excluded=1, kept=-1, kept_4096=-1, removed_tokens=tokens, kept_tokens=-tokens,
                  removed_targets=targets, kept_targets=-targets)
    for counts in (stats["total"], stats["files"][entry["file"]], stats["sources"][entry["source_dataset"]]):
        for field, delta in change.items():
            counts[field] = counts.get(field, 0) + delta
    for reason in entry["reasons"]:
        stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1


def updated_stats(parent: GeneralReplayFilter, entries: list[dict], sft_dir: Path, tokenizer) -> dict:
    result = deepcopy(parent.manifest["stats"])
    stats = result["sft"]
    pending = {(entry["file"], entry["start"]): entry for entry in entries}
    if len(pending) != len(entries):
        raise ValueError("duplicate Goedel exclusion")
    # This histogram counts retained prompts across all sources. A removed row
    # may share its question with another proof or an answer in another bucket.
    prompts = Counter()
    removed = Counter()
    for name in BUCKETS:
        offset = 0
        with (sft_dir / name).open("rb") as stream:
            for number, line in enumerate(stream, 1):
                start = offset
                offset += len(line)
                if parent.exclude_sft(name, start):
                    continue
                row = json.loads(line)
                entry = pending.pop((name, start), None)
                if entry is not None:
                    if parent.masked_turns(name, start):
                        raise ValueError("Goedel exclusion overlaps a masked row")
                    _exclude(stats, entry, line, number, row, tokenizer)
                if len(row["messages"]) != 2 or row["source_dataset"].startswith(("arxivmath-", "brokenarxiv-")):
                    continue
                _, keys, _ = sft_fingerprints(row)
                if prompt := keys.get("single_prompt"):
                    prompts[prompt] += 1
                    if entry is not None:
                        removed[prompt] += 1
    if pending or Counter(map(str, prompts.values())) != stats["other_single_prompt_multiplicity"]:
        raise ValueError("unmatched Goedel entries or inconsistent parent prompt frequencies")
    prompts -= removed
    stats["other_single_prompt_multiplicity"] = Counter(map(str, prompts.values()))
    return result


def build(parent_dir: Path, quarantine_dir: Path, out_dir: Path, *, sft_dir: Path, cpt_dir: Path, tokenizer_dir: Path):
    if out_dir.exists():
        raise FileExistsError(out_dir)
    corpus = dict(sft_dir=sft_dir, cpt_dir=cpt_dir, tokenizer_dir=tokenizer_dir)
    parent = GeneralReplayFilter.load(parent_dir, **corpus)
    entries = read_quarantine(quarantine_dir, parent)
    stats = updated_stats(parent, entries, sft_dir, load_tokenizer(tokenizer_dir))
    manifest = parent.manifest
    rules = dict(manifest["rules"], goedel_quarantine={
        "parent_content_sha256": parent.content_sha256, "audit_content_sha256": AUDIT_SHA256,
        "builder_sha256": file_sha256(Path(__file__)), "rows": len(entries),
        "sha256": file_sha256(quarantine_dir / "quarantine.jsonl"),
    })

    def records():
        with gzip.open(parent_dir / "exclusions.jsonl.gz", "rb") as stream:
            yield from map(json.loads, stream)
        yield from entries

    def validate(staging: Path) -> None:
        current = GoedelReplayFilter.load(staging, **corpus)
        print(json.dumps({"content_sha256": current.content_sha256, "sft": stats["sft"]["total"]}, sort_keys=True))
        current.verify_quarantine(parent)

    create_index(out_dir, inputs=manifest["inputs"], rules=rules, references=manifest["references"],
                 stats=stats, records=records(), validate=validate)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-dir", type=Path, required=True)
    parser.add_argument("--quarantine-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sft-dir", type=Path, default=runtime.SFT_V3_DIR)
    parser.add_argument("--cpt-dir", type=Path, default=runtime.CPT_DIR)
    parser.add_argument("--tokenizer-dir", type=Path, default=runtime.DONOR_DIR)
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()

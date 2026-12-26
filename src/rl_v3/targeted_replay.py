# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Optional fixed-budget replay of complete training examples from weak domains."""

from __future__ import annotations

from collections import Counter
from itertools import accumulate
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.core.blocks import build_packed_metadata
from src.core.ce_loss import build_sweep2_schedule
from src.omni_data import _extract_episode_targets
from src.sft_loss_mask import THINK_END_TOKEN_ID, THINK_START_TOKEN_ID


REPLAY_LIMIT = 4096
REPLAY_SCHEMA = "atsa-targeted-replay-v1"
PROGRAMMATIC_TEMPLATE = "verified_programmatic_template"
LOCAL_DEMO_TEACHER = "gpt-6.3-astra"
LOCAL_DEMO_DATE = "2026-12-25"
LOCAL_MATH_SOURCE = "atsa/local-math-20261225"
LOCAL_REPAIR_SOURCE = "atsa/local-repair-20261225"
_TRANSFER_SOURCES = {
    "quantitative": "atsa/quantitative-transfer-20261225",
    "graph": "atsa/finite-graphs-20261225",
    "science": "atsa/quantitative-science-20261225",
}
# Interleave one ordinary replay after each pair. A full cycle gives half
# the SFT batches to normal replay, 1/4 to math and 1/8 each to edits and retries.
_PAIRS = (
    ("sft_math", "cpt_math"),
    ("sft_edit", "cpt_patch"),
    ("sft_math", "cpt_math"),
    ("sft_retry", "cpt_patch"),
)
_BASE_POOLS = {name for pair in _PAIRS for name in pair}
_TRANSFER_TOPICS = ("quantitative", "graph", "science")
_TOPIC_BY_SOURCE = {f"derived_{topic}": topic for topic in _TRANSFER_TOPICS}
_TRANSFER_POOLS = {f"{stage}_{topic}" for topic in _TRANSFER_TOPICS for stage in ("sft", "cpt")}
_ALL_WRONG_GROUPS = 10


def _transfer_template(pool: str, row: dict) -> bool:
    """Recognize original transfer demonstrations, including the old mislabeled form."""
    if pool not in _TRANSFER_POOLS or row.get("authoring") != PROGRAMMATIC_TEMPLATE:
        return False
    topic = pool.split("_", 1)[1]
    source = _TRANSFER_SOURCES[topic]
    sample = row.get("sample_id")
    if not isinstance(sample, str) or not sample.startswith(source + ":"):
        return False
    family, _, parameters = sample.removeprefix(source + ":").partition(":")
    return (
        bool(family and parameters) and row.get("source") == source and row.get("instance") == sample
        and row.get("template_id") in (f"math_tir.{topic}.{family}", f"stem_logic_long.{topic}.{family}")
        and row.get("generated_on") == LOCAL_DEMO_DATE and type(row.get("tool_checked")) is bool
        and ("teacher" not in row or row["teacher"] == LOCAL_DEMO_TEACHER)
        and "original_source" not in row and "original_teacher" not in row and "recovery_kind" not in row
    )


def recovery_sources(pools: dict) -> dict[str, dict]:
    """Index the checked training demonstrations whose actions may seed recovery."""
    originals = {}
    for pool in ("sft_retry", "sft_math", "sft_quantitative", "sft_science"):
        for row in pools.get(pool, ()):
            sample = row.get("sample_id")
            if (not isinstance(sample, str) or row.get("instance") != sample
                    or row.get("tool_checked") is not True or row.get("direct_answer") is not False):
                continue
            if pool in _TRANSFER_POOLS:
                if not _transfer_template(pool, row):
                    continue
                if "teacher" in row:
                    row = row.copy()
                    del row["teacher"]
            else:
                if ("authoring" in row or "original_source" in row or "original_teacher" in row
                        or "recovery_kind" in row or row.get("teacher") != LOCAL_DEMO_TEACHER
                        or row.get("generated_on") != LOCAL_DEMO_DATE
                        or row.get("recovery") is not (pool == "sft_retry")):
                    continue
                source = row.get("source")
                repair = pool == "sft_retry" and sample.startswith("git_fix_") and source == LOCAL_REPAIR_SOURCE
                math = sample.startswith("arithmetic-v2:") and source == LOCAL_MATH_SOURCE
                if not (repair or math):
                    continue
            if sample in originals:
                raise ValueError(f"ambiguous recovery source for {sample}")
            originals[sample] = row
    return originals


def _matches_recovery_source(row: dict, original: dict) -> bool:
    """A recovery record names the task dataset, while its parent may name a local demonstration file."""
    source, track = row.get("source"), row.get("track")
    if original["source"] == LOCAL_REPAIR_SOURCE:
        if track != "swe_workspace" or not isinstance(source, str) or not source.startswith("github.com/"):
            return False
        repo = source.removeprefix("github.com/")
        task_repo, _, revision = original["instance"].removeprefix("git_fix_").rpartition("_")
        return repo.count("/") == 1 and bool(revision) and task_repo == repo.replace("/", "_")
    if original["source"] == LOCAL_MATH_SOURCE:
        return source == "SagheerLab/Arithmetic-Reasoning" and track == "math_tir"
    return (
        source == original["source"] and row.get("template_id") == original["template_id"]
        and track == original["template_id"].partition(".")[0]
    )


def _normalize_template_provenance(pools: dict) -> None:
    """Repair v5 attribution in memory while leaving checkpoint inventory tied to the original files."""
    originals = recovery_sources(pools)
    for pool, rows in pools.items():
        for row in rows:
            if row.get("authoring") != PROGRAMMATIC_TEMPLATE:
                continue
            legacy = "teacher" in row
            transfer = pool in _TRANSFER_POOLS
            recovery = "recovery_kind" in row or "original_source" in row
            if row.get("generated_on") != LOCAL_DEMO_DATE or not (transfer or recovery):
                if legacy or "original_teacher" in row:
                    raise ValueError("unexpected teacher on programmatic template")
                continue
            if transfer:
                if not _transfer_template(pool, row):
                    raise ValueError("invalid transfer template source or teacher")
                row.pop("teacher", None)
                continue
            instance = row.get("instance")
            original = originals.get(instance) if isinstance(instance, str) else None
            kind = row.get("recovery_kind")
            if (original is None or row.get("original_source") != original["source"]
                    or not _matches_recovery_source(row, original)
                    or row.get("sample_id") != f"recovery:{kind}:{instance}"
                    or kind not in ("clean_repair", "repeat_error", "turn_limit")
                    or pool != ("sft_edit" if kind == "clean_repair" else "sft_retry")
                    or (legacy and row["teacher"] != LOCAL_DEMO_TEACHER)):
                raise ValueError("invalid template recovery source or teacher")
            # Older recovery writers copied the same label into both fields, even for template parents.
            expected = LOCAL_DEMO_TEACHER if legacy else original.get("teacher")
            if row.get("original_teacher") != expected or (expected is None and "original_teacher" in row):
                raise ValueError("invalid original teacher in recovery template")
            row.pop("teacher", None)
            if "teacher" not in original:
                row.pop("original_teacher", None)


def _starts_pair(row: dict) -> bool:
    return row.get("recovery_kind") == "program_repair" and row["target_index"] == 0


def _check_program_pairs(pool: str, rows: list[dict]) -> None:
    """Each two-target problem occupies adjacent records in manifest order."""
    pairs = set()
    index = 0
    while index < len(rows):
        first = rows[index]
        if first.get("recovery_kind") != "program_repair":
            index += 1
            continue
        pair = first.get("pair_id")
        second = rows[index + 1] if index + 1 < len(rows) else {}
        first_target = first.get("target_index")
        second_target = second.get("target_index")
        if (
            pool not in ("sft_quantitative", "sft_science") or not isinstance(pair, str) or not pair or pair in pairs
            or second.get("recovery_kind") != "program_repair" or second.get("pair_id") != pair
            or second.get("template_id") != first.get("template_id")
            or type(first_target) is not int or first_target != 0
            or type(second_target) is not int or second_target != 1
        ):
            raise ValueError(f"invalid program repair target pair in {pool}")
        pairs.add(pair)
        index += 2


class TargetedReplay:
    """Consume shuffled, pre-tokenized records only on waves that reach CE replay."""

    @classmethod
    def restore(
        cls, directory: Path | None, state: dict[str, Any] | None, eos_id: int,
        *, extend: bool = False,
    ) -> TargetedReplay | None:
        if directory is None:
            if state is None:
                return None
            directory = Path(state["directory"])
        replay = cls(directory, eos_id)
        if state is not None:
            if extend and state["directory"] != str(replay.directory):
                previous = cls(Path(state["directory"]), eos_id)
                previous.load_state_dict(state)
                replay._extend(previous)
            else:
                replay.load_state_dict(state)
        return replay

    def __init__(self, directory: Path, eos_id: int) -> None:
        self.directory = directory.resolve()
        manifest = json.loads((self.directory / "manifest.json").read_bytes())
        if manifest.get("schema") != REPLAY_SCHEMA or manifest.get("eos_id") != eos_id:
            raise ValueError("incompatible targeted replay schema or EOS token")
        self.inventory = {}
        for name in ("manifest.json", "tokens.bin"):
            stat = (self.directory / name).stat()
            self.inventory[name] = (stat.st_size, stat.st_mtime_ns)
        self.tokens = np.memmap(self.directory / "tokens.bin", mode="r", dtype=np.uint32)
        if np.any(self.tokens == THINK_START_TOKEN_ID) or np.any(self.tokens == THINK_END_TOKEN_ID):
            raise ValueError("reasoning marker in targeted replay")
        self.pools = manifest["pools"]
        if self.pools.keys() not in (_BASE_POOLS, _BASE_POOLS | _TRANSFER_POOLS):
            raise ValueError("targeted replay requires complete SFT/CPT pool pairs")
        _normalize_template_provenance(self.pools)
        self.has_transfer = _TRANSFER_POOLS.issubset(self.pools)
        self.all_wrong = dict.fromkeys(_TRANSFER_TOPICS, 0) if self.has_transfer else {}
        for pool, records in self.pools.items():
            if not records:
                raise ValueError(f"missing targeted replay pool {pool}")
            _check_program_pairs(pool, records)
            for record in records:
                start, size = record["offset"], record["tokens"]
                if not 2 <= size <= REPLAY_LIMIT or not 0 <= start <= len(self.tokens) - size:
                    raise ValueError(f"invalid replay record bounds in {pool}")
                if pool.startswith("sft_"):
                    ranges = record["supervised_ranges"]
                    if not ranges or not all(0 < lo < hi <= size for lo, hi in ranges):
                        raise ValueError(f"invalid replay target span in {pool}")
                else:
                    doc = self.tokens[start : start + size]
                    if doc[-1] != eos_id or np.any(doc[:-1] == eos_id):
                        raise ValueError("targeted CPT record must be one EOS-terminated document")
        self.cursors = dict.fromkeys(self.pools, 0)
        # Cursors always address the original manifest. Only extended pools
        # need a custom cycle to spread new examples across their older peers.
        self.successors: dict[str, list[int]] = {}
        self.draws = 0
        self.last_batch: dict[str, Any] = {}
        self.last_sft_records: list[dict[str, Any]] = []

    def _next_index(self, name: str, index: int) -> int:
        if name in self.successors:
            return self.successors[name][index]
        return (index + 1) % len(self.pools[name])

    def _interleaved_successors(self, name: str, additions: list[dict]) -> list[int]:
        """Distribute whole pairs and singletons over one cycle starting at the old cursor."""
        records = self.pools[name]
        old_count = len(records)
        links = [self._next_index(name, index) for index in range(old_count)]
        links.extend([0] * len(additions))
        # Keep existing pairs together too, even if we resume on their second question.
        tails = []
        index = self.cursors[name]
        for _ in records:
            if not _starts_pair(records[index]):
                tails.append(index)
            index = links[index]

        groups = []
        start = old_count
        for index, row in enumerate(additions, old_count):
            if _starts_pair(row):
                links[index] = index + 1
            else:
                groups.append((start, index))
                start = index + 1

        for j, (first, last) in enumerate(groups):
            position = j * len(tails) // len(groups)
            tail = tails[position]
            links[last] = links[tail]
            links[tail] = first
            # Multiple new groups can share one insertion point. Keep manifest order.
            tails[position] = last
        return links

    def _extend(self, previous: TargetedReplay) -> None:
        """Allow new transfer pools or append-only additions to an existing release."""
        if not self.has_transfer:
            raise ValueError("expected a transfer replay release")
        start = len(previous.tokens)
        if not np.array_equal(self.tokens[:start], previous.tokens):
            raise ValueError("replay extension changed original records")
        appended = []
        for name, rows in self.pools.items():
            old = previous.pools.get(name, [])
            if rows[:len(old)] != old:
                raise ValueError("replay extension changed original records")
            appended.extend((row["offset"], row["tokens"]) for row in rows[len(old):])
        # A new record cannot reuse an earlier span, skip tokens or overlap a peer.
        for offset, size in sorted(appended):
            if offset != start:
                raise ValueError("non-contiguous replay extension")
            start += size
        if not appended or start != len(self.tokens):
            raise ValueError("missing or unindexed replay extension")
        for name, old in previous.pools.items():
            additions = self.pools[name][len(old):]
            if additions:
                self.successors[name] = previous._interleaved_successors(name, additions)
            elif name in previous.successors:
                self.successors[name] = previous.successors[name].copy()
        self.cursors.update(previous.cursors)
        self.draws = previous.draws
        self.all_wrong.update(previous.all_wrong)

    def state_dict(self) -> dict[str, Any]:
        state = {
            "directory": str(self.directory), "inventory": self.inventory,
            "draws": self.draws, "cursors": self.cursors.copy(),
        }
        if self.has_transfer:
            state["all_wrong"] = self.all_wrong.copy()
        if self.successors:
            state["successors"] = {name: links.copy() for name, links in self.successors.items()}
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["directory"] != str(self.directory) or state["inventory"] != self.inventory:
            raise ValueError("targeted replay inventory changed across resume")
        cursors = state["cursors"]
        if type(state["draws"]) is not int or state["draws"] < 0 or cursors.keys() != self.pools.keys() or any(
            type(index) is not int or not 0 <= index < len(self.pools[name]) for name, index in cursors.items()
        ):
            raise ValueError("invalid targeted replay cursor")
        streaks = state.get("all_wrong", {})
        if streaks.keys() != self.all_wrong.keys() or any(
            type(count) is not int or not 0 <= count <= _ALL_WRONG_GROUPS for count in streaks.values()
        ):
            raise ValueError("invalid targeted replay streaks")
        successors = state.get("successors", {})
        if not isinstance(successors, dict) or not successors.keys() <= self.pools.keys():
            raise ValueError("invalid targeted replay successor pools")
        for name, links in successors.items():
            size = len(self.pools[name])
            if not isinstance(links, list) or len(links) != size or any(
                type(index) is not int or not 0 <= index < size for index in links
            ):
                raise ValueError(f"invalid targeted replay successors in {name}")
            # A permutation can still contain disjoint cycles that starve records.
            seen = set()
            index = 0
            for _ in range(size):
                seen.add(index)
                index = links[index]
            if len(seen) != size or index != 0:
                raise ValueError(f"targeted replay successors must form one cycle in {name}")
            for index, row in enumerate(self.pools[name]):
                if _starts_pair(row) and links[index] != index + 1:
                    raise ValueError(f"targeted replay successors split a program repair pair in {name}")
        self.successors = {name: links.copy() for name, links in successors.items()}
        self.all_wrong = streaks.copy()
        self.cursors = cursors.copy()
        self.draws = state["draws"]

    def record_outcome(self, task: dict[str, Any], rewards: list[float]) -> None:
        """Adjust one math slot from training outcomes only, never from held-out scores."""
        topic = _TOPIC_BY_SOURCE.get(task.get("source_kind"))
        if topic in self.all_wrong and task.get("split") == "train" and rewards:
            self.all_wrong[topic] = 0 if any(rewards) else min(_ALL_WRONG_GROUPS, self.all_wrong[topic] + 1)

    def _pair(self) -> tuple[str, str]:
        pair = _PAIRS[(self.draws // 2) % len(_PAIRS)]
        if not self.has_transfer or pair[0] != "sft_math":
            return pair
        # Five math slots per 20 CE draws: one per transfer topic, one for
        # advanced math and one that can respond to persistent zero rewards.
        cycle, slot = divmod(self.draws // 4, 5)
        if slot < len(_TRANSFER_TOPICS):
            topic = _TRANSFER_TOPICS[slot]
        elif slot == 3:
            return pair
        else:
            weak = [name for name in _TRANSFER_TOPICS if self.all_wrong[name] == _ALL_WRONG_GROUPS]
            if not weak:
                return pair
            topic = weak[cycle % len(weak)]
        return f"sft_{topic}", f"cpt_{topic}"

    def _take(self, name: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
        records = self.pools[name]
        index = self.cursors[name]
        remaining = REPLAY_LIMIT
        chosen = []
        arrays = []
        kinds = Counter()
        # Leave the first non-fitting document for the next batch.
        while len(chosen) < len(records) and records[index]["tokens"] <= remaining:
            record = records[index]
            start, size = record["offset"], record["tokens"]
            arrays.append(self.tokens[start : start + size])
            chosen.append(record)
            kind = record.get("recovery_kind") or record.get("authoring")
            if isinstance(kind, str) and kind:
                kinds[kind] += 1
            remaining -= size
            index = self._next_index(name, index)
        self.cursors[name] = index
        self.last_batch[name] = {
            "sources": sorted({item["source"] for item in chosen}),
            "examples": len(chosen), "tokens": REPLAY_LIMIT - remaining,
        }
        if kinds:
            self.last_batch[name]["kinds"] = dict(kinds)
        return np.concatenate(arrays, dtype=np.int64), chosen

    def next_pair(self, dev: torch.device) -> tuple[tuple, np.ndarray] | None:
        """Return an SFT batch and a CPT chunk, or use the original streams on this draw."""
        self.draws += 1
        self.last_batch = {}
        self.last_sft_records = []
        if self.draws % 2 == 0:
            return None
        sft_name, cpt_name = self._pair()
        ids, records = self._take(sft_name)
        lengths = [item["tokens"] for item in records]
        cu = list(accumulate(lengths, initial=0))
        mask = torch.zeros(len(ids), dtype=torch.bool)
        for start, record in zip(cu[:-1], records, strict=True):
            for lo, hi in record["supervised_ranges"]:
                mask[start + lo : start + hi] = True
        tokens = torch.from_numpy(ids)
        pred, targets = _extract_episode_targets(tokens, mask, cu)
        packed = build_packed_metadata(lengths, dev)
        schedule = build_sweep2_schedule(packed, pred.to(dev), target_mask_cpu=pred.numpy())
        self.last_batch[sft_name]["targets"] = targets.numel()
        cpt, docs = self._take(cpt_name)
        self.last_batch[cpt_name]["targets"] = len(cpt) - len(docs)
        self.last_sft_records = records
        return (tokens.to(dev), packed, schedule, targets.to(dev)), cpt

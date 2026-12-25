# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Optional fixed-budget replay of complete training examples from weak domains."""

from __future__ import annotations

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
        self.has_transfer = _TRANSFER_POOLS.issubset(self.pools)
        self.all_wrong = dict.fromkeys(_TRANSFER_TOPICS, 0) if self.has_transfer else {}
        for pool, records in self.pools.items():
            if not records:
                raise ValueError(f"missing targeted replay pool {pool}")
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
        self.draws = 0
        self.last_batch: dict[str, Any] = {}

    def _extend(self, previous: TargetedReplay) -> None:
        """Accept new pools only. Preserve the old token prefix, order and read positions."""
        if previous.has_transfer or not self.has_transfer:
            raise ValueError("expected a transfer extension of a base replay release")
        start = len(previous.tokens)
        if (any(self.pools[name] != rows for name, rows in previous.pools.items())
                or not np.array_equal(self.tokens[:start], previous.tokens)
                or any(row["offset"] < start for pool in _TRANSFER_POOLS for row in self.pools[pool])):
            raise ValueError("replay extension changed original records")
        self.cursors.update(previous.cursors)
        self.draws = previous.draws

    def state_dict(self) -> dict[str, Any]:
        state = {
            "directory": str(self.directory), "inventory": self.inventory,
            "draws": self.draws, "cursors": self.cursors.copy(),
        }
        if self.has_transfer:
            state["all_wrong"] = self.all_wrong.copy()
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
        # Leave the first non-fitting document for the next batch.
        while len(chosen) < len(records) and records[index]["tokens"] <= remaining:
            record = records[index]
            start, size = record["offset"], record["tokens"]
            arrays.append(self.tokens[start : start + size])
            chosen.append(record)
            remaining -= size
            index = (index + 1) % len(records)
        self.cursors[name] = index
        self.last_batch[name] = {
            "sources": sorted({item["source"] for item in chosen}),
            "examples": len(chosen), "tokens": REPLAY_LIMIT - remaining,
        }
        return np.concatenate(arrays, dtype=np.int64), chosen

    def next_pair(self, dev: torch.device) -> tuple[tuple, np.ndarray] | None:
        """Return an SFT batch and a CPT chunk, or use the original streams on this draw."""
        self.draws += 1
        self.last_batch = {}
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
        return (tokens.to(dev), packed, schedule, targets.to(dev)), cpt

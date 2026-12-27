# SPDX-License-Identifier: Apache-2.0

"""Audit targeted CE exposure in a closed, inclusive range of RL rollout rounds.

An optional initial state is the targeted_replay JSON object immediately before
the window. It permits exact replay of shuffled cycles and is required for older
logs without indices. Both modes check the complete pack against the release.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rl_v3.targeted_replay import REPLAY_LIMIT, TargetedReplay, _canonical_bytes, _starts_pair


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _read(raw):
    obj = json.loads(raw, object_pairs_hook=_object)
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object")
    return obj


def _window(path, start, end):
    if not 1 <= start <= end:
        raise ValueError("invalid round window")
    previous = None
    expected = start
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = _read(line)
            rnd = row["rollout_round"]
            if type(rnd) is not int:
                raise ValueError("invalid rollout_round")
            if rnd < start and expected == start:
                previous = row.get("step")
                continue
            if rnd != expected:
                raise ValueError(f"expected rollout round {expected}, found {rnd}")
            step, updated, replay_only = (row[k] for k in ("step", "updated", "replay_only_update"))
            if (any(type(v) is not int or v not in (0, 1) for v in (updated, replay_only))
                    or updated + replay_only > 1 or type(step) is not int or step < updated
                    or previous is not None and step != previous + updated
                    or ("targeted_replay" in row) != bool(updated + replay_only)):
                raise ValueError(f"inconsistent update at round {rnd}")
            yield row
            if rnd == end:
                return  # The file can still be receiving the next round.
            previous = step
            expected += 1
    raise ValueError(f"missing completed round {expected}")


def _targets(pool, row):
    if pool.startswith("sft_"):
        return sum(hi - lo for lo, hi in row["supervised_ranges"])
    return row["tokens"] - 1


def _check_pair(replay, batch):
    if replay.draws % 2 == 0:
        valid = not batch
    elif replay.has_transfer and replay.draws % 20 == 17:
        # The adaptive slot responds to per-task outcomes absent from metrics.
        valid = any(set(batch) == {f"sft_{topic}", f"cpt_{topic}"} for topic in (*replay.all_wrong, "math"))
    else:
        valid = set(batch) == set(replay._pair())
    if not valid:
        raise ValueError(f"wrong pool pairing at draw {replay.draws}")


def _audit_indices(replay, name, stats, edges, successors_sha256):
    """Without a checkpoint, validate each observed edge and the resulting partial cycle."""
    rows = replay.pools[name]
    selected = stats["indices"]
    skipped = stats["skipped_indices"]
    visited = stats["visited_indices"] if skipped else selected
    after = stats["cursor_after"]
    if (not isinstance(visited, list) or not selected
            or any(type(i) is not int or not 0 <= i < len(rows) for i in [*visited, after])
            or len(set(visited)) != len(visited)):
        raise ValueError(f"invalid indices in {name}")
    blocked = replay.excluded_indices[name]
    indices = [i for i in visited if i not in blocked]
    chosen = [rows[i] for i in indices]
    tokens = sum(row["tokens"] for row in chosen)
    if (not chosen or tokens > REPLAY_LIMIT or len(visited) < len(rows) and (
        after in blocked or after in visited or tokens + rows[after]["tokens"] <= REPLAY_LIMIT
    )):
        raise ValueError(f"invalid packing in {name}")
    if not edges:
        # Each second target already has a unique predecessor, even when its
        # first target falls outside the observed window.
        edges.update((i, i + 1) for i, row in enumerate(rows) if _starts_pair(row))
    elif replay.cursors[name] != visited[0]:
        raise ValueError(f"discontinuous cursor in {name}")
    for i, j in zip(visited, [*visited[1:], after], strict=True):
        if edges.setdefault(i, j) != j:
            raise ValueError(f"inconsistent replay order in {name}")
    replay.cursors[name] = after
    kinds = Counter(row.get("recovery_kind") or row.get("authoring") for row in chosen)
    kinds.pop(None, None)
    expected = dict(
        indices=indices, skipped_indices=[i for i in visited if i in blocked], draw=replay.draws,
        cursor_before=visited[0], cursor_after=after, content_sha256=replay.content_sha256,
        max_failure_tokens=replay.max_failure_tokens, successors_sha256=successors_sha256,
        examples=len(chosen), tokens=tokens, sources=sorted({row["source"] for row in chosen}),
        targets=sum(_targets(name, row) for row in chosen),
    )
    if kinds:
        expected["kinds"] = dict(kinds)
    if skipped:
        expected["visited_indices"] = visited
    return expected


def _check_partial_cycle(name, links, size):
    """Open paths can be joined, but any closed component must span the pool."""
    if len(set(links.values())) != len(links):
        raise ValueError(f"multiple replay predecessors in {name}")
    seen = set()
    for start in links:
        if start in seen:
            continue
        before = len(seen)
        current = start
        while current in links and current not in seen:
            seen.add(current)
            current = links[current]
        if current == start and len(seen) - before != size:
            raise ValueError(f"invalid partial cycle in {name}")


def _summarize(keys, records, hits, skips, blocked, start, end):
    rounds = sorted({rnd for key in keys for rnd in hits[key]})
    boundaries = [start - 1, *rounds, end + 1]
    counts = Counter(len(hits[key]) for key in keys)
    return dict(
        records=len(keys), excluded=sum(k in blocked for k in keys),
        batches=len(rounds), examples=sum(len(hits[k]) for k in keys),
        tokens=sum(len(hits[k]) * records[k]["tokens"] for k in keys),
        targets=sum(len(hits[k]) * _targets(k[0], records[k]) for k in keys),
        unique=len(keys) - counts[0], unexposed=counts[0],
        eligible_unexposed=sum(k not in blocked and not hits[k] for k in keys),
        repeat_histogram=dict(sorted(counts.items())),
        max_gap_rounds=max(b - a - 1 for a, b in zip(boundaries, boundaries[1:])),
        first_round=rounds[0] if rounds else None, last_round=rounds[-1] if rounds else None,
        skipped=sum(skips[k] for k in keys), unique_skipped=sum(skips[k] > 0 for k in keys),
    )


def analyze(replay_dir, metrics, start_round, end_round, *, initial_state=None, max_failure_tokens=256):
    anchored = initial_state is not None
    legacy = max_failure_tokens is None
    if legacy and not anchored:
        raise ValueError("legacy metrics require --initial-state")
    manifest = _read((replay_dir / "manifest.json").read_bytes())
    state = None
    if anchored:
        state = _read(initial_state.read_bytes())
        state["inventory"] = {k: tuple(v) for k, v in state["inventory"].items()}
    replay = TargetedReplay.restore(replay_dir, state, manifest["eos_id"], max_failure_tokens=max_failure_tokens)
    if replay.max_failure_tokens != max_failure_tokens:
        raise ValueError("checkpoint and analysis policies differ")
    records = {(p, i): row for p, rows in replay.pools.items() for i, row in enumerate(rows)}
    blocked = {(p, i) for p, indices in replay.excluded_indices.items() for i in indices}
    hits, skips = defaultdict(list), Counter()
    edges = defaultdict(dict)
    digest = None
    updates = draws = 0
    first_step = None
    for row in _window(metrics, start_round, end_round):
        if first_step is None:
            first_step = row["step"]
        updates += row["updated"]
        if "targeted_replay" not in row:
            continue
        batch = row["targeted_replay"]
        if not isinstance(batch, dict):
            raise ValueError("invalid targeted_replay")
        draws += 1
        if not anchored and digest is None and batch:
            sample = next(iter(batch.values()))
            digest = sample["successors_sha256"]
            if (not isinstance(digest, str) or len(digest) != 64 or bytes.fromhex(digest).hex() != digest
                    or type(sample["draw"]) is not int or sample["draw"] < draws or draws > 2):
                raise ValueError("invalid initial draw or successor binding")
            replay.draws = sample["draw"]
        else:
            replay.draws += 1
        if anchored or digest is not None:
            _check_pair(replay, batch)
        if not batch:
            continue
        for field in ("sft_ce", "cpt_ce"):
            if type(row.get(field)) not in (int, float) or not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"missing or invalid {field}")
        for name, stats in batch.items():
            if anchored:
                cursor = replay.cursors[name]
                _, chosen = replay._take(name)
                expected = replay.last_batch[name]
                expected["targets"] = sum(_targets(name, r) for r in chosen)
                if legacy:
                    indices = []
                    for _ in chosen:
                        indices.append(cursor)
                        cursor = replay._next_index(name, cursor)
            else:
                expected = _audit_indices(replay, name, stats, edges[name], digest)
            if _canonical_bytes(expected) != _canonical_bytes(stats):
                raise ValueError(f"pack mismatch in {name} at round {row['rollout_round']}")
            for i in indices if legacy else expected["indices"]:
                hits[name, i].append(row["rollout_round"])
            skips.update((name, i) for i in expected.get("skipped_indices", ()))
    if not anchored and not digest:
        raise ValueError("no indexed targeted batch to identify replay policy")
    for name, links in edges.items():
        _check_partial_cycle(name, links, len(replay.pools[name]))
    by_pool, by_kind = defaultdict(list), defaultdict(list)
    for key, record in records.items():
        by_pool[key[0]].append(key)
        by_kind[record.get("recovery_kind") or record.get("authoring") or "unclassified"].append(key)

    def summary(keys):
        return _summarize(keys, records, hits, skips, blocked, start_round, end_round)

    return dict(
        start_round=start_round, end_round=end_round, first_step=first_step, last_step=row["step"],
        policy_updates=updates, draws=draws, last_draw=replay.draws,
        content_sha256=replay.content_sha256, max_failure_tokens=max_failure_tokens,
        order_check="initial_state" if anchored else "observed_edges",
        successors_sha256=digest or hashlib.sha256(_canonical_bytes(replay.successors)).hexdigest(),
        total=summary(records), pools={k: summary(v) for k, v in by_pool.items()},
        kinds={k: summary(v) for k, v in by_kind.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--replay-dir", required=True, type=Path)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--start-round", required=True, type=int)
    parser.add_argument("--end-round", required=True, type=int)
    parser.add_argument("--initial-state", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--max-failure-tokens", type=int, default=256)
    mode.add_argument("--legacy", dest="max_failure_tokens", action="store_const", const=None)
    try:
        report = analyze(**vars(parser.parse_args()))
    except (KeyError, ValueError, TypeError, OSError, IndexError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

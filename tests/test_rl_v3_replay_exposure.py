# SPDX-License-Identifier: Apache-2.0

"""Whole-record selection, masked ChatML failures and replay exposure at resume."""

from collections import Counter
import json
import random
import sys

import numpy as np
import pytest
import torch

from src.rl_v3 import targeted_replay as replay
from src.rl_v3.targeted_replay import TargetedReplay
from tools import analyze_replay_exposure as exposure


POOL = "sft_quantitative"


def _release(path, episodes, pairs=()):
    """Build real ChatML boundaries. Multiple records deliberately share a sample ID."""
    pools = {}
    tokens = []
    names = ["sft_math", "sft_edit", "sft_retry", "cpt_math", "cpt_patch"]
    for topic in ("science", "graph", "quantitative"):
        names.extend([f"cpt_{topic}", f"sft_{topic}"])
    for name in names:
        rows = pools[name] = []
        if name != POOL:
            for size in (6, 9):
                row = dict(source=name, offset=len(tokens), tokens=size, sample_id="shared")
                if name.startswith("sft_"):
                    row["supervised_ranges"] = [[1, 3]]
                tokens.extend([size] * (size - 1) + [0])
                rows.append(row)
            continue
        for i, (size, failures) in enumerate(episodes):
            ids = [248045, 8678, 198, 1, 248046, 198, 248045, 846, 198, 2, 248046, 198]
            row = dict(source=name, offset=len(tokens), tokens=size, sample_id="shared")
            ranges = []
            for length in failures:
                ids.extend([248045, 74455, 198])
                ranges.append([len(ids), len(ids) + length])
                ids.extend([91] * length + [248046, 198, 248045, 13766, 198, 42, 248046, 198])
            if failures:
                row.update(recovery_kind="python_retry", failure_ranges=ranges, failure_tokens=list(failures))
            if i in pairs or i - 1 in pairs:
                target = int(i not in pairs)
                row.update(recovery_kind="program_repair", target_index=target,
                           pair_id=f"pair/{i - target}", template_id="tank")
            ids.extend([248045, 74455, 198])
            row["supervised_ranges"] = [[len(ids), size - 1]]
            assert size - len(ids) > 2
            ids.extend([100 + i] * (size - len(ids) - 2) + [248046, 198])
            tokens.extend(ids)
            rows.append(row)
    np.array(tokens, dtype=np.uint32).tofile(path / "tokens.bin")
    manifest = {"schema": replay.REPLAY_SCHEMA, "eos_id": 0, "pools": pools}
    (path / "manifest.json").write_text(json.dumps(manifest))
    return manifest, tokens


def _links(order):
    return [order[(order.index(i) + 1) % len(order)] for i in range(len(order))]


def test_shuffled_pairs_resume_across_skips_and_wrap(tmp_path):
    rng = random.Random(951)
    episodes = [(4096, (255,)), (700, (256,)), (850, (5,)), (800, (127, 128)), (780, (10,))]
    for _ in range(24):
        episodes.append((rng.randint(400, 3000), rng.choice([(), (255,), (127, 127), (257,)])))
    manifest, raw = _release(tmp_path, episodes, pairs=(1, 3))
    rows = manifest["pools"][POOL]
    # Masked bodies of 255 and 127 + 127 fit including the closes. Both members
    # of a pair are skipped even if the shorter member would fit on its own.
    blocked = {i for i, (_, lengths) in enumerate(episodes) if sum(n + 1 for n in lengths) > 256}
    blocked.update({2, 4})
    stream = TargetedReplay(tmp_path, 0)
    groups = [[0], [1, 2], [3, 4]] + [[i] for i in range(5, len(rows))]
    rng.shuffle(groups)
    queue = [i for group in groups for i in group]
    queue = queue[queue.index(2):] + queue[:queue.index(2)]
    stream.successors[POOL] = _links(queue)
    stream.cursors[POOL] = queue[0]
    initial = stream.state_dict()
    stream = TargetedReplay.restore(None, initial, 0, max_failure_tokens=256)
    assert stream.excluded_indices[POOL] == blocked
    assert stream.successors == initial["successors"]
    visits = Counter()
    for draw in range(100):
        # Pop from a full list once per visit. The first non-fitting eligible
        # record stays at the head, even if preceded by several skipped rows.
        selected, skipped, seen, ids = [], [], [], []
        for index in queue.copy():
            row = rows[index]
            if index in blocked:
                skipped.append(index)
            elif len(ids) + row["tokens"] > 4096:
                break
            else:
                selected.append(index)
                ids.extend(raw[row["offset"]:row["offset"] + row["tokens"]])
            seen.append(index)
            queue.append(queue.pop(0))
        visits.update(seen)
        packed, chosen = stream._take(POOL)
        assert packed.tolist() == ids and chosen == [rows[i] for i in selected]
        log = stream.last_batch[POOL]
        assert log["indices"] == selected and log["skipped_indices"] == skipped
        assert log.get("visited_indices", selected) == seen
        assert log["cursor_before"] == seen[0]
        assert log["cursor_after"] == stream.cursors[POOL] == queue[0]
        if draw % 7 == 0:
            saved = stream.state_dict()
            stream = TargetedReplay.restore(None, saved, 0)
            assert stream.max_failure_tokens == 256 and stream.state_dict() == saved
    assert all(visits[i] >= 2 for i in range(len(rows)))


def test_bad_cycles_and_policy_downgrade_are_rejected(tmp_path):
    _release(tmp_path, [(600, (12,)), (601, (255,)), (602, (256,)), (603, ())], pairs=(0,))
    stream = TargetedReplay(tmp_path, 0, max_failure_tokens=256)
    saved = stream.state_dict()
    for links in ([1, 0, 3, 2], _links([0, 2, 1, 3]), [True, 2, 3, 0]):
        with pytest.raises(ValueError):
            stream.load_state_dict(dict(saved, successors={POOL: links}))
        assert stream.state_dict() == saved
    for limit in (True, 256.0, -1, 0, 257, 4097):
        with pytest.raises(ValueError):
            TargetedReplay.restore(None, saved, 0, max_failure_tokens=limit)
    with pytest.raises(ValueError):
        TargetedReplay(tmp_path, 0).load_state_dict(saved)
    for field in ("content_sha256", "max_failure_tokens"):
        with pytest.raises(ValueError):
            TargetedReplay.restore(None, {k: v for k, v in saved.items() if k != field}, 0)
    with pytest.raises(ValueError):
        TargetedReplay.restore(None, dict(saved, content_sha256="f" * 64), 0)


def test_full_cycle_filters_whole_episodes_or_rejects_empty_pool(tmp_path):
    _release(tmp_path, [(400, (127, 128)), (405, (127, 127)), (406, (256,))])
    stream = TargetedReplay(tmp_path, 0, max_failure_tokens=256)
    for _ in range(2):
        ids, _ = stream._take(POOL)
        assert len(ids) == 405 and stream.cursors[POOL] == 0
        assert stream.last_batch[POOL]["visited_indices"] == [0, 1, 2]
        assert stream.last_batch[POOL]["skipped_indices"] == [0, 2]
    with pytest.raises(ValueError, match=POOL):
        TargetedReplay(tmp_path, 0, max_failure_tokens=255)


@pytest.mark.parametrize("damage", ["unlabelled", "length", "close", "supervision", "header", "cpt"])
def test_invalid_failure_context(tmp_path, damage):
    manifest, raw = _release(tmp_path, [(600, (127, 128)), (500, ())])
    row = manifest["pools"][POOL][0]
    if damage == "unlabelled":
        del row["failure_tokens"], row["failure_ranges"]
    elif damage == "length":
        row["failure_tokens"][0] = 127.0
    elif damage == "close":
        row["failure_tokens"][0] += 1
        row["failure_ranges"][0][1] += 1
    elif damage == "supervision":
        row["supervised_ranges"][0][1] -= 1
    elif damage == "header":
        raw[row["offset"] + row["failure_ranges"][0][0] - 2] = 846
        np.array(raw, dtype=np.uint32).tofile(tmp_path / "tokens.bin")
    else:
        manifest["pools"]["cpt_math"][0]["failure_ranges"] = [[2, 3]]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        TargetedReplay(tmp_path, 0, max_failure_tokens=256)


@pytest.fixture
def cpu(monkeypatch):
    # Only replace the CUDA-only metadata builders. Keep the actual causal shift.
    monkeypatch.setattr(replay, "build_packed_metadata", lambda lengths, dev: lengths)

    def schedule(lengths, mask, target_mask_cpu):
        assert sum(lengths) == len(mask) and mask.tolist() == target_mask_cpu.tolist()
        return mask.nonzero().flatten().tolist()

    monkeypatch.setattr(replay, "build_sweep2_schedule", schedule)
    return torch.device("cpu")


def _logs(path, cpu, limit=256):
    _release(path, [(600, (255,)), (700, (256,)), (1000, (127, 127))])
    stream = TargetedReplay(path, 0, max_failure_tokens=limit)
    (path / "initial.json").write_text(json.dumps(stream.state_dict()))
    rows = []
    step = 98
    for rnd in range(101, 136):
        update = int(107 <= rnd <= 126)
        step += update
        row = dict(rollout_round=rnd, step=step, updated=update, replay_only_update=int(rnd == 106))
        if update or row["replay_only_update"]:
            pair = stream.next_pair(cpu)
            if rnd == 106 and limit is not None:
                (ids, lengths, predictors, targets), cpt = pair
                assert lengths == [600, 1000] and len(ids) == 1600
                # Predict only final answers including both closes, never a failed turn.
                assert predictors == list(range(280, 598)) + list(range(890, 1598))
                assert targets.tolist() == [100] * 317 + [248046] + [102] * 707 + [248046]
                assert cpt.tolist() == [6] * 5 + [0] + [9] * 8 + [0]
            row.update(targeted_replay=stream.last_batch, sft_ce=1.1, cpt_ce=2.2)
        rows.append(row)
    return rows


def _write_log(path, rows):
    metrics = path / "metrics.jsonl"
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return metrics


@pytest.mark.parametrize("legacy", [False, True])
def test_cli_counts_per_record_repeated_ids_targets_and_boundary_gaps(tmp_path, cpu, monkeypatch, capsys, legacy):
    rows = _logs(tmp_path, cpu, None if legacy else 256)
    metrics = _write_log(tmp_path, rows)
    with metrics.open("a") as out:
        out.write('{"rollout_round":136')
    initial = tmp_path / "initial.json"
    argv = ["exposure", "--metrics", str(metrics), "--replay-dir", str(tmp_path),
            "--start-round", "101", "--end-round", "135", "--initial-state", str(initial)]
    if legacy:
        argv.append("--legacy")
    monkeypatch.setattr(sys, "argv", argv)
    exposure.main()
    report = json.loads(capsys.readouterr().out)
    assert report["policy_updates"] == 20 and report["draws"] == report["last_draw"] == 21
    assert report["order_check"] == "initial_state" and report["total"]["records"] == 23
    assert report["total"]["unique"] == (23 if legacy else 22)
    assert report["total"]["max_gap_rounds"] == 9
    assert report["pools"]["sft_edit"]["max_gap_rounds"] == 11
    assert report["pools"]["sft_math"]["max_gap_rounds"] == 17
    quant = report["pools"][POOL]
    assert quant == report["kinds"]["python_retry"]
    assert (quant["first_round"], quant["last_round"], quant["max_gap_rounds"]) == (106, 126, 19)
    assert quant["tokens"] == (4600 if legacy else 3200)
    assert quant["targets"] == 2 * (1026 + (417 if legacy else 0))
    assert quant["examples"] == (6 if legacy else 4)
    assert quant["excluded"] == quant["unique_skipped"] == quant["unexposed"] == int(not legacy)
    assert quant["eligible_unexposed"] == 0 and quant["skipped"] == (0 if legacy else 2)
    assert quant["repeat_histogram"] == ({"2": 3} if legacy else {"0": 1, "2": 2})
    assert report["pools"]["cpt_quantitative"]["targets"] == 2 * (5 + 8)
    if legacy:
        with pytest.raises(ValueError):
            exposure.analyze(tmp_path, metrics, 101, 135, max_failure_tokens=None)
    else:
        observed = exposure.analyze(tmp_path, metrics, 101, 135)
        assert json.loads(json.dumps(observed)) == dict(report, order_check="observed_edges")
        idle = exposure.analyze(tmp_path, metrics, 101, 105, initial_state=initial)["total"]
        assert idle["examples"] == 0 and idle["max_gap_rounds"] == 5
        with pytest.raises(ValueError):
            exposure.analyze(tmp_path, metrics, 101, 135, initial_state=initial, max_failure_tokens=None)


def test_malformed_windows_and_tampered_packs_fail_closed(tmp_path, cpu):
    rows = _logs(tmp_path, cpu)
    metrics = _write_log(tmp_path, rows)
    for start, end in [(0, 110), (103, 102), (101, 136)]:
        with pytest.raises(ValueError):
            exposure.analyze(tmp_path, metrics, start, end)
    text = metrics.read_text()
    for invalid in (text.rstrip(), text.replace('"step":', '"step": 98, "step":', 1)):
        metrics.write_text(invalid)
        with pytest.raises(ValueError):
            exposure.analyze(tmp_path, metrics, 101, 135)
    stats = rows[5]["targeted_replay"][POOL]
    failures = [
        (rows[5], {"step": 99, "updated": True, "replay_only_update": 0, "sft_ce": float("nan"), "cpt_ce": -1}),
        (rows[7], {"rollout_round": 107, "targeted_replay": {}}),
        (stats, {"draw": 2, "content_sha256": "a" * 64, "successors_sha256": "a" * 64,
                 "max_failure_tokens": 257, "cursor_before": 1, "cursor_after": 2, "indices": [0, 0],
                 "skipped_indices": [], "visited_indices": [0, 2, 2], "tokens": 1599, "targets": 1026.0}),
    ]
    for obj, changes in failures:
        for key, value in changes.items():
            original = obj[key]
            obj[key] = value
            _write_log(tmp_path, rows)
            for anchor in (None, tmp_path / "initial.json"):
                with pytest.raises(ValueError):
                    exposure.analyze(tmp_path, metrics, 101, 135, initial_state=anchor)
            obj[key] = original


@pytest.mark.parametrize("cursor,forged", [
    (0, 2),  # Only index 1 can precede the second target.
    (1, 3),  # The first target must point to its partner.
    (2, 1),  # The implied 1 -> 2 edge would close a two-record subcycle.
])
def test_observed_edges_must_extend_to_one_paired_cycle(tmp_path, cpu, cursor, forged):
    _release(tmp_path, [(4096, ()), (600, (12,)), (4096, (13,)), (4096, ())], pairs=(1,))
    stream = TargetedReplay(tmp_path, 0, max_failure_tokens=256)
    stream.cursors[POOL] = cursor
    stream.next_pair(cpu)
    row = dict(rollout_round=1, step=1, updated=1, replay_only_update=0,
               sft_ce=1, cpt_ce=1, targeted_replay=stream.last_batch)
    stats = stream.last_batch[POOL]
    assert stats["indices"] == [cursor] and stats["cursor_after"] == cursor + 1
    exposure.analyze(tmp_path, _write_log(tmp_path, [row]), 1, 1)
    stats["cursor_after"] = forged
    with pytest.raises(ValueError):
        exposure.analyze(tmp_path, _write_log(tmp_path, [row]), 1, 1)

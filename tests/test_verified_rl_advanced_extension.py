# SPDX-License-Identifier: Apache-2.0

"""Boundaries between the standalone math probe, RL training and two-action SFT."""

from collections import Counter
import json

import numpy as np
import pytest

from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE, TargetedReplay
from src.rl_v3.tasks import RL_V3_TRACKS, StratifiedCompetenceRLSampler
from tests.test_rl_v3_curriculum import _task
from tests.test_rl_v3_model_check_schedule import _DiskTokenizer, _reject_on_open_and_extend, _seal
from tests.test_rl_v3_program_repair_schedule import _write_replay
from tests.test_verified_rl_program_admission import _episode
from tools import build_verified_rl as build
from tools import prepare_targeted_replay as prepare
from tools import verified_rl_advanced_math as math


def test_math_probe_stays_outside_fixed_evaluation_and_sampler(tmp_path, monkeypatch):
    train = [_task(f"original-{track}", track) for track in RL_V3_TRACKS]
    fixed = [_task(f"fixed-{track}", track, split="eval") for track in RL_V3_TRACKS]
    probe = dict(_task("probe", split="eval", tier=3), math_role="holdout", capability_level="L4")
    new = dict(_task("advanced", tier=4), math_role="train", source_kind="advanced_math")
    demo = dict(_task("demonstration", tier=4), math_role="demo", source_kind="advanced_math")
    monkeypatch.setattr(math, "advanced_math_holdout", lambda: iter([probe]))
    parent, child = tmp_path / "base", tmp_path / "extension"
    build._publish(parent, train, fixed, {"schema": build.SCHEMA})
    build._publish(child, train + [new], fixed, {"schema": build.SCHEMA}, holdout=[probe])
    manifest = json.loads((child / "manifest.json").read_bytes())
    assert build.read_advanced_math_holdout(child, manifest) == [probe]
    assert (child / "eval.jsonl").read_bytes() == (parent / "eval.jsonl").read_bytes()
    old = StratifiedCompetenceRLSampler(parent, admitted=True)
    previous = old.next_task()
    old.record_outcome(previous, [1.0, 0.0])
    sampler = StratifiedCompetenceRLSampler(child, admitted=True)
    sampler.migrate_curriculum(old)
    assert sampler.tasks == train + [new]
    assert sampler.state_dict()["migration"]["from_task_count"] == len(train)
    for task in (probe, demo):
        with pytest.raises(ValueError, match="non_training_candidate"):
            build._admit_training([task], set(), 1, Counter(), existing=train)
    # A replacement probe remains invalid even when its digest is recomputed.
    file = child / build.ADVANCED_HOLDOUT
    file.unlink()
    info = build._write_rows(file, [dict(probe, ground_truth="999")])
    manifest["advanced_math_holdout"].update(info)
    with pytest.raises(ValueError, match="holdout_changed"):
        build.read_advanced_math_holdout(child, manifest)


@pytest.mark.parametrize("damage", [
    "system", "observation", "missing_close", "wrong_limit", "wrong_level", "failed_action", "wrong_author",
    "renamed", "tool_boundary", "pad", "third_action",
])
def test_advanced_math_checks_complete_assistant_turns_after_resealing(tmp_path, damage):
    original = _write_replay(tmp_path / "base", 1)
    state = TargetedReplay(original, 0).state_dict()
    path = _write_replay(tmp_path / "child", 1)
    manifest = json.loads((path / "manifest.json").read_bytes())
    tok = _DiskTokenizer()
    ids, row = _episode(tok, "advanced_math", 2, (), None)
    instance = f"{math.SOURCE}:turn_paths:48"
    row.update(source=math.SOURCE, source_date="2026-12-27", generated_on="2026-12-27", source_kind="advanced_math",
               sample_id=f"advanced_math:{instance}", instance=instance, template_id="math_tir.advanced.turn_paths",
               template_author=math.AUTHOR, authoring=PROGRAMMATIC_TEMPLATE, track="math_tir", capability_level="L4",
               difficulty_tier=3, turn_limit=2048, tool_checked=True, tokens=len(ids))
    manifest["pools"]["sft_math"].append(row)
    with (path / "tokens.bin").open("ab") as stream:
        row["offset"] = stream.tell() // 4
        stream.write(np.asarray(ids, dtype=np.uint32).tobytes())
    _seal(path, manifest)
    replay = TargetedReplay.restore(path, state, 0, extend=True)
    assert replay.pools["sft_math"][-1] == row
    assert TargetedReplay.restore(None, replay.state_dict(), 0).cursors == replay.cursors
    first, final = row["supervised_ranges"]
    if damage == "system":
        row["supervised_ranges"].insert(0, [1, 2])
    elif damage == "observation":
        first[1] += 5
    elif damage == "missing_close":
        final[1] -= 1
    elif damage == "wrong_limit":
        row["turn_limit"] = 4096
    elif damage == "wrong_level":
        row["capability_level"] = "L6"
    elif damage == "failed_action":
        row["failure_ranges"] = []
    elif damage == "wrong_author":
        row["teacher"] = "unverified"
    elif damage == "renamed":
        row.pop("recovery_kind")
        row["sample_id"] = "plain"
        first[0] = 1
    elif damage in ("tool_boundary", "pad"):
        ids[first[0]] = 29 if damage == "tool_boundary" else 248056
    else:
        ids, changed = _episode(tok, "advanced_math", 3, (), None)
        row.update(supervised_ranges=changed["supervised_ranges"], tokens=len(ids))
    (path / "tokens.bin").write_bytes((original / "tokens.bin").read_bytes() + np.asarray(ids, dtype=np.uint32).tobytes())
    _seal(path, manifest)
    _reject_on_open_and_extend(path, state)


def test_advanced_math_refuses_replay_from_another_stage(tmp_path):
    original = _write_replay(tmp_path / "other", 1)
    base = TargetedReplay(original, 0)
    manifest = json.loads((original / "manifest.json").read_bytes())
    with pytest.raises(ValueError, match="R12"):
        prepare._require_advanced_math_base(tmp_path / "eval.jsonl", manifest, base)

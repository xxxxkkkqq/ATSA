# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for paired replay and transfer practice across an extension."""

import json

import numpy as np
import pytest

from src.rl_v3.targeted_replay import REPLAY_SCHEMA, TargetedReplay
from src.rl_v3.tasks import StratifiedCompetenceRLSampler
from tests.test_rl_v3_curriculum import _release
from tests.test_rl_v3_replay_practice import MODULES, QUANTITY, SCIENCE, _fixture
from tools.build_verified_rl_tasks import generated_task


POOL = "sft_quantitative"


def _write_replay(path, pairs):
    path.mkdir()
    names = ["sft_math", "sft_edit", "sft_retry", "cpt_math", "cpt_patch"]
    for topic in ("graph", "science", "quantitative"):
        names.extend([f"cpt_{topic}", f"sft_{topic}"])
    pools = {name: [] for name in names}
    tokens = []
    # Two episodes exactly fill a batch. Append to the token file after all other pools.
    for name in names:
        count = 4 + 2 * pairs if name == POOL else 1
        for i in range(count):
            row = {"source": name, "offset": len(tokens), "tokens": 2048, "sample_id": f"{name}/{i}"}
            tokens.extend([i + 1] * 2047 + [0])
            if name.startswith("sft_"):
                row["supervised_ranges"] = [[2, 5]]
            if i >= 4:
                row.update(
                    recovery_kind="program_repair", template_id="math_tir.quantitative.tank",
                    pair_id=f"tank/{i // 2}", target_index=i % 2,
                )
            pools[name].append(row)
    np.array(tokens, dtype=np.uint32).tofile(path / "tokens.bin")
    manifest = {"schema": REPLAY_SCHEMA, "eos_id": 0, "pools": pools}
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


def test_pair_interleaving_preserves_old_ring_and_resumes_on_second_target(tmp_path):
    old = TargetedReplay(_write_replay(tmp_path / "old", 0), 0)
    old.cursors[POOL] = 2
    old.successors[POOL] = [3, 2, 0, 1]  # Old traversal from the cursor is 2, 0, 3, 1.
    path = _write_replay(tmp_path / "extended", 2)
    stream = TargetedReplay.restore(path, old.state_dict(), 0, extend=True)
    for batch in ([2, 4], [5, 0], [3, 6], [7, 1]):
        ids, selected = stream._take(POOL)
        assert selected == [stream.pools[POOL][index] for index in batch]
        assert len(ids) == 4096
        saved = stream.state_dict()
        stream = TargetedReplay.restore(path, saved, 0, extend=True)
        assert stream.state_dict() == saved
    assert stream.cursors == old.cursors

    # A valid single cycle can still put an unrelated question between targets.
    broken = stream.state_dict()
    broken["successors"][POOL] = [1, 2, 3, 4, 6, 0, 7, 5]
    with pytest.raises(ValueError, match="pair"):
        stream.load_state_dict(broken)
    assert stream.state_dict() == saved


@pytest.mark.parametrize("fault", [{"target_index": True}, {"pair_id": "other"}, {"template_id": "other"}])
def test_rejects_malformed_target_pair(tmp_path, fault):
    path = _write_replay(tmp_path / "mismatched", 1)
    manifest = path / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data["pools"][POOL][-1].update(fault)
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="pair"):
        TargetedReplay(path, 0)


@pytest.mark.parametrize("pool,source", [(POOL, QUANTITY), ("sft_science", SCIENCE)])
def test_program_targets_win_mixed_batch_without_replacing_pending_requests(tmp_path, pool, source):
    sampler, pools = _fixture(tmp_path)
    old, first = pools[pool][:2]
    programs = [
        dict(first, recovery_kind="program_repair", sample_id=f"repair/{i}", pair_id="repair", target_index=i)
        for i in range(2)
    ]
    previous = sampler.enable_replay_practice(pools)
    previous.record_sft([pools["sft_edit"][0]])
    fifo = previous.state_dict()
    pools[pool].extend(programs)
    practice = sampler.enable_replay_practice(pools, fifo)
    practice.record_sft([old, *programs, old])
    practice.record_sft([old])
    assert practice.state_dict()["pending"] == fifo["pending"] + [[source, [first["template_id"]]]]


@pytest.mark.parametrize("pool,kind", [("sft_edit", "module_transfer_clean"), ("sft_retry", "module_transfer_retry")])
def test_unseen_module_template_uses_less_exposed_training_family(tmp_path, pool, kind):
    tasks = [generated_task("train", "swe_workspace", family, 0, 20261225) for family in ("orders", "shipping")]
    _release(tmp_path, tasks)
    sampler = StratifiedCompetenceRLSampler(tmp_path, admitted=True, seed=421)
    for task in tasks:
        sampler.record_outcome(task, [0] * 6)
    demo = {"sample_id": kind, "recovery_kind": kind, "template_id": "swe_workspace.ledger"}
    practice = sampler.enable_replay_practice({pool: [demo]})
    first = sampler.next_task(force_track="swe_workspace")
    practice.record_sft([demo])
    next_task = sampler.next_task()
    assert next_task["source_kind"] == MODULES
    assert next_task["replay_practice"] == [demo["template_id"]]
    assert next_task["template_id"] != first["template_id"]

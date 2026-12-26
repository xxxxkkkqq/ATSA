# SPDX-License-Identifier: Apache-2.0

"""Check old and newly authored replay metadata against the original demonstrations."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.rl_v3.targeted_replay import REPLAY_SCHEMA, TargetedReplay
from tools import verified_rl_demos as demos
from tools import verified_rl_recovery as recovery
from tools.build_verified_rl_tasks import generated_task
from tools.verified_rl_arithmetic import convert_arithmetic
from tools.verified_rl_quantitative import quantitative_demo, quantitative_tasks


TEACHER = "gpt-6.3-astra"
TEMPLATE = "verified_programmatic_template"
DATE = "2026-12-25"


def _save(path, pools):
    path.mkdir()
    count = sum(len(rows) for rows in pools.values())
    np.asarray([[i + 1, 2, 3, 0] for i in range(count)], dtype=np.uint32).tofile(path / "tokens.bin")
    manifest = {"schema": REPLAY_SCHEMA, "eos_id": 0, "pools": pools, "eval_jsonl": str(path.parent / "eval.jsonl")}
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


@pytest.fixture
def releases(tmp_path):
    math = convert_arithmetic({
        "id": "ar2-1234567890abcdef", "skill": "linear_equation", "template_id": "linear_equation.p0",
        "instruction": "Solve for y: 3y + 4 = 2y + 6.", "level": 3, "answer_value": "2",
    })
    transfer = next(t for t in quantitative_tasks(17) if not quantitative_demo(t)["direct_answer"])
    (tmp_path / "eval.jsonl").write_text("")
    (tmp_path / "train").mkdir()
    for tier, name in recovery.TIER_FILES.items():
        tasks = [math, transfer] if tier == 1 else []
        (tmp_path / "train" / name).write_text("\n".join(map(json.dumps, tasks)))

    pools = {}

    def add(pool, source, sample_id, **metadata):
        offset = 4 * sum(len(rows) for rows in pools.values())
        row = dict(offset=offset, tokens=4, source=source, sample_id=sample_id, **metadata)
        if pool.startswith("sft_"):
            row.update(supervised_ranges=[[2, 4]], direct_answer=False)
        pools.setdefault(pool, []).append(row)

    local = "atsa/local-math-20261225"
    add("sft_math", local, math["task_id"], instance=math["task_id"], generated_on=DATE,
        teacher=TEACHER, tool_checked=True, recovery=False)
    add("sft_retry", "pb-traj", "original", teacher=TEACHER)
    for pool in ("sft_edit", "cpt_patch", "cpt_math"):
        add(pool, "external", pool, teacher="claude-opus-5-5")
    for stage in ("sft", "cpt"):
        for topic, source, suffix in (
            ("graph", "atsa/finite-graphs-20261225", "two_steps:1484"),
            ("science", "atsa/quantitative-science-20261225", "walk_time:2:6:2:5"),
            ("quantitative", transfer["source_dataset"], transfer["source_id"]),
        ):
            sample = f"{source}:{suffix}"
            add(f"{stage}_{topic}", source, sample, instance=sample, tool_checked=True, generated_on=DATE,
                teacher=TEACHER, authoring=TEMPLATE, template_id=f"math_tir.{topic}.{suffix.split(':')[0]}")
    _save(tmp_path / "transfer", pools)
    for task, original in ((math, local), (transfer, transfer["source_dataset"])):
        sample = task["task_id"]
        add("sft_retry", task["source_dataset"], f"recovery:turn_limit:{sample}", instance=sample,
            template_id=task["template_id"], track=task["rl_track"], recovery_kind="turn_limit", generated_on=DATE,
            authoring=TEMPLATE, teacher=TEACHER, original_source=original, original_teacher=TEACHER,
            tool_checked=True, demo_type="turn_limit", recovery=True)
    return pools, transfer


def _expected(pools):
    originals = {
        row["sample_id"]: row for pool, rows in pools.items() for row in rows
        if pool.startswith("sft_") and row.get("tool_checked") and row["sample_id"] == row["instance"]
    }
    canonical = deepcopy(pools)
    for rows in canonical.values():
        for row in rows:
            if row.get("authoring") == TEMPLATE:
                del row["teacher"]
            if "original_source" in row:
                parent = originals[row["instance"]]
                assert row["original_source"] == parent["source"]
                if "authoring" in parent:
                    del row["original_teacher"]
                else:
                    row["original_teacher"] = parent["teacher"]
    return canonical


def test_old_and_new_replay_preserve_real_teachers_and_extension(tmp_path, releases):
    pools, _ = releases
    legacy = _save(tmp_path / "legacy", pools)
    saved = (legacy / "manifest.json").read_bytes()
    canonical = _expected(pools)
    base = TargetedReplay(tmp_path / "transfer", 0)
    base.draws = 47
    base.all_wrong["graph"] = 9
    for path in (legacy, _save(tmp_path / "new", canonical)):
        stream = TargetedReplay.restore(path, base.state_dict(), 0, extend=True)
        assert stream.pools == canonical
        assert stream.tokens.tobytes() == (legacy / "tokens.bin").read_bytes()
        assert (stream.draws, stream.cursors, stream.all_wrong) == (base.draws, base.cursors, base.all_wrong)
        assert TargetedReplay.restore(None, stream.state_dict(), 0).state_dict() == stream.state_dict()
    assert (legacy / "manifest.json").read_bytes() == saved


def test_harness_template_cannot_claim_a_teacher(tmp_path, releases):
    pools, _ = releases
    base = TargetedReplay(_save(tmp_path / "recovery", pools), 0)
    task = generated_task("train", "agentic_ood_harness", "read", 0, 20261225)
    spec = task["ood_harness"]
    record = dict(
        offset=len(base.tokens), tokens=4, supervised_ranges=[[2, 4]], source=task["source_dataset"],
        sample_id=task["task_id"], instance=task["task_id"], track=task["rl_track"], template_id=task["template_id"],
        generation=task["generation"], protocol=spec["protocol"], os_persona=spec["os_persona"],
        authoring=TEMPLATE, generated_on="2026-12-26", tool_checked=True, direct_answer=False,
        recovery_kind="ood_clean", recovery=False,
    )
    pools["sft_retry"].append(record)
    stream = TargetedReplay.restore(_save(tmp_path / "harness", pools), base.state_dict(), 0, extend=True)
    assert stream.pools["sft_retry"][-1] == record
    for key in ("teacher", "original_teacher"):
        pools["sft_retry"][-1] = {**record, key: TEACHER}
        with pytest.raises(ValueError):
            TargetedReplay(_save(tmp_path / key, pools), 0)


@pytest.mark.parametrize("pool,index,change,remove", [
    ("cpt_graph", 0, {"teacher": "claude-opus-5-5"}, ()),
    ("sft_science", 0, {"source": "unverified"}, ("teacher",)),
    ("sft_retry", 1, {"source": "unverified"}, ()),
    ("sft_retry", 2, {"track": "swe_workspace"}, ("teacher", "original_teacher")),
    ("sft_retry", 1, {"original_source": "unverified"}, ()),
    ("sft_retry", 1, {"original_teacher": "unverified"}, ("teacher",)),
    ("sft_retry", 2, {}, ("teacher",)),
    ("sft_retry", 2, {}, ("teacher", "original_teacher", "original_source")),
])
def test_reject_inconsistent_template_provenance(tmp_path, releases, pool, index, change, remove):
    pools, _ = releases
    row = pools[pool][index]
    row.update(change)
    for key in remove:
        del row[key]
    with pytest.raises(ValueError):
        TargetedReplay(_save(tmp_path / "invalid", pools), 0)


def test_new_metadata_and_recovery_selection(tmp_path, releases, monkeypatch):
    pools, task = releases
    canonical = _expected(pools)
    tokenizer = SimpleNamespace(eos_token_id=0, encode=lambda *a, **kw: [1, 2, 3])
    episode = SimpleNamespace(input_ids=[1, 2, 3, 0], supervised_ranges=[[2, 4]])
    resources = SimpleNamespace(python_bin=None, close=lambda: None)
    for module in (demos, recovery):
        monkeypatch.setattr(module, "load_admitted_manifest", lambda path: {})
        monkeypatch.setattr(module, "SharedRLToolResources", lambda **kwargs: resources)
        monkeypatch.setattr(module, "is_bwrap_available", lambda python: True)
    split = [(stage, "quantitative", task, quantitative_demo(task)) for stage in ("sft", "cpt")]
    monkeypatch.setattr(demos, "_transfer_split", lambda *args: split)
    monkeypatch.setattr(demos, "_demonstration", lambda *args: episode)
    monkeypatch.setattr(recovery, "_recovery", lambda *a, **kw: (episode, {"recovery_kind": "turn_limit"}))
    emitted = []

    def check(pool, source, sample_id, ids, **metadata):
        original, = (row for row in canonical[pool] if row["sample_id"] == sample_id)
        expected = {k: v for k, v in original.items() if k not in ("offset", "tokens")}
        assert dict(source=source, sample_id=sample_id, **metadata) == expected
        emitted.append((pool, sample_id))

    demos.write_transfer_demos(tmp_path, tokenizer, None, set(), check)
    recovery.write_recovery_demos(tmp_path, tmp_path / "transfer", tokenizer, check)
    assert emitted == [(pool, row["sample_id"]) for pool in ("sft_quantitative", "cpt_quantitative", "sft_retry")
                       for row in pools[pool] if row.get("authoring")]

    base = TargetedReplay(tmp_path / "transfer", 0)
    for pool, changes in (("sft_math", {"teacher": "unknown"}), ("sft_quantitative", {"source": "unknown"})):
        base.pools[pool][0].update(changes)
    assert not list(recovery._training_rows(tmp_path, base))

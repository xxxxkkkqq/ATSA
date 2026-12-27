# SPDX-License-Identifier: Apache-2.0

"""Exercise the production filter loader with small physical SFT rows and split CPT documents."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.cpt_streams import DEFAULT_EOS_ID as EOS, SFTv3ReplayStream, ShardTokenStream
from src.rl_v3.general_replay import BUCKETS, GeneralReplayFilter, canonical, create_index, file_sha256, replay_inputs
from stages.stage4_rl import train_unified_rl as trainer
from tools.prepare_general_replay_filter import References, add_math_task


@pytest.fixture
def release(tmp_path):
    sft, cpt, tok, v6, v7, r14 = [tmp_path / name for name in ("sft", "cpt", "tok", "v6", "v7", "r14")]
    for folder in (sft, cpt, tok, v6, v7, r14):
        folder.mkdir()
    (tok / "tokenizer.json").write_bytes(b"{}")
    (tok / "tokenizer_config.json").write_bytes(b"{}")
    (sft / "manifest.json").write_bytes(b"{}")
    (sft / "val.jsonl").write_bytes(b"validation")
    messages = [
        {"role": "assistant", "content": "failed"},
        {"role": "tool", "content": "[exit code 1]\nTraceback (most recent call last):"},
        {"role": "assistant", "content": "recovered"},
    ]
    row = canonical({"messages": messages}) + b"\n"
    (sft / BUCKETS[0]).write_bytes(row * 4)
    excluded = {"kind": "sft", "file": BUCKETS[0], "start": 0, "end": len(row),
                "reasons": ["duplicate"], "sha256": sha256(row).hexdigest()}
    mask = dict(excluded, kind="sft_mask", start=len(row), end=2 * len(row), failed_turns=[0], masked_targets=3)
    extra = dict(excluded, start=2 * len(row), end=3 * len(row))

    # The first excluded document crosses the file boundary at token 4.
    tokens = np.array([13, EOS, 21, 22, EOS, 31, EOS, 41, 42, EOS], dtype="<u4")
    tokens[:4].tofile(cpt / "a.bin")
    tokens[4:].tofile(cpt / "b.bin")
    (cpt / "val_000.bin").write_bytes(b"validation")
    shards = [{"file": "a.bin", "tokens": 4}, {"file": "b.bin", "tokens": 6}]
    (cpt / "manifest.json").write_bytes(canonical({"train_shards": shards, "eos_id": EOS}))
    doc = {"kind": "cpt", "file": "a.bin", "start": 2, "end": 5, "tokens": 3,
           "reasons": ["duplicate"], "sha256": sha256(tokens[2:5]).hexdigest()}
    another = dict(doc, file="b.bin", start=5, end=7, tokens=2, sha256=sha256(tokens[5:7]).hexdigest())

    (v6 / "manifest.json").write_bytes(b"v6")
    (v7 / "manifest.json").write_bytes(b"v7")
    (v7 / "advanced_math_holdout.jsonl").write_bytes(b"holdout")
    parent_target = {"content_sha256": "a" * 64}
    (r14 / "manifest.json").write_bytes(canonical({"eval_jsonl": str(v7 / "eval.jsonl"), "parent": parent_target}))
    references = {
        "validation": {"sft_sha256": file_sha256(sft / "val.jsonl"), "cpt_sha256": file_sha256(cpt / "val_000.bin")},
        "sources": {"v6": {"manifest_sha256": file_sha256(v6 / "manifest.json")}, "r12": parent_target},
        "unique_texts": {"fixed_prompt": 72}, "swe_instances": {"rows": 2},
    }
    root = Path(__file__).resolve().parents[1]
    rules = {
        "builder_sha256": file_sha256(root / "tools/prepare_general_replay_filter.py"),
        "project_checks_sha256": file_sha256(root / "tools/prepare_targeted_replay.py"),
        "tool_failure_rules_sha256": file_sha256(root / "src/rl_v3/general_replay.py"),
        "dedup": "first clean row",
    }
    inputs = replay_inputs(sft, cpt, tok)
    corpus = dict(sft_dir=sft, cpt_dir=cpt, tokenizer_dir=tok)

    def build(path, records, validate=None):
        skipped = sum(r["tokens"] for r in records if r["kind"] == "cpt")
        count = sum(r["kind"] == "sft" for r in records)
        masked = sum(r["kind"] == "sft_mask" for r in records)
        totals = dict(excluded=count, kept=4-count, kept_4096=4-count, masked_rows=masked, masked_targets=3*masked)
        stats = {
            "sft": {"total": totals, "ids_and_masks_sha256": "d" * 64},
            "cpt": {"total": {"excluded": sum(r["kind"] == "cpt" for r in records), "removed_tokens": skipped,
                              "kept_tokens": len(tokens)-skipped}},
        }
        create_index(path, inputs=inputs, rules=rules, references=references, stats=stats,
                     records=records, validate=validate)

    old, new = tmp_path / "old", tmp_path / "new"
    build(old, [excluded, mask, doc])
    base = GeneralReplayFilter.load(old, **corpus)
    references["parent_content_sha256"] = base.content_sha256
    references["sources"].update(
        v7={"manifest_sha256": file_sha256(v7 / "manifest.json"), "advanced_train": 348,
            "holdout": {"sha256": file_sha256(v7 / "advanced_math_holdout.jsonl"), "rows": 36}},
        r14={"content_sha256": "b" * 64, "advanced_demos": 56},
    )
    references["unique_texts"].update(v7_train_prompt=348, v7_train_question=348, v7_holdout_prompt=36,
                                      v7_holdout_question=36, r14_prompt=56, r14_question=56, r14_document=56)
    args = SimpleNamespace(sft_v3_dir=sft, cpt_dir=cpt, tokenizer_dir=tok, eos_id=EOS,
                           sft_replay_weight=0.1, cpt_replay_weight=0.05, general_replay_filter=new,
                           rl_dir=v6, admitted_rl_dir=v7, migrate_curriculum=True, resume_checkpoint=tmp_path)
    saved = {"directory": str(old), "content_sha256": base.content_sha256}
    state = {"general_replay_filter": saved, "targeted_replay": dict(parent_target, max_failure_tokens=256)}
    replay = SimpleNamespace(directory=r14, content_sha256="b" * 64)
    return SimpleNamespace(old=old, new=new, base=base, corpus=corpus, args=args, state=state, replay=replay,
                           references=references, rules=rules, records=[excluded, mask, extra, doc, another], build=build)


def test_explicit_migration_preserves_cursors_and_ordinary_resume(release, monkeypatch):
    r = release
    r.build(r.new, r.records)
    old_args = SimpleNamespace(**vars(r.args))
    old_args.migrate_curriculum = False
    old_args.general_replay_filter = None
    old_args.admitted_rl_dir = r.args.rl_dir
    old, saved = trainer._load_general_replay_filter(old_args, r.state, SimpleNamespace(content_sha256="a" * 64))
    assert saved == r.state["general_replay_filter"]
    monkeypatch.setattr(trainer.AutoTokenizer, "from_pretrained", lambda *a, **kw: object())

    def streams(index):
        return (SFTv3ReplayStream(r.args.sft_v3_dir, r.args.tokenizer_dir, replay_filter=index),
                ShardTokenStream(r.args.cpt_dir, seq_len=3, replay_filter=index))

    sft, cpt = streams(old)
    sft.rng.random()
    sft._aux_rng.random()
    sft._control_cursor = 57
    assert cpt.next_chunk(2).tolist() == [13, EOS, 31]
    checkpoint = dict(round_state=r.state, sft_replay=sft.state_dict(), cpt_replay=cpt.state_dict())
    meta = trainer._replay_filter_metadata(checkpoint)
    trainer._check_replay_filter_resume(r.args, checkpoint, meta)
    index, config = trainer._load_general_replay_filter(r.args, r.state, r.replay)
    resumed_sft, resumed_cpt = streams(index)
    for name, stream in (("sft_replay", resumed_sft), ("cpt_replay", resumed_cpt)):
        stream.load_state_dict(checkpoint[name])
        assert stream.state_dict() == dict(checkpoint[name], general_replay_filter_sha256=config["content_sha256"])
        with pytest.raises(ValueError, match="filter changed"):
            stream.load_state_dict(dict(checkpoint[name], general_replay_filter_sha256="f" * 64))
    assert resumed_cpt.next_chunk().tolist() == [41, 42, EOS, 13]
    assert resumed_cpt.tokens_skipped == 2
    assert resumed_sft.rng.random() == sft.rng.random()
    assert resumed_sft._aux_rng.random() == sft._aux_rng.random()
    assert index.exclude_sft(BUCKETS[0], r.records[2]["start"])
    assert index.masked_turns(BUCKETS[0], r.records[1]["start"]) == (0,)

    r.args.migrate_curriculum = False
    r.args.rl_dir = r.args.admitted_rl_dir
    r.args.general_replay_filter = None
    migrated = dict(general_replay_filter=config, targeted_replay=dict(content_sha256="b" * 64, max_failure_tokens=256))
    current, info = trainer._load_general_replay_filter(r.args, migrated, r.replay)
    assert info == config
    same_sft, same_cpt = streams(current)
    same_sft.load_state_dict(resumed_sft.state_dict())
    same_cpt.load_state_dict(resumed_cpt.state_dict())
    assert same_cpt.next_chunk().tolist() == resumed_cpt.next_chunk().tolist()
    for name, stream in (("sft_replay", same_sft), ("cpt_replay", same_cpt)):
        with pytest.raises(ValueError, match="filter changed"):
            stream.load_state_dict(checkpoint[name])


@pytest.mark.parametrize("fault", ["sft", "sft_mask", "cpt", "paired", "parent", "rules", "prompt_count",
                                   "old_rl", "old_target", "new_rl", "new_target", "holdout", "eval", "same_dir"])
def test_migration_rejects_weakened_or_unbound_index(release, fault):
    r = release
    if fault in ("sft", "sft_mask", "cpt"):
        r.records.remove(next(row for row in r.records if row["kind"] == fault))
    elif fault == "paired":
        r.references["unique_texts"]["fixed_prompt"] -= 1
    elif fault == "parent":
        r.references["parent_content_sha256"] = "e" * 64
    elif fault == "rules":
        r.rules["dedup"] = "disabled"
    elif fault == "prompt_count":
        r.references["unique_texts"]["v7_train_question"] -= 1
    elif fault == "old_rl":
        r.args.rl_dir = r.args.admitted_rl_dir
    elif fault == "old_target":
        r.state["targeted_replay"]["content_sha256"] = "e" * 64
    elif fault == "new_rl":
        r.args.admitted_rl_dir = r.args.rl_dir
    elif fault == "new_target":
        r.replay.content_sha256 = "a" * 64
    elif fault == "holdout":
        (r.args.admitted_rl_dir / "advanced_math_holdout.jsonl").write_bytes(b"edited")
    elif fault == "eval":
        (r.replay.directory / "manifest.json").write_bytes(canonical({"eval_jsonl": "other"}))
    elif fault == "same_dir":
        r.state["general_replay_filter"]["directory"] = str(r.new)
    r.build(r.new, r.records)
    with pytest.raises(ValueError):
        trainer._load_general_replay_filter(r.args, r.state, r.replay)


def test_resume_requires_matching_manifest_streams_and_explicit_migration(release):
    r = release
    r.build(r.new, r.records)
    stream = {"general_replay_filter_sha256": r.base.content_sha256}
    state = dict(round_state=r.state, sft_replay=stream, cpt_replay=stream)
    metadata = trainer._replay_filter_metadata(state)
    for field in metadata:
        invalid = dict(metadata)
        del invalid[field]
        with pytest.raises(ValueError, match="manifest"):
            trainer._check_replay_filter_resume(r.args, state, invalid)
    for name in ("sft_replay", "cpt_replay"):
        with pytest.raises(ValueError, match=name):
            trainer._check_replay_filter_resume(r.args, {**state, name: {}}, metadata)
    r.args.migrate_curriculum = False
    r.args.extend_targeted_replay = True
    with pytest.raises(ValueError, match="directory changed"):
        trainer._check_replay_filter_resume(r.args, state, metadata)
    with pytest.raises(ValueError, match="content changed"):
        trainer._load_general_replay_filter(r.args, r.state, r.replay)


def test_failed_validation_leaves_no_partial_release(release):
    r = release

    def validate(path):
        GeneralReplayFilter.load(path, **r.corpus).verify_extension(r.base)

    r.records[1]["failed_turns"] = [2]
    with pytest.raises(ValueError, match="tool receipts"):
        r.build(r.new, r.records, validate)
    assert not r.new.exists()
    r.records[1]["failed_turns"] = [0]
    r.build(r.new, r.records, validate)
    (r.new / "exclusions.jsonl.gz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        GeneralReplayFilter.load(r.new, **r.corpus)


def test_math_references_include_bare_upstream_question():
    from tools.verified_rl_advanced_math import _FORMAT

    ref = References()
    add_math_task(ref, "v7_train", dict(task_id="task", source_id="orig", template_id="type", prompt="Body" + _FORMAT))
    assert ref.groups["v7_train_prompt"] == {"Body" + _FORMAT}
    assert ref.groups["v7_train_question"] == {"Body"}
    assert ref.groups["v7_train_id"] == {"task", "orig", "type"}


def test_math_exposure_uses_ordinary_draws_without_changing_the_practice_queue():
    task = dict(task_id="q1", template_id="family", source_kind="advanced_math", curriculum_band=2)
    practice = SimpleNamespace(candidates={"git": {}}, covered={"q2"}, pending={"git": ["template"]})
    snapshot = deepcopy(practice)
    for enabled in (practice, None):
        detail = trainer._curriculum_group_detail(task, "tools", 2048, enabled)
        assert detail == dict(task_id="q1", template_id="family", source_kind="advanced_math", band=2,
                              mode="tools", turn_token_limit=2048, scheduled=False, in_replay=False, replayed_templates=[])
        group = [{"reward": 1, "tool_calls": 1, "python_called": True, "python_results": ["single_value"]}]
        by_source = {}
        trainer._record_behavior(group, "math_tir", by_source, detail)
        assert by_source["python_executions"] == detail["python_executions"] == 1
    old = dict(task, source_kind="git", replay_practice=["template"])
    assert trainer._curriculum_group_detail(old, "tools", 512, practice)["scheduled"]
    assert trainer._curriculum_group_detail(old, "tools", 512, None) is None
    assert trainer._curriculum_group_detail(dict(task, source_kind="other"), "tools", 512, practice) is None
    assert practice == snapshot

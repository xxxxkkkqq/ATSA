# SPDX-License-Identifier: Apache-2.0

"""Check model demonstrations at the writer and manifest boundaries."""

from collections import Counter
from io import BytesIO
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from src.rl_v3.targeted_replay import TargetedReplay
from src.sft_loss_mask import IM_END
from tests.test_rl_v3_model_check_schedule import _DiskTokenizer, _reject_on_open_and_extend, _seal, extension
from tests.test_rl_v3_program_repair_schedule import _write_replay
from tests.test_verified_rl_program_admission import _episode
from tests.test_verified_rl_recovery import _Tokenizer
from tools import prepare_targeted_replay as prepare
from tools import verified_rl_model_check as model


@pytest.mark.parametrize("kind", ["model_check", "model_confirm"])
@pytest.mark.parametrize("damage", ["wrong_prompt", "cross_tool", "missing_close", "wrong_target", "wrong_error"])
def test_admission_matches_question_and_complete_assistant_turns(kind, damage):
    tok = _Tokenizer()
    pool, _, task, _, error = next(item for item in model._examples() if item[1] == kind)
    failed = (0,) if kind == "model_check" else ()
    ids, row = _episode(tok, kind, 4, failed, "wrong_model", task)
    sample = f"{kind}:{task['task_id']}"
    row.update(instance=task["task_id"], source_kind=task["source_kind"], source_date=task["source_date"],
               generated_on=task["source_date"], track=task["rl_track"], template_id=task["template_id"],
               difficulty_tier=task["difficulty_tier"], pair_id=task["pair_id"], target_index=task["target_index"],
               authoring=prepare.PROGRAMMATIC_TEMPLATE, tool_checked=True)
    if failed:
        row["model_error"] = task["model_error"]
    admitted = []

    def writer(release, base, tokenizer, write):
        write(pool, model.SOURCE, sample, ids, **row)

    def collect(*args, **metadata):
        admitted.append(metadata)

    expected = {sample: (pool, kind, task, error)}
    prepare._write_tool_examples(None, None, tok, collect, expected, [writer])
    assert len(admitted) == 1
    close = tok.convert_tokens_to_ids(IM_END)
    if damage == "wrong_prompt":
        ids[ids.index(close, ids.index(close) + 1) - 1] = tok.encode("!")[0]
    elif damage == "cross_tool":
        # Forge a longer assistant turn that swallows the next observation.
        span = row["supervised_ranges"][0]
        ids[span[1] - 1] = tok.encode("!")[0]
        span[1] = ids.index(close, span[1]) + 1
    elif damage == "missing_close":
        row["supervised_ranges"][-1][1] -= 1
    elif damage == "wrong_target":
        row["target_index"] = False
    else:
        row["model_error"] = "unrelated" if failed else None
    with pytest.raises(ValueError):
        prepare._write_tool_examples(None, None, tok, collect, expected, [writer])
    assert len(admitted) == 1


def test_extension_balances_model_pairs_without_rewriting_token_offsets(tmp_path, monkeypatch):
    parent = _write_replay(tmp_path / "parent", 2)
    original = json.loads((parent / "manifest.json").read_bytes())["pools"]
    prefix = (parent / "tokens.bin").read_bytes()
    evaluation = tmp_path / "eval.jsonl"
    evaluation.touch()
    args = SimpleNamespace(extend_dir=parent, eval_jsonl=evaluation, model_check=True)
    examples = list(model._examples())

    # Give each emitted example a distinct token slice in the generator's order.
    def emit(release, base, tokenizer, write):
        for index, (name, kind, task, _, _) in enumerate(examples):
            write(name, model.SOURCE, task["task_id"], [index, index + 1], recovery_kind=kind,
                  pair_id=task["pair_id"], target_index=task["target_index"], template_id=task["template_id"])

    monkeypatch.setattr(prepare, "_require_v6_base", lambda *args, **kwargs: None)
    monkeypatch.setattr(prepare, "_write_model_check", emit)
    stream = BytesIO()
    pools = prepare._extended_pools(args, SimpleNamespace(eos_token_id=0), random.Random(20261227), stream)
    emitted = np.asarray([[i, i + 1] for i in range(len(examples))], dtype=np.uint32)
    assert stream.getvalue() == prefix + emitted.tobytes()
    offsets = {task["task_id"]: len(prefix) // 4 + 2 * i for i, (_, _, task, _, _) in enumerate(examples)}
    for name, old in original.items():
        assert pools[name][:len(old)] == old
        rows = pools[name][len(old):]
        if name not in ("sft_quantitative", "sft_science"):
            assert not rows
            continue
        assert len(rows) == 36
        for left, right in zip(rows[::2], rows[1::2], strict=True):
            assert [left["target_index"], right["target_index"]] == [0, 1]
            for key in ("pair_id", "template_id", "recovery_kind"):
                assert left[key] == right[key]
            for row in (left, right):
                assert row["offset"] == offsets.pop(row["sample_id"])
        pairs = rows[::2]
        first = "model_check" if name == "sft_quantitative" else "model_confirm"
        assert pairs[0]["recovery_kind"] == first
        assert {row["recovery_kind"] for row in pairs[:2]} == {"model_check", "model_confirm"}
        for family in {row["template_id"] for row in pairs}:
            kinds = Counter(row["recovery_kind"] for row in pairs if row["template_id"] == family)
            assert kinds == {"model_check": 4, "model_confirm": 2}
        for i in range(0, len(pairs), 3):
            group = pairs[i:i + 3]
            assert len({row["template_id"] for row in group}) == 3
            assert Counter(row["recovery_kind"] for row in group) == {"model_check": 2, "model_confirm": 1}
    assert not offsets


def test_resealed_confirmation_cannot_be_relabelled_as_program_repair(extension):
    state, path, manifest = extension
    pair = manifest["pools"]["sft_quantitative"][-2:]
    for row in pair:
        assert row["recovery_kind"] == "model_confirm"
        row.update(generated_on="2026-12-27", source_kind="derived_quantitative")
    _seal(path, manifest)
    TargetedReplay.restore(path, state, 0, extend=True)
    for row in pair:
        row.update(recovery_kind="program_repair", sample_id=f"program_repair:{row['instance']}")
        row["supervised_ranges"].insert(0, [1, 2])  # The system role token.
    _seal(path, manifest)
    _reject_on_open_and_extend(path, state)


@pytest.mark.parametrize("pool,kind,turns,failed,origin", [
    ("sft_edit", "git_contract", 6, (0,), "initial_public_test"),
    ("sft_retry", "git_contract_retry", 9, (0, 2, 3), "partial_public_test"),
])
def test_resealed_git_without_kind_id_or_source_kind_rejects_failed_close(extension, pool, kind, turns, failed, origin):
    state, path, manifest = extension
    ids, row = _episode(_DiskTokenizer(), kind, turns, failed, origin)
    with (path / "tokens.bin").open("ab") as stream:
        row.update(offset=stream.tell() // 4, tokens=len(ids), source="github.com/example/project",
                   generated_on="2026-12-27", source_kind="upstream_git_fix", source_commit="a" * 40,
                   sample_id=f"{kind}:test", template_id="example/project.repair.split")
        stream.write(np.asarray(ids, dtype=np.uint32).tobytes())
    manifest["pools"][pool].append(row)
    _seal(path, manifest)
    TargetedReplay.restore(path, state, 0, extend=True)
    del row["recovery_kind"], row["sample_id"], row["source_kind"]
    close = row["failure_ranges"][0][1]
    row["supervised_ranges"].insert(0, [close, close + 1])
    _seal(path, manifest)
    _reject_on_open_and_extend(path, state)

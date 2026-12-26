# SPDX-License-Identifier: Apache-2.0

"""Exercise the replay admission boundary with malformed writer output."""

import pytest

from src.rl_v3.envs import render_user_prompt_for_task, system_prompt_for_task
from src.sft_loss_mask import IM_END, encode_assistant_only_episode
from tests.test_verified_rl_recovery import _Tokenizer
from tools import prepare_targeted_replay as prepare
from tools import verified_rl_program_repair
from tools.phase2b_sources import format_tool_call_block


def _episode(tok, kind, turns, failed, origin, task=None):
    messages = [
        ("system", system_prompt_for_task(task) if task else "system"),
        ("user", render_user_prompt_for_task(task) if task else "question"),
    ]
    for i in range(turns - 1):
        action = format_tool_call_block("run_python", {"code": f"print({i})"})
        messages.extend([("assistant", action), ("tool", "SyntaxError: bad call" if i in failed else str(i))])
    messages.append(("assistant", r"\boxed{1}"))
    episode = encode_assistant_only_episode(tok, messages)
    spans = episode.supervised_ranges
    row = dict(instance="test", recovery_kind=kind, direct_answer=False, turn_limit=1024,
               supervised_ranges=[[lo, hi] for i, (lo, hi) in enumerate(spans) if i not in failed])
    if failed:
        row.update(failure_origin=origin, failure_ranges=[[spans[i][0], spans[i][1] - 1] for i in failed],
                   failure_tokens=[spans[i][1] - spans[i][0] - 1 for i in failed])
    return list(episode.input_ids), row


@pytest.mark.parametrize("kind,turns,failed,origin", [
    ("checked_calculation", 2, (), None),
    ("correct_calculation", 3, (0,), "wrong_model"),
    ("python_short", 2, (), None),
    ("python_retry", 3, (0,), "python_exception"),
    ("module_edit_retry", 9, (1,), "edit_no_match"),
    ("module_partial_retry", 8, (2,), "partial_public_test"),
    ("program_repair", 3, (0,), "python_exception"),
    ("module_transfer_clean", 8, (0,), "initial_public_test"),
    ("module_transfer_retry", 9, (0, 3), "partial_public_test"),
])
def test_saved_tool_turn_layouts_exclude_each_failed_call_and_close(kind, turns, failed, origin):
    tok = _Tokenizer()
    ids, row = _episode(tok, kind, turns, failed, origin)
    prepare._check_tool_targets(tok, ids, row)
    kept = row["supervised_ranges"]
    for lo, close in row.get("failure_ranges", []):
        assert ids[close] == tok.convert_tokens_to_ids(IM_END)
        for extra in ([lo, close], [close, close + 1]):
            with pytest.raises(ValueError):
                prepare._check_tool_targets(tok, ids, dict(row, supervised_ranges=sorted([*kept, extra])))


@pytest.mark.parametrize("damage", [
    "cross_tool_header", "missing_final_close", "missing_final_newline", "trailing_tokens",
    "wrong_failure_origin", "wrong_failure_tokens", "noninteger_target", "noninteger_failure",
])
def test_program_admission_requires_complete_chatml_and_integer_spans(damage):
    tok = _Tokenizer()
    ids, row = _episode(tok, "program_repair", 3, (0,), "python_exception")
    prepare._check_tool_targets(tok, ids, row)
    if damage == "cross_tool_header":
        # A forward search for the next close would silently supervise tool feedback.
        kept = row["supervised_ranges"][0]
        close = tok.convert_tokens_to_ids(IM_END)
        assert ids[kept[1] - 1] == close
        ids[kept[1] - 1] = tok.encode("!")[0]
        kept[1] = ids.index(close, kept[1]) + 1
    elif damage == "missing_final_close":
        del ids[-2:]
    elif damage == "missing_final_newline":
        ids.pop()
    elif damage == "trailing_tokens":
        ids.extend(tok.encode("unrelated suffix"))
    elif damage == "wrong_failure_origin":
        row["failure_origin"] = "initial_public_test"
    elif damage == "wrong_failure_tokens":
        row["failure_tokens"][0] += 1
    elif damage == "noninteger_target":
        span = row["supervised_ranges"][0]
        span[0] = float(span[0])
    elif damage == "noninteger_failure":
        span = row["failure_ranges"][0]
        span[1] = float(span[1])
    with pytest.raises(ValueError):
        prepare._check_tool_targets(tok, ids, row)


@pytest.mark.parametrize("change", [
    {"source": "unrelated"}, {"source_kind": "upstream_git_fix"}, {"source_date": "2026-12-25"},
    {"teacher": "unverified"}, {"original_teacher": "unverified"}, {"original_source": "unrelated"},
    {"tool_checked": 1}, {"target_index": False}, {"pair_id": "unrelated"}, {"error_type": "TypeError"},
    {"turn_limit": 1024.0}, {"difficulty_tier": 2.0},
])
def test_program_writer_rejects_changed_provenance_and_types(change):
    tok = _Tokenizer()
    pool, kind, task, _, error = next(verified_rl_program_repair._examples())
    ids, row = _episode(tok, kind, 3, (0,), "python_exception", task)
    row.update(source=task["source_dataset"], instance=task["task_id"], sample_id=f"{kind}:{task['task_id']}",
               source_kind=task["source_kind"], source_date=task["source_date"], generated_on=task["source_date"],
               track=task["rl_track"], template_id=task["template_id"], difficulty_tier=task["difficulty_tier"],
               pair_id=task["pair_id"], target_index=task["target_index"], error_type=error,
               authoring=prepare.PROGRAMMATIC_TEMPLATE, tool_checked=True)
    expected = {task["task_id"]: (pool, kind, task, error)}
    admitted = []

    def writer(release, base, tokenizer, write):
        write(pool=pool, ids=ids, **row)

    def collect(*args, **metadata):
        admitted.append(metadata)

    prepare._write_tool_examples(None, None, tok, collect, expected, [writer])
    assert len(admitted) == 1
    row.update(change)
    with pytest.raises(ValueError):
        prepare._write_tool_examples(None, None, tok, collect, expected, [writer])
    assert len(admitted) == 1

# SPDX-License-Identifier: Apache-2.0

"""Check real edit outcomes against known-good programs and intentional repetition."""

from contextlib import closing
from difflib import unified_diff
import json
import random
from types import SimpleNamespace

import pytest

from src.rl_v3.envs import EpisodeEnvSession
from src.rl_v3.objectives import has_repetition_collapse, score_rl_v3_episode
from src.rl_v3.sandbox import is_bwrap_available
from tools.phase2b_sources import format_tool_call_block


START = "def evaluate(x):\n    return 0\n"


def _task(before=START, **updates):
    payload = {
        "starter_files": {"solution.py": before},
        "public_test_code": "assert evaluate(0) == 42",
        "test_code": "assert evaluate(100) == 142",
    }
    task = dict(split="train", source_kind="upstream_git_fix", rl_track="swe_workspace", verifier_payload=payload)
    return dict(task, **updates)


def _solution(numbers, name="accumulator"):
    # Each branch returns x + 42. Only the identifier and a shared prefix repeat.
    lines = ["def evaluate(x):", f"    {name} = 42"]
    for n in numbers:
        lines.extend([f"    if x == {n}:", f"        return {name} + {n}"])
    lines.append(f"    return {name} + x")
    return "\n".join(lines) + "\n"


def _call(mode, after, before=START, context=3):
    if mode == "patch":
        patch = "".join(unified_diff(before.splitlines(True), after.splitlines(True),
                                   "a/solution.py", "b/solution.py", n=context))
        return format_tool_call_block("apply_patch", {"patch": patch})
    if mode == "replace":
        return format_tool_call_block("edit_file", {"path": "solution.py", "old_text": before, "new_text": after})
    return format_tool_call_block("edit_file", {"path": "solution.py", "content": after})


def _turn(session, action, **opts):
    return session.step_turn(action, [1], is_final_allowed_turn=False, **opts)


def test_unique_expressions_and_replayed_statements_across_random_edits():
    rng = random.Random(129473)
    for _ in range(96):
        values = rng.sample(range(-500, 500), rng.randint(8, 15))
        mode = rng.choice(["patch", "replace", "overwrite"])
        program = _solution(values, rng.choice(["exponent", "accumulator", "previous_balance"]))
        repeated = rng.choice([False, True])
        if repeated:
            program += "    return previous_balance + 1\n" * 8
        action = _call(mode, program, context=rng.randrange(8))
        assert has_repetition_collapse(action)
        with closing(EpisodeEnvSession(_task(), SimpleNamespace())) as session:
            result = _turn(session, action)
            assert result.is_tool_call and not result.had_error
            assert session.read_workspace_solution().strip() == program.strip()
            assert session.had_repetition_collapse is repeated, (mode, program)


@pytest.mark.parametrize("tail", [
    "    # " + "x" * 35,
    "    # " + "ab" * 16,
    "    # " + "accumulator " * 12,
    "    # " + "--include=notes " * 10,
    "    # " + " ".join(f"scan{i}" for i in range(9)),
    "    accumulator += 22\n" * 9,
    "    a += 1\n    b += 2\n    c -= 3\n" * 9,
    "".join(f"    # stage {i * 9}\n    accumulator -= 12\n" for i in range(9)),
    "".join("    accumulator" + (" " * n) + "+= 3\n" for n in range(1, 10)),
    "".join(f"    accumulator += 3  # value {i}\n" for i in range(9)),
    "    # flagname " + "flagname " * 4 + "\n    # " + "flagname " * 5,
    "    #wait\n    # wait\n" * 5,
    "    a=1; " * 8,
    "    accumulator += 3\n    accumulator += 3;\n" * 5,
    "".join(f"    accumulator += 3; v = {i}\n" for i in range(9)),
])
def test_repetition_stays_rejected_in_successful_code_edits(tail):
    after = _solution(range(9)) + tail + "\n"
    for mode in ("overwrite", "patch"):
        action = _call(mode, after)
        assert has_repetition_collapse(action)
        with closing(EpisodeEnvSession(_task(), SimpleNamespace())) as session:
            assert not _turn(session, action).had_error
            assert session.swe_module_changes == [1]
            assert session.had_repetition_collapse


def test_extra_or_ambiguous_fields_never_exempt_an_executed_edit():
    valid = _solution(range(10))
    action = _call("overwrite", valid)
    args = json.loads(action.splitlines()[1])["arguments"]
    replace = {"old_text": START, "new_text": valid}
    patch = json.loads(_call("patch", valid).splitlines()[1])["arguments"]["patch"]
    # The broad tool parser can still execute each of these. Even a successful
    # write must preserve the original collapse flag for an ambiguous request.
    candidates = [
        action + " trailing text</tool_call>",
        "<tool_call>\n" + action,
        action.replace('"name":', '"name":"read_file","name":'),
        action.replace('"arguments":', '"arguments":{},"arguments":'),
        action.replace('"path":', '"path":"other.py","path":'),
        action.replace('"content":', '"cont\\u0065nt":"unused","content":'),
        action.replace('"name":', '"explanation":"unused","name":'),
        action.replace("    return", "\t   return", 1),
        _call("overwrite", valid + "# <tool_call>\n"),
        _call("overwrite", valid + "# </tool_call>\n"),
        format_tool_call_block("edit_file", dict(args, command="other")),
        format_tool_call_block("edit_file", dict(args, replace_all=False)),
        format_tool_call_block("edit_file", dict(args, file_path="other.py")),
        format_tool_call_block("edit_file", dict(args, **replace)),
        format_tool_call_block("apply_patch", {"patch": patch, "diff": patch}),
        format_tool_call_block("apply_patch", {"patch": patch, "replace_all": True}),
        format_tool_call_block("apply_patch", {"patch": patch, "path": "other.py"}),
        format_tool_call_block("apply_patch", {"patch": "Explanation\n" + patch}),
        format_tool_call_block("apply_patch", {"patch": patch + "*** End Patch with commentary\n"}),
        format_tool_call_block("edit_file", dict(replace, replace_all=1)),
        format_tool_call_block("edit_file", dict(replace, replace_all="false")),
    ]
    for candidate in candidates:
        assert has_repetition_collapse(candidate)
        with closing(EpisodeEnvSession(_task(), SimpleNamespace())) as session:
            assert not _turn(session, candidate).had_error, candidate
            assert session.swe_module_changes == [1]
            assert session.had_repetition_collapse, candidate


def test_only_complete_successful_upstream_training_edits_are_reconsidered():
    valid = _solution(range(10))
    action = _call("overwrite", valid)
    obj = json.loads(action.splitlines()[1])
    with_extra = format_tool_call_block("edit_file", dict(obj["arguments"], extra="irrelevant"))
    with_metadata = "<tool_call>" + json.dumps(dict(obj, explanation=valid)) + "</tool_call>"
    assert has_repetition_collapse(action)
    for task in (_task(split="eval"), _task(split="test"), _task(split=None),
                 _task(source_kind="generated_multifile"), _task(source_kind=None)):
        with closing(EpisodeEnvSession(task, SimpleNamespace())) as session:
            assert not _turn(session, action).had_error
            assert session.had_repetition_collapse
    for rejected in ("Explanation\n" + action, action + "\nExtra", action + action, action[:-5],
                     with_extra, with_metadata, _call("replace", valid, before="missing field")):
        with closing(EpisodeEnvSession(_task(), SimpleNamespace())) as session:
            _turn(session, rejected)
            assert session.had_repetition_collapse, rejected
    with closing(EpisodeEnvSession(_task(), SimpleNamespace())) as session:
        result = _turn(session, action, truncated=True, allow_truncation_retry=True)
        assert result.done and session.truncated and session.had_repetition_collapse
        assert session.swe_module_changes == [0]
    with closing(EpisodeEnvSession(_task(), SimpleNamespace())) as session:
        result = session.step_turn(action, [1], is_final_allowed_turn=True)
        assert result.done and result.had_error and session.had_repetition_collapse
        assert session.swe_module_changes == [0]
    for args in ({"path": "other.py"}, {"command": "view"}):
        with closing(EpisodeEnvSession(_task(), SimpleNamespace())) as session:
            candidate = format_tool_call_block("edit_file", dict(args, content=valid))
            assert has_repetition_collapse(candidate)
            assert not _turn(session, candidate).had_error
            assert session.swe_module_changes == [0] and session.had_repetition_collapse
    with closing(EpisodeEnvSession(_task(), SimpleNamespace())) as session:
        # A short edit stays outside the new review even if its code repeats.
        short = _call("overwrite", "x=1\n" * 6)
        assert not has_repetition_collapse(short)
        assert not _turn(session, short).had_error
        assert session.swe_module_changes == [1] and not session.had_repetition_collapse
    with closing(EpisodeEnvSession(_task(), SimpleNamespace())) as session:
        assert not _turn(session, action).had_error
        assert not session.had_repetition_collapse
        assert not _turn(session, action).had_error
        assert session.swe_module_changes == [1, 0] and session.had_repetition_collapse
        assert _turn(session, action).done and session.ended_on_tool_call
    with closing(EpisodeEnvSession(_task(), SimpleNamespace())) as session:
        assert _turn(session, _call("replace", valid, before="absent")).had_error
        assert session.had_repetition_collapse
        assert not _turn(session, action).had_error
        assert session.had_repetition_collapse


@pytest.mark.skipif(not is_bwrap_available(), reason="requires the RL tool sandbox")
def test_workspace_reward_still_requires_passing_tests_and_a_clean_final_turn():
    code = _solution(range(10))
    for program, answer, expected in [
        (code, "Finished.", 1.0),
        (code.replace(" + x", " - x"), "Finished.", 0.0),
        (code, code, 0.0),
        (code + "    accumulator += 1\n" * 10, "Finished.", 0.0),
    ]:
        task = _task()
        with closing(EpisodeEnvSession(task, SimpleNamespace())) as session:
            assert not _turn(session, _call("patch", program)).had_error
            assert _turn(session, answer).done
            assert score_rl_v3_episode(task, session) == expected

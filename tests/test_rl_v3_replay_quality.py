# SPDX-License-Identifier: Apache-2.0

"""Check online replay admission against graded rollouts with scripted decoder output."""

from contextlib import closing
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from src.agentic_rl import format_harness_action
from src.rl_v3 import rollout
from src.rl_v3.envs import SharedRLToolResources, resolve_task_harness
from src.rl_v3.online_replay import replay_metadata
from src.rl_v3.replay_quality import assess_replay, validate_replay_entry
from src.rl_v3.sandbox import is_bwrap_available
from src.rlvr_verifiers import DEFAULT_LEAN_BIN, FALLBACK_LEAN_BIN
from tests.test_verified_rl_recovery import _Tokenizer
from tools.build_verified_rl_tasks import generated_task, tool_commands
from tools.verified_rl_science import _task as science_task


class _RolloutTokenizer(_Tokenizer):
    def decode(self, ids, *, skip_special_tokens=False, **kwargs):
        text = super().decode(ids)
        if skip_special_tokens:
            return text.replace("<|im_end|>", "").replace("<|im_start|>", "")
        return text


@pytest.fixture(scope="module")
def resources():
    if not is_bwrap_available():
        pytest.skip("requires the training sandbox")
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as pool:
        yield pool


def _wave(tok, resources, task, turns, *, truncated=()):
    """Stub model generation only. Keep prompt, dispatch, feedback, grading and event logging live."""
    limit = rollout.task_turn_tokens(task, 4096, "task-v2")
    actions = iter(enumerate(turns))

    def decode(cache, logits, *, ep_budgets, telemetry_out, **kwargs):
        index, ids = next(actions)
        assert 0 < len(ids) <= ep_budgets[0]
        telemetry_out["truncated"] = [index in truncated]
        logprobs = [[-1.0] * len(ids)]
        return [ids], logprobs, logprobs, [SimpleNamespace(src_len=0)], 2.0

    with patch.object(rollout, "EngineDecodeCache"), patch.object(rollout, "_decode_batched_turn", decode):
        [[episode]] = rollout.rollout_multiplexed_wave(
            Mock(sweep2_num_loops=4), tok, [task], resources, group_size=1, max_turns=10,
            max_turn_tokens=4096, turn_token_limits=[limit], max_episode_tokens=12288,
            temperature=1.0, top_p=1.0, eos_ids=frozenset([tok.convert_tokens_to_ids("<|im_end|>")]),
            dev=torch.device("cpu"), max_truncation_retries=1,
        )
    assert next(actions, None) is None
    return episode


def _call(name, **arguments):
    payload = json.dumps({"name": name, "arguments": arguments}, separators=(",", ":"))
    return f"<tool_call>{payload}</tool_call>"


def _python(code):
    return _call("run_python", code=code)


def _play(resources, task, *turns, truncated=()):
    tok = _RolloutTokenizer()
    episode = _wave(tok, resources, task, [tok.encode(turn) for turn in turns], truncated=truncated)
    assert episode["reward"] == 1.0
    return tok, episode


def _entry(task, episode, decision, *, step, rollout_round):
    style = task.get("prompt_style", 0)
    mode = "direct" if task.get("direct_answer") else "tools"
    row = {
        "key": f"{task['task_id']}:{mode}:s{style}", "prompt_style": style, "track": episode["track"],
        "tool_calls": episode["tool_calls"], "input_ids": episode["input_ids"],
        "target_mask": decision.target_mask, "evidence": decision.evidence,
    }
    row.update(replay_metadata(task, row, step=step, rollout_round=rollout_round,
                               recovered=decision.recovery, verified_process=decision.verified_process))
    return row


@pytest.mark.parametrize("task,expression,answer", [
    (generated_task("train", "math_tir", "linear", 0, 13), "(-374-1)//15", "-25"),
    (generated_task("train", "math_tir", "crates", 0, 13), "15*18-130", "140"),
    (generated_task("train", "math_tir", "tickets", 0, 13), "(518-6*58)/(23-6)", "10"),
    (science_task("springs", 1, (4, 3, 5)), "(3+2*5)/4", "13/4"),
    (science_task("springs", 3, (2, 4, 3, 5, 10)), "(3*10+5*(3+10))/(2*4)", "95/8"),
])
def test_python_requires_problem_bound_calculation(resources, task, expression, answer):
    final = r"\boxed{" + answer + "}<|im_end|>"
    for source, accepted in [
        (expression, True), (answer, False), (f"({expression})+0", False), ("42", False),
    ]:
        tok, ep = _play(resources, task, _python(f"print({source})"), final)
        result = assess_replay(task, ep, tok)
        assert result.accepted is accepted, result.reason
        if accepted:
            assert result.verified_process and not result.recovery
            assert result.target_mask == ep["target_mask"]
            for key, wrong in (("ground_truth", "42"), ("task_id", "another"), ("split", "eval")):
                assert not assess_replay({**task, key: wrong}, ep, tok).accepted
    tok, ep = _play(resources, task, final)
    assert not assess_replay(task, ep, tok).accepted


@pytest.mark.parametrize("close", ["", "<|im_end|>"])
def test_python_recovery_masks_failed_call_and_close_only(resources, close):
    task = generated_task("train", "math_tir", "linear", 1, 13)
    failure = _python("print((101-45)/slope)") + close
    corrected = _python("print((101-45)/7)")
    final = r"\boxed{8}<|im_end|>"
    tok, ep = _play(resources, task, failure, corrected, final)
    original = deepcopy(ep)
    assert ep["turn_tool_status"] == ["error", "ok", "none"]
    assert ep["python_results"] == ["name", "single_value", None]
    result = assess_replay(task, ep, tok)
    assert ep == original
    assert result.accepted and result.recovery and result.verified_process, result.reason
    assert result.evidence["masked_turns"] == [0]
    ids = ep["input_ids"]
    expected = [False] * len(ids)
    for text in (corrected, final):
        needle = tok.encode(text)
        start, = [i for i in range(len(ids)) if ids[i:i + len(needle)] == needle]
        expected[start:start + len(needle)] = [True] * len(needle)
    assert result.target_mask == expected


def test_recovered_truncation_never_enters_ce(resources):
    task = generated_task("train", "math_tir", "crates", 0, 13)
    tok, ep = _play(resources, task, "<tool_call>" + " " * 511, _python("print(15*18-130)"),
                    r"\boxed{140}<|im_end|>", truncated=(0,))
    assert ep["turn_truncated"] == [True, False, False] and not ep["truncated"]
    assert not assess_replay(task, ep, tok).accepted


def test_invalid_events_or_chatml_disqualify_a_solved_rollout(resources):
    task = generated_task("train", "math_tir", "crates", 0, 13)
    tok, ep = _play(resources, task, _python("print(15*18-130)"), r"\boxed{140}<|im_end|>")
    ids = ep["input_ids"]
    assert assess_replay(task, ep, tok, max_episode_tokens=len(ids)).accepted
    assert not assess_replay(task, ep, tok, max_episode_tokens=len(ids) - 1).accepted
    first, last = ep["turn_token_counts"]
    invalid = {
        "reward": True, "turns": 2.0, "tool_calls": True, "turn_token_counts": [first - 1, last + 1],
        "turn_token_limit": first - 1, "prompt_tokens": 0, "context_tokens": len(ids) + 1,
        "turn_truncated": [True, False], "turn_had_error": [True, False], "turn_tool_status": ["ok", "ok"],
        "protocol_errors": 1, "ended_on_tool_call": True, "had_error": True, "truncated": True,
        "budget_exhausted": True, "turn_token_limit_hit": True, "turn_count_limit_hit": True,
        "context_limit_hit": True, "cot_leaked": True, "python_answer_match": False,
        "python_retry_succeeded": True, "python_results": ["other_output", None],
        "final_answer_text": "140", "track": "stem_logic_long",
    }
    for key, value in invalid.items():
        assert not assess_replay(task, {**ep, key: value}, tok).accepted, key
    for key in ("python_results", "turn_had_error", "turn_token_counts", "tool_calls", "final_answer_text"):
        broken = dict(ep)
        del broken[key]
        assert not assess_replay(task, broken, tok).accepted, key
    for pos in (0, ep["prompt_tokens"], ep["prompt_tokens"] + first, len(ids) - 1):
        broken = deepcopy(ep)
        broken["target_mask"][pos] = not broken["target_mask"][pos]
        assert not assess_replay(task, broken, tok).accepted
    for pos in (0, ep["prompt_tokens"], ids.index(tok.convert_tokens_to_ids("140")), len(ids) - 1):
        broken = deepcopy(ep)
        broken["input_ids"][pos] = tok.convert_tokens_to_ids("<|im_start|>")
        if broken == ep:
            broken["input_ids"][pos] = tok.convert_tokens_to_ids("<|im_end|>")
        assert not assess_replay(task, broken, tok).accepted


def test_saved_evidence_binds_tokens_targets_metadata_and_recovery(resources):
    task = generated_task("train", "math_tir", "linear", 1, 13)
    tok, ep = _play(resources, task, _python("print(x)"), _python("print((101-45)/7)"),
                    r"\boxed{8}<|im_end|>")
    result = assess_replay(task, ep, tok, step=47, rollout_round=70)
    assert result.accepted, result.reason
    row = _entry(task, ep, result, step=47, rollout_round=70)
    assert validate_replay_entry(json.loads(json.dumps(row)))
    for key in row:
        damaged = dict(row)
        del damaged[key]
        assert not validate_replay_entry(damaged), key
    for key, value in {
        "key": "other:tools:s0", "prompt_style": 1, "tool_calls": 3, "track": "stem_logic_long",
        "step": 48, "rollout_round": 71, "recovered": False, "verified_process": False,
        "family": "math_tir.tickets", "tier": 2, "length_bin": "1-16",
    }.items():
        assert not validate_replay_entry({**row, key: value}), key
    for key, value in {"version": 99, "kind": "graded_final", "masked_turns": [1], "recovery": False,
                       "verified_process": False, "sha256": "0" * 64}.items():
        damaged = {**row, "evidence": {**row["evidence"], key: value}}
        assert not validate_replay_entry(damaged), key
    damaged = deepcopy(row)
    damaged["input_ids"][2] += 1
    assert not validate_replay_entry(damaged)
    damaged = deepcopy(row)
    damaged["target_mask"][-1] = False
    assert not validate_replay_entry(damaged)


@pytest.mark.parametrize("index", [0, 1, 2], ids=["xml", "json", "fenced"])
def test_ood_count_rejects_successful_call_printing_a_wrong_value(resources, index):
    task = generated_task("train", "agentic_ood_harness", "count", index, 13)
    spec = resolve_task_harness(task)
    job = task["verifier_payload"]["tool_job"]
    answer = str(len([x for x in job["input"][job["key"]] if x > 20]))
    assert task["ground_truth"] == answer
    submit = format_harness_action("submit_answer", answer, spec)
    proper, = tool_commands("count", job)
    for source, expected in [(proper, True), ("open('input.json').read()\nprint(-44)", False)]:
        call = format_harness_action("run_python", source, spec)
        tok, ep = _play(resources, task, call, submit)
        assert ep["turn_tool_status"] == ["ok", "none"]
        decision = assess_replay(task, ep, tok)
        assert decision.accepted is expected, decision.reason
        if expected:
            assert not decision.recovery and not decision.verified_process
            assert decision.target_mask == ep["target_mask"]
            assert not assess_replay(task, {**ep, "final_answer_text": "-44"}, tok).accepted


@pytest.mark.parametrize("track,family,language", [
    ("code_algo", "pairs", "python"), ("lean4_formal", "equality", "lean4"),
])
def test_graded_code_or_proof_does_not_validate_an_unrelated_call(resources, track, family, language):
    if track == "lean4_formal" and not (DEFAULT_LEAN_BIN.is_file() or FALLBACK_LEAN_BIN.is_file()):
        pytest.skip("requires the training Lean compiler")
    task = generated_task("train", track, family, 0, 13)
    final = f"```{language}\n{task['ground_truth']}\n```<|im_end|>"
    direct = {**task, "direct_answer": True, "prompt_style": 2}
    tok, ep = _play(resources, direct, final)
    decision = assess_replay(direct, ep, tok)
    assert decision.accepted and not decision.verified_process and not decision.recovery, decision.reason
    assert decision.target_mask == ep["target_mask"]
    tok, ep = _play(resources, task, _python("print(314159)"), final)
    assert ep["turn_tool_status"] == ["ok", "none"]
    assert not assess_replay(task, ep, tok).accepted


def test_swe_recovery_masks_bad_edit_and_failing_test_and_requires_retest(resources):
    task = generated_task("train", "swe_workspace", "shipping", 0, 13)
    reference = task["verifier_payload"]["reference_files"]
    broken = reference["rates.py"].partition("return ")[0] + "return 999\n"
    read = _call("read_file", path="rates.py")
    draft = _call("edit_file", path="rates.py", content=broken) + "<|im_end|>"
    test = _call("run_tests")
    fixes = [_call("edit_file", path=name, content=source) for name, source in reference.items()]
    final = "Updated both files.<|im_end|>"
    tok, ep = _play(resources, task, read, draft, test + "<|im_end|>", *fixes, test, final)
    assert ep["turn_tool_status"] == ["ok", "ok", "error", "ok", "ok", "ok", "none"]
    decision = assess_replay(task, ep, tok)
    assert decision.accepted and decision.recovery and decision.verified_process, decision.reason
    assert decision.evidence["masked_turns"] == [1, 2]
    labels = [i for i, keep in zip(ep["input_ids"], decision.target_mask, strict=True) if keep]
    assert labels == tok.encode(read + "".join(fixes) + test + final)
    for key in ("swe_retested_after_failure", "swe_edited_after_public_pass", "first_public_pass_after_edit"):
        assert not assess_replay(task, {**ep, key: not ep[key]}, tok).accepted
    tok, ep = _play(resources, task, *fixes, final)
    assert not assess_replay(task, ep, tok).accepted


@pytest.mark.parametrize("length", [256, 257])
def test_failed_draft_limit_includes_its_sampled_end_marker(resources, length):
    task = generated_task("train", "math_tir", "linear", 1, 13)
    failure = _python("print(x)") + "<|im_end|>"
    padding = " " * (length - len(_RolloutTokenizer().encode(failure)))
    tok, ep = _play(resources, task, padding + failure, _python("print((101-45)/7)"),
                    r"\boxed{8}<|im_end|>")
    assert ep["turn_token_counts"][0] == length
    decision = assess_replay(task, ep, tok)
    assert decision.accepted is (length == 256), decision.reason


@pytest.mark.parametrize("failure", [
    "raise ValueError('42')",
    "x = 1\nprint('Traceback (most recent call last):\\n  File \"/workspace/_turn_exec.py\", line 1, "
    "in <module>\\n    x = 1\\nNameError: missing x')",
])
def test_printed_or_explicit_exception_is_not_a_computation_repair(resources, failure):
    task = generated_task("train", "math_tir", "linear", 1, 13)
    tok, ep = _play(resources, task, _python(failure), _python("print((101-45)/7)"), r"\boxed{8}<|im_end|>")
    assert ep["turn_tool_status"] == ["error", "ok", "none"]
    assert not assess_replay(task, ep, tok).accepted


def test_two_successful_smoke_runs_on_an_obsolete_edit_are_not_targets(resources):
    task = generated_task("train", "swe_workspace", "shipping", 0, 13)
    files = task["verifier_payload"]["reference_files"]
    edit = _call("edit_file", path="rates.py", content=files["rates.py"])
    draft = _call("edit_file", path="solution.py", content=files["solution.py"] + "# draft\n")
    fix = _call("edit_file", path="solution.py", content=files["solution.py"])
    test = _call("run_tests")
    tok, ep = _play(resources, task, edit, draft, test, test, fix, test, "Updated.<|im_end|>")
    assert ep["swe_edited_after_public_pass"]
    decision = assess_replay(task, ep, tok)
    if decision.accepted:
        assert {1, 2, 3} <= set(decision.evidence["masked_turns"])
        assert not decision.recovery


def test_git_patch_passing_sampled_cases_must_preserve_the_full_input_domain(resources):
    reference = (
        "def first(n):\n"
        "    if not isinstance(n, int):\n"
        "        raise TypeError('expected an integer')\n"
        "    if n < 1:\n"
        "        raise ValueError('expected a positive integer')\n"
        "    return n\n"
    )
    task = {
        "task_id": "fixture:git:positive", "template_id": "fixture.repair.collatz_sequence",
        "source_kind": "upstream_git_fix", "rl_track": "swe_workspace", "difficulty_tier": 2,
        "split": "train", "verifier_type": "code_test", "prompt": "Validate any positive integer.",
        "verifier_payload": {
            "starter_files": {"solution.py": "def first(n): return 0\n"},
            "reference_files": {"solution.py": reference},
            "public_test_code": "assert first(6) == 6", "test_code": "assert first(1) == 1",
        },
    }
    for source, expected in [
        (reference, True),
        (reference.replace("n < 1", "not 1 <= n <= 20"), False),
        (reference.replace("'expected an integer'", "f'bad input {n!r}'"), False),
    ]:
        edit = _call("edit_file", path="solution.py", content=source)
        tok, ep = _play(resources, task, edit, _call("run_tests"), "Updated.<|im_end|>")
        decision = assess_replay(task, ep, tok)
        assert decision.accepted is expected, decision.reason

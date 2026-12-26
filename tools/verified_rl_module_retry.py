# SPDX-License-Identifier: Apache-2.0

"""Recover from failed edits and incomplete repairs on previously demonstrated training projects."""

from contextlib import closing
from pathlib import Path
import re

from src import runtime_config as runtime
from src.rl_v3.envs import (
    EpisodeEnvSession, SharedRLToolResources, build_track_prompt_ids, render_user_prompt_for_task,
    system_prompt_for_task,
)
from src.rl_v3.objectives import score_rl_v3_episode
from src.rl_v3.rollout import task_turn_tokens
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE, REPLAY_LIMIT, TargetedReplay
from src.sft_loss_mask import IM_END, encode_assistant_only_episode
from tools.phase2b_sources import format_tool_call_block
from tools.verified_rl_demos import _check_repair_files
from tools.verified_rl_multifile import _SUMMARIES, _edits, _patch, _select


def _projects(release: Path, base: TargetedReplay):
    """Require the same 32 SFT and 16 CPT source tasks, irrespective of replay shuffle order."""
    templates = {f"swe_workspace.{name}" for name in _SUMMARIES}
    originals = {}
    for pool, rows in base.pools.items():
        for row in rows:
            if row.get("template_id") not in templates:
                continue
            key = row.get("instance")
            if (not key or key in originals or row.get("sample_id") != key or row.get("tool_checked") is not True
                    or row.get("authoring") != PROGRAMMATIC_TEMPLATE or row.get("generated_on") != "2026-12-25"):
                raise ValueError(f"invalid or repeated two-module source {key}")
            originals[key] = pool, row

    projects = list(_select(release))
    for _, task, sft in projects:
        pool, row = originals.pop(task["task_id"], (None, {}))
        if (pool != ("sft_edit" if sft else "cpt_patch") or row.get("source") != task["source_dataset"]
                or row.get("template_id") != task["template_id"] or row.get("generation") != task["generation"]):
            raise ValueError(f"missing or mismatched two-module source {task['task_id']}")
    if originals:
        raise ValueError("unexpected two-module sources")
    return projects


def _boundary_check(family: str, prompt: str) -> str:
    """Derive a helper check and a separate end-to-end example from the public specification."""
    numbers = [int(value) for value in re.findall(r"\d+", prompt)]
    if family == "shipping":
        threshold, fee = numbers
        checks = f"""from rates import fee
t = {threshold}
assert fee(t-1) == {fee} and fee(t) == 0
assert total([0, t-1, t, t+1, t-1]) == 2 * {fee}"""
    elif family == "quota":
        _, limit = numbers
        checks = f"""from rates import cap
limit = {limit}
assert cap(-3) == 0 and cap(limit+3) == limit
assert total([limit+3, limit+3, -2, 1]) == 2 * limit + 1"""
    elif family == "orders":
        price, rebate, threshold = numbers
        checks = f"""from rates import line
t, price, rebate = {threshold}, {price}, {rebate}
assert line(t) == t * price - rebate
assert total([t-2, t, 3]) == (2*t + 1) * price - rebate"""
    elif family == "ranking":
        threshold, = numbers
        checks = f"""from rates import eligible
t = {threshold}
assert eligible(t) and not eligible(t-1)
assert total([('Kai', t+1), ('Jo', t), ('Ana', t-1)]) == ['Jo', 'Kai']"""
    else:
        raise ValueError(f"unknown project family {family}")
    # Like the public smoke test, explicitly import local modules under Python -I.
    return (
        "import os, sys\nsys.path.insert(0, os.getcwd())\nfrom solution import total\n"
        f"{checks}\nprint('Boundary checks passed.')"
    )


def _repair_actions(payload, kind, start_with_solution):
    first, second = _edits(payload)
    if start_with_solution:
        first, second = second, first
    yield "read_file", {"path": first["path"]}, None
    if kind == "module_edit_retry":
        # A common copy error includes the line number displayed by read_file.
        lines = payload["starter_files"][first["path"]].splitlines()
        numbered = f"{len(lines):4d}: {lines[-1]}"
        yield "edit_file", {**first, "old_text": numbered}, "EditError:"
        yield "read_file", {"path": first["path"], "start_line": len(lines)}, None
    yield "edit_file", first, None
    if kind == "module_partial_retry":
        # One module is correct, but the other still violates the public contract.
        yield "run_tests", {}, "AssertionError"
    yield "read_file", {"path": second["path"]}, None
    yield "edit_file", second, None


def _example(family, task, kind, start_with_solution, tokenizer, resources):
    payload = task["verifier_payload"]
    check = _boundary_check(family, task["prompt"])
    patch = None
    if kind == "module_check_cpt":
        patch = _patch(payload)
        actions = [("apply_patch", {"patch": patch}, None)]
    else:
        actions = list(_repair_actions(payload, kind, start_with_solution))
    actions.extend([("run_python", {"code": check}, None), ("run_tests", {}, None)])
    limit = task_turn_tokens(task, REPLAY_LIMIT)
    failures = []
    messages = [
        {"role": "system", "content": system_prompt_for_task(task)},
        {"role": "user", "content": render_user_prompt_for_task(task)},
    ]
    with closing(EpisodeEnvSession(task, resources)) as session:
        for index, (name, arguments, error) in enumerate(actions):
            action = format_tool_call_block(name, arguments)
            ids = tokenizer.encode(action, add_special_tokens=False)
            if len(ids) + 1 > limit:
                raise ValueError("overlong module repair action")
            result = session.step_turn(action, ids, is_final_allowed_turn=False)
            feedback = result.rollout_observation
            if (result.done or not result.is_tool_call or result.had_error != bool(error)
                    or (error and error not in feedback)
                    or (name == "run_python" and feedback != "Boundary checks passed.")):
                raise ValueError(f"unexpected {name} result on {task['task_id']}: {feedback[:160]}")
            # Both bad edits and diagnostic tests that fail provide context only.
            if error:
                failures.append((index, ids))
            messages.append({"role": "assistant", "content": action, "loss": not error})
            messages.append({"role": "tool", "content": feedback})

        final = _SUMMARIES[family] + " Boundary checks and public tests pass."
        session.step_turn(final, tokenizer.encode(final, add_special_tokens=False), is_final_allowed_turn=True)
        if (session.turns_used > runtime.RL_MAX_TURNS or session.protocol_errors
                or not session.public_pass_after_edit or score_rl_v3_episode(task, session) != 1.0):
            raise ValueError(f"module repair failed for {task['task_id']}")
        _check_repair_files(session, payload, None)
        messages.append({"role": "assistant", "content": final})

    if patch is not None:
        document = f"{task['prompt']}\n\n```diff\n{patch}```\n\n```python\n{check}\n```\n\n{final}"
        ids = tokenizer.encode(document, add_special_tokens=False)
        if len(ids) + 1 > REPLAY_LIMIT or tokenizer.eos_token_id in ids:
            raise ValueError("expected one complete two-module document")
        return ids + [tokenizer.eos_token_id], {}

    if len(failures) != 1:
        raise ValueError("expected exactly one failure before the successful repair")
    failed_turn, failed_ids = failures[0]
    episode = encode_assistant_only_episode(tokenizer, messages, max_tokens=REPLAY_LIMIT)
    prompt = build_track_prompt_ids(tokenizer, task)
    end = tokenizer.convert_tokens_to_ids(IM_END)
    tokens = episode.input_ids
    if (tokens[:len(prompt)] != tuple(prompt) or len(episode.supervised_ranges) != len(actions)
            or any(hi - lo > limit or tokens[hi - 1] != end for lo, hi in episode.supervised_ranges)):
        raise ValueError("incomplete two-module replay or prompt mismatch")
    ends = [index for index, token in enumerate(tokens) if token == end]
    stop = ends[2 + 2 * failed_turn]
    start = stop - len(failed_ids)
    if tokens[start:stop] != tuple(failed_ids) or any(episode.target_mask[start:stop + 1]):
        raise ValueError("failed action or closing marker received supervision")
    return tokens, dict(
        direct_answer=False, supervised_ranges=episode.supervised_ranges, turn_limit=limit,
        failure_origin="edit_no_match" if kind == "module_edit_retry" else "partial_public_test",
        failure_ranges=[(start, stop)], failure_tokens=[len(failed_ids)],
    )


def write_module_retry_demos(release: Path, base: TargetedReplay, tokenizer, write) -> None:
    """Balance the two recovery modes and which module is repaired first in each family."""
    projects = _projects(release, base)
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("module repair replay requires the training sandbox")
        for position, (family, task, sft) in enumerate(projects):
            kind = "module_check_cpt"
            if sft:
                kind = "module_edit_retry" if position % 2 == 0 else "module_partial_retry"
            ids, metadata = _example(family, task, kind, position % 4 >= 2, tokenizer, resources)
            write(
                "sft_retry" if sft else "cpt_patch", task["source_dataset"], f"{kind}:{task['task_id']}", ids,
                instance=task["task_id"], template_id=task["template_id"], track=task["rl_track"],
                difficulty_tier=task["difficulty_tier"], generation=task["generation"],
                original_source=task["source_dataset"], source_kind="generated_multifile",
                source_date="2026-12-25", generated_on="2026-12-26", authoring=PROGRAMMATIC_TEMPLATE,
                tool_checked=True, recovery_kind=kind, **metadata,
            )

# SPDX-License-Identifier: Apache-2.0

"""Exercise the public contracts of previously demonstrated upstream repairs."""

from contextlib import closing
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path

from src import runtime_config as runtime
from src.rl_v3.envs import (
    EpisodeEnvSession, SharedRLToolResources, build_track_prompt_ids, render_user_prompt_for_task,
    system_prompt_for_task,
)
from src.rl_v3.objectives import score_rl_v3_episode
from src.rl_v3.rollout import task_turn_tokens
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE, REPLAY_LIMIT, TargetedReplay
from src.rl_v3.tasks import TIER_FILES
from src.sft_loss_mask import IM_END, encode_assistant_only_episode
from tools.phase2b_sources import format_tool_call_block
from tools.verified_rl_demos import _check_repair_files
from tools.verified_rl_repairs import _PROVENANCE, _eligible


# Each check follows the issue description and exercises both the fix and an
# existing behavior. Only the public smoke test runs before the first edit.
_CASES = {
    "int_to_roman": (
        "The formatter now checks the integer type before enforcing the range 1 through 3999.",
        """from solution import int_to_roman
for value, expected in [(True, TypeError), (False, TypeError), (-1.2, TypeError), (0, ValueError), (4001, ValueError)]:
    try:
        int_to_roman(value)
    except expected:
        pass
    else:
        raise AssertionError((value, expected))
assert int_to_roman(1) == 'I'
assert int_to_roman(3999) == 'MMMCMXCIX'
assert int_to_roman(49) == 'XLIX'""",
    ),
    "exponential_moving_average": (
        "A window of one now yields each reading unchanged, preserving the warm-up for larger windows.",
        """from solution import exponential_moving_average
xs = [1e308, -1e308, 1.5, 0.0]
assert list(exponential_moving_average(iter(xs), 1)) == xs
src = iter([2, 3, 4])
assert next(exponential_moving_average(src, 1)) == 2 and next(src) == 3
assert list(exponential_moving_average(iter([6, 12, 15, 18]), 2)) == [6, 9, 12, 16]
try:
    list(exponential_moving_average(iter([]), 0))
except ValueError:
    pass
else:
    raise AssertionError('window size')""",
    ),
    "ichunked": (
        "The iterator now handles zero and negative sizes before advancing the source.",
        """from solution import ichunked
src = iter([7, 8])
try:
    list(ichunked(src, -2))
except ValueError:
    pass
else:
    raise AssertionError('negative size')
assert next(src) == 7
assert list(ichunked(src, 0)) == [] and next(src) == 8
batches = list(ichunked(iter(range(5)), 2))
assert [list(batch) for batch in reversed(batches)] == [[4], [2, 3], [0, 1]]""",
    ),
    "chunk_ranges": (
        "The generator now rejects excessive overlap and skips empty spans before alignment.",
        """from solution import chunk_ranges
for overlap in (3, 4):
    try:
        list(chunk_ranges(0, 3, overlap_size=overlap))
    except ValueError:
        pass
    else:
        raise AssertionError(overlap)
assert list(chunk_ranges(7, 4, input_offset=2, align=True)) == [(2, 4), (4, 8), (8, 9)]
assert list(chunk_ranges(0, 4, input_offset=1, align=True)) == []
assert list(chunk_ranges(6, 4, overlap_size=2)) == [(0, 4), (2, 6)]""",
    ),
    "Bits_negative_index": (
        "Bits now normalizes negative indices and checks both bounds before reading the bit.",
        """from solution import Bits
b = Bits('010')
assert b[-3] is False and b[-2] is True
assert b[0:2].as_bin() == '01'
for k in (-4, 3):
    try:
        b[k]
    except IndexError:
        pass
    else:
        raise AssertionError(k)""",
    ),
    "fractional_rounding": (
        "Whole-number approximations now include any carry from the fractional part.",
        """from solution import fractional
assert fractional(0) == '0'
assert fractional(-3.99999999) == '-4'
assert fractional(0.99999999) == '1'
assert fractional(-1.25) == '-1 1/4'
assert fractional(0.5) == '1/2'""",
    ),
    "intcomma": (
        "For integer inputs with ndigits omitted, intcomma now preserves the sign and groups digits without float conversion.",
        """from solution import intcomma
x = -(10**336 + 51)
assert intcomma(x) == format(x, ',d')
assert intcomma(12345.625, ndigits=3) == '12,345.625'
assert intcomma(-17) == '-17'""",
    ),
    "seek_without_cache": (
        "With a zero-length cache, peek now puts the inspected value back on the source iterator.",
        """from solution import seekable
s = seekable(iter([False, None, 4]), maxlen=0)
assert bool(s) and s.peek() is False and s.peek() is False
assert list(s) == [False, None, 4]
assert s.peek('end') == 'end' and not s""",
    ),
    "combination_with_replacement_index": (
        "The rank calculation now uses pool positions so None is a valid element.",
        """from solution import combination_with_replacement_index
from itertools import combinations_with_replacement
pool = ('a', None, 'b')
rank = combination_with_replacement_index
for i, pair in enumerate(combinations_with_replacement(pool, 2)):
    assert rank(iter(pair), iter(pool)) == i
for pair in [('b', 'a'), ('a', 'missing')]:
    try:
        rank(pair, pool)
    except ValueError:
        pass
    else:
        raise AssertionError(pair)""",
    ),
    "MultiFileReader": (
        "The reader now handles zero and negative sizes separately and resets its file index on rewind.",
        """from solution import MultiFileReader
from io import BytesIO
r = MultiFileReader(BytesIO(b'ab'), BytesIO(b'cd'))
assert r.read(0) == b'' and r.read(3) == b'abc'
assert r.read(-2) == b'd' and r.read() == b''
r.seek(0)
assert r.read(2) == b'ab' and r.read() == b'cd'""",
    ),
    "split": (
        "The splitter now advances by a full delimiter and retains empty fields, including the final one.",
        """from solution import split
assert split('::a::::', '::') == ['', 'a', '', '']
assert split('aaaaa', 'aa') == ['', '', 'a']
assert split('a:b', '') == ['a:b']
assert split('') == [''] and split('a  b') == ['a', '', 'b']""",
    ),
    "binary_search": (
        "Both searches now keep a match while checking the left side for an earlier one.",
        """from solution import binary_search, binary_search_by_recursion
xs = [1, 1, 1, 2, 5, 5]
for search in (binary_search, binary_search_by_recursion):
    assert search(xs, 1) == 0 and search(xs, 5) == 4
    assert search(xs, 3) == -1 and search([], 0) == -1
    try:
        search([2, 1], 1)
    except ValueError:
        pass
    else:
        raise AssertionError('unsorted input')
assert binary_search_by_recursion(xs, 1, 1, 3) == 1
assert binary_search_by_recursion(xs, 1, 3, 4) == -1""",
    ),
    "Bits_zero_width": (
        "Bits now rejects negative lengths and clamps the width after a right shift to zero or more.",
        """from solution import Bits
b = Bits('0011')
assert (b >> 5).as_bin() == '' and (b >> 4).as_bin() == ''
assert (b >> 1).as_bin() == '001'
try:
    Bits(0, -3)
except ValueError:
    pass
else:
    raise AssertionError('negative length')""",
    ),
    "chunked_even": (
        "Balanced chunking now checks for negative and zero sizes before reading input.",
        """from solution import chunked_even
src = iter([9, 10])
try:
    list(chunked_even(src, -3))
except ValueError:
    pass
else:
    raise AssertionError('negative size')
assert next(src, None) == 9, 'negative size consumed input'
assert list(chunked_even(src, 0)) == [] and next(src) == 10
assert list(chunked_even(range(5), 4)) == [[0, 1, 2], [3, 4]]""",
    ),
    "trailing_zeroes": (
        "Counting trailing zeroes now uses exact integer division.",
        """from solution import trailing_zeroes
assert trailing_zeroes((10**400 + 3) * 1000) == 3
assert trailing_zeroes(0) == 1 and trailing_zeroes(-100) == -1
assert trailing_zeroes(7) == 0""",
    ),
    "peekable": (
        "For reverse slices with a nonnegative start and omitted stop, peekable now caches only through the start "
        "index and preserves the cursor.",
        """from solution import peekable
source = iter(range(9))
p = peekable(source)
assert p[4::-2] == [4, 2, 0]
assert next(source) == 5 and next(p) == 0
q = peekable(iter([1, 2, 3]))
assert q[-1] == 3 and q[::-1] == [3, 2, 1]""",
    ),
    "seek_after_end": (
        "Relative seeks now use the requested position even after a seek past the end.",
        """from solution import seekable
s = seekable(range(4))
s.seek(7)
s.relative_seek(-4)
assert list(s) == [3]
s.seek(0)
assert next(s) == 0
s.seek(2)
assert list(s) == [2, 3]""",
    ),
    "daterange": (
        "Calendar steps now clamp the day to the destination month before applying the day offset.",
        """from solution import daterange
from datetime import date
dates = list(daterange(date(2023, 3, 31), date(2023, 1, 28), (0, -1, 0), inclusive=True))
assert dates == [date(2023, 3, 31), date(2023, 2, 28), date(2023, 1, 28)]
start = date(2024, 1, 31)
assert list(daterange(start, date(2024, 3, 2), (0, 1, 1))) == [start, date(2024, 3, 1)]""",
    ),
    "classvar_forward": (
        "The annotation check now unwraps forward references before matching ClassVar prefixes.",
        """from solution import _is_class_var
from typing import ForwardRef, ClassVar
assert _is_class_var(ForwardRef('ClassVar[int]'))
assert _is_class_var('typing.ClassVar[str]') and _is_class_var(ClassVar[str])
assert not _is_class_var(ForwardRef('int')) and not _is_class_var(int)""",
    ),
    "tree_sort": (
        "Tree insertion now places equal keys in the right subtree, preserving duplicates.",
        """from solution import tree_sort
xs = [4, 3, 4, 3, 2, 4]
assert tree_sort(iter(xs)) == tuple(sorted(xs))
assert tree_sort(iter([])) == ()""",
    ),
    "make_linked_list": (
        "The constructor now materializes the iterable before the empty-input check.",
        """from solution import make_linked_list
for source in ([], iter([]), (v for v in [])):
    try:
        make_linked_list(source)
    except Exception as exc:
        assert type(exc) is Exception and str(exc) == 'The Elements List is empty'
    else:
        raise AssertionError('empty iterable')
assert list(make_linked_list(iter([1, 1, 3]))) == [1, 1, 3]""",
    ),
    "interpolation_search_by_recursion": (
        "Recursive search now checks for an empty interval before reading either endpoint.",
        """from solution import interpolation_search_by_recursion
search = interpolation_search_by_recursion
assert search([1, 4], 4, 2, 1) is None
assert search([8, 8], 7) is None and search([8], 8) == 0
assert search([2, 4, 8], 4) == 1""",
    ),
}

# These incomplete repairs leave either a public failure or a more subtle
# violation visible only to the additional checks above.
_PUBLIC_RETRIES = {"fractional_rounding", "split", "binary_search"}
_BOUNDARY_RETRIES = {
    "int_to_roman", "ichunked", "chunk_ranges", "Bits_negative_index",
    "MultiFileReader", "Bits_zero_width", "chunked_even",
}


@dataclass(frozen=True)
class _Plan:
    actions: tuple[tuple[str, dict, bool], ...]
    summary: str
    masked: tuple[int, ...]
    origin: str

    @property
    def turns(self) -> int:
        return len(self.actions) + 1


def _changes(before, after):
    old, new = before.splitlines(keepends=True), after.splitlines(keepends=True)
    ops = SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
    return old, new, [op for op in ops if op[0] != "equal"]


def _partial(name, starter, reference):
    """Apply one functional part of the upstream change, never a special case for a test input."""
    path = "solution.py"
    if name == "binary_search":
        return {**starter, path: reference[path]}  # The recursive implementation is still broken.
    old, new, changes = _changes(starter[path], reference[path])
    _, start, stop, first, last = changes[0]
    if name in {"int_to_roman", "ichunked", "chunked_even", "chunk_ranges"}:
        # Retain the second of two consecutive guards and omit the first.
        first = next(i for i in range(first + 1, last) if new[i].startswith("    if "))
    elif name == "Bits_negative_index":
        # Normalize the index but keep the old upper-bound-only check.
        stop = start
        last -= 1
    elif name == "fractional_rounding":
        # Detect integer results but leave the old formatting expression in place.
        stop -= 1
        last -= 1
    # For split, MultiFileReader and Bits_zero_width the first hunk stands alone.
    return {**starter, path: "".join(old[:start] + new[first:last] + old[stop:])}


def _edits(before, after):
    """Read each local hunk before replacing it, extending the anchor until it is unique."""
    for path, source in before.items():
        if source == after[path]:
            continue
        old, new, changes = _changes(source, after[path])
        start, stop, end = changes[0][1], changes[-1][2], changes[-1][4]
        while True:
            anchor = "".join(old[start:stop]).removesuffix("\n")
            replacement = "".join(new[start:end]).removesuffix("\n")
            if anchor.strip() and replacement.strip() and source.count(anchor) == 1:
                break
            if start == 0:
                raise ValueError(f"ambiguous repair in {path}")
            start -= 1
        if anchor == source.rstrip("\n") or source.replace(anchor, replacement, 1) != after[path]:
            raise ValueError(f"expected a local repair in {path}")
        yield "read_file", {"path": path, "start_line": max(1, start - 2), "end_line": min(len(old), stop + 3)}, False
        yield "edit_file", {"path": path, "old_text": anchor, "new_text": replacement}, False


def _plan(name, payload, *, retry):
    summary, checks = _CASES[name]
    code = f"import os, sys\nsys.path.insert(0, os.getcwd())\n{checks}\nprint('Boundary checks passed.')"
    actions = [("run_tests", {}, True)]
    origin = "initial_public_test"
    incomplete = None
    current, reference = payload["starter_files"], payload["reference_files"]
    # Keep distant changes in separate read/edit pairs even in the direct solution.
    if retry or name in {"Bits_zero_width", "MultiFileReader"}:
        partial = _partial(name, current, reference)
        actions.extend(_edits(current, partial))
        current = partial
    if retry:
        incomplete = len(actions) - 1
        actions.append(("run_tests", {}, name in _PUBLIC_RETRIES))
        origin = "partial_public_test"
        if name in _BOUNDARY_RETRIES:
            actions.append(("run_python", {"code": code}, True))
            origin = "partial_boundary_check"
    actions.extend(_edits(current, reference))
    actions.extend([("run_python", {"code": code}, False), ("run_tests", {}, False)])
    masked = tuple(i for i, (_, _, failed) in enumerate(actions) if failed or i == incomplete)
    return _Plan(tuple(actions), summary + " Boundary checks and public tests pass.", masked, origin)


def _examples(release: Path, base: TargetedReplay):
    demonstrated = {}
    for row in base.pools["sft_edit"]:
        kind = row.get("recovery_kind")
        if kind == "git_contract":
            raise ValueError("Git contract demonstrations are already present")
        if kind not in {"clean_repair", "git_first_fix"}:
            continue
        name = row["template_id"].partition(".repair.")[2]
        if name not in _CASES:
            continue
        instance = row["instance"]
        if (instance in demonstrated or row.get("sample_id") != f"recovery:{kind}:{instance}"
                or row.get("tool_checked") is not True or row.get("direct_answer") is not False
                or row.get("track") != "swe_workspace" or row.get("authoring") != PROGRAMMATIC_TEMPLATE):
            raise ValueError(f"invalid upstream repair demonstration {instance}")
        demonstrated[instance] = name, row
    tasks = {}
    for filename in TIER_FILES.values():
        with (release / "train" / filename).open() as stream:
            for line in stream:
                if "upstream_git_fix" not in line:
                    continue
                task = json.loads(line)
                if task["task_id"] not in demonstrated:
                    continue
                name, demo = demonstrated[task["task_id"]]
                if (name in tasks or not _eligible(task) or demo["template_id"] != task["template_id"]
                        or demo["source"] != task["source_dataset"] or task["license"] not in {"MIT", "BSD-3-Clause"}):
                    raise ValueError(f"invalid demonstrated upstream repair {name}")
                tasks[name] = task
    if tasks.keys() != _CASES.keys():
        raise ValueError(f"missing demonstrated upstream repairs: {sorted(_CASES.keys() - tasks.keys())}")
    for name in _CASES:
        task = tasks[name]
        payload = task["verifier_payload"]
        yield "sft_edit", "git_contract", task, _plan(name, payload, retry=False), None
        if name in _PUBLIC_RETRIES or name in _BOUNDARY_RETRIES:
            yield "sft_retry", "git_contract_retry", task, _plan(name, payload, retry=True), None


def _expected_failure(task, tool, feedback):
    boundary = tool == "run_python"
    script = "_turn_exec.py" if boundary else "smoke_check.py"
    # A shift past the end still constructs a negative width after the first fix.
    negative_width = boundary and task["template_id"].endswith(".repair.Bits_zero_width")
    error = "ValueError" if negative_width else "AssertionError"
    return (feedback.startswith("Traceback (most recent call last):")
            and f'File "/workspace/{script}"' in feedback and feedback.splitlines()[-1].partition(":")[0] == error)


def _example(task, plan, tokenizer, resources):
    limit = task_turn_tokens(task, REPLAY_LIMIT, "task-v2")
    messages = [
        {"role": "system", "content": system_prompt_for_task(task)},
        {"role": "user", "content": render_user_prompt_for_task(task)},
    ]
    masked = {}
    with closing(EpisodeEnvSession(task, resources)) as session:
        for index, (name, arguments, failed) in enumerate(plan.actions):
            action = format_tool_call_block(name, arguments)
            ids = tokenizer.encode(action, add_special_tokens=False)
            if len(ids) + 1 > limit:
                raise ValueError(f"overlong {name} on {task['task_id']}")
            result = session.step_turn(action, ids, is_final_allowed_turn=False)
            feedback = result.rollout_observation
            if (result.done or not result.is_tool_call or result.had_error != failed
                    or feedback != result.observation_text.strip()
                    or (failed and not _expected_failure(task, name, feedback))
                    or (not failed and name == "run_python" and feedback != "Boundary checks passed.")
                    or (not failed and name == "run_tests" and feedback != "Public smoke test passed.")):
                raise ValueError(f"unexpected {name} on {task['task_id']}: {feedback[:160]}")
            if index in plan.masked:
                masked[index] = ids
            messages.append({"role": "assistant", "content": action, "loss": index not in plan.masked})
            messages.append({"role": "tool", "content": feedback})

        final = tokenizer.encode(plan.summary, add_special_tokens=False)
        session.step_turn(plan.summary, final, is_final_allowed_turn=True)
        if (session.turns_used > runtime.RL_MAX_TURNS or session.protocol_errors
                or not session.public_pass_after_edit or score_rl_v3_episode(task, session) != 1.0):
            raise ValueError(f"Git contract repair failed for {task['task_id']}")
        _check_repair_files(session, task["verifier_payload"], None)
        messages.append({"role": "assistant", "content": plan.summary})

    episode = encode_assistant_only_episode(tokenizer, messages, max_tokens=REPLAY_LIMIT)
    prompt = build_track_prompt_ids(tokenizer, task)
    tokens, targets = episode.input_ids, episode.supervised_ranges
    end = tokenizer.convert_tokens_to_ids(IM_END)
    if (tokens[:len(prompt)] != tuple(prompt) or len(targets) + len(masked) != plan.turns
            or any(hi - lo > limit or tokens[hi - 1] != end for lo, hi in targets)):
        raise ValueError("incomplete Git contract trajectory or prompt mismatch")
    ends = [index for index, token in enumerate(tokens) if token == end]
    failures = []
    for index, action in masked.items():
        stop = ends[2 + 2 * index]  # System, user, then alternating assistant and tool turns.
        start = stop - len(action)
        if tokens[start:stop] != tuple(action) or any(episode.target_mask[start:stop + 1]):
            raise ValueError("failed or incomplete action received supervision")
        failures.append((start, stop))
    return tokens, dict(
        direct_answer=False, supervised_ranges=targets, turn_limit=limit, failure_origin=plan.origin,
        failure_ranges=failures, failure_tokens=[stop - start for start, stop in failures],
    )


def write_git_contract_demos(release: Path, base: TargetedReplay, tokenizer, write) -> None:
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("Git contract repairs require the training sandbox")
        for pool, kind, task, plan, _ in _examples(release, base):
            ids, metadata = _example(task, plan, tokenizer, resources)
            provenance = {key: task[key] for key in _PROVENANCE}
            write(
                pool, task["source_dataset"], f"{kind}:{task['task_id']}", ids, instance=task["task_id"],
                track=task["rl_track"], difficulty_tier=task["difficulty_tier"], generated_on="2026-12-27",
                authoring=PROGRAMMATIC_TEMPLATE, tool_checked=True, recovery_kind=kind, **provenance, **metadata,
            )

# SPDX-License-Identifier: Apache-2.0

"""Replay-only two-module projects with independent helper and caller defects."""

from contextlib import closing
from difflib import unified_diff
import json
from pathlib import Path
import re

from src.rl_v3.envs import SharedRLToolResources, build_track_prompt_ids
from src.rl_v3.rollout import task_turn_tokens
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE, REPLAY_LIMIT, TargetedReplay
from src.rl_v3.tasks import TIER_FILES
from src.sft_loss_mask import IM_END
from tools.phase2b_sources import format_tool_call_block
from tools.verified_rl_demos import _demonstration


SOURCE = "atsa/replay-module-transfer-20261226"
SOURCE_DATE = "2026-12-26"
_CHECK_RESULT = "Boundary checks passed."
_SUMMARIES = {
    "coverage": "I fixed interval clipping and merged overlaps before counting minutes.",
    "ledger": "I corrected the signed conversion and accumulated every posting per account.",
    "labels": "I normalized the labels and kept the first occurrence of each nonempty label.",
    "fields": "I escaped both special characters and preserved field order and empty fields.",
}


def _project(family, index, *, params, tier, prompt, reference, helper_bugs, caller_bugs, public, hidden, boundary):
    # Cross three different helper defects with three different caller defects.
    # Each diagonal contains all three defects on both sides of the interface.
    diagonal, helper_index = divmod(index, 3)
    caller_index = (diagonal + helper_index) % 3
    starter = {}
    for path, code in reference.items():
        good, bad = caller_bugs[caller_index] if path == "solution.py" else helper_bugs[helper_index]
        if good == bad or code.count(good) != 1:
            raise ValueError(f"ambiguous defect in {family}/{path}")
        starter[path] = code.replace(good, bad, 1)
    source_id = f"{family}:{index}"
    return {
        "task_id": f"{SOURCE}:{source_id}", "source_id": source_id, "source_dataset": SOURCE,
        "source_kind": "replay_module_transfer", "source_date": SOURCE_DATE, "split": "train",
        "template_id": f"swe_workspace.{family}", "generation": {"index": index, **params},
        "rl_track": "swe_workspace", "difficulty_tier": tier, "agentic_family": "bugfix_repair",
        "verifier_type": "code_test", "prompt": prompt, "ground_truth": _CHECK_RESULT,
        "verifier_payload": {
            "starter_files": starter, "reference_files": reference,
            "public_test_code": public, "test_code": hidden,
            "boundary_check": (
                "import os, sys\nsys.path.insert(0, os.getcwd())\nfrom solution import total\n"
                f"{boundary}\nprint({_CHECK_RESULT!r})"
            ),
        },
    }


def _coverage(index):
    lower = 3 * index - 8
    upper = lower + 18 + index
    left, right = f"max(start, {lower})", f"min(stop, {upper})"
    return _project(
        "coverage", index, params=dict(lower=lower, upper=upper), tier=3,
        prompt=(
            f"Repair the uptime report for the half-open window [{lower}, {upper}). "
            f"bounds.clip(start, stop) must return ({left}, {right}), even if the result is empty. "
            "solution.total(rows) takes unsorted integer (start, stop) minute pairs. Return the length "
            "of the union after clipping. Ignore empty or reversed spans and count overlaps only once."
        ),
        reference={
            "bounds.py": f"def clip(start, stop):\n    return {left}, {right}\n",
            "solution.py": f"""from bounds import clip

def total(rows):
    spans = [clip(start, stop) for start, stop in rows]
    covered = 0
    right = {lower}
    for start, stop in sorted(spans):
        if stop > max(start, right):
            covered += stop - max(start, right)
            right = stop
    return covered
""",
        },
        helper_bugs=[(left, f"min(start, {lower})"), (right, f"max(stop, {upper})"), (right, "stop")],
        caller_bugs=[
            ("sorted(spans)", "spans"),
            ("covered += stop - max(start, right)", "covered += stop - start"),
            ("right = stop", "right = start"),
        ],
        public=f"""from bounds import clip
lo, hi = {lower}, {upper}
assert clip(lo-1, hi+2) == (lo, hi), 'clip must enforce both window bounds'
minutes = total([(hi-3, hi+2), (lo-1, lo+5), (lo+3, lo+7), (lo+3, lo+7)])
assert minutes == 10, f'expected 10 unique minutes, got {{minutes}}'""",
        hidden=f"""from bounds import clip
lo, hi = {lower}, {upper}
assert clip(hi+3, hi+5) == (hi+3, hi)
assert clip(lo-6, lo-2) == (lo, lo-2)
assert total([]) == 0
assert total([(hi, hi+10), (lo-10, lo), (hi-1, lo), (lo, lo)]) == 0
assert total([(lo+8, hi-2), (lo+4, lo+5), (lo+2, lo+9)]) == hi-lo-4""",
        boundary=f"""from bounds import clip
a, b = {lower}, {upper}
assert clip(a-7, a+1) == (a, a+1)
assert total([(b-1, b+4), (a, a+4), (a+2, a+5)]) == 6""",
    )


def _ledger(index):
    credit, debit = 2 + index % 3, 5 + index // 3
    factor = f"({credit} if change >= 0 else {debit})"
    return _project(
        "ledger", index, params=dict(credit=credit, debit=debit), tier=2,
        prompt=(
            f"Repair a points ledger. ledger.post(change) multiplies a signed integer by {credit} "
            f"for credits (zero or positive) and by {debit} for debits (negative), preserving the sign. "
            "solution.total(rows) takes a list of (account string, change) pairs. Return a dictionary "
            "of summed postings per exact account name. Count repeated rows and keep zero balances."
        ),
        reference={
            "ledger.py": f"def post(change):\n    return change * {factor}\n",
            "solution.py": """from ledger import post

def total(rows):
    balances = {}
    for name, change in rows:
        balances[name] = balances.get(name, 0) + post(change)
    return balances
""",
        },
        helper_bugs=[
            (factor, f"({debit} if change >= 0 else {credit})"),
            ("change *", "abs(change) *"),
            (factor, str(credit)),
        ],
        caller_bugs=[
            ("balances.get(name, 0) + post(change)", "post(change)"),
            ("post(change)", "change"),
            ("in rows:", "in dict.fromkeys(rows):"),
        ],
        public=f"""from ledger import post
assert post(-1) == {-debit}, 'wrong debit conversion'
points = total([('Ada', 2), ('Jo', -1), ('Ada', 2), ('Li', 0)])
assert points == {{'Ada': {4*credit}, 'Jo': {-debit}, 'Li': 0}}, points""",
        hidden=f"""from ledger import post
assert post(0) == 0 and post(7) == {7*credit} and post(-4) == {-4*debit}
assert total([]) == {{}}
assert total([('R', {debit}), ('r', -2), ('R', {-credit})]) == {{'R': 0, 'r': {-2*debit}}}
assert total([('', 1), ('', 1), ('', -3)]) == {{'': {2*credit - 3*debit}}}""",
        boundary=f"""from ledger import post
assert post(-2) == {-2*debit} and post(1) == {credit}
assert total([('west', 0), ('east', -1), ('east', 1), ('east', -1)]) == {{'west': 0, 'east': {credit-2*debit}}}""",
    )


def _labels(index):
    marker = "#@$%&*!+~"[index]
    prefix = f"removeprefix({marker!r})"
    return _project(
        "labels", index, params=dict(marker=marker), tier=2,
        prompt=(
            "Repair tag indexing. labels.clean(text) must strip surrounding whitespace, remove "
            f"one leading {marker!r} if present, strip again, then apply Unicode casefold. "
            "solution.total(rows) takes a list of strings and returns a list of unique cleaned labels "
            "in order of first appearance. Discard labels that become empty."
        ),
        reference={
            "labels.py": f"def clean(text):\n    return text.strip().{prefix}.strip().casefold()\n",
            "solution.py": """from labels import clean

def total(rows):
    labels = [clean(text) for text in rows]
    return list(dict.fromkeys(label for label in labels if label))
""",
        },
        helper_bugs=[
            (prefix, f"lstrip({marker!r})"),
            ("casefold()", "lower()"),
            ("text.strip()", "text"),
        ],
        caller_bugs=[
            ("list(dict.fromkeys", "sorted(dict.fromkeys"),
            ("labels if label", "labels"),
            ("dict.fromkeys(label for label in labels if label)", "label for label in labels if label"),
        ],
        public=f"""from labels import clean
assert clean('  {marker}{marker}Straße ') == '{marker}strasse', 'check prefix and case folding'
tags = total([' Zed ', '{marker}Alpha', 'zed', ' ', '{marker}'])
assert tags == ['zed', 'alpha'], tags""",
        hidden=f"""from labels import clean
assert clean('{marker}  A{marker}B  ') == 'a{marker}b'
assert clean(' {marker}  ') == ''
assert total([]) == []
assert total(['{marker}Straße', 'STRASSE', '', '{marker}{marker}m', 'M', '{marker} m']) == ['strasse', '{marker}m', 'm']""",
        boundary=f"""from labels import clean
assert clean('  {marker}  News ') == 'news'
assert clean('{marker}{marker}Maß') == '{marker}mass'
assert total(['{marker}', 'B', '{marker}b', 'A', 'b']) == ['b', 'a']""",
    )


def _fields(index):
    separator = "|;,:/#!~^"[index]
    escaped = "\\" + separator
    double = r".replace('\\', '\\\\')"
    protect = f".replace({separator!r}, {escaped!r})"
    return _project(
        "fields", index, params=dict(separator=separator), tier=2,
        prompt=(
            f"Repair an export format with separator {separator!r}. fields.escape(text) must prefix "
            "each original backslash and each embedded separator with a single backslash. "
            "solution.total(rows) joins the escaped strings with the raw separator. Preserve order, "
            "duplicates and empty fields, including trailing ones. An empty list produces an empty string."
        ),
        reference={
            "fields.py": f"def escape(text):\n    return text{double}{protect}\n",
            "solution.py": f"""from fields import escape

def total(rows):
    return {separator!r}.join(escape(text) for text in rows)
""",
        },
        helper_bugs=[
            (double + protect, protect + double),
            (double, ""),
            (protect, ""),
        ],
        caller_bugs=[
            ("in rows)", "in rows if text)"),
            ("escape(text) for text in rows", "rows"),
            ("in rows)", "in sorted(rows))"),
        ],
        public=f"""from fields import escape
sep, slash = {separator!r}, chr(92)
assert escape(slash + sep) == slash*3 + sep, 'check escape order'
line = total(['Z', '', sep, 'Z', ''])
assert line == 'Z' + sep*2 + slash + sep*2 + 'Z' + sep, line""",
        hidden=f"""from fields import escape
sep, slash = {separator!r}, chr(92)
assert escape('') == '' and escape(sep*2) == (slash + sep)*2
assert total([]) == '' and total(['', '', '']) == sep*2
assert total([slash, sep, 'a b', slash*2]) == slash*2 + sep + slash + sep*2 + 'a b' + sep + slash*4""",
        boundary=f"""from fields import escape
sep, slash = {separator!r}, chr(92)
assert escape('x' + sep + slash) == 'x' + slash + sep + slash*2
assert total(['', sep, '']) == sep + slash + sep*2""",
    )


def _examples():
    for build in (_coverage, _ledger, _labels, _fields):
        for index in range(9):
            if index < 4:
                yield "sft_edit", "module_transfer_clean", build(index)
            elif index < 6:
                yield "sft_retry", "module_transfer_retry", build(index)
            else:
                yield "cpt_patch", "module_transfer_cpt", build(index)


def _check_sources(release, base, examples):
    tasks = [task for _, _, task in examples]
    ids = {task["task_id"] for task in tasks}
    prompts = {task["prompt"] for task in tasks}
    templates = {task["template_id"] for task in tasks}
    if len(tasks) != len(ids) or len(tasks) != len(prompts):
        raise ValueError("duplicate module transfer problem")
    for rows in base.pools.values():
        if any(row.get("instance") in ids or row.get("source") == SOURCE or row.get("template_id") in templates
               for row in rows):
            raise ValueError("module transfer demonstrations are already present")
    for name in TIER_FILES.values():
        with (release / "train" / name).open() as stream:
            for row in map(json.loads, stream):
                if row["task_id"] in ids or row["prompt"] in prompts or row["template_id"] in templates:
                    raise ValueError("module transfer overlaps the training release")


def _repair_actions(payload, *, retry, start_with_solution):
    yield "run_tests", {}, True
    starter, reference = payload["starter_files"], payload["reference_files"]
    paths = sorted(starter, key=lambda path: path == "solution.py", reverse=start_with_solution)
    for position, path in enumerate(paths):
        yield "read_file", {"path": path}, False
        lines = zip(starter[path].splitlines(), reference[path].splitlines(), strict=True)
        (old, new), = [(old, new) for old, new in lines if old != new]
        if starter[path].count(old) != 1:
            raise ValueError(f"ambiguous repair in {path}")
        yield "edit_file", {"path": path, "old_text": old, "new_text": new}, False
        if retry and position == 0:
            yield "run_tests", {}, True


def _patch(payload):
    lines = []
    for path, before in payload["starter_files"].items():
        lines.extend(unified_diff(
            before.splitlines(keepends=True), payload["reference_files"][path].splitlines(keepends=True),
            fromfile=f"a/{path}", tofile=f"b/{path}",
        ))
    return "".join(lines)


def _example(kind, task, tokenizer, resources):
    payload = task["verifier_payload"]
    check = payload["boundary_check"]
    retry = kind == "module_transfer_retry"
    patch = None
    if kind == "module_transfer_cpt":
        patch = _patch(payload)
        actions = [("apply_patch", {"patch": patch}, False)]
    else:
        solution_first = task["generation"]["index"] % 2 == 1
        actions = list(_repair_actions(payload, retry=retry, start_with_solution=solution_first))
    actions.extend([("run_python", {"code": check}, False), ("run_tests", {}, False)])
    family = task["template_id"].partition(".")[2]
    final = _SUMMARIES[family] + " Boundary checks and public tests pass."
    row = {"task_id": task["task_id"], "direct_answer": False, "answer": final}
    # This runs EpisodeEnvSession, checks the tool outcomes and terminal reward,
    # and compares every file (including smoke_check.py) byte for byte.
    episode = _demonstration(task, row, tokenizer, resources, actions=actions)
    limit = task_turn_tokens(task, REPLAY_LIMIT)
    ids = episode.input_ids
    targets = episode.supervised_ranges
    end = tokenizer.convert_tokens_to_ids(IM_END)
    prompt = build_track_prompt_ids(tokenizer, task)
    failed_turns = [i for i, (_, _, failed) in enumerate(actions) if failed]
    if (ids[:len(prompt)] != tuple(prompt) or len(targets) != len(actions) + 1 - len(failed_turns)
            or any(hi - lo > limit or ids[hi - 1] != end for lo, hi in targets)):
        raise ValueError("incomplete module transfer episode or prompt mismatch")

    if patch is not None:
        document = f"{task['prompt']}\n\n```diff\n{patch}```\n\n```python\n{check}\n```\n\n{final}"
        tokens = tokenizer.encode(document, add_special_tokens=False)
        if len(tokens) + 1 > REPLAY_LIMIT or tokenizer.eos_token_id in tokens:
            raise ValueError("expected one complete module transfer document")
        return tokens + [tokenizer.eos_token_id], {}

    test_call = tuple(tokenizer.encode(format_tool_call_block("run_tests", {}), add_special_tokens=False))
    ends = [index for index, token in enumerate(ids) if token == end]
    failures = []
    for turn in failed_turns:
        # The system and user turns precede the action/observation pairs.
        stop, feedback_end = ends[2 + 2 * turn:4 + 2 * turn]
        start = stop - len(test_call)
        feedback = tokenizer.decode(ids[stop + 1:feedback_end], skip_special_tokens=False)
        if (ids[start:stop] != test_call or any(episode.target_mask[start:stop + 1])
                or "AssertionError" not in feedback
                or set(re.findall(r'File "([^"]+)"', feedback)) != {"/workspace/smoke_check.py"}):
            raise ValueError("invalid public test failure or mask")
        failures.append((start, stop))
    metadata = dict(
        direct_answer=False, supervised_ranges=targets, turn_limit=limit,
        failure_origin="partial_public_test" if retry else "initial_public_test",
        failure_ranges=failures, failure_tokens=[len(test_call)] * len(failures),
    )
    return ids, metadata


def write_module_transfer_demos(release: Path, base: TargetedReplay, tokenizer, write) -> None:
    """Verify replay-only module repairs through the same tools and grader as training."""
    examples = list(_examples())
    _check_sources(release, base, examples)
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("module transfer replay requires the training sandbox")
        for pool, kind, task in examples:
            ids, metadata = _example(kind, task, tokenizer, resources)
            write(
                pool, SOURCE, f"{kind}:{task['task_id']}", ids, instance=task["task_id"],
                template_id=task["template_id"], track=task["rl_track"], difficulty_tier=task["difficulty_tier"],
                generation=task["generation"], original_source=SOURCE, source_kind=task["source_kind"],
                source_date=SOURCE_DATE, generated_on=SOURCE_DATE, authoring=PROGRAMMATIC_TEMPLATE,
                tool_checked=True, recovery_kind=kind, **metadata,
            )

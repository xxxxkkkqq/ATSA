# SPDX-License-Identifier: Apache-2.0

"""Executable two-module repair examples from the December training split."""

from contextlib import closing
from difflib import unified_diff
import json
from pathlib import Path

from src.rl_v3.envs import SharedRLToolResources
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import REPLAY_LIMIT
from src.rl_v3.tasks import TIER_FILES, load_admitted_manifest
from tools.build_verified_rl_tasks import generated_task
from tools.verified_rl_demos import _demonstration


_SEED = 20261225
_MODULES = ("rates.py", "solution.py")
_SUMMARIES = {
    "shipping": "I fixed the inclusive free-shipping threshold and excluded nonpositive amounts.",
    "quota": "I corrected the upper bound and preserved duplicate requests.",
    "orders": "I applied the rebate at the inclusive threshold and restored the last order line.",
    "ranking": "I made the eligibility threshold inclusive and restored alphabetical order.",
}


def _select(release: Path):
    manifest = load_admitted_manifest(release)
    if manifest.get("settings", {}).get("seed") != _SEED:
        raise ValueError("expected the December 25 verified release")
    families = {f"swe_workspace.{name}": name for name in _SUMMARIES}
    with (release / "eval.jsonl").open() as stream:
        if any(row["template_id"] in families for row in map(json.loads, stream)):
            raise ValueError("multifile training template occurs in evaluation")
    selected = {name: {} for name in _SUMMARIES}
    for tier in (2, 3):
        with (release / "train" / TIER_FILES[tier]).open() as stream:
            for task in map(json.loads, stream):
                family = families.get(task["template_id"])
                if family is None:
                    continue
                index = task.get("generation", {}).get("index")
                if type(index) is not int or index < 0 or task != generated_task(
                    "train", "swe_workspace", family, index, _SEED,
                ):
                    raise ValueError("invalid multifile training provenance")
                selected[family].setdefault(task["prompt"], task)
    # Use distinct inputs for imitation and patch reading. Leave the rest RL-only.
    for family, problems in selected.items():
        if len(problems) <= 12:
            raise ValueError(f"insufficient distinct problems for {family}")
        rows = sorted(problems.values(), key=lambda row: row["generation"]["index"])
        for position, task in enumerate(rows[:12]):
            yield family, task, position < 8


def _edits(payload):
    for path in _MODULES:
        before = payload["starter_files"][path]
        after = payload["reference_files"][path]
        old = before.splitlines()[-1].strip()
        new = after.splitlines()[-1].strip()
        if old == new or before.count(old) != 1 or before.replace(old, new, 1) != after:
            raise ValueError(f"expected a single return-expression change in {path}")
        yield {"path": path, "old_text": old, "new_text": new}


def _patch(payload):
    diffs = []
    for path in _MODULES:
        diffs.extend(unified_diff(
            payload["starter_files"][path].splitlines(keepends=True),
            payload["reference_files"][path].splitlines(keepends=True),
            fromfile=f"a/{path}", tofile=f"b/{path}",
        ))
    return "".join(diffs)


def write_multifile_demos(release: Path, tokenizer, write) -> None:
    """Verify both edits and whole patches with public tests and the isolated final grader."""
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("multifile replay requires the training sandbox")
        for family, task, is_sft in _select(release):
            payload = task["verifier_payload"]
            actions = [
                ("read_file", {"path": "solution.py"}, False),
                ("run_tests", {}, True),
                ("read_file", {"path": "rates.py"}, False),
            ]
            if is_sft:
                actions.extend(("edit_file", edit, False) for edit in _edits(payload))
            else:
                patch = _patch(payload)
                actions.append(("apply_patch", {"patch": patch}, False))
            actions.append(("run_tests", {}, False))
            row = {
                "task_id": task["task_id"], "direct_answer": False,
                "answer": _SUMMARIES[family] + " The public tests pass.",
            }
            episode = _demonstration(task, row, tokenizer, resources, actions=actions)
            metadata = {
                "instance": task["task_id"], "template_id": task["template_id"],
                "generated_on": "2026-12-25", "generation": task["generation"],
                "authoring": "verified_programmatic_template", "tool_checked": True,
            }
            if is_sft:
                pool = "sft_edit"
                ids = episode.input_ids
                metadata.update(direct_answer=False, supervised_ranges=episode.supervised_ranges)
            else:
                pool = "cpt_patch"
                ids = tokenizer.encode(patch, add_special_tokens=False) + [tokenizer.eos_token_id]
                if len(ids) > REPLAY_LIMIT:
                    raise ValueError("multifile patch exceeds replay limit")
            write(pool, task["source_dataset"], task["task_id"], ids, **metadata)

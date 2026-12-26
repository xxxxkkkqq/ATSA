# SPDX-License-Identifier: Apache-2.0

"""Read-first workspace repairs and independently applicable upstream patch documents."""

from contextlib import closing
from datetime import date, datetime, timezone
from difflib import SequenceMatcher, unified_diff
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from src import runtime_config as runtime
from src.rl_v3.envs import SharedRLToolResources
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE, REPLAY_LIMIT, TargetedReplay
from src.rl_v3.tasks import TIER_FILES, load_admitted_manifest
from src.rl_v3.workspace_tasks import valid_modules
from src.sft_loss_mask import audit_chatml_loss_mask
from tools.verified_rl_demos import _demonstration


_GENERATED_ON = "2026-12-26"
_DATES = ("source_date", "source_author_date", "source_mainline_date")
_PROVENANCE = (
    "template_id", "source_kind", "source_id", "source_commit", "source_parent", "source_url",
    "source_mainline_commit", "source_mainline_url", "source_paths", "license", "license_url",
    "h2_eligible", *_DATES,
)


def _eligible(task: dict) -> bool:
    if (task.get("split") != "train" or task.get("source_kind") != "upstream_git_fix"
            or task.get("rl_track") != "swe_workspace" or task.get("h2_eligible") is not True
            or not task.get("license_text") or not all(task.get(key) for key in _PROVENANCE)):
        return False
    source = task.get("source_dataset", "")
    repo = source.removeprefix("github.com/")
    commit = task["source_commit"]
    mainline = task["source_mainline_commit"]
    if (not re.fullmatch(r"github\.com/[\w.-]+/[\w.-]+", source)
            or not all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (commit, task["source_parent"], mainline))
            or task.get("task_id") != f"git_fix_{repo.replace('/', '_')}_{commit[:12]}"
            or not task["template_id"].startswith(f"{repo}.repair.")
            or task["source_id"] != commit or task["source_url"] != f"https://{source}/commit/{commit}"
            or task["source_mainline_url"] != f"https://{source}/commit/{mainline}"
            or not task["license_url"].startswith(f"https://{source}/blob/{commit}/")):
        return False
    cutoff = min(date.today(), date.fromisoformat(_GENERATED_ON))
    for key in _DATES:
        try:
            stamp = datetime.fromisoformat(task[key])
        except (TypeError, ValueError):
            return False
        if not stamp.tzinfo or not date(2026, 7, 1) <= stamp.astimezone(timezone.utc).date() <= cutoff:
            return False
    return True


def _training_rows(release: Path, base: TargetedReplay):
    load_admitted_manifest(release)
    covered = {
        row["instance"] for row in base.pools["sft_edit"]
        if row.get("recovery_kind") in ("clean_repair", "git_first_fix")
    }
    for filename in TIER_FILES.values():
        with (release / "train" / filename).open() as stream:
            for task in map(json.loads, stream):
                if task["task_id"] not in covered and _eligible(task):
                    yield task


def _repair(payload: dict):
    starter, fixed = payload["starter_files"], payload["reference_files"]
    if not valid_modules(starter) or not valid_modules(fixed) or starter.keys() != fixed.keys():
        raise ValueError("expected corresponding starter and fixed workspace modules")
    paths = [name for name in starter if starter[name] != fixed[name]]
    if not paths:
        raise ValueError("empty upstream repair")

    reads, diffs = [], []
    edit = None
    for path in paths:
        before = starter[path].splitlines(keepends=True)
        after = fixed[path].splitlines(keepends=True)
        ops = SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
        if not any(tag == "equal" and "".join(before[i:j]).strip() for tag, i, j, _, _ in ops):
            raise ValueError(f"whole-file replacement in {path}")
        changes = [op for op in ops if op[0] != "equal"]
        reads.append({
            "path": path, "start_line": max(1, changes[0][1] - 3),
            "end_line": min(len(before), changes[-1][2] + 4),
        })
        diffs.extend(unified_diff(before, after, fromfile=f"a/{path}", tofile=f"b/{path}", n=2))

        # For one contiguous change prefer a literal edit. Anchor an insertion on its preceding line.
        if len(paths) == 1 and len(changes) == 1:
            tag, i, j, k, end = changes[0]
            if tag == "insert" and i:
                i -= 1
                k -= 1
            old = "".join(before[i:j]).removesuffix("\n")
            new = "".join(after[k:end]).removesuffix("\n")
            if (old and old != starter[path].removesuffix("\n") and starter[path].count(old) == 1
                    and starter[path].replace(old, new, 1) == fixed[path]):
                edit = {"path": path, "old_text": old, "new_text": new}

    patch = "".join(diffs)
    actions = [("read_file", read, False) for read in reads]
    actions.append(("edit_file", edit, False) if edit else ("apply_patch", {"patch": patch}, False))
    actions.append(("run_tests", {}, False))
    return actions, patch


def _patch_document(payload: dict, patch: str, tokenizer) -> list[int]:
    """Round-trip the document and apply it with a parser independent of the RL tool."""
    ids = tokenizer.encode(patch, add_special_tokens=False)
    if (len(ids) >= REPLAY_LIMIT or tokenizer.eos_token_id in ids
            or tokenizer.decode(ids, skip_special_tokens=False) != patch):
        raise ValueError("expected a complete lossless patch document")
    with TemporaryDirectory(dir=runtime.SHM_TMP_ROOT) as tmp:
        root = Path(tmp)
        for name, body in payload["starter_files"].items():
            (root / name).write_bytes(body.encode())
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1"], cwd=root,
            input=patch.encode(), capture_output=True, check=True, timeout=5,
        )
        for name, target in payload["reference_files"].items():
            if (root / name).read_bytes() != target.encode():
                raise ValueError(f"upstream patch mismatched {name}")
    return ids + [tokenizer.eos_token_id]


def write_repair_demos(release: Path, base: TargetedReplay, tokenizer, write) -> None:
    """Pair one verified first attempt with a standalone diff for each uncovered H2 repair."""
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("upstream repairs require the training sandbox")
        for task in _training_rows(release, base):
            instance = task["task_id"]
            payload = task["verifier_payload"]
            actions, patch = _repair(payload)
            patch_ids = _patch_document(payload, patch, tokenizer)
            paths = ", ".join(args["path"] for name, args, _ in actions if name == "read_file")
            row = {"task_id": instance, "direct_answer": False, "answer": f"Updated {paths}. The public tests pass."}
            episode = _demonstration(task, row, tokenizer, resources, actions=actions)
            if not audit_chatml_loss_mask(tokenizer, episode.input_ids, episode.target_mask)["ok"]:
                raise ValueError(f"invalid assistant supervision for {instance}")
            text = tokenizer.decode(episode.input_ids, skip_special_tokens=False)
            if len(episode.supervised_ranges) != len(actions) + 1:
                raise ValueError(f"incomplete repair supervision for {instance}")
            for _, read, _ in actions[:-2]:
                lines = payload["starter_files"][read["path"]].splitlines()
                window = range(read["start_line"], read["end_line"] + 1)
                excerpt = "\n".join(f"{line:4d}: {lines[line - 1]}" for line in window).rstrip()
                if excerpt not in text:
                    raise ValueError(f"incomplete repair context for {instance}")

            source = task["source_dataset"]
            metadata = {key: task[key] for key in _PROVENANCE}
            metadata.update(
                instance=instance, track=task["rl_track"], generated_on=_GENERATED_ON,
                authoring=PROGRAMMATIC_TEMPLATE, tool_checked=True,
            )
            write(
                "sft_edit", source, f"recovery:git_first_fix:{instance}", episode.input_ids,
                recovery_kind="git_first_fix", supervised_ranges=episode.supervised_ranges,
                direct_answer=False, **metadata,
            )
            write(
                "cpt_patch", source, f"recovery:git_patch:{instance}", patch_ids,
                recovery_kind="git_patch", **metadata,
            )

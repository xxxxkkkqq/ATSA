# SPDX-License-Identifier: Apache-2.0

"""Verify admission and supervised boundaries for the tool-recovery extension."""

import json

import pytest

from src.rl_v3.tasks import load_admitted_manifest
from tests import test_verified_rl_exact_extension as exact
from tests.test_rl_v3_curriculum import _release, _task
from tests.test_verified_rl_recovery import _Tokenizer
from tests.test_verified_rl_repairs import _task as _repair
from tools import prepare_targeted_replay as prepare
from tools.build_verified_rl import _statistics


FLAG = "--tool-recovery"
harness_release = exact.release


@pytest.mark.parametrize("options", [
    (),
    ("--extend-dir", "base", "--seed", "20261225"),
    ("--extend-dir", "base", "--checked-calculations"),
    ("--extend-dir", "base", "--exact-tools-and-repairs"),
])
def test_cli_requires_exclusive_stage_extension_and_pinned_seed(tmp_path, monkeypatch, options):
    with pytest.raises(SystemExit) as error:
        exact._run(monkeypatch, tmp_path / "invalid", FLAG, *options)
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_cli_rejects_missing_calculation_stage_atomically(harness_release, tmp_path, monkeypatch):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="checked calculation replay release"):
        exact._run(monkeypatch, output, FLAG, "--extend-dir", str(harness_release))
    assert not list(tmp_path.glob("invalid*"))


def _project(index):
    task = _repair()
    sha = f"{index:02x}" * 20
    for field in ("source_commit", "source_id", "source_url", "license_url", "source_mainline_commit",
                  "source_mainline_url", "task_id"):
        task[field] = task[field].replace("a" * 40, sha).replace("a" * 12, sha[:12])
    task["template_id"] += str(index)
    task["difficulty_tier"] = index % 4 + 1
    return task


def _manifest(path, rows):
    _release(path, rows)
    manifest = json.loads((path / "manifest.json").read_bytes())
    evaluation = list(map(json.loads, (path / "eval.jsonl").read_bytes().splitlines()))
    manifest.update(settings={"seed": 20261225}, train=_statistics(rows), eval=_statistics(evaluation))
    return manifest


@pytest.mark.parametrize("change", [
    "replace_old", "reorder_old", "drop_new", "extra_new", "non_git", "wrong_date",
    "wrong_track", "changed_template_count", "changed_total", "changed_settings", "changed_base",
])
def test_extension_verifies_training_content_even_with_updated_file_manifest(tmp_path, change):
    previous = tmp_path / "base"
    old = [_project(i) for i in range(58)] + [_task("arithmetic")]
    base = _manifest(previous, old)
    (previous / "manifest.json").write_text(json.dumps(base))
    current = tmp_path / "current"
    new = [_project(i) for i in range(58, 80)]
    extension = dict(base=previous.name, base_files=base["files"], added=_statistics(new))
    original = _manifest(current, old + new)
    original["extension"] = extension
    (current / "manifest.json").write_text(json.dumps(original))
    prepare._require_project_extension(current, previous)

    if change == "replace_old":
        old[0]["prompt"] += " Additional condition."
    elif change == "reorder_old":
        old[0], old[4] = old[4], old[0]
    elif change == "drop_new":
        new.pop()
    elif change == "extra_new":
        new.append(_project(80))
    elif change == "non_git":
        new[0]["source_kind"] = "arithmetic_v2"
    elif change == "wrong_date":
        new[-1]["source_date"] = "2026-06-01T00:00:00Z"
    elif change == "wrong_track":
        new[1]["rl_track"] = "code_algo"
    elif change == "changed_template_count":
        extension["added"]["by_template"][new[1]["template_id"]] += 1
    elif change == "changed_total":
        original["train"]["rows"] += 1
    elif change == "changed_settings":
        original["settings"]["seed"] += 1
    elif change == "changed_base":
        extension["base_files"]["eval.jsonl"]["rows"] += 1
    # Refresh the child release's checksums, so these test lineage beyond file integrity.
    _release(current, old + new)
    original["files"] = json.loads((current / "manifest.json").read_bytes())["files"]
    (current / "manifest.json").write_text(json.dumps(original))
    load_admitted_manifest(current)
    with pytest.raises(ValueError, match="project extension|22-project"):
        prepare._require_project_extension(current, previous)


@pytest.mark.parametrize("kind,turns,failed,reason", [
    ("python_retry", 3, 0, "python_exception"),
    ("module_edit_retry", 9, 1, "edit_no_match"),
    ("module_partial_retry", 8, 2, "partial_public_test"),
])
def test_admission_excludes_failed_action_and_closing_token(kind, turns, failed, reason):
    tok = _Tokenizer()
    ids = tok.encode("<|im_start|>system\nsystem<|im_end|>\n<|im_start|>user\nquestion<|im_end|>\n")
    ranges = []
    for i in range(turns):
        ids.extend(tok.encode("<|im_start|>assistant\n"))
        start = len(ids)
        ids.extend(tok.encode(f"action {i}<|im_end|>"))
        ranges.append([start, len(ids)])
        ids.extend(tok.encode("\n"))
        if i + 1 < turns:
            ids.extend(tok.encode("<|im_start|>tool\nfeedback<|im_end|>\n"))
    lo, hi = ranges[failed]
    kept = ranges[:failed] + ranges[failed + 1:]
    row = dict(recovery_kind=kind, direct_answer=False, turn_limit=1024, supervised_ranges=kept,
               failure_origin=reason, failure_ranges=[[lo, hi - 1]], failure_tokens=[hi - lo - 1], instance="test")
    prepare._check_tool_targets(tok, ids, row)
    for change in (
        {"supervised_ranges": ranges}, {"supervised_ranges": [[hi - 1, hi], *kept]},
        {"supervised_ranges": kept[:-1]}, {"failure_origin": "unrelated"}, {"turn_limit": 2},
    ):
        with pytest.raises(ValueError):
            prepare._check_tool_targets(tok, ids, dict(row, **change))

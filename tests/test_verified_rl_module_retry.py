# SPDX-License-Identifier: Apache-2.0

"""Reconstruct two-module repairs from the emitted tool turns or a standalone patch."""

from collections import Counter, defaultdict
import random
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from src.rl_v3.envs import parse_chatml_tool_call
from src.rl_v3.sandbox import is_bwrap_available, run_sandboxed_python
from tests.test_verified_rl_harness import _sft_turns
from tests.test_verified_rl_multifile import _projects, _write_release
from tests.test_verified_rl_python_retry import _capture_masks, _check_labels
from tests.test_verified_rl_recovery import _Tokenizer
from tools import verified_rl_module_retry as retry


@pytest.fixture
def previous(tmp_path):
    projects = list(_projects())
    _write_release(tmp_path, projects)
    # Reconstruct the original 8 SFT and 4 CPT tasks per family by unique prompt.
    unique = defaultdict(dict)
    pools = defaultdict(list)
    selected = {}
    for task in projects:
        family = task["template_id"]
        if task["prompt"] in unique[family] or len(unique[family]) >= 12:
            continue
        pool = "sft_edit" if len(unique[family]) < 8 else "cpt_patch"
        key = task["task_id"]
        selected[key] = task
        unique[family][task["prompt"]] = key
        pools[pool].append({
            "template_id": family, "instance": key, "sample_id": key, "source": task["source_dataset"],
            "generation": task["generation"], "generated_on": "2026-12-25", "tool_checked": True,
            "authoring": "verified_programmatic_template",
        })
    assert len(selected) == 48
    rng = random.Random(97)
    for records in pools.values():
        rng.shuffle(records)
    return SimpleNamespace(pools=pools), selected


def test_require_matching_prior_multifile_instances(tmp_path, previous):
    base, selected = previous
    assert {task["task_id"] for _, task, _ in retry._projects(tmp_path, base)} == selected.keys()
    rows = base.pools["sft_edit"]
    record = rows.pop()
    with pytest.raises(ValueError, match="missing"):
        retry._projects(tmp_path, base)
    rows.extend([record, record])
    with pytest.raises(ValueError, match="repeated"):
        retry._projects(tmp_path, base)
    rows.pop()
    record["generation"] = {"index": 9999, "seed": 20261225}
    with pytest.raises(ValueError, match="mismatched"):
        retry._projects(tmp_path, base)


def _edited_files(tok, task, ids, row, mask):
    turns = list(_sft_turns(tok, task, ids))
    calls = [parse_chatml_tool_call(turn[2]) for turn in turns[:-1]]
    assert [call.name for call in calls[-4:]] == ["read_file", "edit_file", "run_python", "run_tests"]
    assert turns[-3][3] == "Boundary checks passed."
    assert turns[-2][3] == "Public smoke test passed."
    assert turns[-1][2].endswith("Boundary checks and public tests pass.")
    if row["recovery_kind"] == "module_edit_retry":
        assert [call.name for call in calls[:4]] == ["read_file", "edit_file", "read_file", "edit_file"]
        assert len(turns) == 9 and row["failure_origin"] == "edit_no_match"
        assert turns[1][3].startswith("EditError:")
        assert calls[1].arguments["path"] == calls[2].arguments["path"] == calls[3].arguments["path"]
        failed = 1
    else:
        assert [call.name for call in calls[:3]] == ["read_file", "edit_file", "run_tests"]
        assert len(turns) == 8 and row["failure_origin"] == "partial_public_test"
        assert turns[2][3].endswith("AssertionError")
        assert task["verifier_payload"]["public_test_code"] in turns[2][3]
        assert re.findall(r'File "([^"]+)"', turns[2][3]) == ["/workspace/smoke_check.py"]
        failed = 2
    _check_labels(turns, failed, mask, row)
    files = task["verifier_payload"]["starter_files"].copy()
    edited = []
    for index, call in enumerate(calls):
        if call.name != "edit_file":
            continue
        args = call.arguments
        path, old = args["path"], args["old_text"]
        assert calls[index - 1].arguments["path"] == path
        if index == failed:
            assert old not in files[path]
            continue
        assert files[path].count(old) == 1 and old in turns[index - 1][3]
        files[path] = files[path].replace(old, args["new_text"])
        edited.append(path)
    assert sorted(edited) == ["rates.py", "solution.py"]
    return files, calls[-2].arguments["code"], edited[0]


def _patched_files(folder, task, document):
    assert document.startswith(task["prompt"] + "\n\n```diff\n")
    patch, check = document.split("```diff\n")[1].split("```\n\n```python\n")
    code, summary = check.split("\n```\n\n")
    assert summary.endswith("Boundary checks and public tests pass.")
    for name, starter in task["verifier_payload"]["starter_files"].items():
        (folder / name).write_text(starter)
    subprocess.run(
        ["patch", "-p1", "--batch", "--fuzz=0"], cwd=folder,
        input=patch, text=True, check=True, capture_output=True,
    )
    return {path.name: path.read_text() for path in folder.iterdir()}, code


def _check_boundaries(folder, task, files, code):
    """A good test must reject either partial repair, not just accept the final pair."""
    payload = task["verifier_payload"]
    assert files == payload["reference_files"]
    for name, text in files.items():
        (folder / name).write_text(text)
    result = run_sandboxed_python(["-c", code], workspace_dir=folder)
    assert result.returncode == 0 and result.stdout.strip() == "Boundary checks passed."
    for name, starter in payload["starter_files"].items():
        (folder / name).write_text(starter)
        result = run_sandboxed_python(["-c", code], workspace_dir=folder)
        assert result.returncode != 0 and "AssertionError" in result.stderr
        (folder / name).write_text(files[name])


@pytest.mark.skipif(not is_bwrap_available() or not shutil.which("patch"), reason="needs sandbox and GNU patch")
def test_whole_repairs_apply_both_edits_and_detect_partial_work(tmp_path, previous, monkeypatch):
    base, selected = previous
    tok = _Tokenizer()
    tok.eos_token_id = tok.convert_tokens_to_ids("<|endoftext|>")
    masks = _capture_masks(monkeypatch, retry)
    cells = Counter()

    def collect(pool, source, sample_id, ids, **row):
        task = selected.pop(row["instance"])
        kind = row["recovery_kind"]
        assert sample_id == f"{kind}:{task['task_id']}"
        assert source == row["original_source"] == task["source_dataset"]
        assert row["generation"] == task["generation"] and row["source_kind"] == "generated_multifile"
        assert row["authoring"] == "verified_programmatic_template" and "teacher" not in row
        assert row["generated_on"] == "2026-12-26" and row["source_date"] == "2026-12-25"
        text = tok.decode(ids)
        assert task["verifier_payload"]["test_code"] not in text
        assert "atsa_rlv3_ws_" not in text
        folder = tmp_path / f"project-{len(selected)}"
        folder.mkdir()
        if kind == "module_check_cpt":
            assert pool == "cpt_patch" and "supervised_ranges" not in row
            assert ids[-1] == tok.eos_token_id and tok.eos_token_id not in ids[:-1]
            files, code = _patched_files(folder, task, tok.decode(ids[:-1]))
            first = None
        else:
            assert pool == "sft_retry" and kind in ("module_edit_retry", "module_partial_retry")
            files, code, first = _edited_files(tok, task, ids, row, masks.pop(tuple(ids)))
        cells[task["template_id"], kind, first] += 1
        _check_boundaries(folder, task, files, code)

    retry.write_module_retry_demos(tmp_path, base, tok, collect)
    assert not selected and not masks
    assert len(cells) == 4 * 5
    for (_, _, first), count in cells.items():
        assert count == (2 if first else 4)

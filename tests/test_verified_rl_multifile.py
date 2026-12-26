# SPDX-License-Identifier: Apache-2.0

"""Check two-file training examples against the original projects and their holdouts."""

from collections import Counter
import hashlib
import json
import shutil
import subprocess

import pytest

from src.rl_v3.sandbox import is_bwrap_available
from tests.test_rl_v3_curriculum import _release
from tests.test_verified_rl_recovery import _Tokenizer
from tools import verified_rl_multifile as multifile
from tools.build_verified_rl_tasks import generated_task


FAMILIES = ("shipping", "quota", "orders", "ranking")


def _projects():
    for family in FAMILIES:
        # Some seeds produce the same prompt. Keep enough distinct projects for RL too.
        for index in range(24):
            yield generated_task("train", "swe_workspace", family, index, 20261225)


def _write_release(root, projects, *, overlap=False):
    _release(root, projects)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["settings"] = {"seed": 20261225}
    if overlap:
        holdout = {**projects[0], "split": "eval", "task_id": "distinct-eval-id"}
        data = (json.dumps(holdout) + "\n").encode()
        (root / "eval.jsonl").write_bytes(data)
        manifest["files"]["eval.jsonl"] = {"rows": 1, "sha256": hashlib.sha256(data).hexdigest()}
    manifest_path.write_text(json.dumps(manifest))


def test_multifile_rejects_changed_source_or_solution(tmp_path):
    projects = list(_projects())
    for field, value in (("source_dataset", "other"), ("prompt", "modified prompt")):
        _write_release(tmp_path, [{**projects[0], field: value}, *projects[1:]])
        with pytest.raises(ValueError, match="provenance"):
            list(multifile._select(tmp_path))
    projects[0]["verifier_payload"]["reference_files"]["rates.py"] = "pass\n"
    _write_release(tmp_path, projects)
    with pytest.raises(ValueError, match="provenance"):
        list(multifile._select(tmp_path))


def test_multifile_rejects_eval_template_even_with_different_task_id(tmp_path):
    _write_release(tmp_path, list(_projects()), overlap=True)
    with pytest.raises(ValueError, match="occurs in evaluation"):
        list(multifile._select(tmp_path))


def test_multifile_selects_disjoint_projects_and_leaves_rl_examples(tmp_path):
    projects = list(_projects())
    _write_release(tmp_path, projects)
    selected = list(multifile._select(tmp_path))
    prompts = {task["prompt"] for _, task, _ in selected}
    assert len(selected) == len(prompts) == 48
    counts = Counter((family, sft) for family, _, sft in selected)
    remaining = {task["template_id"] for task in projects if task["prompt"] not in prompts}
    for family in FAMILIES:
        assert counts[family, True] == 8
        assert counts[family, False] == 4
        assert f"swe_workspace.{family}" in remaining


def _apply_supervised_edits(tok, ids, ranges, files):
    # The failed and successful tests use identical commands. Verify exact positions.
    header = tok.encode("<|im_start|>assistant\n")
    end = tok.convert_tokens_to_ids("<|im_end|>")
    turns = []
    for i in range(len(ids)):
        if list(ids[i:i + len(header)]) == header:
            start = i + len(header)
            turns.append((start, ids.index(end, start) + 1))
    assert len(turns) == 7
    assert list(ranges) == [turns[0], *turns[2:]]
    calls = []
    for lo, hi in turns[:-1]:
        body = tok.decode(ids[lo:hi - 1])
        calls.append(json.loads(body.removeprefix("<tool_call>").removesuffix("</tool_call>")))
    assert [call["name"] for call in calls] == [
        "read_file", "run_tests", "read_file", "edit_file", "edit_file", "run_tests",
    ]
    assert {calls[i]["arguments"]["path"] for i in (0, 2)} == set(files)
    for call in calls[3:5]:
        edit = call["arguments"]
        path = edit["path"]
        assert files[path].count(edit["old_text"]) == 1
        files[path] = files[path].replace(edit["old_text"], edit["new_text"])
    return files


def test_multifile_sandbox_labels_and_complete_patches(tmp_path, monkeypatch):
    if not is_bwrap_available() or not shutil.which("patch"):
        pytest.skip("requires the workspace sandbox and the patch utility")
    _write_release(tmp_path, list(_projects()))
    # Execute one real SFT and one real CPT example of each family through the runtime.
    samples = {}
    for row in multifile._select(tmp_path):
        family, task, sft = row
        samples.setdefault((family, sft), row)
    monkeypatch.setattr(multifile, "_select", lambda root: samples.values())
    expected = {task["task_id"]: (task, sft) for _, task, sft in samples.values()}
    tok = _Tokenizer()
    tok.eos_token_id = tok.convert_tokens_to_ids("<|endoftext|>")

    def collect(pool, source, sample_id, ids, **meta):
        task, sft = expected.pop(sample_id)
        assert source == task["source_dataset"] and meta["tool_checked"]
        payload = task["verifier_payload"]
        assert payload["test_code"] not in tok.decode(ids)
        files = payload["starter_files"].copy()
        if sft:
            assert pool == "sft_edit" and "AssertionError" in tok.decode(ids)
            repaired = _apply_supervised_edits(tok, ids, meta["supervised_ranges"], files)
        else:
            assert pool == "cpt_patch" and "supervised_ranges" not in meta
            assert ids[-1] == tok.eos_token_id and tok.eos_token_id not in ids[:-1]
            workspace = tmp_path / task["template_id"]
            workspace.mkdir()
            for path, text in files.items():
                (workspace / path).write_text(text)
            subprocess.run(
                ["patch", "--batch", "--fuzz=0", "-p1"], cwd=workspace, check=True,
                input=tok.decode(ids[:-1]), text=True, capture_output=True,
            )
            repaired = {path.name: path.read_text() for path in workspace.iterdir()}
        assert repaired == payload["reference_files"]

    multifile.write_multifile_demos(tmp_path, tok, collect)
    assert not expected

# SPDX-License-Identifier: Apache-2.0

"""Exercise workspace patches through the actual ChatML tool dispatch."""

from contextlib import closing
from difflib import unified_diff
from pathlib import Path
import random

import pytest

from src.rl_v3.envs import EpisodeEnvSession, SharedRLToolResources
from tools.phase2b_sources import format_tool_call_block


@pytest.fixture
def session():
    task = {"rl_track": "swe_workspace", "verifier_payload": {
        "starter_files": {"solution.py": "x = 1\n", "helper.py": "y = 1\n"},
        "public_test_code": "assert True",
    }}
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        with closing(EpisodeEnvSession(task, resources)) as episode:
            yield episode


def _diff(name, before, after, context):
    # difflib omits GNU's marker for an unterminated final line.
    lines = unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        f"a/{name}", f"b/{name}", n=context,
    )
    return "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
        for line in lines
    )


def _call(session, patch, tool="apply_patch"):
    field = "diff" if tool == "edit_file" else "patch"
    text = format_tool_call_block(tool, {field: patch})
    result = session.step_turn(text, [1], is_final_allowed_turn=False)
    assert result.is_tool_call and not result.done
    return result


@pytest.mark.parametrize("tool", ["apply_patch", "edit_file"])
def test_numbered_patch_changes_only_selected_duplicate_body(session, tool):
    source = session.workspace_dir / "solution.py"
    first = "def first(x):\n    return x\n\n"
    source.write_text(first + "def second(x):\n    return x\n")
    patch = "@@ -5 +5 @@ def second(x):\n-    return x\n+    return x * 2\n"
    result = _call(session, patch, tool)
    assert not result.had_error, result.observation_text
    assert source.read_text() == first + "def second(x):\n    return x * 2\n"


@pytest.mark.parametrize("before,after,context", [
    ("a\nb\nc\n", "start\na\nmiddle\nb\nc\nend\n", 0),
    ("x\na\nb\na\nc\na\n", "x\na\na\nc\nnew\n", 0),
    ("x\ny\n", "", 0),
    ("", "x\n", 0),
    ("a\nx", "b\nx", 0),
    ("a\nx", "a\ny", 1),
    ("a\nx", "a\nx\n", 1),
    ("a\nx\n", "a\nx", 1),
    ("a\nx", "a\n", 0),
    ("a\n\n", "b\n\n", 1),
    ("x\n", "y   \n", 0),
    ("-- old\n", "++ new\n", 0),
])
def test_numbered_insert_delete_and_line_boundaries(session, before, after, context):
    source = session.workspace_dir / "solution.py"
    source.write_bytes(before.encode())
    result = _call(session, _diff(source.name, before, after, context))
    assert not result.had_error, result.observation_text
    assert source.read_bytes() == after.encode()


def test_randomized_multifile_patches_match_target_files(session):
    rng = random.Random(20261226)
    repeated = ["", "    return 0", "value = 1", "# λ", "same  "]
    for trial in range(128):
        patch = ""
        expected = {}
        for name in ("solution.py", "helper.py"):
            path = session.workspace_dir / name
            old = rng.choices(repeated, k=26)
            new = old.copy()
            # Apply edits from the bottom, keeping all old coordinates valid.
            for index in (22, 13, 5):
                end = index + rng.randrange(4)
                new[index:end] = rng.choices(repeated, k=rng.randrange(4))
            new.insert(2, f"# trial {trial}")
            before = "\n".join(old) + rng.choice(["", "\n"])
            after = "\n".join(new) + rng.choice(["", "\n"])
            path.write_bytes(before.encode())
            expected[path] = after.encode()
            patch += _diff(name, before, after, context=rng.randrange(4))
        result = _call(session, patch)
        assert not result.had_error, (trial, result.observation_text, patch)
        assert {path: path.read_bytes() for path in expected} == expected, (trial, patch)


def test_offset_matches_only_when_original_text_identifies_the_change(session):
    source = session.workspace_dir / "solution.py"
    source.write_text("header\na\nb\nc\n")
    patch = "@@ -2 +2 @@\n-b\n+B\n"
    assert not _call(session, patch).had_error
    assert source.read_text() == "header\na\nB\nc\n"


@pytest.mark.parametrize("old_prefix,current_prefix", [("", "prefix\n"), ("prefix\n", "")])
@pytest.mark.parametrize("replacement", ["same\nlast\nsame\n", "same\ninsert\nsame\nsame\n"])
def test_later_hunks_follow_offset_from_first_unique_match(session, old_prefix, current_prefix, replacement):
    old = "seed\nx\nsame\nsame\nsame\ny\n"
    new = "newseed\nx\n" + replacement + "y\n"
    source = session.workspace_dir / "solution.py"
    source.write_text(current_prefix + old)
    patch = _diff(source.name, old_prefix + old, old_prefix + new, 0)
    assert not _call(session, patch).had_error
    assert source.read_text() == current_prefix + new


@pytest.mark.parametrize("bad_hunk", [
    "@@ -2 +2 @@\n-missing\n+bad\n",
    "@@ -2 +2 @@\n-a\n+ambiguous\n",
    "@@ -2,2 +2 @@\n-b\n+wrong_count\n",
    "@@ -2 +2 @@\n-b\n+changed\n@@ -2 +2 @@\n-changed\n+again\n",
    "@@ -3 +3 @@\n-a\n+changed\n@@ -2 +2 @@\n-b\n+out_of_order\n",
    "@@ -7,0 +8 @@\n+past_the_end\n",
])
def test_bad_second_file_leaves_both_originals_intact(session, bad_hunk):
    root = session.workspace_dir
    (root / "helper.py").write_text("a\nb\na\n")
    before = {path: path.read_bytes() for path in root.iterdir()}
    first = _diff("solution.py", "x = 1\n", "x = 2\n", 0)
    patch = first + "--- a/helper.py\n+++ b/helper.py\n" + bad_hunk
    assert _call(session, patch).had_error
    assert not session.workspace_edited
    assert {path: path.read_bytes() for path in root.iterdir()} == before


def test_second_write_error_rolls_back_first_write(session, monkeypatch):
    root = session.workspace_dir
    before = {path: path.read_bytes() for path in root.iterdir()}
    patch = _diff("solution.py", "x = 1\n", "x = 2\n", 0)
    patch += _diff("helper.py", "y = 1\n", "y = 2\n", 0)
    write = Path.write_text
    attempted = []

    def fail_on_second(path, text, **kwargs):
        attempted.append(path.name)
        if path.name == "helper.py":
            raise OSError("injected second write failure")
        return write(path, text, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_on_second)
    assert _call(session, patch).had_error
    assert attempted == ["solution.py", "helper.py"]
    assert not session.workspace_edited
    assert {path: path.read_bytes() for path in root.iterdir()} == before


def test_unnumbered_and_search_replace_remain_usable(session):
    lines = ["old", "gap", "old"]
    hunks = [["-old", "+first"], ["-old", "+last"]]
    assert EpisodeEnvSession._apply_hunk_lines(lines, hunks) == ["first", "gap", "last"]
    assert lines == ["old", "gap", "old"]
    patch = "*** Begin Patch\n*** Update File: solution.py\n@@\n-x = 1\n+x = 2\n*** End Patch"
    assert not _call(session, patch).had_error
    search = "<<<<<<< SEARCH\nx = 2\n=======\nx = 3\n>>>>>>> REPLACE"
    assert not _call(session, search).had_error
    assert (session.workspace_dir / "solution.py").read_text() == "x = 3\n"

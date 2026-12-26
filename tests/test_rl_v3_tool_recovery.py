# SPDX-License-Identifier: Apache-2.0

"""Compare tool-recovery histories with direct enumeration of ordered actions."""

from collections import Counter
from contextlib import closing
import json
import random
from types import SimpleNamespace

import pytest

from src.rl_v3 import envs, evaluation
from src.rl_v3.envs import EpisodeEnvSession
from src.rl_v3.sandbox import is_bwrap_available
from tests.test_rl_v3_behavior import _summarize, _tool, _wave
from tests.test_rl_v3_curriculum import _task


def _check_reports(track, groups, expected):
    """Check each fixed record, then independently sum the training counters."""
    totals = Counter()
    old, new = [], []
    for index, group in enumerate(groups):
        saved, legacy = [], []
        for episode in group:
            fields, reward = next(expected)
            record = evaluation._episode_record(episode)
            assert episode["reward"] == record["reward"] == reward
            for name, value in fields.items():
                assert episode[name] == record[name] == value, (name, episode["input_ids"])
                if isinstance(value, bool):
                    totals[name] += value
                    totals[name + "_correct"] += value * reward
            if track == "swe_workspace":
                totals["swe_modules_changed"] += fields["swe_modules_changed"]
                for error in fields["swe_edit_errors"]:
                    if error:
                        totals["swe_edit_errors"] += 1
                        totals["swe_edit_error_" + error] += 1
            else:
                for result in fields["python_results"]:
                    if result is None:
                        continue
                    totals["python_executions"] += 1
                    if result == "single_value":
                        totals["python_single_value_outputs"] += 1
                    elif result == "other_output":
                        totals["python_other_outputs"] += 1
                    else:
                        totals["python_errors"] += 1
                        totals["python_error_" + result] += 1
            saved.append(record)
            legacy.append(evaluation._episode_record({k: v for k, v in episode.items() if k not in fields}))
        new.append({"task_id": index, "rl_track": track, "episodes": saved})
        old.append({"task_id": index, "rl_track": track, "episodes": legacy})
    assert next(expected, None) is None
    assert evaluation.summarize_groups(new) == evaluation.summarize_groups(old)
    report = _summarize(groups, track)
    assert {key: report[key] for key in totals} == dict(totals)


@pytest.mark.parametrize("track", ["math_tir", "stem_logic_long"])
def test_python_recovery_requires_a_later_execution(monkeypatch, track):
    right, wrong, explained, double_box, last_line, leaked = range(6)
    two, three, many, missing, assertion, empty, search, malformed, cut = range(6, 15)
    texts = [
        "2", "3", "Two halves plus one.\n" + r"Final: \boxed{2}.", r"\boxed{3} \boxed{2}", "3\n2", "<think>2",
        _tool("python", code="two"), _tool("run_python", code="three"), _tool("run_python", code="many"),
        _tool("run_python", code="missing"), _tool("run_python", code="assertion"), _tool("run_python", code=" "),
        _tool("search_knowledge", query="number"), "<tool_call>bad", _tool("run_python", code="cut"),
    ]
    observed = {
        "two": ("4/2", False), "three": ("3.0", False), "many": ("2\n3", False),
        "missing": ("3\nNameError: variable", True), "assertion": ("AssertionError", True),
    }
    monkeypatch.setattr(EpisodeEnvSession, "_run_python_in_workspace", lambda self, code: observed[code])
    rows = [
        [two, missing, search, right], [missing, empty, malformed, right], [assertion, two, many, right],
        [missing, two, leaked], [two, missing, cut, cut], [missing, two, search, assertion, empty, three],
        [missing, missing, missing], [missing, two, double_box], [assertion, three, wrong],
        [assertion, cut, two, explained], [missing, two, last_line], [two, search, right],
    ]
    rng = random.Random(1975)
    for _ in range(180):
        prefix = rng.sample(range(two, cut + 1), rng.randint(0, 5))
        rows.append(prefix + [rng.randrange(6)])

    def reference(row):
        # Only a nonempty Python action before the terminal turn reaches the interpreter.
        result = {two: "single_value", three: "single_value", many: "other_output",
                  missing: "name", assertion: "assertion"}
        calls = [i for i, action in enumerate(row[:-1]) if action in result]
        failures = [i for i in calls if row[i] in (missing, assertion)]
        successes = [i for i in calls if i not in failures]
        retry = any(i < j for i in failures for j in calls)
        recovered = any(i < j for i in failures for j in successes)
        last = row[successes[-1]] if successes else None
        final = {right: two, wrong: three, explained: two}.get(row[-1])
        match = final is not None and final == last
        return {
            "python_results": [result.get(x) for x in row[:-1]] + [None],
            "python_final_value_comparable": last in (two, three) and final is not None,
            "python_final_value_match": match,
            "python_failed": bool(failures), "python_retried": retry,
            "python_retry_succeeded": recovered, "python_retry_answer_match": recovered and match,
        }, int(row[-1] in (right, explained, last_line))

    task = dict(_task("1+1", track), verifier_payload={"exact_integer": True})
    groups = _wave(monkeypatch, task, texts, rows, cuts=[cut])
    _check_reports(track, groups, map(reference, rows))
    for episode in groups[0]:
        if episode["ended_on_tool_call"] or episode["cot_leaked"]:
            assert "answer_preview" not in evaluation._episode_record(episode)


def test_final_value_comparison_excludes_ambiguous_or_invalid_text(monkeypatch):
    monkeypatch.setattr(EpisodeEnvSession, "_run_python_in_workspace", lambda self, code: (code, False))
    for result, final, expected in [
        ("-1/2", r"Cancel the common factor. $\boxed{-\frac{1}{2}}$.", True),
        (".25", r"Hence \fbox{2/8}", True), ("1/3", "0.333333333333333333", False),
        ("2", _tool("submit_answer", answer="Final answer: 2"), True),
        ("2", r"\boxed{1} and \fbox{2}", None), ("2", r"\boxed{2}\boxed{2}", None),
        ("2", r"\boxed{2} kg", None), ("2", r"\boxed{2} or 3", None),
        ("2", "1\n2", None), ("2", "A 1, B 2", None), ("2", "x" * 160 + r"\boxed{2}", None),
        ("2", r"\boxed{2/0}", None), ("2", "1+1", None), ("1e99999999999", "2", None),
        ("2\n3", "3", None), ("2", "<think>2</think>2", None), ("2", "0" * 500 + "2", None),
    ]:
        with closing(EpisodeEnvSession(_task("1+1"), SimpleNamespace())) as session:
            session.step_turn(_tool("run_python", code=result), [1], is_final_allowed_turn=False)
            session.step_turn(final, [2], is_final_allowed_turn=True)
            assert session.compare_python_final_value() is expected, (result, final)


def _workspace():
    payload = {
        "starter_files": {"solution.py": "x=0\n", "helper.py": "y=0\n"},
        "public_test_code": "assert x == 1", "test_code": "from helper import y\nassert y == 1",
    }
    return dict(_task("both", "swe_workspace"), verifier_payload=payload)


def test_read_only_editor_alias_and_atomic_patch_failure_are_distinct():
    patch = """--- a/solution.py
+++ b/solution.py
@@ -1 +1 @@
-x=0
+x=1
--- a/helper.py
+++ b/helper.py
@@ -1 +1 @@
-missing
+y=1
"""
    with closing(EpisodeEnvSession(_workspace(), SimpleNamespace())) as session:
        for name in ("read_file", "str_replace_editor", "edit_file"):
            action = _tool(name, path="missing.py", command=" VIEW ")
            result = session.step_turn(action, [1], is_final_allowed_turn=False)
            assert result.had_error and result.rollout_observation.startswith("FileNotFoundError:")
        result = session.step_turn(_tool("apply_patch", patch=patch), [2], is_final_allowed_turn=False)
        assert result.had_error and session.swe_edit_errors == [None, None, None, "context"]
        assert session.swe_module_changes == [0, 0, 0, 0] and session.swe_modules_changed == 0
        assert session.read_workspace_solution() == "x=0\n"


def test_workspace_retest_requires_actual_change_between_checks(monkeypatch):
    task = _workspace()
    final, test, read, no_match, path, blank, invalid, cut = range(8)
    edits = {8: ("solution.py", "x=1"), 9: ("helper.py", "y=1"),
             10: ("solution.py", "x=0"), 11: ("helper.py", "y=0"), 12: ("note.py", "z=1")}
    texts = [
        "Done", _tool("run_tests"), _tool("read_file", path="solution.py"),
        _tool("edit_file", old_text="gone", new_text="x=1"), _tool("edit_file", path="missing.py", old_text="x"),
        _tool("apply_patch", patch=""), "<tool_call>bad", _tool("edit_file", content="x=42"),
    ]
    texts.extend(_tool("edit_file", path=name, content=code) for name, code in edits.values())
    rows = [
        [9, test, read, 8, test, final], [8, test, 10, test, final], [test, 8, test, final],
        [9, test, 9, test, final], [8, test, 9, test, final], [9, test, 8, read, read, test],
        [12, test, final], [10, read, test, final], [8, 10, test, 8, test, final],
        [9, test, no_match, read, test, final], [9, test, cut, test, final], [9, test, 8, test, cut, cut],
    ]
    rng = random.Random(408)
    for _ in range(180):
        prefix = rng.sample(range(test, len(texts)), rng.randint(0, 4))
        rows.append(prefix + [test, final])

    def public_check(argv, *, workspace_dir, **kwargs):
        assert argv == ["smoke_check.py"]
        passed = (workspace_dir / "solution.py").read_text() == "x=1\n"
        return SimpleNamespace(stdout="", stderr="", returncode=int(not passed))

    def complete(files, checks, **kwargs):
        return files == {"solution.py": "x=1\n", "helper.py": "y=1\n"}

    def reference(row):
        files = {"solution.py": "x=0", "helper.py": "y=0"}
        changed, failed, passed = {}, [], []
        for i, action in enumerate(row[:-1]):
            if action in edits:
                name, content = edits[action]
                if name in files and files[name] != content:
                    changed[i] = name
                    files[name] = content
            if action == test and changed:
                (passed if files["solution.py"] == "x=1" else failed).append(i)
        after_failure = [i for i in changed if any(f < i for f in failed)]
        errors = {no_match: "no_match", path: "path", blank: "arguments"}
        count = len(set(changed.values()))
        return {
            "swe_edit_errors": [errors.get(x) for x in row[:-1]] + [None],
            "swe_module_changes": [int(i in changed) for i in range(len(row))],
            "swe_modules_changed": count, "swe_multiple_modules_changed": count > 1,
            "swe_edited_after_public_pass": any(p < i for p in passed for i in changed),
            "swe_failed_after_edit": bool(failed), "swe_reedited_after_failure": bool(after_failure),
            "swe_retested_after_failure": any(i < j for i in after_failure for j in failed + passed),
            "swe_retest_passed": any(i < j for i in after_failure for j in passed),
        }, int(row[-1] == final and files == {"solution.py": "x=1", "helper.py": "y=1"})

    monkeypatch.setattr(envs, "run_sandboxed_python", public_check)
    monkeypatch.setattr(envs, "grade_modules", complete)
    groups = _wave(monkeypatch, task, texts, rows, cuts=[cut])
    _check_reports("swe_workspace", groups, map(reference, rows))


@pytest.mark.skipif(not is_bwrap_available(), reason="requires the training sandbox")
def test_real_execution_classification_and_workspace_grading(monkeypatch):
    errors = [
        ("if", "syntax"), ("assert False", "assertion"), ("print(missing)", "name"), ("2 + 'a'", "type"),
        ("int('bad')", "value"), ("[][1]", "index"), ("{}[1]", "key"), ("1/0", "arithmetic"),
        ("import no_such_module_3819", "import"), ("raise RuntimeError('private-text')", "unknown"),
        ("print('NameError: private-text')", "other_output"), ("print('2', '3')", "other_output"),
    ]
    texts = ["2", _tool("run_python", code="print(2)")]
    texts.extend(_tool("run_python", code=code) for code, _ in errors)
    task = dict(_task("1+1"), verifier_payload={"exact_integer": True})
    groups = _wave(monkeypatch, task, texts, [[i, 1, 0] for i in range(2, len(texts))])
    for episode, (_, kind) in zip((ep for group in groups for ep in group), errors, strict=True):
        record = evaluation._episode_record(episode)
        assert record["python_results"] == [kind, "single_value", None]
        assert record["python_retry_answer_match"] == (kind != "other_output")
        assert record["reward"] == 1 and "private-text" not in json.dumps(record)

    texts = ["Done", _tool("run_tests"), _tool("edit_file", path="solution.py", content="x=1"),
             _tool("edit_file", path="helper.py", content="y=1"),
             _tool("run_python", code="open('solution.py','w').write('x=1'); open('helper.py','w').write('y=1')")]
    rows = [[3, 1, 2, 1, 0], [2, 1, 0], [2, 1, 3, 0], [4, 1, 0], [1, 0], [3, 1, 0]]
    episodes, = _wave(monkeypatch, _workspace(), texts, rows)
    assert [ep["reward"] for ep in episodes] == [1, 0, 1, 1, 0, 0]
    assert episodes[0]["swe_retest_passed"]
    assert episodes[1]["public_pass_after_edit"] and episodes[1]["swe_modules_changed"] == 1
    assert episodes[2]["swe_edited_after_public_pass"]
    assert episodes[3]["swe_module_changes"] == [2, 0, 0]

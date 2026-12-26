# SPDX-License-Identifier: Apache-2.0

"""Verify first-attempt repairs against the workspace that receives the actions."""

from contextlib import closing
import json
import random
import shutil
from types import SimpleNamespace

import pytest

from src.rl_v3.envs import EpisodeEnvSession, SharedRLToolResources
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import LOCAL_DEMO_DATE, LOCAL_DEMO_TEACHER
from tests.test_rl_v3_curriculum import _release
from tests.test_verified_rl_harness import _sft_turns
from tests.test_verified_rl_recovery import _Tokenizer
from tools import verified_rl_repairs as repairs
from tools.phase2b_sources import format_tool_call_block
from tools.verified_rl_demos import _demonstration, write_verified_demos


def _task(revision="a"):
    sha = revision * 40
    source = "github.com/fixture/project"
    return {
        "task_id": f"git_fix_fixture_project_{sha[:12]}", "template_id": "fixture/project.repair.double",
        "source_kind": "upstream_git_fix", "source_dataset": source, "source_id": sha,
        "source_parent": "d" * 40, "source_commit": sha, "source_url": f"https://{source}/commit/{sha}",
        "source_mainline_commit": sha, "source_mainline_url": f"https://{source}/commit/{sha}",
        "source_paths": ["impl.py"], "license": "MIT", "license_text": "fixture license",
        "license_url": f"https://{source}/blob/{sha}/LICENSE", "h2_eligible": True,
        "source_author_date": "2026-06-30T23:00:00-01:00", "source_date": "2026-07-01T00:00:00Z",
        "source_mainline_date": "2026-07-01T02:00:00+02:00", "split": "train", "difficulty_tier": 3,
        "rl_track": "swe_workspace", "verifier_type": "code_test", "prompt": "Double the input.",
        "verifier_payload": {
            "starter_files": {"solution.py": "def double(x):\n    return x + 1\n"},
            "reference_files": {"solution.py": "def double(x):\n    return 2 * x\n"},
            "public_test_code": "assert double(2) == 4",
            "test_code": "assert double(-7) == -14, 'private sentinel'",
        },
    }


def test_training_selection_checks_utc_provenance_and_excludes_prior_repairs(tmp_path):
    first, second, new = map(_task, "abc")
    assert repairs._eligible(new)
    for key in ("source_date", "source_author_date", "source_mainline_date"):
        for bad in ("2026-07-01T00:01:00+01:00", "2026-12-26T23:00:00-02:00", "2026-08-15", "bad"):
            assert not repairs._eligible({**new, key: bad})
    for key in ("source_url", "source_id", "task_id", "source_mainline_url", "license_url"):
        assert not repairs._eligible({**new, key: first[key]})
    for update in ({"split": "eval"}, {"h2_eligible": False}, {"license_text": ""}, {"source_paths": []}):
        assert not repairs._eligible({**new, **update})

    base = SimpleNamespace(pools={"sft_edit": [
        {"instance": first["task_id"], "recovery_kind": "clean_repair"},
        {"instance": second["task_id"], "recovery_kind": "git_first_fix"},
    ]})
    _release(tmp_path, [first, second, new])
    assert list(repairs._training_rows(tmp_path, base)) == [new]
    _release(tmp_path, [new, new])
    with pytest.raises(ValueError, match="duplicate"):
        list(repairs._training_rows(tmp_path, base))


def test_random_read_windows_and_edits_reconstruct_every_module():
    rng = random.Random(862)
    for trial in range(60):
        task = _task()
        payload = task["verifier_payload"]
        starters, targets, touched = {}, {}, {}
        for path in ("solution.py", "second.py"):
            lines = [f"v{i} = {rng.randrange(1000)}\n" for i in range(rng.randint(12, 36))]
            starters[path] = "".join(lines)
            if path == "solution.py" or trial % 3 == 0:
                pos = rng.randrange(len(lines))
                touched[path] = pos + 1
                if trial % 4 == 0:
                    del lines[pos]
                elif trial % 4 == 1:
                    lines.insert(pos, "added = 3\n")
                else:
                    lines[pos] = "replacement = 4\n"
            targets[path] = "".join(lines)
        payload.update(starter_files=starters, reference_files=targets)
        actions, patch = repairs._repair(payload)
        assert len(actions) == len(touched) + 2 and actions[-1] == ("run_tests", {}, False)
        assert {args["path"] for _, args, _ in actions[:-2]} == set(touched)
        with closing(EpisodeEnvSession(task, SimpleNamespace())) as session:
            for name, args, failed in actions[:-1]:
                assert not failed
                if name == "read_file":
                    assert args["start_line"] <= touched[args["path"]] <= args["end_line"]
                elif name == "edit_file":
                    assert len(touched) == 1 and starters[args["path"]].count(args["old_text"]) == 1
                    assert args["old_text"] != starters[args["path"]].rstrip()
                else:
                    assert name == "apply_patch" and args == {"patch": patch}
                result = session.step_turn(format_tool_call_block(name, args), [1], is_final_allowed_turn=False)
                assert result.is_tool_call and not result.had_error
            assert {p: (session.workspace_dir / p).read_bytes() for p in starters} == {
                p: src.encode() for p, src in targets.items()
            }


def test_refuse_missing_empty_whole_file_and_over_budget_repairs():
    payload = _task()["verifier_payload"]
    for target in ({}, payload["starter_files"], {"solution.py": "pass\n"}):
        with pytest.raises(ValueError):
            repairs._repair({**payload, "reference_files": target})
    tok = _Tokenizer()
    tok.eos_token_id = tok.convert_tokens_to_ids("<|endoftext|>")
    with pytest.raises(ValueError, match="lossless"):
        repairs._patch_document(payload, "#" * 4096, tok)


def test_verified_pair_supervises_complete_assistant_turns(tmp_path):
    if not is_bwrap_available() or not shutil.which("patch"):
        pytest.skip("requires the training sandbox and patch")
    tok = _Tokenizer()
    tok.eos_token_id = tok.convert_tokens_to_ids("<|endoftext|>")
    task = _task()
    base = SimpleNamespace(pools={"sft_edit": []})
    records = {}

    def collect(pool, source, sample_id, ids, **meta):
        assert pool not in records and source == task["source_dataset"]
        assert sample_id == f"recovery:{meta['recovery_kind']}:{task['task_id']}"
        assert meta["tool_checked"] and meta["source_commit"] == task["source_commit"]
        assert "private sentinel" not in tok.decode(ids) and len(ids) <= 4096
        records[pool] = ids, meta

    _release(tmp_path, [task])
    repairs.write_repair_demos(tmp_path, base, tok, collect)
    ids, meta = records["sft_edit"]
    turns = list(_sft_turns(tok, task, ids))
    assert list(meta["supervised_ranges"]) == [(lo, hi) for lo, hi, *_ in turns]
    assert all(hi - lo <= 2048 for lo, hi, *_ in turns)
    calls = [json.loads(text.removeprefix("<tool_call>").removesuffix("</tool_call>"))
             for _, _, text, obs in turns if obs is not None]
    assert [call["name"] for call in calls] == ["read_file", "edit_file", "run_tests"]
    assert calls[1]["arguments"]["old_text"] in turns[0][3]
    assert turns[2][3] == "Public smoke test passed." and turns[3][3] is None
    doc, info = records["cpt_patch"]
    assert doc[-1] == tok.eos_token_id and tok.eos_token_id not in doc[:-1]
    assert "supervised_ranges" not in info and "+    return 2 * x\n" in tok.decode(doc[:-1])


@pytest.mark.parametrize("patch", [
    "*** Update File: helper.py\n@@\n-value = 1\n+value = 2",
    "*** Add File: extra.py\n+value = 1",
    "*** Add File: sub/add.py\n+value = 1",
    "*** Add File: extra.txt\n+notes",
    "*** Delete File: helper.py",
])
def test_demonstration_rejects_workspace_drift(patch):
    if not is_bwrap_available():
        pytest.skip("requires the training sandbox")
    task = _task()
    payload = task["verifier_payload"]
    for files in (payload["starter_files"], payload["reference_files"]):
        files["helper.py"] = "value = 1\n"
    actions, _ = repairs._repair(payload)
    # The public and private tests use only solution.py.
    actions.insert(-1, ("apply_patch", {"patch": f"*** Begin Patch\n{patch}\n*** End Patch"}, False))
    row = {"task_id": task["task_id"], "direct_answer": False, "answer": "Updated double."}
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        with pytest.raises(ValueError):
            _demonstration(task, row, _Tokenizer(), resources, actions=actions)


def test_only_teacher_entry_accepts_independent_literal_repair(tmp_path):
    if not is_bwrap_available():
        pytest.skip("requires the training sandbox")
    task = _task()
    payload = task["verifier_payload"]
    for files in (payload["starter_files"], payload["reference_files"]):
        files["helper.py"] = "value = 1\n"
    edit = {"path": "solution.py", "old_text": "x + 1", "new_text": "x + x"}
    row = {"task_id": task["task_id"], "direct_answer": False, "answer": "Updated double.",
           "teacher": LOCAL_DEMO_TEACHER, "generated_on": LOCAL_DEMO_DATE, "edits": [edit]}
    tok = _Tokenizer()
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        with pytest.raises(ValueError, match="solution.py"):
            _demonstration(task, row, tok, resources)

    path = tmp_path / "teacher.jsonl"
    published = []

    def write(pool, source, sample_id, ids, **meta):
        assert pool == "sft_retry" and sample_id == task["task_id"] and meta["tool_checked"]
        published.append(tok.decode(ids))

    def run(edits):
        _release(tmp_path, [task])
        path.write_text(json.dumps({**row, "edits": edits}) + "\n")
        write_verified_demos(path, tmp_path, tok, write)

    run([edit])
    assert len(published) == 1 and "x + x" in published[0] and "private sentinel" not in published[0]
    # Correct on the public input alone, or correct only on the private input.
    for expression in ("x + 2", "x - 7"):
        with pytest.raises(ValueError):
            run([{**edit, "new_text": expression}])
    extra = {"path": "helper.py", "old_text": "value = 1", "new_text": "value = 2"}
    with pytest.raises(ValueError, match="scope"):
        run([edit, extra])
    payload["starter_files"]["solution.py"] += "# x + 1\n"
    with pytest.raises(ValueError, match="ambiguous"):
        run([edit])
    assert len(published) == 1

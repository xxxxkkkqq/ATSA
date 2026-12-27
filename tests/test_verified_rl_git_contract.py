# SPDX-License-Identifier: Apache-2.0

"""Check upstream repair selection and supervision at the public/extra-test boundary."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.rl_v3.envs import parse_chatml_tool_call
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import TargetedReplay
from tests.test_rl_v3_curriculum import _release
from tests.test_rl_v3_model_check_schedule import _DiskTokenizer, _seal
from tests.test_rl_v3_program_repair_schedule import _write_replay
from tests.test_verified_rl_harness import _sft_turns
from tests.test_verified_rl_program_admission import _episode
from tests.test_verified_rl_python_retry import _capture_masks
from tests.test_verified_rl_recovery import _Tokenizer
from tests.test_verified_rl_repairs import _task
from tools import verified_rl_git_contract as contracts


def _repair(name):
    task = _task()
    task.update(template_id=f"fixture/project.repair.{name}", prompt=f"Repair {name}.")
    if name == "split":
        before = "def split(text, sep=' '):\n    value = str(text)\n    return value.split(sep[:1])\n"
        after = """def split(text, sep=' '):
    if not sep:
        return [text]
    value = str(text)
    return value.split(sep)
"""
        public = "assert split('A++B', '++') == ['A', 'B']"
        hidden = "assert split('x...y...', '...') == ['x', 'y', '']"
    else:
        # The zero-size guard alone passes the public test but misses the negative-size contract.
        header = "def chunked_even(items, n):\n"
        body = """    values = list(items)
    if not values or n <= 0:
        return
    groups = (len(values) + n - 1) // n
    q, extra = divmod(len(values), groups)
    for index in range(groups):
        width = q + (index < extra)
        yield values[:width]
        del values[:width]
"""
        before = header + body
        after = header + "    if n < 0:\n        raise ValueError\n    if n == 0:\n        return\n" + body
        public = "src = iter([7])\nassert list(chunked_even(src, 0)) == [] and next(src, None) == 7"
        hidden = "assert list(chunked_even(range(4), 3)) == [[0, 1], [2, 3]]"
    task["verifier_payload"] = {
        "starter_files": {"solution.py": before}, "reference_files": {"solution.py": after},
        "public_test_code": public, "test_code": hidden + ", 'private sentinel'",
    }
    demo = {
        "source": task["source_dataset"], "track": task["rl_track"], "template_id": task["template_id"],
        "instance": task["task_id"], "sample_id": "recovery:git_first_fix:" + task["task_id"],
        "recovery_kind": "git_first_fix", "authoring": "verified_programmatic_template",
        "tool_checked": True, "direct_answer": False,
    }
    return task, demo


def test_requires_previously_demonstrated_training_repair(tmp_path, monkeypatch):
    task, demo = _repair("split")
    monkeypatch.setattr(contracts, "_CASES", {"split": contracts._CASES["split"]})
    _release(tmp_path, [task])
    for rows in ([], [demo, demo], [dict(demo, tool_checked=False)], [dict(demo, source="other")]):
        with pytest.raises(ValueError, match="upstream repair"):
            list(contracts._examples(tmp_path, SimpleNamespace(pools={"sft_edit": rows})))
    base = SimpleNamespace(pools={"sft_edit": [demo]})
    for change in ({"license": "unknown"}, {"split": "eval"}, {"source_parent": ""}):
        _release(tmp_path, [{**task, **change}])
        with pytest.raises(ValueError, match="upstream repair"):
            list(contracts._examples(tmp_path, base))


@pytest.mark.parametrize("name,origin,failed", [
    ("split", "partial_public_test", 3),
    ("chunked_even", "partial_boundary_check", 4),
])
def test_local_repair_masks_failed_tests_and_incomplete_edits(tmp_path, monkeypatch, name, origin, failed):
    if not is_bwrap_available():
        pytest.skip("requires the training sandbox")
    task, demo = _repair(name)
    monkeypatch.setattr(contracts, "_CASES", {name: contracts._CASES[name]})
    _release(tmp_path, [task])
    tok = _Tokenizer()
    masks = _capture_masks(monkeypatch, contracts)
    emitted = {}

    def collect(pool, source, sample_id, ids, **row):
        assert source == task["source_dataset"] and row["source_commit"] == task["source_commit"]
        assert sample_id == f"{row['recovery_kind']}:{task['task_id']}"
        assert row["turn_limit"] == 1024 and "private sentinel" not in tok.decode(ids)
        assert pool not in emitted
        emitted[pool] = ids, row

    contracts.write_git_contract_demos(tmp_path, SimpleNamespace(pools={"sft_edit": [demo]}), tok, collect)
    assert set(emitted) == {"sft_edit", "sft_retry"}
    for pool, (ids, row) in emitted.items():
        turns = list(_sft_turns(tok, task, ids))
        calls = [parse_chatml_tool_call(text) for _, _, text, _ in turns[:-1]]
        assert calls[0].name == "run_tests" and turns[0][3].endswith("AssertionError")
        assert turns[-3][3] == "Boundary checks passed." and turns[-2][3] == "Public smoke test passed."
        excluded = {0}
        if pool == "sft_retry":
            assert row["failure_origin"] == origin
            assert turns[failed][3].splitlines()[-1].partition(":")[0] == "AssertionError"
            assert calls[2].name == "edit_file" and calls[3].name == "run_tests"
            if failed == 4:
                assert turns[3][3] == "Public smoke test passed."
                assert calls[4].name == "run_python" and calls[4].arguments == calls[-2].arguments
            excluded.update((2, failed))
        else:
            assert row["failure_origin"] == "initial_public_test"
        source = task["verifier_payload"]["starter_files"]["solution.py"]
        for i, call in enumerate(calls):
            if call.name == "edit_file":
                assert calls[i - 1].name == "read_file"
                assert calls[i - 1].arguments["path"] == call.arguments["path"] == "solution.py"
                visible = "\n".join(line.partition(": ")[2] for line in turns[i - 1][3].splitlines()[1:])
                old = call.arguments["old_text"]
                assert old in visible and old != source.rstrip() and source.count(old) == 1
                source = source.replace(old, call.arguments["new_text"])
        assert source == task["verifier_payload"]["reference_files"]["solution.py"]
        expected = [False] * len(ids)
        for i, (lo, hi, _, _) in enumerate(turns):
            if i not in excluded:
                expected[lo:hi] = [True] * (hi - lo)
        assert list(masks.pop(tuple(ids))) == expected
        assert list(row["failure_ranges"]) == [(turns[i][0], turns[i][1] - 1) for i in sorted(excluded)]
        assert list(row["supervised_ranges"]) == [t[:2] for i, t in enumerate(turns) if i not in excluded]


@pytest.mark.parametrize("damage", [
    "over_budget", "supervise_end", "missing_failures", "missing_limit", "raised_limit",
    "missing_identity", "wrong_prefix",
])
def test_resealed_git_failure_requires_a_masked_close_inside_the_budget(tmp_path, damage):
    path = _write_replay(tmp_path / "replay", 0)
    metadata = (path / "manifest.json").read_bytes()
    original = (path / "tokens.bin").read_bytes()
    tok = _DiskTokenizer()

    def load(fault=None):
        manifest = json.loads(metadata)
        ids, row = _episode(tok, "git_contract", 6, (0,), "initial_public_test")
        start, close = row["failure_ranges"][0]
        # A failure count omits the close, whereas the task budget includes it.
        padding = row["turn_limit"] - (close - start) - 1 + int(fault == "over_budget")
        # JSON permits whitespace inside the call, after the opening marker and newline.
        ids[start + 2:start + 2] = tok.encode(" " * padding)
        close += padding
        assert [ids[close]] == tok.encode("<|im_end|>")
        row.update(offset=len(original) // 4, tokens=len(ids), source="fixture", sample_id="git_contract:test",
                   template_id="fixture/project.repair.split", source_kind="upstream_git_fix",
                   failure_ranges=[[start, close]], failure_tokens=[close - start],
                   supervised_ranges=[[lo + padding, hi + padding] for lo, hi in row["supervised_ranges"]])
        if fault == "supervise_end":
            row["supervised_ranges"].insert(0, [close, close + 1])
        elif fault == "missing_failures":
            del row["failure_ranges"], row["failure_tokens"]
        elif fault == "missing_limit":
            del row["turn_limit"]
        elif fault == "raised_limit":
            row["turn_limit"] = 4096
        elif fault in ("missing_identity", "wrong_prefix"):
            # Removing the identity must not make a failed Git action eligible as legacy SFT.
            del row["recovery_kind"], row["sample_id"]
            if fault == "wrong_prefix":
                row["sample_id"] = "other:test"
            row["supervised_ranges"].insert(0, [close, close + 1])
        manifest["pools"]["sft_edit"].append(row)
        data = original + np.asarray(ids, dtype=np.uint32).tobytes()
        (path / "tokens.bin").write_bytes(data)
        _seal(path, manifest)
        return TargetedReplay(path, manifest["eos_id"])

    load()
    with pytest.raises(ValueError):
        load(damage)


@pytest.mark.parametrize("turns,failed,origin,limit", [
    (8, (0,), "initial_public_test", 2048),
    (9, (0, 2, 3), "partial_public_test", 1024),
    (10, (0, 2, 4), "partial_boundary_check", 2048),
])
def test_resealed_git_requires_exact_failures_even_when_counts_agree(tmp_path, turns, failed, origin, limit):
    path = _write_replay(tmp_path / "replay", 0)
    manifest = json.loads((path / "manifest.json").read_bytes())
    pool, kind = ("sft_edit", "git_contract") if turns == 8 else ("sft_retry", "git_contract_retry")
    ids, row = _episode(_DiskTokenizer(), kind, turns, failed, origin)
    with (path / "tokens.bin").open("ab") as stream:
        row.update(offset=stream.tell() // 4, tokens=len(ids), source="fixture", sample_id=f"{kind}:test",
                   template_id="fixture/project.repair.split", turn_limit=limit)
        stream.write(np.asarray(ids, dtype=np.uint32).tobytes())
    records = manifest["pools"][pool]
    records.append(row)
    _seal(path, manifest)
    TargetedReplay(path, manifest["eos_id"])

    def reject(**changes):
        records[-1] = {**row, **changes}
        _seal(path, manifest)
        with pytest.raises(ValueError):
            TargetedReplay(path, manifest["eos_id"])

    kept = row["supervised_ranges"]
    failures = row["failure_ranges"]
    for i, (start, close) in enumerate(failures):
        reject(supervised_ranges=sorted([*kept, [close, close + 1]]))
        remaining = failures[:i] + failures[i + 1:]
        reject(failure_ranges=remaining, failure_tokens=[b - a for a, b in remaining])
        # Swap a failed call with a successful one, keeping a complete, disjoint partition.
        lo, hi = kept[0]
        swapped = sorted([*remaining, [lo, hi - 1]])
        reject(failure_ranges=swapped, failure_tokens=[b - a for a, b in swapped],
               supervised_ranges=sorted([*kept[1:], [start, close + 1]]))
    reject(failure_origin="wrong_model")
    reject(failure_tokens=[float(n) for n in row["failure_tokens"]])

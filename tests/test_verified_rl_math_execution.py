# SPDX-License-Identifier: Apache-2.0

"""Exercise real tool results, masked failures and exact, single-field math submissions."""

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
from threading import Barrier

import pytest

from tools import verified_rl_math_execution as execution


def test_distinct_nontrivial_problems_and_local_repairs():
    for seed in (execution.DEFAULT_SEED, 817, 9907):
        cases = list(execution.problems(seed))
        assert len({p.prompt for p in cases}) == len({p.answer for p in cases}) == 60
        assert len({p.task()["task_id"] for p in cases}) == 60
        assert Counter(p.family for p in cases) == {
            "review_panels": 15, "ring_markers": 15, "grid_imbalance": 15, "triangle_share": 15,
        }
        assert Counter(p.error_subtype for p in cases) == {None: 30, "signature": 15, "rational": 11, "index": 4}
        for p in cases:
            assert p.answer > 0 and p.answer not in p.params
            if p.family == "review_panels":
                a, b, c, k = p.params
                assert a <= b <= c and k + 2 <= a + b + c and 2 * c > k
            elif p.family == "ring_markers":
                n, k, gap = p.params
                assert n > k * (gap + 1) + 1
            elif p.family == "grid_imbalance":
                a, b, s = p.params
                assert a <= b and b + 2 <= s <= a + b - 2
            else:
                assert 0 < p.answer < 1
            tree = ast.parse(p.code)
            assert any(isinstance(node, ast.Assert) for node in tree.body)
            output = tree.body[-1].value
            assert output.func.id == "print" and len(output.args) == 1
            assert any(isinstance(node, ast.Name) for node in ast.walk(output.args[0]))
            if p.error_subtype:
                failed = p.failed_code("TypeError")
                assert sum(a != b for a, b in zip(failed.splitlines(), p.code.splitlines(), strict=True)) == 1
    assert execution._enumerate("ring_markers", (13, 6, 1)) == 13
    assert Fraction(1, 4) in {p.answer for p in execution.problems()}


def test_exclusive_publish_and_partial_write_rollback(tmp_path):
    out = tmp_path / "new"
    with pytest.raises(KeyError):
        execution._save_or_verify(out, {"tasks.jsonl": b"partial"}, verify=False)
    assert not out.exists()
    barrier = Barrier(2)

    def publish(label):
        files = {name: label for name in ("tasks.jsonl", "episodes.jsonl", "manifest.json")}
        barrier.wait(timeout=5)
        try:
            execution._save_or_verify(out, files, verify=False)
        except FileExistsError:
            return None
        return label

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(publish, (b"A", b"B")))
    assert results.count(None) == 1
    winner = next(label for label in results if label)
    assert {path.name for path in out.iterdir()} == {"tasks.jsonl", "episodes.jsonl", "manifest.json"}
    assert all(path.read_bytes() == winner for path in out.iterdir())
    with pytest.raises(FileExistsError):
        execution._save_or_verify(out, {}, verify=False)


@pytest.fixture(scope="module")
def verified():
    from src.rl_v3.sandbox import is_bwrap_available
    from src.runtime_config import DONOR_DIR

    if not (DONOR_DIR / "tokenizer.json").is_file() or not is_bwrap_available(execution.SANDBOX_PYTHON):
        pytest.skip("requires the donor tokenizer and training sandbox")
    return execution._artifacts(DONOR_DIR, execution.DEFAULT_SEED)


def test_real_episodes_have_exact_roles_masks_and_rewards(verified):
    import numpy as np
    from src.rl_v3.targeted_replay import _failure_length
    from src.rlvr_verifiers import score_verifiable_task

    tasks = map(json.loads, verified["tasks.jsonl"].splitlines())
    records = map(json.loads, verified["episodes.jsonl"].splitlines())
    for p, task, record in zip(execution.problems(), tasks, records, strict=True):
        assert task == p.task() and record["task_id"] == task["task_id"]
        row = record["row"]
        assert row["authoring"] == "verified_programmatic_template" and "teacher" not in row
        assert row["capability_level"] == "L3" and row["track"] == "math_tir"
        messages = record["messages"]
        roles = ["system", "user"] + ["assistant", "tool"] * (2 if p.error_subtype else 1) + ["assistant"]
        assert [msg["role"] for msg in messages] == roles
        assert messages[-2]["content"] == task["ground_truth"] == str(p.answer)
        final = messages[-1]["content"]
        assert final == rf"\boxed{{{p.answer}}}" and score_verifiable_task(task, final) == 1
        for wrong in (str(p.answer + 1), final + " " + final, "result = 0\n" + final):
            assert score_verifiable_task(task, wrong) == 0
        if p.answer.denominator > 1:
            assert score_verifiable_task(task, f"{2 * p.answer.numerator}/{2 * p.answer.denominator}") == 0
        if p.error_subtype:
            assert messages[2]["loss"] is False and messages[3]["content"].startswith("Traceback (")
            assert messages[3]["content"].splitlines()[-1].startswith("TypeError: ")
            assert p.failed_code("TypeError") != p.code
        ids = record["input_ids"]
        assert len(ids) <= 4096 and not {248068, 248069}.intersection(ids)
        role_ids = {"system": 8678, "user": 846, "assistant": 74455, "tool": 13766}
        cursor = 0
        expected_mask = [False] * len(ids)
        ranges = []
        failure_size = 0
        for i, role in enumerate(roles):
            assert ids[cursor:cursor + 3] == [248045, role_ids[role], 198]
            start = cursor + 3
            end = ids.index(248046, start)
            assert ids[end + 1] == 198
            if role == "assistant":
                assert end + 1 - start < 256
                if i == 2 and p.error_subtype:
                    assert row["failure_ranges"] == [[start, end]]
                    failure_size = end + 1 - start
                else:
                    ranges.append([start, end + 1])
                    expected_mask[start:end + 1] = [True] * (end + 1 - start)
            cursor = end + 2
        assert cursor == len(ids) and len(ranges) == 2 and ranges == row["supervised_ranges"]
        assert record["target_mask"] == expected_mask
        saved = dict(row, offset=0, tokens=len(ids))
        assert _failure_length(saved, np.array(ids, dtype=np.uint32)) == failure_size


def test_rejects_substituted_program_receipt_and_failure_mask(tmp_path, verified):
    out = tmp_path / "candidate"
    execution._save_or_verify(out, verified, verify=False)
    execution._save_or_verify(out, verified, verify=True)
    for mutation in ("constant", "receipt", "loss"):
        records = list(map(json.loads, verified["episodes.jsonl"].splitlines()))
        record = next(r for r in records if r["row"].get("failure_ranges"))
        messages = record["messages"]
        if mutation == "constant":
            from tools.phase2b_sources import format_tool_call_block
            answer = messages[-2]["content"]
            messages[-3]["content"] = format_tool_call_block("run_python", {"code": f"print('{answer}')"})
        elif mutation == "receipt":
            messages[3]["content"] = "TypeError: synthetic receipt"
        else:
            close = record["row"]["failure_ranges"][0][1]
            record["target_mask"][close] = True
        data = b"".join(map(execution._json_line, records))
        (out / "episodes.jsonl").write_bytes(data)
        manifest = json.loads(verified["manifest.json"])
        manifest["sha256"]["episodes.jsonl"] = hashlib.sha256(data).hexdigest()
        (out / "manifest.json").write_bytes(execution._json_line(manifest))
        with pytest.raises(ValueError, match="episodes.jsonl"):
            execution._save_or_verify(out, verified, verify=True)

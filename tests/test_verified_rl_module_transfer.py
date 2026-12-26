# SPDX-License-Identifier: Apache-2.0

"""Solve the public module contracts independently and replay their encoded repairs."""

from collections import Counter
import random
import re
import shutil
from types import SimpleNamespace

import pytest

from src.rl_v3.envs import parse_chatml_tool_call
from src.rl_v3.sandbox import is_bwrap_available, run_sandboxed_python
from tests.test_rl_v3_curriculum import _release
from tests.test_verified_rl_harness import _sft_turns
from tests.test_verified_rl_module_retry import _patched_files
from tests.test_verified_rl_python_retry import _capture_masks
from tests.test_verified_rl_recovery import _Tokenizer
from tools import verified_rl_demos, verified_rl_module_transfer as transfer


def _cases(prompt, count=32):
    """Derive the parameters from the rendered question, including both clipping limits."""
    rng = random.Random(prompt)
    if "bounds.clip" in prompt:
        lo, hi, left, right = map(int, re.findall(r"-?\d+", prompt))
        assert (lo, hi) == (left, right) and lo < hi
        data = [(hi - 1, hi + 2), (lo - 1, lo + 4), (lo + 2, lo + 6), (lo, lo), (hi, lo)]
        data += [(rng.randint(lo - 8, hi + 8), rng.randint(lo - 8, hi + 8)) for _ in range(30)]
        helper = {pair: (max(lo, pair[0]), min(hi, pair[1])) for pair in data}

        def total(rows):
            return sum(any(a <= minute < b for a, b in rows) for minute in range(lo, hi))

    elif "ledger.post" in prompt:
        credit, debit = map(int, re.findall(r"\d+", prompt))
        data = [("A", debit), ("a", 0), ("A", -credit), ("", 1), ("", 1), ("点", -3)]
        data += [(rng.choice(["A", "a", "点", "", " "]), rng.randint(-12, 12)) for _ in range(30)]
        helper = {(n,): credit * max(n, 0) + debit * min(n, 0) for _, n in data}

        def total(rows):
            return {key: sum(helper[(n,)] for name, n in rows if name == key) for key, _ in rows}

    elif "labels.clean" in prompt:
        marker = re.search(r"one leading '(.)'", prompt)[1]
        data = ["Z", "", marker, "  " + marker * 2 + "Straße", "a", "z", "\u2003İ", "Σ", "ς"]
        data += ["".join(rng.choices(" \t\nßäA点" + marker * 4, k=rng.randrange(12))) for _ in range(30)]
        helper = {}
        for text in data:
            value = text.strip()
            if value.startswith(marker):
                value = value[1:]
            helper[(text,)] = value.strip().casefold()

        def total(rows):
            result = []
            for text in rows:
                label = helper[(text,)]
                if label and label not in result:
                    result.append(label)
            return result

    else:
        assert "fields.escape" in prompt
        sep = re.search(r"separator '(.)'", prompt)[1]
        data = ["Z", "", sep, "\\", sep + "\\", "\\" + sep, "点", "Z", ""]
        data += ["".join(rng.choices(" \nß\\" + sep, k=rng.randrange(12))) for _ in range(30)]
        helper = {(s,): "".join(("\\" if c in (sep, "\\") else "") + c for c in s) for s in data}

        def total(rows):
            return sep.join(helper[(s,)] for s in rows)

    rows = [[], data[:3], data, data[::-1], [data[0]] * 3]
    rows.extend(rng.choices(data, k=rng.randint(0, 15)) for _ in range(count))
    return helper, [(sample, total(sample)) for sample in rows]


def test_reject_duplicate_replay_and_training_overlap(tmp_path):
    examples = list(transfer._examples())
    task = examples[0][2]
    base = SimpleNamespace(pools={})
    _release(tmp_path, [dict(task, task_id="other", template_id="other")])
    with pytest.raises(ValueError, match="overlaps"):
        transfer._check_sources(tmp_path, base, examples)
    _release(tmp_path, [])
    with pytest.raises(ValueError, match="duplicate"):
        transfer._check_sources(tmp_path, base, [*examples, examples[0]])
    base.pools["sft_retry"] = [{"instance": task["task_id"]}]
    with pytest.raises(ValueError, match="already present"):
        transfer._check_sources(tmp_path, base, examples)


@pytest.mark.skipif(not is_bwrap_available(), reason="needs the training sandbox")
def test_starter_and_partial_repairs_have_counterexamples(tmp_path):
    for _, _, task in transfer._examples():
        payload = task["verifier_payload"]
        starter, fixed = payload["starter_files"], payload["reference_files"]
        module, function = re.search(r"(\w+)\.(\w+)\(", task["prompt"]).groups()
        helper = module + ".py"
        calls, samples = _cases(task["prompt"])
        checks = [payload["boundary_check"], payload["public_test_code"], payload["test_code"]]
        probe = f"""import ast, contextlib, io, os, sys
sys.path.insert(0, os.getcwd())
from {module} import {function}
from solution import total
calls, examples, checks = ast.literal_eval(sys.stdin.read())
print(all({function}(*args) == want for args, want in calls.items()))
print(all(total(rows) == want for rows, want in examples))
for check in checks:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(check, dict(total=total))
    except AssertionError:
        print(False)
    else:
        print(True)
"""
        for repaired in (set(), {helper}, {"solution.py"}, set(fixed)):
            for name in starter:
                (tmp_path / name).write_text(fixed[name] if name in repaired else starter[name])
            result = run_sandboxed_python(
                ["-c", probe], workspace_dir=tmp_path, input_text=repr((calls, samples, checks)),
            )
            assert result.returncode == 0, result.stderr
            complete = str(len(repaired) == 2)
            expected = [str(helper in repaired), complete] + [complete] * len(checks)
            assert result.stdout.splitlines() == expected, (task["task_id"], repaired)


def _check_sft(tok, task, ids, row, mask):
    turns = list(_sft_turns(tok, task, ids))
    calls = [parse_chatml_tool_call(turn[2]) for turn in turns[:-1]]
    retry = row["recovery_kind"] == "module_transfer_retry"
    failed = [0, 3] if retry else [0]
    assert row["failure_origin"] == ("partial_public_test" if retry else "initial_public_test")
    sequence = ["run_tests", "read_file", "edit_file"]
    if retry:
        sequence.append("run_tests")
    assert [call.name for call in calls] == sequence + ["read_file", "edit_file", "run_python", "run_tests"]
    spans = [(lo, hi) for i, (lo, hi, _, _) in enumerate(turns) if i not in failed]
    errors = [(turns[i][0], turns[i][1] - 1) for i in failed]
    assert list(map(tuple, row["failure_ranges"])) == errors
    assert row["failure_tokens"] == [hi - lo for lo, hi in errors]
    assert list(map(tuple, row["supervised_ranges"])) == spans
    assert [i for i, keep in enumerate(mask) if keep] == [i for lo, hi in spans for i in range(lo, hi)]
    assert max(hi - lo for lo, hi, _, _ in turns) <= row["turn_limit"]
    for i in failed:
        assert "AssertionError" in turns[i][3]
        assert re.findall(r'File "([^"]+)"', turns[i][3]) == ["/workspace/smoke_check.py"]
    assert turns[-3][3] == "Boundary checks passed."
    assert turns[-2][3] == "Public smoke test passed."
    assert turns[-1][2].endswith("Boundary checks and public tests pass.")
    files = task["verifier_payload"]["starter_files"].copy()
    for i, call in enumerate(calls):
        if call.name == "edit_file":
            args = call.arguments
            path, old = args["path"], args["old_text"]
            assert path == calls[i - 1].arguments["path"] and old in turns[i - 1][3]
            assert files[path].count(old) == 1
            files[path] = files[path].replace(old, args["new_text"])
    return files, calls[-2].arguments["code"]


@pytest.mark.skipif(not is_bwrap_available() or not shutil.which("patch"), reason="needs sandbox and GNU patch")
def test_first_diagnosis_retry_masks_and_complete_documents(tmp_path, monkeypatch):
    _release(tmp_path, [])
    tok = _Tokenizer()
    tok.eos_token_id = tok.convert_tokens_to_ids("<|endoftext|>")
    masks = _capture_masks(monkeypatch, verified_rl_demos)
    tasks = {task["task_id"]: task for _, _, task in transfer._examples()}
    assert len(tasks) == len({task["prompt"] for task in tasks.values()}) == 36
    counts = Counter()

    def collect(pool, source, sample_id, ids, **row):
        task = tasks.pop(row["instance"])
        payload = task["verifier_payload"]
        kind = row["recovery_kind"]
        assert sample_id == f"{kind}:{task['task_id']}"
        assert source == row["original_source"] == task["source_dataset"]
        assert row["authoring"] == "verified_programmatic_template" and "teacher" not in row
        assert row["tool_checked"] and row["generation"] == task["generation"]
        assert payload["test_code"] not in tok.decode(ids) and "atsa_rlv3_ws_" not in tok.decode(ids)
        counts[task["template_id"], pool, kind] += 1
        if pool == "cpt_patch":
            assert ids[-1] == tok.eos_token_id and tok.eos_token_id not in ids[:-1]
            assert "supervised_ranges" not in row
            folder = tmp_path / f"patch-{len(tasks)}"
            folder.mkdir()
            files, check = _patched_files(folder, task, tok.decode(ids[:-1]))
            for name, content in files.items():
                assert (folder / name).read_bytes() == content.encode()
        else:
            files, check = _check_sft(tok, task, ids, row, masks.pop(tuple(ids)))
        assert files == payload["reference_files"] and check == payload["boundary_check"]

    transfer.write_module_transfer_demos(tmp_path, SimpleNamespace(pools={}), tok, collect)
    assert not tasks
    distribution = {("sft_edit", "clean"): 4, ("sft_retry", "retry"): 2, ("cpt_patch", "cpt"): 3}
    assert counts == {
        (f"swe_workspace.{family}", pool, f"module_transfer_{kind}"): n
        for family in ("coverage", "ledger", "labels", "fields")
        for (pool, kind), n in distribution.items()
    }

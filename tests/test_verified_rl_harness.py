# SPDX-License-Identifier: Apache-2.0

"""Check file-based demonstrations against the problem text and the live environment."""

from collections import Counter
from contextlib import closing
from itertools import product
import json
import random
import re

import pytest

from src.agentic_rl import HarnessSpec, parse_harness_action
from src.rl_v3.envs import SharedRLToolResources, build_track_prompt_ids
from src.rl_v3.sandbox import is_bwrap_available
from tests.test_verified_rl_multifile import _write_release
from tests.test_verified_rl_recovery import _Tokenizer
from tools import verified_rl_harness as harness
from tools.build_verified_rl_tasks import generated_task


TRACK = "agentic_ood_harness"
FAMILIES = ("read", "lookup", "last", "maximum", "sum", "count", "inventory", "dispatch", "rebill")
PROTOCOLS = ("json_function", "xml_tag", "fenced_directive")
PERSONAS = ("linux_posix", "windows_powershell")
KINDS = ("ood_clean", "ood_repair", "ood_cpt")


def _solve(prompt, inputs, update=None):
    """Only use the public question and the files made available to the agent."""
    key = re.search(r"Read key '([^']+)'", prompt)[1]
    values = inputs[key]
    if "single integer" in prompt or "that exact key" in prompt:
        return None, values
    if "final item" in prompt:
        return None, values[-1]
    if "maximum item" in prompt:
        return None, sorted(values)[-1]
    if "add up" in prompt:
        return None, sum(values)
    if "greater than 20" in prompt:
        return None, len([value for value in values if value > 20])
    if "stock counts" in prompt:
        return sum(values), sum(values + update)
    if "size at least 10" in prompt:
        orders = [value for value in values if value >= 10]
        return len(orders), sum(max(update) for _ in orders)
    assert "discounting each list item by 1" in prompt
    total = sum(values) - len(values)
    return total, total - sum(update)


def _sft_turns(tok, task, ids):
    """Recover action spans including their end markers, independently of loss metadata."""
    ids = list(ids)
    prefix = build_track_prompt_ids(tok, task)
    assert ids[:len(prefix)] == prefix
    end = tok.convert_tokens_to_ids("<|im_end|>")
    newline = tok.encode("\n", add_special_tokens=False)
    start = len(prefix)
    while True:
        stop = ids.index(end, start) + 1
        action = tok.decode(ids[start:stop - 1], skip_special_tokens=False)
        if ids[stop:] == newline:
            yield start, stop, action, None
            return
        tool = tok.encode("\n<|im_start|>tool\n", add_special_tokens=False)
        assert ids[stop:stop + len(tool)] == tool
        observation = stop + len(tool)
        after = ids.index(end, observation) + 1
        yield start, stop, action, tok.decode(ids[observation:after - 1], skip_special_tokens=False)
        assistant = tok.encode("\n<|im_start|>assistant\n", add_special_tokens=False)
        assert ids[after:after + len(assistant)] == assistant
        start = after + len(assistant)


def test_harness_balances_distinct_jobs_and_checks_their_answers(tmp_path):
    rng = random.Random(1705)
    jobs = [generated_task("train", TRACK, family, index, 20261225)
            for family in FAMILIES for index in rng.sample(range(10000), 96)]
    for task in jobs:
        job = task["verifier_payload"]["tool_job"]
        stage, answer = _solve(task["prompt"], job["input"], job.get("update"))
        assert (str(stage) if stage is not None else None) == job.get("stage")
        assert str(answer) == task["ground_truth"]
    _write_release(tmp_path, jobs)
    selected = list(harness._select(tmp_path))
    assert len({task["prompt"] for _, task, _ in selected}) == len(selected) == 162
    cells = Counter((family, task["ood_harness"]["protocol"], task["ood_harness"]["os_persona"], kind)
                    for family, task, kind in selected)
    assert cells == Counter(product(FAMILIES, PROTOCOLS, PERSONAS, KINDS))


def test_harness_rejects_held_out_tampered_and_missing_jobs(tmp_path):
    task = generated_task("train", TRACK, "inventory", 0, 20261225)
    _write_release(tmp_path, [task], overlap=True)
    with pytest.raises(ValueError, match="evaluation"):
        list(harness._select(tmp_path))
    _write_release(tmp_path, [task])
    with pytest.raises(ValueError, match="insufficient"):
        list(harness._select(tmp_path))
    task["verifier_payload"]["tool_job"]["update"][0] += 1
    _write_release(tmp_path, [task])
    with pytest.raises(ValueError, match="provenance"):
        list(harness._select(tmp_path))


@pytest.mark.parametrize("family", FAMILIES)
def test_repair_labels_only_successful_actions_on_changed_inputs(family):
    if not is_bwrap_available():
        pytest.skip("requires the training sandbox")
    task = generated_task("train", TRACK, family, 1, 20261225)
    job = task["verifier_payload"]["tool_job"]
    # Reverse the distractor order, hit both equality boundaries and change the update.
    values = 137 if family in ("lookup", "read") else [10, 9, 20, 21, 20, 7]
    job["input"] = {"reserve": 110, job["key"]: values, "backup": 111}
    if job["mode"] == "staged":
        job["update"] = [3, 6, 1]
    stage, answer = _solve(task["prompt"], job["input"], job.get("update"))
    if stage is not None:
        job["stage"] = str(stage)
    task["ground_truth"] = str(answer)
    tok = _Tokenizer()
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        pool, ids, meta = harness._example(family, task, "ood_repair", tok, resources)
    assert pool == "sft_retry" and meta["recovery"] and not meta["direct_answer"]
    turns = list(_sft_turns(tok, task, ids))
    assert len(turns) == (4 if stage is not None else 3)
    lo, hi, _, failure = turns[0]
    assert ("Incorrect stage.txt." if stage is not None else "KeyError") in failure
    assert meta["failure_ranges"] == [(lo, hi - 1)]
    assert meta["failure_tokens"] == [hi - lo - 1]
    assert list(meta["supervised_ranges"]) == [(lo, hi) for lo, hi, _, _ in turns[1:]]
    spec = HarnessSpec(**task["ood_harness"])
    for lo, hi, action, observation in turns:
        assert hi - lo <= 512
        parsed = parse_harness_action(action, spec)
        if observation is None:
            assert (parsed.kind, parsed.raw_tool_name, parsed.payload) == (
                "submit_answer", spec.submit_tool_name, str(answer),
            )
        else:
            assert (parsed.kind, parsed.raw_tool_name) == ("run_python", spec.run_tool_name)
            assert observation.startswith("[Sandbox Output]\n")
    assert turns[-2][3].splitlines()[1] == str(answer)
    assert json.dumps(job["input"]) not in tok.decode(ids)
    if stage is not None:
        assert "Stage accepted" in turns[1][3] and "Report accepted" in turns[2][3]
        assert json.dumps(job["update"]) not in tok.decode(ids)


@pytest.mark.parametrize("family", ("lookup", "dispatch"))
def test_clean_cpt_preserves_executable_calls_and_live_feedback(family):
    if not is_bwrap_available():
        pytest.skip("requires the training sandbox")
    # Run a common test fixture twice so the document can be compared with the actual chat.
    task = generated_task("train", TRACK, family, 2, 20261225)
    tok = _Tokenizer()
    tok.eos_token_id = tok.convert_tokens_to_ids("<|endoftext|>")
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        pool, ids, meta = harness._example(family, task, "ood_clean", tok, resources)
        doc_pool, doc, doc_meta = harness._example(family, task, "ood_cpt", tok, resources)
    assert pool == "sft_retry" and not meta["recovery"] and "failure_ranges" not in meta
    turns = list(_sft_turns(tok, task, ids))
    assert list(meta["supervised_ranges"]) == [(lo, hi) for lo, hi, _, _ in turns]
    assert doc_pool == "cpt_patch" and not doc_meta
    assert doc[-1] == tok.eos_token_id and tok.eos_token_id not in doc[:-1]
    spec = HarnessSpec(**task["ood_harness"])
    parts = tok.decode(doc[:-1]).split("\n\n")
    assert parts[:2] == [task["prompt"], f"{spec.protocol} / {spec.os_persona}"]
    blocks = parts[2:-1]
    for _, _, action, observation in turns[:-1]:
        block, feedback, *blocks = blocks
        parsed = parse_harness_action(action, spec)
        assert parsed.kind == "run_python" and feedback == observation
        assert block == f"{spec.run_tool_name}\n```python\n{parsed.payload}\n```"
    job = task["verifier_payload"]["tool_job"]
    stage, answer = _solve(task["prompt"], job["input"], job.get("update"))
    assert blocks == ([] if stage is None else [f"stage.txt\n{stage}", f"report.txt\n{answer}"])
    assert parts[-1] == f"Submission\n{turns[-1][2]}"
    assert parse_harness_action(turns[-1][2], spec).payload == str(answer)

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CPU oracles for H2 replay filtering, isolation, loss positions and exact resume."""

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.rl_v3 import targeted_replay as replay
from src.rl_v3.envs import MATH_STEM_SYSTEM_PROMPT, parse_chatml_tool_call
from tools import prepare_targeted_replay as prepare
from tools.phase2b_sources import format_tool_call_block


def test_paper_holdout_excludes_all_versions_and_validation_sources(tmp_path, monkeypatch):
    validation = [
        {"sample_id": "brokenarxiv-0926/tir:4:teacher:0:46", "source_dataset": "brokenarxiv-0926", "messages": []},
        {"sample_id": "longtail-swe-opus55/teacher__run-1__org__repo-7", "source_dataset": "longtail-swe-opus55",
         "messages": []},
        {"sample_id": "pb-traj-opus/testgen:org__other.4242", "source_dataset": "pb-traj-opus", "messages": []},
    ]
    (tmp_path / "val.jsonl").write_text("\n".join(map(json.dumps, validation)))
    evaluation = tmp_path / "eval.jsonl"
    evaluation.write_text(json.dumps({"task_id": "fixed", "prompt": "Solve 2x+4=8."}))
    rows = {
        "arxivmath-0626": [{"source": "2606.00001"}], "arxivmath-1026": [{"source": "2610.00002"}],
        "arxivlean-0926": [{"source": "2609.00003"}],
        "brokenarxiv-0926": [{"source": "2609.00004v3", "problem_idx": "4"}],
    }
    monkeypatch.setattr(prepare, "_rows", lambda root, source, columns: rows[source])
    blocked, questions, papers = prepare._held_out(tmp_path, evaluation, tmp_path)
    assert blocked == {"fixed", "org__repo-7", "org__other.4242", validation[0]["sample_id"]}
    assert papers == {"2606.00001", "2610.00002", "2609.00003", "2609.00004"}
    assert questions & prepare._problem_keys("Solve 7x+2=9.")
    rows["brokenarxiv-0926"] = []
    with pytest.raises(ValueError, match="unresolved validation"):
        prepare._held_out(tmp_path, evaluation, tmp_path)


def test_math_ground_truth_matches_box_and_teacher(monkeypatch, tmp_path):
    answer = "A full derivation with substitution x=3 and y=4. " * 12 + r"\boxed{(3,4)}"
    candidate = {"problem_idx": "7", "model_config": "openai/gpt-63-astra", "model_name": "GPT-6.3 Astra (max)",
                 "idx_answer": 0, "correct": 1, "source": "2609.00001", "problem": "Solve the system.",
                 "answer": answer, "parsed_answer": answer, "gold_answer": r"\(\left(3, 4\right)\)"}
    rows = [candidate]
    for change in ({"gold_answer": "(34)"}, {"gold_answer": "(3,-4)"}, {"correct": 0},
                   {"source": "2604.00001"}, {"source": "2609.00002v1"}, {"model_config": "unapproved"},
                   {"model_name": "unknown"}, {"parsed_answer": ""}, {"problem": "Use the attached figure."},
                   {"problem": "<think>hidden</think>"},
                   {"answer": "This is not proved. " + answer, "parsed_answer": "This is not proved. " + answer}):
        rows.append({**candidate, **change, "problem_idx": str(10 + len(rows))})
    monkeypatch.setattr(prepare, "_rows", lambda root, source, columns: rows if source == "arxivmath-0926" else [])
    solutions = prepare._math_sources(tmp_path, {"2609.00002"}, set())
    assert list(solutions) == [("arxivmath-0926", "7", "openai_gpt-63-astra", "0")]
    assert next(iter(solutions.values()))["final_box"]


def test_swe_requires_complete_execution_and_retry_requires_h2_date():
    model = "gpt-6.1-sol"
    evidence = {"implementation_patch_applied": True, "test_execution_completed": True,
                "test_execution_timed_out": False, "test_exit_code": 0}
    task = {"trajectory_id": "traj", "instance_id": "i", "participant": {"model": model},
            "evaluation": {"resolved": True, "evaluation_matches_selected": True, "saved_execution_evidence": evidence}}
    row = {"trajectory_id": "traj", "instance_id": "i", "task_month": "2026-07", "model_patch": "delta",
           "model": model, "canonical_model": model, "resolved": 1, "initial_statement_matches_release": True,
           "trajectory": json.dumps(task), "exit_status": "submit"}
    assert prepare._verified_repair(row, model)
    assert not prepare._verified_repair({**row, "task_month": "2026-06"}, model)
    for change in ({"implementation_patch_partial": True}, {"test_execution_timed_out": True},
                   {"test_execution_completed": False}, {"failed_graded_tests_count": 1}, {"test_exit_code": 1}):
        task["evaluation"]["saved_execution_evidence"] = {**evidence, **change}
        assert not prepare._verified_repair({**row, "trajectory": json.dumps(task)}, model)
    info = {"model": "gpt-6.3-astra", "reasoning": "high", "exit_status": "ok", "returncode": 0,
            "started_at": "2026-12-12T00:01:01+0100", "finished_at": "2026-12-12T00:01:02+0100"}
    assert prepare._retry_date({"info": info, "instance_id": "i"}, "i") == "2026-12-12"
    for change in ({"started_at": "2026-06-30T23:59:59+0100"}, {"finished_at": "2026-12-26T01:01:00+0100"},
                   {"finished_at": "2026-12-12T00:01:00+0100"}, {"model": "unknown"}, {"returncode": 1}):
        assert prepare._retry_date({"info": {**info, **change}, "instance_id": "i"}, "i") is None


def test_retry_only_supervises_a_successful_related_correction():
    def command(text):
        return {"role": "assistant", "content": format_tool_call_block("bash_terminal", {"command": text}, "id")}

    def output(code):
        return {"role": "tool", "content": f"[id=id]\n<returncode>{code}</returncode>\n<output>log</output>"}

    turns = [{"role": "user", "content": "Compile the project."}, command("make fast"), output(2),
             command("make build"), output(0)]
    options = {"retry": True, "files": set(), "successes": {"id": "make build"}, "project": ""}
    position, window = next(prepare._trajectory_windows(turns, **options))
    assert position == 3 and window[2]["loss"] is False and window[3]["content"] == "[exit code 2]\nlog"
    assert '"name":"bash"' in window[-1]["content"] and '"id"' not in window[-1]["content"]
    assert parse_chatml_tool_call(window[-1]["content"]).arguments == {"command": "make build"}
    for index, change in ((2, output(0)), (4, output(1)), (3, command("make fast")),
                          (3, command("make build || true")), (3, command("pwd")),
                          (3, command("make build; echo result=$?")), (3, command("grep make Makefile"))):
        other = turns.copy()
        other[index] = change
        if index == 3:
            options["successes"]["id"] = parse_chatml_tool_call(change["content"]).arguments["command"]
        assert not list(prepare._trajectory_windows(other, **options))


def test_math_replay_uses_production_prompt_and_paper_disjoint_pools(monkeypatch):
    def episode(tokenizer, messages):
        if messages[0]["role"] == "system":
            assert messages[0]["content"] == MATH_STEM_SYSTEM_PROMPT
        else:
            assert r"\boxed{...}" in messages[0]["content"]
        assert messages[-1]["role"] == "assistant"
        return SimpleNamespace(input_ids=(7, 8, 9), target_mask=(False, True, True), supervised_ranges=((1, 3),))

    monkeypatch.setattr(prepare, "encode_assistant_only_episode", episode)
    tokenizer = SimpleNamespace(eos_token_id=0, encode=lambda *args, **kwargs: [4, 5])
    items = {str(i): [{"problem": "Question", "answer": f"Derivation {i}", "source": "arxivmath-0926",
                      "sample_id": str(i), "teacher": "openai/gpt-63-astra", "final_box": True}] * 2
             for i in range(8)}
    seen = {}

    def collect(pool, source, sample_id, tokens, **kwargs):
        assert kwargs["paper_id"] not in seen
        seen[kwargs["paper_id"]] = (pool, kwargs.get("direct_answer"))

    prepare._write_math(tokenizer, items, random.Random(42), collect)
    assert len(seen) == 8
    assert list(seen.values()).count(("sft_math", False)) == list(seen.values()).count(("sft_math", True)) == 3
    assert list(seen.values()).count(("cpt_math", None)) == 2


def test_only_successful_implementation_commands_are_supervised():
    events = [
        {"type": "tool_call", "tool_call_id": key, "tool": "bash_terminal", "input": {"command": command}}
        for key, command in (("ok", "sed -i s/x/y/ app.py"), ("failed", "sed -i s/a/b/ app.py"), ("missing", "pwd"))
    ]
    events.extend([{"type": "tool_result", "tool_call_id": "ok", "status": "success"},
                   {"type": "tool_result", "tool_call_id": "failed", "status": "error"}])
    assert prepare._successful_edits(events) == {"ok": "sed -i s/x/y/ app.py"}
    command = "cd /my-repo/source && sed -i s/x/y/ app.py"
    text, original = prepare._bash_action(format_tool_call_block("bash_terminal", {"command": command}), "my-repo")
    assert original == command
    assert parse_chatml_tool_call(text).arguments == {"command": "cd /workspace/source && sed -i s/x/y/ app.py"}


def test_fixed_budget_replay_cursor_resume_and_mask_oracle(tmp_path, monkeypatch):
    pools = {}
    raw = []
    names = ("sft_math", "sft_edit", "sft_retry", "cpt_math", "cpt_patch")
    for n, name in enumerate(names, 1):
        records = []
        for i, size in enumerate((1349, 2400, 1990, 4096, 3000)):
            record = {"offset": len(raw), "tokens": size, "source": name}
            if name.startswith("sft"):
                record["supervised_ranges"] = [[size - 5, size - 1]]
            records.append(record)
            raw.extend([n * 10000 + i * 100 + (j % 100) for j in range(size - 1)] + [0])
        pools[name] = records
    np.array(raw, dtype=np.uint32).tofile(tmp_path / "tokens.bin")
    meta = {"pools": pools, "eos_id": 0, "schema": replay.REPLAY_SCHEMA}
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    assert replay.TargetedReplay.restore(None, None, 0) is None
    stream = replay.TargetedReplay.restore(tmp_path, None, 0)
    monkeypatch.setattr(replay, "build_packed_metadata", lambda lengths, dev: lengths)

    def schedule(lengths, mask, target_mask_cpu):
        assert sum(lengths) == len(mask) and mask.tolist() == target_mask_cpu.tolist()
        return mask.nonzero().flatten().tolist()

    monkeypatch.setattr(replay, "build_sweep2_schedule", schedule)
    cpu = torch.device("cpu")
    cursors = dict.fromkeys(names, 0)

    def oracle(name):
        ids, lengths, predictors, targets = [], [], [], []
        for _ in range(len(pools[name])):
            index = cursors[name]
            record = pools[name][index]
            start, count = record["offset"], record["tokens"]
            if len(ids) + count > 4096:
                break
            if name.startswith("sft"):
                for j in range(count - 5, count - 1):
                    predictors.append(len(ids) + j - 1)
                    targets.append(raw[start + j])
            lengths.append(count)
            ids.extend(raw[start : start + count])
            cursors[name] = (index + 1) % len(pools[name])
        return ids, lengths, predictors, targets

    for step in range(80):
        if step in (1, 5, 32, 61):
            stream = replay.TargetedReplay.restore(None, stream.state_dict(), 0)
        pair = stream.next_pair(cpu)
        if step % 2:
            assert pair is None and not stream.last_batch
            continue
        sft, chunk = pair
        sft_name = ("sft_math", "sft_edit", "sft_math", "sft_retry")[step % 8 // 2]
        cpt_name = "cpt_math" if step % 4 == 0 else "cpt_patch"
        assert (sft[0].tolist(), sft[1], sft[2], sft[3].tolist()) == oracle(sft_name)
        ids, lengths, _, _ = oracle(cpt_name)
        assert chunk.tolist() == ids
        assert stream.last_batch[cpt_name]["targets"] == len(ids) - len(lengths)
        assert stream.last_batch[sft_name]["targets"] == len(sft[-1])
        assert stream.cursors == cursors
    with pytest.raises(ValueError, match="cursor"):
        stream.load_state_dict({**stream.state_dict(), "cursors": {}})
    with pytest.raises(ValueError, match="inventory"):
        stream.load_state_dict({**stream.state_dict(), "inventory": {}})
    meta["pools"]["sft_math"][0]["supervised_ranges"] = [[0, 12]]
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="target span"):
        replay.TargetedReplay(tmp_path, 0)


def test_transfer_migration_preserves_draws_and_uses_training_only(tmp_path):
    base = tmp_path / "base"
    transfer = tmp_path / "transfer"
    names = ["sft_math", "sft_edit", "sft_retry", "cpt_math", "cpt_patch"]
    topics = ("quantitative", "graph", "science")
    pools = {}
    tokens = []
    for path, extra in [(base, names), (transfer, [f"{kind}_{t}" for t in topics for kind in ("sft", "cpt")])]:
        path.mkdir()
        for name in extra:
            pools[name] = []
            for _ in range(2):
                row = {"source": name, "offset": len(tokens), "tokens": 4}
                if name.startswith("sft_"):
                    row["supervised_ranges"] = [[2, 4]]
                pools[name].append(row)
                tokens.extend([1, 2, 3, 0])
        np.array(tokens, dtype=np.uint32).tofile(path / "tokens.bin")
        info = {"schema": replay.REPLAY_SCHEMA, "eos_id": 0, "pools": pools}
        (path / "manifest.json").write_text(json.dumps(info))

    stream = replay.TargetedReplay(base, 0)
    stream.cursors["sft_math"] = 1
    stream.draws = 16
    state = stream.state_dict()
    with pytest.raises(ValueError, match="inventory"):
        replay.TargetedReplay.restore(transfer, state, 0)
    live = replay.TargetedReplay.restore(transfer, state, 0, extend=True)
    assert live.draws == 16 and live.cursors["sft_math"] == 1
    assert all(live.cursors[name] == 0 for name in pools if name != "sft_math")
    task = {"source_kind": "derived_graph", "split": "train"}
    for _ in range(9):
        live.record_outcome(task, [0] * 6)
    live.record_outcome({**task, "split": "eval"}, [0] * 6)
    live.draws = 17
    assert live._pair() == ("sft_math", "cpt_math")
    live.record_outcome(task, [0] * 6)
    assert live._pair() == ("sft_graph", "cpt_graph")
    live = replay.TargetedReplay.restore(None, live.state_dict(), 0)
    assert live._pair() == ("sft_graph", "cpt_graph")
    live.record_outcome(task, [0, 1, 0, 0, 0, 0])
    assert live._pair() == ("sft_math", "cpt_math")
    for topic in topics:
        for _ in range(12):
            live.record_outcome({**task, "source_kind": "derived_" + topic}, [0] * 6)
    # Draws 1, 5, 9 and 13 are reserved. Draw 17 rotates when all three need help.
    for cycle, remedial in enumerate(topics):
        schedule = ["quantitative", "edit", "graph", "retry", "science", "edit", "math", "retry",
                    remedial, "edit"]
        if cycle == 1:
            schedule[1::2] = ["retry", "edit", "retry", "edit", "retry"]
        for index, topic in enumerate(schedule):
            live.draws = 20 * cycle + 2 * index + 1
            cpt = "patch" if topic in ("edit", "retry") else topic
            assert live._pair() == ("sft_" + topic, "cpt_" + cpt)
    with pytest.raises(ValueError, match="streaks"):
        replay.TargetedReplay.restore(None, {**live.state_dict(), "all_wrong": {}}, 0)
    del live
    tokens[2] = 4
    np.array(tokens, dtype=np.uint32).tofile(transfer / "tokens.bin")
    with pytest.raises(ValueError, match="original records"):
        replay.TargetedReplay.restore(transfer, state, 0, extend=True)

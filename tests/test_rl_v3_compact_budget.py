# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Independent caps for public, single-module Git training workspaces."""

import random
import sys
from types import SimpleNamespace
import unicodedata

import pytest
import torch

from src.rl_v3.rollout import task_turn_tokens
from stages.stage4_rl import train_unified_rl as trainer
from tests.test_rl_v3_curriculum import _task
from tests.test_rl_v3_evaluation import _checkpoint


def _git(name, code="return 0"):
    task = _task(name, "swe_workspace")
    task["source_kind"] = "upstream_git_fix"
    task["verifier_payload"] = {"starter_files": {"solution.py": code}}
    return task


def _public_limit(task):
    """Count bytes one character at a time using the Unicode general categories."""
    if task.get("split") != "train":
        return 2048
    payload = task.get("verifier_payload")
    if not isinstance(payload, dict):
        return 2048
    files = payload.get("starter_files")
    if not isinstance(files, dict) or set(files) != {"solution.py"}:
        return 2048
    code = files["solution.py"]
    if not isinstance(code, str):
        return 2048
    size = 0
    nonblank = False
    for char in code:
        if char not in " \t\r\n":
            if unicodedata.category(char)[0] in "CZ":
                return 2048
            nonblank = True
        size += len(char.encode("utf-8"))
    return 1024 if nonblank and size <= 1536 else 2048


def test_git_caps_match_public_byte_count_and_ignore_reference_data():
    rng = random.Random(15937)
    symbols = " aλ好☃🙋\t\r\n"
    cases = []
    for char in "xλ好🙋":
        for size in (1535, 1536, 1537):
            count, extra = divmod(size, len(char.encode()))
            cases.append(_git("boundary", char * count + "x" * extra))
    for value in [None, 7, {}, [], b"abc", "", " \r\t\n", "x\0", "x\ud800", "\u200bx", "x\xa0"]:
        cases.append(_git("wrong text", value))
        cases.append(dict(_git("wrong payload"), verifier_payload=value))
        cases.append(dict(_git("wrong files"), verifier_payload={"starter_files": value}))
    for _ in range(400):
        code = "".join(rng.choices(symbols, k=rng.randrange(1, 1100)))
        task = _git("random", code)
        files = task["verifier_payload"]["starter_files"]
        scenario = rng.randrange(8)
        if scenario == 0:
            task.pop("split")
        elif scenario == 1:
            task["split"] = rng.choice([None, "test", "eval"])
        elif scenario == 2:
            files["rates.py"] = "pass"
        elif scenario == 3:
            files["other.py"] = files.pop("solution.py")
        elif scenario == 4:
            files["solution.py"] += chr(rng.choice([0, 7, 11, 27, 127, 0xDFFF]))
        cases.append(task)
    for task in cases:
        expected = _public_limit(task)
        for ceiling in (512, 1024, 1536, 2048, 4096):
            assert task_turn_tokens(task, ceiling, "fixed") == ceiling
            assert task_turn_tokens(task, ceiling) == min(2048, ceiling)
            assert task_turn_tokens(task, ceiling, "task") == min(2048, ceiling)
            assert task_turn_tokens(task, ceiling, "task-v2") == min(expected, ceiling)
        payload = task["verifier_payload"]
        if isinstance(payload, dict):
            payload.update(reference_files={"solution.py": "x" * 4000}, test_code="hidden" * 800)
            task["ground_truth"] = "reference" * 1000
            assert task_turn_tokens(task, 4096, "task-v2") == expected
    for update in ({"source_kind": "other", "difficulty_tier": 3}, {"rl_track": "code_algo", "difficulty_tier": 3}):
        assert task_turn_tokens(dict(_git("other"), **update), 4096, "task-v2") == 2048


@pytest.mark.parametrize("saved, override, expected", [
    ({}, [], ("fixed", 2048, 2)),
    ({"policy": "task", "ceiling": 4096}, [], ("task", 4096, 2)),
    ({"policy": "task", "ceiling": 4096}, ["--turn-budget-policy", "task-v2"], ("task-v2", 4096, 2)),
    ({"policy": "task-v2", "ceiling": 4096, "max_truncation_retries": 1}, [], ("task-v2", 4096, 1)),
    ({"policy": "task-v2"}, ["--turn-budget-policy", "task", "--max-turn-tokens", "512"], ("task", 512, 2)),
])
def test_budget_inheritance_and_cli_override(tmp_path, monkeypatch, saved, override, expected):
    cp = _checkpoint(tmp_path / "model", 3)
    (cp / "sampler_state.json").write_text("{}")
    torch.save({"round_state": {"turn_budget": saved}}, cp / "train_state.pt")
    monkeypatch.setattr(sys, "argv", [
        "train_unified_rl.py", "--init-checkpoint", str(cp), "--resume-checkpoint", str(cp),
        "--out-dir", str(tmp_path / "run"), "--sft-replay-weight", "0", "--cpt-replay-weight", "0", *override,
    ])

    class ReachedSampler(Exception):
        pass

    def stop(args, state):
        assert (args.turn_budget_policy, args.max_turn_tokens, args.max_truncation_retries) == expected
        raise ReachedSampler

    monkeypatch.setattr(trainer, "_build_task_sampler", stop)
    with pytest.raises(ReachedSampler):
        trainer.main()


@pytest.mark.parametrize("long_episode", [0, 32768])
def test_compact_prompt_boundary_and_six_draws(monkeypatch, long_episode):
    episode = long_episode or 12288
    rows = iter([_git("wide", "a" * 1537), _git("over"), _git("fits"), _git("full", "a" * 1537)])
    sizes = {"wide": episode - 2047, "over": episode - 1023, "fits": episode - 1024, "full": 10240}
    ids = {key: [4] * (size - 1) + [97] for key, size in sizes.items()}
    monkeypatch.setattr(trainer, "build_track_prompt_ids", lambda tok, t: ids[t["task_id"]])
    tasks, prompts, skipped = trainer._sample_intact_prompts(
        SimpleNamespace(next_task=rows.__next__), None, 2, episode - 4096, rng=random.Random(223),
        direct_answer_prob=1.0, task_budget=(episode, 4096), turn_budget_policy="task-v2",
    )
    assert skipped == 2 and prompts == [ids["fits"], ids["full"]]
    assert all(not task["direct_answer"] for task in tasks)
    args = SimpleNamespace(
        turn_budget_policy="task-v2", max_turn_tokens=4096, max_episode_tokens=12288,
        max_long_episode_tokens=long_episode, long_turn_tokens=4096, tasks_per_step=2, group_size=6,
        max_turns=10, temperature=1.0, top_p=1.0, top_k=0, sandbox_timeout=3.5,
        partial_test_scale=0, loop_efficiency_bonus=0, adaptive_graph_stop=True, max_truncation_retries=1,
    )

    def generate(engine, tok, batch, resources, **kwargs):
        names = [task["task_id"] for task in batch]
        caps = [{"fits": 1024, "full": 2048}[name] for name in names]
        assert kwargs["turn_token_limits"] == caps and kwargs["max_turn_tokens"] == max(caps)
        assert kwargs["max_truncation_retries"] == 1
        assert kwargs["prompt_ids"] == [ids[name] for name in names]
        for name, limit in zip(names, caps, strict=True):
            assert len(ids[name]) + limit == kwargs["max_episode_tokens"]
        return [[name] * kwargs["group_size"] for name in names]

    monkeypatch.setattr(trainer, "rollout_multiplexed_wave", generate)
    groups = trainer._rollout_by_length(
        None, None, tasks, prompts, None, args=args, eos_ids=frozenset(), dev=torch.device("cpu"), seed=10,
    )
    assert groups == [["fits"] * 6, ["full"] * 6]

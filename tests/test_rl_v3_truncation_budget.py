# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CPU oracles for consecutive turn cuts, checkpoint inheritance and fixed evaluation."""

import json
import random
import sys
from types import SimpleNamespace

import pytest
import torch

from src.rl_v3 import evaluation, rollout
from src.rl_v3.envs import EpisodeEnvSession, SharedRLToolResources
from stages.stage4_rl import train_unified_rl as trainer
from tests.test_rl_v3_curriculum import _release, _task
from tests.test_rl_v3_evaluation import _checkpoint, _mock_wave, _PromptTokenizer, _TokenTape


def _training_args(tmp_path, monkeypatch, *, saved=None, override=None):
    checkpoint = _checkpoint(tmp_path / "model", 1)
    argv = [
        "train_unified_rl.py", "--init-checkpoint", str(checkpoint), "--out-dir", str(tmp_path / "out"),
        "--sft-replay-weight", "0", "--cpt-replay-weight", "0", "--max-turn-tokens", "1",
        "--max-turns", "6", "--top-k", "1", "--overlap-grading",
    ]
    if saved is not None:
        (checkpoint / "sampler_state.json").write_text("{}")
        torch.save({"round_state": {"turn_budget": saved}}, checkpoint / "train_state.pt")
        argv.extend(["--resume-checkpoint", str(checkpoint)])
    if override is not None:
        argv.extend(["--max-truncation-retries", str(override)])

    class ReachedSampler(Exception):
        pass

    def stop_before_training(args, state):
        raise ReachedSampler(args)

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(trainer, "_build_task_sampler", stop_before_training)
    with pytest.raises(ReachedSampler) as stopped:
        trainer.main()
    return stopped.value.args[0]


@pytest.mark.parametrize("saved, override, expected", [
    (None, None, 2), ({"policy": "task", "ceiling": 4096}, None, 2),
    ({"max_truncation_retries": 0}, None, 0), ({"max_truncation_retries": 1}, None, 1),
    ({"max_truncation_retries": 1}, 0, 0), ({"max_truncation_retries": 0}, 2, 2),
])
def test_training_default_resume_and_explicit_override(tmp_path, monkeypatch, saved, override, expected):
    args = _training_args(tmp_path, monkeypatch, saved=saved, override=override)
    assert args.max_truncation_retries == expected


@pytest.mark.parametrize("saved, override", [
    (None, -1), (None, 3), ({"max_truncation_retries": True}, None), ({"max_truncation_retries": 3}, None),
])
def test_invalid_budget_stops_before_sampling(tmp_path, monkeypatch, capsys, saved, override):
    with pytest.raises(SystemExit) as error:
        _training_args(tmp_path, monkeypatch, saved=saved, override=override)
    assert error.value.code == 2
    assert "max_truncation_retries" in capsys.readouterr().err.replace("-", "_")


RIGHT, WRONG, TOOL, INVALID, CUT_ANSWER, CUT_TOOL = range(6)
CUTS = {CUT_ANSWER, CUT_TOOL}
TEXT = (
    "2", "3", '<tool_call>{"name":"run_python","code":"ok"}</tool_call>', '<tool_call>bad',
    "2", '<tool_call>{"name":"run_python","code":"side_effect"}</tool_call>',
)


def _expected_turns(row, retries, direct):
    """Scan the original tape for the first terminal prefix, independently for each draw."""
    if direct:
        return row[:1]
    for end, token in enumerate(row, 1):
        if token in (RIGHT, WRONG):
            return row[:end]
        if end > retries and all(x in CUTS for x in row[end - retries - 1:end]):
            return row[:end]
    return row


def _wave(args, rows, monkeypatch, *, direct_group=None):
    def execute(session, action):
        assert action.arguments["code"] == "ok", "a cut tool call was executed"
        return "ok", False

    monkeypatch.setattr(EpisodeEnvSession, "_execute_chatml_tool", execute)
    cache = _TokenTape(rows)
    monkeypatch.setattr(rollout, "EngineDecodeCache", lambda *a, **kw: cache)
    tok = SimpleNamespace(
        decode=lambda ids, **kw: TEXT[ids[0]],
        encode=lambda text, **kw: [14 if "single-turn token limit" in text else 13],
    )
    tasks = [
        {**_task(str(i)), "verifier_payload": {"exact_integer": True}, "direct_answer": i == direct_group}
        for i in range(len(rows) // args.group_size)
    ]
    resources = SharedRLToolResources(max_workers=2, knowledge_db_path=None)
    try:
        with torch.random.fork_rng(devices=[]):
            return trainer._rollout_by_length(
                cache.engine, tok, tasks, [[15] for task in tasks], resources,
                args=args, eos_ids=frozenset(range(16)) - CUTS, dev=cache.device, seed=77,
            )
    finally:
        resources.close()


@pytest.mark.parametrize("retries", [0, 1, 2])
def test_training_wave_matches_independent_prefixes(tmp_path, monkeypatch, retries):
    args = _training_args(tmp_path, monkeypatch, override=retries)
    rng = random.Random(3401)
    rows = [
        [CUT_ANSWER, RIGHT], [CUT_TOOL, CUT_ANSWER, RIGHT], [CUT_TOOL, CUT_TOOL, CUT_ANSWER, RIGHT],
        [CUT_ANSWER, TOOL, CUT_TOOL, RIGHT], [CUT_TOOL, CUT_ANSWER, TOOL, CUT_TOOL, CUT_ANSWER, RIGHT],
        [CUT_TOOL, INVALID, CUT_ANSWER, RIGHT],
        [INVALID] * 5 + [TOOL], [INVALID] * 5 + [CUT_ANSWER], [INVALID] * 5 + [CUT_TOOL],
        [RIGHT], [WRONG], [TOOL, CUT_ANSWER, RIGHT],
    ]
    for _ in range(48):
        row = rng.choices([RIGHT, WRONG, INVALID, CUT_TOOL, CUT_ANSWER], weights=[1, 1, 3, 3, 3], k=6)
        row[rng.randrange(6)] = TOOL
        rows.append(row)
    rows[-6:] = [[token, RIGHT] for token in range(6)]
    groups = _wave(args, rows, monkeypatch, direct_group=9)
    totals, budget = {}, {}
    for group in groups:
        trainer._record_turn_usage(group, totals, budget)
    assert budget == totals
    retried = recovered = consecutive = 0
    episodes = [ep for group in groups for ep in group]
    for i, (row, ep) in enumerate(zip(rows, episodes, strict=True)):
        direct = i >= len(rows) - 6
        turns = _expected_turns(row, retries, direct)
        cuts = [token in CUTS for token in turns]
        exhausted = not direct and turns[-1] in (TOOL, INVALID)
        expected_ids = [15]
        for token in turns[:-1]:
            expected_ids.extend([token, 14 if token in CUTS else 13])
        expected_ids.append(turns[-1])
        assert ep["input_ids"] == expected_ids
        assert ep["target_mask"] == [False, True] * len(turns)
        assert ep["turn_truncated"] == cuts and ep["truncated"] == cuts[-1]
        assert ep["reward"] == float(turns[-1] == RIGHT)
        assert ep["turn_token_limit_hit"] == any(cuts)
        assert ep["turn_count_limit_hit"] == ep["budget_exhausted"] == exhausted
        assert not ep["context_limit_hit"]
        assert ep["tool_calls"] == turns[:-1].count(TOOL)
        retried += any(cuts[:-1])
        recovered += any(cuts[:-1]) and turns[-1] == RIGHT
        consecutive += "XX" in "".join("X" if cut else "." for cut in cuts)
    assert totals["cut_retries"] == retried
    assert totals["cut_retry_correct"] == recovered
    assert totals["consecutive_cut_episodes"] == consecutive


def test_retry_requires_room_for_feedback(tmp_path, monkeypatch):
    args = _training_args(tmp_path, monkeypatch, override=1)
    rows = [[CUT_ANSWER, RIGHT]] * args.group_size
    for remaining, expected in [(256, [True]), (257, [True, False])]:
        args.max_episode_tokens = 2 + remaining  # One prompt token and one generated token.
        group, = _wave(args, rows, monkeypatch)
        for ep in group:
            assert ep["turn_truncated"] == expected
            assert ep["reward"] == float(len(expected) == 2)
            assert not ep["budget_exhausted"]


def test_fixed_protocol_and_draws_survive_graph_stop_toggle(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "reports"
    _release(data, [_task("train")])
    evaluator = evaluation.FixedRLEvaluator(data_dir=data, out_dir=out, tok=_PromptTokenizer(), knowledge_db=None)
    run = dict(checkpoint=_checkpoint(tmp_path / "model", 1), engine=torch.nn.Identity(),
               resources=None, dev=torch.device("cpu"))
    modes = []

    def record(*args, **options):
        modes.append(options["adaptive_graph_stop"])
        assert options["max_turn_tokens"] == 2048 and options["max_truncation_retries"] == 2
        return _mock_wave(*args, **options)

    monkeypatch.setattr(evaluation, "rollout_multiplexed_wave", record)
    protocol = json.loads((out / "protocol.json").read_text())
    assert "max_truncation_retries" not in protocol["decode"] and "adaptive_graph_stop" not in protocol["decode"]
    baseline = evaluator.evaluate(**run, label="baseline")
    assert evaluator.evaluate(**run, label="split", adaptive_graph_stop=True) == baseline
    assert modes == [False, False, True, True]
    reports = [json.loads((out / "checkpoints" / f"{name}.json").read_text()) for name in ("baseline", "split")]
    assert reports[0]["groups"] == reports[1]["groups"]
    assert reports[0]["protocol_sha256"] == reports[1]["protocol_sha256"] == evaluation._digest(protocol)

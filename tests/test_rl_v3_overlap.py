# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CPU oracles for overlapping RL v3 verification with the next decode."""

from collections import Counter
import random
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from src.rl_v3 import rollout
from src.rl_v3.envs import EpisodeEnvSession, SharedRLToolResources
from src.rl_v3.objectives import score_rl_v3_episode
from tests.test_rl_v3_curriculum import _task
from tests.test_rl_v3_evaluation import _TokenTape


def _question(name, track="math_tir", answer="2"):
    return {**_task(name, track), "verifier_payload": {"exact_integer": True}, "ground_truth": answer}


TOOL = '<tool_call>{"name":"run_python","code":"ok"}</tool_call>'
CUT = 3
PIECES = (
    "2", "3", TOOL, "<tool_call>", '<tool_call>{"name":"submit","answer":"2"}</tool_call>',
    '{"tool":"submit_answer","answer":"2"}', "<think>2", TOOL.replace("ok", "edit"),
    "x" * 30 + TOOL, "2", "<tool_call>invalid", TOOL.replace("ok", "oversize"),
    TOOL.replace("ok", "bad"), "", "4", "5",
)
TOK = SimpleNamespace(
    decode=lambda ids, **kw: PIECES[ids[0]],
    encode=lambda text, **kw: [14] * (512 if "oversize" in text else 1),
)


@pytest.fixture
def resources(monkeypatch, request):
    def execute(session, action):
        code = action.arguments["code"]
        if code == "edit":
            session.workspace_edited = True
        return code, code == "bad"

    monkeypatch.setattr(EpisodeEnvSession, "_execute_chatml_tool", execute)
    monkeypatch.setattr(EpisodeEnvSession, "_ensure_workspace", lambda self: None)
    pool = SharedRLToolResources(max_workers=getattr(request, "param", 1), knowledge_db_path=None)
    try:
        yield pool
    finally:
        pool.close()


def _wave(monkeypatch, resources, tasks, rows, *, overlap=True, seed=0, timing=None, top_k=1):
    cache = _TokenTape(rows)
    cache.engine.gradient_checkpointing = True
    monkeypatch.setattr(rollout, "EngineDecodeCache", lambda *args, **kw: cache)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        try:
            groups = rollout.rollout_multiplexed_wave(
                cache.engine, TOK, tasks, resources, prompt_ids=[[15] for _ in tasks],
                group_size=len(rows) // len(tasks), max_turns=3, max_turn_tokens=1, max_episode_tokens=512,
                temperature=1.0, top_k=top_k, top_p=1.0, eos_ids=frozenset(range(16)) - {CUT},
                dev=cache.device, seed=seed, overlap_grading=overlap, timing=timing,
            )
            return groups, torch.get_rng_state().tolist()
        finally:
            assert cache.engine.gradient_checkpointing


def _serial(resources, tasks, rows, seed):
    """Replay one complete episode at a time, scoring even identical answers separately."""
    sessions, expected = [], []
    group_size = len(rows) // len(tasks)
    for index, row in enumerate(rows):
        task_index, draw = divmod(index, group_size)
        task = tasks[task_index]
        session = EpisodeEnvSession(task, resources, rollout_seed=seed + task_index * 97 + draw)
        sessions.append(session)
        ids, mask = [15], [False]
        for turn, token in enumerate(row, 1):
            ids.append(token)
            mask.append(True)
            outcome = session.step_turn(
                PIECES[token], [token], is_final_allowed_turn=turn == 3,
                truncated=token == CUT, allow_truncation_retry=turn < 3 and not task.get("direct_answer"),
            )
            if outcome.done:
                break
            ids.append(14)
            mask.append(False)
        expected.append((ids, mask, score_rl_v3_episode(task, session)))
    return sessions, expected


@pytest.mark.parametrize("resources", [1, 4], indirect=True)
def test_randomized_waves_match_serial_sessions_and_tail_grading(monkeypatch, resources):
    rng = random.Random(124913)
    tracks = ("math_tir", "code_algo", "lean4_formal", "stem_logic_long")
    closed = []
    monkeypatch.setattr(EpisodeEnvSession, "close", lambda session: closed.append(session))
    for seed in range(16):
        tasks = [_question(str(i), track, rng.choice(("2", "3"))) for i, track in enumerate(tracks)]
        tasks[rng.randrange(len(tasks))]["direct_answer"] = True
        rows = [rng.choices([0, 1, 2, 2, CUT, 4, 6, 7, 8, 9, 10, 12], k=3) for _ in range(24)]
        sessions, expected = _serial(resources, tasks, rows, seed)
        results = []
        for overlap in (False, True):
            closed.clear()
            timing = {}
            groups, state = _wave(monkeypatch, resources, tasks, rows, overlap=overlap, seed=seed, timing=timing)
            results.append((groups, state))
            assert closed == sessions
            assert [len(group) for group in groups] == [6] * len(tasks)
            actual = [(ep["input_ids"], ep["target_mask"], ep["reward"]) for group in groups for ep in group]
            assert actual == expected
            assert all(reward in (0.0, 1.0) for _, _, reward in actual)
            if not overlap:
                assert timing["verifiers_submitted_early"] == timing["verifiers_done_before_tail"] == 0
        assert results[0] == results[1]


def test_sampling_draws_and_rng_match_with_real_multinomial(monkeypatch, resources):
    tasks = [_question("a"), _question("b", answer="3")]
    rows = [[2, 0, 1]] * 12
    for seed in range(8):
        baseline = _wave(monkeypatch, resources, tasks, rows, seed=seed, top_k=0, overlap=False)
        assert _wave(monkeypatch, resources, tasks, rows, seed=seed, top_k=0) == baseline


def test_verifier_overlaps_sampling_and_deduplicates_across_turns(monkeypatch, resources):
    tasks = [
        _question("math"), _question("code", "code_algo", "3"), _question("lean", "lean4_formal"),
        _question("stem", "stem_logic_long"), _question("swe", "swe_workspace"),
        _question("ood", "agentic_ood_harness"), _question("edited"), _question("retry"), _question("tool"),
    ]
    rows = [
        [0], [0], [2, 0],  # Duplicate on a later turn reuses the first grade.
        *([[0]] * 12), *([[5]] * 3), *([[7, 0]] * 3),
        [CUT, 0], [2, 0], [2, 2, 0],  # The retry and tool feedback both need a second turn.
        [2, 2, 2], [11], [2, 2, 2],  # Rejected last call and observation exceeding context.
    ]
    entered, sampled = Event(), Event()
    submitted = []
    turn = 0
    sample = rollout.sample_tokens_with_logprobs
    submit = resources.executor.submit

    def grade(task, session, **kw):
        if task["task_id"] == "math":
            entered.set()
            assert sampled.wait(5)
        return score_rl_v3_episode(task, session, **kw)

    def record_submit(fn, *args, **kw):
        if fn is grade:
            submitted.append((turn, args[0]["task_id"]))
        return submit(fn, *args, **kw)

    def sample_turn(*args, **kw):
        nonlocal turn
        turn += 1
        if turn == 2:
            assert entered.wait(5)
        result = sample(*args, **kw)
        if turn == 2:
            sampled.set()
        return result

    monkeypatch.setattr(rollout, "score_rl_v3_episode", grade)
    monkeypatch.setattr(resources.executor, "submit", record_submit)
    monkeypatch.setattr(rollout, "sample_tokens_with_logprobs", sample_turn)
    timing = {}
    groups, _ = _wave(monkeypatch, resources, tasks, rows, timing=timing)
    assert Counter(submitted) == Counter({
        (1, "math"): 1, (1, "code"): 1, (1, "lean"): 1, (1, "stem"): 1, (2, "retry"): 1,
        (3, "edited"): 3, (3, "swe"): 3, (3, "ood"): 3, (3, "tool"): 2,
    })
    # With one worker the next turn's session steps necessarily follow the previous grades.
    assert timing["verifiers_submitted_early"] == timing["verifiers_done_before_tail"] == 5
    assert [[ep["reward"] for ep in group] for group in groups] == [
        [1] * 3, [0] * 3, [1] * 3, [1] * 3, [0] * 3, [1] * 3, [1] * 3, [1] * 3, [0] * 3,
    ]


def test_single_turn_never_counts_tail_verifiers_as_early(monkeypatch, resources):
    timing = {}
    _wave(monkeypatch, resources, [_question("one")], [[0], [0], [1]], timing=timing)
    assert timing["verifiers_submitted_early"] == timing["verifiers_done_before_tail"] == 0


@pytest.mark.parametrize("resources", [2], indirect=True)
def test_grading_still_running_at_tail_only_increments_submitted(monkeypatch, resources):
    tail_started = Event()

    def grade(task, session, **kw):
        if session.turns_used == 1:
            assert tail_started.wait(5)
        else:
            tail_started.set()
        return score_rl_v3_episode(task, session, **kw)

    monkeypatch.setattr(rollout, "score_rl_v3_episode", grade)
    timing = {"verifiers_submitted_early": 7, "verifiers_done_before_tail": 6}
    groups, _ = _wave(monkeypatch, resources, [_question("slow")], [[0], [2, 1]], timing=timing)
    assert timing["verifiers_submitted_early"] == 8
    assert timing["verifiers_done_before_tail"] == 6
    assert [ep["reward"] for ep in groups[0]] == [1.0, 0.0]


def test_decode_failure_cancels_pending_and_drains_running_grades_before_close(monkeypatch, resources):
    started, cancelled, finished = Event(), Event(), Event()
    grades, closed = [], []
    submit = resources.executor.submit
    sample = rollout.sample_tokens_with_logprobs

    def grade(task, session, **kw):
        started.set()
        assert cancelled.wait(5)
        finished.set()
        return 1.0

    def record_submit(fn, *args, **kw):
        future = submit(fn, *args, **kw)
        if fn is grade:
            grades.append(future)
            if len(grades) == 2:
                future.add_done_callback(lambda job: cancelled.set() if job.cancelled() else None)
        return future

    def fail_second_sample(*args, **kw):
        if grades:
            assert started.wait(5)
            raise RuntimeError("decode failed")
        return sample(*args, **kw)

    monkeypatch.setattr(rollout, "score_rl_v3_episode", grade)
    monkeypatch.setattr(resources.executor, "submit", record_submit)
    monkeypatch.setattr(rollout, "sample_tokens_with_logprobs", fail_second_sample)
    monkeypatch.setattr(EpisodeEnvSession, "close", lambda session: closed.append(finished.is_set()))
    with pytest.raises(RuntimeError, match="decode failed"):
        _wave(monkeypatch, resources, [_question("fail")], [[0], [1], [2, 0]])
    assert closed == [True] * 3
    assert grades[0].result() == 1.0 and grades[1].cancelled()
    assert resources.executor.submit(int, "2").result(timeout=5) == 2


@pytest.mark.parametrize("invalid", [True, False])
def test_bad_early_verifier_propagates_and_closes_sessions(monkeypatch, resources, invalid):
    def grade(task, session, **kw):
        if session.turns_used > 1:
            return 1.0
        if invalid:
            return 0.5
        raise RuntimeError("verifier failed")

    closed = []
    monkeypatch.setattr(rollout, "score_rl_v3_episode", grade)
    monkeypatch.setattr(EpisodeEnvSession, "close", lambda session: closed.append(session.rollout_seed))
    with pytest.raises(RuntimeError, match="non-binary" if invalid else "verifier failed"):
        _wave(monkeypatch, resources, [_question("fail")], [[0], [2, 0]])
    assert sorted(closed) == [0, 1]


def test_failed_session_initialization_closes_partial_and_previous_workspaces(monkeypatch, resources):
    closed = []

    def create_workspace(session):
        session.workspace_dir = object()  # Simulate a successful allocation before a failed write.
        if session.rollout_seed == 1:
            raise RuntimeError("workspace failed")

    def close_workspace(session):
        assert session.workspace_dir is not None
        session.workspace_dir = None
        closed.append(session.rollout_seed)

    monkeypatch.setattr(EpisodeEnvSession, "_ensure_workspace", create_workspace)
    monkeypatch.setattr(EpisodeEnvSession, "close", close_workspace)
    with pytest.raises(RuntimeError, match="workspace failed"):
        _wave(monkeypatch, resources, [_question("swe", "swe_workspace")], [[0], [1]])
    assert sorted(closed) == [0, 1]

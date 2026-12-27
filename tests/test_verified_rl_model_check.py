# SPDX-License-Identifier: Apache-2.0

"""Solve paired model checks from the printed quantities and audit their ChatML turns."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise, permutations, product
import re
from types import SimpleNamespace

import pytest

from src.rl_v3.envs import parse_chatml_tool_call
from src.rl_v3.rollout import task_turn_tokens
from src.rl_v3.sandbox import is_bwrap_available, run_sandboxed_python
from src.rl_v3.targeted_replay import REPLAY_LIMIT
from src.rlvr_verifiers import score_verifiable_task
from tests.test_rl_v3_curriculum import _release
from tests.test_verified_rl_exact_tools import _grid_value
from tests.test_verified_rl_harness import _sft_turns
from tests.test_verified_rl_python_retry import _capture_masks, _check_labels
from tests.test_verified_rl_recovery import _Tokenizer
from tools import verified_rl_model_check as model
from tools.verified_rl_quantitative import quantitative_tasks
from tools.verified_rl_science import science_tasks


ERRORS = {
    "inspection": "unconditional_denominator", "tank": "undiluted_draw",
    "recorder": "threshold_equality", "springs": "mixed_stiffness_units",
    "microstates": "missing_wraparound", "walk_time": "uniform_occupancy",
}


def _question(prompt):
    """Recover the parameters and requested quantity without reading metadata."""
    numbers = tuple(map(int, re.findall(r"\d+", prompt)))
    if "inspector" in prompt:
        assert "three distinct" in prompt and "without replacement" in prompt
        assert "at least one sampled device is flagged" in prompt
        assert re.search(r"\d+ unflagged and \d+ flagged devices", prompt)
        family, targets = "inspection", ("exactly one flagged", "exactly two flagged")
    elif "tank" in prompt:
        assert "same volume of pure water" in prompt and "Volumes add" in prompt
        assert re.findall(r"\d+ (mL|g)\b", prompt) == ["mL", "g", "mL", "mL"]
        family, targets = "tank", ("grams of salt remain", "concentration in mg/mL")
    elif "recorder" in prompt:
        assert "integer" in prompt and "0 <= start < stop <=" in prompt
        assert "stop - start seconds" in prompt and "long clip lasts at least" in prompt
        zero, last, threshold = numbers
        assert zero == 0
        numbers = last, threshold
        family, targets = "recorder", ("make a long", "make a short")
    elif "springs" in prompt:
        assert "parallel" in prompt and "static equilibrium" in prompt
        assert re.findall(r"\d+ (N/cm|N/m|N)\b", prompt) == ["N/cm", "N/m", "N"]
        family, targets = "springs", ("extension in mm", "force in N does B")
    elif "A ring has" in prompt:
        n, zero, last, excited, *site = numbers
        assert zero == 0 and last == n - 1 and "including the last and first" in prompt
        assert site == ([0] if "probability" in prompt else [])
        numbers = n, excited
        family, targets = "microstates", ("How many configurations", "probability that site 0")
    else:
        assert "one unit left or right with equal probability" in prompt
        assert re.search(r"takes \d+ s\. Before every departure from site \d+", prompt)
        start, zero, end, seconds, mark, delay = numbers
        assert zero == 0 and "stops on reaching either end" in prompt
        numbers = end, start, mark, seconds, delay
        family, targets = "walk_time", ("number of departures", "elapsed time in seconds")
    index, = (i for i, phrase in enumerate(targets) if phrase in prompt)
    return family, numbers, index


@lru_cache
def _values(family, inputs):
    """Return both exact answers, then both values under the stated modeling error."""
    if family == "inspection":
        clear, flagged = inputs
        samples = permutations(range(clear + flagged), 3)
        counts = Counter(sum(i >= clear for i in sample) for sample in samples)
        return tuple(tuple(Fraction(counts[k], total) for k in (1, 2))
                     for total in (counts.total() - counts[0], counts.total()))
    if family == "tank":
        initial, grams, water, draw = inputs
        final_ml = initial + water
        mass_mg = 1000 * grams
        retained = [mass_mg - draw * Fraction(mass_mg, volume) for volume in (final_ml, initial)]
        return tuple((mass / 1000, mass / final_ml) for mass in retained)
    if family == "recorder":
        last, threshold = inputs
        marks = range(last + 1)
        clips = [b - a for a, b in product(marks, repeat=2) if a < b]
        long = sum(t >= threshold for t in clips)
        short = len(clips) - long
        tied = clips.count(threshold)
        assert tied == last - threshold + 1
        return (long, short), (long - tied, short + tied)
    if family == "springs":
        first, second, load = inputs
        # Solve for load sharing from equal extensions, using compliances in mm/N.
        b = Fraction(1000, second)
        forces = [load * a / (a + b) for a in (Fraction(10, first), Fraction(1000, first))]
        return tuple((force * b, force) for force in forces)
    if family == "microstates":
        n, excited = inputs
        line = [bits for bits in product((0, 1), repeat=n) if sum(bits) == excited
                and all(a + b <= 1 for a, b in pairwise(bits))]
        ring = [bits for bits in line if bits[0] + bits[-1] <= 1]
        return tuple(
            (len(rows), Fraction(sum(bits[0] for bits in rows), len(rows)))
            for rows in (ring, line)
        )
    assert family == "walk_time"
    end, start, mark, step, delay = inputs

    def expectation(cost):
        # At interior i, 2 E[i] - E[i-1] - E[i+1] = 2 cost[i]. Both ends absorb.
        return Fraction(_grid_value(start, [2 * cost(i) for i in range(1, end)]))

    visits = expectation(lambda i: int(i == mark))
    elapsed = expectation(lambda i: step + delay * (i == mark))
    moves = expectation(lambda i: 1)
    uniform = moves / (end - 1)
    return (visits, elapsed), (uniform, step * moves + delay * uniform)


def test_distinct_printed_targets_exact_scoring_and_model_errors():
    pairs = defaultdict(set)
    counts = Counter()
    prompts = set()
    for pool, kind, task, problem, _ in model._examples():
        family, inputs, target = _question(task["prompt"])
        correct, mistaken = _values(family, inputs)
        answer = correct[target]
        assert problem.inputs == inputs and task["target_index"] == target
        assert task["prompt"] == problem.prompt and task["prompt"] not in prompts
        prompts.add(task["prompt"])
        assert task["split"] == "train" and task["source_dataset"] == model.SOURCE
        assert task["template_id"] == f"{task['rl_track']}.{pool.removeprefix('sft_')}.{family}"
        assert task["task_id"] == f"{task['pair_id']}:{target}"
        pairs[family, inputs, kind, task["pair_id"]].add(target)
        counts[family, kind, target] += 1
        error = ERRORS[family] if kind == "model_check" else None
        assert task.get("model_error") == problem.model_error == error
        assert problem.answer == answer and task["ground_truth"] == str(answer)
        assert score_verifiable_task(task, rf"\boxed{{{answer}}}") == 1
        for wrong in (correct[1 - target], mistaken[target], answer + 1):
            assert wrong != answer and score_verifiable_task(task, rf"\boxed{{{wrong}}}") == 0
    assert len(prompts) == 72 and len(pairs) == 36
    assert all(targets == {0, 1} for targets in pairs.values())
    assert counts == {(family, kind, target): n for family in ERRORS for target in (0, 1)
                      for kind, n in (("model_check", 4), ("model_confirm", 2))}


def test_rejects_training_overlap_and_duplicate_replay(tmp_path):
    examples = list(model._examples())
    task = examples[0][2]
    base = SimpleNamespace(pools={})
    _release(tmp_path, [dict(task, task_id="other")])
    with pytest.raises(ValueError, match="overlaps"):
        model._check_sources(tmp_path, base, examples)
    with pytest.raises(ValueError, match="duplicate"):
        model._check_sources(tmp_path, base, [*examples, examples[0]])
    base.pools["sft_quantitative"] = [{"instance": task["task_id"]}]
    with pytest.raises(ValueError, match="already present"):
        model._check_sources(tmp_path, base, examples)


def _run_python(tmp_path, source):
    result = run_sandboxed_python(["-c", source], workspace_dir=tmp_path, workspace_readonly=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.mark.skipif(not is_bwrap_available(), reason="requires the training sandbox")
def test_draft_diagnosis_full_solution_and_masks(tmp_path, monkeypatch):
    _release(tmp_path, [*quantitative_tasks(131), *science_tasks(131)])
    tok = _Tokenizer()
    masks = _capture_masks(monkeypatch, model)
    pending = {row[2]["task_id"]: row for row in model._examples()}

    def collect(pool, source, sample_id, ids, **row):
        name, kind, task, problem, _ = pending.pop(row["instance"])
        assert pool == name and source == model.SOURCE and sample_id == f"{kind}:{task['task_id']}"
        assert row["recovery_kind"] == kind and row["pair_id"] == task["pair_id"]
        assert row["authoring"] == "verified_programmatic_template" and row["tool_checked"]
        assert "teacher" not in row and not row["direct_answer"]
        confirm = kind == "model_confirm"
        family, inputs, target = _question(task["prompt"])
        answers, wrong = _values(family, inputs)
        answer = answers[target]
        draft = answer if confirm else wrong[target]
        assert len(ids) <= REPLAY_LIMIT
        assert row["turn_limit"] == task_turn_tokens(task, REPLAY_LIMIT, "task-v2")
        turns = list(_sft_turns(tok, task, ids))
        assert len(turns) == 4
        _check_labels(turns, None if confirm else 0, masks.pop(tuple(ids)), row)
        if confirm:
            failure_keys = {"failure_origin", "failure_ranges", "failure_tokens", "model_error"}
            assert failure_keys.isdisjoint(row)
        else:
            assert row["failure_origin"] == "wrong_model" and row["model_error"] == ERRORS[family]
        programs = (problem.draft, problem.diagnostic(draft), problem.code)
        for turn, code in zip(turns[:3], programs, strict=True):
            call = parse_chatml_tool_call(turn[2])
            assert call.name == "run_python" and call.arguments == {"code": code}
        assert turns[0][3] == str(draft) and turns[1][3] == f"{problem.constraint} {confirm}"
        assert turns[2][3] == str(answer) and turns[3][2] == rf"\boxed{{{answer}}}"
        # Every diagnostic must change its verdict on a plausible alternative.
        other = wrong[target] if confirm else answer
        verdict = _run_python(tmp_path, problem.diagnostic(other))
        assert verdict == f"{problem.constraint} {not confirm}"

    model.write_model_check_demos(tmp_path, SimpleNamespace(pools={}), tok, collect)
    assert not pending and not masks


@pytest.mark.skipif(not is_bwrap_available(), reason="requires the training sandbox")
def test_inspection_diagnostic_requires_the_requested_count(tmp_path):
    # All three fractions imply an integer number of eligible triples. Only
    # 60 of the 116 eligible triples contain exactly two flagged devices.
    problem = model._inspection(0, 1, confirm=False)
    answers, mistaken = _values("inspection", (4, 6))
    assert answers[1] == Fraction(15, 29) and mistaken[1] == Fraction(1, 2)
    for candidate in (answers[1], answers[0], mistaken[1]):
        source, substitutions = re.subn(
            r"clear, flagged, target = \d+, \d+, 2", "clear, flagged, target = 4, 6, 2",
            problem.diagnostic(candidate),
        )
        assert substitutions == 1
        assert _run_python(tmp_path, source) == f"{problem.constraint} {candidate == answers[1]}"


@pytest.mark.skipif(not is_bwrap_available(), reason="requires the training sandbox")
def test_one_excitation_never_occupies_both_endpoints(tmp_path):
    # Both questions remain well-defined when the wraparound exclusion is empty.
    for target, expected in enumerate((5, Fraction(1, 5))):
        problem = model._microstates(4, target, confirm=True)
        for program in (problem.draft, problem.code):
            source, substitutions = re.subn(
                r"sites, excited = \d+, \d+", "sites, excited = 5, 1", program
            )
            assert substitutions == 1
            assert _run_python(tmp_path, source) == str(expected)

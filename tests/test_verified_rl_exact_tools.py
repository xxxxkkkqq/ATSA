# SPDX-License-Identifier: Apache-2.0

"""Independent printed-question oracles for exact Python replay extensions."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import json
import random
import re
from types import SimpleNamespace

import pytest
import sympy as sp

from src.rl_v3.envs import EpisodeEnvSession
from src.rl_v3.sandbox import is_bwrap_available
from tests.test_rl_v3_curriculum import _release
from tests.test_verified_rl_harness import _sft_turns
from tests.test_verified_rl_quantitative import _from_prompt
from tests.test_verified_rl_recovery import _Tokenizer
from tools import verified_rl_exact_tools as exact
from tools.verified_rl_quantitative import quantitative_tasks
from tools.verified_rl_science import science_tasks


def _grid_value(index, loads, left=1, right=1, end=0):
    """Solve the full linear system, including the right endpoint contribution."""
    size = len(loads)
    matrix = sp.eye(size) * (left + right)
    for i in range(size - 1):
        matrix[i, i + 1] = -right
        matrix[i + 1, i] = -left
    loads[-1] += right * end
    return matrix.LUsolve(sp.Matrix(loads))[index - 1]


def _triangle_integral(density, width, height, *, moment=False):
    x, y = sp.symbols("x y")
    a, b, c = density
    weight = x**a * y**b * (1 - x / width - y / height) ** c

    def integrate(poly):
        # Both antiderivatives have zero constant term, and both lower limits are zero.
        inner = sp.Poly(poly, y).integrate().eval(height * (1 - x / width))
        return sp.Poly(inner, x).integrate().eval(width)

    return integrate((x - y) ** 2 * weight) / integrate(weight) if moment else integrate(weight)


def _answer(prompt):
    """Use only displayed measurements, independently of source IDs and stored labels."""
    numbers = list(map(int, re.findall(r"\d+", prompt)))
    if "antisymmetric mode" in prompt:
        mass, wall, link = numbers[:3]
        # At unit amplitude, compare total spring energy and kinetic energy.
        return Fraction(2 * wall + 4 * link, 2 * mass)
    if "linear chain" in prompt:
        m1, m2, k1, k2, k3 = numbers[:5]
        extension = sp.Matrix([[1, 0], [-1, 1], [0, -1]])
        stiffness = extension.T * sp.diag(k1, k2, k3) * extension
        return (sp.diag(m1, m2).inv() * stiffness).charpoly().TC()
    if "heated rod" in prompt:
        n = numbers[1]
        load, index = numbers[-2:]
        return _grid_value(index, [load] * (n - 1))
    if "interior sample" in prompt:
        end, n, source, load, index = numbers[-5:]
        loads = [0] * (n - 1)
        loads[source - 1] = Fraction(load, n**2)
        return _grid_value(index, loads, end=end)
    if "walker starts" in prompt:
        start, _, n, _, wait = numbers[:5]
        return _grid_value(start, [wait] * (n - 1))
    if "balance starts" in prompt:
        start, up, total, _, n = numbers
        return _grid_value(start, [total] * (n - 1), left=total - up, right=up)
    if "sites" in prompt:
        sites, energy = numbers[0], numbers[-1]
        if "labeled sites" in prompt:
            states = [0] + [1] * numbers[2]
        else:
            states = [0, numbers[3]] + [1] * numbers[5]
        # Enumerate labeled assignments in two halves to bound the largest search at 6**5.
        first = Counter(map(sum, product(states, repeat=sites // 2)))
        second = product(states, repeat=sites - sites // 2)
        return sum(first[energy - sum(group)] for group in second)
    if "On the triangle" in prompt:
        side, a, b = numbers[2:5]
        return _triangle_integral((a, b, 0), side, side)
    if "random point" in prompt:
        a, b, _, width, height, c = numbers[:6]
        return _triangle_integral((a, b, c), width, height, moment=True)
    return _from_prompt(prompt)


def _source_pool(tasks):
    """Mix eligible originals, previously checked instances, direct copies and RL-only tasks."""
    pools = defaultdict(list)
    expected = {}
    counts = Counter()
    for task in tasks:
        family, variant, *_ = task["source_id"].split(":")
        counts[family, variant] += 1
        index = counts[family, variant]
        if index > 12:
            continue
        topic = task["source_kind"].removeprefix("derived_")
        pool = ("sft_" if index < 10 else "cpt_") + topic
        key = task["task_id"]
        row = {
            "source": task["source_dataset"], "template_id": task["template_id"],
            "authoring": "verified_programmatic_template", "generated_on": task["source_date"],
            "instance": key, "sample_id": key, "tool_checked": index == 1,
        }
        if index == 2:
            pools["sft_retry"].append({"instance": key, "tool_checked": True})
        if index == 3:
            row.update(sample_id=f"direct:{key}", authoring="verified_exact_value")
        pools[pool].append(row)
        if 4 <= index <= 7 or index in (10, 11):
            expected[key] = pool, task
    return SimpleNamespace(pools=pools), expected


@pytest.fixture
def inputs(tmp_path):
    tasks = [*quantitative_tasks(931), *science_tasks(931)]
    random.Random(8471).shuffle(tasks)
    _release(tmp_path, tasks)
    return _source_pool(tasks)


def test_exact_selection_is_distinct_balanced_and_tool_free(tmp_path, inputs):
    base, expected = inputs
    selected = exact._select(tmp_path, base)
    assert len({task["prompt"] for _, task in selected}) == len(selected) == 132
    assert {task["task_id"]: (pool, task) for pool, task in selected} == expected
    assert Counter(pool for pool, _ in selected) == {
        "sft_quantitative": 48, "cpt_quantitative": 24, "sft_science": 40, "cpt_science": 20,
    }
    assert selected == exact._select(tmp_path, base)


def test_scarce_variant_uses_remaining_tool_free_questions(tmp_path, inputs):
    base, _ = inputs
    # Leave only two unchecked single-piece questions and six bundle questions.
    pool = "sft_quantitative"
    singles = [row for row in base.pools[pool] if ":rail:0:" in row["sample_id"]]
    for row in singles[5:]:
        row["tool_checked"] = True
    selected = exact._select(tmp_path, base)
    rail = [task["source_id"].split(":")[1] for name, task in selected
            if name == pool and task["source_id"].startswith("rail:")]
    assert Counter(rail) == {"0": 2, "1": 6}


def test_exact_selection_rejects_ambiguous_missing_changed_or_depleted_sources(tmp_path, inputs):
    base, expected = inputs
    records = base.pools["sft_quantitative"]
    index = next(i for i, row in enumerate(records) if row["instance"] in expected)
    original = records[index]
    records.append(original.copy())
    with pytest.raises(ValueError, match="ambiguous"):
        exact._select(tmp_path, base)
    records.pop()
    absent = original["sample_id"] + ":9999"
    records[index] = dict(original, sample_id=absent, instance=absent)
    with pytest.raises(ValueError, match="missing"):
        exact._select(tmp_path, base)
    changed = original["template_id"].replace("math_tir", "stem_logic_long")
    records[index] = dict(original, template_id=changed)
    with pytest.raises(ValueError, match="mismatched"):
        exact._select(tmp_path, base)
    records[index] = original
    for row in records:
        if row["template_id"] == original["template_id"] and ":0:" in row["sample_id"]:
            row["tool_checked"] = True
    with pytest.raises(ValueError, match="insufficient"):
        exact._select(tmp_path, base)


@pytest.mark.parametrize("tasks", [quantitative_tasks, science_tasks])
def test_exact_code_rejects_tampered_tasks(tasks):
    task = next(tasks(619))
    for field, value in (
        ("ground_truth", "-1"), ("prompt", "Changed question"), ("split", "eval"),
        ("source_id", task["source_id"] + ":1"), ("code", "print(123)"),
    ):
        with pytest.raises(ValueError):
            exact._code({**task, field: value})


def _unpack(tok, task, ids, metadata):
    value = str(_answer(task["prompt"]))
    assert value == task["ground_truth"]
    assert 2 <= len(ids) <= 4096
    if metadata["recovery_kind"] == "exact_check_cpt":
        assert "supervised_ranges" not in metadata
        assert ids[-1] == tok.eos_token_id and tok.eos_token_id not in ids[:-1]
        text = tok.decode(ids[:-1], skip_special_tokens=False)
        problem, explanation, program, output = text.split("\n\n")
        assert problem == task["prompt"] and explanation.strip()
        assert output == f"Exact output\n{value}"
        assert program.startswith("```python\n") and program.endswith("\n```")
        return program.removeprefix("```python\n").removesuffix("\n```")

    assert metadata["recovery_kind"] == "exact_tool" and metadata["direct_answer"] is False
    turns = list(_sft_turns(tok, task, ids))
    (_, _, action, observation), (_, _, final, after) = turns
    assert observation == value and after is None and final == rf"\boxed{{{value}}}"
    assert metadata["turn_limit"] == 1024
    spans = [(lo, hi) for lo, hi, _, _ in turns]
    assert all(hi - lo <= 1024 for lo, hi in spans)
    assert list(map(tuple, metadata["supervised_ranges"])) == spans
    assert action.startswith("<tool_call>") and action.endswith("</tool_call>")
    call = json.loads(action.removeprefix("<tool_call>").removesuffix("</tool_call>"))
    assert call["name"] == "run_python" and set(call["arguments"]) == {"code"}
    return call["arguments"]["code"]


def test_export_executes_the_program_in_every_sft_and_cpt_record(tmp_path, inputs, monkeypatch):
    if not is_bwrap_available():
        pytest.skip("requires the training sandbox")
    base, expected = inputs
    tok = _Tokenizer()
    tok.eos_token_id = tok.convert_tokens_to_ids("<|endoftext|>")
    execute = EpisodeEnvSession._run_python_in_workspace
    calls = []

    def capture(session, code):
        output, error = execute(session, code)
        assert not error
        calls.append((code, output.strip()))
        return output, error

    def collect(pool, source, sample_id, ids, **meta):
        key = meta["instance"]
        expected_pool, task = expected.pop(key)
        assert pool == expected_pool and source == meta["original_source"] == task["source_dataset"]
        kind = "exact_tool" if pool.startswith("sft_") else "exact_check_cpt"
        assert meta["recovery_kind"] == kind and sample_id == f"{kind}:{key}"
        assert meta["tool_checked"] is True and meta["authoring"] == "verified_programmatic_template"
        assert "teacher" not in meta and "original_teacher" not in meta
        code = _unpack(tok, task, ids, meta)
        assert calls == [(code, task["ground_truth"])]
        calls.clear()

    monkeypatch.setattr(EpisodeEnvSession, "_run_python_in_workspace", capture)
    exact.write_exact_tool_demos(tmp_path, base, tok, collect)
    assert not expected and not calls


def test_rejects_incorrect_observation_cut_action_and_embedded_eos(monkeypatch):
    tok = _Tokenizer()
    task = next(quantitative_tasks(72))
    resources = SimpleNamespace()
    monkeypatch.setattr(EpisodeEnvSession, "_run_python_in_workspace", lambda *_: ("-1", False))
    with pytest.raises(ValueError, match="tool output"):
        exact._example("sft_quantitative", task, tok, resources)
    monkeypatch.setattr(
        EpisodeEnvSession, "_run_python_in_workspace", lambda *_: (task["ground_truth"], False)
    )
    with monkeypatch.context() as patch:
        patch.setattr(exact, "build_track_prompt_ids", lambda *_: [])
        with pytest.raises(ValueError, match="prompt"):
            exact._example("sft_quantitative", task, tok, resources)
    with monkeypatch.context() as patch:
        patch.setattr(exact, "task_turn_tokens", lambda *_: 3)
        with pytest.raises(ValueError, match="overlong"):
            exact._example("sft_quantitative", task, tok, resources)
    tok.eos_token_id = tok.convert_tokens_to_ids("python")
    with pytest.raises(ValueError, match="complete"):
        exact._example("cpt_quantitative", task, tok, resources)

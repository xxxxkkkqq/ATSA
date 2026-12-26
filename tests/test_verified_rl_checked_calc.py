# SPDX-License-Identifier: Apache-2.0

"""Check numerical corrections, ChatML targets and practice on generated training tasks."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import islice
import json
import random

import pytest

from src.rl_v3.envs import EpisodeEnvSession, parse_chatml_tool_call
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE, TargetedReplay
from src.rl_v3.tasks import StratifiedCompetenceRLSampler
from src.rlvr_verifiers import score_verifiable_task
from tests import test_verified_rl_exact_extension as exact
from tests.test_rl_v3_curriculum import _release
from tests.test_verified_rl_exact_tools import _answer
from tests.test_verified_rl_harness import _sft_turns
from tests.test_verified_rl_recovery import _Tokenizer
from tools import prepare_targeted_replay as prepare
from tools import verified_rl_checked_calc as calc
from tools.verified_rl_quantitative import quantitative_tasks
from tools.verified_rl_science import science_tasks


harness_release = exact.release
FLAG = "--checked-calculations"
SFT_KINDS = ("checked_calculation", "correct_calculation")


@pytest.fixture
def parent(tmp_path, harness_release, monkeypatch):
    """Keep four SFT and two CPT originals per variant. Leave the rest for RL."""
    tasks = [*quantitative_tasks(773), *science_tasks(773)]
    path = harness_release / "manifest.json"
    manifest = json.loads(path.read_bytes())
    # The earlier exact extension consumes the first records of each pool.
    slots = {name: iter(manifest["pools"][name][count:]) for name, count in exact.EXACT.items()}
    eligible = {}
    seen = Counter()
    for task in tasks:
        family, variant, _ = task["source_id"].split(":", 2)
        seen[family, variant] += 1
        rank = seen[family, variant]
        if rank > 6:
            continue
        pool = ("sft_" if rank <= 4 else "cpt_") + task["source_kind"].removeprefix("derived_")
        key = task["task_id"]
        next(slots[pool]).update(
            sample_id=key, instance=key, source=task["source_dataset"],
            template_id=task["template_id"], generated_on=task["source_date"],
            authoring=PROGRAMMATIC_TEMPLATE, tool_checked=bool(rank % 2),
        )
        eligible[key] = pool, task
    path.write_text(json.dumps(manifest))
    random.Random(173).shuffle(tasks)
    _release(tmp_path, tasks)
    directory = tmp_path / "exact"
    exact._run(monkeypatch, directory, "--extend-dir", str(harness_release), exact.FLAG)
    return TargetedReplay(directory, 0), eligible


def test_balanced_variants_keep_original_coverage_and_match_printed_questions(tmp_path, parent):
    base, eligible = parent
    selected = list(calc._select(tmp_path, base))
    assert len(selected) == len(eligible) == 132
    cells = Counter()
    pairs = defaultdict(set)
    for pool, kind, task in selected:
        assert eligible.pop(task["task_id"]) == (pool, task)
        # The oracle parses the displayed quantities, enumerates states, solves the
        # grid equations and integrates polynomials without consulting source IDs.
        assert str(_answer(task["prompt"])) == task["ground_truth"]
        family, variant, params = task["source_id"].split(":", 2)
        cells[family, variant, kind] += 1
        if pool.endswith("quantitative"):
            pairs[family, params, kind].add(variant)
    assert {kind for _, _, kind in cells} == {*SFT_KINDS, "calculation_cpt"}
    assert len(cells) == 11 * 2 * 3 and set(cells.values()) == {2}
    assert all(variants == {"0", "1"} for variants in pairs.values())


@pytest.mark.parametrize("stage,kind", [("sft", "exact_tool"), ("cpt", "exact_check_cpt")])
def test_previously_checked_examples_cannot_fill_missing_pairs(tmp_path, parent, stage, kind):
    base, eligible = parent
    pool = f"{stage}_quantitative"
    key = next(key for key, (name, _) in eligible.items() if name == pool)
    base.pools[pool].append({"instance": key, "recovery_kind": kind})
    with pytest.raises(ValueError, match="insufficient paired"):
        list(calc._select(tmp_path, base))


def test_selection_rejects_ambiguous_original_and_changed_label(tmp_path, parent):
    base, eligible = parent
    pool, task = next(iter(eligible.values()))
    rows = base.pools[pool]
    original = next(row for row in rows if row["sample_id"] == task["task_id"])
    rows.append(original.copy())
    with pytest.raises(ValueError, match="ambiguous calculation source"):
        list(calc._select(tmp_path, base))
    rows.pop()
    # Recompute the manifest so the content check has to catch the wrong label.
    _release(tmp_path, [dict(task, ground_truth="-1")])
    with pytest.raises(ValueError, match="invalid calculation source"):
        list(calc._select(tmp_path, base))


def test_cli_requires_the_exact_stage(tmp_path, harness_release, monkeypatch):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="exact tool and repair"):
        exact._run(monkeypatch, output, "--extend-dir", str(harness_release), FLAG)
    assert not list(tmp_path.glob("invalid*"))


def _check_sft(tok, task, ids, row, calls, mask):
    # Parse every assistant and tool boundary independently of the published spans.
    turns = list(_sft_turns(tok, task, ids))
    expected = [(lo, hi) for lo, hi, _, _ in turns[-2:]]
    assert list(map(tuple, row["supervised_ranges"])) == expected
    supervised = [i for lo, hi in expected for i in range(lo, hi)]
    assert [i for i, bit in enumerate(mask) if bit] == supervised
    assert all(hi - lo <= row["turn_limit"] for lo, hi, _, _ in turns)
    for (_, _, action, observation), (code, result) in zip(turns[:-1], calls, strict=True):
        call = parse_chatml_tool_call(action)
        assert call.name == "run_python" and call.arguments == {"code": code}
        assert result == observation == str(Fraction(observation))
    if row["recovery_kind"] == "correct_calculation":
        assert len(turns) == 3
        lo, stop, _, wrong = turns[0]
        assert row["failure_ranges"] == [[lo, stop - 1]]
        assert row["failure_tokens"] == [stop - lo - 1]
        assert not any(mask[lo:stop])  # Includes the incorrect action's closing <|im_end|>.
        assert Fraction(wrong) != Fraction(task["ground_truth"])
        # The next process must receive the actual observed value for the rejection check.
        family, *params = task["source_id"].split(":")
        model = calc._MODELS[family](*map(int, params))
        assert calls[1][0] == model.program(previous=Fraction(wrong))
        assert score_verifiable_task(task, rf"\boxed{{{wrong}}}") == 0
    else:
        assert len(turns) == 2 and "failure_ranges" not in row
    assert turns[-2][3] == task["ground_truth"]
    assert turns[-1][2] == rf"\boxed{{{task['ground_truth']}}}"
    assert score_verifiable_task(task, turns[-1][2]) == 1


@pytest.mark.skipif(not is_bwrap_available(), reason="requires the training sandbox")
def test_cli_executes_and_publishes_each_calculation_once(tmp_path, parent, monkeypatch):
    base, eligible = parent
    tok = _Tokenizer()
    tok.eos_token_id = tok.convert_tokens_to_ids("<|endoftext|>")
    monkeypatch.setattr(prepare.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    # The offline exact-stage fixture uses placeholder Git repairs.
    monkeypatch.setattr(prepare, "_check_repair_sources", lambda source, base: None)
    execute = EpisodeEnvSession._run_python_in_workspace
    encode = calc.encode_assistant_only_episode
    calls = defaultdict(list)
    masks = {}

    def capture_call(session, code):
        result, error = execute(session, code)
        assert not error, result
        calls[session.task["task_id"]].append((code, result))
        return result, error

    def capture_mask(*args, **kwargs):
        episode = encode(*args, **kwargs)
        masks[episode.input_ids] = episode.target_mask
        return episode

    monkeypatch.setattr(EpisodeEnvSession, "_run_python_in_workspace", capture_call)
    monkeypatch.setattr(calc, "encode_assistant_only_episode", capture_mask)
    output = tmp_path / "checked"
    exact._run(monkeypatch, output, "--extend-dir", str(base.directory), FLAG)
    new = TargetedReplay.restore(output, base.state_dict(), 0, extend=True)
    for name, old in base.pools.items():
        for row in new.pools[name][len(old):]:
            key = row["instance"]
            pool, task = eligible.pop(key)
            assert name == pool and row["sample_id"] == f"{row['recovery_kind']}:{key}"
            start = row["offset"]
            ids = new.tokens[start:start + row["tokens"]].tolist()
            if name.startswith("sft_"):
                _check_sft(tok, task, ids, row, calls.pop(key), masks.pop(tuple(ids)))
            else:
                assert row["recovery_kind"] == "calculation_cpt"
                (code, value), = calls.pop(key)
                assert value == task["ground_truth"]
                assert ids[-1] == tok.eos_token_id and tok.eos_token_id not in ids[:-1]
                program = f"```python\n{code}\n```"
                document = f"{task['prompt']}\n\n{program}\n\nExact output\n{value}"
                assert tok.decode(ids[:-1]) == document
    assert not eligible and not calls and not masks
    with pytest.raises(ValueError, match="exact tool and repair"):
        exact._run(monkeypatch, tmp_path / "duplicate", "--extend-dir", str(output), FLAG)
    assert not list(tmp_path.glob("duplicate*"))


@pytest.mark.parametrize("tasks", [quantitative_tasks, science_tasks])
@pytest.mark.parametrize("kind", SFT_KINDS)
def test_only_sft_triggers_practice_on_an_uncovered_task(tmp_path, tasks, kind):
    rows = list(islice(tasks(593), 6))
    _release(tmp_path, rows)
    sampler = StratifiedCompetenceRLSampler(tmp_path, admitted=True, seed=311)
    for row in rows:
        sampler.record_outcome(row, [0] * 6)
    source = rows[0]["source_kind"]
    topic = source.removeprefix("derived_")
    template = rows[0]["template_id"]

    def demo(task, mode):
        key = task["task_id"]
        return dict(
            sample_id=f"{mode}:{key}", instance=key, template_id=template, recovery_kind=mode,
        )

    sft = demo(rows[0], kind)
    cpt = demo(rows[1], "calculation_cpt")
    pools = {f"sft_{topic}": [sft], f"cpt_{topic}": [cpt]}
    practice = sampler.enable_replay_practice(pools)
    practice.record_sft([cpt, dict(sft, recovery_kind="other")])
    assert not practice.state_dict()["pending"]
    practice.record_sft([sft, sft])
    assert practice.state_dict()["pending"] == [[source, [template]]]
    sampler.enable_replay_practice(pools, practice.state_dict())
    sampler.next_task()
    result = sampler.next_task()
    assert result["replay_practice"] == [template]
    assert result["task_id"] in {row["task_id"] for row in rows[2:]}

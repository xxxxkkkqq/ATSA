# SPDX-License-Identifier: Apache-2.0

from math import log
from unittest.mock import patch

import pytest
import torch

from tools import probe_atsa_cycles as cycles


def test_whole_and_partial_cycles_and_ties():
    assert cycles.longest_cycle([5] * 127) is None
    assert cycles.longest_cycle([5] * 128) == cycles.Run(0, 128, 1)
    assert cycles.longest_cycle([0, 1, 2] * 43) == cycles.Run(0, 129, 3)
    assert cycles.longest_cycle([2, 3] * 65 + [4] + [1] * 130) == cycles.Run(131, 130, 1)
    assert cycles.longest_cycle([2, 3] * 65 + [4] + [5, 6] * 65) == cycles.Run(0, 130, 2)
    assert cycles.longest_cycle(list(range(128)) * 3) is None
    assert cycles.longest_cycle(list(range(256)) * 4) == cycles.Run(0, 1024, 256)
    assert cycles.longest_cycle(list(range(257)) * 4) is None


def test_positions_and_interruption_hold_last_cycle_fixed():
    first = [100, 101, 5, 6, 7] + [2, 3, 4] * 45 + [2]
    probe = cycles.Probe("after", "word", first, 2, True, cycles.Run(3, 136, 3))
    positions = probe.spans()
    assert positions["pre"] == range(2, 5)
    assert positions["one"] == range(8, 11)
    assert positions["three"] == range(14, 17)
    assert positions["late"] == range(137, 140)
    alternate = probe.interrupted()
    assert alternate[:8] == first[:8]
    assert alternate[8:11] == [5, 6, 7]
    assert alternate[11:] == first[11:]
    assert first[8:11] == [2, 3, 4]


def test_forward_positions_and_full_vocabulary_probabilities():
    values = torch.tensor([[1, 2, 3, 4], [4, 1, 1, 1]], dtype=torch.float32)
    spans = {"x": range(1, 2), "y": range(4, 5), "z": range(4, 5)}
    with patch.object(cycles, "forward_scores", return_value=values.log()) as forward:
        result = cycles.score_spans(None, "atsa", [1, 3, 2, 1, 1, 2], spans, [1, 2])
    forward.assert_called_once_with(None, "atsa", [1, 3, 2, 1], [0, 3])
    assert result["x"]["prob"] == pytest.approx(0.4)
    assert result["x"]["stop_prob"] == pytest.approx(0.5)
    assert result["x"]["stop_margin"] == pytest.approx(log(4 / 3))
    assert result["x"]["top1"] == 1
    assert result["y"]["top1"] == 0
    assert result["y"]["prob"] == pytest.approx(1 / 7)
    assert result["y"] == result["z"]


def test_rank_one_projection_and_norm_control():
    base = torch.tensor([[0.0, 1.0, 2.0], [4.0, 1.0, 3.0], [2.0, 3.0, 1.0]])
    axis = torch.tensor([[0.6], [0.8], [0.0]])
    other = base.clone()
    other[:, 1:] -= 6 * axis @ (axis.T @ base[:, 1:])
    edit = cycles.recover_edit(base, other)
    assert edit.columns.tolist() == [1, 2]
    assert edit.diagnostics["fit"] == pytest.approx(6)
    local = base[:, 1:]
    targeted = cycles.propose(edit, local, "project6")
    torch.testing.assert_close(targeted, other[:, 1:])
    # Check column-wise norms rather than just an aggregate Frobenius norm.
    for variant in ("random11", "random23", "random37"):
        control = cycles.propose(edit, local, variant)
        torch.testing.assert_close((control - local).norm(dim=0), (targeted - local).norm(dim=0))


def test_restores_on_failure_and_leaves_other_columns_intact():
    old = torch.eye(3, dtype=torch.bfloat16)
    weights = {15: old.clone()}
    new = old.clone()
    new[0, 0] = -5
    edit = cycles.recover_edit(old, new)
    with pytest.raises(RuntimeError, match="forced failure"):
        with cycles.temporary_columns(weights, {15: edit}, "project6"):
            assert torch.equal(weights[15], new)
            raise RuntimeError("forced failure")
    assert torch.equal(weights[15], old)
    with pytest.raises(ValueError, match="Instruct"):
        with cycles.temporary_columns(weights, {15: edit}, "published"):
            pass
    assert torch.equal(weights[15], old)


def test_syntax_is_not_execution_or_grade():
    assert cycles.action_type(r"\boxed{17/19}") == "boxed_number"
    assert cycles.action_type(r"\boxed{17} or \boxed{19}") == "invalid"
    prefix = '<tool_call>{"name":"run_python","arguments":{"code":"'
    suffix = '"}}</tool_call>'
    assert cycles.action_type(prefix + "raise Exception()" + suffix) == "python_ast"
    assert cycles.action_type(prefix + "bad syntax" + suffix) == "invalid"
    assert cycles.action_type(prefix + " # empty" + suffix) == "invalid"


@pytest.mark.parametrize(("layer", "untouched"), ((15, 19), (19, 15)))
def test_single_layer_projection_and_restore(layer, untouched):
    original = torch.eye(3, dtype=torch.bfloat16)
    changed = original.clone()
    changed[0, 0] = -5
    edit = cycles.recover_edit(original, changed)
    weights = {i: original.clone() for i in (15, 19)}
    with cycles.temporary_columns(weights, {15: edit, 19: edit}, f"project6-{layer}") as norms:
        assert norms == {layer: 6.0}
        assert torch.equal(weights[layer], changed)
        assert torch.equal(weights[untouched], original)
    assert all(torch.equal(weight, original) for weight in weights.values())


def test_shuffles_move_every_selected_column_and_restore_after_failure():
    original = torch.arange(130).reshape(1, -1).to(torch.bfloat16)
    other = original.clone()
    other[:, 1:129:2] *= -5
    edit = cycles.recover_edit(original, other)
    weights = {i: original.clone() for i in (15, 19)}
    permutations = set()
    for arm in ("shuffle11", "shuffle23", "shuffle37"):
        with pytest.raises(RuntimeError, match="forced failure"):
            with cycles.temporary_columns(weights, {15: edit, 19: edit}, arm) as norms:
                for layer, weight in weights.items():
                    sources = cycles.shuffle_sources(edit, layer, arm)
                    assert sources.sort().values.tolist() == list(range(1, 129, 2))
                    assert (sources != edit.columns).all()
                    permutations.add(tuple(sources.tolist()))
                    expected = original.clone()
                    expected[:, edit.columns] = original[:, sources]
                    assert torch.equal(weight, expected)
                    assert norms[layer] == float((weight.float() - original.float()).norm())
                raise RuntimeError("forced failure")
        assert all(torch.equal(weight, original) for weight in weights.values())
    assert len(permutations) == 6

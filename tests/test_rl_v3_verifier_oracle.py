# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Independent reward and admission checks for the verified RL corpus."""

from contextlib import closing
from fractions import Fraction
from itertools import combinations, product
import json
import random

import pytest

from src.agentic_rl import format_harness_action
from src.rl_v3.envs import EpisodeEnvSession, SharedRLToolResources
from src.rl_v3.objectives import score_rl_v3_episode
from src.rl_v3.sandbox import is_bwrap_available
from src.rlvr_verifiers import score_verifiable_task
from tools.build_verified_rl import _check_disjoint
from tools.build_verified_rl_admission import Rejected
from tools.build_verified_rl_tasks import FAMILIES, generated_task
from tools.verified_rl_math_sources import convert_legacy_math


def test_integer_rewards_match_python_integer_equality():
    rng = random.Random(831911)
    for split, tracks in FAMILIES.items():
        for track in ("math_tir", "stem_logic_long"):
            for family in tracks[track]:
                task = generated_task(split, track, family, 4, 89)
                for bits in (0, 16, 54, 128, 512):
                    value = rng.getrandbits(bits) * rng.choice((-1, 1))
                    task["ground_truth"] = str(value)
                    for guess in (value - 1, value, value + 1):
                        expected = float(guess == value)
                        for text in (str(guess), rf"Final answer: \boxed{{{guess:,}}}"):
                            actual = score_verifiable_task(task, text)
                            assert actual == expected, (family, value, text)


def _omega_row(family, question, answer):
    return {
        "task_id": f"dolci_rl:{family}_train_0001",
        "source_dataset": "HuggingFaceH4/Dolci-RL-Omega",
        "tier": 2,
        "verifier_type": "math",
        "verifier_payload": {},
        "prompt": question + "\nPut your final answer in \\boxed{}.",
        "ground_truth": str(answer),
    }


def _check_omega_integer(family, question, answer):
    row = _omega_row(family, question, answer)
    task = convert_legacy_math(row)
    assert task is not None, row
    assert score_verifiable_task(task, str(answer)) == 1.0
    assert score_verifiable_task(task, str(answer + 1)) == 0.0
    assert convert_legacy_math({**row, "ground_truth": str(answer + 1)}) is None


def test_imported_rational_labels_reject_the_nearest_integer():
    rng = random.Random(169917)
    for denominator in range(2, 31):
        whole = rng.randint(-60000, -10000)
        answer = Fraction(whole * denominator + 1, denominator)
        question = (
            f"What is {whole} + 1/{denominator}? "
            "Express your answer as an integer or in the form p/q where p and q are coprime."
        )
        row = _omega_row("arithmetic_mixed", question, answer)
        task = convert_legacy_math(row)
        assert task is not None, row
        latex = rf"\boxed{{-\frac{{{-answer.numerator}}}{{{answer.denominator}}}}}"
        assert score_verifiable_task(task, str(answer)) == 1.0
        assert score_verifiable_task(task, latex) == 1.0
        assert score_verifiable_task(task, str(round(answer))) == 0.0
        assert convert_legacy_math({**row, "ground_truth": str(round(answer))}) is None


def _determinant(matrix):
    if len(matrix) == 1:
        return matrix[0][0]
    result = 0
    for column, value in enumerate(matrix[0]):
        minor = [row[:column] + row[column + 1:] for row in matrix[1:]]
        result += (-1) ** column * value * _determinant(minor)
    return result


def _rank(matrix):
    # Try every square minor, largest first. The empty matrix has rank zero.
    indices = range(len(matrix))
    for size in range(len(matrix), 0, -1):
        for rows in combinations(indices, size):
            for cols in combinations(indices, size):
                submatrix = [[matrix[i][j] for j in cols] for i in rows]
                if _determinant(submatrix) != 0:
                    return size
    return 0


def test_imported_matrix_labels_match_exhaustive_minors_and_scalar_products():
    rng = random.Random(6841)
    for size in (3, 4, 5):
        for independent in range(size + 1):
            left = [[rng.randint(-8, 8) for _ in range(size)] for _ in range(size)]
            right = [[rng.randint(-8, 8) for _ in range(size)] for _ in range(size)]
            for index in range(independent, size):
                left[index] = [0] * size if independent == 0 else left[0][:]
            text = json.dumps(left)
            _check_omega_integer(
                "arithmetic_matrix_rank", f"Find the rank of the matrix:\n{text}", _rank(left)
            )
            _check_omega_integer(
                "arithmetic_matrix_determinant",
                "Calculate the determinant of the matrix, round to the nearest integer, "
                f"then find the result modulo 1000:\n{text}",
                _determinant(left) % 1000,
            )
            i, j = rng.randrange(size), rng.randrange(size)
            _check_omega_integer(
                "arithmetic_matrix_multiplication",
                f"Calculate the matrix product AB and find the value at position ({i+1}, {j+1}) "
                f"of the result:\nA =\n{text}\nB =\n{json.dumps(right)}",
                sum(left[i][k] * right[k][j] for k in range(size)),
            )


def test_imported_knight_distances_match_all_pairs_of_board_cells():
    for width in (4, 5, 6):
        board = list(product(range(width), repeat=2))
        reached = {(0, 0)}
        for moves in range(1, len(board)):
            next_cells = set()
            for x, y in reached:
                for u, v in board:
                    if sorted((abs(x - u), abs(y - v))) == [1, 2]:
                        next_cells.add((u, v))
            for cell in next_cells - reached:
                _check_omega_integer(
                    "logic_gridworld_knight_move",
                    f"Supposing you start in the bottom left (0, 0) cell of a {width}x{width} grid, "
                    f"what is minimum number of steps you can take to get to {cell}, "
                    "if your only valid moves are like a chess knight, i.e, over two squares "
                    "in one direction and over one square in a perpendicular direction in one move?",
                    moves,
                )
            reached.update(next_cells)
            if len(reached) == len(board):
                break
        assert len(reached) == len(board)


def test_split_isolation_survives_source_renames_and_code_reformatting():
    train = {
        "task_id": "train-A",
        "source_dataset": "prev_rl/phase4a/rlvr-code-tests",
        "source_id": "item17",
        "template_id": "squares",
        "prompt": "Square 32.",
        "verifier_payload": {"test_code": "def test_answer():\n    assert f(4) == 16\ntest_answer()"},
    }
    held_out = {"task_id": "held-out-B", "prompt": "Compute a median."}
    _check_disjoint([train], [held_out], set(), set())
    for duplicate in (
        {"source_id": "rlvr-code-tests", "item_id": "item17"},
        {"prompt": "  SQUARE  32.\nPublic sample checks:\nExamples: f(4) == 16"},
        {"prompt": "Square 479."},
        {"template_id": "SQUARES"},
        {"test_code": "def test_new():\n  assert f(4)==16  # case\ntest_new()"},
    ):
        with pytest.raises(Rejected, match="train/eval overlap"):
            _check_disjoint([train], [{**held_out, **duplicate}], set(), set())


@pytest.mark.skipif(not is_bwrap_available(), reason="real sandbox required")
def test_query_needs_input_evidence_even_when_the_final_guess_is_correct():
    task = generated_task("train", "agentic_ood_harness", "count", 0, 20261225)
    answer = task["ground_truth"]
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        for command, expected in (
            (f"print({answer})", 0.0),
            ("for i in range(51): print(i)", 0.0),
            ("open('input.json').read()\nfor i in range(51): print(i)", 0.0),
            ("print(open('input.json').read())", 1.0),
        ):
            with closing(EpisodeEnvSession(task, resources)) as session:
                call = format_harness_action("run_python", command, session.harness)
                submit = format_harness_action("submit_answer", answer, session.harness)
                session.step_turn(call, [], is_final_allowed_turn=False)
                assert session.step_turn(submit, [], is_final_allowed_turn=True).done
                assert score_rl_v3_episode(task, session) == expected

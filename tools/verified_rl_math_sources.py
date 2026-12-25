# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Re-solve a closed set of exact Dolci/Omega questions from the master RL corpus."""

import ast
from collections import deque
from fractions import Fraction
import json
import operator
import re

from sympy import Matrix


_ALIAS = "HuggingFaceH4/Dolci-RL-Omega"
_SOURCE = "HuggingFaceH4/Dolci-Instruct-RL-Math"
_REVISION = "88383237ad8e28ecb4f492bca2501684221da837"
_SUBSET = "hamishivi/omega-combined-no-boxed_filtered"
_ID = re.compile(
    r"dolci_rl:(arithmetic_mixed|(?:arithmetic|trans|comp)_matrix_rank|"
    r"arithmetic_matrix_determinant|arithmetic_matrix_multiplication|logic_gridworld_knight_move)"
    r"_train_[0-9]{4}"
)
_FOOTER = "\nPut your final answer in \\boxed{}."
_INDEXING = "\nUse one-based (row, column) positions."
_AXES = "\nThe grid size is rows by columns. Coordinates are (x, y) from the bottom left."
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _fraction(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _fraction(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_fraction(node.left), _fraction(node.right))
    raise ValueError("unsupported arithmetic operation")


def _arithmetic(text: str) -> Fraction:
    instruction = " Express your answer as an integer or in the form p/q where p and q are coprime."
    if not text.endswith(instruction):
        raise ValueError("unknown answer format")
    question = text.removesuffix(instruction)
    forms = [("What is the value of ", "?"), ("What is ", "?"), ("Evaluate ", "."), ("Calculate ", ".")]
    for prefix, suffix in forms:
        if question.startswith(prefix) and question.endswith(suffix):
            question = question.removeprefix(prefix).removesuffix(suffix)
            break
    return exact_arithmetic(question)


def exact_arithmetic(question: str) -> Fraction:
    """Evaluate only the four elementary operations on small integer literals."""
    if not re.fullmatch(r"[0-9 ()+*/-]{1,120}", question):
        raise ValueError("not a four-operation expression")
    return _fraction(ast.parse(question, mode="eval").body)


def _matrix(text: str) -> Matrix:
    rows = json.loads(text)
    if not isinstance(rows, list) or not 3 <= len(rows) <= 6:
        raise ValueError("unsupported matrix")
    for row in rows:
        if not isinstance(row, list) or not 3 <= len(row) <= 6 or len(row) != len(rows[0]):
            raise ValueError("invalid matrix shape")
        if any(type(x) is not int or abs(x) > 1000 for x in row):
            raise ValueError("expected small integers")
    return Matrix(rows)


def _square(text: str, family: str) -> tuple[str, int]:
    start = text.index("[[")
    end = text.index("]]", start) + 2
    matrix = _matrix(text[start:end])
    question = text[:start] + "M" + text[end:]
    if matrix.rows != matrix.cols:
        raise ValueError("expected a square matrix")
    # Some comp_matrix_rank IDs actually contain probability questions.
    if family.endswith("_rank") and question in {
        "Determine the rank of the following matrix:\nM",
        "What is the rank of the matrix:\nM?",
        f"Compute the rank of the given {matrix.rows}x{matrix.cols} matrix:\nM",
        "Calculate the rank of matrix A where A =\nM",
        "Find the rank of the matrix:\nM",
    }:
        return "matrix_rank", matrix.rank()
    if family.endswith("_determinant") and question in {
        "Calculate the determinant of the matrix, round to the nearest integer, then find the result modulo 1000:\nM",
        "Compute |A| for the matrix A =\nM\nRound to the nearest integer, then take the result modulo 1000.",
        "What is the determinant of the matrix:\nM? Round to the nearest integer, then express your answer modulo 1000.",
        "Find the determinant of the following matrix. Round to the nearest integer, then give your answer modulo 1000:\nM",
        "Determine the value of det(A) where A =\nM\nRound to the nearest integer, then give your answer as det(A) mod 1000.",
    }:
        return "matrix_determinant", int(matrix.det()) % 1000
    raise ValueError("unrecognized matrix question")


def _product(text: str) -> tuple[str, int]:
    question, matrices = text.split("\nA =\n")
    a, b = matrices.split("\nB =\n")
    left, right = _matrix(a), _matrix(b)
    if left.cols != right.rows:
        raise ValueError("incompatible matrix shapes")
    product = left * right
    forms = [
        ("Calculate the matrix product AB and find the ", " of the result:"),
        ("Find the ", " of the product of the following matrices:"),
        ("What is the ", " when matrix A is multiplied by matrix B?"),
        ("Compute the ", " of the product matrix AB given:"),
    ]
    for prefix, suffix in forms:
        if question.startswith(prefix) and question.endswith(suffix):
            target = question.removeprefix(prefix).removesuffix(suffix)
            if target == "sum of all entries":
                return "product_sum", int(sum(product))
            if target == "sum of absolute values of all entries":
                return "product_abs_sum", int(sum(map(abs, product)))
            if target == "trace (sum of diagonal elements)" and product.rows == product.cols:
                return "product_trace", int(product.trace())
            entry = re.fullmatch(r"value at position \(([1-6]), ([1-6])\)", target)
            if entry:
                row, col = map(int, entry.groups())
                if row <= product.rows and col <= product.cols:
                    return "product_entry", int(product[row - 1, col - 1])
    raise ValueError("unrecognized matrix product request")


_GRID = re.compile(
    r"Supposing you start in the bottom left \(0, 0\) cell of a ([3-9])x([3-9]) grid, "
    r"what is minimum number of steps you can take to get to (?:\(([0-8]), ([0-8])\)|the top right), "
    r"if your only valid moves are (?:like a chess knight, i\.e, over two squares in one direction "
    r"and over one square in a perpendicular direction in one move\?|to move over ([1-6]) squares "
    r"in one direction and over ([1-6]) squares in a perpendicular direction \(at once\)\? "
    r"\(Assume you cannot move off the grid\.\))"
)


def _distance(width: int, height: int, target: tuple[int, int], a: int, b: int) -> int:
    queue = deque([(0, 0, 0)])
    visited = {(0, 0)}
    while queue:
        x, y, steps = queue.popleft()
        if (x, y) == target:
            return steps
        for dx, dy in ((a, b), (b, a)):
            for u in (x - dx, x + dx):
                for v in (y - dy, y + dy):
                    if 0 <= u < width and 0 <= v < height and (u, v) not in visited:
                        visited.add((u, v))
                        queue.append((u, v, steps + 1))
    raise ValueError("target is unreachable")


def _knight(text: str) -> int:
    match = _GRID.fullmatch(text)
    if not match:
        raise ValueError("unrecognized knight movement")
    height, width, x, y, a, b = match.groups()
    h, w = int(height), int(width)
    target = (int(x), int(y)) if x is not None else (w - 1, h - 1)
    move = (int(a), int(b)) if a is not None else (2, 1)
    answer = _distance(w, h, target, *move)
    if x is not None and h != w and target[0] < h and target[1] < w:
        if _distance(h, w, target, *move) != answer:
            raise ValueError("ambiguous grid orientation")
    return answer


def _canonical(row: dict) -> dict | None:
    task_id, prompt = row.get("task_id"), row.get("prompt")
    if not isinstance(task_id, str) or not isinstance(prompt, str) or len(prompt) > 600:
        return None
    match = _ID.fullmatch(task_id)
    if not match or not prompt.endswith(_FOOTER):
        return None
    family = match[1]
    body = prompt.removesuffix(_FOOTER)
    track = "math_tir"
    note = ""
    try:
        if family == "arithmetic_mixed":
            answer = _arithmetic(body)
        elif family == "logic_gridworld_knight_move":
            track = "stem_logic_long"
            body = body.removesuffix(_AXES)
            answer = _knight(body)
            note = _AXES
        elif family == "arithmetic_matrix_multiplication":
            body = body.removesuffix(_INDEXING)
            family, answer = _product(body)
            if family == "product_entry":
                note = _INDEXING
        else:
            family, answer = _square(body, family)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None
    return {
        "task_id": task_id,
        "source_id": task_id.removeprefix("dolci_rl:"),
        "source_kind": "revalidated_math",
        "source_dataset": _SOURCE,
        "source_revision": _REVISION,
        "source_subset": _SUBSET,
        "template_id": f"{track}.omega.{family}",
        "split": "train",
        "rl_track": track,
        "difficulty_tier": 2,
        "verifier_type": "math",
        "verifier_payload": {"exact_fraction": True} if "/" in str(answer) else {"exact_integer": True},
        "prompt": body + note + _FOOTER,
        "ground_truth": str(answer),
    }


def convert_legacy_math(raw: dict) -> dict | None:
    """Only admit the original task when a fresh exact solution agrees with its label."""
    if (raw.get("source_dataset") != _ALIAS or raw.get("verifier_type") != "math"
            or raw.get("tier") != 2 or raw.get("verifier_payload") != {}):
        return None
    canonical = _canonical(raw)
    if canonical is None or canonical["ground_truth"] != raw.get("ground_truth"):
        return None
    return canonical


def validate_legacy_math(row: dict) -> bool:
    """Reconstruct the entire normalized record without consulting its stored answer."""
    return row == _canonical(row)

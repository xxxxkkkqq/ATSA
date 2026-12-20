# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""One-shot CPU-only math worker, exec'd directly; never imports the trainer or torch."""

from __future__ import annotations

import ast
import io
import json
import keyword
import math
import re
import resource
import sys
import tokenize


# Applied before importing SymPy. Six concurrent workers use at most 1.5 GiB of
# address space in total; a normal worker needs about 50 MiB RSS, not a model copy.
_MEMORY_BYTES = 256 * 1024 * 1024
_CPU_SECONDS = 2
_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_NUMBER_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")


def _equivalent(pred: str, gold: str) -> bool:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        standard_transformations,
        stringify_expr,
    )

    functions = {
        name: getattr(sp, name)
        for name in (
            "sqrt", "sin", "cos", "tan", "asin", "acos", "atan",
            "sinh", "cosh", "tanh", "exp", "log", "Abs", "factorial", "factorial2",
        )
    }
    functions.update({"ln": sp.log, "abs": sp.Abs})
    constants = {"pi": sp.pi, "E": sp.E, "I": sp.I}
    namespace = {
        **functions, **constants,
        "Symbol": sp.Symbol, "Integer": sp.Integer, "Float": sp.Float,
        "Rational": sp.Rational,
    }
    transforms = standard_transformations + (implicit_multiplication_application, convert_xor)

    def build(node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.BinOp):
            left, right = build(node.left), build(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                if (
                    isinstance(left, sp.Integer)
                    and isinstance(right, sp.Integer)
                    and abs(int(left)) > 1
                    and abs(int(right)) > 10_000
                ):
                    raise ValueError("exponent too large")
                return left ** right
        elif isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.UAdd):
                return build(node.operand)
            if isinstance(node.op, ast.USub):
                return -build(node.operand)
        elif isinstance(node, ast.Name) and node.id in constants:
            return constants[node.id]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            # Only token-generated literal constructors and fixed math functions;
            # no eval, attributes, subscripts, comprehensions or arbitrary calls.
            if name in ("Symbol", "Integer", "Float") and len(node.args) == 1:
                arg = node.args[0]
                if isinstance(arg, ast.Constant):
                    value = arg.value
                    if name == "Symbol" and isinstance(value, str) and _NAME_RE.fullmatch(value):
                        return sp.Symbol(value)
                    if name == "Integer" and type(value) is int:
                        return sp.Integer(value)
                    if name == "Float" and isinstance(value, str) and _NUMBER_RE.fullmatch(value):
                        return sp.Float(value)
            if name == "Rational" and 1 <= len(node.args) <= 2:
                return sp.Rational(*(build(arg) for arg in node.args))
            if name in functions and 1 <= len(node.args) <= 2:
                built_args = [build(arg) for arg in node.args]
                if name in ("factorial", "factorial2") and len(built_args) == 1:
                    a0 = built_args[0]
                    if isinstance(a0, sp.Integer) and (int(a0) < 0 or int(a0) > 5000):
                        raise ValueError("factorial argument out of bounds")
                return functions[name](*built_args)
        raise ValueError("unsupported math syntax")

    def parse(text: str) -> sp.Expr:
        if not isinstance(text, str) or not text or len(text) > 256:
            raise ValueError("invalid math expression")
        # Reject Python syntax before transformations can reinterpret it. Decimal
        # points belong to NUMBER tokens, so attribute access remains forbidden.
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.NAME:
                if not _NAME_RE.fullmatch(tok.string) or keyword.iskeyword(tok.string):
                    raise ValueError("invalid math name")
            elif tok.type == tokenize.NUMBER:
                if not _NUMBER_RE.fullmatch(tok.string):
                    raise ValueError("invalid number")
            elif tok.type == tokenize.OP and tok.string in ("+", "-", "*", "/", "**", "^", "(", ")", "!"):
                pass
            elif tok.type == tokenize.ERRORTOKEN and tok.string == "!":
                pass
            elif tok.type not in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER):
                raise ValueError("invalid math token")
        # SymPy's normal implicit multiplication/power transformations, but NOT
        # parse_expr/eval: construct only the small arithmetic AST above.
        code = stringify_expr(text, {}, namespace, transforms)
        return build(ast.parse(code, mode="eval").body)

    e_pred, e_gold = parse(pred), parse(gold)
    if any(e.has(sp.nan, sp.zoo, sp.oo, -sp.oo) for e in (e_pred, e_gold)):
        return False
    diff = sp.simplify(e_pred - e_gold)
    if diff == 0:
        return True
    if not diff.free_symbols:
        value = complex(diff.evalf())
        return math.isfinite(value.real) and math.isfinite(value.imag) and abs(value) <= 1e-6
    return False


def main() -> int:
    try:
        resource.setrlimit(resource.RLIMIT_AS, (_MEMORY_BYTES, _MEMORY_BYTES))
        resource.setrlimit(resource.RLIMIT_CPU, (_CPU_SECONDS, _CPU_SECONDS))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
        pred, gold = json.load(sys.stdin)
        result = _equivalent(pred, gold)
    except Exception:
        result = False
    sys.stdout.write("1\n" if result else "0\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

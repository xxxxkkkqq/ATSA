# SPDX-License-Identifier: Apache-2.0

"""Train-only arithmetic v2 adapters. Derive each target from the printed problem."""

from collections import Counter
from fractions import Fraction
import hashlib
from pathlib import Path
import re

from tools.verified_rl_math_sources import exact_arithmetic


SOURCE = "SagheerLab/Arithmetic-Reasoning"
REVISION = "223db649c15ace01fa87c0a13241ec3ffb08ddf9"
_SHARD = "parquet/train-00000-of-00048.parquet"
_SHA256 = "bc2fe194e5792f7efea80618cafea93a2d731fbbb8712751b4d25be9fc5bcd06"
_COLUMNS = ["id", "instruction", "answer_value", "skill", "level", "template_id"]
_LEVELS = {
    "order_of_operations": (2, 3, 4, 5),
    "fraction_add_sub": (2, 3, 4, 5),
    "fraction_mul_div": (2, 3, 4, 5),
    "linear_equation": (3, 4, 5),
    "ratio": (2, 3, 4, 5),
    "percent_change": (4, 5),
    "unit_conversion": (4,),
}
_FORMAT = "\nUse an integer for whole numbers, otherwise a reduced fraction p/q. Omit units."
_EXPRESSION = re.compile(
    r"(?:What is(?: the value of)?|Calculate|Work out|Evaluate|Find(?: the value of)?|Compute|Simplify) "
    r"([0-9 +×÷/()-]+?)(?:, using the order of operations| in lowest terms| and simplify the result)?[.?]"
)


def _mixed_number(match: re.Match) -> str:
    whole, part, denominator = map(int, match.groups())
    if not 0 < part < denominator:
        raise ValueError("invalid mixed number")
    return f"({whole}+{part}/{denominator})"


def _equation(question: str) -> Fraction:
    # Only accept the linear forms used in this split. Multiplication by an
    # unknown and division by a variable are never allowed in the parser.
    match = re.fullmatch(r"Solve for ([a-z]): (.+) = (.+)\.", question)
    if not match:
        raise ValueError("unsupported equation")
    variable, left, right = match.groups()
    if set(re.findall(r"[a-z]", left + right)) != {variable}:
        raise ValueError("unexpected variable")
    left, right = (side.replace(variable, "x").replace(" ", "") for side in (left, right))
    if re.fullmatch(r"-?\d*x[+-]\d+", left) and re.fullmatch(r"-?\d*x[+-]\d+", right):
        def coefficients(side: str) -> tuple[int, int]:
            slope, offset = side.split("x")
            return int(slope + "1" if slope in ("-", "") else slope), int(offset)

        a, b = coefficients(left)
        c, d = coefficients(right)
        return Fraction(d - b, a - c)
    brackets = re.fullmatch(r"(\d+)\(x([+-]\d+)\)=(\d+)\(x([+-]\d+)\)([+-]\d+)", left + "=" + right)
    if brackets:
        a, b, c, d, e = map(int, brackets.groups())
        return Fraction(c * d + e - a * b, a - c)
    quotients = re.fullmatch(r"\(x([+-]\d+)\)/(\d+)=\(x([+-]\d+)\)/(\d+)([+-]\d+)", left + "=" + right)
    if quotients:
        a, b, c, d, e = map(int, quotients.groups())
        if b and d:
            return Fraction(c * b + e * b * d - a * d, d - b)
    if re.fullmatch(r"x/\d+\+x/\d+\+x/\d+", left) and re.fullmatch(r"-?\d+(?:/\d+)?", right):
        return Fraction(right) / exact_arithmetic(left.replace("x", "1"))
    raise ValueError("unsupported linear form")


def _solve(skill: str, question: str) -> Fraction:
    if skill in ("order_of_operations", "fraction_add_sub", "fraction_mul_div"):
        match = _EXPRESSION.fullmatch(question)
        if match:
            expr = re.sub(r"(\d+) (\d+)/(\d+)", _mixed_number, match[1])
            # Parenthesize simple fractions so that a ÷ b/c means a ÷ (b/c).
            expr = re.sub(r"\d+/\d+", r"(\g<0>)", expr)
            return exact_arithmetic(expr.replace("×", "*").replace("÷", "/"))
    elif skill == "linear_equation":
        return _equation(question)
    elif skill == "ratio":
        share = re.fullmatch(
            r"Share (\d+) in the ratio (\d+:\d+(?::\d+)?)\. How much is the (first|second|third) share\?",
            question,
        )
        if share:
            parts = list(map(int, share[2].split(":")))
            index = ("first", "second", "third").index(share[3])
            if index < len(parts):
                return Fraction(int(share[1]) * parts[index], sum(parts))
        difference = re.fullmatch(
            r"A and B share some money in the ratio (\d+):(\d+)\. B gets (\d+) more than A\. How much does A get\?",
            question,
        )
        if difference:
            a, b, delta = map(int, difference.groups())
            if b > a:
                return Fraction(a * delta, b - a)
        chain = re.fullmatch(
            r"A:B = (\d+):(\d+) and B:C = (\d+):(\d+)\. If the total of A, B and C is (\d+), what is C\?",
            question,
        )
        if chain:
            a, b, u, v, total = map(int, chain.groups())
            return Fraction(total * b * v, a * u + b * u + b * v)
    elif skill == "percent_change":
        reverse = re.fullmatch(
            r"After an? (\d+)% (increase|decrease), a value is (\d+(?:\.\d+)?)\. What was the original value\?",
            question,
        )
        if reverse:
            pct = int(reverse[1]) if reverse[2] == "increase" else -int(reverse[1])
            return Fraction(reverse[3]) * 100 / (100 + pct)
        change = re.fullmatch(
            r"A value of (\d+) is increased by (\d+)% and then decreased by (\d+)%\. What is the final value\?",
            question,
        )
        if change:
            value, up, down = map(int, change.groups())
            return Fraction(value * (100 + up) * (100 - down), 10000)
    elif skill == "unit_conversion":
        flow = re.fullmatch(
            r"A pump moves (\d+) milliliters every (\d+) seconds\. How many liters does it move in (\d+) minutes\?",
            question,
        )
        if flow:
            volume, seconds, minutes = map(int, flow.groups())
            return Fraction(volume * minutes * 60, seconds * 1000)
        speed = re.fullmatch(
            r"A train moves at a steady (\d+) kilometers per hour\. How far, in meters, does it travel in (\d+) seconds\?",
            question,
        )
        if speed:
            return Fraction(int(speed[1]) * int(speed[2]) * 1000, 3600)
    raise ValueError("unrecognized problem")


def convert_arithmetic(raw: dict) -> dict | None:
    skill, level = raw["skill"], raw["level"]
    prompt, item, template = raw["instruction"], raw["id"], raw["template_id"]
    if (
        type(level) is not int or level not in _LEVELS.get(skill, ())
        or not re.fullmatch(r"ar2-[0-9a-f]{16}", item) or len(prompt) > 250
        or not template.startswith(skill + ".")
    ):
        return None
    try:
        answer = _solve(skill, prompt)
        if answer != Fraction(raw["answer_value"]):
            return None
    except (ValueError, ZeroDivisionError, SyntaxError):
        return None
    return {
        "task_id": f"arithmetic-v2:{item}", "source_id": item,
        "source_dataset": SOURCE, "source_revision": REVISION, "source_kind": "arithmetic_v2",
        "source_level": level, "source_template": template,
        "template_id": f"math_tir.arithmetic_v2.{skill}", "split": "train", "rl_track": "math_tir",
        "difficulty_tier": 1 if level <= 3 else 2,
        "prompt": prompt + _FORMAT, "ground_truth": str(answer), "verifier_type": "math",
        "verifier_payload": {"exact_integer" if answer.denominator == 1 else "exact_fraction": True},
    }


def validate_arithmetic(row: dict) -> bool:
    template = row.get("source_template", "")
    return convert_arithmetic({
        "id": row["source_id"], "skill": template.partition(".")[0],
        "instruction": row["prompt"].removesuffix(_FORMAT), "answer_value": row["ground_truth"],
        "template_id": template, "level": row.get("source_level"),
    }) == row


def arithmetic_tasks(path: Path, sources: dict) -> list[dict]:
    import pyarrow.parquet as pq

    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _SHA256:
            raise ValueError("expected the pinned v2 training shard")
    counts = Counter()
    tasks = []
    with pq.ParquetFile(path) as shard:
        for batch in shard.iter_batches(columns=_COLUMNS, batch_size=2048, use_threads=False):
            for raw in batch.to_pylist():
                key = raw["skill"], raw["level"]
                if key[1] not in _LEVELS.get(key[0], ()) or counts[key] >= 96:
                    continue
                task = convert_arithmetic(raw)
                if task is not None:
                    tasks.append(task)
                    counts[key] += 1
        sources[f"{SOURCE}@{REVISION}/{_SHARD}"] = {
            "sha256": _SHA256, "rows": shard.metadata.num_rows, "license": "Apache-2.0",
            "rebuild": "05decdfe8ffe172f216d6d6703f8c08c964fa111", "rebuilt_on": "2026-12-06",
            "split": "train", "eligible_before_dedup": len(tasks),
            "adaptation": "Questions only, recomputed rational labels, at most 96 per skill and level.",
        }
    if not tasks:
        raise ValueError("no verified arithmetic tasks")
    return tasks

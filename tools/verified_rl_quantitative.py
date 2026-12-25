# SPDX-License-Identifier: Apache-2.0

"""Paired quantitative exercises with exact checks and short executable solutions."""

from collections.abc import Iterator
from fractions import Fraction
from itertools import product
import random


SOURCE = "atsa/quantitative-transfer-20261225"
SOURCE_DATE = "2026-12-25"
_PAIRS = 32
_FORMAT = " Use an integer for whole numbers, otherwise a reduced fraction p/q. Omit units."


def _rail(params, bundle):
    length, pieces, kerf = params
    count = pieces - 2 if bundle else 1
    question = (
        f"What is the combined length in mm of {count} finished pieces?"
        if bundle
        else "How long is one finished piece in mm?"
    )
    prompt = (
        f"A {length} mm rail is sawn into {pieces} equal pieces. Each of the {pieces - 1} "
        f"cuts removes {kerf} mm of material. There is no other waste. {question}"
    )
    waste = (pieces - 1) * kerf
    size = (length - waste) // pieces
    answer = count * size
    # Reassemble the rail, interleaving a saw gap between neighboring pieces.
    check = next(count * x for x in range(1, length) if x + (pieces - 1) * (x + kerf) == length)
    solution = (
        f"The cuts remove {pieces - 1} × {kerf} = {waste} mm. Each piece measures "
        f"({length} - {waste})/{pieces} = {size} mm. This gives {pieces} × {size} + "
        f"{waste} = {length} mm before cutting."
    )
    if bundle:
        solution += f" The requested pieces span {count} × {size} = {answer} mm."
    code = f"""length, pieces, gap = {length}, {pieces}, {kerf}
size, rem = divmod(length - (pieces - 1) * gap, pieces)
assert rem == 0 and size + (pieces - 1) * (size + gap) == length
print({count} * size)"""
    return prompt, answer, check, solution, code


def _dryer(params, entire):
    active, idle, duration, pause = params
    question = (
        "How many watt-hours does it use over the entire session?"
        if entire
        else "How many watt-hours does it use during active drying alone?"
    )
    prompt = (
        f"A dryer draws {active} W when drying and {idle} W on standby. In a {duration}-minute "
        f"session it spends {pause} minutes on standby and the rest drying. {question}"
    )
    minutes = duration - pause
    running = Fraction(active * minutes, 60)
    standby = Fraction(idle * pause, 60)
    answer = running + standby if entire else running
    watts = [active] * minutes + ([idle] * pause if entire else [])
    check = Fraction(sum(power * 60 for power in watts), 3600)
    solution = (
        f"Drying takes {duration} - {pause} = {minutes} minutes. The active energy is "
        f"{active} × {minutes}/60 = {running} Wh."
    )
    if entire:
        solution += (
            f" Standby uses {idle} × {pause}/60 = {standby} Wh. Together these give "
            f"{running} + {standby} = {answer} Wh."
        )
    else:
        solution += f" Dividing {running} Wh by {active} W gives back {minutes}/60 hours."
    code = f"""from fractions import Fraction
power, idle, total, pause = {active}, {idle}, {duration}, {pause}
drying = Fraction(power * (total - pause), 60)
session = drying + Fraction(idle * pause, 60)
assert session * 60 == power * total - (power - idle) * pause
print({"session" if entire else "drying"})"""
    return prompt, answer, check, solution, code


def _tank(params, withdrawn):
    start, added, p, q = params
    question = (
        "How many liters were drained in total across both drains?"
        if withdrawn
        else "How many liters are in the tank after the second drain?"
    )
    prompt = (
        f"A tank holds {start} L of water. An operator drains 1/{p} of it, pours in {added} L, "
        f"then drains 1/{q} of the new volume. Nothing spills. {question}"
    )
    first = Fraction(start, p)
    interim = start - first + added
    second = interim / q
    drained = first + second
    left = interim - second
    answer = drained if withdrawn else left
    # Original water is exposed to both drains, added water only to the second.
    retained = Fraction(start * (p - 1) * (q - 1), p * q) + Fraction(added * (q - 1), q)
    check = start + added - retained if withdrawn else retained
    solution = (
        f"The first drain removes {first} L. Before the second drain the tank contains "
        f"{start} - {first} + {added} = {interim} L, so the second drain removes "
        f"({interim})/{q} = {second} L."
    )
    if withdrawn:
        solution += f" Both drains together remove {first} + {second} = {drained} L."
    else:
        solution += f" The tank retains {interim} - {second} = {left} L."
    solution += f" Volume balances since {drained} + {left} = {start + added} L."
    code = f"""from fractions import Fraction
start, added = {start}, {added}
first = Fraction(start, {p})
volume = start - first + added
second = volume / {q}
left = volume - second
assert left + first + second == start + added
print({"first + second" if withdrawn else "left"})"""
    return prompt, answer, check, solution, code


def _recorder(params, strict):
    channels, bits, limit = params
    condition = "strictly fewer than" if strict else "at most"
    prompt = (
        f"A recorder stores x channels at y bits per channel per frame with no overhead. The "
        f"settings are integers with 1 <= x <= {channels} and 1 <= y <= {bits}. How many "
        f"ordered settings (x,y) use {condition} {limit} bits per frame?"
    )
    cap = limit - int(strict)
    counts = [min(bits, cap // x) for x in range(1, channels + 1)]
    answer = sum(counts)
    sizes = (x * y for x in range(1, channels + 1) for y in range(1, bits + 1))
    check = sum(size < limit if strict else size <= limit for size in sizes)
    solution = (
        f"The frame size xy is integral, so the budget is xy <= {cap}. For each x, "
        f"the number of positive y values is min({bits}, floor({cap}/x)). For x from 1 to "
        f"{channels} the counts are {counts}, totaling {answer}."
    )
    comparison = "<" if strict else "<="
    code = f"""channels, bits, limit = {channels}, {bits}, {limit}
choices = range(1, channels + 1)
count = sum(x * y {comparison} limit for x in choices for y in range(1, bits + 1))
assert count == sum(min(bits, ({"limit - 1" if strict else "limit"}) // x) for x in choices)
print(count)"""
    return prompt, answer, check, solution, code


def _inspection(params, origin):
    size, a, b = params
    question = (
        "Given that the part needs rework, what is the probability it came from line A?"
        if origin
        else "Given that the part came from line A, what is the probability it needs rework?"
    )
    prompt = (
        f"Lines A and B each made {size} parts. Exactly {a} parts from A and {b} from B need "
        f"rework. One part is picked uniformly from the combined output. {question}"
    )
    denominator = a + b if origin else size
    answer = Fraction(a, denominator)
    population = [(line, i < count) for line, count in (("A", a), ("B", b)) for i in range(size)]
    if origin:
        eligible = [line == "A" for line, rework in population if rework]
        condition = f"Among the {a} + {b} = {a + b} parts needing rework, {a} came from A."
        test = "[line == 'A' for line, bad in parts if bad]"
    else:
        eligible = [rework for line, rework in population if line == "A"]
        condition = f"Among the {size} parts made by A, {a} need rework."
        test = "[bad for line, bad in parts if line == 'A']"
    check = Fraction(sum(eligible), len(eligible))
    solution = f"{condition} The probability within this group is {a}/{denominator}."
    code = f"""from fractions import Fraction
parts = [(line, i < n) for line, n in [('A', {a}), ('B', {b})] for i in range({size})]
hits = {test}
assert sum(hits) == {a} and 0 < sum(hits) < len(hits)
print(Fraction(sum(hits), len(hits)))"""
    return prompt, answer, check, solution, code


def _dilution(params, added):
    start, initial, target = params
    question = (
        "How many grams of water were added?"
        if added
        else "How many grams does the final mixture weigh?"
    )
    prompt = (
        f"A {start} g sample of syrup is {initial}% sugar by mass. A cook adds only pure water "
        f"until the mixture is {target}% sugar by mass. No mass is lost. {question}"
    )
    sugar = Fraction(start * initial, 100)
    final = sugar * 100 / target
    answer = final - start if added else final
    # Each gram of water offsets target/100 grams of excess sugar.
    water = Fraction(start * (initial - target), target)
    check = water if added else start + water
    solution = (
        f"Sugar mass stays at {start} × {initial}/100 = {sugar} g. "
        f"The final mass is ({sugar}) × 100/{target} = {final} g."
    )
    if added:
        solution += f" Water accounts for the increase of {final} - {start} = {water} g."
    else:
        solution += f" At {target}% this yields ({final}) × {target}/100 = {sugar} g of sugar."
    code = f"""from fractions import Fraction
start, initial, target = {start}, {initial}, {target}
sugar = Fraction(start * initial, 100)
final = sugar / Fraction(target, 100)
water = final - start
assert water > 0 and water * target == start * (initial - target)
print({"water" if added else "final"})"""
    return prompt, answer, check, solution, code


_FAMILIES = {
    "rail": (1, _rail, (range(65, 400), range(4, 10), range(1, 5))),
    "dryer": (2, _dryer, (range(120, 601, 60), range(6, 31, 3), range(18, 34), range(3, 13))),
    "tank": (2, _tank, (range(24, 81), range(3, 21), range(3, 6), range(4, 7))),
    # Every limit is attainable even at the smallest channel and bit bounds.
    "recorder": (3, _recorder, (range(4, 10), range(5, 12), (6, 8, 9, 10, 12, 15, 16, 20))),
    "inspection": (2, _inspection, (range(12, 23), range(2, 12), range(2, 11))),
    "dilution": (
        2,
        _dilution,
        (range(25, 121, 5), range(35, 61, 5), (10, 12, 15, 18, 20, 24, 25, 30)),
    ),
}


def _eligible(family: str, params: tuple[int, ...]) -> bool:
    if family == "rail":
        length, pieces, kerf = params
        return (length - (pieces - 1) * kerf) % pieces == 0
    if family == "inspection":
        size, a, b = params
        return size != a + b
    return True


def _example(family: str, params: tuple[int, ...], variant: int) -> tuple[dict, dict]:
    tier, solve, _ = _FAMILIES[family]
    prompt, value, check, solution, code = solve(params, bool(variant))
    source_id = f"{family}:{variant}:" + ":".join(map(str, params))
    if value != check:
        raise ValueError(f"independent answers disagree for {source_id}")
    verifier = "exact_integer" if value.denominator == 1 else "exact_fraction"
    task = {
        "task_id": f"{SOURCE}:{source_id}",
        "source_id": source_id,
        "source_dataset": SOURCE,
        "source_date": SOURCE_DATE,
        "source_kind": "derived_quantitative",
        "template_id": f"math_tir.quantitative.{family}",
        "split": "train",
        "rl_track": "math_tir",
        "difficulty_tier": tier,
        "verifier_type": "math",
        "verifier_payload": {verifier: True},
        "prompt": prompt + _FORMAT,
        "ground_truth": str(value),
    }
    # One direct answer and one tool-assisted answer per contrast pair.
    direct = variant == random.Random(f"{SOURCE}:{family}:{params}").randrange(2)
    demo = {"direct_answer": direct, "answer": solution + rf" \boxed{{{value}}}"}
    if not direct:
        demo["code"] = code
    return task, demo


def quantitative_tasks(seed: int) -> Iterator[dict]:
    for family, (_, _, domains) in _FAMILIES.items():
        rng = random.Random(f"{SOURCE}:{seed}:{family}")
        candidates = [params for params in product(*domains) if _eligible(family, params)]
        for params in rng.sample(candidates, _PAIRS):
            for variant in (0, 1):
                task, _ = _example(family, params, variant)
                yield task


def _checked_demo(row: dict) -> dict | None:
    """Only reconstruct bounded inputs from the source ID, never execute stored text."""
    source_id = row.get("source_id")
    if not isinstance(source_id, str) or len(source_id) > 80:
        return None
    try:
        family, query, *numbers = source_id.split(":")
        domains = _FAMILIES[family][2]
        params = tuple(map(int, numbers))
    except (KeyError, ValueError):
        return None
    if query not in ("0", "1") or len(params) != len(domains):
        return None
    if not all(x in domain for x, domain in zip(params, domains, strict=True)) or not _eligible(
        family, params
    ):
        return None
    task, demo = _example(family, params, int(query))
    if row != task or type(row["difficulty_tier"]) is not int:
        return None
    if not all(flag is True for flag in row["verifier_payload"].values()):
        return None
    return demo


def validate_quantitative(row: dict) -> bool:
    return _checked_demo(row) is not None


def quantitative_demo(row: dict) -> dict:
    demo = _checked_demo(row)
    if demo is None:
        raise ValueError("invalid quantitative training example")
    return demo

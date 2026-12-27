# SPDX-License-Identifier: Apache-2.0
"""Frozen English numeric-response diagnostic, held out from all training.

Run: python tools/atsa_skill_exam.py NEW_DIRECTORY
Only 'prompt' is public to a model. The Python items test prediction of outputs
and repairs without a tool, not the execution or recovery of live tool calls.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

SCHEMA = "atsa-skill-v1"
_MODULES = (
    "arithmetic", "algebra", "quantities", "contrasts", "modeling", "probability",
    "physics", "python", "debugging", "verification",
)


def parse_answer(text: str) -> str | None:
    """One entire canonical number, optionally boxed. No explanation or suffix."""
    if not isinstance(text, str) or len(text) > 256:
        return None
    field = text.strip()
    box = re.fullmatch(r"\\boxed\{([^{}]+)\}", field)
    if box:
        field = box[1].strip()
    if not re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", field):
        return None
    return field if str(Fraction(field)) == field else None


def grade(text: str, answer: str) -> bool:
    return isinstance(answer, str) and parse_answer(text) == answer


def _item(template, level, prompt, value, params, variant=None):
    return dict(split="eval", module=template.split(".")[0], template_id=template,
                level=level, prompt=prompt, answer=str(value), params=params, variant=variant)


def _arithmetic(rng):
    a, b = rng.sample(range(12, 99), 2)
    yield [_item("arithmetic.difference", "L1", f"Compute the signed difference {a} - {b}.",
                 a - b, dict(a=a, b=b))]

    a, b = rng.sample(range(3, 24), 2)
    yield [_item("arithmetic.product", "L1", f"Multiply {a} by {b}. What is the product?",
                 a * b, dict(a=a, b=b))]

    a, b, c = rng.sample(range(4, 23), 3)
    yield [_item("arithmetic.precedence", "L2", f"Evaluate {a} + {b} * {c}.",
                 a + b * c, dict(a=a, b=b, c=c))]

    left, right = rng.sample(range(3, 16), 2)
    a, b = rng.randrange(1, left), rng.randrange(1, right)
    yield [_item("arithmetic.fractions", "L2", f"Subtract {b}/{right} from {a}/{left}. Keep the sign.",
                 Fraction(a, left) - Fraction(b, right), dict(a=a, left=left, b=b, right=right))]

    a, b = rng.sample(range(3, 21), 2)
    c = rng.randint(2, 16)
    yield [_item("arithmetic.division", "L2", f"Divide {a}/{b} by {c}.",
                 Fraction(a, b * c), dict(a=a, b=b, c=c))]


def _equivalent(name, equation, story, answer, **params):
    """Same problem under a supplied equation and a verbal representation."""
    return [
        _item(f"algebra.{name}", "L2", f"Solve for x in {equation}.", answer, params, "equation"),
        _item(f"quantities.{name}", "L2", story, answer, params, "story"),
    ]


def _relations(rng):
    base, hours = rng.randint(6, 29), rng.randint(2, 11)
    bill = base + hours * rng.randint(3, 38)
    yield _equivalent(
        "rental", f"{base} + {hours} * x = {bill}",
        f"A bike rental costs {base} dollars plus a flat hourly rate. The bill for {hours} hours "
        f"is {bill} dollars. What is the hourly rate in dollars?", (bill - base) // hours,
        base=base, hours=hours, bill=bill,
    )

    readings = rng.sample(range(7, 54), 3)
    mean = rng.randint(22, 39)
    missing = 4 * mean - sum(readings)
    if missing > 0:
        a, b, c = readings
        yield _equivalent(
            "reading", f"({a} + {b} + {c} + x) / 4 = {mean}",
            f"Four sensor readings have arithmetic mean {mean}. The first three readings are "
            f"{a}, {b} and {c}. What is the last reading?", missing, readings=readings, mean=mean,
        )

    gap = rng.randint(3, 25)
    total = 2 * rng.randint(8, 54) + gap
    yield _equivalent(
        "split", f"x + (x + {gap}) = {total}",
        f"Two jars contain {total} beads in all. The blue jar holds {gap} more than the green "
        "jar. How many beads are in the green jar?", (total - gap) // 2,
        gap=gap, total=total,
    )

    rate = rng.choice([10, 15, 20, 25, 30, 35, 40])
    paid = rng.randint(2, 16) * (100 - rate) // 5
    yield _equivalent(
        "sale", f"(1 - {rate}/100) * x = {paid}",
        f"A coat costs {paid} dollars after a {rate}% discount off its original price. "
        "What was its original price in dollars?", Fraction(100 * paid, 100 - rate),
        rate=rate, paid=paid,
    )

    start, stop = sorted(rng.sample(range(1, 46), 2))
    time = rng.randint(2, 11)
    yield _equivalent(
        "filling", f"{start} + x * {time} = {stop}",
        f"A steady inflow raises the volume in a vessel from {start} to {stop} liters in "
        f"{time} minutes, with no losses. What is the inflow in liters per minute?",
        Fraction(stop - start, time), start=start, stop=stop, time=time,
    )


def _contrast(name, level, first, second, **params):
    template = f"contrasts.{name}"
    return [_item(template, level, *first, params, "a"), _item(template, level, *second, params, "b")]


def _contrasts(rng):
    slow, fast = sorted(rng.sample(range(2, 15), 2))
    gap = rng.randint(22, 180)
    stem = (f"On a line A is {gap} m left of B. A moves right at {fast} m/s and B moves "
            f"{{}} at {slow} m/s. Both speeds are constant. How many seconds until they meet?")
    yield _contrast(
        "motion", "L2", (stem.format("left"), Fraction(gap, fast + slow)),
        (stem.format("right"), Fraction(gap, fast - slow)), gap=gap, slow=slow, fast=fast,
    )

    red, blue = rng.sample(range(3, 19), 2)
    total = red + blue
    stem = (f"A bag has {red} red and {blue} blue tokens only. Draw two uniformly in sequence "
            "{} replacement. What is the probability both are red?")
    yield _contrast(
        "replacement", "L2", (stem.format("with"), Fraction(red, total) ** 2),
        (stem.format("without"), Fraction(red * (red - 1), total * (total - 1))), red=red, blue=blue,
    )

    step = rng.randint(3, 12)
    count = rng.randint(6, 39)
    limit = count * step
    stem = f"How many positive multiples of {step} are {{}} {limit}?"
    yield _contrast(
        "threshold", "L2", (stem.format("strictly below"), count - 1),
        (stem.format("at most"), count), step=step, limit=limit,
    )

    options = rng.randint(5, 27)
    stem = f"Choose two distinct letters from an alphabet of size {options}. "
    yield _contrast(
        "order", "L2", (stem + "How many ordered pairs are possible?", options * (options - 1)),
        (stem + "How many unordered pairs are possible?", comb(options, 2)), options=options,
    )

    width, height = rng.sample(range(3, 21), 2)
    stem = f"A rectangle is {width} cm wide and {height} cm high. What is its "
    yield _contrast(
        "target", "L2", (stem + "area in square cm?", width * height),
        (stem + "perimeter in cm?", 2 * (width + height)), width=width, height=height,
    )


def _modeling(rng):
    groups, each = rng.randint(5, 18), rng.randint(12, 32)
    adults, seats = rng.randint(3, 22), rng.randint(8, 21)
    people = groups * each + adults
    if people % seats:
        yield [_item(
            "modeling.shuttles", "L3",
            f"A trip has {groups} teams of {each} players plus {adults} coaches in total. "
            f"Each shuttle seats {seats} passengers. If teams can split up, what is the "
            "minimum number of shuttles needed for everyone to travel at once?",
            (people + seats - 1) // seats, dict(groups=groups, each=each, adults=adults, seats=seats),
        )]

    a, b = rng.sample(range(12, 62), 2)
    both = rng.randint(2, min(a, b) - 1)
    size = a + b - both + rng.randint(4, 55)
    yield [_item(
        "modeling.clubs", "L3",
        f"Among {size} students, {a} play chess, {b} swim and {both} do both. "
        "How many do neither?", size - a - b + both, dict(size=size, a=a, b=b, both=both),
    )]

    price, fee = rng.randint(3, 18), rng.randint(4, 29)
    budget = rng.randint(70, 250)
    blocks = (budget - fee) // price
    yield [_item(
        "modeling.bonus", "L3",
        f"A shop charges a single fee of {fee} dollars and {price} dollars per paid battery. "
        "Every three paid batteries earn one extra free battery. How many batteries in total "
        f"can I get with {budget} dollars?", blocks + blocks // 3,
        dict(price=price, fee=fee, budget=budget),
    )]

    full, removed, added = rng.sample(range(2, 15), 3)
    cartons, lost = rng.randint(3, 12), rng.randint(1, 6)
    remains = cartons * full - lost - removed + added
    if remains > added and added not in (lost, lost + removed):
        yield [_item(
            "modeling.stock", "L3",
            f"A stall gets {cartons} cartons of {full} apples each. It discards {lost} apples, "
            f"sells {removed} more, then receives {added} loose apples. How many remain?",
            remains, dict(cartons=cartons, full=full, lost=lost, removed=removed, added=added),
        )]

    workers, rate, extra = rng.sample(range(2, 12), 3)
    before, after = rng.sample(range(2, 7), 2)
    yield [_item(
        "modeling.output", "L3",
        f"{workers} workers make {rate} parts each per hour. After {before} hours, {extra} "
        f"more workers join for {after} further hours at the same rate. How many parts are "
        "made in total?", rate * (workers * before + (workers + extra) * after),
        dict(workers=workers, rate=rate, before=before, extra=extra, after=after),
    )]


def _probability(rng):
    sides = rng.randint(4, 15)
    gap = rng.randint(1, sides - 1)
    yield [_item(
        "probability.gap", "L3",
        f"Roll two independent fair dice, each numbered 1 through {sides}. What is the "
        f"probability their absolute difference is {gap}?",
        Fraction(2 * (sides - gap), sides ** 2), dict(sides=sides, gap=gap),
    )]

    red, blue = rng.sample(range(3, 14), 2)
    yield [_item(
        "probability.urn", "L3",
        f"An urn contains only {red} red and {blue} blue balls. Three are sampled uniformly "
        "without replacement. What is the probability of exactly one blue ball?",
        Fraction(blue * comb(red, 2), comb(red + blue, 3)), dict(red=red, blue=blue),
    )]

    size = rng.randint(18, 53)
    minimum = rng.randint(2, size - 6)
    count = size // 3 - (minimum - 1) // 3
    yield [_item(
        "probability.conditional", "L3",
        f"Choose an integer uniformly from 1 through {size}. Given that it is at least "
        f"{minimum}, what is the probability that it is a multiple of 3?",
        Fraction(count, size - minimum + 1), dict(size=size, minimum=minimum),
    )]

    win, loss = rng.sample(range(2, 23), 2)
    sides = rng.randint(4, 12)
    good = rng.randint(1, sides - 1)
    yield [_item(
        "probability.gain", "L2",
        f"A fair spinner has {sides} equal sectors. Landing on any of {good} green sectors "
        f"earns {win} coins. Any other sector costs {loss} coins. What is the expected net "
        "gain in coins for one spin?", Fraction(good * win - (sides - good) * loss, sides),
        dict(sides=sides, good=good, win=win, loss=loss),
    )]

    slots = rng.randint(3, 13)
    hits = rng.randint(1, slots - 1)
    yield [_item(
        "probability.union", "L2",
        f"A sensor detects a signal with probability {hits}/{slots} on each of two independent "
        "trials. What is the probability of at least one detection?",
        1 - Fraction(slots - hits, slots) ** 2, dict(hits=hits, slots=slots),
    )]


def _physics(rng):
    speed = rng.randint(26, 130)
    yield [_item(
        "physics.speed", "L2", f"Convert a speed of {speed} km/h to meters per second.",
        Fraction(5 * speed, 18), dict(speed=speed),
    )]

    initial, acceleration = rng.sample(range(2, 17), 2)
    time = rng.randint(2, 9)
    yield [_item(
        "physics.travel", "L2",
        f"A cart starts moving at {initial} m/s with constant acceleration of {acceleration} "
        f"m/s^2 in its direction of motion. How many meters does it travel in {time} seconds?",
        initial * time + Fraction(acceleration * time ** 2, 2),
        dict(initial=initial, acceleration=acceleration, time=time),
    )]

    r1, r2 = rng.sample(range(4, 26), 2)
    yield [_item(
        "physics.parallel", "L2",
        f"Two ideal resistors of {r1} ohms and {r2} ohms are connected in parallel. "
        "What is their equivalent resistance in ohms?", Fraction(r1 * r2, r1 + r2),
        dict(r1=r1, r2=r2),
    )]

    watts, minutes = rng.randint(2, 40), rng.randint(2, 28)
    yield [_item(
        "physics.energy", "L2",
        f"An LED draws a constant {watts} watts for {minutes} minutes. How many joules "
        "of electrical energy does it use?", 60 * watts * minutes, dict(watts=watts, minutes=minutes),
    )]

    mass, volume = rng.randint(11, 94), rng.randint(2, 24)
    yield [_item(
        "physics.density", "L3",
        f"A solid has a mass of {mass} grams and a volume of {volume} cubic centimeters. "
        "What is its density in kilograms per cubic meter?", Fraction(1000 * mass, volume),
        dict(mass=mass, volume=volume),
    )]


def _python(rng):
    values = rng.sample(range(3, 31), 6)
    yield [_item(
        "python.slice", "L2",
        f"What does this Python code print?\na = {values}\nprint(sum(a[1::2]))",
        sum(values[1::2]), dict(values=values),
    )]

    start, stop, step = rng.randint(1, 8), rng.randint(18, 36), rng.randint(2, 6)
    yield [_item(
        "python.range", "L2",
        f"What does Python print?\nprint(sum(range({start}, {stop}, {step})))",
        sum(range(start, stop, step)), dict(start=start, stop=stop, step=step),
    )]

    a, b = rng.randint(25, 124), rng.randint(2, 13)
    if a % b:
        yield [_item(
            "python.floor", "L1", f"What does Python print?\nprint(-{a} // {b})",
            -a // b, dict(a=a, b=b),
        )]

    x, factor, count = rng.randint(2, 12), rng.randint(2, 4), rng.randint(2, 5)
    final = x
    for i in range(count):
        final = final * factor - i
    yield [_item(
        "python.loop", "L3",
        f"What does Python print?\nx = {x}\nfor i in range({count}):\n    x = x * {factor} - i\nprint(x)",
        final, dict(x=x, factor=factor, count=count),
    )]

    values = rng.sample(range(1, 35), 6)
    divisor = rng.randint(2, 5)
    yield [_item(
        "python.filter", "L2",
        f"What does this Python code print?\nxs = {values}\nprint(sum(x for x in xs if x % {divisor} == 0))",
        sum(x for x in values if x % divisor == 0), dict(values=values, divisor=divisor),
    )]


def _debugging(rng):
    first, second, extra = rng.sample(range(3, 30), 3)
    yield [_item(
        "debugging.signature", "L2",
        "This Python call has one argument too many. Delete the middle argument. What prints?\n"
        "def cost(units, fee):\n    return 4 * units + fee\n"
        f"print(cost({first}, {extra}, {second}))",
        4 * first + second, dict(first=first, extra=extra, second=second),
    )]

    cents, fee = rng.sample(range(4, 94), 2)
    yield [_item(
        "debugging.conversion", "L1",
        "This Python addition raises a TypeError. Convert the string to an integer first. "
        f"What number prints after this fix?\ncents = '{cents}'\nprint(cents + {fee})",
        cents + fee, dict(cents=cents, fee=fee),
    )]

    value, offset = rng.randint(123, 989), rng.randint(3, 42)
    yield [_item(
        "debugging.index", "L2",
        "This Python code indexes an integer. Replace n[0] by the hundreds digit of n as an "
        f"integer. What prints?\nn = {value}\nprint(n[0] * {offset})",
        (value // 100) * offset, dict(value=value, offset=offset),
    )]

    base, stop = rng.randint(2, 8), rng.randint(11, 25)
    yield [_item(
        "debugging.endpoint", "L2",
        f"This Python sum should include every integer from {base} through {stop}. "
        f"Fix the upper endpoint. What should it print?\nprint(sum(range({base}, {stop})))",
        sum(range(base, stop + 1)), dict(base=base, stop=stop),
    )]

    a, b, c = rng.sample(range(2, 17), 3)
    yield [_item(
        "debugging.rational", "L2",
        "The first argument to Fraction is a float in this Python code. Replace '/' by exact "
        "rational division, keeping the outer denominator. What value prints?\n"
        f"from fractions import Fraction\nprint(Fraction({a}/{b}, {c}))",
        Fraction(a, b * c), dict(a=a, b=b, c=c),
    )]


def _verification(rng):
    # A signed residual is a numeric check, not a yes/no label. Zero denotes a valid claim.
    a, b, x = rng.sample(range(3, 22), 3)
    rhs = rng.randint(10, 190)
    yield [_item(
        "verification.residual", "L2",
        f"A student proposes x = {x} for {a} * x + {b} = {rhs}. "
        "At this x, what is the left side minus the right side?",
        a * x + b - rhs, dict(a=a, b=b, x=x, rhs=rhs),
    )]

    values = rng.sample(range(3, 50), 4)
    proposed = rng.randint(9, 42)
    yield [_item(
        "verification.mean", "L3",
        f"The arithmetic mean of {values} was reported as {proposed}. "
        "What signed correction must be added to the report to get the actual mean?",
        Fraction(sum(values), len(values)) - proposed, dict(values=values, proposed=proposed),
    )]

    a, b, c, d = rng.sample(range(2, 16), 4)
    yield [_item(
        "verification.fractions", "L2",
        f"To check whether {a}/{b} equals {c}/{d}, compute the signed difference "
        "(first numerator times second denominator) minus (second numerator times first denominator).",
        a * d - c * b, dict(a=a, b=b, c=c, d=d),
    )]

    divisor, quotient, remainder = rng.sample(range(4, 25), 3)
    dividend = rng.randint(40, 320)
    if remainder < divisor:
        yield [_item(
            "verification.division", "L2",
            f"For {dividend} divided by {divisor}, a draft gives quotient {quotient} and "
            f"remainder {remainder}. What is the given dividend minus the dividend implied by the draft?",
            dividend - (divisor * quotient + remainder),
            dict(dividend=dividend, divisor=divisor, quotient=quotient, remainder=remainder),
        )]

    a, b, c = rng.sample(range(4, 40), 3)
    times = rng.randint(3, 12)
    yield [_item(
        "verification.identity", "L3",
        f"Check the claim that f(x) = {a} * (x + {b}) and g(x) = {c} * x + {b} agree. "
        f"What is f({times}) minus g({times})?",
        a * (times + b) - (c * times + b), dict(a=a, b=b, c=c, times=times),
    )]


_BUILDERS = (_arithmetic, _relations, _contrasts, _modeling, _probability, _physics,
             _python, _debugging, _verification)


def _copies_input(item):
    value = Fraction(item["answer"])
    numbers = re.findall(r"[0-9]+(?:/[0-9]+)?", item["prompt"])
    return any(abs(value) == Fraction(number) for number in numbers)


def make_exam() -> list[dict]:
    """Build an independent, deterministic set with exactly 20 rows per template."""
    items = []
    prompts = set()
    counts = Counter()
    answer_counts = Counter()
    for builder in _BUILDERS:
        rng = random.Random(f"{SCHEMA}:{builder.__name__}")
        required = 200 if builder is _relations else 100
        made = 0
        for _ in range(1000):
            for group in builder(rng):
                first = group[0]
                template = first["template_id"]
                if counts[template] == 20:
                    continue
                if first["module"] == "contrasts" and first["answer"] == group[1]["answer"]:
                    continue
                if any(item["prompt"] in prompts or _copies_input(item)
                       or answer_counts[item["template_id"], item["answer"]] >= 2 for item in group):
                    continue
                index = counts[template] // 2 if first["module"] == "contrasts" else counts[template]
                pair_id = f"{SCHEMA}:pair:{template}:{index:02d}" if len(group) == 2 else None
                for item in group:
                    key = item["template_id"]
                    task_id = f"{SCHEMA}:{key}:{index:02d}"
                    if item["module"] == "contrasts":
                        task_id += ":" + item["variant"]
                    items.append(dict(item, task_id=task_id, pair_id=pair_id))
                    prompts.add(item["prompt"])
                    counts[key] += 1
                    answer_counts[key, item["answer"]] += 1
                    made += 1
            if made == required:
                break
        else:
            raise ValueError(f"Cannot fill {builder.__name__}: {made}/{required}")
    if Counter(row["module"] for row in items) != {module: 100 for module in _MODULES}:
        raise ValueError("Invalid diagnostic module inventory")
    random.Random(SCHEMA).shuffle(items)
    return items


def publish(directory: Path) -> dict:
    rows = make_exam()
    content = "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows).encode()
    manifest = dict(
        schema=SCHEMA, split="eval", language="en", records=len(rows),
        pairs=len({row["pair_id"] for row in rows if row["pair_id"]}),
        by_module=Counter(row["module"] for row in rows),
        by_level=Counter(row["level"] for row in rows),
        by_template=Counter(row["template_id"] for row in rows),
        generator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        exam_sha256=sha256(content).hexdigest(),
    )
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=".skill-exam-") as tmp:
        staging = Path(tmp)
        (staging / "exam.jsonl").write_bytes(content)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8",
        )
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(directory)
        staging.rename(directory)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Fresh output directory for the held-out exam")
    args = parser.parse_args()
    print(json.dumps(publish(args.directory), sort_keys=True))


if __name__ == "__main__":
    main()

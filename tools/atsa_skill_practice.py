# SPDX-License-Identifier: Apache-2.0
"""English short-answer practice with optional input-only teaching notes.

Each family generates a question and an exact label from fresh parameters. No
teacher responses, benchmark records or model generations supply training data.
Only operand signatures of the frozen diagnostic are used to exclude draws.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.atsa_skill_exam import make_exam

SCHEMA = "atsa-skill-practice-v2"
SAMPLER = "atsa-skill-practice-v1"
DEFAULT_SEED = 20261228
# Keep the same response contract as the short-answer exam without importing a GPU runner.
INSTRUCTION = (
    "Return only the final number. Use an integer for whole numbers, otherwise a reduced "
    "fraction p/q. No units, code, or explanation."
)
# Freeze the files used to reject overlaps, including the original target-shift scenarios.
_REFERENCES = {
    "exam": (1000, "eebd360b2925f1245771437714dd5bd03c8d18347539d53609de9c209be57722"),
    "fixed": (72, "8834c24b70b3dbeeb32ef3c879e06403813c66e64fec1a74f62ba48d8246aff0"),
    "transfer": (36, "5669f124b038d52ee470d8725c7e9c816578438499b6dbc02ee48750aad98f34"),
    "execution": (60, "44e1cb3f84f7007635911a0e5d5b5844195aa84dcace021de3b32ed1035ca887"),
    "target_shift": (24, "53213ec9a31b6be82959f37c277d85c3d95968f05772e84a28594c015f1bac7e"),
}


@dataclass(frozen=True)
class Exercise:
    template: str
    level: str
    questions: tuple[tuple[str, int | Fraction], ...]
    # A missing note designates an entirely held-out template.
    hint: str = ""


def _single(template, level, prompt, answer, hint=""):
    return Exercise(template, level, ((prompt, answer),), hint)


def _arithmetic(rng):
    draw = rng.randint
    debit, credit = draw(3, 95), draw(3, 95)
    yield _single(
        "signed_sum",
        "L1",
        f"Find the signed sum of -{debit} and +{credit}.",
        credit - debit,
        "For opposite signs, subtract the smaller magnitude from the larger. Keep the sign of the "
        "larger magnitude unless they cancel.",
    )
    scale, left, right = draw(2, 12), draw(2, 19), draw(2, 19)
    yield _single(
        "scaled_sum",
        "L1",
        f"Multiply the sum of {left} and {right} by {scale}.",
        scale * (left + right),
        "The multiplier applies to the entire sum inside the parentheses.",
    )
    a, b, c, d = (draw(2, 15) for _ in range(4))
    yield _single(
        "fraction_sum",
        "L1",
        f"Find the total of the fractions {a}/{b} and {c}/{d}.",
        Fraction(a, b) + Fraction(c, d),
        "Convert both fractions to a common denominator, add the numerators and reduce.",
    )
    yield _single(
        "fraction_ratio",
        "L1",
        f"What is the quotient when {a}/{b} is divided by {c}/{d}?",
        Fraction(a, b) / Fraction(c, d),
        "Dividing by a positive fraction means multiplying by its reciprocal. Cancel common "
        "factors.",
    )
    yield _single(
        "fraction_change",
        "L1",
        f"A value goes from {a}/{b} to {c}/{d}. Give the signed change.",
        Fraction(c, d) - Fraction(a, b),
    )


def _relations(rng):
    draw = rng.randint
    end, issued, returned = draw(20, 130), draw(4, 30), draw(2, 18)
    yield _single(
        "undo_stock",
        "L2",
        f"A library lends out {issued} books, then receives {returned} returns. It now has {end} "
        "books on its shelves. How many were on the shelves initially?",
        end + issued - returned,
        "Undo a stock change by reversing its sign. Returns increased the final stock and loans "
        "reduced it.",
    )
    smaller, difference = draw(5, 90), draw(2, 40)
    yield _single(
        "share_gap",
        "L2",
        f"A rope is cut into two pieces totaling {2 * smaller + difference} cm. Their lengths "
        f"differ by {difference} cm. How long is the shorter piece in cm?",
        smaller,
        "Remove the length difference from the combined length. The remaining shares are equal.",
    )
    posts, pitch = draw(3, 24), draw(2, 22)
    yield _single(
        "end_gaps",
        "L2",
        f"A row of {posts} thin pins has equal spacing of {pitch} cm between neighbors. What is "
        "the distance in cm between the first and last pins?",
        (posts - 1) * pitch,
        "Count the gaps between consecutive pins. The first pin starts the row without adding a "
        "gap.",
    )
    count, per, extra = draw(3, 13), draw(3, 55), draw(2, 12)
    yield _single(
        "loose_tiles",
        "L2",
        f"A mural uses {count} identical full trays of tiles plus {extra} loose tiles. It contains "
        f"{count * per + extra} tiles in all. How many tiles fit in a full tray?",
        per,
        "Set aside the loose tiles before dividing equally among the trays.",
    )
    yield _single(
        "fence_spacing",
        "L2",
        f"A straight fence spans {(posts - 1) * pitch} meters from end to end. Its {posts} posts "
        "include both endpoints. What is their uniform spacing in meters?",
        pitch,
    )


def _contrasts(rng):
    draw = rng.randint
    rate, time = draw(2, 8), draw(3, 12)
    start = draw(rate * time + 1, rate * time + 90)
    story = (
        f"A tank holds {start} L initially. For {time} minutes a pump moves {rate} L per minute"
    )
    yield Exercise(
        "pump_direction",
        "L2",
        (
            (story + " into the tank. How many liters remain?", start + rate * time),
            (story + " out of the tank. How many liters remain?", start - rate * time),
        ),
        "The volume change is rate times duration. Inflow increases the initial volume and outflow "
        "decreases it.",
    )
    low = draw(2, 50)
    high = low + draw(4, 75)
    question = f"How many integers lie between {low} and {high}, "
    yield Exercise(
        "interval_ends",
        "L1",
        (
            (question + "including both endpoints?", high - low + 1),
            (question + "excluding both endpoints?", high - low - 1),
        ),
        "List the first and last allowed integers, then count the endpoints as well as the gaps.",
    )
    rows, seats = draw(3, 18), draw(6, 28)
    loss = draw(2, seats - 2)
    story = f"A hall has {rows} rows of {seats} seats. Exactly {loss} seats are blocked "
    yield Exercise(
        "loss_scope",
        "L2",
        (
            (story + "per row. How many seats are open?", rows * (seats - loss)),
            (story + "in the whole hall. How many seats are open?", rows * seats - loss),
        ),
        "Subtract the total blocked seats from capacity. A per-row loss applies to each row "
        "separately.",
    )
    reading, gap = draw(35, 134), draw(2, 31)
    story = f"Sensor P reads {reading} Pa, which is {gap} Pa "
    yield Exercise(
        "reverse_comparison",
        "L2",
        (
            (story + "above sensor Q. What does Q read in Pa?", reading - gap),
            (story + "below sensor Q. What does Q read in Pa?", reading + gap),
        ),
        "The reading being compared is known. Reverse the stated direction to recover the "
        "reference reading.",
    )
    gain, value, offset = draw(2, 8), draw(5, 30), draw(2, 9)
    story = f"A console starts at {value}. It adds {offset} "
    end = f" multiplying the display by {gain}. What is the final reading?"
    yield Exercise(
        "adjustment_order",
        "L2",
        (
            (story + "before" + end, (value + offset) * gain),
            (story + "after" + end, value * gain + offset),
        ),
    )


def _units(rng):
    draw = rng.randint
    vials, volume = draw(2, 25), draw(12, 148)
    yield _single(
        "milliliters",
        "L2",
        f"An analyst combines {vials} samples of {volume} milliliters each without loss. What is "
        "the total volume in liters?",
        Fraction(vials * volume, 1000),
        "Multiply the volume per sample by the sample count. Divide the milliliter total by a "
        "thousand for liters.",
    )
    power, duration = draw(3, 90), draw(2, 18)
    yield _single(
        "heater_energy",
        "L2",
        f"A heater draws {power} watts continuously for {duration} minutes. How many joules does "
        "it consume?",
        power * duration * 60,
        "A watt is a joule per second. Multiply power by the elapsed time converted to seconds.",
    )
    force, distance = draw(2, 45), draw(10, 150)
    yield _single(
        "force_work",
        "L2",
        f"A constant force of {force} newtons acts along a displacement of {distance} centimeters. "
        "How much work does it do in joules?",
        Fraction(force * distance, 100),
        "For a force along the path, work is force in newtons times displacement in meters. A "
        "meter contains a hundred centimeters.",
    )
    speed, minutes = draw(2, 30), draw(2, 25)
    yield _single(
        "travel_distance",
        "L2",
        f"A cart travels at {speed} meters per second for {minutes} minutes. How far does it go in "
        "meters?",
        speed * minutes * 60,
        "At fixed speed, distance equals speed multiplied by time expressed in the same time unit "
        "as the speed.",
    )
    milliamps = draw(50, 400)
    yield _single(
        "charge",
        "L2",
        f"A current of {milliamps} milliamperes flows for {minutes} minutes. An ampere transfers a "
        "coulomb each second. How many coulombs pass?",
        Fraction(milliamps * minutes * 60, 1000),
    )


def _probability(rng):
    draw = rng.randint
    blue, gold = draw(2, 25), draw(2, 25)
    total = blue + gold
    bag = (
        f"A bag contains {blue} blue and {gold} gold beads. "
        "Two beads are drawn uniformly without replacement."
    )
    yield _single(
        "both_blue",
        "L2",
        f"{bag} What is the probability that both are blue?",
        Fraction(blue * (blue - 1), total * (total - 1)),
        "Multiply the chance of an initial blue draw by the chance of another blue draw from the "
        "depleted bag.",
    )
    left, right = draw(4, 23), draw(4, 23)
    lit, striped = draw(1, left - 1), draw(1, right - 1)
    yield _single(
        "independent_spins",
        "L2",
        f"Two fair spinners turn independently. On the first, {lit} of {left} equal sectors glow. "
        f"On the second, {striped} of {right} equal sectors are striped. What is the probability "
        "of a glowing result and a striped result together?",
        Fraction(lit * striped, left * right),
        "Independent events have a joint probability equal to the product of the individual "
        "probabilities.",
    )
    lower, higher = draw(2, 17), draw(18, 40)
    yield _single(
        "expected_payout",
        "L2",
        f"A draw uses {blue} tickets worth {lower} credits each and {gold} tickets worth {higher} "
        "credits each. A ticket is chosen uniformly. What is its expected value in credits?",
        Fraction(blue * lower + gold * higher, total),
        "Sum the payouts over all equally likely tickets and divide by the total ticket count.",
    )
    limit, divisor, except_for = draw(40, 160), draw(3, 11), draw(2, 9)
    if divisor % except_for == 0:
        except_for = divisor + 1
    valid = limit // divisor - limit // math.lcm(divisor, except_for)
    yield _single(
        "except_multiples",
        "L3",
        f"Choose uniformly from the positive integers up to and including {limit}. What is the "
        f"probability of drawing a multiple of {divisor} that is not a multiple of {except_for}?",
        Fraction(valid, limit),
        "Count multiples of the required divisor, subtract multiples of the least common multiple, "
        "and divide by the sample size.",
    )
    yield _single(
        "mixed_groups",
        "L2",
        f"A club consists of {blue} musicians and {gold} painters. No member is in both groups. "
        "All unordered pairs of members are equally likely. What is the probability of selecting "
        "a musician and a painter?",
        Fraction(2 * blue * gold, total * (total - 1)),
    )


def _python(rng):
    draw = rng.randint
    start, step, count = draw(1, 18), draw(2, 9), draw(3, 12)
    stop = start + step * (count - 1) + draw(1, step)
    yield _single(
        "range_sum",
        "L2",
        f"What does this Python statement print?\nprint(sum(range({start}, {stop}, {step})))",
        sum(range(start, stop, step)),
        "With a positive step, range includes its starting value and stops before the upper bound. "
        "Sum only the included terms.",
    )
    sequence = rng.sample(range(2, 60), 6)
    yield _single(
        "stride_slice",
        "L2",
        f"What integer does this Python code print?\nsamples = {sequence}\nprint(sum(samples[1::2]))",
        sum(sequence[1::2]),
        "Python indices start at zero. The slice starts at the second element and takes every "
        "other element.",
    )
    n, divisor = draw(30, 250), draw(3, 15)
    yield _single(
        "divide_remainder",
        "L2",
        f"Predict the printed integer in Python.\nq, r = divmod({n}, {divisor})\nprint(q - r)",
        n // divisor - n % divisor,
        "The first result is the floor quotient. The second is the remainder after subtracting the "
        "divisor times the quotient.",
    )
    base, change = draw(2, 47), draw(2, 14)
    yield _single(
        "repair_counter",
        "L2",
        f"In this Python program the update should increment the current value by {change}, "
        "but it overwrites it instead. What is printed after fixing the update?\n"
        f"x = {base}\nfor _ in range({count}):\n    x = {change}\nprint(x)",
        base + count * change,
        "Replace assignment with augmented addition. Each iteration updates the value left by the "
        "previous iteration.",
    )
    yield _single(
        "filtered_sum",
        "L2",
        f"Trace this Python program and report the printed value.\nvalues = {sequence}\n"
        "print(sum(v for v in values if v % 2 == 0))",
        sum(v for v in sequence if v % 2 == 0),
    )


def _verification(rng):
    draw = rng.randint
    coefficient, bias, target, guess = draw(2, 18), draw(2, 27), draw(10, 230), draw(2, 18)
    if draw(1, 24) == 1:
        target = coefficient * guess + bias
    yield _single(
        "equation_residual",
        "L2",
        f"Test x = {guess} against {coefficient}*x + {bias} = {target}. What is the signed "
        "residual, left side minus right side?",
        coefficient * guess + bias - target,
        "Substitute the proposed value and subtract the specified right side. A negative residual "
        "means the proposal falls short.",
    )
    leg, other, proposed = draw(3, 21), draw(3, 21), draw(6, 30)
    if draw(1, 24) == 1:
        scale = draw(1, 7)
        leg, other, proposed = 3 * scale, 4 * scale, 5 * scale
    yield _single(
        "hypotenuse_error",
        "L2",
        f"A right triangle has legs {leg} and {other}. A sketch labels the hypotenuse {proposed}. "
        "By how much do the proposed and true squared hypotenuse lengths differ in absolute "
        "value?",
        abs(proposed**2 - leg**2 - other**2),
        "The true squared length is the sum of the squared legs. Compare it to the square of the "
        "proposed length.",
    )
    a, b, c, average = (draw(2, 75) for _ in range(4))
    if draw(1, 24) == 1:
        average = draw(20, 60)
        a, b = average + draw(-7, 7), average + draw(-7, 7)
        c = 3 * average - a - b
    yield _single(
        "mean_check",
        "L2",
        f"A report claims that {a}, {b} and {c} have mean {average}. What is the true mean minus "
        "the reported mean?",
        Fraction(a + b + c, 3) - average,
        "Compute the sum divided by the number of readings. Preserve the sign when subtracting the "
        "reported value.",
    )
    price, quantity, received = draw(2, 16), draw(3, 22), draw(24, 220)
    if draw(1, 24) == 1:
        received = price * quantity
    yield _single(
        "bill_correction",
        "L2",
        f"An invoice charges {received} cents for {quantity} identical envelopes at {price} cents "
        "each. What signed amount in cents must be added to the charge to correct it?",
        price * quantity - received,
        "The original charge plus the correction must equal the unit price times the quantity.",
    )
    yield _single(
        "mass_check",
        "L3",
        f"A log lists {target} grams as the combined mass of {a} parts of {price} grams each "
        f"and {b} parts of {quantity} grams each. What is the absolute error in grams?",
        abs(target - a * price - b * quantity),
    )


def _modeling(rng):
    draw = rng.randint
    a, b, left, right = draw(2, 8), draw(3, 9), draw(35, 240), draw(35, 240)
    yield _single(
        "kit_capacity",
        "L2",
        f"Each kit requires {a} screws and {b} washers. Stock has {left} screws and {right} "
        "washers. How many complete kits can be made at most?",
        min(left // a, right // b),
        "Each part limits the count by a whole-number quotient. The smaller capacity determines "
        "the number of complete kits.",
    )
    short, long = draw(3, 18), draw(7, 29)
    yield _single(
        "common_period",
        "L2",
        f"A red lamp flashes every {short} seconds and a green lamp every {long} seconds. Both "
        "flash now. In how many seconds will they next flash together?",
        math.lcm(short, long),
        "The next simultaneous event is at the smallest positive multiple common to the two "
        "periods.",
    )
    n, blocked = draw(10, 54), draw(2, 8)
    yield _single(
        "restricted_pairs",
        "L3",
        f"A team has {n} players including {blocked} goalkeepers. How many unordered pairs of "
        "distinct players can be picked if a pair of goalkeepers is forbidden?",
        math.comb(n, 2) - math.comb(blocked, 2),
        "Count all unordered pairs by halving the ordered pair count, then subtract the pairs "
        "consisting entirely of goalkeepers.",
    )
    total, included, fee = draw(20, 65), draw(2, 19), draw(2, 12)
    yield _single(
        "excess_charge",
        "L2",
        f"A lab waives charges for the first {included} scans. Each additional scan costs {fee} "
        f"cents. What is the total bill in cents for {total} scans?",
        (total - included) * fee,
        "Only scans beyond the free allowance are billed. Multiply that excess by the price per "
        "scan.",
    )
    yield _single(
        "parcel_minimum",
        "L2",
        f"A courier must move {left} identical parcels in one trip. Each cart can hold up to "
        f"{b} parcels. What is the minimum number of carts needed?",
        (left + b - 1) // b,
    )


_MODULES = {
    "arithmetic": _arithmetic,
    "relations": _relations,
    "contrasts": _contrasts,
    "units": _units,
    "probability": _probability,
    "python": _python,
    "verification": _verification,
    "modeling": _modeling,
}


def _copies_input(prompt, answer):
    numbers = re.findall(r"[0-9]+(?:/[0-9]+)?", prompt)
    return abs(answer) in map(Fraction, numbers)


def _shape(text):
    words = unicodedata.normalize("NFKC", text).casefold().split()
    return re.sub(r"[0-9]+", "#", "".join(words))


def _parameters(prompt):
    return tuple(re.findall(r"[0-9]+", prompt))


def _operands(template, prompt):
    """Compare the operands of related templates independently of their wording."""
    values = tuple(map(int, _parameters(prompt)))
    if template in {
        "fraction_ratio",
        "fraction_sum",
        "fraction_change",
        "arithmetic.fractions",
        "arithmetic.division",
        "debugging.rational",
    }:
        a, b, c, d = (*values, 1) if len(values) == 3 else values
        return "fractions", *sorted((Fraction(a, b), Fraction(c, d)))
    if template in {"python.range", "range_sum"}:
        return "range", *range(*values)
    if template in {"python.slice", "stride_slice"}:
        return "slice", *values[1:6:2]
    if template == "fence_spacing":
        length, posts = values
        return "gaps", posts, Fraction(length, posts - 1)
    if template == "end_gaps":
        return "gaps", *values
    if template in {"share_gap", "algebra.split", "quantities.split"}:
        return "linear", *sorted((*values, 2))
    if template in {
        "loose_tiles",
        "algebra.rental",
        "algebra.filling",
        "quantities.rental",
        "quantities.filling",
    }:
        return "linear", *sorted(values)
    if template in {"both_blue", "contrasts.replacement"}:
        return "draw", *values
    if template in {"heater_energy", "travel_distance", "physics.energy"}:
        return "per_second", *sorted(values)
    if template in {"equation_residual", "verification.residual"}:
        return "residual", *sorted(values)
    if template in {
        "signed_sum",
        "reverse_comparison",
        "arithmetic.difference",
        "debugging.conversion",
    }:
        return "sum", *sorted(values)
    if template in {
        "scaled_sum",
        "adjustment_order",
        "repair_counter",
        "pump_direction",
        "contrasts.target",
        "arithmetic.precedence",
        "debugging.signature",
    }:
        if template == "contrasts.target":
            values = (*values, 2)
        elif template == "repair_counter":
            values = values[:3]
        elif template == "debugging.signature":
            factor, units, _, fee = values
            values = (factor, units, fee)
        return "mixed", *sorted(values)
    return None


def _reserved(rows):
    keys = {_operands(row["template_id"], row["prompt"]) for row in rows}
    keys.discard(None)
    return keys


def _draw(module, builder, split, seed, exclude, reserved=None):
    training = split == "train"
    per_template, max_frequency, templates = (192, 8, 4) if training else (32, 3, 1)
    rows = []
    prompts = set()
    counts = Counter()
    frequencies = Counter()
    rng = random.Random(f"{SAMPLER}:{module}:{seed}:{split}")
    for _ in range(2048):
        for exercise in builder(rng):
            key = exercise.template
            if bool(exercise.hint) != training or counts[key] == per_template:
                continue
            questions = exercise.questions
            if len({answer for _, answer in questions}) != len(questions):
                continue
            if any(
                prompt in prompts
                or _parameters(prompt) in exclude
                or _copies_input(prompt, value)
                or frequencies[key, value] >= max_frequency
                for prompt, value in questions
            ):
                continue
            if reserved is not None and any(
                abs(value) in map(int, _parameters(prompt)) or _operands(key, prompt) in reserved
                for prompt, value in questions
            ):
                continue
            namespace = SCHEMA if training else SAMPLER
            identifier = f"{namespace}/{seed}/{module}/{key}/{counts[key] // len(questions):03d}"
            paired = len(questions) == 2
            for index, (prompt, value) in enumerate(questions):
                variant = ("a", "b")[index] if paired else None
                row = dict(
                    task_id=f"{identifier}/{variant}" if paired else identifier,
                    pair_id=identifier if paired else None,
                    variant=variant,
                    split=split,
                    template_id=key,
                    module=module,
                    level=exercise.level,
                    prompt=prompt,
                    answer=str(value),
                    hint=exercise.hint,
                )
                prompts.add(prompt)
                frequencies[key, value] += 1
                counts[key] += 1
                rows.append(row)
        if len(rows) == templates * per_template:
            if len(counts) != templates or len(prompts) != len(rows):
                raise ValueError(f"Invalid template inventory for {module} {split}")
            return rows
    raise ValueError(f"Could not fill {module} {split}: {counts}")


def make_practice(seed: int = DEFAULT_SEED) -> dict[str, list[dict]]:
    """Reserve the diagnostic and transfer operands before drawing training examples."""
    if type(seed) is not int:
        raise ValueError("Expected an integer seed")
    bundle = {"train": [], "eval": []}
    diagnostic = _reserved(make_exam())
    for module, builder in _MODULES.items():
        # Reproduce the original validation draw, which excluded the first proposal's tuples.
        proposal = _draw(module, builder, "train", seed, set())
        used = {_parameters(row["prompt"]) for row in proposal}
        bundle["eval"].extend(_draw(module, builder, "eval", seed, used, diagnostic))
    reserved = diagnostic | _reserved(bundle["eval"])
    for module, builder in _MODULES.items():
        used = {_parameters(row["prompt"]) for row in bundle["eval"] if row["module"] == module}
        bundle["train"].extend(_draw(module, builder, "train", seed, used, reserved))
    for split, rows in bundle.items():
        random.Random(f"order:{seed}:{split}").shuffle(rows)
    check_isolation(bundle["train"], bundle["eval"], "practice validation")
    return bundle


def practice_prompt(row: dict, assisted: bool = False) -> str:
    """Only this user content is needed for validation and unaided inference."""
    if row["split"] not in ("train", "eval") or type(assisted) is not bool:
        raise ValueError("Unknown practice mode")
    text = row["prompt"]
    if assisted:
        if row["split"] != "train" or not row["hint"] or re.search(r"\d", row["hint"]):
            raise ValueError("Teaching notes require a training row with a non-numeric rule")
        text += f"\n\nRule: {row['hint']}"
    if not text.isascii() or "<" in text or ">" in text:
        raise ValueError("Expected plain English practice without embedded tags")
    return f"{text}\n\n{INSTRUCTION}"


def practice_messages(row: dict, assisted: bool = False) -> list[dict]:
    """Use with encode_assistant_only_episode. The rule is always inside the user turn."""
    value = row["answer"]
    if not re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", value) or str(Fraction(value)) != value:
        raise ValueError("Expected a canonical numeric answer")
    return [
        {"role": "user", "content": practice_prompt(row, assisted)},
        {"role": "assistant", "content": value},
    ]


def check_isolation(rows, other_rows, name):
    """Reject shared IDs and containment of complete prompts after number normalization."""
    ids = {row["task_id"] for row in rows}
    shapes = {_shape(row["prompt"]) for row in rows}
    for other in other_rows:
        text = _shape(other["prompt"])
        if not text or other["task_id"] in ids or any(s in text or text in s for s in shapes):
            raise ValueError(f"Practice overlaps {name} or encountered an empty reference")


def _reference_checks(bundle, exam, verified, short, target_shift):
    references = {
        "exam": exam / "exam.jsonl",
        "fixed": verified / "eval.jsonl",
        "transfer": verified / "advanced_math_holdout.jsonl",
        "execution": short / "tasks.jsonl",
        "target_shift": target_shift,
    }
    rows = bundle["train"] + bundle["eval"]
    for name, (expected, digest) in _REFERENCES.items():
        path = references[name]
        content = path.read_bytes()
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"Unexpected {name} reference digest")
        if name == "target_shift":
            other = [
                dict(
                    task_id=f"target_shift/{pair['pair_id']}/{i}", prompt=f"{pair['scenario']} {q}"
                )
                for pair in json.loads(content)
                for i, q in enumerate(pair["questions"])
            ]
        else:
            other = [json.loads(line) for line in content.splitlines()]
        if len(other) != expected or len({row["task_id"] for row in other}) != expected:
            raise ValueError(f"Unexpected {name} inventory")
        if name == "exam" and _reserved(rows) & _reserved(other):
            raise ValueError("Practice overlaps a diagnostic operand signature")
        check_isolation(rows, other, name)


def _encode(rows):
    return b"".join(
        (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode() for row in rows
    )


def _inventory(rows, content):
    return dict(
        sha256=sha256(content).hexdigest(),
        records=len(rows),
        pairs=len({row["pair_id"] for row in rows if row["pair_id"]}),
        by_module=Counter(row["module"] for row in rows),
        by_level=Counter(row["level"] for row in rows),
        by_template=Counter(row["template_id"] for row in rows),
    )


def read_practice(directory: Path, split: str) -> list[dict]:
    """Check the release and the requested split against its deterministic generator."""
    if split not in ("train", "eval"):
        raise ValueError("Unknown practice split")
    metadata = (directory / "manifest.json").read_bytes()
    seed = json.loads(metadata)["seed"]
    expected = make_practice(seed)
    _, files = _artifacts(expected, seed)
    if metadata != files["manifest.json"]:
        raise ValueError("Unexpected practice manifest")
    content = (directory / f"{split}.jsonl").read_bytes()
    if content != files[f"{split}.jsonl"]:
        raise ValueError(f"Unexpected practice data in {split}")
    return expected[split]


def _artifacts(bundle, seed):
    checks = {
        name: dict(records=count, sha256=digest, matches=0)
        for name, (count, digest) in _REFERENCES.items()
    }
    manifest = dict(
        schema=SCHEMA,
        sampler=SAMPLER,
        seed=seed,
        language="en",
        provenance="original_algorithmic_templates",
        generator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        instruction=INSTRUCTION,
        checked_references=checks,
    )
    files = {}
    for split, rows in bundle.items():
        for row in rows:
            practice_messages(row)
            if split == "train":
                practice_messages(row, assisted=True)
        content = _encode(rows)
        manifest[split] = _inventory(rows, content)
        files[f"{split}.jsonl"] = content
    files["manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    return manifest, files


def publish(directory, *, seed, exam, verified, short, target_shift, verify=False):
    bundle = make_practice(seed)
    _reference_checks(bundle, exam, verified, short, target_shift)
    manifest, files = _artifacts(bundle, seed)
    if verify:
        for name, content in files.items():
            if (directory / name).read_bytes() != content:
                raise ValueError(f"Practice file differs: {name}")
        return manifest
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=".practice-") as tmp:
        staging = Path(tmp)
        for name, content in files.items():
            (staging / name).write_bytes(content)
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(directory)
        staging.rename(directory)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Fresh release directory, or existing one with --verify"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--exam", type=Path, required=True, help="Frozen short-answer diagnostic directory"
    )
    parser.add_argument("--verified", type=Path, required=True, help="Verified RL V7 directory")
    parser.add_argument(
        "--short", type=Path, required=True, help="Short tool demonstrations directory"
    )
    parser.add_argument(
        "--target-shift", type=Path, default=Path(__file__).with_name("target_shift.json")
    )
    parser.add_argument(
        "--verify", action="store_true", help="Rebuild and check an existing release byte for byte"
    )
    print(json.dumps(publish(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()

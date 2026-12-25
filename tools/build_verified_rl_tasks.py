# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Deterministic, split-by-family problems for the verified RL corpus.

Small enumerations supply exact answers independently of closed forms, dynamic
programs and candidate code. References run only in the admission sandboxes.
"""

from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
from itertools import combinations, permutations, product
import math
import random
from typing import Any

from src.agentic_rl import sample_harness_spec

TRAIN_FAMILIES = {
    "math_tir": (
        "linear", "crates", "tickets", "marbles", "teams", "multiples", "rectangles",
        "spaced", "paths", "inversions", "necklaces", "forbidden", "draws",
    ),
    "stem_logic_long": ("seats", "switches", "swaps", "walk", "transfer"),
    "agentic_ood_harness": (
        "read", "lookup", "last", "maximum", "sum", "count", "inventory", "dispatch", "rebill",
    ),
    "code_algo": ("pairs", "longest", "stairs", "subarrays", "gap", "split"),
    "swe_workspace": ("shipping", "quota", "orders", "ranking"),
    "lean4_formal": (
        "reflexive", "equality", "addition", "cancellation", "commute", "distribute",
        "compose", "association", "length", "induction",
    ),
}
EVAL_FAMILIES = {
    "math_tir": ("average", "relay", "dice", "arrangements", "paint", "suffix"),
    "stem_logic_long": ("queue", "stack", "assignments", "truth"),
    "agentic_ood_harness": ("first", "minimum", "index", "range", "audit", "forecast"),
    "code_algo": ("windows", "frequent", "runs", "spread"),
    "swe_workspace": ("rewards", "returns", "meters"),
    "lean4_formal": ("symmetry", "factor", "pair", "prefix", "append", "reverse"),
}
FAMILIES = {"train": TRAIN_FAMILIES, "eval": EVAL_FAMILIES}


def _checked(value: int, brute: int) -> int:
    if value != brute:
        raise ValueError(f"enumeration disagrees with formula: {value} != {brute}")
    return int(brute)


def _probability(numerator: int, denominator: int, outcomes: list[bool]) -> int:
    reduced = Fraction(numerator, denominator)
    if Fraction(sum(outcomes), len(outcomes)) != reduced:
        raise ValueError("probability disagrees with enumeration")
    return reduced.numerator + reduced.denominator


_FRACTION = " Write the probability as a reduced fraction a/b and return a+b."


def _math(family: str, rng: random.Random) -> tuple[int, str, int]:
    r = rng.randint
    if family == "linear":
        a, b, c = r(2, 15), r(1, 45), r(-25, 45)
        total = a * c + b
        solutions = [x for x in range(-50, 51) if a * x + b == total]
        return 1, f"Solve for x: {a}x + {b} = {total}.", _checked((total - b) // a, solutions[0])
    if family == "crates":
        crates, size = r(2, 24), r(3, 20)
        sold = r(1, crates * size - 1)
        prompt = f"A grower has {crates} crates with {size} plums each and sells {sold} plums. How many remain?"
        fruit = [1 for _ in range(crates) for _ in range(size)]
        return 1, prompt, _checked(crates * size - sold, len(fruit[sold:]))
    if family == "tickets":
        seats, low, high = r(5, 65), r(2, 9), r(10, 25)
        revenue = low * seats + (high - low) * r(1, seats - 1)
        prompt = (f"A theater sells {seats} tickets at {low} or {high} dollars each for a total of "
                  f"{revenue} dollars. How many cost {high} dollars?")
        found = [x for x in range(seats + 1) if x * high + (seats - x) * low == revenue]
        return 2, prompt, _checked((revenue - low * seats) // (high - low), found[0])
    if family == "marbles":
        red, blue = r(2, 32), r(1, 30)
        total = red + blue
        prompt = (f"A bag holds {red} red and {blue} blue balls. Draw two uniformly without "
                  "replacement. What is the probability both are red?" + _FRACTION)
        outcomes = [a < red and b < red for a, b in permutations(range(total), 2)]
        return 2, prompt, _probability(red * (red - 1), total * (total - 1), outcomes)
    if family == "teams":
        seniors, juniors = r(2, 9), r(2, 9)
        a, b = r(1, min(3, seniors)), r(1, min(3, juniors))
        prompt = (f"From {seniors} senior and {juniors} junior members, how many distinct teams "
                  f"of {a+b} contain exactly {a} seniors?")
        brute = sum(sum(i < seniors for i in team) == a
                    for team in combinations(range(seniors + juniors), a + b))
        return 2, prompt, _checked(math.comb(seniors, a) * math.comb(juniors, b), brute)
    if family == "multiples":
        a, b = sorted(rng.sample(range(2, 18), 2))
        n = r(25, 800)
        prompt = f"How many integers from 1 to {n} inclusive are multiples of exactly one of {a} and {b}?"
        brute = sum((x % a == 0) != (x % b == 0) for x in range(1, n + 1))
        return 2, prompt, _checked(n // a + n // b - 2 * (n // math.lcm(a, b)), brute)
    if family == "rectangles":
        a, b = r(2, 13), r(2, 13)
        prompt = (f"On a grid of {a} rows and {b} columns of unit squares, how many "
                  "non-square rectangles have all their sides on grid lines?")
        total = math.comb(a + 1, 2) * math.comb(b + 1, 2)
        squares = sum((a - k + 1) * (b - k + 1) for k in range(1, min(a, b) + 1))
        brute = sum(i2 - i1 != j2 - j1 for i1, i2 in combinations(range(a+1), 2)
                    for j1, j2 in combinations(range(b+1), 2))
        return 3, prompt, _checked(total - squares, brute)
    if family == "spaced":
        n = r(6, 20)
        k = r(2, min(5, (n + 1) // 2))
        prompt = f"How many binary strings of length {n} contain exactly {k} ones, no two adjacent?"
        brute = sum(all(b - a > 1 for a, b in zip(bits, bits[1:]))
                    for bits in combinations(range(n), k))
        return 3, prompt, _checked(math.comb(n - k + 1, k), brute)
    if family == "paths":
        a, b = r(2, 7), r(2, 7)
        x, y = r(1, a - 1), r(1, b - 1)
        prompt = (f"A path from (0,0) to ({a},{b}) uses unit north and east steps. "
                  f"How many paths avoid ({x},{y})?")
        total = math.comb(a + b, a) - math.comb(x + y, x) * math.comb(a + b - x - y, a - x)
        brute = sum(sum(i < x + y for i in east) != x for east in combinations(range(a + b), a))
        return 3, prompt, _checked(total, brute)
    if family == "inversions":
        n = r(4, 7)
        k = r(1, math.comb(n, 2) - 1)
        prompt = (f"How many permutations of 1 through {n} have exactly {k} pairs of positions "
                  "i < j with the i-th entry greater than the j-th?")
        counts = [1] + [0] * k
        for size in range(1, n + 1):
            counts = [sum(counts[max(0, j - size + 1):j + 1]) for j in range(k + 1)]
        brute = sum(sum(a > b for a, b in combinations(p, 2)) == k for p in permutations(range(n)))
        return 4, prompt, _checked(counts[k], brute)
    if family == "necklaces":
        n = r(5, 13)
        k = r(2, n-2)
        prompt = (f"A circular necklace has {k} red beads and {n-k} black beads. Rotations "
                  "are identified but reflections are not. How many distinct necklaces are there?")
        # Burnside counts fixed colorings. The independent enumeration instead
        # inserts a canonical rotation of each complete necklace into a set.
        fixed = 0
        for rotation in range(n):
            cycles = math.gcd(n, rotation)
            length = n // cycles
            if k % length == 0:
                fixed += math.comb(cycles, k // length)
        necklaces = set()
        for red in combinations(range(n), k):
            beads = tuple(i in red for i in range(n))
            necklaces.add(min(beads[i:] + beads[:i] for i in range(n)))
        return 4, prompt, _checked(fixed // n, len(necklaces))
    if family == "forbidden":
        n = r(5, 7)
        k = r(2, n)
        labels = rng.sample(range(1, n+1), k)
        prompt = (f"Distribute {n} numbered parcels, one per box labeled 1 to {n}. For every "
                  f"label in {labels}, the parcel cannot go in its own box. Count the assignments.")
        count = sum((-1)**i * math.comb(k, i) * math.factorial(n-i) for i in range(k+1))
        brute = sum(all(p[i-1] != i for i in labels) for p in permutations(range(1,n+1)))
        return 4, prompt, _checked(count, brute)
    if family == "draws":
        n = r(6, 14)
        red = r(2, n-2)
        k = r(2, red)
        prompt = (f"A bag contains {red} red and {n-red} green balls. Draw uniformly without "
                  f"replacement until {k} red balls have appeared. If the expected number of draws "
                  "is a/b in lowest terms, find a+b.")
        expectation = Fraction(k * (n+1), red+1)
        positions = [hits[k-1] for hits in combinations(range(1, n+1), red)]
        if expectation != Fraction(sum(positions), len(positions)):
            raise ValueError("draw expectation disagrees with enumeration")
        return 4, prompt, expectation.numerator + expectation.denominator
    if family == "average":
        values = rng.sample(range(1, 25), 4)
        mean = r(20, 28)
        prompt = f"Five scores have mean {mean}. Four are {values}. Find the missing score."
        brute = next(x for x in range(150) if sum([*values, x]) == 5 * mean)
        return 1, prompt, _checked(5 * mean - sum(values), brute)
    if family == "relay":
        a, b = rng.sample(range(2, 14), 2)
        n = (a + b) * r(3, 25)
        prompt = (f"Two runners start {n} m apart and run toward each other at {a} and {b} m/s. "
                  "How far in meters does the first run before they meet?")
        brute = next(a * t for t in range(n + 1) if a * t == n - b * t)
        return 2, prompt, _checked(n * a // (a + b), brute)
    if family == "dice":
        n = r(4, 14)
        k = r(3, 2*n - 1)
        prompt = (f"Two independent fair dice have sides numbered 1 to {n}. "
                  f"What is the probability of sum {k}?" + _FRACTION)
        outcomes = [a + b == k for a, b in product(range(1, n + 1), repeat=2)]
        return 2, prompt, _probability(n - abs(k - n - 1), n * n, outcomes)
    if family == "arrangements":
        n = r(4, 7)
        gap = r(1, n - 1)
        prompt = (f"There are {n} distinct books including A and B. In how many shelf orderings "
                  f"are their positions exactly {gap} places apart?")
        brute = sum(abs(p.index(0) - p.index(1)) == gap for p in permutations(range(n)))
        return 3, prompt, _checked(2 * (n - gap) * math.factorial(n - 2), brute)
    if family == "paint":
        n, k = r(3, 18), r(1, 2)
        prompt = (f"A solid {n} by {n} by {n} cube is painted on all six sides and cut into "
                  f"unit cubes. How many have exactly {k} painted faces?")
        brute = sum(sum(c in (0, n-1) for c in point) == k for point in product(range(n), repeat=3))
        return 3, prompt, _checked(math.comb(3, k) * 2**k * (n - 2)**(3 - k), brute)
    if family == "suffix":
        n, k = r(5, 7), r(2, 4)
        prompt = (f"How many permutations of 1 through {n} have their last {k} entries strictly "
                  "increasing, with the entry just before them larger than the first of those entries?")
        brute = sum(p[-k-1] > p[-k] and list(p[-k:]) == sorted(p[-k:])
                    for p in permutations(range(n)))
        return 4, prompt, _checked(math.factorial(n) // math.factorial(k)
                                   - math.factorial(n) // math.factorial(k+1), brute)
    raise ValueError(f"unknown math template {family}")


def _logic(family: str, rng: random.Random) -> tuple[int, str, int]:
    n = rng.randint(4, 7)
    target = rng.randrange(n)
    if family == "seats":
        a, b, c, d = rng.sample(range(n), 4)
        gap = rng.randint(1, n-2)
        prompt = (f"Seat {n} guests numbered 0 to {n-1} in a row. Guest {a} sits left of {b}. "
                  f"Guests {c} and {d} must be at least {gap} positions apart. How many seatings?")
        return 2, prompt, sum(p[a] < p[b] and abs(p[c] - p[d]) >= gap for p in permutations(range(n)))
    if family == "switches":
        pairs = rng.sample(list(combinations(range(n), 2)), n - 2)
        prompt = (f"Switches 0 through {n-1} are on or off. For each pair in {pairs}, exactly "
                  f"one member must be on. Switch {target} must be on. Count valid assignments.")
        return 3, prompt, sum(bits[target] and all(bits[i] != bits[j] for i, j in pairs)
                              for bits in product((0, 1), repeat=n))
    if family == "swaps":
        positions = rng.sample(range(10, 99), n)
        swaps = [tuple(rng.sample(range(n), 2)) for _ in range(rng.randint(2, n+1))]
        prompt = (f"Start with {positions}. Apply these pairs of zero-based position swaps in order: "
                  f"{swaps}. Which number ends at position {target}?")
        origin = target
        for a, b in reversed(swaps):
            if origin == a:
                origin = b
            elif origin == b:
                origin = a
        expected = positions[origin]
        for a, b in swaps:
            positions[a], positions[b] = positions[b], positions[a]
        return 1, prompt, _checked(expected, positions[target])
    if family == "walk":
        edges = rng.sample(list(permutations(range(n), 2)), 2 * n)
        steps = rng.randint(2, 4)
        prompt = (f"A directed graph on vertices 0 to {n-1} has edges {edges}. "
                  f"How many walks of exactly {steps} edges start at {target}, allowing repeats?")
        brute = 0
        for suffix in product(range(n), repeat=steps):
            path = (target, *suffix)
            if all(edge in edges for edge in zip(path, path[1:])):
                brute += 1
        return 3, prompt, brute
    if family == "transfer":
        amounts = [rng.randint(20, 45) for _ in range(n)]
        moves = [(*rng.sample(range(n), 2), rng.randint(1, 3)) for _ in range(6)]
        prompt = (f"Bins 0 to {n-1} contain {amounts} beads. Apply (from, to, quantity) moves "
                  f"{moves} in order. How many beads are in bin {target} now?")
        bins = [[1] * count for count in amounts]
        for a, b, count in moves:
            for _ in range(count):
                bins[b].append(bins[a].pop())
        return 2, prompt, len(bins[target])
    if family == "queue":
        people = rng.sample(range(1, 60), n)
        skips = [rng.randint(1, 12) for _ in range(n-1)]
        prompt = (f"The line from front to back is {people}. For each k in {skips}, move the "
                  "front person to the back k times, then remove the front person. Who remains?")
        for k in skips:
            for _ in range(k):
                people.append(people.pop(0))
            people.pop(0)
        return 2, prompt, people[0]
    if family == "stack":
        stack = rng.sample(range(1, 100), n)
        operations = ["pop" if rng.random() < 0.5 else f"push {rng.randint(1, 99)}" for _ in range(n-1)]
        prompt = (f"A stack starts bottom to top as {stack}. Execute {', '.join(operations)}. "
                  "What is the final top value?")
        for command in operations:
            if command == "pop":
                stack.pop()
            else:
                stack.append(int(command.split()[1]))
        return 1, prompt, stack[-1]
    if family == "assignments":
        a, b, c = rng.sample(range(1, n + 3), 3)
        total = a + 2*b + c
        prompt = (f"Count ordered triples of distinct numbers a,b,c from 1 through {n+2} "
                  f"with a+2b+c={total} and a<c.")
        return 3, prompt, sum(x + 2*y + z == total and x < z
                              for x,y,z in permutations(range(1, n+3), 3))
    if family == "truth":
        pairs = rng.sample(list(permutations(range(n), 2)), n + 1)
        count = rng.randint(2, n)
        prompt = (f"For variables 0 through {n-1}, how many Boolean assignments make exactly "
                  f"{count} of these implications (antecedent, consequent) true? {pairs}.")
        return 4, prompt, sum(sum(not bits[i] or bits[j] for i, j in pairs) == count
                              for bits in product((False, True), repeat=n))
    raise ValueError(f"unknown logic template {family}")


def _tool_job(family: str, rng: random.Random) -> tuple[int, str, int, dict]:
    key = f"batch_{rng.randint(1000, 9999)}"
    data = [rng.randint(1, 49) for _ in range(rng.randint(4, 9))]
    job = {"mode": "query", "input": {key: data}, "key": key}
    if family == "read":
        job["input"][key] = data[0]
        prompt = "return the single integer"
        answer = data[0]
    elif family == "lookup":
        job["input"][key] = data[0]
        job["input"]["reserve"] = data[1]
        job["input"]["backup"] = data[2]
        prompt = "report the integer for that exact key"
        answer = data[0]
    elif family == "last":
        prompt, answer = "return the final item in the list", data[-1]
    elif family == "first":
        prompt, answer = "report the first item in the list", data[0]
    elif family == "index":
        prompt, answer = "return the second item from the right", data[-2]
    elif family == "maximum":
        prompt, answer = "find the maximum item", sorted(data)[-1]
    elif family == "minimum":
        prompt, answer = "find the minimum item", sorted(data)[0]
    elif family == "range":
        prompt = "find the difference between the largest and smallest list items"
        answer = max(abs(a-b) for a,b in combinations(data,2))
    elif family == "sum":
        prompt, answer = "add up all the items", sum(data)
    elif family == "count":
        prompt, answer = "count the items greater than 20", len([x for x in data if x > 20])
    else:
        update = [rng.randint(1, 6) for _ in range(3)]
        job.update(mode="staged", update=update)
        if family == "inventory":
            prompt = "the sum of stock counts"
            formula = "add all arrivals to the saved sum"
            stage, answer = sum(data), sum(data + update)
        elif family == "dispatch":
            prompt = "the number of orders with size at least 10"
            formula = "multiply your saved count by the largest new value"
            stage = len([x for x in data if x >= 10])
            answer = sum(sorted(update)[-1] for x in data if x >= 10)
        elif family == "rebill":
            prompt = "the sum after discounting each list item by 1"
            formula = "subtract the sum of the new rebates from the saved result"
            stage = sum(data) - len(data)
            answer = sum(x - 1 for x in data) - sum(update)
        elif family == "audit":
            prompt = "the number of distinct item values"
            formula = "add the number of even entries in the new list to that count"
            stage = sum(x not in data[:i] for i,x in enumerate(data))
            answer = len(set(data)) + sum(x % 2 == 0 for x in update)
        elif family == "forecast":
            prompt = "the largest absolute difference between any two list entries"
            formula = "take the larger of the saved difference and the sum of the new readings"
            stage = max(abs(x-y) for x,y in combinations(data,2))
            answer = max(max(data)-min(data),sum(update))
        else:
            raise ValueError(f"unknown tool template {family}")
        job["stage"] = str(stage)
        text = (f"Read key '{key}' in input.json. Write {prompt} to stage.txt as one integer. "
                f"After acceptance, read update.json (a list) and {formula}. "
                "Write that integer to report.txt in another call and submit it. Fix any rejected file and retry.")
        return (3 if family in {"inventory", "audit"} else 4), text, answer, job
    text = (f"Read key '{key}' in input.json and {prompt}. Print the file, field, or integer "
            "result on its own line using Python. Submit just the integer.")
    tier = 1 if family in {"read", "lookup", "first", "last", "index"} else 2
    return tier, text, answer, job


def tool_commands(family: str, job: dict) -> list[str]:
    """A short independent file-based solution, executed in the real tool environment."""
    load = f"import json\na=json.load(open('input.json'))[{job['key']!r}]\n"
    queries = {
        "read":"a", "lookup":"a", "first":"a[0]", "last":"a[-1]", "index":"a[-2]",
        "maximum":"max(a)", "minimum":"min(a)", "range":"max(a)-min(a)",
        "sum":"sum(a)", "count":"sum(x>20 for x in a)",
    }
    if family in queries:
        return [load + f"print({queries[family]})"]
    stage, report = {
        "inventory": ("sum(a)", "n + sum(b)"),
        "dispatch": ("sum(x>=10 for x in a)", "n * max(b)"),
        "rebill": ("sum(x-1 for x in a)", "n - sum(b)"),
        "audit": ("len(set(a))", "n + sum(x%2==0 for x in b)"),
        "forecast": ("max(a)-min(a)", "max(n,sum(b))"),
    }[family]
    return [
        load + f"open('stage.txt','w').write(str({stage}))",
        "import json\nn=int(open('stage.txt').read())\nb=json.load(open('update.json'))\n"
        f"value={report}\nopen('report.txt','w').write(str(value))\nprint(value)",
    ]


def _algorithm(family: str, rng: random.Random) -> tuple[int, str, str, dict]:
    """The answer source and expected results use distinct algorithms."""
    k = rng.randint(1, 8)
    cases = [[], [0], [k], [-k], [0, 0, 0], [1, -1, k], [k] * 10, list(range(12))]
    cases.extend([rng.randint(-12, 12) for _ in range(n)] for n in range(4, 24))
    if family == "pairs":
        k = rng.randint(-25, 25)
        cases.extend([[0, k], [k, 0, k, 0], [k+1, -1, k-1, 1]])
        prompt = f"count index pairs i < j with a[i] + a[j] = {k}"
        ref = f"""    counts = {{}}
    result = 0
    for x in a:
        result += counts.get({k} - x, 0)
        counts[x] = counts.get(x, 0) + 1
    return result"""
        expected = [sum(x + y == k for x,y in combinations(a, 2)) for a in cases]
        tier = 2
    elif family == "longest":
        k = rng.randint(-10, 10)
        cases.extend([[k], [k+1, k+2, k, k+1]])
        prompt = f"return the length of the longest contiguous run of entries strictly above {k}, or 0 if none"
        ref = f"""    streak = best = 0
    for x in a:
        streak = streak + 1 if x > {k} else 0
        best = max(streak, best)
    return best"""
        expected = [max((j-i for i in range(len(a)) for j in range(i+1,len(a)+1)
                         if all(x > k for x in a[i:j])), default=0) for a in cases]
        tier = 1
    elif family == "stairs":
        k = rng.randint(2, 7)
        prompt = (f"count ordered sequences of jumps of size 1 or {k} summing to a nonnegative "
                  "integer a. Count the empty sequence when a is zero")
        ref = f"""    ways = [1] + [0] * a
    for i in range(1, a + 1):
        ways[i] = ways[i-1]
        if i >= {k}:
            ways[i] += ways[i-{k}]
    return ways[a]"""
        cases = list(range(25))
        expected = [sum(math.comb(n - i*(k-1), i) for i in range(n//k + 1)) for n in cases]
        tier = 2
    elif family == "subarrays":
        k = rng.randint(-35, 35)
        cases.extend([[k], [k, 0, k, -k], [k-1, 1, -1]])
        prompt = f"count nonempty contiguous subarrays whose sum is {k}"
        ref = f"""    counts = {{0: 1}}
    prefix = result = 0
    for x in a:
        prefix += x
        result += counts.get(prefix - ({k}), 0)
        counts[prefix] = counts.get(prefix, 0) + 1
    return result"""
        expected = [sum(sum(a[i:j]) == k for i,j in combinations(range(len(a)+1), 2)) for a in cases]
        tier = 3
    elif family == "gap":
        prompt = f"count pairs i < j with a[i] == a[j] and j - i at most {k}"
        ref = f"""    counts = {{}}
    result = 0
    for i,x in enumerate(a):
        if i > {k}:
            counts[a[i-{k}-1]] -= 1
        result += counts.get(x, 0)
        counts[x] = counts.get(x, 0) + 1
    return result"""
        expected = [sum(a[i] == a[j] and j-i <= k for i,j in combinations(range(len(a)),2)) for a in cases]
        tier = 3
    elif family == "split":
        k = rng.randint(-30, 30)
        cases.extend([[k, 0], [k+1, 0], [k-1, 0]])
        prompt = (f"count cuts into nonempty left and right parts such that the left sum minus "
                  f"the right sum is strictly greater than {k}")
        ref = f"""    total = sum(a)
    prefix = result = 0
    for x in a[:-1]:
        prefix += x
        result += 2*prefix - total > {k}
    return result"""
        expected = [sum(sum(a[:i])-sum(a[i:]) > k for i in range(1,len(a))) for a in cases]
        tier = 2
    elif family == "windows":
        prompt = f"count strictly increasing contiguous windows of length {k}"
        ref = f"""    length = result = 0
    for i,x in enumerate(a):
        length = length + 1 if i and x > a[i-1] else 1
        result += length >= {k}
    return result"""
        expected = [sum(all(x < y for x,y in combinations(a[i:i+k],2))
                        for i in range(len(a)-k+1)) for a in cases]
        tier = 2
    elif family == "frequent":
        k = rng.randint(1, 6)
        prompt = f"list in ascending order the distinct values that occur at least {k} times"
        ref = f"""    from collections import Counter
    return sorted(x for x,n in Counter(a).items() if n >= {k})"""
        expected = [sorted({x for x in a if a.count(x) >= k}) for a in cases]
        tier = 1
    elif family == "runs":
        prompt = (f"partition at each consecutive absolute difference above {k} and return "
                  "the list of part lengths in order. Return [] on empty input")
        ref = f"""    sizes = []
    for i,x in enumerate(a):
        if i == 0 or abs(x-a[i-1]) > {k}:
            sizes.append(0)
        sizes[-1] += 1
    return sizes"""
        expected = []
        for a in cases:
            cuts = [0] + [i for i in range(1,len(a)) if abs(a[i]-a[i-1]) > k] + [len(a)]
            expected.append([j-i for i,j in zip(cuts, cuts[1:]) if j>i])
        tier = 2
    elif family == "spread":
        k = rng.randint(1, 15)
        prompt = f"find the longest contiguous subarray with maximum minus minimum at most {k}. Return its length or 0 if empty"
        ref = f"""    best = 0
    for i,x in enumerate(a):
        low = high = x
        for j in range(i,len(a)):
            low, high = min(low, a[j]), max(high, a[j])
            if high - low > {k}:
                break
            best = max(best, j-i+1)
    return best"""
        expected = [max((j-i for i,j in combinations(range(len(a)+1),2)
                         if all(abs(x-y)<=k for x,y in combinations(a[i:j],2))),default=0) for a in cases]
        tier = 3
    else:
        raise ValueError(f"unknown algorithm template {family}")
    if len({repr(value) for value in expected}) < 2:
        raise ValueError("algorithm tests admit a constant answer")
    decl = "def solve(a):"
    text = f"Implement `solve(a)` in Python to {prompt}."
    if family != "stairs":
        text += " Input a is a list of signed integers and may be empty."
    text += f" Example: solve({cases[5]}) returns {expected[5]}."
    checks = [f"assert solve({x!r}) == {y!r}" for x,y in zip(cases, expected, strict=True)]
    return tier, text, decl + "\n" + ref, {"function_decl":decl, "test_code":"\n".join(checks)}


def _repair(family: str, rng: random.Random) -> tuple[int, str, dict]:
    """Two regressions per project. Hidden cases check both APIs independently."""
    threshold, rate = rng.randint(8, 80), rng.randint(2, 16)
    t = threshold
    if family == "shipping":
        prompt = (f"In rates.py, fee(x) is zero for x >= {t} and {rate} otherwise. In solution.py, "
                  "total(rows) adds fees for positive amounts only, including repeated orders.")
        api, args = "fee", "x"
        helper = f"0 if x >= {t} else {rate}"
        broken = helper.replace(">=", ">")
        main = "sum(fee(x) for x in rows if x > 0)"
        buggy = main.replace(">", ">=")
        public = ([t, 0], 0)
        hidden = [([],0), ([0],0), ([t],0), ([t-1,t-1,t+1,-2], 2*rate)]
        probe = f"fee({t}) == 0"
    elif family == "quota":
        prompt = (f"In rates.py, cap(x) clips a request to [0, {t}]. In solution.py, total(rows) "
                  "adds all clipped requests, counting identical requests separately.")
        api, args = "cap", "x"
        helper = f"min(max(x, 0), {t})"
        broken = f"min(max(x, 0), {t+1})"
        main = "sum(cap(x) for x in rows)"
        buggy = "sum(cap(x) for x in set(rows))"
        public = ([t+2,t+2], 2*t)
        hidden = [([],0), ([1,1],2), ([t+1],t), ([-1,t,0,t+5],2*t)]
        probe = f"cap({t+1}) == {t}"
    elif family == "orders":
        prompt = (f"rates.py line(x) returns x times the unit price {rate}, with a one-time rebate "
                  f"of {rate} for quantity at least {t}. solution.py total(rows) adds the prices of "
                  "all order lines, including the last. Quantities are nonnegative integers.")
        api, args = "line", "x"
        helper = f"(x - int(x >= {t})) * {rate}"
        broken = helper.replace(">=", ">")
        main = "sum(line(x) for x in rows)"
        buggy = main.replace("rows", "rows[:-1]")
        public = ([t, 2], (t+1)*rate)
        hidden = [([],0), ([1],rate), ([t,0],(t-1)*rate), ([t-1,t+1],(2*t-1)*rate)]
        probe = f"line({t}) == {(t-1)*rate}"
    elif family == "ranking":
        prompt = (f"In rates.py eligible(x) accepts scores at least {t}. In solution.py, total(rows) "
                  "receives (name, score) tuples and returns eligible names sorted alphabetically.")
        api, args = "eligible", "x"
        helper = f"x >= {t}"
        broken = f"x > {t}"
        main = "sorted(name for name,score in rows if eligible(score))"
        buggy = main + "[::-1]"
        public = ([("B",t), ("A",t+1)], ["A", "B"])
        hidden = [([],[]), ([("Z",t)], ["Z"]), ([("B",t+1), ("A",t+2)], ["A","B"]),
                  ([("Y",t-1), ("X",t+1)], ["X"])]
        probe = f"eligible({t}) is True"
    elif family == "rewards":
        prompt = (f"rates.py points(x) earns one point per complete {t} credits of spending. "
                  "solution.py total(rows) must calculate points per transaction before summing. "
                  "Spending is always a nonnegative integer.")
        api, args = "points", "x"
        helper = f"x // {t}"
        broken = f"(x + {t-1}) // {t}"
        main, buggy = "sum(points(x) for x in rows)", "points(sum(rows))"
        public = ([1,t-2],0)
        hidden = [([],0), ([t-1,1],0), ([t+1],1), ([t,t*2,t+1],4)]
        probe = f"points({t-1}) == 0"
    elif family == "returns":
        prompt = (f"rates.py net(sold, returned) credits {rate} per sold item after subtracting "
                  "returns with a floor of zero items per order. solution.py total(rows) receives "
                  "(sold, returned, canceled) records. Canceled orders earn nothing.")
        api, args = "net", "sold, returned"
        helper = f"max(0, sold - returned) * {rate}"
        broken = f"(sold - returned) * {rate}"
        main = "sum(net(s,r) for s,r,canceled in rows if not canceled)"
        buggy = "sum(net(s,r) for s,r,canceled in rows)"
        public = ([(1,rate+1,False), (1,0,True)], 0)
        hidden = [([],0), ([(1,3,False)],0), ([(4,1,True)],0), ([(5,1,False)],4*rate)]
        probe = "net(1, 3) == 0"
    elif family == "meters":
        prompt = (f"Readings cycle through integers 0 to {t-1}. rates.py delta(a,b) gives forward "
                  f"distance modulo {t}. In solution.py total(rows) sums the distances of all "
                  "adjacent pairs, returning zero for fewer than two readings.")
        api, args = "delta", "a, b"
        helper = f"(b-a) % {t}"
        broken = "b - a"
        main = "sum(delta(a,b) for a,b in zip(rows, rows[1:]))"
        buggy = main.replace("rows[1:]", "rows[1:-1]")
        public = ([t-2,2,5], 7)
        hidden = [([],0), ([1],0), ([1,2],1), ([t-1,0,0],1), ([4,3,1],2*t-3)]
        probe = f"delta({t-1}, 0) == 1"
    else:
        raise ValueError(f"unknown project template {family}")

    def files(rule: str, total: str) -> dict[str,str]:
        return {
            "rates.py": f"def {api}({args}):\n    return {rule}\n",
            "solution.py": f"from rates import {api}\n\ndef total(rows):\n    return {total}\n",
        }

    checks = [f"from rates import {api}", f"assert {probe}"]
    checks.extend(f"assert total({inputs!r}) == {answer!r}" for inputs, answer in hidden)
    return 2 if family in {"shipping", "quota", "orders"} else 3, prompt, {
        "starter_files": files(broken, buggy),
        "reference_files": files(helper, main),
        "public_test_code": f"assert total({public[0]!r}) == {public[1]!r}",
        "test_code": "\n".join(checks),
    }


def _lean(family: str, rng: random.Random) -> tuple[int, str, str, dict]:
    a, b = rng.sample(range(2, 152), 2)
    declarations = {
        "reflexive": (1, f"(n : Nat) : n + {a} = n + {a}", "rfl"),
        "equality": (1, f"(P : Nat → Prop) (h : P {a}) : P {a}", "exact h"),
        "addition": (1, f"(n : Nat) : n + {a} = Nat.succ (n + {a-1})", "rfl"),
        "cancellation": (2, f"(x y : Nat) (h : {a} + x = {a} + y) : x = y",
                         "exact Nat.add_left_cancel h"),
        "commute": (2, f"(x : Nat) : x + {a} = {a} + x", f"exact Nat.add_comm x {a}"),
        "distribute": (2, f"(x y : Nat) : (x + y) * {a} = x * {a} + y * {a}",
                       f"exact Nat.add_mul x y {a}"),
        "compose": (3, f"(x y : Nat) (hx : x = {a}) (hy : y = {a}) : x = y",
                    "exact hx.trans hy.symm"),
        "association": (3, f"(n : Nat) : n + {a} + {b} = n + ({b} + {a})",
                        f"rw [Nat.add_assoc, Nat.add_comm {a} {b}]"),
        "length": (3, f"(xs : List Nat) : (xs ++ [{a}, {b}]).length = xs.length + 2",
                   "rw [List.length_append]\n  rfl"),
        "induction": (4, f"(n : Nat) : {a} * n = n * {a}",
                      "induction n with\n  | zero => simp\n"
                      f"  | succ n ih => rw [Nat.mul_succ {a} n, Nat.succ_mul n {a}, ih]"),
        "symmetry": (1, f"(x : Nat) (h : x = {a}) : {a} = x", "exact h.symm"),
        "factor": (2, f"(x : Nat) : x * {a} + x * {b} = x * ({a} + {b})",
                   f"exact (Nat.mul_add x {a} {b}).symm"),
        "pair": (2, f"(x y : Nat) (h : x = {a} ∧ y = {b}) : y = {b} ∧ x = {a}",
                 "exact And.intro h.2 h.1"),
        "prefix": (3, f"(xs ys : List Nat) (h : xs = ys) : {a} :: xs = {a} :: ys", "rw [h]"),
        "append": (3, f"(xs ys : List Nat) : (xs ++ ys) ++ [{a}] = xs ++ (ys ++ [{a}])",
                   f"exact List.append_assoc xs ys [{a}]"),
        "reverse": (4, f"(xs : List Nat) : (xs ++ [{a}, {b}]).reverse = [{b}, {a}] ++ xs.reverse",
                    "rw [List.reverse_append]\n  rfl"),
    }
    tier, signature, proof = declarations[family]
    statement = f"theorem goal {signature} := by"
    prompt = ("Prove this Lean 4 theorem using the standard prelude. Preserve its signature.\n"
              f"```lean4\n{statement}\n```")
    return tier, prompt, f"{statement}\n  {proof}", {"statement":statement, "required_header":"goal"}


def generated_task(
    split: str, track: str, family: str, index: int, seed: int
) -> dict[str, Any]:
    if family not in FAMILIES[split][track]:
        raise ValueError(f"unknown template {family} for {split}/{track}")
    template = f"{track}.{family}"
    task_id = f"verified-v1:{template}:{seed}:{index}"
    rng = random.Random(task_id)
    payload: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    if track in {"math_tir", "stem_logic_long"}:
        solve = _math if track == "math_tir" else _logic
        tier, prompt, answer = solve(family, rng)
        if track == "stem_logic_long":
            prompt += " Return a single integer."
        verifier = "math"
    elif track == "agentic_ood_harness":
        tier, prompt, answer, job = _tool_job(family, rng)
        verifier = "math"
        payload["tool_job"] = job
        extra["ood_harness"] = asdict(sample_harness_spec(rng))
    elif track == "code_algo":
        tier, prompt, answer, payload = _algorithm(family, rng)
        verifier = "code_test"
    elif track == "swe_workspace":
        tier, prompt, payload = _repair(family, rng)
        verifier = "code_test"
        answer = ""
        extra["agentic_family"] = "bugfix_repair"
    elif track == "lean4_formal":
        tier, prompt, answer, payload = _lean(family, rng)
        verifier = "lean4"
    else:
        raise ValueError(f"unknown track {track}")
    if verifier == "math":
        payload["exact_integer"] = True
    return {
        "task_id": task_id,
        "source_dataset": f"atsa/verified-v1/{template}",
        "source_id": task_id,
        "template_id": template,
        "generation": {"seed": seed, "index": index},
        "split": split,
        "rl_track": track,
        "difficulty_tier": tier,
        "verifier_type": verifier,
        "prompt": prompt,
        "ground_truth": str(answer),
        "verifier_payload": payload,
        **extra,
    }

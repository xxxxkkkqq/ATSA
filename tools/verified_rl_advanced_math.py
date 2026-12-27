# SPDX-License-Identifier: Apache-2.0

"""Exact mathematics tasks and separately parameterized Python demonstrations.

Every original family has two solutions. The second solver uses only exact
stdlib operations and is also the program taught for the demo instances.
The public train-only supplement contributes questions, never teacher text.
"""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from hashlib import sha256
import inspect
from io import BytesIO
from itertools import combinations, combinations_with_replacement, permutations, product
import json
from math import comb, factorial, prod
from pathlib import Path
import random
import re
from typing import Callable, Iterator


SOURCE = "atsa/advanced-math-20261227"
AUTHOR = "OpenAI Codex (GPT-6)"
TRAIN_COUNT = 48
DEMO_COUNT = 8
HOLDOUT_COUNT = 12
_FORMAT = " Use an integer for whole numbers, otherwise a reduced fraction p/q. Omit units."


@dataclass(frozen=True)
class _Problem:
    prompt: str
    answer: Fraction | int
    solver: Callable
    args: tuple


def _enumerate_paths(east, north, obstacle, turns):
    # The east-step positions uniquely specify a path. Count direction changes.
    count = 0
    for chosen in combinations(range(east + north), east):
        steps = [i in chosen for i in range(east + north)]
        if sum(a != b for a, b in zip(steps, steps[1:])) != turns:
            continue
        x, y = obstacle
        if sum(steps[: x + y]) != x:
            count += 1
    return count


def _path(rng):
    east, north = rng.randint(4, 8), rng.randint(4, 8)
    obstacle = rng.randrange(1, east), rng.randrange(1, north)
    turns = rng.randint(2, 2 * min(east, north) - 2)

    @cache
    def ways(x, y, last, changes, avoid):
        if changes < 0 or (avoid and (x, y) == obstacle):
            return 0
        if x == east and y == north:
            return int(changes == 0)
        total = 0
        if x < east:
            total += ways(x + 1, y, "E", changes - (last == "N"), avoid)
        if y < north:
            total += ways(x, y + 1, "N", changes - (last == "E"), avoid)
        return total

    value = ways(0, 0, "", turns, True)
    if value < 4 or value == ways(0, 0, "", turns, False):
        return None
    prompt = (
        f"A lattice path from (0,0) to ({east},{north}) takes unit east or north steps. "
        f"Among all adjacent pairs of steps, exactly {turns} consist of different directions. "
        "How many such paths "
        f"never visit the vertex {obstacle}?"
    )
    return _Problem(prompt, value, _enumerate_paths, (east, north, obstacle, turns))


def _tile_board(width, holes, vertical):
    # At the first unfilled square, the partner must be immediately right or below.
    cells = {(i, j) for i in range(4) for j in range(width)} - set(holes)

    def fill(free, remaining):
        if not free:
            return int(remaining == 0)
        i, j = min(free)
        total = 0
        for neighbor in [(i, j + 1), (i + 1, j)]:
            cost = int(neighbor[0] != i)
            if neighbor in free and cost <= remaining:
                total += fill(free - {(i, j), neighbor}, remaining - cost)
        return total

    return fill(cells, vertical)


def _domino(rng):
    width = rng.randint(5, 8)
    cells = list(product(range(4), range(width)))
    holes = tuple(rng.choice([c for c in cells if sum(c) % 2 == parity]) for parity in (0, 1))
    white = {c for c in cells if sum(c) % 2 and c not in holes}
    # Count perfect matchings from black to white, tracking the number of vertical edges.
    states = Counter({(frozenset(white), 0): 1})
    for i, j in cells:
        if (i + j) % 2 or (i, j) in holes:
            continue
        following = Counter()
        for (free, used), n in states.items():
            for a, b in free:
                if abs(a - i) + abs(b - j) == 1:
                    following[free - {(a, b)}, used + (a != i)] += n
        states = following
    choices = sorted((used, n) for (_, used), n in states.items() if n >= 3)
    if len(choices) < 2:
        return None
    vertical, answer = rng.choice(choices)
    prompt = (
        f"A board has 4 rows and {width} columns, both indexed from zero. Remove cells "
        f"{holes[0]} and {holes[1]} in (row,column) notation. How many tilings by identical "
        f"dominoes have exactly {vertical} vertical dominoes? Cover every remaining cell "
        "once. A domino covers two side-adjacent cells. Do not identify symmetric tilings."
    )
    return _Problem(prompt, answer, _tile_board, (width, holes, vertical))


def _assign_jobs(n, seniors, priority, required, forbidden):
    allowed = [[j for j in range(n) if (i, j) not in forbidden] for i in range(n)]
    # Count each complete bijection once. Choosing from the remaining stations
    # uniformly at each step would weight these completions unequally.
    ways = Counter({(0, 0): 1})
    for i, stations in enumerate(allowed):
        following = Counter()
        for (mask, count), weight in ways.items():
            for j in stations:
                if not mask & (1 << j):
                    hit = i < seniors and j < priority
                    following[mask | (1 << j), count + hit] += weight
        ways = following
    exact = Fraction(ways[(1 << n) - 1, required], sum(ways.values()))

    # Independent choices permit collisions. Non-seniors no longer affect the quota.
    counts = Counter({0: 1})
    for stations in allowed[:seniors]:
        following = Counter()
        for count, weight in counts.items():
            for j in stations:
                following[count + (j < priority)] += weight
        counts = following
    independent = Fraction(counts[required], sum(counts.values()))
    return exact - independent


def _rooks(rng):
    n = rng.choice([10, 11])
    seniors, priority = rng.randint(3, 5), rng.randint(3, 5)
    required = rng.randrange(1, min(seniors, priority))
    forbidden = tuple(sorted(rng.sample(list(product(range(n), repeat=2)), n + 1)))
    # Inclusion-exclusion over compatible rooks on the forbidden board. After
    # fixing the rooks, choose who occupies each remaining class of stations.
    total = hits = 0
    for k in range(n + 1):
        for subset in combinations(forbidden, k):
            if len({i for i, _ in subset}) != k or len({j for _, j in subset}) != k:
                continue
            total += (-1) ** k * factorial(n - k)
            left = seniors - sum(i < seniors for i, _ in subset)
            slots = priority - sum(j < priority for _, j in subset)
            quota = required - sum(i < seniors and j < priority for i, j in subset)
            if 0 <= quota <= slots:
                ways = comb(left, quota) * comb(n - k - left, slots - quota)
                hits += (-1) ** k * ways * factorial(slots) * factorial(n - k - slots)
    if not 0 < hits < total:
        return None
    exact = Fraction(hits, total)
    # A separate Poisson-binomial model for the analyst's independent choices.
    probabilities = []
    for i in range(seniors):
        allowed = [j for j in range(n) if (i, j) not in forbidden]
        if not allowed:
            return None
        probabilities.append(Fraction(sum(j < priority for j in allowed), len(allowed)))
    if len(set(probabilities)) < 2 or any(p in (0, 1) for p in probabilities):
        return None
    independent = sum(
        prod(p if i in selected else 1 - p for i, p in enumerate(probabilities))
        for selected in combinations(range(seniors), required)
    )
    unrestricted = Fraction(comb(priority, required) * comb(n - priority, seniors - required), comb(n, seniors))
    if exact in (independent, unrestricted):
        return None
    prompt = (
        f"Assign {n} workers to {n} distinct stations. Each list is numbered "
        f"0 through {n-1}. Workers numbered below {seniors} are senior. Stations numbered "
        f"below {priority} are priority stations. The forbidden (worker, station) pairs are "
        f"{forbidden}. The actual draw is uniform over all allowed bijections. An analyst "
        "instead has each worker choose independently and uniformly among their allowed "
        f"stations, permitting collisions. For the event that exactly {required} senior workers "
        "are assigned to priority stations, find the actual probability minus the analyst's probability."
    )
    return _Problem(prompt, exact - independent, _assign_jobs, (n, seniors, priority, required, forbidden))


def _dice_words(dice, sides, distinct, minimum):
    # Process faces in ascending order. The newest nonempty face is the maximum.
    def probability(labeled):
        states = Counter({(0, 0, 0, False): 1})
        for face in range(1, sides + 1):
            following = states.copy()  # zero copies of this face
            for (used, kinds, score, _), weight in states.items():
                if kinds == distinct:
                    continue
                for copies in range(1, dice - used + 1):
                    # A sorted tuple has one extension, labeled dice have many.
                    choices = comb(dice - used, copies) if labeled else 1
                    key = used + copies, kinds + 1, score + copies * face, copies == 2
                    following[key] += weight * choices
            states = following
        total = hits = 0
        for (used, kinds, score, twice), weight in states.items():
            if used == dice and kinds == distinct and score >= minimum:
                total += weight
                hits += weight * twice
        return Fraction(hits, total)

    return probability(True) - probability(False)


def _dice(rng):
    dice, sides = rng.randint(11, 15), rng.randint(4, 6)
    distinct = rng.randint(3, sides - 1)
    minimum = rng.randint(dice * (sides + 1) // 2, dice * (sides - 1))
    total = hits = tuples = favorable = 0
    for multiset in combinations_with_replacement(range(1, sides + 1), dice):
        counts = Counter(multiset)
        if len(counts) == distinct and sum(multiset) >= minimum:
            ways = factorial(dice) // prod(factorial(n) for n in counts.values())
            event = counts[multiset[-1]] == 2
            hits += ways * event
            total += ways
            tuples += 1
            favorable += event
    if not 1 < favorable < tuples - 1:
        return None
    difference = Fraction(hits, total) - Fraction(favorable, tuples)
    if not difference:
        return None
    prompt = (
        f"Roll {dice} independent fair dice with faces 1 to {sides}. You are told that "
        f"exactly {distinct} distinct face values occur and the sum is at least {minimum}. "
        "For the event that the largest face value rolled occurs exactly twice, an analyst "
        "treats every nondecreasing tuple satisfying the two conditions as equally likely. "
        "Find the true conditional probability minus the analyst's probability."
    )
    return _Problem(prompt, difference, _dice_words, (dice, sides, distinct, minimum))


def _tree_subsets(n, edges):
    # Remove the last edge in both models. Only the analyst allows disconnected sets.
    total = hits = 0
    all_mass = all_hits = 0
    for tree in combinations(edges[:-1], n - 1):
        weight = prod(w for a, b, w in tree)
        event = (edges[0] in tree) != (edges[1] in tree)
        all_mass += weight
        all_hits += weight * event
        reached = {0}
        for _ in range(n - 1):
            for a, b, _ in tree:
                if a in reached or b in reached:
                    reached.update((a, b))
        if len(reached) == n:
            total += weight
            hits += weight * event
    return Fraction(hits, total) - Fraction(all_hits, all_mass)


def _trees(rng):
    n = rng.choice([6, 7])
    pairs = rng.sample(list(combinations(range(n), 2)), n + 4)
    edges = tuple((a, b, rng.randint(1, 9)) for a, b in pairs)

    def mass(removed):
        # Matrix-tree theorem. Evaluate the principal minor by Leibniz expansion.
        matrix = [[0] * n for _ in range(n)]
        for i, (a, b, w) in enumerate(edges):
            if i not in removed:
                matrix[a][a] += w
                matrix[b][b] += w
                matrix[a][b] -= w
                matrix[b][a] -= w
        total = 0
        for perm in permutations(range(n - 1)):
            inversions = sum(i > j for i, j in combinations(perm, 2))
            total += (-1) ** inversions * prod(matrix[i][j] for i, j in enumerate(perm))
        return total

    last = n + 3
    total, left, right, neither = [mass({last, *x}) for x in [(), (0,), (1,), (0, 1)]]
    if min(neither, left - neither, right - neither, total - left - right + neither) <= 0:
        return None
    exact = Fraction(left + right - 2 * neither, total)

    # Coefficients of the product of (1 + w*x) count unrestricted subsets by size.
    coeff = [1] + [0] * (n - 1)
    for _, _, weight in edges[2:-1]:
        for k in range(n - 1, 0, -1):
            coeff[k] += weight * coeff[k - 1]
    first, second = edges[0][2], edges[1][2]
    singles = coeff[n - 2] * (first + second)
    unrestricted = Fraction(singles, coeff[n - 1] + singles + coeff[n - 3] * first * second)
    if exact == unrestricted:
        return None
    prompt = (
        f"An undirected graph on vertices 0 to {n-1} has the following ordered list of "
        f"(endpoint, endpoint, weight) triples: {edges}. Draw a spanning tree with probability "
        "proportional to the product of its edge weights. An analyst uses the same weighting "
        f"on all {n-1}-edge subsets, ignoring connectivity. In each model condition on the "
        "last edge being absent. For the event that exactly one of the first two edges is "
        "present, find the tree probability minus the analyst's probability."
    )
    return _Problem(prompt, exact - unrestricted, _tree_subsets, (n, edges))


def _inspection_policies(n, low, high, prior, prize, cash):
    # Count labeled samples and prize pairs. A policy picks cash or gamble for each count.
    scores = [[0, 0] for _ in range(4)]
    for red, weight in [(low, prior), (high, 6 - prior)]:
        for observed in combinations(range(n), 3):
            signal = sum(i < red for i in observed)
            for i, j in combinations(set(range(n)) - set(observed), 2):
                scores[signal][0] += weight * cash
                scores[signal][1] += weight * prize * (i < red and j < red)
    values = [sum(scores[i][a] for i, a in enumerate(policy)) for policy in product(range(2), repeat=4)]
    return Fraction(max(values), 6 * comb(n, 3) * comb(n - 3, 2))


def _inspection(rng):
    n = rng.randint(9, 13)
    low, high = rng.randint(3, 5), rng.randint(n - 5, n - 3)
    if high - low < 3:
        return None
    prior, prize, cash = rng.randint(1, 5), rng.randint(8, 24), rng.randint(2, 11)
    decisions = []
    expected = Fraction(0)
    for signal in range(4):
        evidence = gamble = 0
        for red, weight in [(low, prior), (high, 6 - prior)]:
            ways = weight * comb(red, signal) * comb(n - red, 3 - signal)
            evidence += ways
            gamble += ways * prize * comb(red - signal, 2)
        sure = evidence * cash * comb(n - 3, 2)
        if gamble == sure:
            return None
        decisions.append(gamble > sure)
        expected += Fraction(max(gamble, sure), 6 * comb(n, 3) * comb(n - 3, 2))
    # Both inference about the hidden bag and depletion must influence the optimum.
    if sum(a != b for a, b in zip(decisions, decisions[1:])) < 2:
        return None
    prompt = (
        f"A bag contains {n} balls. The number of red balls is {low} with probability "
        f"{prior}/6 and {high} otherwise. All other balls are white. Remove three uniformly "
        f"without replacement and see their colors. You may then take {cash} dollars or draw "
        f"two balls uniformly without replacement from the remainder, receiving {prize} dollars "
        "if both are red and zero otherwise. Before any observations, what is the maximum "
        "expected dollar payout over all strategies?"
    )
    return _Problem(prompt, expected, _inspection_policies, (n, low, high, prior, prize, cash))


def _repair_policies(rates, fees, accuracy, reward):
    # Enumerate all physical states and all policies indexed by the sensor report.
    scores = [[0] * 4 for _ in range(2)]
    total = 0
    for state in product(range(2), repeat=4):
        a, b, c, d = state
        if a * b or c * d:
            continue
        weight = prod(p if up else 10 - p for p, up in zip(rates, state))
        total += weight * 10
        for report in range(2):
            mass = weight * (accuracy if report == a else 10 - accuracy)
            for i in range(4):
                restored = state[i ^ 1]
                scores[report][i] += mass * (reward * restored - fees[i])
    best = max(scores[0][i] + scores[1][j] for i, j in product(range(4), repeat=2))
    return Fraction(best, total)


def _repairs(rng):
    rates = tuple(rng.randint(2, 8) for _ in range(4))
    fees = tuple(rng.randint(1, 6) for _ in range(4))
    accuracy, reward = rng.randint(7, 9), rng.randint(10, 25)
    a, b, c, d = rates
    expected = Fraction(0)
    choices = []
    fee_changes_choice = False
    for up in (accuracy, 10 - accuracy):
        down = 10 - up
        mass = (10 - a) * 10 * down + a * (10 - b) * up
        # Given overall failure, the two series paths are independent failed paths.
        success = [
            Fraction((10 - a) * b * down, mass), Fraction(a * (10 - b) * up, mass),
            Fraction((10 - c) * d, 100 - c * d), Fraction(c * (10 - d), 100 - c * d),
        ]
        net = [reward * p - fee for p, fee in zip(success, fees)]
        if net.count(max(net)) != 1:
            return None
        choices.append(net.index(max(net)))
        fee_changes_choice |= success[choices[-1]] < max(success)
        expected += max(net) * Fraction(mass, 10 * (100 - a * b))
    if (choices[0] // 2 == choices[1] // 2 or fees[choices[0]] == fees[choices[1]]
            or not fee_changes_choice or expected <= 0):
        return None
    prompt = (
        "A display works if both bulbs 0 and 1 work, or both bulbs 2 and 3 work. "
        f"Initially bulbs work independently with probabilities {rates} divided by 10 in order. "
        f"The display is observed dark. A sensor now reports whether bulb 0 works, flipping "
        f"the true bit independently with probability {10-accuracy}/10. After seeing only this "
        f"report and the dark display, replace exactly one bulb with a working one. The fees "
        f"in order are {fees} dollars. Receive {reward} dollars if the display then works and "
        "zero otherwise. Given the darkness but before the report, what is the maximum expected "
        "receipt minus fee in dollars?"
    )
    return _Problem(prompt, expected, _repair_policies, (rates, fees, accuracy, reward))


# Three probe families use different structures, not withheld parameter values.
def _strings(counts, pairs):
    n = sum(counts)
    total = 0
    for a in combinations(range(n), counts[0]):
        for b in combinations(set(range(n)) - set(a), counts[1]):
            word = "".join("A" if i in a else "B" if i in b else "C" for i in range(n))
            total += "CC" not in word and word.count("AB") == pairs
    return total


def _words(rng):
    counts = tuple(rng.randint(2, 4) for _ in range(3))
    pairs = rng.randrange(1, min(counts[:2]))

    @cache
    def count(left, last, need):
        if sum(left) == 0:
            return int(need == 0)
        result = 0
        for letter, n in enumerate(left):
            if n and not (letter == last == 2):
                rest = left[:letter] + (n-1,) + left[letter+1:]
                result += count(rest, letter, need - (last == 0 and letter == 1))
        return result

    value = count(counts, None, pairs)
    if value < 4:
        return None
    return _Problem(
        f"How many strings contain exactly {counts[0]} A's, {counts[1]} B's and {counts[2]} C's, "
        f"with no adjacent C's and exactly {pairs} occurrences of the substring AB? Use no other letters.",
        value, _strings, (counts, pairs),
    )


def _race_outcomes(horizon, heads, tails, rate):
    # Before heads + tails flips the two targets cannot both be reached.
    # Before 2*heads + 1 there cannot be two separate winning runs.
    assert horizon < heads + tails and horizon <= 2 * heads
    p = Fraction(rate, 10)
    q = 1 - p
    tail = [Fraction(0)] * (horizon + 1)
    for t in range(tails, horizon + 1):
        tail[t] = comb(t - 1, tails - 1) * q**tails * p**(t - tails)
    runs, counts = tail.copy(), tail.copy()
    for t in range(heads, horizon + 1):
        # A new winning run starts at flip one or immediately after a tail.
        runs[t] += p**heads * (1 if t == heads else q)
        counts[t] += comb(t - 1, heads - 1) * p**heads * q**(t - heads)

    def mean(mass):
        return sum(t * weight for t, weight in enumerate(mass)) / sum(mass)

    return mean(runs) - mean(counts)


def _race(rng):
    heads, tails = rng.randint(14, 18), rng.randint(14, 18)
    horizon = rng.randint(max(heads, tails) + 2, min(2 * heads, heads + tails - 2))
    rate = rng.randint(2, 8)

    def stopped_mean(reset):
        active = Counter({(0, 0): 1})
        stopped = []
        for step in range(1, horizon + 1):
            following = Counter()
            for (run, losses), mass in active.items():
                if run + 1 < heads:
                    following[run + 1, losses] += mass * rate
                if losses + 1 < tails:
                    following[0 if reset else run, losses + 1] += mass * (10 - rate)
            stopped.append(Fraction(active.total() * 10 - following.total(), 10**step))
            active = following
        return sum(i * mass for i, mass in enumerate(stopped, 1)) / sum(stopped)

    value = stopped_mean(True) - stopped_mean(False)
    if not value:
        return None
    return _Problem(
        f"Flip an independent coin with heads probability {rate}/10 each time. Stop at the "
        f"first occurrence of {heads} consecutive heads or {tails} tails in total. An analyst "
        f"mistakenly counts {heads} heads in total, keeping the same tails rule. In each model "
        f"condition on stopping by flip {horizon} inclusive. Find the true conditional expected "
        "number of flips used minus the analyst's conditional expectation.",
        value, _race_outcomes, (horizon, heads, tails, rate),
    )


def _stock_policies(cost, rush, price, first, after_low, after_high):
    best = None
    for order, low, high in product(range(5), repeat=3):
        profit = -100 * order * cost
        for d, extra, frequency, second in [(1, low, first, after_low), (3, high, 10 - first, after_high)]:
            for e, weight in [(1, second), (4, 10 - second)]:
                sold = min(d, order) + min(e, max(order - d, 0) + extra)
                profit += frequency * weight * (price * sold - rush * extra)
        if best is None or profit > best:
            best = profit
    return Fraction(best, 100)


def _stock(rng):
    price = rng.randint(10, 19)
    rush = rng.randint(6, price - 1)
    cost = rng.randint(2, rush - 1)
    first, after_low, after_high = (rng.randint(2, 8) for _ in range(3))
    # Backward induction: each extra unit in period two has a diminishing value.
    # Conditional demand must change the preferred stock level strictly.
    gains = [price * (10 - p) - 10 * rush for p in (after_low, after_high)]
    if gains[0] * gains[1] >= 0:
        return None
    profits, policies = [], []
    for order in range(5):
        profit = -100 * order * cost
        policy = []
        for demand, weight, second in [(1, first, after_low), (3, 10 - first, after_high)]:
            marginal = [price * 10] + [price * (10 - second)] * 3
            target = sum(v > rush * 10 for v in marginal)
            left = max(order - demand, 0)
            extra = max(target - left, 0)
            policy.append(extra)
            future = sum(marginal[:left + extra]) - 10 * rush * extra
            profit += weight * (10 * price * min(order, demand) + future)
        profits.append(profit)
        policies.append(policy)
    i = profits.index(max(profits))
    if profits.count(profits[i]) != 1 or i < 2 or policies[i][0] == policies[i][1]:
        return None
    prompt = (
        f"A kiosk starts empty. It orders 0 to 4 units at {cost} dollars each before day one. "
        f"Demand is 1 with probability {first}/10 and 3 otherwise. After observing demand, "
        f"the kiosk can order another 0 to 4 units at {rush} dollars each before day two. "
        f"Day two demand is either 1 or 4. Its probability of being 1 is {after_low}/10 if "
        f"day one demand was 1, and {after_high}/10 if day one demand was 3. "
        f"Orders are integral and arrive immediately. Sell as much as possible at {price} dollars per "
        "unit each day, carry unsold stock forward, lose unmet demand, and discard leftovers "
        "at the end for no value. What is the maximum expected profit in dollars?"
    )
    args = (cost, rush, price, first, after_low, after_high)
    return _Problem(prompt, Fraction(profits[i], 100), _stock_policies, args)


_TRAIN = {
    "turn_paths": ("L4", _path),
    "dominoes": ("L4", _domino),
    "quota_rooks": ("L5", _rooks),
    "conditioned_dice": ("L5", _dice),
    "weighted_trees": ("L5", _trees),
    "inspection_policy": ("L6", _inspection),
    "failure_signal": ("L6", _repairs),
}
_HOLDOUT = {
    "word_constraints": ("L4", _words),
    "stopping_race": ("L5", _race),
    "inventory_recourse": ("L6", _stock),
}


@cache
def _bank(family: str) -> tuple[_Problem, ...]:
    level, build = (_TRAIN | _HOLDOUT)[family]
    size = HOLDOUT_COUNT if family in _HOLDOUT else TRAIN_COUNT + DEMO_COUNT
    rng = random.Random(f"{SOURCE}:{family}")
    answers, prompts = Counter(), set()
    accepted = []
    for _ in range(10000):
        problem = build(rng)
        if problem is None or problem.prompt in prompts or answers[problem.answer] >= 2:
            continue
        if problem.solver(*problem.args) != problem.answer:
            raise ValueError(f"Independent solution mismatch for {family}{problem.args}")
        accepted.append(problem)
        prompts.add(problem.prompt)
        answers[problem.answer] += 1
        if len(accepted) == size:
            return tuple(accepted)
    raise ValueError(f"Insufficient distinct {level} {family} cases: {len(accepted)}")


def _task(family: str, i: int) -> dict:
    problem = _bank(family)[i]
    level, _ = (_TRAIN | _HOLDOUT)[family]
    role = "holdout" if family in _HOLDOUT else "train" if i < TRAIN_COUNT else "demo"
    source_id = f"{family}:{i}"
    return {
        "task_id": f"{SOURCE}:{source_id}", "source_id": source_id,
        "source_dataset": SOURCE, "source_kind": "advanced_math", "source_date": "2026-12-27",
        "template_author": AUTHOR, "template_id": f"math_tir.advanced.{family}",
        "split": "eval" if role == "holdout" else "train", "math_role": role,
        "rl_track": "math_tir", "capability_level": level, "difficulty_tier": 3 if level == "L4" else 4,
        "prompt": problem.prompt + _FORMAT, "ground_truth": str(problem.answer),
        "verifier_type": "math", "verifier_payload": _payload(problem.answer),
    }


def _payload(value: int | Fraction) -> dict:
    kind = "exact_integer" if value.denominator == 1 else "exact_fraction"
    return {kind: True, "strict_single_answer": True}


def advanced_math_holdout() -> Iterator[dict]:
    for family in _HOLDOUT:
        for i in range(HOLDOUT_COUNT):
            yield _task(family, i)


def advanced_math_demos() -> Iterator[dict]:
    for i in range(TRAIN_COUNT, TRAIN_COUNT + DEMO_COUNT):
        for family in _TRAIN:
            yield _task(family, i)


PUBLIC_SOURCE = "EleutherAI/hendrycks_math"
PUBLIC_REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
PUBLIC_SHA256 = "d37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31"


def _languages():
    # An unsuccessful interview misses either every French or every Spanish student.
    missing = comb(25 - 18, 2) + comb(25 - 21, 2)
    return 1 - Fraction(missing, comb(25, 2))


def _brick():
    # Each triple of ranks among the six is equiprobable. Fit is equivalent
    # to the three componentwise inequalities after sorting.
    fits = 0
    for brick in combinations(range(6), 3):
        box = sorted(set(range(6)) - set(brick))
        fits += all(a < b for a, b in zip(brick, box))
    probability = Fraction(fits, comb(6, 3))
    return probability.numerator + probability.denominator


def _pair_distances():
    # Each pair has the same marginal distribution, even without replacement.
    gaps = sum(b - a for a, b in combinations(range(1, 11), 2))
    expected = 5 * Fraction(gaps, comb(10, 2))
    return expected.numerator + expected.denominator


def _balanced_matrix():
    # Choose two positive entries per row, then impose each column balance.
    rows = list(combinations(range(4), 2))
    return sum(
        all(sum(col in row for row in matrix) == 2 for col in range(4))
        for matrix in product(rows, repeat=4)
    )


def _triangle_threshold():
    # To avoid triangles, every new length must be at least the sum of the two
    # largest previous ones. Equality at every step minimizes the final length.
    lengths = [4, 5]
    while len(lengths) < 10:
        lengths.append(lengths[-1] + lengths[-2])
    return lengths[-1] - 1


def _hidden_die():
    # The common prior cancels. Condition on two sixes before predicting a third.
    rates = [Fraction(1, 6), Fraction(2, 3)]
    probability = sum(p**3 for p in rates) / sum(p**2 for p in rates)
    return probability.numerator + probability.denominator


def _cube_colors():
    # Fix blue on top. The remaining rotations cycle the sides and fix the bottom.
    seen = set()
    for red in combinations(range(5), 2):
        sides = tuple(i in red for i in range(4))
        orbit = min(sides[i:] + sides[:i] for i in range(4))
        seen.add((4 in red, orbit))
    return len(seen)


def _acute_arcs():
    # Each gap is at most a quarter or at least three quarters of a turn.
    # Exactly one is large. The point after it starts a quarter arc containing all three.
    quarter = Fraction(1, 4)
    return 3 * quarter**2


def _toy_machine():
    # All toy orders are equiprobable. Accumulate the cost through the favorite.
    need_change = 0
    for order in permutations(range(1, 9)):
        need_change += sum(order[:order.index(7) + 1]) > 8
    return Fraction(need_change, factorial(8))


def _cycle_dice():
    # Coloring the first three seats as a path leaves one or two forbidden faces.
    valid = 0
    for a, b, c in product(range(6), repeat=3):
        if a != b and b != c:
            valid += 6 - len({a, c})
    return Fraction(valid, 6**4)


def _meeting():
    # Given that the boss is last, the three times fill an ordered simplex.
    # If the engineers' gap exceeds an hour, subtract one hour from the later
    # engineer and boss. That simplex has half the side length in three dimensions.
    boss_last = Fraction(1, 3)
    return boss_last * (1 - Fraction(1, 2)**3)


def _opposite_seats():
    # Fix George to remove rotations, which also fixes his wife. Each of the
    # three remaining diameters gets a couple and orientation. Divide out reflection.
    return factorial(3) * 2**3 // 2


# One-based training rows and digests of their unmodified problem fields.
_PROBLEMS = {
    214: ("2dec23b5d68a26d034780ad7e533c04e9ea22bb317d739c5435ff18b1129d0bc", _languages),
    349: ("55b420c5e4be6590ab3f3e1cd82740af4477b960fecf1d199c8ce69f85ea643f", _brick),
    353: ("18a6077cc0cd3486d480a5321f0d15eb9cab71024ee1a16f43664b83bc11ff28", _pair_distances),
    357: ("d646d5ec71ac6cdafe7bc20d53074ffe65da38a30f4cc18eca39a7d0d20a154d", _balanced_matrix),
    371: ("eec513d4154b144a4742a229f0b41066a728df2ee6edc621e15b9b8d77bc3e02", _triangle_threshold),
    420: ("2e6f3c6f2caab683fc4ae408a19b33ed58a98bd66528d956e218af1d15cfc484", _hidden_die),
    509: ("afbe6ca5f877466b492c01f98facf519245313554dca541d21915f586adb3ef4", _cube_colors),
    526: ("873f8e47d026dac032384f092f5cacf9ebf54fbaf2c0ddd634f9585fde6b6aeb", _acute_arcs),
    624: ("8bd69b4b6440c2f9e0fe5e48f29a2c1678da8f4beae320af02efc22761fa02af", _toy_machine),
    675: ("d4fd0c5dc0eb6f7fc52470dc9349f3680713c2645b12f8d69255dec4d164fd98", _cycle_dice),
    721: ("c27aea83475e5333029e2bc03370ed606a86f8a23cb44cdd1f1ab866d0a4eb87", _meeting),
    747: ("7c6d85c7d7eefaea6b2468163f3d0bdfdc1988c68ff3362434445cca1d80c163", _opposite_seats),
}
RL_COUNT = TRAIN_COUNT * len(_TRAIN) + len(_PROBLEMS)


@cache
def _public_answers():
    return {line: solve() for line, (_, solve) in _PROBLEMS.items()}


def _public_task(line: int, text: str) -> dict:
    if type(line) is not int or sha256(text.encode()).hexdigest() != _PROBLEMS[line][0]:
        raise ValueError("Unexpected upstream problem")
    value = _public_answers()[line]
    source_id = f"counting_and_probability:train:{line}"
    return {
        "task_id": f"{PUBLIC_SOURCE}:{source_id}", "source_id": source_id,
        "source_dataset": PUBLIC_SOURCE, "source_kind": "advanced_math",
        "source_revision": PUBLIC_REVISION, "source_sha256": PUBLIC_SHA256,
        "source_url": f"https://huggingface.co/datasets/{PUBLIC_SOURCE}/tree/{PUBLIC_REVISION}/counting_and_probability",
        "source_row_1based": line, "source_split": "train", "license": "MIT",
        "source_citation": "Hendrycks et al., Measuring Mathematical Problem Solving With the MATH Dataset, NeurIPS 2021",
        "template_id": "math_tir.advanced.hendrycks_counting", "math_role": "train", "split": "train",
        "rl_track": "math_tir", "capability_level": "L4", "difficulty_tier": 3,
        "prompt": text + _FORMAT, "ground_truth": str(value), "verifier_type": "math",
        "verifier_payload": _payload(value),
    }


def advanced_math_tasks(math_input: Path) -> Iterator[dict]:
    """Read only selected public train tasks and produce the disjoint local RL pool."""
    import pyarrow.parquet as pq
    from src.rlvr_verifiers import extract_last_boxed

    raw = math_input.read_bytes()
    if sha256(raw).hexdigest() != PUBLIC_SHA256:
        raise ValueError("Expected pinned counting_and_probability train Parquet")
    table = pq.read_table(BytesIO(raw), columns=["problem", "solution"], use_threads=False)
    for line in _PROBLEMS:
        task = _public_task(line, table["problem"][line - 1].as_py())
        answer = extract_last_boxed(table["solution"][line - 1].as_py()) or ""
        plain = re.sub(r"\\d?frac\{(\d+)\}\{(\d+)\}", r"\1/\2", answer)
        if Fraction(plain) != Fraction(task["ground_truth"]):
            raise ValueError(f"Reference disagreement at upstream row {line}")
        yield task
    for family in _TRAIN:
        for i in range(TRAIN_COUNT):
            yield _task(family, i)


def _checked_problem(row: dict) -> _Problem:
    if row["source_dataset"] == PUBLIC_SOURCE:
        line = row["source_row_1based"]
        text = row["prompt"].removesuffix(_FORMAT)
        canonical = _public_task(line, text)
        problem = _Problem(text, _public_answers()[line], _PROBLEMS[line][1], ())
    else:
        family, number = row["source_id"].split(":")
        index = int(number)
        if not 0 <= index < len(_bank(family)):
            raise ValueError("Invalid advanced math index")
        canonical = _task(family, index)
        problem = _bank(family)[index]
    if json.dumps(row, sort_keys=True, allow_nan=False) != json.dumps(canonical, sort_keys=True):
        raise ValueError("Mismatched advanced math task")
    return problem


def validate_advanced_math(row: dict) -> bool:
    """Recreate only training rows. Probe and demonstration IDs cannot enter RL."""
    try:
        if row["math_role"] != "train":
            return False
        _checked_problem(row)
        return True
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def reference_program(task: dict) -> str:
    """Render a single verified solver and its inputs, excluding the answer and upstream prose."""
    item = _checked_problem(task)
    source = inspect.getsource(item.solver)
    libraries = {
        "collections": ("Counter",),
        "fractions": ("Fraction",),
        "itertools": ("combinations", "permutations", "product"),
        "math": ("comb", "factorial", "prod"),
    }
    imports = []
    for module, names in libraries.items():
        used = [name for name in names if f"{name}(" in source]
        if used:
            imports.append(f"from {module} import {', '.join(used)}")
    return "\n".join([*imports, source, f"print({item.solver.__name__}{item.args!r})"])


def demo_program(task: dict) -> str:
    if task.get("math_role") != "demo":
        raise ValueError("Expected a demonstration instance")
    return reference_program(task)


def checked_math_episode(task: dict, resources, tokenizer):
    """Execute a fresh training-sandbox session and check its complete ChatML targets."""
    from src.rl_v3.envs import (
        EpisodeEnvSession, build_track_prompt_ids, render_user_prompt_for_task, system_prompt_for_task,
    )
    from src.rl_v3.objectives import score_rl_v3_episode
    from src.rl_v3.rollout import task_turn_tokens
    from src.rl_v3.sandbox import is_bwrap_available
    from src.rl_v3.targeted_replay import REPLAY_LIMIT
    from src.sft_loss_mask import IM_END, encode_assistant_only_episode
    from tools.verified_rl_checked_calc import _run

    if not is_bwrap_available(resources.python_bin):
        raise RuntimeError("Advanced math programs require the training sandbox")
    program = reference_program(task)
    limit = task_turn_tokens(task, REPLAY_LIMIT, policy="task-v2")
    messages = [
        {"role": "system", "content": system_prompt_for_task(task)},
        {"role": "user", "content": render_user_prompt_for_task(task)},
    ]
    with closing(EpisodeEnvSession(task, resources)) as session:
        value, _ = _run(session, tokenizer, messages, program, limit, supervise=True)
        final = rf"\boxed{{{value}}}"
        session.step_turn(final, tokenizer.encode(final, add_special_tokens=False), is_final_allowed_turn=True)
        if session.protocol_errors or not session.python_answer_match or score_rl_v3_episode(task, session) != 1:
            raise ValueError(f"Incorrect advanced math submission: {task['task_id']}")
        messages.append({"role": "assistant", "content": final})
    episode = encode_assistant_only_episode(tokenizer, messages, max_tokens=REPLAY_LIMIT)
    prompt = build_track_prompt_ids(tokenizer, task)
    spans = episode.supervised_ranges
    end = tokenizer.convert_tokens_to_ids(IM_END)
    if (episode.input_ids[:len(prompt)] != tuple(prompt) or len(spans) != 2
            or any(hi - lo > limit or episode.input_ids[hi - 1] != end for lo, hi in spans)):
        raise ValueError("Invalid ChatML prompt or supervision ranges")
    return episode, limit


def write_advanced_math_demos(release: Path, base, tokenizer, write) -> None:
    from src.rl_v3.envs import SharedRLToolResources
    from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE
    from src.rl_v3.tasks import TIER_FILES, load_admitted_manifest

    load_admitted_manifest(release)
    demos = list(advanced_math_demos())
    ids = {row["task_id"] for row in demos}
    prompts = {row["prompt"] for row in demos}
    if any(row.get("instance") in ids for pool in base.pools.values() for row in pool):
        raise ValueError("Advanced math demonstrations already present")
    for name in [*(f"train/{x}" for x in TIER_FILES.values()), "eval.jsonl"]:
        with (release / name).open("rb") as stream:
            for row in map(json.loads, stream):
                if row["task_id"] in ids or row["prompt"] in prompts:
                    raise ValueError("Advanced math demonstration overlaps training or evaluation")

    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        for task in demos:
            episode, limit = checked_math_episode(task, resources, tokenizer)
            write(
                "sft_math", SOURCE, f"advanced_math:{task['task_id']}", episode.input_ids,
                instance=task["task_id"], template_id=task["template_id"], source_kind="advanced_math",
                source_date=task["source_date"], capability_level=task["capability_level"],
                difficulty_tier=task["difficulty_tier"], track=task["rl_track"],
                generated_on=task["source_date"], template_author=AUTHOR,
                authoring=PROGRAMMATIC_TEMPLATE, tool_checked=True, direct_answer=False,
                recovery_kind="advanced_math", supervised_ranges=episode.supervised_ranges, turn_limit=limit,
            )

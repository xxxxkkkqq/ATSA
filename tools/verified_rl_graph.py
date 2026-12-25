# SPDX-License-Identifier: Apache-2.0

"""Finite graphs and Markov chains with exact, independently checkable answers."""

from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from math import gcd, lcm
import random


SOURCE = "atsa/finite-graphs-20261225"
SOURCE_DATE = "2026-12-25"
_NUMBER = " Use an integer for whole numbers, otherwise a reduced fraction p/q. Omit units."
_LETTERS = "ABCD"


@dataclass(frozen=True)
class _Exercise:
    prompt: str
    result: int | Fraction | str
    solution: str
    code: str = ""
    structure: tuple[int, ...] = ()


def _distance(rng: random.Random) -> _Exercise:
    n = rng.randint(8, 13)
    start = rng.randrange(n)
    density = rng.uniform(0.12, 0.45)
    edges = [pair for pair in combinations(range(n), 2) if rng.random() < density]
    adj = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    near = adj[start]
    second = {v for u in near for v in adj[u]} - near - {start}

    distances = {start: 0}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in distances:
                distances[v] = distances[u] + 1
                queue.append(v)
    if second != {v for v, d in distances.items() if d == 2}:
        raise ValueError("inconsistent shortest paths")
    return _Exercise(
        f"An undirected graph on vertices 0 through {n - 1} has edge list {edges}. "
        f"How many vertices have shortest-path distance exactly two from {start}?",
        len(second),
        f"The neighbors of {start} are {sorted(near)}. Take the union of their neighborhoods "
        f"and discard {start} and all of its immediate neighbors. The remaining vertices are {sorted(second)}.",
        f"edges = {edges}\n"
        f"adj = [set() for _ in range({n})]\n"
        "for u, v in edges:\n    adj[u].add(v)\n    adj[v].add(u)\n"
        f"start = {start}\n"
        "near = adj[start]\n"
        "print(len({v for u in near for v in adj[u]} - near - {start}))",
    )


def _two_steps(rng: random.Random) -> _Exercise:
    size = rng.randint(5, 12)
    start, target = rng.choices(range(3), k=2)
    weights = []
    tickets = []
    for _ in range(3):
        a, b = sorted(rng.sample(range(1, size), 2))
        weights.append([a, b - a, size - b])
        tickets.append([0] * a + [1] * (b - a) + [2] * (size - b))
    ways = sum(weights[start][i] * weights[i][target] for i in range(3))
    if ways != sum(tickets[tickets[start][a]][b] == target for a, b in product(range(size), repeat=2)):
        raise ValueError("inconsistent two-step transition")
    terms = " + ".join(f"{weights[start][i]}*{weights[i][target]}" for i in range(3))
    return _Exercise(
        f"A Markov chain on 0, 1, 2 has transition matrix W/{size}, where W = {weights}. "
        f"Rows are current states and columns are next states. Starting at {start}, "
        f"what is the probability of being at {target} after exactly two steps?",
        Fraction(ways, size**2),
        f"The three possible intermediate states give disjoint paths. Multiplying row {start} "
        f"by column {target} gives ({terms})/{size}^2 = {ways}/{size**2}.",
        "from fractions import Fraction\n"
        f"W = {weights}\n"
        f"ways = sum(W[{start}][i] * W[i][{target}] for i in range(3))\n"
        f"print(Fraction(ways, {size}**2))",
    )


def _stationary(rng: random.Random) -> _Exercise:
    n = rng.randint(4, 7)
    rates = rng.sample(range(1, 10), n)
    target = rng.randrange(n)
    scale = lcm(*rates)
    weights = [scale // r for r in rates]
    masses = [Fraction(w, sum(weights)) for w in weights]
    incoming = [Fraction(0)] * n
    for i, mass in enumerate(masses):
        incoming[i] += mass * Fraction(10 - rates[i], 10)
        incoming[(i + 1) % n] += mass * Fraction(rates[i], 10)
    if incoming != masses or sum(masses) != 1:
        raise ValueError("stationary law fails the balance equations")
    return _Exercise(
        f"A token moves on a directed ring of {n} states numbered from 0. At each tick in state i "
        f"it moves to (i + 1) mod {n} with probability r[i]/10 and stays otherwise, "
        f"where r = {rates}. Find the stationary probability of state {target}.",
        masses[target],
        f"Every state can reach every other. Balance requires the same clockwise flow across each arc, "
        f"so the masses are proportional to 1/r[i]. The weights {weights} each give weight times rate "
        f"{scale}. Normalizing gives {weights[target]}/{sum(weights)} at state {target}.",
        "from fractions import Fraction\n"
        f"weights = [Fraction(1, r) for r in {rates}]\n"
        f"print(weights[{target}] / sum(weights))",
    )


def _period(rng: random.Random) -> _Exercise:
    # A path with several jumps back to its start. Relabel all states before display.
    # Sample the size first so different periods occur on the same graph sizes.
    n = rng.choice((12, 15, 18, 20, 24, 30))
    divisor = rng.choice([i for i in range(1, 7) if n % i == 0])
    shortcuts = [i for i in range(2, n) if i % divisor == 0]
    lengths = sorted(rng.sample(shortcuts, rng.randint(1, min(3, len(shortcuts))))) + [n]
    path = rng.sample(range(n), n)
    start = path[0]
    arcs = list(zip(path, path[1:])) + [(path[k - 1], start) for k in lengths]
    arcs.sort()
    reachable = {start}
    returns = []
    for t in range(1, n + 1):
        reachable = {v for u, v in arcs if u in reachable}
        if start in reachable:
            returns.append(t)
    # This horizon contains every first return and possibly their sums.
    period = gcd(*lengths)
    if gcd(*returns) != period:
        raise ValueError("inconsistent return period")
    return _Exercise(
        f"A chain chooses uniformly among outgoing arcs at its current vertex. Its directed arcs "
        f"(source, destination) are {arcs}. What is the period of state {start}, the gcd of its "
        "positive return times?",
        period,
        f"Until a jump back to {start}, the only possible order of states is along {path}. "
        f"The jumps give first returns at lengths {lengths}. All returns concatenate such trips, "
        f"so their gcd is {period}.",
        "from math import gcd\n"
        f"arcs = {arcs}\nstart = {start}\n"
        "reach = {start}\nperiod = 0\n"
        "for t in range(1, 1 + len({u for u, v in arcs})):\n"
        "    reach = {v for u, v in arcs if u in reach}\n"
        "    if start in reach:\n        period = gcd(period, t)\n"
        "print(period)",
        structure=tuple(lengths),
    )


def _partition(rng: random.Random, size: int) -> list[list[int]]:
    labels = rng.sample(range(4 * size), 4 * size)
    return [sorted(labels[i:i + size]) for i in range(0, len(labels), size)]


def _choice(prompt: str, blocks: list[list[int]], matches: list[list[int]], expected: list[int], proof: str):
    if matches != [expected]:
        raise ValueError("choice must have one independently verified witness")
    options = "\n".join(f"{letter}. {block}" for letter, block in zip(_LETTERS, blocks, strict=True))
    result = _LETTERS[blocks.index(expected)]
    return _Exercise(prompt + " Give a single option letter as the final answer.\n" + options, result, proof)


def _closed(rng: random.Random) -> _Exercise:
    size = rng.choice((3, 4))
    blocks = _partition(rng, size)
    rows = [[] for _ in range(size * 4)]
    exits = []
    cycles = [rng.sample(block, size) for block in blocks]
    for i, cycle in enumerate(cycles):
        for j, u in enumerate(cycle):
            successor = cycle[(j + 1) % size]
            rows[u] = [successor, rng.choice([v for v in cycle if v != successor])]
        if i < 3:
            u = rng.choice(cycle)
            v = rng.choice(rng.choice(blocks[i + 1:]))
            rows[u][1] = v
            exits.append(f"{u}->{v}")
    sink = blocks[-1]
    sink_cycle = '->'.join(map(str, cycles[-1] + cycles[-1][:1]))
    for row in rows:
        row.sort()
    rng.shuffle(blocks)

    # A set is a closed communicating class iff each member reaches exactly that set.
    reach = [{i, *row} for i, row in enumerate(rows)]
    for k in range(len(rows)):
        for reached in reach:
            if k in reached:
                reached.update(reach[k])
    matches = [block for block in blocks if all(reach[u] == set(block) for u in block)]
    return _choice(
        "A chain moves to either of the two destinations in its current row with equal probability. "
        f"The rows in state order starting at 0 are {rows}. Which set is a closed communicating class?",
        blocks, matches, sink,
        f"The cycle {sink_cycle} connects all members of {sink}, "
        f"and their rows stay inside this set. The other sets have exits {', '.join(exits)}.",
    )


def _lumping(rng: random.Random) -> _Exercise:
    blocks = _partition(rng, 2)
    special = rng.randrange(4)
    count = rng.randint(3, 6)
    tickets = [[] for _ in range(8)]
    for i, (u, v) in enumerate(blocks):
        destinations = rng.choices(range(4), k=count)
        tickets[u] = sorted(rng.choice(blocks[j]) for j in destinations)
        if i == special:
            destinations[0] = (destinations[0] + rng.randint(1, 3)) % 4
        tickets[v] = sorted(rng.choice(blocks[j]) for j in destinations)

    totals = [[sum(t in block for t in row) for block in blocks] for row in tickets]
    matches = [[u, v] for u, v in blocks if totals[u] != totals[v]]
    u, v = blocks[special]
    witness = next(j for j in range(4) if totals[u][j] != totals[v][j])
    return _choice(
        f"In state i a chain draws uniformly from its row of {count} tickets and moves to the number "
        f"drawn. Repetitions count. The rows in order from state 0 are {tickets}. The options partition "
        "the states into blocks. Which block refutes the claim that two states in the same block always "
        "give the same distribution of the next block?",
        blocks, matches, blocks[special],
        f"Count tickets by destination block. From states {u} and {v} the probabilities of reaching "
        f"{blocks[witness]} are {totals[u][witness]}/{count} and {totals[v][witness]}/{count}, respectively. "
        "The two count vectors agree within each other block.",
    )


_FAMILIES = {
    "distance": (1, _distance),
    "two_steps": (2, _two_steps),
    "stationary": (3, _stationary),
    "period": (3, _period),
    "closed": (3, _closed),
    "lumping": (4, _lumping),
}


def _generate(family: str, key: int) -> tuple[dict, dict, str | tuple[int, ...]]:
    tier, generate = _FAMILIES[family]
    source_id = f"{family}:{key}"
    item = generate(random.Random(f"{SOURCE}:{source_id}"))
    choice = isinstance(item.result, str)
    track = "stem_logic_long" if choice else "math_tir"
    payload = {}
    if not choice:
        verifier = "exact_integer" if item.result.denominator == 1 else "exact_fraction"
        payload[verifier] = True
    row = {
        "task_id": f"{SOURCE}:{source_id}", "source_id": source_id,
        "source_dataset": SOURCE, "source_date": SOURCE_DATE, "source_kind": "derived_graph",
        "template_id": f"{track}.graph.{family}", "split": "train", "rl_track": track,
        "difficulty_tier": tier, "verifier_type": "mcq" if choice else "math",
        "verifier_payload": payload, "prompt": item.prompt if choice else item.prompt + _NUMBER,
        "ground_truth": str(item.result),
    }
    direct = bool(key % 2)
    demo = {"direct_answer": direct, "answer": item.solution + rf" Final answer: \boxed{{{item.result}}}"}
    if not direct and item.code:
        demo["code"] = item.code
    return row, demo, item.structure or item.prompt


def graph_tasks(seed: int) -> Iterator[dict]:
    """Balance both prompt modes and each MCQ letter without exposing either in the prompt."""
    for family in _FAMILIES:
        rng = random.Random(f"{SOURCE}:{seed}:{family}")
        seen = set()
        counts = Counter()
        modes = Counter()
        for key in rng.sample(range(8192), 8192):
            row, demo, identity = _generate(family, key)
            direct = demo["direct_answer"]
            if modes[direct] == 24 or identity in seen:
                continue
            result = row["ground_truth"]
            if family == "distance" and int(result) >= 8:
                continue
            if family == "period" and int(result) > 6:
                continue
            limit = {"distance": 3, "period": 4, "closed": 6, "lumping": 6}.get(family, 1)
            if counts[direct, result] == limit:
                continue
            counts[direct, result] += 1
            modes[direct] += 1
            seen.add(identity)
            yield row
            if len(seen) == 48:
                break
        else:
            raise ValueError(f"insufficient balanced examples for {family}")


def graph_demo(row: dict) -> dict:
    """Rebuild the exercise and its demonstration from a bounded source key."""
    source_id = row["source_id"]
    if not isinstance(source_id, str) or len(source_id) > 32:
        raise ValueError("invalid graph identifier")
    family, value = source_id.split(":")
    key = int(value)
    if family not in _FAMILIES or not 0 <= key < 8192:
        raise ValueError("unknown graph instance")
    expected, demo, _ = _generate(family, key)
    if (
        expected != row
        or type(row["difficulty_tier"]) is not int
        or any(value is not True for value in row["verifier_payload"].values())
    ):
        raise ValueError("demonstration requires the original graph task")
    return demo


def validate_graph(row: dict) -> bool:
    """Recompute the whole task, including option order and precise verifier mode."""
    try:
        graph_demo(row)
    except (ValueError, KeyError):
        return False
    return True

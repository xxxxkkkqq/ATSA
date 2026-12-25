# SPDX-License-Identifier: Apache-2.0

"""Original quantitative science exercises, checked by two exact methods per item."""

from collections.abc import Iterator
from fractions import Fraction
from itertools import product
from math import comb, factorial, isqrt
import random


SOURCE = "atsa/quantitative-science-20261225"
SOURCE_DATE = "2026-12-25"
_PER_LEVEL = 48
_ANSWER = " Use an integer for whole numbers, otherwise a reduced fraction p/q. Omit units."


def _springs(tier: int, params: tuple[int, ...]):
    if tier == 1:
        mass, left, coupling = params
        other, right = mass, left
        prompt = (
            f"Two {mass} kg masses move horizontally without friction. Each is attached to a "
            f"fixed wall by a spring of stiffness {left} N/m. A {coupling} N/m spring joins them. "
            "In the antisymmetric mode the mass displacements are x and -x. The absolute length "
            "changes are |x| for each wall spring and 2|x| for the coupling spring. "
            "Find the squared angular frequency of this mode in s^-2."
        )
        answer = Fraction(left + 2 * coupling, mass)
    else:
        mass, other, left, coupling, right = params
        prompt = (
            f"A linear chain between rigid walls has two masses, {mass} kg on the left and "
            f"{other} kg on the right. Three ideal massless springs connect the wall, masses "
            f"and opposite wall in series. Their stiffnesses from left to right are {left}, "
            f"{coupling} and {right} N/m. For small undamped longitudinal oscillations, find "
            "the product of the two squared normal-mode angular frequencies in s^-4."
        )
        answer = Fraction(left * right + coupling * (left + right), mass * other)

    # Solve the two eigenvalues of M^-1 K, scaling by the product of the masses.
    scale = mass * other
    first = (left + coupling) * other
    second = (right + coupling) * mass
    discriminant = (first - second) ** 2 + 4 * scale * coupling**2
    if tier == 1:
        check = Fraction(first + second + isqrt(discriminant), 2 * scale)
    else:
        check = Fraction((first + second) ** 2 - discriminant, (2 * scale) ** 2)
    return prompt, answer, check


def _shoot(left: int, right: int, loads: list[Fraction], end: int, index: int) -> Fraction:
    """Solve left*(u[j]-u[j-1]) + right*(u[j]-u[j+1]) = load, with u[0]=0."""

    def march(first: int) -> list[Fraction]:
        values = [Fraction(0), Fraction(first)]
        for load in loads:
            slope = (left * (values[-1] - values[-2]) - load) / right
            values.append(values[-1] + slope)
        return values

    # The boundary value is affine in the unknown first interior value.
    zero, one = march(0), march(1)
    first = (end - zero[-1]) / (one[-1] - zero[-1])
    return zero[index] + first * (one[index] - zero[index])


def _poisson(tier: int, params: tuple[int, ...]):
    if tier == 2:
        n, index, load = params
        prompt = (
            f"On a uniformly heated rod, the end temperatures are u[0] = u[{n}] = 0. "
            f"At every interior grid point 2u[j] - u[j-1] - u[j+1] = {load}. "
            f"The solution is quadratic in j. Find u[{index}]."
        )
        end = 0
        loads = [Fraction(load)] * (n - 1)
        answer = Fraction(load * index * (n - index), 2)
    else:
        n, index, source, load, end = params
        prompt = (
            f"Discretize -u''(x) = f(x) on [0,1] with u(0) = 0 and u(1) = {end} using the "
            f"second-order centered difference at the interior nodes of the grid x[j] = j/{n}. "
            f"The only nonzero interior sample is f(x[{source}]) = {load}. "
            f"What is the discrete solution at x[{index}]?"
        )
        loads = [Fraction(0)] * (n - 1)
        loads[source - 1] = Fraction(load, n**2)
        # Linear boundary interpolant plus the discrete Dirichlet Green function.
        low, high = sorted((index, source))
        answer = Fraction(end * index, n) + Fraction(load * low * (n - high), n**3)
    return prompt, answer, _shoot(1, 1, loads, end, index)


def _walk(tier: int, params: tuple[int, ...]):
    if tier == 2:
        n, start, denominator = params
        left = right = 1
        prompt = (
            f"A walker starts at {start} on the integers from 0 to {n} and stops on reaching "
            f"either endpoint. At each tick it steps left with probability 1/{denominator}, "
            f"right with probability 1/{denominator}, and otherwise stays put. All draws are "
            f"independent. The expected remaining ticks obey 2T[j] - T[j-1] - T[j+1] = "
            f"{denominator} in the interior with zero boundary values. Find the expected ticks "
            "until the walk stops, counting stays."
        )
        answer = Fraction(denominator * start * (n - start), 2)
    else:
        n, start, left, right = params
        denominator = left + right
        prompt = (
            f"A player's balance starts at {start} chips. On each independent play it increases "
            f"by one with probability {right}/{denominator} and decreases by one otherwise. "
            f"Play stops the first time the balance reaches 0 or {n}. How many plays are "
            "expected before stopping, including the final play?"
        )
        # The expected net displacement equals the per-play drift times E[duration].
        ratio = Fraction(left, right)
        win_probability = (1 - ratio**start) / (1 - ratio**n)
        answer = (n * win_probability - start) * denominator / (right - left)
    loads = [Fraction(denominator)] * (n - 1)
    return prompt, answer, _shoot(left, right, loads, 0, start)


def _microstates(tier: int, params: tuple[int, ...]):
    if tier == 1:
        sites, energy, degeneracy = params
        prompt = (
            f"Each of {sites} labeled sites has one ground state of energy 0 and {degeneracy} "
            "distinct excited states of energy 1. Energies add. How many microstates have total "
            f"energy {energy}? Choose the excited sites, then count their internal states."
        )
        answer = comb(sites, energy) * degeneracy**energy
        levels = [(0, 1), (1, degeneracy)]
    else:
        sites, energy, degeneracy, high = params
        prompt = (
            f"A system has {sites} distinguishable noninteracting sites. Each occupies one "
            f"state. The one-site energies are 0, 1 and {high}, with degeneracies 1, {degeneracy} "
            f"and 1, respectively. What is the microcanonical multiplicity at total energy {energy}?"
        )
        answer = 0
        for upper in range(energy // high + 1):
            middle = energy - high * upper
            answer += comb(sites, upper) * comb(sites - upper, middle) * degeneracy**middle
        levels = [(0, 1), (1, degeneracy), (high, 1)]

    # Instead of grouping by occupations, add one site at a time at every reachable energy.
    counts = [1] + [0] * energy
    for _ in range(sites):
        counts = [
            sum(counts[total - e] * ways for e, ways in levels if e <= total)
            for total in range(energy + 1)
        ]
    return prompt, Fraction(answer), Fraction(counts[energy])


def _triangle_integral(a: int, b: int, c: int) -> Fraction:
    """Integrate x^a y^b (1-x-y)^c by polynomial expansion and iterated integration."""
    # Integrating in y from 0 to 1-x leaves x^a (1-x)^(b+c+1) times inner.
    inner = sum(Fraction((-1) ** i * comb(c, i), b + i + 1) for i in range(c + 1))
    power = b + c + 1
    outer = sum(Fraction((-1) ** j * comb(power, j), a + j + 1) for j in range(power + 1))
    return inner * outer


def _triangle(tier: int, params: tuple[int, ...]):
    if tier == 2:
        a, b, side = params
        prompt = (
            f"On the triangle x >= 0, y >= 0, x + y <= {side}, find the integral of "
            f"x^{a} y^{b} with respect to area dx dy. For fixed x, y goes from 0 to {side} - x."
        )
        scale = side ** (a + b + 2)
        answer = Fraction(scale * factorial(a) * factorial(b), factorial(a + b + 2))
        check = scale * _triangle_integral(a, b, 0)
    else:
        a, b, c, width, height = params
        prompt = (
            "A random point (X,Y) has density with respect to area proportional to "
            f"x^{a} y^{b} (1 - x/{width} - y/{height})^{c} on the region x >= 0, y >= 0, "
            f"x/{width} + y/{height} <= 1 and zero elsewhere. Find E[(X - Y)^2]."
        )
        # Scaled Dirichlet second moments versus direct integration and normalization.
        total = a + b + c + 3
        answer = Fraction(
            width**2 * (a + 1) * (a + 2)
            + height**2 * (b + 1) * (b + 2)
            - 2 * width * height * (a + 1) * (b + 1),
            total * (total + 1),
        )
        check = (
            width**2 * _triangle_integral(a + 2, b, c)
            + height**2 * _triangle_integral(a, b + 2, c)
            - 2 * width * height * _triangle_integral(a + 1, b + 1, c)
        ) / _triangle_integral(a, b, c)
    return prompt, answer, check


# Each family has an easier guided exercise and a separate modeling problem.
_FAMILIES = {
    "springs": (
        "stem_logic_long",
        _springs,
        {
            1: (range(1, 5), range(2, 10), range(1, 7)),
            3: (range(1, 3), range(3, 6), range(2, 8), range(1, 6), range(8, 13)),
        },
    ),
    "poisson": (
        "stem_logic_long",
        _poisson,
        {
            2: (range(3, 9), (1, 2), range(2, 18, 2)),
            4: (range(6, 12), (2, 4), (1, 3, 5), (6, 12, 18, 24), range(1, 5)),
        },
    ),
    "microstates": (
        "stem_logic_long",
        _microstates,
        {
            1: (range(5, 11), range(1, 5), range(2, 5)),
            3: (range(6, 11), range(4, 8), range(2, 5), (2, 3)),
        },
    ),
    "walk_time": (
        "math_tir",
        _walk,
        {
            2: (range(4, 8), range(1, 4), range(3, 9)),
            4: (range(4, 10), range(1, 4), (1, 2), (3, 5)),
        },
    ),
    "triangle": (
        "math_tir",
        _triangle,
        {
            2: (range(1, 5), range(1, 5), range(1, 5)),
            4: (range(1, 4), range(1, 4), range(1, 4), range(2, 7), range(7, 11)),
        },
    ),
}


def _task(family: str, tier: int, params: tuple[int, ...]) -> dict:
    track, solve, _ = _FAMILIES[family]
    prompt, answer, check = solve(tier, params)
    source_id = f"{family}:{tier}:" + ":".join(map(str, params))
    if answer != check:
        raise ValueError(f"inconsistent science solutions for {source_id}: {answer} vs {check}")
    verifier = "exact_integer" if answer.denominator == 1 else "exact_fraction"
    return {
        "task_id": f"{SOURCE}:{source_id}",
        "source_dataset": SOURCE,
        "source_kind": "derived_science",
        "source_date": SOURCE_DATE,
        "source_id": source_id,
        "template_id": f"{track}.science.{family}",
        "split": "train",
        "rl_track": track,
        "difficulty_tier": tier,
        "verifier_type": "math",
        "verifier_payload": {verifier: True},
        "prompt": prompt + _ANSWER,
        "ground_truth": str(answer),
    }


def science_tasks(seed: int) -> Iterator[dict]:
    """Draw distinct parameter tuples per level. Identity is independent of the draw seed."""
    for family, (_, _, levels) in _FAMILIES.items():
        for tier, domains in levels.items():
            rng = random.Random(f"{SOURCE}:{seed}:{family}:{tier}")
            for params in rng.sample(list(product(*domains)), _PER_LEVEL):
                yield _task(family, tier, params)


def validate_science(row: dict) -> bool:
    """Rebuild the full task from a bounded source identifier, ignoring its stored answer."""
    source_id = row.get("source_id")
    if not isinstance(source_id, str) or len(source_id) > 80:
        return False
    try:
        family, raw_tier, *values = source_id.split(":")
        tier = int(raw_tier)
        domains = _FAMILIES[family][2][tier]
        params = tuple(map(int, values))
    except (ValueError, KeyError):
        return False
    if len(params) != len(domains) or any(p not in d for p, d in zip(params, domains)):
        return False
    # Python equality would otherwise allow 1 in place of a Boolean flag or vice versa.
    return (
        row == _task(family, tier, params)
        and type(row["difficulty_tier"]) is int
        and all(value is True for value in row["verifier_payload"].values())
    )


def _spring_demo(tier, params):
    if tier == 1:
        mass, wall, coupling = params
        stiffness = wall + 2 * coupling
        text = (
            f"The first mass feels force -{wall}x - {coupling}(x - (-x)) = -{stiffness}x. "
            f"The second feels the opposite force, preserving the mode. Comparing "
            f"{mass}x'' + {stiffness}x = 0 with x'' + ω²x = 0 gives ω² = {stiffness}/{mass} in s^-2."
        )
        code = f"""from fractions import Fraction
mass, wall, link = {mass}, {wall}, {coupling}
x, y = 1, -1
force_x = -wall*x - link*(x-y)
force_y = -wall*y - link*(y-x)
assert force_y == -force_x
print(Fraction(-force_x, mass*x))"""
    else:
        first, second, left, coupling, right = params
        a, b = left + coupling, right + coupling
        text = (
            f"In Kx = ω²Mx the mass matrix is diagonal with entries {first}, {second}. "
            f"The link contributes {coupling} to both diagonal stiffnesses and -{coupling} "
            f"off diagonal. The two squared frequencies are the eigenvalues of M^(-1)K. "
            f"Their product is det(K)/det(M) = ({a} × {b} - {coupling}²)/({first} × {second}), "
            "with units (stiffness/mass)² = s^-4."
        )
        code = f"""from fractions import Fraction
m1, m2 = {first}, {second}
left, link, right = {left}, {coupling}, {right}
det = (left + link)*(right + link) - link**2
assert det == left*right + link*(left + right) > 0
print(Fraction(det, m1*m2))"""
    return text, code


def _poisson_demo(tier, params):
    if tier == 2:
        n, index, load = params
        text = (
            f"Both ends vanish for u[j] = A j({n}-j). Substitution gives "
            f"2u[j] - u[j-1] - u[j+1] = 2A = {load}. Hence "
            f"u[{index}] = {load // 2} × {index} × ({n}-{index})."
        )
        code = f"""from fractions import Fraction
n, load = {n}, {load}
u = [Fraction(load*j*(n-j), 2) for j in range(n+1)]
assert u[0] == u[n] == 0
assert all(2*u[j]-u[j-1]-u[j+1] == load for j in range(1, n))
print(u[{index}])"""
    else:
        n, index, source, load, end = params
        jump = Fraction(load, n**2)
        first = (end + (n - source) * jump) / n
        text = (
            f"With h = 1/{n}, the stencil gives 2u[j] - u[j-1] - u[j+1] = h²f[j]. "
            f"Successive increments are constant except for a drop of {load}/{n}² = {jump} "
            f"at node {source}. If the first increment is d, the right boundary requires "
            f"{n}d - {n - source} × ({jump}) = {end}, giving d = {first}. Starting at zero, "
            f"u[{index}] = {index} × ({first}) - {max(0, index - source)} × ({jump})."
        )
        code = f"""from fractions import Fraction
n, source, load, end = {n}, {source}, {load}, {end}
jump = Fraction(load, n**2)
d = (end + (n-source)*jump)/n
u = [j*d - max(0, j-source)*jump for j in range(n+1)]
assert u[0] == 0 and u[n] == end
for j in range(1, n):
    assert n**2*(2*u[j]-u[j-1]-u[j+1]) == (load if j == source else 0)
print(u[{index}])"""
    return text, code


def _microstate_demo(tier, params):
    sites, energy, degeneracy = params[:3]
    levels = [(0, 1), (1, degeneracy)]
    if tier == 1:
        text = (
            f"The energy fixes the number of excited sites at {energy}. There are "
            f"C({sites},{energy}) = {comb(sites, energy)} choices of labeled sites. "
            f"For each choice, independent internal states give {degeneracy}^{energy} assignments. "
            f"Thus the multiplicity is {comb(sites, energy)} × {degeneracy**energy}."
        )
    else:
        high = params[3]
        levels.append((high, 1))
        minimum = max(0, (energy - sites + high - 2) // (high - 1))
        maximum = energy // high
        counts = []
        for upper in range(minimum, maximum + 1):
            middle = energy - high * upper
            counts.append(comb(sites, upper) * comb(sites - upper, middle) * degeneracy**middle)
        text = (
            f"For k sites of energy {high}, the number at energy one must be m = {energy} - {high}k. "
            f"The constraints m ≥ 0 and m + k ≤ {sites} give {minimum} ≤ k ≤ {maximum}. "
            f"Choosing the two groups and their internal states gives C({sites},k) C({sites}-k,m) "
            f"{degeneracy}^m for each k. The disjoint contributions in order are {' + '.join(map(str, counts))}."
        )
    code = f"""sites, energy = {sites}, {energy}
levels = {levels}
counts = [1]
for _ in range(sites):
    updated = [0] * (len(counts) + levels[-1][0])
    for total, ways in enumerate(counts):
        for level, multiplicity in levels:
            updated[total+level] += ways*multiplicity
    counts = updated
assert counts[0] == 1 and sum(counts) == sum(m for _, m in levels)**sites
print(counts[energy])"""
    return text, code


def _walk_demo(tier, params):
    if tier == 2:
        n, start, denominator = params
        text = (
            f"The probability of moving at each tick is 2/{denominator}. The mean waiting time "
            f"per move is {denominator}/2 ticks. For the symmetric walk the expected move count "
            f"j({n}-j) vanishes at both endpoints and equals one plus the average of its neighbors. "
            f"Thus T[{start}] = ({denominator}/2) × {start} × ({n}-{start})."
        )
        code = f"""from fractions import Fraction
n, denominator = {n}, {denominator}
times = [Fraction(denominator*j*(n-j), 2) for j in range(n+1)]
assert times[0] == times[n] == 0
for j in range(1, n):
    assert 2*times[j] - times[j-1] - times[j+1] == denominator
print(times[{start}])"""
    else:
        n, start, left, right = params
        p = Fraction(right, left + right)
        ratio = Fraction(left, right)
        drift = 2 * p - 1
        win = (1 - ratio**start) / (1 - ratio**n)
        text = (
            f"Let p = {p}, q = 1-p and r = q/p = {ratio}. First-step conditioning gives "
            f"T[j] = 1 + qT[j-1] + pT[j+1], with T[0] = T[{n}] = 0. Since p ≠ q, the "
            f"homogeneous solutions are 1 and r^j, and -j/(p-q) is a particular solution. "
            f"The endpoint conditions give T[j] = ({n}(1-r^j)/(1-r^{n}) - j)/(p-q). "
            f"At j = {start} this is ({n} × ({win}) - {start})/({drift})."
        )
        code = f"""from fractions import Fraction
n, p = {n}, Fraction({right}, {left + right})
q = 1 - p
r = q/p
times = [(n*(1-r**j)/(1-r**n)-j)/(p-q) for j in range(n+1)]
assert times[0] == times[n] == 0
for j in range(1, n):
    assert times[j] == 1 + q*times[j-1] + p*times[j+1]
print(times[{start}])"""
    return text, code


def _triangle_demo(tier, params):
    if tier == 2:
        a, b, side = params
        text = (
            f"Integrating in y first leaves x^{a}({side}-x)^{b + 1}/{b + 1}. "
            f"With x = {side}t the integral is {side}^{a + b + 2} B({a + 1},{b + 2})/{b + 1}. "
            f"Using the integer beta integral gives {side}^{a + b + 2} × {a}! × {b}! / {a + b + 2}!. "
            "The area element contributes two powers of the side length."
        )
        code = f"""from fractions import Fraction
from math import comb, factorial
a, b, side = {a}, {b}, {side}
moment = sum(Fraction((-1)**k * comb(b+1, k), a+k+1) for k in range(b+2))/(b+1)
assert moment == Fraction(factorial(a)*factorial(b), factorial(a+b+2))
print(side**(a+b+2) * moment)"""
    else:
        a, b, c, width, height = params
        alpha, beta, gamma = a + 1, b + 1, c + 1
        total = alpha + beta + gamma
        text = (
            f"Set U = X/{width} and V = Y/{height}. The constant Jacobian cancels on normalization, "
            f"so (U,V,1-U-V) has Dirichlet parameters ({alpha},{beta},{gamma}) summing to {total}. "
            f"The moments E[U²], E[UV], E[V²] have numerators {alpha * (alpha + 1)}, {alpha * beta}, "
            f"{beta * (beta + 1)} over {total} × {total + 1}. Expanding the square gives "
            f"({width}² × {alpha * (alpha + 1)} - 2 × {width} × {height} × {alpha * beta} "
            f"+ {height}² × {beta * (beta + 1)})/{total * (total + 1)}."
        )
        code = f"""from fractions import Fraction
from math import factorial
a, b, c = {a}, {b}, {c}
width, height = {width}, {height}
def integral(i, j, k):
    return Fraction(factorial(i)*factorial(j)*factorial(k), factorial(i+j+k+2))
norm = integral(a, b, c)
assert norm == integral(a+1,b,c) + integral(a,b+1,c) + integral(a,b,c+1)
square = width**2*integral(a+2,b,c) + height**2*integral(a,b+2,c)
cross = 2*width*height*integral(a+1,b+1,c)
print((square-cross)/norm)"""
    return text, code


_DEMOS = {
    "springs": _spring_demo,
    "poisson": _poisson_demo,
    "microstates": _microstate_demo,
    "walk_time": _walk_demo,
    "triangle": _triangle_demo,
}


def science_demo(row: dict, *, use_tool: bool) -> dict:
    """Build a checked worked solution and optionally its exact Python calculation."""
    if not validate_science(row):
        raise ValueError("invalid science training example")
    if type(use_tool) is not bool:
        raise ValueError("use_tool must be boolean")
    family, tier, *values = row["source_id"].split(":")
    text, code = _DEMOS[family](int(tier), tuple(map(int, values)))
    result = {
        "direct_answer": not use_tool and row["rl_track"] == "math_tir",
        "answer": text + rf" \boxed{{{row['ground_truth']}}}",
    }
    if use_tool:
        result["code"] = code
    return result

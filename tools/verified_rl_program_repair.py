# SPDX-License-Identifier: Apache-2.0

"""Programmatic 2026-12-26 pairs for rebuilding a calculation after Python fails."""

from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
import json
from math import comb
from pathlib import Path
from textwrap import indent

from src.rl_v3.envs import SharedRLToolResources
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE, TargetedReplay
from src.rl_v3.tasks import TIER_FILES
from tools import verified_rl_python_retry as retry


SOURCE = "atsa/program-repair-20261226"
SOURCE_DATE = "2026-12-26"
_KIND = "program_repair"
_OTHER_ERRORS = ("AssertionError", "NameError", "AssertionError", "TypeError", "NameError", "AssertionError")


@dataclass(frozen=True)
class _Problem:
    prompt: str
    answer: int | Fraction
    code: str
    inputs: tuple[int, ...]
    draft: str
    pair: int

    def failed_code(self, error_type: str) -> str:
        # Each draft already violates a physical or counting constraint. Fixing
        # just its parse or input error would hit that assertion on the next run.
        if error_type == "AssertionError":
            return self.draft
        assignment, body = self.draft.split("\n", 1)
        names, values = assignment.split(" = ")
        if error_type == "NameError":
            first = names.split(",")[0]
            return self.draft.replace(first, first + "_input", 1)
        if error_type == "TypeError":
            first, rest = values.split(", ", 1)
            return f"{names} = '{first}', {rest}\n{body}"
        if error_type != "SyntaxError":
            raise ValueError(f"unknown Python failure {error_type}")
        broken = (
            f"2{self.draft}",
            f"{names} = ({values}]\n{body}",
            f"{names} = ({values.replace(', ', ' ', 1)})\n{body}",
            f"{assignment}\nif {names.split(',')[0]} > 0\n{indent(body, '    ')}",
            f"{assignment} +\n{body}",
            f"{names} = ({values}\n{body}",
        )
        return broken[self.pair]


def _inspection(pair: int, any_scrap: int) -> _Problem:
    inputs = (11 + 2 * pair, 4 + pair % 3, 2 + pair // 2)
    good, rework, scrap = inputs
    total = comb(sum(inputs), 2)
    if any_scrap:
        event = "at least one scrap part"
        answer = Fraction(total - comb(good + rework, 2), total)
        test = "'S' in pair"
        check = "scrap * (good + rework) + comb(scrap, 2)"
        draft_hits = "n**2 - (good + rework)**2"
    else:
        event = "exactly one part needing rework and no scrap"
        answer = Fraction(good * rework, total)
        test = "pair == ('A', 'R')"
        check = "good * rework"
        draft_hits = "2 * good * rework"
    prompt = (
        f"A tray contains {good} accepted parts, {rework} parts needing rework and {scrap} scrap parts. "
        f"Two parts are drawn uniformly without replacement. What is the probability of getting {event}? "
        "Give a reduced fraction."
    )
    given = f"good, rework, scrap = {good}, {rework}, {scrap}"
    draft = f"""{given}
n = good + rework + scrap
draws = n**2
hits = {draft_hits}
assert draws == n * (n - 1)
print(hits / draws)"""
    code = f"""from fractions import Fraction
from itertools import combinations
from math import comb
{given}
tray = 'A' * good + 'R' * rework + 'S' * scrap
hits = sum({test} for pair in combinations(tray, 2))
assert hits == {check}
print(Fraction(hits, comb(len(tray), 2)))"""
    return _Problem(prompt, answer, code, inputs, draft, pair)


def _tank(pair: int, concentration: int) -> _Problem:
    inputs = (48 + 4 * pair, 67 + 6 * pair, 7 + pair, 12 + 3 * pair, 5 + pair % 3)
    volume, dye, first, water, second = inputs
    mixed = volume - first + water
    density = Fraction(dye * (volume - first), volume * mixed)
    answer = density if concentration else density * (mixed - second)
    question = "What is the final dye concentration in g/L?" if concentration else "How many grams of dye remain?"
    prompt = (
        f"A well-mixed tank holds {volume} L of solution containing {dye} g of dye. Draw off {first} L, "
        f"add {water} L of pure water, mix thoroughly, then draw off {second} L. Volumes add. "
        f"{question} Give the exact value."
    )
    given = f"volume, dye, first, water, second = {volume}, {dye}, {first}, {water}, {second}"
    draft = f"""{given}
from fractions import Fraction
mixed = volume - first + water
loss = Fraction(dye * (first + second), volume)
left = dye - loss
assert left * mixed * volume == dye * (volume - first) * (mixed - second)
print({'left / (mixed - second)' if concentration else 'left'})"""
    code = f"""from fractions import Fraction
{given}
mixed = volume - first + water
left = dye * Fraction(volume - first, volume) * Fraction(mixed - second, mixed)
density = left / (mixed - second)
assert left + density * second + Fraction(dye * first, volume) == dye
print({'density' if concentration else 'left'})"""
    return _Problem(prompt, answer, code, inputs, draft, pair)


def _recorder(pair: int, gap_sum: int) -> _Problem:
    top = 10 + 2 * pair
    budget = top + 3 + pair % 4
    question = (
        "What is the sum of y - x over all valid pairs (x,y)?" if gap_sum else
        "How many valid pairs (x,y) are there?"
    )
    prompt = (
        f"A recorder uses two positive integer settings x and y with x < y <= {top} and x + y <= {budget}. "
        f"{question}"
    )
    gaps = [y - x for y in range(2, top + 1) for x in range(1, y) if x + y <= budget]
    answer = sum(gaps) if gap_sum else len(gaps)
    given = f"top, budget = {top}, {budget}"
    draft = f"""{given}
pairs = [(x,y) for y in range(2, top + 1) for x in range(1, y) if x + y < budget]
assert (budget - top, top) in pairs
print({'sum(y - x for x, y in pairs)' if gap_sum else 'len(pairs)'})"""
    code = f"""{given}
counts = [max(0, min(top, budget - x) - x) for x in range(1, top)]
answer = {'sum(n * (n + 1) // 2 for n in counts)' if gap_sum else 'sum(counts)'}
assert answer == sum({'y - x' if gap_sum else '1'} for y in range(2, top + 1) for x in range(1, y) if x + y <= budget)
print(answer)"""
    return _Problem(prompt, answer, code, (top, budget), draft, pair)


def _springs(pair: int, extension: int) -> _Problem:
    inputs = (90 + 7 * pair, 140 + 5 * pair, 205 + 3 * pair, 21 + 2 * pair)
    a, b, c, length = inputs
    parallel_mm = Fraction(length * c, a + b + c)
    answer = parallel_mm if extension else parallel_mm * (a + b) / 1000
    question = (
        "What is the extension of the parallel section in mm?" if extension else
        "What is the applied force in newtons?"
    )
    prompt = (
        f"Two ideal springs of stiffness {a} N/m and {b} N/m in parallel are connected in series to a "
        f"{c} N/m spring. All three springs are initially unstretched. "
        f"At static equilibrium the whole assembly has stretched {length} mm. "
        f"{question} Give the exact number."
    )
    given = f"a, b, c, mm = {a}, {b}, {c}, {length}"
    draft = f"""{given}
from fractions import Fraction
parallel = Fraction(a * b, a + b)
x = mm * c / (parallel + c)
assert (a + b) * x == c * (mm - x)
print({'x' if extension else 'parallel * x / 1000'})"""
    code = f"""from fractions import Fraction
{given}
force = Fraction(mm, 1000) / (Fraction(1, a + b) + Fraction(1, c))
parallel_mm = 1000 * force / (a + b)
assert c * (mm - parallel_mm) == 1000 * force
print({'parallel_mm' if extension else 'force'})"""
    return _Problem(prompt, answer, code, inputs, draft, pair)


def _microstates(pair: int, probability: int) -> _Problem:
    sites, excited = 9 + pair, 3 + pair // 3
    total = comb(sites - excited + 1, excited)
    answer = Fraction(excited, sites - excited + 1) if probability else total
    question = (
        "Under a uniform choice among allowed configurations, what is the probability that the first site "
        "is excited? Give a reduced fraction." if probability else "How many configurations are allowed?"
    )
    prompt = (
        f"A row of {sites} labeled sites has exactly {excited} excited sites. Each site is either in the "
        f"ground state or excited, and adjacent sites cannot both be excited. {question}"
    )
    given = f"n, k = {sites}, {excited}"
    draft = f"""{given}
from itertools import combinations
states = list(combinations(range(n), k))
assert all(b - a > 1 for row in states for a, b in zip(row, row[1:]))
print({'sum(0 in row for row in states) / len(states)' if probability else 'len(states)'})"""
    code = f"""from fractions import Fraction
from itertools import combinations
from math import comb
{given}
states = [p for p in combinations(range(n), k) if all(b - a > 1 for a, b in zip(p, p[1:]))]
assert len(states) == comb(n - k + 1, k)"""
    if probability:
        code += """
first = sum(0 in p for p in states)
assert first * (n - k + 1) == len(states) * k
print(Fraction(first, len(states)))"""
    else:
        code += "\nprint(len(states))"
    return _Problem(prompt, answer, code, (sites, excited), draft, pair)


def _walk_time(pair: int, left_steps: int) -> _Problem:
    end, start = 8 + pair, 2 + pair % 4
    answer = sum(range(start, end)) if left_steps else end**2 - start**2
    target = "number of left steps" if left_steps else "total number of steps"
    prompt = (
        f"A walker on the integers from 0 to {end} starts at {start}. At the left endpoint it always steps "
        "one unit right. At any interior site it independently takes a unit step left or right with equal "
        f"probability. It stops on reaching the right endpoint. What is the expected {target}?"
    )
    given = f"end, start = {end}, {start}"
    draft = f"""{given}
steps = [i * (end - i) for i in range(end + 1)]
assert steps[0] == 1 + steps[1]
print({'(steps[start] - end + start) / 2' if left_steps else 'steps[start]'})"""
    formula = "(end - i) * (end + i - 1) // 2" if left_steps else "(end - i) * (end + i)"
    code = f"""{given}
expected = [{formula} for i in range(end + 1)]
assert expected[end] == 0 and expected[0] == expected[1] + {0 if left_steps else 1}
assert all(2 * expected[i] == {1 if left_steps else 2} + expected[i-1] + expected[i+1] for i in range(1, end))
print(expected[start])"""
    return _Problem(prompt, answer, code, (0, end, start), draft, pair)


_FAMILIES = {
    "inspection": _inspection, "tank": _tank, "recorder": _recorder,
    "springs": _springs, "microstates": _microstates, "walk_time": _walk_time,
}


def _examples():
    for pair in range(6):
        for index, (family, build) in enumerate(_FAMILIES.items()):
            track, topic, tier, _ = retry._FAMILIES[family]
            pair_id = f"{SOURCE}:{family}:{pair}"
            problems = build(pair, 0), build(pair, 1)
            if problems[0].answer == problems[1].answer or problems[0].inputs != problems[1].inputs:
                raise ValueError(f"invalid target pair {pair_id}")
            syntax_target = (pair + index) % 2
            other_error = _OTHER_ERRORS[(pair + 2 * index) % len(_OTHER_ERRORS)]
            for target, problem in enumerate(problems):
                verifier = "exact_integer" if problem.answer.denominator == 1 else "exact_fraction"
                task = {
                    "task_id": f"{pair_id}:{target}", "source_id": f"{family}:{pair}:{target}",
                    "pair_id": pair_id, "target_index": target, "source_dataset": SOURCE,
                    "source_kind": f"derived_{topic}", "source_date": SOURCE_DATE, "split": "train",
                    "rl_track": track, "template_id": f"{track}.{topic}.{family}", "difficulty_tier": tier,
                    "verifier_type": "math", "verifier_payload": {verifier: True},
                    "prompt": problem.prompt, "ground_truth": str(problem.answer),
                }
                error = "SyntaxError" if target == syntax_target else other_error
                yield f"sft_{topic}", _KIND, task, problem, error


def _check_sources(release, base, examples):
    tasks = [task for _, _, task, _, _ in examples]
    ids = {task["task_id"] for task in tasks}
    prompts = {task["prompt"] for task in tasks}
    if len(tasks) != len(ids) or len(tasks) != len(prompts):
        raise ValueError("duplicate program repair problem")
    sample_ids = {f"{_KIND}:{task_id}" for task_id in ids}
    for rows in base.pools.values():
        for row in rows:
            if row.get("source") == SOURCE or row.get("instance") in ids or row.get("sample_id") in sample_ids:
                raise ValueError("program repair demonstrations are already present")
    pending = {(task["template_id"], task["source_kind"]) for task in tasks}
    for name in TIER_FILES.values():
        with (release / "train" / name).open() as stream:
            for row in map(json.loads, stream):
                if row["task_id"] in ids or row["prompt"] in prompts:
                    raise ValueError("program repair overlaps a training problem")
                if row["split"] == "train":
                    pending.discard((row["template_id"], row.get("source_kind")))
    if pending:
        raise ValueError(f"missing Python practice templates: {sorted(pending)}")


def write_program_repair_demos(release: Path, base: TargetedReplay, tokenizer, write) -> None:
    examples = list(_examples())
    _check_sources(release, base, examples)
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("program repairs require the training sandbox")
        for pool, kind, task, problem, error in examples:
            ids, metadata = retry._example(kind, task, problem, error, tokenizer, resources)
            write(
                pool, SOURCE, f"{kind}:{task['task_id']}", ids, instance=task["task_id"],
                pair_id=task["pair_id"], target_index=task["target_index"],
                template_id=task["template_id"], track=task["rl_track"], difficulty_tier=task["difficulty_tier"],
                source_date=SOURCE_DATE, generated_on=SOURCE_DATE, source_kind=task["source_kind"],
                authoring=PROGRAMMATIC_TEMPLATE, tool_checked=True, recovery_kind=kind, **metadata,
            )

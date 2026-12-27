# SPDX-License-Identifier: Apache-2.0

"""Replay-only paired problems that test both correct and incorrect numerical drafts."""

from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
import json
from math import comb
from pathlib import Path

from src.rl_v3.envs import (
    EpisodeEnvSession, SharedRLToolResources, build_track_prompt_ids, render_user_prompt_for_task,
    system_prompt_for_task,
)
from src.rl_v3.objectives import score_rl_v3_episode
from src.rl_v3.rollout import task_turn_tokens
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE, REPLAY_LIMIT, TargetedReplay
from src.rl_v3.tasks import TIER_FILES
from src.sft_loss_mask import IM_END, encode_assistant_only_episode
from tools import verified_rl_python_retry as retry
from tools.phase2b_sources import format_tool_call_block
from tools.verified_rl_checked_calc import _run as _run_exact


SOURCE = "atsa/model-check-20261227"
SOURCE_DATE = "2026-12-27"
_CHECK_PAIRS = 4
_CONFIRM_PAIRS = 2


@dataclass(frozen=True)
class _Problem:
    prompt: str
    answer: int | Fraction
    code: str
    inputs: tuple[int, ...]
    draft: str
    pair: int
    model_error: str | None
    check: str
    constraint: str

    def diagnostic(self, previous: Fraction) -> str:
        # Each call runs in a fresh interpreter. Test the actual observation.
        return (
            f"from fractions import Fraction\ncandidate = Fraction('{previous}')\n"
            f"{self.check}\nprint({self.constraint!r}, consistent)"
        )


def _inspection(pair: int, two_flagged: int, confirm: bool) -> _Problem:
    clear, flagged = ((6, 3), (7, 4), (8, 5), (9, 6), (7, 5), (9, 4))[pair]
    target = 1 + two_flagged
    eligible = comb(clear + flagged, 3) - comb(clear, 3)
    answer = Fraction(comb(flagged, target) * comb(clear, 3 - target), eligible)
    prompt = (
        f"An inspector samples three distinct devices uniformly without replacement from {clear} unflagged "
        f"and {flagged} flagged devices. Given that at least one sampled device is flagged, what is the "
        f"probability of exactly {'two flagged devices' if two_flagged else 'one flagged device'} in the sample? "
        "Give a reduced fraction."
    )
    given = f"clear, flagged, target = {clear}, {flagged}, {target}"
    denominator = "comb(clear + flagged, 3)"
    if confirm:
        denominator += " - comb(clear, 3)"
    draft = f"""from fractions import Fraction
from math import comb
{given}
hits = comb(flagged, target) * comb(clear, 3 - target)
print(Fraction(hits, {denominator}))"""
    check = f"""from math import perm
{given}
eligible_orders = perm(clear + flagged, 3) - perm(clear, 3)
# For one flag choose its position. For two flags choose the unflagged position.
target_orders = 3 * perm(flagged, target) * perm(clear, 3 - target)
implied_orders = candidate * eligible_orders
implied_hits = implied_orders / 6  # Each distinct triple has six orders.
consistent = (0 <= candidate <= 1 and implied_hits.denominator == 1
              and implied_orders == target_orders)"""
    code = f"""from fractions import Fraction
from itertools import combinations
from math import comb
{given}
assert clear >= 3 and 1 <= target <= min(3, flagged)
# Count unordered samples by their number of flags.
ways = [comb(flagged, k) * comb(clear, 3-k) for k in range(4)]
probability = Fraction(ways[target], sum(ways[1:]))
# Enumerate labeled triples, retaining only those satisfying the condition.
flags = [0] * clear + [1] * flagged
counts = [sum(triple) for triple in combinations(flags, 3) if any(triple)]
assert 0 <= probability <= 1 and probability == Fraction(counts.count(target), len(counts))
print(probability)"""
    error = None if confirm else "unconditional_denominator"
    return _Problem(prompt, answer, code, (clear, flagged), draft, pair, error,
                    check, f"Eligible ordered triples with exactly {target} flagged match:")


def _tank(pair: int, concentration: int, confirm: bool) -> _Problem:
    inputs = (
        (560, 7, 130, 170), (600, 8, 165, 185), (640, 9, 200, 200),
        (680, 10, 235, 215), (600, 9, 130, 200), (640, 8, 235, 170),
    )[pair]
    initial, salt, water, draw = inputs
    mixed = initial + water
    left = salt - Fraction(salt * draw, mixed)
    answer = 1000 * left / mixed if concentration else left
    question = (
        "What is the final salt concentration in mg/mL?" if concentration else
        "How many grams of salt remain in the tank?"
    )
    prompt = (
        f"A tank holds {initial} mL of solution containing {salt} g of salt. Add {water} mL of pure water "
        f"and mix thoroughly. Remove {draw} mL of the mixture, replace it with the same volume of pure "
        f"water and mix again. Volumes add. {question} Give the exact value."
    )
    given = f"initial_ml, salt_g, added_ml, draw_ml = {initial}, {salt}, {water}, {draw}"
    output = "1000 * left_g / mixed_ml" if concentration else "left_g"
    draft = f"""from fractions import Fraction
{given}
mixed_ml = initial_ml + added_ml
left_g = salt_g - Fraction(salt_g * draw_ml, {'mixed_ml' if confirm else 'initial_ml'})
print({output})"""
    check = f"""{given}
mixed_ml = initial_ml + added_ml
left_g = {'candidate * mixed_ml / 1000' if concentration else 'candidate'}
assert 0 < left_g < salt_g
removed_g = salt_g - left_g
consistent = removed_g / draw_ml == Fraction(salt_g, mixed_ml)"""
    code = f"""from fractions import Fraction
{given}
mixed_ml = initial_ml + added_ml
assert initial_ml > 0 and added_ml > 0 and 0 < draw_ml < mixed_ml
# The fraction of salt retained equals the fraction of mixed liquid retained.
left_g = salt_g * Fraction(mixed_ml - draw_ml, mixed_ml)
answer = {output}
# Track the salt in each 1 mL portion in mg, then replace the drawn portions.
portions = [Fraction(1000 * salt_g, mixed_ml)] * mixed_ml
removed_mg = sum(portions[:draw_ml])
portions[:draw_ml] = [0] * draw_ml
assert sum(portions) + removed_mg == 1000 * salt_g
assert answer == sum(portions) / {'len(portions)' if concentration else '1000'}
print(answer)"""
    return _Problem(prompt, answer, code, inputs, draft, pair, None if confirm else "undiluted_draw",
                    check, "Draw concentration equals the mixed concentration in g/mL:")


def _recorder(pair: int, short: int, confirm: bool) -> _Problem:
    last, threshold = ((7, 2), (9, 3), (11, 4), (13, 5), (9, 4), (11, 3))[pair]
    gaps = [stop - start for start in range(last) for stop in range(start + 1, last + 1)]
    answer = sum(gap < threshold for gap in gaps) if short else sum(gap >= threshold for gap in gaps)
    prompt = (
        f"A recorder takes integer start and stop marks with 0 <= start < stop <= {last}. "
        f"A clip lasts stop - start seconds. A long clip lasts at least {threshold} seconds. "
        f"All other clips are short. How many distinct (start, stop) pairs make a {'short' if short else 'long'} clip?"
    )
    given = f"last, threshold = {last}, {threshold}"
    comparison = "<" if short else ">="
    if not confirm:
        comparison = "<=" if short else ">"
    draft = f"""{given}
count = 0
for start in range(last):
    for stop in range(start + 1, last + 1):
        if stop - start {comparison} threshold:
            count += 1
print(count)"""
    check = f"""{given}
assert candidate.denominator == 1 and 0 <= candidate <= last * (last + 1) // 2
durations = {'range(1, threshold)' if short else 'range(threshold, last + 1)'}
by_duration = sum(last + 1 - seconds for seconds in durations)
consistent = candidate == by_duration"""
    code = f"""from math import comb
{given}
assert 1 <= threshold <= last
# Lower the stop by threshold - 1. Each subset of two marks now gives one long clip.
long_count = comb(last - threshold + 2, 2)
answer = {'comb(last + 1, 2) - long_count' if short else 'long_count'}
# Check every legal pair, including both endpoint marks.
durations = [stop - start for stop in range(1, last + 1) for start in range(stop)]
assert durations.count(threshold) == last + 1 - threshold
assert answer == sum(seconds {'<' if short else '>='} threshold for seconds in durations)
print(answer)"""
    return _Problem(prompt, answer, code, (last, threshold), draft, pair, None if confirm else "threshold_equality",
                    check, "Count agrees with assigning equality to long clips:")


def _springs(pair: int, force_b: int, confirm: bool) -> _Problem:
    inputs = ((2, 130, 8), (3, 145, 11), (4, 160, 14), (5, 175, 17), (3, 130, 14), (4, 175, 11))[pair]
    a, b, load = inputs
    extension_m = Fraction(load, 100 * a + b)
    answer = extension_m * (b if force_b else 1000)
    question = "What force in N does B carry?" if force_b else "What is their common extension in mm?"
    prompt = (
        f"Ideal linear springs A ({a} N/cm) and B ({b} N/m) are initially relaxed and mounted in parallel "
        f"between rigid plates. A total tensile load of {load} N is applied at static equilibrium. "
        f"{question} Give the exact value."
    )
    given = f"a_n_cm, b_n_m, load_n = {a}, {b}, {load}"
    output = "b_n_m * extension_m" if force_b else "1000 * extension_m"
    draft = f"""from fractions import Fraction
{given}
extension_m = Fraction(load_n, {'100 * ' if confirm else ''}a_n_cm + b_n_m)
print({output})"""
    check = f"""{given}
extension_cm = {'100 * candidate / b_n_m' if force_b else 'candidate / 10'}
assert extension_cm > 0
consistent = a_n_cm * extension_cm + b_n_m * extension_cm / 100 == load_n"""
    code = f"""from fractions import Fraction
{given}
assert min(a_n_cm, b_n_m, load_n) > 0
# Force balance in SI units.
a_n_m = 100 * a_n_cm
extension_m = Fraction(load_n, a_n_m + b_n_m)
answer = {output}
# Locate the vertex of the quadratic potential from three energies in joules.
def energy(cm):
    meters = Fraction(cm, 100)
    return Fraction(a_n_cm * cm**2, 200) + b_n_m * meters**2 / 2 - load_n * meters
e0, e1, e2 = map(energy, (0, 1, 2))
curvature = e0 - 2*e1 + e2
assert curvature > 0
minimum_cm = 1 + (e0 - e2) / (2 * curvature)
assert answer == {'load_n - a_n_cm * minimum_cm' if force_b else '10 * minimum_cm'}
print(answer)"""
    return _Problem(prompt, answer, code, inputs, draft, pair, None if confirm else "mixed_stiffness_units",
                    check, "Sum of spring forces in N equals the applied load:")


def _microstates(pair: int, probability: int, confirm: bool) -> _Problem:
    sites, excited = ((8, 2), (9, 2), (10, 3), (11, 3), (9, 3), (10, 2))[pair]
    total = comb(sites - excited, excited) + comb(sites - excited - 1, excited - 1)
    answer = Fraction(excited, sites) if probability else total
    question = (
        "Under uniform sampling from allowed configurations, what is the probability that site 0 is "
        "excited? Give a reduced fraction." if probability else "How many configurations are allowed?"
    )
    prompt = (
        f"A ring has {sites} labeled sites numbered 0 through {sites - 1}. Each is either excited or in "
        f"its ground state. Exactly {excited} are excited. No neighboring sites may both be excited, "
        f"including the last and first sites. {question}"
    )
    given = f"sites, excited = {sites}, {excited}"
    # A linear arrangement counts both endpoints as excited in some cases.
    # Subtract precisely those cases to impose the last-to-first edge.
    exclusion = "excluded = comb(sites - excited - 1, excited - 2) if excited >= 2 else 0\n" if confirm else ""
    subtract = " - excluded" if confirm else ""
    numerator = f"comb(sites - excited, excited - 1){subtract}"
    output = f"Fraction({numerator}, total)" if probability else "total"
    draft = f"""from fractions import Fraction
from math import comb
{given}
{exclusion}total = comb(sites - excited + 1, excited){subtract}
print({output})"""
    bound = (
        "0 <= candidate <= 1" if probability else
        "candidate.denominator == 1 and 0 < candidate <= comb(sites, excited)"
    )
    check = f"""from math import comb
{given}
assert {bound}
# Split on site 0. If excited, both neighbors must be in the ground state.
off = comb(sites - excited, excited)
on = comb(sites - excited - 1, excited - 1)
consistent = {'candidate * (off + on) == on' if probability else 'candidate == off + on'}"""
    code = f"""from fractions import Fraction
from itertools import combinations
from math import comb
{given}
assert 1 <= excited <= sites // 2
# Anchor one excitation and distribute positive gaps of ground sites around the ring.
anchored = comb(sites - excited - 1, excited - 1)
total, remainder = divmod(sites * anchored, excited)
assert remainder == 0
answer = {'Fraction(anchored, total)' if probability else 'total'}
# Independently inspect circular neighbors for every labeled subset.
states = [row for row in combinations(range(sites), excited)
          if all((i + 1) % sites not in row for i in row)]
assert sum(0 in row for row in states) == anchored
assert answer == {'Fraction(sum(0 in row for row in states), len(states))' if probability else 'len(states)'}
print(answer)"""
    return _Problem(prompt, answer, code, (sites, excited), draft, pair, None if confirm else "missing_wraparound",
                    check, "Consistent with both neighbors of site 0:")


def _walk_time(pair: int, elapsed: int, confirm: bool) -> _Problem:
    inputs = (
        (9, 2, 4, 1, 3), (10, 3, 5, 2, 4), (11, 2, 6, 1, 5),
        (12, 3, 4, 2, 6), (10, 2, 4, 2, 5), (11, 3, 6, 1, 4),
    )[pair]
    end, start, mark, step, delay = inputs
    visits = Fraction(2 * start * (end - mark), end)
    answer = step * start * (end - start) + delay * visits if elapsed else visits
    target = "elapsed time in seconds" if elapsed else "number of departures from the delay site"
    prompt = (
        f"A walker starts at {start} on the integer interval [0,{end}] and stops on reaching either end. "
        f"Each step independently goes one unit left or right with equal probability and takes {step} s. "
        f"Before every departure from site {mark}, the walker waits an extra {delay} s. "
        f"What is the exact expected {target} before stopping?"
    )
    given = f"end, start, mark, step_s, delay_s = {end}, {start}, {mark}, {step}, {delay}"
    draft = f"""from fractions import Fraction
{given}
moves = start * (end - start)
visits = {'Fraction(2 * start * (end - mark), end)' if confirm else 'Fraction(moves, end - 1)'}
print({'step_s * moves + delay_s * visits' if elapsed else 'visits'})"""
    check = f"""{given}
moves = start * (end - start)
visits = {'(candidate - step_s * moves) / delay_s' if elapsed else 'candidate'}
assert 0 <= visits <= moves
reach = Fraction(start, mark)
escape_per_visit = (Fraction(1, mark) + Fraction(1, end - mark)) / 2
consistent = visits * escape_per_visit == reach"""
    target_expr = (
        "step_s * sum(departures(i) for i in range(1, end)) + delay_s * departures(mark)" if elapsed else
        "departures(mark)"
    )
    code = f"""from fractions import Fraction
{given}
assert 0 < start < mark < end and min(step_s, delay_s) > 0
# Expected departures at i equal the chance of reaching i times the mean visits from i.
def departures(i):
    reach = Fraction(start, i) if start <= i else Fraction(end - start, end - i)
    escape = (Fraction(1, i) + Fraction(1, end - i)) / 2
    return reach / escape
answer = {target_expr}
# Solve the first-step equations from a trial initial slope, fixing both endpoints at zero.
def path(slope):
    values = [0, slope]
    for i in range(1, end):
        cost = {'step_s + delay_s * (i == mark)' if elapsed else 'int(i == mark)'}
        values.append(2 * (values[i] - cost) - values[i-1])
    return values
offset = path(0)[end]
values = path(Fraction(-offset, end))
assert values[0] == values[end] == 0 and answer == values[start]
print(answer)"""
    return _Problem(prompt, answer, code, inputs, draft, pair, None if confirm else "uniform_occupancy",
                    check, "Last departure probability matches the chance of reaching the marked site:")


_FAMILIES = {
    "inspection": _inspection, "tank": _tank, "recorder": _recorder,
    "springs": _springs, "microstates": _microstates, "walk_time": _walk_time,
}


def _examples():
    # Recombine values from the same input ranges. Both branches use the same
    # question wording, diagnostic and independent verification methods.
    for pair in range(_CHECK_PAIRS + _CONFIRM_PAIRS):
        confirm = pair >= _CHECK_PAIRS
        kind = "model_confirm" if confirm else "model_check"
        for family, build in _FAMILIES.items():
            track, topic, tier, _ = retry._FAMILIES[family]
            pair_id = f"{SOURCE}:{family}:{pair}"
            problems = build(pair, 0, confirm), build(pair, 1, confirm)
            if problems[0].answer == problems[1].answer or problems[0].inputs != problems[1].inputs:
                raise ValueError(f"invalid model check pair {pair_id}")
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
                if problem.model_error:
                    task["model_error"] = problem.model_error
                yield f"sft_{topic}", kind, task, problem, None


def _check_sources(release: Path, base: TargetedReplay, examples) -> None:
    tasks = [task for _, _, task, _, _ in examples]
    ids = {task["task_id"] for task in tasks}
    prompts = {task["prompt"] for task in tasks}
    if len(tasks) != len(ids) or len(tasks) != len(prompts):
        raise ValueError("duplicate model check problem")
    sample_ids = {f"{kind}:{task['task_id']}" for _, kind, task, _, _ in examples}
    for rows in base.pools.values():
        for row in rows:
            if row.get("source") == SOURCE or row.get("instance") in ids or row.get("sample_id") in sample_ids:
                raise ValueError("model check demonstrations are already present")
    pending = {(task["template_id"], task["source_kind"]) for task in tasks}
    for name in TIER_FILES.values():
        with (release / "train" / name).open() as stream:
            for row in map(json.loads, stream):
                if row["task_id"] in ids or row["prompt"] in prompts:
                    raise ValueError("model check overlaps a training problem")
                if row["split"] == "train":
                    pending.discard((row["template_id"], row.get("source_kind")))
    if pending:
        raise ValueError(f"missing model check templates: {sorted(pending)}")


def _example(task, problem, tokenizer, resources):
    limit = task_turn_tokens(task, REPLAY_LIMIT)
    confirm = problem.model_error is None
    messages = [
        {"role": "system", "content": system_prompt_for_task(task)},
        {"role": "user", "content": render_user_prompt_for_task(task)},
    ]
    with closing(EpisodeEnvSession(task, resources)) as session:
        previous, initial = _run_exact(session, tokenizer, messages, problem.draft, limit, supervise=confirm)
        diagnostic = problem.diagnostic(Fraction(previous))
        action = format_tool_call_block("run_python", {"code": diagnostic})
        check_ids = tokenizer.encode(action, add_special_tokens=False)
        if len(check_ids) + 1 > limit:
            raise ValueError("overlong model diagnostic")
        result = session.step_turn(action, check_ids, is_final_allowed_turn=False)
        if (result.done or not result.is_tool_call or result.had_error
                or result.rollout_observation != f"{problem.constraint} {confirm}"):
            raise ValueError(f"unexpected model diagnostic for {task['task_id']}")
        messages.append({"role": "assistant", "content": action})
        messages.append({"role": "tool", "content": result.rollout_observation})
        value, solved = _run_exact(session, tokenizer, messages, problem.code, limit, supervise=True)
        final = rf"\boxed{{{value}}}"
        submitted = tokenizer.encode(final, add_special_tokens=False)
        session.step_turn(final, submitted, is_final_allowed_turn=True)
        if session.protocol_errors or not session.python_answer_match or score_rl_v3_episode(task, session) != 1.0:
            raise ValueError(f"invalid model check submission for {task['task_id']}")
        messages.append({"role": "assistant", "content": final})

    episode = encode_assistant_only_episode(tokenizer, messages, max_tokens=REPLAY_LIMIT)
    ids, targets = episode.input_ids, episode.supervised_ranges
    prompt = build_track_prompt_ids(tokenizer, task)
    end = tokenizer.convert_tokens_to_ids(IM_END)
    lo, hi = len(prompt), len(prompt) + len(initial)
    if ids[:lo] != tuple(prompt) or ids[lo:hi] != tuple(initial) or ids[hi] != end:
        raise ValueError("model check prompt or draft mismatch")
    metadata = dict(direct_answer=False, supervised_ranges=targets, turn_limit=limit)
    actions = [check_ids, solved, submitted]
    if confirm:
        actions.insert(0, initial)
    else:
        if any(episode.target_mask[:hi + 1]):
            raise ValueError("supervised modeling error")
        metadata.update(model_error=problem.model_error, failure_origin="wrong_model",
                        failure_ranges=[(lo, hi)], failure_tokens=[hi - lo])
    for (start, stop), action_ids in zip(targets, actions, strict=True):
        if stop - start > limit or ids[start:stop] != (*action_ids, end):
            raise ValueError("incomplete or overlong model check supervision")
    return ids, metadata


def write_model_check_demos(release: Path, base: TargetedReplay, tokenizer, write) -> None:
    examples = list(_examples())
    _check_sources(release, base, examples)
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("model checks require the training sandbox")
        for pool, kind, task, problem, _ in examples:
            ids, metadata = _example(task, problem, tokenizer, resources)
            write(
                pool, SOURCE, f"{kind}:{task['task_id']}", ids, instance=task["task_id"],
                pair_id=task["pair_id"], target_index=task["target_index"],
                template_id=task["template_id"], track=task["rl_track"], difficulty_tier=task["difficulty_tier"],
                source_date=SOURCE_DATE, generated_on=SOURCE_DATE, source_kind=task["source_kind"],
                authoring=PROGRAMMATIC_TEMPLATE, tool_checked=True, recovery_kind=kind, **metadata,
            )

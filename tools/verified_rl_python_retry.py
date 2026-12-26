# SPDX-License-Identifier: Apache-2.0

"""Short paired calculations and recoveries from real Python exceptions."""

from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
import json
from math import comb, gcd
from pathlib import Path
import re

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
from tools.phase2b_sources import format_tool_call_block
from tools.verified_rl_checked_calc import _run as _run_exact


SOURCE = "atsa/python-retry-20261226"
SOURCE_DATE = "2026-12-26"
_KINDS = ("python_short", "python_retry", "python_short_cpt")
_ERRORS = ("NameError", "SyntaxError", "AssertionError", "TypeError")


@dataclass(frozen=True)
class _Problem:
    prompt: str
    answer: int | Fraction
    code: str
    # A plausible modeling mistake that the correct program's own check catches.
    mistake: tuple[str, str]

    def failed_code(self, error_type: str) -> str:
        if error_type == "NameError":
            # Omit an import or the initial assignment. No state survives a tool call.
            return self.code.partition("\n")[2]
        if error_type == "SyntaxError":
            return self.code.removesuffix(")")
        if error_type == "AssertionError":
            return self.code.replace(*self.mistake, 1)
        if error_type == "TypeError":
            # The first input was copied as text instead of parsed as an integer.
            return re.sub(r"^([\w, ]+ = )(\d+)", r"\1'\2'", self.code, count=1, flags=re.MULTILINE)
        raise ValueError(f"unsupported Python recovery: {error_type}")


def _inspection(index: int, transform: int) -> _Problem:
    factor = 2 + index // 4
    east, west = factor * (2 + index % 5), factor * (7 + 2 * (index % 4))
    common = gcd(east, west)
    numerator, denominator = east // common, (east + west) // common
    question = (
        "Write the probability as a/b in lowest terms. What is a + b?" if transform else
        "What is the probability as a fraction in lowest terms?"
    )
    prompt = (
        f"A survey flags {east} images from the east camera and {west} from the west camera. "
        f"Another {53 + index} images are unflagged. One flagged image is chosen uniformly. "
        f"Consider the event that it came from the east camera. {question}"
    )
    code = f"""from fractions import Fraction
east, west = {east}, {west}
flagged = east + west
p = Fraction(east, flagged)
assert p * flagged == east
print({'p.numerator + p.denominator' if transform else 'p'})"""
    answer = numerator + denominator if transform else Fraction(numerator, denominator)
    return _Problem(prompt, answer, code, ("Fraction(east, flagged)", "Fraction(west, flagged)"))


def _tank(index: int, remaining: int) -> _Problem:
    divisor, sheets = 3 + index % 3, 4 + index % 5
    flush, refill = 75 + 5 * index, 50 + 10 * (index % 4)
    start = divisor * flush
    left = (divisor - 1) * flush + refill - 11 * sheets
    question = (
        "How many liters remain? Give the exact numerical value." if remaining else
        "How many milliliters did flushing and printing use in total?"
    )
    prompt = (
        f"A printer starts with {start} mL of ink. Flushing consumes 1/{divisor} of that ink. "
        f"After a refill of {refill} mL, it prints {sheets} sheets using 11 mL each. {question}"
    )
    code = f"""from fractions import Fraction
start, divisor, refill, sheets = {start}, {divisor}, {refill}, {sheets}
assert start > 0 and divisor > 0
used = Fraction(start, divisor) + 11 * sheets
left = start + refill - used
assert (left + 11 * sheets - refill) * divisor == start * (divisor - 1)
print({'left / 1000' if remaining else 'used'})"""
    answer = Fraction(left, 1000) if remaining else start + refill - left
    return _Problem(prompt, answer, code, ("start + refill - used", "start - used"))


def _recorder(index: int, rejected: int) -> _Problem:
    channels, frames = 4 + index % 4, 7 + index // 4
    cap = 2 * (channels + 1)
    count = sum(min(frames, cap // (x + 1)) for x in range(1, channels + 1))
    question = "exceed the budget" if rejected else "fit the budget, including equality"
    prompt = (
        "A logger writes y frames of x data bytes and one header byte each. Integer settings satisfy "
        f"1 <= x <= {channels} and 1 <= y <= {frames}. With a budget of {cap} bytes, "
        f"how many ordered settings (x,y) {question}?"
    )
    code = f"""channels, frames, cap = {channels}, {frames}, {cap}
fits = 0
for x in range(1, channels + 1):
    for y in range(1, frames + 1):
        if (x + 1) * y <= cap:
            fits += 1
assert fits == sum(min(channels, cap // y - 1) for y in range(1, frames + 1))
print({'channels * frames - fits' if rejected else 'fits'})"""
    answer = channels * frames - count if rejected else count
    return _Problem(prompt, answer, code, ("<= cap", "< cap"))


def _springs(index: int, extension: int) -> _Problem:
    first, second, force = 15 + 3 * index, 62 + 5 * (index % 6), 2 + index % 4
    stiffness = Fraction(first * second, first + second)
    question = (
        "Find their total extension in centimeters." if extension else
        "Find the equivalent spring constant in N/m."
    )
    prompt = (
        f"Two ideal linear springs of stiffness {first} N/m and {second} N/m are connected in series. "
        f"A static tensile force of {force} N acts through the pair. {question} Give the exact number."
    )
    code = f"""from fractions import Fraction
k1, k2, force = {first}, {second}, {force}
assert k1 > 0 and k2 > 0
compliance = Fraction(1, k1) + Fraction(1, k2)
stiffness = 1 / compliance
assert stiffness * (k1 + k2) == k1 * k2
print({'100 * force * compliance' if extension else 'stiffness'})"""
    answer = 100 * force / stiffness if extension else stiffness
    return _Problem(prompt, answer, code, ("1 / compliance", "k1 + k2"))


def _microstates(index: int, probability: int) -> _Problem:
    sites, excited, target = 4 + index % 3, 2 + index // 6, 1 + (index // 3) % 2
    ways = comb(sites, target) * excited**target
    sites_word = "site" if target == 1 else "sites"
    if probability:
        question = f"What is the probability of exactly {target} excited {sites_word}? Give a reduced fraction."
    else:
        question = f"How many joint states have exactly {target} excited {sites_word}?"
    prompt = (
        f"At each of {sites} labeled sites one of its states is chosen uniformly and independently. "
        f"Each site has one ground state and {excited} distinct excited states. {question}"
    )
    code = f"""from itertools import product
from fractions import Fraction
sites, excited, target = {sites}, {excited}, {target}
levels = [0] + [1] * excited
counts = [0] * (sites + 1)
for state in product(levels, repeat=sites):
    counts[sum(state)] += 1
total = (excited + 1)**sites
assert sum(counts) == total and counts[0] == 1
print({'Fraction(counts[target], total)' if probability else 'counts[target]'})"""
    answer = Fraction(ways, (excited + 1)**sites) if probability else ways
    return _Problem(prompt, answer, code, ("[0] + [1] * excited", "[0, 1]"))


def _walk_time(index: int, seconds: int) -> _Problem:
    end, start = 4 + index % 6, 1 + index // 6
    scale, interval = 3 + index % 5, 15 + 5 * (index % 4)
    moves = start * (end - start)
    ticks = moves / Fraction(2, scale)
    question = "elapsed time in seconds" if seconds else "number of ticks including stays"
    prompt = (
        f"A particle starts at site {start} on the integer interval [0,{end}]. Each independent tick "
        f"takes {interval} ms. It moves one site left with probability 1/{scale}, one right with "
        f"probability 1/{scale}, and otherwise stays. It stops upon first reaching either endpoint. "
        f"Find the exact expected {question} until it stops."
    )
    code = f"""from fractions import Fraction
n, start, scale, ms = {end}, {start}, {scale}, {interval}
ticks = [Fraction(i * (n - i) * scale, 2) for i in range(n + 1)]
assert ticks[0] == ticks[n] == 0
assert all(2 * ticks[i] - ticks[i-1] - ticks[i+1] == scale for i in range(1, n))
print({'ticks[start] * ms / 1000' if seconds else 'ticks[start]'})"""
    answer = ticks * interval / 1000 if seconds else ticks
    return _Problem(prompt, answer, code, ("Fraction(i * (n - i) * scale, 2)", "i * (n - i)"))


# Template IDs link each new scenario to a related practice bucket. Instances
# belong only to this replay source, so no RL-only problem becomes a demonstration.
_FAMILIES = {
    "inspection": ("math_tir", "quantitative", 2, _inspection),
    "tank": ("math_tir", "quantitative", 2, _tank),
    "recorder": ("math_tir", "quantitative", 3, _recorder),
    "springs": ("stem_logic_long", "science", 1, _springs),
    "microstates": ("stem_logic_long", "science", 1, _microstates),
    "walk_time": ("math_tir", "science", 2, _walk_time),
}


def _examples():
    for family, (track, topic, tier, build) in _FAMILIES.items():
        for pair in range(12):
            kind = _KINDS[pair // 4]
            pool = ("cpt_" if kind == "python_short_cpt" else "sft_") + topic
            problems = build(pair, 0), build(pair, 1)
            if problems[0].answer == problems[1].answer:
                raise ValueError(f"targets coincide for {family} pair {pair}")
            for variant, problem in enumerate(problems):
                source_id = f"{family}:{pair}:{variant}"
                verifier = "exact_integer" if problem.answer.denominator == 1 else "exact_fraction"
                task = {
                    "task_id": f"{SOURCE}:{source_id}", "source_id": source_id, "source_dataset": SOURCE,
                    "source_kind": f"derived_{topic}", "source_date": SOURCE_DATE, "split": "train",
                    "rl_track": track, "template_id": f"{track}.{topic}.{family}", "difficulty_tier": tier,
                    "verifier_type": "math", "verifier_payload": {verifier: True},
                    "prompt": problem.prompt, "ground_truth": str(problem.answer),
                }
                error_type = _ERRORS[(pair + variant) % len(_ERRORS)] if kind == "python_retry" else None
                yield pool, kind, task, problem, error_type


def _check_sources(release, base, examples):
    tasks = [task for _, _, task, _, _ in examples]
    ids = {task["task_id"] for task in tasks}
    prompts = {task["prompt"] for task in tasks}
    if len(tasks) != len(ids) or len(tasks) != len(prompts):
        raise ValueError("duplicate Python recovery problem")
    for rows in base.pools.values():
        if any(row.get("instance") in ids or row.get("sample_id") in ids or row.get("source") == SOURCE
               for row in rows):
            raise ValueError("Python recovery demonstrations are already present")
    pending = {(task["template_id"], task["source_kind"]) for task in tasks}
    for name in TIER_FILES.values():
        with (release / "train" / name).open() as stream:
            for row in map(json.loads, stream):
                if row["task_id"] in ids or row["prompt"] in prompts:
                    raise ValueError("Python recovery overlaps a training problem")
                if row["split"] == "train":
                    pending.discard((row["template_id"], row.get("source_kind")))
    if pending:
        raise ValueError(f"missing Python practice templates: {sorted(pending)}")


def _failed_turn(problem, error_type, session, tokenizer, messages, limit):
    action = format_tool_call_block("run_python", {"code": problem.failed_code(error_type)})
    ids = tokenizer.encode(action, add_special_tokens=False)
    if len(ids) + 1 > limit:
        raise ValueError("overlong failed Python action")
    result = session.step_turn(action, ids, is_final_allowed_turn=False)
    feedback = result.rollout_observation
    if (result.done or not result.is_tool_call or not result.had_error or not feedback
            or feedback.splitlines()[-1].partition(":")[0] != error_type):
        raise ValueError(f"expected {error_type} for {session.task['task_id']}: {feedback[-160:]}")
    # Keep the actual traceback, but reject errors originating in host libraries.
    if set(re.findall(r'File "([^"]+)"', feedback)) != {"/workspace/_turn_exec.py"}:
        raise ValueError(f"unexpected Python traceback for {session.task['task_id']}")
    messages.append({"role": "assistant", "content": action, "loss": False})
    messages.append({"role": "tool", "content": feedback})
    return ids


def _example(kind, task, problem, error_type, tokenizer, resources):
    limit = task_turn_tokens(task, REPLAY_LIMIT)
    messages = [
        {"role": "system", "content": system_prompt_for_task(task)},
        {"role": "user", "content": render_user_prompt_for_task(task)},
    ]
    with closing(EpisodeEnvSession(task, resources)) as session:
        if error_type:
            failed = _failed_turn(problem, error_type, session, tokenizer, messages, limit)
        value, _ = _run_exact(session, tokenizer, messages, problem.code, limit, supervise=True)
        final = rf"\boxed{{{value}}}"
        session.step_turn(final, tokenizer.encode(final, add_special_tokens=False), is_final_allowed_turn=True)
        if session.protocol_errors or not session.python_answer_match or score_rl_v3_episode(task, session) != 1.0:
            raise ValueError(f"invalid Python submission for {task['task_id']}")
        messages.append({"role": "assistant", "content": final})

    if kind == "python_short_cpt":
        text = f"{task['prompt']}\n\n```python\n{problem.code}\n```\n\nExact output\n{value}"
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) + 1 > REPLAY_LIMIT or tokenizer.eos_token_id in ids:
            raise ValueError("expected one complete Python calculation document")
        return ids + [tokenizer.eos_token_id], {}

    episode = encode_assistant_only_episode(tokenizer, messages, max_tokens=REPLAY_LIMIT)
    ids, targets = episode.input_ids, episode.supervised_ranges
    end = tokenizer.convert_tokens_to_ids(IM_END)
    prompt = build_track_prompt_ids(tokenizer, task)
    if (ids[:len(prompt)] != tuple(prompt) or len(targets) != 2
            or any(hi - lo > limit or ids[hi - 1] != end for lo, hi in targets)):
        raise ValueError("incomplete Python target or prompt mismatch")
    metadata = dict(direct_answer=False, supervised_ranges=targets, turn_limit=limit)
    if error_type:
        lo, hi = len(prompt), len(prompt) + len(failed)
        if ids[lo:hi] != tuple(failed) or ids[hi] != end or any(episode.target_mask[lo:hi + 1]):
            raise ValueError("Python failure or its closing marker received loss")
        metadata.update(failure_origin="python_exception", error_type=error_type,
                        failure_ranges=[(lo, hi)], failure_tokens=[hi - lo])
    return ids, metadata


def write_python_retry_demos(release: Path, base: TargetedReplay, tokenizer, write) -> None:
    """Run paired original tasks through the production tools before writing any targets."""
    examples = list(_examples())
    _check_sources(release, base, examples)
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("Python retry examples require the training sandbox")
        for pool, kind, task, problem, error_type in examples:
            ids, metadata = _example(kind, task, problem, error_type, tokenizer, resources)
            write(
                pool, SOURCE, f"{kind}:{task['task_id']}", ids, instance=task["task_id"],
                template_id=task["template_id"], track=task["rl_track"], difficulty_tier=task["difficulty_tier"],
                source_date=SOURCE_DATE, generated_on=SOURCE_DATE, source_kind=task["source_kind"],
                authoring=PROGRAMMATIC_TEMPLATE, tool_checked=True, recovery_kind=kind, **metadata,
            )

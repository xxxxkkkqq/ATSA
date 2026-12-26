# SPDX-License-Identifier: Apache-2.0

"""Generate exact checks and corrections of plausible but incorrect Python results."""

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path

from src.rl_v3.envs import (
    EpisodeEnvSession, SharedRLToolResources, build_track_prompt_ids, render_user_prompt_for_task,
    system_prompt_for_task,
)
from src.rl_v3.objectives import score_rl_v3_episode
from src.rl_v3.rollout import task_turn_tokens
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE, REPLAY_LIMIT, TargetedReplay, _transfer_template
from src.rl_v3.tasks import TIER_FILES, load_admitted_manifest
from src.sft_loss_mask import IM_END, encode_assistant_only_episode
from tools.phase2b_sources import format_tool_call_block
from tools.verified_rl_quantitative import validate_quantitative
from tools.verified_rl_science import validate_science


@dataclass(frozen=True)
class _Model:
    relation: str
    inputs: str
    mistake: str
    solve: str
    condition: str

    def program(self, previous: Fraction | None = None) -> str:
        # The second call runs in a new process. Check the actual returned number
        # against the problem's constraints, independently of the new answer.
        reject = "" if previous is None else f"assert not valid(Fraction('{previous}'))\n"
        return (
            f"from fractions import Fraction\n{self.inputs}\n# {self.relation}\n{self.solve}\n"
            f"def valid(value):\n    return {self.condition}\n{reject}assert valid(answer)\nprint(answer)"
        )


def _rail(bundle, length, pieces, gap):
    count = pieces - 2 if bundle else 1
    return _Model(
        "Adding one extra gap gives a gap for every finished piece. Reassemble the original rail in mm.",
        f"length, pieces, gap, count = {length}, {pieces}, {gap}, {count}",
        "Fraction(count * length, pieces)",
        "pitch = Fraction(length + gap, pieces)\nanswer = count * (pitch - gap)",
        "value * pieces / count + (pieces - 1) * gap == length",
    )


def _dryer(entire, power, idle, duration, pause):
    return _Model(
        "For session Wh, bill standby minutes at the lower power and divide watt-minutes by 60." if entire else
        "For active Wh, exclude standby minutes and divide watt-minutes by 60.",
        f"power, idle, total, pause = {power}, {idle}, {duration}, {pause}",
        "Fraction(power * total, 60)",
        f"standby = {'idle' if entire else '0'}\n"
        "answer = Fraction(power * total - (power - standby) * pause, 60)",
        "60 * value == power * (total - pause) + standby * pause",
    )


def _tank(withdrawn, start, added, p, q):
    return _Model(
        "Only the initial water goes through both drains. Reverse the second drain to check the refill.",
        f"start, refill, p, q = {start}, {added}, {p}, {q}\nafter_first = start - Fraction(start, p)",
        "start - after_first + after_first / q" if withdrawn else "after_first * (q - 1) / q",
        "left = start * Fraction((p-1)*(q-1), p*q) + refill * Fraction(q-1, q)\n"
        f"answer = {'start + refill - left' if withdrawn else 'left'}",
        f"({'start + refill - value' if withdrawn else 'value'}) * q / (q-1) == after_first + refill",
    )


def _recorder(strict, channels, bits, limit):
    return _Model(
        "Count possible channels for each bit depth. Check the boundary by enumerating every pair.",
        f"channels, bits, limit = {channels}, {bits}, {limit}",
        f"sum(min(bits, ({'limit' if strict else 'limit - 1'}) // x) for x in range(1, channels + 1))",
        f"cap = {'limit - 1' if strict else 'limit'}\n"
        "answer = sum(min(channels, cap // y) for y in range(1, bits + 1))",
        f"value == sum(x*y {'<' if strict else '<='} limit for x in range(1, channels+1) for y in range(1, bits+1))",
    )


def _inspection(origin, size, a, b):
    return _Model(
        "Condition on all reworked parts." if origin else "Condition on the full output of A.",
        f"size, bad_a, bad_b = {size}, {a}, {b}",
        f"Fraction(bad_a, {'size' if origin else 'bad_a + bad_b'})",
        "joint = Fraction(bad_a, 2 * size)\n"
        f"given = Fraction({'bad_a + bad_b' if origin else 'size'}, 2 * size)\nanswer = joint / given",
        f"value * ({'bad_a + bad_b' if origin else 'size'}) == bad_a",
    )


def _dilution(added, start, initial, target):
    return _Model(
        "Water dilutes the excess sugar. Check that the final mixture contains the original sugar mass.",
        f"start, initial, target = {start}, {initial}, {target}",
        "Fraction(start * (initial - target), 100)" if added else "start + Fraction(start * (initial - target), 100)",
        f"water = Fraction(start * (initial - target), target)\nanswer = {'water' if added else 'start + water'}",
        f"({'start + value' if added else 'value'}) * target == start * initial",
    )


def _springs(tier, *params):
    if tier == 1:
        mass, wall, link = params
        return _Model(
            "For opposite unit displacements the link stretches by two. Check the frequency by the force on one mass.",
            f"mass, wall, link = {mass}, {wall}, {link}",
            "Fraction(wall + link, mass)",
            "twice_energy = 2 * wall + link * 2**2\nanswer = Fraction(twice_energy, 2 * mass)",
            "value * mass == wall + 2 * link",
        )
    m1, m2, left, link, right = params
    return _Model(
        "Use the sum and squared gap of the eigenvalues of inverse mass times stiffness. Check their product by determinant.",
        f"m1, m2, left, link, right = {m1}, {m2}, {left}, {link}, {right}",
        "Fraction((left + link) * (right + link), m1 * m2)",
        """a = Fraction(left + link, m1)
d = Fraction(right + link, m2)
gap_squared = (a - d)**2 + Fraction(4 * link**2, m1 * m2)
answer = ((a + d)**2 - gap_squared) / 4""",
        "value * m1 * m2 == (left + link) * (right + link) - link**2",
    )


def _poisson(tier, *params):
    if tier == 2:
        n, index, load = params
        inputs = f"n, index, load, end = {n}, {index}, {load}, 0"
        wrong = "load * index * (n - index)"
        rhs = "[0] + [load] * (n - 1)"
    else:
        n, index, source, load, end = params
        inputs = f"n, index, source, load, end = {n}, {index}, {source}, {load}, {end}"
        wrong = "Fraction(index * end, n)"
        rhs = "[Fraction(load, n**2) if k == source else 0 for k in range(n)]"
    return _Model(
        "Add the piecewise linear response to each interior load to the boundary interpolant. Check every grid equation.",
        inputs, wrong,
        f"""rhs = {rhs}
def response(i, k):
    return Fraction(min(i, k) * (n - max(i, k)), n)
u = [Fraction(i * end, n) + sum(rhs[k] * response(i, k) for k in range(1, n)) for i in range(n+1)]
assert u[0] == 0 and u[n] == end
assert all(2*u[i] - u[i-1] - u[i+1] == rhs[i] for i in range(1, n))
answer = u[index]""",
        "2*value - u[index-1] - u[index+1] == rhs[index]",
    )


def _walk(tier, *params):
    if tier == 2:
        n, start, scale = params
        inputs = f"n, start, scale = {n}, {start}, {scale}\ndown = up = 1"
        wrong = "start * (n - start)"
        check = "2 * value == scale * start * (n - start)"
        relation = "Fit both absorbing endpoints by first-step conditioning. Count stays by allowing scale/2 ticks per move."
    else:
        n, start, down, up = params
        inputs = f"n, start, up, scale = {n}, {start}, {up}, {up + down}\ndown = scale - up"
        wrong = "Fraction((n - start) * scale, up - down)"
        check = "value * (up - down) == scale * (n * win - start)"
        relation = "Fit both endpoints by first-step conditioning. Expected net gain equals drift times expected plays."
    solve = """def trial(first):
    times = [0, Fraction(first)]
    for _ in range(1, n):
        step = (down * (times[-1] - times[-2]) - scale) / up
        times.append(times[-1] + step)
    return times
offset = trial(0)[n]
times = trial(-offset / (trial(1)[n] - offset))
assert times[0] == times[n] == 0
answer = times[start]"""
    if tier == 4:
        solve += "\nr = Fraction(down, up)\nwin = (1 - r**start) / (1 - r**n)"
    return _Model(relation, inputs, wrong, solve, check)


def _microstates(tier, *params):
    sites, energy, degeneracy = params[:3]
    inputs = f"from math import comb\nsites, energy, g = {sites}, {energy}, {degeneracy}"
    if tier == 1:
        mistake = "comb(sites, energy)"
        step = "count(n-1, e) + g * count(n-1, e-1)"
        check = "value == comb(sites, energy) * g**energy"
    else:
        inputs += f"\nhigh = {params[3]}"
        mistake = "comb(sites, energy) * g**energy"
        step = "count(n-1, e) + g * count(n-1, e-1) + count(n-1, e-high)"
        check = (
            "value == sum(comb(sites,k) * comb(sites-k, energy-high*k) * g**(energy-high*k) "
            "for k in range(energy//high + 1))"
        )
    return _Model(
        "Condition on the last labeled site and include each internal state. Check by counting site occupations.",
        inputs, mistake,
        f"""from functools import cache
@cache
def count(n, e):
    if n == 0 or e < 0:
        return int(e == 0)
    return {step}
answer = count(sites, energy)""",
        check,
    )


def _triangle(tier, *params):
    if tier == 2:
        a, b, side = params
        return _Model(
            "Scale to the unit triangle, including the area factor. Check the beta integral by expanding (1-y)^(a+1).",
            f"from math import comb, factorial\na, b, side = {a}, {b}, {side}",
            "Fraction(side**(a + b + 2), (a + 1) * (b + 1))",
            """scale = side**(a + b + 2)
answer = Fraction(scale * factorial(a) * factorial(b), factorial(a + b + 2))
integral = sum(Fraction((-1)**k * comb(a+1, k), b+k+1) for k in range(a+2))""",
            "value * (a + 1) == scale * integral",
        )
    a, b, c, width, height = params
    return _Model(
        "Use Dirichlet moments on the unit triangle. Add the variance to the squared mean and check the cross term.",
        f"p, q, r = {a}+1, {b}+1, {c}+1\nw, h = {width}, {height}\ntotal = p + q + r",
        "Fraction(w*p - h*q, total)**2",
        """mean = Fraction(w*p - h*q, total)
variance = (Fraction(w*w*p + h*h*q, total) - mean**2) / (total+1)
answer = mean**2 + variance""",
        "value * total * (total+1) == w*w*p*(p+1) + h*h*q*(q+1) - 2*w*h*p*q",
    )


_MODELS = {
    "rail": _rail, "dryer": _dryer, "tank": _tank, "recorder": _recorder, "inspection": _inspection,
    "dilution": _dilution, "springs": _springs, "poisson": _poisson, "walk_time": _walk,
    "microstates": _microstates, "triangle": _triangle,
}


def _select(release: Path, base: TargetedReplay):
    """Keep every instance in its original pool and reserve the RL-only practice population."""
    load_admitted_manifest(release)
    recent = {
        row["instance"] for rows in base.pools.values() for row in rows
        if row.get("recovery_kind") in ("exact_tool", "exact_check_cpt")
    }
    originals = {}
    for pool in ("sft_quantitative", "sft_science", "cpt_quantitative", "cpt_science"):
        for row in base.pools[pool]:
            if not _transfer_template(pool, row) or row["instance"] in recent:
                continue
            if row["instance"] in originals:
                raise ValueError("ambiguous calculation source")
            originals[row["instance"]] = pool, row

    cells = defaultdict(lambda: defaultdict(list))
    for name in TIER_FILES.values():
        with (release / "train" / name).open() as stream:
            for task in map(json.loads, stream):
                match = originals.pop(task["task_id"], None)
                if match is None:
                    continue
                pool, row = match
                validate = validate_science if pool.endswith("science") else validate_quantitative
                if (not validate(task) or task["template_id"] != row["template_id"]
                        or task["source_dataset"] != row["source"] or task["source_date"] != row["generated_on"]):
                    raise ValueError(f"invalid calculation source {task['task_id']}")
                family, variant, params = task["source_id"].split(":", 2)
                # Quantitative variants share parameters. Science levels use different domains.
                key = params if pool.endswith("quantitative") else variant
                cells[pool, family][key].append(task)
    if originals or len(cells) != 2 * len(_MODELS):
        raise ValueError("missing calculation sources in training split")

    for (pool, family), groups in cells.items():
        kinds = ("checked_calculation", "correct_calculation") if pool.startswith("sft_") else ("calculation_cpt",)
        if pool.endswith("quantitative"):
            pairs = [pair for pair in groups.values() if len(pair) == 2]
        else:
            if len(groups) != 2:
                raise ValueError(f"expected both levels of {family}")
            pairs = list(zip(*groups.values()))
        if len(pairs) < 2 * len(kinds):
            raise ValueError(f"insufficient paired calculations for {pool} {family}")
        for index, kind in enumerate(kinds):
            for pair in pairs[2 * index:2 * index + 2]:
                for task in pair:
                    yield pool, kind, task


def _run(session, tokenizer, messages, code, limit, *, supervise):
    action = format_tool_call_block("run_python", {"code": code})
    ids = tokenizer.encode(action, add_special_tokens=False)
    if len(ids) + 1 > limit:
        raise ValueError("overlong Python action")
    result = session.step_turn(action, ids, is_final_allowed_turn=False)
    if result.done or not result.is_tool_call or result.had_error:
        raise ValueError(f"calculation failed for {session.task['task_id']}: {result.rollout_observation[:160]}")
    output = result.rollout_observation
    if str(Fraction(output)) != output or (output == session.task["ground_truth"]) != supervise:
        raise ValueError(f"unexpected numerical result for {session.task['task_id']}")
    messages.append({"role": "assistant", "content": action, "loss": supervise})
    messages.append({"role": "tool", "content": output})
    return output, ids


def _example(kind, task, tokenizer, resources):
    family, *numbers = task["source_id"].split(":")
    model = _MODELS[family](*map(int, numbers))
    limit = task_turn_tokens(task, REPLAY_LIMIT)
    messages = [
        {"role": "system", "content": system_prompt_for_task(task)},
        {"role": "user", "content": render_user_prompt_for_task(task)},
    ]
    previous = None
    with closing(EpisodeEnvSession(task, resources)) as session:
        if kind == "correct_calculation":
            wrong = f"from fractions import Fraction\n{model.inputs}\nprint({model.mistake})"
            output, failed_ids = _run(session, tokenizer, messages, wrong, limit, supervise=False)
            previous = Fraction(output)
        code = model.program(previous)
        value, _ = _run(session, tokenizer, messages, code, limit, supervise=True)
        final = rf"\boxed{{{value}}}"
        session.step_turn(final, tokenizer.encode(final, add_special_tokens=False), is_final_allowed_turn=True)
        if session.protocol_errors or not session.python_answer_match or score_rl_v3_episode(task, session) != 1.0:
            raise ValueError(f"invalid submission for {task['task_id']}")
        messages.append({"role": "assistant", "content": final})

    if kind == "calculation_cpt":
        text = f"{task['prompt']}\n\n```python\n{code}\n```\n\nExact output\n{value}"
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) + 1 > REPLAY_LIMIT or tokenizer.eos_token_id in ids:
            raise ValueError("expected one complete calculation document")
        return ids + [tokenizer.eos_token_id], {}

    episode = encode_assistant_only_episode(tokenizer, messages, max_tokens=REPLAY_LIMIT)
    end = tokenizer.convert_tokens_to_ids(IM_END)
    ids, targets = episode.input_ids, episode.supervised_ranges
    prompt = build_track_prompt_ids(tokenizer, task)
    if (ids[:len(prompt)] != tuple(prompt) or len(targets) != 2
            or any(hi - lo > limit or ids[hi - 1] != end for lo, hi in targets)):
        raise ValueError("incomplete calculation or prompt mismatch")
    metadata = dict(direct_answer=False, supervised_ranges=targets, turn_limit=limit)
    if previous is not None:
        lo, hi = len(prompt), len(prompt) + len(failed_ids)
        if ids[lo:hi] != tuple(failed_ids) or ids[hi] != end or any(episode.target_mask[lo:hi + 1]):
            raise ValueError("wrong calculation or its closing marker received loss")
        metadata.update(failure_origin="wrong_model", failure_ranges=[(lo, hi)], failure_tokens=[hi - lo])
    return ids, metadata


def write_checked_calculations(release: Path, base: TargetedReplay, tokenizer, write) -> None:
    """Check both normal execution and recovery from an incorrect single-valued observation."""
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("checked calculations require the training sandbox")
        for pool, kind, task in _select(release, base):
            ids, metadata = _example(kind, task, tokenizer, resources)
            write(
                pool, task["source_dataset"], f"{kind}:{task['task_id']}", ids, instance=task["task_id"],
                template_id=task["template_id"], track=task["rl_track"], difficulty_tier=task["difficulty_tier"],
                original_source=task["source_dataset"], source_date=task["source_date"], generated_on="2026-12-26",
                source_kind=task["source_kind"], authoring=PROGRAMMATIC_TEMPLATE, tool_checked=True,
                recovery_kind=kind, **metadata,
            )

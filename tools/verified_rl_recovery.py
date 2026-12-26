# SPDX-License-Identifier: Apache-2.0

"""Replay verified H2 demonstrations after controlled, unsupervised tool failures."""

from collections import Counter
from contextlib import closing
from itertools import islice, product
import json
from pathlib import Path
import random
import re

from src import runtime_config as runtime
from src.rl_v3.envs import (
    EpisodeEnvSession, SharedRLToolResources, build_track_prompt_ids, parse_chatml_tool_call,
    render_user_prompt_for_task, system_prompt_for_task,
)
from src.rl_v3.objectives import score_rl_v3_episode
from src.rl_v3.rollout import task_turn_tokens
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import (
    LOCAL_DEMO_DATE, LOCAL_MATH_SOURCE, LOCAL_REPAIR_SOURCE, PROGRAMMATIC_TEMPLATE,
    REPLAY_LIMIT, TargetedReplay, recovery_sources,
)
from src.rl_v3.tasks import TIER_FILES, load_admitted_manifest
from src.sft_loss_mask import IM_END, encode_assistant_only_episode
from tools.phase2b_sources import format_tool_call_block
from tools.verified_rl_arithmetic import validate_arithmetic
from tools.verified_rl_quantitative import validate_quantitative
from tools.verified_rl_science import validate_science


def _eligible(task: dict) -> bool:
    """Use only original H2 training tasks already present in supervised replay."""
    if task.get("split") != "train":
        return False
    kind = task.get("source_kind")
    if kind == "upstream_git_fix":
        dates = (task[key][:10] for key in ("source_date", "source_author_date", "source_mainline_date"))
        return task.get("h2_eligible") is True and all("2026-07-01" <= day <= "2026-12-31" for day in dates)
    if kind == "arithmetic_v2":
        return validate_arithmetic(task)
    if kind == "derived_quantitative":
        return validate_quantitative(task)
    return kind == "derived_science" and validate_science(task)


def _training_rows(release: Path, base: TargetedReplay):
    prior = recovery_sources(base.pools)
    counts = Counter()
    for name in TIER_FILES.values():
        with (release / "train" / name).open() as stream:
            for task in map(json.loads, stream):
                record = prior.get(task["task_id"])
                if record is None or not _eligible(task):
                    continue
                if task["source_kind"] in ("derived_quantitative", "derived_science"):
                    if (record.get("authoring") != PROGRAMMATIC_TEMPLATE
                            or record["source"] != task["source_dataset"]
                            or record["template_id"] != task["template_id"]
                            or record["generated_on"] != task["source_date"]):
                        continue
                    # Include both question variants and both levels of each science family.
                    cell = task["template_id"], task["source_id"].split(":")[1]
                    if counts[cell] >= 2:
                        continue
                    counts[cell] += 1
                else:
                    source = LOCAL_REPAIR_SOURCE if task["source_kind"] == "upstream_git_fix" else LOCAL_MATH_SOURCE
                    if record["source"] != source:
                        continue
                yield task, record


def _teacher_actions(task, record, base, tok):
    """Recover only the approved assistant targets. Never execute stored observations."""
    start = record["offset"]
    ids = base.tokens[start : start + record["tokens"]].tolist()
    prompt = build_track_prompt_ids(tok, task)
    if ids[:len(prompt)] != prompt:
        raise ValueError("recovery source prompt differs from the admitted task")
    answers = []
    for lo, hi in record["supervised_ranges"]:
        if ids[hi - 1] != tok.convert_tokens_to_ids(IM_END):
            raise ValueError("incomplete recovery target")
        answers.append(tok.decode(ids[lo:hi - 1], skip_special_tokens=False))
    final = answers.pop()
    actions = [parse_chatml_tool_call(text) for text in answers]
    if any(action is None for action in actions) or parse_chatml_tool_call(final):
        raise ValueError("expected tool actions and a plain final answer")
    if task["rl_track"] == "swe_workspace":
        if len(actions) not in (3, 5, 7) or actions[-1].name != "run_tests":
            raise ValueError("expected an in-place repair followed by a public test")
        for i in range(0, len(actions) - 1, 2):
            read, edit = actions[i:i + 2]
            if read.name != "read_file" or edit.name != "edit_file":
                raise ValueError("unexpected workspace action sequence")
            path = edit.arguments["path"]
            initial = task["verifier_payload"]["starter_files"][path]
            old = edit.arguments["old_text"]
            if read.arguments["path"] != path or not old or old not in initial:
                raise ValueError("patch does not match the starter module")
            # Use the few lines around the edit instead of dumping an entire module.
            line = initial.count("\n", 0, initial.index(old)) + 1
            answers[i] = format_tool_call_block("read_file", {
                "path": path, "start_line": max(1, line - 5), "end_line": line + old.count("\n") + 5,
            })
    elif len(actions) != 1 or actions[0].name != "run_python":
        raise ValueError("expected one exact Python computation")
    return answers, final


def _unrolled_probe(task: dict) -> str | None:
    """Construct an overlong diagnostic from public inputs, never from a correct answer."""
    topic = task["template_id"].split(".")[-1]
    if task["rl_track"] == "swe_workspace":
        source = task["verifier_payload"]["starter_files"]["solution.py"]
        match = re.search(r"^def (\w+_sort)\b", source, re.M)
        if match:
            cases = [list(case) for case in product(range(4), repeat=4)]
            return f"from solution import {match[1]}\n# Check short inputs with duplicates\ncases = {cases}"
    elif topic == "linear_equation":
        return f"# Try integer roots of the equation\ncandidates = {list(range(-100, 201))}"
    elif topic == "ratio":
        return f"# Try possible values of a ratio unit\nunits = {list(range(1, 401))}"
    elif topic == "microstates":
        _, _, sites, _, degeneracy, *extra = task["source_id"].split(":")
        levels = [0] + [1] * int(degeneracy) + list(map(int, extra))
        states = list(islice(product(range(len(levels)), repeat=int(sites)), 128))
        return f"# Enumerate internal states by site\nenergies = {levels}\nconfigurations = {states}"
    elif topic == "walk_time":
        return _walk_probe(task["prompt"])
    elif topic == "rail":
        _, _, length, pieces, gap = task["source_id"].split(":")
        trials = [(x, x * int(pieces), (int(pieces) - 1) * int(gap)) for x in range(1, int(length))]
        return f"# Candidate length, total material, cutting loss\ntrials = {trials}"
    elif topic == "dryer":
        power, idle, minutes, pause = map(int, re.findall(r"\d+", task["prompt"]))
        active = (minutes - pause) * 60
        seconds = active if "active drying alone" in task["prompt"] else minutes * 60
        samples = [(s, power if s < active else idle) for s in range(seconds)]
        return f"# Sum one watt reading per second, divide by 3600 for Wh\nsamples = {samples}"
    return None


def _walk_probe(prompt: str) -> str:
    """Sample the printed transition probabilities until absorption or a short horizon."""
    numbers = list(map(int, re.findall(r"\d+", prompt)))
    if "walker" in prompt:
        start, _, end, _, denominator = numbers[:5]
        moves = [-1, 1] + [0] * (denominator - 2)
    else:
        start, right, denominator, _, end = numbers
        moves = [1] * right + [-1] * (denominator - right)
    rng = random.Random(prompt)
    paths = []
    for trial in range(128):
        path = [start]
        while path[-1] not in (0, end) and len(path) <= 32:
            path.append(path[-1] + rng.choice(moves))
        paths.extend((trial, tick, state) for tick, state in enumerate(path))
    return f"# (trial, time, state) stopped on exit or at 32 ticks\nwalks = {paths}"


def _failures(task, tok, actions: list[str], limit: int):
    """Only the controlled oversize attempt is clipped. All verified actions stay intact."""
    workspace = task["rl_track"] == "swe_workspace"
    test = format_tool_call_block("run_tests", {})
    probe = _unrolled_probe(task)
    if probe:
        action = format_tool_call_block("run_python", {"code": probe})
        ids = tok.encode(action, add_special_tokens=False)
        prefix = tok.decode(ids[:limit], skip_special_tokens=False)
        if len(ids) <= limit or tok.encode(prefix, add_special_tokens=False) != ids[:limit]:
            raise ValueError("expected a reproducible full-budget incomplete diagnostic")
        attempts = [test, prefix] if workspace else [prefix]
        return "turn_limit", "controlled_unrolled_probe", attempts
    if workspace:
        return "repeat_error", "repeated_public_test", [test, test]
    # The Python process is fresh on each turn. Dropping the import or initial
    # assignment reproduces an undefined name and then the repeated-call warning.
    code = parse_chatml_tool_call(actions[0]).arguments["code"]
    broken = format_tool_call_block("run_python", {"code": code.partition("\n")[2]})
    return "repeat_error", "repeated_missing_definition", [broken, broken]


def _recovery(task, record, base, tok, resources, *, clean_repair=False):
    actions, final = _teacher_actions(task, record, base, tok)
    limit = task_turn_tokens(task, 4096)
    workspace = task["rl_track"] == "swe_workspace"
    if clean_repair:
        if not workspace:
            raise ValueError("clean repairs require a workspace")
        # Supervise the opening read. Run the baseline before changing any file.
        kind, origin = "clean_repair", "public_baseline"
        attempts = [format_tool_call_block("run_tests", {})]
        insertion = 1
    else:
        kind, origin, attempts = _failures(task, tok, actions, limit)
        insertion = 0
    turns = actions[:insertion] + attempts + actions[insertion:]
    messages = [
        {"role": "system", "content": system_prompt_for_task(task)},
        {"role": "user", "content": render_user_prompt_for_task(task)},
    ]
    failures = []
    with closing(EpisodeEnvSession(task, resources)) as session:
        for i, action in enumerate(turns):
            failed = insertion <= i < insertion + len(attempts)
            cut = kind == "turn_limit" and i == len(attempts) - 1
            ids = tok.encode(action, add_special_tokens=False)
            if len(ids) > limit or cut and len(ids) != limit:
                raise ValueError("incorrect turn budget for recovery action")
            before = session.tool_calls_count
            result = session.step_turn(
                action, ids, is_final_allowed_turn=False, truncated=cut, allow_truncation_retry=cut,
            )
            if result.done or not result.is_tool_call or result.had_error != failed:
                raise ValueError(f"unexpected tool outcome for {task['task_id']} at turn {i}")
            feedback = result.rollout_observation
            if cut:
                if session.tool_calls_count != before or "single-turn token limit" not in feedback:
                    raise ValueError("truncated actions must receive actual non-execution feedback")
            elif failed:
                if ("AssertionError" if workspace else "NameError") not in feedback:
                    raise ValueError(f"unexpected failure for {task['task_id']}")
                if kind == "repeat_error" and i == 1 and "Identical failing command repeated" not in feedback:
                    raise ValueError("expected the production repeated-call warning")
            elif not workspace and feedback != task["ground_truth"]:
                raise ValueError("corrected computation disagrees with the verified answer")
            if failed:
                failures.append((i, ids))
            messages.append({"role": "assistant", "content": action, "loss": not failed})
            messages.append({"role": "tool", "content": feedback})

        if workspace and not (session.swe_edited and session.tested_after_edit):
            raise ValueError("expected a real workspace change and subsequent public test")
        session.step_turn(final, tok.encode(final, add_special_tokens=False), is_final_allowed_turn=True)
        if session.turns_used > runtime.RL_MAX_TURNS or score_rl_v3_episode(task, session) != 1.0:
            raise ValueError(f"recovery failed the final verifier for {task['task_id']}")
        messages.append({"role": "assistant", "content": final})

    if any(re.search(r"<\||</?(?:think|thought|reasoning)\b", msg["content"], re.I) for msg in messages):
        raise ValueError("unexpected control marker in recovery conversation")
    episode = encode_assistant_only_episode(tok, messages, max_tokens=REPLAY_LIMIT)
    if len(episode.supervised_ranges) != len(actions) + 1 or any(
        hi - lo > limit for lo, hi in episode.supervised_ranges
    ):
        raise ValueError("incomplete or overlong demonstration target")
    # Store offsets into the immutable token record, not extra copies of failed actions.
    im_end = tok.convert_tokens_to_ids(IM_END)
    ends = [i for i, t in enumerate(episode.input_ids) if t == im_end]
    ranges = []
    for i, ids in failures:
        hi = ends[2 + 2 * i]
        lo = hi - len(ids)
        if episode.input_ids[lo:hi] != tuple(ids) or any(episode.target_mask[lo:hi + 1]):
            raise ValueError("failure prefix changed or received supervision")
        ranges.append((lo, hi))
    return episode, {
        "recovery_kind": kind, "failure_origin": origin, "turn_limit": limit,
        "failure_ranges": ranges, "failure_tokens": [hi - lo for lo, hi in ranges],
    }


def write_recovery_demos(release: Path, base_replay: Path, tokenizer, write) -> None:
    """Append checked retry and read-first SFT via the standard replay writer."""
    load_admitted_manifest(release)
    base = TargetedReplay(base_replay, tokenizer.eos_token_id)
    manifest = json.loads((base_replay / "manifest.json").read_bytes())
    if not base.has_transfer or Path(manifest["eval_jsonl"]).read_bytes() != (release / "eval.jsonl").read_bytes():
        raise ValueError("expected transfer replay with the same held-out tasks")
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("recovery examples require the training sandbox")
        count = 0
        for task, record in _training_rows(release, base):
            task_id = task["task_id"]
            pools = ("sft_retry", "sft_edit") if task["rl_track"] == "swe_workspace" else ("sft_retry",)
            for pool in pools:
                episode, evidence = _recovery(task, record, base, tokenizer, resources, clean_repair=pool == "sft_edit")
                kind = evidence["recovery_kind"]
                if "teacher" in record and "authoring" not in record:
                    evidence["original_teacher"] = record["teacher"]
                write(
                    pool, task["source_dataset"], f"recovery:{kind}:{task_id}",
                    episode.input_ids, supervised_ranges=episode.supervised_ranges, instance=task_id,
                    template_id=task["template_id"], track=task["rl_track"], original_source=record["source"],
                    generated_on=LOCAL_DEMO_DATE, authoring=PROGRAMMATIC_TEMPLATE,
                    direct_answer=False, tool_checked=True, recovery=pool == "sft_retry", demo_type=kind, **evidence,
                )
                count += 1
        if not count:
            raise ValueError("no eligible training demonstrations for recovery")

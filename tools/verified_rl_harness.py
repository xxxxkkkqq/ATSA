# SPDX-License-Identifier: Apache-2.0

"""Short file-based tool demonstrations from the admitted December training split."""

from contextlib import closing
from itertools import product
import json
from pathlib import Path
import re

from src import runtime_config as runtime
from src.agentic_rl import OS_PERSONAS, TOOL_PROTOCOLS, format_harness_action
from src.rl_v3.envs import (
    EpisodeEnvSession, SharedRLToolResources, build_track_prompt_ids,
    render_user_prompt_for_task, system_prompt_for_task,
)
from src.rl_v3.objectives import score_rl_v3_episode
from src.rl_v3.rollout import task_turn_tokens
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE, REPLAY_LIMIT
from src.rl_v3.tasks import TIER_FILES, load_admitted_manifest
from src.rl_v3.workspace_tasks import read_artifact
from src.sft_loss_mask import IM_END, encode_assistant_only_episode
from tools.build_verified_rl import fingerprints
from tools.build_verified_rl_tasks import TRAIN_FAMILIES, generated_task, tool_commands


_TRACK = "agentic_ood_harness"
_SEED = 20261225
_KINDS = ("ood_clean", "ood_repair", "ood_cpt")


def _select(release: Path):
    """Reconstruct the training jobs and reserve distinct prompts for each use."""
    manifest = load_admitted_manifest(release)
    if manifest.get("settings", {}).get("seed") != _SEED:
        raise ValueError("expected the December 25 verified release")
    held_out = set()
    held_out_ids = set()
    with (release / "eval.jsonl").open() as stream:
        for row in map(json.loads, stream):
            held_out.update(fingerprints(row))
            held_out_ids.update((row["task_id"], row.get("source_id")))

    families = {f"{_TRACK}.{name}": name for name in TRAIN_FAMILIES[_TRACK]}
    cells = {key: [] for key in product(families.values(), TOOL_PROTOCOLS, OS_PERSONAS)}
    for name in TIER_FILES.values():
        with (release / "train" / name).open() as stream:
            for task in map(json.loads, stream):
                family = families.get(task["template_id"])
                if family is None and task["rl_track"] != _TRACK:
                    continue
                index = task.get("generation", {}).get("index")
                if family is None or type(index) is not int or index < 0 or task != generated_task(
                    "train", _TRACK, family, index, _SEED,
                ):
                    raise ValueError(f"invalid harness training provenance for {task['task_id']}")
                if task["task_id"] in held_out_ids or held_out.intersection(fingerprints(task)):
                    raise ValueError("harness training template or identity occurs in evaluation")
                spec = task["ood_harness"]
                cells[family, spec["protocol"], spec["os_persona"]].append(task)

    selected = []
    used_prompts = set()
    for cell, rows in cells.items():
        rows.sort(key=lambda task: task["generation"]["index"])
        candidates = (task for task in rows if task["prompt"] not in used_prompts)
        for kind in _KINDS:
            task = next(candidates, None)
            if task is None:
                raise ValueError(f"insufficient distinct harness training jobs for {cell}")
            used_prompts.add(task["prompt"])
            selected.append((cell[0], task, kind))
    return selected


def _commands(family: str, prompt: str, repair: bool):
    """Only the public key is needed to construct the executable solution."""
    match = re.match(r"Read key '(batch_[0-9]+)' in input\.json\b", prompt)
    if not match:
        raise ValueError("missing public input key")
    key = match[1]
    commands = tool_commands(family, {"key": key})
    if repair:
        if len(commands) == 1:
            wrong_key = key.removeprefix("batch_")
            yield tool_commands(family, {"key": wrong_key})[0], "KeyError"
        else:
            # Save the raw list in place of the required scalar aggregate.
            yield (
                f"import json\na=json.load(open('input.json'))[{key!r}]\nopen('stage.txt','w').write(str(a))",
                "Incorrect stage.txt.",
            )
    for code in commands:
        yield code, None


def _step(session, tokenizer, name, payload, limit):
    action = format_harness_action(name, payload, session.harness)
    ids = tokenizer.encode(action, add_special_tokens=False)
    if len(ids) + 1 > limit:
        raise ValueError("harness action and closing marker exceed the turn limit")
    result = session.step_turn(action, ids, is_final_allowed_turn=name == "submit_answer")
    return action, result


def _document(session, tokenizer, runs, submission):
    """Keep separate executable blocks since stage acceptance releases update.json."""
    spec = session.harness
    parts = [session.task["prompt"], f"{spec.protocol} / {spec.os_persona}"]
    for code, feedback in runs:
        parts.append(f"{spec.run_tool_name}\n```python\n{code}\n```\n\n{feedback}")
    if session.tool_stage_ready:
        for path in ("stage.txt", "report.txt"):
            value = read_artifact(session.workspace_dir, path, 128)
            if value is None or not re.fullmatch(r"-?[0-9]+", value):
                raise ValueError(f"missing or invalid harness artifact {path}")
            parts.append(f"{path}\n{value}")
    parts.append(f"Submission\n{submission}")
    ids = tokenizer.encode("\n\n".join(parts), add_special_tokens=False)
    if len(ids) + 1 > REPLAY_LIMIT or tokenizer.eos_token_id in ids:
        raise ValueError("expected a single complete harness document")
    return ids + [tokenizer.eos_token_id]


def _sft(task, tokenizer, messages, repair, limit):
    episode = encode_assistant_only_episode(tokenizer, messages, max_tokens=REPLAY_LIMIT)
    prefix = build_track_prompt_ids(tokenizer, task)
    if episode.input_ids[:len(prefix)] != tuple(prefix):
        raise ValueError("harness demonstration differs from the online prompt")
    end = tokenizer.convert_tokens_to_ids(IM_END)
    targets = episode.supervised_ranges
    if len(targets) != episode.num_tool_turns + 1 - int(repair) or any(
        hi - lo > limit or episode.input_ids[hi - 1] != end for lo, hi in targets
    ):
        raise ValueError("incomplete or overlong harness action")
    metadata = dict(direct_answer=False, recovery=repair, supervised_ranges=targets)
    if repair:
        failed = tokenizer.encode(messages[2]["content"], add_special_tokens=False)
        lo = len(prefix)
        hi = lo + len(failed)
        if episode.input_ids[lo:hi + 1] != (*failed, end) or any(episode.target_mask[lo:hi + 1]):
            raise ValueError("failed harness action changed or received supervision")
        metadata.update(failure_ranges=[(lo, hi)], failure_tokens=[len(failed)])
    return episode.input_ids, metadata


def _example(family, task, kind, tokenizer, resources):
    repair = kind == "ood_repair"
    limit = task_turn_tokens(task, 512)
    messages = [
        {"role": "system", "content": system_prompt_for_task(task)},
        {"role": "user", "content": render_user_prompt_for_task(task)},
    ]
    runs = []
    with closing(EpisodeEnvSession(task, resources)) as session:
        for code, error in _commands(family, task["prompt"], repair):
            action, result = _step(session, tokenizer, "run_python", code, limit)
            feedback = result.rollout_observation
            if (result.done or not result.is_tool_call or result.had_error != bool(error)
                    or (error and error not in feedback) or feedback != result.observation_text):
                raise ValueError(f"unexpected harness outcome for {task['task_id']}: {feedback[:160]}")
            messages.append({"role": "assistant", "content": action, "loss": not error})
            messages.append({"role": "tool", "content": feedback})
            runs.append((code, feedback))

        output = runs[-1][1].splitlines()
        if (not session.tool_input_read or not session.tool_report_ready or len(output) < 2
                or output[0] != "[Sandbox Output]" or not re.fullmatch(r"-?[0-9]+", output[1])):
            raise ValueError("expected a verified file read and a printed integer")
        submission, final = _step(session, tokenizer, "submit_answer", output[1], limit)
        if (not final.done or final.had_error or session.submitted_answers != [output[1]]
                or session.protocol_errors or session.turns_used > runtime.RL_MAX_TURNS
                or score_rl_v3_episode(task, session) != 1.0):
            raise ValueError(f"harness submission failed the final verifier for {task['task_id']}")
        if kind == "ood_cpt":
            return "cpt_patch", _document(session, tokenizer, runs, submission), {}
        messages.append({"role": "assistant", "content": submission})
        ids, metadata = _sft(task, tokenizer, messages, repair, limit)
        return "sft_retry", ids, metadata


def write_harness_demos(release: Path, tokenizer, write) -> None:
    """Check one clean SFT, one retry SFT and one worked CPT job per harness cell."""
    selected = _select(release)
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("harness replay requires the training sandbox")
        for family, task, kind in selected:
            pool, ids, metadata = _example(family, task, kind, tokenizer, resources)
            spec = task["ood_harness"]
            write(
                pool, task["source_dataset"], task["task_id"], ids, instance=task["task_id"],
                template_id=task["template_id"], generation=task["generation"], track=_TRACK,
                protocol=spec["protocol"], os_persona=spec["os_persona"], recovery_kind=kind,
                generated_on="2026-12-26", authoring=PROGRAMMATIC_TEMPLATE, tool_checked=True,
                **metadata,
            )

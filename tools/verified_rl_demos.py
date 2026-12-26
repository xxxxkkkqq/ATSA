# SPDX-License-Identifier: Apache-2.0

"""Check demonstrations against the admitted training split and real RL tools."""

from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path

from src import runtime_config as runtime
from src.rl_v3.envs import (
    EpisodeEnvSession, SharedRLToolResources, render_user_prompt_for_task, system_prompt_for_task,
)
from src.rl_v3.objectives import score_rl_v3_episode
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import (
    LOCAL_DEMO_DATE, LOCAL_DEMO_TEACHER, LOCAL_MATH_SOURCE, LOCAL_REPAIR_SOURCE,
    PROGRAMMATIC_TEMPLATE, REPLAY_LIMIT,
)
from src.rl_v3.tasks import TIER_FILES, load_admitted_manifest
from src.rl_v3.workspace_tasks import read_artifact, valid_modules
from src.sft_loss_mask import encode_assistant_only_episode
from tools.phase2b_sources import format_tool_call_block


def _actions(task, row):
    """A failed reproduction supplies context. Only successful actions receive loss."""
    if task["rl_track"] == "swe_workspace":
        edits = row["edits"]
        if row["direct_answer"] or not 1 <= len(edits) <= 3:
            raise ValueError("invalid workspace example")
        yield "run_tests", {}, True
        for edit in edits:
            if (set(edit) != {"path", "old_text", "new_text"}
                    or edit["path"] not in task["verifier_payload"]["starter_files"]):
                raise ValueError("expected a patch to a starter module")
            yield "read_file", {"path": edit["path"]}, False
            yield "edit_file", edit, False
        yield "run_tests", {}, False
        return
    if row.get("failed_code"):
        yield "run_python", {"code": row["failed_code"]}, True
    if row.get("code"):
        yield "run_python", {"code": row["code"]}, False


def _check_repair_files(session, payload, teacher_edits):
    """Check every submitted module, including files that should remain untouched."""
    workspace = session.workspace_dir
    starter, reference = payload["starter_files"], payload["reference_files"]
    if workspace is None or not valid_modules(reference) or starter.keys() != reference.keys():
        raise ValueError("expected matching starter and reference modules")
    expected = reference
    if teacher_edits is not None:
        # Independently authored fixes may differ from upstream. Reconstruct their
        # declared edits without the workspace tools and require the same file set.
        expected = starter.copy()
        for edit in teacher_edits:
            name, old = edit["path"], edit["old_text"]
            start = expected[name].find(old)
            if not old or start < 0 or start != expected[name].rfind(old):
                raise ValueError(f"ambiguous teacher edit in {name}")
            expected[name] = expected[name].replace(old, edit["new_text"], 1)
        for name, original in starter.items():
            if (expected[name] != original) != (reference[name] != original):
                raise ValueError(f"unexpected teacher edit scope in {name}")

    expected = {**expected, "smoke_check.py": session.initial_smoke_src}
    if {path.name for path in workspace.iterdir()} != expected.keys():
        raise ValueError("unexpected workspace files after repair")
    for name, code in expected.items():
        # read_artifact checks regular files and size but normalizes line endings.
        if read_artifact(workspace, name) is None or (workspace / name).read_bytes() != code.encode():
            raise ValueError(f"repair differs from expected source in {name}")


def _demonstration(task, row, tokenizer, resources, *, actions=None, teacher_edits=None):
    direct = row["direct_answer"]
    if type(direct) is not bool or (direct and (actions or row.get("code"))) or (row.get("failed_code") and not row.get("code")):
        raise ValueError("invalid tool sequence")
    task = {**task, "direct_answer": direct}
    if direct and task["rl_track"] != "math_tir" and task.get("verifier_type") != "mcq":
        if task.get("source_kind") != "derived_science" or row["answer"] != task["ground_truth"]:
            raise ValueError("explanatory direct answers require a solution prompt")
    messages = []
    if not direct:
        messages.append({"role": "system", "content": system_prompt_for_task(task)})
    messages.append({"role": "user", "content": render_user_prompt_for_task(task)})

    with closing(EpisodeEnvSession(task, resources)) as session:
        if actions is None:
            actions = _actions(task, row)
        for name, arguments, failed in actions:
            action = format_tool_call_block(name, arguments)
            ids = tokenizer.encode(action, add_special_tokens=False)
            result = session.step_turn(action, ids, is_final_allowed_turn=False)
            if result.done or not result.is_tool_call or result.had_error != failed:
                raise ValueError(f"unexpected result for {row['task_id']} {name}: {result.observation_text[:160]}")
            if failed and "Traceback" not in result.observation_text:
                raise ValueError("expected an informative execution failure")
            if name == "run_python" and not failed and result.observation_text.strip() != task["ground_truth"]:
                raise ValueError(f"tool output does not match the exact solution for {row['task_id']}")
            messages.append({"role": "assistant", "content": action, "loss": not failed})
            messages.append({"role": "tool", "content": result.rollout_observation})

        answer = row["answer"]
        final_ids = tokenizer.encode(answer, add_special_tokens=False)
        session.step_turn(answer, final_ids, is_final_allowed_turn=True)
        if session.turns_used > runtime.RL_MAX_TURNS or session.protocol_errors or score_rl_v3_episode(task, session) != 1.0:
            raise ValueError(f"incorrect demonstration solution for {row['task_id']}")
        payload = task.get("verifier_payload") or {}
        if task["rl_track"] == "swe_workspace" and "starter_files" in payload and "reference_files" in payload:
            _check_repair_files(session, payload, teacher_edits)
        messages.append({"role": "assistant", "content": answer})

    episode = encode_assistant_only_episode(tokenizer, messages, max_tokens=REPLAY_LIMIT)
    if any(hi - lo > runtime.RL_MAX_TURN_TOKENS for lo, hi in episode.supervised_ranges):
        raise ValueError("demonstration action exceeds RL turn limit")
    return episode


def write_verified_demos(path: Path, release: Path, tokenizer, write) -> None:
    """Read separately authored solutions. Never take questions or labels from the teacher file."""
    load_admitted_manifest(release)
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    requested = {row["task_id"] for row in rows}
    if not rows or len(requested) != len(rows):
        raise ValueError("empty or duplicate demonstrations")
    tasks = {}
    for filename in TIER_FILES.values():
        with (release / "train" / filename).open() as stream:
            for line in stream:
                task = json.loads(line)
                if task["task_id"] not in requested:
                    continue
                if task.get("source_kind") in ("derived_science", "arithmetic_v2") or (
                    task.get("source_kind") == "upstream_git_fix" and task.get("h2_eligible") is True
                ):
                    tasks[task["task_id"]] = task
    if tasks.keys() != requested:
        raise ValueError("demonstration must refer to an admitted H2 training problem")

    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("tool demonstrations require the training sandbox")
        for row in rows:
            if row["teacher"] != LOCAL_DEMO_TEACHER or row["generated_on"] != LOCAL_DEMO_DATE:
                raise ValueError("unexpected local demonstration source")
            if "<|" in json.dumps(row, ensure_ascii=False):
                raise ValueError("unexpected ChatML delimiter in demonstration")
            task = tasks[row["task_id"]]
            workspace = task["rl_track"] == "swe_workspace"
            episode = _demonstration(
                task, row, tokenizer, resources, teacher_edits=row["edits"] if workspace else None,
            )
            recovery = workspace or bool(row.get("failed_code"))
            source = LOCAL_REPAIR_SOURCE if workspace else LOCAL_MATH_SOURCE
            write(
                "sft_retry" if recovery else "sft_math", source, row["task_id"], episode.input_ids,
                teacher=row["teacher"], generated_on=row["generated_on"], instance=row["task_id"],
                direct_answer=row["direct_answer"], tool_checked=workspace or bool(row.get("code")),
                recovery=recovery, supervised_ranges=episode.supervised_ranges,
            )


def _transfer_split(release: Path, rng, previous_ids: set[str]):
    """Keep each contrast pair together. Balance graph answer letters within each prompt mode."""
    from tools.verified_rl_graph import graph_demo
    from tools.verified_rl_quantitative import quantitative_demo
    from tools.verified_rl_science import science_demo

    cells = defaultdict(lambda: defaultdict(list))
    science = defaultdict(list)
    for filename in TIER_FILES.values():
        with (release / "train" / filename).open() as stream:
            for task in map(json.loads, stream):
                family = task["template_id"]
                if task["task_id"] in previous_ids:
                    continue
                if task.get("source_kind") == "derived_science":
                    science[family, task["difficulty_tier"]].append(task)
                    continue
                if task.get("source_kind") == "derived_quantitative":
                    demo = quantitative_demo(task)
                    # Both questions use the same measurements but ask for different quantities.
                    pair = tuple(task["source_id"].split(":")[2:])
                    bucket = ("quantitative", family, False, "")
                elif task.get("source_kind") == "derived_graph":
                    demo = graph_demo(task)
                    pair = task["task_id"]
                    letter = task["ground_truth"] if task["verifier_type"] == "mcq" else ""
                    bucket = ("graph", family, demo["direct_answer"], letter)
                else:
                    continue
                cells[bucket][pair].append((task, demo))

    # One half SFT, one quarter worked CPT examples, one quarter RL only.
    # For six examples per MCQ letter, swap the odd element between modes.
    for (topic, _, direct, _), pairs in cells.items():
        units = list(pairs.values())
        rng.shuffle(units)
        for index, unit in enumerate(units):
            if topic == "quantitative" and len(unit) != 2:
                raise ValueError("missing contrast question in quantitative replay")
            if index % 4 == (1 if direct else 3):
                continue
            stage = "sft" if index % 2 == 0 else "cpt"
            for task, demo in unit:
                yield stage, topic, task, demo

    # Each science level gets 16 demonstrations and 8 separate worked documents.
    for tasks in science.values():
        rng.shuffle(tasks)
        for index, task in enumerate(tasks[:24]):
            stage = "sft" if index < 16 else "cpt"
            yield stage, "science", task, science_demo(task, use_tool=bool(index % 2))


def write_transfer_demos(release: Path, tokenizer, rng, previous_ids: set[str], write) -> None:
    """Reconstruct solutions from admitted training data and run their code in the RL sandbox."""
    load_admitted_manifest(release)
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("transfer demonstrations require the training sandbox")
        for stage, topic, task, demo in _transfer_split(release, rng, previous_ids):
            row = {**demo, "task_id": task["task_id"]}
            episode = _demonstration(task, row, tokenizer, resources)
            metadata = {
                "instance": task["task_id"], "template_id": task["template_id"],
                "generated_on": task["source_date"], "authoring": PROGRAMMATIC_TEMPLATE,
                "tool_checked": bool(row.get("code")),
            }
            if stage == "sft":
                ids = episode.input_ids
                metadata.update(direct_answer=row["direct_answer"], supervised_ranges=episode.supervised_ranges)
            else:
                text = f"Problem\n{task['prompt']}\n\nSolution\n{row['answer']}"
                if row.get("code"):
                    text += f"\n\nComputational check\n{row['code']}"
                ids = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            write(f"{stage}_{topic}", task["source_dataset"], task["task_id"], ids, **metadata)


def write_direct_science(release: Path, tokenizer, science_records: list[dict], write) -> None:
    """Pair checked tool examples with the user-only exact-value prompt used in RL."""
    from tools.verified_rl_science import validate_science

    checked = {row["instance"] for row in science_records if row.get("tool_checked")}
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        for filename in TIER_FILES.values():
            with (release / "train" / filename).open() as stream:
                for task in map(json.loads, stream):
                    task_id = task["task_id"]
                    if task_id not in checked or task["rl_track"] != "stem_logic_long":
                        continue
                    if task["split"] != "train" or not validate_science(task):
                        raise ValueError("expected a verified science training task")
                    row = {"task_id": task_id, "direct_answer": True, "answer": task["ground_truth"]}
                    episode = _demonstration(task, row, tokenizer, resources)
                    write(
                        "sft_science", task["source_dataset"], f"direct:{task_id}", episode.input_ids,
                        instance=task_id, template_id=task["template_id"], generated_on=task["source_date"],
                        authoring="verified_exact_value", direct_answer=True, tool_checked=False,
                        supervised_ranges=episode.supervised_ranges,
                    )

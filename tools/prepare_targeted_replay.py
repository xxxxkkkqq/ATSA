# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Prepare complete, verified 2026 H2 training examples for fixed-budget RL replay."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import csv
from datetime import date, datetime
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import tempfile

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import runtime_config as runtime
from src.rl_v3.envs import (
    MATH_STEM_SYSTEM_PROMPT, build_track_prompt_ids, parse_chatml_tool_call, render_user_prompt_for_task,
    system_prompt_for_task, validate_rl_tokenizer,
)
from src.rl_v3.targeted_replay import (
    GIT_CONTRACT_KINDS, MODEL_CHECK_LAYOUTS, PROGRAMMATIC_TEMPLATE, REPLAY_LIMIT, REPLAY_SCHEMA, TargetedReplay,
    _check_program_pairs, _check_tool_mask, _tool_assistant_spans, _transfer_template, replay_content_sha256,
)
from src.rl_v3.tasks import MODEL_CHECK_KINDS, PAIRED_REPLAY_KINDS
from src.rlvr_verifiers import _exact_final_value, extract_all_boxed
from src.sft_loss_mask import IM_END, IM_START, encode_assistant_only_episode
from tools.build_verified_rl import (
    _canonical, _digest, _problem_keys, _within, fingerprints, read_advanced_math_holdout, require_v6_manifest,
)
from tools.phase2b_sources import format_tool_call_block


MATH = {"arxivmath-0826": "2608", "arxivmath-0926": "2609", "arxivmath-1126": "2611"}
HELD_OUT = ("arxivmath-0626", "arxivmath-1026", "arxivlean-0926")
MATH_TEACHERS = {
    "openai/gpt-6-astra": "GPT-6 Astra (max)",
    "openai/gpt-6-astra-low": "GPT-6 Astra (low)",
    "openai/gpt-6-sol": "GPT-6 Sol (max)",
    "openai/gpt-61-sol": "GPT-6.1 Sol (max)",
    "openai/gpt-62-sol": "GPT-6.2 Sol (max)",
    "openai/gpt-62-astra": "GPT-6.2 Astra (max)",
    "openai/gpt-63-astra": "GPT-6.3 Astra (max)",
    "anthropic/opus_55_high": "Claude-Opus-5.5 (high)",
    "anthropic/fable_51_low": "Claude-Fable-5.1 (low)",
    "anthropic/fable_51_high": "Claude-Fable-5.1 (high)",
    "anthropic/fable_52_max": "Claude-Fable-5.2 (max)",
}
RETRY = "pb-traj-astra_6_3_high"
# Reviewed corrections in the December 12 Astra trajectories. The key includes mode
# and repository revision. The turn indexes refer to whole ChatML messages in SFT.
# In particular, exclude probes and edits that just change an expected answer.
REVIEWED_RETRIES = {
    "testgen:rs__jplot.2a54bcc": {55},  # integer pixel dimensions
    "codegen:rs__jplot.2a54bcc": {27, 55},  # HTTP framing and missing initialization
    "codegen:dundee__gdu.ede21d2": {67, 91, 99},  # path length, archive reader, mtime isolation
    "codegen:jesseduffield__lazygit.1d0db51": {71},  # repository path flags
    "codegen:burntsushi__xsv.f430466": {59},  # Rust range syntax
    "codegen:kaushiksrini__parqeye.8072121": {49},  # missing binding in fixture
    "codegen:luajit__luajit.a553b3d": {107},  # overloaded function pointer
    "testgen:oppiliappan__eva.41ae245": {41},  # numerical cross-check of 156 cases
    "testgen:foriequal0__git-trim.07c2f50": {35},  # orphan branch setup
    "codegen:lfos__calcurse.49180d5": {39},  # terminal output and screen reads
    "testgen:esubaalew__run.0fb9dec": {27, 53},  # stream encoding and invocation
}
SWE = {
    "longtail-swe-opus55": "claude-opus-5-5",
    "longtail-swe-gpt61sol": "gpt-6.1-sol",
    "longtail-swe-gpt56sol": "gpt-5.6-sol",
    "longtail-swe-gpt56luna": "gpt-5.6-luna",
}
_EXCLUDE = re.compile(
    r"(?i)</?(?:think|thought|reasoning)\b|<\|(?:im_start|im_end|endoftext|image_pad|video_pad|audio_pad)\|>|"
    r"truncated tool output|\b(?:malware|exploits?|pentest|ciphers?|decryption|encryption|cryptograph\w*|"
    r"cryptanal\w*|credentials?|passwords?|payloads?|vulnerabilit\w*|keyloggers?|backdoor|phishing|ransomware|"
    r"ssh|crypto|blake3|rsa|ed25519|blockchain|bitcoin|bioweapons?|pathogens?|virus\w*|genome\w*|"
    r"discrete logarithms?|elliptic curves?|isogenies|isogeny|lattice-based|hash functions?|gene expression|"
    r"DNA|RNA|plasmids?|bacteria\w*|CRISPR|genetic\w*|proteins?|antibod\w*)\b|"
    r"\b(?:cryptomining|secrets?|sha\d+|md5|apt-get|shortest vector|hidden number problem)\b|"
    r"\bCVE-\d|curl\s|wget\s|rm\s+-[rf]|sudo\s|https?://[^\s/]+@"
)
_EXCLUDED_PROJECTS = re.compile(
    r"(?i)blake3|filosottile__age|masscan|ripsecrets|bedtools|gromacs|seqtk|dirble|rust-ethereum|pharmaverse|"
    r"segmentio__chamber|genact|shellharden"
)
_EDIT = re.compile(r"apply_patch|write_text|sed -i |str_replace|(?:^|[;&\n])\s*patch -|cat >|\.write\(|writeFile|\btee ")
_FAILED = re.compile(
    r"(?im)^(?:Traceback \(|FAIL(?:ED)?\b|Error:|.*\b[1-9]\d* failed\b|Exit code [1-9])|"
    r"command not found|No such file or directory|AssertionError|SyntaxError|permission denied"
)
_CODE = re.compile(r"<returncode>(-?\d+)</returncode>\s*<output>(.*?)</output>", re.DOTALL)
_CALL_ID = re.compile(r"^\[id=([^\n]+)\]\n")
_TEST_COMMAND = re.compile(
    r"(?:^|[;&\n'\"|])\s*(?:time\s+)?(?:\./(?:compile\.sh|executable)\b|(?:pytest|cargo test|go test|make|rustc|gcc)\b|"
    r"python3?\s+(?:-\w+\s+)*(?:unittest|pytest|[\w./-]*(?:test|check|verif)[\w.-]*\.py|-(?:\s|$)))"
)
_RETRY_FOCUS = re.compile(
    r"[\w.-]+\.(?:py|go|cpp|hpp|c|rs|js|toml|json|sh|h|lua)\b|\./executable\b|"
    r"\b(?:test_[a-zA-Z0-9_]+|unittest|pytest|make|cargo test|go test)\b"
)
_MISSING_CONTEXT = re.compile(
    r"(?i)\\(?:includegraphics|ref|cite)\b|!\[.*?\]\(|<image>|(?:attached|provided) (?:image|figure|file)|"
    r"(?:in|see|the) fig(?:ure)?[. ~]+\d|(?:diagram|figure|image|table) (?:shown |given )?(?:above|below)|"
    r"previous (?:response|message)|earlier (?:computation|run)|that notification|timed? out|"
    r"I (?:could not|couldn't|cannot|can't|am not sure|am unsure)|less firm|I (?:guess|suspect)|"
    r"without (?:a )?(?:proof|justification)|<tool_call>|<tool_response>|"
    r"\b(?:I (?:believe|expect|think|assume|predict|am assuming|have not|haven['’]t|lack|couldn['’]t|was unable)|"
    r"I['’]m (?:assuming|not)|did not|didn['’]t|don['’]t have|do not have|no proof|not (?:a |fully |a complete )?"
    r"(?:proof|prove\w*|establish\w*|justif\w*|certain|rigorous\w*|exact|sure|check\w*)|"
    r"unprov\w*|heuristic\w*|conjectural\w*|incomplete|uncertain\w*|tentative\w*|my best|best guess|best judg\w*|"
    r"not a (?:full|complete|certified) (?:proof|verification|derivation)|not ruled out|gap in rigou?r|what is missing|"
    r"background task|wait loop|weaker spots?|only sketched|not been (?:checked|verified)|have not verified|"
    r"rather than (?:on )?a written|not a written|not a hand proof|not a pen-and-paper proof|"
    r"only numerical\w*|extrapolat\w*|from memory|not re-derived|assuming that holds)\b"
)
_CHECK = re.compile(r"(?i)\b(?:check(?:ed|ing)?|verif(?:y|ies|ied|ication)|substitut(?:e|ing|ion)|conversely)\b")


def _rows(root: Path, source: str, columns: list[str]):
    paths = sorted((root / source).rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(root / source)
    for path in paths:
        with pq.ParquetFile(path, pre_buffer=False) as parquet:
            for batch in parquet.iter_batches(batch_size=8, columns=columns, use_threads=False):
                yield from batch.to_pylist()


def _paper_id(source: str) -> str:
    paper = re.fullmatch(r"(\d{4}\.\d{5})(?:v\d+)?", source.strip())
    if not paper:
        raise ValueError(f"unrecognized arXiv source: {source}")
    return paper[1]


def _instance(sample_id: str) -> str:
    if sample_id.startswith("longtail-swe-"):
        return sample_id.split("__", 2)[-1]
    if sample_id.startswith((RETRY, "pb-traj-")):
        return sample_id.split(":", 1)[-1]
    return sample_id


def _held_out(sft: Path, evaluation: Path, root: Path) -> tuple[set, set, set]:
    instances, questions, papers = set(), set(), set()
    with evaluation.open() as stream:
        for line in stream:
            task = json.loads(line)
            instances.add(task["task_id"])
            questions.update(_problem_keys(task["prompt"]))
    val_problems = defaultdict(set)
    with (sft / "val.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            instances.add(_instance(row["sample_id"]))
            source = row["source_dataset"]
            if source.startswith(("arxivmath-", "arxivlean-", "brokenarxiv-")):
                val_problems[source].add(row["sample_id"].split(":")[1])
            # PB instructions are shared boilerplate. The revision identifies the task.
            if not source.startswith((RETRY, "pb-traj-")):
                for message in row["messages"]:
                    if message["role"] == "user":
                        questions.update(_problem_keys(message["content"]))
    for source in HELD_OUT:
        papers.update(_paper_id(row["source"]) for row in _rows(root, source, ["source"]))
    for source, problems in val_problems.items():
        found = set()
        for row in _rows(root, source, ["source", "problem_idx"]):
            key = str(row["problem_idx"])
            if key in problems:
                papers.add(_paper_id(row["source"]))
                found.add(key)
        if found != problems:
            raise ValueError(f"unresolved validation paper in {source}: {problems - found}")
    return instances, questions, papers


def _formula(value: str) -> str:
    """Compare notation only. Preserve signs, case, punctuation inside tuples and grouping."""
    value = value.strip().strip("$").removeprefix(r"\(").removeprefix(r"\[").removesuffix(r"\)").removesuffix(r"\]")
    value = re.sub(r"\\(?:(?:displaystyle|left|right|[bB]igg?[lr]?|quad|qquad)\b|[!,;: ])|\s+", "", value)
    return value.replace("−", "-").replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").rstrip(".")


def _math_sources(root: Path, excluded: set, questions: set) -> dict:
    columns = ["source", "model_config", "model_name", "problem_idx", "idx_answer", "problem", "answer",
               "parsed_answer", "gold_answer", "correct"]
    solutions = {}
    for source, month in MATH.items():
        for row in _rows(root, source, columns):
            teacher = row["model_config"]
            if row["correct"] != 1 or teacher not in MATH_TEACHERS or MATH_TEACHERS[teacher] != row["model_name"]:
                continue
            paper = _paper_id(row["source"])
            if paper in excluded or not paper.startswith(month + "."):
                continue
            problem = (row["problem"] or "").strip()
            answer = (row["answer"] or "").strip()
            if not problem or len(answer) < 480 or answer != (row["parsed_answer"] or "").strip():
                continue
            text = f"{problem}\n{answer}"
            if _EXCLUDE.search(text) or _MISSING_CONTEXT.search(text) or _problem_keys(problem) & questions:
                continue
            if answer.endswith(("...", "…", ":", ",")) or answer.count("```") % 2 or answer.count("=") < 2:
                continue
            boxes = extract_all_boxed(answer)
            gold = _formula(row["gold_answer"] or "")
            if not boxes or not gold or _formula(boxes[-1]) != gold:
                continue
            key = (source, str(row["problem_idx"]), teacher.replace("/", "_"), str(row["idx_answer"]))
            if key in solutions:
                raise ValueError(f"ambiguous math source identity {key}")
            solutions[key] = {"paper_id": paper, "problem": problem, "answer": answer, "teacher": teacher,
                              "final_box": len(boxes) == 1 and _exact_final_value(answer) == boxes[0]}
    return solutions


def _verified_repair(row: dict, teacher: str) -> dict | None:
    if (row["task_month"] not in {"2026-07", "2026-08"} or row["resolved"] != 1 or not row["model_patch"]
            or row["model"] != teacher or row["canonical_model"] != teacher.replace("5-5", "5.5")
            or row["exit_status"] not in {None, "submit"} or not row["initial_statement_matches_release"]):
        return None
    trajectory = json.loads(row["trajectory"])
    evaluation = trajectory.get("evaluation") or {}
    evidence = evaluation.get("saved_execution_evidence") or {}
    if not (
        trajectory["instance_id"] == row["instance_id"] and trajectory["trajectory_id"] == row["trajectory_id"]
        and trajectory["participant"]["model"] == teacher and evaluation.get("resolved") is True
        and evaluation.get("evaluation_matches_selected") is True
        and evidence.get("implementation_patch_applied") is True
        and not evidence.get("implementation_patch_partial", False)
        and evidence.get("test_execution_completed") is True
        and evidence.get("test_execution_timed_out") is False and evidence.get("test_exit_code") == 0
        and evidence.get("missing_graded_tests_count", 0) == 0 and evidence.get("failed_graded_tests_count", 0) == 0
    ):
        return None
    return trajectory


def _successful_edits(events: list[dict]) -> dict[str, str]:
    """The final patch may pass even when intermediate shell commands failed."""
    succeeded = {event["tool_call_id"] for event in events if event.get("tool_call_id")
                 and event["type"] == "tool_result" and event.get("status") == "success"}
    return {event["tool_call_id"]: event["input"]["command"] for event in events
            if event["type"] == "tool_call" and event.get("tool_call_id") in succeeded
            and event.get("tool") == "bash_terminal" and isinstance(event.get("input"), dict)
            and "command" in event["input"]}


def _successful_retries(messages: list[dict]) -> dict[str, str]:
    succeeded = {m["tool_call_id"] for m in messages if m["role"] == "tool"
                 and m["extra"]["status"] == "completed" and m["extra"]["returncode"] == 0}
    return {call["id"]: json.loads(call["function"]["arguments"])["command"]
            for m in messages for call in m.get("tool_calls") or []
            if call["id"] in succeeded and call["function"]["name"] == "bash"}


def _retry_date(trajectory: dict, instance: str) -> str | None:
    info = trajectory["info"]
    if (trajectory["instance_id"] != instance or info["model"] != "gpt-6.3-astra" or info["reasoning"] != "high"
            or info["exit_status"] != "ok" or info["returncode"] != 0):
        return None
    started = datetime.fromisoformat(info["started_at"])
    finished = datetime.fromisoformat(info["finished_at"])
    if started <= finished and date(2026, 7, 1) <= started.date() <= finished.date() <= date(2026, 12, 25):
        return started.date().isoformat()
    return None


def _agent_sources(root: Path, blocked: set) -> tuple[dict, dict]:
    repairs = {}
    columns = ["trajectory_id", "instance_id", "model", "canonical_model", "resolved", "model_patch",
               "task_month", "trajectory", "exit_status", "initial_statement_matches_release"]
    for source, teacher in SWE.items():
        for row in _rows(root, source, columns):
            instance = row["instance_id"]
            if instance in blocked or _EXCLUDED_PROJECTS.search(instance):
                continue
            trajectory = _verified_repair(row, teacher)
            if trajectory is None:
                continue
            project = trajectory["repository"].split("/")[-1]
            repairs[f"{source}/{row['trajectory_id']}"] = (
                instance, row["model_patch"], row["task_month"], project, _successful_edits(trajectory["events"]),
            )

    retries = {}
    with (root / RETRY / "scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            instance = row["instance_id"]
            if instance in blocked or _EXCLUDED_PROJECTS.search(instance):
                continue
            if row["model"] != "gpt-6.3-astra" or row["reasoning"] != "high":
                continue
            for mode in ("codegen", "testgen"):
                if f"{mode}:{instance}" not in REVIEWED_RETRIES:
                    continue
                if row[f"{mode}_evaluation_status"] != "complete":
                    continue
                if mode == "codegen" and float(row["codegen_score_pct"] or 0) < 90:
                    continue
                if mode == "testgen" and (float(row["testgen_validity_pct"] or 0) < 90
                                          or float(row["testgen_mutation_score_pct"] or 0) < 50):
                    continue
                name = "traj.json" if mode == "codegen" else f"{instance}.traj.json"
                path = root / RETRY / mode / instance / name
                trajectory = json.loads(path.read_bytes())
                day = _retry_date(trajectory, instance)
                if day:
                    retries[f"{RETRY}/{mode}:{instance}"] = (day, _successful_retries(trajectory["messages"]))
    return repairs, retries


def _bash_action(text: str, project: str) -> tuple[str, str] | None:
    """Render only a single complete shell call. IDs are supplied by the environment."""
    if text.count("<tool_call>") != 1 or not text.strip().endswith("</tool_call>"):
        return None
    call = parse_chatml_tool_call(text)
    if not call or call.name != "run_shell" or set(call.arguments) != {"command"}:
        return None
    command = call.arguments["command"]
    if not isinstance(command, str) or not command.strip():
        return None
    # Retain the command but bind the upstream checkout to the RL workspace.
    rendered = command
    if project:
        rendered = re.sub(rf"(?<![\w./-])/{re.escape(project)}(?![\w.-])", "/workspace", command)
    content = text.partition("<tool_call>")[0] + format_tool_call_block("bash", {"command": rendered})
    normalized = parse_chatml_tool_call(content)
    if not normalized or normalized.arguments != {"command": rendered}:
        return None
    return content, command


def _trajectory_windows(messages: list, *, retry: bool, files: set[str], successes: dict, project: str):
    """Expose the previous attempt and observation as context, supervise only the correction."""
    user = next(m["content"] for m in messages if m["role"] == "user")
    # Remove repository-independent advice from the old tool scaffold.
    user = user.partition("\n# ADDITIONAL ADVICE")[0].strip()
    if retry:
        system = (
            "Use one ChatML tool call per turn to run shell commands in /workspace:\n"
            '<tool_call>{"name":"bash","arguments":{"command":"<shell command>"}}</tool_call>\n'
            "Check the result, correct any errors and verify the change."
        )
    else:
        task = {"rl_track": "swe_workspace", "verifier_payload": {"starter_files": dict.fromkeys(files)}}
        system = system_prompt_for_task(task).replace("Inspect `solution.py`", "Inspect the repository")
    prefix = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for i in range(3, len(messages) - 1):
        before, observation, action, result = messages[i - 2 : i + 2]
        if [m["role"] for m in (before, observation, action, result)] != ["assistant", "tool"] * 2:
            continue
        if any(len(m["content"]) > 13000 for m in (before, observation, action)):
            continue
        call_id = _CALL_ID.match(result["content"])
        if not call_id or call_id[1] not in successes:
            continue
        feedback = _CALL_ID.sub("", observation["content"])
        if retry:
            previous = _CODE.fullmatch(feedback.strip())
            current = _CODE.fullmatch(_CALL_ID.sub("", result["content"]).strip())
            if not previous or int(previous[1]) == 0 or not current or int(current[1]) != 0:
                continue
            feedback = f"[exit code {previous[1]}]\n{previous[2].strip()}".strip()
        if not feedback or _FAILED.search(result["content"]):
            continue
        prior = _bash_action(before["content"], project)
        correction = _bash_action(action["content"], project)
        if not prior or not correction or prior[1] == correction[1]:
            continue
        content, command = correction
        if successes[call_id[1]] != command:
            continue
        if not retry and not (_EDIT.search(command) and any(name in command for name in files)):
            continue
        if retry:
            # Avoid rewarding a no-op or an unrelated successful command following an error.
            focus = set(_RETRY_FOCUS.findall(prior[1] + "\n" + feedback))
            if not focus.intersection(_RETRY_FOCUS.findall(command)):
                continue
            if not _EDIT.search(command) and not re.search(r"\b(?:assert|pytest|unittest|make|cargo test|go test)\b", command):
                continue
            if not _TEST_COMMAND.search(command) and not re.search(r"\bpython3?\b.*?\.py\b", command):
                continue
            if re.search(r"\|\|\s*(?:true|:)|\bexit\s+0\b|--version\b|\b(?:echo|printf)[^\n;]*\$\?", command):
                continue
        if _EXCLUDE.search("\n".join(m["content"] for m in (before, observation, action, result))):
            continue
        yield i, [*prefix, {"role": "assistant", "content": prior[0], "loss": False},
                  {"role": "tool", "content": feedback}, {"role": "assistant", "content": content}]


def _math_episode(tokenizer, item: dict, *, direct: bool):
    task = {"rl_track": "math_tir", "prompt": item["problem"], "direct_answer": direct}
    messages = [{"role": "user", "content": render_user_prompt_for_task(task)},
                {"role": "assistant", "content": item["answer"]}]
    if not direct:
        messages.insert(0, {"role": "system", "content": MATH_STEM_SYSTEM_PROMPT})
    return encode_assistant_only_episode(tokenizer, messages)


def _write_math(tokenizer, solutions: dict, rng: random.Random, write) -> None:
    """Keep whole papers on one side of replay. Prefer independently checked derivations."""
    papers = sorted(solutions)
    rng.shuffle(papers)
    sft_papers = sft_examples = 0
    for paper in papers:
        options = sorted(solutions[paper], key=lambda row: not _CHECK.search(row["answer"]))
        short = []
        for item in options:
            if not item["final_box"]:
                continue
            episode = _math_episode(tokenizer, item, direct=False)
            if len(episode.input_ids) <= REPLAY_LIMIT and sum(episode.target_mask) <= runtime.RL_MAX_TURN_TOKENS:
                short.append(item)
        # Longer proofs fit CPT only. Also reserve a quarter of the short papers for CPT.
        if short:
            sft_papers += 1
        use_sft = bool(short) and sft_papers % 4 != 0
        teachers, answers = set(), set()
        for item in short if use_sft else options:
            teacher = item["teacher"]
            model = MATH_TEACHERS[teacher].partition(" (")[0]
            answer = item["answer"]
            fingerprint = "".join(answer.split())
            if model in teachers or fingerprint in answers:
                continue
            source, sid = item["source"], item["sample_id"]
            if use_sft:
                direct = bool(sft_examples % 2)
                episode = _math_episode(tokenizer, item, direct=direct)
                write("sft_math", source, sid, episode.input_ids, teacher=teacher, paper_id=paper,
                      direct_answer=direct, supervised_ranges=episode.supervised_ranges)
                sft_examples += 1
            else:
                doc = f"Problem\n{item['problem']}\n\nSolution\n{answer}"
                ids = tokenizer.encode(doc, add_special_tokens=False) + [tokenizer.eos_token_id]
                if len(ids) > REPLAY_LIMIT:
                    continue
                write("cpt_math", source, sid, ids, teacher=teacher, paper_id=paper)
            teachers.add(model)
            answers.add(fingerprint)
            if len(teachers) == 4:
                break


def _write_record(stream, pools, pool, source, sample_id, ids, **metadata):
    record = {"source": source, "sample_id": sample_id, "offset": stream.tell() // 4,
              "tokens": len(ids), **metadata}
    stream.write(np.asarray(ids, dtype=np.uint32).tobytes())
    pools[pool].append(record)


def _base_pools(args, tok, rng, stream):
    sft = args.corpus_dir / "sft"
    blocked, questions, papers = _held_out(sft, args.eval_jsonl, args.sources_dir)
    math = _math_sources(args.sources_dir, papers, questions)
    repairs, retries = _agent_sources(args.sources_dir, blocked)
    print(f"Verified sources before joining training rows: math={len(math)} repairs={len(repairs)} "
          f"retry_trajectories={len(retries)}", flush=True)
    pools = defaultdict(list)
    solutions = defaultdict(list)
    patches = set()
    actions = set()
    domain_counts = Counter()
    write = partial(_write_record, stream, pools)
    for path in sorted(sft.glob("train_b_*.jsonl")):
        with path.open("rb") as rows:
            for raw in rows:
                row = json.loads(raw)
                sid, source = row["sample_id"], row["source_dataset"]
                if source not in MATH and sid not in repairs and sid not in retries:
                    continue
                if not sid.startswith(source + "/"):
                    raise ValueError(f"source identity mismatch: {sid}")
                messages = row["messages"]
                user = next(m["content"] for m in messages if m["role"] == "user")
                if source in MATH:
                    _, problem, teacher, attempt, _ = sid.split(":")
                    item = math.get((source, problem, teacher, attempt))
                    if not item or item["problem"] not in user or messages[-1]["role"] != "assistant":
                        continue
                    if item["answer"] not in messages[-1]["content"]:
                        continue
                    solutions[item["paper_id"]].append({**item, "sample_id": sid, "source": source})
                    continue
                if _EXCLUDE.search(sid) or _EXCLUDE.search(user) or _problem_keys(user) & questions:
                    continue
                files = set()
                if sid in repairs:
                    instance, patch, month, project, successes = repairs[sid]
                    if _EXCLUDE.search(patch) or "@@" not in patch:
                        continue
                    files = {Path(name).name for name in re.findall(r"(?m)^\+\+\+ b/(.+)$", patch)
                             if Path(name).suffix.lower() not in (".md", ".rst", ".txt")}
                    if not files:
                        continue
                    evidence = {"teacher": SWE[source], "task_month": month, "instance": instance}
                    if patch not in patches and len(patch) <= 20000 and domain_counts["cpt_patch", instance] < 4:
                        tokens = tok.encode(patch, add_special_tokens=False) + [tok.eos_token_id]
                        if len(tokens) <= REPLAY_LIMIT:
                            write("cpt_patch", source, sid, tokens, **evidence)
                            domain_counts["cpt_patch", instance] += 1
                            patches.add(patch)
                else:
                    instance = _instance(sid)
                    project = ""
                    day, successes = retries[sid]
                    evidence = {"teacher": "gpt-6.3-astra", "run_date": day, "instance": instance}
                retry = sid in retries
                pool = "sft_retry" if retry else "sft_edit"
                for position, window in _trajectory_windows(
                    messages, retry=retry, files=files, successes=successes, project=project,
                ):
                    if retry and position not in REVIEWED_RETRIES[sid.split("/", 1)[1]]:
                        continue
                    if domain_counts[pool, instance] >= 4:
                        break
                    action = window[-1]["content"]
                    if action in actions:
                        continue
                    episode = encode_assistant_only_episode(tok, window)
                    if len(episode.input_ids) > REPLAY_LIMIT or sum(episode.target_mask) > runtime.RL_MAX_TURN_TOKENS:
                        continue
                    write(pool, source, sid, episode.input_ids, **evidence,
                          turn=position, supervised_ranges=episode.supervised_ranges)
                    domain_counts[pool, instance] += 1
                    actions.add(action)
                    if not retry:
                        break
        print(path.name, {k: len(v) for k, v in pools.items()}, flush=True)
    _write_math(tok, solutions, rng, write)
    if args.verified_demos:
        from tools.verified_rl_demos import write_verified_demos

        write_verified_demos(args.verified_demos, args.eval_jsonl.parent, tok, write)
    for rows in pools.values():
        rng.shuffle(rows)
    return pools


_HARNESS_SIZES = {
    "sft_math": 74, "cpt_math": 95, "sft_edit": 122, "sft_retry": 226, "cpt_patch": 99,
    "sft_graph": 144, "cpt_graph": 72, "sft_quantitative": 192, "cpt_quantitative": 96,
    "sft_science": 208, "cpt_science": 80,
}
_EXACT_REPAIR_COUNTS = {
    ("sft_quantitative", "exact_tool"): 48, ("cpt_quantitative", "exact_check_cpt"): 24,
    ("sft_science", "exact_tool"): 40, ("cpt_science", "exact_check_cpt"): 20,
    ("sft_edit", "git_first_fix"): 18, ("cpt_patch", "git_patch"): 18,
}

# Digest canonical JSON excluding only local path fields. R10 and R11 have no
# internal checksums and V5 and V6 share the same evaluation file.
_R10_MANIFEST_SHA256 = "59cc6675ff1a9eab58bddf84bd284fcfe8b4f277721d0121297d5ea3de0fee15"
_R10_TOKENS_SHA256 = "9fc57fff39f16d1dce3483168bcdda566e1b835836c90bdb6f32aebe8fb4cfce"
_R11_MANIFEST_SHA256 = "bf9e5ab9ae54edb16d1a6dba337f5e6338c3ced5177c6ad809ee8e9ec6653709"
_R11_TOKENS_SHA256 = "be19c86acceacf508c9201b56f385c4d6cb5d545ce4b3efacaebfc4364eb9ed2"
_R12_CONTENT_SHA256 = "31206d704d9d5d56d7807b26a55eda82e51ac5d777043fa18e56ba5963e2db51"


def _pool_counts(pools: dict) -> dict:
    return {k: {"examples": len(rows), "tokens": sum(r["tokens"] for r in rows),
                "distinct_tasks": len({r.get("paper_id") or r["instance"] for r in rows})}
            for k, rows in pools.items()}


def _checked_template(row: dict, generated_on: str = "2026-12-26") -> bool:
    return (row.get("authoring") == PROGRAMMATIC_TEMPLATE and row.get("generated_on") == generated_on
            and row.get("tool_checked") is True and "teacher" not in row and "original_teacher" not in row)


def _require_harness_base(release: Path, base: TargetedReplay, original: dict, tok, *,
                          with_exact: bool = False, with_calculations: bool = False) -> None:
    """Require all earlier pools and match the harness jobs to the admitted training split."""
    from tools.verified_rl_harness import _select as select_harness

    expected = _HARNESS_SIZES.copy()
    stage = "harness"
    if with_exact or with_calculations:
        stage = "exact tool and repair"
        for (pool, _), count in _EXACT_REPAIR_COUNTS.items():
            expected[pool] += count
    exact_sizes = expected.copy()
    if with_calculations:
        stage = "checked calculation"
        for (pool, kind), count in _EXACT_REPAIR_COUNTS.items():
            if kind in ("exact_tool", "exact_check_cpt"):
                expected[pool] += count
    if (original.get("seed") != 20261226 or original["pools"] != base.pools
            or {k: len(rows) for k, rows in base.pools.items()} != expected
            or original.get("counts") != _pool_counts(base.pools)):
        raise ValueError(f"expected the complete December 26 {stage} replay release")

    spans = []
    harness = {}
    for name, rows in base.pools.items():
        # Different supervised turns of one trajectory may share a sample ID.
        if len({(r["sample_id"], r.get("turn")) for r in rows}) != len(rows):
            raise ValueError(f"duplicate replay identity in {name}")
        for row in rows:
            spans.append((row["offset"], row["tokens"]))
            kind = row.get("recovery_kind")
            if kind in ("ood_clean", "ood_repair", "ood_cpt"):
                harness[name, kind, row["sample_id"]] = row
    start = 0
    for offset, size in sorted(spans):
        if offset != start:
            raise ValueError("non-contiguous harness replay records")
        start += size
    if start != len(base.tokens) or len(harness) != 162:
        raise ValueError("incomplete harness replay coverage")

    for _, task, kind in select_harness(release):
        pool = "cpt_patch" if kind == "ood_cpt" else "sft_retry"
        row = harness.pop((pool, kind, task["task_id"]), {})
        spec = task["ood_harness"]
        if (not _checked_template(row) or row.get("instance") != task["task_id"]
                or row.get("source") != task["source_dataset"] or row.get("track") != task["rl_track"]
                or row.get("template_id") != task["template_id"] or row.get("generation") != task["generation"]
                or row.get("protocol") != spec["protocol"] or row.get("os_persona") != spec["os_persona"]):
            raise ValueError(f"missing or mismatched harness demonstration: {task['task_id']}")
    if harness:
        raise ValueError("unexpected harness demonstrations")
    if with_exact or with_calculations:
        additions = {pool: rows[_HARNESS_SIZES[pool]:exact_sizes[pool]] for pool, rows in base.pools.items()}
        prior_ids = {row["sample_id"] for pool, rows in base.pools.items() for row in rows[:_HARNESS_SIZES[pool]]}
        _check_exact_and_repair(additions, base, prior_ids)
        _check_repair_sources(Path(original["eval_jsonl"]).parent, base)
    if with_calculations:
        calculations = {pool: rows[exact_sizes[pool]:] for pool, rows in base.pools.items()}
        _check_calculations(calculations, base)
        for rows in calculations.values():
            for row in rows:
                start = row["offset"]
                _check_tool_targets(tok, base.tokens[start:start + row["tokens"]].tolist(), row)


def _check_repair_sources(source: Path, base: TargetedReplay) -> None:
    """Match the inherited repairs against their own release, not a larger Git practice set."""
    from src.rl_v3.tasks import TIER_FILES
    from tools.verified_rl_repairs import _eligible, _PROVENANCE

    repairs = {}
    for filename in TIER_FILES.values():
        with (source / "train" / filename).open() as stream:
            for task in map(json.loads, stream):
                if _eligible(task):
                    repairs[task["task_id"]] = task
    edits = {
        row["instance"] for row in base.pools["sft_edit"]
        if row.get("recovery_kind") in ("clean_repair", "git_first_fix")
    }
    covered = {
        row[key] for rows in base.pools.values() for row in rows for key in ("instance", "sample_id")
        if row.get(key, "").startswith("git_fix_")
    }
    if len(edits) != 42 or edits != repairs.keys() or covered != edits:
        raise ValueError("expected the original 42 verified Git repairs")
    for pool in ("sft_edit", "cpt_patch"):
        for row in base.pools[pool][_HARNESS_SIZES[pool]:]:
            task = repairs[row["instance"]]
            if row["source"] != task["source_dataset"] or any(row.get(k) != task[k] for k in _PROVENANCE):
                raise ValueError(f"mismatched Git source for {row['instance']}")


def _check_exact_and_repair(additions: dict, base: TargetedReplay, previous_ids: set[str]) -> None:
    counts = Counter((pool, row.get("recovery_kind")) for pool, rows in additions.items() for row in rows)
    if counts != _EXACT_REPAIR_COUNTS:
        raise ValueError(f"unexpected exact tool and repair replay counts: {counts}")

    repairs = defaultdict(set)
    for pool, rows in additions.items():
        originals = {r["sample_id"]: r for r in base.pools[pool] if r.get("tool_checked") is False}
        for row in rows:
            kind, instance = row["recovery_kind"], row["instance"]
            if not _checked_template(row):
                raise ValueError(f"invalid template provenance for {row['sample_id']}")
            if kind in ("git_first_fix", "git_patch"):
                if (row["sample_id"] != f"recovery:{kind}:{instance}" or instance in previous_ids
                        or row.get("track") != "swe_workspace" or row.get("source_kind") != "upstream_git_fix"
                        or row.get("h2_eligible") is not True):
                    raise ValueError(f"invalid or repeated repair task: {instance}")
                repairs[kind].add((instance, row["source"], row["source_commit"], row["template_id"]))
            else:
                original = originals.get(instance)
                if (not original or row["sample_id"] != f"{kind}:{instance}" or original["instance"] != instance
                        or row["source"] != original["source"] or row.get("original_source") != original["source"]
                        or row.get("template_id") != original["template_id"]
                        or row.get("track") != original["template_id"].partition(".")[0]
                        or row.get("source_date") != original["generated_on"]):
                    raise ValueError(f"invalid exact tool source in {pool}: {instance}")
    if repairs["git_first_fix"] != repairs["git_patch"]:
        raise ValueError("repair demonstrations and patch documents must cover the same tasks")


def _check_calculations(additions: dict, base: TargetedReplay) -> None:
    """Keep new examples inside existing training coverage and separate by problem family."""
    from tools import verified_rl_quantitative, verified_rl_science

    expected = {}
    for topic, families in (
        ("quantitative", verified_rl_quantitative._FAMILIES),
        ("science", verified_rl_science._FAMILIES),
    ):
        for family in families:
            expected[f"sft_{topic}", family, "checked_calculation"] = 4
            expected[f"sft_{topic}", family, "correct_calculation"] = 4
            expected[f"cpt_{topic}", family, "calculation_cpt"] = 4
    used = {
        row["instance"] for rows in base.pools.values() for row in rows
        if row.get("recovery_kind") in ("exact_tool", "exact_check_cpt")
    }
    counts = Counter()
    for pool, rows in additions.items():
        originals = {r["instance"]: r for r in base.pools.get(pool, ()) if _transfer_template(pool, r)}
        for row in rows:
            instance, kind = row["instance"], row.get("recovery_kind")
            original = originals.get(instance)
            if (not original or instance in used or not _checked_template(row)
                    or row["sample_id"] != f"{kind}:{instance}" or row["source"] != original["source"]
                    or row.get("original_source") != original["source"]
                    or row.get("source_kind") != "derived_" + pool.partition("_")[2]
                    or row.get("source_date") != original["generated_on"]
                    or row.get("template_id") != original["template_id"]
                    or row.get("track") != original["template_id"].partition(".")[0]):
                raise ValueError(f"invalid or repeated calculation source in {pool}: {instance}")
            used.add(instance)
            counts[pool, row["template_id"].rsplit(".", 1)[1], kind] += 1
            if pool.startswith("sft_"):
                targets = row.get("supervised_ranges", ())
                if (len(targets) != 2 or targets[0][1] > targets[1][0]
                        or row.get("direct_answer") is not False):
                    raise ValueError(f"incomplete calculation supervision for {instance}")
                if kind == "correct_calculation":
                    failures = row.get("failure_ranges", ())
                    if (len(failures) != 1 or row.get("failure_origin") != "wrong_model"
                            or not 0 < failures[0][0] < failures[0][1] < targets[0][0]
                            or row.get("failure_tokens") != [failures[0][1] - failures[0][0]]):
                        raise ValueError(f"invalid masked calculation failure for {instance}")
    if counts != expected:
        raise ValueError(f"unexpected checked calculation replay counts: {counts}")


def _require_training_extension(release: Path, previous: Path, *, count: int, eligible, label: str) -> tuple[dict, dict]:
    """Check the entire prefix and the exact admitted suffix of every training tier."""
    from src.rl_v3.tasks import TIER_FILES, load_admitted_manifest
    from tools.build_verified_rl import FILES, _statistics

    parent = load_admitted_manifest(previous)
    current = load_admitted_manifest(release)
    extension = current.get("extension", {})
    if (set(parent["files"]) != set(FILES) or current["files"].keys() != parent["files"].keys()
            or extension.get("base_files") != parent["files"] or current["settings"] != parent["settings"]
            or current["files"]["eval.jsonl"] != parent["files"]["eval.jsonl"] or current["eval"] != parent["eval"]):
        raise ValueError(f"expected the same base files, settings and fixed evaluation for {label} extension")

    # Preserve task order within every tier. A new manifest alone cannot attest to the old prefix.
    additions = []
    for name in TIER_FILES.values():
        with (previous / "train" / name).open("rb") as old, (release / "train" / name).open("rb") as new:
            for line in old:
                if new.readline() != line:
                    raise ValueError(f"{label} extension changed the original training rows in {name}")
            for task in map(json.loads, new):
                if len(additions) >= count or not eligible(task):
                    raise ValueError(f"unexpected {label} extension task in {name}: {task['task_id']}")
                additions.append(task)

    added = _statistics(additions)
    if len(additions) != count or extension.get("added") != added:
        raise ValueError(f"expected the verified {count}-{label} extension")
    expected = {}
    for key, delta in added.items():
        prior = parent["train"][key]
        if isinstance(delta, dict):
            expected[key] = dict(Counter(prior) + Counter(delta))
        else:
            expected[key] = prior + delta
    if current["train"] != expected:
        raise ValueError(f"incorrect training statistics for {label} extension")
    return parent, current


def _require_project_extension(release: Path, previous: Path) -> None:
    """Use the Git-only extension of the release that supplied the checked calculations."""
    from tools.verified_rl_repairs import _eligible

    _, current = _require_training_extension(release, previous, count=22, eligible=_eligible, label="project")
    if current["train"]["by_origin"].get("upstream_git_fix") != 80:
        raise ValueError("incorrect training statistics for project extension")


def _require_advanced_math_base(evaluation: Path, original: dict, base: TargetedReplay) -> list[dict]:
    from tools.verified_rl_advanced_math import RL_COUNT, validate_advanced_math

    if (base.content_sha256 != _R12_CONTENT_SHA256 or original.get("pools") != base.pools
            or not isinstance(original.get("eval_jsonl"), str)):
        raise ValueError("expected the complete R12 balanced model check replay")
    parent_eval = Path(original["eval_jsonl"])
    if parent_eval.name != "eval.jsonl" or evaluation.name != "eval.jsonl":
        raise ValueError("advanced math requires the original fixed evaluation file")
    parent, current = _require_training_extension(
        evaluation.parent, parent_eval.parent, count=RL_COUNT, eligible=validate_advanced_math, label="advanced math",
    )
    require_v6_manifest(parent)
    return read_advanced_math_holdout(evaluation.parent, current)


_TOOL_LAYOUTS = {
    "advanced_math": (2, (), None),
    "checked_calculation": (2, (), None),
    "correct_calculation": (3, (0,), "wrong_model"),
    "python_short": (2, (), None),
    "python_retry": (3, (0,), "python_exception"),
    "module_edit_retry": (9, (1,), "edit_no_match"),
    "module_partial_retry": (8, (2,), "partial_public_test"),
    "program_repair": (3, (0,), "python_exception"),
    "module_transfer_clean": (8, (0,), "initial_public_test"),
    "module_transfer_retry": (9, (0, 3), "partial_public_test"),
    **MODEL_CHECK_LAYOUTS,
}


def _check_tool_targets(tok, ids, row: dict, plan=None) -> None:
    """Reconstruct complete assistant turns and exclude every failed action including its close."""
    kind = row["recovery_kind"]
    if kind.endswith("_cpt"):
        if any(key in row for key in ("supervised_ranges", "failure_ranges", "failure_origin", "failure_tokens")):
            raise ValueError("unexpected turn labels on a CPT document")
        return
    if kind in GIT_CONTRACT_KINDS:
        if plan is None:
            raise ValueError("expected a Git contract action plan")
        turns, failed, origin = plan.turns, plan.masked, plan.origin
    else:
        turns, failed, origin = _TOOL_LAYOUTS[kind]
    headers = {role: tuple(tok.encode(f"{IM_START}{role}\n", add_special_tokens=False))
               for role in ("system", "user", "assistant", "tool")}
    end = tok.convert_tokens_to_ids(IM_END)
    newline = tuple(tok.encode("\n", add_special_tokens=False))
    spans = _tool_assistant_spans(ids, headers, end, newline)
    if len(spans) != turns:
        raise ValueError(f"unexpected number of actions for {kind}")
    _check_tool_mask(row, spans, failed, origin)


def _require_v6_base(evaluation: Path, original: dict, base: TargetedReplay, *, model_check: bool) -> None:
    """Pin the published records, masks, order and tokens, independently of local paths."""
    from src.rl_v3.tasks import load_admitted_manifest

    if model_check:
        version, manifest_digest, token_digest = "R11 program repair", _R11_MANIFEST_SHA256, _R11_TOKENS_SHA256
    else:
        version, manifest_digest, token_digest = "R10 tool recovery", _R10_MANIFEST_SHA256, _R10_TOKENS_SHA256
    replay = original.copy()
    parent_eval = replay.pop("eval_jsonl", None)
    if (not isinstance(parent_eval, str) or replay.get("pools") != base.pools
            or _digest(_canonical(replay)) != manifest_digest
            or hashlib.sha256(base.tokens).hexdigest() != token_digest):
        raise ValueError(f"expected the complete {version} replay release")
    # Validate both sets of training shards if the parent came from an equivalent copy.
    for path in {evaluation, Path(parent_eval)}:
        if path.name != "eval.jsonl":
            raise ValueError("replay extension requires the V6 eval.jsonl")
        require_v6_manifest(load_admitted_manifest(path.parent))


def _fixed_fingerprints(release: Path) -> set:
    held_out = set()
    with (release / "eval.jsonl").open() as stream:
        for task in map(json.loads, stream):
            held_out.update(fingerprints(task))
    return held_out


def _write_tool_recovery(release: Path, base: TargetedReplay, tok, write) -> None:
    from tools import verified_rl_module_retry, verified_rl_python_retry

    # The new numerical problems exist only in replay. Match them against the
    # deterministic generator and the fixed evaluation before publication.
    held_out = _fixed_fingerprints(release)
    expected = {}
    for pool, kind, task, _, error in verified_rl_python_retry._examples():
        if held_out.intersection(fingerprints(task)):
            raise ValueError("Python recovery overlaps the fixed evaluation")
        expected[task["task_id"]] = (pool, kind, task, error)

    # Reuse the 48 demonstrated projects. Leave all other projects for practice.
    for position, (_, task, sft) in enumerate(verified_rl_module_retry._projects(release, base)):
        pool, kind = "cpt_patch", "module_check_cpt"
        if sft:
            pool = "sft_retry"
            kind = "module_edit_retry" if position % 2 == 0 else "module_partial_retry"
        expected[task["task_id"]] = (pool, kind, task, None)
    counts = Counter(kind for _, kind, _, _ in expected.values())
    if counts != {"python_short": 48, "python_retry": 48, "python_short_cpt": 48,
                  "module_edit_retry": 16, "module_partial_retry": 16, "module_check_cpt": 16}:
        raise ValueError(f"unexpected tool recovery counts: {counts}")
    writers = (verified_rl_python_retry.write_python_retry_demos, verified_rl_module_retry.write_module_retry_demos)
    _write_tool_examples(release, base, tok, write, expected, writers)


def _write_program_repair(release: Path, base: TargetedReplay, tok, write) -> None:
    from tools import verified_rl_module_transfer, verified_rl_program_repair

    examples = [(pool, kind, task, error) for pool, kind, task, _, error in verified_rl_program_repair._examples()]
    examples.extend((pool, kind, task, None) for pool, kind, task in verified_rl_module_transfer._examples())
    counts = Counter((pool, kind) for pool, kind, _, _ in examples)
    if counts != {("sft_quantitative", "program_repair"): 36, ("sft_science", "program_repair"): 36,
                  ("sft_edit", "module_transfer_clean"): 16, ("sft_retry", "module_transfer_retry"): 8,
                  ("cpt_patch", "module_transfer_cpt"): 12}:
        raise ValueError(f"unexpected program repair counts: {counts}")

    writers = (
        verified_rl_program_repair.write_program_repair_demos,
        verified_rl_module_transfer.write_module_transfer_demos,
    )
    _write_tool_examples(release, base, tok, write, _index_examples(release, examples), writers)


def _index_examples(release: Path, examples, *, probes=()) -> dict:
    """Admit distinct problems or exact copies of selected Git training tasks."""
    from src.rl_v3.tasks import TIER_FILES

    held_out = _fixed_fingerprints(release)
    for probe in probes:
        held_out.update(fingerprints(probe))
    blocked = set()
    git_tasks = {}
    for filename in TIER_FILES.values():
        with (release / "train" / filename).open() as stream:
            for task in map(json.loads, stream):
                # Training and demonstration instances share these seven families.
                if task.get("source_kind") == "advanced_math":
                    blocked.update(_within(fingerprints(task)))
                    continue
                blocked.add(("id", _digest(task["task_id"])))
                blocked.update(_problem_keys(task["prompt"]))
                if task.get("source_kind") == "upstream_git_fix":
                    git_tasks[task["task_id"]] = task
    expected = {}
    for pool, kind, task, error in examples:
        instance = task["task_id"]
        sample_id = f"{kind}:{instance}"
        keys = fingerprints(task)
        if sample_id in expected or task.get("split") != "train" or held_out.intersection(keys):
            raise ValueError(f"duplicate or held-out replay task: {sample_id}")
        if kind in GIT_CONTRACT_KINDS:
            if _canonical(task) != _canonical(git_tasks.get(instance)):
                raise ValueError(f"Git contract task differs from V6: {instance}")
        else:
            if blocked.intersection(keys):
                raise ValueError(f"duplicate replay problem: {instance}")
            # Instances in the same family deliberately share a template and question shape.
            blocked.update(_within(keys))
        expected[sample_id] = (pool, kind, task, error)
    return expected


def _write_model_check(release: Path, base: TargetedReplay, tok, write) -> None:
    from tools import verified_rl_git_contract, verified_rl_model_check, verified_rl_python_retry

    examples = []
    counts = Counter()
    for pool, kind, task, problem, error in verified_rl_model_check._examples():
        if (task.get("source_dataset") != verified_rl_model_check.SOURCE or task.get("source_date") != "2026-12-27"
                or task.get("task_id") != f"{task['pair_id']}:{task['target_index']}"
                or task["task_id"] != f"{task['source_dataset']}:{task['source_id']}"
                or task.get("model_error") != problem.model_error or bool(problem.model_error) != (kind == "model_check")
                or (kind == "model_confirm" and "model_error" in task)):
            raise ValueError(f"invalid model check source: {task['task_id']}")
        counts[pool, kind, task["template_id"], task["rl_track"], task["difficulty_tier"]] += 1
        examples.append((pool, kind, task, error))
    expected_counts = {
        (f"sft_{topic}", kind, f"{track}.{topic}.{family}", track, tier): count
        for family, (track, topic, tier, _) in verified_rl_python_retry._FAMILIES.items()
        for kind, count in (("model_check", 8), ("model_confirm", 4))
    }
    if len(examples) != 72 or counts != expected_counts:
        raise ValueError(f"unexpected model check template counts: {counts}")

    demonstrated = {row["instance"] for row in base.pools["sft_edit"]
                    if row.get("recovery_kind") in ("clean_repair", "git_first_fix")}
    plans = {}
    contracts = defaultdict(set)
    for pool, kind, task, plan, error in verified_rl_git_contract._examples(release, base):
        instance = task["task_id"]
        contracts[pool, kind].add(instance)
        plans[f"{kind}:{instance}"] = plan
        examples.append((pool, kind, task, error))
    direct = contracts["sft_edit", "git_contract"]
    retries = contracts["sft_retry", "git_contract_retry"]
    if len(plans) != 32 or len(direct) != 22 or len(retries) != 10 or not retries <= direct <= demonstrated:
        raise ValueError("expected 22 demonstrated Git contracts and 10 retries")

    writers = (verified_rl_model_check.write_model_check_demos, verified_rl_git_contract.write_git_contract_demos)
    _write_tool_examples(release, base, tok, write, _index_examples(release, examples), writers, git_plans=plans)


def _write_advanced_math(release: Path, base: TargetedReplay, tok, write, probes: list[dict]) -> None:
    from tools.verified_rl_advanced_math import advanced_math_demos, write_advanced_math_demos

    examples = [("sft_math", "advanced_math", task, None) for task in advanced_math_demos()]
    if not examples or any(task.get("math_role") != "demo" for _, _, task, _ in examples):
        raise ValueError("expected separately parameterized math demonstrations")
    expected = _index_examples(release, examples, probes=probes)
    _write_tool_examples(release, base, tok, write, expected, [write_advanced_math_demos])


def _write_tool_examples(release, base, tok, write, expected, writers, *, git_plans=None) -> None:
    from src.rl_v3.rollout import task_turn_tokens
    from tools.verified_rl_repairs import _PROVENANCE

    order = iter(expected.values())

    def checked_write(pool, source, sample_id, ids, **row):
        instance = row.get("instance")
        example = next(order, None)
        if example is None:
            raise ValueError(f"invalid or repeated tool recovery instance: {instance}")
        target, kind, task, error = example
        contract = kind in GIT_CONTRACT_KINDS
        use_v2 = kind in MODEL_CHECK_KINDS or contract or kind == "advanced_math"
        generated_on = "2026-12-27" if use_v2 else "2026-12-26"
        policy = "task-v2" if use_v2 else "task"
        limit = task_turn_tokens(task, REPLAY_LIMIT, policy) if pool.startswith("sft_") else None
        if (not _checked_template(row, generated_on) or pool != target or row.get("recovery_kind") != kind
                or instance != task["task_id"]
                or sample_id != f"{kind}:{instance}" or source != task["source_dataset"]
                or row.get("source_kind") != task.get("source_kind", "generated_multifile")
                or row.get("source_date") != task.get("source_date", "2026-12-25")
                or row.get("track") != task["rl_track"] or row.get("template_id") != task["template_id"]
                or type(row.get("difficulty_tier")) is not int or row["difficulty_tier"] != task["difficulty_tier"]
                or row.get("error_type") != error or row.get("pair_id") != task.get("pair_id")
                or _canonical(row.get("generation")) != _canonical(task.get("generation"))
                or _canonical(row.get("target_index")) != _canonical(task.get("target_index"))
                or row.get("turn_limit") != limit
                or row.get("original_source") != (source if "generation" in task else None)):
            raise ValueError(f"invalid tool recovery provenance: {instance}")
        if use_v2:
            prompt = build_track_prompt_ids(tok, task)
            if (list(ids[:len(prompt)]) != prompt or "error_type" in row
                    or ("model_error" in row) != (kind == "model_check")
                    or row.get("model_error") != task.get("model_error")):
                raise ValueError(f"invalid tool prompt or error: {instance}")
        if kind == "advanced_math" and (row.get("capability_level") != task["capability_level"]
                                        or row.get("template_author") != task["template_author"]):
            raise ValueError(f"invalid advanced math level or provenance: {instance}")
        if contract and any(_canonical(row.get(key)) != _canonical(task[key]) for key in _PROVENANCE):
            raise ValueError(f"invalid Git contract provenance: {instance}")
        _check_tool_targets(tok, ids, row, git_plans.get(sample_id) if git_plans else None)
        write(pool, source, sample_id, ids, **row)

    for writer in writers:
        writer(release, base, tok, checked_write)
    if next(order, None) is not None:
        raise ValueError("missing tool recovery examples")


def _interleave_model_pairs(pool: str, rows: list[dict]) -> list[dict]:
    """Order whole pairs in the manifest after writing their tokens in source order."""
    _check_program_pairs(pool, rows)
    pairs = defaultdict(deque)
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        pairs[first["template_id"], first["recovery_kind"]].append((first, second))

    # Each family has four corrections and two confirmations. Rotate the families
    # through a fixed confirmation slot so every third pair confirms a draft.
    families = deque(dict.fromkeys(row["template_id"] for row in rows))
    confirm_slot = 0 if pool == "sft_science" else 1
    ordered = []
    while len(ordered) < len(rows):
        for slot, family in enumerate(families):
            kind = "model_confirm" if slot == confirm_slot else "model_check"
            ordered.extend(pairs[family, kind].popleft())
        families.rotate(-1)
    return ordered


def _extended_pools(args, tok, rng, stream):
    base = TargetedReplay(args.extend_dir, tok.eos_token_id)
    original = json.loads((args.extend_dir / "manifest.json").read_bytes())
    release = args.eval_jsonl.parent
    evaluation = args.eval_jsonl.read_bytes()
    program_repair = getattr(args, "program_repair", False)
    model_check = getattr(args, "model_check", False)
    advanced_math = getattr(args, "advanced_math", False)
    if advanced_math:
        probes = _require_advanced_math_base(args.eval_jsonl, original, base)
    elif program_repair or model_check:
        _require_v6_base(args.eval_jsonl, original, base, model_check=model_check)
    elif Path(original["eval_jsonl"]).read_bytes() != evaluation:
        raise ValueError("extend a replay release with the same fixed evaluation")
    # Use the loader's normalized metadata for both stage detection and the published prefix.
    kinds = {row["recovery_kind"] for rows in base.pools.values() for row in rows if "recovery_kind" in row}
    exact_and_repair = getattr(args, "exact_tools_and_repairs", False)
    calculations = getattr(args, "checked_calculations", False)
    recovery = getattr(args, "tool_recovery", False)
    later_stage = program_repair or model_check or advanced_math
    if not (calculations or recovery or later_stage) and kinds.intersection(
        kind for _, kind in _EXACT_REPAIR_COUNTS
    ):
        raise ValueError("replay release already contains exact tool or repair demonstrations")
    if exact_and_repair or calculations or recovery:
        if (release / "eval.jsonl").read_bytes() != evaluation:
            raise ValueError("training release has a different evaluation")
        _require_harness_base(release, base, original, tok, with_exact=calculations, with_calculations=recovery)
        if recovery:
            _require_project_extension(release, Path(original["eval_jsonl"]).parent)
    elif not later_stage and kinds & {"ood_clean", "ood_repair", "ood_cpt"}:
        raise ValueError("replay release already contains harness demonstrations")
    stream.write(base.tokens.tobytes())
    previous_ids = {r["sample_id"] for rows in base.pools.values() for r in rows}
    additions = defaultdict(list)
    write = partial(_write_record, stream, additions)
    if advanced_math:
        _write_advanced_math(release, base, tok, write, probes)
    elif model_check:
        _write_model_check(release, base, tok, write)
    elif program_repair:
        _write_program_repair(release, base, tok, write)
    elif recovery:
        _write_tool_recovery(release, base, tok, write)
    elif calculations:
        from tools.verified_rl_checked_calc import write_checked_calculations

        write_checked_calculations(release, base, tok, write)
        _check_calculations(additions, base)
    elif exact_and_repair:
        from tools.verified_rl_exact_tools import write_exact_tool_demos
        from tools.verified_rl_repairs import write_repair_demos

        write_exact_tool_demos(release, base, tok, write)
        write_repair_demos(release, base, tok, write)
        _check_exact_and_repair(additions, base, previous_ids)
    elif base.has_transfer and kinds & {"clean_repair", "repeat_error", "turn_limit"}:
        from tools.verified_rl_harness import write_harness_demos

        if (release / "eval.jsonl").read_bytes() != evaluation:
            raise ValueError("harness training release has a different evaluation")
        write_harness_demos(release, tok, write)
        counts = Counter((name, row["recovery_kind"]) for name, rows in additions.items() for row in rows)
        if counts != {("sft_retry", "ood_clean"): 54, ("sft_retry", "ood_repair"): 54, ("cpt_patch", "ood_cpt"): 54}:
            raise ValueError(f"unexpected harness replay counts: {counts}")
    elif base.has_transfer:
        from tools.verified_rl_demos import write_direct_science
        from tools.verified_rl_multifile import write_multifile_demos
        from tools.verified_rl_recovery import write_recovery_demos

        write_recovery_demos(release, args.extend_dir, tok, write)
        write_direct_science(release, tok, base.pools["sft_science"], write)
        write_multifile_demos(release, tok, write)
    else:
        from tools.verified_rl_demos import write_transfer_demos

        write_transfer_demos(release, tok, rng, previous_ids, write)
    for name, rows in additions.items():
        for row in rows:
            if row["sample_id"] in previous_ids:
                raise ValueError(f"duplicate replay extension example in {name}")
            previous_ids.add(row["sample_id"])
        kind = rows[0].get("recovery_kind")
        if kind in MODEL_CHECK_KINDS:
            rows = _interleave_model_pairs(name, rows)
        elif kind not in PAIRED_REPLAY_KINDS and kind != "advanced_math":
            rng.shuffle(rows)
        base.pools.setdefault(name, []).extend(rows)
    return base.pools


def prepare(args: argparse.Namespace, out: Path) -> dict:
    if getattr(args, "advanced_math", False) and (not args.extend_dir or args.seed != 20261227):
        raise ValueError("--advanced-math requires --extend-dir and --seed 20261227")
    if getattr(args, "model_check", False) and (not args.extend_dir or args.seed != 20261227):
        raise ValueError("--model-check requires --extend-dir and --seed 20261227")
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=True, local_files_only=True)
    validate_rl_tokenizer(tok, args.tokenizer_dir)
    rng = random.Random(args.seed)
    with (out / "tokens.bin").open("xb") as stream:
        build = _extended_pools if args.extend_dir else _base_pools
        pools = build(args, tok, rng, stream)
    counts = _pool_counts(pools)
    manifest = {"schema": REPLAY_SCHEMA, "eos_id": tok.eos_token_id, "seed": args.seed,
                "eval_jsonl": str(args.eval_jsonl.resolve()), "counts": counts, "pools": pools}
    if getattr(args, "advanced_math", False):
        manifest["parent"] = {"content_sha256": _R12_CONTENT_SHA256}
    if getattr(args, "model_check", False) or getattr(args, "advanced_math", False):
        manifest["content_sha256"] = replay_content_sha256(manifest, (out / "tokens.bin").read_bytes())
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False) + "\n")
    previous = TargetedReplay(args.extend_dir, tok.eos_token_id).state_dict() if args.extend_dir else None
    TargetedReplay.restore(out, previous, tok.eos_token_id, extend=True)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=runtime.DATA_ROOT / "master-corpus-v1")
    parser.add_argument("--sources-dir", type=Path, default=runtime.SOURCES_DIR)
    parser.add_argument("--tokenizer-dir", type=Path, default=runtime.DONOR_DIR)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verified-demos", type=Path,
                      help="Optional local H2 teacher answers and repairs to execute on the admitted training split.")
    mode.add_argument("--extend-dir", type=Path,
                      help="Append the next replay stage in order: transfer, recovery with direct and multifile examples, "
                           "then harness demonstrations. Preserve all previous pool and token prefixes.")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--exact-tools-and-repairs", action="store_true",
                       help="Extend the complete December 26 harness replay with exact calculations and Git repairs.")
    stage.add_argument("--checked-calculations", action="store_true",
                       help="Extend the exact tool and repair replay with checked calculations and corrected models.")
    stage.add_argument("--tool-recovery", action="store_true",
                       help="Extend the checked calculations with short Python and two-module recovery examples.")
    stage.add_argument("--program-repair", action="store_true",
                       help="Extend R10 using V6 with paired Python repairs and replay-only two-module projects.")
    stage.add_argument("--model-check", action="store_true",
                       help="Extend R11 using V6 with paired numerical model checks and Git contract repairs.")
    stage.add_argument("--advanced-math", action="store_true",
                       help="Append separately checked Python demonstrations to R12 using the V6 math extension.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.exact_tools_and_repairs and not args.extend_dir:
        parser.error("--exact-tools-and-repairs requires --extend-dir")
    if args.checked_calculations and not args.extend_dir:
        parser.error("--checked-calculations requires --extend-dir")
    if args.tool_recovery and not args.extend_dir:
        parser.error("--tool-recovery requires --extend-dir")
    if args.program_repair and not args.extend_dir:
        parser.error("--program-repair requires --extend-dir")
    if args.model_check or args.advanced_math:
        option = "--model-check" if args.model_check else "--advanced-math"
        if not args.extend_dir:
            parser.error(f"{option} requires --extend-dir")
        if args.seed not in (None, 20261227):
            parser.error(f"{option} requires --seed 20261227")
        args.seed = 20261227
    elif args.seed is None:
        december_26 = args.exact_tools_and_repairs or args.checked_calculations or args.tool_recovery or args.program_repair
        args.seed = 20261226 if december_26 else 20261225
    if args.tool_recovery and args.seed != 20261226:
        parser.error("--tool-recovery requires --seed 20261226")
    if args.program_repair and args.seed != 20261226:
        parser.error("--program-repair requires --seed 20261226")
    if args.out_dir.exists() or args.out_dir.is_symlink():
        parser.error("use a new output directory")
    with tempfile.TemporaryDirectory(dir=args.out_dir.parent, prefix=args.out_dir.name + ".tmp-") as tmp:
        result = prepare(args, Path(tmp))
        Path(tmp).rename(args.out_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

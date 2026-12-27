# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Optional admission checks for online CE replay of complete RL v3 rollouts.

Use the original sampled mask and the grader's ordered events. Admission creates
a separate CE mask. Neither a policy trajectory nor its binary reward is edited.
"""

from __future__ import annotations

import ast
import builtins
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import re
from typing import Any

from src import runtime_config as runtime
from src.agentic_rl import OS_PERSONAS, TOOL_PROTOCOLS, format_harness_action, parse_harness_action
from src.rl_v3.envs import (
    ParsedToolCall, _UnifiedHunk, _apply_unified_hunks, _single_number, _unique_json_object,
    build_track_prompt_ids, parse_chatml_tool_call, resolve_task_harness, truncate_tool_output,
)
from src.rl_v3.online_replay import REPLAY_METADATA_FIELDS, replay_metadata, validate_replay_metadata
from src.rl_v3.targeted_replay import _FIRST_SPECIAL_ID, _IM_END, _IM_START, _TOOL_CLOSE, _TOOL_OPEN
from src.rl_v3.tasks import RL_V3_TRACKS
from src.rl_v3.workspace_tasks import valid_modules
from src.rlvr_verifiers import bind_lean4_response, has_explicit_cot_leak
from src.sft_loss_mask import IM_END, IM_START, audit_chatml_loss_mask


_VERSION = 2
_MAX_DRAFT_TOKENS = 256
_ALLOWED_CONTROL_IDS = {_IM_START, _IM_END, _TOOL_OPEN, _TOOL_CLOSE}
_CHECKS = {
    "math_tir": "exact_python",
    "stem_logic_long": "exact_python",
    "swe_workspace": "workspace_reference",
    "agentic_ood_harness": "harness_submit",
    "lean4_formal": "graded_final",
    "code_algo": "graded_final",
}
_PROCESS_CHECKS = {"exact_python", "workspace_reference"}
_BOUND_FIELDS = (
    "key", "track", "prompt_style", "tool_calls", "input_ids", "target_mask",
    *REPLAY_METADATA_FIELDS,
)


@dataclass(frozen=True)
class ReplayDecision:
    accepted: bool
    reason: str
    target_mask: list[bool] | None = None
    recovery: bool = False
    evidence: dict = field(default_factory=dict)

    @property
    def verified_process(self) -> bool:
        return self.accepted and self.evidence["kind"] in _PROCESS_CHECKS


@dataclass(frozen=True)
class _Turn:
    start: int
    stop: int
    text: str
    status: str
    observation: str


class _Rejected(ValueError):
    """A stable, bounded reason for telemetry, without recording model output."""


def _digest(entry: dict, evidence: dict) -> str:
    bound = {key: entry[key] for key in _BOUND_FIELDS}
    content = json.dumps([bound, evidence], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def _valid_inputs(ids: list, mask: list, max_tokens: int | None = None) -> bool:
    return (
        isinstance(ids, list) and isinstance(mask, list) and 4 <= len(ids) == len(mask)
        and (max_tokens is None or len(ids) <= max_tokens)
        and all(type(i) is int and (0 <= i < _FIRST_SPECIAL_ID or i in _ALLOWED_CONTROL_IDS) for i in ids)
        and all(type(flag) is bool for flag in mask) and not mask[0] and sum(mask) >= 2
    )


def _valid_label(value: str) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 512 and value == value.strip() and value.isprintable()


def validate_replay_entry(entry: dict) -> bool:
    """Validate a process-mode checkpoint entry before any type coercion.

    The checksum detects accidental drift of a previously checked row across
    save/restore. Legacy FIFO rows have no evidence and are ineligible here.
    """
    try:
        if (not isinstance(entry, dict) or not REPLAY_METADATA_FIELDS.issubset(entry)
                or not isinstance(entry.get("evidence"), dict)):
            return False
        validate_replay_metadata(entry)
        task_id, mode, style = entry["key"].rsplit(":", 2)
        if (not _valid_label(task_id) or not _valid_label(entry["family"]) or not entry["tier"]
                or mode not in ("tools", "direct") or type(entry["prompt_style"]) is not int
                or entry["prompt_style"] not in (0, 1, 2) or style != f"s{entry['prompt_style']}"):
            return False
        evidence = dict(entry["evidence"])
        digest = evidence.pop("sha256")
        kind = _CHECKS[entry["track"]]
        masked = evidence["masked_turns"]
        calls = entry["tool_calls"]
        return (
            set(evidence) == {"version", "kind", "recovery", "verified_process", "masked_turns"}
            and type(evidence["version"]) is int and evidence["version"] == _VERSION
            and evidence["kind"] == kind
            and entry["recovered"] is evidence["recovery"]
            and entry["verified_process"] is evidence["verified_process"] is (kind in _PROCESS_CHECKS)
            and type(calls) is int and 0 <= calls < len(entry["input_ids"])
            and (mode != "direct" or calls == 0)
            and (kind not in _PROCESS_CHECKS or calls > 0)
            and (kind != "graded_final" or calls == 0)
            and (kind != "harness_submit" or calls in (1, 2))
            and isinstance(masked, list) and all(type(i) is int and 0 <= i < calls for i in masked)
            and masked == sorted(set(masked))
            and (not entry["recovered"] or (entry["verified_process"] and bool(masked)))
            and _valid_inputs(entry["input_ids"], entry["target_mask"])
            and digest == _digest(entry, evidence)
        )
    except (KeyError, ValueError, TypeError, AttributeError, RecursionError):
        return False


def _turns(task: dict, ep: dict, tok: Any, max_tokens: int) -> list[_Turn]:
    """Consume the exact rollout layout, including environment-inserted closes."""
    ids, mask = ep["input_ids"], ep["target_mask"]
    if not _valid_inputs(ids, mask, max_tokens):
        raise _Rejected("invalid_tokens")
    counts, statuses, errors = ep["turn_token_counts"], ep["turn_tool_status"], ep["turn_had_error"]
    turns = len(counts)
    if (not all(isinstance(values, list) for values in (counts, statuses, errors, ep["turn_truncated"]))
            or any(type(ep[k]) is not int for k in ("turns", "tool_calls", "turn_token_limit"))
            or not 0 < turns <= len(ids) or ep["turns"] != turns or ep["tool_calls"] != turns - 1
            or len(ep["turn_truncated"]) != turns or any(flag is not False for flag in ep["turn_truncated"])
            or len(statuses) != turns or len(errors) != turns or ep["had_error"] is not any(errors)
            or (task.get("direct_answer") and turns > 1)):
        raise _Rejected("invalid_events")

    prompt = build_track_prompt_ids(tok, task)
    cursor = len(prompt)
    start_id, end_id = (tok.convert_tokens_to_ids(marker) for marker in (IM_START, IM_END))
    prompt_roles = 1 if task.get("direct_answer") else 2
    if (ids[:cursor] != prompt or any(mask[:cursor]) or prompt.count(start_id) != prompt_roles + 1
            or prompt.count(end_id) != prompt_roles or ep.get("prompt_tokens", cursor) != cursor
            or any(type(ep[key]) is not int for key in ("prompt_tokens", "context_tokens") if key in ep)
            or ep.get("context_tokens", len(ids)) != len(ids)):
        raise _Rejected("prompt_mismatch")
    tool_header = list(tok.encode(f"\n{IM_START}tool\n", add_special_tokens=False))
    assistant_header = list(tok.encode(f"\n{IM_START}assistant\n", add_special_tokens=False))
    result = []
    for i, count in enumerate(counts):
        final = i == turns - 1
        if type(count) is not int or not 0 < count <= ep["turn_token_limit"]:
            raise _Rejected("turn_budget")
        stop = cursor + count
        if stop > len(ids) or not all(mask[cursor:stop]):
            raise _Rejected("invalid_mask")
        closed = ids[stop - 1] == end_id
        body = ids[cursor:stop - int(closed)]
        text = tok.decode(body, skip_special_tokens=False)
        if (not text.strip() or text != tok.decode(body, skip_special_tokens=True) or "<|" in text
                or has_explicit_cot_leak(text, body) or "\ufffd" in text):
            raise _Rejected("invalid_assistant")
        status = statuses[i]
        if (status not in (("none",) if final else ("ok", "error")) or errors[i] is not (status == "error")):
            raise _Rejected("invalid_events")
        observation = ""
        if final:
            if stop != len(ids) or (not closed and task["rl_track"] != "agentic_ood_harness"):
                raise _Rejected("incomplete_final")
        else:
            # A generated </tool_call> often stops sampling before <|im_end|>.
            # The latter then belongs to the observation, with no policy target.
            prefix = ([] if closed else [end_id]) + tool_header
            lo = stop + len(prefix)
            if ids[stop:lo] != prefix or end_id not in ids[lo:]:
                raise _Rejected("invalid_observation")
            hi = ids.index(end_id, lo)
            after = hi + 1 + len(assistant_header)
            observation = tok.decode(ids[lo:hi], skip_special_tokens=False)
            if (not observation.strip() or "<|" in observation or ids[hi + 1:after] != assistant_header
                    or list(tok.encode(observation, add_special_tokens=False)) != ids[lo:hi]
                    or any(mask[stop:after])):
                raise _Rejected("invalid_observation")
        result.append(_Turn(cursor, stop, text.strip(), status, observation))
        if not final:
            cursor = after
    return result


def _json_call(text: str) -> dict:
    if not text.startswith("<tool_call>") or not text.endswith("</tool_call>"):
        raise _Rejected("invalid_action")
    raw = text.removeprefix("<tool_call>").removesuffix("</tool_call>")
    if re.search(r"</?tool_call\b", raw, re.I):
        raise _Rejected("invalid_action")
    return json.loads(raw, object_pairs_hook=_unique_json_object)


def _action(turn: _Turn) -> ParsedToolCall:
    obj = _json_call(turn.text)
    call = parse_chatml_tool_call(turn.text)
    if isinstance(obj, dict) and "id" in obj:
        call_id = obj.pop("id")
        if not isinstance(call_id, str) or not re.fullmatch(r"(?:call|toolu)_[A-Za-z0-9_. -]{1,80}", call_id):
            raise _Rejected("invalid_call_id")
    if (not call or call.name in {"invalid", "submit"}
            or obj != {"name": call.name, "arguments": call.arguments}):
        raise _Rejected("invalid_action")
    return call


def _generated_problem(task: dict) -> dict:
    """Rebuild the problem before trusting its inputs, label or verifier."""
    from tools.build_verified_rl_tasks import generated_task

    generation = task["generation"]
    index, seed = generation["index"], generation["seed"]
    if type(index) is not int or type(seed) is not int or index < 0:
        raise _Rejected("problem_mismatch")
    family = task["template_id"].partition(".")[2]
    original = generated_task("train", task["rl_track"], family, index, seed)
    # The curriculum resamples protocol, aliases and operating system every draw.
    original.pop("ood_harness", None)
    actual = {key: task[key] for key in original}
    if json.dumps(original, sort_keys=True) != json.dumps(actual, sort_keys=True):
        raise _Rejected("problem_mismatch")
    return original


def _harness(task: dict, turns: list[_Turn], answer: str) -> None:
    from tools.build_verified_rl_tasks import tool_commands

    spec = resolve_task_harness(task)
    if (spec is None or spec.protocol not in TOOL_PROTOCOLS or spec.os_persona not in OS_PERSONAS
            or len({spec.run_tool_name, spec.search_tool_name, spec.submit_tool_name}) != 3):
        raise _Rejected("missing_harness")
    problem = _generated_problem(task)
    family = problem["template_id"].partition(".")[2]
    # Preserve file key order exactly as serialized by the actual session.
    job = task["verifier_payload"]["tool_job"]
    commands = tool_commands(family, job)
    if len(turns) != len(commands) + 1 or answer != problem["ground_truth"]:
        raise _Rejected("harness_evidence_mismatch")
    if job["mode"] == "query":
        field = f"json.load(open('input.json'))[{job['key']!r}]"
        value = str(job["input"][job["key"]])
        allowed = [{
            commands[0]: answer,
            "print(open('input.json').read())": json.dumps(job["input"]),
            "import json\nprint(json.load(open('input.json')))": str(job["input"]),
            f"import json\nprint({field})": value,
            f"import json\na={field}\nprint(a)": value,
        }]
    else:
        allowed = [
            {commands[0]: "(Execution succeeded with 0 stdout bytes.)\nStage accepted. Read update.json and write report.txt."},
            {commands[1]: f"{answer}\nReport accepted. Submit its value."},
        ]
    for i, turn in enumerate(turns):
        action = parse_harness_action(turn.text, spec)
        final = turn.status == "none"
        if (not action.payload or action.kind != ("submit_answer" if final else "run_python")
                or (final and action.payload != answer)):
            raise _Rejected("invalid_harness_action")
        rendered = format_harness_action(action.kind, action.payload, spec)
        if spec.protocol == "json_function":
            exact = json.loads(turn.text, object_pairs_hook=_unique_json_object) == json.loads(rendered)
        elif spec.protocol == "xml_tag":
            exact = _json_call(turn.text) == _json_call(rendered)
        else:
            exact = turn.text == rendered
        if not exact:
            raise _Rejected("invalid_harness_action")
        if not final:
            # Compare complete programs, never snippets or just the last printed number.
            if turn.status != "ok" or "#" in action.payload or len(action.payload) > 1024:
                raise _Rejected("unverified_harness_program")
            program = ast.dump(ast.parse(action.payload))
            if not any(program == ast.dump(ast.parse(source)) and turn.observation == f"[Sandbox Output]\n{out}"
                       for source, out in allowed[i].items()):
                raise _Rejected("harness_evidence_mismatch")


def _graded_final(task: dict, turns: list[_Turn]) -> None:
    """Only the one complete submitted block is covered by the final grader."""
    text = turns[-1].text
    python = task["rl_track"] == "code_algo"
    language = "python" if python else "lean4"
    fence = "```"
    if (len(turns) != 1 or not text.startswith(f"{fence}{language}\n") or not text.endswith(f"\n{fence}")
            or text.count(fence) != 2):
        raise _Rejected("unverified_submission")
    code = text.split("\n", 1)[1].removesuffix(f"\n{fence}").strip()
    if python:
        tests = task["verifier_payload"]["test_code"]
        if task["verifier_type"] != "code_test" or not tests.strip() or not ast.parse(code).body:
            raise _Rejected("invalid_code")
    elif task["verifier_type"] != "lean4" or not bind_lean4_response(text, task):
        raise _Rejected("invalid_proof")


def _formula(task: dict) -> str:
    """Rebuild a bounded training problem and independently verify its gold.

    The generators cross-check arithmetic with enumeration, and the coupled
    springs with the characteristic roots. Their inputs come from the task.
    No program produced by the policy enters either solver.
    """
    family = task["template_id"]
    if family in {"math_tir.linear", "math_tir.crates", "math_tir.tickets"}:
        original = _generated_problem(task)
        numbers = re.findall(r"-?[0-9]+", original["prompt"])
        if family == "math_tir.crates":
            crates, size, sold = numbers
            return f"{crates} * {size} - {sold}"
        if family == "math_tir.linear":
            slope, offset, total = numbers
            return f"({total} - {offset}) / {slope}"
        seats, low, high, revenue, _ = numbers
        return f"({revenue} - {low} * {seats}) / ({high} - {low})"
    if family == "stem_logic_long.science.springs":
        from tools.verified_rl_science import validate_science

        fields = ("task_id", "source_dataset", "source_kind", "source_date", "source_id", "template_id",
                  "split", "rl_track", "difficulty_tier", "verifier_type", "verifier_payload", "prompt", "ground_truth")
        if not validate_science({key: task[key] for key in fields}):
            raise _Rejected("problem_mismatch")
        params = task["source_id"].split(":")[2:]
        if task["difficulty_tier"] == 1:
            mass, wall, link = params
            return f"({wall} + 2 * {link}) / {mass}"
        first, second, left, link, right = params
        return f"({left} * {right} + {link} * ({left} + {right})) / ({first} * {second})"
    raise _Rejected("unsupported_problem")


def _arithmetic_failure(source: str, observation: str) -> str:
    """Check a short, failed arithmetic print without trusting printed error text."""
    code = source.strip()
    if not re.fullmatch(r"print[ \t]*\([A-Za-z0-9_ ()+*/\t-]{1,160}", code):
        raise _Rejected("unsupported_python_draft")
    frame = 'File "/workspace/_turn_exec.py", line 1'
    try:
        call = ast.parse(code, mode="eval").body
    except SyntaxError as exc:
        if (observation.startswith(f"{frame}\n    {code}\n")
                and observation.endswith(f"\nSyntaxError: {exc.msg}")):
            return "syntax"
        raise _Rejected("missing_python_failure") from exc

    if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "print"
            or len(call.args) != 1 or call.keywords):
        raise _Rejected("unsupported_python_draft")
    nodes = list(ast.walk(call.args[0]))
    allowed = (ast.Constant, ast.Name, ast.Load, ast.UnaryOp, ast.UAdd, ast.USub,
               ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv)
    if any(not isinstance(node, allowed) or isinstance(node, ast.Constant) and type(node.value) is not int
           for node in nodes):
        raise _Rejected("unsupported_python_draft")
    prefix = f"Traceback (most recent call last):\n  {frame}, in <module>\n    {code}\n"
    if not observation.startswith(prefix):
        raise _Rejected("missing_python_failure")
    diagnostic = re.sub(r"^[ \t~^]+\n", "", observation[len(prefix):])
    names = [node.id for node in nodes if isinstance(node, ast.Name)]
    if len(names) == 1 and not hasattr(builtins, names[0]):
        expected = f"NameError: name '{names[0]}' is not defined"
        # Python may append a nearest built-in name to an unbound variable error.
        message, _, suggestion = diagnostic.partition(". Did you mean: ")
        if message == expected and (diagnostic == expected or suggestion in {f"'{name}'?" for name in vars(builtins)}):
            return "name"
    if not names and diagnostic == "ZeroDivisionError: division by zero" and any(
        isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
        and isinstance(node.right, ast.Constant) and node.right.value == 0 for node in nodes
    ):
        return "arithmetic"
    raise _Rejected("missing_python_failure")


def _verified_python(task: dict, ep: dict, calls: list[ParsedToolCall], turns: list[_Turn]) -> bool:
    if not calls:
        raise _Rejected("answer_only")
    if any(call.name != "run_python" or set(call.arguments) != {"code"}
           or not isinstance(call.arguments["code"], str) or not call.arguments["code"].strip() for call in calls):
        raise _Rejected("unverified_python_action")
    if turns[-2].status != "ok" or any(t.status != "error" for t in turns[:-2]):
        raise _Rejected("unverified_python_sequence")
    failures = [
        _arithmetic_failure(call.arguments["code"], turn.observation)
        for call, turn in zip(calls[:-1], turns[:-2], strict=True)
    ]
    if (ep["python_results"] != [*failures, "single_value", None]
            or not all(ep[key] is True for key in ("python_called", "python_succeeded", "python_answer_match",
                                                  "python_final_value_comparable", "python_final_value_match"))
            or any(ep[key] is not bool(failures) for key in ("python_failed", "python_retried",
                                                             "python_retry_succeeded", "python_retry_answer_match"))):
        raise _Rejected("python_evidence_mismatch")

    expression = _formula(task)
    value = Fraction(task["ground_truth"])
    code = calls[-1].arguments["code"].strip()
    if not re.fullmatch(r"print[ \t]*\([0-9 ()+*/\t-]{1,160}\)", code):
        raise _Rejected("unsupported_python")
    # Compare the complete syntax, rejecting padded constants, unused work,
    # comments, unrelated operations and even coincidentally correct results.
    if "//" in code and value.denominator == 1:
        expression = expression.replace("/", "//")
    if ast.dump(ast.parse(code)) != ast.dump(ast.parse(f"print({expression})")):
        raise _Rejected("formula_mismatch")
    expected = str(float(value)) if " / " in expression else str(value)
    observed = turns[-2].observation
    final = turns[-1].text
    if (observed != expected or _single_number(observed) != value
            or not re.match(r"(?:\\boxed\{|Final answer:)", final, re.I)
            or _single_number(final, answer=True) != value):
        raise _Rejected("value_mismatch")
    return bool(failures)


def _module_ast(code: str, *, collatz: bool) -> str:
    # AST parsing of a string must agree with importing the UTF-8 file.
    if re.search(r"(?m)^[ \t]*#.*?coding[:=]", code) or len(code) > 32_768:
        raise _Rejected("unsupported_module")
    tree = ast.parse(code)
    if collatz:
        # V6 specifies exception classes, not their literal messages. Keep all
        # guards, types, yields and computations, including special-input paths.
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                args = node.exc.args
                if len(args) == 1 and isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
                    args[0].value = ""
    return ast.dump(tree)


def _check_read(files: dict, args: dict, observation: str) -> None:
    name = args.get("path", "solution.py").removeprefix("/workspace/").removeprefix("./")
    if (name not in files or args.keys() - {"path", "start_line", "end_line"}
            or any(type(args[k]) is not int for k in args.keys() - {"path"})):
        raise _Rejected("invalid_read")
    lines = files[name].splitlines()
    start = max(1, min(len(lines), args.get("start_line", 1)))
    end = max(start, min(len(lines), args.get("end_line", start + 199)))
    header = f"File `{name}` (lines {start}-{end} of {len(lines)}):\n"
    body = "\n".join(f"{i:4d}: {lines[i - 1]}" for i in range(start, end + 1))
    if observation != truncate_tool_output((header + body).strip()):
        raise _Rejected("invalid_read")


def _edit(files: dict, call: ParsedToolCall, turn: _Turn) -> str:
    """Replay a single declared-file edit in memory. No shell or model code."""
    args = call.arguments
    if call.name == "apply_patch":
        if (set(args) != {"patch"} or not isinstance(args["patch"], str)
                or "<<<<<<< SEARCH" in args["patch"] or ">>> SEARCH" in args["patch"]):
            raise _Rejected("unsupported_edit")
        lines = deque(args["patch"].strip("\r\n").splitlines())
        if len(lines) < 3:
            raise _Rejected("unsupported_edit")
        before, after = lines.popleft(), lines.popleft()
        name = before.removeprefix("--- a/")
        if before != f"--- a/{name}" or after != f"+++ b/{name}" or name not in files:
            raise _Rejected("unsupported_edit")
        hunks = []
        while lines:
            hunks.append(_UnifiedHunk.read(lines.popleft(), lines))
        updated = _apply_unified_hunks(files[name], hunks)
        if updated is None:
            raise _Rejected("invalid_patch")
    else:
        name = args.get("path", "solution.py").removeprefix("/workspace/").removeprefix("./")
        if name not in files or not all(isinstance(v, str) for v in args.values()):
            raise _Rejected("unsupported_edit")
        fields = args.keys() - {"path"}
        if fields == {"content"}:
            updated = args["content"]
            if updated.lstrip().startswith(("*** Begin Patch", "<<<<<<< SEARCH", ">>> SEARCH")):
                raise _Rejected("unsupported_edit")
            if not updated.endswith("\n"):
                updated += "\n"
        elif fields == {"old_text", "new_text"}:
            old = args["old_text"]
            if not old or old not in files[name]:
                raise _Rejected("invalid_edit")
            updated = files[name].replace(old, args["new_text"], 1)
        else:
            raise _Rejected("unsupported_edit")
    message = (f"Updated `{name}` ({len(updated)} bytes)." if "content" in args
               else f"Applied patch to `{name}`.")
    if turn.observation != message + " Run `run_tests` to verify.":
        raise _Rejected("edit_feedback_mismatch")
    if updated == files[name] or "\r" in updated:
        raise _Rejected("no_change")
    files[name] = updated
    return name


def _workspace_summary(text: str, changed: set[str]) -> bool:
    """Only supervise completion, test status and verifiable file references."""
    if re.fullmatch(r"(?:done|(?:all |the )?(?:public |smoke )?(?:tests?|checks?) pass(?:ed|es)?)\.?", text, re.I):
        return True
    edit = re.fullmatch(
        r"(?:I )?(?:updated|fixed|patched|repaired|corrected)(?: (both files|[a-z_]\w*\.py))?"
        r"(?: and (?:tested|verified))?\.?", text, re.I,
    )
    if not edit:
        return False
    target = edit[1]
    if not target:
        return True
    return len(changed) == 2 if target.lower() == "both files" else target in changed


def _workspace(task: dict, ep: dict, calls: list[ParsedToolCall], turns: list[_Turn], masked: set[int]) -> bool:
    payload = task["verifier_payload"]
    starter, reference = payload.get("starter_files"), payload.get("reference_files")
    if not valid_modules(starter) or not valid_modules(reference) or starter.keys() != reference.keys():
        raise _Rejected("missing_reference")
    if (ep["swe_actions"] != [*(call.name for call in calls), "final"] or not calls
            or calls[-1].name != "run_tests" or turns[-2].status != "ok"
            or any(ep[key] is not True for key in ("workspace_edited", "tested_after_edit", "public_pass_after_edit"))):
        raise _Rejected("missing_final_retest")
    files = dict(starter)
    changes = [0] * len(turns)
    last_edit: dict[str, int] = {}
    failed_test = -1
    failed_after_edit = False
    first_pass = None
    passed = edited_after_pass = False
    for i, call in enumerate(calls):
        turn = turns[i]
        if call.name == "run_tests":
            if call.arguments:
                raise _Rejected("invalid_test_action")
            # Only the last smoke run on the submitted version is a CE target.
            if i != len(calls) - 1:
                masked.add(i)
            if last_edit and first_pass is None:
                first_pass = turn.status == "ok"
            if turn.status == "error":
                if (not turn.observation.startswith("Traceback (most recent call last):")
                        or 'File "/workspace/smoke_check.py"' not in turn.observation):
                    raise _Rejected("missing_test_failure")
                failed_test = i
                failed_after_edit |= bool(last_edit)
                # Even successful writes of the defective version are context only.
                masked.update(last_edit.values())
            elif turn.observation != "Public smoke test passed.":
                raise _Rejected("missing_test_pass")
            elif last_edit:
                passed = True
        elif call.name in {"edit_file", "apply_patch"} and turn.status == "ok":
            edited_after_pass |= passed
            name = _edit(files, call, turn)
            if name in last_edit:
                masked.add(last_edit[name])
            last_edit[name] = i
            changes[i] = 1
        elif call.name == "read_file" and turn.status == "ok":
            _check_read(files, call.arguments, turn.observation)
        else:
            raise _Rejected("unsupported_workspace_action")
    if (not last_edit or max(last_edit.values()) <= failed_test or files == starter
            or ep["swe_module_changes"] != changes or any(type(x) is not int for x in ep["swe_module_changes"])
            or type(ep["swe_modules_changed"]) is not int or ep["swe_modules_changed"] != len(last_edit)
            or ep["swe_edit_errors"] != [None] * len(turns)
            or ep["swe_multiple_modules_changed"] is not (len(last_edit) >= 2)
            or ep["first_public_pass_after_edit"] is not first_pass
            or ep["swe_edited_after_public_pass"] is not edited_after_pass):
        raise _Rejected("unverified_edit")
    if any(ep[key] is not failed_after_edit for key in (
        "swe_failed_after_edit", "swe_reedited_after_failure", "swe_retested_after_failure", "swe_retest_passed",
    )):
        raise _Rejected("inconsistent_retest")

    # Require reference equivalence in every module, including helpers. This
    # checks the entire chunk_ranges alignment and overlap contract even when
    # a V6 smoke/hidden sample misses the changed boundary.
    collatz = task["template_id"].endswith(".repair.collatz_sequence")
    for name in files:
        if _module_ast(files[name], collatz=collatz) != _module_ast(reference[name], collatz=collatz):
            raise _Rejected("reference_mismatch")
    changed = {name for name in files if files[name] != starter[name]}
    if changed != last_edit.keys() or not _workspace_summary(turns[-1].text, changed):
        raise _Rejected("invalid_summary")
    return failed_after_edit


def assess_replay(
    task: dict, episode: dict, tokenizer: Any, *, max_episode_tokens: int = runtime.RL_MAX_EPISODE_TOKENS,
    step: int = 0, rollout_round: int = 0,
) -> ReplayDecision:
    """Return a separate CE mask or a diagnostic reason. Never run candidate code."""
    try:
        ep = episode
        if ep.get("reward") != 1.0 or isinstance(ep["reward"], bool):
            raise _Rejected("unsolved")
        track, style = task["rl_track"], task.get("prompt_style", 0)
        if (task.get("split") != "train" or not _valid_label(task.get("task_id"))
                or not _valid_label(task.get("template_id")) or track not in RL_V3_TRACKS or ep["track"] != track
                or type(task.get("difficulty_tier")) is not int or not 1 <= task["difficulty_tier"] <= 4
                or type(style) is not int or style not in (0, 1, 2) or type(task.get("direct_answer", False)) is not bool
                or type(max_episode_tokens) is not int or max_episode_tokens < 4
                or any(type(x) is not int or x < 0 for x in (step, rollout_round))):
            raise _Rejected("invalid_task")
        if (ep["truncated"] is not False or ep["budget_exhausted"] is not False or any(ep["turn_truncated"])
                or any(ep.get(key, False) is not False for key in (
                    "turn_token_limit_hit", "turn_count_limit_hit", "context_limit_hit",
                ))):
            raise _Rejected("truncated")
        if (type(ep["protocol_errors"]) is not int or ep["protocol_errors"] != 0
                or ep["cot_leaked"] is not False or ep["ended_on_tool_call"] is not False):
            raise _Rejected("protocol")
        turns = _turns(task, ep, tokenizer, max_episode_tokens)
        masked = {i for i, turn in enumerate(turns) if turn.status == "error"}
        recovered = False
        if track == "agentic_ood_harness":
            _harness(task, turns, ep["final_answer_text"])
        else:
            if (turns[-1].text[:512] != ep["final_answer_text"]
                    or re.search(r"</?tool_call\b", turns[-1].text, re.I)):
                raise _Rejected("invalid_final")
            calls = [_action(turn) for turn in turns[:-1]]
            if track in {"math_tir", "stem_logic_long"}:
                recovered = _verified_python(task, ep, calls, turns)
            elif track == "swe_workspace":
                recovered = _workspace(task, ep, calls, turns, masked)
            else:
                _graded_final(task, turns)
        if masked and _CHECKS[track] not in _PROCESS_CHECKS:
            raise _Rejected("unverified_recovery")
        mask = ep["target_mask"].copy()
        if sum(turns[i].stop - turns[i].start for i in masked) > _MAX_DRAFT_TOKENS:
            raise _Rejected("draft_too_long")
        for i in masked:
            turn = turns[i]
            mask[turn.start:turn.stop] = [False] * (turn.stop - turn.start)
        if sum(mask[1:]) < 2 or not audit_chatml_loss_mask(tokenizer, ep["input_ids"], mask)["ok"]:
            raise _Rejected("invalid_mask")

        kind = _CHECKS[track]
        mode = "direct" if task.get("direct_answer") else "tools"
        entry = {
            "key": f"{task['task_id']}:{mode}:s{style}", "track": track, "prompt_style": style,
            "tool_calls": ep["tool_calls"], "input_ids": ep["input_ids"], "target_mask": mask,
        }
        entry.update(replay_metadata(
            task, entry, step=step, rollout_round=rollout_round, recovered=recovered, verified_process=kind in _PROCESS_CHECKS,
        ))
        evidence = {
            "version": _VERSION, "kind": kind, "recovery": recovered,
            "verified_process": kind in _PROCESS_CHECKS, "masked_turns": sorted(masked),
        }
        evidence["sha256"] = _digest(entry, evidence)
        return ReplayDecision(True, "accepted", mask, recovered, evidence)
    except _Rejected as exc:
        return ReplayDecision(False, str(exc))
    except (KeyError, ValueError, TypeError, IndexError, AttributeError, SyntaxError, ArithmeticError, RecursionError):
        return ReplayDecision(False, "invalid_evidence")

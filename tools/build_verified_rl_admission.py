# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Admission rules shared by construction and full revalidation of a version."""

from __future__ import annotations

import ast
from functools import cache
import json
from pathlib import Path
import re
import subprocess
import tempfile
import textwrap
from typing import Any

from src import runtime_config as runtime
from src.agentic_rl import format_harness_action
from src.rl_v3.envs import (
    EpisodeEnvSession,
    SharedRLToolResources,
    has_unverified_code_signature,
)
from src.rl_v3.objectives import has_repetition_collapse, score_rl_v3_episode
from src.rl_v3.sandbox import build_bwrap_command, is_bwrap_available, sandboxed_env
from src.rl_v3.tasks import RL_V3_TRACKS
from src.rl_v3.workspace_tasks import grade_modules, valid_modules
from src.rlvr_python_grader import grade_python_solution
from src.rlvr_verifiers import (
    _lean_axioms_clean,
    bind_lean4_response,
    extract_code_block,
    has_explicit_cot_leak,
    resolve_lean4_target,
    score_verifiable_task,
)
from tools.build_verified_rl_tasks import generated_task, tool_commands


class Rejected(ValueError):
    """A candidate failed an identified admission check."""


def require(condition: object, reason: str) -> None:
    if not condition:
        raise Rejected(reason)


_BUG_NOTICE = "The following candidate implementation contains one or more bugs and fails edge/unit tests:"
_PUBLIC_NOTICE = "Public sample checks:"
_SIGNATURE = re.compile(r"Required function signature:\s*```python\s*(def [^\n]+)\s*```")


def _parse(source: str) -> ast.Module:
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise Rejected("invalid_python") from exc


_CLOCK_CALLS = {
    "time.time", "time.time_ns", "time.monotonic", "time.monotonic_ns",
    "time.perf_counter", "time.perf_counter_ns", "time.process_time", "time.process_time_ns",
    "time.thread_time", "time.thread_time_ns", "time.clock_gettime", "time.clock_gettime_ns",
    "timeit.timeit", "timeit.repeat", "timeit.default_timer",
    "datetime.datetime.now", "datetime.datetime.utcnow", "datetime.datetime.today", "datetime.date.today",
}
_OPTIONAL_CLOCK = {"time.localtime", "time.gmtime", "time.ctime", "time.asctime", "time.strftime"}


def _fixed_seed(call: ast.Call) -> bool:
    value = call.args[0] if call.args else next(
        (kw.value for kw in call.keywords if kw.arg in {"a", "x", "seed"}), None,
    )
    return isinstance(value, ast.Constant) and isinstance(value.value, (int, float, str, bytes))


class _StablePython(ast.NodeVisitor):
    """Reject entire historical tasks with clock reads or uncontrolled randomness."""

    def __init__(self) -> None:
        self.imports: dict[str, str] = {}
        self.seeded: set[str] = set()

    def visit_Import(self, node: ast.Import) -> None:
        for item in node.names:
            root = item.name.partition(".")[0]
            self.imports[item.asname or root] = item.name if item.asname else root

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for item in node.names:
            self.imports[item.asname or item.name] = f"{node.module}.{item.name}"

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        # A seed in one test does not establish a stable RNG in a sibling test.
        imports, seeded = self.imports.copy(), self.seeded.copy()
        self.generic_visit(node)
        self.imports, self.seeded = imports, seeded

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        callee = node.func
        attrs = []
        while isinstance(callee, ast.Attribute):
            attrs.append(callee.attr)
            callee = callee.value
        if not isinstance(callee, ast.Name) or callee.id not in self.imports:
            return
        name = ".".join((self.imports[callee.id], *reversed(attrs)))
        if name in _CLOCK_CALLS:
            raise Rejected("wall_clock_dependency")
        if name in _OPTIONAL_CLOCK:
            # strftime(format) and localtime() use the current clock by default.
            required = 2 if name == "time.strftime" else 1
            require(len(node.args) >= required and not (
                isinstance(node.args[-1], ast.Constant) and node.args[-1].value is None
            ), "wall_clock_dependency")
        module, _, method = name.rpartition(".")
        if module == "secrets" or name in {"os.urandom", "uuid.uuid4", "random.SystemRandom"}:
            raise Rejected("uncontrolled_randomness")
        if module in {"random", "numpy.random"}:
            if method in {"Random", "RandomState", "default_rng", "seed"}:
                require(_fixed_seed(node), "uncontrolled_randomness")
                if method == "seed":
                    self.seeded.add(module)
            elif method != "getstate":
                require(module in self.seeded, "uncontrolled_randomness")


def _numeric_examples(prompt: str):
    """Read a scalar or one integer array, with an optional explicit length line."""
    lines = [s.strip().strip("#* ") for s in prompt.splitlines()]
    lines = [s for s in lines if s and not s.startswith(chr(96) * 3)]
    header = r"(?i)(?:sample |example )?{}:?"
    for index, line in enumerate(lines):
        if not re.fullmatch(header.format("input"), line):
            continue
        for count in (1, 2):
            end = index + count + 1
            if end + 1 >= len(lines) or not re.fullmatch(header.format("output"), lines[end]):
                continue
            if not re.fullmatch(r"-?[0-9]{1,14}", lines[end+1]):
                continue
            values = lines[end-1].split()
            if not all(re.fullmatch(r"-?[0-9]{1,14}", value) for value in values):
                continue
            if count == 2 and lines[index+1] != str(len(values)):
                continue
            array = list(map(int, values))
            argument = array[0] if count == 1 and len(array) == 1 else array
            yield argument, int(lines[end+1])


def _literal_check(expr: ast.expr):
    if not (isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.Eq)):
        return None
    call = expr.left
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and not call.keywords):
        return None
    try:
        return call.func.id, [ast.literal_eval(arg) for arg in call.args], ast.literal_eval(expr.comparators[0])
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None


def _check_public_examples(prompt: str, tests: str) -> None:
    numeric = list(_numeric_examples(prompt))
    explicit = []
    lines = [line.strip().strip(chr(96)) for line in prompt.splitlines()]
    for i, line in enumerate(lines):
        if line.startswith(">>> ") and i + 1 < len(lines):
            line = f"{line[4:]} == {lines[i+1]}"
        elif line.startswith("assert "):
            line = line[7:]
        elif "==" not in line:
            continue
        try:
            check = _literal_check(ast.parse(line, mode="eval").body)
        except (SyntaxError, ValueError, RecursionError):
            continue
        if check:
            explicit.append(check)
    if not numeric and not explicit:
        return
    for node in ast.walk(_parse(tests)):
        if not isinstance(node, ast.Assert):
            continue
        check = _literal_check(node.test)
        if check is None:
            continue
        name, args, expected = check
        for function, inputs, output in explicit:
            if name == function and repr(inputs) == repr(args):
                require(output == expected, "public_example_conflict")
        if len(args) == 1 and type(expected) is int:
            for argument, output in numeric:
                if repr(argument) == repr(args[0]):
                    require(output == expected, "public_example_conflict")


def _validate_legacy_python(row: dict) -> None:
    payload = row["verifier_payload"]
    sources = [payload["test_code"]]
    if row["rl_track"] == "code_algo":
        sources.append(row["ground_truth"])
        submissions = [f"```python\n{row['ground_truth']}\n```"]
    else:
        sources.extend([payload["public_test_code"], *payload["starter_files"].values()])
        sources.extend(payload["reference_files"].values())
        submissions = []
        for path, content in payload["reference_files"].items():
            edit = {"name": "edit_file", "arguments": {"path": path, "content": content}}
            submissions.append(f"<tool_call>{json.dumps(edit)}</tool_call>")
    for source in sources:
        _StablePython().visit(_parse(source))
    _check_public_examples(row["prompt"], payload["test_code"] + "\n" + payload.get("public_test_code", ""))
    require(not any(map(has_repetition_collapse, submissions)), "reference_repetition_collapse")


def _legacy_test_units(tests: str) -> list[str]:
    """Accept independent test functions only. Never drop extra test statements."""
    units = []
    called = []
    names = []
    for node in _parse(tests).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test"):
            require(not node.decorator_list and not node.args.args and not node.args.posonlyargs,
                    "unsupported_test_arguments")
            require(any(isinstance(n, ast.Assert) for n in node.body), "missing_test_assertion")
            names.append(node.name)
            units.append(f"{ast.unparse(node)}\n\n{node.name}()")
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            require(isinstance(call.func, ast.Name) and not call.args and not call.keywords,
                    "unsupported_test_call")
            called.append(call.func.id)
        else:
            raise Rejected("unsupported_test_structure")
    require(len(names) >= 3, "too_few_test_units")
    require(len(set(names)) == len(names) and (not called or called == names), "partial_or_reordered_test_calls")
    return units


def legacy_task(raw: dict) -> dict:
    """Recover full references before tier consolidation, and keep hidden checks private."""
    require(raw.get("source_id") == "rlvr-code-tests" and raw.get("verifier") == "code_test",
            "unsupported_legacy_source")
    family = raw.get("agentic_family")
    require(family in (None, "algo_public_hidden", "bugfix_repair"), "unsupported_legacy_family")
    source = "phase4b" if family else "phase4a"
    source_id = str(raw["item_id"])
    platform = source_id.partition("_")[0].lower()
    if platform not in {"codeforces", "leetcode", "apps", "taco", "code", "algorithm", "filter"}:
        platform = "other"
    ref = extract_code_block(str(raw["reference_solution"]))
    prompt = raw["prompt"].partition(_PUBLIC_NOTICE)[0].strip()
    tests = raw["test_code"]
    units = _legacy_test_units(tests)
    if family == "bugfix_repair":
        track = "swe_workspace"
        prompt, notice, candidate = prompt.partition(_BUG_NOTICE)
        require(notice and candidate.lstrip().startswith("```python"), "missing_starter")
        starter = extract_code_block(candidate)
        payload = {
            "starter_files": {"solution.py": starter},
            "reference_files": {"solution.py": ref},
            "public_test_code": units[0],
            "test_code": "\n\n".join(units[1:]),
        }
        prompt = prompt.rstrip() + "\nRepair the implementation in solution.py."
        ref = ""
    else:
        track = "code_algo"
        match = _SIGNATURE.search(prompt)
        declaration = match[1] if match else raw.get("function_decl")
        require(declaration, "missing_signature")
        payload = {"function_decl": declaration, "test_code": tests}
    return {
        "task_id": raw["task_id"],
        "source_dataset": f"prev_rl/{source}/rlvr-code-tests",
        "source_id": source_id,
        "source_kind": "revalidated_python",
        "template_id": f"{track}.legacy.{platform}",
        "split":"train",
        "rl_track":track,
        "difficulty_tier":raw["difficulty_tier"],
        "verifier_type":"code_test",
        "prompt":prompt,
        "ground_truth":ref,
        "verifier_payload":payload,
    }


def _validate_tests(tests: str, minimum: int) -> None:
    """Require reachable test definitions with distinct substantive assertions."""
    tree = _parse(tests)
    called = {s.value.func.id for s in tree.body if isinstance(s, ast.Expr)
              and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name)}
    checks = []
    for node in tree.body:
        if isinstance(node, ast.Assert):
            checks.append(node)
        if isinstance(node,ast.FunctionDef) and node.name.startswith("test"):
            require(node.name in called, "uncalled_test")
            checks.extend(s for s in node.body if isinstance(s,ast.Assert))
    unique = {ast.dump(node.test) for node in checks
              if any(isinstance(n, (ast.Name,ast.Call)) for n in ast.walk(node.test))}
    require(len(unique) >= minimum, "insufficient_assertions")


def _validate_algorithm(row: dict) -> None:
    payload = row["verifier_payload"]
    reference = row["ground_truth"]
    tests = payload["test_code"]
    _validate_tests(tests, 3)
    require(not has_unverified_code_signature(row), "unverified_signature")
    require(score_verifiable_task(row, reference) == 1.0, "reference_failed_tests")
    if row.get("generation"):
        # Generated suites have independent enumerated labels with at least two values.
        return
    # A legacy suite consisting only of e.g. positive classification examples
    # would reward a constant function. Observe actual top-level return values.
    match = re.match(r"def (\w+)\(", payload["function_decl"])
    require(match, "invalid_declaration")
    name = match[1]
    instrumented = f"""_ref_fn = {name}
_seen = set()
_depth = 0
def _observe(*args, **kwargs):
    global _depth
    _depth += 1
    try:
        result = _ref_fn(*args, **kwargs)
        if _depth == 1:
            _seen.add(repr(result))
        return result
    finally:
        _depth -= 1
{name} = _observe
{tests}
assert len(_seen) >= 2
"""
    require(grade_python_solution(reference, instrumented), "constant_or_unobserved_output")


def _validate_project(payload: dict) -> None:
    starter = payload["starter_files"]
    repaired = payload["reference_files"]
    require(valid_modules(starter) and valid_modules(repaired), "invalid_modules")
    require(starter.keys() == repaired.keys() and starter != repaired, "invalid_reference_patch")
    public = payload["public_test_code"]
    hidden = payload["test_code"]
    _validate_tests(public, 1)
    _validate_tests(hidden, 2)
    require(ast.dump(_parse(public)) != ast.dump(_parse(hidden)), "identical_public_hidden")
    combined = public + "\n" + hidden
    # A timeout, syntax error or missing dependency is not evidence of a bug.
    failure_check = ("try:\n" + textwrap.indent(combined, "    ")
                     + "\nexcept AssertionError:\n    pass\nelse:\n    raise RuntimeError('starter passed')")
    require(grade_modules(starter, failure_check), "starter_missing_assertion_failure")
    require(grade_modules(repaired, public), "repair_failed_public")
    require(grade_modules(repaired, hidden), "repair_failed_hidden")
    require(grade_modules(repaired, combined), "repair_failed_full_suite")


def _validate_lean(row: dict) -> None:
    target = resolve_lean4_target(row)
    require(target, "lean_no_target")
    code = bind_lean4_response(row["ground_truth"], row)
    require(code and f"#print axioms {target[0]}" in code, "lean_invalid_binding")
    # This version uses only the standard Lean prelude. Run the actual compiler
    # on the exact bound declaration that runtime scoring will submit.
    with tempfile.TemporaryDirectory(dir=runtime.SHM_TMP_ROOT, prefix="atsa_lean_admit_") as ws:
        cmd = build_bwrap_command(
            [str(runtime.LEAN_BIN), "-j1", "--stdin"],
            workspace_dir=Path(ws), python_bin=str(runtime.LEAN_BIN),
        )
        try:
            result = subprocess.run(cmd, text=True, input=code, capture_output=True,
                                    timeout=5, env=sandboxed_env())
        except subprocess.TimeoutExpired as exc:
            raise Rejected("lean_timeout") from exc
    require(result.returncode == 0, "lean_compilation_failed")
    require(_lean_axioms_clean(result.stdout+"\n"+result.stderr, require_axiom_report=True),
            "lean_untrusted_axiom")


def _validate_tool(row: dict, resources: SharedRLToolResources) -> None:
    job = row["verifier_payload"]["tool_job"]
    session = EpisodeEnvSession(row, resources)
    harness = session.harness
    require(harness is not None, "missing_harness")
    commands = tool_commands(row["template_id"].split(".")[-1],job)
    try:
        if job["mode"] == "staged":
            wrong = format_harness_action(
                "run_python", "open('input.json').read()\nopen('stage.txt','w').write('-999')", harness,
            )
            outcome = session.step_turn(wrong, [], is_final_allowed_turn=False)
            require(outcome.had_error and not outcome.done and not session.tool_stage_ready,
                    "no_retry_feedback")
        for command in commands:
            action = format_harness_action("run_python",command,harness)
            outcome = session.step_turn(action, [], is_final_allowed_turn=False)
            require(not outcome.had_error and not outcome.done, "tool_reference_failed")
        result = outcome.observation_text.removeprefix("[Sandbox Output]\n").splitlines()[0].strip()
        require(result == row["ground_truth"], "wrong_tool_output")
        submit = format_harness_action("submit_answer",result,harness)
        terminal = session.step_turn(submit, [], is_final_allowed_turn=True)
        require(terminal.done and score_rl_v3_episode(row,session) == 1.0,"tool_submission_failed")
    finally:
        session.close()


@cache
def _math_tokenizer():
    from transformers import AutoTokenizer
    from src.rl_v3.envs import validate_rl_tokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(runtime.DONOR_DIR), trust_remote_code=True, local_files_only=True)
    validate_rl_tokenizer(tokenizer, runtime.DONOR_DIR)
    return tokenizer


def _validate_advanced_math(row: dict, resources: SharedRLToolResources) -> None:
    from tools.verified_rl_advanced_math import advanced_math_holdout, checked_math_episode, validate_advanced_math

    if row["split"] == "eval":
        encoded = json.dumps(row, sort_keys=True, allow_nan=False)
        require(any(encoded == json.dumps(probe, sort_keys=True) for probe in advanced_math_holdout()),
                "advanced_math_holdout_mismatch")
    else:
        require(validate_advanced_math(row), "advanced_math_mismatch")
    if not is_bwrap_available(resources.python_bin):
        raise RuntimeError("Advanced math admission requires working bubblewrap isolation")
    checked_math_episode(row, resources, _math_tokenizer())


def validate_task(row: dict[str, Any], resources: SharedRLToolResources) -> None:
    """Recompute labels and run references. Unrecognized task formats fail closed."""
    for key in ("source_dataset","source_id","task_id","template_id","prompt"):
        require(isinstance(row.get(key),str) and row[key].strip(), f"missing_{key}")
    require(row.get("split") in {"train", "eval"}, "unknown_split")
    require(type(row.get("difficulty_tier")) is int and row["difficulty_tier"] in range(1,5),
            "invalid_tier")
    require(isinstance(row.get("verifier_payload"),dict),"invalid_payload")
    track = row["rl_track"]
    require(track in RL_V3_TRACKS,"unknown_track")
    require(not any(k in row for k in ("verifier", "test_code", "gold_answer", "media_refs")),
            "ambiguous_verifier")
    require(not has_explicit_cot_leak(json.dumps(row, ensure_ascii=False)), "forbidden_text")
    require("<|im_start|>" not in row["prompt"] and "<|im_end|>" not in row["prompt"], "chat_delimiter")
    if "generation" in row:
        generation = row["generation"]
        family = row["template_id"].partition(".")[2]
        canonical = generated_task(row["split"],track,family,generation["index"],generation["seed"])
        require(row == canonical, "generated_task_mismatch")
    elif row.get("source_kind") == "arithmetic_v2":
        from tools.verified_rl_arithmetic import validate_arithmetic

        require(validate_arithmetic(row), "arithmetic_mismatch")
    elif row.get("source_kind") == "derived_science":
        from tools.verified_rl_science import validate_science

        require(validate_science(row), "science_mismatch")
    elif row.get("source_kind") == "derived_graph":
        from tools.verified_rl_graph import validate_graph

        require(validate_graph(row), "graph_mismatch")
    elif row.get("source_kind") == "derived_quantitative":
        from tools.verified_rl_quantitative import validate_quantitative

        require(validate_quantitative(row), "quantitative_mismatch")
    elif row.get("source_kind") == "advanced_math":
        _validate_advanced_math(row, resources)
    elif row.get("source_kind") == "revalidated_math":
        from tools.verified_rl_math_sources import validate_legacy_math

        require(row["split"] == "train" and track in {"math_tir", "stem_logic_long"}
                and validate_legacy_math(row), "legacy_math_mismatch")
    else:
        require(row.get("source_kind") in {"revalidated_python", "upstream_git_fix"}
                and track in {"code_algo","swe_workspace"} and row["verifier_type"] == "code_test",
                "unknown_provenance")
        if row["source_kind"] == "revalidated_python":
            _validate_legacy_python(row)
    if track in {"math_tir", "stem_logic_long", "agentic_ood_harness"}:
        gold = row["ground_truth"]
        require(score_verifiable_task(row, gold) == 1.0, "unscorable_answer")
        if row["verifier_type"] == "mcq":
            for option in "ABCD":
                require(score_verifiable_task(row, option) == float(option == gold), "ambiguous_option")
            return
        numerator, slash, denominator = gold.partition("/")
        neighbor = f"{int(numerator) + 1}{slash}{denominator}"
        require(score_verifiable_task(row, neighbor) == 0.0, "inexact_answer_accepted")
        if track != "agentic_ood_harness":
            return
    if not is_bwrap_available(resources.python_bin):
        raise RuntimeError("Admission requires working bubblewrap isolation")
    if track == "code_algo":
        _validate_algorithm(row)
    elif track == "swe_workspace":
        _validate_project(row["verifier_payload"])
    elif track == "lean4_formal":
        _validate_lean(row)
    elif track == "agentic_ood_harness":
        _validate_tool(row,resources)

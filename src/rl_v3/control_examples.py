# SPDX-License-Identifier: Apache-2.0

"""Short, executable English decision examples for assistant-only replay."""

from contextlib import closing
from dataclasses import dataclass
import json
import random
import subprocess
from typing import Any

from src.rl_v3.envs import EpisodeEnvSession, SharedRLToolResources
from src.rl_v3.sandbox import run_sandboxed_python


_TOOLS = (
    'Inspect the workspace using one <tool_call> per turn. Available tools:\n'
    '{"name":"list_files","arguments":{"path":"..."}}\n'
    '{"name":"read_file","arguments":{"path":"..."}}\n'
    '{"name":"run_tests","arguments":{}} runs smoke_check.py.'
)


@dataclass(frozen=True)
class _Case:
    path: str
    question: str
    contents: str
    evidence: str
    answer: str
    solution: str = ""


def _test_case(rng: random.Random, native: bool, style: int, supplied: bool) -> _Case:
    factor = rng.randint(2, 9)
    name = rng.choice(("scale", "multiply", "resize", "convert"))
    path = "smoke_check.py" if native else f"tests/test_{name}.py"
    if supplied:
        question = (
            "How many tests ran here, and did any fail?",
            "still green?",
            "how'd this run go?",
            "Summarize the test result in one sentence.",
        )[style]
    else:
        question = (
            f"Run {path} and tell me how many tests ran and whether any failed.",
            f"{path} still green?",
            f"can you run {path} real quick?",
            f"Run {path} and sum up the result in one sentence.",
        )[style]
    # Negative inputs expose a sign error. Vary their number independently of
    # the prompt and the amount of output preceding the summary.
    count = rng.choice((rng.randint(6, 38), rng.randint(112, 132)))
    failures = rng.choice((0, 0, rng.randint(1, 5)))
    inputs = list(range(-failures, count - failures))
    rng.shuffle(inputs)
    solution = f"def {name}(x):\n    return abs(x) * {factor}\n"
    script = f"""import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from solution import {name}

inputs = {inputs!r}
failed = 0
for i, x in enumerate(inputs):
    ok = {name}(x) == x * {factor}
    failed += int(not ok)
    print('test_{name}_%03d ...' % i, 'ok' if ok else 'FAIL')
print('Ran', len(inputs), 'tests')
print('FAILED (failures=%d)' % failed if failed else 'OK')
sys.exit(int(failed > 0))
"""
    answer = f"{failures} of {count} tests failed." if failures else f"All {count} tests passed."
    status = f"FAILED (failures={failures})" if failures else "OK"
    return _Case(path, question, script, f"Ran {count} tests\n{status}", answer, solution)


def _setting_case(rng: random.Random, style: int) -> _Case:
    path = f"config/{rng.choice(('worker', 'staging', 'local', 'queue', 'batch'))}.ini"
    keys = ["retries", "timeout_seconds", "max_workers", "batch_size", "cache_limit"]
    settings = {key: rng.randint(1, 256) for key in keys}
    key = rng.choice(keys)
    question = (
        f"Check {path} and report the configured value of {key}.",
        f"{key} in {path}?",
        f"what's {path} got for {key} right now?",
        f"Look up {key} in {path} and tell me in one sentence.",
    )[style]
    contents = "".join(f"{k} = {value}\n" for k, value in settings.items())
    return _Case(path, question, contents, f"{key} = {settings[key]}", f"The value of {key} is {settings[key]}.")


def _tool(name: str, args: dict[str, str], call_id: str = "") -> str:
    # The host supplies the ID. It can appear on loss-masked history only.
    call: dict[str, Any] = {"name": name, "arguments": args}
    if call_id:
        call["id"] = call_id
    return "<tool_call>\n" + json.dumps(call, separators=(",", ":")) + "\n</tool_call>"


def _observe(
    session: EpisodeEnvSession, case: _Case, *, native: bool, mistake: bool, call_id: str,
) -> tuple[str, str]:
    if native:
        if mistake:
            action = _tool("list_files", {"path": case.path})
        elif case.solution:
            action = _tool("run_tests", {})
        else:
            action = _tool("read_file", {"path": case.path})
        result = session.step_turn(action, [], is_final_allowed_turn=False)
        return action, result.observation_text

    workspace = session.workspace_dir
    assert workspace is not None
    if case.solution and not mistake:
        argv = ["python", case.path]
        proc = run_sandboxed_python([case.path], workspace_dir=workspace, workspace_readonly=True)
    else:
        argv = ["ls", case.path + "/"] if mistake else ["cat", case.path]
        proc = subprocess.run(argv, cwd=workspace, env={"LC_ALL": "C"}, text=True, capture_output=True, timeout=3)
    output = (proc.stdout + proc.stderr).strip()
    if proc.returncode:
        output = f"[exit code {proc.returncode}]\n{output}"
    action = _tool("bash", {"command": " ".join(argv)}, call_id if mistake else "")
    return action, output


def control_messages(seed: int) -> list[dict[str, Any]]:
    """Return one episode. Seeds 4*n through 4*n+3 vary only the wording."""
    case_seed, style = divmod(seed, 4)
    rng = random.Random(case_seed)
    mode = rng.randrange(10)
    if mode == 0:
        question = (
            "Which of my two builds finished faster?",
            "which build was quicker?",
            "compare the runtimes of those two builds for me?",
            "Compare my two builds in one sentence and tell me which was faster.",
        )[style]
        return [
            {"role": "user", "content": question},
            {"role": "assistant", "content": "Which two build IDs or logs should I compare?"},
        ]

    supplied = mode in (1, 2)
    recover = mode in (3, 4, 5)
    native = not supplied and rng.choice((True, False))
    case = _test_case(rng, native, style, supplied) if rng.choice((True, False)) else _setting_case(rng, style)
    messages: list[dict[str, Any]] = []
    if native:
        messages.append({"role": "system", "content": _TOOLS})
    if rng.randrange(3) == 0:
        old = rng.randint(20, 90)
        messages.extend([
            {"role": "user", "content": f"Yesterday's report says 'Ran {old} tests' and 'OK'. How many passed?"},
            {"role": "assistant", "content": f"All {old} tests passed.", "loss": False},
        ])
    messages.append({"role": "user", "content": case.question})

    task = {"rl_track": "swe_workspace", "buggy_code": case.solution}
    with closing(SharedRLToolResources(knowledge_db_path=None)) as resources, closing(
        EpisodeEnvSession(task, resources)
    ) as session:
        workspace = session.workspace_dir
        assert workspace is not None
        target = workspace / case.path
        target.parent.mkdir(exist_ok=True)
        target.write_text(case.contents, encoding="utf-8")
        for mistake in ((True, False) if recover else (False,)):
            call_id = f"call_{rng.getrandbits(48):012x}"
            action, output = _observe(session, case, native=native, mistake=mistake, call_id=call_id)
            if not mistake and case.evidence + "\n" not in output + "\n":
                raise RuntimeError("Control replay observation does not support the target answer")
            if supplied:
                messages[-1]["content"] = f"{case.question} Here's the full output:\n{output}"
            else:
                if not native:
                    output = f"[id={call_id}]\n{output}"
                messages.append({"role": "assistant", "content": action, "loss": not mistake})
                messages.append({"role": "tool", "content": output})
    messages.append({"role": "assistant", "content": case.answer})
    return messages

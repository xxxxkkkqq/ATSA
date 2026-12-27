# SPDX-License-Identifier: Apache-2.0

"""Offline L3 math tool demonstrations. Only the fixed program templates are executed."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, closing
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from itertools import combinations, combinations_with_replacement, product
import json
from pathlib import Path
import random
import re
import sys
from typing import Iterator

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


SOURCE = "atsa/math-execution-20261228"
VERSION = "math-execution-v1"
AUTHOR = "OpenAI Codex (GPT-6)"
DATE = "2026-12-28"
DEFAULT_SEED = 20261227
SANDBOX_PYTHON = "/usr/bin/python3"
TURN_CAP = 255  # Includes the closing marker on each assistant turn.
_FORMAT = " Give one exact value as an integer or a reduced fraction p/q."


@dataclass(frozen=True)
class Template:
    prompt: str
    code: str
    # Each error is a single, local API or arithmetic change to the correct program.
    errors: dict[str, tuple[int, str, str]]


_TEMPLATES = {
    "review_panels": Template(
        "Three disjoint departments have {}, {} and {} people. How many unordered panels of {} "
        "distinct people include every department and give no department a strict majority?",
        """from itertools import combinations
from math import comb
a, b, c, k = {}, {}, {}, {}
ways = 0
for i in range(1, k // 2 + 1):
    for j in range(1, k // 2 + 1):
        h = k - i - j
        if 1 <= h <= k // 2:
            ways += comb(a, i) * comb(b, j) * comb(c, h)
groups = [0] * a + [1] * b + [2] * c
assert ways == sum(len(set(p)) == 3 and 2 * max(map(p.count, p)) <= k
                   for p in combinations(groups, k))
print(ways)""",
        {"signature": (7, "comb(b, j)", "comb(b)"), "index": (2, "comb(a, i)", "comb(a, i[0])")},
    ),
    "ring_markers": Template(
        "A circular dial has {} labeled positions. How many subsets of {} positions can be lit if each "
        "clockwise gap between successive lit positions contains at least {} unlit positions, "
        "including the wraparound gap?",
        """from itertools import combinations
from math import comb
n, k, gap = {}, {}, {}
ways = 0
for lit in combinations(range(n), k):
    following = lit[1:] + (lit[0] + n,)
    if all(y - x > gap for x, y in zip(lit, following)):
        ways += 1
# Choose a marked start and distribute extra spaces among the gaps.
assert k * ways == n * comb(n - k * gap - 1, k - 1)
print(ways)""",
        {"signature": (8, "combinations(range(n), k)", "combinations(range(n), k, gap)")},
    ),
    "grid_imbalance": Template(
        "Choose an integer pair (x,y) uniformly from those with 1 <= x <= {}, 1 <= y <= {} "
        "and x + y <= {}. What is the exact expectation of |x - y|?",
        """from fractions import Fraction
a, b, s = {}, {}, {}
values = [abs(x - y) for x in range(1, a + 1)
          for y in range(1, min(b, s - x) + 1)]
cut = a + b - s
count = a * b - cut * (cut + 1) // 2
assert len(values) == count
assert sum(values) == sum(abs(2 * x - t) for t in range(2, s + 1)
                          for x in range(max(1, t - b), min(a, t - 1) + 1))
print(Fraction(sum(values), count))""",
        {"rational": (6, "(cut + 1) // 2", "(cut + 1) / 2")},
    ),
    "triangle_share": Template(
        "Choose uniformly among ordered triples (x,y,z) of positive integers satisfying "
        "x + y + z = {}, x < y and z <= {}. What is the probability that the three lengths "
        "form a nondegenerate triangle?",
        """from fractions import Fraction
n, cap = {}, {}
pairs = [(x, y) for x in range(1, (n + 1) // 2)
         for y in range(x + 1, n - x) if n - x - y <= cap]
hits = sum(2 * max(y, n - x - y) < n for x, y in pairs)
assert hits == sum(y - x < n - x - y < x + y for x, y in pairs)
# Remove equal pairs before identifying the two orders.
total = sum(n - z - 1 - ((n - z) % 2 == 0) for z in range(1, cap + 1)) // 2
assert len(pairs) == total
print(Fraction(hits, total))""",
        {"rational": (5, "cap + 1)) // 2", "cap + 1)) / 2"),
         "index": (2, "2 * max(y,", "2 * max(y[1],")},
    ),
}


def _parameters(family: str):
    if family == "review_panels":
        for a, b, c in combinations_with_replacement(range(3, 8), 3):
            for k in range(5, 10):
                if c > k // 2 and a + b + c >= k + 2:
                    yield a, b, c, k
    elif family == "ring_markers":
        for n, k, gap in product(range(10, 21), range(3, 7), range(1, 4)):
            if n > k * (gap + 1):
                yield n, k, gap
    elif family == "grid_imbalance":
        for a, b in combinations_with_replacement(range(4, 17), 2):
            for s in range(b + 2, a + b - 1):
                yield a, b, s
    elif family == "triangle_share":
        for n in range(12, 43):
            for cap in range(n // 4, 2 * n // 3 + 1):
                yield n, cap
    else:
        raise ValueError(f"unknown family: {family}")


def _enumerate(family: str, params: tuple[int, ...]) -> int | Fraction:
    """Obtain labels from finite sample spaces before rendering or running the programs."""
    if family == "review_panels":
        a, b, c, k = params
        panels = combinations(range(a + b + c), k)
        count = 0
        for panel in panels:
            first = sum(i < a for i in panel)
            third = sum(i >= a + b for i in panel)
            sizes = (first, k - first - third, third)
            count += min(sizes) > 0 and max(sizes) <= k // 2
        return count
    if family == "ring_markers":
        n, k, gap = params
        return sum(all((x + d) % n not in lit for x in lit for d in range(1, gap + 1))
                   for lit in combinations(range(n), k))
    if family == "grid_imbalance":
        a, b, s = params
        grid = product(range(1, a + 1), range(1, b + 1))
        diffs = [max(x, y) - min(x, y) for x, y in grid if x + y <= s]
        return Fraction(sum(diffs), len(diffs))
    if family == "triangle_share":
        n, cap = params
        total = hits = 0
        for x, y, z in product(range(1, n), range(1, n), range(1, cap + 1)):
            if x + y + z == n and x < y:
                total += 1
                hits += x + y > z and y + z > x and z + x > y
        return Fraction(hits, total)
    raise ValueError(f"unknown family: {family}")


@dataclass(frozen=True)
class Problem:
    family: str
    params: tuple[int, ...]
    answer: int | Fraction
    error_subtype: str | None

    @property
    def prompt(self) -> str:
        return _TEMPLATES[self.family].prompt.format(*self.params) + _FORMAT

    @property
    def code(self) -> str:
        return _TEMPLATES[self.family].code.format(*self.params)

    def failed_code(self, error_type: str) -> str:
        if not self.error_subtype or error_type != "TypeError":
            raise ValueError("expected a TypeError recovery")
        _, correct, mistake = _TEMPLATES[self.family].errors[self.error_subtype]
        return self.code.replace(correct, mistake, 1)

    def task(self) -> dict:
        source_id = self.family + ":" + ":".join(map(str, self.params))
        kind = "exact_integer" if self.answer.denominator == 1 else "exact_fraction"
        return {
            "task_id": f"{SOURCE}:{source_id}", "source_id": source_id,
            "source_dataset": SOURCE, "source_kind": "math_execution", "source_date": DATE,
            "template_id": f"math_tir.execution.{self.family}", "template_author": AUTHOR,
            "generator_version": VERSION, "capability_level": "L3", "difficulty_tier": 2,
            "rl_track": "math_tir", "split": "train", "math_role": "demo",
            "prompt": self.prompt, "ground_truth": str(self.answer), "verifier_type": "math",
            "verifier_payload": {kind: True, "strict_single_answer": True},
        }


def problems(seed: int = DEFAULT_SEED) -> Iterator[Problem]:
    """One fixed 15-instance draw per family, with unique parameters and labels."""
    seen = set()
    for family, template in _TEMPLATES.items():
        rng = random.Random(f"{VERSION}:{seed}:{family}")
        options = list(_parameters(family))
        rng.shuffle(options)
        modes = [name for name, (count, _, _) in template.errors.items() for _ in range(count)]
        modes.extend([None] * (15 - len(modes)))
        rng.shuffle(modes)
        for params in options:
            answer = _enumerate(family, params)
            if answer in seen or answer <= 0 or answer in params:
                continue
            if isinstance(answer, Fraction) and answer.denominator == 1:
                continue
            seen.add(answer)
            yield Problem(family, params, answer, modes.pop())
            if not modes:
                break
        if modes:
            raise ValueError(f"insufficient distinct answers for {family}")


def _failed_turn(problem, session, tokenizer, messages):
    from tools.phase2b_sources import format_tool_call_block
    from tools.verified_rl_python_retry import _failed_turn as python_failure

    if problem.error_subtype == "rational":
        # Fraction raises inside the standard library. Preserve its unaltered second frame.
        action = format_tool_call_block("run_python", {"code": problem.failed_code("TypeError")})
        ids = tokenizer.encode(action, add_special_tokens=False)
        if len(ids) + 1 > TURN_CAP:
            raise ValueError("overlong Fraction action")
        result = session.step_turn(action, ids, is_final_allowed_turn=False)
        feedback = result.rollout_observation
        paths = re.findall(r'File "([^"]+)"', feedback)
        if (result.done or not result.is_tool_call or not result.had_error or len(paths) != 2
                or paths[0] != "/workspace/_turn_exec.py"
                or not re.fullmatch(r"/usr/lib/python3\.\d+/fractions\.py", paths[1])):
            raise ValueError("expected the workspace and stdlib Fraction traceback")
        messages.append({"role": "assistant", "content": action, "loss": False})
        messages.append({"role": "tool", "content": feedback})
    else:
        ids = python_failure(problem, "TypeError", session, tokenizer, messages, TURN_CAP)
    expected = {
        "signature": ("comb expected 2 arguments, got 1" if problem.family == "review_panels"
                      else "combinations() takes at most 2 arguments (3 given)"),
        "rational": "both arguments should be Rational instances",
        "index": "'int' object is not subscriptable",
    }
    if messages[-1]["content"].splitlines()[-1] != "TypeError: " + expected[problem.error_subtype]:
        raise ValueError("wrong Python failure subtype")
    return ids


def _episode(problem, tokenizer, resources):
    from src.rl_v3.envs import (
        EpisodeEnvSession, build_track_prompt_ids, render_user_prompt_for_task, system_prompt_for_task,
    )
    from src.rl_v3.objectives import score_rl_v3_episode
    from src.rl_v3.rollout import task_turn_tokens
    from src.rl_v3.targeted_replay import (
        PROGRAMMATIC_TEMPLATE, REPLAY_LIMIT, _CHATML_HEADERS, _IM_END, _NEWLINE,
        _check_tool_mask, _tool_assistant_spans,
    )
    from src.sft_loss_mask import audit_chatml_loss_mask, encode_assistant_only_episode
    from tools.verified_rl_checked_calc import _run

    task = problem.task()
    messages = [
        {"role": "system", "content": system_prompt_for_task(task)},
        {"role": "user", "content": render_user_prompt_for_task(task)},
    ]
    limit = task_turn_tokens(task, REPLAY_LIMIT, policy="task-v2")
    with closing(EpisodeEnvSession(task, resources)) as session:
        failed = _failed_turn(problem, session, tokenizer, messages) if problem.error_subtype else None
        value, action_ids = _run(session, tokenizer, messages, problem.code, TURN_CAP, supervise=True)
        final = rf"\boxed{{{value}}}"
        final_ids = tokenizer.encode(final, add_special_tokens=False)
        session.step_turn(final, final_ids, is_final_allowed_turn=True)
        if session.protocol_errors or not session.python_answer_match or score_rl_v3_episode(task, session) != 1:
            raise ValueError(f"invalid final answer for {task['task_id']}")
        messages.append({"role": "assistant", "content": final})

    episode = encode_assistant_only_episode(tokenizer, messages, max_tokens=REPLAY_LIMIT)
    ids = list(episode.input_ids)
    prompt = build_track_prompt_ids(tokenizer, task)
    spans = _tool_assistant_spans(ids, _CHATML_HEADERS, _IM_END, (_NEWLINE,), check_donor_tokens=True)
    expected = ([failed] if failed else []) + [action_ids, final_ids]
    if ids[:len(prompt)] != prompt or len(spans) != len(expected):
        raise ValueError("prompt or assistant turn count mismatch")
    for (lo, hi), body in zip(spans, expected, strict=True):
        if ids[lo:hi] != [*body, _IM_END] or hi - lo > min(TURN_CAP, limit):
            raise ValueError("incomplete or modified assistant turn")
    mask = [False] * len(ids)
    for lo, hi in spans[-2:]:
        mask[lo:hi] = [True] * (hi - lo)
    if tuple(mask) != episode.target_mask or not audit_chatml_loss_mask(tokenizer, ids, mask)["ok"]:
        raise ValueError("incorrect assistant loss mask")

    kind = "python_retry" if failed else "python_short"
    row = {
        "source": SOURCE, "sample_id": f"{kind}:{task['task_id']}", "instance": task["task_id"],
        "track": task["rl_track"], "template_id": task["template_id"], "source_kind": task["source_kind"],
        "capability_level": task["capability_level"], "difficulty_tier": task["difficulty_tier"],
        "source_date": DATE, "generated_on": DATE, "template_author": AUTHOR,
        "generator_version": VERSION, "authoring": PROGRAMMATIC_TEMPLATE,
        "tool_checked": True, "direct_answer": False, "turn_limit": limit, "recovery_kind": kind,
        "supervised_ranges": episode.supervised_ranges,
    }
    if failed:
        lo = len(prompt)
        row.update(failure_origin="python_exception", error_type="TypeError", error_subtype=problem.error_subtype,
                   failure_ranges=[(lo, lo + len(failed))], failure_tokens=[len(failed)])
    _check_tool_mask(row, spans, (0,) if failed else (), "python_exception" if failed else None)
    record = {"task_id": task["task_id"], "messages": messages, "pool": "sft_math", "row": row,
              "input_ids": ids, "target_mask": mask}
    return task, record, episode


def checked_examples(tokenizer, seed: int = DEFAULT_SEED):
    """Yield the task and its replay-ready record only after packed causal-shift checks."""
    from src.rl_v3.envs import SharedRLToolResources
    from src.rl_v3.sandbox import is_bwrap_available
    from src.sft_loss_mask import verify_packed_causal_shift

    if not is_bwrap_available(SANDBOX_PYTHON):
        raise RuntimeError("math execution examples require bwrap")
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None, python_bin=SANDBOX_PYTHON)) as resources:
        batch = [_episode(p, tokenizer, resources) for p in problems(seed)]
    _, _, targets = verify_packed_causal_shift([episode for _, _, episode in batch])
    expected = [token for _, record, _ in batch for lo, hi in record["row"]["supervised_ranges"]
                for token in record["input_ids"][lo:hi]]
    if targets.tolist() != expected:
        raise ValueError("packed causal targets disagree with supervised ranges")
    for task, record, _ in batch:
        yield task, record


def _json_line(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _artifacts(tokenizer_dir: Path, seed: int) -> dict[str, bytes]:
    from transformers import AutoTokenizer
    from src.rl_v3.envs import validate_rl_tokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True, local_files_only=True)
    validate_rl_tokenizer(tokenizer, tokenizer_dir)
    tasks, records = zip(*checked_examples(tokenizer, seed), strict=True)
    files = {
        "tasks.jsonl": b"".join(map(_json_line, tasks)),
        "episodes.jsonl": b"".join(map(_json_line, records)),
    }
    rows = [r["row"] for r in records]
    supervised = [hi - lo for row in rows for lo, hi in row["supervised_ranges"]]
    failures = [n + 1 for row in rows for n in row.get("failure_tokens", ())]
    lengths = [len(r["input_ids"]) for r in records]
    manifest = {
        "schema": "atsa-offline-math-execution-v1", "source": SOURCE, "generated_on": DATE,
        "generator_version": VERSION, "template_author": AUTHOR, "seed": seed,
        "generator_sha256": _sha256(Path(__file__)), "tokenizer_sha256": _sha256(tokenizer_dir / "tokenizer.json"),
        "sandbox": "bwrap", "sandbox_python": SANDBOX_PYTHON, "sandbox_python_sha256": _sha256(Path(SANDBOX_PYTHON)),
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        "counts": {"episodes": len(tasks), "by_template": Counter(t["template_id"] for t in tasks),
                   "by_mode": Counter(row.get("error_subtype", "direct") for row in rows),
                   "python_calls": len(rows) + len(failures), "supervised_turns": len(supervised),
                   "input_tokens": sum(lengths), "target_tokens": sum(supervised),
                   "masked_failure_tokens_including_close": sum(failures),
                   "max_assistant_tokens_including_close": max(supervised + failures),
                   "max_episode_tokens": max(lengths)},
    }
    files["manifest.json"] = _json_line(manifest)
    return files


def _save_or_verify(directory: Path, files: dict[str, bytes], verify: bool) -> None:
    if verify:
        # Recompute the trusted templates and receipts from the seed. Never execute candidate text.
        for name, data in files.items():
            if (directory / name).read_bytes() != data:
                raise ValueError(f"candidate differs from fresh sandbox replay: {name}")
        return
    # mkdir reserves this path for exactly one writer. Publish the manifest last.
    with ExitStack() as rollback:
        directory.mkdir()
        rollback.callback(directory.rmdir)
        for name in ("tasks.jsonl", "episodes.jsonl", "manifest.json"):
            path = directory / name
            with path.open("xb") as stream:
                rollback.callback(path.unlink)
                stream.write(files[name])
        rollback.pop_all()


def main():
    from src.runtime_config import DONOR_DIR

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New output directory, or existing directory with --verify")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--tokenizer-dir", type=Path, default=DONOR_DIR)
    parser.add_argument("--verify", action="store_true", help="Regenerate from the trusted seed and compare every byte")
    args = parser.parse_args()
    if not args.verify and args.directory.exists():
        parser.error("Choose a new directory or use --verify")
    files = _artifacts(args.tokenizer_dir, args.seed)
    _save_or_verify(args.directory, files, args.verify)
    print(json.loads(files["manifest.json"])["counts"])


if __name__ == "__main__":
    main()

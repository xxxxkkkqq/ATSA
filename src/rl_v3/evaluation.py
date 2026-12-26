# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Fixed six-draw RL evaluation, shared by offline scoring and training checkpoints."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import random
import tempfile
from typing import Any

import numpy as np
import torch

from src import runtime_config as runtime
from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS, OmniLanguageEngine
from src.rl_v3.envs import SharedRLToolResources, build_track_prompt_ids
from src.rl_v3.rollout import (
    BUDGET_HIT_FIELDS,
    PYTHON_EVENTS,
    SWE_EVENTS,
    load_and_configure_rl_v3_engine,
    max_prompt_tokens,
    rollout_multiplexed_wave,
)
from src.rl_v3.tasks import RL_V3_TRACKS, load_admitted_manifest

_SEED = 20261225
_TASKS_PER_WAVE = 4
_DRAWS = 6
_DECODE = {
    "group_size": _DRAWS,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "max_episode_tokens": runtime.RL_MAX_EPISODE_TOKENS,
    "max_turn_tokens": runtime.RL_MAX_TURN_TOKENS,
    "max_turns": runtime.RL_MAX_TURNS,
    "sandbox_timeout": 3.5,
}


@dataclass
class _Counts:
    groups: int = 0
    correct: int = 0
    first_correct: int = 0
    solved: int = 0
    signal_groups: int = 0
    generated_tokens: int = 0
    tool_successes: int = 0
    tool_errors: int = 0
    tool_rejections: int = 0
    protocol_errors: int = 0
    retry_opportunities: int = 0
    retry_tool_successes: int = 0
    retry_successes: int = 0
    error_recoveries: int = 0
    truncated: int = 0
    terminal_truncated: int = 0
    token_truncated: int = 0
    terminal_token_truncated: int = 0
    budget_exhausted: int = 0
    recovered_token_truncations: int = 0

    def add_episode(self, episode: dict[str, Any]) -> None:
        lengths = episode["turn_token_counts"]
        tools = episode["turn_tool_status"]
        errors = episode["turn_had_error"]
        cuts = episode["turn_truncated"]
        exhausted = episode["budget_exhausted"]
        if not lengths or not len(lengths) == len(tools) == len(errors) == len(cuts):
            raise ValueError("incomplete per-turn evaluation events")
        if any(type(n) is not int or n <= 0 for n in lengths):
            raise ValueError("each assistant turn must have generated tokens")
        if any(status not in ("none", "ok", "error", "rejected") for status in tools):
            raise ValueError("unknown tool status")
        if not all(type(flag) is bool for flag in [*errors, *cuts, exhausted]):
            raise ValueError("expected boolean error and truncation flags")
        self.generated_tokens += sum(lengths)
        self.tool_successes += tools.count("ok")
        self.tool_errors += tools.count("error")
        self.tool_rejections += tools.count("rejected")
        self.protocol_errors += episode["protocol_errors"]
        token_cut = any(cuts)
        self.truncated += token_cut or exhausted
        self.terminal_truncated += cuts[-1] or exhausted
        self.token_truncated += token_cut
        self.terminal_token_truncated += cuts[-1]
        self.budget_exhausted += exhausted
        # Recovery here means the episode finished within budget, regardless of reward.
        self.recovered_token_truncations += token_cut and not cuts[-1] and not exhausted

        # Only episodes with another assistant turn actually received feedback.
        # Solving directly after a failure is recovery, but has no successful tool retry.
        if any(errors[:-1]):
            later_success = "ok" in tools[errors.index(True) + 1 :]
            self.retry_opportunities += 1
            self.retry_tool_successes += later_success
            self.retry_successes += int(episode["reward"]) * later_success
            self.error_recoveries += int(episode["reward"])

    def add_group(self, episodes: list[dict[str, Any]]) -> None:
        if len(episodes) != _DRAWS or any(ep["reward"] not in (0, 1) for ep in episodes):
            raise ValueError("pass@6 requires exactly six binary verifier outcomes per question")
        correct = sum(int(ep["reward"]) for ep in episodes)
        self.groups += 1
        self.correct += correct
        self.first_correct += int(episodes[0]["reward"])
        self.solved += correct > 0
        self.signal_groups += 0 < correct < _DRAWS
        for episode in episodes:
            self.add_episode(episode)

    def report(self) -> dict[str, Any]:
        episodes = self.groups * _DRAWS
        calls = self.tool_successes + self.tool_errors
        attempts = calls + self.tool_rejections
        retries = self.retry_opportunities
        # HumanEval estimator 1 - C(n-c,k)/C(n,k), with n=6 for every question.
        # DAPO's nonzero within-question variance selects 0 < c < n for binary rewards.
        return {
            **asdict(self),
            "episodes": episodes,
            "pass@1": self.correct / episodes,
            "pass@6": self.solved / self.groups,
            "first_draw_pass@1": self.first_correct / self.groups,
            "tool_calls": calls,
            "tool_attempts": attempts,
            "tool_success_rate": self.tool_successes / attempts if attempts else None,
            "tool_execution_success_rate": self.tool_successes / calls if calls else None,
            "retry_success_rate": self.retry_successes / retries if retries else None,
            "retry_tool_success_rate": self.retry_tool_successes / retries if retries else None,
            "error_recovery_rate": self.error_recoveries / retries if retries else None,
            "truncation_rate": self.truncated / episodes,
            "terminal_truncation_rate": self.terminal_truncated / episodes,
            "token_truncation_rate": self.token_truncated / episodes,
            "terminal_token_truncation_rate": self.terminal_token_truncated / episodes,
            "budget_exhausted_rate": self.budget_exhausted / episodes,
            "recovered_token_truncation_rate": self.recovered_token_truncations / episodes,
            "signal_groups_per_mtok": 1e6 * self.signal_groups / self.generated_tokens,
        }


def summarize_groups(groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool raw numerators and denominators, including all-zero and all-one groups."""
    if not groups or len({group["task_id"] for group in groups}) != len(groups):
        raise ValueError("fixed evaluation requires nonempty, unique question groups")
    by_track = {track: _Counts() for track in RL_V3_TRACKS}
    overall = _Counts()
    for group in groups:
        by_track[group["rl_track"]].add_group(group["episodes"])
        overall.add_group(group["episodes"])
    return {
        "overall": overall.report(),
        "by_track": {track: counts.report() for track, counts in by_track.items() if counts.groups},
    }


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _atomic_json(path: Path, contents: Any) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(contents, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)


def _select_tasks(data: bytes, per_track: int) -> list[dict[str, Any]]:
    if per_track < 0:
        raise ValueError("per_track must be non-negative")
    pools = {track: defaultdict(list) for track in RL_V3_TRACKS}
    for line in data.splitlines():
        task = json.loads(line)
        pools[task["rl_track"]][task["template_id"]].append(task)

    # Visit a different template before repeating one. Interleave domains so that
    # periodic subsets are prefixes of the same fixed, deterministic schedule.
    selected = []
    for track, templates in pools.items():
        ordered_templates = sorted(templates, key=lambda name: _digest([_SEED, name]))
        rows = [
            sorted(templates[name], key=lambda row: _digest([_SEED, row["task_id"]]))
            for name in ordered_templates
        ]
        choices = [task for group in zip_longest(*rows) for task in group if task is not None]
        if not choices or len(choices) < per_track:
            raise ValueError(f"fixed evaluation has only {len(choices)} tasks on {track}")
        selected.append(choices[:per_track] if per_track else choices)
    return [task for group in zip_longest(*selected) for task in group if task is not None]


def _episode_record(episode: dict[str, Any]) -> dict[str, Any]:
    """Persist verifier outcomes and token accounting without prompts or hidden test text."""
    generated = [
        token for token, keep in zip(episode["input_ids"], episode["target_mask"], strict=True) if keep
    ]
    if len(generated) != sum(episode["turn_token_counts"]):
        raise ValueError("generated-token count differs from the assistant mask")
    dispatched = sum(status in ("ok", "error") for status in episode["turn_tool_status"])
    if dispatched != episode["tool_calls"]:
        raise ValueError("tool event count differs from the environment")
    fields = (
        "reward", "turn_token_counts", "turn_tool_status", "turn_had_error",
        "turn_truncated", "budget_exhausted", "protocol_errors",
    )
    result = {**{key: episode[key] for key in fields}, "generated_sha256": _digest(generated)}
    for key in (*BUDGET_HIT_FIELDS, "prompt_tokens", "context_tokens"):
        if key in episode:
            result[key] = episode[key]
    if episode.get("track") == "swe_workspace" and "swe_actions" in episode:
        for key in ("swe_actions", "swe_edit_errors", "swe_module_changes"):
            if key in episode and len(episode[key]) != len(episode["turn_token_counts"]):
                raise ValueError("incomplete workspace action history")
        for key in ("swe_actions", "workspace_edited", "tested_after_edit"):
            result[key] = episode[key]
        for key in ("public_pass_after_edit", "swe_edit_errors", "swe_module_changes", "swe_modules_changed", *SWE_EVENTS):
            if key in episode:
                result[key] = episode[key]
    if episode.get("track") in ("math_tir", "stem_logic_long"):
        if "python_results" in episode and len(episode["python_results"]) != len(episode["turn_token_counts"]):
            raise ValueError("incomplete Python execution history")
        for key in ("python_results", "python_called", *PYTHON_EVENTS):
            if key in episode:
                result[key] = episode[key]
        # Preserve the numerical response preview, excluding unfinished tool calls.
        if not episode.get("cot_leaked") and not episode.get("ended_on_tool_call"):
            result["answer_preview"] = episode.get("final_answer_text", "")[:512]
    return result


@contextmanager
def _isolated_policy(engine: OmniLanguageEngine, dev: torch.device) -> Iterator[None]:
    """Keep evaluation RNG, module modes, Adaptive-K and decode telemetry out of training."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    modes = [(module, module.training) for module in engine.modules()]
    settings = {
        key: value for key, value in vars(engine).items()
        if key.startswith("last_sweep2_") or key in (
            "sweep2_num_loops", "sweep2_early_stop_eps", "gradient_checkpointing"
        )
    }
    devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        try:
            engine.eval()
            engine.sweep2_num_loops = 4
            engine.sweep2_early_stop_eps = DEFAULT_ADAPTIVE_STOP_EPS
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            for module, training in modes:
                module.training = training
            for name, value in settings.items():
                setattr(engine, name, value)


class FixedRLEvaluator:
    """Resume at wave boundaries under an immutable prompt and sampling protocol."""

    def __init__(
        self, *, data_dir: Path, out_dir: Path, tok: Any,
        per_track: int = 0, knowledge_db: Path | None = runtime.KNOWLEDGE_DB,
    ) -> None:
        manifest = load_admitted_manifest(data_dir)
        data = (data_dir / "eval.jsonl").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != manifest["files"]["eval.jsonl"]["sha256"]:
            raise ValueError("fixed evaluation data changed after admission")
        self.tasks = _select_tasks(data, per_track)
        self.tok = tok
        self.prompts = [build_track_prompt_ids(tok, task) for task in self.tasks]
        limit = max_prompt_tokens(_DECODE["max_episode_tokens"], _DECODE["max_turn_tokens"])
        if any(not ids or len(ids) > limit for ids in self.prompts):
            raise ValueError("every fixed prompt must fit intact with room for a full turn")
        stop_ids = (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"))
        self.eos_ids = frozenset(int(x) for x in stop_ids if x is not None and int(x) >= 0)
        if not self.eos_ids:
            raise ValueError("fixed evaluation requires a tokenizer with stop tokens")
        self.protocol = {
            "schema": "atsa-rl-fixed-eval-v1",
            "stop_semantics_version": "chatml-paired-close-v2",
            "eval_sha256": digest,
            "knowledge_sha256": _sha256(knowledge_db) if knowledge_db and knowledge_db.is_file() else None,
            "task_ids": [task["task_id"] for task in self.tasks],
            "prompt_ids_sha256": _digest(self.prompts),
            "eos_ids": sorted(self.eos_ids),
            "seed": _SEED,
            "tasks_per_wave": _TASKS_PER_WAVE,
            "adaptive_max_loops": 4,
            "early_stop_eps": DEFAULT_ADAPTIVE_STOP_EPS,
            "decode": _DECODE,
        }
        self.protocol_sha256 = _digest(self.protocol)
        self.out_dir = out_dir
        self.runs = out_dir / "checkpoints"
        self.runs.mkdir(parents=True, exist_ok=True)
        with (out_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            protocol_path = out_dir / "protocol.json"
            if protocol_path.exists():
                if json.loads(protocol_path.read_text()) != self.protocol:
                    raise ValueError(f"fixed evaluation protocol differs in {out_dir}")
            else:
                _atomic_json(protocol_path, self.protocol)

    def _write_comparison(self) -> None:
        results = []
        for path in sorted(self.runs.glob("*.json")):
            run = json.loads(path.read_text())
            if run["protocol_sha256"] != self.protocol_sha256:
                raise ValueError(f"incompatible fixed evaluation results: {path}")
            if run["complete"]:
                results.append({**run["checkpoint"], **run["summary"]})
        _atomic_json(self.out_dir / "comparison.json", {
            "protocol_sha256": self.protocol_sha256,
            "results": results,
        })

    def evaluate(
        self, *, checkpoint: Path, resources: SharedRLToolResources, dev: torch.device,
        engine: OmniLanguageEngine | None = None, label: str | None = None,
        should_stop: Callable[[], bool] | None = None,
        adaptive_graph_stop: bool = False,
    ) -> dict[str, Any] | None:
        """Score a published model, reusing the live policy immediately after a trainer save."""
        manifest = json.loads((checkpoint / "manifest.json").read_text())
        if manifest.get("schema") != CHECKPOINT_SCHEMA or manifest["model"]["file"] != "model.safetensors":
            raise ValueError(f"invalid evaluation checkpoint: {checkpoint}")
        if manifest.get("metadata", {}).get("sampler"):
            if checkpoint.name.startswith(".") or any(
                not (checkpoint / name).is_file() or not (checkpoint / name).stat().st_size
                for name in ("train_state.pt", "sampler_state.json")
            ):
                raise ValueError(f"incomplete RL checkpoint: {checkpoint}")
        name = label or checkpoint.name
        if name in ("", ".", "..") or Path(name).name != name:
            raise ValueError("checkpoint label must be a single filename component")
        identity = {
            "label": name,
            "directory": checkpoint.name,
            "step": int(manifest["step"]),
            "model_sha256": _sha256(checkpoint / "model.safetensors"),
        }
        destination = self.runs / f"{name}.json"
        with (self.out_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            groups = []
            if destination.exists():
                previous = json.loads(destination.read_text())
                if previous["checkpoint"] != identity or previous["protocol_sha256"] != self.protocol_sha256:
                    raise ValueError(f"checkpoint identity or evaluation protocol changed: {name}")
                groups = previous["groups"]
                expected = self.protocol["task_ids"][:len(groups)]
                if [group["task_id"] for group in groups] != expected:
                    raise ValueError(f"invalid evaluation group order: {name}")
                if len(groups) == len(self.tasks) and previous["complete"]:
                    self._write_comparison()
                    return previous["summary"]
                if len(groups) % _TASKS_PER_WAVE or len(groups) >= len(self.tasks):
                    raise ValueError(f"invalid evaluation wave boundary: {name}")

            if should_stop and should_stop():
                return None
            if engine is None:
                engine, _ = load_and_configure_rl_v3_engine(
                    checkpoint, device=dev, gradient_checkpointing=False,
                )
            with _isolated_policy(engine, dev):
                for start in range(len(groups), len(self.tasks), _TASKS_PER_WAVE):
                    if should_stop and should_stop():
                        return None
                    seed = _SEED + start * 1009
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.random.default_generator.manual_seed(seed)
                    if dev.type == "cuda":
                        with torch.cuda.device(dev):
                            torch.cuda.manual_seed(seed)
                    end = start + _TASKS_PER_WAVE
                    tasks = self.tasks[start:end]
                    # V1 allows two retries. The graph split only changes how decode executes.
                    outputs = rollout_multiplexed_wave(
                        engine, self.tok, tasks, resources,
                        prompt_ids=self.prompts[start:end], eos_ids=self.eos_ids, dev=dev,
                        max_truncation_retries=2, adaptive_graph_stop=adaptive_graph_stop,
                        seed=seed, compute_decode_logprobs=False, collect_sampling_stats=False, **_DECODE,
                    )
                    for task, episodes in zip(tasks, outputs, strict=True):
                        groups.append({
                            "task_id": task["task_id"],
                            "rl_track": task["rl_track"],
                            "wave_seed": seed,
                            "episodes": [_episode_record(ep) for ep in episodes],
                        })
                    complete = len(groups) == len(self.tasks)
                    summary = summarize_groups(groups)
                    _atomic_json(destination, {
                        "checkpoint": identity,
                        "protocol_sha256": self.protocol_sha256,
                        "complete": complete,
                        "groups": groups,
                        "summary": summary if complete else None,
                    })
                    print(f"[fixed-eval] {name} {len(groups)}/{len(self.tasks)}", flush=True)

            self._write_comparison()
            return summary

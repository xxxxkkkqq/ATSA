# Copyright 2026
# SPDX-License-Identifier: Apache-2.0

"""Small shared helpers for coverage-complete RL runs and resumable live-policy state."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any


_CHECKPOINT_NAME_RE = re.compile(r"^step-(\d+)(?:-coverage-(\d+))?$")


def training_complete(step: int, max_updates: int, coverage: Any | None = None) -> bool:
    """A coverage run ends after scoring every requested row, not at an arbitrary update cap."""
    return bool(coverage.coverage_complete) if coverage is not None else step >= max_updates


def coverage_fields(coverage: Any | None) -> dict[str, Any]:
    return {"coverage": coverage.coverage_metrics()} if coverage is not None else {}


def checkpoint_name(step: int, coverage: Any | None = None) -> str:
    suffix = f"-coverage-{coverage.coverage_metrics()['scored']:08d}" if coverage is not None else ""
    return f"step-{step:08d}{suffix}"


def parse_checkpoint_sort_key(path: Path | str) -> tuple[int, int, str]:
    """Order `step-XXXXXXXX` and `step-XXXXXXXX-coverage-YYYYYYYY` directories numerically."""
    name = Path(path).name
    match = _CHECKPOINT_NAME_RE.match(name)
    if match is None:
        return (-1, -1, name)
    step = int(match.group(1))
    scored = int(match.group(2)) if match.group(2) is not None else -1
    return (step, scored, name)


def write_json_atomic(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def save_rl_training_checkpoint(
    checkpoint_dir: Path,
    model: Any,
    optimizer: Any,
    warp_buffer: Any,
    *,
    cursor: dict[str, Any],
    phase: str,
    contract: dict[str, Any],
    coverage: Any | None = None,
    curriculum: Any | None = None,
) -> None:
    """Save live weights/optimizer together; never save final blended weights as resumable state.

    A zero-signal round may advance coverage without changing the optimizer step. In that case
    the immutable model snapshot already exists and only the sampling sidecars need updating.
    """
    from safetensors.torch import save_file
    from src.omni_checkpoint import save_omni_checkpoint

    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        save_omni_checkpoint(
            checkpoint_dir, model, optimizer,
            cursor={**cursor, "policy_variant": "live"}, phase=phase, contract=contract,
        )
        temporary = checkpoint_dir / ".warp_state.tmp"
        save_file(warp_buffer.state_dict_tensors(), str(temporary))
        os.replace(temporary, checkpoint_dir / "warp_state.safetensors")
    if coverage is not None:
        write_json_atomic(checkpoint_dir / "coverage_state.json", coverage.state_dict())
    if curriculum is not None:
        write_json_atomic(checkpoint_dir / "curriculum_state.json", curriculum.state_dict())


def load_coverage_state(checkpoint_dir: Path, coverage: Any | None) -> None:
    if coverage is None:
        return
    path = Path(checkpoint_dir) / "coverage_state.json"
    if path.is_file():
        coverage.load_state_dict(json.loads(path.read_text(encoding="utf-8")))

# Copyright 2026
# SPDX-License-Identifier: Apache-2.0

"""Direct sequential Stage 4A (Single-Turn RLVR) -> Stage 4B (Multi-Turn Agentic RL) orchestrator.

Runs directly on CUDA without external systemd cgroup wrappers, automatically resumes from the
latest checkpoint if interrupted, exports clean 401-tensor MoE parent checkpoints without ever
overwriting existing parent directories, and chains Stage 4A directly into Stage 4B.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src import runtime_config as runtime  # noqa: E402
from src.rlvr_training_state import parse_checkpoint_sort_key  # noqa: E402

PYTHON = sys.executable
OMNI_ROOT = runtime.DATA_ROOT
PARENTS_ROOT = runtime.PARENTS_ROOT
DEFAULT_INIT_CKPT = PARENTS_ROOT / "stage2c-moe-upcycle-v1"
DEFAULT_STAGE4A_DIR = OMNI_ROOT / "stage4a-rlvr-v2-cov"
DEFAULT_STAGE4A_PARENT = PARENTS_ROOT / "stage4a-rlvr-v2-cov"
DEFAULT_STAGE4B_DIR = OMNI_ROOT / "stage4b-agentic-v2-cov"
DEFAULT_STAGE4B_PARENT = PARENTS_ROOT / "stage4b-agentic-v2-cov"


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def _is_valid_ckpt(ckpt_dir: Path) -> bool:
    return (ckpt_dir / "manifest.json").is_file() and (ckpt_dir / "model.safetensors").is_file()


def _latest_step_checkpoint(ckpt_root: Path) -> Path | None:
    if not ckpt_root.is_dir():
        return None
    candidates = sorted(
        (p for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("step-")),
        key=parse_checkpoint_sort_key,
    )
    for ckpt in reversed(candidates):
        step, scored, _ = parse_checkpoint_sort_key(ckpt)
        if step < 0 or not _is_valid_ckpt(ckpt):
            continue
        if (
            (ckpt / "training_state.safetensors").is_file()
            and (ckpt / "warp_state.safetensors").is_file()
            and ((ckpt / "coverage_state.json").is_file() or scored < 0)
        ):
            return ckpt
    return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _publish_parent_if_absent(exported_src: Path, parent_dst: Path, symlink_path: Path) -> Path:
    if not _is_valid_ckpt(exported_src):
        raise FileNotFoundError(f"Exported parent checkpoint is incomplete: {exported_src}")
    if not parent_dst.exists():
        tmp_dst = parent_dst.parent / f".{parent_dst.name}.tmp-{os.getpid()}"
        if tmp_dst.exists():
            shutil.rmtree(tmp_dst)
        shutil.copytree(exported_src, tmp_dst)
        os.replace(tmp_dst, parent_dst)
    if not symlink_path.exists() and not symlink_path.is_symlink():
        symlink_path.symlink_to(parent_dst)
    return parent_dst


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-from-checkpoint", type=Path, default=DEFAULT_INIT_CKPT)
    parser.add_argument("--stage4a-dir", type=Path, default=DEFAULT_STAGE4A_DIR)
    parser.add_argument("--stage4a-parent", type=Path, default=DEFAULT_STAGE4A_PARENT)
    parser.add_argument("--stage4b-dir", type=Path, default=DEFAULT_STAGE4B_DIR)
    parser.add_argument("--stage4b-parent", type=Path, default=DEFAULT_STAGE4B_PARENT)
    parser.add_argument("--max-updates-4a", type=int, default=3000)
    parser.add_argument("--coverage-epochs-4a", type=int, default=0)
    parser.add_argument("--group-size-4a", type=int, default=8)
    parser.add_argument("--prompts-per-step-4a", type=int, default=2)
    parser.add_argument("--max-new-tokens-4a", type=int, default=512)
    parser.add_argument("--val-interval-4a", type=int, default=250)
    parser.add_argument("--save-interval-4a", type=int, default=500)
    parser.add_argument("--max-updates-4b", type=int, default=1500)
    parser.add_argument("--coverage-epochs-4b", type=int, default=0)
    parser.add_argument("--final-eval-tasks-4b", type=int, default=0)
    parser.add_argument("--group-size-4b", type=int, default=4)
    parser.add_argument("--prompts-per-step-4b", type=int, default=2)
    parser.add_argument("--max-turns-4b", type=int, default=5)
    parser.add_argument("--max-turn-tokens-4b", type=int, default=512)
    parser.add_argument("--oversubscribe-groups-4b", type=int, default=4)
    parser.add_argument("--kl-beta-4b", type=float, default=0.05)
    parser.add_argument("--format-shaping-until-step-4b", type=int, default=150)
    parser.add_argument("--save-interval-4b", type=int, default=300)
    parser.add_argument("--curriculum", choices=("staircase", "uniform"), default="staircase")
    parser.add_argument("--final-pareto-alpha", type=float, default=0.75)
    parser.add_argument("--status-path", type=Path, default=None)
    parser.add_argument("--unit", type=str, default=None)
    parser.add_argument("--maximum", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if (args.unit is None) != (args.maximum is None):
        raise ValueError("--unit and --maximum must be provided together")
    if args.maximum is not None and args.maximum <= 0:
        raise ValueError("--maximum must be positive")
    if args.max_updates_4a < 1 or args.max_updates_4b < 1:
        raise ValueError("--max-updates-4a and --max-updates-4b must be >= 1")
    if args.coverage_epochs_4a < 0 or args.coverage_epochs_4b < 0 or args.final_eval_tasks_4b < 0:
        raise ValueError("coverage epochs and final eval counts must be non-negative")
    if args.group_size_4a < 2 or args.group_size_4b < 2:
        raise ValueError("--group-size-4a and --group-size-4b must be >= 2")
    if args.prompts_per_step_4a < 1 or args.prompts_per_step_4b < 1:
        raise ValueError("--prompts-per-step-4a and --prompts-per-step-4b must be >= 1")
    if args.max_new_tokens_4a < 1 or args.max_turns_4b < 1 or args.max_turn_tokens_4b < 16:
        raise ValueError("invalid Stage 4A/4B token or turn budgets")
    if args.oversubscribe_groups_4b < 0 or args.format_shaping_until_step_4b < 0 or args.kl_beta_4b < 0.0:
        raise ValueError("--oversubscribe-groups-4b, --format-shaping-until-step-4b, and --kl-beta-4b must be >= 0")
    if args.val_interval_4a < 1 or args.save_interval_4a < 1 or args.save_interval_4b < 1:
        raise ValueError("--val-interval-4a, --save-interval-4a, and --save-interval-4b must be >= 1")
    if not (0.0 <= args.final_pareto_alpha <= 1.0):
        raise ValueError("--final-pareto-alpha must be in [0, 1]")


def _build_stage4a_cmd(
    args: argparse.Namespace,
    *,
    resume_ckpt: Path | None,
    containment_flags: list[str],
) -> list[str]:
    cmd = [
        PYTHON,
        "-B",
        str(ROOT / "stages/stage4_rl/train_4a_rlvr.py"),
        "--output-dir",
        str(args.stage4a_dir),
        "--max-updates",
        str(args.max_updates_4a),
        "--coverage-epochs",
        str(args.coverage_epochs_4a),
        "--group-size",
        str(args.group_size_4a),
        "--prompts-per-step",
        str(args.prompts_per_step_4a),
        "--max-new-tokens",
        str(args.max_new_tokens_4a),
        "--val-interval",
        str(args.val_interval_4a),
        "--save-interval",
        str(args.save_interval_4a),
        "--curriculum",
        str(args.curriculum),
        "--final-pareto-alpha",
        str(args.final_pareto_alpha),
        *containment_flags,
    ]
    if resume_ckpt is not None:
        cmd.extend(["--mode", "resume", "--checkpoint-dir", str(resume_ckpt)])
    else:
        cmd.extend(["--mode", "start", "--init-from-checkpoint", str(args.init_from_checkpoint)])
    return cmd


def _build_stage4b_cmd(
    args: argparse.Namespace,
    *,
    init_ckpt: Path,
    resume_ckpt: Path | None,
    containment_flags: list[str],
) -> list[str]:
    cmd = [
        PYTHON,
        "-B",
        str(ROOT / "stages/stage4_rl/train_4b_agentic_rl.py"),
        "--output-dir",
        str(args.stage4b_dir),
        "--max-updates",
        str(args.max_updates_4b),
        "--coverage-epochs",
        str(args.coverage_epochs_4b),
        "--final-eval-tasks",
        str(args.final_eval_tasks_4b),
        "--group-size",
        str(args.group_size_4b),
        "--prompts-per-step",
        str(args.prompts_per_step_4b),
        "--max-turns",
        str(args.max_turns_4b),
        "--max-turn-tokens",
        str(args.max_turn_tokens_4b),
        "--oversubscribe-groups",
        str(args.oversubscribe_groups_4b),
        "--kl-beta",
        str(args.kl_beta_4b),
        "--format-shaping-until-step",
        str(args.format_shaping_until_step_4b),
        "--save-interval",
        str(args.save_interval_4b),
        "--curriculum",
        str(args.curriculum),
        "--final-pareto-alpha",
        str(args.final_pareto_alpha),
        *containment_flags,
    ]
    if resume_ckpt is not None:
        cmd.extend(["--mode", "resume", "--checkpoint-dir", str(resume_ckpt)])
    else:
        cmd.extend(["--mode", "start", "--init-from-checkpoint", str(init_ckpt)])
    return cmd


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_args(args)
    if args.status_path is not None:
        status_path = args.status_path
    elif args.stage4a_dir == DEFAULT_STAGE4A_DIR:
        status_path = args.stage4a_dir.parent / "stage4-pipeline-v2-status.json"
    else:
        status_path = args.stage4a_dir.parent / f"{args.stage4a_dir.name}-pipeline-status.json"
    containment_flags = (
        ["--unit", args.unit, "--maximum", str(args.maximum)]
        if args.unit is not None and args.maximum is not None
        else []
    )

    if args.dry_run:
        resume_4a = _latest_step_checkpoint(args.stage4a_dir / "checkpoints")
        resume_4b = _latest_step_checkpoint(args.stage4b_dir / "checkpoints")
        preview_init_4b = (
            args.stage4a_parent
            if _is_valid_ckpt(args.stage4a_parent)
            else args.stage4a_dir / "exported-parent"
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "init_from_checkpoint": str(args.init_from_checkpoint),
                    "stage4a_dir": str(args.stage4a_dir),
                    "stage4a_parent": str(args.stage4a_parent),
                    "stage4b_dir": str(args.stage4b_dir),
                    "stage4b_parent": str(args.stage4b_parent),
                    "status_path": str(status_path),
                    "max_updates_4a": args.max_updates_4a,
                    "coverage_epochs_4a": args.coverage_epochs_4a,
                    "val_interval_4a": args.val_interval_4a,
                    "save_interval_4a": args.save_interval_4a,
                    "max_updates_4b": args.max_updates_4b,
                    "coverage_epochs_4b": args.coverage_epochs_4b,
                    "final_eval_tasks_4b": args.final_eval_tasks_4b,
                    "save_interval_4b": args.save_interval_4b,
                    "curriculum": args.curriculum,
                    "cmd_4a": _build_stage4a_cmd(
                        args,
                        resume_ckpt=resume_4a,
                        containment_flags=containment_flags,
                    ),
                    "cmd_4b": _build_stage4b_cmd(
                        args,
                        init_ckpt=preview_init_4b,
                        resume_ckpt=resume_4b,
                        containment_flags=containment_flags,
                    ),
                },
                sort_keys=True,
            )
        )
        return 0

    pipeline_t0 = time.monotonic()
    status: dict[str, Any] = {
        "started_at": _now_iso(),
        "current_stage": "4a",
        "init_from_checkpoint": str(args.init_from_checkpoint),
        "stage4a_dir": str(args.stage4a_dir),
        "stage4b_dir": str(args.stage4b_dir),
    }
    _write_json_atomic(status_path, status)

    # --- Stage 4A ---
    exported_4a = args.stage4a_dir / "exported-parent"
    t0_4a = time.monotonic()
    if not _is_valid_ckpt(exported_4a):
        resume_4a = _latest_step_checkpoint(args.stage4a_dir / "checkpoints")
        cmd_4a = _build_stage4a_cmd(
            args,
            resume_ckpt=resume_4a,
            containment_flags=containment_flags,
        )
        subprocess.run(cmd_4a, cwd=ROOT, check=True)

    parent_4a = _publish_parent_if_absent(
        exported_4a,
        args.stage4a_parent,
        ROOT / "models" / f"omni-{args.stage4a_parent.name}",
    )
    status["stage4a_completed_at"] = _now_iso()
    status["stage4a_seconds"] = round(time.monotonic() - t0_4a, 2)
    status["stage4a_exported_parent"] = str(parent_4a)
    status["current_stage"] = "4b"
    _write_json_atomic(status_path, status)

    # --- Stage 4B ---
    exported_4b = args.stage4b_dir / "exported-parent"
    t0_4b = time.monotonic()
    if not _is_valid_ckpt(exported_4b):
        resume_4b = _latest_step_checkpoint(args.stage4b_dir / "checkpoints")
        init_4b = parent_4a if _is_valid_ckpt(parent_4a) else exported_4a
        cmd_4b = _build_stage4b_cmd(
            args,
            init_ckpt=init_4b,
            resume_ckpt=resume_4b,
            containment_flags=containment_flags,
        )
        subprocess.run(cmd_4b, cwd=ROOT, check=True)

    parent_4b = _publish_parent_if_absent(
        exported_4b,
        args.stage4b_parent,
        ROOT / "models" / f"omni-{args.stage4b_parent.name}",
    )
    status["stage4b_completed_at"] = _now_iso()
    status["stage4b_seconds"] = round(time.monotonic() - t0_4b, 2)
    status["stage4b_exported_parent"] = str(parent_4b)
    status["current_stage"] = "completed"
    status["completed_at"] = _now_iso()
    status["total_seconds"] = round(time.monotonic() - pipeline_t0, 2)
    _write_json_atomic(status_path, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

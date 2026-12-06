# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Sequential 3-stage Phase 2B curriculum runner (32K -> 64K -> 256K) under resource_guard."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import resource_guard, train_omni_modal as trainer  # noqa: E402

DEFAULT_DATA_ROOT = Path("/data/turing-language-lab/omni-modal/prepared-v3")
DEFAULT_OUTPUT_ROOT = Path("/data/turing-language-lab/omni-modal/phase2b-curriculum-run")
DEFAULT_INIT_CKPT = Path("/data/turing-language-lab/omni-modal/parents/phase2a-joint-40000")


@dataclass(frozen=True)
class StageSpec:
    name: str
    data_subdir: str
    max_batch_tokens: int
    max_updates: int
    lr: float
    thinker_lr: float


DEFAULT_STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        name="stage1-32k",
        data_subdir="phase-2b-32k",
        max_batch_tokens=32768,
        max_updates=6000,
        lr=8e-6,
        thinker_lr=4e-6,
    ),
    StageSpec(
        name="stage2-64k",
        data_subdir="phase-2b-64k",
        max_batch_tokens=65536,
        max_updates=4000,
        lr=6e-6,
        thinker_lr=3e-6,
    ),
    StageSpec(
        name="stage3-256k",
        data_subdir="phase-2b-256k",
        max_batch_tokens=262144,
        max_updates=2500,
        lr=5e-6,
        thinker_lr=2.5e-6,
    ),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--init-from-checkpoint", type=Path, default=DEFAULT_INIT_CKPT)
    parser.add_argument("--parent-manifest", type=Path, default=trainer.DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=trainer.DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=trainer.DEFAULT_WHISPER_DIR)
    parser.add_argument("--mimi-dir", type=Path, default=trainer.DEFAULT_MIMI_DIR)
    parser.add_argument("--stage1-updates", type=int, default=6000)
    parser.add_argument("--stage2-updates", type=int, default=4000)
    parser.add_argument("--stage3-updates", type=int, default=2500)
    parser.add_argument("--max-batch-images", type=int, default=16)
    parser.add_argument("--max-batch-videos", type=int, default=6)
    parser.add_argument("--max-batch-audios", type=int, default=20)
    parser.add_argument("--max-batch-episodes", type=int, default=64)
    parser.add_argument("--max-image-dim", type=int, default=640)
    parser.add_argument("--max-video-dim", type=int, default=448)
    parser.add_argument("--source-checkpoint-group", type=int, default=4)
    parser.add_argument("--sweep1-token-chunk", type=int, default=8192)
    parser.add_argument("--memory-scan-chunk", type=int, default=16384)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--optimizer", choices=("adamw8bit", "adamw"), default="adamw8bit")
    parser.add_argument("--val-interval", type=int, default=500)
    parser.add_argument("--max-val-batches", type=int, default=64)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--unit", type=str, default=None)
    parser.add_argument("--maximum", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def build_stages(args: argparse.Namespace) -> tuple[StageSpec, ...]:
    updates = (args.stage1_updates, args.stage2_updates, args.stage3_updates)
    if any(u < 1 for u in updates):
        raise ValueError("all stage update counts must be positive")
    return tuple(
        StageSpec(
            name=spec.name,
            data_subdir=spec.data_subdir,
            max_batch_tokens=spec.max_batch_tokens,
            max_updates=int(u),
            lr=spec.lr,
            thinker_lr=spec.thinker_lr,
        )
        for spec, u in zip(DEFAULT_STAGES, updates, strict=True)
    )


def latest_saved_checkpoint(ckpt_root: Path) -> tuple[int, Path] | None:
    if not ckpt_root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in sorted(ckpt_root.iterdir()):
        if not child.is_dir() or not child.name.startswith("step-"):
            continue
        manifest_path = child / "manifest.json"
        model_path = child / "model.safetensors"
        if not manifest_path.is_file() or not model_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        step = int(manifest["cursor"]["step"])
        candidates.append((step, child))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1]


def resolve_stage_action(
    stage: StageSpec,
    stage_dir: Path,
    prev_final_ckpt: Path,
) -> tuple[str, Path | None, Path | None]:
    """Return `(action, init_from_ckpt, resume_from_ckpt)` where action is skip/start/resume."""
    ckpt_root = stage_dir / "checkpoints"
    final_ckpt = ckpt_root / f"step-{stage.max_updates:08d}"
    if (final_ckpt / "manifest.json").is_file() and (final_ckpt / "model.safetensors").is_file():
        return ("skip", None, final_ckpt)
    latest = latest_saved_checkpoint(ckpt_root)
    if latest is not None and latest[0] < stage.max_updates:
        return ("resume", None, latest[1])
    return ("start", prev_final_ckpt, None)


def build_stage_argv(
    args: argparse.Namespace,
    stage: StageSpec,
    stage_idx: int,
    action: str,
    stage_dir: Path,
    init_ckpt: Path | None,
    resume_ckpt: Path | None,
) -> list[str]:
    argv = [
        "--phase",
        "2",
        "--mode",
        action,
        "--output-dir",
        str(stage_dir),
        "--data-dir",
        str(args.data_root / stage.data_subdir),
        "--max-updates",
        str(stage.max_updates),
        "--max-batch-tokens",
        str(stage.max_batch_tokens),
        "--max-batch-images",
        str(args.max_batch_images),
        "--max-batch-videos",
        str(args.max_batch_videos),
        "--max-batch-audios",
        str(args.max_batch_audios),
        "--max-batch-episodes",
        str(args.max_batch_episodes),
        "--max-image-dim",
        str(args.max_image_dim),
        "--max-video-dim",
        str(args.max_video_dim),
        "--long-context-chunking",
        "--source-checkpoint-group",
        str(args.source_checkpoint_group),
        "--sweep1-token-chunk",
        str(args.sweep1_token_chunk),
        "--memory-scan-chunk",
        str(args.memory_scan_chunk),
        "--parent-manifest",
        str(args.parent_manifest),
        "--donor-dir",
        str(args.donor_dir),
        "--whisper-dir",
        str(args.whisper_dir),
        "--mimi-dir",
        str(args.mimi_dir),
        "--lr",
        str(stage.lr),
        "--thinker-lr",
        str(stage.thinker_lr),
        "--weight-decay",
        str(args.weight_decay),
        "--grad-clip",
        str(args.grad_clip),
        "--optimizer",
        str(args.optimizer),
        "--val-interval",
        str(args.val_interval),
        "--max-val-batches",
        str(args.max_val_batches),
        "--log-interval",
        str(args.log_interval),
        "--seed",
        str(args.seed + stage_idx * 1000),
    ]
    if action == "start":
        assert init_ckpt is not None
        argv.extend(["--init-from-checkpoint", str(init_ckpt)])
    elif action == "resume":
        assert resume_ckpt is not None
        argv.extend(["--checkpoint-dir", str(resume_ckpt)])
    if args.unit is not None and args.maximum is not None:
        argv.extend(["--unit", args.unit, "--maximum", str(args.maximum)])
    if args.dry_run:
        argv.append("--dry-run")
    return argv


def release_cuda_between_stages() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_curriculum(args: argparse.Namespace) -> int:
    if (args.unit is None) != (args.maximum is None):
        raise ValueError("--unit and --maximum must be provided together")
    if args.unit is not None:
        resource_guard.verify_membership(args.unit, args.maximum)

    stages = build_stages(args)
    plan_rows: list[dict[str, object]] = []
    prev_ckpt = args.init_from_checkpoint

    for idx, stage in enumerate(stages):
        stage_dir = args.output_root / stage.name
        action, init_ckpt, resume_ckpt = resolve_stage_action(stage, stage_dir, prev_ckpt)
        final_ckpt = stage_dir / "checkpoints" / f"step-{stage.max_updates:08d}"
        plan_rows.append(
            {
                "stage": stage.name,
                "action": action,
                "max_batch_tokens": stage.max_batch_tokens,
                "max_updates": stage.max_updates,
                "lr": stage.lr,
                "thinker_lr": stage.thinker_lr,
                "stage_dir": str(stage_dir),
                "init_from_checkpoint": str(init_ckpt) if init_ckpt is not None else None,
                "resume_checkpoint_dir": str(resume_ckpt) if resume_ckpt is not None else None,
                "expected_final_checkpoint": str(final_ckpt),
            }
        )
        prev_ckpt = final_ckpt

    if args.dry_run:
        for idx, (stage, row) in enumerate(zip(stages, plan_rows, strict=True)):
            if row["action"] == "skip":
                continue
            stage_argv = build_stage_argv(
                args,
                stage,
                idx,
                str(row["action"]),
                Path(str(row["stage_dir"])),
                Path(str(row["init_from_checkpoint"]))
                if row["init_from_checkpoint"] is not None
                else None,
                Path(str(row["resume_checkpoint_dir"]))
                if row["resume_checkpoint_dir"] is not None
                else None,
            )
            trainer.parse_args(stage_argv)
        print(json.dumps({"dry_run": True, "stages": plan_rows}, sort_keys=True))
        return 0

    args.output_root.mkdir(parents=True, exist_ok=True)
    curriculum_log = args.output_root / "curriculum-progress.jsonl"
    prev_ckpt = args.init_from_checkpoint

    for idx, stage in enumerate(stages):
        stage_dir = args.output_root / stage.name
        action, init_ckpt, resume_ckpt = resolve_stage_action(stage, stage_dir, prev_ckpt)
        final_ckpt = stage_dir / "checkpoints" / f"step-{stage.max_updates:08d}"
        if action == "skip":
            trainer.append_progress(
                curriculum_log,
                event="stage_skipped_already_complete",
                stage=stage.name,
                final_checkpoint=str(final_ckpt),
            )
            prev_ckpt = final_ckpt
            continue

        stage_argv = build_stage_argv(
            args,
            stage,
            idx,
            action,
            stage_dir,
            init_ckpt,
            resume_ckpt,
        )
        stage_args = trainer.parse_args(stage_argv)
        trainer.append_progress(
            curriculum_log,
            event="stage_start",
            stage=stage.name,
            action=action,
            max_batch_tokens=stage.max_batch_tokens,
            max_updates=stage.max_updates,
            lr=stage.lr,
            thinker_lr=stage.thinker_lr,
            init_from_checkpoint=str(init_ckpt) if init_ckpt is not None else None,
            resume_checkpoint_dir=str(resume_ckpt) if resume_ckpt is not None else None,
        )
        rc = trainer.train(stage_args)
        if rc != 0:
            return rc
        if not (final_ckpt / "manifest.json").is_file() or not (
            final_ckpt / "model.safetensors"
        ).is_file():
            raise RuntimeError(f"stage {stage.name} finished without expected {final_ckpt}")
        trainer.append_progress(
            curriculum_log,
            event="stage_complete",
            stage=stage.name,
            completed_at=datetime.now().astimezone().isoformat(),
            final_checkpoint=str(final_ckpt),
        )
        prev_ckpt = final_ckpt
        release_cuda_between_stages()

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_curriculum(args)


if __name__ == "__main__":
    raise SystemExit(main())

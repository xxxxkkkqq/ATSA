# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stage 1 CUDA-native BF16 multimodal perception alignment trainer.

Trains `VisualMerger`, `AudioMerger`, `reader_sweep1`, and `reader_sweep2` against
frozen donor ViT, frozen Whisper-Small encoder, and frozen (or optional low-LR)
`OmniLanguageEngine`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.phase_trainer_common import (  # noqa: E402
    build_phase12_contract,
    build_phase12_parser,
    load_manifest_batches,
    run_phase12_training,
    run_phase12_validation as run_validation,
    should_save_checkpoint,
    validate_phase12_args,
)


def build_parser() -> argparse.ArgumentParser:
    return build_phase12_parser(
        description=__doc__,
        phase=1,
        default_lr=1e-4,
        default_thinker_lr=0.0,
        include_mimi_dir=False,
    )


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> None:
    validate_phase12_args(args, phase=1, parser=parser)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def build_contract(args: argparse.Namespace) -> dict[str, Any]:
    return build_phase12_contract(args, phase=1)


def train(args: argparse.Namespace) -> int:
    return run_phase12_training(args, phase=1, stage_label="Stage 1")


def main(argv: list[str] | None = None) -> int:
    return train(parse_args(argv))


__all__ = [
    "build_contract",
    "build_parser",
    "load_manifest_batches",
    "main",
    "parse_args",
    "run_validation",
    "should_save_checkpoint",
    "train",
    "validate_args",
]


if __name__ == "__main__":
    raise SystemExit(main())

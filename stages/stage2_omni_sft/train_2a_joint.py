# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stage 2A CUDA-native BF16 joint multimodal SFT trainer.

Jointly trains `OmniLanguageEngine` + `VisualMerger` + `AudioMerger` + dual 3D-RoPE
`SensoryReader3D` modules with varlen packed episodes and optional 256K long-context
chunking.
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
        phase=2,
        default_lr=1e-5,
        default_thinker_lr=None,
        include_mimi_dir=True,
    )


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> None:
    validate_phase12_args(args, phase=2, parser=parser)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def build_contract(args: argparse.Namespace) -> dict[str, Any]:
    return build_phase12_contract(args, phase=2)


def train(args: argparse.Namespace) -> int:
    return run_phase12_training(args, phase=2, stage_label="Stage 2A")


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

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Omni-Modal 3-phase CUDA-native BF16 training entry point."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import resource_guard  # noqa: E402

MAX_LOG_BYTES = 64 * 1024 * 1024
DEFAULT_PARENT_MANIFEST = Path("/data/turing-language-lab/omni-modal/parents/parent-manifest.json")
DEFAULT_DONOR_DIR = ROOT / "models/qwen3.5-0.8b-base"
DEFAULT_WHISPER_DIR = Path("/data/turing-language-lab/omni-modal/models/whisper-small")
DEFAULT_MIMI_DIR = Path("/data/turing-language-lab/omni-modal/models/mimi")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--mode", choices=("start", "resume"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--data-manifest", type=Path, default=None)
    parser.add_argument("--dev-manifest", type=Path, default=None)
    parser.add_argument("--max-batch-tokens", type=int, default=8192)
    parser.add_argument("--max-batch-images", type=int, default=40)
    parser.add_argument("--max-batch-videos", type=int, default=8)
    parser.add_argument("--max-batch-audios", type=int, default=24)
    parser.add_argument("--max-batch-episodes", type=int, default=64)
    parser.add_argument("--max-batch-rvq-frames", type=int, default=16384)
    parser.add_argument("--max-image-dim", type=int, default=896)
    parser.add_argument("--max-video-dim", type=int, default=448)
    parser.add_argument(
        "--long-context-chunking",
        action="store_true",
        help="Enable Phase 2B 256K low-VRAM grouped source checkpointing, streamed archive KV, and chunked Sweep-1/memory scan.",
    )
    parser.add_argument("--source-checkpoint-group", type=int, default=4)
    parser.add_argument("--sweep1-token-chunk", type=int, default=8192)
    parser.add_argument("--memory-scan-chunk", type=int, default=16384)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument(
        "--init-from-checkpoint",
        type=Path,
        default=None,
        help="Warm-start matching model tensors (e.g. Phase 1 mergers/readers into Phase 2 start).",
    )
    parser.add_argument("--parent-manifest", type=Path, default=DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=DEFAULT_WHISPER_DIR)
    parser.add_argument("--mimi-dir", type=Path, default=DEFAULT_MIMI_DIR)
    parser.add_argument("--max-updates", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--thinker-lr", type=float, default=None)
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


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> None:
    def fail(message: str) -> None:
        if parser is not None:
            parser.error(message)
        raise ValueError(message)

    if (args.unit is None) != (args.maximum is None):
        fail("--unit and --maximum must be provided together")
    if args.maximum is not None and args.maximum <= 0:
        fail("--maximum must be positive")
    if args.max_updates < 1:
        fail("--max-updates must be positive")
    if args.lr <= 0.0:
        fail("--lr must be positive")
    if args.thinker_lr is not None and args.thinker_lr < 0.0:
        fail("--thinker-lr must be non-negative")
    if args.phase == 3 and args.thinker_lr is not None and args.thinker_lr > 0.0:
        fail("Phase 3 freezes Thinker; --thinker-lr must be 0")
    if args.weight_decay < 0.0:
        fail("--weight-decay must be non-negative")
    if args.grad_clip <= 0.0:
        fail("--grad-clip must be positive")
    if args.val_interval < 1 or args.log_interval < 1:
        fail("--val-interval and --log-interval must be positive")
    if args.max_batch_tokens < 2 or args.max_image_dim < 32:
        fail("--max-batch-tokens must be >= 2 and --max-image-dim must be >= 32")
    if args.max_batch_images < 1 or args.max_batch_episodes < 1:
        fail("--max-batch-images and --max-batch-episodes must be >= 1")
    if args.max_batch_videos < 1 or args.max_batch_audios < 1:
        fail("--max-batch-videos and --max-batch-audios must be >= 1")
    if args.max_batch_rvq_frames < 1:
        fail("--max-batch-rvq-frames must be >= 1")
    if args.source_checkpoint_group < 1:
        fail("--source-checkpoint-group must be >= 1")
    if args.sweep1_token_chunk < 1 or args.memory_scan_chunk < 1:
        fail("--sweep1-token-chunk and --memory-scan-chunk must be >= 1")
    if args.mode == "resume" and args.checkpoint_dir is None:
        fail("--mode resume requires --checkpoint-dir")
    if args.mode == "resume" and args.init_from_checkpoint is not None:
        fail("--init-from-checkpoint is only valid with --mode start")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def should_save_checkpoint(update: int, max_updates: int) -> bool:
    """Save at update 1, every 2000 updates, and final."""
    if update < 1:
        return False
    return update == 1 or update % 2000 == 0 or update == max_updates


def append_progress(path: Path, **row: Any) -> None:
    text = (
        json.dumps(
            {"at": datetime.now().astimezone().isoformat(), **row},
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    )
    encoded = text.encode("utf-8")
    if path.exists() and path.stat().st_size + len(encoded) > MAX_LOG_BYTES:
        prev = path.with_suffix(".jsonl.1")
        if prev.exists():
            prev.unlink()
        path.rename(prev)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()


def build_contract(args: argparse.Namespace) -> dict[str, Any]:
    effective_thinker_lr = (
        0.0
        if args.phase == 3
        else (
            args.thinker_lr
            if args.thinker_lr is not None
            else (0.0 if args.phase == 1 else args.lr)
        )
    )
    return {
        "schema": "omni-training-contract-v1",
        "phase": args.phase,
        "lr": args.lr,
        "thinker_lr": effective_thinker_lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "optimizer": args.optimizer,
        "max_updates": args.max_updates,
        "seed": args.seed,
        "data_dir": str(args.data_dir) if args.data_dir is not None else None,
        "data_manifest": str(args.data_manifest) if args.data_manifest is not None else None,
        "dev_manifest": str(args.dev_manifest) if args.dev_manifest is not None else None,
        "init_from_checkpoint": (
            str(args.init_from_checkpoint) if args.init_from_checkpoint is not None else None
        ),
        "long_context_chunking": bool(args.long_context_chunking),
        "source_checkpoint_group": int(args.source_checkpoint_group),
        "sweep1_token_chunk": int(args.sweep1_token_chunk),
        "memory_scan_chunk": int(args.memory_scan_chunk),
    }


def load_warmstart_model_weights(checkpoint_dir: Path, model: Any) -> int:
    """Load matching model tensors from an earlier-phase Omni checkpoint without optimizer state."""
    import torch
    from safetensors.torch import load_file
    from src.omni_checkpoint import CHECKPOINT_SCHEMA, InvalidOmniCheckpoint

    checkpoint_dir = Path(checkpoint_dir)
    manifest_path = checkpoint_dir / "manifest.json"
    model_path = checkpoint_dir / "model.safetensors"
    if not manifest_path.is_file() or not model_path.is_file():
        raise InvalidOmniCheckpoint(f"missing checkpoint files in {checkpoint_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != CHECKPOINT_SCHEMA:
        raise InvalidOmniCheckpoint(f"unsupported Omni checkpoint schema in {checkpoint_dir}")

    saved_tensors = load_file(str(model_path), device="cpu")
    if not saved_tensors:
        raise InvalidOmniCheckpoint(f"empty model.safetensors in {checkpoint_dir}")
    param_map = dict(model.named_parameters())
    missing = sorted(set(saved_tensors) - set(param_map))
    if missing:
        raise InvalidOmniCheckpoint(
            f"warm-start checkpoint has unknown parameters for target model: {missing[:5]}"
        )
    with torch.no_grad():
        for name, tensor in saved_tensors.items():
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                raise InvalidOmniCheckpoint(f"non-finite warm-start tensor: {name}")
            target = param_map[name]
            if tuple(target.shape) != tuple(tensor.shape) or target.dtype != tensor.dtype:
                raise InvalidOmniCheckpoint(f"warm-start shape/dtype mismatch on {name}")
            target.copy_(tensor.to(device=target.device))
    return len(saved_tensors)


def configure_phase_parameters(
    omni: Any,
    talker: Any | None,
    phase: int,
    lr: float,
    thinker_lr: float | None = None,
) -> tuple[list[dict[str, Any]], tuple[Any, ...]]:
    """Enforce exact Phase 1/2/3 requires_grad invariants and return optimizer param groups."""
    if phase not in (1, 2, 3):
        raise ValueError(f"unsupported Omni training phase: {phase}")

    # Encoders are always frozen across all phases.
    omni.vision.patch_embed.requires_grad_(False)
    omni.vision.pos_embed.requires_grad_(False)
    omni.vision.blocks.requires_grad_(False)
    omni.audio.encoder.requires_grad_(False)
    if talker is not None:
        talker.mimi.requires_grad_(False)

    param_groups: list[dict[str, Any]] = []

    if phase == 1:
        effective_thinker_lr = 0.0 if thinker_lr is None else float(thinker_lr)
        if effective_thinker_lr < 0.0:
            raise ValueError("thinker_lr must be non-negative")
        omni.engine.requires_grad_(effective_thinker_lr > 0.0)
        omni.vision.merger.requires_grad_(True)
        omni.audio.merger.requires_grad_(True)
        omni.reader_sweep1.requires_grad_(True)
        omni.reader_sweep2.requires_grad_(True)
        if talker is not None:
            talker.requires_grad_(False)

        sensory_params = (
            list(omni.vision.merger.parameters())
            + list(omni.audio.merger.parameters())
            + list(omni.reader_sweep1.parameters())
            + list(omni.reader_sweep2.parameters())
        )
        param_groups.append({"params": sensory_params, "lr": lr})
        if effective_thinker_lr > 0.0:
            param_groups.append(
                {"params": list(omni.engine.parameters()), "lr": effective_thinker_lr}
            )

    elif phase == 2:
        effective_thinker_lr = lr if thinker_lr is None else float(thinker_lr)
        if effective_thinker_lr <= 0.0:
            raise ValueError("Phase 2 requires positive thinker_lr")
        omni.engine.requires_grad_(True)
        omni.vision.merger.requires_grad_(True)
        omni.audio.merger.requires_grad_(True)
        omni.reader_sweep1.requires_grad_(True)
        omni.reader_sweep2.requires_grad_(True)
        if talker is not None:
            talker.requires_grad_(False)

        sensory_params = (
            list(omni.vision.merger.parameters())
            + list(omni.audio.merger.parameters())
            + list(omni.reader_sweep1.parameters())
            + list(omni.reader_sweep2.parameters())
        )
        param_groups.append({"params": sensory_params, "lr": lr})
        param_groups.append(
            {"params": list(omni.engine.parameters()), "lr": effective_thinker_lr}
        )

    else:  # phase == 3
        if talker is None:
            raise ValueError("Phase 3 requires a SpeechTalker instance")
        if thinker_lr is not None and thinker_lr > 0.0:
            raise ValueError("Phase 3 freezes Thinker; thinker_lr must be 0")
        omni.requires_grad_(False)
        talker.requires_grad_(True)
        talker.mimi.requires_grad_(False)
        talker_params = [p for p in talker.parameters() if p.requires_grad]
        param_groups.append({"params": talker_params, "lr": lr})

    trainable = tuple(p for group in param_groups for p in group["params"])
    if not trainable:
        raise ValueError(f"Phase {phase} produced no trainable parameters")
    return param_groups, trainable


def build_optimizer(
    param_groups: list[dict[str, Any]],
    optimizer_name: str,
    weight_decay: float,
) -> Any:
    import torch

    if optimizer_name == "adamw8bit":
        from torchao.optim import AdamW8bit
        from src.omni_optimizer import bind_adamw8bit

        opt = AdamW8bit(
            param_groups,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=weight_decay,
            block_size=256,
            bf16_stochastic_round=True,
            amsgrad=False,
        )
        return bind_adamw8bit(opt)
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            param_groups,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=weight_decay,
        )
    raise ValueError(f"unsupported optimizer: {optimizer_name}")


def compute_phase12_loss(omni: Any, batch: dict[str, Any], device: Any) -> tuple[Any, int, int]:
    """Forward OmniModalModel and compute sharded_tied_ce_loss with CE_SHARD_ROWS=2048."""
    from src.omni_core import CE_SHARD_ROWS, sharded_tied_ce_loss

    input_ids = batch["input_ids"].to(device=device, non_blocking=True)
    packed = batch["packed"]
    schedule = batch["schedule"]
    targets = batch["targets"].to(device=device, non_blocking=True)

    vision_output = None
    if batch.get("vision_inputs") is not None:
        vision_output = omni.vision.forward_items(**batch["vision_inputs"])
    audio_output = None
    if batch.get("audio_inputs") is not None:
        audio_output = omni.audio.forward_mel(**batch["audio_inputs"])

    hidden = omni.forward_packed(
        input_ids,
        packed,
        schedule,
        vision_output=vision_output,
        audio_output=audio_output,
    )
    sup_hidden = hidden[schedule.loss_subindices]
    del hidden, vision_output, audio_output
    loss, correct = sharded_tied_ce_loss(
        sup_hidden,
        targets,
        omni.engine.core.lm_head.weight,
        shard_rows=CE_SHARD_ROWS,
    )
    return loss, int(targets.numel()), correct


def compute_phase3_loss(
    omni: Any, talker: Any, batch: dict[str, Any], device: Any
) -> tuple[Any, int]:
    """Forward frozen Thinker Sweep-2 and train SpeechTalker on detached hidden states."""
    import torch

    input_ids = batch["input_ids"].to(device=device, non_blocking=True)
    packed = batch["packed"]
    schedule = batch["schedule"]

    with torch.no_grad():
        vision_output = (
            omni.vision.forward_items(**batch["vision_inputs"])
            if batch.get("vision_inputs") is not None
            else None
        )
        audio_output = (
            omni.audio.forward_mel(**batch["audio_inputs"])
            if batch.get("audio_inputs") is not None
            else None
        )
        hidden = omni.forward_packed(
            input_ids,
            packed,
            schedule,
            vision_output=vision_output,
            audio_output=audio_output,
        )
        aligned = hidden[batch["talker_align_indices"].to(device=device)].detach()

    target_codes = batch["target_codes"].to(device=device, non_blocking=True)
    cu_seqlens = batch["talker_cu_seqlens"].to(device=device, non_blocking=True)
    is_frame_start = batch["is_frame_start"].to(device=device, non_blocking=True)
    loss = talker.forward_loss(
        aligned,
        target_codes,
        cu_seqlens,
        int(batch["talker_max_seqlen"]),
        is_frame_start,
    )
    return loss, int(target_codes.shape[0])


def load_manifest_batches(manifest_path: Path | None) -> list[dict[str, Any]]:
    if manifest_path is None:
        raise ValueError("training/validation requires a data manifest path")
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("manifest must be a non-empty JSON list of batch descriptors")
    return payload


def run_validation(
    omni: Any,
    talker: Any | None,
    phase: int,
    dev_batches: Any,
    device: Any,
    max_val_batches: int | None = None,
) -> dict[str, float]:
    import torch

    omni.eval()
    if talker is not None:
        talker.eval()
    total_loss = 0.0
    total_items = 0
    total_correct = 0
    batches = dev_batches() if callable(dev_batches) else dev_batches
    with torch.no_grad():
        for b_idx, batch in enumerate(batches):
            if max_val_batches is not None and b_idx >= max_val_batches:
                break
            if phase in (1, 2):
                loss, count, correct = compute_phase12_loss(omni, batch, device)
                total_correct += correct
            else:
                loss, count = compute_phase3_loss(omni, talker, batch, device)
            total_loss += float(loss.item()) * count
            total_items += count
    if total_items == 0:
        raise ValueError("dev validation produced zero scored items")
    return {
        "val_loss": total_loss / total_items,
        "val_acc": (total_correct / total_items) if phase in (1, 2) else 0.0,
    }


def train(args: argparse.Namespace) -> int:
    if args.unit is not None:
        resource_guard.verify_membership(args.unit, args.maximum)

    contract = build_contract(args)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "contract": contract}, sort_keys=True))
        return 0

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from src.omni_audio import OmniAudioBranch
    from src.omni_checkpoint import load_omni_checkpoint, save_omni_checkpoint
    from src.omni_core import load_language_parent_engine
    from src.omni_data import OmniShardDataset
    from src.omni_model import OmniModalModel
    from src.omni_talker import SpeechTalker
    from src.omni_vision import OmniVisionBranch

    if not torch.cuda.is_available():
        raise RuntimeError("Omni training requires CUDA; no CPU fallback")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("selected CUDA device does not support BF16")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda:0")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = args.output_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "progress.jsonl"

    engine = load_language_parent_engine(
        manifest_path=args.parent_manifest,
        device="cuda:0",
        long_context_chunking=args.long_context_chunking,
    )
    if args.long_context_chunking:
        engine.configure_long_context_chunking(
            True,
            source_checkpoint_group=args.source_checkpoint_group,
            sweep1_token_chunk=args.sweep1_token_chunk,
            memory_scan_chunk=args.memory_scan_chunk,
        )
    vision = OmniVisionBranch().to(device=device)
    vision.load_parents(donor_dir=args.donor_dir, merger_manifest_path=args.parent_manifest)
    audio = OmniAudioBranch(whisper_dir=args.whisper_dir).to(device=device)
    omni = OmniModalModel(engine=engine, vision=vision, audio=audio).to(device=device)
    talker = SpeechTalker(mimi_dir=args.mimi_dir).to(device=device) if args.phase == 3 else None

    warmstarted_tensors = 0
    if args.init_from_checkpoint is not None:
        # Phase 3 freezes Omni-Thinker after loading Phase 2 weights into `omni`.
        warmstart_target = omni
        warmstarted_tensors = load_warmstart_model_weights(
            args.init_from_checkpoint, warmstart_target
        )

    param_groups, trainable_params = configure_phase_parameters(
        omni, talker, args.phase, args.lr, args.thinker_lr
    )
    optimizer = build_optimizer(param_groups, args.optimizer, args.weight_decay)
    active_model = talker if args.phase == 3 else omni

    step = 0
    if args.mode == "resume":
        manifest = load_omni_checkpoint(args.checkpoint_dir, active_model, optimizer)
        step = int(manifest["cursor"]["step"])

    train_dataset: OmniShardDataset | None = None
    dev_dataset: OmniShardDataset | None = None
    if args.data_dir is not None:
        train_dataset = OmniShardDataset(
            args.data_dir,
            split="train",
            max_batch_tokens=args.max_batch_tokens,
            max_batch_images=args.max_batch_images,
            max_batch_videos=args.max_batch_videos,
            max_batch_audios=args.max_batch_audios,
            max_batch_episodes=args.max_batch_episodes,
            max_batch_rvq_frames=args.max_batch_rvq_frames,
            max_image_dim=args.max_image_dim,
            max_video_dim=args.max_video_dim,
            whisper_dir=args.whisper_dir,
            seed=args.seed + step,
        )
        has_dev = any(s["split"] == "dev" for s in train_dataset.manifest.get("shards", []))
        if has_dev:
            dev_dataset = OmniShardDataset(
                args.data_dir,
                split="dev",
                max_batch_tokens=args.max_batch_tokens,
                max_batch_images=args.max_batch_images,
                max_batch_videos=args.max_batch_videos,
                max_batch_audios=args.max_batch_audios,
                max_batch_episodes=args.max_batch_episodes,
                max_batch_rvq_frames=args.max_batch_rvq_frames,
                max_image_dim=args.max_image_dim,
                max_video_dim=args.max_video_dim,
                whisper_dir=args.whisper_dir,
                seed=args.seed,
            )
        train_iter = train_dataset.iter_batches(device, shuffle=True, infinite=True)
        dev_batches: Any = (
            (lambda: dev_dataset.iter_batches(device, shuffle=False, infinite=False))
            if dev_dataset is not None
            else []
        )
    else:
        train_batches = load_manifest_batches(args.data_manifest)
        dev_batches = load_manifest_batches(args.dev_manifest) if args.dev_manifest else []

        def _manifest_iter():
            idx = step
            while True:
                yield train_batches[idx % len(train_batches)]
                idx += 1

        train_iter = _manifest_iter()

    append_progress(
        log_path,
        event="ready",
        step=step,
        phase=args.phase,
        mode=args.mode,
        max_updates=args.max_updates,
        warmstarted_tensors=warmstarted_tensors,
    )

    try:
        while step < args.max_updates:
            step_start = time.monotonic()
            batch = next(train_iter)
            if args.phase in (1, 2):
                omni.train()
                omni.vision.patch_embed.eval()
                omni.vision.pos_embed.eval()
                omni.vision.blocks.eval()
                omni.audio.encoder.eval()
                loss, token_count, _ = compute_phase12_loss(omni, batch, device)
            else:
                omni.eval()
                talker.train()
                talker.mimi.eval()
                loss, token_count = compute_phase3_loss(omni, talker, batch, device)

            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss at step {step + 1}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())
            if not torch.isfinite(torch.tensor(grad_norm)):
                raise FloatingPointError(f"non-finite grad_norm at step {step + 1}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            step += 1
            elapsed = max(time.monotonic() - step_start, 1e-9)
            if step <= 4 or step % args.log_interval == 0 or step == args.max_updates:
                append_progress(
                    log_path,
                    event="step",
                    step=step,
                    phase=args.phase,
                    loss=float(loss.item()),
                    grad_norm=grad_norm,
                    lr=float(optimizer.param_groups[0]["lr"]),
                    tokens_per_s=token_count / elapsed,
                    step_seconds=elapsed,
                )

            if dev_batches and (step % args.val_interval == 0 or step == args.max_updates):
                val_metrics = run_validation(
                    omni,
                    talker,
                    args.phase,
                    dev_batches,
                    device,
                    max_val_batches=args.max_val_batches,
                )
                append_progress(log_path, event="validation", step=step, phase=args.phase, **val_metrics)

            if should_save_checkpoint(step, args.max_updates):
                ckpt_dir = ckpt_root / f"step-{step:08d}"
                save_omni_checkpoint(
                    ckpt_dir,
                    active_model,
                    optimizer,
                    cursor={"step": step},
                    phase=f"phase-{args.phase}",
                    contract=contract,
                )
                saved = sorted(
                    p for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("step-")
                )
                if len(saved) > 2:
                    for old_ckpt in saved[:-2]:
                        shutil.rmtree(old_ckpt, ignore_errors=True)
                append_progress(
                    log_path,
                    event="checkpoint",
                    step=step,
                    phase=args.phase,
                    checkpoint_dir=str(ckpt_dir),
                )
    finally:
        if train_dataset is not None:
            train_dataset.close()
        if dev_dataset is not None:
            dev_dataset.close()

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())

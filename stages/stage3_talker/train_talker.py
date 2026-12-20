"""Dedicated Phase 3 CUDA-native BF16 trainer for the decoupled SpeechTalker head.

Trains `SpeechTalker` (predicting 8 Mimi RVQ codebooks at 12.5 Hz -> 24 kHz audio)
conditioned on detached Sweep-2 hidden states from a frozen `OmniModalModel` parent
(e.g. `parents/phase4-rlvr-final` or `parents/phase2b-agent-2500`).

Standalone design:
  - Self-contained stage entrypoint sharing only `src/phase_trainer_common.py`.
  - Records `thinker_checkpoint` inside checkpoint `contract` so `--mode resume`
    automatically reloads the exact frozen `OmniModalModel` weights before restoring
    `SpeechTalker` + `AdamW8bit` + RNG states.
  - Logs semantic Book-0 accuracy (`acc_book0`) and 8-book mean accuracy (`acc_all_books`)
    for both training steps and validation splits.
  - Includes autoregressive RVQ generation (`generate_talker_rvq_codes`) and optional
    24 kHz `.wav` sample synthesis during validation/final checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any
import wave

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runtime_config as runtime  # noqa: E402
from src.phase_trainer_common import (  # noqa: E402
    DEFAULT_DONOR_DIR,
    DEFAULT_MIMI_DIR,
    DEFAULT_PARENT_MANIFEST,
    DEFAULT_WHISPER_DIR,
    append_progress,
    build_omni_modal_model,
    build_optimizer,
    export_filtered_parent_checkpoint,
    load_warmstart_model_weights,
    prune_old_checkpoints,
    resolve_recorded_checkpoint,
    set_optimizer_lr,
)

DEFAULT_DATA_DIR = runtime.PREPARED_V3_DIR / "phase-3-rvq"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("start", "resume"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--thinker-checkpoint",
        "--init-from-checkpoint",
        dest="thinker_checkpoint",
        type=Path,
        default=None,
        help="Frozen OmniModalModel parent directory (e.g. parents/phase4-rlvr-final or parents/phase2b-agent-2500).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="SpeechTalker checkpoint directory (`step-XXXXXXXX`) when `--mode resume` is used.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--data-manifest", type=Path, default=None)
    parser.add_argument("--dev-manifest", type=Path, default=None)
    parser.add_argument("--parent-manifest", type=Path, default=DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=DEFAULT_WHISPER_DIR)
    parser.add_argument("--mimi-dir", type=Path, default=DEFAULT_MIMI_DIR)
    parser.add_argument("--talker-layers", type=int, default=6)
    parser.add_argument("--max-batch-tokens", type=int, default=8192)
    parser.add_argument("--max-batch-rvq-frames", type=int, default=16384)
    parser.add_argument("--max-batch-episodes", type=int, default=64)
    parser.add_argument("--max-batch-images", type=int, default=8)
    parser.add_argument("--max-batch-videos", type=int, default=2)
    parser.add_argument("--max-batch-audios", type=int, default=16)
    parser.add_argument("--max-image-dim", type=int, default=896)
    parser.add_argument("--max-video-dim", type=int, default=448)
    parser.add_argument("--prefetch", type=int, default=2)
    parser.add_argument("--decode-workers", type=int, default=4)
    parser.add_argument("--max-updates", type=int, default=18000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--min-lr-ratio", type=float, default=0.10)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--optimizer", choices=("adamw8bit", "adamw"), default="adamw8bit")
    parser.add_argument("--val-interval", type=int, default=500)
    parser.add_argument("--max-val-batches", type=int, default=64)
    parser.add_argument("--save-interval", type=int, default=2000)
    parser.add_argument("--sample-audio-count", type=int, default=2)
    parser.add_argument("--sample-temperature", type=float, default=0.7)
    parser.add_argument("--sample-top-k", type=int, default=50)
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
    if args.mode == "start" and args.thinker_checkpoint is None and not args.dry_run:
        fail("--mode start requires --thinker-checkpoint (frozen Phase 2B or Phase 4 Omni parent)")
    if args.mode == "resume" and args.checkpoint_dir is None:
        fail("--mode resume requires --checkpoint-dir")
    if args.talker_layers < 1:
        fail("--talker-layers must be >= 1")
    if args.max_updates < 1:
        fail("--max-updates must be positive")
    if args.lr <= 0.0:
        fail("--lr must be positive")
    if args.warmup_steps < 0:
        fail("--warmup-steps must be non-negative")
    if not (0.0 < args.min_lr_ratio <= 1.0):
        fail("--min-lr-ratio must be in (0, 1]")
    if args.weight_decay < 0.0:
        fail("--weight-decay must be non-negative")
    if args.grad_clip <= 0.0:
        fail("--grad-clip must be positive")
    if args.val_interval < 1 or args.save_interval < 1 or args.log_interval < 1:
        fail("--val-interval, --save-interval, and --log-interval must be >= 1")
    if args.max_batch_tokens < 2 or args.max_batch_rvq_frames < 1:
        fail("--max-batch-tokens >= 2 and --max-batch-rvq-frames >= 1 required")
    if args.sample_audio_count < 0 or args.sample_temperature <= 0.0 or args.sample_top_k < 1:
        fail("invalid audio sample generation parameters")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def compute_scheduled_lr(
    step: int,
    *,
    base_lr: float,
    max_updates: int,
    schedule: str,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    """1-indexed step learning-rate schedule with linear warmup and optional cosine decay."""
    if schedule == "constant":
        if warmup_steps > 0 and step < warmup_steps:
            return base_lr * float(max(step, 1)) / float(warmup_steps)
        return base_lr
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * float(max(step, 1)) / float(warmup_steps)
    decay_span = max(max_updates - warmup_steps, 1)
    progress = min(max(float(step - warmup_steps) / float(decay_span), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def should_save_checkpoint(step: int, max_updates: int, save_interval: int) -> bool:
    if step < 1:
        return False
    return step == 1 or step % save_interval == 0 or step == max_updates


def resolve_thinker_checkpoint(args: argparse.Namespace) -> Path | None:
    """Resolve frozen OmniModalModel checkpoint from CLI or saved resume manifest."""
    return resolve_recorded_checkpoint(
        args.thinker_checkpoint,
        mode=args.mode,
        resume_checkpoint_dir=args.checkpoint_dir,
        contract_keys=("thinker_checkpoint", "init_from_checkpoint"),
    )


def build_phase3_contract(args: argparse.Namespace, thinker_ckpt: Path | None) -> dict[str, Any]:
    return {
        "schema": "omni-phase3-talker-contract-v1",
        "phase": 3,
        "talker_layers": int(args.talker_layers),
        "lr": float(args.lr),
        "lr_schedule": str(args.lr_schedule),
        "warmup_steps": int(args.warmup_steps),
        "min_lr_ratio": float(args.min_lr_ratio),
        "thinker_lr": 0.0,
        "weight_decay": float(args.weight_decay),
        "grad_clip": float(args.grad_clip),
        "optimizer": str(args.optimizer),
        "max_updates": int(args.max_updates),
        "max_batch_tokens": int(args.max_batch_tokens),
        "max_batch_rvq_frames": int(args.max_batch_rvq_frames),
        "seed": int(args.seed),
        "data_dir": str(args.data_dir) if args.data_dir is not None else None,
        "thinker_checkpoint": str(thinker_ckpt) if thinker_ckpt is not None else None,
    }


def configure_phase3_talker_parameters(
    omni: Any,
    talker: Any,
    lr: float,
) -> tuple[list[dict[str, Any]], tuple[Any, ...]]:
    """Freeze 100% of `OmniModalModel` + `talker.mimi`; train only `SpeechTalker` synthesis layers."""
    if lr <= 0.0:
        raise ValueError("Phase 3 Talker lr must be positive")
    omni.requires_grad_(False)
    talker.requires_grad_(True)
    talker.mimi.requires_grad_(False)
    talker_params = tuple(p for p in talker.parameters() if p.requires_grad)
    if not talker_params:
        raise ValueError("SpeechTalker has no trainable parameters")
    return [{"params": list(talker_params), "lr": lr, "group_name": "speech_talker"}], talker_params


def forward_talker_loss_and_metrics(
    omni: Any,
    talker: Any,
    batch: dict[str, Any],
    device: Any,
    *,
    capture_sample: bool = False,
    sync_metrics: bool = True,
    compute_accuracy: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Extract detached Thinker Sweep-2 features and compute 8-book RVQ loss + accuracies."""
    import torch
    import torch.nn.functional as F
    from src.omni_talker import RVQ_BOOKS, RVQ_VOCAB

    input_ids = batch["input_ids"]
    if input_ids.device != device:
        input_ids = input_ids.to(device=device, non_blocking=True)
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
        align_idx = batch["talker_align_indices"]
        if align_idx.device != device:
            align_idx = align_idx.to(device=device, non_blocking=True)
        aligned = hidden[align_idx].detach()

    target_codes = batch["target_codes"]
    if target_codes.device != device:
        target_codes = target_codes.to(device=device, non_blocking=True)
    cu_seqlens = batch["talker_cu_seqlens"]
    if cu_seqlens.device != device:
        cu_seqlens = cu_seqlens.to(device=device, non_blocking=True)
    is_frame_start = batch["is_frame_start"]
    if is_frame_start.device != device:
        is_frame_start = is_frame_start.to(device=device, non_blocking=True)
    max_seqlen = int(batch["talker_max_seqlen"])
    frames = int(target_codes.shape[0])

    cond = talker.cond_proj(aligned.to(torch.bfloat16))
    prev_codes = torch.cat(
        (target_codes.new_full((1, RVQ_BOOKS), RVQ_VOCAB), target_codes[:-1]), dim=0
    )
    prev_codes = torch.where(is_frame_start[:, None], RVQ_VOCAB, prev_codes)
    acoustic = sum(talker.code_embeds[b](prev_codes[:, b]) for b in range(RVQ_BOOKS))
    x = cond + acoustic
    for blk in talker.blocks:
        x = blk(x, cu_seqlens, max_seqlen)
    h = talker.norm(x)

    depth_states = [h]
    depth_state = h
    for b in range(RVQ_BOOKS - 1):
        depth_state = depth_state + talker.code_embeds[b](target_codes[:, b])
        depth_states.append(depth_state)
    stacked_states = torch.stack(depth_states, dim=0)  # [8, F, 768]
    stacked_weights = torch.stack([head.weight for head in talker.depth_mlp], dim=0)  # [8, 2048, 768]
    logits_all = torch.bmm(stacked_states, stacked_weights.transpose(1, 2))  # [8, F, 2048]
    targets_by_book = target_codes.transpose(0, 1).contiguous()  # [8, F]
    loss = F.cross_entropy(
        logits_all.reshape(-1, RVQ_VOCAB).float(),
        targets_by_book.reshape(-1),
    )

    if compute_accuracy or sync_metrics:
        with torch.no_grad():
            matches = logits_all.argmax(dim=-1) == targets_by_book
            correct_book0_t = matches[0].sum()
            correct_all_t = matches.sum()
    else:
        correct_book0_t = torch.zeros((), dtype=torch.long, device=device)
        correct_all_t = torch.zeros((), dtype=torch.long, device=device)

    aligned_ep0 = None
    if capture_sample and cu_seqlens.numel() >= 2:
        aligned_ep0 = aligned[: int(cu_seqlens[1].item())].detach()

    metrics: dict[str, Any] = {
        "frames": frames,
        "correct_book0_tensor": correct_book0_t,
        "correct_all_tensor": correct_all_t,
        "aligned_ep0": aligned_ep0,
    }
    if sync_metrics:
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("SpeechTalker loss is non-finite")
        counts_cpu = torch.stack((correct_book0_t, correct_all_t)).cpu().tolist()
        metrics["correct_book0"] = int(counts_cpu[0])
        metrics["correct_all"] = int(counts_cpu[1])
    return loss, metrics


def generate_talker_rvq_codes(
    talker: Any,
    thinker_hidden_ep: Any,
    *,
    temperature: float = 0.7,
    top_k: int = 50,
) -> Any:
    """Autoregressively synthesize `[frames, 8]` Mimi RVQ codes using O(F) KV-cached causal blocks."""
    import torch
    import torch.nn.functional as F
    from src.omni_talker import RVQ_BOOKS, RVQ_VOCAB

    with torch.no_grad():
        talker.eval()
        frames = int(thinker_hidden_ep.shape[0])
        if frames < 1:
            raise ValueError("thinker_hidden_ep must contain at least 1 frame")
        device = thinker_hidden_ep.device
        cond = talker.cond_proj(thinker_hidden_ep.detach().to(torch.bfloat16))
        generated = torch.empty((frames, RVQ_BOOKS), dtype=torch.long, device=device)
        prev_frame_codes = torch.full((1, RVQ_BOOKS), RVQ_VOCAB, dtype=torch.long, device=device)

        num_blocks = len(talker.blocks)
        use_kv_cache = all(hasattr(blk, "forward_step") for blk in talker.blocks)
        if use_kv_cache:
            k_caches = [
                torch.empty((1, frames, 2, 96), dtype=cond.dtype, device=device)
                for _ in range(num_blocks)
            ]
            v_caches = [
                torch.empty((1, frames, 2, 96), dtype=cond.dtype, device=device)
                for _ in range(num_blocks)
            ]
        else:
            x_prefix_list: list[torch.Tensor] = []

        inv_temp = 1.0 / max(temperature, 1e-5)
        for t in range(frames):
            ac_t = sum(talker.code_embeds[b](prev_frame_codes[:, b]) for b in range(RVQ_BOOKS))
            x_t = cond[t : t + 1] + ac_t  # [1, 768]
            if use_kv_cache:
                step_h = x_t.unsqueeze(1)  # [1, 1, 768]
                for b_idx, blk in enumerate(talker.blocks):
                    step_h = blk.forward_step(step_h, k_caches[b_idx], v_caches[b_idx], t)
                h_t = talker.norm(step_h.squeeze(1))  # [1, 768]
            else:
                x_prefix_list.append(x_t)
                x_seq = torch.cat(x_prefix_list, dim=0)
                seq_len = t + 1
                cu = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
                for blk in talker.blocks:
                    x_seq = blk(x_seq, cu, seq_len)
                h_t = talker.norm(x_seq[-1:])

            depth_state = h_t
            frame_codes = torch.empty((1, RVQ_BOOKS), dtype=torch.long, device=device)
            for b in range(RVQ_BOOKS):
                logits = talker.depth_mlp[b](depth_state).float() * inv_temp
                if 0 < top_k < RVQ_VOCAB:
                    top_vals, top_idx = torch.topk(logits, k=top_k, dim=-1)
                    probs = F.softmax(top_vals, dim=-1)
                    picked = torch.multinomial(probs, num_samples=1)
                    code_b = top_idx.gather(-1, picked)
                else:
                    probs = F.softmax(logits, dim=-1)
                    code_b = torch.multinomial(probs, num_samples=1)
                frame_codes[:, b] = code_b.squeeze(-1)
                if b + 1 < RVQ_BOOKS:
                    depth_state = depth_state + talker.code_embeds[b](frame_codes[:, b])
            generated[t] = frame_codes.squeeze(0)
            prev_frame_codes = frame_codes
        return generated


def write_pcm16_wav(path: Path, waveform_1d: Any, sample_rate: int = 24000) -> None:
    """Save a 1D float tensor/array in `[-1, 1]` as a standard 16-bit mono WAV file."""
    import numpy as np
    import torch

    if isinstance(waveform_1d, torch.Tensor):
        arr = waveform_1d.detach().float().cpu().numpy().reshape(-1)
    else:
        arr = np.asarray(waveform_1d, dtype=np.float32).reshape(-1)
    pcm = np.clip(arr, -1.0, 1.0)
    pcm_i16 = (pcm * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".wav.tmp")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_i16.tobytes())
    os.replace(tmp, path)


def run_phase3_validation(
    omni: Any,
    talker: Any,
    dev_batches: Any,
    device: Any,
    *,
    max_val_batches: int = 64,
    sample_dir: Path | None = None,
    sample_audio_count: int = 0,
    sample_temperature: float = 0.7,
    sample_top_k: int = 50,
) -> dict[str, Any]:
    import torch
    from src.omni_talker import RVQ_BOOKS

    omni.eval()
    talker.eval()
    total_loss = 0.0
    total_frames = 0
    total_book0 = 0
    total_all = 0
    sample_conditioning: list[torch.Tensor] = []

    batches = dev_batches() if callable(dev_batches) else dev_batches
    with torch.no_grad():
        for b_idx, batch in enumerate(batches):
            if b_idx >= max_val_batches:
                break
            need_sample = sample_dir is not None and len(sample_conditioning) < sample_audio_count
            loss, metrics = forward_talker_loss_and_metrics(
                omni, talker, batch, device, capture_sample=need_sample, sync_metrics=True
            )
            frames = int(metrics["frames"])
            total_loss += float(loss.item()) * frames
            total_frames += frames
            total_book0 += int(metrics["correct_book0"])
            total_all += int(metrics["correct_all"])
            if (
                need_sample
                and metrics["aligned_ep0"] is not None
                and int(metrics["aligned_ep0"].shape[0]) >= 8
            ):
                sample_conditioning.append(metrics["aligned_ep0"][:125])  # cap sample at ~10s

    if total_frames == 0:
        raise ValueError("Phase 3 validation produced zero RVQ frames")

    written_wavs: list[str] = []
    if sample_dir is not None and sample_conditioning:
        for idx, cond_ep in enumerate(sample_conditioning):
            codes = generate_talker_rvq_codes(
                talker,
                cond_ep,
                temperature=sample_temperature,
                top_k=sample_top_k,
            )
            audio_codes = codes.transpose(0, 1).unsqueeze(0).contiguous()  # [1, 8, F]
            pcm = talker.decode_codes(audio_codes)[0, 0]
            wav_path = sample_dir / f"sample-{idx:02d}.wav"
            write_pcm16_wav(wav_path, pcm, sample_rate=24000)
            written_wavs.append(str(wav_path))

    return {
        "val_loss": total_loss / total_frames,
        "val_acc_book0": total_book0 / total_frames,
        "val_acc_all_books": total_all / (total_frames * RVQ_BOOKS),
        "val_frames": total_frames,
        "sample_wavs": written_wavs,
    }


def export_talker_parent(
    export_dir: Path,
    talker: Any,
    *,
    step: int,
    contract: dict[str, Any],
) -> Path:
    """Export clean standalone `SpeechTalker` weights (`model.safetensors` + `manifest.json`)."""
    return export_filtered_parent_checkpoint(
        export_dir,
        talker,
        step=step,
        phase="phase-3-talker",
        contract=contract,
        exclude_prefixes=("mimi.",),
    )


def load_manifest_batches(manifest_path: Path | None) -> list[dict[str, Any]]:
    if manifest_path is None:
        raise ValueError("Phase 3 requires either --data-dir or --data-manifest")
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("manifest must be a non-empty JSON list")
    return payload


def train_phase3(args: argparse.Namespace) -> int:
    thinker_ckpt = resolve_thinker_checkpoint(args)
    contract = build_phase3_contract(args, thinker_ckpt)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "contract": contract}, sort_keys=True))
        return 0

    if thinker_ckpt is None or not thinker_ckpt.is_dir():
        raise ValueError(
            "Phase 3 requires a valid frozen Thinker checkpoint directory "
            "(pass --thinker-checkpoint or resume from a Phase 3 checkpoint with recorded contract)"
        )

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from src.omni_checkpoint import load_omni_checkpoint, save_omni_checkpoint
    from src.omni_data import OmniShardDataset
    from src.omni_talker import RVQ_BOOKS, SpeechTalker

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 3 SpeechTalker training requires a BF16-capable CUDA GPU")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = args.output_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    samples_root = args.output_dir / "samples"
    log_path = args.output_dir / "progress.jsonl"

    omni = build_omni_modal_model(
        parent_manifest=args.parent_manifest,
        donor_dir=args.donor_dir,
        whisper_dir=args.whisper_dir,
        device=device,
        long_context_chunking=True,
    )

    loaded_thinker_tensors = load_warmstart_model_weights(thinker_ckpt, omni)
    omni.eval()
    omni.engine.gradient_checkpointing = False

    talker = SpeechTalker(layers=args.talker_layers, mimi_dir=args.mimi_dir).to(device=device)
    param_groups, trainable_params = configure_phase3_talker_parameters(omni, talker, args.lr)
    optimizer = build_optimizer(param_groups, args.optimizer, args.weight_decay)

    step = 0
    if args.mode == "resume":
        assert args.checkpoint_dir is not None
        manifest = load_omni_checkpoint(args.checkpoint_dir, talker, optimizer)
        step = int(manifest["cursor"]["step"])

    train_dataset: OmniShardDataset | None = None
    dev_dataset: OmniShardDataset | None = None
    if args.data_dir is not None and args.data_manifest is None:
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
        train_iter = train_dataset.iter_batches(
            device,
            shuffle=True,
            infinite=True,
            prefetch=args.prefetch,
            decode_workers=args.decode_workers,
        )
        dev_batches: Any = (
            (
                lambda: dev_dataset.iter_batches(
                    device,
                    shuffle=False,
                    infinite=False,
                    prefetch=args.prefetch,
                    decode_workers=args.decode_workers,
                )
            )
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
        phase=3,
        mode=args.mode,
        max_updates=args.max_updates,
        loaded_thinker_tensors=loaded_thinker_tensors,
        thinker_checkpoint=str(thinker_ckpt),
        trainable_talker_tensors=len(trainable_params),
    )

    try:
        while step < args.max_updates:
            step_t0 = time.monotonic()
            next_step = step + 1
            cur_lr = compute_scheduled_lr(
                next_step,
                base_lr=args.lr,
                max_updates=args.max_updates,
                schedule=args.lr_schedule,
                warmup_steps=args.warmup_steps,
                min_lr_ratio=args.min_lr_ratio,
            )
            set_optimizer_lr(optimizer, cur_lr)

            batch = next(train_iter)
            omni.eval()
            omni.engine.gradient_checkpointing = False
            talker.train()
            talker.mimi.eval()

            should_log = (
                next_step <= 4
                or next_step % args.log_interval == 0
                or next_step == args.max_updates
            )
            loss, metrics = forward_talker_loss_and_metrics(
                omni,
                talker,
                batch,
                device,
                capture_sample=False,
                sync_metrics=False,
                compute_accuracy=should_log,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            if should_log:
                stats_cpu = torch.stack(
                    (
                        loss.detach().float(),
                        grad_norm_t.detach().float(),
                        metrics["correct_book0_tensor"].float(),
                        metrics["correct_all_tensor"].float(),
                    )
                ).cpu().tolist()
                loss_val, grad_norm, c_b0, c_all = (
                    float(stats_cpu[0]),
                    float(stats_cpu[1]),
                    int(stats_cpu[2]),
                    int(stats_cpu[3]),
                )
                if not (math.isfinite(loss_val) and math.isfinite(grad_norm)):
                    raise FloatingPointError(f"non-finite SpeechTalker loss/grad_norm at step {next_step}")
            else:
                grad_norm = float(grad_norm_t.item())
                if not math.isfinite(grad_norm):
                    raise FloatingPointError(f"non-finite SpeechTalker grad_norm at step {next_step}")
                loss_val, c_b0, c_all = 0.0, 0, 0
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            step = next_step
            elapsed = max(time.monotonic() - step_t0, 1e-9)
            frames = int(metrics["frames"])
            if should_log:
                append_progress(
                    log_path,
                    event="step",
                    step=step,
                    phase=3,
                    loss=loss_val,
                    acc_book0=c_b0 / max(frames, 1),
                    acc_all_books=c_all / max(frames * RVQ_BOOKS, 1),
                    grad_norm=grad_norm,
                    lr=cur_lr,
                    frames_per_s=frames / elapsed,
                    step_seconds=elapsed,
                )

            if dev_batches and (step % args.val_interval == 0 or step == args.max_updates):
                emit_wavs = args.sample_audio_count > 0 and (
                    step == args.max_updates or step % args.save_interval == 0
                )
                val_metrics = run_phase3_validation(
                    omni,
                    talker,
                    dev_batches,
                    device,
                    max_val_batches=args.max_val_batches,
                    sample_dir=(samples_root / f"step-{step:08d}") if emit_wavs else None,
                    sample_audio_count=args.sample_audio_count if emit_wavs else 0,
                    sample_temperature=args.sample_temperature,
                    sample_top_k=args.sample_top_k,
                )
                append_progress(log_path, event="validation", step=step, phase=3, **val_metrics)

            if should_save_checkpoint(step, args.max_updates, args.save_interval):
                ckpt_dir = ckpt_root / f"step-{step:08d}"
                save_omni_checkpoint(
                    ckpt_dir,
                    talker,
                    optimizer,
                    cursor={"step": step},
                    phase="phase-3-talker",
                    contract=contract,
                )
                prune_old_checkpoints(ckpt_root, keep_last=2)
                append_progress(
                    log_path,
                    event="checkpoint",
                    step=step,
                    phase=3,
                    checkpoint_dir=str(ckpt_dir),
                )

                if step == args.max_updates:
                    exported = export_talker_parent(
                        args.output_dir / "exported-talker",
                        talker,
                        step=step,
                        contract=contract,
                    )
                    append_progress(
                        log_path,
                        event="exported_parent",
                        step=step,
                        phase=3,
                        exported_dir=str(exported),
                    )
    finally:
        if train_dataset is not None:
            train_dataset.close()
        if dev_dataset is not None:
            dev_dataset.close()

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return train_phase3(args)


if __name__ == "__main__":
    raise SystemExit(main())

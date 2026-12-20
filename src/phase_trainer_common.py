# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers across Stage 1..5 Omni-Modal trainers.

Centralizes JSONL progress logging, warm-start parent weight loading (including
automatic Sweep-2 MoE bank attachment when present in a parent checkpoint),
parameter-group configuration, `AdamW8bit`/`AdamW` construction, supervised
cross-entropy loss, nucleus `top_p` sampling, and atomic parent export.
"""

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

from src import runtime_config as runtime

ROOT = runtime.PROJECT_ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_LOG_BYTES = 64 * 1024 * 1024
DEFAULT_PARENT_MANIFEST = runtime.PARENT_MANIFEST
DEFAULT_DONOR_DIR = runtime.DONOR_DIR
DEFAULT_WHISPER_DIR = runtime.WHISPER_DIR
DEFAULT_MIMI_DIR = runtime.MIMI_DIR


def append_progress(path: Path, **row: Any) -> None:
    """Append one JSON record to `path`, rotating at `MAX_LOG_BYTES`."""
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


def should_save_checkpoint(step: int, max_updates: int, save_every: int = 2000) -> bool:
    """Return True on step 1, periodic intervals, and the final update."""
    return step > 0 and (step == 1 or step % save_every == 0 or step == max_updates)


def resolve_recorded_checkpoint(
    explicit_ckpt: Path | None,
    *,
    mode: str,
    resume_checkpoint_dir: Path | None,
    contract_keys: tuple[str, ...] = ("init_from_checkpoint", "thinker_checkpoint"),
) -> Path | None:
    """Resolve a parent Omni checkpoint from CLI flag or a saved resume manifest contract."""
    if explicit_ckpt is not None:
        return Path(explicit_ckpt).resolve()
    if mode == "resume" and resume_checkpoint_dir is not None:
        manifest_path = Path(resume_checkpoint_dir) / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            contract = manifest.get("contract") or {}
            for key in contract_keys:
                recorded = contract.get(key)
                if isinstance(recorded, str) and recorded:
                    return Path(recorded)
    return None


def maybe_attach_checkpoint_moe(checkpoint_dir: Path, omni: Any, device: Any | None = None) -> bool:
    """Attach `SubstepSwiGLUMoEBank` to `omni.engine` if `checkpoint_dir` contains MoE weights."""
    manifest_path = Path(checkpoint_dir) / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tensors = ((manifest.get("model") or {}).get("tensors")) or {}
    gu_meta = tensors.get("engine.sweep2_moe.blocks.0.gate_up_proj")
    if not isinstance(gu_meta, dict):
        return False
    shape = gu_meta.get("shape") or []
    if len(shape) != 3:
        return False
    num_experts = int(shape[0])
    expert_dim = int(shape[2]) // 2
    contract = manifest.get("contract") or {}
    top_k = int(contract.get("moe_top_k", runtime.MOE_TOP_K))
    route_scale = float(contract.get("moe_route_scale", runtime.MOE_ROUTE_SCALE))
    bias_lr = float(contract.get("moe_bias_lr", runtime.MOE_BIAS_LR))
    if getattr(omni.engine, "sweep2_moe", None) is None:
        omni.engine.attach_sweep2_moe(
            num_experts=num_experts,
            top_k=top_k,
            expert_dim=expert_dim,
            route_scale=route_scale,
            bias_lr=bias_lr,
            device=device,
            skip_init=True,
        )
    lrb_meta = tensors.get("engine.sweep2_moe.blocks.0.loop_router_bias") or tensors.get(
        "sweep2_moe.blocks.0.loop_router_bias"
    )
    if isinstance(lrb_meta, dict) and hasattr(omni.engine.sweep2_moe, "enable_loop_routing"):
        lrb_shape = lrb_meta.get("shape") or []
        max_loops = int(lrb_shape[0]) if len(lrb_shape) >= 1 and int(lrb_shape[0]) >= 1 else 8
        omni.engine.sweep2_moe.enable_loop_routing(max_loops=max_loops)
    return True


def maybe_attach_checkpoint_memory_rms_gate(checkpoint_dir: Path, model: Any) -> bool:
    """Enable learnable RMS-matched MemoryCell gate when present in a checkpoint manifest."""
    manifest_path = Path(checkpoint_dir) / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tensors = ((manifest.get("model") or {}).get("tensors")) or {}
    if not ("engine.memory.mem_gain" in tensors or "memory.mem_gain" in tensors):
        return False
    target_engine = getattr(model, "engine", model)
    if hasattr(target_engine, "enable_memory_rms_gate"):
        target_engine.enable_memory_rms_gate()
        return True
    return False


def maybe_attach_checkpoint_loop_step_conditioning(checkpoint_dir: Path, model: Any) -> bool:
    """Enable learnable loop-step conditioning / refinement if the checkpoint contains them."""
    manifest_path = Path(checkpoint_dir) / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tensors = ((manifest.get("model") or {}).get("tensors")) or {}
    target_engine = getattr(model, "engine", model)
    controller = getattr(getattr(target_engine, "core", None), "controller", None)
    if controller is None:
        return False

    attached_any = False
    loop_key = None
    for cand in ("engine.core.controller.loop_step_embed", "core.controller.loop_step_embed"):
        if cand in tensors:
            loop_key = cand
            break
    if loop_key is not None or (
        "engine.core.controller.loop_anchor_logit" in tensors
        or "core.controller.loop_anchor_logit" in tensors
    ):
        if hasattr(controller, "enable_loop_step_conditioning"):
            max_loops = 8
            if loop_key is not None:
                meta = tensors[loop_key]
                shape = meta.get("shape") if isinstance(meta, dict) else meta
                if isinstance(shape, list) and len(shape) >= 1 and int(shape[0]) >= 1:
                    max_loops = int(shape[0])
            controller.enable_loop_step_conditioning(max_loops=max_loops)
            attached_any = True

    refine_key = None
    for cand in ("engine.core.controller.loop_refine_weight", "core.controller.loop_refine_weight"):
        if cand in tensors:
            refine_key = cand
            break
    if refine_key is not None or (
        "engine.core.controller.loop_refine_bias" in tensors
        or "core.controller.loop_refine_bias" in tensors
    ):
        if hasattr(controller, "enable_loop_refinement"):
            max_loops = 8
            if refine_key is not None:
                meta = tensors[refine_key]
                shape = meta.get("shape") if isinstance(meta, dict) else meta
                if isinstance(shape, list) and len(shape) >= 1 and int(shape[0]) >= 1:
                    max_loops = int(shape[0])
            controller.enable_loop_refinement(max_loops=max_loops)
            attached_any = True

    lqe_key = None
    for cand in (
        "engine.core.controller.loop_query_embed",
        "core.controller.loop_query_embed",
    ):
        if cand in tensors:
            lqe_key = cand
            break
    if lqe_key is not None and hasattr(controller, "enable_loop_query_conditioning"):
        max_loops = 8
        meta = tensors[lqe_key]
        shape = meta.get("shape") if isinstance(meta, dict) else meta
        if isinstance(shape, list) and len(shape) >= 1 and int(shape[0]) >= 1:
            max_loops = int(shape[0])
        controller.enable_loop_query_conditioning(max_loops=max_loops)
        attached_any = True

    moe_bank = getattr(target_engine, "sweep2_moe", None)
    if moe_bank is not None and hasattr(moe_bank, "enable_loop_routing"):
        for cand in (
            "engine.sweep2_moe.blocks.0.loop_router_bias",
            "sweep2_moe.blocks.0.loop_router_bias",
        ):
            if cand in tensors:
                max_loops = 8
                meta = tensors[cand]
                shape = meta.get("shape") if isinstance(meta, dict) else meta
                if isinstance(shape, list) and len(shape) >= 1 and int(shape[0]) >= 1:
                    max_loops = int(shape[0])
                moe_bank.enable_loop_routing(max_loops=max_loops)
                attached_any = True
                break
    return attached_any


def maybe_sync_checkpoint_param_dtypes(checkpoint_dir: Path, model: Any) -> int:
    """Align floating-point parameter dtypes on `model` with `checkpoint_dir/manifest.json`."""
    import torch

    manifest_path = Path(checkpoint_dir) / "manifest.json"
    if not manifest_path.is_file():
        return 0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tensors = ((manifest.get("model") or {}).get("tensors")) or {}
    if not tensors:
        return 0
    dtype_map = {
        "torch.float32": torch.float32,
        "torch.bfloat16": torch.bfloat16,
        "torch.float16": torch.float16,
    }
    synced = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            meta = tensors.get(name)
            if not isinstance(meta, dict):
                continue
            want_dtype = dtype_map.get(str(meta.get("dtype", "")))
            if (
                want_dtype is not None
                and param.is_floating_point()
                and param.dtype != want_dtype
            ):
                param.data = param.data.to(dtype=want_dtype)
                synced += 1
    return synced


def load_warmstart_model_weights(checkpoint_dir: Path, model: Any) -> int:
    """Load matching model tensors from a parent Omni checkpoint into `model`."""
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

    if hasattr(model, "engine") and hasattr(model.engine, "attach_sweep2_moe"):
        maybe_attach_checkpoint_moe(checkpoint_dir, model)
    maybe_attach_checkpoint_memory_rms_gate(checkpoint_dir, model)
    maybe_attach_checkpoint_loop_step_conditioning(checkpoint_dir, model)
    maybe_sync_checkpoint_param_dtypes(checkpoint_dir, model)

    saved_tensors = load_file(str(model_path), device="cpu")
    if not saved_tensors:
        raise InvalidOmniCheckpoint(f"empty model.safetensors in {checkpoint_dir}")
    param_map = dict(model.named_parameters())
    unknown = sorted(set(saved_tensors) - set(param_map))
    if unknown:
        raise InvalidOmniCheckpoint(
            f"warm-start checkpoint has unknown parameters for target model: {unknown[:5]}"
        )
    with torch.no_grad():
        for name, tensor in saved_tensors.items():
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                raise InvalidOmniCheckpoint(f"non-finite warm-start tensor: {name}")
            target = param_map[name]
            if tuple(target.shape) != tuple(tensor.shape):
                raise InvalidOmniCheckpoint(f"warm-start shape mismatch on {name}")
            if target.dtype != tensor.dtype:
                # Allow safe FP32 <-> BF16 cast for memory/controller gating params saved in FP32
                if target.is_floating_point() and tensor.is_floating_point():
                    tensor = tensor.to(dtype=target.dtype)
                else:
                    raise InvalidOmniCheckpoint(f"warm-start dtype mismatch on {name}")
            target.copy_(tensor.to(device=target.device))
    return len(saved_tensors)


def configure_phase_parameters(
    omni: Any,
    talker: Any | None,
    phase: int,
    lr: float,
    thinker_lr: float | None = None,
) -> tuple[list[dict[str, Any]], tuple[Any, ...]]:
    """Enforce exact Stage 1 / Stage 2 / Stage 3 requires_grad invariants and return param groups."""
    if phase not in (1, 2, 3):
        raise ValueError(f"unsupported Omni training phase: {phase}")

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

    else:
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
    """Build `AdamW8bit` (compiled single-param step) or standard PyTorch `AdamW`."""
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


def set_optimizer_lr(optimizer: Any, new_lr: float) -> None:
    """Update `param_groups[i]['lr']` safely for both Tensor-LR (`AdamW8bit`) and float-LR (`AdamW`)."""
    import torch

    for group in optimizer.param_groups:
        lr_entry = group["lr"]
        if isinstance(lr_entry, torch.Tensor):
            lr_entry.fill_(float(new_lr))
        else:
            group["lr"] = float(new_lr)


def get_optimizer_lr(optimizer: Any) -> float:
    """Read scalar float LR from the first optimizer parameter group."""
    import torch

    lr_entry = optimizer.param_groups[0]["lr"]
    return float(lr_entry.item()) if isinstance(lr_entry, torch.Tensor) else float(lr_entry)


def build_omni_modal_model(
    *,
    parent_manifest: Path,
    donor_dir: Path,
    whisper_dir: Path,
    device: Any,
    long_context_chunking: bool = True,
) -> Any:
    """Instantiate `OmniModalModel` on `device` initialized from frozen donor encoders + base parents."""
    from src.omni_audio import OmniAudioBranch
    from src.omni_core import load_language_parent_engine
    from src.omni_model import OmniModalModel
    from src.omni_vision import OmniVisionBranch

    engine = load_language_parent_engine(
        manifest_path=parent_manifest,
        device=str(device),
        long_context_chunking=long_context_chunking,
    )
    vision = OmniVisionBranch().to(device=device)
    vision.load_parents(donor_dir=donor_dir, merger_manifest_path=parent_manifest)
    audio = OmniAudioBranch(whisper_dir=whisper_dir).to(device=device)
    return OmniModalModel(engine=engine, vision=vision, audio=audio).to(device=device)


def compute_phase12_loss(omni: Any, batch: dict[str, Any], device: Any) -> tuple[Any, int, int]:
    """Forward `OmniModalModel` and compute `sharded_tied_ce_loss` returning `(loss, count, correct)`."""
    from src.omni_core import CE_SHARD_ROWS, sharded_tied_ce_loss

    input_ids = batch["input_ids"].to(device=device, non_blocking=True)
    packed = batch["packed"]
    schedule = batch["schedule"]
    targets = batch["targets"].to(device=device, non_blocking=True)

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
    sup_hidden = hidden[schedule.loss_subindices]
    del hidden, vision_output, audio_output
    loss, correct = sharded_tied_ce_loss(
        sup_hidden,
        targets,
        omni.engine.core.lm_head.weight,
        shard_rows=CE_SHARD_ROWS,
    )
    return loss, int(targets.numel()), correct


def compute_supervised_replay_loss(omni: Any, batch: dict[str, Any], device: Any) -> Any:
    """Compute supervised SFT/CPT replay cross-entropy loss with sharded tied `lm_head`."""
    loss, _, _ = compute_phase12_loss(omni, batch, device)
    return loss


def sample_top_p(logits: Any, temperature: float, top_p: float) -> Any:
    """Sample `[B]` next-token IDs from `[B, V]` logits using temperature + nucleus `top_p`."""
    import torch
    import torch.nn.functional as F

    if temperature <= 1e-5:
        return logits.argmax(dim=-1)
    scaled = logits.float() / temperature
    probs = F.softmax(scaled, dim=-1)
    if top_p < 1.0:
        vocab_size = probs.shape[-1]
        if vocab_size > 2048:
            top_probs, top_idx = torch.topk(probs, k=2048, dim=-1, sorted=True)
            if bool((top_probs.sum(dim=-1) >= top_p).all()):
                sorted_probs, sorted_idx = top_probs, top_idx
            else:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        else:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_rel = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_idx.gather(-1, sampled_rel).squeeze(-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def resolve_chat_stop_ids(tokenizer: Any) -> tuple[set[int], int]:
    """Return `(stop_token_ids, im_end_token_id)` covering both `<|im_end|>` and `eos_token_id`."""
    im_end = "<|im_end|>"
    im_end_ids = tokenizer.encode(im_end, add_special_tokens=False)
    im_end_id = int(im_end_ids[0]) if im_end_ids else int(tokenizer.eos_token_id)
    stop_ids = {im_end_id}
    if getattr(tokenizer, "eos_token_id", None) is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    return stop_ids, im_end_id


def prune_old_checkpoints(ckpt_root: Path, keep_last: int = 2) -> None:
    """Retain only the most recent `keep_last` `step-XXXXXXXX` checkpoint directories."""
    from src.rlvr_training_state import parse_checkpoint_sort_key

    saved = sorted(
        (p for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("step-")),
        key=parse_checkpoint_sort_key,
    )
    if len(saved) > keep_last:
        for old_ckpt in saved[:-keep_last]:
            shutil.rmtree(old_ckpt, ignore_errors=True)


def export_filtered_parent_checkpoint(
    export_dir: Path,
    model: Any,
    *,
    step: int,
    phase: str,
    contract: dict[str, Any],
    exclude_prefixes: tuple[str, ...] = (),
) -> Path:
    """Atomically export standalone `model.safetensors` + `manifest.json` excluding frozen donor encoders."""
    import torch
    from safetensors.torch import save_file
    from src.omni_checkpoint import CHECKPOINT_SCHEMA

    export_dir = Path(export_dir)
    export_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = export_dir.parent / f".{export_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    tensors = {
        name: param.detach().to(device="cpu").contiguous()
        for name, param in model.named_parameters()
        if not name.startswith(exclude_prefixes)
    }
    if not tensors:
        raise ValueError(f"export_filtered_parent_checkpoint found zero parameters for {phase}")
    for name, ten in tensors.items():
        if ten.is_floating_point() and not bool(torch.isfinite(ten).all()):
            raise ValueError(f"non-finite parameter during parent export: {name}")

    save_file(tensors, str(tmp_dir / "model.safetensors"), metadata={"schema": CHECKPOINT_SCHEMA})
    manifest = {
        "schema": CHECKPOINT_SCHEMA,
        "phase": phase,
        "cursor": {"step": int(step)},
        "contract": contract,
        "model": {
            "file": "model.safetensors",
            "tensors": {
                name: {"shape": list(ten.shape), "dtype": str(ten.dtype)}
                for name, ten in tensors.items()
            },
        },
    }
    (tmp_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if export_dir.exists():
        shutil.rmtree(export_dir)
    os.replace(tmp_dir, export_dir)
    return export_dir


def build_phase12_parser(
    *,
    description: str | None,
    phase: int,
    default_lr: float,
    default_thinker_lr: float | None,
    include_mimi_dir: bool = False,
) -> argparse.ArgumentParser:
    """Build the shared CLI argument parser for Stage 1 and Stage 2A SFT trainers."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--phase",
        type=int,
        choices=(phase,),
        default=phase,
        help=f"Optional compatibility flag (must be {phase}).",
    )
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
    parser.add_argument("--max-image-dim", type=int, default=896)
    parser.add_argument("--max-video-dim", type=int, default=448)
    parser.add_argument("--long-context-chunking", action="store_true")
    parser.add_argument("--source-checkpoint-group", type=int, default=4)
    parser.add_argument("--sweep1-token-chunk", type=int, default=8192)
    parser.add_argument("--memory-scan-chunk", type=int, default=16384)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--init-from-checkpoint", type=Path, default=None)
    parser.add_argument("--parent-manifest", type=Path, default=DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=DEFAULT_WHISPER_DIR)
    if include_mimi_dir:
        parser.add_argument("--mimi-dir", type=Path, default=DEFAULT_MIMI_DIR)
    parser.add_argument("--max-updates", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=default_lr)
    parser.add_argument("--thinker-lr", type=float, default=default_thinker_lr)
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


def validate_phase12_args(
    args: argparse.Namespace,
    *,
    phase: int,
    parser: argparse.ArgumentParser | None = None,
) -> None:
    """Validate CLI arguments for Stage 1 (`phase=1`) and Stage 2A (`phase=2`)."""
    def fail(message: str) -> None:
        if parser is not None:
            parser.error(message)
        raise ValueError(message)

    if (args.unit is None) != (args.maximum is None):
        fail("--unit and --maximum must be provided together")
    if args.maximum is not None and args.maximum <= 0:
        fail("--maximum must be positive")
    if args.max_updates < 1 or args.lr <= 0.0:
        fail("--max-updates and --lr must be positive")
    if phase == 1:
        if args.thinker_lr is not None and args.thinker_lr < 0.0:
            fail("--thinker-lr must be non-negative")
    else:
        if args.thinker_lr is not None and args.thinker_lr <= 0.0:
            fail("Stage 2A requires positive --thinker-lr when provided")
    if args.weight_decay < 0.0 or args.grad_clip <= 0.0:
        fail("--weight-decay must be >= 0 and --grad-clip must be > 0")
    if args.val_interval < 1 or args.log_interval < 1:
        fail("--val-interval and --log-interval must be positive")
    if args.max_batch_tokens < 2 or args.max_image_dim < 32:
        fail("--max-batch-tokens must be >= 2 and --max-image-dim must be >= 32")
    if min(args.max_batch_images, args.max_batch_videos, args.max_batch_audios, args.max_batch_episodes) < 1:
        fail("batch modality and episode caps must be >= 1")
    if min(args.source_checkpoint_group, args.sweep1_token_chunk, args.memory_scan_chunk) < 1:
        fail("chunking parameters must be >= 1")
    if args.mode == "resume" and args.checkpoint_dir is None:
        fail("--mode resume requires --checkpoint-dir")
    if args.mode == "resume" and args.init_from_checkpoint is not None:
        fail("--init-from-checkpoint is only valid with --mode start")


def build_phase12_contract(args: argparse.Namespace, *, phase: int) -> dict[str, Any]:
    """Serialize Stage 1 / Stage 2A training hyperparameters into checkpoint metadata."""
    default_tlr = 0.0 if phase == 1 else float(args.lr)
    effective_thinker_lr = default_tlr if args.thinker_lr is None else float(args.thinker_lr)
    return {
        "schema": "omni-training-contract-v1",
        "phase": phase,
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
        "init_from_checkpoint": str(args.init_from_checkpoint) if args.init_from_checkpoint is not None else None,
        "long_context_chunking": bool(args.long_context_chunking),
        "source_checkpoint_group": int(args.source_checkpoint_group),
        "sweep1_token_chunk": int(args.sweep1_token_chunk),
        "memory_scan_chunk": int(args.memory_scan_chunk),
    }


def load_manifest_batches(manifest_path: Path | None) -> list[dict[str, Any]]:
    """Load a non-empty JSON list of batch descriptors."""
    if manifest_path is None:
        raise ValueError("training/validation requires a data manifest path")
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("manifest must be a non-empty JSON list of batch descriptors")
    return payload


def run_phase12_validation(
    omni: Any,
    dev_batches: Any,
    device: Any,
    max_val_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate `OmniModalModel` over `dev_batches` and return mean loss and accuracy."""
    import torch

    omni.eval()
    total_loss, total_items, total_correct = 0.0, 0, 0
    batches = dev_batches() if callable(dev_batches) else dev_batches
    with torch.no_grad():
        for b_idx, batch in enumerate(batches):
            if max_val_batches is not None and b_idx >= max_val_batches:
                break
            loss, count, correct = compute_phase12_loss(omni, batch, device)
            total_loss += float(loss.item()) * count
            total_items += count
            total_correct += int(correct)
    if total_items == 0:
        raise ValueError("dev validation produced zero scored items")
    return {"val_loss": total_loss / total_items, "val_acc": total_correct / total_items}


def run_phase12_training(args: argparse.Namespace, *, phase: int, stage_label: str) -> int:
    """Shared CUDA-native BF16 training loop for Stage 1 and Stage 2A."""
    contract = build_phase12_contract(args, phase=phase)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "contract": contract}, sort_keys=True))
        return 0

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from src.omni_checkpoint import load_omni_checkpoint, save_omni_checkpoint
    from src.omni_data import OmniShardDataset

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"{stage_label} training requires CUDA BF16; no CPU fallback")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda:0")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = args.output_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "progress.jsonl"

    omni = build_omni_modal_model(
        parent_manifest=args.parent_manifest,
        donor_dir=args.donor_dir,
        whisper_dir=args.whisper_dir,
        device=device,
        long_context_chunking=args.long_context_chunking,
    )
    if args.long_context_chunking:
        omni.engine.configure_long_context_chunking(
            True,
            source_checkpoint_group=args.source_checkpoint_group,
            sweep1_token_chunk=args.sweep1_token_chunk,
            memory_scan_chunk=args.memory_scan_chunk,
        )

    warmstarted_tensors = (
        load_warmstart_model_weights(args.init_from_checkpoint, omni)
        if args.init_from_checkpoint is not None
        else 0
    )
    param_groups, trainable_params = configure_phase_parameters(
        omni, None, phase, args.lr, args.thinker_lr
    )
    optimizer = build_optimizer(param_groups, args.optimizer, args.weight_decay)

    step = 0
    if args.mode == "resume":
        manifest = load_omni_checkpoint(args.checkpoint_dir, omni, optimizer)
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
            max_image_dim=args.max_image_dim,
            max_video_dim=args.max_video_dim,
            whisper_dir=args.whisper_dir,
            seed=args.seed + step,
        )
        if any(s["split"] == "dev" for s in train_dataset.manifest.get("shards", [])):
            dev_dataset = OmniShardDataset(
                args.data_dir,
                split="dev",
                max_batch_tokens=args.max_batch_tokens,
                max_batch_images=args.max_batch_images,
                max_batch_videos=args.max_batch_videos,
                max_batch_audios=args.max_batch_audios,
                max_batch_episodes=args.max_batch_episodes,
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
        phase=phase,
        mode=args.mode,
        max_updates=args.max_updates,
        warmstarted_tensors=warmstarted_tensors,
    )

    try:
        while step < args.max_updates:
            step_start = time.monotonic()
            batch = next(train_iter)
            omni.train()
            omni.vision.patch_embed.eval()
            omni.vision.pos_embed.eval()
            omni.vision.blocks.eval()
            omni.audio.encoder.eval()

            loss, token_count, _ = compute_phase12_loss(omni, batch, device)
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
                    phase=phase,
                    loss=float(loss.item()),
                    grad_norm=grad_norm,
                    lr=float(optimizer.param_groups[0]["lr"]),
                    tokens_per_s=token_count / elapsed,
                    step_seconds=elapsed,
                )

            if dev_batches and (step % args.val_interval == 0 or step == args.max_updates):
                val_metrics = run_phase12_validation(
                    omni, dev_batches, device, max_val_batches=args.max_val_batches
                )
                append_progress(log_path, event="validation", step=step, phase=phase, **val_metrics)

            if should_save_checkpoint(step, args.max_updates):
                ckpt_dir = ckpt_root / f"step-{step:08d}"
                save_omni_checkpoint(
                    ckpt_dir,
                    omni,
                    optimizer,
                    cursor={"step": step},
                    phase=f"phase-{phase}",
                    contract=contract,
                )
                prune_old_checkpoints(ckpt_root, keep_last=2)
                append_progress(
                    log_path,
                    event="checkpoint",
                    step=step,
                    phase=phase,
                    checkpoint_dir=str(ckpt_dir),
                )
    finally:
        if train_dataset is not None:
            train_dataset.close()
        if dev_dataset is not None:
            dev_dataset.close()

    return 0

"""Shared helpers for standalone Phase 3, Phase 4, and Phase 4B trainers.

Centralizes JSONL progress logging, warm-start parent weight loading, `AdamW8bit`/`AdamW`
optimizer construction + Tensor-safe LR updates, supervised replay loss, nucleus `top_p`
sampling, and atomic parent-checkpoint export without touching `tools/train_omni_modal.py`.
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_LOG_BYTES = 64 * 1024 * 1024
DEFAULT_PARENT_MANIFEST = Path("/data/turing-language-lab/omni-modal/parents/parent-manifest.json")
DEFAULT_DONOR_DIR = ROOT / "models/qwen3.5-0.8b-base"
DEFAULT_WHISPER_DIR = Path("/data/turing-language-lab/omni-modal/models/whisper-small")
DEFAULT_MIMI_DIR = Path("/data/turing-language-lab/omni-modal/models/mimi")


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
            if tuple(target.shape) != tuple(tensor.shape) or target.dtype != tensor.dtype:
                raise InvalidOmniCheckpoint(f"warm-start shape/dtype mismatch on {name}")
            target.copy_(tensor.to(device=target.device))
    return len(saved_tensors)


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


def compute_supervised_replay_loss(omni: Any, batch: dict[str, Any], device: Any) -> Any:
    """Compute supervised SFT/CPT replay cross-entropy loss with sharded tied `lm_head`."""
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
    loss, _ = sharded_tied_ce_loss(
        sup_hidden,
        targets,
        omni.engine.core.lm_head.weight,
        shard_rows=CE_SHARD_ROWS,
    )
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
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_rel = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_idx.gather(-1, sampled_rel).squeeze(-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def prune_old_checkpoints(ckpt_root: Path, keep_last: int = 2) -> None:
    """Retain only the most recent `keep_last` `step-XXXXXXXX` checkpoint directories."""
    saved = sorted(p for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("step-"))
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
    exclude_prefixes: tuple[str, ...],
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

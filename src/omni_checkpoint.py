# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Omni checkpoint save and restore."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
from typing import Any

from safetensors import SafetensorError
from safetensors.torch import load_file, save_file
import torch
from torch import nn

CHECKPOINT_SCHEMA = "omni-checkpoint-v1"


class InvalidOmniCheckpoint(ValueError):
    """Raised when an Omni checkpoint or its restore contract is invalid."""


def _encode_tree(value: Any, tensors: dict[str, torch.Tensor], prefix: str) -> Any:
    if isinstance(value, torch.Tensor):
        if type(value) is not torch.Tensor and hasattr(value, "__tensor_flatten__"):
            attrs, ctx = value.__tensor_flatten__()
            attr_entries = []
            for attr in attrs:
                sub = getattr(value, attr)
                sub_name = f"{prefix}.__attr__.{attr}"
                if sub_name in tensors:
                    raise ValueError("duplicate checkpoint tensor path")
                tensors[sub_name] = sub.detach().to(device="cpu").contiguous()
                attr_entries.append([attr, sub_name])
            return {
                "kind": "subclass_tensor",
                "class_path": f"{type(value).__module__}.{type(value).__qualname__}",
                "attrs": attr_entries,
                "signed": bool(ctx[0]) if isinstance(ctx, (list, tuple)) and len(ctx) >= 1 else None,
                "dtype": str(ctx[1]) if isinstance(ctx, (list, tuple)) and len(ctx) >= 2 else None,
            }
        name = prefix
        if name in tensors:
            raise ValueError("duplicate checkpoint tensor path")
        tensors[name] = value.detach().to(device="cpu").contiguous()
        return {"kind": "tensor", "name": name}
    if isinstance(value, dict):
        items = []
        for index, (key, child) in enumerate(value.items()):
            if type(key) not in (str, int):
                raise ValueError("optimizer mapping keys must be strings or integers")
            items.append([key, _encode_tree(child, tensors, f"{prefix}.{index}")])
        return {"kind": "dict", "items": items}
    if isinstance(value, tuple):
        return {
            "kind": "tuple",
            "items": [
                _encode_tree(child, tensors, f"{prefix}.{index}")
                for index, child in enumerate(value)
            ],
        }
    if isinstance(value, list):
        return {
            "kind": "list",
            "items": [
                _encode_tree(child, tensors, f"{prefix}.{index}")
                for index, child in enumerate(value)
            ],
        }
    if value is None or type(value) in (str, int, float, bool):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("checkpoint metadata must be finite")
        return {"kind": "value", "value": value}
    raise ValueError(f"unsupported checkpoint state value: {type(value).__name__}")


def _decode_tree(tree: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if not isinstance(tree, dict) or not isinstance(tree.get("kind"), str):
        raise InvalidOmniCheckpoint("invalid serialized state tree")
    kind = tree["kind"]
    if kind == "tensor":
        name = tree.get("name")
        if not isinstance(name, str) or name not in tensors:
            raise InvalidOmniCheckpoint("serialized state tensor is absent")
        return tensors[name]
    if kind == "subclass_tensor":
        class_path = tree.get("class_path")
        if class_path != "torchao.optim.subclass_8bit.OptimState8bit":
            raise InvalidOmniCheckpoint(f"unsupported tensor subclass: {class_path}")
        from torchao.optim.subclass_8bit import OptimState8bit

        attr_entries = tree.get("attrs")
        if not isinstance(attr_entries, list):
            raise InvalidOmniCheckpoint("invalid subclass tensor attributes")
        attr_map = {}
        for entry in attr_entries:
            if not isinstance(entry, list) or len(entry) != 2:
                raise InvalidOmniCheckpoint("invalid subclass tensor attribute entry")
            attr, sub_name = entry
            if not isinstance(attr, str) or not isinstance(sub_name, str) or sub_name not in tensors:
                raise InvalidOmniCheckpoint("serialized subclass tensor attribute is absent")
            attr_map[attr] = tensors[sub_name]
        dtype_name = tree.get("dtype")
        dtype_val = getattr(torch, dtype_name.removeprefix("torch.")) if isinstance(dtype_name, str) else torch.bfloat16
        return OptimState8bit(
            attr_map["codes"],
            attr_map["scale"],
            attr_map["qmap"],
            bool(tree.get("signed", True)),
            dtype_val,
        )
    if kind == "value":
        return tree.get("value")
    if kind in ("tuple", "list"):
        items = tree.get("items")
        if not isinstance(items, list):
            raise InvalidOmniCheckpoint("invalid serialized sequence")
        decoded = [_decode_tree(child, tensors) for child in items]
        return tuple(decoded) if kind == "tuple" else decoded
    if kind == "dict":
        items = tree.get("items")
        if not isinstance(items, list):
            raise InvalidOmniCheckpoint("invalid serialized mapping")
        result = {}
        for row in items:
            if not isinstance(row, list) or len(row) != 2 or type(row[0]) not in (str, int):
                raise InvalidOmniCheckpoint("invalid serialized mapping entry")
            if row[0] in result:
                raise InvalidOmniCheckpoint("duplicate serialized mapping key")
            result[row[0]] = _decode_tree(row[1], tensors)
        return result
    raise InvalidOmniCheckpoint("unsupported serialized state value")


def _json_safe(value: Any, label: str) -> None:
    try:
        json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be finite JSON data") from error


def _validate_contract(contract: dict[str, Any], cursor: dict[str, Any], phase: str) -> None:
    if not isinstance(contract, dict) or not contract:
        raise ValueError("checkpoint contract must be a non-empty mapping")
    if not isinstance(cursor, dict) or not cursor:
        raise ValueError("checkpoint cursor must be a non-empty mapping")
    if not isinstance(phase, str) or not phase:
        raise ValueError("checkpoint phase must be non-empty text")
    _json_safe(contract, "checkpoint contract")
    _json_safe(cursor, "checkpoint cursor")


def _require_cuda_model(model: nn.Module) -> dict[str, nn.Parameter]:
    parameters = dict(model.named_parameters())
    trainable = {
        name: parameter for name, parameter in parameters.items() if parameter.requires_grad
    }
    if not trainable:
        raise ValueError("checkpoint model has no trainable parameters")
    if any(parameter.device.type != "cuda" for parameter in trainable.values()):
        raise ValueError("trainable checkpoint parameters must remain on CUDA")
    return trainable


def save_omni_checkpoint(
    out_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cursor: dict[str, Any],
    phase: str,
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Atomically publish one immutable checkpoint directory on the same filesystem."""
    out_dir = Path(out_dir)
    _validate_contract(contract, cursor, phase)
    parameters = _require_cuda_model(model)
    if not torch.cuda.is_available():
        raise ValueError("Omni checkpointing requires CUDA; no CPU fallback")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        raise FileExistsError(f"checkpoint destination already exists: {out_dir}")

    temporary = Path(
        tempfile.mkdtemp(prefix=f".{out_dir.name}.", suffix=".tmp", dir=out_dir.parent)
    )
    try:
        model_tensors = {
            name: parameter.detach().to(device="cpu").contiguous()
            for name, parameter in parameters.items()
        }
        if any(
            tensor.is_floating_point() and not bool(torch.isfinite(tensor).all())
            for tensor in model_tensors.values()
        ):
            raise ValueError("refusing to checkpoint non-finite model state")
        model_path = temporary / "model.safetensors"
        save_file(model_tensors, str(model_path), metadata={"schema": CHECKPOINT_SCHEMA})

        training_tensors: dict[str, torch.Tensor] = {}
        optimizer_tree = _encode_tree(optimizer.state_dict(), training_tensors, "optimizer")
        cpu_rng_name = "rng.cpu"
        training_tensors[cpu_rng_name] = torch.get_rng_state().contiguous()
        cuda_rng_names = []
        for index, rng_state in enumerate(torch.cuda.get_rng_state_all()):
            name = f"rng.cuda.{index}"
            training_tensors[name] = rng_state.contiguous()
            cuda_rng_names.append(name)
        python_rng_tree = _encode_tree(random.getstate(), training_tensors, "rng.python")
        if any(
            tensor.is_floating_point() and not bool(torch.isfinite(tensor).all())
            for tensor in training_tensors.values()
        ):
            raise ValueError("refusing to checkpoint non-finite optimizer or RNG state")
        training_path = temporary / "training_state.safetensors"
        save_file(training_tensors, str(training_path), metadata={"schema": CHECKPOINT_SCHEMA})

        model_descriptors = {
            name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            for name, tensor in model_tensors.items()
        }
        training_descriptors = {
            name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            for name, tensor in training_tensors.items()
        }
        manifest = {
            "schema": CHECKPOINT_SCHEMA,
            "phase": phase,
            "cursor": cursor,
            "contract": contract,
            "model": {
                "file": model_path.name,
                "tensors": model_descriptors,
            },
            "training_state": {
                "file": training_path.name,
                "tensors": training_descriptors,
                "optimizer_tree": optimizer_tree,
                "python_rng_tree": python_rng_tree,
                "cpu_rng_tensor": cpu_rng_name,
                "cuda_rng_tensors": cuda_rng_names,
            },
        }
        manifest_path = temporary / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        with manifest_path.open("rb") as stream:
            os.fsync(stream.fileno())
        for artifact in (model_path, training_path):
            with artifact.open("rb") as stream:
                os.fsync(stream.fileno())
        directory_fd = os.open(temporary, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        os.rename(temporary, out_dir)
        parent_fd = os.open(out_dir.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
        return manifest
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def load_omni_checkpoint(
    checkpoint_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    expected_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify and restore model, optimizer, RNG streams and cursor metadata."""
    if not torch.cuda.is_available():
        raise ValueError("Omni checkpoint restore requires CUDA; no CPU fallback")
    if expected_contract is not None:
        _json_safe(expected_contract, "expected checkpoint contract")
    checkpoint_dir = Path(checkpoint_dir)
    try:
        manifest = json.loads((checkpoint_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise InvalidOmniCheckpoint("checkpoint manifest is unreadable") from error
    if not isinstance(manifest, dict) or manifest.get("schema") != CHECKPOINT_SCHEMA:
        raise InvalidOmniCheckpoint("unsupported Omni checkpoint schema")

    model_meta = manifest.get("model")
    train_meta = manifest.get("training_state")
    if not isinstance(model_meta, dict) or not isinstance(train_meta, dict):
        raise InvalidOmniCheckpoint("checkpoint artifact descriptors are missing")
    if model_meta.get("file") != "model.safetensors":
        raise InvalidOmniCheckpoint("model checkpoint filename differs")
    if train_meta.get("file") != "training_state.safetensors":
        raise InvalidOmniCheckpoint("training-state checkpoint filename differs")
    model_path = checkpoint_dir / model_meta["file"]
    training_path = checkpoint_dir / train_meta["file"]
    if not model_path.is_file():
        raise InvalidOmniCheckpoint("model checkpoint file is missing")
    if not training_path.is_file():
        raise InvalidOmniCheckpoint("training-state checkpoint file is missing")

    try:
        model_tensors = load_file(str(model_path), device="cpu")
    except (OSError, SafetensorError) as error:
        raise InvalidOmniCheckpoint("model checkpoint file is corrupted or unreadable") from error
    descriptors = model_meta.get("tensors")
    if not isinstance(descriptors, dict) or set(model_tensors) != set(descriptors):
        raise InvalidOmniCheckpoint("model tensor inventory differs")
    for name, tensor in model_tensors.items():
        descriptor = descriptors[name]
        if not isinstance(descriptor, dict) or (
            list(tensor.shape) != descriptor.get("shape")
            or str(tensor.dtype) != descriptor.get("dtype")
        ):
            raise InvalidOmniCheckpoint(f"model tensor shape/dtype differs: {name}")

    try:
        training_tensors = load_file(str(training_path), device="cpu")
    except (OSError, SafetensorError) as error:
        raise InvalidOmniCheckpoint("training-state checkpoint file is corrupted or unreadable") from error
    training_descriptors = train_meta.get("tensors")
    if not isinstance(training_descriptors, dict) or set(training_tensors) != set(
        training_descriptors
    ):
        raise InvalidOmniCheckpoint("training-state tensor inventory differs")
    for name, tensor in training_tensors.items():
        descriptor = training_descriptors[name]
        if not isinstance(descriptor, dict) or (
            list(tensor.shape) != descriptor.get("shape")
            or str(tensor.dtype) != descriptor.get("dtype")
        ):
            raise InvalidOmniCheckpoint(f"training-state tensor shape/dtype differs: {name}")
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise InvalidOmniCheckpoint(f"training-state tensor is non-finite: {name}")

    optimizer_state = _decode_tree(train_meta.get("optimizer_tree"), training_tensors)
    python_rng_state = _decode_tree(train_meta.get("python_rng_tree"), training_tensors)
    cpu_rng_name = train_meta.get("cpu_rng_tensor")
    cuda_rng_names = train_meta.get("cuda_rng_tensors")
    if not isinstance(cpu_rng_name, str) or cpu_rng_name not in training_tensors:
        raise InvalidOmniCheckpoint("CPU RNG state is missing")
    if not isinstance(cuda_rng_names, list) or any(
        not isinstance(name, str) or name not in training_tensors for name in cuda_rng_names
    ):
        raise InvalidOmniCheckpoint("CUDA RNG state is missing")
    if len(cuda_rng_names) != torch.cuda.device_count():
        raise InvalidOmniCheckpoint("CUDA RNG stream count differs")
    parameters = _require_cuda_model(model)
    if set(parameters) != set(model_tensors):
        raise InvalidOmniCheckpoint("trainable model parameter inventory differs")
    for name, parameter in parameters.items():
        tensor = model_tensors[name]
        if tuple(parameter.shape) != tuple(tensor.shape) or parameter.dtype != tensor.dtype:
            raise InvalidOmniCheckpoint(f"model parameter shape/dtype differs: {name}")
    if not isinstance(optimizer_state, dict) or not isinstance(python_rng_state, tuple):
        raise InvalidOmniCheckpoint("optimizer or RNG state is malformed")

    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(model_tensors[name].to(device=parameter.device))
    try:
        optimizer.load_state_dict(optimizer_state)
        torch.set_rng_state(training_tensors[cpu_rng_name])
        torch.cuda.set_rng_state_all([training_tensors[name] for name in cuda_rng_names])
        random.setstate(python_rng_state)
    except (ValueError, KeyError, TypeError, RuntimeError) as error:
        raise InvalidOmniCheckpoint("optimizer or RNG state could not be restored") from error
    return manifest

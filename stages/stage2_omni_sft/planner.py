# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Deterministic 1-epoch batch planner and bounded-LRU shard prefetcher for 760M MoE upcycling."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import queue
import random
import shutil
import sqlite3
import threading
import time
from typing import Any

ON_THE_FLY_KV_THRESHOLD = 131072


@dataclass(frozen=True)
class UpcycleStageSpec:
    name: str
    data_subdir: str
    max_batch_tokens: int
    seed: int
    warmup_steps: int
    base_lr_start: float
    base_lr_end: float
    ctrl_lr_start: float
    ctrl_lr_end: float
    moe_lr_start: float
    moe_lr_end: float
    moe_bias_lr: float
    ckpt_interval: int
    val_interval: int
    val_batches: int
    prefetch: int


STAGES: tuple[UpcycleStageSpec, ...] = (
    UpcycleStageSpec(
        name="stage1-u1-32k",
        data_subdir="phase-2b-32k",
        max_batch_tokens=32768,
        seed=20261208,
        warmup_steps=300,
        base_lr_start=4.0e-6,
        base_lr_end=2.5e-6,
        ctrl_lr_start=1.5e-5,
        ctrl_lr_end=8.0e-6,
        moe_lr_start=1.2e-4,
        moe_lr_end=5.0e-5,
        moe_bias_lr=1.0e-3,
        ckpt_interval=1500,
        val_interval=1500,
        val_batches=32,
        prefetch=3,
    ),
    UpcycleStageSpec(
        name="stage2-u2-64k",
        data_subdir="phase-2b-64k",
        max_batch_tokens=65536,
        seed=20262208,
        warmup_steps=0,
        base_lr_start=2.5e-6,
        base_lr_end=1.8e-6,
        ctrl_lr_start=8.0e-6,
        ctrl_lr_end=5.0e-6,
        moe_lr_start=5.0e-5,
        moe_lr_end=2.5e-5,
        moe_bias_lr=5.0e-4,
        ckpt_interval=1500,
        val_interval=1500,
        val_batches=32,
        prefetch=3,
    ),
    UpcycleStageSpec(
        name="stage3-u3-256k",
        data_subdir="phase-2b-256k",
        max_batch_tokens=262144,
        seed=20263208,
        warmup_steps=0,
        base_lr_start=1.8e-6,
        base_lr_end=1.0e-6,
        ctrl_lr_start=5.0e-6,
        ctrl_lr_end=2.5e-6,
        moe_lr_start=2.5e-5,
        moe_lr_end=1.0e-5,
        moe_bias_lr=2.0e-4,
        ckpt_interval=600,
        val_interval=600,
        val_batches=16,
        prefetch=2,
    ),
)


@dataclass(frozen=True)
class PlannedBatch:
    items: tuple[tuple[int, int, int, str], ...]
    total_tokens: int


def cosine_stage_lrs(stage: UpcycleStageSpec, step: int, total_steps: int) -> tuple[float, float, float]:
    """Compute `(base_lr, ctrl_lr, moe_lr)` at 1-indexed `step` in `1..total_steps`."""
    step = max(1, min(int(step), max(1, int(total_steps))))
    if stage.warmup_steps > 0 and step <= stage.warmup_steps:
        frac = step / stage.warmup_steps
        scale = 0.1 + 0.9 * frac
        return (
            stage.base_lr_start * scale,
            stage.ctrl_lr_start * scale,
            stage.moe_lr_start * scale,
        )
    denom = max(1, total_steps - stage.warmup_steps)
    progress = min(1.0, max(0.0, (step - stage.warmup_steps) / denom))
    cos_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return (
        stage.base_lr_end + (stage.base_lr_start - stage.base_lr_end) * cos_factor,
        stage.ctrl_lr_end + (stage.ctrl_lr_start - stage.ctrl_lr_end) * cos_factor,
        stage.moe_lr_end + (stage.moe_lr_start - stage.moe_lr_end) * cos_factor,
    )


def plan_deterministic_epoch(
    data_dir: Path,
    *,
    seed: int,
    max_batch_tokens: int,
    max_batch_episodes: int,
    max_batch_images: int,
    max_batch_videos: int,
    max_batch_audios: int,
) -> tuple[list[dict[str, Any]], list[PlannedBatch], dict[str, Any]]:
    """Single-pass SQLite scan + deterministic 1-epoch batch packing with 64K boundary flush."""
    started = time.monotonic()
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    shards = [s for s in manifest["shards"] if s["split"] == "train"]
    if not shards:
        raise ValueError(f"no train shards found in {data_dir}")

    db = sqlite3.connect(f"file:{data_dir / 'index.sqlite'}?mode=ro", uri=True)
    try:
        db.execute("PRAGMA cache_size = -16384")
        db.execute("PRAGMA mmap_size = 0")
        by_shard: dict[int, list[tuple[int, int, str]]] = {}
        for sid, off, ln, refs_s in db.execute("SELECT shard_id, offset, length, media_refs_json FROM episodes"):
            clean_refs = "" if (not refs_s or refs_s == "[]") else str(refs_s)
            by_shard.setdefault(int(sid), []).append((int(off), int(ln), clean_refs))
    finally:
        db.close()

    for items in by_shard.values():
        items.sort(key=lambda r: r[0])

    rng = random.Random(seed)
    shard_id_to_idx = {int(s["shard_id"]): idx for idx, s in enumerate(shards)}
    shard_order = list(shards)
    rng.shuffle(shard_order)

    batches: list[PlannedBatch] = []
    mm_max_tokens = min(max_batch_tokens, 32768)
    txt_max_tokens = min(max_batch_tokens, ON_THE_FLY_KV_THRESHOLD)
    mm_items: list[tuple[int, int, int, str]] = []
    mm_tokens = mm_images = mm_videos = mm_audios = mm_episodes = 0
    txt_items: list[tuple[int, int, int, str]] = []
    txt_tokens = txt_episodes = 0
    total_episodes = total_tokens = over_64k_batches = max_planned_tokens = 0

    def _emit_batch(items: list[tuple[int, int, int, str]], n_toks: int) -> None:
        nonlocal over_64k_batches, max_planned_tokens
        batches.append(PlannedBatch(items=tuple(items), total_tokens=n_toks))
        if n_toks > ON_THE_FLY_KV_THRESHOLD:
            over_64k_batches += 1
        if n_toks > max_planned_tokens:
            max_planned_tokens = n_toks

    for shard in shard_order:
        sid = int(shard["shard_id"])
        s_idx = shard_id_to_idx[sid]
        rows = list(by_shard.get(sid, ()))
        rng.shuffle(rows)
        for off, ln, refs_s in rows:
            if ln > max_batch_tokens:
                raise ValueError(f"episode length {ln} in {data_dir} exceeds max_batch_tokens={max_batch_tokens}")
            if refs_s:
                parsed = json.loads(refs_s)
                n_img = sum(1 for r in parsed if r.get("type") == "image")
                n_vid = sum(1 for r in parsed if r.get("type") == "video")
                n_aud = sum(1 for r in parsed if r.get("type") == "audio")
            else:
                n_img = n_vid = n_aud = 0

            is_mm = (n_img + n_vid + n_aud) > 0
            if is_mm:
                eff_mm_cap = max(mm_max_tokens, ln)
                if mm_items and (
                    mm_tokens + ln > eff_mm_cap
                    or mm_images + n_img > max_batch_images
                    or mm_videos + n_vid > max_batch_videos
                    or mm_audios + n_aud > max_batch_audios
                    or mm_episodes + 1 > max_batch_episodes
                ):
                    _emit_batch(mm_items, mm_tokens)
                    mm_items = []
                    mm_tokens = mm_images = mm_videos = mm_audios = mm_episodes = 0
                mm_items.append((s_idx, off, ln, refs_s))
                mm_tokens += ln
                mm_images += n_img
                mm_videos += n_vid
                mm_audios += n_aud
                mm_episodes += 1
            else:
                eff_txt_cap = max(txt_max_tokens, ln)
                if txt_items and (
                    txt_tokens + ln > eff_txt_cap
                    or txt_episodes + 1 > max_batch_episodes
                ):
                    _emit_batch(txt_items, txt_tokens)
                    txt_items = []
                    txt_tokens = txt_episodes = 0
                txt_items.append((s_idx, off, ln, refs_s))
                txt_tokens += ln
                txt_episodes += 1

            total_episodes += 1
            total_tokens += ln

    if mm_items:
        _emit_batch(mm_items, mm_tokens)
    if txt_items:
        _emit_batch(txt_items, txt_tokens)

    del by_shard
    stats = {
        "train_shards": len(shards),
        "total_episodes": total_episodes,
        "total_input_tokens": total_tokens,
        "planned_batches": len(batches),
        "over_64k_batches": over_64k_batches,
        "max_batch_input_tokens": max_planned_tokens,
        "plan_seconds": round(time.monotonic() - started, 3),
    }
    return shards, batches, stats


def iter_planned_batches(
    data_dir: Path,
    shards: list[dict[str, Any]],
    plan_slice: list[PlannedBatch],
    device: Any,
    *,
    whisper_dir: Path,
    max_image_dim: int,
    max_video_dim: int,
    prefetch: int,
    decode_workers: int,
):
    """Stream pre-planned batches in exact deterministic order with bounded 2-shard LRU cache."""
    import pyarrow as pa
    from safetensors.torch import load_file
    import torch
    from src.omni_data import (
        MediaResolver,
        _collate_episodes_cpu,
        _move_batch_to_device,
        load_whisper_mel_filters,
    )

    pin_memory = device.type == "cuda"
    mel_filters = (
        load_whisper_mel_filters(whisper_dir)
        if whisper_dir is not None and (Path(whisper_dir) / "preprocessor_config.json").is_file()
        else None
    )
    hann_window = torch.hann_window(400)
    q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=max(1, int(prefetch)))
    q_empty = queue.Empty
    q_full = queue.Full
    stop_event = threading.Event()

    def _put(item: tuple[str, Any]) -> bool:
        while not stop_event.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except q_full:
                continue
        return False

    def _producer() -> None:
        media = MediaResolver()
        shard_cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        try:
            with ThreadPoolExecutor(max_workers=max(1, decode_workers)) as executor:
                for idx, planned in enumerate(plan_slice, start=1):
                    if stop_event.is_set():
                        break
                    ep_batch: list[tuple[Any, ...]] = []
                    for s_idx, off, ln, refs_s in planned.items:
                        tensors = shard_cache.get(s_idx)
                        if tensors is None:
                            shard_path = data_dir / shards[s_idx]["filename"]
                            tensors = load_file(str(shard_path))
                            shard_cache[s_idx] = tensors
                            while len(shard_cache) > 4:
                                shard_cache.popitem(last=False)
                        else:
                            shard_cache.move_to_end(s_idx)
                        raw_ids = tensors["input_ids"]
                        raw_mask = tensors["target_mask"]
                        refs = json.loads(refs_s) if refs_s else []
                        ep_batch.append(
                            (
                                raw_ids[off : off + ln].clone(),
                                raw_mask[off : off + ln].clone(),
                                ln,
                                refs,
                                None,
                            )
                        )
                    cpu_batch = _collate_episodes_cpu(
                        ep_batch,
                        media,
                        max_image_dim=max_image_dim,
                        max_video_dim=max_video_dim,
                        mel_filters=mel_filters,
                        hann_window=hann_window,
                        decode_executor=executor if decode_workers > 1 else None,
                        pin_memory=pin_memory,
                    )
                    del ep_batch
                    if cpu_batch is None:
                        raise RuntimeError(f"planned batch {idx} produced empty collate output in {data_dir}")
                    if idx % 64 == 0:
                        pa.default_memory_pool().release_unused()
                        gc.collect()
                    if not _put(("batch", cpu_batch)):
                        break
        except BaseException as exc:
            _put(("err", exc))
        finally:
            shard_cache.clear()
            media.close()
            pa.default_memory_pool().release_unused()
            _put(("done", None))

    thread = threading.Thread(target=_producer, name="omni-moe-planned-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            kind, payload = q.get()
            if kind == "done":
                break
            if kind == "err":
                raise payload
            yield _move_batch_to_device(payload, device)
    finally:
        stop_event.set()
        while True:
            try:
                q.get_nowait()
            except q_empty:
                break
        thread.join(timeout=10.0)


def prune_stage_checkpoints(ckpt_root: Path, *, keep: int, pinned_steps: set[int]) -> list[str]:
    """Keep the newest `keep` checkpoints plus any `pinned_steps`, deleting older rolling ones."""
    if not ckpt_root.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for child in ckpt_root.iterdir():
        if not child.is_dir() or not child.name.startswith("step-"):
            continue
        manifest_path = child / "manifest.json"
        if manifest_path.is_file() and (child / "model.safetensors").is_file():
            step = int(json.loads(manifest_path.read_text(encoding="utf-8"))["cursor"]["step"])
            found.append((step, child))
    found.sort(key=lambda item: item[0])
    protected = {path for _, path in found[-max(1, keep) :]}
    for step, path in found:
        if step in pinned_steps:
            protected.add(path)
    removed: list[str] = []
    for _, path in found:
        if path not in protected:
            shutil.rmtree(path)
            removed.append(str(path))
    return removed

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Real packed-shard dataloader and media decoder for Omni-Modal training."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gc
import io
import json
import os
from pathlib import Path
import queue
import random
import sqlite3
import threading
from typing import Any

import av
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.torch import load_file
import torch

from src.omni_core import build_packed_metadata, build_sweep2_schedule
from src.omni_talker import RVQ_BOOKS, RVQ_VOCAB
from src.omni_vision import AUDIO_PAD_ID, IMAGE_PAD_ID, VIDEO_PAD_ID

GROUNDED_EPOCH_DIR = Path("/data/turing-language-lab/visual-sft/grounded-epoch")
OMNI_SOURCES_DIR = Path("/data/turing-language-lab/omni-modal/sources")
WHISPER_DIR = Path("/data/turing-language-lab/omni-modal/models/whisper-small")

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
VISION_ANCHORS = 16
VIDEO_ANCHORS = 32
AUDIO_ANCHORS = 24
VIDEO_FRAMES = 4
WHISPER_SAMPLE_RATE = 16000
WHISPER_MAX_SAMPLES = WHISPER_SAMPLE_RATE * 30


def _resize_to_multiple_32(width: int, height: int, max_dim: int = 896) -> tuple[int, int]:
    """Scale (width, height) into multiples of 32 within [32, max_dim]."""
    scale = min(1.0, float(max_dim) / max(width, height, 1))
    out_w = min(max_dim, max(32, int(round(width * scale / 32.0)) * 32))
    out_h = min(max_dim, max(32, int(round(height * scale / 32.0)) * 32))
    return out_w, out_h


def decode_image_bytes(raw: bytes, device: torch.device, max_dim: int = 896) -> torch.Tensor:
    """Decode JPEG/PNG bytes to a normalized [3, 2, H, W] BF16 tensor on `device`."""
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        out_w, out_h = _resize_to_multiple_32(rgb.width, rgb.height, max_dim=max_dim)
        if (rgb.width, rgb.height) != (out_w, out_h):
            rgb = rgb.resize((out_w, out_h), Image.Resampling.BICUBIC)
        raw_bytes = rgb.tobytes()

    hwc = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).reshape(out_h, out_w, 3)
    chw = hwc.permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255.0
    mean = torch.tensor(CLIP_MEAN, dtype=torch.float32, device=device)[:, None, None]
    std = torch.tensor(CLIP_STD, dtype=torch.float32, device=device)[:, None, None]
    normed = ((chw - mean) / std).to(dtype=torch.bfloat16)
    return normed.unsqueeze(1).expand(3, 2, out_h, out_w).contiguous()


def decode_video_file(
    video_path: str | Path,
    device: torch.device,
    num_frames: int = VIDEO_FRAMES,
    max_dim: int = 448,
) -> torch.Tensor:
    """Sample `num_frames` RGB frames from `video_path` into a [3, F, H, W] BF16 tensor."""
    frames_rgb: list[Image.Image] = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        if stream.duration and stream.time_base and float(stream.duration * stream.time_base) > 1.0:
            dur = float(stream.duration * stream.time_base)
            for target_sec in np.linspace(0.05 * dur, 0.90 * dur, num_frames):
                pts = int(target_sec / float(stream.time_base))
                container.seek(pts, stream=stream, backward=True, any_frame=False)
                for frame in container.decode(stream):
                    frames_rgb.append(frame.to_image())
                    break
        if len(frames_rgb) < num_frames:
            frames_rgb.clear()
            container.seek(0)
            all_imgs: list[Image.Image] = []
            for frame in container.decode(stream):
                all_imgs.append(frame.to_image())
                if len(all_imgs) >= 240:
                    break
            if all_imgs:
                indices = np.linspace(0, len(all_imgs) - 1, num_frames, dtype=int)
                frames_rgb = [all_imgs[int(i)] for i in indices]

    if not frames_rgb:
        raise ValueError(f"decoded zero video frames from {video_path}")
    while len(frames_rgb) < num_frames:
        frames_rgb.append(frames_rgb[-1])
    frames_rgb = frames_rgb[:num_frames]

    out_w, out_h = _resize_to_multiple_32(
        frames_rgb[0].width, frames_rgb[0].height, max_dim=max_dim
    )
    frame_tensors: list[torch.Tensor] = []
    for img in frames_rgb:
        rgb = img.convert("RGB")
        if (rgb.width, rgb.height) != (out_w, out_h):
            rgb = rgb.resize((out_w, out_h), Image.Resampling.BICUBIC)
        hwc = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8).reshape(
            out_h, out_w, 3
        )
        frame_tensors.append(hwc.permute(2, 0, 1))

    c_f_h_w = torch.stack(frame_tensors, dim=1).to(device=device, dtype=torch.float32) / 255.0
    mean = torch.tensor(CLIP_MEAN, dtype=torch.float32, device=device)[:, None, None, None]
    std = torch.tensor(CLIP_STD, dtype=torch.float32, device=device)[:, None, None, None]
    return ((c_f_h_w - mean) / std).to(dtype=torch.bfloat16).contiguous()


def load_whisper_mel_filters(whisper_dir: Path = WHISPER_DIR) -> torch.Tensor:
    cfg_path = Path(whisper_dir) / "preprocessor_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    mel_filters = torch.tensor(cfg["mel_filters"], dtype=torch.float32)
    if mel_filters.shape == (201, 80):
        mel_filters = mel_filters.T.contiguous()
    return mel_filters


def decode_audio_bytes_to_mel(
    raw: bytes,
    mel_filters: torch.Tensor,
    hann_window: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Decode WAV/FLAC/MP3 bytes to 16 kHz mono and compute [80, 3000] BF16 Whisper log-mel."""
    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(raw)) as container:
        resampler = av.audio.resampler.AudioResampler(
            format="fltp", layout="mono", rate=WHISPER_SAMPLE_RATE
        )
        total_samples = 0
        for frame in container.decode(audio=0):
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray()[0]
                chunks.append(arr)
                total_samples += arr.shape[0]
            if total_samples >= WHISPER_MAX_SAMPLES:
                break
        if total_samples < WHISPER_MAX_SAMPLES:
            for out_frame in resampler.resample(None):
                arr = out_frame.to_ndarray()[0]
                chunks.append(arr)
                total_samples += arr.shape[0]

    wav = np.concatenate(chunks) if chunks else np.zeros(1600, dtype=np.float32)
    valid_samples = min(max(int(wav.shape[0]), 160), WHISPER_MAX_SAMPLES)
    valid_frames_100hz = (valid_samples + 159) // 160
    valid_frames_50hz = max(1, min(1500, (valid_frames_100hz + 1) // 2))

    padded = np.zeros(WHISPER_MAX_SAMPLES, dtype=np.float32)
    padded[: min(int(wav.shape[0]), WHISPER_MAX_SAMPLES)] = wav[:WHISPER_MAX_SAMPLES]
    waveform = torch.from_numpy(padded)
    stft = torch.stft(waveform, n_fft=400, hop_length=160, window=hann_window, return_complex=True)
    magnitudes = stft[..., :-1].abs().square()
    mel_spec = mel_filters @ magnitudes
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = ((log_spec + 4.0) / 4.0).to(dtype=torch.bfloat16).contiguous()
    return log_spec, valid_frames_50hz


class MediaResolver:
    """Resolve `media_refs` from grounded-epoch assets or parquet files with bounded caching."""

    def __init__(
        self,
        grounded_dir: Path = GROUNDED_EPOCH_DIR,
        sources_dir: Path = OMNI_SOURCES_DIR,
        parquet_cache_size: int = 2,
    ) -> None:
        self.grounded_dir = Path(grounded_dir)
        self.sources_dir = Path(sources_dir)
        self._grounded_db: sqlite3.Connection | None = None
        self._grounded_fd: int | None = None
        self._parquet_cache: OrderedDict[Path, pq.ParquetFile] = OrderedDict()
        self._parquet_cache_size = max(1, int(parquet_cache_size))
        self._row_cache: OrderedDict[tuple[Path, int], list[dict[str, Any]]] = OrderedDict()
        self._audio_cache: OrderedDict[tuple[Path, str, int], bytes] = OrderedDict()
        self._lock = threading.Lock()

    def close(self) -> None:
        if self._grounded_db is not None:
            self._grounded_db.close()
            self._grounded_db = None
        if self._grounded_fd is not None:
            os.close(self._grounded_fd)
            self._grounded_fd = None
        for pf in self._parquet_cache.values():
            pf.close()
        self._parquet_cache.clear()
        self._row_cache.clear()
        self._audio_cache.clear()

    def _ensure_grounded(self) -> tuple[sqlite3.Connection, int]:
        if self._grounded_db is None:
            db_path = self.grounded_dir / "epoch.sqlite"
            pack_path = self.grounded_dir / "images.pack"
            self._grounded_db = sqlite3.connect(
                f"file:{db_path}?mode=ro",
                uri=True,
                check_same_thread=False,
            )
            self._grounded_db.execute("PRAGMA cache_size = -16384")
            self._grounded_db.execute("PRAGMA mmap_size = 0")
            self._grounded_fd = os.open(pack_path, os.O_RDONLY)
        assert self._grounded_fd is not None
        return self._grounded_db, self._grounded_fd

    def _resolve_parquet_path(self, ref: dict[str, Any]) -> Path:
        source_path = ref.get("source_path")
        if source_path and Path(source_path).exists():
            return Path(source_path)
        source_id = ref.get("source_id", "")
        source_file = ref.get("source_file", "")
        candidate = self.sources_dir / source_id / source_file
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"cannot locate parquet media source for ref: {ref}")

    def _get_parquet(self, path: Path) -> pq.ParquetFile:
        pf = self._parquet_cache.get(path)
        if pf is None:
            pf = pq.ParquetFile(path, pre_buffer=False, memory_map=False)
            self._parquet_cache[path] = pf
            while len(self._parquet_cache) > self._parquet_cache_size:
                _, oldest = self._parquet_cache.popitem(last=False)
                oldest.close()
        else:
            self._parquet_cache.move_to_end(path)
        return pf

    def _read_parquet_images(self, path: Path, row_idx: int) -> list[dict[str, Any]]:
        key = (path, row_idx)
        cached = self._row_cache.get(key)
        if cached is not None:
            self._row_cache.move_to_end(key)
            return cached

        pf = self._get_parquet(path)

        # Locate the exact row group containing row_idx
        offset = 0
        rg_idx = -1
        for i in range(pf.num_row_groups):
            rg_rows = pf.metadata.row_group(i).num_rows
            if offset + rg_rows > row_idx:
                rg_idx = i
                break
            offset += rg_rows
        if rg_idx < 0:
            raise IndexError(f"row {row_idx} out of range for {path}")

        table = pf.read_row_group(rg_idx, columns=["images"], use_threads=False)
        images = table.column("images")[row_idx - offset].as_py() or []
        del table
        self._row_cache[key] = images
        while len(self._row_cache) > 16:
            self._row_cache.popitem(last=False)
        return images

    def _read_parquet_audio_bytes(self, path: Path, column: str, row_idx: int) -> bytes:
        key = (path, column, row_idx)
        cached = self._audio_cache.get(key)
        if cached is not None:
            self._audio_cache.move_to_end(key)
            return cached

        pf = self._get_parquet(path)
        offset = 0
        rg_idx = -1
        for i in range(pf.num_row_groups):
            rg_rows = pf.metadata.row_group(i).num_rows
            if offset + rg_rows > row_idx:
                rg_idx = i
                break
            offset += rg_rows
        if rg_idx < 0:
            raise IndexError(f"row {row_idx} out of range for {path}")

        table = pf.read_row_group(rg_idx, columns=[column], use_threads=False)
        val = table.column(column)[row_idx - offset].as_py()
        del table
        raw = val.get("bytes") if isinstance(val, dict) else val
        if not raw:
            raise ValueError(f"parquet audio bytes missing for {path} row {row_idx}")
        out = bytes(raw)
        self._audio_cache[key] = out
        while len(self._audio_cache) > 16:
            self._audio_cache.popitem(last=False)
        return out

    def fetch_image_bytes(self, ref: dict[str, Any]) -> bytes:
        with self._lock:
            if "image_path" in ref and Path(ref["image_path"]).is_file():
                return Path(ref["image_path"]).read_bytes()

            kind = ref.get("kind")
            if kind == "grounded-epoch" or "asset_id" in ref:
                db, fd = self._ensure_grounded()
                row = db.execute(
                    "SELECT pos, size FROM assets WHERE id=?", (int(ref["asset_id"]),)
                ).fetchone()
                if row is None:
                    raise KeyError(f"missing grounded-epoch asset_id {ref['asset_id']}")
                pos, size = int(row[0]), int(row[1])
                return os.pread(fd, size, pos)

            if kind == "parquet_column" or ("column" in ref and "row" in ref):
                path = self._resolve_parquet_path(ref)
                return self._read_parquet_audio_bytes(path, str(ref["column"]), int(ref["row"]))

            if kind == "parquet" or ("source_file" in ref and "row" in ref):
                path = self._resolve_parquet_path(ref)
                images = self._read_parquet_images(path, int(ref["row"]))
                idx = int(ref.get("index", 0))
                item = images[idx]
                raw = item.get("bytes") if isinstance(item, dict) else None
                if not raw:
                    raise ValueError(f"parquet image bytes missing for {ref}")
                return bytes(raw)

            raise ValueError(f"unsupported image media ref: {ref}")

    def fetch_audio_bytes(self, ref: dict[str, Any]) -> bytes:
        with self._lock:
            if "audio_path" in ref and Path(ref["audio_path"]).is_file():
                return Path(ref["audio_path"]).read_bytes()
            path = self._resolve_parquet_path(ref)
            col = str(ref.get("column") or "audio")
            return self._read_parquet_audio_bytes(path, col, int(ref["row"]))


def _extract_episode_targets(
    flat_ids: torch.Tensor,
    flat_mask: torch.Tensor,
    cu_seqlens: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift causal targets by +1 within each episode: position t predicts token t+1.

    In `prepare_omni_dataset.py`, `target_mask[p]` is True for assistant tokens (starting
    from the first assistant content token up to `<|im_end|>`). Position `p - 1` predicts
    token `p`, so active predictor positions are `pred_mask[p - 1] = target_mask[p]`.
    """
    n = flat_ids.numel()
    pred_mask = torch.zeros(n, dtype=torch.bool)
    target_ids: list[torch.Tensor] = []
    for start, end in zip(cu_seqlens, cu_seqlens[1:]):
        if end - start < 2:
            continue
        ep_mask = flat_mask[start + 1 : end]
        pred_mask[start : end - 1] = ep_mask
        if bool(ep_mask.any()):
            target_ids.append(flat_ids[start + 1 : end][ep_mask])
    targets = torch.cat(target_ids) if target_ids else torch.empty(0, dtype=torch.long)
    return pred_mask, targets


def align_frames_to_active_indices(
    active_indices: torch.Tensor,
    pred_mask: torch.Tensor,
    cu_seqlens: list[int],
    frame_lengths: list[int],
) -> torch.Tensor:
    """Map each episode's `F` acoustic frames monotonically onto its active predictor indices in `hidden` (`[M, 1024]`)."""
    if len(frame_lengths) != len(cu_seqlens) - 1:
        raise ValueError("frame_lengths count must match packed episode count")
    active_cpu = active_indices.detach().to(device="cpu", dtype=torch.long)
    pred_cpu = pred_mask.detach().to(device="cpu", dtype=torch.bool)
    align_parts: list[torch.Tensor] = []
    for ep_idx, f_len in enumerate(frame_lengths):
        if f_len < 1:
            raise ValueError("each Phase 3 episode requires at least one RVQ frame")
        ep_start, ep_end = cu_seqlens[ep_idx], cu_seqlens[ep_idx + 1]
        rel_pred = torch.nonzero(pred_cpu[ep_start:ep_end], as_tuple=False).flatten()
        if rel_pred.numel() == 0:
            raise ValueError("Phase 3 episode has zero active assistant predictor positions")
        abs_pred = ep_start + rel_pred
        m_positions = torch.searchsorted(active_cpu, abs_pred)
        t_sup = int(m_positions.numel())
        frame_idx = (torch.arange(f_len, dtype=torch.long) * t_sup) // f_len
        align_parts.append(m_positions[frame_idx])
    return (
        torch.cat(align_parts, dim=0).to(device=active_indices.device, dtype=torch.long)
        if align_parts
        else torch.empty(0, dtype=torch.long, device=active_indices.device)
    )


def _collate_episodes_cpu(
    episode_items: list[tuple[Any, ...]],
    media: MediaResolver,
    max_image_dim: int = 896,
    max_video_dim: int = 448,
    mel_filters: torch.Tensor | None = None,
    hann_window: torch.Tensor | None = None,
    decode_executor: ThreadPoolExecutor | None = None,
    pin_memory: bool = False,
) -> dict[str, Any] | None:
    """Collate episode slices into CPU tensors, decoding image/video/audio in parallel."""
    ep_ids_list: list[torch.Tensor] = []
    ep_masks_list: list[torch.Tensor] = []
    lengths: list[int] = []
    rvq_list: list[torch.Tensor] = []
    cpu_device = torch.device("cpu")
    staged_episodes: list[
        tuple[
            torch.Tensor,
            torch.Tensor,
            int,
            list[tuple[str, int, Any]],
            list[tuple[int, bytes]],
            torch.Tensor | None,
        ]
    ] = []

    for raw_item in episode_items:
        if len(raw_item) == 5:
            ep_ids, ep_mask, length, refs, ep_rvq = raw_item
        else:
            ep_ids, ep_mask, length, refs = raw_item
            ep_rvq = None
        try:
            vis_specs: list[tuple[str, int, Any]] = []
            aud_specs: list[tuple[int, bytes]] = []
            img_refs = [r for r in refs if r.get("type") == "image"]
            vid_refs = [r for r in refs if r.get("type") == "video"]
            aud_refs = [r for r in refs if r.get("type") == "audio"]

            if img_refs:
                img_pads = torch.nonzero(ep_ids == IMAGE_PAD_ID, as_tuple=False).flatten()
                if img_pads.numel() != len(img_refs) * VISION_ANCHORS:
                    continue
                for img_idx, ref in enumerate(img_refs):
                    first_vis = int(img_pads[img_idx * VISION_ANCHORS].item())
                    vis_specs.append(("image", first_vis, media.fetch_image_bytes(ref)))

            if vid_refs:
                vid_pads = torch.nonzero(ep_ids == VIDEO_PAD_ID, as_tuple=False).flatten()
                if vid_pads.numel() != len(vid_refs) * VIDEO_ANCHORS:
                    continue
                for vid_idx, ref in enumerate(vid_refs):
                    first_vis = int(vid_pads[vid_idx * VIDEO_ANCHORS].item())
                    vpath = ref.get("video_path")
                    if not vpath or not Path(vpath).is_file():
                        raise FileNotFoundError(f"missing video file: {vpath}")
                    vis_specs.append(("video", first_vis, vpath))

            if aud_refs:
                aud_pads = torch.nonzero(ep_ids == AUDIO_PAD_ID, as_tuple=False).flatten()
                if aud_pads.numel() != len(aud_refs) * AUDIO_ANCHORS:
                    continue
                for aud_idx, ref in enumerate(aud_refs):
                    first_vis = int(aud_pads[aud_idx * AUDIO_ANCHORS].item())
                    aud_specs.append((first_vis, media.fetch_audio_bytes(ref)))

            if ep_rvq is not None:
                if (
                    ep_rvq.ndim != 2
                    or ep_rvq.shape[0] < 1
                    or ep_rvq.shape[1] != RVQ_BOOKS
                    or not bool((ep_mask[1:]).any())
                ):
                    continue

            staged_episodes.append((ep_ids, ep_mask, int(length), vis_specs, aud_specs, ep_rvq))
        except Exception:
            continue

    if not staged_episodes:
        return None

    def _decode_one_episode(
        item: tuple[
            torch.Tensor,
            torch.Tensor,
            int,
            list[tuple[str, int, Any]],
            list[tuple[int, bytes]],
            torch.Tensor | None,
        ]
    ):
        ep_ids, ep_mask, length, vis_specs, aud_specs, ep_rvq = item
        try:
            vis_out: list[tuple[int, torch.Tensor]] = []
            for kind, first_vis, payload in vis_specs:
                if kind == "image":
                    vis_out.append(
                        (first_vis, decode_image_bytes(payload, device=cpu_device, max_dim=max_image_dim))
                    )
                else:
                    vis_out.append(
                        (first_vis, decode_video_file(payload, device=cpu_device, max_dim=max_video_dim))
                    )
            aud_out: list[tuple[int, torch.Tensor, int]] = []
            for first_vis, raw_aud in aud_specs:
                if mel_filters is None or hann_window is None:
                    raise RuntimeError("audio episodes require Whisper mel filterbank")
                mel, v50 = decode_audio_bytes_to_mel(raw_aud, mel_filters, hann_window)
                aud_out.append((first_vis, mel, v50))
            return (ep_ids, ep_mask, length, vis_out, aud_out, ep_rvq)
        except Exception:
            return None

    if decode_executor is not None and len(staged_episodes) > 1:
        decoded_eps = list(decode_executor.map(_decode_one_episode, staged_episodes))
    else:
        decoded_eps = [_decode_one_episode(item) for item in staged_episodes]

    vision_tensors: list[torch.Tensor] = []
    vision_ep_ids: list[int] = []
    vision_first_visible: list[int] = []
    audio_mel_list: list[torch.Tensor] = []
    audio_valid_frames: list[int] = []
    audio_ep_ids: list[int] = []
    audio_first_visible: list[int] = []

    for res in decoded_eps:
        if res is None:
            continue
        ep_ids, ep_mask, length, vis_out, aud_out, ep_rvq = res
        ep_idx = len(ep_ids_list)
        ep_ids_list.append(ep_ids)
        ep_masks_list.append(ep_mask)
        lengths.append(length)
        if ep_rvq is not None:
            rvq_list.append(ep_rvq.to(dtype=torch.long))
        for first_vis, v_tensor in vis_out:
            vision_tensors.append(v_tensor.pin_memory() if pin_memory else v_tensor)
            vision_ep_ids.append(ep_idx)
            vision_first_visible.append(first_vis)
        for first_vis, mel, v50 in aud_out:
            audio_mel_list.append(mel)
            audio_valid_frames.append(int(v50))
            audio_ep_ids.append(ep_idx)
            audio_first_visible.append(first_vis)

    if not ep_ids_list:
        return None

    audio_mel: torch.Tensor | None = None
    if audio_mel_list:
        stacked = torch.stack(audio_mel_list, dim=0)
        audio_mel = stacked.pin_memory() if pin_memory else stacked

    flat_ids = torch.cat(ep_ids_list).to(dtype=torch.long)
    flat_mask = torch.cat(ep_masks_list)
    cu = [0]
    for l in lengths:
        cu.append(cu[-1] + l)
    pred_mask, targets = _extract_episode_targets(flat_ids, flat_mask, cu)
    if targets.numel() == 0:
        return None

    if pin_memory:
        flat_ids = flat_ids.pin_memory()
        pred_mask = pred_mask.pin_memory()
        targets = targets.pin_memory()

    out: dict[str, Any] = {
        "flat_ids": flat_ids,
        "pred_mask": pred_mask,
        "lengths": lengths,
        "targets": targets,
        "vision_tensors": vision_tensors,
        "vision_ep_ids": vision_ep_ids,
        "vision_first_visible": vision_first_visible,
        "audio_mel": audio_mel,
        "audio_valid_frames": audio_valid_frames,
        "audio_ep_ids": audio_ep_ids,
        "audio_first_visible": audio_first_visible,
    }
    if rvq_list:
        if len(rvq_list) != len(lengths):
            return None
        frame_lengths = [int(c.shape[0]) for c in rvq_list]
        target_codes = torch.cat(rvq_list, dim=0)
        if bool(((target_codes < 0) | (target_codes >= RVQ_VOCAB)).any()):
            return None
        f_cu = [0]
        for fl in frame_lengths:
            f_cu.append(f_cu[-1] + fl)
        talker_cu = torch.tensor(f_cu, dtype=torch.int32)
        is_frame_start = torch.zeros(f_cu[-1], dtype=torch.bool)
        is_frame_start[talker_cu[:-1].long()] = True
        if pin_memory:
            target_codes = target_codes.pin_memory()
            talker_cu = talker_cu.pin_memory()
            is_frame_start = is_frame_start.pin_memory()
        out["target_codes"] = target_codes
        out["talker_cu_seqlens"] = talker_cu
        out["talker_max_seqlen"] = max(frame_lengths)
        out["is_frame_start"] = is_frame_start
        out["frame_lengths"] = frame_lengths
    return out


def _move_batch_to_device(cpu_batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move a collated CPU batch onto `device` and build packed/schedule metadata."""
    non_blocking = device.type == "cuda"
    input_ids_dev = cpu_batch["flat_ids"].to(device=device, dtype=torch.long, non_blocking=non_blocking)
    pred_mask_dev = cpu_batch["pred_mask"].to(device=device, non_blocking=non_blocking)
    targets_dev = cpu_batch["targets"].to(device=device, dtype=torch.long, non_blocking=non_blocking)
    packed = build_packed_metadata(cpu_batch["lengths"], device)
    schedule = build_sweep2_schedule(packed, pred_mask_dev)

    vision_tensors = cpu_batch["vision_tensors"]
    vision_inputs = (
        {
            "videos_or_images": [
                t.to(device=device, non_blocking=non_blocking) for t in vision_tensors
            ],
            "episode_ids": cpu_batch["vision_ep_ids"],
            "first_visible": cpu_batch["vision_first_visible"],
        }
        if vision_tensors
        else None
    )
    audio_mel = cpu_batch.get("audio_mel")
    audio_inputs = (
        {
            "mel_features": audio_mel.to(device=device, non_blocking=non_blocking),
            "valid_frames_50hz": cpu_batch["audio_valid_frames"],
            "episode_ids": cpu_batch["audio_ep_ids"],
            "first_visible": cpu_batch["audio_first_visible"],
        }
        if audio_mel is not None
        else None
    )

    batch_dev: dict[str, Any] = {
        "input_ids": input_ids_dev,
        "packed": packed,
        "schedule": schedule,
        "targets": targets_dev,
        "vision_inputs": vision_inputs,
        "audio_inputs": audio_inputs,
    }
    if "target_codes" in cpu_batch:
        cu = [0]
        for ln in cpu_batch["lengths"]:
            cu.append(cu[-1] + ln)
        align_idx = align_frames_to_active_indices(
            schedule.active_indices,
            cpu_batch["pred_mask"],
            cu,
            cpu_batch["frame_lengths"],
        )
        batch_dev["talker_align_indices"] = align_idx
        batch_dev["target_codes"] = cpu_batch["target_codes"].to(
            device=device, dtype=torch.long, non_blocking=non_blocking
        )
        batch_dev["talker_cu_seqlens"] = cpu_batch["talker_cu_seqlens"].to(
            device=device, dtype=torch.int32, non_blocking=non_blocking
        )
        batch_dev["talker_max_seqlen"] = int(cpu_batch["talker_max_seqlen"])
        batch_dev["is_frame_start"] = cpu_batch["is_frame_start"].to(
            device=device, dtype=torch.bool, non_blocking=non_blocking
        )
    return batch_dev


class OmniShardDataset:
    """Stream packed batches from `prepare_omni_dataset.py` output (`manifest.json` + `index.sqlite`)."""

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        *,
        max_batch_tokens: int = 8192,
        max_batch_images: int = 40,
        max_batch_videos: int = 8,
        max_batch_audios: int = 24,
        max_batch_episodes: int = 64,
        max_batch_rvq_frames: int = 16384,
        max_episode_tokens: int | None = None,
        max_image_dim: int = 896,
        max_video_dim: int = 448,
        seed: int = 20261108,
        grounded_dir: Path = GROUNDED_EPOCH_DIR,
        sources_dir: Path = OMNI_SOURCES_DIR,
        whisper_dir: Path = WHISPER_DIR,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_batch_tokens = max(2, int(max_batch_tokens))
        self.max_batch_images = max(1, int(max_batch_images))
        self.max_batch_videos = max(1, int(max_batch_videos))
        self.max_batch_audios = max(1, int(max_batch_audios))
        self.max_batch_episodes = max(1, int(max_batch_episodes))
        self.max_batch_rvq_frames = max(1, int(max_batch_rvq_frames))
        self.max_episode_tokens = (
            None if max_episode_tokens is None else max(2, int(max_episode_tokens))
        )
        self.max_image_dim = int(max_image_dim)
        self.max_video_dim = int(max_video_dim)
        self.rng = random.Random(seed)
        self.manifest = json.loads((self.data_dir / "manifest.json").read_text(encoding="utf-8"))
        self.shards = [s for s in self.manifest["shards"] if s["split"] == split]
        if not self.shards:
            raise ValueError(f"no shards found for split {split!r} in {self.data_dir}")
        self.db = sqlite3.connect(
            f"file:{self.data_dir / 'index.sqlite'}?mode=ro",
            uri=True,
            check_same_thread=False,
        )
        self.db.execute("PRAGMA cache_size = -16384")
        self.db.execute("PRAGMA mmap_size = 0")
        cols = {
            row[1]
            for row in self.db.execute("PRAGMA table_info(episodes)").fetchall()
        }
        self._has_rvq_cols = "rvq_offset" in cols and "rvq_frames" in cols
        self._shard_rows_cache: dict[int, list[tuple[Any, ...]]] | None = None
        self.media = MediaResolver(grounded_dir=grounded_dir, sources_dir=sources_dir)
        self.mel_filters = (
            load_whisper_mel_filters(whisper_dir)
            if whisper_dir is not None and (Path(whisper_dir) / "preprocessor_config.json").is_file()
            else None
        )
        self.hann_window = torch.hann_window(400)

    def close(self) -> None:
        self._shard_rows_cache = None
        self.db.close()
        self.media.close()

    def _get_shard_rows(self, shard_id: int) -> list[tuple[Any, ...]]:
        if self._shard_rows_cache is None:
            by_shard: dict[int, list[tuple[int, int]]] = {}
            sql = "SELECT rowid, shard_id, offset FROM episodes WHERE split = ?"
            for rowid, sid, off in self.db.execute(sql, (self.split,)):
                by_shard.setdefault(int(sid), []).append((int(off), int(rowid)))
            compact: dict[int, tuple[int, ...]] = {}
            for sid, items in by_shard.items():
                items.sort(key=lambda pair: pair[0])
                compact[sid] = tuple(rowid for _, rowid in items)
            self._shard_rows_cache = compact  # type: ignore[assignment]
        rowids: tuple[int, ...] = self._shard_rows_cache.get(int(shard_id), ())  # type: ignore[assignment]
        if not rowids:
            return []
        placeholders = ",".join("?" for _ in rowids)
        if self._has_rvq_cols:
            q = (
                f"SELECT offset, length, media_refs_json, rvq_offset, rvq_frames "
                f"FROM episodes WHERE rowid IN ({placeholders}) ORDER BY offset ASC"
            )
        else:
            q = (
                f"SELECT offset, length, media_refs_json "
                f"FROM episodes WHERE rowid IN ({placeholders}) ORDER BY offset ASC"
            )
        return self.db.execute(q, rowids).fetchall()

    def _iter_episode_slices(self, shuffle: bool):
        shard_order = list(self.shards)
        if shuffle:
            self.rng.shuffle(shard_order)
        for shard in shard_order:
            shard_path = self.data_dir / shard["filename"]
            shard_tensors = load_file(str(shard_path))
            raw_ids = shard_tensors["input_ids"]
            raw_mask = shard_tensors["target_mask"]
            raw_codes = shard_tensors.get("target_codes")
            rows = self._get_shard_rows(int(shard["shard_id"]))
            if shuffle:
                self.rng.shuffle(rows)
            for row in rows:
                off = int(row[0])
                ln = int(row[1])
                refs = json.loads(row[2])
                has_rvq = self._has_rvq_cols and raw_codes is not None and int(row[4]) > 0
                if self.max_episode_tokens is not None and ln > self.max_episode_tokens:
                    if refs or has_rvq:
                        continue
                    ln = self.max_episode_tokens
                    if not bool(raw_mask[off + 1 : off + ln].any()):
                        continue
                ep_rvq: torch.Tensor | None = None
                if has_rvq:
                    r_off = int(row[3])
                    r_len = int(row[4])
                    ep_rvq = raw_codes[r_off : r_off + r_len].to(dtype=torch.long)
                yield (
                    raw_ids[off : off + ln].clone(),
                    raw_mask[off : off + ln].clone(),
                    ln,
                    refs,
                    ep_rvq,
                )
            del rows, raw_ids, raw_mask, raw_codes, shard_tensors
            pa.default_memory_pool().release_unused()

    def _iter_packed_episode_batches(self, *, shuffle: bool, infinite: bool):
        current_batch: list[tuple[Any, ...]] = []
        cur_tokens = 0
        cur_images = 0
        cur_videos = 0
        cur_audios = 0
        cur_episodes = 0
        cur_rvq_frames = 0

        while True:
            for ep_ids, ep_mask, length, refs, ep_rvq in self._iter_episode_slices(
                shuffle=shuffle
            ):
                n_images = sum(1 for r in refs if r.get("type") == "image")
                n_videos = sum(1 for r in refs if r.get("type") == "video")
                n_audios = sum(1 for r in refs if r.get("type") == "audio")
                n_frames = int(ep_rvq.shape[0]) if ep_rvq is not None else 0
                has_mm = (cur_images + cur_videos + cur_audios + n_images + n_videos + n_audios) > 0
                eff_tok_cap = max(
                    min(self.max_batch_tokens, 32768 if has_mm else 131072),
                    length,
                )
                if current_batch and (
                    cur_tokens + length > eff_tok_cap
                    or cur_images + n_images > self.max_batch_images
                    or cur_videos + n_videos > self.max_batch_videos
                    or cur_audios + n_audios > self.max_batch_audios
                    or cur_episodes + 1 > self.max_batch_episodes
                    or cur_rvq_frames + n_frames > self.max_batch_rvq_frames
                ):
                    yield current_batch
                    current_batch = []
                    cur_tokens = 0
                    cur_images = 0
                    cur_videos = 0
                    cur_audios = 0
                    cur_episodes = 0
                    cur_rvq_frames = 0
                current_batch.append((ep_ids, ep_mask, length, refs, ep_rvq))
                cur_tokens += length
                cur_images += n_images
                cur_videos += n_videos
                cur_audios += n_audios
                cur_episodes += 1
                cur_rvq_frames += n_frames

            if not infinite:
                if current_batch:
                    yield current_batch
                break

    def iter_batches(
        self,
        device: torch.device,
        *,
        shuffle: bool = True,
        infinite: bool = False,
        prefetch: int = 2,
        decode_workers: int = 2,
    ):
        pin_memory = device.type == "cuda"
        step_counter = 0
        if prefetch <= 0:
            with ThreadPoolExecutor(max_workers=max(1, decode_workers)) as executor:
                for ep_batch in self._iter_packed_episode_batches(
                    shuffle=shuffle, infinite=infinite
                ):
                    cpu_batch = _collate_episodes_cpu(
                        ep_batch,
                        self.media,
                        max_image_dim=self.max_image_dim,
                        max_video_dim=self.max_video_dim,
                        mel_filters=self.mel_filters,
                        hann_window=self.hann_window,
                        decode_executor=executor if decode_workers > 1 else None,
                        pin_memory=pin_memory,
                    )
                    if cpu_batch is None:
                        continue
                    step_counter += 1
                    if step_counter % 128 == 0:
                        pa.default_memory_pool().release_unused()
                        gc.collect()
                    yield _move_batch_to_device(cpu_batch, device)
            return

        q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=prefetch)
        stop_event = threading.Event()

        def _put(item: tuple[str, Any]) -> bool:
            while not stop_event.is_set():
                try:
                    q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def _producer() -> None:
            try:
                prod_steps = 0
                with ThreadPoolExecutor(max_workers=max(1, decode_workers)) as executor:
                    for ep_batch in self._iter_packed_episode_batches(
                        shuffle=shuffle, infinite=infinite
                    ):
                        if stop_event.is_set():
                            break
                        cpu_batch = _collate_episodes_cpu(
                            ep_batch,
                            self.media,
                            max_image_dim=self.max_image_dim,
                            max_video_dim=self.max_video_dim,
                            mel_filters=self.mel_filters,
                            hann_window=self.hann_window,
                            decode_executor=executor if decode_workers > 1 else None,
                            pin_memory=pin_memory,
                        )
                        if cpu_batch is None:
                            continue
                        prod_steps += 1
                        if prod_steps % 128 == 0:
                            pa.default_memory_pool().release_unused()
                            gc.collect()
                        if not _put(("batch", cpu_batch)):
                            break
            except BaseException as exc:
                _put(("err", exc))
            finally:
                _put(("done", None))

        thread = threading.Thread(target=_producer, name="omni-prefetch", daemon=True)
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
                except queue.Empty:
                    break
            thread.join(timeout=5.0)

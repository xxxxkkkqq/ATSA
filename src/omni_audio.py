# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Frozen Whisper audio encoder and trainable audio merger."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import WhisperModel

from src.omni_vision import SensoryOutput

WHISPER_DIR = Path("/data/turing-language-lab/omni-modal/models/whisper-small")


class AudioMerger(nn.Module):
    """2x temporal merge (50 Hz -> 25 Hz) projecting Whisper d=768 into 1024-d Thinker space."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(768, eps=1e-6, dtype=torch.bfloat16)
        self.fc1 = nn.Linear(1536, 2048, bias=True, dtype=torch.bfloat16)
        self.fc2 = nn.Linear(2048, 1024, bias=True, dtype=torch.bfloat16)

    def _forward_impl(self, hidden_50hz: torch.Tensor) -> torch.Tensor:
        batch, frames, _ = hidden_50hz.shape
        if frames % 2:
            hidden_50hz = F.pad(hidden_50hz, (0, 0, 0, 1))
            frames += 1
        merged = self.norm(hidden_50hz).reshape(batch, frames // 2, 1536)
        return self.fc2(F.gelu(self.fc1(merged)))

    def forward(self, hidden_50hz: torch.Tensor) -> torch.Tensor:
        if (
            hidden_50hz.ndim != 3
            or hidden_50hz.shape[0] < 1
            or hidden_50hz.shape[1] < 1
            or hidden_50hz.shape[2] != 768
            or hidden_50hz.dtype != torch.bfloat16
            or hidden_50hz.device.type != "cuda"
        ):
            raise ValueError("audio features must be CUDA BF16 [batch, frames, 768]")
        if torch.is_grad_enabled() and (
            hidden_50hz.requires_grad or any(p.requires_grad for p in self.parameters())
        ):
            return checkpoint(self._forward_impl, hidden_50hz, use_reentrant=False)
        return self._forward_impl(hidden_50hz)


class OmniAudioBranch(nn.Module):
    """Local frozen Whisper-Small encoder with a trainable 25 Hz sensory merger."""

    def __init__(self, whisper_dir: Path = WHISPER_DIR, anchor_tokens: int = 24) -> None:
        super().__init__()
        if type(anchor_tokens) is not int or anchor_tokens < 1:
            raise ValueError("audio anchor count must be positive")
        whisper = WhisperModel.from_pretrained(
            str(whisper_dir), local_files_only=True, torch_dtype=torch.bfloat16
        )
        self.encoder = whisper.encoder
        self.encoder.requires_grad_(False)
        self.merger = AudioMerger()
        self.anchor_tokens = anchor_tokens

    def forward_mel(
        self,
        mel_features: torch.Tensor,
        valid_frames_50hz: list[int],
        episode_ids: list[int],
        first_visible: list[int],
    ) -> SensoryOutput:
        """Encode bounded mel batches and return pooled anchors plus causal sensory slots."""
        if (
            mel_features.device.type != "cuda"
            or mel_features.dtype != torch.bfloat16
            or mel_features.ndim != 3
            or mel_features.shape[1] != 80
            or mel_features.shape[2] != 3000
        ):
            raise ValueError("mel features must be CUDA BF16 [batch, 80, 3000]")
        batch = mel_features.shape[0]
        if batch < 1 or not (
            len(valid_frames_50hz) == len(episode_ids) == len(first_visible) == batch
        ):
            raise ValueError("audio metadata must match a non-empty mel batch")
        if any(type(frames) is not int or not 1 <= frames <= 1500 for frames in valid_frames_50hz):
            raise ValueError("valid Whisper feature-frame counts must be in 1..1500")
        if any(type(item) is not int or item < 0 for item in episode_ids + first_visible):
            raise ValueError("audio episode IDs and first-visible positions must be non-negative")
        device = mel_features.device
        with torch.no_grad():
            encoded = self.encoder(mel_features).last_hidden_state
        if encoded.shape != (batch, 1500, 768):
            raise ValueError("local Whisper encoder returned an unsupported feature shape")
        max_even_frames = max(2, ((max(valid_frames_50hz) + 1) // 2) * 2)
        if max_even_frames < 1500:
            encoded = encoded[:, :max_even_frames].contiguous()
        merged = self.merger(encoded)
        del encoded

        anchors_out, anchor_episode_ids, anchor_first_visible = [], [], []
        slots_out, coords_out, scales_out, episode_out, visible_out = [], [], [], [], []
        for index, frames50 in enumerate(valid_frames_50hz):
            slot_count = (frames50 + 1) // 2
            current = merged[index, :slot_count]
            anchors = F.adaptive_avg_pool1d(
                current.transpose(0, 1).unsqueeze(0).float(), self.anchor_tokens
            )[0].transpose(0, 1)
            anchors_out.append(anchors.to(torch.bfloat16))
            anchor_episode_ids.append(
                torch.full(
                    (self.anchor_tokens,), episode_ids[index], dtype=torch.int32, device=device
                )
            )
            anchor_first_visible.append(
                torch.full(
                    (self.anchor_tokens,), first_visible[index], dtype=torch.long, device=device
                )
            )
            slots_out.append(current)
            temporal = (
                torch.arange(slot_count, device=device, dtype=torch.float32) + 0.5
            ) / slot_count
            center = torch.full_like(temporal, 0.5)
            coords_out.append(torch.stack((temporal, center, center), dim=-1))
            scales_out.append(torch.full((slot_count,), 2, dtype=torch.long, device=device))
            episode_out.append(
                torch.full((slot_count,), episode_ids[index], dtype=torch.int32, device=device)
            )
            visible_out.append(
                torch.full((slot_count,), first_visible[index], dtype=torch.long, device=device)
            )

        return SensoryOutput(
            anchors=torch.cat(anchors_out),
            anchor_episode_ids=torch.cat(anchor_episode_ids),
            anchor_first_visible=torch.cat(anchor_first_visible),
            slots=torch.cat(slots_out),
            coords=torch.cat(coords_out),
            scale_ids=torch.cat(scales_out),
            episode_ids=torch.cat(episode_out),
            first_visible=torch.cat(visible_out),
        )

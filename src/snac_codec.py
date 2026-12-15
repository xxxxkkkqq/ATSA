# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Minimal 24 kHz SNAC decoder for VoiceAssistant-400K `answer_snac` token streams."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

DEFAULT_SNAC_DIR = Path("/data/turing-language-lab/omni-modal/models/snac_24khz")
SNAC_VOCAB = 4096


def _wn_conv1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.Conv1d(*args, **kwargs))


def _wn_conv_transpose1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


class _Snake1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


class _ResidualUnit(nn.Module):
    def __init__(self, dim: int = 16, dilation: int = 1, kernel: int = 7, groups: int = 1) -> None:
        super().__init__()
        pad = ((kernel - 1) * dilation) // 2
        self.block = nn.Sequential(
            _Snake1d(dim),
            _wn_conv1d(dim, dim, kernel_size=kernel, dilation=dilation, padding=pad, groups=groups),
            _Snake1d(dim),
            _wn_conv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        return (x[..., pad:-pad] if pad > 0 else x) + y


class _EncoderBlock(nn.Module):
    def __init__(
        self, output_dim: int = 16, input_dim: int | None = None, stride: int = 1, groups: int = 1
    ) -> None:
        super().__init__()
        in_dim = input_dim or output_dim // 2
        self.block = nn.Sequential(
            _ResidualUnit(in_dim, dilation=1, groups=groups),
            _ResidualUnit(in_dim, dilation=3, groups=groups),
            _ResidualUnit(in_dim, dilation=9, groups=groups),
            _Snake1d(in_dim),
            _wn_conv1d(
                in_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _Encoder(nn.Module):
    def __init__(
        self,
        d_model: int = 48,
        strides: list[int] | tuple[int, ...] = (2, 4, 8, 8),
        depthwise: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [_wn_conv1d(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            groups = d_model // 2 if depthwise else 1
            layers.append(_EncoderBlock(output_dim=d_model, stride=stride, groups=groups))
        groups = d_model if depthwise else 1
        layers.append(_wn_conv1d(d_model, d_model, kernel_size=7, padding=3, groups=groups))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _NoiseBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = _wn_conv1d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Deterministic clean reconstruction during target RVQ transcoding.
        return x


class _DecoderBlock(nn.Module):
    def __init__(
        self,
        input_dim: int = 16,
        output_dim: int = 8,
        stride: int = 1,
        noise: bool = False,
        groups: int = 1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            _Snake1d(input_dim),
            _wn_conv_transpose1d(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
                output_padding=stride % 2,
            ),
        ]
        if noise:
            layers.append(_NoiseBlock(output_dim))
        layers.extend(
            [
                _ResidualUnit(output_dim, dilation=1, groups=groups),
                _ResidualUnit(output_dim, dilation=3, groups=groups),
                _ResidualUnit(output_dim, dilation=9, groups=groups),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _Decoder(nn.Module):
    def __init__(
        self,
        input_channel: int,
        channels: int,
        rates: list[int] | tuple[int, ...],
        noise: bool = False,
        depthwise: bool = True,
        d_out: int = 1,
    ) -> None:
        super().__init__()
        if depthwise:
            layers: list[nn.Module] = [
                _wn_conv1d(
                    input_channel, input_channel, kernel_size=7, padding=3, groups=input_channel
                ),
                _wn_conv1d(input_channel, channels, kernel_size=1),
            ]
        else:
            layers = [_wn_conv1d(input_channel, channels, kernel_size=7, padding=3)]
        output_dim = channels
        for idx, stride in enumerate(rates):
            input_dim = channels // (2**idx)
            output_dim = channels // (2 ** (idx + 1))
            groups = output_dim if depthwise else 1
            layers.append(_DecoderBlock(input_dim, output_dim, stride, noise, groups=groups))
        layers.extend(
            [
                _Snake1d(output_dim),
                _wn_conv1d(output_dim, d_out, kernel_size=7, padding=3),
                nn.Tanh(),
            ]
        )
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class _VectorQuantize(nn.Module):
    def __init__(
        self, input_dim: int, codebook_size: int, codebook_dim: int, stride: int = 1
    ) -> None:
        super().__init__()
        self.stride = stride
        self.in_proj = _wn_conv1d(input_dim, codebook_dim, kernel_size=1)
        self.out_proj = _wn_conv1d(codebook_dim, input_dim, kernel_size=1)
        self.codebook = nn.Embedding(codebook_size, codebook_dim)

    def decode_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        return F.embedding(embed_id, self.codebook.weight).transpose(1, 2)


class _ResidualVectorQuantize(nn.Module):
    def __init__(
        self,
        input_dim: int,
        codebook_size: int,
        codebook_dim: int,
        vq_strides: list[int] | tuple[int, ...],
    ) -> None:
        super().__init__()
        self.n_codebooks = len(vq_strides)
        self.quantizers = nn.ModuleList(
            [
                _VectorQuantize(input_dim, codebook_size, codebook_dim, stride=s)
                for s in vq_strides
            ]
        )

    def from_codes(self, codes: list[torch.Tensor]) -> torch.Tensor:
        z_q: torch.Tensor | float = 0.0
        for idx in range(self.n_codebooks):
            z_p = self.quantizers[idx].decode_code(codes[idx])
            z_i = self.quantizers[idx].out_proj(z_p).repeat_interleave(
                self.quantizers[idx].stride, dim=-1
            )
            z_q = z_i if isinstance(z_q, float) else (z_q + z_i)
        assert isinstance(z_q, torch.Tensor)
        return z_q


class SNAC24kDecoder(nn.Module):
    """Frozen 24 kHz SNAC model matching `hubertsiuzdak/snac_24khz` state_dict."""

    def __init__(self, cfg: dict[str, object]) -> None:
        super().__init__()
        encoder_dim = int(cfg["encoder_dim"])
        encoder_rates = list(cfg["encoder_rates"])  # type: ignore[arg-type]
        decoder_dim = int(cfg["decoder_dim"])
        decoder_rates = list(cfg["decoder_rates"])  # type: ignore[arg-type]
        codebook_size = int(cfg["codebook_size"])
        codebook_dim = int(cfg["codebook_dim"])
        vq_strides = list(cfg["vq_strides"])  # type: ignore[arg-type]
        noise = bool(cfg.get("noise", True))
        depthwise = bool(cfg.get("depthwise", True))
        latent_dim = encoder_dim * (2 ** len(encoder_rates))
        self.sampling_rate = int(cfg.get("sampling_rate", 24000))
        self.encoder = _Encoder(encoder_dim, encoder_rates, depthwise=depthwise)
        self.quantizer = _ResidualVectorQuantize(
            latent_dim, codebook_size, codebook_dim, vq_strides
        )
        self.decoder = _Decoder(
            latent_dim, decoder_dim, decoder_rates, noise=noise, depthwise=depthwise
        )

    @classmethod
    def from_pretrained_dir(
        cls, model_dir: Path = DEFAULT_SNAC_DIR, device: str | torch.device = "cpu"
    ) -> SNAC24kDecoder:
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        model = cls(cfg)
        state = torch.load(
            model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True
        )
        model.load_state_dict(state, strict=True)
        model.eval()
        model.requires_grad_(False)
        return model.to(device=device)

    @torch.no_grad()
    def decode(self, codes: list[torch.Tensor]) -> torch.Tensor:
        """Decode `[c0 [B, T], c1 [B, 2T], c2 [B, 4T]]` into `[B, 1, 2048 * T]` 24 kHz audio."""
        return self.decoder(self.quantizer.from_codes(codes))


def parse_voiceassistant_snac(
    answer_snac: str,
    *,
    max_groups: int = 360,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Parse `# a0 a1 a2 a3 a4 a5 a6 # ...` into `(c0 [T], c1 [2T], c2 [4T])` int64 tensors.

    Follows `gpt-omni/mini-omni` hierarchical layout:
      - `c0 = [a0]`
      - `c1 = [a1, a4]`
      - `c2 = [a2, a3, a5, a6]`
    """
    if not answer_snac or "#" not in answer_snac:
        return None
    groups: list[list[int]] = []
    for chunk in answer_snac.split("#"):
        parts = chunk.split()
        if not parts:
            continue
        if len(parts) != 7:
            return None
        try:
            vals = [int(x) for x in parts]
        except ValueError:
            return None
        if any(v < 0 or v >= SNAC_VOCAB for v in vals):
            return None
        groups.append(vals)
        if len(groups) >= max_groups:
            break
    if not groups:
        return None
    mat = torch.tensor(groups, dtype=torch.long)
    c0 = mat[:, 0].contiguous()
    c1 = mat[:, (1, 4)].reshape(-1).contiguous()
    c2 = mat[:, (2, 3, 5, 6)].reshape(-1).contiguous()
    return c0, c1, c2

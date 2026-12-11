# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Decoupled causal SpeechTalker head for 24 kHz Mimi RVQ synthesis."""

from __future__ import annotations

from pathlib import Path

from flash_attn import flash_attn_varlen_func
import torch
from torch import nn
import torch.nn.functional as F
from transformers import MimiModel

MIMI_DIR = Path("/data/turing-language-lab/omni-modal/models/mimi")
RVQ_BOOKS = 8
RVQ_VOCAB = 2048


class TalkerBlock(nn.Module):
    def __init__(self, width: int = 768) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(width, eps=1e-6, dtype=torch.bfloat16)
        self.norm2 = nn.RMSNorm(width, eps=1e-6, dtype=torch.bfloat16)
        self.q_proj = nn.Linear(width, 8 * 96, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(width, 2 * 96, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(width, 2 * 96, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(8 * 96, width, bias=False, dtype=torch.bfloat16)
        self.gate_up = nn.Linear(width, 4096, bias=False, dtype=torch.bfloat16)
        self.down = nn.Linear(2048, width, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int) -> torch.Tensor:
        h = self.norm1(x)
        q = self.q_proj(h).reshape(-1, 8, 96)
        k = self.k_proj(h).reshape(-1, 2, 96)
        v = self.v_proj(h).reshape(-1, 2, 96)
        attn = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=0.0,
            causal=True,
        ).reshape(-1, 768)
        x = x + self.o_proj(attn)
        gate, up = self.gate_up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)

    def forward_step(
        self,
        x_t: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos: int,
    ) -> torch.Tensor:
        """Single-frame KV-cached causal step. `x_t`: `[B, 1, 768]`, caches: `[B, T_max, 2, 96]`."""
        bsz = x_t.shape[0]
        h = self.norm1(x_t)
        q = self.q_proj(h).reshape(bsz, 1, 8, 96).transpose(1, 2)  # [B, 8, 1, 96]
        k = self.k_proj(h).reshape(bsz, 2, 96)
        v = self.v_proj(h).reshape(bsz, 2, 96)
        k_cache[:, pos] = k
        v_cache[:, pos] = v
        k_seq = k_cache[:, : pos + 1].permute(0, 2, 1, 3).repeat_interleave(4, dim=1)
        v_seq = v_cache[:, : pos + 1].permute(0, 2, 1, 3).repeat_interleave(4, dim=1)
        attn = F.scaled_dot_product_attention(
            q, k_seq, v_seq, dropout_p=0.0, is_causal=False
        ).transpose(1, 2).reshape(bsz, 1, 768)
        x_t = x_t + self.o_proj(attn)
        gate, up = self.gate_up(self.norm2(x_t)).chunk(2, dim=-1)
        return x_t + self.down(F.silu(gate) * up)


class SpeechTalker(nn.Module):
    """Causal Talker conditioned on detached Thinker Sweep-2 hidden states predicting 8 Mimi RVQ books."""

    def __init__(self, layers: int = 6, mimi_dir: Path = MIMI_DIR) -> None:
        super().__init__()
        if type(layers) is not int or layers < 1:
            raise ValueError("SpeechTalker must contain at least one causal layer")
        self.cond_proj = nn.Linear(1024, 768, bias=False, dtype=torch.bfloat16)
        self.code_embeds = nn.ModuleList(
            [nn.Embedding(RVQ_VOCAB + 2, 768, dtype=torch.bfloat16) for _ in range(RVQ_BOOKS)]
        )
        self.blocks = nn.ModuleList([TalkerBlock(768) for _ in range(layers)])
        self.depth_mlp = nn.ModuleList(
            [nn.Linear(768, RVQ_VOCAB, bias=False, dtype=torch.bfloat16) for _ in range(RVQ_BOOKS)]
        )
        self.norm = nn.RMSNorm(768, eps=1e-6, dtype=torch.bfloat16)
        self.mimi = MimiModel.from_pretrained(
            str(mimi_dir), local_files_only=True, torch_dtype=torch.float32
        )
        self.mimi.requires_grad_(False)

    def forward_loss(
        self,
        thinker_hidden_aligned: torch.Tensor,
        target_codes: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        is_frame_start: torch.Tensor,
    ) -> torch.Tensor:
        """thinker_hidden_aligned: [F, 1024] detached; target_codes: [F, 8] int64 in 0..2047."""
        if (
            thinker_hidden_aligned.device.type != "cuda"
            or thinker_hidden_aligned.dtype != torch.bfloat16
            or thinker_hidden_aligned.ndim != 2
            or thinker_hidden_aligned.shape[1] != 1024
        ):
            raise ValueError("Thinker conditioning must be CUDA BF16 [frames, 1024]")
        frames = thinker_hidden_aligned.shape[0]
        if frames < 1:
            raise ValueError("SpeechTalker requires at least one acoustic frame")
        if (
            target_codes.device != thinker_hidden_aligned.device
            or target_codes.dtype != torch.long
            or target_codes.shape != (frames, RVQ_BOOKS)
        ):
            raise ValueError("Mimi target codes must be CUDA int64 [frames, 8]")
        if bool(((target_codes < 0) | (target_codes >= RVQ_VOCAB)).any()):
            raise ValueError("Mimi target code is outside its codebook")
        if (
            cu_seqlens.device != thinker_hidden_aligned.device
            or cu_seqlens.dtype != torch.int32
            or cu_seqlens.ndim != 1
            or cu_seqlens.numel() < 2
            or int(cu_seqlens[0].item()) != 0
            or int(cu_seqlens[-1].item()) != frames
        ):
            raise ValueError(
                "SpeechTalker episode offsets must be CUDA int32 and cover all frames"
            )
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        if (
            bool((lengths <= 0).any())
            or type(max_seqlen) is not int
            or max_seqlen != int(lengths.max().item())
        ):
            raise ValueError("SpeechTalker episode lengths and maximum differ")
        if (
            is_frame_start.device != thinker_hidden_aligned.device
            or is_frame_start.dtype != torch.bool
            or is_frame_start.shape != (frames,)
        ):
            raise ValueError("frame-start mask must be CUDA bool [frames]")
        expected_starts = torch.zeros(
            frames, dtype=torch.bool, device=thinker_hidden_aligned.device
        )
        expected_starts[cu_seqlens[:-1].long()] = True
        if not torch.equal(is_frame_start, expected_starts):
            raise ValueError("frame-start mask differs from episode boundaries")
        cond = self.cond_proj(thinker_hidden_aligned.detach().to(torch.bfloat16))
        prev_codes = torch.cat(
            (target_codes.new_full((1, RVQ_BOOKS), RVQ_VOCAB), target_codes[:-1]), dim=0
        )
        prev_codes = torch.where(is_frame_start[:, None], RVQ_VOCAB, prev_codes)
        acoustic = sum(self.code_embeds[b](prev_codes[:, b]) for b in range(RVQ_BOOKS))
        x = cond + acoustic
        for blk in self.blocks:
            x = blk(x, cu_seqlens, max_seqlen)
        h = self.norm(x)

        depth_states = [h]
        depth_state = h
        for b in range(RVQ_BOOKS - 1):
            depth_state = depth_state + self.code_embeds[b](target_codes[:, b])
            depth_states.append(depth_state)
        stacked_states = torch.stack(depth_states, dim=0)  # [8, F, 768]
        stacked_weights = torch.stack([head.weight for head in self.depth_mlp], dim=0)  # [8, 2048, 768]
        logits_all = torch.bmm(stacked_states, stacked_weights.transpose(1, 2))  # [8, F, 2048]
        loss = F.cross_entropy(
            logits_all.reshape(-1, RVQ_VOCAB).float(),
            target_codes.transpose(0, 1).reshape(-1),
        )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("SpeechTalker loss is non-finite")
        return loss

    @torch.no_grad()
    def decode_codes(self, audio_codes: torch.Tensor) -> torch.Tensor:
        """Decode CUDA Mimi RVQ codes to audio without opening a gradient route into Mimi."""
        if (
            audio_codes.device.type != "cuda"
            or audio_codes.dtype != torch.long
            or audio_codes.ndim != 3
            or audio_codes.shape[0] < 1
            or audio_codes.shape[1] != RVQ_BOOKS
            or audio_codes.shape[2] < 1
        ):
            raise ValueError("Mimi codes must be CUDA int64 [batch, 8, frames]")
        if bool(((audio_codes < 0) | (audio_codes >= RVQ_VOCAB)).any()):
            raise ValueError("Mimi audio code is outside its codebook")
        if next(self.mimi.parameters()).device != audio_codes.device:
            raise ValueError("frozen Mimi decoder and audio codes must share one CUDA device")
        decoded = self.mimi.decode(audio_codes).audio_values
        return decoded

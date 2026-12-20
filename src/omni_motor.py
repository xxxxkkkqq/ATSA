"""Decoupled System-1 ActionMotorHead for 30-60 Hz native computer/game visuomotor control.

Architecture (Phase 5, parallel to `SpeechTalker`):
  - Slow System 2 (`OmniModalModel` Thinker, 3-10 Hz) supplies detached `intent_hidden` `[B, 1024]`
    plus optional normalized target box `[B, 4]` and pre-generated UTF-8 `TextBurst` payload.
  - Fast System 1 (`ActionMotorHead`, ~28M params, 30-60 Hz) attends over live `VisualMerger`
    spatial tokens `[B, M_vis, 1024]` and `intent_hidden` to emit an action chunk of horizon `K`:
      1. Mu-law quantized relative cursor displacements `(dx_bin, dy_bin)` in `0..256` (`257` bins).
      2. Multi-label mouse button, scroll, and hotkey chord logits (`NUM_MOTOR_KEYS = 24`).
      3. Atomic `TextBurst` trigger gate (`burst_logit`) to dispatch complete text spans instantly
         instead of slow frame-by-frame virtual key pecking.
"""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

MOTOR_BINS = 257  # Quantized mu-law cursor delta bins covering [-1.0, +1.0]
MOTOR_ZERO_BIN = MOTOR_BINS // 2  # 128 -> zero cursor motion
DEFAULT_CHUNK_HORIZON = 4

MOTOR_CHANNELS: tuple[str, ...] = (
    "mouse_left",
    "mouse_right",
    "mouse_middle",
    "scroll_up",
    "scroll_down",
    "key_shift",
    "key_ctrl",
    "key_alt",
    "key_enter",
    "key_esc",
    "key_tab",
    "key_space",
    "key_backspace",
    "key_w",
    "key_a",
    "key_s",
    "key_d",
    "key_q",
    "key_e",
    "key_r",
    "key_1",
    "key_2",
    "key_3",
    "key_4",
)
NUM_MOTOR_KEYS = len(MOTOR_CHANNELS)


def mulaw_quantize_delta(delta: torch.Tensor, mu: float = 255.0) -> torch.Tensor:
    """Encode normalized cursor delta in `[-1, 1]` into integer bin `[0, 256]`."""
    clamped = delta.to(torch.float32).clamp(-1.0, 1.0)
    mag = torch.log1p(mu * clamped.abs()) / math.log1p(mu)
    signed = torch.sign(clamped) * mag
    scaled = torch.round((signed + 1.0) * 0.5 * float(MOTOR_BINS - 1))
    return scaled.to(torch.int64).clamp(0, MOTOR_BINS - 1)


def mulaw_dequantize_delta(bins: torch.Tensor, mu: float = 255.0) -> torch.Tensor:
    """Decode integer bin `[0, 256]` back into continuous normalized cursor delta `[-1, 1]`."""
    norm = (bins.to(torch.float32) / float(MOTOR_BINS - 1)) * 2.0 - 1.0
    mag = (torch.pow(1.0 + mu, norm.abs()) - 1.0) / mu
    return (torch.sign(norm) * mag).clamp(-1.0, 1.0)


class MotorReflexBlock(nn.Module):
    """Causal chunk self-attention + cross-attention into live visual & System-2 intent tokens."""

    def __init__(self, width: int = 768, heads: int = 8) -> None:
        super().__init__()
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads

        self.norm_self = nn.RMSNorm(width, eps=1e-6, dtype=torch.bfloat16)
        self.qkv_self = nn.Linear(width, 3 * width, bias=False, dtype=torch.bfloat16)
        self.o_self = nn.Linear(width, width, bias=False, dtype=torch.bfloat16)

        self.norm_cross = nn.RMSNorm(width, eps=1e-6, dtype=torch.bfloat16)
        self.norm_ctx = nn.RMSNorm(width, eps=1e-6, dtype=torch.bfloat16)
        self.q_cross = nn.Linear(width, width, bias=False, dtype=torch.bfloat16)
        self.kv_cross = nn.Linear(width, 2 * width, bias=False, dtype=torch.bfloat16)
        self.o_cross = nn.Linear(width, width, bias=False, dtype=torch.bfloat16)

        self.norm_mlp = nn.RMSNorm(width, eps=1e-6, dtype=torch.bfloat16)
        self.gate_up = nn.Linear(width, 4 * width, bias=False, dtype=torch.bfloat16)
        self.down = nn.Linear(2 * width, width, bias=False, dtype=torch.bfloat16)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        ctx_len = context.shape[1]

        h = self.norm_self(x)
        q, k, v = self.qkv_self(h).chunk(3, dim=-1)
        q = q.view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        attn_self = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_self(attn_self.transpose(1, 2).reshape(bsz, seqlen, self.width))

        hc = self.norm_cross(x)
        c_norm = self.norm_ctx(context)
        qc = self.q_cross(hc).view(bsz, seqlen, self.heads, self.head_dim).transpose(1, 2)
        kc, vc = self.kv_cross(c_norm).chunk(2, dim=-1)
        kc = kc.view(bsz, ctx_len, self.heads, self.head_dim).transpose(1, 2)
        vc = vc.view(bsz, ctx_len, self.heads, self.head_dim).transpose(1, 2)
        attn_mask = context_mask[:, None, None, :] if context_mask is not None else None
        attn_cross = F.scaled_dot_product_attention(
            qc, kc, vc, attn_mask=attn_mask, is_causal=False
        )
        x = x + self.o_cross(attn_cross.transpose(1, 2).reshape(bsz, seqlen, self.width))

        gate, up = self.gate_up(self.norm_mlp(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class ActionMotorHead(nn.Module):
    """Fast System-1 visuomotor policy head (~28M params) conditioned on frozen/slow Thinker."""

    def __init__(
        self,
        *,
        thinker_dim: int = 1024,
        visual_dim: int = 1024,
        width: int = 768,
        layers: int = 4,
        horizon: int = DEFAULT_CHUNK_HORIZON,
    ) -> None:
        super().__init__()
        if layers < 1 or horizon < 1:
            raise ValueError("ActionMotorHead requires positive layers and chunk horizon")
        self.horizon = int(horizon)
        self.width = int(width)

        self.intent_proj = nn.Linear(thinker_dim, width, bias=False, dtype=torch.bfloat16)
        self.visual_proj = nn.Linear(visual_dim, width, bias=False, dtype=torch.bfloat16)
        self.box_proj = nn.Linear(4, width, bias=False, dtype=torch.bfloat16)
        self.prev_action_proj = nn.Linear(2 + NUM_MOTOR_KEYS, width, bias=False, dtype=torch.bfloat16)
        self.step_queries = nn.Parameter(
            torch.randn(self.horizon, width, dtype=torch.bfloat16) * 0.02
        )
        self.blocks = nn.ModuleList([MotorReflexBlock(width=width, heads=8) for _ in range(layers)])
        self.final_norm = nn.RMSNorm(width, eps=1e-6, dtype=torch.bfloat16)

        self.dx_head = nn.Linear(width, MOTOR_BINS, bias=False, dtype=torch.bfloat16)
        self.dy_head = nn.Linear(width, MOTOR_BINS, bias=False, dtype=torch.bfloat16)
        self.keys_head = nn.Linear(width, NUM_MOTOR_KEYS, bias=True, dtype=torch.bfloat16)
        self.burst_head = nn.Linear(width, 1, bias=True, dtype=torch.bfloat16)

    def forward(
        self,
        intent_hidden: torch.Tensor,
        visual_tokens: torch.Tensor,
        *,
        target_box: torch.Tensor | None = None,
        box_mask: torch.Tensor | None = None,
        prev_state: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run single-pass action-chunk prediction.

        Args:
            intent_hidden: `[B, 1024]` detached BF16 System-2 latent intent vector.
            visual_tokens: `[B, M_vis, 1024]` BF16 spatial tokens from `VisualMerger`.
            target_box: optional `[B, 4]` normalized `[x1, y1, x2, y2]` grounding hint.
            box_mask: optional `[B]` boolean mask indicating which rows have a valid `target_box`.
            prev_state: optional `[B, 2 + NUM_MOTOR_KEYS]` proprioceptive previous cursor/key state.
            visual_mask: optional `[B, M_vis]` boolean mask (`True` for valid visual tokens).
        """
        if intent_hidden.ndim != 2 or visual_tokens.ndim != 3:
            raise ValueError("Expected intent_hidden [B, D] and visual_tokens [B, M, D]")
        bsz = intent_hidden.shape[0]
        if visual_tokens.shape[0] != bsz:
            raise ValueError("Batch size mismatch between intent_hidden and visual_tokens")

        resolved_box_mask: torch.Tensor | None = None
        if target_box is not None and box_mask is not None:
            if box_mask.shape != (bsz,):
                raise ValueError("box_mask must have shape [B]")
            resolved_box_mask = box_mask.to(dtype=torch.bool, device=intent_hidden.device)

        intent_tok = self.intent_proj(intent_hidden.to(torch.bfloat16)).unsqueeze(1)
        vis_toks = self.visual_proj(visual_tokens.to(torch.bfloat16))
        ctx_parts = [intent_tok, vis_toks]
        if target_box is not None:
            box_in = target_box.to(torch.bfloat16)
            if resolved_box_mask is not None:
                box_in = torch.where(
                    resolved_box_mask.unsqueeze(1), box_in, torch.zeros_like(box_in)
                )
            ctx_parts.append(self.box_proj(box_in).unsqueeze(1))
        context = torch.cat(ctx_parts, dim=1)

        context_mask: torch.Tensor | None = None
        if visual_mask is not None or resolved_box_mask is not None:
            if visual_mask is not None and visual_mask.shape != visual_tokens.shape[:2]:
                raise ValueError("visual_mask must match visual_tokens[:2] shape [B, M_vis]")
            ones_1 = torch.ones((bsz, 1), dtype=torch.bool, device=intent_hidden.device)
            v_mask = (
                visual_mask.to(dtype=torch.bool, device=intent_hidden.device)
                if visual_mask is not None
                else torch.ones(visual_tokens.shape[:2], dtype=torch.bool, device=intent_hidden.device)
            )
            mask_parts = [ones_1, v_mask]
            if target_box is not None:
                mask_parts.append(
                    resolved_box_mask.unsqueeze(1) if resolved_box_mask is not None else ones_1
                )
            context_mask = torch.cat(mask_parts, dim=1)

        x = self.step_queries.unsqueeze(0).expand(bsz, self.horizon, self.width)
        if prev_state is not None:
            x = x + self.prev_action_proj(prev_state.to(torch.bfloat16)).unsqueeze(1)

        for blk in self.blocks:
            x = blk(x, context, context_mask=context_mask)
        h = self.final_norm(x)

        return {
            "dx_logits": self.dx_head(h),  # [B, K, 257]
            "dy_logits": self.dy_head(h),  # [B, K, 257]
            "key_logits": self.keys_head(h),  # [B, K, 24]
            "burst_logits": self.burst_head(h[:, 0, :]).squeeze(-1),  # [B]
        }

    def compute_bc_loss(
        self,
        intent_hidden: torch.Tensor,
        visual_tokens: torch.Tensor,
        *,
        target_dx_dy: torch.Tensor,
        target_keys: torch.Tensor,
        target_burst: torch.Tensor,
        target_box: torch.Tensor | None = None,
        box_mask: torch.Tensor | None = None,
        prev_state: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """FP32 behavioral-cloning loss over cursor trajectory, key chords, and TextBurst gate."""
        out = self.forward(
            intent_hidden.detach(),
            visual_tokens.detach(),
            target_box=target_box,
            box_mask=box_mask,
            prev_state=prev_state,
            visual_mask=visual_mask,
        )
        dx_bins = mulaw_quantize_delta(target_dx_dy[..., 0])
        dy_bins = mulaw_quantize_delta(target_dx_dy[..., 1])

        loss_dx = F.cross_entropy(
            out["dx_logits"].float().reshape(-1, MOTOR_BINS),
            dx_bins.reshape(-1),
        )
        loss_dy = F.cross_entropy(
            out["dy_logits"].float().reshape(-1, MOTOR_BINS),
            dy_bins.reshape(-1),
        )
        loss_keys = F.binary_cross_entropy_with_logits(
            out["key_logits"].float(),
            target_keys.to(torch.float32),
        )
        loss_burst = F.binary_cross_entropy_with_logits(
            out["burst_logits"].float(),
            target_burst.to(torch.float32),
        )
        return loss_dx + loss_dy + loss_keys + 0.5 * loss_burst

    @torch.no_grad()
    def greedy_act(
        self,
        intent_hidden: torch.Tensor,
        visual_tokens: torch.Tensor,
        *,
        target_box: torch.Tensor | None = None,
        box_mask: torch.Tensor | None = None,
        prev_state: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Decode deterministic low-latency action chunk for closed-loop execution."""
        out = self.forward(
            intent_hidden,
            visual_tokens,
            target_box=target_box,
            box_mask=box_mask,
            prev_state=prev_state,
            visual_mask=visual_mask,
        )
        dx = mulaw_dequantize_delta(out["dx_logits"].argmax(dim=-1))
        dy = mulaw_dequantize_delta(out["dy_logits"].argmax(dim=-1))
        keys = torch.sigmoid(out["key_logits"].float()) >= 0.5
        burst = torch.sigmoid(out["burst_logits"].float()) >= 0.5
        return {
            "cursor_deltas": torch.stack((dx, dy), dim=-1),  # [B, K, 2] in [-1, 1]
            "keys_pressed": keys,  # [B, K, 24] bool
            "trigger_text_burst": burst,  # [B] bool
        }

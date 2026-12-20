# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""BF16 varlen Vision + 2-frame Video tubelet + Active ROI Crop encoder and VisualMerger."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from flash_attn import flash_attn_varlen_func
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

DONOR_MODEL_DIR = Path(__file__).resolve().parents[1] / "models/qwen3.5-0.8b-base"
IMAGE_PAD_ID = 248056
VIDEO_PAD_ID = 248057
AUDIO_PAD_ID = 248076


@dataclass(frozen=True)
class SensoryOutput:
    anchors: torch.Tensor  # [A, 1024] BF16 injected into inputs_embeds
    anchor_episode_ids: torch.Tensor  # [A] int32 packed episode ownership
    anchor_first_visible: torch.Tensor  # [A] int64 zero-based input positions
    slots: torch.Tensor  # [S, 1024] BF16 stored in SensoryBank
    coords: torch.Tensor  # [S, 3] FP32 normalized (t, y, x) in [0, 1]
    scale_ids: torch.Tensor  # [S] int64 (0=global image/video, 1=active high-res crop, 2=audio)
    episode_ids: torch.Tensor  # [S] int32 episode ownership
    first_visible: torch.Tensor  # [S] int64 zero-based input positions


def _rotate_2d_vit(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos[:, None, :] + rot * sin[:, None, :]


class ViTBlockBF16(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6, dtype=torch.bfloat16)
        self.norm2 = nn.LayerNorm(768, eps=1e-6, dtype=torch.bfloat16)
        self.qkv = nn.Linear(768, 2304, bias=True, dtype=torch.bfloat16)
        self.proj = nn.Linear(768, 768, bias=True, dtype=torch.bfloat16)
        self.fc1 = nn.Linear(768, 3072, bias=True, dtype=torch.bfloat16)
        self.fc2 = nn.Linear(3072, 768, bias=True, dtype=torch.bfloat16)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        q, k, v = self.qkv(self.norm1(x)).reshape(x.shape[0], 12, 3, 64).unbind(dim=2)
        q = _rotate_2d_vit(q, cos, sin)
        k = _rotate_2d_vit(k, cos, sin)
        attn = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=0.0,
            causal=False,
        ).reshape(x.shape[0], 768)
        x = x + self.proj(attn)
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


class VisualMerger(nn.Module):
    """Exact 6-tensor VisualMerger matching step-00250000 safetensors."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(768, eps=1e-6, dtype=torch.bfloat16)
        self.linear_fc1 = nn.Linear(3072, 3072, bias=True, dtype=torch.bfloat16)
        self.linear_fc2 = nn.Linear(3072, 1024, bias=True, dtype=torch.bfloat16)

    def _forward_impl(self, tokens_2x2_ordered: torch.Tensor) -> torch.Tensor:
        merged = self.norm(tokens_2x2_ordered).reshape(-1, 3072)
        return self.linear_fc2(F.gelu(self.linear_fc1(merged)))

    def forward(self, tokens_2x2_ordered: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and (
            tokens_2x2_ordered.requires_grad or any(p.requires_grad for p in self.parameters())
        ):
            return checkpoint(self._forward_impl, tokens_2x2_ordered, use_reentrant=False)
        return self._forward_impl(tokens_2x2_ordered)


class OmniVisionBranch(nn.Module):
    """BF16 varlen ViT + VisualMerger supporting images, 2-frame video tubelets, and ROI crops."""

    def __init__(self, anchor_grid: tuple[int, int] = (4, 4)) -> None:
        super().__init__()
        self.patch_embed = nn.Conv3d(
            3, 768, kernel_size=(2, 16, 16), stride=(2, 16, 16), bias=True, dtype=torch.bfloat16
        )
        self.pos_embed = nn.Embedding(2304, 768, dtype=torch.bfloat16)
        self.blocks = nn.ModuleList([ViTBlockBF16() for _ in range(12)])
        self.merger = VisualMerger()
        self.patch_embed.requires_grad_(False)
        self.pos_embed.requires_grad_(False)
        self.blocks.requires_grad_(False)
        self.anchor_grid = anchor_grid
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32.0))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _interp_pos_2d(self, h_patches: int, w_patches: int, device: torch.device) -> torch.Tensor:
        grid = self.pos_embed.weight.reshape(1, 48, 48, 768).permute(0, 3, 1, 2).float()
        resized = F.interpolate(
            grid, size=(h_patches, w_patches), mode="bilinear", align_corners=False
        )
        return resized.permute(0, 2, 3, 1).reshape(h_patches, w_patches, 768).to(torch.bfloat16)

    def _build_grid_order_and_rope(
        self, t_tubes: int, h_patches: int, w_patches: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Order patches in (t, h//2, w//2, 2, 2) blocks so VisualMerger 2x2 reshape is contiguous
        hr, wr = h_patches // 2, w_patches // 2
        ys = (
            torch.arange(h_patches, device=device)
            .reshape(hr, 2)[:, None, :, None]
            .expand(hr, wr, 2, 2)
        )
        xs = (
            torch.arange(w_patches, device=device)
            .reshape(wr, 2)[None, :, None, :]
            .expand(hr, wr, 2, 2)
        )
        flat_idx_2d = (ys * w_patches + xs).reshape(-1)
        pos_2d = self._interp_pos_2d(h_patches, w_patches, device).reshape(-1, 768)[flat_idx_2d]
        pos_3d = pos_2d.unsqueeze(0).expand(t_tubes, -1, 768).reshape(-1, 768)

        fy = (
            ys.reshape(-1).float().unsqueeze(0).expand(t_tubes, -1).reshape(-1)[:, None]
            * self.inv_freq
        )
        fx = (
            xs.reshape(-1).float().unsqueeze(0).expand(t_tubes, -1).reshape(-1)[:, None]
            * self.inv_freq
        )
        angles = torch.cat((fy, fx, fy, fx), dim=-1)
        return flat_idx_2d, pos_3d, angles

    @staticmethod
    def _crop_and_resize(
        tensor: torch.Tensor, box: tuple[float, float, float, float]
    ) -> torch.Tensor:
        _, _, height, width = tensor.shape
        x0, y0, x1, y1 = box
        left = max(0, min(width - 1, int(x0 * width)))
        top = max(0, min(height - 1, int(y0 * height)))
        right = max(left + 1, min(width, int(x1 * width + 0.999999)))
        bottom = max(top + 1, min(height, int(y1 * height + 0.999999)))
        cropped = tensor[:, :, top:bottom, left:right]
        crop_h, crop_w = cropped.shape[-2:]
        scale = min(1.0, 896.0 / max(crop_h, crop_w))
        out_h = min(896, max(32, int(round(crop_h * scale / 32)) * 32))
        out_w = min(896, max(32, int(round(crop_w * scale / 32)) * 32))
        if (out_h, out_w) == (crop_h, crop_w):
            return cropped
        resized = F.interpolate(
            cropped.permute(1, 0, 2, 3).float(),
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=False,
        )
        return resized.permute(1, 0, 2, 3).to(dtype=tensor.dtype)

    def forward_items(
        self,
        videos_or_images: list[torch.Tensor],
        episode_ids: list[int],
        first_visible: list[int],
        roi_boxes: list[tuple[float, float, float, float] | None] | None = None,
        is_crop: list[bool] | None = None,
    ) -> SensoryOutput:
        """Encode a list of [C=3, F_even, H_mul32, W_mul32] BF16 CUDA tensors in one varlen ViT call."""
        device = self.pos_embed.weight.device
        if device.type != "cuda":
            raise ValueError("vision encoding requires CUDA; no CPU fallback")
        count = len(videos_or_images)
        if len(episode_ids) != count or len(first_visible) != count:
            raise ValueError("visual item metadata lengths differ")
        if roi_boxes is not None and len(roi_boxes) != count:
            raise ValueError("ROI metadata length differs")
        if is_crop is not None and len(is_crop) != count:
            raise ValueError("crop metadata length differs")
        if any(type(item) is not int or item < 0 for item in episode_ids):
            raise ValueError("visual episode IDs must be non-negative integers")
        if any(type(item) is not int or item < 0 for item in first_visible):
            raise ValueError("visual first-visible positions must be non-negative integers")
        if count == 0:
            empty = torch.empty(0, device=device)
            return SensoryOutput(
                anchors=empty.reshape(0, 1024).to(torch.bfloat16),
                anchor_episode_ids=empty.to(torch.int32),
                anchor_first_visible=empty.to(torch.long),
                slots=empty.reshape(0, 1024).to(torch.bfloat16),
                coords=empty.reshape(0, 3),
                scale_ids=empty.to(torch.long),
                episode_ids=empty.to(torch.int32),
                first_visible=empty.to(torch.long),
            )
        prepared = []
        normalized_boxes = []
        for index, tensor in enumerate(videos_or_images):
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
                raise ValueError("visual items must be [3, frames, height, width] tensors")
            if tensor.device != device or tensor.dtype != torch.bfloat16:
                raise ValueError("visual items must be BF16 tensors on the encoder CUDA device")
            if tensor.shape[0] != 3 or tensor.shape[1] < 2 or tensor.shape[1] % 2:
                raise ValueError("visual items require RGB and a positive even frame count")
            if (
                tensor.shape[2] < 32
                or tensor.shape[3] < 32
                or tensor.shape[2] % 32
                or tensor.shape[3] % 32
                or max(tensor.shape[2:]) > 896
            ):
                raise ValueError("visual dimensions must be multiples of 32 in 32..896")
            crop = is_crop[index] if is_crop is not None else False
            box = roi_boxes[index] if roi_boxes is not None else None
            if type(crop) is not bool:
                raise ValueError("crop flags must be booleans")
            if crop:
                if (
                    not isinstance(box, tuple)
                    or len(box) != 4
                    or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in box)
                    or box[0] >= box[2]
                    or box[1] >= box[3]
                ):
                    raise ValueError("active crops require a valid normalized ROI")
                normalized = tuple(float(value) for value in box)
                prepared.append(self._crop_and_resize(tensor, normalized))
                normalized_boxes.append(normalized)
            else:
                if box is not None and box != (0.0, 0.0, 1.0, 1.0):
                    raise ValueError("ROI boxes require an explicit active-crop flag")
                prepared.append(tensor)
                normalized_boxes.append((0.0, 0.0, 1.0, 1.0))

        patch_seqs, cos_list, sin_list, cu_list = [], [], [], [0]
        grid_shapes: list[tuple[int, int, int]] = []
        max_seqlen = 0

        with torch.no_grad():
            for tensor in prepared:
                c, frames, h, w = tensor.shape
                tubes = self.patch_embed(tensor.unsqueeze(0).to(torch.bfloat16))[0]  # [768, T, Hp, Wp]
                t_g, h_p, w_p = tubes.shape[1:]
                order_2d, pos_add, angles = self._build_grid_order_and_rope(t_g, h_p, w_p, device)
                seq = (
                    tubes.permute(1, 2, 3, 0)
                    .reshape(t_g, h_p * w_p, 768)[:, order_2d, :]
                    .reshape(-1, 768)
                )
                patch_seqs.append(seq + pos_add)
                cos_list.append(angles.cos().to(torch.bfloat16))
                sin_list.append(angles.sin().to(torch.bfloat16))
                cu_list.append(cu_list[-1] + seq.shape[0])
                max_seqlen = max(max_seqlen, seq.shape[0])
                grid_shapes.append((t_g, h_p // 2, w_p // 2))

            del prepared
            x = torch.cat(patch_seqs, dim=0)
            cos = torch.cat(cos_list, dim=0)
            sin = torch.cat(sin_list, dim=0)
            cu = torch.tensor(cu_list, dtype=torch.int32, device=device)
            del patch_seqs, cos_list, sin_list

            for block in self.blocks:
                x = block(x, cos, sin, cu, max_seqlen)
            del cos, sin, cu
        merged = self.merger(x)  # [sum(T*Hr*Wr), 1024]
        del x

        anchors_out, anchor_ep_out, anchor_visible_out = [], [], []
        coords_out, scales_out, ep_out, visible_out = [], [], [], []
        cursor = 0
        ah, aw = self.anchor_grid
        for idx, (t_g, hr, wr) in enumerate(grid_shapes):
            count = t_g * hr * wr
            item_slots = merged[cursor : cursor + count].reshape(t_g, hr, wr, 1024)
            cursor += count

            # Pool each temporal tubelet grid to ah x aw summary anchors (16 per frame pair, capped at 32)
            pooled = F.adaptive_avg_pool2d(
                item_slots.permute(0, 3, 1, 2).float(), (ah, aw)
            ).permute(0, 2, 3, 1)
            if t_g > 2:
                pooled = F.adaptive_avg_pool3d(
                    pooled.permute(3, 0, 1, 2).unsqueeze(0), (2, ah, aw)
                )[0].permute(1, 2, 3, 0)
            anchors_out.append(pooled.reshape(-1, 1024).to(torch.bfloat16))
            anchor_count = pooled.shape[0] * pooled.shape[1] * pooled.shape[2]
            anchor_ep_out.append(
                torch.full((anchor_count,), episode_ids[idx], dtype=torch.int32, device=device)
            )
            anchor_visible_out.append(
                torch.full((anchor_count,), first_visible[idx], dtype=torch.long, device=device)
            )

            box = normalized_boxes[idx]
            x0, y0, x1, y1 = box
            ts = (torch.arange(t_g, device=device, dtype=torch.float32) + 0.5) / max(t_g, 1)
            ys = y0 + (y1 - y0) * (torch.arange(hr, device=device, dtype=torch.float32) + 0.5) / hr
            xs = x0 + (x1 - x0) * (torch.arange(wr, device=device, dtype=torch.float32) + 0.5) / wr
            tt, yy, xx = torch.meshgrid(ts, ys, xs, indexing="ij")
            coords_out.append(torch.stack((tt, yy, xx), dim=-1).reshape(-1, 3))
            scale_val = 1 if (is_crop is not None and is_crop[idx]) else 0
            scales_out.append(torch.full((count,), scale_val, dtype=torch.long, device=device))
            ep_out.append(torch.full((count,), episode_ids[idx], dtype=torch.int32, device=device))
            visible_out.append(
                torch.full((count,), first_visible[idx], dtype=torch.long, device=device)
            )

        return SensoryOutput(
            anchors=torch.cat(anchors_out, dim=0),
            anchor_episode_ids=torch.cat(anchor_ep_out),
            anchor_first_visible=torch.cat(anchor_visible_out),
            slots=merged,
            coords=torch.cat(coords_out, dim=0),
            scale_ids=torch.cat(scales_out, dim=0),
            episode_ids=torch.cat(ep_out, dim=0),
            first_visible=torch.cat(visible_out, dim=0),
        )

    def load_parents(
        self,
        donor_dir: Path = DONOR_MODEL_DIR,
        merger_manifest_path: Path | None = None,
    ) -> None:
        from src import runtime_config as runtime

        if merger_manifest_path is None:
            merger_manifest_path = runtime.PARENT_MANIFEST
        device = self.pos_embed.weight.device
        manifest = json.loads(merger_manifest_path.read_text(encoding="utf-8"))[
            "visual_merger_parent"
        ]
        merger_path = Path(manifest["safetensors_path"])
        if not merger_path.is_file():
            raise FileNotFoundError(f"visual merger parent missing: {merger_path}")

        index = json.loads(
            (donor_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
        )
        weight_map = index["weight_map"]
        shards: dict[str, object] = {}
        try:

            def fetch(key: str) -> torch.Tensor:
                shard = weight_map[key]
                if shard not in shards:
                    shards[shard] = safe_open(
                        str(donor_dir / shard), framework="pt", device=str(device)
                    )
                return shards[shard].get_tensor(key).to(torch.bfloat16)

            with torch.no_grad():
                self.patch_embed.weight.copy_(fetch("model.visual.patch_embed.proj.weight"))
                self.patch_embed.bias.copy_(fetch("model.visual.patch_embed.proj.bias"))
                self.pos_embed.weight.copy_(fetch("model.visual.pos_embed.weight"))
                for idx, blk in enumerate(self.blocks):
                    p = f"model.visual.blocks.{idx}"
                    blk.norm1.weight.copy_(fetch(f"{p}.norm1.weight"))
                    blk.norm1.bias.copy_(fetch(f"{p}.norm1.bias"))
                    blk.norm2.weight.copy_(fetch(f"{p}.norm2.weight"))
                    blk.norm2.bias.copy_(fetch(f"{p}.norm2.bias"))
                    blk.qkv.weight.copy_(fetch(f"{p}.attn.qkv.weight"))
                    blk.qkv.bias.copy_(fetch(f"{p}.attn.qkv.bias"))
                    blk.proj.weight.copy_(fetch(f"{p}.attn.proj.weight"))
                    blk.proj.bias.copy_(fetch(f"{p}.attn.proj.bias"))
                    blk.fc1.weight.copy_(fetch(f"{p}.mlp.linear_fc1.weight"))
                    blk.fc1.bias.copy_(fetch(f"{p}.mlp.linear_fc1.bias"))
                    blk.fc2.weight.copy_(fetch(f"{p}.mlp.linear_fc2.weight"))
                    blk.fc2.bias.copy_(fetch(f"{p}.mlp.linear_fc2.bias"))
        finally:
            shards.clear()

        merger_sd = load_file(str(merger_path), device=str(device))
        cleaned = {
            k.removeprefix("visual.merger.").removeprefix("merger."): v.to(torch.bfloat16)
            for k, v in merger_sd.items()
        }
        self.merger.load_state_dict(cleaned, strict=True)
        self.patch_embed.requires_grad_(False)
        self.pos_embed.requires_grad_(False)
        self.blocks.requires_grad_(False)

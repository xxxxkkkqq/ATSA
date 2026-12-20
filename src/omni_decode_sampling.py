# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Exact greedy token IDs and top-two margins for finite CUDA logits.

This inference-only reduction replaces separate ``argmax`` and ``topk(2)``
passes. Inputs must contain finite values; that precondition is deliberately
not checked with a synchronizing device-to-host operation. No CPU fallback or
autograd implementation is provided.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _tile_top_two_kernel(
    LOGITS,
    TILE_MAX,
    TILE_ID,
    TILE_SECOND,
    ROW_STRIDE: tl.constexpr,
    VOCAB: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(
        LOGITS + row.to(tl.int64) * ROW_STRIDE + columns,
        columns < VOCAB,
        other=-float("inf"),
    ).to(tl.float32)
    maximum = tl.max(values, axis=0)
    winner = tl.min(tl.where(values == maximum, columns, 0x7FFFFFFF), axis=0)
    second = tl.max(tl.where(columns == winner, -float("inf"), values), axis=0)
    offset = row * TILES + tile
    tl.store(TILE_MAX + offset, maximum)
    tl.store(TILE_ID + offset, winner)
    tl.store(TILE_SECOND + offset, second)


@triton.jit
def _finish_top_two_kernel(
    TILE_MAX,
    TILE_ID,
    TILE_SECOND,
    TOKEN_IDS,
    MARGINS,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tiles = tl.arange(0, BLOCK)
    valid = tiles < TILES
    offsets = row * TILES + tiles
    maxima = tl.load(TILE_MAX + offsets, valid, other=-float("inf"))
    ids = tl.load(TILE_ID + offsets, valid, other=0x7FFFFFFF)
    seconds = tl.load(TILE_SECOND + offsets, valid, other=-float("inf"))
    maximum = tl.max(maxima, axis=0)
    winner = tl.min(tl.where(maxima == maximum, ids, 0x7FFFFFFF), axis=0)
    # All other tiles retain their maximum. Only the winning tile needs its
    # second value, so a tied maximum in any other tile gives an exact zero gap.
    second = tl.max(tl.where(ids == winner, seconds, maxima), axis=0)
    tl.store(TOKEN_IDS + row, winner.to(tl.int64))
    tl.store(MARGINS + row, maximum - second)


def argmax_with_margin(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return greedy token IDs and FP32 top-one minus top-two margins.

    ``logits`` must be a finite CUDA BF16 or FP32 tensor with shape
    ``[batch, vocab]``, ``vocab >= 2``, and a contiguous final dimension. Rows
    may be strided. Call from a no-grad inference context.

    IDs have dtype int64 and choose the lowest token ID on a tie, matching
    ``torch.argmax``. Margins have dtype FP32 and subtract after converting
    both selected values to FP32, matching ``logits.topk(2).values.float()``.
    Equal top values give a zero margin. Mixed signed-zero ties have the same
    numerical zero margin; ``topk`` does not specify their sign or tie order.
    Finite inputs can still produce an infinite margin on FP32 overflow.

    Both outputs have shape ``[batch]`` and are newly allocated. CUDA graph
    capture retains those allocations, so their pointers stay fixed on replay.
    """
    if not isinstance(logits, torch.Tensor) or logits.device.type != "cuda":
        raise ValueError("logits must be a CUDA tensor; no CPU fallback")
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must have shape [batch, vocab] with vocab >= 2")
    if logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(-1) != 1:
        raise ValueError("logits must be BF16 or FP32 with a contiguous last dimension")
    if torch.is_grad_enabled():
        raise ValueError("greedy decode sampling requires a no-grad inference context")

    batch, vocab = logits.shape
    token_ids = torch.empty((batch,), dtype=torch.int64, device=logits.device)
    margins = torch.empty((batch,), dtype=torch.float32, device=logits.device)
    if batch:
        block = 1024
        tiles = triton.cdiv(vocab, block)
        tile_max = torch.empty((batch, tiles), dtype=torch.float32, device=logits.device)
        tile_id = torch.empty((batch, tiles), dtype=torch.int32, device=logits.device)
        tile_second = torch.empty_like(tile_max)
        _tile_top_two_kernel[(batch, tiles)](
            logits, tile_max, tile_id, tile_second,
            logits.stride(0), vocab, tiles, block,
            num_warps=4, enable_fp_fusion=False,
        )
        _finish_top_two_kernel[(batch,)](
            tile_max, tile_id, tile_second, token_ids, margins,
            tiles, triton.next_power_of_2(tiles),
            num_warps=4, enable_fp_fusion=False,
        )
    return token_ids, margins

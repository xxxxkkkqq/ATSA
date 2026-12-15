#!/usr/bin/env python3
# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Pure-Text Variable-K SFT v3 Trainer (Occam's Razor Next-2 SFT).

Symmetric to `train_frontier_cpt_var_k.py` and `train_unified_rl.py`:
  - Pure `OmniLanguageEngine` (zero ViT/Whisper >2 GiB VRAM tax; preserves 28 multimodal
    bridge tensors from `--omni-bridge-parent` on checkpoint export).
  - Native `ATSA-RMS` (FP32) + `loop_step_embed` & `loop_anchor_logit` (FP32) + stratified
    Variable-K in {1, 2, 4} Pass-2 + Truncated BPTT + automatic chunked sweep for >16K.
  - Exact token-weighted gradient reduction across `grad_accum`:
        L_step = sum_m (M_m * L_bar_m) / sum_m M_m
    eliminating 3.4x-15x gradient distortion between dense math/Lean and sparse `<tool_call>` traces.
  - Unbiased 1-epoch global shuffle over pre-tokenized `sft_bin_v3` binary buckets + 10%
    `pt_cpt_core_fp` anti-forgetting replay.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torchao.optim import AdamW8bit

from src.core.blocks import build_packed_metadata
from src.core.ce_loss import build_sweep2_schedule, sharded_tied_ce_loss
from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.omni_core import OmniLanguageEngine
from src.omni_optimizer import bind_adamw8bit
from stages.stage2_omni_sft.train_frontier_cpt_var_k import (
    ShardTokenStream,
    build_eos_isolated_pt_batch,
)

DEFAULT_SFT_BIN_DIR = Path("/data/turing-language-lab/omni-modal/master-corpus-v1/sft_bin_v3")
DEFAULT_PT_REPLAY_DIR = Path("/data/turing-language-lab/omni-modal/master-corpus-v1/pt_cpt_core_fp")
DEFAULT_OMNI_BRIDGE_PARENT = Path("/data/turing-language-lab/omni-modal/parents/stage4b-agentic-v2-cov")
DEFAULT_EOS_ID = 248044


class BinarySFTBucketReader:
    """Unbiased 1-epoch global-shuffle reader over pre-tokenized `sft_bin_v3` binary buckets."""

    def __init__(
        self,
        bin_dir: Path,
        buckets: tuple[str, ...] = ("b_2k", "b_8k", "b_32k", "b_256k"),
        max_pack_tokens: int = 8192,
        seed: int = 2026,
    ) -> None:
        self.max_pack_tokens = int(max_pack_tokens)
        self.rng = random.Random(seed)
        self._mmaps: dict[str, tuple[np.memmap, np.memmap, np.ndarray]] = {}
        self._order: list[tuple[str, int]] = []
        for b in buckets:
            off_p = bin_dir / f"{b}.offsets.npy"
            ids_p = bin_dir / f"{b}.ids.bin"
            mask_p = bin_dir / f"{b}.mask.bin"
            if not (off_p.is_file() and ids_p.is_file() and mask_p.is_file()):
                continue
            offsets = np.load(off_p)
            n_eps = max(0, int(offsets.size) - 1)
            if n_eps == 0:
                continue
            ids_mm = np.memmap(ids_p, dtype=np.uint32, mode="r")
            mask_mm = np.memmap(mask_p, dtype=np.uint8, mode="r")
            self._mmaps[b] = (ids_mm, mask_mm, offsets)
            for idx in range(n_eps):
                self._order.append((b, idx))
        if not self._order:
            raise FileNotFoundError(f"No pre-tokenized SFT episodes found in {bin_dir}")
        self.rng.shuffle(self._order)
        self._cursor = 0

    def __len__(self) -> int:
        return len(self._order)

    def _next_episode(self) -> tuple[np.ndarray, np.ndarray]:
        if self._cursor >= len(self._order):
            self.rng.shuffle(self._order)
            self._cursor = 0
        b, idx = self._order[self._cursor]
        self._cursor += 1
        ids_mm, mask_mm, offsets = self._mmaps[b]
        s, e = int(offsets[idx]), int(offsets[idx + 1])
        return np.array(ids_mm[s:e], dtype=np.int64), np.array(mask_mm[s:e], dtype=np.bool_)

    def next_packed_batch(self) -> tuple[list[int], np.ndarray, np.ndarray]:
        """Pack short episodes up to `max_pack_tokens`; emit >max_pack_tokens episodes standalone."""
        ids_parts: list[np.ndarray] = []
        mask_parts: list[np.ndarray] = []
        lengths: list[int] = []
        total = 0
        while True:
            ep_ids, ep_mask = self._next_episode()
            n = int(ep_ids.size)
            if n < 2 or not ep_mask.any():
                continue
            if total == 0:
                ids_parts.append(ep_ids)
                mask_parts.append(ep_mask)
                lengths.append(n)
                total = n
                if total >= self.max_pack_tokens:
                    break
            elif total + n <= self.max_pack_tokens:
                ids_parts.append(ep_ids)
                mask_parts.append(ep_mask)
                lengths.append(n)
                total += n
            else:
                # Step cursor back 1 so this episode starts the next packed batch
                self._cursor = max(0, self._cursor - 1)
                break
        return lengths, np.concatenate(ids_parts), np.concatenate(mask_parts)


def prepare_shifted_sft_tensors(
    lengths: list[int],
    ids_np: np.ndarray,
    mask_np: np.ndarray,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Build causal next-token `(inp, tgt, pred_mask, shifted_lengths)` with zero cross-doc leak."""
    inp_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []
    pm_parts: list[np.ndarray] = []
    out_lens: list[int] = []
    pos = 0
    for n in lengths:
        ep_ids = ids_np[pos : pos + n]
        ep_mask = mask_np[pos : pos + n]
        pos += n
        if n < 2:
            continue
        inp_parts.append(ep_ids[:-1])
        tgt_parts.append(ep_ids[1:])
        pm_parts.append(ep_mask[1:])
        out_lens.append(n - 1)
    inp = torch.from_numpy(np.concatenate(inp_parts)).to(device=dev, dtype=torch.long)
    tgt = torch.from_numpy(np.concatenate(tgt_parts)).to(device=dev, dtype=torch.long)
    pm = torch.from_numpy(np.concatenate(pm_parts)).to(device=dev, dtype=torch.bool)
    return inp, tgt, pm, out_lens


def token_weighted_micro_scales(sup_counts: list[int]) -> list[float]:
    """Compute exact `M_m / sum_j M_j` scaling weights for unbiased token-level gradient reduction."""
    total = sum(max(0, int(c)) for c in sup_counts)
    if total <= 0:
        return [0.0 for _ in sup_counts]
    return [max(0, int(c)) / float(total) for c in sup_counts]


def save_sft_checkpoint(
    engine: OmniLanguageEngine,
    out_dir: Path,
    step: int,
    metrics: dict[str, Any],
    bridge_parent: Path | None = None,
) -> None:
    ckpt_dir = out_dir / f"step-{step:06d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = {
        f"engine.{k}": v.detach().cpu().contiguous()
        for k, v in engine.named_parameters()
    }
    preserved_bridge = 0
    if bridge_parent is not None and (bridge_parent / "model.safetensors").is_file():
        parent_state = load_file(str(bridge_parent / "model.safetensors"))
        for k, v in parent_state.items():
            if k.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")) and k not in state:
                state[k] = v.contiguous()
                preserved_bridge += 1
    tmp_model = ckpt_dir / "model.safetensors.tmp"
    save_file(state, str(tmp_model))
    os.replace(tmp_model, ckpt_dir / "model.safetensors")
    manifest = {
        "schema": CHECKPOINT_SCHEMA,
        "step": step,
        "model": {
            "file": "model.safetensors",
            "tensors": {
                k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                for k, v in state.items()
            },
            "preserved_multimodal_bridge_tensors": preserved_bridge,
        },
        "metrics": metrics,
    }
    tmp_manifest = ckpt_dir / "manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, ckpt_dir / "manifest.json")


def _count_shifted_supervised(lengths: list[int], mask_np: np.ndarray) -> int:
    total = 0
    pos = 0
    for n in lengths:
        if n >= 2:
            total += int(mask_np[pos + 1 : pos + n].sum())
        pos += n
    return total


@torch.no_grad()
def evaluate_sft_val(
    engine: OmniLanguageEngine,
    val_reader: BinarySFTBucketReader,
    dev: torch.device,
    max_batches: int = 16,
) -> dict[str, float]:
    engine.eval()
    prev_k = engine.sweep2_num_loops
    prev_chunk = engine.long_context_chunking
    losses: list[float] = []
    try:
        for _ in range(max_batches):
            lengths, ids_np, mask_np = val_reader.next_packed_batch()
            inp, tgt, pm, shifted_lens = prepare_shifted_sft_tensors(lengths, ids_np, mask_np, dev)
            if not bool(pm.any()):
                continue
            packed = build_packed_metadata(shifted_lens, dev)
            engine.sweep2_num_loops = 2
            engine.configure_long_context_chunking(inp.numel() > 16384)
            schedule = build_sweep2_schedule(packed, pm)
            h = engine.forward_packed(packed, schedule, input_ids=inp)
            loss, _ = sharded_tied_ce_loss(
                h[schedule.loss_subindices], tgt[pm], engine.core.embed_tokens.weight
            )
            losses.append(float(loss.item()))
    finally:
        engine.sweep2_num_loops = prev_k
        engine.configure_long_context_chunking(prev_chunk)
        engine.train()
    mean_loss = sum(losses) / max(1, len(losses))
    return {"val_loss_k2": mean_loss, "val_ppl_k2": math.exp(min(20.0, mean_loss))}


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-Text Variable-K SFT v3 Trainer")
    ap.add_argument("--init-checkpoint", type=Path, required=True)
    ap.add_argument("--omni-bridge-parent", type=Path, default=DEFAULT_OMNI_BRIDGE_PARENT)
    ap.add_argument("--sft-bin-dir", type=Path, default=DEFAULT_SFT_BIN_DIR)
    ap.add_argument("--pt-replay-dir", type=Path, default=DEFAULT_PT_REPLAY_DIR)
    ap.add_argument("--pt-replay-ratio", type=float, default=0.10)
    ap.add_argument("--eos-id", type=int, default=DEFAULT_EOS_ID)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-pack-tokens", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--proc-lr", type=float, default=2.0e-5)
    ap.add_argument("--mem-lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--bptt-loops", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    engine = OmniLanguageEngine().to(device=dev, dtype=torch.bfloat16)
    engine.gradient_checkpointing = True
    engine.memory.enable_rms_gate(init_gain=0.05)
    engine.core.controller.enable_loop_step_conditioning(max_loops=8, init_anchor_alpha=0.25)

    raw_state = load_file(str(args.init_checkpoint / "model.safetensors"))
    if any("sweep2_moe" in k for k in raw_state):
        engine.attach_sweep2_moe(num_experts=24, top_k=4, expert_dim=256)
        engine.sweep2_moe.to(device=dev, dtype=torch.bfloat16)

    lang_state = {
        (k[len("engine.") :] if k.startswith("engine.") else k): v
        for k, v in raw_state.items()
        if not k.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2."))
    }
    missing, unexpected = engine.load_state_dict(lang_state, strict=False)
    for pname in ("slot_code", "gate_weight", "gate_bias", "read_gate_weight", "read_gate_bias", "mem_gain"):
        p_obj = getattr(engine.memory, pname, None)
        if isinstance(p_obj, torch.nn.Parameter):
            p_obj.data = p_obj.data.to(device=dev, dtype=torch.float32)
    for pname in ("loop_step_embed", "loop_anchor_logit"):
        p_obj = getattr(engine.core.controller, pname, None)
        if isinstance(p_obj, torch.nn.Parameter):
            p_obj.data = p_obj.data.to(device=dev, dtype=torch.float32)
    print(
        f"Loaded {len(lang_state)} tensors from {args.init_checkpoint} "
        f"(missing={len(missing)}, unexpected={len(unexpected)})",
        flush=True,
    )

    mem_params, proc_params, base_params = [], [], []
    for name, p in engine.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("memory.") or "controller" in name:
            mem_params.append(p)
        elif "procedure" in name or "sweep2_moe" in name:
            proc_params.append(p)
        else:
            base_params.append(p)
    optimizer = bind_adamw8bit(
        AdamW8bit(
            [
                {"params": mem_params, "lr": args.mem_lr, "base_lr": args.mem_lr, "weight_decay": 0.0},
                {"params": proc_params, "lr": args.proc_lr, "base_lr": args.proc_lr, "weight_decay": 0.01},
                {"params": base_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.01},
            ]
        )
    )

    reader = BinarySFTBucketReader(
        args.sft_bin_dir, max_pack_tokens=args.max_pack_tokens, seed=args.seed
    )
    val_reader: BinarySFTBucketReader | None = None
    if (args.sft_bin_dir / "val.offsets.npy").is_file():
        val_reader = BinarySFTBucketReader(
            args.sft_bin_dir,
            buckets=("val",),
            max_pack_tokens=args.max_pack_tokens,
            seed=args.seed + 99,
        )
    pt_stream: ShardTokenStream | None = None
    if args.pt_replay_ratio > 0.0 and (args.pt_replay_dir / "manifest.json").is_file():
        pt_stream = ShardTokenStream(
            args.pt_replay_dir, split="train", seq_len=args.max_pack_tokens
        )
    rng = random.Random(args.seed + 17)
    k_cycle = (1, 2, 2, 4)
    engine.train()
    t_win = time.time()
    tok_win = 0

    for step in range(1, args.max_steps + 1):
        if step <= args.warmup_steps:
            lr_scale = step / max(1, args.warmup_steps)
        else:
            prog = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in optimizer.param_groups:
            new_lr = pg["base_lr"] * lr_scale
            if isinstance(pg["lr"], torch.Tensor):
                pg["lr"].fill_(new_lr)
            else:
                pg["lr"] = new_lr

        # Pre-fetch `grad_accum` micro-batches (SFT + optional 10% PT anti-forgetting replay)
        micros: list[tuple[str, Any]] = []
        sup_counts: list[int] = []
        for _ in range(args.grad_accum):
            if pt_stream is not None and rng.random() < args.pt_replay_ratio:
                chunk = pt_stream.next_chunk()
                micros.append(("pt", chunk))
                sup_counts.append(max(1, int(chunk.size) - 1))
            else:
                batch = reader.next_packed_batch()
                micros.append(("sft", batch))
                sup_counts.append(_count_shifted_supervised(batch[0], batch[2]))
        scales = token_weighted_micro_scales(sup_counts)

        optimizer.zero_grad(set_to_none=True)
        step_loss_weighted = 0.0
        for g_i, ((kind, payload), scale) in enumerate(zip(micros, scales)):
            if scale <= 0.0:
                continue
            if kind == "pt":
                arr_t = torch.from_numpy(payload).to(device=dev, dtype=torch.long)
                inp, tgt = arr_t[:-1], arr_t[1:]
                packed, pm = build_eos_isolated_pt_batch(inp, args.eos_id, dev)
            else:
                lengths, ids_np, mask_np = payload
                inp, tgt, pm, shifted_lens = prepare_shifted_sft_tensors(
                    lengths, ids_np, mask_np, dev
                )
                packed = build_packed_metadata(shifted_lens, dev)
            if not bool(pm.any()):
                continue
            k_micro = k_cycle[(step + g_i) % len(k_cycle)]
            if inp.numel() > 65536:
                k_micro = min(k_micro, 2)
            use_chunked = inp.numel() > 16384
            engine.sweep2_num_loops = k_micro
            engine.sweep2_bptt_loops = args.bptt_loops
            engine.configure_long_context_chunking(use_chunked)
            schedule = build_sweep2_schedule(packed, pm)
            h = engine.forward_packed(packed, schedule, input_ids=inp)
            loss_i, _ = sharded_tied_ce_loss(
                h[schedule.loss_subindices], tgt[pm], engine.core.embed_tokens.weight
            )
            (loss_i * scale).backward()
            step_loss_weighted += float(loss_i.item()) * scale
            tok_win += int(inp.numel())

        torch.nn.utils.clip_grad_norm_(engine.parameters(), 1.0)
        optimizer.step()
        if engine.sweep2_moe is not None:
            engine.sweep2_moe.update_load_balance_biases()

        if step % args.log_every == 0 or step == 1:
            dt = max(1e-6, time.time() - t_win)
            vram = torch.cuda.max_memory_allocated() / (1024**3)
            cur_lr = float(optimizer.param_groups[-1]["lr"])
            print(
                f"step={step}/{args.max_steps} loss={step_loss_weighted:.4f} "
                f"lr={cur_lr:.2e} sup_tok={sum(sup_counts)} "
                f"tok/s={tok_win / dt:,.0f} vram={vram:.2f}GiB",
                flush=True,
            )
            t_win = time.time()
            tok_win = 0

        val_metrics: dict[str, float] = {}
        if val_reader is not None and args.eval_every > 0 and step % args.eval_every == 0:
            val_metrics = evaluate_sft_val(engine, val_reader, dev)
            print(f"[val step={step}] {json.dumps(val_metrics)}", flush=True)

        if step % args.save_every == 0 or step == args.max_steps:
            save_sft_checkpoint(
                engine,
                args.out_dir,
                step,
                {"loss": step_loss_weighted, **val_metrics},
                bridge_parent=args.omni_bridge_parent,
            )


if __name__ == "__main__":
    main()

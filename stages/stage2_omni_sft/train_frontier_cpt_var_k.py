# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stage-1 Frontier CPT with ATSA-RMS + Variable-K Pass-2 Recurrence + 10% Replay + Max Speed."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torchao.optim import AdamW8bit

from src.core.blocks import PackedBatch, build_packed_metadata
from src.core.ce_loss import build_sweep2_schedule, sharded_tied_ce_loss
from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.omni_core import OmniLanguageEngine
from src.omni_data import _extract_episode_targets
from src.omni_optimizer import bind_adamw8bit
from src.sft_loss_mask import encode_assistant_only_episode

DEFAULT_INIT_CKPT = Path("/data/turing-language-lab/omni-modal/parents/stage4b-agentic-v2-cov")
DEFAULT_SHARDS_DIR = Path("/data/turing-language-lab/omni-modal/master-corpus-v1/pt_cpt_core_fp")
DEFAULT_REPLAY_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-2")
DEFAULT_OUT_DIR = Path("/data/turing-language-lab/omni-modal/frontier-cpt-var-k")
DEFAULT_EOS_ID = 248044


class ShardTokenStream:
    """Memory-mapped uint32 shard stream with zero host-RAM bloat."""

    def __init__(self, shards_dir: Path, split: str = "train", seq_len: int = 8192) -> None:
        manifest = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
        self.seq_len = int(seq_len)
        if split == "val":
            self.paths = [shards_dir / manifest["val_shard"]["file"]]
        else:
            self.paths = [shards_dir / s["file"] for s in manifest["train_shards"]]
        self._shard_i = 0
        self._offset = 0
        self._shard_lens = [int(np.memmap(p, dtype=np.uint32, mode="r").size) for p in self.paths]
        self._total_tokens = max(1, sum(self._shard_lens))
        self._mmap = np.memmap(self.paths[0], dtype=np.uint32, mode="r")

    def fast_forward(self, skip_chunks: int) -> None:
        """O(1) arithmetic fast-forward across memory-mapped shards (zero array allocations)."""
        if skip_chunks <= 0:
            return
        tok_skip = (int(skip_chunks) * (self.seq_len + 1)) % self._total_tokens
        rem = tok_skip
        for idx, slen in enumerate(self._shard_lens):
            if rem < slen:
                self._shard_i = idx
                self._offset = rem
                self._mmap = np.memmap(self.paths[idx], dtype=np.uint32, mode="r")
                return
            rem -= slen

    def next_chunk(self) -> np.ndarray:
        need = self.seq_len + 1
        out = np.empty(need, dtype=np.int64)
        filled = 0
        while filled < need:
            avail = len(self._mmap) - self._offset
            take = min(need - filled, avail)
            if take > 0:
                out[filled : filled + take] = self._mmap[self._offset : self._offset + take]
                self._offset += take
                filled += take
            if filled < need:
                self._shard_i = (self._shard_i + 1) % len(self.paths)
                self._offset = 0
                self._mmap = np.memmap(self.paths[self._shard_i], dtype=np.uint32, mode="r")
        return out


class SingleFileTokenStream:
    """Memory-mapped uint32 cyclic stream over a dedicated anchor shard (e.g. latest frontier papers)."""

    def __init__(self, bin_path: Path, seq_len: int = 8192, seed: int = 20261215) -> None:
        self.path = bin_path
        self.seq_len = int(seq_len)
        self._mmap = np.memmap(bin_path, dtype=np.uint32, mode="r")
        if len(self._mmap) < self.seq_len + 1:
            raise ValueError(f"Anchor shard {bin_path} too short ({len(self._mmap)} < {self.seq_len + 1})")
        rng = random.Random(seed + 1337)
        self._offset = rng.randint(0, len(self._mmap) - 1)

    def next_chunk(self) -> np.ndarray:
        need = self.seq_len + 1
        out = np.empty(need, dtype=np.int64)
        filled = 0
        total = len(self._mmap)
        while filled < need:
            avail = total - self._offset
            take = min(need - filled, avail)
            if take > 0:
                out[filled : filled + take] = self._mmap[self._offset : self._offset + take]
                self._offset += take
                filled += take
            if filled < need or self._offset >= total:
                self._offset = 0
        return out


class PriorReplayStream:
    """Streams masked text-only packed episodes from prior Phase-2 shards for anti-forgetting.

    Preserves exact per-episode `cu_seqlens` boundaries and `target_mask` so SFT replay
    episodes compute loss ONLY on model-generated assistant tokens (zero loss on system,
    user, tool definitions/outputs, or multimodal pad tokens).
    """

    def __init__(self, replay_dir: Path, seq_len: int = 8192, seed: int = 20261214) -> None:
        self.replay_dir = Path(replay_dir)
        self.seq_len = int(seq_len)
        self.rng = random.Random(seed + 777)
        db_path = self.replay_dir / "index.sqlite"
        if not db_path.is_file():
            raise FileNotFoundError(f"Missing index.sqlite in replay_dir={self.replay_dir}")

        con = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        try:
            shard_files = dict(
                con.execute("SELECT shard_id, filename FROM shards WHERE split='train'").fetchall()
            )
            by_shard: dict[str, list[tuple[int, int]]] = {}
            for sh_id, off, ln in con.execute(
                "SELECT shard_id, offset, length FROM episodes "
                "WHERE split='train' AND modality='text' AND targets > 0 AND length >= 2 AND length <= ?",
                (self.seq_len,),
            ):
                fname = shard_files.get(int(sh_id))
                if fname is not None:
                    by_shard.setdefault(str(fname), []).append((int(off), int(ln)))
        finally:
            con.close()

        self._shard_entries: list[tuple[str, list[tuple[int, int]]]] = sorted(by_shard.items())
        if not self._shard_entries:
            raise FileNotFoundError(f"No text train episodes <= {self.seq_len} in {self.replay_dir}")
        self._shard_order: list[int] = []
        self._cur_ids: torch.Tensor | None = None
        self._cur_mask: torch.Tensor | None = None
        self._cur_eps: list[tuple[int, int]] = []
        self._ep_cursor = 0

    def _load_next_shard(self) -> None:
        if not self._shard_order:
            self._shard_order = list(range(len(self._shard_entries)))
            self.rng.shuffle(self._shard_order)
        idx = self._shard_order.pop()
        fname, eps = self._shard_entries[idx]
        d = load_file(str(self.replay_dir / fname))
        self._cur_ids = d["input_ids"]
        self._cur_mask = d["target_mask"]
        self._cur_eps = list(eps)
        self.rng.shuffle(self._cur_eps)
        self._ep_cursor = 0

    def next_batch(self, dev: torch.device):
        """Pack text-only episodes up to `seq_len` preserving exact episode boundaries and `target_mask`."""
        while True:
            ep_ids: list[torch.Tensor] = []
            ep_masks: list[torch.Tensor] = []
            lengths: list[int] = []
            total = 0
            while total < self.seq_len:
                if self._cur_ids is None or self._ep_cursor >= len(self._cur_eps):
                    self._load_next_shard()
                off, ln = self._cur_eps[self._ep_cursor]
                if lengths and total + ln > self.seq_len:
                    break
                self._ep_cursor += 1
                assert self._cur_ids is not None and self._cur_mask is not None
                ep_ids.append(self._cur_ids[off : off + ln])
                ep_masks.append(self._cur_mask[off : off + ln])
                lengths.append(ln)
                total += ln
                if total >= int(self.seq_len * 0.85):
                    break

            flat_ids = torch.cat(ep_ids, dim=0).to(dtype=torch.long)
            flat_mask = torch.cat(ep_masks, dim=0).to(dtype=torch.bool)
            cu = [0]
            for ln in lengths:
                cu.append(cu[-1] + ln)
            pred_mask, targets = _extract_episode_targets(flat_ids, flat_mask, cu)
            if targets.numel() == 0:
                continue
            inp_gpu = flat_ids.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
            pred_gpu = pred_mask.pin_memory().to(dev, dtype=torch.bool, non_blocking=True)
            tgt_gpu = targets.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
            packed_b = build_packed_metadata(lengths, dev)
            schedule_b = build_sweep2_schedule(packed_b, pred_gpu)
            return inp_gpu, packed_b, schedule_b, tgt_gpu


class OldPTReplayStream:
    """Memory-mapped random-shard stream over general PT shards (e.g. MegaMath/FineMath/OpusDB)."""

    def __init__(
        self,
        shards_dir: Path,
        seq_len: int = 8192,
        seed: int = 20261215,
        start_shard: int = 15,
        end_shard: int = 26,
    ) -> None:
        manifest = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
        all_paths = [shards_dir / s["file"] for s in manifest["train_shards"]]
        sliced = all_paths[start_shard : end_shard + 1]
        self.paths = sliced if sliced else all_paths
        self.seq_len = int(seq_len)
        self.rng = random.Random(seed + 2026)
        self._mmaps = [np.memmap(p, dtype=np.uint32, mode="r") for p in self.paths]

    def next_chunk(self) -> np.ndarray:
        need = self.seq_len + 1
        mm = self.rng.choice(self._mmaps)
        max_off = max(0, len(mm) - need)
        off = self.rng.randint(0, max_off)
        return np.array(mm[off : off + need], dtype=np.int64)


class SFTv3ReplayStream:
    """Zero-RAM-bloat random-seek stream over SFT v3 (`b_2k`/`b_8k`) with strict assistant-only loss masking."""

    def __init__(
        self,
        sft_dir: Path,
        tokenizer_dir: Path,
        seq_len: int = 8192,
        seed: int = 20261215,
        buckets: tuple[str, ...] = ("train_b_2k.jsonl", "train_b_8k.jsonl"),
    ) -> None:
        from transformers import AutoTokenizer

        self.sft_dir = Path(sft_dir)
        self.seq_len = int(seq_len)
        self.rng = random.Random(seed + 9001)
        self.tok = AutoTokenizer.from_pretrained(
            str(tokenizer_dir), trust_remote_code=True, local_files_only=True
        )
        self._files: list[tuple[Path, int]] = []
        for bname in buckets:
            p = self.sft_dir / bname
            if p.is_file() and p.stat().st_size > 0:
                self._files.append((p, p.stat().st_size))
        if not self._files:
            raise FileNotFoundError(f"No SFT v3 bucket files found in {self.sft_dir}")
        self._handles = [p.open("rb") for p, _ in self._files]

    def _sample_episode(self):
        for _ in range(32):
            idx = self.rng.randrange(len(self._files))
            _, fsize = self._files[idx]
            fh = self._handles[idx]
            pos = self.rng.randint(0, max(0, fsize - 2))
            fh.seek(pos)
            if pos > 0:
                fh.readline()  # align to next full line
            raw = fh.readline()
            if not raw:
                fh.seek(0)
                raw = fh.readline()
            if not raw:
                continue
            try:
                rec = json.loads(raw.decode("utf-8", errors="replace"))
                msgs = rec.get("messages") or []
                ep = encode_assistant_only_episode(self.tok, msgs, forbid_explicit_cot=True)
            except Exception:
                continue
            ln = len(ep.input_ids)
            if 2 <= ln <= self.seq_len and any(ep.target_mask):
                return ep.input_ids, ep.target_mask
        raise RuntimeError(f"Failed to sample a valid SFT v3 episode from {self.sft_dir}")

    def next_batch(self, dev: torch.device):
        while True:
            ep_ids: list[torch.Tensor] = []
            ep_masks: list[torch.Tensor] = []
            lengths: list[int] = []
            total = 0
            while total < self.seq_len:
                ids_list, mask_list = self._sample_episode()
                ln = len(ids_list)
                if lengths and total + ln > self.seq_len:
                    break
                ep_ids.append(torch.tensor(ids_list, dtype=torch.long))
                ep_masks.append(torch.tensor(mask_list, dtype=torch.bool))
                lengths.append(ln)
                total += ln
                if total >= int(self.seq_len * 0.85):
                    break

            flat_ids = torch.cat(ep_ids, dim=0)
            flat_mask = torch.cat(ep_masks, dim=0)
            cu = [0]
            for ln in lengths:
                cu.append(cu[-1] + ln)
            pred_mask, targets = _extract_episode_targets(flat_ids, flat_mask, cu)
            if targets.numel() == 0:
                continue
            inp_gpu = flat_ids.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
            pred_gpu = pred_mask.pin_memory().to(dev, dtype=torch.bool, non_blocking=True)
            tgt_gpu = targets.pin_memory().to(dev, dtype=torch.long, non_blocking=True)
            packed_b = build_packed_metadata(lengths, dev)
            schedule_b = build_sweep2_schedule(packed_b, pred_gpu)
            return inp_gpu, packed_b, schedule_b, tgt_gpu


def _make_packed_batch(seq_len: int, dev: torch.device) -> tuple[PackedBatch, torch.Tensor]:
    is_start = torch.zeros(seq_len, device=dev, dtype=torch.bool)
    is_start[0] = True
    packed = PackedBatch(
        cu_seqlens_i32=torch.tensor([0, seq_len], device=dev, dtype=torch.int32),
        cu_seqlens_i64=torch.tensor([0, seq_len], device=dev, dtype=torch.int64),
        seq_idx=torch.zeros((1, seq_len), device=dev, dtype=torch.int32),
        positions=torch.arange(seq_len, device=dev, dtype=torch.int64),
        is_episode_start=is_start,
        max_seqlen=seq_len,
        cu_seqlens_host=(0, seq_len),
    )
    target_mask = torch.ones(seq_len, device=dev, dtype=torch.bool)
    return packed, target_mask


def build_eos_isolated_pt_batch(
    inp_1d: torch.Tensor, eos_id: int, dev: torch.device
) -> tuple[PackedBatch, torch.Tensor]:
    """Split a PT token chunk at `eos_id` boundaries so GDN/Attention/MemoryCell never bleed across documents,
    and mask `eos_id -> next_doc_first_token` phantom cross-document CE loss.
    """
    seq_len = int(inp_1d.numel())
    eos_pos = torch.nonzero(inp_1d == int(eos_id), as_tuple=False).flatten().tolist()
    lengths: list[int] = []
    prev = 0
    for pos in eos_pos:
        end = int(pos) + 1
        if end > prev:
            lengths.append(end - prev)
            prev = end
    if prev < seq_len:
        lengths.append(seq_len - prev)
    if not lengths:
        lengths = [seq_len]
    packed = build_packed_metadata(lengths, dev)
    pred_mask = inp_1d != int(eos_id)
    if not bool(pred_mask.any().item()):
        pred_mask = torch.ones(seq_len, device=dev, dtype=torch.bool)
    return packed, pred_mask


@torch.no_grad()
def evaluate_val_multi_k(
    engine: OmniLanguageEngine,
    fixed_val_chunks: list[np.ndarray],
    dev: torch.device,
    *,
    ks: tuple[int, ...] = (1, 2, 4),
    eos_id: int = DEFAULT_EOS_ID,
) -> dict[str, float]:
    engine.eval()
    results: dict[str, float] = {}
    for k in ks:
        engine.sweep2_num_loops = k
        engine.sweep2_early_stop_eps = 0.0
        losses = []
        for arr in fixed_val_chunks:
            inp = torch.from_numpy(arr[:-1]).to(dev, dtype=torch.long)
            tgt = torch.from_numpy(arr[1:]).to(dev, dtype=torch.long)
            packed, pred_mask = build_eos_isolated_pt_batch(inp, eos_id, dev)
            schedule = build_sweep2_schedule(packed, pred_mask)
            h = engine.forward_packed(packed, schedule, input_ids=inp)
            loss, _ = sharded_tied_ce_loss(h[schedule.loss_subindices], tgt[pred_mask], engine.core.embed_tokens.weight)
            losses.append(float(loss.item()))
        mean_loss = sum(losses) / max(len(losses), 1)
        results[f"val_loss_k{k}"] = round(mean_loss, 5)
        results[f"val_ppl_k{k}"] = round(math.exp(min(mean_loss, 20.0)), 3)
    engine.train()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 Frontier CPT with ATSA-RMS + Variable-K + Replay.")
    parser.add_argument("--init-checkpoint", type=Path, default=DEFAULT_INIT_CKPT)
    parser.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS_DIR)
    parser.add_argument("--anchor-bin", type=Path, default=None)
    parser.add_argument("--anchor-ratio", type=float, default=0.0)
    parser.add_argument("--replay-dir", type=Path, default=DEFAULT_REPLAY_DIR)
    parser.add_argument("--replay-ratio", type=float, default=0.10)
    parser.add_argument("--old-pt-dir", type=Path, default=None)
    parser.add_argument("--old-pt-ratio", type=float, default=0.0)
    parser.add_argument("--sft-v3-dir", type=Path, default=None)
    parser.add_argument("--sft-v3-ratio", type=float, default=0.0)
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path("/home/xkq/桌面/ATSA/models/qwen3.5-0.8b-base"),
    )
    parser.add_argument(
        "--omni-bridge-parent",
        type=Path,
        default=DEFAULT_INIT_CKPT,
        help="Parent checkpoint providing the 28 untouched multimodal bridge tensors for omni-checkpoint-v1 export.",
    )
    parser.add_argument("--eos-id", type=int, default=DEFAULT_EOS_ID)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--stream-offset-steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--mem-lr", type=float, default=3.0e-4)
    parser.add_argument("--proc-lr", type=float, default=3.0e-5)
    parser.add_argument("--min-lr", type=float, default=3.0e-6)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--bptt-loops", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda:0")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Fast non-chunked path at <= 8K; auto-chunking only if seq_len > 16384
    use_long_chunk = args.seq_len > 16384
    engine = OmniLanguageEngine(
        gradient_checkpointing=True, long_context_chunking=use_long_chunk
    ).to(device=dev, dtype=torch.bfloat16)
    engine.memory.enable_rms_gate(init_gain=0.05)
    engine.memory.to(device=dev)
    engine.sweep2_bptt_loops = args.bptt_loops

    # Auto-attach Sweep-2 MoE if present in parent checkpoint
    manifest_p = args.init_checkpoint / "manifest.json"
    if manifest_p.exists():
        m_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
        t_keys = m_obj.get("model", {}).get("tensors", {})
        if any("sweep2_moe" in k for k in t_keys):
            engine.attach_sweep2_moe(num_experts=24, top_k=4, expert_dim=256)
            engine.sweep2_moe.to(device=dev, dtype=torch.bfloat16)
            print("Attached Sweep-2 SubstepSwiGLUMoEBank (E=24, Top-4, d_exp=256)", flush=True)

    # Attach Pass-2 loop-step conditioning (zero-init loop_step_embed + learnable anchor gate)
    engine.core.controller.enable_loop_step_conditioning(max_loops=8, init_anchor_alpha=0.25)

    # Load engine.* language + sweep2_moe tensors directly (skipping multimodal vision/audio/reader tensors)
    raw_state = load_file(str(args.init_checkpoint / "model.safetensors"))
    lang_state = {}
    for k, v in raw_state.items():
        if k.startswith("engine."):
            lang_state[k[len("engine.") :]] = v
        elif not k.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")):
            lang_state[k] = v
    missing, unexpected = engine.load_state_dict(lang_state, strict=False)
    # Keep MemoryCell vector/scalar gate params & loop conditioning params in FP32 to prevent BF16 rounding stagnation
    # (keep projection.weight in BF16 to match F.linear(z.to(bfloat16), projection.weight)).
    for pname in ("slot_code", "gate_weight", "gate_bias", "read_gate_weight", "read_gate_bias", "mem_gain"):
        p_obj = getattr(engine.memory, pname, None)
        if isinstance(p_obj, torch.nn.Parameter):
            p_obj.data = p_obj.data.to(device=dev, dtype=torch.float32)
    for pname in ("loop_step_embed", "loop_anchor_logit"):
        p_obj = getattr(engine.core.controller, pname, None)
        if isinstance(p_obj, torch.nn.Parameter):
            p_obj.data = p_obj.data.to(device=dev, dtype=torch.float32)
    print(
        f"Warm-started {len(lang_state)} language+MoE tensors from {args.init_checkpoint} "
        f"(missing={len(missing)}, unexpected={len(unexpected)}, mem_gates=FP32)",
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
    param_groups = [
        {"params": mem_params, "lr": args.mem_lr, "base_lr": args.mem_lr, "weight_decay": 0.0},
        {"params": proc_params, "lr": args.proc_lr, "base_lr": args.proc_lr, "weight_decay": 0.01},
        {"params": base_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.01},
    ]
    optimizer = bind_adamw8bit(AdamW8bit(param_groups))
    train_stream = ShardTokenStream(args.shards_dir, split="train", seq_len=args.seq_len)
    # Stratified fixed validation subset across val_000.bin (apples-to-apples across every eval)
    val_manifest = json.loads((args.shards_dir / "manifest.json").read_text(encoding="utf-8"))
    val_mmap = np.memmap(args.shards_dir / val_manifest["val_shard"]["file"], dtype=np.uint32, mode="r")
    val_total = len(val_mmap)
    n_val_chunks = 8
    stride = max(1, (val_total - args.seq_len - 1) // n_val_chunks)
    fixed_val_chunks = [
        np.array(val_mmap[i * stride : i * stride + args.seq_len + 1], dtype=np.int64)
        for i in range(n_val_chunks)
    ]
    # Advance train stream in O(1) if resuming from start_step (or explicit stream_offset_steps)
    anchor_stream = (
        SingleFileTokenStream(args.anchor_bin, seq_len=args.seq_len, seed=args.seed)
        if args.anchor_bin is not None and args.anchor_ratio > 0.0 and args.anchor_bin.is_file()
        else None
    )
    replay_stream = (
        PriorReplayStream(args.replay_dir, seq_len=args.seq_len, seed=args.seed)
        if args.replay_ratio > 0.0 and args.replay_dir.exists()
        else None
    )
    old_pt_stream = (
        OldPTReplayStream(args.old_pt_dir, seq_len=args.seq_len, seed=args.seed)
        if args.old_pt_dir is not None and args.old_pt_ratio > 0.0 and args.old_pt_dir.is_dir()
        else None
    )
    sft_v3_stream = (
        SFTv3ReplayStream(args.sft_v3_dir, args.tokenizer_dir, seq_len=args.seq_len, seed=args.seed)
        if args.sft_v3_dir is not None and args.sft_v3_ratio > 0.0 and args.sft_v3_dir.is_dir()
        else None
    )
    p_old_sft = args.replay_ratio if replay_stream is not None else 0.0
    p_sft_v3 = args.sft_v3_ratio if sft_v3_stream is not None else 0.0
    p_old_pt = args.old_pt_ratio if old_pt_stream is not None else 0.0
    p_anchor = args.anchor_ratio if anchor_stream is not None else 0.0
    p_main = max(0.0, 1.0 - (p_old_sft + p_sft_v3 + p_old_pt + p_anchor))
    offset_steps = args.start_step if args.stream_offset_steps < 0 else args.stream_offset_steps
    if offset_steps > 0:
        skip_chunks = int(offset_steps * args.grad_accum * p_main)
        train_stream.fast_forward(skip_chunks)
        print(
            f"Resuming from step={args.start_step} (offset_steps={offset_steps}, O(1) fast-forwarded train_stream by {skip_chunks} chunks, p_main={p_main:.3f})",
            flush=True,
        )
    print(
        f"Data ready: shards={args.shards_dir.name}, seq_len={args.seq_len}, grad_accum={args.grad_accum} "
        f"({args.seq_len * args.grad_accum:,} tok/step), old_sft={p_old_sft:.3f}, "
        f"sft_v3={p_sft_v3:.3f}, old_pt={p_old_pt:.3f}, anchor={p_anchor:.3f}",
        flush=True,
    )

    # Stratified Variable-K schedule inside grad_accum (eliminates step-to-step gradient-norm jitter)
    k_cycle = (1, 2, 2, 4)
    t0 = time.time()
    t_win = t0
    tok_win = 0
    replay_micros = 0
    sft_v3_micros = 0
    old_pt_micros = 0
    anchor_micros = 0
    total_micros = 0
    engine.train()

    for step in range(args.start_step + 1, args.max_steps + 1):
        if step <= args.warmup_steps:
            scale = step / max(args.warmup_steps, 1)
        else:
            prog = (step - args.warmup_steps) / max(args.max_steps - args.warmup_steps, 1)
            min_ratio = args.min_lr / max(args.lr, 1e-12)
            scale = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            lr_pg = pg["base_lr"] * scale
            if isinstance(pg["lr"], torch.Tensor):
                pg["lr"].fill_(lr_pg)
            else:
                pg["lr"] = lr_pg
        lr_now = args.lr * scale

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        k_step = 2

        for micro_i in range(args.grad_accum):
            k_step = k_cycle[micro_i % len(k_cycle)]
            engine.sweep2_num_loops = k_step
            u = rng.random()
            if replay_stream is not None and u < p_old_sft:
                inp_b, packed_b, schedule_b, tgt_b = replay_stream.next_batch(dev)
                replay_micros += 1
            elif sft_v3_stream is not None and u < (p_old_sft + p_sft_v3):
                inp_b, packed_b, schedule_b, tgt_b = sft_v3_stream.next_batch(dev)
                sft_v3_micros += 1
            else:
                if old_pt_stream is not None and u < (p_old_sft + p_sft_v3 + p_old_pt):
                    arr = old_pt_stream.next_chunk()
                    old_pt_micros += 1
                elif anchor_stream is not None and u < (p_old_sft + p_sft_v3 + p_old_pt + p_anchor):
                    arr = anchor_stream.next_chunk()
                    anchor_micros += 1
                else:
                    arr = train_stream.next_chunk()
                t_cpu = torch.from_numpy(arr).pin_memory()
                t_gpu = t_cpu.to(dev, dtype=torch.long, non_blocking=True)
                inp_b, tgt_all = t_gpu[:-1], t_gpu[1:]
                packed_b, pred_mask_b = build_eos_isolated_pt_batch(inp_b, args.eos_id, dev)
                schedule_b = build_sweep2_schedule(packed_b, pred_mask_b)
                tgt_b = tgt_all[pred_mask_b]
            total_micros += 1
            h = engine.forward_packed(packed_b, schedule_b, input_ids=inp_b)
            sup_h = h[schedule_b.loss_subindices]
            loss, _ = sharded_tied_ce_loss(sup_h, tgt_b, engine.core.embed_tokens.weight)
            loss = loss / float(args.grad_accum)
            loss.backward()
            loss_accum += float(loss.item())

        torch.nn.utils.clip_grad_norm_(engine.parameters(), 1.0)
        optimizer.step()
        if engine.sweep2_moe is not None:
            engine.sweep2_moe.update_load_balance_biases()

        tok_win += args.seq_len * args.grad_accum

        if step % 10 == 0 or step == 1:
            now = time.time()
            dt = max(now - t_win, 1e-6)
            tps = tok_win / dt
            t_win = now
            tok_win = 0
            vram_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
            mem_gain_mean = float(engine.memory.mem_gain.detach().float().abs().mean().item())
            rep_pct = 100.0 * replay_micros / max(total_micros, 1)
            sft3_pct = 100.0 * sft_v3_micros / max(total_micros, 1)
            opt_pct = 100.0 * old_pt_micros / max(total_micros, 1)
            anc_pct = 100.0 * anchor_micros / max(total_micros, 1)
            extra = ""
            if sft_v3_stream is not None:
                extra += f" sft3={sft3_pct:.1f}%"
            if old_pt_stream is not None:
                extra += f" oldpt={opt_pct:.1f}%"
            if anchor_stream is not None:
                extra += f" anchor={anc_pct:.1f}%"
            print(
                f"step={step}/{args.max_steps} K={k_step} loss={loss_accum:.4f} "
                f"lr={lr_now:.2e} tok/s={tps:,.0f} vram={vram_gb:.2f}GiB "
                f"mem_gain={mem_gain_mean:.4f} replay={rep_pct:.1f}%{extra} elapsed={now-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0:
            val_metrics = evaluate_val_multi_k(engine, fixed_val_chunks, dev)
            print(f"[eval step={step}] {json.dumps(val_metrics)}", flush=True)

        if step % args.save_every == 0 or step == args.max_steps:
            ckpt_dir = args.out_dir / f"step-{step:06d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            tensors = {f"engine.{k}": v.detach().cpu().contiguous() for k, v in engine.named_parameters()}
            # Preserve untouched 28 multimodal bridge tensors so exported checkpoint is 100% omni-checkpoint-v1 compatible
            bridge_path = args.omni_bridge_parent / "model.safetensors" if args.omni_bridge_parent else None
            if bridge_path is not None and bridge_path.is_file():
                for bk, bv in load_file(str(bridge_path)).items():
                    if bk.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")) and bk not in tensors:
                        tensors[bk] = bv.contiguous()
            save_file(tensors, str(ckpt_dir / "model.safetensors"))
            (ckpt_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema": CHECKPOINT_SCHEMA,
                        "step": step,
                        "bptt_loops": args.bptt_loops,
                        "shards_dir": str(args.shards_dir),
                        "anchor_bin": str(args.anchor_bin) if args.anchor_bin else None,
                        "anchor_ratio": float(p_anchor),
                        "replay_ratio": float(p_old_sft),
                        "sft_v3_ratio": float(p_sft_v3),
                        "old_pt_ratio": float(p_old_pt),
                        "model": {
                            "file": "model.safetensors",
                            "tensors": {
                                k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                                for k, v in tensors.items()
                            },
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[save] {ckpt_dir} ({len(tensors)} tensors, schema={CHECKPOINT_SCHEMA})", flush=True)


if __name__ == "__main__":
    main()

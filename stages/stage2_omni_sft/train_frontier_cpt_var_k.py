# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stage-1 Frontier CPT with ATSA-RMS + Trajectory-Bank Variable-K + Zero-Truncation Multi-Length Bucketing."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torchao.optim import AdamW8bit

from src.core.ce_loss import build_sweep2_schedule, sharded_tied_ce_loss, token_weighted_micro_scales
from src.cpt_streams import (
    AnchorPaperStream,
    BucketedDocumentStream,
    DEFAULT_EOS_ID,
    OldPTReplayStream,
    PriorReplayStream,
    SFTv3ReplayStream,
    ShardTokenStream,
    build_eos_isolated_pt_batch,
)
from src import runtime_config as runtime
from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.omni_core import OmniLanguageEngine
from src.omni_optimizer import bind_adamw8bit, resume_config_with_rounding

DEFAULT_INIT_CKPT = runtime.PARENTS_ROOT / "stage4b-agentic-v2-cov"
DEFAULT_SHARDS_DIR = runtime.CPT_DIR
DEFAULT_REPLAY_DIR = runtime.PREPARED_V3_DIR / "phase-2"
DEFAULT_OUT_DIR = runtime.DATA_ROOT / "frontier-cpt-var-k"
DEFAULT_SEQ_SCHEDULE = "8192,8192,8192,16384,8192,32768,8192,16384,8192,65536"


def _validate_cpt_mix_ratios(
    *, replay_ratio: float, sft_v3_ratio: float, old_pt_ratio: float, anchor_ratio: float
) -> None:
    """Reject invalid mixture probabilities before any checkpoint or stream is opened."""
    ratios = {
        "replay_ratio": float(replay_ratio),
        "sft_v3_ratio": float(sft_v3_ratio),
        "old_pt_ratio": float(old_pt_ratio),
        "anchor_ratio": float(anchor_ratio),
    }
    if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in ratios.values()):
        raise ValueError("CPT replay mixture ratios must be finite values in [0, 1]")
    total = sum(ratios.values())
    if total > 1.0 + 1e-8:
        raise ValueError(f"CPT replay mixture ratios sum to {total:.6f}, exceeding 1.0")


def _load_cpt_language_state(
    engine: OmniLanguageEngine, lang_state: dict[str, torch.Tensor], *, exact_resume: bool = False
) -> tuple[list[str], list[str], int]:
    """Promote sensitive parameters before loading so checkpoint FP32 values are not BF16-rounded."""
    promoted_fp32 = engine.promote_precision_gates_fp32()
    missing, unexpected = engine.load_state_dict(lang_state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected tensors in CPT checkpoint: {unexpected[:8]}")
    # named_parameters saves the tied embedding only once.
    if exact_resume and (missing_params := set(missing) - {"core.lm_head.weight"}):
        raise RuntimeError(f"Missing tensors in CPT resume checkpoint: {sorted(missing_params)[:8]}")
    return list(missing), list(unexpected), int(promoted_fp32)


def _prepare_pt_chunk(arr: np.ndarray, eos_id: int, dev: torch.device):
    """Identify valid next-token pairs on the host, before transferring to the GPU."""
    if not np.any(arr[:-1] != eos_id):
        return None
    tokens = torch.as_tensor(arr, dtype=torch.long)
    packed, mask = build_eos_isolated_pt_batch(tokens[:-1], eos_id, dev)
    schedule = build_sweep2_schedule(packed, mask.to(dev), target_mask_cpu=mask.numpy())
    return tokens[:-1].to(dev), packed, schedule, tokens[1:][mask].to(dev)


@torch.no_grad()
def evaluate_val_multi_k(
    engine: OmniLanguageEngine,
    fixed_val_chunks: list[np.ndarray],
    dev: torch.device,
    *,
    ks: tuple[int, ...] = (1, 2, 4),
    eos_id: int = DEFAULT_EOS_ID,
) -> dict[str, float]:
    """Evaluate fixed 8K validation chunks on the exact unchunked path for apples-to-apples comparison."""
    prev_long = engine.long_context_chunking
    prev_grp = engine.source_checkpoint_group
    prev_loops = engine.sweep2_num_loops
    prev_eps = engine.sweep2_early_stop_eps
    was_training = engine.training
    batches = []
    for arr in fixed_val_chunks:
        batch = _prepare_pt_chunk(arr, eos_id, dev)
        if batch is not None:
            batches.append(batch)
    total_targets = sum(tgt.numel() for _, _, _, tgt in batches)
    if not total_targets:
        raise ValueError("CPT validation has no within-document targets")
    results: dict[str, float] = {}
    try:
        engine.configure_long_context_chunking(False, source_checkpoint_group=prev_grp)
        engine.eval()
        for k in ks:
            engine.sweep2_num_loops = k
            engine.sweep2_early_stop_eps = 0.0
            total_nll = 0.0
            for inp, packed, schedule, tgt in batches:
                h = engine.forward_packed(packed, schedule, input_ids=inp)
                loss, _ = sharded_tied_ce_loss(
                    h[schedule.loss_subindices], tgt, engine.core.embed_tokens.weight
                )
                total_nll += float(loss.item()) * tgt.numel()
            mean_loss = total_nll / total_targets
            results[f"val_loss_k{k}"] = round(mean_loss, 5)
            results[f"val_ppl_k{k}"] = round(math.exp(min(mean_loss, 20.0)), 3)
    finally:
        engine.sweep2_num_loops = prev_loops
        engine.sweep2_early_stop_eps = prev_eps
        engine.configure_long_context_chunking(prev_long, source_checkpoint_group=prev_grp)
        engine.train(was_training)
    return results


def _cpt_resume_config(args: argparse.Namespace) -> dict[str, Any]:
    excluded = {"start_step", "resume_checkpoint", "weights_only_resume"}
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in sorted(vars(args).items())
        if key not in excluded
    }


def _build_cpt_bucket_stream(
    shards_dir: Path,
    *,
    eos_id: int,
    seed: int,
    skip_tokens: int,
    state: dict[str, Any] | None = None,
) -> BucketedDocumentStream:
    if state is not None:
        inventory = state.get("inventory") if isinstance(state, dict) else None
        if not isinstance(inventory, dict) or type(inventory.get("skip_tokens")) is not int:
            raise ValueError("CPT bucket checkpoint is missing its original token offset")
        # Cursors index the buckets built at this offset, including their shuffled document order.
        skip_tokens = inventory["skip_tokens"]
    stream = BucketedDocumentStream(shards_dir, eos_id=eos_id, seed=seed, skip_tokens=skip_tokens)
    if state is not None:
        stream.load_state_dict(state)
    return stream


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage-1 Frontier CPT with ATSA-RMS + Trajectory-Bank Variable-K + Multi-Length Bucketing."
    )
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
        default=runtime.DONOR_DIR,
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
    parser.add_argument(
        "--seq-schedule",
        type=str,
        default=DEFAULT_SEQ_SCHEDULE,
        help="Comma-separated per-step sequence length cycle (constant tokens/step = seq_len * grad_accum).",
    )
    parser.add_argument(
        "--disable-length-bucketing",
        action="store_true",
        help="Fallback to fixed-window ShardTokenStream instead of EOS-intact BucketedDocumentStream.",
    )
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--weights-only-resume", action="store_true")
    parser.add_argument("--stream-offset-steps", type=int, default=-1)
    parser.add_argument("--rewarmup-steps", type=int, default=25)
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
    if args.start_step < 0 or args.max_steps < args.start_step:
        parser.error("steps must satisfy 0 <= start-step <= max-steps")
    try:
        _validate_cpt_mix_ratios(
            replay_ratio=args.replay_ratio,
            sft_v3_ratio=args.sft_v3_ratio,
            old_pt_ratio=args.old_pt_ratio,
            anchor_ratio=args.anchor_ratio,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.resume_checkpoint is not None:
        args.out_dir = args.resume_checkpoint.parent
    if args.start_step > 0 and args.resume_checkpoint is None and not args.weights_only_resume:
        parser.error("exact resume requires --resume-checkpoint; use --weights-only-resume only for an intentional reset")
    if args.resume_checkpoint is not None and args.start_step <= 0:
        parser.error("--resume-checkpoint requires a positive --start-step")
    if args.resume_checkpoint is not None and args.weights_only_resume:
        parser.error("--resume-checkpoint is exact resume; omit it for an explicit weights-only reset")

    runtime.configure_torch(torch, tf32=True)
    dev = torch.device("cuda:0")
    seed = int(args.seed)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    if args.start_step > 0 and args.weights_only_resume:
        print("Explicit weights-only resume: optimizer, streams, K-cycle and RNG are reset.", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    engine = OmniLanguageEngine(
        gradient_checkpointing=True, long_context_chunking=False
    ).to(device=dev, dtype=torch.bfloat16)
    engine.memory.enable_rms_gate(init_gain=0.05)
    engine.memory.to(device=dev)
    engine.sweep2_bptt_loops = args.bptt_loops
    engine.sweep2_unckpt_last_substeps = -1

    model_ckpt_dir = args.resume_checkpoint if args.resume_checkpoint is not None else args.init_checkpoint
    args.bf16_stochastic_round = True
    resume_manifest = None
    if args.resume_checkpoint is not None:
        manifest_path = model_ckpt_dir / "manifest.json"
        if not manifest_path.is_file():
            parser.error(f"Resume checkpoint has no manifest: {manifest_path}")
        resume_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if int(resume_manifest.get("step", -1)) != int(args.start_step):
            parser.error("resume manifest step does not match --start-step")
        saved_config = resume_config_with_rounding(resume_manifest.get("resume_config"))
        args.bf16_stochastic_round = saved_config["bf16_stochastic_round"]
        if saved_config != _cpt_resume_config(args):
            parser.error("CPT resume configuration changed; refuse exact resume")
    if args.start_step > 0 and not args.weights_only_resume and args.resume_checkpoint is None:
        parser.error("exact resume requires --resume-checkpoint")
    manifest_p = model_ckpt_dir / "manifest.json"
    raw_state_path = model_ckpt_dir / "model.safetensors"
    if not raw_state_path.is_file():
        parser.error(f"Model checkpoint file does not exist: {raw_state_path}")
    if manifest_p.exists():
        m_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
        t_keys = m_obj.get("model", {}).get("tensors", {})
        if any("sweep2_moe" in k for k in t_keys):
            engine.attach_sweep2_moe(num_experts=24, top_k=4, expert_dim=256)
            engine.sweep2_moe.to(device=dev, dtype=torch.bfloat16)
            print("Attached Sweep-2 SubstepSwiGLUMoEBank (E=24, Top-4, d_exp=256)", flush=True)

    engine.core.controller.enable_loop_step_conditioning(max_loops=8, init_anchor_alpha=0.25)
    engine.enable_loop_refinement(max_loops=8, init_bias=-2.2)

    raw_state = load_file(str(raw_state_path))
    lang_state = {}
    for k, v in raw_state.items():
        if k.startswith("engine."):
            lang_state[k[len("engine.") :]] = v
        elif not k.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")):
            lang_state[k] = v
    missing, unexpected, promoted_fp32 = _load_cpt_language_state(
        engine, lang_state, exact_resume=resume_manifest is not None
    )
    engine.to(device=dev)
    print(
        f"Warm-started {len(lang_state)} language+MoE tensors from {args.init_checkpoint} "
        f"(missing={len(missing)}, unexpected={len(unexpected)}, promoted_fp32_elems={promoted_fp32:,})",
        flush=True,
    )

    mem_params, proc_nodc_params, proc_wd_params, base_nodc_params, base_wd_params = [], [], [], [], []
    for name, p in engine.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".expert_bias"):
            continue
        is_nodc = p.ndim <= 1 or p.dtype == torch.float32 or "embed_tokens" in name
        if name.startswith("memory.") or "loop_" in name:
            mem_params.append(p)
        elif "controller" in name or "procedure" in name or "sweep2_moe" in name:
            if is_nodc:
                proc_nodc_params.append(p)
            else:
                proc_wd_params.append(p)
        else:
            if is_nodc:
                base_nodc_params.append(p)
            else:
                base_wd_params.append(p)

    raw_groups = [
        {"params": mem_params, "lr": args.mem_lr, "base_lr": args.mem_lr, "weight_decay": 0.0},
        {"params": proc_nodc_params, "lr": args.proc_lr, "base_lr": args.proc_lr, "weight_decay": 0.0},
        {"params": proc_wd_params, "lr": args.proc_lr, "base_lr": args.proc_lr, "weight_decay": 0.01},
        {"params": base_nodc_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.0},
        {"params": base_wd_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.01},
    ]
    param_groups = [g for g in raw_groups if g["params"]]
    optimizer = bind_adamw8bit(AdamW8bit(param_groups, bf16_stochastic_round=args.bf16_stochastic_round))

    loaded_opt_state = False
    resume_blob: dict[str, Any] | None = None
    latest_opt_path = args.out_dir / "optimizer_latest.pt"
    resume_opt_path = (
        args.resume_checkpoint / "optimizer.pt"
        if args.resume_checkpoint is not None
        else latest_opt_path
    )
    if args.start_step > 0 and not args.weights_only_resume:
        if not resume_opt_path.is_file():
            raise FileNotFoundError(f"exact resume requires {resume_opt_path}")
        opt_blob = torch.load(str(resume_opt_path), map_location="cpu", weights_only=False)
        if not isinstance(opt_blob, dict) or int(opt_blob.get("step", -1)) != int(args.start_step):
            raise ValueError("CPT optimizer checkpoint step does not match --start-step")
        required = {
            "version", "optimizer", "streams", "k_cursor", "python_rng_state",
            "torch_rng_state", "cuda_rng_states",
        }
        missing = sorted(required.difference(opt_blob))
        if missing or int(opt_blob.get("version", 0)) < 2:
            raise ValueError(f"CPT exact-resume checkpoint is incomplete: missing={missing}")
        if resume_manifest is None or opt_blob.get("config") != resume_manifest["resume_config"]:
            raise ValueError("CPT optimizer and manifest configurations differ")
        optimizer.load_state_dict(opt_blob["optimizer"])
        resume_blob = opt_blob
        loaded_opt_state = True
        torch.set_rng_state(opt_blob["torch_rng_state"])
        torch.cuda.set_rng_state_all(opt_blob["cuda_rng_states"])
        print(f"Restored exact AdamW8bit checkpoint step={args.start_step}", flush=True)

    val_manifest = json.loads((args.shards_dir / "manifest.json").read_text(encoding="utf-8"))
    val_mmap = np.memmap(args.shards_dir / val_manifest["val_shard"]["file"], dtype=np.uint32, mode="r")
    val_total = len(val_mmap)
    n_val_chunks = 8
    val_seq_len = 8192
    stride = max(1, (val_total - val_seq_len - 1) // n_val_chunks)
    fixed_val_chunks = [
        np.array(val_mmap[i * stride : i * stride + val_seq_len + 1], dtype=np.int64)
        for i in range(n_val_chunks)
    ]

    anchor_stream = (
        AnchorPaperStream(args.anchor_bin, eos_id=args.eos_id, seed=args.seed)
        if args.anchor_bin is not None and args.anchor_ratio > 0.0 and args.anchor_bin.is_file()
        else None
    )
    replay_stream = (
        PriorReplayStream(args.replay_dir, max_ep_len=65536, seed=args.seed)
        if args.replay_ratio > 0.0 and args.replay_dir.exists()
        else None
    )
    old_pt_stream = (
        OldPTReplayStream(args.old_pt_dir, seq_len=args.seq_len, seed=args.seed)
        if args.old_pt_dir is not None and args.old_pt_ratio > 0.0 and args.old_pt_dir.is_dir()
        else None
    )
    sft_v3_stream = (
        SFTv3ReplayStream(args.sft_v3_dir, args.tokenizer_dir, seed=args.seed)
        if args.sft_v3_dir is not None and args.sft_v3_ratio > 0.0 and args.sft_v3_dir.is_dir()
        else None
    )
    p_old_sft = args.replay_ratio if replay_stream is not None else 0.0
    p_sft_v3 = args.sft_v3_ratio if sft_v3_stream is not None else 0.0
    p_old_pt = args.old_pt_ratio if old_pt_stream is not None else 0.0
    p_anchor = args.anchor_ratio if anchor_stream is not None else 0.0
    p_main = max(0.0, 1.0 - (p_old_sft + p_sft_v3 + p_old_pt + p_anchor))

    offset_steps = 0 if resume_blob is not None else (
        args.start_step if args.stream_offset_steps < 0 else args.stream_offset_steps
    )
    skip_chunks = int(offset_steps * args.grad_accum * p_main) if offset_steps > 0 else 0
    skip_tokens = skip_chunks * args.seq_len

    stream_states: dict[str, Any] | None = None
    if resume_blob is not None:
        stream_states = resume_blob["streams"]
        expected_names = {"bucket", "legacy", "replay", "anchor", "old_pt", "sft_v3"}
        if not isinstance(stream_states, dict) or set(stream_states) != expected_names:
            raise ValueError("CPT exact-resume stream set is incomplete")
        if (stream_states["bucket"] is None) != args.disable_length_bucketing:
            raise ValueError("CPT bucket stream configuration changed across resume")

    if args.disable_length_bucketing:
        bucket_stream = None
        legacy_stream = ShardTokenStream(args.shards_dir, split="train", seq_len=args.seq_len)
        if skip_chunks > 0:
            legacy_stream.fast_forward(skip_chunks)
        seq_cycle = (args.seq_len,)
    else:
        legacy_stream = None
        bucket_stream = _build_cpt_bucket_stream(
            args.shards_dir,
            eos_id=args.eos_id,
            skip_tokens=skip_tokens,
            seed=args.seed,
            state=stream_states["bucket"] if stream_states is not None else None,
        )
        seq_cycle = tuple(int(x.strip()) for x in args.seq_schedule.split(",") if x.strip())
        if not seq_cycle:
            seq_cycle = (args.seq_len,)

    if resume_blob is not None:
        assert stream_states is not None
        for name, stream in (
            ("legacy", legacy_stream),
            ("replay", replay_stream), ("anchor", anchor_stream),
            ("old_pt", old_pt_stream), ("sft_v3", sft_v3_stream),
        ):
            state = stream_states[name]
            if (stream is None) != (state is None):
                raise ValueError(f"CPT {name} stream configuration changed across resume")
            if stream is not None:
                stream.load_state_dict(state)
        rng.setstate(resume_blob["python_rng_state"])
        torch.set_rng_state(resume_blob["torch_rng_state"])
        torch.cuda.set_rng_state_all(resume_blob["cuda_rng_states"])
        print("Restored CPT, replay, anchor, old-PT/SFT streams, K cycle and RNG", flush=True)

    seq_token_cursor = 0
    if resume_blob is not None:
        k_cursor = int(resume_blob["k_cursor"])
        seq_token_cursor = int(resume_blob["seq_token_cursor"])
        if k_cursor < 0 or not 0 <= seq_token_cursor < len(seq_cycle):
            raise ValueError("CPT checkpoint has an invalid K-cycle or sequence schedule cursor")
    else:
        k_cursor = 0

    step_token_budget = int(args.seq_len * args.grad_accum)
    if bucket_stream is not None:
        print(
            f"Resuming at step={args.start_step} (skip_tokens={bucket_stream.skip_tokens:,}, resume_shard={bucket_stream.resume_shard}, "
            f"resume_off={bucket_stream.resume_offset:,}) | Zero-truncation buckets: {bucket_stream.summary_str()}",
            flush=True,
        )
    print(
        f"Schedule ready: budget={step_token_budget:,} tok/step, seq_cycle={seq_cycle}, "
        f"old_sft={p_old_sft:.3f}, sft_v3={p_sft_v3:.3f}, old_pt={p_old_pt:.3f}, anchor={p_anchor:.3f}",
        flush=True,
    )

    k_cycle = (1, 2, 2, 4)
    prev_step_seq_len = args.seq_len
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

        steps_since_resume = step - args.start_step
        if args.start_step > 0 and not loaded_opt_state and args.rewarmup_steps > 0:
            if steps_since_resume <= args.rewarmup_steps:
                rw = 0.15 + 0.85 * (steps_since_resume / float(args.rewarmup_steps))
                scale *= rw

        for pg in optimizer.param_groups:
            lr_pg = pg["base_lr"] * scale
            if isinstance(pg["lr"], torch.Tensor):
                pg["lr"].fill_(lr_pg)
            else:
                pg["lr"] = lr_pg
        lr_now = args.lr * scale

        step_seq_len = seq_cycle[seq_token_cursor]
        step_grad_accum = max(1, step_token_budget // step_seq_len)
        seq_token_cursor = (seq_token_cursor + 1) % len(seq_cycle)

        if step_seq_len != prev_step_seq_len:
            torch.cuda.empty_cache()
        prev_step_seq_len = step_seq_len

        if step_seq_len <= 8192:
            engine.configure_long_context_chunking(False, source_checkpoint_group=6)
        elif step_seq_len >= 65536:
            engine.configure_long_context_chunking(True, source_checkpoint_group=8)
        else:
            engine.configure_long_context_chunking(True, source_checkpoint_group=6)

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        step_tokens = 0
        micros = []

        for _ in range(step_grad_accum):
            k_step = k_cycle[k_cursor % len(k_cycle)]
            k_cursor += 1
            u = rng.random()
            if replay_stream is not None and u < p_old_sft:
                batch = replay_stream.next_batch(dev, seq_len=step_seq_len)
                replay_micros += 1
            elif sft_v3_stream is not None and u < (p_old_sft + p_sft_v3):
                batch = sft_v3_stream.next_batch(dev, seq_len=step_seq_len)
                sft_v3_micros += 1
            elif old_pt_stream is not None and u < (p_old_sft + p_sft_v3 + p_old_pt):
                arr = old_pt_stream.next_chunk(seq_len=step_seq_len)
                batch = _prepare_pt_chunk(arr, args.eos_id, dev)
                old_pt_micros += 1
            elif anchor_stream is not None and u < (p_old_sft + p_sft_v3 + p_old_pt + p_anchor):
                batch = anchor_stream.next_batch(dev, seq_len=step_seq_len)
                anchor_micros += 1
            elif bucket_stream is not None:
                batch = bucket_stream.next_batch(dev, seq_len=step_seq_len)
            else:
                assert legacy_stream is not None
                arr = legacy_stream.next_chunk(seq_len=step_seq_len)
                batch = _prepare_pt_chunk(arr, args.eos_id, dev)

            total_micros += 1
            if batch is not None:
                micros.append((*batch, k_step))

        if not micros:
            raise ValueError(f"CPT step {step} has no within-document targets")
        micro_scales = token_weighted_micro_scales([tgt.numel() for _, _, _, tgt, _ in micros])
        for (inp_b, packed_b, schedule_b, tgt_b, k_step), micro_scale in zip(micros, micro_scales, strict=True):
            engine.sweep2_num_loops = k_step
            step_tokens += int(inp_b.numel())
            h = engine.forward_packed(packed_b, schedule_b, input_ids=inp_b)
            sup_h = h if schedule_b.loss_subindices.numel() == h.shape[0] else h[schedule_b.loss_subindices]
            del h
            loss, _ = sharded_tied_ce_loss(
                sup_h,
                tgt_b,
                engine.core.embed_tokens.weight,
                compute_accuracy=False,
                validate_targets=False,
            )
            if micro_scale != 1.0:
                loss = loss * micro_scale
            del sup_h
            loss.backward()
            loss_accum += float(loss.item())
            del inp_b, packed_b, schedule_b, tgt_b, loss

        if step_seq_len >= 65536:
            torch.cuda.empty_cache()

        if not math.isfinite(loss_accum):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"non-finite CPT loss at step {step}: {loss_accum}")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(engine.parameters(), 1.0).item())
        if not math.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"non-finite CPT gradient norm at step {step}: {grad_norm}")
        optimizer.step()
        if engine.sweep2_moe is not None:
            engine.sweep2_moe.update_load_balance_biases()

        tok_win += step_tokens

        if step % 10 == 0 or step == args.start_step + 1:
            now = time.time()
            dt = max(now - t_win, 1e-6)
            tps = tok_win / dt
            t_win = now
            tok_win = 0
            vram_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
            mem_gain_mean = float(engine.memory.mem_gain.detach().float().abs().mean().item())
            ref_bias = getattr(engine.core.controller, "loop_refine_bias", None)
            ref_gate = (
                float(torch.sigmoid(ref_bias[1:4].detach().float()).mean().item())
                if isinstance(ref_bias, torch.nn.Parameter)
                else 0.0
            )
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
                f"step={step}/{args.max_steps} L={step_seq_len // 1024}K K={k_step} loss={loss_accum:.4f} "
                f"gnorm={grad_norm:.2f} lr={lr_now:.2e} tok/s={tps:,.0f} vram={vram_gb:.2f}GiB "
                f"mem_gain={mem_gain_mean:.4f} ref_gate={ref_gate:.4f} replay={rep_pct:.1f}%{extra} elapsed={now-t0:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0:
            gc.collect()
            torch.cuda.empty_cache()
            val_metrics = evaluate_val_multi_k(engine, fixed_val_chunks, dev, eos_id=args.eos_id)
            print(f"[eval step={step}] {json.dumps(val_metrics)}", flush=True)

        if step % args.save_every == 0 or step == args.max_steps:
            ckpt_dir = args.out_dir / f"step-{step:06d}"
            if ckpt_dir.exists():
                raise FileExistsError(f"refusing to overwrite existing CPT checkpoint directory: {ckpt_dir}")
            staging_dir = args.out_dir / f".step-{step:06d}.tmp.{os.getpid()}"
            if staging_dir.exists():
                raise FileExistsError(f"CPT checkpoint staging path already exists: {staging_dir}")
            staging_dir.mkdir(parents=True)
            tensors = {f"engine.{k}": v.detach().cpu().contiguous() for k, v in engine.named_parameters()}
            bridge_path = args.omni_bridge_parent / "model.safetensors" if args.omni_bridge_parent else None
            if bridge_path is not None and bridge_path.is_file():
                for bk, bv in load_file(str(bridge_path)).items():
                    if bk.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")) and bk not in tensors:
                        tensors[bk] = bv.contiguous()
            save_file(tensors, str(staging_dir / "model.safetensors"))
            (staging_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema": CHECKPOINT_SCHEMA,
                        "step": step,
                        "resume_config": _cpt_resume_config(args),
                        "bptt_loops": args.bptt_loops,
                        "seq_schedule": list(seq_cycle),
                        "shards_dir": str(args.shards_dir),
                        "anchor_bin": str(args.anchor_bin) if args.anchor_bin else None,
                        "anchor_ratio": float(p_anchor),
                        "replay_ratio": float(p_old_sft),
                        "sft_v3_ratio": float(p_sft_v3),
                        "old_pt_ratio": float(p_old_pt),
                        "model": {
                            "file": "model.safetensors",
                            "tensors": {
                                key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                                for key, value in tensors.items()
                            },
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            optimizer_payload = {
                "version": 2,
                "step": step,
                "optimizer": optimizer.state_dict(),
                "streams": {
                    "bucket": bucket_stream.state_dict() if bucket_stream is not None else None,
                    "legacy": legacy_stream.state_dict() if legacy_stream is not None else None,
                    "replay": replay_stream.state_dict() if replay_stream is not None else None,
                    "anchor": anchor_stream.state_dict() if anchor_stream is not None else None,
                    "old_pt": old_pt_stream.state_dict() if old_pt_stream is not None else None,
                    "sft_v3": sft_v3_stream.state_dict() if sft_v3_stream is not None else None,
                },
                "k_cursor": int(k_cursor),
                "seq_token_cursor": int(seq_token_cursor),
                "python_rng_state": rng.getstate(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": torch.cuda.get_rng_state_all(),
                "config": _cpt_resume_config(args),
            }
            torch.save(optimizer_payload, str(staging_dir / "optimizer.pt"))
            staging_dir.replace(ckpt_dir)
            optimizer_tmp = args.out_dir / f".optimizer_latest.tmp.{os.getpid()}"
            torch.save(optimizer_payload, str(optimizer_tmp))
            optimizer_tmp.replace(latest_opt_path)
            print(
                f"[save] {ckpt_dir} ({len(tensors)} tensors, schema={CHECKPOINT_SCHEMA}) + exact optimizer/stream state",
                flush=True,
            )


if __name__ == "__main__":
    main()

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CUDA/BF16 inference entrypoint for the ATSA Omni-Modal stack.

Reuses the training model construction, parent restoration, packed dataloader,
streaming configuration and exact sharded head are reused directly.  Inference
removes optimizer/backward/activation checkpointing; it does not replace the
trained architecture or its FlashAttention/FLA kernels.

Examples::

    python -B tools/infer_omni_modal.py generate --prompt '17 + 25 = ?'
    python -B tools/infer_omni_modal.py benchmark --data-dir /path/to/packed/data

Generation can retain convolution/GDN, attention and FP32 Memory state with
``--decode-cache incremental``. Greedy ``--cuda-graph`` additionally captures the
fixed-batch step. The default complete-prefix path remains a numerical reference;
packed inference and autoregressive output throughput are reported separately.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Shared training/checkpoint configuration from phase_trainer_common.
from src.phase_trainer_common import (  # noqa: E402
    DEFAULT_DONOR_DIR,
    DEFAULT_PARENT_MANIFEST,
    DEFAULT_WHISPER_DIR,
    load_warmstart_model_weights,
)
from src import runtime_config as runtime  # noqa: E402
from src.omni_inference import DEFAULT_VERIFY_MARGIN  # noqa: E402

DEFAULT_CHECKPOINT_DIR = runtime.PARENT_CHECKPOINT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "evaluate", "benchmark"))
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--parent-manifest", type=Path, default=DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=DEFAULT_WHISPER_DIR)
    parser.add_argument("--sweep2-workspaces", type=int, choices=(1,), default=None)
    parser.add_argument("--pass2-loops", type=int, default=1, help="Maximum Pass-2 recurrence depth K.")
    parser.add_argument("--early-stop-eps", type=float, default=0.0, help="Per-token relative state-delta convergence threshold (0 runs exact K).")
    parser.add_argument("--adaptive-k", action="store_true", help="Enable calibrated Adaptive-K recurrence (K<=4, early_stop_eps=0.025).")
    parser.add_argument("--long-context-chunking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--source-checkpoint-group", type=int, default=4)
    parser.add_argument("--sweep1-token-chunk", type=int, default=8192)
    parser.add_argument("--memory-scan-chunk", type=int, default=16384)
    parser.add_argument("--prompt", action="append", default=[])
    parser.add_argument("--prompt-file", type=Path, default=None)
    parser.add_argument("--system", default=None)
    parser.add_argument("--raw-prompt", action="store_true", help="Input is already serialized, including assistant prefix.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--optimize-generation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--decode-cache", choices=("none", "incremental", "prefix_speculative"), default="none",
                        help="Generation state: none is complete-prefix, incremental is cached draft, prefix_speculative verifies cached blocks with complete-prefix reference.")
    parser.add_argument("--speculative-block-size", type=int, default=8,
                        help="Draft tokens per exact complete-prefix speculative verification block.")
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=False,
                        help="Capture the incremental greedy step; setup is included in generation timing.")
    parser.add_argument("--logits-dtype", choices=("bf16", "fp32"), default="bf16",
                        help="Output-head logits precision; model weights and activations remain BF16.")
    parser.add_argument("--fused-norms", action=argparse.BooleanOptionalAction, default=False,
                        help="Fuse incremental Source, Controller, MLP and norm/RoPE kernels while retaining BF16 intermediate rounding; requires --decode-cache incremental.")
    parser.add_argument("--verify-greedy", choices=("none", "adaptive", "always"), default="none",
                        help="Verify incremental greedy tokens against complete-prefix inference: adaptive uses a top-two-logit margin heuristic; always checks every token against the reference.")
    parser.add_argument("--verify-margin", type=float, default=DEFAULT_VERIFY_MARGIN,
                        help=f"Nonnegative top-two-logit gap threshold for adaptive greedy verification (default: {DEFAULT_VERIFY_MARGIN}).")
    parser.add_argument("--reference-backend", choices=("original", "shared_archive"), default="shared_archive",
                        help="Verification implementation; shared_archive reuses identical KV projections within each complete-prefix check.")
    parser.add_argument("--packed-kv-projection", action=argparse.BooleanOptionalAction, default=True,
                        help="Pack the five incremental Sweep K/V projections into one batched GEMM.")
    parser.add_argument(
        "--dense-token-limit", type=int, default=8192,
        help="Use the existing nonchunked forward for generation batches up to this token count; 0 keeps streaming.",
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--max-batches", type=int, default=8)
    parser.add_argument("--max-batch-tokens", type=int, default=8192)
    parser.add_argument("--max-batch-images", type=int, default=40)
    parser.add_argument("--max-batch-videos", type=int, default=8)
    parser.add_argument("--max-batch-audios", type=int, default=24)
    parser.add_argument("--max-batch-episodes", type=int, default=64)
    parser.add_argument("--max-image-dim", type=int, default=896)
    parser.add_argument("--max-video-dim", type=int, default=448)
    parser.add_argument("--benchmark-warmup", type=int, default=1)
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    parser.add_argument("--compare-training", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--unit", default=None)
    parser.add_argument("--maximum", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.unit is None) != (args.maximum is None):
        parser.error("--unit and --maximum must be provided together")
    if args.maximum is not None and args.maximum <= 0:
        parser.error("--maximum must be positive")
    positive_fields = (
        "pass2_loops", "source_checkpoint_group", "sweep1_token_chunk", "memory_scan_chunk", "max_new_tokens",
        "max_batches", "max_batch_images", "max_batch_videos", "max_batch_audios", "max_batch_episodes",
        "benchmark_repeats",
    )
    if any(getattr(args, field) < 1 for field in positive_fields):
        parser.error("chunk sizes, batch limits and repeat counts must be positive")
    if not math.isfinite(args.early_stop_eps) or args.early_stop_eps < 0.0:
        parser.error("--early-stop-eps must be finite and nonnegative")
    if args.adaptive_k:
        from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS

        if args.pass2_loops == 1:
            args.pass2_loops = 4
        if args.early_stop_eps == 0.0:
            args.early_stop_eps = DEFAULT_ADAPTIVE_STOP_EPS
    if args.max_batch_tokens < 2 or args.max_image_dim < 32 or args.max_video_dim < 32:
        parser.error("--max-batch-tokens must be >= 2 and image/video dimensions >= 32")
    if args.benchmark_warmup < 0:
        parser.error("--benchmark-warmup must be nonnegative")
    if args.dense_token_limit < 0:
        parser.error("--dense-token-limit must be nonnegative")
    if args.cuda_graph and (args.decode_cache != "incremental" or args.temperature > 1e-5):
        parser.error("--cuda-graph requires --decode-cache incremental and greedy temperature")
    if args.speculative_block_size < 1:
        parser.error("--speculative-block-size must be positive")
    if args.decode_cache == "prefix_speculative" and args.temperature > 1e-5:
        parser.error("--decode-cache prefix_speculative requires greedy temperature")
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        parser.error("--temperature must be finite and nonnegative")
    if not math.isfinite(args.verify_margin) or args.verify_margin < 0.0:
        parser.error("--verify-margin must be finite and nonnegative")
    if args.verify_greedy != "none" and (args.decode_cache != "incremental" or args.temperature > 1e-5):
        parser.error("--verify-greedy requires --decode-cache incremental and greedy temperature")
    if args.fused_norms and args.decode_cache != "incremental":
        parser.error("--fused-norms requires --decode-cache incremental")
    if not math.isfinite(args.top_p) or not 0.0 < args.top_p <= 1.0:
        parser.error("--top-p must be in (0, 1]")
    if args.mode == "generate" and not args.prompt and args.prompt_file is None:
        parser.error("generate requires --prompt or --prompt-file")
    if args.mode in ("evaluate", "benchmark") and args.data_dir is None:
        parser.error("evaluate/benchmark requires --data-dir")
    return args


def checkpoint_workspaces(checkpoint_dir: Path, override: int | None = None) -> int:
    if override is not None:
        if override != 1:
            raise ValueError("OmniLanguageEngine only supports single-workspace Sweep-2 (sweep2_workspaces=1)")
        return override
    manifest = json.loads((checkpoint_dir / "manifest.json").read_text(encoding="utf-8"))
    value = (manifest.get("contract") or {}).get("sweep2_workspaces", 1)
    if type(value) is not int or value != 1:
        raise ValueError("checkpoint sweep2_workspaces must be 1")
    return value


def _maybe_attach_checkpoint_moe(checkpoint_dir: Path, engine: Any) -> None:
    from types import SimpleNamespace
    from src.phase_trainer_common import maybe_attach_checkpoint_moe

    dev = next(engine.parameters()).device
    maybe_attach_checkpoint_moe(checkpoint_dir, SimpleNamespace(engine=engine), device=dev)
    if getattr(engine, "sweep2_moe", None) is not None:
        engine.sweep2_moe.bias_lr = 0.0


def load_model(args: argparse.Namespace) -> Any:
    """Use the construction and warm-start block from phase_trainer_common."""
    import torch
    from src.omni_audio import OmniAudioBranch
    from src.omni_core import load_language_parent_engine
    from src.omni_model import OmniModalModel
    from src.omni_vision import OmniVisionBranch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Omni inference requires BF16-capable CUDA; no CPU fallback")
    device = torch.device("cuda:0")
    engine = load_language_parent_engine(
        manifest_path=args.parent_manifest,
        device=str(device),
        long_context_chunking=args.long_context_chunking,
    )
    engine.configure_long_context_chunking(
        args.long_context_chunking,
        source_checkpoint_group=args.source_checkpoint_group,
        sweep1_token_chunk=args.sweep1_token_chunk,
        memory_scan_chunk=args.memory_scan_chunk,
    )
    vision = OmniVisionBranch().to(device=device)
    vision.load_parents(donor_dir=args.donor_dir, merger_manifest_path=args.parent_manifest)
    audio = OmniAudioBranch(whisper_dir=args.whisper_dir).to(device=device)
    omni = OmniModalModel(engine=engine, vision=vision, audio=audio).to(device=device)
    _maybe_attach_checkpoint_moe(args.checkpoint_dir, engine)
    load_warmstart_model_weights(args.checkpoint_dir, omni)
    workspaces = checkpoint_workspaces(args.checkpoint_dir, args.sweep2_workspaces)
    engine.sweep2_workspaces = workspaces
    engine.sweep2_num_loops = int(args.pass2_loops)
    engine.sweep2_early_stop_eps = float(args.early_stop_eps)
    engine.gradient_checkpointing = False
    omni.eval()
    omni.requires_grad_(False)
    return omni


def serialize_prompt(text: str, system: str | None = None) -> str:
    prefix = f"<|im_start|>system\n{system}<|im_end|>\n" if system is not None else ""
    return prefix + f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def run_generate(args: argparse.Namespace, omni: Any) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from src.omni_inference import generate_batch
    from src.phase_trainer_common import resolve_chat_stop_ids

    tokenizer = AutoTokenizer.from_pretrained(str(args.donor_dir), trust_remote_code=True, local_files_only=True)
    texts = list(args.prompt)
    if args.prompt_file is not None:
        texts.append(args.prompt_file.read_text(encoding="utf-8"))
    serialized = texts if args.raw_prompt else [serialize_prompt(text, args.system) for text in texts]
    prompt_ids = [tokenizer.encode(text, add_special_tokens=False) for text in serialized]
    stop_ids, _ = resolve_chat_stop_ids(tokenizer)
    if args.decode_cache == "prefix_speculative":
        from src.omni_inference import generate_prefix_speculative

        result = generate_prefix_speculative(
            omni, prompt_ids, max_new_tokens=args.max_new_tokens, stop_ids=stop_ids,
            block_size=args.speculative_block_size, logits_dtype=args.logits_dtype,
        )
    else:
        result = generate_batch(
            omni, prompt_ids, max_new_tokens=args.max_new_tokens, stop_ids=stop_ids,
            temperature=args.temperature, top_p=args.top_p,
            optimize=args.optimize_generation, dense_token_limit=args.dense_token_limit,
            decode_cache=args.decode_cache, cuda_graph=args.cuda_graph,
            logits_dtype=args.logits_dtype, fused_norms=args.fused_norms,
            verify_greedy=args.verify_greedy, verify_margin=args.verify_margin,
            reference_backend=args.reference_backend,
            packed_kv_projection=args.packed_kv_projection,
        )
    result["responses"] = [
        tokenizer.decode(ids[:-1] if ids and ids[-1] in stop_ids else ids, skip_special_tokens=False)
        for ids in result["token_ids"]
    ]
    return result


def run_packed(args: argparse.Namespace, omni: Any) -> dict[str, Any]:
    import torch
    from src.omni_data import OmniShardDataset
    from src.omni_inference import benchmark_packed_batch, packed_inference_loss

    device = torch.device("cuda:0")
    dataset = OmniShardDataset(
        args.data_dir, split=args.split,
        max_batch_tokens=args.max_batch_tokens,
        max_batch_images=args.max_batch_images,
        max_batch_videos=args.max_batch_videos,
        max_batch_audios=args.max_batch_audios,
        max_batch_episodes=args.max_batch_episodes,
        max_image_dim=args.max_image_dim,
        max_video_dim=args.max_video_dim,
        whisper_dir=args.whisper_dir,
        seed=args.seed,
    )
    batches = []
    total_loss = 0.0
    total_correct = total_targets = total_input = 0
    seconds = 0.0
    iterator = dataset.iter_batches(device, shuffle=False, infinite=False, prefetch=0, decode_workers=1)
    try:
        for batch_idx, batch in enumerate(iterator):
            if args.mode == "benchmark":
                row = benchmark_packed_batch(
                    omni, batch, device=device, warmup=args.benchmark_warmup,
                    repeats=args.benchmark_repeats, compare_training=args.compare_training,
                )
                row["batch"] = batch_idx
                batches.append(row)
                print(json.dumps({"event": "benchmark_batch", **row}, allow_nan=False), flush=True)
            else:
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                loss, nt, correct = packed_inference_loss(omni, batch, device)
                torch.cuda.synchronize(device)
                seconds += time.perf_counter() - started
                total_loss += float(loss.item()) * nt
                total_targets += nt
                total_correct += correct
                total_input += int(batch["input_ids"].numel())
                del loss
            if batch_idx + 1 >= args.max_batches:
                break
    finally:
        iterator.close()
        dataset.close()
    if args.mode == "benchmark":
        if not batches:
            raise ValueError("selected dataset split contains no batches")
        return {"batches": batches, "batch_count": len(batches)}
    if not total_targets:
        raise ValueError("selected dataset split contains no supervised targets")
    return {
        "loss": total_loss / total_targets,
        "accuracy": total_correct / total_targets,
        "input_tokens": total_input,
        "target_tokens": total_targets,
        "seconds": seconds,
        "input_tokens_per_s": total_input / seconds,
        "target_tokens_per_s": total_targets / seconds,
        "includes_head_and_ce": True,
        "includes_dataloader": False,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "checkpoint_dir": str(args.checkpoint_dir),
        "long_context_chunking": args.long_context_chunking,
        "source_checkpoint_group": args.source_checkpoint_group,
        "sweep1_token_chunk": args.sweep1_token_chunk,
        "memory_scan_chunk": args.memory_scan_chunk,
        "sweep2_workspaces_override": args.sweep2_workspaces,
        "speculative_block_size": args.speculative_block_size,
        "source_entry": "src/phase_trainer_common.py",
        "forward": "OmniModalModel.forward_packed",
        "cuda_only": True,
        "dtype": "bfloat16",
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, "mode": args.mode, "config": config}))
        return 0
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    omni = load_model(args)
    config["sweep2_workspaces"] = omni.engine.sweep2_workspaces
    result = run_generate(args, omni) if args.mode == "generate" else run_packed(args, omni)
    payload = {"mode": args.mode, "config": config, **result}
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

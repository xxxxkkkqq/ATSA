# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Stage 2C: Full 1-epoch (759.54M input tokens) 3-stage Sparse MoE Upcycling (`U1 -> U2 -> U3`).

Stages:
  1. stage1-u1-32k  (phase-2b-32k,  max_batch_tokens=32768,  100% 1-epoch = 268.87M tokens)
  2. stage2-u2-64k  (phase-2b-64k,  max_batch_tokens=65536,  100% 1-epoch = 199.54M tokens)
  3. stage3-u3-256k (phase-2b-256k, max_batch_tokens=262144, 100% 1-epoch = 291.13M tokens)

Warm-starts Stage 1 from `parents/phase2b-agent-2500` with zero-initialized `down_proj`
on `SubstepSwiGLUMoEBank` (E=24, Top-4, d_exp=256, +94.4M expert parameters), then carries
trained weights, auxiliary-loss-free `expert_bias`, and `AdamW8bit` moments seamlessly
across U1 -> U2 -> U3 with C0-continuous asymmetric cosine learning-rate decay.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src import runtime_config as runtime  # noqa: E402
from src.phase_trainer_common import (  # noqa: E402
    DEFAULT_DONOR_DIR,
    DEFAULT_PARENT_MANIFEST,
    DEFAULT_WHISPER_DIR,
    build_omni_modal_model,
    build_optimizer,
    compute_phase12_loss,
    configure_phase_parameters,
    load_warmstart_model_weights,
)
import eval_harness as harness  # noqa: E402
from planner import (  # noqa: E402
    ON_THE_FLY_KV_THRESHOLD,
    STAGES,
    UpcycleStageSpec,
    cosine_stage_lrs,
    iter_planned_batches,
    plan_deterministic_epoch,
    prune_stage_checkpoints,
)

DEFAULT_PREPARED_ROOT = runtime.DATA_ROOT / "prepared-v3"
DEFAULT_OUTPUT_ROOT = runtime.EXPERIMENT_OUTPUT_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_PREPARED_ROOT)
    parser.add_argument("--init-from-checkpoint", type=Path, default=runtime.PARENT_CHECKPOINT)
    parser.add_argument("--eval-tasks", type=Path, default=runtime.EVAL_TASKS)
    parser.add_argument("--parent-manifest", type=Path, default=DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=DEFAULT_WHISPER_DIR)
    parser.add_argument("--max-batch-episodes", type=int, default=256)
    parser.add_argument("--max-batch-images", type=int, default=64)
    parser.add_argument("--max-batch-videos", type=int, default=16)
    parser.add_argument("--max-batch-audios", type=int, default=32)
    parser.add_argument("--max-image-dim", type=int, default=640)
    parser.add_argument("--max-video-dim", type=int, default=448)
    parser.add_argument("--decode-workers", type=int, default=runtime.DECODE_WORKERS)
    parser.add_argument("--auto-chunk-threshold", type=int, default=runtime.AUTO_CHUNK_THRESHOLD)
    parser.add_argument("--source-checkpoint-group", type=int, default=runtime.SOURCE_CHECKPOINT_GROUP)
    parser.add_argument("--sweep1-token-chunk", type=int, default=runtime.SWEEP1_TOKEN_CHUNK)
    parser.add_argument("--memory-scan-chunk", type=int, default=runtime.MEMORY_SCAN_CHUNK)
    parser.add_argument("--moe-num-experts", type=int, default=runtime.MOE_NUM_EXPERTS)
    parser.add_argument("--moe-top-k", type=int, default=runtime.MOE_TOP_K)
    parser.add_argument("--moe-expert-dim", type=int, default=runtime.MOE_EXPERT_DIM)
    parser.add_argument("--moe-route-scale", type=float, default=runtime.MOE_ROUTE_SCALE)
    parser.add_argument("--moe-seed", type=int, default=20261208)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--keep-stage-checkpoints", type=int, default=2)
    parser.add_argument("--ckpt-interval-override", type=int, default=0)
    parser.add_argument("--val-interval-override", type=int, default=0)
    parser.add_argument("--stage-limit-steps", type=int, default=0)
    parser.add_argument("--smoke-prioritize-long", action="store_true")
    parser.add_argument("--eval-per-domain", type=int, default=100)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--optimize-generation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-decode-cache", choices=("none", "incremental"), default="incremental")
    parser.add_argument("--eval-cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-fused-norms", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-logits-dtype", choices=("bf16", "fp32"), default="fp32")
    parser.add_argument("--eval-verify-greedy", choices=("none", "adaptive", "always"), default="adaptive")
    parser.add_argument("--eval-verify-margin", type=float, default=runtime.VERIFY_MARGIN)
    parser.add_argument("--dense-token-limit", type=int, default=runtime.DENSE_TOKEN_LIMIT)
    parser.add_argument("--verifier-workers", type=int, default=4)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--unit", type=str, default=None)
    parser.add_argument("--maximum", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.unit is None) != (args.maximum is None) or (args.maximum is not None and args.maximum <= 0):
        parser.error("--unit and a positive --maximum must be supplied together")
    if args.moe_num_experts < 2 or args.moe_top_k < 1 or args.moe_top_k > args.moe_num_experts:
        parser.error("require 1 <= --moe-top-k <= --moe-num-experts and --moe-num-experts >= 2")
    if args.keep_stage_checkpoints < 1:
        parser.error("--keep-stage-checkpoints must be >= 1")
    if args.stage_limit_steps < 0:
        parser.error("--stage-limit-steps must be >= 0")
    if args.smoke_prioritize_long and args.stage_limit_steps <= 0:
        parser.error("--smoke-prioritize-long requires --stage-limit-steps > 0")
    if args.eval_per_domain < 0:
        parser.error("--eval-per-domain must be >= 0")
    return args


def run_stage(
    args: argparse.Namespace,
    stage_idx: int,
    stage: UpcycleStageSpec,
    prev_stage_ckpt: Path | None,
    eval_tasks: list[dict[str, Any]],
    tokenizer: Any,
    curriculum_log: Path,
) -> dict[str, Any]:
    import pyarrow as pa
    import torch
    from src.omni_checkpoint import load_omni_checkpoint, save_omni_checkpoint
    from src.omni_data import OmniShardDataset

    stage_dir = args.output_root / stage.name
    stage_dir.mkdir(parents=True, exist_ok=True)
    log_path = stage_dir / "progress.jsonl"
    ckpt_root = stage_dir / "checkpoints"
    result_path = stage_dir / "result.json"

    if result_path.is_file():
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        saved_ckpt = Path(saved["checkpoint_dir"])
        if saved.get("completed") and (saved_ckpt / "manifest.json").is_file() and (saved_ckpt / "model.safetensors").is_file():
            harness.append_progress(
                curriculum_log,
                event="stage_skipped_already_complete",
                stage=stage.name,
                step=saved["step"],
                checkpoint_dir=str(saved_ckpt),
            )
            return saved

    data_dir = args.data_root / stage.data_subdir
    shards, plan, plan_stats = plan_deterministic_epoch(
        data_dir,
        seed=stage.seed,
        max_batch_tokens=stage.max_batch_tokens,
        max_batch_episodes=args.max_batch_episodes,
        max_batch_images=args.max_batch_images,
        max_batch_videos=args.max_batch_videos,
        max_batch_audios=args.max_batch_audios,
    )
    if args.smoke_prioritize_long and len(plan) > 1:
        longest_idx = max(range(len(plan)), key=lambda i: plan[i].total_tokens)
        if longest_idx != 0:
            plan = [plan[longest_idx], *plan[:longest_idx], *plan[longest_idx + 1 :]]

    full_epoch_steps = len(plan)
    target_steps = min(full_epoch_steps, args.stage_limit_steps) if args.stage_limit_steps > 0 else full_epoch_steps
    ckpt_interval = args.ckpt_interval_override if args.ckpt_interval_override > 0 else stage.ckpt_interval
    val_interval = args.val_interval_override if args.val_interval_override > 0 else stage.val_interval

    stage_contract = {
        "schema": "omni-moe-upcycle-stage-v1",
        "architecture": "omni-moe-v1-substep-swiglu",
        "stage_index": stage_idx + 1,
        "stage": asdict(stage),
        "full_epoch_steps": full_epoch_steps,
        "target_steps": target_steps,
        "plan_stats": plan_stats,
        "moe_num_experts": args.moe_num_experts,
        "moe_top_k": args.moe_top_k,
        "moe_expert_dim": args.moe_expert_dim,
        "moe_route_scale": args.moe_route_scale,
        "sweep2_workspaces": 1,
    }
    harness.write_json(stage_dir / "stage-config.json", stage_contract)

    random.seed(stage.seed)
    torch.manual_seed(stage.seed)
    torch.cuda.manual_seed_all(stage.seed)
    device = torch.device(runtime.DEVICE)

    omni = build_omni_modal_model(
        parent_manifest=args.parent_manifest,
        donor_dir=args.donor_dir,
        whisper_dir=args.whisper_dir,
        device=device,
        long_context_chunking=True,
    )
    omni.engine.configure_long_context_chunking(
        True,
        source_checkpoint_group=args.source_checkpoint_group,
        sweep1_token_chunk=args.sweep1_token_chunk,
        memory_scan_chunk=args.memory_scan_chunk,
    )
    omni.engine.auto_chunk_threshold = int(args.auto_chunk_threshold)

    latest = harness.latest_checkpoint(ckpt_root)
    warmstarted_tensors = (
        load_warmstart_model_weights(args.init_from_checkpoint, omni)
        if (latest is None and stage_idx == 0)
        else 0
    )
    with harness.preserve_rng():
        if omni.engine.sweep2_moe is None:
            omni.engine.attach_sweep2_moe(
                num_experts=args.moe_num_experts,
                top_k=args.moe_top_k,
                expert_dim=args.moe_expert_dim,
                route_scale=args.moe_route_scale,
                bias_lr=stage.moe_bias_lr,
                seed=args.moe_seed,
            )

    configure_phase_parameters(omni, None, 2, stage.base_lr_start, stage.base_lr_start)
    groups = harness.build_moe_parameter_groups(omni, stage.base_lr_start, args.weight_decay)
    trainable = tuple(
        p
        for group in groups
        for p in group["params"]
        if not (omni.engine.sweep2_moe is not None and any(p is blk.expert_bias for blk in omni.engine.sweep2_moe.blocks))
    )
    optimizer = build_optimizer(groups, "adamw8bit", args.weight_decay)

    step = 0
    train_seconds = 0.0
    input_tokens_seen = 0
    target_tokens_seen = 0
    origin_mode = "parent_warmstart"
    origin_path = str(args.init_from_checkpoint)

    if latest is not None:
        manifest = load_omni_checkpoint(latest[1], omni, optimizer)
        step = int(manifest["cursor"]["step"])
        train_seconds = float(manifest["cursor"].get("training_seconds", 0.0))
        input_tokens_seen = int(manifest["cursor"].get("input_tokens", 0))
        target_tokens_seen = int(manifest["cursor"].get("target_tokens", 0))
        origin_mode = "intra_stage_resume"
        origin_path = str(latest[1])
        if step > target_steps:
            raise ValueError(f"restored {stage.name} checkpoint step {step} exceeds target_steps {target_steps}")
    elif stage_idx > 0:
        if prev_stage_ckpt is None:
            raise RuntimeError(f"{stage.name} requires previous stage final checkpoint")
        with harness.preserve_rng():
            load_omni_checkpoint(prev_stage_ckpt, omni, optimizer)
        origin_mode = "prev_stage_checkpoint_with_optimizer"
        origin_path = str(prev_stage_ckpt)

    for blk in omni.engine.sweep2_moe.blocks:
        blk.bias_lr = float(stage.moe_bias_lr)
        blk.reset_step_stats()

    dev_dataset = OmniShardDataset(
        data_dir,
        split="dev",
        seed=stage.seed + 1,
        max_batch_tokens=min(stage.max_batch_tokens, 65536),
        max_batch_episodes=args.max_batch_episodes,
        max_batch_images=min(args.max_batch_images, 32),
        max_batch_videos=min(args.max_batch_videos, 8),
        max_batch_audios=args.max_batch_audios,
        max_image_dim=args.max_image_dim,
        max_video_dim=args.max_video_dim,
        whisper_dir=args.whisper_dir,
    )

    checkpoint_path = latest[1] if latest is not None else None
    remaining_plan = plan[step:target_steps]
    train_gen = None

    try:
        harness.append_progress(
            curriculum_log,
            event="stage_start",
            stage=stage.name,
            origin_mode=origin_mode,
            origin_path=origin_path,
            resume_step=step,
            target_steps=target_steps,
            full_epoch_steps=full_epoch_steps,
            **plan_stats,
        )
        harness.append_progress(
            log_path,
            event="ready",
            stage=stage.name,
            origin_mode=origin_mode,
            origin_path=origin_path,
            step=step,
            target_steps=target_steps,
            full_epoch_steps=full_epoch_steps,
            remaining_steps=len(remaining_plan),
            warmstarted_tensors=warmstarted_tensors,
            trainable_parameters=sum(p.numel() for p in omni.parameters() if p.requires_grad),
            **plan_stats,
            **harness.gate_metrics(omni),
        )

        eval_val_batches = (
            min(stage.val_batches, max(1, args.stage_limit_steps))
            if args.stage_limit_steps > 0
            else stage.val_batches
        )
        if step == 0:
            with harness.preserve_rng():
                initial_dev = harness.evaluate_stage_dev(
                    omni,
                    dev_dataset,
                    max_val_batches=eval_val_batches,
                    seed=stage.seed + 1,
                    device=device,
                )
            harness.append_progress(
                log_path,
                event="initial_validation",
                stage=stage.name,
                step=0,
                **initial_dev,
                **harness.gate_metrics(omni),
            )
            torch.cuda.empty_cache()

        if remaining_plan:
            train_gen = iter_planned_batches(
                data_dir,
                shards,
                remaining_plan,
                device,
                whisper_dir=args.whisper_dir,
                max_image_dim=args.max_image_dim,
                max_video_dim=args.max_video_dim,
                prefetch=stage.prefetch,
                decode_workers=args.decode_workers,
            )
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

            for batch in train_gen:
                started = time.monotonic()
                omni.train()
                omni.vision.patch_embed.eval()
                omni.vision.pos_embed.eval()
                omni.vision.blocks.eval()
                omni.audio.encoder.eval()

                base_lr, ctrl_lr, moe_lr = cosine_stage_lrs(stage, step + 1, full_epoch_steps)
                harness.set_learning_rates(optimizer, base_lr, ctrl_lr, moe_lr)
                optimizer.zero_grad(set_to_none=True)

                batch_in_tokens = int(batch["input_ids"].numel())
                ce, targets, _ = compute_phase12_loss(omni, batch, device)
                del batch
                if not bool(torch.isfinite(ce)):
                    raise FloatingPointError(f"non-finite {stage.name} loss at step {step + 1}")
                ce.backward()
                grad = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip, foreach=True)
                if not bool(torch.isfinite(grad)):
                    raise FloatingPointError(f"non-finite {stage.name} gradient at step {step + 1}")
                optimizer.step()
                moe_step_stats = omni.engine.sweep2_moe.update_load_balance_biases()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(device)

                step += 1
                seconds = time.monotonic() - started
                train_seconds += seconds
                input_tokens_seen += batch_in_tokens
                target_tokens_seen += int(targets)
                ce_val = float(ce.item())
                grad_val = float(grad.item())
                del ce, grad

                if step <= 5 or step % args.log_interval == 0 or step == target_steps:
                    harness.append_progress(
                        log_path,
                        event="step",
                        stage=stage.name,
                        step=step,
                        target_steps=target_steps,
                        progress_pct=round(100.0 * step / max(1, target_steps), 3),
                        train_ce=ce_val,
                        base_lr=base_lr,
                        controller_lr=ctrl_lr,
                        moe_lr=moe_lr,
                        grad_norm=grad_val,
                        input_tokens=batch_in_tokens,
                        target_tokens=int(targets),
                        input_tokens_per_s=batch_in_tokens / seconds,
                        target_tokens_per_s=targets / seconds,
                        cum_input_tokens=input_tokens_seen,
                        cum_train_hours=round(train_seconds / 3600.0, 4),
                        step_seconds=seconds,
                        **moe_step_stats,
                        **harness.gate_metrics(omni),
                        **harness.process_resources(device),
                    )

                is_final_step = step == target_steps
                due_ckpt = (step % ckpt_interval == 0) or is_final_step
                due_val = (step % val_interval == 0) or is_final_step

                if due_ckpt:
                    ckpt_dir = ckpt_root / f"step-{step:08d}"
                    if not ckpt_dir.exists():
                        save_omni_checkpoint(
                            ckpt_dir,
                            omni,
                            optimizer,
                            cursor={
                                "stage": stage.name,
                                "step": step,
                                "target_steps": target_steps,
                                "full_epoch_steps": full_epoch_steps,
                                "training_seconds": train_seconds,
                                "input_tokens": input_tokens_seen,
                                "target_tokens": target_tokens_seen,
                            },
                            phase=f"omni-moe-upcycle-{stage.name}",
                            contract=stage_contract,
                        )
                    checkpoint_path = ckpt_dir
                    pruned = prune_stage_checkpoints(
                        ckpt_root,
                        keep=1 if is_final_step else args.keep_stage_checkpoints,
                        pinned_steps={target_steps},
                    )
                    pa.default_memory_pool().release_unused()
                    gc.collect()
                    harness.append_progress(
                        log_path,
                        event="checkpoint",
                        stage=stage.name,
                        step=step,
                        checkpoint_dir=str(ckpt_dir),
                        pruned_checkpoints=pruned,
                    )

                if due_val and not is_final_step:
                    with harness.preserve_rng():
                        latest_dev = harness.evaluate_stage_dev(
                            omni,
                            dev_dataset,
                            max_val_batches=eval_val_batches,
                            seed=stage.seed + 1,
                            device=device,
                        )
                    harness.write_json(stage_dir / f"dev-{step:08d}.json", {"step": step, **latest_dev})
                    harness.append_progress(
                        log_path,
                        event="dev_validation",
                        stage=stage.name,
                        step=step,
                        **latest_dev,
                        **harness.gate_metrics(omni),
                    )

        if checkpoint_path is None:
            raise RuntimeError(f"{stage.name} produced no final checkpoint")

        with harness.preserve_rng():
            final_dev = harness.evaluate_stage_dev(
                omni, dev_dataset, max_val_batches=eval_val_batches, seed=stage.seed + 1, device=device
            )
            omni.engine.enable_sweep2_moe = False
            try:
                off_dev = harness.evaluate_stage_dev(
                    omni, dev_dataset, max_val_batches=eval_val_batches, seed=stage.seed + 1, device=device
                )
            finally:
                omni.engine.enable_sweep2_moe = True

            gen_summary: dict[str, Any] = {}
            if eval_tasks:
                gen_out = stage_dir / f"generation-{step:08d}.json"
                gen_summary = harness.evaluate_generation(omni, tokenizer, eval_tasks, args, device, gen_out)

        stage_result: dict[str, Any] = {
            "completed": True,
            "stage": stage.name,
            "step": step,
            "target_steps": target_steps,
            "full_epoch_steps": full_epoch_steps,
            "checkpoint_dir": str(checkpoint_path),
            "training_seconds": train_seconds,
            "training_hours": train_seconds / 3600.0,
            "training_input_tokens": input_tokens_seen,
            "training_target_tokens": target_tokens_seen,
            "training_input_tokens_per_s": input_tokens_seen / train_seconds if train_seconds > 0 else None,
            "training_target_tokens_per_s": target_tokens_seen / train_seconds if train_seconds > 0 else None,
            **final_dev,
            "experts_off_dev_loss": off_dev["dev_loss"],
            "experts_off_dev_acc": off_dev["dev_acc"],
            "full_minus_experts_off_dev_loss": final_dev["dev_loss"] - off_dev["dev_loss"],
            "generation": gen_summary,
            **harness.gate_metrics(omni),
        }
        harness.write_json(result_path, stage_result)
        harness.append_progress(log_path, event="stage_complete", **stage_result)
        harness.append_progress(curriculum_log, event="stage_complete", **stage_result)
        return stage_result
    finally:
        if train_gen is not None:
            train_gen.close()
        dev_dataset.close()
        del omni, optimizer, trainable, groups, plan, remaining_plan, shards
        pa.default_memory_pool().release_unused()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runtime.require_paths(
        args.init_from_checkpoint,
        args.parent_manifest,
        args.donor_dir,
        args.whisper_dir,
        *(args.data_root / s.data_subdir / "manifest.json" for s in STAGES),
        *(args.data_root / s.data_subdir / "index.sqlite" for s in STAGES),
    )

    if args.dry_run:
        preview = []
        grand_tokens = grand_steps = 0
        for s in STAGES:
            _, batches, stats = plan_deterministic_epoch(
                args.data_root / s.data_subdir,
                seed=s.seed,
                max_batch_tokens=s.max_batch_tokens,
                max_batch_episodes=args.max_batch_episodes,
                max_batch_images=args.max_batch_images,
                max_batch_videos=args.max_batch_videos,
                max_batch_audios=args.max_batch_audios,
            )
            eff_steps = min(len(batches), args.stage_limit_steps) if args.stage_limit_steps > 0 else len(batches)
            eff_tokens = sum(b.total_tokens for b in batches[:eff_steps])
            grand_steps += eff_steps
            grand_tokens += eff_tokens
            preview.append(
                {
                    "stage": s.name,
                    "max_batch_tokens": s.max_batch_tokens,
                    "effective_steps": eff_steps,
                    "effective_input_tokens": eff_tokens,
                    **stats,
                }
            )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "output_root": str(args.output_root),
                    "init_from_checkpoint": str(args.init_from_checkpoint),
                    "grand_total_steps": grand_steps,
                    "grand_total_input_tokens": grand_tokens,
                    "stages": preview,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("MoE 760M curriculum requires CUDA BF16; no CPU fallback")
    runtime.configure_torch(torch)

    args.output_root.mkdir(parents=True, exist_ok=True)
    harness.write_json(
        args.output_root / "curriculum-config.json",
        {
            "schema": "omni-moe-upcycle-curriculum-v1",
            "created_at": datetime.now().astimezone().isoformat(),
            "init_from_checkpoint": str(args.init_from_checkpoint),
            "moe_num_experts": args.moe_num_experts,
            "moe_top_k": args.moe_top_k,
            "moe_expert_dim": args.moe_expert_dim,
            "moe_route_scale": args.moe_route_scale,
            "stage_limit_steps": args.stage_limit_steps,
            "stages": [asdict(s) for s in STAGES],
        },
    )
    tokenizer = AutoTokenizer.from_pretrained(str(args.donor_dir), trust_remote_code=True, local_files_only=True)
    eval_tasks = harness.prepare_curriculum_eval_tasks(args, tokenizer)

    curriculum_log = args.output_root / "curriculum-progress.jsonl"
    stage_results: dict[str, Any] = {}
    prev_ckpt: Path | None = None

    for idx, stage in enumerate(STAGES):
        res = run_stage(args, idx, stage, prev_ckpt, eval_tasks, tokenizer, curriculum_log)
        stage_results[stage.name] = res
        prev_ckpt = Path(res["checkpoint_dir"])

    exported_parent = args.output_root / "exported-parent"
    if prev_ckpt is not None:
        import shutil

        exported_parent.mkdir(parents=True, exist_ok=True)
        for fname in ("manifest.json", "model.safetensors"):
            src_f = prev_ckpt / fname
            dst_f = exported_parent / fname
            if dst_f.exists() or dst_f.is_symlink():
                dst_f.unlink()
            try:
                os.link(src_f, dst_f)
            except OSError:
                shutil.copy2(src_f, dst_f)

    summary = {
        "completed": True,
        "completed_at": datetime.now().astimezone().isoformat(),
        "total_training_seconds": sum(r["training_seconds"] for r in stage_results.values()),
        "total_training_hours": sum(r["training_seconds"] for r in stage_results.values()) / 3600.0,
        "total_input_tokens": sum(r["training_input_tokens"] for r in stage_results.values()),
        "total_target_tokens": sum(r["training_target_tokens"] for r in stage_results.values()),
        "final_checkpoint": str(prev_ckpt),
        "exported_parent": str(exported_parent),
        "stages": stage_results,
    }
    harness.write_json(args.output_root / "curriculum-results.json", summary)
    harness.append_progress(curriculum_log, event="curriculum_complete", **summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Dedicated Phase 4 Retention-Safe Latent-CoT RLVR trainer (Single-Turn Multi-Domain).

Standalone implementation (zero coupling to `tools/train_omni_modal.py` or `tools/train_omni_rlvr.py`):
  - Defaults directly to `/data/turing-language-lab/omni-modal/prepared-v3/phase-4-rlvr/tasks.jsonl`
    (`44,059` bidirectionally verified tasks across Math, Python Unit Tests, Lean 4, and Multimodal)
    plus held-out `tasks-eval.jsonl` (`500` tasks).
  - Concurrent Beat-B verifier pool (`ThreadPoolExecutor`) accelerating sandboxed Python and
    Lean 4 kernel checks across group rollouts.
  - Full 3-Shield Anti-Forgetting Stack:
      1. Pinned host-RAM DeepMind WARP (`HostWARPAnchorBuffer`: `theta_init`, `theta_ema`,
         periodic Slerp `theta_anchor`, `warp_state.safetensors`, final Pareto Slerp).
      2. Unbiased Leave-One-Out RLOO + asymmetric Clip-Higher (`0.20`/`0.28`) + non-negative
         Schulman KL + every-step SFT/Omni (`0.15`) & CPT (`0.05`) co-training.
      3. Pillar-4 Workspace Parameter Isolation (`1.0x` `Controller + PROCEDURE + MemoryCell`,
         `0.2x` source/readers, `0.0x` frozen lexical embeddings & donor encoders).
  - Resume-safe parent reload (`contract["init_from_checkpoint"]`) and complete `376`-tensor
    `exported-parent/` publication at `step == max_updates`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.phase_trainer_common import (  # noqa: E402
    DEFAULT_DONOR_DIR,
    DEFAULT_PARENT_MANIFEST,
    DEFAULT_WHISPER_DIR,
    append_progress,
    build_omni_modal_model,
    build_optimizer,
    compute_supervised_replay_loss,
    export_filtered_parent_checkpoint,
    load_warmstart_model_weights,
    prune_old_checkpoints,
    resolve_recorded_checkpoint,
    sample_top_p,
)
from src.rlvr_core import (  # noqa: E402
    HostWARPAnchorBuffer,
    compute_rloo_advantages,
    configure_phase4_rlvr_parameters,
    sharded_rloo_kl_loss,
    sharded_selected_logprobs,
)
from src.rlvr_verifiers import has_explicit_cot_leak, score_verifiable_task  # noqa: E402
from tools import resource_guard  # noqa: E402

DEFAULT_TASKS_JSONL = Path(
    "/data/turing-language-lab/omni-modal/prepared-v3/phase-4-rlvr/tasks.jsonl"
)
DEFAULT_EVAL_TASKS_JSONL = Path(
    "/data/turing-language-lab/omni-modal/prepared-v3/phase-4-rlvr/tasks-eval.jsonl"
)
DEFAULT_SOURCES_DIR = Path("/data/turing-language-lab/omni-modal/sources")
DEFAULT_GROUNDED_DIR = Path("/data/turing-language-lab/visual-sft/grounded-epoch")
DEFAULT_SFT_REPLAY_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-2")
DEFAULT_CPT_REPLAY_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-2b-32k")
FROZEN_OMNI_ENCODER_PREFIXES = (
    "vision.patch_embed.",
    "vision.pos_embed",
    "vision.blocks.",
    "audio.encoder.",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("start", "resume"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-from-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--tasks-jsonl", type=Path, default=DEFAULT_TASKS_JSONL)
    parser.add_argument("--eval-tasks-jsonl", type=Path, default=DEFAULT_EVAL_TASKS_JSONL)
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    parser.add_argument("--grounded-dir", type=Path, default=DEFAULT_GROUNDED_DIR)
    parser.add_argument("--sft-replay-dir", type=Path, default=DEFAULT_SFT_REPLAY_DIR)
    parser.add_argument("--cpt-replay-dir", type=Path, default=DEFAULT_CPT_REPLAY_DIR)
    parser.add_argument("--parent-manifest", type=Path, default=DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=DEFAULT_WHISPER_DIR)
    parser.add_argument("--max-updates", type=int, default=3000)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--prompts-per-step", type=int, default=2)
    parser.add_argument("--max-prompt-tokens", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--source-lr-scale", type=float, default=0.2)
    parser.add_argument("--lexical-lr-scale", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eps-low", type=float, default=0.20)
    parser.add_argument("--eps-high", type=float, default=0.28)
    parser.add_argument("--kl-beta", type=float, default=0.03)
    parser.add_argument("--sft-replay-weight", type=float, default=0.15)
    parser.add_argument("--cpt-replay-weight", type=float, default=0.05)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--slerp-alpha", type=float, default=0.50)
    parser.add_argument("--anchor-refresh-interval", type=int, default=200)
    parser.add_argument("--final-pareto-alpha", type=float, default=0.75)
    parser.add_argument("--replay-batch-tokens", type=int, default=4096)
    parser.add_argument("--max-image-dim", type=int, default=640)
    parser.add_argument("--verifier-workers", type=int, default=4)
    parser.add_argument("--val-interval", type=int, default=250)
    parser.add_argument("--max-eval-tasks", type=int, default=64)
    parser.add_argument("--optimizer", choices=("adamw8bit", "adamw"), default="adamw8bit")
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--unit", type=str, default=None)
    parser.add_argument("--maximum", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> None:
    def fail(msg: str) -> None:
        if parser is not None:
            parser.error(msg)
        raise ValueError(msg)

    if (args.unit is None) != (args.maximum is None):
        fail("--unit and --maximum must be provided together")
    if args.maximum is not None and args.maximum <= 0:
        fail("--maximum must be positive")
    if args.mode == "start" and args.init_from_checkpoint is None and not args.dry_run:
        fail("--mode start requires --init-from-checkpoint (e.g. Phase 2B parent checkpoint)")
    if args.mode == "resume" and args.checkpoint_dir is None:
        fail("--mode resume requires --checkpoint-dir")
    if args.group_size < 2:
        fail("--group-size must be >= 2 for Leave-One-Out RLOO")
    if args.prompts_per_step < 1 or args.max_updates < 1:
        fail("--prompts-per-step and --max-updates must be >= 1")
    if args.max_prompt_tokens < 32 or args.max_new_tokens < 1:
        fail("invalid prompt/generation token budgets")
    if args.temperature <= 0.0 or not (0.0 < args.top_p <= 1.0):
        fail("--temperature must be > 0 and --top-p in (0, 1]")
    if args.lr <= 0.0 or args.source_lr_scale < 0.0 or args.lexical_lr_scale < 0.0:
        fail("invalid RLVR learning rate configuration")
    if not (0.0 <= args.ema_decay < 1.0) or not (0.0 <= args.slerp_alpha <= 1.0):
        fail("invalid WARP EMA/Slerp hyperparameters")
    if not (0.0 <= args.final_pareto_alpha <= 1.0):
        fail("--final-pareto-alpha must be in [0, 1]")
    if args.verifier_workers < 1 or args.val_interval < 1 or args.save_interval < 1:
        fail("--verifier-workers, --val-interval, and --save-interval must be >= 1")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def resolve_init_checkpoint(args: argparse.Namespace) -> Path | None:
    """Resolve base Omni parent checkpoint from CLI or saved resume manifest."""
    return resolve_recorded_checkpoint(
        args.init_from_checkpoint,
        mode=args.mode,
        resume_checkpoint_dir=args.checkpoint_dir,
        contract_keys=("init_from_checkpoint",),
    )


def build_phase4_contract(args: argparse.Namespace, init_ckpt: Path | None) -> dict[str, Any]:
    return {
        "schema": "omni-phase4-rlvr-contract-v1",
        "phase": 4,
        "init_from_checkpoint": str(init_ckpt) if init_ckpt is not None else None,
        "tasks_jsonl": str(args.tasks_jsonl) if args.tasks_jsonl is not None else None,
        "eval_tasks_jsonl": str(args.eval_tasks_jsonl) if args.eval_tasks_jsonl is not None else None,
        "group_size": int(args.group_size),
        "prompts_per_step": int(args.prompts_per_step),
        "max_prompt_tokens": int(args.max_prompt_tokens),
        "max_new_tokens": int(args.max_new_tokens),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "lr": float(args.lr),
        "source_lr_scale": float(args.source_lr_scale),
        "lexical_lr_scale": float(args.lexical_lr_scale),
        "eps_low": float(args.eps_low),
        "eps_high": float(args.eps_high),
        "kl_beta": float(args.kl_beta),
        "sft_replay_weight": float(args.sft_replay_weight),
        "cpt_replay_weight": float(args.cpt_replay_weight),
        "ema_decay": float(args.ema_decay),
        "slerp_alpha": float(args.slerp_alpha),
        "anchor_refresh_interval": int(args.anchor_refresh_interval),
        "final_pareto_alpha": float(args.final_pareto_alpha),
    }


def export_full_omni_parent(
    export_dir: Path,
    omni: Any,
    *,
    step: int,
    phase: str,
    contract: dict[str, Any],
) -> Path:
    """Export all `376` non-frozen-encoder Omni tensors (`engine` + mergers + readers)."""
    return export_filtered_parent_checkpoint(
        export_dir,
        omni,
        step=step,
        phase=phase,
        contract=contract,
        exclude_prefixes=FROZEN_OMNI_ENCODER_PREFIXES,
    )


def load_verifiable_tasks_jsonl(tasks_jsonl: Path) -> list[dict[str, Any]]:
    path = Path(tasks_jsonl)
    if not path.is_file():
        raise FileNotFoundError(f"RLVR task bank not found: {path}")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"empty RLVR task bank: {path}")
    return rows


def iter_shuffled_tasks(rows: list[dict[str, Any]], seed: int) -> Iterator[dict[str, Any]]:
    rng = random.Random(seed)
    while True:
        order = list(rows)
        rng.shuffle(order)
        for item in order:
            yield item


def encode_prompt_prefix(tokenizer: Any, prompt_text: str, max_prompt_tokens: int) -> list[int]:
    """Encode `<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n` preserving vision anchors."""
    from tools.prepare_omni_dataset import IM_END, IM_START

    header_ids = tokenizer.encode(f"{IM_START}user\n", add_special_tokens=False)
    footer_ids = tokenizer.encode(f"{IM_END}\n{IM_START}assistant\n", add_special_tokens=False)
    body_ids = tokenizer.encode(prompt_text.strip(), add_special_tokens=False)

    budget = max_prompt_tokens - len(header_ids) - len(footer_ids)
    if budget < 8:
        raise ValueError("max_prompt_tokens too small for chat template framing")
    if len(body_ids) > budget:
        # Keep leading tokens (preserving any `<|vision_start|>...<|vision_end|>` anchor span)
        # plus the trailing question tail (where formatting instructions live).
        head_keep = min(len(body_ids), max(budget - 64, budget // 2))
        tail_keep = max(budget - head_keep, 0)
        if tail_keep > 0:
            body_ids = body_ids[:head_keep] + body_ids[-tail_keep:]
        else:
            body_ids = body_ids[:budget]
    return header_ids + body_ids + footer_ids


def rollout_group_for_task(
    omni: Any,
    tokenizer: Any,
    media: Any,
    task: dict[str, Any],
    *,
    group_size: int,
    max_prompt_tokens: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    max_image_dim: int,
    device: Any,
    verifier_pool: ThreadPoolExecutor | None = None,
) -> dict[str, Any]:
    """Beat A + Beat B1: Generate `G` rollouts, score concurrently, and record `old_logprobs`."""
    import torch
    import torch.nn.functional as F
    from src.omni_core import build_packed_metadata, build_sweep2_schedule
    from src.omni_data import VISION_ANCHORS, decode_image_bytes
    from src.omni_vision import IMAGE_PAD_ID

    with torch.no_grad():
        omni.eval()
        prompt_ids = encode_prompt_prefix(tokenizer, task["prompt"], max_prompt_tokens)
        p_len = len(prompt_ids)
        eos_id = int(tokenizer.eos_token_id)

        refs = task.get("media_refs") or []
        img_refs = [r for r in refs if r.get("type") == "image"]
        prompt_t = torch.tensor(prompt_ids, dtype=torch.long)
        decoded_imgs: list[tuple[int, torch.Tensor]] = []
        if img_refs:
            img_pads = torch.nonzero(prompt_t == IMAGE_PAD_ID, as_tuple=False).flatten()
            if img_pads.numel() == len(img_refs) * VISION_ANCHORS:
                for idx, ref in enumerate(img_refs):
                    first_vis = int(img_pads[idx * VISION_ANCHORS].item())
                    raw = media.fetch_image_bytes(ref)
                    decoded_imgs.append(
                        (first_vis, decode_image_bytes(raw, device=device, max_dim=max_image_dim))
                    )

        seqs: list[list[int]] = [list(prompt_ids) for _ in range(group_size)]
        finished = [False] * group_size

        def _build_vision_inputs(num_eps: int):
            if not decoded_imgs:
                return None
            v_tensors: list[torch.Tensor] = []
            v_eps: list[int] = []
            v_fvis: list[int] = []
            for ep_i in range(num_eps):
                for fvis, ten in decoded_imgs:
                    v_tensors.append(ten)
                    v_eps.append(ep_i)
                    v_fvis.append(fvis)
            return omni.vision.forward_items(
                videos_or_images=v_tensors,
                episode_ids=v_eps,
                first_visible=v_fvis,
            )

        vision_out_cached = _build_vision_inputs(group_size)
        lm_weight = omni.engine.core.lm_head.weight

        for _ in range(max_new_tokens):
            if all(finished):
                break
            lengths = [len(s) for s in seqs]
            flat_ids = torch.tensor(
                [tok for s in seqs for tok in s], dtype=torch.long, device=device
            )
            packed = build_packed_metadata(lengths, device)
            last_mask = torch.zeros(flat_ids.numel(), dtype=torch.bool, device=device)
            offset = 0
            for ln in lengths:
                last_mask[offset + ln - 1] = True
                offset += ln
            schedule = build_sweep2_schedule(packed, last_mask)
            hidden = omni.forward_packed(
                flat_ids,
                packed,
                schedule,
                vision_output=vision_out_cached,
                audio_output=None,
            )
            last_h = hidden[schedule.loss_subindices]
            logits = F.linear(last_h, lm_weight)
            next_tokens = sample_top_p(logits, temperature=temperature, top_p=top_p).tolist()
            for i in range(group_size):
                if finished[i]:
                    continue
                nt = int(next_tokens[i])
                seqs[i].append(nt)
                if nt == eos_id:
                    finished[i] = True

        decoded_candidates: list[tuple[str, list[int]]] = []
        cot_leaks = 0
        for s in seqs:
            gen_ids = s[p_len:]
            if not gen_ids:
                gen_ids = [eos_id]
                s.append(eos_id)
            body_ids = gen_ids[:-1] if gen_ids[-1] == eos_id else gen_ids
            resp_txt = tokenizer.decode(body_ids, skip_special_tokens=False)
            if has_explicit_cot_leak(resp_txt, gen_ids):
                cot_leaks += 1
            decoded_candidates.append((resp_txt, gen_ids))

        if verifier_pool is not None and group_size > 1:
            futs = [
                verifier_pool.submit(score_verifiable_task, task, txt, g_ids)
                for txt, g_ids in decoded_candidates
            ]
            rewards = [float(f.result()) for f in futs]
        else:
            rewards = [
                float(score_verifiable_task(task, txt, g_ids))
                for txt, g_ids in decoded_candidates
            ]

        advantages, has_signal = compute_rloo_advantages(rewards)
        if not has_signal:
            return {
                "has_signal": False,
                "rewards": rewards,
                "mean_reward": sum(rewards) / len(rewards),
                "cot_leaks": cot_leaks,
            }

        lengths = [len(s) for s in seqs]
        flat_ids = torch.tensor([tok for s in seqs for tok in s], dtype=torch.long, device=device)
        pred_mask = torch.zeros(flat_ids.numel(), dtype=torch.bool, device=device)
        target_list: list[int] = []
        adv_tokens: list[float] = []
        offset = 0
        for i, s in enumerate(seqs):
            ln = len(s)
            pred_mask[offset + p_len - 1 : offset + ln - 1] = True
            gen_slice = s[p_len:ln]
            target_list.extend(gen_slice)
            adv_val = float(advantages[i].item())
            adv_tokens.extend([adv_val] * len(gen_slice))
            offset += ln

        packed = build_packed_metadata(lengths, device)
        schedule = build_sweep2_schedule(packed, pred_mask)
        targets_dev = torch.tensor(target_list, dtype=torch.long, device=device)
        token_adv_dev = torch.tensor(adv_tokens, dtype=torch.float32, device=device)

        hidden_old = omni.forward_packed(
            flat_ids,
            packed,
            schedule,
            vision_output=vision_out_cached,
            audio_output=None,
        )
        sup_h_old = hidden_old[schedule.loss_subindices]
        old_logprobs = sharded_selected_logprobs(sup_h_old, targets_dev, lm_weight)

        return {
            "has_signal": True,
            "rewards": rewards,
            "mean_reward": sum(rewards) / len(rewards),
            "cot_leaks": cot_leaks,
            "input_ids": flat_ids,
            "packed": packed,
            "schedule": schedule,
            "targets": targets_dev,
            "token_advantages": token_adv_dev,
            "old_logprobs": old_logprobs,
            "decoded_imgs": [(fvis, ten.detach()) for fvis, ten in decoded_imgs],
            "num_eps": group_size,
        }


def forward_rollout_pack(omni: Any, rollout_pack: dict[str, Any]) -> Any:
    vision_out = None
    decoded_imgs = rollout_pack["decoded_imgs"]
    if decoded_imgs:
        v_tensors = []
        v_eps = []
        v_fvis = []
        for ep_i in range(rollout_pack["num_eps"]):
            for fvis, ten in decoded_imgs:
                v_tensors.append(ten)
                v_eps.append(ep_i)
                v_fvis.append(fvis)
        vision_out = omni.vision.forward_items(
            videos_or_images=v_tensors,
            episode_ids=v_eps,
            first_visible=v_fvis,
        )
    hidden = omni.forward_packed(
        rollout_pack["input_ids"],
        rollout_pack["packed"],
        rollout_pack["schedule"],
        vision_output=vision_out,
        audio_output=None,
    )
    return hidden[rollout_pack["schedule"].loss_subindices]


def run_rlvr_eval(
    omni: Any,
    tokenizer: Any,
    media: Any,
    eval_tasks: list[dict[str, Any]],
    *,
    max_eval_tasks: int,
    max_prompt_tokens: int,
    max_new_tokens: int,
    max_image_dim: int,
    device: Any,
    verifier_pool: ThreadPoolExecutor | None = None,
) -> dict[str, Any]:
    """Evaluate greedy `pass@1` and `<think>` leak rate across held-out `tasks-eval.jsonl`."""
    import torch
    import torch.nn.functional as F
    from src.omni_core import build_packed_metadata, build_sweep2_schedule
    from src.omni_data import VISION_ANCHORS, decode_image_bytes
    from src.omni_vision import IMAGE_PAD_ID

    selected = eval_tasks[:max_eval_tasks]
    if not selected:
        return {}

    omni.eval()
    eos_id = int(tokenizer.eos_token_id)
    lm_weight = omni.engine.core.lm_head.weight
    generated_outputs: list[tuple[dict[str, Any], str, list[int]]] = []
    leaks = 0

    with torch.no_grad():
        for task in selected:
            prompt_ids = encode_prompt_prefix(tokenizer, task["prompt"], max_prompt_tokens)
            p_len = len(prompt_ids)
            refs = task.get("media_refs") or []
            img_refs = [r for r in refs if r.get("type") == "image"]
            prompt_t = torch.tensor(prompt_ids, dtype=torch.long)
            vision_out = None
            if img_refs:
                img_pads = torch.nonzero(prompt_t == IMAGE_PAD_ID, as_tuple=False).flatten()
                if img_pads.numel() == len(img_refs) * VISION_ANCHORS:
                    v_tensors = []
                    v_eps = []
                    v_fvis = []
                    for idx, ref in enumerate(img_refs):
                        first_vis = int(img_pads[idx * VISION_ANCHORS].item())
                        raw = media.fetch_image_bytes(ref)
                        v_tensors.append(decode_image_bytes(raw, device=device, max_dim=max_image_dim))
                        v_eps.append(0)
                        v_fvis.append(first_vis)
                    vision_out = omni.vision.forward_items(
                        videos_or_images=v_tensors,
                        episode_ids=v_eps,
                        first_visible=v_fvis,
                    )

            seq = list(prompt_ids)
            for _ in range(max_new_tokens):
                flat_ids = torch.tensor(seq, dtype=torch.long, device=device)
                packed = build_packed_metadata([len(seq)], device)
                last_mask = torch.zeros(len(seq), dtype=torch.bool, device=device)
                last_mask[-1] = True
                schedule = build_sweep2_schedule(packed, last_mask)
                hidden = omni.forward_packed(
                    flat_ids,
                    packed,
                    schedule,
                    vision_output=vision_out,
                    audio_output=None,
                )
                last_h = hidden[schedule.loss_subindices]
                nt = int(F.linear(last_h, lm_weight).argmax(dim=-1).item())
                seq.append(nt)
                if nt == eos_id:
                    break

            gen_ids = seq[p_len:]
            body_ids = gen_ids[:-1] if (gen_ids and gen_ids[-1] == eos_id) else gen_ids
            resp_txt = tokenizer.decode(body_ids, skip_special_tokens=False)
            if has_explicit_cot_leak(resp_txt, gen_ids):
                leaks += 1
            generated_outputs.append((task, resp_txt, gen_ids))

    if verifier_pool is not None and len(generated_outputs) > 1:
        futs = [
            verifier_pool.submit(score_verifiable_task, t, txt, g_ids)
            for t, txt, g_ids in generated_outputs
        ]
        scores = [float(f.result()) for f in futs]
    else:
        scores = [
            float(score_verifiable_task(t, txt, g_ids))
            for t, txt, g_ids in generated_outputs
        ]

    domain_totals: dict[str, list[float]] = {}
    for (task, _, _), sc in zip(generated_outputs, scores):
        vtype = str(task.get("verifier") or "unknown")
        has_media = bool(task.get("media_refs"))
        bucket = "multimodal" if has_media else vtype
        domain_totals.setdefault(bucket, []).append(sc)

    summary: dict[str, Any] = {
        "eval_count": len(scores),
        "eval_pass1": sum(scores) / len(scores),
        "eval_cot_leak_rate": leaks / len(scores),
    }
    for dom, vals in sorted(domain_totals.items()):
        summary[f"eval_{dom}_pass1"] = sum(vals) / len(vals)
    return summary


def train_phase4_rlvr(args: argparse.Namespace) -> int:
    if args.unit is not None:
        resource_guard.verify_membership(args.unit, args.maximum)

    init_ckpt = resolve_init_checkpoint(args)
    contract = build_phase4_contract(args, init_ckpt)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "contract": contract}, sort_keys=True))
        return 0

    if init_ckpt is None or not init_ckpt.is_dir():
        raise ValueError(
            "Phase 4 RLVR requires a valid base Omni checkpoint directory "
            "(pass --init-from-checkpoint or resume from a checkpoint with recorded contract)"
        )

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from safetensors.torch import load_file, save_file
    from src.omni_checkpoint import load_omni_checkpoint, save_omni_checkpoint
    from src.omni_data import MediaResolver, OmniShardDataset
    from tools.prepare_omni_dataset import load_omni_tokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 4 RLVR requires a BF16-capable CUDA GPU")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0")

    train_rows = load_verifiable_tasks_jsonl(args.tasks_jsonl)
    eval_rows: list[dict[str, Any]] = []
    if args.eval_tasks_jsonl is not None and Path(args.eval_tasks_jsonl).is_file():
        eval_rows = load_verifiable_tasks_jsonl(args.eval_tasks_jsonl)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = args.output_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "progress.jsonl"

    tokenizer = load_omni_tokenizer(args.donor_dir)
    omni = build_omni_modal_model(
        parent_manifest=args.parent_manifest,
        donor_dir=args.donor_dir,
        whisper_dir=args.whisper_dir,
        device=device,
        long_context_chunking=True,
    )

    # Always warm-start full base parent weights first (including frozen `embed_tokens` & `final_norm`).
    loaded_parent_tensors = load_warmstart_model_weights(init_ckpt, omni)

    param_groups, trainable_params = configure_phase4_rlvr_parameters(
        omni,
        None,
        lr=args.lr,
        source_lr_scale=args.source_lr_scale,
        lexical_lr_scale=args.lexical_lr_scale,
    )
    optimizer = build_optimizer(param_groups, args.optimizer, args.weight_decay)

    warp_buffer = HostWARPAnchorBuffer(
        omni,
        ema_decay=args.ema_decay,
        slerp_alpha=args.slerp_alpha,
        pin_memory=True,
    )

    step = 0
    if args.mode == "resume":
        assert args.checkpoint_dir is not None
        manifest = load_omni_checkpoint(args.checkpoint_dir, omni, optimizer)
        step = int(manifest["cursor"]["step"])
        warp_state_path = args.checkpoint_dir / "warp_state.safetensors"
        if warp_state_path.is_file():
            warp_buffer.load_state_dict_tensors(load_file(str(warp_state_path), device="cpu"))

    media = MediaResolver(grounded_dir=args.grounded_dir, sources_dir=args.sources_dir)
    task_iter = iter_shuffled_tasks(train_rows, seed=args.seed + step)

    sft_ds: OmniShardDataset | None = None
    cpt_ds: OmniShardDataset | None = None
    sft_iter = None
    cpt_iter = None
    if args.sft_replay_weight > 0.0 and args.sft_replay_dir.is_dir():
        sft_ds = OmniShardDataset(
            args.sft_replay_dir,
            split="train",
            max_batch_tokens=args.replay_batch_tokens,
            max_batch_images=8,
            max_batch_videos=2,
            max_batch_audios=8,
            max_batch_episodes=16,
            max_image_dim=args.max_image_dim,
            whisper_dir=args.whisper_dir,
            seed=args.seed + step,
        )
        sft_iter = sft_ds.iter_batches(device, shuffle=True, infinite=True, prefetch=1)
    if args.cpt_replay_weight > 0.0 and args.cpt_replay_dir.is_dir():
        cpt_ds = OmniShardDataset(
            args.cpt_replay_dir,
            split="train",
            max_batch_tokens=args.replay_batch_tokens,
            max_batch_images=4,
            max_batch_videos=1,
            max_batch_audios=4,
            max_batch_episodes=16,
            max_image_dim=args.max_image_dim,
            whisper_dir=args.whisper_dir,
            seed=args.seed + 999 + step,
        )
        cpt_iter = cpt_ds.iter_batches(device, shuffle=True, infinite=True, prefetch=1)

    verifier_pool = ThreadPoolExecutor(max_workers=args.verifier_workers)

    append_progress(
        log_path,
        event="ready",
        step=step,
        phase=4,
        mode=args.mode,
        max_updates=args.max_updates,
        loaded_parent_tensors=loaded_parent_tensors,
        trainable_tensors=len(trainable_params),
        train_task_count=len(train_rows),
        eval_task_count=len(eval_rows),
    )

    try:
        while step < args.max_updates:
            step_t0 = time.monotonic()
            active_packs: list[dict[str, Any]] = []
            sampled_rewards: list[float] = []
            cot_leaks = 0
            skipped_zero_var = 0
            max_attempts = args.prompts_per_step * 6

            for _ in range(max_attempts):
                if len(active_packs) >= args.prompts_per_step:
                    break
                task = next(task_iter)
                pack = rollout_group_for_task(
                    omni,
                    tokenizer,
                    media,
                    task,
                    group_size=args.group_size,
                    max_prompt_tokens=args.max_prompt_tokens,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_image_dim=args.max_image_dim,
                    device=device,
                    verifier_pool=verifier_pool,
                )
                sampled_rewards.extend(pack["rewards"])
                cot_leaks += int(pack.get("cot_leaks", 0))
                if pack["has_signal"]:
                    active_packs.append(pack)
                else:
                    skipped_zero_var += 1

            if not active_packs:
                append_progress(
                    log_path,
                    event="zero_variance_round",
                    step=step,
                    mean_reward=sum(sampled_rewards) / max(len(sampled_rewards), 1),
                    cot_leaks=cot_leaks,
                )
                continue

            # Beat B2: Swap in host-RAM WARP `theta_anchor` to compute exact `anchor_logprobs`
            warp_buffer.swap_in_anchor(omni)
            try:
                omni.eval()
                with torch.no_grad():
                    lm_w = omni.engine.core.lm_head.weight
                    for pack in active_packs:
                        sup_h_anc = forward_rollout_pack(omni, pack)
                        pack["anchor_logprobs"] = sharded_selected_logprobs(
                            sup_h_anc, pack["targets"], lm_w
                        )
            finally:
                warp_buffer.restore_live_policy(omni)

            # Beat C: Policy gradient + Schulman KL + SFT/Omni & CPT co-training update
            omni.train()
            omni.vision.patch_embed.eval()
            omni.vision.pos_embed.eval()
            omni.vision.blocks.eval()
            omni.audio.encoder.eval()
            optimizer.zero_grad(set_to_none=True)

            total_policy_loss = 0.0
            total_kl = 0.0
            total_clip = 0.0
            rl_tokens = 0
            scale_pack = 1.0 / len(active_packs)
            for pack in active_packs:
                sup_h = forward_rollout_pack(omni, pack)
                rl_loss, rl_metrics = sharded_rloo_kl_loss(
                    sup_h,
                    pack["targets"],
                    omni.engine.core.lm_head.weight,
                    pack["old_logprobs"],
                    pack["anchor_logprobs"],
                    pack["token_advantages"],
                    eps_low=args.eps_low,
                    eps_high=args.eps_high,
                    kl_beta=args.kl_beta,
                )
                (rl_loss * scale_pack).backward()
                total_policy_loss += rl_metrics["policy_loss"] * scale_pack
                total_kl += rl_metrics["kl_div"] * scale_pack
                total_clip += rl_metrics["clip_frac"] * scale_pack
                rl_tokens += int(pack["targets"].numel())
                del sup_h, rl_loss

            sft_loss_val = 0.0
            if sft_iter is not None and args.sft_replay_weight > 0.0:
                sft_batch = next(sft_iter)
                sft_loss = compute_supervised_replay_loss(omni, sft_batch, device)
                sft_loss_val = float(sft_loss.item())
                (sft_loss * args.sft_replay_weight).backward()
                del sft_batch, sft_loss

            cpt_loss_val = 0.0
            if cpt_iter is not None and args.cpt_replay_weight > 0.0:
                cpt_batch = next(cpt_iter)
                cpt_loss = compute_supervised_replay_loss(omni, cpt_batch, device)
                cpt_loss_val = float(cpt_loss.item())
                (cpt_loss * args.cpt_replay_weight).backward()
                del cpt_batch, cpt_loss

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item()
            )
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite Phase 4 RLVR grad_norm at step {step + 1}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            warp_buffer.update_ema(omni)
            step += 1
            if step % args.anchor_refresh_interval == 0:
                warp_buffer.refresh_slerp_anchor()

            elapsed = max(time.monotonic() - step_t0, 1e-9)
            if step <= 4 or step % args.log_interval == 0 or step == args.max_updates:
                append_progress(
                    log_path,
                    event="rlvr_step",
                    step=step,
                    phase=4,
                    mean_reward=sum(sampled_rewards) / max(len(sampled_rewards), 1),
                    cot_leaks=cot_leaks,
                    policy_loss=total_policy_loss,
                    kl_div=total_kl,
                    clip_frac=total_clip,
                    sft_replay_loss=sft_loss_val,
                    cpt_replay_loss=cpt_loss_val,
                    grad_norm=grad_norm,
                    skipped_zero_var=skipped_zero_var,
                    rl_tokens=rl_tokens,
                    step_seconds=elapsed,
                )

            if eval_rows and (step % args.val_interval == 0 or step == args.max_updates):
                eval_cap = len(eval_rows) if step == args.max_updates else args.max_eval_tasks
                eval_metrics = run_rlvr_eval(
                    omni,
                    tokenizer,
                    media,
                    eval_rows,
                    max_eval_tasks=eval_cap,
                    max_prompt_tokens=args.max_prompt_tokens,
                    max_new_tokens=args.max_new_tokens,
                    max_image_dim=args.max_image_dim,
                    device=device,
                    verifier_pool=verifier_pool,
                )
                append_progress(log_path, event="validation", step=step, phase=4, **eval_metrics)

            if step == 1 or step % args.save_interval == 0 or step == args.max_updates:
                if step == args.max_updates and args.final_pareto_alpha > 0.0:
                    warp_buffer.apply_final_pareto_slerp(omni, alpha=args.final_pareto_alpha)
                ckpt_dir = ckpt_root / f"step-{step:08d}"
                save_omni_checkpoint(
                    ckpt_dir,
                    omni,
                    optimizer,
                    cursor={"step": step},
                    phase="phase-4-rlvr",
                    contract=contract,
                )
                warp_tmp = ckpt_dir / ".warp_state.tmp"
                save_file(warp_buffer.state_dict_tensors(), str(warp_tmp))
                os.replace(warp_tmp, ckpt_dir / "warp_state.safetensors")
                prune_old_checkpoints(ckpt_root, keep_last=2)
                append_progress(
                    log_path,
                    event="checkpoint",
                    step=step,
                    phase=4,
                    checkpoint_dir=str(ckpt_dir),
                )

                if step == args.max_updates:
                    exported = export_full_omni_parent(
                        args.output_dir / "exported-parent",
                        omni,
                        step=step,
                        phase="phase-4-rlvr",
                        contract=contract,
                    )
                    append_progress(
                        log_path,
                        event="exported_parent",
                        step=step,
                        phase=4,
                        exported_dir=str(exported),
                    )
    finally:
        verifier_pool.shutdown(wait=True)
        media.close()
        if sft_ds is not None:
            sft_ds.close()
        if cpt_ds is not None:
            cpt_ds.close()

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return train_phase4_rlvr(args)


if __name__ == "__main__":
    raise SystemExit(main())

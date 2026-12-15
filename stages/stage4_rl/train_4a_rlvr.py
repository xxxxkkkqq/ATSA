"""Dedicated Phase 4 Retention-Safe Latent-CoT RLVR trainer (Single-Turn Multi-Domain).

Standalone implementation:
  - Defaults directly to `/data/turing-language-lab/omni-modal/prepared-v3/phase-4-rlvr/tasks.jsonl`
    (`44,059` bidirectionally verified tasks across Math, Python Unit Tests, Lean 4, and Multimodal)
    plus held-out `tasks-eval.jsonl` (`500` tasks).
  - Unified single-pass mixed text + multimodal generation via `PersistentRolloutEngine` with
    per-prompt domain token caps (`bbox=64`, `chartqa/vqa/mcq=96`, `mm_math=256`, `text=max_new_tokens`)
    and concurrent Beat-B CPU verifier pool (`ThreadPoolExecutor`).
  - Closed-loop competence-edge `StaircaseCurriculumSampler` with per-task exponential cooldown
    plus cross-step `signal_group_buffer` (`max_policy_lag = 2`) and zero-overhead Beat B1
    logprob reuse for on-policy (`lag == 0`) rollouts.
  - Full 3-Shield Anti-Forgetting Stack:
      1. Pinned host-RAM DeepMind WARP (`HostWARPAnchorBuffer`: `theta_init`, `theta_ema`,
         periodic Slerp `theta_anchor`, `warp_state.safetensors`, final Pareto Slerp).
      2. Unbiased Leave-One-Out RLOO + asymmetric Clip-Higher (`0.20`/`0.28`) + non-negative
         Schulman KL + every-step SFT/Omni (`0.15`) & CPT (`0.05`) co-training.
      3. Pillar-4 Workspace Parameter Isolation (`1.0x` `Controller + PROCEDURE + MemoryCell`,
         `0.2x` source/readers, `0.0x` frozen lexical embeddings & donor encoders).
  - Resume-safe parent reload (`contract["init_from_checkpoint"]`) and complete `376`/`401`-tensor
    `exported-parent/` publication at `step == max_updates`.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from pathlib import Path
import random
import sys
import time
import tokenize
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.omni_curriculum import (  # noqa: E402
    CoverageFirstTaskSampler,
    StaircaseCurriculumSampler,
    extract_task_domain,
    extract_task_id,
    extract_task_tier,
)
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
    resolve_chat_stop_ids,
    resolve_recorded_checkpoint,
)
from src.rlvr_core import (  # noqa: E402
    HostWARPAnchorBuffer,
    compute_rloo_advantages,
    configure_phase4_rlvr_parameters,
    sharded_rloo_kl_loss,
    sharded_selected_logprobs,
)
from src.rlvr_verifiers import (  # noqa: E402
    BBoxCollapseGuard,
    close_all_lean_lsp_workers,
    evict_idle_lean_lsp_workers,
    has_explicit_cot_leak,
    score_verifiable_task,
)
from src.rlvr_training_state import (  # noqa: E402
    checkpoint_name,
    coverage_fields,
    load_coverage_state,
    save_rl_training_checkpoint,
    training_complete,
)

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

SUPER_PACK_MAX_TOKENS = 5120
MAX_POLICY_LAG = 2
MAX_WAVES_PER_ROUND = 3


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
    parser.add_argument("--coverage-epochs", type=int, default=0,
                        help="Score every task this many times; replaces the update stop cap.")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--prompts-per-step", type=int, default=2)
    parser.add_argument("--max-prompt-tokens", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--source-lr-scale", type=float, default=0.2)
    parser.add_argument("--lexical-lr-scale", type=float, default=0.0)
    parser.add_argument("--moe-lr-scale", type=float, default=1.0)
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
    parser.add_argument("--replay-batch-tokens", type=int, default=2048)
    parser.add_argument("--max-image-dim", type=int, default=640)
    parser.add_argument("--verifier-workers", type=int, default=6)
    parser.add_argument("--curriculum", choices=("staircase", "uniform"), default="staircase")
    parser.add_argument("--val-interval", type=int, default=250)
    parser.add_argument("--max-eval-tasks", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--optimizer", choices=("adamw8bit", "adamw"), default="adamw8bit")
    parser.add_argument("--save-interval", type=int, default=200)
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
        fail("--mode start requires --init-from-checkpoint (e.g. Phase 2B/2C parent checkpoint)")
    if args.mode == "resume" and args.checkpoint_dir is None:
        fail("--mode resume requires --checkpoint-dir")
    if args.group_size < 2:
        fail("--group-size must be >= 2 for Leave-One-Out RLOO")
    if args.coverage_epochs < 0:
        fail("--coverage-epochs must be non-negative")
    if args.prompts_per_step < 1 or args.max_updates < 1:
        fail("--prompts-per-step and --max-updates must be >= 1")
    if args.max_prompt_tokens < 32 or args.max_new_tokens < 1:
        fail("invalid prompt/generation token budgets")
    if args.temperature <= 0.0 or not (0.0 < args.top_p <= 1.0):
        fail("--temperature must be > 0 and --top-p in (0, 1]")
    if (
        args.lr <= 0.0
        or args.source_lr_scale < 0.0
        or args.lexical_lr_scale < 0.0
        or args.moe_lr_scale < 0.0
    ):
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
        "moe_lr_scale": float(args.moe_lr_scale),
        "eps_low": float(args.eps_low),
        "eps_high": float(args.eps_high),
        "kl_beta": float(args.kl_beta),
        "sft_replay_weight": float(args.sft_replay_weight),
        "cpt_replay_weight": float(args.cpt_replay_weight),
        "ema_decay": float(args.ema_decay),
        "slerp_alpha": float(args.slerp_alpha),
        "anchor_refresh_interval": int(args.anchor_refresh_interval),
        "final_pareto_alpha": float(args.final_pareto_alpha),
        "curriculum": str(args.curriculum),
        "coverage_epochs": int(args.coverage_epochs),
    }


def export_full_omni_parent(
    export_dir: Path,
    omni: Any,
    *,
    step: int,
    phase: str,
    contract: dict[str, Any],
) -> Path:
    """Export all non-frozen-encoder Omni tensors (`376` dense or `401` with Stage 2C MoE)."""
    return export_filtered_parent_checkpoint(
        export_dir,
        omni,
        step=step,
        phase=phase,
        contract=contract,
        exclude_prefixes=FROZEN_OMNI_ENCODER_PREFIXES,
    )


def _neutralize_string_literals(src: str) -> str:
    """Replace string tokens with empty quotes (preserving newlines) so ast.parse emits zero SyntaxWarnings."""
    out: list[tokenize.TokenInfo] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.STRING:
                nl = tok.string.count("\n")
                rep = ('"""' + ("\n" * nl) + '"""') if nl else "''"
                out.append(tok._replace(string=rep))
            else:
                out.append(tok)
        return tokenize.untokenize(out)
    except (tokenize.TokenError, IndentationError):
        return src


def _extract_tested_function_signature(row: dict[str, Any]) -> str | None:
    """Extract the exact `def <fn>(...):` contract invoked by `test_code` when missing from prompt."""
    import ast

    test_code = str(row.get("test_code") or "")
    ref_sol = str(row.get("reference_solution") or "")
    fdecl = str(row.get("function_decl") or "").strip()

    defs_by_name: dict[str, str] = {}
    if ref_sol:
        for line in ref_sol.splitlines():
            s = line.strip()
            if s.startswith("def ") and "(" in s and s.endswith(":"):
                fn_name = s[4 : s.index("(")].strip()
                if fn_name and not fn_name.startswith("_"):
                    defs_by_name[fn_name] = s
    if fdecl.startswith("def ") and "(" in fdecl:
        fn_name = fdecl[4 : fdecl.index("(")].strip()
        if fn_name and fn_name not in defs_by_name:
            defs_by_name[fn_name] = fdecl if fdecl.endswith(":") else fdecl + ":"

    called_names: list[str] = []
    if test_code:
        try:
            tree = ast.parse(_neutralize_string_literals(test_code))
            test_defs = {
                n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
            }
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    nm = node.func.id
                    if nm not in test_defs and not nm.startswith("test_") and nm not in called_names:
                        called_names.append(nm)
        except SyntaxError:
            pass

    for nm in called_names:
        if nm in defs_by_name:
            return defs_by_name[nm]
    if fdecl.startswith("def ") and "(" in fdecl:
        return fdecl if fdecl.endswith(":") else fdecl + ":"
    if defs_by_name:
        return next(iter(defs_by_name.values()))
    return None


def load_verifiable_tasks_jsonl(tasks_jsonl: Path) -> list[dict[str, Any]]:
    def prompt_problem_body(text: str) -> str:
        return " ".join(str(text or "").split())

    path = Path(tasks_jsonl)
    if not path.is_file():
        raise FileNotFoundError(f"RLVR task bank not found: {path}")
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("media_refs") and not prompt_problem_body(str(row.get("prompt") or "")):
            continue
        if str(row.get("verifier") or "") == "code_test":
            sig = _extract_tested_function_signature(row)
            if sig:
                fn_name = sig[4 : sig.index("(")].strip()
                prompt_s = str(row.get("prompt") or "")
                if fn_name and fn_name not in prompt_s:
                    row["prompt"] = f"{prompt_s.rstrip()}\nRequired function signature: `{sig}`"
        if not row.get("task_id"):
            row["task_id"] = f"rlvr_task_{idx}"
        raw_tier = row.get("difficulty_tier", 1)
        try:
            tier = int(raw_tier)
        except (TypeError, ValueError):
            tier = 1
        row["difficulty_tier"] = tier if tier in (1, 2, 3) else 1
        raw_score = row.get("difficulty_score")
        if raw_score is not None:
            try:
                row["difficulty_score"] = float(raw_score)
            except (TypeError, ValueError):
                row["difficulty_score"] = 0.5
        rows.append(row)
    if not rows:
        raise ValueError(f"empty RLVR task bank: {path}")
    return rows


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


def _tile_single_episode_vision(single_vis: Any, num_eps: int) -> Any:
    """Replicate a single-episode `SensoryOutput` across `num_eps` packed episodes."""
    if single_vis is None or num_eps == 1:
        return single_vis
    import torch
    from src.omni_vision import SensoryOutput

    dev = single_vis.slots.device
    ep_range = torch.arange(num_eps, dtype=torch.int32, device=dev)
    n_anc = single_vis.anchors.shape[0]
    n_slots = single_vis.slots.shape[0]
    return SensoryOutput(
        anchors=single_vis.anchors.repeat(num_eps, 1),
        anchor_episode_ids=ep_range.repeat_interleave(n_anc),
        anchor_first_visible=single_vis.anchor_first_visible.repeat(num_eps),
        slots=single_vis.slots.repeat(num_eps, 1),
        coords=single_vis.coords.repeat(num_eps, 1),
        scale_ids=single_vis.scale_ids.repeat(num_eps),
        episode_ids=ep_range.repeat_interleave(n_slots),
        first_visible=single_vis.first_visible.repeat(num_eps),
    )


def _concat_episode_visions(per_ep_visions: list[Any], device: Any) -> Any:
    """Pack per-episode single-episode `SensoryOutput` items into a multi-episode `SensoryOutput`."""
    import torch
    from src.omni_vision import SensoryOutput

    anchors, anc_eps, anc_fvis = [], [], []
    slots, coords, scales, slot_eps, fvis = [], [], [], [], []
    for ep_i, vis in enumerate(per_ep_visions):
        if vis is None:
            continue
        n_anc = vis.anchors.shape[0]
        n_sl = vis.slots.shape[0]
        anchors.append(vis.anchors)
        anc_eps.append(torch.full((n_anc,), ep_i, dtype=torch.int32, device=device))
        anc_fvis.append(vis.anchor_first_visible)
        slots.append(vis.slots)
        coords.append(vis.coords)
        scales.append(vis.scale_ids)
        slot_eps.append(torch.full((n_sl,), ep_i, dtype=torch.int32, device=device))
        fvis.append(vis.first_visible)
    if not anchors:
        return None
    return SensoryOutput(
        anchors=torch.cat(anchors, dim=0),
        anchor_episode_ids=torch.cat(anc_eps, dim=0),
        anchor_first_visible=torch.cat(anc_fvis, dim=0),
        slots=torch.cat(slots, dim=0),
        coords=torch.cat(coords, dim=0),
        scale_ids=torch.cat(scales, dim=0),
        episode_ids=torch.cat(slot_eps, dim=0),
        first_visible=torch.cat(fvis, dim=0),
    )


def _domain_max_new_tokens(task: dict[str, Any], max_new_tokens: int) -> int:
    """Per-prompt token budget by domain so short slots compact early and Lean 4 avoids mid-proof truncation."""
    cap = int(max_new_tokens)
    kind = str(task.get("verifier") or "").lower()
    if kind == "bbox":
        return min(cap, 64)
    if kind in ("chartqa", "short_qa", "mcq", "vqa"):
        return min(cap, 96)
    has_img = any(r.get("type") == "image" for r in (task.get("media_refs") or []))
    if has_img:
        return min(cap, 256)
    if kind == "lean4" and cap >= 512:
        return max(cap, 768)
    return cap


_mm_generation_budget = _domain_max_new_tokens


def _encode_single_episode_vision(omni: Any, decoded_imgs: list[tuple[int, Any]]) -> Any:
    if not decoded_imgs:
        return None
    dev = omni.vision.pos_embed.weight.device
    return omni.vision.forward_items(
        videos_or_images=[
            ten if ten.device == dev else ten.to(device=dev, non_blocking=True)
            for _, ten in decoded_imgs
        ],
        episode_ids=[0] * len(decoded_imgs),
        first_visible=[fvis for fvis, _ in decoded_imgs],
    )


def _prepare_task_vision(
    omni: Any,
    media: Any,
    task: dict[str, Any],
    prompt_ids: list[int],
    *,
    max_image_dim: int,
    device: Any,
    keep_cpu_copy: bool = True,
) -> tuple[list[tuple[int, Any]], Any | None]:
    """Decode task images once (caching CPU tensors so Beat B2/B3 skip PNG re-decode) and run ViT."""
    import torch
    from src.omni_data import VISION_ANCHORS, decode_image_bytes
    from src.omni_vision import IMAGE_PAD_ID

    refs = task.get("media_refs") or []
    img_refs = [r for r in refs if r.get("type") == "image"]
    if not img_refs:
        return [], None
    prompt_t = torch.tensor(prompt_ids, dtype=torch.long)
    img_pads = torch.nonzero(prompt_t == IMAGE_PAD_ID, as_tuple=False).flatten()
    if img_pads.numel() != len(img_refs) * VISION_ANCHORS:
        return [], None

    d_imgs_gpu: list[tuple[int, Any]] = []
    d_imgs_cpu: list[tuple[int, Any]] = []
    for idx_img, ref in enumerate(img_refs):
        first_vis = int(img_pads[idx_img * VISION_ANCHORS].item())
        raw = media.fetch_image_bytes(ref)
        ten_gpu = decode_image_bytes(raw, device=device, max_dim=max_image_dim)
        d_imgs_gpu.append((first_vis, ten_gpu))
        if keep_cpu_copy:
            d_imgs_cpu.append((first_vis, ten_gpu.detach().to(device="cpu")))
    vis_out = _encode_single_episode_vision(omni, d_imgs_gpu)
    return d_imgs_cpu, vis_out


def _trim_generated_ids(
    raw_gen_ids: list[int],
    stop_ids: set[int],
    im_end_id: int,
    *,
    ensure_nonempty: bool = True,
) -> list[int]:
    trimmed: list[int] = []
    for tok in raw_gen_ids:
        tok_i = int(tok)
        trimmed.append(tok_i)
        if tok_i in stop_ids:
            break
    if not trimmed and ensure_nonempty:
        trimmed.append(int(im_end_id))
    return trimmed


def _build_pack_arrays(
    seqs: list[list[int]],
    p_len: int,
    advantages: Any,
    device: Any,
) -> tuple[list[int], Any, Any, Any, Any]:
    import torch

    lengths = [len(s) for s in seqs]
    flat_ids = torch.tensor([tok for s in seqs for tok in s], dtype=torch.long, device=device)
    pred_mask = torch.zeros(flat_ids.numel(), dtype=torch.bool, device=device)
    target_list: list[int] = []
    adv_tokens: list[float] = []
    adv_vals = (
        [float(x) for x in advantages.tolist()]
        if hasattr(advantages, "tolist")
        else [float(x) for x in advantages]
    )
    offset = 0
    for i, s in enumerate(seqs):
        ln = len(s)
        pred_mask[offset + p_len - 1 : offset + ln - 1] = True
        gen_slice = s[p_len:ln]
        target_list.extend(gen_slice)
        adv_tokens.extend([adv_vals[i]] * len(gen_slice))
        offset += ln
    targets_dev = torch.tensor(target_list, dtype=torch.long, device=device)
    token_adv_dev = torch.tensor(adv_tokens, dtype=torch.float32, device=device)
    return lengths, flat_ids, pred_mask, targets_dev, token_adv_dev


def pack_group_rollouts_multimodal(group: dict[str, Any], device: Any) -> dict[str, Any]:
    """Materialize CUDA packed metadata, Sweep-2 schedule, and targets from a compact rollout group."""
    import torch
    from src.omni_core import build_packed_metadata, build_sweep2_schedule

    if "input_ids" in group and "packed" in group and "schedule" in group:
        return group

    lengths, flat_ids, pred_mask, targets_dev, token_adv_dev = _build_pack_arrays(
        group["seqs"],
        int(group["p_len"]),
        group["advantages"],
        device,
    )
    packed = build_packed_metadata(lengths, device)
    schedule = build_sweep2_schedule(packed, pred_mask)
    saved_old_lp = group.get("old_logprobs")
    old_lp_dev = (
        saved_old_lp.to(device=device, dtype=torch.float32)
        if saved_old_lp is not None
        else None
    )
    return {
        "has_signal": True,
        "rewards": group["rewards"],
        "mean_reward": group["mean_reward"],
        "cot_leaks": int(group.get("cot_leaks", 0)),
        "difficulty_tier": int(group.get("difficulty_tier", 1)),
        "lengths": lengths,
        "pred_mask": pred_mask,
        "input_ids": flat_ids,
        "packed": packed,
        "schedule": schedule,
        "targets": targets_dev,
        "token_advantages": token_adv_dev,
        "old_logprobs": old_lp_dev,
        "decoded_imgs": group.get("decoded_imgs") or [],
        "num_eps": int(group["num_eps"]),
        "group_target_denom": int(group.get("group_target_denom", targets_dev.numel())),
    }


def split_oversized_rollout_group(
    group: dict[str, Any],
    *,
    max_tokens: int = SUPER_PACK_MAX_TOKENS,
) -> list[dict[str, Any]]:
    """Split an oversized single rollout group into <= `max_tokens` sub-groups preserving exact RLOO weights."""
    if "input_ids" in group and "packed" in group and "schedule" in group:
        return [group]
    seqs: list[list[int]] = group["seqs"]
    total_tokens = sum(len(s) for s in seqs)
    if total_tokens <= max_tokens or len(seqs) <= 1:
        return [group]

    p_len = int(group["p_len"])
    advs = list(group["advantages"])
    saved_old_lp = group.get("old_logprobs")
    total_group_targets = sum(max(len(s) - p_len, 0) for s in seqs)

    sub_groups: list[dict[str, Any]] = []
    cur_seqs: list[list[int]] = []
    cur_advs: list[float] = []
    cur_toks = 0
    lp_off = 0
    cur_lp_start = 0
    cur_lp_len = 0

    def _flush() -> None:
        sub_old_lp = (
            saved_old_lp[cur_lp_start : cur_lp_start + cur_lp_len]
            if saved_old_lp is not None
            else None
        )
        sub = dict(group)
        sub["seqs"] = list(cur_seqs)
        sub["advantages"] = list(cur_advs)
        sub["old_logprobs"] = sub_old_lp
        sub["num_eps"] = len(cur_seqs)
        sub["group_target_denom"] = total_group_targets
        sub_groups.append(sub)

    for seq, adv in zip(seqs, advs):
        s_len = len(seq)
        t_len = max(s_len - p_len, 0)
        if cur_seqs and cur_toks + s_len > max_tokens:
            _flush()
            cur_seqs = [seq]
            cur_advs = [adv]
            cur_toks = s_len
            cur_lp_start = lp_off
            cur_lp_len = t_len
        else:
            if not cur_seqs:
                cur_lp_start = lp_off
            cur_seqs.append(seq)
            cur_advs.append(adv)
            cur_toks += s_len
            cur_lp_len += t_len
        lp_off += t_len
    if cur_seqs:
        _flush()
    return sub_groups


def merge_rollout_packs(
    packs: list[dict[str, Any]],
    device: Any,
    *,
    max_tokens: int = SUPER_PACK_MAX_TOKENS,
    num_logical_groups: int | None = None,
) -> list[dict[str, Any]]:
    """Merge multiple active rollout packs into super-packs (`<= max_tokens`) with exact per-pack weights.

    Supports both precomputed `old_logprobs` (`lag >= 1` from `signal_group_buffer`) and `None`
    (`lag == 0` on-policy groups whose `old_logprobs` are extracted directly from Beat B3 `sup_h.detach()`),
    including mixed super-packs combining `lag == 0` and `lag >= 1` segments.
    """
    import torch
    from src.omni_core import build_packed_metadata, build_sweep2_schedule

    if not packs:
        return []
    total_packs = len(packs)
    denom_groups = total_packs if num_logical_groups is None else max(int(num_logical_groups), 1)
    if total_packs == 1:
        p = packs[0]
        n_tok = int(p["targets"].numel())
        n_denom = max(int(p.get("group_target_denom", n_tok)), 1)
        p_copy = dict(p)
        p_copy["token_weights"] = torch.full(
            (n_tok,), 1.0 / float(denom_groups * n_denom), dtype=torch.float32, device=device
        )
        p_copy["pack_vision_groups"] = [(int(p["num_eps"]), p["decoded_imgs"])]
        p_copy["old_lp_segments"] = [(n_tok, p.get("old_logprobs"))]
        return [p_copy]

    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_toks = 0
    for p in packs:
        p_toks = int(p["input_ids"].numel())
        if cur and cur_toks + p_toks > max_tokens:
            chunks.append(cur)
            cur = [p]
            cur_toks = p_toks
        else:
            cur.append(p)
            cur_toks += p_toks
    if cur:
        chunks.append(cur)

    merged_list: list[dict[str, Any]] = []
    for chunk in chunks:
        all_lengths: list[int] = []
        vision_groups: list[tuple[int, list[tuple[int, Any]]]] = []
        weights_parts: list[torch.Tensor] = []
        old_lp_segments: list[tuple[int, Any]] = []
        for p in chunk:
            all_lengths.extend(p["lengths"])
            vision_groups.append((int(p["num_eps"]), p["decoded_imgs"]))
            n_t = int(p["targets"].numel())
            n_denom = max(int(p.get("group_target_denom", n_t)), 1)
            old_lp_segments.append((n_t, p.get("old_logprobs")))
            weights_parts.append(
                torch.full(
                    (n_t,),
                    1.0 / float(denom_groups * n_denom),
                    dtype=torch.float32,
                    device=device,
                )
            )
        flat_ids = torch.cat([p["input_ids"] for p in chunk], dim=0)
        pred_mask = torch.cat([p["pred_mask"] for p in chunk], dim=0)
        packed = build_packed_metadata(all_lengths, device)
        schedule = build_sweep2_schedule(packed, pred_mask)
        all_have_old_lp = all(seg_lp is not None for _, seg_lp in old_lp_segments)
        merged_old_lp = (
            torch.cat(
                [seg_lp.to(device=device, dtype=torch.float32) for _, seg_lp in old_lp_segments],
                dim=0,
            )
            if all_have_old_lp
            else None
        )
        merged: dict[str, Any] = {
            "has_signal": True,
            "lengths": all_lengths,
            "pred_mask": pred_mask,
            "input_ids": flat_ids,
            "packed": packed,
            "schedule": schedule,
            "targets": torch.cat([p["targets"] for p in chunk], dim=0),
            "token_advantages": torch.cat([p["token_advantages"] for p in chunk], dim=0),
            "old_logprobs": merged_old_lp,
            "old_lp_segments": old_lp_segments,
            "token_weights": torch.cat(weights_parts, dim=0),
            "pack_vision_groups": vision_groups,
            "decoded_imgs": [],
            "num_eps": sum(int(p["num_eps"]) for p in chunk),
        }
        if all("anchor_logprobs" in p for p in chunk):
            merged["anchor_logprobs"] = torch.cat([p["anchor_logprobs"] for p in chunk], dim=0)
        merged_list.append(merged)
    return merged_list


def forward_rollout_pack(omni: Any, rollout_pack: dict[str, Any]) -> Any:
    vision_out = None
    pack_vis_groups = rollout_pack.get("pack_vision_groups")
    if pack_vis_groups is not None:
        per_ep_vis: list[Any] = []
        any_vis = False
        for n_eps, d_imgs in pack_vis_groups:
            if d_imgs:
                sv = _encode_single_episode_vision(omni, d_imgs)
                per_ep_vis.extend([sv] * int(n_eps))
                any_vis = True
            else:
                per_ep_vis.extend([None] * int(n_eps))
        if any_vis:
            vision_out = _concat_episode_visions(per_ep_vis, rollout_pack["input_ids"].device)
    else:
        decoded_imgs = rollout_pack["decoded_imgs"]
        if decoded_imgs:
            single_vis = _encode_single_episode_vision(omni, decoded_imgs)
            vision_out = _tile_single_episode_vision(single_vis, int(rollout_pack["num_eps"]))
    hidden = omni.forward_packed(
        rollout_pack["input_ids"],
        rollout_pack["packed"],
        rollout_pack["schedule"],
        vision_output=vision_out,
        audio_output=None,
    )
    return hidden[rollout_pack["schedule"].loss_subindices]


def _populate_surplus_old_logprobs(
    omni: Any,
    surplus_groups: list[dict[str, Any]],
    device: Any,
) -> None:
    """Record exact 1D CPU `old_logprobs` under current `theta_t` for surplus buffered groups."""
    if not surplus_groups:
        return
    import torch

    packs = [pack_group_rollouts_multimodal(g, device) for g in surplus_groups]
    chunks: list[list[tuple[dict[str, Any], dict[str, Any]]]] = []
    cur: list[tuple[dict[str, Any], dict[str, Any]]] = []
    cur_toks = 0
    for g, p in zip(surplus_groups, packs):
        p_toks = int(p["input_ids"].numel())
        if cur and cur_toks + p_toks > SUPER_PACK_MAX_TOKENS:
            chunks.append(cur)
            cur = [(g, p)]
            cur_toks = p_toks
        else:
            cur.append((g, p))
            cur_toks += p_toks
    if cur:
        chunks.append(cur)

    prev_ckpt = omni.engine.gradient_checkpointing
    omni.engine.gradient_checkpointing = False
    try:
        omni.eval()
        with torch.no_grad():
            lm_w = omni.engine.core.lm_head.weight
            for chunk in chunks:
                chunk_packs = [p for _, p in chunk]
                chunk_toks = sum(int(p["input_ids"].numel()) for p in chunk_packs)
                sp = merge_rollout_packs(
                    chunk_packs,
                    device,
                    max_tokens=max(SUPER_PACK_MAX_TOKENS, chunk_toks),
                )[0]
                sup_h = forward_rollout_pack(omni, sp)
                lp_cpu = sharded_selected_logprobs(sup_h, sp["targets"], lm_w).to(device="cpu")
                off = 0
                for g, p in chunk:
                    n_t = int(p["targets"].numel())
                    g["old_logprobs"] = lp_cpu[off : off + n_t].clone()
                    off += n_t
    finally:
        omni.engine.gradient_checkpointing = prev_ckpt


def _build_rollout_engine(
    omni: Any,
    *,
    max_batch_size: int,
    max_seq_cap: int,
    max_sensory_groups: int,
    max_image_dim: int,
) -> Any:
    from src.omni_decode import PersistentRolloutEngine

    eff_batch = max(16, int(max_batch_size))
    eff_seq = max(1024, int(max_seq_cap))
    eff_groups = max(8, int(max_sensory_groups))
    eff_slots = max(1024, 2 * ((int(max_image_dim) + 31) // 32) ** 2)
    buckets = tuple(sorted({b for b in (eff_batch, 64, 32, 16, 8, 4) if b <= eff_batch}, reverse=True))
    return PersistentRolloutEngine(
        omni,
        max_batch_size=eff_batch,
        max_seq_cap=eff_seq,
        max_sensory_groups=eff_groups,
        max_sensory_slots=eff_slots,
        buckets=buckets,
        fused_norms=True,
    )


def rollout_wave_pipelined(
    omni: Any,
    tokenizer: Any,
    media: Any,
    wave_tasks: list[dict[str, Any]],
    *,
    group_size: int,
    max_prompt_tokens: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    max_image_dim: int,
    device: Any,
    verifier_pool: ThreadPoolExecutor | None = None,
    rollout_engine: Any | None = None,
    bbox_collapse_guard: BBoxCollapseGuard | None = None,
    bbox_continuous_shaping: bool = False,
) -> list[dict[str, Any]]:
    """Unified single-pass mixed text + multimodal rollout wave via `PersistentRolloutEngine` + async CPU verifiers."""
    import torch

    if not wave_tasks:
        return []

    stop_ids, im_end_id = resolve_chat_stop_ids(tokenizer)
    stop_ids_tuple = tuple(sorted(stop_ids))

    engine = rollout_engine
    if engine is None:
        engine = _build_rollout_engine(
            omni,
            max_batch_size=max(64, len(wave_tasks) * group_size),
            max_seq_cap=max(4096, max_prompt_tokens + max_new_tokens + 64),
            max_sensory_groups=max(16, len(wave_tasks)),
            max_image_dim=max_image_dim,
        )

    engine_max_batch = int(getattr(engine, "max_batch_size", 64))
    engine_max_groups = int(getattr(engine, "max_sensory_groups", 16))
    prompts_per_call = max(1, min(engine_max_batch // group_size, engine_max_groups))

    prev_ckpt = omni.engine.gradient_checkpointing
    omni.engine.gradient_checkpointing = False
    try:
        omni.eval()
        with torch.no_grad():
            prompts_all: list[list[int]] = []
            vis_all: list[Any | None] = []
            d_imgs_cpu_all: list[list[tuple[int, Any]]] = []
            budgets_all: list[int] = []
            for task in wave_tasks:
                p_ids = encode_prompt_prefix(tokenizer, task["prompt"], max_prompt_tokens)
                d_imgs_cpu, vis_out = _prepare_task_vision(
                    omni,
                    media,
                    task,
                    p_ids,
                    max_image_dim=max_image_dim,
                    device=device,
                    keep_cpu_copy=True,
                )
                prompts_all.append(p_ids)
                vis_all.append(vis_out)
                d_imgs_cpu_all.append(d_imgs_cpu)
                budgets_all.append(_domain_max_new_tokens(task, max_new_tokens))

            trimmed_by_idx: list[list[list[int]]] = [[] for _ in wave_tasks]
            resp_texts_by_idx: list[list[str]] = [[] for _ in wave_tasks]
            leaks_by_idx: list[int] = [0] * len(wave_tasks)
            futs_by_idx: list[list[Any] | None] = [None] * len(wave_tasks)
            rewards_by_idx: list[list[float] | None] = [None] * len(wave_tasks)

            for start in range(0, len(wave_tasks), prompts_per_call):
                end = min(start + prompts_per_call, len(wave_tasks))
                sub_prompts = prompts_all[start:end]
                sub_vis = vis_all[start:end]
                sub_budgets = budgets_all[start:end]
                gen_lists = engine.generate_grouped(
                    sub_prompts,
                    group_size=group_size,
                    vision_outputs=sub_vis if any(v is not None for v in sub_vis) else None,
                    audio_outputs=None,
                    max_new_tokens=sub_budgets,
                    stop_ids=stop_ids_tuple,
                    temperature=temperature,
                    top_p=top_p,
                    compact_interval=16,
                )

                # Immediately decode & dispatch CPU verification concurrently across verifier_pool
                for local_i, orig_idx in enumerate(range(start, end)):
                    task = wave_tasks[orig_idx]
                    score_task = (
                        {**task, "continuous_shaping": True}
                        if (bbox_continuous_shaping and str(task.get("verifier") or "").lower() == "bbox")
                        else task
                    )
                    base = local_i * group_size
                    raw_group = gen_lists[base : base + group_size]
                    t_group: list[list[int]] = []
                    txt_group: list[str] = []
                    futs_or_vals: list[Any] = []
                    dedup_scores: dict[tuple[str, tuple[int, ...]], Any] = {}
                    leaks = 0
                    for raw_ids in raw_group:
                        gen_ids = _trim_generated_ids(
                            raw_ids, stop_ids, im_end_id, ensure_nonempty=True
                        )
                        body_ids = (
                            gen_ids[:-1] if (gen_ids and gen_ids[-1] in stop_ids) else gen_ids
                        )
                        resp_txt = tokenizer.decode(body_ids, skip_special_tokens=False)
                        if has_explicit_cot_leak(resp_txt, gen_ids):
                            leaks += 1
                        t_group.append(gen_ids)
                        txt_group.append(resp_txt)
                        dedup_key = (resp_txt, tuple(gen_ids))
                        cached = dedup_scores.get(dedup_key)
                        if cached is None:
                            if verifier_pool is not None:
                                cached = verifier_pool.submit(
                                    score_verifiable_task, score_task, resp_txt, gen_ids
                                )
                            else:
                                cached = float(score_verifiable_task(score_task, resp_txt, gen_ids))
                            dedup_scores[dedup_key] = cached
                        futs_or_vals.append(cached)
                    trimmed_by_idx[orig_idx] = t_group
                    resp_texts_by_idx[orig_idx] = txt_group
                    leaks_by_idx[orig_idx] = leaks
                    if verifier_pool is not None:
                        futs_by_idx[orig_idx] = futs_or_vals
                    else:
                        rewards_by_idx[orig_idx] = futs_or_vals
    finally:
        omni.engine.gradient_checkpointing = prev_ckpt

    results: list[dict[str, Any]] = []
    for idx, task in enumerate(wave_tasks):
        if futs_by_idx[idx] is not None:
            rewards = [float(f.result()) for f in futs_by_idx[idx]]
        else:
            rewards = list(rewards_by_idx[idx] or [])
        tier = extract_task_tier(task)
        domain = extract_task_domain(task)
        task_id = extract_task_id(task, idx)
        bbox_suppressed = 0
        if bbox_collapse_guard is not None and str(task.get("verifier") or "").lower() == "bbox":
            rewards, bbox_suppressed = bbox_collapse_guard.filter_group_rewards(
                task_id, resp_texts_by_idx[idx], rewards
            )
        advantages, has_signal = compute_rloo_advantages(rewards)
        mean_reward = sum(rewards) / max(len(rewards), 1)
        if not has_signal:
            results.append(
                {
                    "has_signal": False,
                    "task": task,
                    "task_id": task_id,
                    "domain": domain,
                    "difficulty_tier": tier,
                    "rewards": rewards,
                    "mean_reward": mean_reward,
                    "cot_leaks": leaks_by_idx[idx],
                    "bbox_collapse_suppressed": bbox_suppressed,
                }
            )
            continue

        p_ids = prompts_all[idx]
        g_seqs = [list(p_ids) + g_ids for g_ids in trimmed_by_idx[idx]]
        results.append(
            {
                "has_signal": True,
                "task": task,
                "task_id": task_id,
                "domain": domain,
                "difficulty_tier": tier,
                "rewards": rewards,
                "advantages": [float(x) for x in advantages.tolist()],
                "mean_reward": mean_reward,
                "cot_leaks": leaks_by_idx[idx],
                "bbox_collapse_suppressed": bbox_suppressed,
                "seqs": g_seqs,
                "p_len": len(p_ids),
                "decoded_imgs": d_imgs_cpu_all[idx],
                "num_eps": group_size,
                "old_logprobs": None,
            }
        )
    return results


def _is_clean_lean4_eval_task(task: dict[str, Any]) -> bool:
    """Return False for upstream Lean 4 tasks with false-theorem `exfalso` refs or removed `in Finset` syntax."""
    if str(task.get("verifier") or "").lower() != "lean4":
        return True
    ref = str(task.get("reference_solution") or "")
    if "false" in ref.lower() and "exfalso" in ref:
        return False
    if " in Finset" in str(task.get("prompt") or ""):
        return False
    return True


def select_stratified_eval_tasks(
    eval_tasks: list[dict[str, Any]],
    max_eval_tasks: int,
) -> list[dict[str, Any]]:
    """Deterministically select a domain- and tier-stratified subset for periodic validation.

    Returns all tasks unchanged when `max_eval_tasks >= len(eval_tasks)` so full final evaluations
    remain bit-identical. For periodic subsets, orders clean provable Lean 4 tasks ahead of
    upstream unprovable/deprecated tasks and balances across `(verifier, difficulty_tier)`.
    """
    n = int(max_eval_tasks)
    if n <= 0 or not eval_tasks:
        return []
    if n >= len(eval_tasks):
        return list(eval_tasks)

    by_verifier: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for task in eval_tasks:
        vtype = str(task.get("verifier") or "unknown").lower()
        tier = int(task.get("difficulty_tier", 1))
        if tier not in (1, 2, 3):
            tier = 1
        by_verifier.setdefault(vtype, {1: [], 2: [], 3: []})[tier].append(task)

    # Order clean provable Lean 4 tasks first within each tier while preserving original order
    for vtype, tiers in by_verifier.items():
        if vtype == "lean4":
            for tier in (1, 2, 3):
                tiers[tier].sort(key=lambda t: (0 if _is_clean_lean4_eval_task(t) else 1))

    # Build round-robin queues per verifier alternating T1 -> T2 -> T3
    queues: dict[str, list[dict[str, Any]]] = {}
    for vtype in sorted(by_verifier):
        tiers = by_verifier[vtype]
        q: list[dict[str, Any]] = []
        idxs = {1: 0, 2: 0, 3: 0}
        while any(idxs[t] < len(tiers[t]) for t in (1, 2, 3)):
            for t in (1, 2, 3):
                if idxs[t] < len(tiers[t]):
                    q.append(tiers[t][idxs[t]])
                    idxs[t] += 1
        queues[vtype] = q

    selected: list[dict[str, Any]] = []
    v_order = sorted(queues)
    cursors = {v: 0 for v in v_order}
    while len(selected) < n and any(cursors[v] < len(queues[v]) for v in v_order):
        for v in v_order:
            if len(selected) >= n:
                break
            if cursors[v] < len(queues[v]):
                selected.append(queues[v][cursors[v]])
                cursors[v] += 1
    return selected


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
    eval_batch_size: int = 16,
    rollout_engine: Any | None = None,
) -> dict[str, Any]:
    """Evaluate greedy `pass@1` and `<think>` leak rate via unified `PersistentRolloutEngine`."""
    import torch

    selected = select_stratified_eval_tasks(eval_tasks, max_eval_tasks)
    if not selected:
        return {}

    bsz = max(1, int(eval_batch_size))
    engine = rollout_engine
    if engine is None:
        engine = _build_rollout_engine(
            omni,
            max_batch_size=max(64, bsz),
            max_seq_cap=max(4096, max_prompt_tokens + max_new_tokens + 64),
            max_sensory_groups=max(16, bsz),
            max_image_dim=max_image_dim,
        )

    chunk_sz = max(
        1,
        min(
            bsz,
            int(getattr(engine, "max_batch_size", 64)),
            int(getattr(engine, "max_sensory_groups", 16)),
        ),
    )

    stop_ids, im_end_id = resolve_chat_stop_ids(tokenizer)
    stop_ids_tuple = tuple(sorted(stop_ids))
    prev_ckpt = omni.engine.gradient_checkpointing
    omni.engine.gradient_checkpointing = False
    generated_outputs: list[tuple[dict[str, Any], str, list[int]]] = []
    leaks = 0
    truncated = 0

    try:
        omni.eval()
        with torch.no_grad():
            for b_start in range(0, len(selected), chunk_sz):
                chunk = selected[b_start : b_start + chunk_sz]
                prompts: list[list[int]] = []
                vis_outputs: list[Any | None] = []
                budgets: list[int] = []
                for task in chunk:
                    p_ids = encode_prompt_prefix(tokenizer, task["prompt"], max_prompt_tokens)
                    _, v_out = _prepare_task_vision(
                        omni,
                        media,
                        task,
                        p_ids,
                        max_image_dim=max_image_dim,
                        device=device,
                        keep_cpu_copy=False,
                    )
                    prompts.append(p_ids)
                    vis_outputs.append(v_out)
                    budgets.append(_domain_max_new_tokens(task, max_new_tokens))

                gen_lists = engine.generate_grouped(
                    prompts,
                    group_size=1,
                    vision_outputs=vis_outputs if any(v is not None for v in vis_outputs) else None,
                    audio_outputs=None,
                    max_new_tokens=budgets,
                    stop_ids=stop_ids_tuple,
                    temperature=0.0,
                    top_p=1.0,
                    compact_interval=16,
                )
                for task, raw_ids, budget in zip(chunk, gen_lists, budgets):
                    gen_ids = _trim_generated_ids(
                        raw_ids, stop_ids, im_end_id, ensure_nonempty=False
                    )
                    if len(raw_ids) >= budget and (not gen_ids or gen_ids[-1] not in stop_ids):
                        truncated += 1
                    body_ids = gen_ids[:-1] if (gen_ids and gen_ids[-1] in stop_ids) else gen_ids
                    resp_txt = tokenizer.decode(body_ids, skip_special_tokens=False)
                    if has_explicit_cot_leak(resp_txt, gen_ids):
                        leaks += 1
                    generated_outputs.append((task, resp_txt, gen_ids))
    finally:
        omni.engine.gradient_checkpointing = prev_ckpt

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
    verifier_totals: dict[str, list[float]] = {}
    clean_lean_scores: list[float] = []
    tier_totals: dict[int, list[float]] = {}
    for (task, _, _), sc in zip(generated_outputs, scores):
        vtype = str(task.get("verifier") or "unknown").lower()
        has_media = bool(task.get("media_refs"))
        bucket = "multimodal" if has_media else vtype
        domain_totals.setdefault(bucket, []).append(sc)
        if vtype in ("bbox", "chartqa"):
            verifier_totals.setdefault(vtype, []).append(sc)
        if vtype == "lean4" and _is_clean_lean4_eval_task(task):
            clean_lean_scores.append(sc)
        tier = int(task.get("difficulty_tier", 1))
        if tier in (1, 2, 3):
            tier_totals.setdefault(tier, []).append(sc)

    summary: dict[str, Any] = {
        "eval_count": len(scores),
        "eval_pass1": sum(scores) / len(scores),
        "eval_cot_leak_rate": leaks / len(scores),
        "eval_trunc_rate": truncated / len(scores),
    }
    for dom, vals in sorted(domain_totals.items()):
        summary[f"eval_{dom}_pass1"] = sum(vals) / len(vals)
    for vt, vals in sorted(verifier_totals.items()):
        summary[f"eval_{vt}_pass1"] = sum(vals) / len(vals)
    if clean_lean_scores:
        summary["eval_lean4_clean_pass1"] = sum(clean_lean_scores) / len(clean_lean_scores)
    for tier, vals in sorted(tier_totals.items()):
        summary[f"eval_tier{tier}_pass1"] = sum(vals) / len(vals)
    return summary


def train_phase4_rlvr(args: argparse.Namespace) -> int:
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
    from safetensors.torch import load_file
    from src.omni_checkpoint import load_omni_checkpoint
    from src.omni_data import MediaResolver, OmniShardDataset
    from tools.prepare_omni_dataset import load_omni_tokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 4 RLVR requires a BF16-capable CUDA GPU")

    torch.set_num_threads(8)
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
        moe_lr_scale=args.moe_lr_scale,
    )
    optimizer = build_optimizer(param_groups, args.optimizer, args.weight_decay)

    warp_buffer = HostWARPAnchorBuffer(
        omni,
        ema_decay=args.ema_decay,
        slerp_alpha=args.slerp_alpha,
        pin_memory=True,
    )

    curriculum_sampler = StaircaseCurriculumSampler(
        train_rows,
        max_updates=args.max_updates,
        seed=args.seed,
        mode=args.curriculum,
    )
    coverage = (
        CoverageFirstTaskSampler(
            train_rows, epochs=args.coverage_epochs, seed=args.seed,
            task_keys=[f"{args.tasks_jsonl}:{i}:{row['task_id']}" for i, row in enumerate(train_rows)],
        ) if args.coverage_epochs else None
    )

    step = 0
    if args.mode == "resume":
        assert args.checkpoint_dir is not None
        manifest = load_omni_checkpoint(args.checkpoint_dir, omni, optimizer)
        step = int(manifest["cursor"]["step"])
        warp_state_path = args.checkpoint_dir / "warp_state.safetensors"
        if warp_state_path.is_file():
            warp_buffer.load_state_dict_tensors(load_file(str(warp_state_path), device="cpu"))
        curriculum_state_path = args.checkpoint_dir / "curriculum_state.json"
        if curriculum_state_path.is_file():
            curriculum_sampler.load_state_dict(
                json.loads(curriculum_state_path.read_text(encoding="utf-8"))
            )
        elif isinstance(manifest.get("cursor", {}).get("curriculum_state"), dict):
            curriculum_sampler.load_state_dict(manifest["cursor"]["curriculum_state"])
        else:
            curriculum_sampler.update_step(step)
        load_coverage_state(args.checkpoint_dir, coverage)

    wave_prompts_cap = max(4, min(8, args.prompts_per_step * 4))
    max_gen_cap = max(args.max_new_tokens, 768 if args.max_new_tokens >= 512 else args.max_new_tokens)
    rollout_engine = _build_rollout_engine(
        omni,
        max_batch_size=max(32, wave_prompts_cap * args.group_size, args.eval_batch_size),
        max_seq_cap=max(1024, min(args.max_prompt_tokens, 1024) + max_gen_cap + 64),
        max_sensory_groups=max(8, wave_prompts_cap, args.eval_batch_size),
        max_image_dim=args.max_image_dim,
    )
    max_wave_prompts = max(
        1,
        min(
            8,
            int(getattr(rollout_engine, "max_batch_size", 64)) // args.group_size,
            int(getattr(rollout_engine, "max_sensory_groups", 16)),
        ),
    )

    media = MediaResolver(grounded_dir=args.grounded_dir, sources_dir=args.sources_dir)

    sft_ds: OmniShardDataset | None = None
    cpt_ds: OmniShardDataset | None = None
    sft_iter = None
    cpt_iter = None
    replay_ep_cap = max(4096, args.replay_batch_tokens * 2)
    if args.sft_replay_weight > 0.0 and args.sft_replay_dir.is_dir():
        sft_ds = OmniShardDataset(
            args.sft_replay_dir,
            split="train",
            max_batch_tokens=args.replay_batch_tokens,
            max_episode_tokens=replay_ep_cap,
            max_batch_images=8,
            max_batch_videos=2,
            max_batch_audios=8,
            max_batch_episodes=16,
            max_image_dim=args.max_image_dim,
            whisper_dir=args.whisper_dir,
            seed=args.seed + step,
        )
        sft_iter = sft_ds.iter_batches(
            device, shuffle=True, infinite=True, prefetch=0, decode_workers=1
        )
    if args.cpt_replay_weight > 0.0 and args.cpt_replay_dir.is_dir():
        cpt_ds = OmniShardDataset(
            args.cpt_replay_dir,
            split="train",
            max_batch_tokens=args.replay_batch_tokens,
            max_episode_tokens=replay_ep_cap,
            max_batch_images=4,
            max_batch_videos=1,
            max_batch_audios=4,
            max_batch_episodes=16,
            max_image_dim=args.max_image_dim,
            whisper_dir=args.whisper_dir,
            seed=args.seed + 999 + step,
        )
        cpt_iter = cpt_ds.iter_batches(
            device, shuffle=True, infinite=True, prefetch=0, decode_workers=1
        )

    verifier_pool = ThreadPoolExecutor(max_workers=args.verifier_workers)
    bbox_collapse_guard = BBoxCollapseGuard()
    signal_group_buffer: deque[dict[str, Any]] = deque(
        maxlen=max(8, args.prompts_per_step * 4)
    )

    tier_dist = {t: len(curriculum_sampler.buckets[t]) for t in (1, 2, 3)}
    append_progress(
        log_path,
        event="ready",
        step=step,
        phase=4,
        mode=args.mode,
        curriculum=args.curriculum,
        train_tier_counts=tier_dist,
        max_updates=args.max_updates,
        loaded_parent_tensors=loaded_parent_tensors,
        trainable_tensors=len(trainable_params),
        train_task_count=len(train_rows),
        eval_task_count=len(eval_rows),
        **coverage_fields(coverage),
    )

    last_saved_scored = coverage.coverage_metrics()["scored"] if coverage is not None else 0
    last_saved_key: tuple[int, int] | None = None

    def save_training_state() -> None:
        nonlocal last_saved_scored, last_saved_key
        ckpt_dir = ckpt_root / checkpoint_name(step, coverage)
        save_rl_training_checkpoint(
            ckpt_dir, omni, optimizer, warp_buffer,
            cursor={"step": step, "unlocked_tiers": sorted(curriculum_sampler.unlocked_tiers)},
            phase="phase-4-rlvr", contract=contract,
            coverage=coverage, curriculum=curriculum_sampler,
        )
        last_saved_scored = coverage.coverage_metrics()["scored"] if coverage is not None else 0
        last_saved_key = (step, last_saved_scored)
        prune_old_checkpoints(ckpt_root, keep_last=2)
        append_progress(log_path, event="checkpoint", step=step, phase=4,
                        checkpoint_dir=str(ckpt_dir), **coverage_fields(coverage))

    try:
        consecutive_empty_rounds = 0
        ema_signal_rate = 0.25
        step_t0 = time.monotonic()
        while not training_complete(step, args.max_updates, coverage):
            curriculum_sampler.update_step(step)
            stage_name = curriculum_sampler.current_stage().name
            valid_groups: list[dict[str, Any]] = []
            surplus_this_step: list[dict[str, Any]] = []
            sampled_rewards: list[float] = []
            sampled_tier_counts = {1: 0, 2: 0, 3: 0}
            cot_leaks = 0
            bbox_collapse_suppressed = 0
            skipped_zero_var = 0

            # 1. Pop fresh-enough surplus signal groups (`lag <= MAX_POLICY_LAG`) before launching waves
            while signal_group_buffer and len(valid_groups) < args.prompts_per_step:
                item = signal_group_buffer.popleft()
                if step - int(item["policy_step"]) <= MAX_POLICY_LAG:
                    valid_groups.append(item)
                    sampled_rewards.extend(item["rewards"])
                    t_k = int(item.get("difficulty_tier", 1))
                    if t_k in sampled_tier_counts:
                        sampled_tier_counts[t_k] += 1
                    cot_leaks += int(item.get("cot_leaks", 0))
            popped_from_buffer = len(valid_groups)

            # 2. Launch capped unified GPU rollout waves only if more signal groups are needed
            t_rollout_start = time.monotonic()
            eff_temperature = (
                min(1.10, float(args.temperature) + 0.12 * consecutive_empty_rounds)
                if consecutive_empty_rounds >= 1
                else float(args.temperature)
            )
            waves_run = 0
            while len(valid_groups) < args.prompts_per_step and waves_run < MAX_WAVES_PER_ROUND:
                waves_run += 1
                needed = args.prompts_per_step - len(valid_groups)
                est_needed = math.ceil(needed / max(ema_signal_rate, 0.125))
                wave_size = min(max_wave_prompts, max(needed * 2, est_needed))
                coverage_batch = coverage.sample_batch(wave_size) if coverage is not None else []
                if coverage is not None:
                    wave_tasks = [sample.row for sample in coverage_batch]
                    if not wave_tasks:
                        break
                elif consecutive_empty_rounds >= 1:
                    n_fb = max(1, wave_size // 2)
                    n_reg = wave_size - n_fb
                    wave_tasks = curriculum_sampler.sample_competence_fallback(n_fb, step=step)
                    if n_reg > 0:
                        wave_tasks.extend(curriculum_sampler.sample_batch(n_reg, step=step))
                else:
                    wave_tasks = curriculum_sampler.sample_batch(wave_size, step=step)

                wave_results = rollout_wave_pipelined(
                    omni,
                    tokenizer,
                    media,
                    wave_tasks,
                    group_size=args.group_size,
                    max_prompt_tokens=args.max_prompt_tokens,
                    max_new_tokens=args.max_new_tokens,
                    temperature=eff_temperature,
                    top_p=args.top_p,
                    max_image_dim=args.max_image_dim,
                    device=device,
                    verifier_pool=verifier_pool,
                    rollout_engine=rollout_engine,
                    bbox_collapse_guard=bbox_collapse_guard,
                    bbox_continuous_shaping=True,
                )

                if coverage is not None:
                    if len(wave_results) != len(coverage_batch):
                        raise RuntimeError("Coverage rollout returned fewer scored groups than queued")
                    for sample, res in zip(coverage_batch, wave_results):
                        coverage.record_outcome(sample, res["rewards"], has_signal=res["has_signal"])
                for res in wave_results:
                    curriculum_sampler.record_outcome(
                        res["domain"],
                        res["difficulty_tier"],
                        res["rewards"],
                        task_id=res["task_id"],
                        step=step,
                    )
                    sampled_rewards.extend(res["rewards"])
                    tier_k = int(res.get("difficulty_tier", 1))
                    if tier_k in sampled_tier_counts:
                        sampled_tier_counts[tier_k] += 1
                    cot_leaks += int(res.get("cot_leaks", 0))
                    bbox_collapse_suppressed += int(res.get("bbox_collapse_suppressed", 0))
                    if res["has_signal"]:
                        res["policy_step"] = step
                        res["old_logprobs"] = None
                        if len(valid_groups) < args.prompts_per_step:
                            valid_groups.append(res)
                        else:
                            surplus_this_step.append(res)
                    else:
                        skipped_zero_var += 1
                if wave_results:
                    wave_sig = sum(1 for r in wave_results if r["has_signal"]) / len(wave_results)
                    ema_signal_rate = 0.85 * ema_signal_rate + 0.15 * wave_sig
            t_rollout = time.monotonic() - t_rollout_start

            # Anti-deadlock round check: only retry when zero valid groups were yielded
            if not valid_groups:
                consecutive_empty_rounds += 1
                append_progress(
                    log_path,
                    event="zero_variance_round",
                    step=step,
                    curriculum_stage=stage_name,
                    consecutive_empty_rounds=consecutive_empty_rounds,
                    buffered_valid=len(valid_groups),
                    tier_counts=sampled_tier_counts,
                    mean_reward=sum(sampled_rewards) / max(len(sampled_rewards), 1),
                    cot_leaks=cot_leaks,
                    **coverage_fields(coverage),
                )
                if coverage is not None and (
                    coverage.coverage_complete
                    or coverage.coverage_metrics()["scored"] - last_saved_scored >= args.save_interval * 4
                ):
                    save_training_state()
                continue

            consecutive_empty_rounds = 0

            # 3. Capture exact 1D CPU `old_logprobs` under `theta_t` for any surplus groups kept across steps
            if surplus_this_step and len(signal_group_buffer) < (signal_group_buffer.maxlen or 0):
                rem_cap = (signal_group_buffer.maxlen or 0) - len(signal_group_buffer)
                keep_surplus = surplus_this_step[:rem_cap]
                _populate_surplus_old_logprobs(omni, keep_surplus, device)
                for g in keep_surplus:
                    signal_group_buffer.append(g)

            active_packs: list[dict[str, Any]] = []
            for g in valid_groups:
                for sub_g in split_oversized_rollout_group(g, max_tokens=SUPER_PACK_MAX_TOKENS):
                    active_packs.append(pack_group_rollouts_multimodal(sub_g, device))
            super_packs = merge_rollout_packs(
                active_packs,
                device,
                max_tokens=SUPER_PACK_MAX_TOKENS,
                num_logical_groups=len(valid_groups),
            )
            del active_packs

            # 4. Beat B2: Swap in host-RAM WARP `theta_anchor` to compute exact `anchor_logprobs`
            # (`swap_in_anchor` <-> `restore_live_policy` restores bit-identical live weights in `finally:`)
            t_b2_start = time.monotonic()
            warp_buffer.swap_in_anchor(omni)
            prev_ckpt_anc = omni.engine.gradient_checkpointing
            omni.engine.gradient_checkpointing = False
            try:
                omni.eval()
                with torch.no_grad():
                    lm_w = omni.engine.core.lm_head.weight
                    for sp in super_packs:
                        sup_h_anc = forward_rollout_pack(omni, sp)
                        sp["anchor_logprobs"] = sharded_selected_logprobs(
                            sup_h_anc, sp["targets"], lm_w
                        )
            finally:
                omni.engine.gradient_checkpointing = prev_ckpt_anc
                warp_buffer.restore_live_policy(omni)
            t_b2 = time.monotonic() - t_b2_start

            # 5. Beat B3 / Beat C: Policy gradient + on-policy `old_logprobs` extraction + Schulman KL
            t_b3_start = time.monotonic()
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
            for sp in super_packs:
                sup_h = forward_rollout_pack(omni, sp)
                lm_w = omni.engine.core.lm_head.weight
                sp_old_lp = sp.get("old_logprobs")
                if sp_old_lp is None:
                    # On-policy (`lag == 0`): `pi_old == pi_{theta_t}`, zero extra transformer forward!
                    on_policy_lp = sharded_selected_logprobs(
                        sup_h.detach(), sp["targets"], lm_w.detach()
                    )
                    segs = sp.get("old_lp_segments")
                    if not segs or all(seg_lp is None for _, seg_lp in segs):
                        sp_old_lp = on_policy_lp
                    else:
                        parts: list[torch.Tensor] = []
                        off = 0
                        for seg_len, seg_lp in segs:
                            if seg_lp is None:
                                parts.append(on_policy_lp[off : off + seg_len])
                            else:
                                parts.append(seg_lp.to(device=device, dtype=torch.float32))
                            off += seg_len
                        sp_old_lp = torch.cat(parts, dim=0)

                rl_loss, rl_metrics = sharded_rloo_kl_loss(
                    sup_h,
                    sp["targets"],
                    lm_w,
                    sp_old_lp,
                    sp["anchor_logprobs"],
                    sp["token_advantages"],
                    eps_low=args.eps_low,
                    eps_high=args.eps_high,
                    kl_beta=args.kl_beta,
                    token_weights=sp["token_weights"],
                )
                rl_loss.backward()
                total_policy_loss += rl_metrics["policy_loss"]
                total_kl += rl_metrics["kl_div"]
                total_clip += rl_metrics["clip_frac"]
                rl_tokens += int(sp["targets"].numel())
                del sup_h, rl_loss, sp_old_lp
            del super_packs
            t_b3 = time.monotonic() - t_b3_start

            # 6. SFT/Omni & CPT co-training replay
            t_replay_start = time.monotonic()
            sft_loss_val = 0.0
            cpt_loss_val = 0.0
            has_sft = sft_iter is not None and args.sft_replay_weight > 0.0
            has_cpt = cpt_iter is not None and args.cpt_replay_weight > 0.0
            run_sft = has_sft and (not has_cpt or (step % 2 == 0))
            run_cpt = has_cpt and (not has_sft or (step % 2 == 1))
            if run_sft:
                sft_scale = args.sft_replay_weight * (2.0 if has_cpt else 1.0)
                sft_batch = next(sft_iter)
                sft_loss = compute_supervised_replay_loss(omni, sft_batch, device)
                sft_loss_val = float(sft_loss.item())
                (sft_loss * sft_scale).backward()
                del sft_batch, sft_loss

            if run_cpt:
                cpt_scale = args.cpt_replay_weight * (2.0 if has_sft else 1.0)
                cpt_batch = next(cpt_iter)
                cpt_loss = compute_supervised_replay_loss(omni, cpt_batch, device)
                cpt_loss_val = float(cpt_loss.item())
                (cpt_loss * cpt_scale).backward()
                del cpt_batch, cpt_loss
            t_replay = time.monotonic() - t_replay_start

            # 7. Optimizer step + rollout weight dirty mark + WARP EMA/Slerp update
            t_opt_start = time.monotonic()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item()
            )
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite Phase 4 RLVR grad_norm at step {step + 1}")
            optimizer.step()
            rollout_engine.mark_weights_dirty()
            optimizer.zero_grad(set_to_none=True)
            if omni.engine.sweep2_moe is not None:
                omni.engine.sweep2_moe.reset_step_stats()

            warp_buffer.update_ema(omni)
            step += 1
            if step % args.anchor_refresh_interval == 0:
                warp_buffer.refresh_slerp_anchor()
            if step % 10 == 0:
                evict_idle_lean_lsp_workers(max_idle_seconds=600.0)
            t_opt_warp = time.monotonic() - t_opt_start

            finished = training_complete(step, args.max_updates, coverage)
            elapsed = max(time.monotonic() - step_t0, 1e-9)
            if step <= 4 or step % args.log_interval == 0 or finished:
                append_progress(
                    log_path,
                    event="rlvr_step",
                    step=step,
                    phase=4,
                    curriculum_stage=stage_name,
                    unlocked_tiers=sorted(curriculum_sampler.unlocked_tiers),
                    tier_counts=sampled_tier_counts,
                    mean_reward=sum(sampled_rewards) / max(len(sampled_rewards), 1),
                    cot_leaks=cot_leaks,
                    bbox_collapse_suppressed=bbox_collapse_suppressed,
                    policy_loss=total_policy_loss,
                    kl_div=total_kl,
                    clip_frac=total_clip,
                    sft_replay_loss=sft_loss_val,
                    cpt_replay_loss=cpt_loss_val,
                    grad_norm=grad_norm,
                    skipped_zero_var=skipped_zero_var,
                    from_buffer=popped_from_buffer,
                    buffer_size=len(signal_group_buffer),
                    rl_tokens=rl_tokens,
                    step_seconds=elapsed,
                    t_rollout=round(t_rollout, 3),
                    t_b2=round(t_b2, 3),
                    t_b3=round(t_b3, 3),
                    t_replay=round(t_replay, 3),
                    t_opt_warp=round(t_opt_warp, 3),
                    **coverage_fields(coverage),
                )
            step_t0 = time.monotonic()

            did_periodic_io = False
            if eval_rows and step % args.val_interval == 0 and not finished:
                did_periodic_io = True
                eval_metrics = run_rlvr_eval(
                    omni, tokenizer, media, eval_rows,
                    max_eval_tasks=min(len(eval_rows), max(1, int(args.max_eval_tasks))),
                    max_prompt_tokens=args.max_prompt_tokens,
                    max_new_tokens=args.max_new_tokens, max_image_dim=args.max_image_dim,
                    device=device, verifier_pool=verifier_pool,
                    eval_batch_size=args.eval_batch_size, rollout_engine=rollout_engine,
                )
                append_progress(log_path, event="validation", step=step, phase=4,
                                policy_variant="live", **eval_metrics, **coverage_fields(coverage))
            if step == 1 or step % args.save_interval == 0 or finished:
                did_periodic_io = True
                save_training_state()
            if did_periodic_io:
                step_t0 = time.monotonic()

        # Resumable checkpoint stays live. Only the separately exported parent is blended.
        final_scored = coverage.coverage_metrics()["scored"] if coverage is not None else 0
        if last_saved_key != (step, final_scored) or not (ckpt_root / checkpoint_name(step, coverage)).is_dir():
            save_training_state()
        if args.final_pareto_alpha > 0.0:
            warp_buffer.apply_final_pareto_slerp(omni, alpha=args.final_pareto_alpha)
            rollout_engine.mark_weights_dirty()
        if eval_rows:
            final_metrics = run_rlvr_eval(
                omni, tokenizer, media, eval_rows, max_eval_tasks=len(eval_rows),
                max_prompt_tokens=args.max_prompt_tokens, max_new_tokens=args.max_new_tokens,
                max_image_dim=args.max_image_dim, device=device, verifier_pool=verifier_pool,
                eval_batch_size=args.eval_batch_size, rollout_engine=rollout_engine,
            )
            append_progress(log_path, event="final_validation", step=step, phase=4,
                            policy_variant="exported", **final_metrics, **coverage_fields(coverage))
        exported = export_full_omni_parent(
            args.output_dir / "exported-parent", omni, step=step,
            phase="phase-4-rlvr", contract=contract,
        )
        append_progress(log_path, event="exported_parent", step=step, phase=4,
                        exported_dir=str(exported), **coverage_fields(coverage))
    finally:
        warp_buffer.close()
        verifier_pool.shutdown(wait=True)
        close_all_lean_lsp_workers()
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

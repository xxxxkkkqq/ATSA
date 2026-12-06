# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Phase 4 Retention-Safe Latent-CoT RLVR trainer (RLOO + DeepMind WARP + SFT/CPT Co-Training).

Executes the single-16GB three-beat schedule (`docs/omni-modal-and-execution-plan.md` Section 6):
  - Beat A (Rollout): Under `torch.no_grad()`, sample `G` responses per verifiable prompt and record
    `old_logprobs` via sharded tied `lm_head`.
  - Beat B (Verify & WARP Anchor): Score responses with 100% deterministic verifiers (`src.rlvr_verifiers`)
    for math, Lean 4 kernel proofs, code unit tests, grounded `<|box_start|>` IoU, and ChartQA/TabMWP.
    Skip zero-variance prompts (`A_i == 0`). For non-zero groups, swap `theta_anchor` from pinned host RAM
    onto GPU for one `no_grad` forward pass to compute `anchor_logprobs`, then restore live policy `theta`.
  - Beat C (Policy + SFT/CPT Co-Training Update): Run policy forward + chunked `sharded_rloo_kl_loss`
    alongside positive SFT+Omni (`lambda_sft = 0.15`) and CPT (`lambda_cpt = 0.05`) replay microbatches,
    step `AdamW8bit` with Pillar-4 workspace parameter isolation, and update host-RAM WARP `theta_ema`
    (plus periodic Slerp anchor refresh).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import sys
import time
from typing import Any, Iterator

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rlvr_core import (  # noqa: E402
    HostWARPAnchorBuffer,
    compute_rloo_advantages,
    configure_phase4_rlvr_parameters,
    sharded_rloo_kl_loss,
    sharded_selected_logprobs,
)
from src.rlvr_verifiers import extract_last_boxed, score_verifiable_task  # noqa: E402
from tools import resource_guard, train_omni_modal as base_trainer  # noqa: E402

DEFAULT_MIXED_DIR = Path("/data/turing-language-lab/mixed-instruction-sft")
DEFAULT_SOURCES_DIR = Path("/data/turing-language-lab/omni-modal/sources")
DEFAULT_GROUNDED_DIR = Path("/data/turing-language-lab/visual-sft/grounded-epoch")
DEFAULT_SFT_REPLAY_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-2")
DEFAULT_CPT_REPLAY_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-2b-32k")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("start", "resume"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-from-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--tasks-jsonl", type=Path, default=None)
    parser.add_argument("--mixed-dir", type=Path, default=DEFAULT_MIXED_DIR)
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    parser.add_argument("--grounded-dir", type=Path, default=DEFAULT_GROUNDED_DIR)
    parser.add_argument("--sft-replay-dir", type=Path, default=DEFAULT_SFT_REPLAY_DIR)
    parser.add_argument("--cpt-replay-dir", type=Path, default=DEFAULT_CPT_REPLAY_DIR)
    parser.add_argument("--parent-manifest", type=Path, default=base_trainer.DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=base_trainer.DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=base_trainer.DEFAULT_WHISPER_DIR)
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
    parser.add_argument("--enable-lean-tasks", action="store_true")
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
        fail("--mode start requires --init-from-checkpoint (e.g. Phase 2B final checkpoint)")
    if args.mode == "resume" and args.checkpoint_dir is None:
        fail("--mode resume requires --checkpoint-dir")
    if args.mode == "resume" and args.init_from_checkpoint is not None:
        fail("--init-from-checkpoint cannot be combined with --mode resume")
    if args.group_size < 2:
        fail("--group-size must be >= 2 for Leave-One-Out RLOO")
    if args.prompts_per_step < 1 or args.max_updates < 1:
        fail("--prompts-per-step and --max-updates must be >= 1")
    if args.max_prompt_tokens < 8 or args.max_new_tokens < 1:
        fail("invalid prompt/generation token budgets")
    if args.temperature <= 0.0 or not (0.0 < args.top_p <= 1.0):
        fail("--temperature must be > 0 and --top-p in (0, 1]")
    if args.lr <= 0.0 or args.source_lr_scale < 0.0 or args.lexical_lr_scale < 0.0:
        fail("invalid RLVR learning rate configuration")
    if not (0.0 <= args.ema_decay < 1.0) or not (0.0 <= args.slerp_alpha <= 1.0):
        fail("invalid WARP EMA/Slerp hyperparameters")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def build_rlvr_contract(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "schema": "omni-rlvr-contract-v1",
        "phase": 4,
        "group_size": args.group_size,
        "prompts_per_step": args.prompts_per_step,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "lr": args.lr,
        "source_lr_scale": args.source_lr_scale,
        "lexical_lr_scale": args.lexical_lr_scale,
        "eps_low": args.eps_low,
        "eps_high": args.eps_high,
        "kl_beta": args.kl_beta,
        "sft_replay_weight": args.sft_replay_weight,
        "cpt_replay_weight": args.cpt_replay_weight,
        "ema_decay": args.ema_decay,
        "slerp_alpha": args.slerp_alpha,
        "anchor_refresh_interval": args.anchor_refresh_interval,
        "final_pareto_alpha": args.final_pareto_alpha,
    }


def iter_local_verifiable_tasks(
    tokenizer: Any,
    *,
    tasks_jsonl: Path | None = None,
    mixed_dir: Path = DEFAULT_MIXED_DIR,
    sources_dir: Path = DEFAULT_SOURCES_DIR,
    grounded_dir: Path = DEFAULT_GROUNDED_DIR,
    max_prompt_tokens: int = 1536,
    enable_lean: bool = False,
    seed: int = 20261108,
) -> Iterator[dict[str, Any]]:
    """Infinite balanced stream of verifiable prompts across Math, Multimodal QA/BBox, and optional Lean 4."""
    from tools.prepare_omni_dataset import IM_END, IM_START, format_anchor_span

    rng = random.Random(seed)
    if tasks_jsonl is not None:
        rows = [
            json.loads(line)
            for line in Path(tasks_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            raise ValueError(f"empty RLVR task file: {tasks_jsonl}")
        while True:
            order = list(rows)
            rng.shuffle(order)
            for task in order:
                yield task

    # Build lightweight task pools from local verified sources
    math_pool: list[dict[str, Any]] = []
    loc_db = mixed_dir / "sft-families/locators.sqlite"
    if loc_db.is_file():
        con = sqlite3.connect(f"file:{loc_db}?mode=ro&immutable=1", uri=True)
        try:
            shards = dict(con.execute("SELECT n, path FROM shards").fetchall())
            math_shards = [
                (n, p) for n, p in shards.items() if "math" in p or "physics" in p
            ]
            for shard_n, rel_path in math_shards[:6]:
                sdir = mixed_dir / rel_path
                tok_p = sdir / "tokens.u32"
                row_p = sdir / "rows.jsonl"
                if not tok_p.is_file() or not row_p.is_file():
                    continue
                arr = np.memmap(tok_p, dtype="<u4", mode="r")
                ep_rows = con.execute(
                    "SELECT meta_offset, meta_bytes FROM episodes WHERE shard=? AND split='train' LIMIT 800",
                    (shard_n,),
                ).fetchall()
                with row_p.open("rb") as mf:
                    for m_off, m_bytes in ep_rows:
                        mf.seek(int(m_off))
                        meta = json.loads(mf.read(int(m_bytes)))
                        seq_len = int(meta["inputs"]) + 1
                        off = int(meta["offset"])
                        if seq_len > max_prompt_tokens + 512 or off + seq_len > arr.shape[0]:
                            continue
                        txt = tokenizer.decode(
                            arr[off : off + seq_len].tolist(), skip_special_tokens=False
                        )
                        if IM_START + "user\n" not in txt or IM_START + "assistant\n" not in txt:
                            continue
                        u_part = txt.split(IM_START + "user\n", 1)[1].split(IM_END, 1)[0].strip()
                        a_part = txt.split(IM_START + "assistant\n", 1)[1].split(IM_END, 1)[0].strip()
                        boxed = extract_last_boxed(a_part)
                        if boxed and len(boxed) <= 64 and len(u_part) >= 16:
                            math_pool.append(
                                {
                                    "task_id": f"math:{meta.get('id', off)}",
                                    "verifier": "math",
                                    "prompt": u_part,
                                    "gold_answer": boxed,
                                    "media_refs": [],
                                }
                            )
                        if len(math_pool) >= 2000:
                            break
                del arr
                if len(math_pool) >= 2000:
                    break
        finally:
            con.close()

    chart_pool: list[dict[str, Any]] = []
    for src_id in ("cauldron-chartqa", "cauldron-tabmwp"):
        sdir = sources_dir / src_id
        for pf_path in sorted(sdir.glob("*.parquet"))[:1]:
            with pq.ParquetFile(pf_path, pre_buffer=False) as pf:
                for r_idx, row in enumerate(
                    next(pf.iter_batches(batch_size=400, columns=["texts"])).to_pylist()
                ):
                    texts = row.get("texts") or []
                    if not texts:
                        continue
                    turn0 = texts[0]
                    u_txt = str(turn0.get("user") or "").strip()
                    a_txt = str(turn0.get("assistant") or "").strip().rstrip(".")
                    if not u_txt or not a_txt or len(a_txt) > 32:
                        continue
                    chart_pool.append(
                        {
                            "task_id": f"{src_id}:{pf_path.stem}:{r_idx}",
                            "verifier": "chartqa",
                            "prompt": f"{format_anchor_span('image', 1)}\n{u_txt}",
                            "gold_answer": a_txt,
                            "media_refs": [
                                {
                                    "type": "image",
                                    "kind": "parquet",
                                    "source_id": src_id,
                                    "source_file": pf_path.name,
                                    "source_path": str(pf_path),
                                    "row": r_idx,
                                    "index": 0,
                                }
                            ],
                        }
                    )

    bbox_pool: list[dict[str, Any]] = []
    grounded_db = grounded_dir / "epoch.sqlite"
    refcoco_dir = sources_dir / "refcoco-boxes"
    if grounded_db.is_file() and refcoco_dir.is_dir():
        con_g = sqlite3.connect(f"file:{grounded_db}?mode=ro&immutable=1", uri=True)
        try:
            for pf_path in sorted(refcoco_dir.glob("train-*.parquet"))[:1]:
                with pq.ParquetFile(pf_path, pre_buffer=False) as pf:
                    batch_rows = next(
                        pf.iter_batches(
                            batch_size=800,
                            columns=["image_id", "bbox", "captions", "raw_image_info", "ann_id"],
                        )
                    ).to_pylist()
                    for row in batch_rows:
                        asset = con_g.execute(
                            "SELECT id FROM assets WHERE origin=?",
                            (f"coco:{row['image_id']}",),
                        ).fetchone()
                        if asset is None:
                            continue
                        info = json.loads(row.get("raw_image_info") or "{}")
                        w = float(info.get("width") or 0.0)
                        h = float(info.get("height") or 0.0)
                        bx = row.get("bbox") or []
                        caps = row.get("captions") or []
                        if w <= 1.0 or h <= 1.0 or len(bx) != 4 or not caps:
                            continue
                        # COCO bbox is `[x, y, width, height]`
                        x, y, bw, bh = (float(v) for v in bx)
                        if bw <= 1.0 or bh <= 1.0:
                            continue
                        gold_norm = [
                            max(0.0, min(1.0, x / w)),
                            max(0.0, min(1.0, y / h)),
                            max(0.0, min(1.0, (x + bw) / w)),
                            max(0.0, min(1.0, (y + bh) / h)),
                        ]
                        expr = str(caps[0]).strip()
                        prompt = (
                            f"{format_anchor_span('image', 1)}\n"
                            f"Locate `{expr}` in the image and output its bounding box inside "
                            "`<|box_start|>(x1,y1),(x2,y2)<|box_end|>` using [0, 1000] coordinates."
                        )
                        bbox_pool.append(
                            {
                                "task_id": f"refcoco:{row['ann_id']}",
                                "verifier": "bbox",
                                "prompt": prompt,
                                "gold_bbox": gold_norm,
                                "media_refs": [
                                    {
                                        "type": "image",
                                        "kind": "grounded-epoch",
                                        "asset_id": int(asset[0]),
                                    }
                                ],
                            }
                        )
                        if len(bbox_pool) >= 400:
                            break
        finally:
            con_g.close()

    lean_pool: list[dict[str, Any]] = []
    if enable_lean:
        lean_dir = sources_dir / "goedel-lean4-v2"
        for pf_path in sorted(lean_dir.glob("*.parquet"))[:1]:
            with pq.ParquetFile(pf_path, pre_buffer=False) as pf:
                for r_idx, row in enumerate(
                    next(pf.iter_batches(batch_size=250, columns=["messages"])).to_pylist()
                ):
                    msgs = row.get("messages") or []
                    if not msgs:
                        continue
                    u_raw = str(msgs[0].get("content") or "")
                    if "```lean4" not in u_raw:
                        continue
                    stmt = u_raw.split("```lean4", 1)[1].split("```", 1)[0].strip()
                    m_hdr = next(
                        (
                            ln.split(":=")[0].strip()
                            for ln in stmt.splitlines()
                            if ln.strip().startswith(("theorem ", "lemma "))
                            and ":=" in ln
                        ),
                        None,
                    )
                    if not m_hdr:
                        continue
                    lean_pool.append(
                        {
                            "task_id": f"goedel:{r_idx}",
                            "verifier": "lean4",
                            "required_header": m_hdr.split()[1],
                            "prompt": (
                                "Complete the following Lean 4 theorem without `sorry` or `admit`. "
                                f"Output the verified `lean4` code block directly:\n\n```lean4\n{stmt}\n```"
                            ),
                            "media_refs": [],
                        }
                    )

    pools = [p for p in (math_pool, chart_pool, bbox_pool, lean_pool) if p]
    if not pools:
        raise RuntimeError("discovered zero local verifiable RLVR tasks")

    while True:
        for pool in pools:
            yield rng.choice(pool)


def encode_prompt_prefix(tokenizer: Any, prompt_text: str, max_prompt_tokens: int) -> list[int]:
    from tools.prepare_omni_dataset import IM_END, IM_START

    chat_prefix = f"{IM_START}user\n{prompt_text.strip()}{IM_END}\n{IM_START}assistant\n"
    ids = tokenizer.encode(chat_prefix, add_special_tokens=False)
    if len(ids) > max_prompt_tokens:
        ids = ids[-max_prompt_tokens:]
    return ids


def sample_top_p(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Sample `[B]` next-token IDs from `[B, V]` logits using temperature + nucleus `top_p`."""
    scaled = logits.float() / max(temperature, 1e-5)
    probs = F.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_rel = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_idx.gather(-1, sampled_rel).squeeze(-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


@torch.no_grad()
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
    device: torch.device,
) -> dict[str, Any]:
    """Beat A: Generate `G` rollouts for `task` and compute exact `old_logprobs`."""
    from src.omni_core import build_packed_metadata, build_sweep2_schedule
    from src.omni_data import VISION_ANCHORS, decode_image_bytes
    from src.omni_vision import IMAGE_PAD_ID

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
        last_h = hidden[schedule.loss_subindices]  # [G, 1024]
        logits = F.linear(last_h, lm_weight)
        next_tokens = sample_top_p(logits, temperature=temperature, top_p=top_p).tolist()
        for i in range(group_size):
            if finished[i]:
                continue
            nt = int(next_tokens[i])
            seqs[i].append(nt)
            if nt == eos_id:
                finished[i] = True

    # Score responses & build packed rollout supervision for old_logprobs
    rewards: list[float] = []
    gen_Token_lists: list[list[int]] = []
    for s in seqs:
        gen_ids = s[p_len:]
        if not gen_ids:
            gen_ids = [eos_id]
            s.append(eos_id)
        body_ids = gen_ids[:-1] if gen_ids[-1] == eos_id else gen_ids
        resp_txt = tokenizer.decode(body_ids, skip_special_tokens=False)
        rewards.append(score_verifiable_task(task, resp_txt, gen_ids))
        gen_Token_lists.append(gen_ids)

    advantages, has_signal = compute_rloo_advantages(rewards)
    if not has_signal:
        return {
            "has_signal": False,
            "rewards": rewards,
            "mean_reward": sum(rewards) / len(rewards),
        }

    # Keep only non-zero advantage trajectories (for G>=2 all trajectories in a non-constant group have A_i != 0)
    lengths = [len(s) for s in seqs]
    flat_ids = torch.tensor([tok for s in seqs for tok in s], dtype=torch.long, device=device)
    pred_mask = torch.zeros(flat_ids.numel(), dtype=torch.bool, device=device)
    target_list: list[int] = []
    adv_tokens: list[float] = []
    offset = 0
    for i, s in enumerate(seqs):
        ln = len(s)
        # Prompt ends at `p_len - 1`; positions `[p_len - 1 .. ln - 2]` predict `s[p_len .. ln - 1]`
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
        "input_ids": flat_ids,
        "packed": packed,
        "schedule": schedule,
        "targets": targets_dev,
        "token_advantages": token_adv_dev,
        "old_logprobs": old_logprobs,
        "decoded_imgs": [(fvis, ten.detach()) for fvis, ten in decoded_imgs],
        "num_eps": group_size,
    }


def forward_rollout_pack(
    omni: Any,
    rollout_pack: dict[str, Any],
) -> torch.Tensor:
    """Forward `OmniModalModel` on a rollout pack, recomputing trainable `VisualMerger` if images exist."""
    vision_out = None
    decoded_imgs = rollout_pack["decoded_imgs"]
    if decoded_imgs:
        v_tensors: list[torch.Tensor] = []
        v_eps: list[int] = []
        v_fvis: list[int] = []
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


def train_rlvr(args: argparse.Namespace) -> int:
    if args.unit is not None:
        resource_guard.verify_membership(args.unit, args.maximum)

    contract = build_rlvr_contract(args)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "contract": contract}, sort_keys=True))
        return 0

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 4 RLVR requires a BF16-capable CUDA GPU")

    from src.omni_audio import OmniAudioBranch
    from src.omni_checkpoint import load_omni_checkpoint, save_omni_checkpoint
    from src.omni_core import load_language_parent_engine
    from src.omni_data import MediaResolver, OmniShardDataset
    from src.omni_model import OmniModalModel
    from src.omni_vision import OmniVisionBranch
    from safetensors.torch import load_file, save_file
    from tools.prepare_omni_dataset import load_omni_tokenizer

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = args.output_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "progress.jsonl"

    tokenizer = load_omni_tokenizer(args.donor_dir)
    engine = load_language_parent_engine(
        manifest_path=args.parent_manifest,
        device="cuda:0",
        long_context_chunking=True,
    )
    vision = OmniVisionBranch().to(device=device)
    vision.load_parents(donor_dir=args.donor_dir, merger_manifest_path=args.parent_manifest)
    audio = OmniAudioBranch(whisper_dir=args.whisper_dir).to(device=device)
    omni = OmniModalModel(engine=engine, vision=vision, audio=audio).to(device=device)

    if args.mode == "start":
        assert args.init_from_checkpoint is not None
        base_trainer.load_warmstart_model_weights(args.init_from_checkpoint, omni)

    param_groups, trainable_params = configure_phase4_rlvr_parameters(
        omni,
        None,
        lr=args.lr,
        source_lr_scale=args.source_lr_scale,
        lexical_lr_scale=args.lexical_lr_scale,
    )
    optimizer = base_trainer.build_optimizer(param_groups, args.optimizer, args.weight_decay)

    step = 0
    if args.mode == "resume":
        manifest = load_omni_checkpoint(args.checkpoint_dir, omni, optimizer)
        step = int(manifest["cursor"]["step"])

    warp_buffer = HostWARPAnchorBuffer(
        omni,
        ema_decay=args.ema_decay,
        slerp_alpha=args.slerp_alpha,
        pin_memory=True,
    )
    if args.mode == "resume":
        assert args.checkpoint_dir is not None
        warp_state_path = args.checkpoint_dir / "warp_state.safetensors"
        if warp_state_path.is_file():
            warp_buffer.load_state_dict_tensors(load_file(str(warp_state_path), device="cpu"))

    media = MediaResolver(grounded_dir=args.grounded_dir, sources_dir=args.sources_dir)
    task_iter = iter_local_verifiable_tasks(
        tokenizer,
        tasks_jsonl=args.tasks_jsonl,
        mixed_dir=args.mixed_dir,
        sources_dir=args.sources_dir,
        grounded_dir=args.grounded_dir,
        max_prompt_tokens=args.max_prompt_tokens,
        enable_lean=args.enable_lean_tasks,
        seed=args.seed + step,
    )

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

    base_trainer.append_progress(
        log_path,
        event="ready",
        step=step,
        phase=4,
        mode=args.mode,
        max_updates=args.max_updates,
        trainable_tensors=len(trainable_params),
    )

    try:
        while step < args.max_updates:
            step_t0 = time.monotonic()
            active_packs: list[dict[str, Any]] = []
            sampled_rewards: list[float] = []
            skipped_zero_var = 0
            max_attempts = args.prompts_per_step * 6

            # Beat A: Sample G rollouts per prompt until `prompts_per_step` informative groups are collected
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
                )
                sampled_rewards.extend(pack["rewards"])
                if pack["has_signal"]:
                    active_packs.append(pack)
                else:
                    skipped_zero_var += 1

            if not active_packs:
                base_trainer.append_progress(
                    log_path,
                    event="zero_variance_round",
                    step=step,
                    mean_reward=sum(sampled_rewards) / max(len(sampled_rewards), 1),
                )
                continue

            # Beat B: Swap in host-RAM WARP `theta_anchor` to compute exact `anchor_logprobs`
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
                sft_loss, _, _ = base_trainer.compute_phase12_loss(omni, sft_batch, device)
                sft_loss_val = float(sft_loss.item())
                (sft_loss * args.sft_replay_weight).backward()
                del sft_batch, sft_loss

            cpt_loss_val = 0.0
            if cpt_iter is not None and args.cpt_replay_weight > 0.0:
                cpt_batch = next(cpt_iter)
                cpt_loss, _, _ = base_trainer.compute_phase12_loss(omni, cpt_batch, device)
                cpt_loss_val = float(cpt_loss.item())
                (cpt_loss * args.cpt_replay_weight).backward()
                del cpt_batch, cpt_loss

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item()
            )
            if not torch.isfinite(torch.tensor(grad_norm)):
                raise FloatingPointError(f"non-finite RLVR grad_norm at step {step + 1}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # Update WARP shadow EMA in host RAM and refresh Slerp anchor periodically
            warp_buffer.update_ema(omni)
            step += 1
            if step % args.anchor_refresh_interval == 0:
                warp_buffer.refresh_slerp_anchor()

            elapsed = max(time.monotonic() - step_t0, 1e-9)
            if step <= 4 or step % args.log_interval == 0 or step == args.max_updates:
                base_trainer.append_progress(
                    log_path,
                    event="rlvr_step",
                    step=step,
                    phase=4,
                    mean_reward=sum(sampled_rewards) / max(len(sampled_rewards), 1),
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
                saved = sorted(
                    p for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("step-")
                )
                if len(saved) > 2:
                    for old_ckpt in saved[:-2]:
                        shutil.rmtree(old_ckpt, ignore_errors=True)
                base_trainer.append_progress(
                    log_path,
                    event="checkpoint",
                    step=step,
                    phase=4,
                    checkpoint_dir=str(ckpt_dir),
                )
    finally:
        media.close()
        if sft_ds is not None:
            sft_ds.close()
        if cpt_ds is not None:
            cpt_ds.close()

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return train_rlvr(args)


if __name__ == "__main__":
    raise SystemExit(main())

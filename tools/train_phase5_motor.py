"""Dedicated Phase 5 CUDA-native BF16 trainer for the System-1 `ActionMotorHead`.

Supports both training stages cleanly without touching `tools/train_omni_modal.py`:
  - Stage 5A (`--stage bc`): Behavioral Cloning on `/data/turing-language-lab/omni-modal/prepared-v3/phase-5-motor`
    with 100% frozen `OmniModalModel` Thinker + `VisualMerger`, training `ActionMotorHead`
    (`~28M` params) on mu-law `(dx, dy)` chunks, 24-channel key/button chords, and `TextBurst` gates.
    Evaluates held-out `dev` and out-of-distribution `ScreenSpot` (`test`) hit accuracy.
  - Stage 5B (`--stage rl`): Closed-loop RLOO + KL visuomotor reinforcement learning inside
    `ClosedLoopMotorEnv` (`< 1 ms/step` GUI & isometric ARPG dodge-and-aim micro-sandbox),
    anchored to a frozen Stage-5A BC reference `ActionMotorHead`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import sys
import time
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.motor_env import ClosedLoopMotorEnv  # noqa: E402
from src.omni_motor import (  # noqa: E402
    DEFAULT_CHUNK_HORIZON,
    MOTOR_BINS,
    NUM_MOTOR_KEYS,
    ActionMotorHead,
    mulaw_dequantize_delta,
    mulaw_quantize_delta,
)
from src.phase_trainer_common import (  # noqa: E402
    DEFAULT_DONOR_DIR,
    DEFAULT_PARENT_MANIFEST,
    DEFAULT_WHISPER_DIR,
    append_progress,
    build_omni_modal_model,
    build_optimizer,
    export_filtered_parent_checkpoint,
    load_warmstart_model_weights,
    prune_old_checkpoints,
    resolve_recorded_checkpoint,
    set_optimizer_lr,
)
from src.rlvr_core import compute_rloo_advantages  # noqa: E402
from tools import resource_guard  # noqa: E402

DEFAULT_MOTOR_DATA_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-5-motor")


def compute_motor_lr(
    step_one_based: int,
    *,
    base_lr: float,
    max_updates: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.10,
) -> float:
    if warmup_steps > 0 and step_one_based <= warmup_steps:
        return base_lr * (float(step_one_based) / float(warmup_steps))
    if max_updates <= warmup_steps:
        return base_lr
    progress = min(
        1.0,
        max(0.0, float(step_one_based - warmup_steps) / float(max_updates - warmup_steps)),
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("bc", "rl"), default="bc")
    parser.add_argument("--mode", choices=("start", "resume"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--thinker-checkpoint",
        "--init-from-checkpoint",
        dest="thinker_checkpoint",
        type=Path,
        default=None,
        help="Frozen OmniModalModel parent directory (e.g. parents/phase4b-agentic-final or parents/phase4-rlvr-final).",
    )
    parser.add_argument(
        "--motor-init-checkpoint",
        type=Path,
        default=None,
        help="Optional warm-start `ActionMotorHead` checkpoint (required for `--stage rl --mode start`).",
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_MOTOR_DATA_DIR)
    parser.add_argument("--parent-manifest", type=Path, default=DEFAULT_PARENT_MANIFEST)
    parser.add_argument("--donor-dir", type=Path, default=DEFAULT_DONOR_DIR)
    parser.add_argument("--whisper-dir", type=Path, default=DEFAULT_WHISPER_DIR)
    parser.add_argument("--motor-width", type=int, default=768)
    parser.add_argument("--motor-layers", type=int, default=4)
    parser.add_argument("--horizon", type=int, default=DEFAULT_CHUNK_HORIZON)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-image-dim", type=int, default=512)
    parser.add_argument("--box-Provide-prob", dest="box_provide_prob", type=float, default=0.50)
    parser.add_argument("--max-updates", type=int, default=6000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--min-lr-ratio", type=float, default=0.10)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--optimizer", choices=("adamw8bit", "adamw"), default="adamw8bit")
    # Stage 5B RLOO hyperparameters
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--tasks-per-step", type=int, default=4)
    parser.add_argument("--chunks-per-episode", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.90)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--val-interval", type=int, default=300)
    parser.add_argument("--max-val-batches", type=int, default=32)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261207)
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
    if args.mode == "start" and args.thinker_checkpoint is None and not args.dry_run:
        fail("--mode start requires --thinker-checkpoint")
    if args.stage == "rl" and args.mode == "start" and args.motor_init_checkpoint is None and not args.dry_run:
        fail("--stage rl --mode start requires --motor-init-checkpoint (Stage 5A BC head)")
    if args.mode == "resume" and args.checkpoint_dir is None:
        fail("--mode resume requires --checkpoint-dir")
    if args.motor_width < 64 or args.motor_layers < 1 or args.horizon < 2:
        fail("invalid ActionMotorHead dimensions")
    if args.batch_size < 1 or args.max_updates < 1:
        fail("--batch-size and --max-updates must be >= 1")
    if args.lr <= 0.0 or args.grad_clip <= 0.0:
        fail("--lr and --grad-clip must be positive")
    if args.group_size < 2 or args.tasks_per_step < 1 or args.chunks_per_episode < 1:
        fail("invalid Stage 5B RLOO rollout counts")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


class Phase5MotorShardLoader:
    """Streaming minibatch loader for prepared Phase 5 `safetensors` + `images.pack` shards."""

    def __init__(
        self,
        data_dir: Path,
        *,
        split: str,
        batch_size: int,
        max_image_dim: int = 512,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.batch_size = int(batch_size)
        self.max_image_dim = int(max_image_dim)
        self.seed = int(seed)

        self._con = sqlite3.connect(f"file:{self.data_dir / 'index.sqlite'}?mode=ro", uri=True)
        self._pack_fd = os.open(self.data_dir / "images.pack", os.O_RDONLY)
        self._img_offsets: dict[int, tuple[int, int]] = {
            int(i_id): (int(off), int(ln))
            for i_id, off, ln in self._con.execute("SELECT image_id, offset, length FROM images")
        }
        self._shards = [
            str(r[0])
            for r in self._con.execute(
                "SELECT filename FROM shards WHERE split = ? ORDER BY shard_id", (split,)
            )
        ]
        if not self._shards:
            raise ValueError(f"no Phase 5 motor shards found for split={split!r} in {self.data_dir}")

    def close(self) -> None:
        os.close(self._pack_fd)
        self._con.close()

    def read_image_bytes(self, image_id: int) -> bytes:
        off, ln = self._img_offsets[int(image_id)]
        return os.pread(self._pack_fd, ln, off)

    def iter_batches(
        self,
        device: Any,
        *,
        shuffle: bool = True,
        infinite: bool = False,
    ) -> Iterator[dict[str, Any]]:
        from safetensors.torch import load_file
        import torch
        from src.omni_data import decode_image_bytes

        epoch = 0
        while True:
            rng = random.Random(self.seed + epoch * 1009)
            shard_names = list(self._shards)
            if shuffle:
                rng.shuffle(shard_names)
            for fname in shard_names:
                t = load_file(str(self.data_dir / fname), device="cpu")
                cu = t["cu_seqlens"].tolist()
                n_rows = len(cu) - 1
                order = list(range(n_rows))
                if shuffle:
                    rng.shuffle(order)
                for start in range(0, n_rows, self.batch_size):
                    idxs = order[start : start + self.batch_size]
                    seqs: list[list[int]] = []
                    imgs: list[torch.Tensor] = []
                    for r_i in idxs:
                        s0, s1 = int(cu[r_i]), int(cu[r_i + 1])
                        seqs.append(t["input_ids"][s0:s1].tolist())
                        raw_jpg = self.read_image_bytes(int(t["image_ids"][r_i].item()))
                        imgs.append(decode_image_bytes(raw_jpg, device=device, max_dim=self.max_image_dim))

                    idx_t = torch.tensor(idxs, dtype=torch.long)
                    yield {
                        "seqs": seqs,
                        "images": imgs,
                        "prev_state": t["prev_state"][idx_t].to(device=device, non_blocking=True),
                        "target_box": t["target_box"][idx_t].to(device=device, non_blocking=True),
                        "has_box": t["has_box"][idx_t].to(device=device, non_blocking=True),
                        "target_dx_dy": t["target_dx_dy"][idx_t].to(device=device, non_blocking=True),
                        "target_keys": t["target_keys"][idx_t].to(device=device, non_blocking=True),
                        "target_burst": t["target_burst"][idx_t].to(device=device, non_blocking=True),
                    }
            epoch += 1
            if not infinite:
                break


def extract_frozen_thinker_and_visual_features(
    omni: Any,
    seqs: list[list[int]],
    images: list[Any],
    device: Any,
) -> tuple[Any, Any]:
    """Run frozen `OmniVisionBranch` + `OmniModalModel` once to get `(intent_hidden [B, 1024], vis_tokens [B, M, 1024])`."""
    import torch
    from src.omni_core import build_packed_metadata, build_sweep2_schedule
    from src.omni_vision import IMAGE_PAD_ID

    bsz = len(seqs)
    ep_ids: list[int] = []
    first_vis: list[int] = []
    for b_i, seq in enumerate(seqs):
        ep_ids.append(b_i)
        try:
            fv = seq.index(IMAGE_PAD_ID)
        except ValueError:
            fv = 0
        first_vis.append(fv)

    with torch.no_grad():
        vis_out = omni.vision.forward_items(
            images,
            episode_ids=ep_ids,
            first_visible=first_vis,
        )
        lengths = [len(s) for s in seqs]
        flat_ids = torch.tensor([tok for s in seqs for tok in s], dtype=torch.long, device=device)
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
            vision_output=vis_out,
            audio_output=None,
        )
        intent_hidden = hidden[schedule.loss_subindices].detach()  # [B, 1024]

        # Pad variable-resolution spatial slots per episode into `[B, M_max, 1024]`
        per_ep_slots: list[torch.Tensor] = []
        max_m = 1
        for b_i in range(bsz):
            sl = vis_out.slots[vis_out.episode_ids == b_i]
            if sl.numel() == 0:
                sl = vis_out.anchors[vis_out.anchor_episode_ids == b_i]
            per_ep_slots.append(sl)
            max_m = max(max_m, int(sl.shape[0]))

        vis_padded = intent_hidden.new_zeros((bsz, max_m, 1024))
        for b_i, sl in enumerate(per_ep_slots):
            vis_padded[b_i, : sl.shape[0]] = sl
        return intent_hidden, vis_padded.detach()


def sample_motor_chunk_with_logprob(
    out: dict[str, Any],
    *,
    temperature: float,
) -> dict[str, Any]:
    """Sample stochastic `(dx_bin, dy_bin, keys, burst)` from `ActionMotorHead` logits for Stage 5B RLOO."""
    import torch
    import torch.nn.functional as F

    temp = max(float(temperature), 1e-4)
    dx_logits = out["dx_logits"].float() / temp  # [G, K, 257]
    dy_logits = out["dy_logits"].float() / temp
    key_logits = out["key_logits"].float() / temp  # [G, K, 24]
    burst_logits = out["burst_logits"].float() / temp  # [G]

    dx_lp_all = F.log_softmax(dx_logits, dim=-1)
    dy_lp_all = F.log_softmax(dy_logits, dim=-1)
    dx_bins = torch.multinomial(dx_lp_all.exp().reshape(-1, MOTOR_BINS), 1).reshape(dx_logits.shape[:2])
    dy_bins = torch.multinomial(dy_lp_all.exp().reshape(-1, MOTOR_BINS), 1).reshape(dy_logits.shape[:2])

    key_probs = torch.sigmoid(key_logits)
    keys_sampled = torch.bernoulli(key_probs)
    burst_probs = torch.sigmoid(burst_logits)
    burst_sampled = torch.bernoulli(burst_probs)

    deltas = torch.stack(
        (mulaw_dequantize_delta(dx_bins), mulaw_dequantize_delta(dy_bins)),
        dim=-1,
    )
    return {
        "dx_bins": dx_bins,
        "dy_bins": dy_bins,
        "keys": keys_sampled,
        "burst": burst_sampled,
        "deltas": deltas,
    }


def compute_chunk_logprob_and_kl(
    live_out: dict[str, Any],
    ref_out: dict[str, Any],
    sampled: dict[str, Any],
) -> tuple[Any, Any]:
    """Compute per-rollout summed action log-probability `[G]` and exact discrete KL `[G]` vs reference."""
    import torch
    import torch.nn.functional as F

    dx_lp = F.log_softmax(live_out["dx_logits"].float(), dim=-1)
    dy_lp = F.log_softmax(live_out["dy_logits"].float(), dim=-1)
    sel_dx = dx_lp.gather(-1, sampled["dx_bins"].unsqueeze(-1)).squeeze(-1).sum(dim=-1)
    sel_dy = dy_lp.gather(-1, sampled["dy_bins"].unsqueeze(-1)).squeeze(-1).sum(dim=-1)

    key_bce = -F.binary_cross_entropy_with_logits(
        live_out["key_logits"].float(), sampled["keys"].float(), reduction="none"
    ).sum(dim=(-1, -2))
    burst_bce = -F.binary_cross_entropy_with_logits(
        live_out["burst_logits"].float(), sampled["burst"].float(), reduction="none"
    )
    total_lp = sel_dx + sel_dy + key_bce + burst_bce

    ref_dx_lp = F.log_softmax(ref_out["dx_logits"].float(), dim=-1)
    ref_dy_lp = F.log_softmax(ref_out["dy_logits"].float(), dim=-1)
    kl_dx = (dx_lp.exp() * (dx_lp - ref_dx_lp)).sum(dim=(-1, -2))
    kl_dy = (dy_lp.exp() * (dy_lp - ref_dy_lp)).sum(dim=(-1, -2))

    p_k = torch.sigmoid(live_out["key_logits"].float()).clamp(1e-6, 1.0 - 1e-6)
    q_k = torch.sigmoid(ref_out["key_logits"].float()).clamp(1e-6, 1.0 - 1e-6)
    kl_k = (
        p_k * torch.log(p_k / q_k) + (1.0 - p_k) * torch.log((1.0 - p_k) / (1.0 - q_k))
    ).sum(dim=(-1, -2))
    return total_lp, (kl_dx + kl_dy + kl_k)


def evaluate_motor_split(
    omni: Any,
    motor: ActionMotorHead,
    loader: Phase5MotorShardLoader,
    device: Any,
    *,
    max_batches: int = 32,
) -> dict[str, float]:
    import torch

    motor.eval()
    total_loss = 0.0
    total_rows = 0
    within_tol = 0
    for b_idx, batch in enumerate(loader.iter_batches(device, shuffle=False, infinite=False)):
        if b_idx >= max_batches:
            break
        with torch.no_grad():
            intent_h, vis_toks = extract_frozen_thinker_and_visual_features(
                omni, batch["seqs"], batch["images"], device
            )
            loss = motor.compute_bc_loss(
                intent_h,
                vis_toks,
                target_dx_dy=batch["target_dx_dy"],
                target_keys=batch["target_keys"],
                target_burst=batch["target_burst"],
                target_box=batch["target_box"],
                prev_state=batch["prev_state"],
            )
            pred = motor.greedy_act(
                intent_h,
                vis_toks,
                target_box=batch["target_box"],
                prev_state=batch["prev_state"],
            )
            pred_end_delta = pred["cursor_deltas"].sum(dim=1)  # [B, 2]
            gold_end_delta = batch["target_dx_dy"].sum(dim=1)
            err = torch.linalg.vector_norm(pred_end_delta - gold_end_delta.float(), dim=-1)
            within_tol += int((err <= 0.08).sum().item())
            bsz = int(intent_h.shape[0])
            total_loss += float(loss.item()) * bsz
            total_rows += bsz
    denom = max(total_rows, 1)
    return {
        "loss": total_loss / denom,
        "endpoint_acc_8pct": within_tol / denom,
        "samples": float(total_rows),
    }


def build_phase5_contract(args: argparse.Namespace, thinker_ckpt: Path | None) -> dict[str, Any]:
    return {
        "schema": "omni-phase5-motor-contract-v1",
        "phase": f"5-{args.stage}",
        "stage": args.stage,
        "thinker_checkpoint": str(thinker_ckpt) if thinker_ckpt is not None else None,
        "motor_init_checkpoint": str(args.motor_init_checkpoint) if args.motor_init_checkpoint else None,
        "data_dir": str(args.data_dir),
        "motor_width": int(args.motor_width),
        "motor_layers": int(args.motor_layers),
        "horizon": int(args.horizon),
        "lr": float(args.lr),
        "max_updates": int(args.max_updates),
    }


def train_phase5_motor(args: argparse.Namespace) -> int:
    if args.unit is not None:
        resource_guard.verify_membership(args.unit, args.maximum)

    thinker_ckpt = resolve_recorded_checkpoint(
        args.thinker_checkpoint,
        mode=args.mode,
        resume_checkpoint_dir=args.checkpoint_dir,
        contract_keys=("thinker_checkpoint", "init_from_checkpoint"),
    )
    contract = build_phase5_contract(args, thinker_ckpt)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "contract": contract}, sort_keys=True))
        return 0

    if thinker_ckpt is None or not thinker_ckpt.is_dir():
        raise ValueError("Phase 5 requires a valid frozen Omni parent directory (--thinker-checkpoint)")

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from src.omni_checkpoint import load_omni_checkpoint, save_omni_checkpoint
    from src.omni_data import decode_image_bytes
    from tools.prepare_omni_dataset import load_omni_tokenizer
    from tools.prepare_phase5_motor_dataset import build_motor_prompt_ids

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Phase 5 ActionMotorHead training requires a BF16-capable CUDA GPU")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = args.output_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "progress.jsonl"

    omni = build_omni_modal_model(
        parent_manifest=args.parent_manifest,
        donor_dir=args.donor_dir,
        whisper_dir=args.whisper_dir,
        device=device,
        long_context_chunking=True,
    )
    loaded_thinker_tensors = load_warmstart_model_weights(thinker_ckpt, omni)
    omni.requires_grad_(False)
    omni.eval()

    motor = ActionMotorHead(
        width=args.motor_width,
        layers=args.motor_layers,
        horizon=args.horizon,
    ).to(device=device)
    if args.mode == "start" and args.motor_init_checkpoint is not None:
        load_warmstart_model_weights(args.motor_init_checkpoint, motor)

    trainable_params = [p for p in motor.parameters() if p.requires_grad]
    optimizer = build_optimizer(
        [{"params": trainable_params, "lr": args.lr}],
        args.optimizer,
        args.weight_decay,
    )

    step = 0
    if args.mode == "resume":
        assert args.checkpoint_dir is not None
        manifest = load_omni_checkpoint(args.checkpoint_dir, motor, optimizer)
        step = int(manifest["cursor"]["step"])

    ref_motor: ActionMotorHead | None = None
    if args.stage == "rl":
        ref_motor = copy.deepcopy(motor).to(device=device)
        ref_motor.requires_grad_(False)
        ref_motor.eval()

    train_loader: Phase5MotorShardLoader | None = None
    dev_loader: Phase5MotorShardLoader | None = None
    test_loader: Phase5MotorShardLoader | None = None
    train_iter = None
    if args.stage == "bc":
        train_loader = Phase5MotorShardLoader(
            args.data_dir,
            split="train",
            batch_size=args.batch_size,
            max_image_dim=args.max_image_dim,
            seed=args.seed + step,
        )
        dev_loader = Phase5MotorShardLoader(
            args.data_dir,
            split="dev",
            batch_size=args.batch_size,
            max_image_dim=args.max_image_dim,
            seed=args.seed,
        )
        try:
            test_loader = Phase5MotorShardLoader(
                args.data_dir,
                split="test",
                batch_size=args.batch_size,
                max_image_dim=args.max_image_dim,
                seed=args.seed,
            )
        except ValueError:
            test_loader = None
        train_iter = train_loader.iter_batches(device, shuffle=True, infinite=True)

    tokenizer = load_omni_tokenizer(args.donor_dir) if args.stage == "rl" else None
    env = ClosedLoopMotorEnv(width=384, height=256) if args.stage == "rl" else None
    rng = random.Random(args.seed + step * 997)

    append_progress(
        log_path,
        event="ready",
        step=step,
        phase=f"5-{args.stage}",
        loaded_thinker_tensors=loaded_thinker_tensors,
        motor_params=sum(p.numel() for p in trainable_params),
    )

    try:
        while step < args.max_updates:
            t0 = time.monotonic()
            cur_lr = compute_motor_lr(
                step + 1,
                base_lr=args.lr,
                max_updates=args.max_updates,
                warmup_steps=args.warmup_steps,
                min_lr_ratio=args.min_lr_ratio,
            )
            set_optimizer_lr(optimizer, cur_lr)
            motor.train()
            optimizer.zero_grad(set_to_none=True)

            if args.stage == "bc":
                assert train_iter is not None
                batch = next(train_iter)
                intent_h, vis_toks = extract_frozen_thinker_and_visual_features(
                    omni, batch["seqs"], batch["images"], device
                )
                use_box = (
                    batch["target_box"]
                    if rng.random() < args.box_provide_prob
                    else None
                )
                loss = motor.compute_bc_loss(
                    intent_h,
                    vis_toks,
                    target_dx_dy=batch["target_dx_dy"],
                    target_keys=batch["target_keys"],
                    target_burst=batch["target_burst"],
                    target_box=use_box,
                    prev_state=batch["prev_state"],
                )
                loss.backward()
                loss_val = float(loss.item())
                step_metrics: dict[str, Any] = {"bc_loss": loss_val}
            else:
                assert env is not None and tokenizer is not None and ref_motor is not None
                total_rl_loss = 0.0
                mean_rewards: list[float] = []
                hit_rates: list[float] = []
                active_groups = 0

                for t_idx in range(args.tasks_per_step):
                    task = env.sample_task(args.seed * 1_000_003 + step * 31 + t_idx)
                    pids = build_motor_prompt_ids(
                        tokenizer, task.instruction, burst_text=task.burst_text
                    )
                    img_t = decode_image_bytes(
                        task.png_bytes, device=device, max_dim=args.max_image_dim
                    )
                    intent_1, vis_1 = extract_frozen_thinker_and_visual_features(
                        omni, [pids], [img_t], device
                    )
                    G = args.group_size
                    intent_g = intent_1.expand(G, -1)
                    vis_g = vis_1.expand(G, -1, -1)
                    box_g = torch.tensor(task.target_box, dtype=torch.bfloat16, device=device).unsqueeze(0).expand(G, 4)

                    cur_xy = torch.tensor(task.start_xy, dtype=torch.float32, device=device).unsqueeze(0).repeat(G, 1)
                    prev_keys = torch.zeros((G, NUM_MOTOR_KEYS), dtype=torch.float32, device=device)

                    chunk_lps: list[torch.Tensor] = []
                    chunk_kls: list[torch.Tensor] = []
                    deltas_hist: list[torch.Tensor] = []
                    keys_hist: list[torch.Tensor] = []
                    burst_hist: list[torch.Tensor] = []

                    for _ in range(args.chunks_per_episode):
                        prev_state = torch.cat((cur_xy, prev_keys), dim=-1)
                        live_out = motor(intent_g, vis_g, target_box=box_g, prev_state=prev_state)
                        with torch.no_grad():
                            ref_out = ref_motor(intent_g, vis_g, target_box=box_g, prev_state=prev_state)
                            sampled = sample_motor_chunk_with_logprob(
                                live_out, temperature=args.temperature
                            )
                        lp_step, kl_step = compute_chunk_logprob_and_kl(live_out, ref_out, sampled)
                        chunk_lps.append(lp_step)
                        chunk_kls.append(kl_step)
                        deltas_hist.append(sampled["deltas"])
                        keys_hist.append(sampled["keys"])
                        burst_hist.append(sampled["burst"] >= 0.5)

                        cur_xy = (cur_xy + sampled["deltas"].sum(dim=1)).clamp(0.0, 1.0)
                        prev_keys = sampled["keys"][:, -1, :]

                    rewards_g: list[float] = []
                    hits_g: list[float] = []
                    for g_i in range(G):
                        ev = env.evaluate_rollout_chunks(
                            task,
                            [d[g_i] for d in deltas_hist],
                            [k[g_i] for k in keys_hist],
                            [bool(b[g_i].item()) for b in burst_hist],
                        )
                        rewards_g.append(ev["reward"])
                        hits_g.append(ev["success"])

                    mean_rewards.extend(rewards_g)
                    hit_rates.extend(hits_g)
                    adv_g, has_sig = compute_rloo_advantages(rewards_g)
                    if not has_sig:
                        continue
                    active_groups += 1
                    sum_lp = torch.stack(chunk_lps, dim=0).sum(dim=0)  # [G]
                    sum_kl = torch.stack(chunk_kls, dim=0).mean(dim=0)  # [G]
                    adv_dev = adv_g.to(device=device, dtype=torch.float32)
                    grp_loss = -(adv_dev * sum_lp).mean() + args.kl_beta * sum_kl.mean()
                    (grp_loss / float(args.tasks_per_step)).backward()
                    total_rl_loss += float(grp_loss.item())

                if active_groups == 0:
                    append_progress(
                        log_path,
                        event="zero_variance_motor_rl",
                        step=step,
                        mean_reward=sum(mean_rewards) / max(len(mean_rewards), 1),
                        hit_rate=sum(hit_rates) / max(len(hit_rates), 1),
                    )
                    continue
                step_metrics = {
                    "rl_loss": total_rl_loss / active_groups,
                    "mean_reward": sum(mean_rewards) / max(len(mean_rewards), 1),
                    "hit_rate": sum(hit_rates) / max(len(hit_rates), 1),
                }

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item()
            )
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite ActionMotorHead grad_norm at step {step + 1}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step <= 4 or step % args.log_interval == 0 or step == args.max_updates:
                append_progress(
                    log_path,
                    event="motor_step",
                    step=step,
                    stage=args.stage,
                    lr=cur_lr,
                    grad_norm=grad_norm,
                    step_seconds=max(time.monotonic() - t0, 1e-9),
                    **step_metrics,
                )

            if args.stage == "bc" and dev_loader is not None and (
                step % args.val_interval == 0 or step == args.max_updates
            ):
                dev_res = evaluate_motor_split(
                    omni, motor, dev_loader, device, max_batches=args.max_val_batches
                )
                val_payload: dict[str, Any] = {
                    "dev_loss": dev_res["loss"],
                    "dev_endpoint_acc_8pct": dev_res["endpoint_acc_8pct"],
                }
                if test_loader is not None:
                    ss_res = evaluate_motor_split(
                        omni, motor, test_loader, device, max_batches=args.max_val_batches
                    )
                    val_payload["screenspot_endpoint_acc_8pct"] = ss_res["endpoint_acc_8pct"]
                append_progress(log_path, event="val", step=step, **val_payload)

            if step == 1 or step % args.save_interval == 0 or step == args.max_updates:
                ckpt_dir = ckpt_root / f"step-{step:08d}"
                save_omni_checkpoint(
                    ckpt_dir,
                    motor,
                    optimizer,
                    cursor={"step": step},
                    phase=f"phase-5-motor-{args.stage}",
                    contract=contract,
                )
                prune_old_checkpoints(ckpt_root, keep_last=2)
                if step == args.max_updates:
                    exported = export_filtered_parent_checkpoint(
                        args.output_dir / "exported-motor",
                        motor,
                        step=step,
                        phase=f"phase-5-motor-{args.stage}",
                        contract=contract,
                    )
                    append_progress(
                        log_path,
                        event="exported_motor",
                        step=step,
                        exported_dir=str(exported),
                    )
    finally:
        if train_loader is not None:
            train_loader.close()
        if dev_loader is not None:
            dev_loader.close()
        if test_loader is not None:
            test_loader.close()

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return train_phase5_motor(args)


if __name__ == "__main__":
    raise SystemExit(main())

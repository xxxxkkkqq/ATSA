"""Dedicated Phase 5 CUDA-native BF16 trainer for the System-1 `ActionMotorHead`.

Supports both training stages cleanly as a standalone stage entrypoint:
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
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import math
import os
from pathlib import Path
import queue
import random
import sqlite3
import sys
import threading
import time
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.motor_env import ClosedLoopMotorEnv  # noqa: E402
from src.omni_motor import (  # noqa: E402
    DEFAULT_CHUNK_HORIZON,
    MOTOR_BINS,
    NUM_MOTOR_KEYS,
    ActionMotorHead,
    mulaw_dequantize_delta,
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
from src import runtime_config as runtime  # noqa: E402
from src.rlvr_core import compute_rloo_advantages  # noqa: E402

DEFAULT_MOTOR_DATA_DIR = runtime.PREPARED_V3_DIR / "phase-5-motor"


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
    parser.add_argument(
        "--box-provide-prob",
        "--box-Provide-prob",
        dest="box_provide_prob",
        type=float,
        default=0.50,
    )
    parser.add_argument("--prefetch", type=int, default=2)
    parser.add_argument("--decode-workers", type=int, default=4)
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
    parser.add_argument(
        "--max-val-batches", type=int, default=32,
        help="Evenly spaced validation batches per split (0 evaluates the full split).",
    )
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
    if args.max_val_batches < 0:
        fail("--max-val-batches must be >= 0")
    if args.lr <= 0.0 or args.grad_clip <= 0.0:
        fail("--lr and --grad-clip must be positive")
    if not (0.0 <= args.box_provide_prob <= 1.0):
        fail("--box-provide-prob must be within [0.0, 1.0]")
    if args.prefetch < 0 or args.decode_workers < 0:
        fail("--prefetch and --decode-workers must be >= 0")
    if args.group_size < 2 or args.tasks_per_step < 1 or args.chunks_per_episode < 1:
        fail("invalid Stage 5B RLOO rollout counts")
    if args.stage == "rl":
        if not math.isfinite(args.temperature) or args.temperature <= 0:
            fail("--temperature must be finite and positive")
        if not math.isfinite(args.kl_beta) or args.kl_beta < 0:
            fail("--kl-beta must be finite and non-negative")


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
            (str(filename), int(rows))
            for filename, rows in self._con.execute(
                "SELECT filename, samples FROM shards WHERE split = ? ORDER BY shard_id", (split,)
            )
        ]
        # Older packs can assign the same image to multiple splits. Preserve
        # their training order and exclude overlaps from held-out evaluation.
        prior_splits = {"dev": ("train",), "test": ("train", "dev")}.get(split, ())
        self._excluded_rows: dict[str, set[int]] = {}
        if prior_splits:
            placeholders = ", ".join("?" for _ in prior_splits)
            for filename, row in self._con.execute(
                "SELECT shards.filename, samples.row_in_shard FROM samples "
                "JOIN shards USING (shard_id) WHERE samples.split = ? AND samples.image_id IN "
                f"(SELECT image_id FROM samples WHERE split IN ({placeholders}))",
                (split, *prior_splits),
            ):
                self._excluded_rows.setdefault(str(filename), set()).add(int(row))
        self.excluded_overlap_samples = sum(map(len, self._excluded_rows.values()))
        self.batches_per_epoch = sum(
            (rows - len(self._excluded_rows.get(filename, ())) + self.batch_size - 1)
            // self.batch_size
            for filename, rows in self._shards
        )
        if not self._shards:
            self.close()
            raise ValueError(f"no Phase 5 motor samples available for split={split!r} in {self.data_dir}")
        if not self.batches_per_epoch:
            self.close()
            raise RuntimeError(f"no non-overlapping Phase 5 motor samples for split={split!r} in {self.data_dir}")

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
        prefetch: int = 0,
        decode_workers: int = 0,
        start_batch: int = 0,
        max_batches: int = 0,
    ) -> Iterator[dict[str, Any]]:
        from safetensors.torch import load_file
        import torch
        from src.omni_data import decode_image_bytes

        dev = torch.device(device)
        use_async = int(prefetch) > 0 and dev.type == "cuda"
        n_workers = max(1, int(decode_workers)) if use_async else 0
        if start_batch < 0:
            raise ValueError("start_batch must be non-negative")
        if max_batches < 0 or (infinite and max_batches):
            raise ValueError("max_batches must be non-negative and zero for infinite streams")
        start_epoch, batch_offset = divmod(start_batch, self.batches_per_epoch)
        if not infinite and start_epoch:
            return
        remaining = self.batches_per_epoch - batch_offset
        selected_batches = None
        if 0 < max_batches < remaining:
            # Sources are packed consecutively. Sample the midpoint of each
            # equal-size interval across the split before decoding any images.
            selected_batches = {
                (2 * i + 1) * remaining // (2 * max_batches) for i in range(max_batches)
            }

        def _decode_one_cpu(image_id: int) -> torch.Tensor:
            raw_jpg = self.read_image_bytes(image_id)
            return decode_image_bytes(raw_jpg, device="cpu", max_dim=self.max_image_dim)

        def _iter_cpu_batches(pool: ThreadPoolExecutor | None) -> Iterator[dict[str, Any]]:
            epoch = start_epoch
            skip_batches = batch_offset
            while True:
                batch_index = -1
                rng = random.Random(self.seed + epoch * 1009)
                shards = list(self._shards)
                if shuffle:
                    rng.shuffle(shards)
                for fname, n_rows in shards:
                    excluded = self._excluded_rows.get(fname)
                    order = (
                        [row for row in range(n_rows) if row not in excluded]
                        if excluded else list(range(n_rows))
                    )
                    if shuffle:
                        rng.shuffle(order)
                    shard_batches = (len(order) + self.batch_size - 1) // self.batch_size
                    if skip_batches >= shard_batches:
                        skip_batches -= shard_batches
                        continue
                    t = load_file(str(self.data_dir / fname), device="cpu")
                    cu = t["cu_seqlens"].tolist()
                    for start in range(skip_batches * self.batch_size, len(order), self.batch_size):
                        batch_index += 1
                        if selected_batches is not None and batch_index not in selected_batches:
                            continue
                        idxs = order[start : start + self.batch_size]
                        seqs: list[list[int]] = []
                        img_ids: list[int] = []
                        for r_i in idxs:
                            s0, s1 = int(cu[r_i]), int(cu[r_i + 1])
                            seqs.append(t["input_ids"][s0:s1].tolist())
                            img_ids.append(int(t["image_ids"][r_i].item()))
                        if pool is not None and len(img_ids) > 1:
                            imgs_cpu = list(pool.map(_decode_one_cpu, img_ids))
                        else:
                            imgs_cpu = [_decode_one_cpu(i_id) for i_id in img_ids]

                        idx_t = torch.tensor(idxs, dtype=torch.long)
                        pin = dev.type == "cuda"
                        def _prep(x: torch.Tensor) -> torch.Tensor:
                            out = x[idx_t].contiguous()
                            return out.pin_memory() if pin else out

                        yield {
                            "seqs": seqs,
                            "images": [im.pin_memory() if pin else im for im in imgs_cpu],
                            "prev_state": _prep(t["prev_state"]),
                            "target_box": _prep(t["target_box"]),
                            "has_box": _prep(t["has_box"]),
                            "target_dx_dy": _prep(t["target_dx_dy"]),
                            "target_keys": _prep(t["target_keys"]),
                            "target_burst": _prep(t["target_burst"]),
                        }
                    skip_batches = 0
                epoch += 1
                if not infinite:
                    break

        def _to_device(cpu_batch: dict[str, Any]) -> dict[str, Any]:
            if dev.type == "cpu":
                return cpu_batch
            return {
                "seqs": cpu_batch["seqs"],
                "images": [im.to(device=dev, non_blocking=True) for im in cpu_batch["images"]],
                "prev_state": cpu_batch["prev_state"].to(device=dev, non_blocking=True),
                "target_box": cpu_batch["target_box"].to(device=dev, non_blocking=True),
                "has_box": cpu_batch["has_box"].to(device=dev, non_blocking=True),
                "target_dx_dy": cpu_batch["target_dx_dy"].to(device=dev, non_blocking=True),
                "target_keys": cpu_batch["target_keys"].to(device=dev, non_blocking=True),
                "target_burst": cpu_batch["target_burst"].to(device=dev, non_blocking=True),
            }

        if not use_async:
            for cpu_b in _iter_cpu_batches(None):
                yield _to_device(cpu_b)
            return

        q: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(prefetch)))
        stop_evt = threading.Event()
        sentinel = object()

        def _producer() -> None:
            try:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    for cpu_b in _iter_cpu_batches(pool):
                        if stop_evt.is_set():
                            return
                        while not stop_evt.is_set():
                            try:
                                q.put(cpu_b, timeout=0.1)
                                break
                            except queue.Full:
                                continue
            except BaseException as exc:  # pragma: no cover
                q.put(exc)
            finally:
                while not stop_evt.is_set():
                    try:
                        q.put(sentinel, timeout=0.1)
                        break
                    except queue.Full:
                        continue

        worker = threading.Thread(target=_producer, daemon=True)
        worker.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield _to_device(item)
        finally:
            stop_evt.set()
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            worker.join(timeout=1.0)


def extract_frozen_thinker_and_visual_features(
    omni: Any,
    seqs: list[list[int]],
    images: list[Any],
    device: Any,
) -> tuple[Any, Any, Any]:
    """Run frozen `OmniVisionBranch` + `OmniModalModel` once to get `(intent_hidden [B, 1024], vis_tokens [B, M, 1024], vis_mask [B, M] | None)`."""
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

        # Pad variable-resolution spatial slots per episode into `[B, M_max, 1024]` with exact padding mask
        per_ep_slots: list[torch.Tensor] = []
        slot_counts: list[int] = []
        max_m = 1
        for b_i in range(bsz):
            sl = vis_out.slots[vis_out.episode_ids == b_i]
            if sl.numel() == 0:
                sl = vis_out.anchors[vis_out.anchor_episode_ids == b_i]
            per_ep_slots.append(sl)
            cnt = int(sl.shape[0])
            slot_counts.append(cnt)
            max_m = max(max_m, cnt)

        vis_padded = intent_hidden.new_zeros((bsz, max_m, 1024))
        needs_mask = any(cnt != max_m for cnt in slot_counts)
        vis_mask = (
            torch.zeros((bsz, max_m), dtype=torch.bool, device=intent_hidden.device)
            if needs_mask
            else None
        )
        for b_i, sl in enumerate(per_ep_slots):
            n_sl = int(sl.shape[0])
            vis_padded[b_i, :n_sl] = sl
            if vis_mask is not None and n_sl > 0:
                vis_mask[b_i, :n_sl] = True
        return intent_hidden, vis_padded.detach(), vis_mask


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
        "temperature": temp,
    }


def compute_chunk_logprob_and_kl(
    live_out: dict[str, Any],
    ref_out: dict[str, Any],
    sampled: dict[str, Any],
) -> tuple[Any, Any]:
    """Compute per-rollout action log-probability and KL at sampling temperature."""
    import torch.nn.functional as F

    temp = float(sampled.get("temperature", 1.0))
    live_dx_logits = live_out["dx_logits"].float() / temp
    live_dy_logits = live_out["dy_logits"].float() / temp
    live_key_logits = live_out["key_logits"].float() / temp
    live_burst_logits = live_out["burst_logits"].float() / temp
    ref_dx_logits = ref_out["dx_logits"].float() / temp
    ref_dy_logits = ref_out["dy_logits"].float() / temp
    ref_key_logits = ref_out["key_logits"].float() / temp
    ref_burst_logits = ref_out["burst_logits"].float() / temp

    dx_lp = F.log_softmax(live_dx_logits, dim=-1)
    dy_lp = F.log_softmax(live_dy_logits, dim=-1)
    sel_dx = dx_lp.gather(-1, sampled["dx_bins"].unsqueeze(-1)).squeeze(-1).sum(dim=-1)
    sel_dy = dy_lp.gather(-1, sampled["dy_bins"].unsqueeze(-1)).squeeze(-1).sum(dim=-1)

    key_bce = -F.binary_cross_entropy_with_logits(
        live_key_logits, sampled["keys"].float(), reduction="none"
    ).sum(dim=(-1, -2))
    burst_bce = -F.binary_cross_entropy_with_logits(
        live_burst_logits, sampled["burst"].float(), reduction="none"
    )
    total_lp = sel_dx + sel_dy + key_bce + burst_bce

    ref_dx_lp = F.log_softmax(ref_dx_logits, dim=-1)
    ref_dy_lp = F.log_softmax(ref_dy_logits, dim=-1)
    kl_dx = (dx_lp.exp() * (dx_lp - ref_dx_lp)).sum(dim=(-1, -2))
    kl_dy = (dy_lp.exp() * (dy_lp - ref_dy_lp)).sum(dim=(-1, -2))

    def bernoulli_kl(live: Any, ref: Any) -> Any:
        return (
            live.sigmoid() * (F.logsigmoid(live) - F.logsigmoid(ref))
            + (-live).sigmoid() * (F.logsigmoid(-live) - F.logsigmoid(-ref))
        )

    kl_k = bernoulli_kl(live_key_logits, ref_key_logits).sum(dim=(-1, -2))
    kl_b = bernoulli_kl(live_burst_logits, ref_burst_logits)
    return total_lp, (kl_dx + kl_dy + kl_k + kl_b)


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
    total_loss_t = torch.zeros((), dtype=torch.float64, device=device)
    within_tol_t = torch.zeros((), dtype=torch.long, device=device)
    guided_tol_t = torch.zeros((), dtype=torch.long, device=device)
    total_rows = 0
    for batch in loader.iter_batches(
        device, shuffle=False, prefetch=1, decode_workers=2, max_batches=max_batches
    ):
        with torch.no_grad():
            intent_h, vis_toks, vis_mask = extract_frozen_thinker_and_visual_features(
                omni, batch["seqs"], batch["images"], device
            )
            # Evaluate pure visual-intent grounding (`target_box=None`) without leaking oracle test boxes
            loss = motor.compute_bc_loss(
                intent_h,
                vis_toks,
                target_dx_dy=batch["target_dx_dy"],
                target_keys=batch["target_keys"],
                target_burst=batch["target_burst"],
                target_box=None,
                prev_state=batch["prev_state"],
                visual_mask=vis_mask,
            )
            pred = motor.greedy_act(
                intent_h,
                vis_toks,
                target_box=None,
                prev_state=batch["prev_state"],
                visual_mask=vis_mask,
            )
            pred_guided = motor.greedy_act(
                intent_h,
                vis_toks,
                target_box=batch["target_box"],
                box_mask=batch["has_box"],
                prev_state=batch["prev_state"],
                visual_mask=vis_mask,
            )
            gold_end_delta = batch["target_dx_dy"].sum(dim=1).float()
            err = torch.linalg.vector_norm(pred["cursor_deltas"].sum(dim=1) - gold_end_delta, dim=-1)
            err_guided = torch.linalg.vector_norm(
                pred_guided["cursor_deltas"].sum(dim=1) - gold_end_delta, dim=-1
            )
            within_tol_t += (err <= 0.08).sum()
            guided_tol_t += (err_guided <= 0.08).sum()
            bsz = int(intent_h.shape[0])
            total_loss_t += loss.double() * bsz
            total_rows += bsz
    denom = max(total_rows, 1)
    return {
        "loss": float(total_loss_t.item()) / denom,
        "endpoint_acc_8pct": float(within_tol_t.item()) / denom,
        "guided_endpoint_acc_8pct": float(guided_tol_t.item()) / denom,
        "samples": float(total_rows),
    }


def build_phase5_contract(
    args: argparse.Namespace,
    thinker_ckpt: Path | None,
    motor_init_ckpt: Path | None = None,
) -> dict[str, Any]:
    from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS

    resolved_motor_init = motor_init_ckpt if motor_init_ckpt is not None else args.motor_init_checkpoint
    source_motor = args.checkpoint_dir if args.mode == "resume" else resolved_motor_init
    cursor_config = {"stage": args.stage, "seed": int(args.seed)}
    if args.stage == "bc":
        cursor_config["batch_size"] = int(args.batch_size)
    num_loops, early_stop_eps = 1, 0.0
    prior_contract = None
    if source_motor is not None and (source_motor / "manifest.json").is_file():
        prior = json.loads((source_motor / "manifest.json").read_text(encoding="utf-8"))
        prior_contract = prior.get("contract") or {}
        if args.mode == "resume":
            for key, value in cursor_config.items():
                if key in prior_contract and prior_contract[key] != value:
                    raise ValueError(
                        f"Motor data cursor {key} mismatch "
                        f"(requested {value!r}, checkpoint {prior_contract[key]!r})"
                    )
        # Existing motor heads were fit to the hidden state at K=1.
        num_loops = int(prior_contract.get("thinker_pass2_loops", 1))
        early_stop_eps = float(prior_contract.get("thinker_early_stop_eps", 0.0))
    if thinker_ckpt is not None and (thinker_ckpt / "manifest.json").is_file():
        parent = json.loads((thinker_ckpt / "manifest.json").read_text(encoding="utf-8"))
        tensors = parent.get("model", {}).get("tensors", {})
        loop_meta = tensors.get("engine.core.controller.loop_query_embed") or tensors.get(
            "core.controller.loop_query_embed", {}
        )
        loop_shape = loop_meta.get("shape") if isinstance(loop_meta, dict) else loop_meta
        available_loops = int(loop_shape[0]) if loop_shape else 1
        if num_loops > available_loops:
            raise ValueError(
                f"Motor checkpoint requires {num_loops} thinker loops, "
                f"selected thinker supplies {available_loops}"
            )
        if prior_contract is None and available_loops > 1:
            num_loops = min(4, available_loops)
            early_stop_eps = DEFAULT_ADAPTIVE_STOP_EPS
    return {
        "schema": "omni-phase5-motor-contract-v1",
        "phase": f"5-{args.stage}",
        **cursor_config,
        "thinker_checkpoint": str(thinker_ckpt) if thinker_ckpt is not None else None,
        "thinker_pass2_loops": num_loops,
        "thinker_early_stop_eps": early_stop_eps,
        "motor_init_checkpoint": str(resolved_motor_init) if resolved_motor_init else None,
        "data_dir": str(args.data_dir),
        "motor_width": int(args.motor_width),
        "motor_layers": int(args.motor_layers),
        "horizon": int(args.horizon),
        "box_provide_prob": float(args.box_provide_prob),
        "lr": float(args.lr),
        "max_updates": int(args.max_updates),
    }


def train_phase5_motor(args: argparse.Namespace) -> int:
    thinker_ckpt = resolve_recorded_checkpoint(
        args.thinker_checkpoint,
        mode=args.mode,
        resume_checkpoint_dir=args.checkpoint_dir,
        contract_keys=("thinker_checkpoint", "init_from_checkpoint"),
    )
    motor_init_ckpt = resolve_recorded_checkpoint(
        args.motor_init_checkpoint,
        mode=args.mode,
        resume_checkpoint_dir=args.checkpoint_dir,
        contract_keys=("motor_init_checkpoint",),
    )
    contract = build_phase5_contract(args, thinker_ckpt, motor_init_ckpt)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "contract": contract}, sort_keys=True))
        return 0

    if thinker_ckpt is None or not thinker_ckpt.is_dir():
        raise ValueError("Phase 5 requires a valid frozen Omni parent directory (--thinker-checkpoint)")
    if args.stage == "rl" and (motor_init_ckpt is None or not motor_init_ckpt.is_dir()):
        raise ValueError(
            "Stage 5B RL requires a valid Stage 5A BC reference checkpoint (--motor-init-checkpoint)"
        )

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from src.omni_checkpoint import load_omni_checkpoint, save_omni_checkpoint
    from src.omni_data import decode_image_bytes
    from tools.prepare_omni_dataset import load_omni_tokenizer
    from stages.stage5_motor.prepare_motor_dataset import build_motor_prompt_ids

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
    omni.engine.gradient_checkpointing = False
    omni.engine.enable_adaptive_k(
        max_loops=contract["thinker_pass2_loops"], eps=contract["thinker_early_stop_eps"]
    )
    omni.eval()

    motor = ActionMotorHead(
        width=args.motor_width,
        layers=args.motor_layers,
        horizon=args.horizon,
    ).to(device=device)
    if motor_init_ckpt is not None:
        load_warmstart_model_weights(motor_init_ckpt, motor)

    # Snapshot the Stage 5A BC reference policy BEFORE loading a mid-RL resumed checkpoint
    ref_motor: ActionMotorHead | None = None
    if args.stage == "rl":
        ref_motor = copy.deepcopy(motor).to(device=device)
        ref_motor.requires_grad_(False)
        ref_motor.eval()

    trainable_params = [p for p in motor.parameters() if p.requires_grad]
    optimizer = build_optimizer(
        [{"params": trainable_params, "lr": args.lr}],
        args.optimizer,
        args.weight_decay,
    )

    step = 0
    resumed_rl_cursor: int | None = None
    if args.mode == "resume":
        assert args.checkpoint_dir is not None
        manifest = load_omni_checkpoint(args.checkpoint_dir, motor, optimizer)
        step = int(manifest["cursor"]["step"])
        if "rl_task_cursor" in manifest["cursor"]:
            resumed_rl_cursor = int(manifest["cursor"]["rl_task_cursor"])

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
            seed=args.seed,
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
        train_iter = train_loader.iter_batches(
            device,
            shuffle=True,
            infinite=True,
            prefetch=args.prefetch,
            decode_workers=args.decode_workers,
            start_batch=step,
        )

    tokenizer = load_omni_tokenizer(args.donor_dir) if args.stage == "rl" else None
    env = ClosedLoopMotorEnv(width=384, height=256) if args.stage == "rl" else None
    # Use the process RNG so ``save_omni_checkpoint`` can restore the exact
    # box-provision stream on resume.  A fresh step-derived Random instance
    # would silently change the rollout conditioning after every restart.
    rng = random
    rl_task_cursor = (
        resumed_rl_cursor if resumed_rl_cursor is not None else step * args.tasks_per_step
    )

    append_progress(
        log_path,
        event="ready",
        step=step,
        phase=f"5-{args.stage}",
        loaded_thinker_tensors=loaded_thinker_tensors,
        motor_params=sum(p.numel() for p in trainable_params),
        dev_excluded_overlap=dev_loader.excluded_overlap_samples if dev_loader is not None else 0,
        test_excluded_overlap=test_loader.excluded_overlap_samples if test_loader is not None else 0,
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

            bc_loss_t = None
            if args.stage == "bc":
                assert train_iter is not None
                batch = next(train_iter)
                intent_h, vis_toks, vis_mask = extract_frozen_thinker_and_visual_features(
                    omni, batch["seqs"], batch["images"], device
                )
                bsz_bc = int(intent_h.shape[0])
                if args.box_provide_prob <= 0.0:
                    use_box = None
                    use_box_mask = None
                else:
                    draw_mask = torch.tensor(
                        [rng.random() < args.box_provide_prob for _ in range(bsz_bc)],
                        dtype=torch.bool,
                        device=device,
                    )
                    use_box_mask = batch["has_box"].to(dtype=torch.bool, device=device) & draw_mask
                    use_box = batch["target_box"]
                loss = motor.compute_bc_loss(
                    intent_h,
                    vis_toks,
                    target_dx_dy=batch["target_dx_dy"],
                    target_keys=batch["target_keys"],
                    target_burst=batch["target_burst"],
                    target_box=use_box,
                    box_mask=use_box_mask,
                    prev_state=batch["prev_state"],
                    visual_mask=vis_mask,
                )
                loss.backward()
                bc_loss_t = loss.detach()
                step_metrics: dict[str, Any] = {}
            else:
                assert env is not None and tokenizer is not None and ref_motor is not None
                mean_rewards: list[float] = []
                hit_rates: list[float] = []
                active_losses: list[Any] = []

                tasks_batch = []
                pids_batch: list[list[int]] = []
                imgs_batch = []
                for _ in range(args.tasks_per_step):
                    task = env.sample_task(args.seed * 1_000_003 + rl_task_cursor)
                    rl_task_cursor += 1
                    tasks_batch.append(task)
                    pids_batch.append(
                        build_motor_prompt_ids(
                            tokenizer, task.instruction, burst_text=task.burst_text
                        )
                    )
                    imgs_batch.append(
                        decode_image_bytes(
                            task.png_bytes, device=device, max_dim=args.max_image_dim
                        )
                    )

                intents_all, vis_all, vis_mask_all = extract_frozen_thinker_and_visual_features(
                    omni, pids_batch, imgs_batch, device
                )

                T = len(tasks_batch)
                G = args.group_size
                TG = T * G
                intent_tg = intents_all.repeat_interleave(G, dim=0)
                vis_tg = vis_all.repeat_interleave(G, dim=0)
                mask_tg = (
                    vis_mask_all.repeat_interleave(G, dim=0)
                    if vis_mask_all is not None
                    else None
                )
                task_box_flags = [rng.random() < args.box_provide_prob for _ in range(T)]
                if any(task_box_flags):
                    box_tg = (
                        torch.tensor(
                            [t.target_box for t in tasks_batch],
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        .repeat_interleave(G, dim=0)
                    )
                    box_mask_tg = torch.tensor(
                        task_box_flags, dtype=torch.bool, device=device
                    ).repeat_interleave(G, dim=0)
                else:
                    box_tg = None
                    box_mask_tg = None

                cur_xy = torch.tensor(
                    [t.start_xy for t in tasks_batch],
                    dtype=torch.float32,
                    device=device,
                ).repeat_interleave(G, dim=0)
                prev_keys = torch.zeros((TG, NUM_MOTOR_KEYS), dtype=torch.float32, device=device)

                chunk_lps: list[torch.Tensor] = []
                chunk_kls: list[torch.Tensor] = []
                deltas_hist: list[torch.Tensor] = []
                keys_hist: list[torch.Tensor] = []
                burst_hist: list[torch.Tensor] = []

                for _ in range(args.chunks_per_episode):
                    prev_state = torch.cat((cur_xy, prev_keys), dim=-1)
                    live_out = motor(
                        intent_tg,
                        vis_tg,
                        target_box=box_tg,
                        box_mask=box_mask_tg,
                        prev_state=prev_state,
                        visual_mask=mask_tg,
                    )
                    with torch.no_grad():
                        ref_out = ref_motor(
                            intent_tg,
                            vis_tg,
                            target_box=box_tg,
                            box_mask=box_mask_tg,
                            prev_state=prev_state,
                            visual_mask=mask_tg,
                        )
                        sampled = sample_motor_chunk_with_logprob(
                            live_out, temperature=args.temperature
                        )
                    lp_step, kl_step = compute_chunk_logprob_and_kl(live_out, ref_out, sampled)
                    chunk_lps.append(lp_step)
                    chunk_kls.append(kl_step)
                    deltas_hist.append(sampled["deltas"])
                    keys_hist.append(sampled["keys"])
                    burst_hist.append(sampled["burst"] >= 0.5)

                    for k_i in range(sampled["deltas"].shape[1]):
                        cur_xy = (cur_xy + sampled["deltas"][:, k_i, :]).clamp(0.0, 1.0)
                    prev_keys = sampled["keys"][:, -1, :]

                n_chunks = len(deltas_hist)
                K_h = deltas_hist[0].shape[1]
                deltas_cpu = (
                    torch.stack(deltas_hist, dim=0).detach().view(n_chunks, T, G, K_h, 2).cpu()
                )
                keys_cpu = (
                    torch.stack(keys_hist, dim=0)
                    .detach()
                    .view(n_chunks, T, G, K_h, NUM_MOTOR_KEYS)
                    .cpu()
                )
                burst_cpu = (
                    torch.stack(burst_hist, dim=0).detach().view(n_chunks, T, G).cpu().tolist()
                )
                sum_lp_all = torch.stack(chunk_lps, dim=0).sum(dim=0).view(T, G)
                sum_kl_all = torch.stack(chunk_kls, dim=0).sum(dim=0).view(T, G)

                for t_idx, task in enumerate(tasks_batch):
                    rewards_g: list[float] = []
                    hits_g: list[float] = []
                    for g_i in range(G):
                        ev = env.evaluate_rollout_chunks(
                            task,
                            [deltas_cpu[c_i, t_idx, g_i] for c_i in range(n_chunks)],
                            [keys_cpu[c_i, t_idx, g_i] for c_i in range(n_chunks)],
                            [bool(burst_cpu[c_i][t_idx][g_i]) for c_i in range(n_chunks)],
                        )
                        rewards_g.append(ev["reward"])
                        hits_g.append(ev["success"])

                    mean_rewards.extend(rewards_g)
                    hit_rates.extend(hits_g)
                    adv_g, has_sig = compute_rloo_advantages(rewards_g)
                    if not has_sig:
                        continue
                    adv_dev = adv_g.to(device=device, dtype=torch.float32)
                    grp_loss = (
                        -(adv_dev * sum_lp_all[t_idx]).mean()
                        + args.kl_beta * sum_kl_all[t_idx].mean()
                    )
                    active_losses.append(grp_loss)

                if not active_losses:
                    append_progress(
                        log_path,
                        event="zero_variance_motor_rl",
                        step=step,
                        rl_task_cursor=rl_task_cursor,
                        mean_reward=sum(mean_rewards) / max(len(mean_rewards), 1),
                        hit_rate=sum(hit_rates) / max(len(hit_rates), 1),
                    )
                    continue
                rl_mean_loss = torch.stack(active_losses).mean()
                rl_mean_loss.backward()
                step_metrics = {
                    "rl_loss": float(rl_mean_loss.detach().item()),
                    "active_groups": len(active_losses),
                    "mean_reward": sum(mean_rewards) / max(len(mean_rewards), 1),
                    "hit_rate": sum(hit_rates) / max(len(hit_rates), 1),
                }

            grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            if bc_loss_t is not None:
                grad_norm, bc_loss_val = torch.stack(
                    (grad_norm_t.detach().float(), bc_loss_t.float())
                ).cpu().tolist()
                step_metrics = {"bc_loss": float(bc_loss_val)}
            else:
                grad_norm = float(grad_norm_t.item())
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
                    "dev_samples": int(dev_res["samples"]),
                    "dev_loss": dev_res["loss"],
                    "dev_endpoint_acc_8pct": dev_res["endpoint_acc_8pct"],
                    "dev_guided_endpoint_acc_8pct": dev_res["guided_endpoint_acc_8pct"],
                }
                if test_loader is not None:
                    ss_res = evaluate_motor_split(
                        omni, motor, test_loader, device, max_batches=args.max_val_batches
                    )
                    val_payload["test_samples"] = int(ss_res["samples"])
                    val_payload["screenspot_endpoint_acc_8pct"] = ss_res["endpoint_acc_8pct"]
                    val_payload["screenspot_guided_endpoint_acc_8pct"] = ss_res["guided_endpoint_acc_8pct"]
                append_progress(log_path, event="val", step=step, **val_payload)

            if step == 1 or step % args.save_interval == 0 or step == args.max_updates:
                ckpt_dir = ckpt_root / f"step-{step:08d}"
                save_omni_checkpoint(
                    ckpt_dir,
                    motor,
                    optimizer,
                    cursor={"step": step, "rl_task_cursor": rl_task_cursor},
                    phase=f"phase-5-motor-{args.stage}",
                    contract=contract,
                )
                prune_old_checkpoints(ckpt_root, keep_last=2)
        exported = export_filtered_parent_checkpoint(
            args.output_dir / "exported-motor",
            motor,
            step=step,
            phase=f"phase-5-motor-{args.stage}",
            contract=contract,
            exclude_prefixes=(),
        )
        append_progress(log_path, event="exported_motor", step=step, exported_dir=str(exported))
    finally:
        if train_loader is not None:
            if train_iter is not None:
                train_iter.close()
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

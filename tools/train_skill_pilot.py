# SPDX-License-Identifier: Apache-2.0
"""Short isolated supervised pilots from one frozen RL checkpoint.

--arm overfit checks two examples without publishing a model. direct and fade
share their labels, microbatch boundaries, replay and optimizer schedule. Only
fade can see the verified rules, in the user turn, on 100%, 50%, 0% of each
successive third of the exercise stream. --preflight writes a CPU-only plan.
Output paths must be fresh. Each run starts with a fresh optimizer.

--shares sets percentages of the loss coefficients over the whole run, before
gradient clipping. For S steps, N supervised tokens from a source of share p
each receive S*p/N. The step mean of the objectives is then the requested
mixture of source means, even when complete replay episodes vary in length.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
import json
import math
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safetensors import safe_open
import torch

from src import runtime_config as runtime
from src.core.blocks import VOCAB, build_packed_metadata
from src.core.ce_loss import build_sweep2_schedule, sharded_tied_ce_loss
from src.cpt_streams import DEFAULT_EOS_ID
from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS
from src.omni_data import _extract_episode_targets
from src.rl_v3.evaluation import _digest, _sha256
from src.rl_v3.objectives import cosine_warmup_lr_scale
from src.rl_v3.rollout import configure_rl_v3_optimizer, load_and_configure_rl_v3_engine
from src.rlvr_verifiers import has_explicit_cot_leak
from src.sft_loss_mask import audit_chatml_loss_mask, encode_assistant_only_episode
from tools import atsa_skill_practice as practice
from tools.build_verified_rl_admission import _math_tokenizer
from tools.eval_advanced_math import checkpoint_identity
from tools.eval_target_shift import publish
from stages.stage4_rl.train_unified_rl import _export_414_safetensors, _set_optimizer_lr_scale


RETENTION = ("sft", "cpt", "lean", "code")
SOURCES = ("practice", "math_tool", *RETENTION)
DEFAULT_PERCENTAGES = (60, 10, 15, 10, 2.5, 2.5)


def loss_shares(percentages):
    if (len(percentages) != len(SOURCES)
            or not all(0 < p < 100 for p in percentages)
            or not math.isclose(sum(percentages), 100, rel_tol=0, abs_tol=1e-10)):
        raise ValueError("Source percentages must all be positive and total 100")
    return {name: p / 100 for name, p in zip(SOURCES, percentages, strict=True)}


@dataclass(frozen=True)
class Example:
    task_id: str
    source: str
    ids: tuple[int, ...]
    mask: tuple[bool, ...]
    budget: int
    assisted: bool = False

    @property
    def targets(self):
        return sum(self.mask)


def encode_pair(row, tok):
    if row["split"] != "train":
        raise ValueError("Only the training split can enter the practice schedule")
    episodes = [
        encode_assistant_only_episode(tok, practice.practice_messages(row, assisted=flag))
        for flag in (False, True)
    ]
    budget = max(len(ep.input_ids) for ep in episodes)
    expected = tok.encode(row["answer"] + "<|im_end|>", add_special_tokens=False)
    pair = []
    for i, ep in enumerate(episodes):
        audit = audit_chatml_loss_mask(tok, ep.input_ids, ep.target_mask)
        targets = [t for t, active in zip(ep.input_ids, ep.target_mask, strict=True) if active]
        if not audit["ok"] or targets != expected:
            raise ValueError("The target must be precisely the numeric answer and closing token")
        pair.append(Example(row["task_id"], "practice", ep.input_ids, ep.target_mask, budget, bool(i)))
    return pair


def replay_example(row, tok):
    ids, mask = row["input_ids"], row["target_mask"]
    if (row["source"] not in SOURCES[1:] or not row["task_id"]
            or not 2 <= len(ids) == len(mask) <= 2048 or mask[0] or not any(mask)
            or any(type(t) is not int or not 0 <= t < VOCAB for t in ids)
            or any(type(b) is not bool for b in mask)
            or has_explicit_cot_leak(tok.decode(ids, skip_special_tokens=False), ids)):
        raise ValueError("Invalid replay tokens or mask")
    if row["source"] == "cpt":
        if ids[-1] != DEFAULT_EOS_ID or DEFAULT_EOS_ID in ids[:-1] or not all(mask[1:]):
            raise ValueError("Expected one complete CPT document")
    elif not audit_chatml_loss_mask(tok, ids, mask)["ok"]:
        raise ValueError("Expected assistant-only replay")
    return Example(row["task_id"], row["source"], tuple(ids), tuple(mask), len(ids))


def replay_data(directory, tok, parent_filter):
    from tools.atsa_skill_replay import read_replay

    data = json.loads((directory / "manifest.json").read_bytes())
    if not parent_filter or data["general_replay_filter"]["content_sha256"] != parent_filter:
        raise ValueError("Replay filter differs from the training parent")
    train = [replay_example(row, tok) for row in read_replay(directory, "train")]
    validation = [replay_example(row, tok) for row in read_replay(directory, "eval")]
    if ({ex.source for ex in train} != set(SOURCES[1:])
            or {ex.source for ex in validation} != set(RETENTION)
            or len({ex.task_id for ex in train + validation}) != len(train) + len(validation)
            or len({ex.ids for ex in train + validation}) != len(train) + len(validation)):
        raise ValueError("Unexpected or overlapping replay splits")
    return train, validation


def choose_replay(records, quota, rng):
    """Select a shuffled prefix closest to quota, keeping complete episodes."""
    pool = list(records)
    rng.shuffle(pool)
    selected = []
    remaining = quota
    for ex in pool:
        if selected and abs(remaining - ex.targets) >= remaining:
            break
        selected.append(ex)
        remaining -= ex.targets
    if not selected or remaining > 0 and len(selected) == len(pool):
        raise ValueError("Insufficient replay targets for the requested epochs")
    return selected


def schedule(pairs, replay, *, arm, seed, epochs, per_step, overfit_steps, shares):
    rng = random.Random(seed)
    pairs = list(pairs)
    if arm == "overfit":
        rng.shuffle(pairs)
        first = pairs[0][0]
        second = next(direct for direct, _ in pairs if direct.targets != first.targets)
        return [[first, second] for _ in range(overfit_steps)], 0

    selected = [ex for ex in replay if ex.source == "math_tool"]
    per_epoch = sum(direct.targets for direct, _ in pairs)
    stream = []
    for _ in range(epochs):
        rng.shuffle(pairs)
        for direct, assisted in pairs:
            pos = len(stream)
            phase = 3 * pos // (epochs * len(pairs))
            use_rule = arm == "fade" and (phase == 0 or phase == 1 and pos % 2 == 0)
            stream.append(assisted if use_rule else direct)
    steps = [stream[i : i + per_step] for i in range(0, len(stream), per_step)]
    for source in RETENTION:
        quota = round(per_epoch * epochs * shares[source] / shares["practice"])
        selected.extend(choose_replay((r for r in replay if r.source == source), quota, rng))
    # Spread long replay episodes over updates in order of coefficient mass.
    counts = [sum(ex.targets for ex in step) for step in steps]
    totals = exposure(selected)
    scales = {source: per_epoch * epochs * shares[source] / (shares["practice"] * row["targets"])
              for source, row in totals.items()}
    rng.shuffle(selected)
    for ex in sorted(selected, key=lambda ex: -ex.targets * scales[ex.source]):
        index = min(range(len(steps)), key=counts.__getitem__)
        steps[index].append(ex)
        counts[index] += ex.targets * scales[ex.source]
    return steps, epochs


@dataclass(frozen=True)
class Packed:
    lengths: list[int]
    ids: torch.Tensor
    predictors: torch.Tensor
    labels: torch.Tensor
    tasks: list[str]
    spans: list[tuple[str, int]]


def pack(examples):
    ids, mask, offsets = [], [], [0]
    for ex in examples:
        if len(ex.ids) != len(ex.mask) or not ex.targets or ex.mask[0]:
            raise ValueError("Invalid episode mask or boundary")
        ids.extend(ex.ids)
        mask.extend(ex.mask)
        offsets.append(len(ids))
    tokens = torch.tensor(ids, dtype=torch.long)
    predictors, labels = _extract_episode_targets(tokens, torch.tensor(mask, dtype=torch.bool), offsets)
    if not labels.numel() or not torch.equal(labels, tokens[torch.tensor(mask, dtype=torch.bool)]):
        raise ValueError("Causal shift altered the supervised token sequence")
    spans = [(source, sum(ex.targets for ex in group))
             for source, group in groupby(examples, key=lambda ex: ex.source)]
    return Packed([len(ex.ids) for ex in examples], tokens, predictors, labels,
                  [ex.task_id for ex in examples], spans)


def microbatches(examples, limit):
    current, used = [], 0
    for ex in examples:
        if not len(ex.ids) <= ex.budget <= limit:
            raise ValueError("An intact episode exceeds the microbatch limit")
        if used + ex.budget > limit:
            yield pack(current)
            current, used = [], 0
        current.append(ex)
        used += ex.budget
    if current:
        yield pack(current)


def exposure(examples):
    grouped = {}
    for ex in examples:
        row = grouped.setdefault(ex.source, dict(episodes=0, targets=0, input_tokens=0, assisted=0))
        row["episodes"] += 1
        row["targets"] += ex.targets
        row["input_tokens"] += len(ex.ids)
        row["assisted"] += int(ex.assisted)
    return grouped


def prepare(args, tok):
    rows = practice.read_practice(args.practice_dir, "train")
    pairs = [encode_pair(row, tok) for row in rows]
    replay, validation = [], []
    if args.arm != "overfit":
        metadata = json.loads((args.checkpoint / "manifest.json").read_bytes())["metadata"]
        replay, validation = replay_data(
            args.replay_dir, tok, metadata["general_replay_filter"]["content_sha256"]
        )
    shares = {"practice": 1.0} if args.arm == "overfit" else loss_shares(args.shares)
    steps, epochs = schedule(pairs, replay, arm=args.arm, seed=args.seed, epochs=args.epochs,
                             per_step=args.per_step, overfit_steps=args.overfit_steps, shares=shares)
    batches = [list(microbatches(step, args.micro_tokens)) for step in steps]
    if args.arm == "overfit":
        validation = steps[0]
    heldout = {
        name: list(microbatches((ex for ex in validation if ex.source == name), args.micro_tokens))
        for name in sorted({ex.source for ex in validation})
    }
    # The paired hash is independent of prompt-only changes, but binds every label,
    # ordered microbatch, update and replay record to its position in the run.
    paired = [[dict(tasks=b.tasks, spans=b.spans, labels=_digest(b.labels.tolist())) for b in batch]
              for batch in batches]
    plan = [dict(step=i, batches=micro, exposure=exposure(step),
                 assisted=[ex.task_id for ex in step if ex.assisted])
            for i, (step, micro) in enumerate(zip(steps, paired, strict=True), 1)]
    inventory = exposure(ex for step in steps for ex in step)
    scales = {source: len(steps) * share / inventory[source]["targets"]
              for source, share in shares.items()}
    replay_hash = _digest([(ex.task_id, ex.ids, ex.mask) for ex in replay])
    report = dict(
        epochs=epochs, steps=len(steps), microbatches=sum(map(len, batches)),
        paired_sha256=_digest((paired, replay_hash, scales)), plan_sha256=_digest(plan),
        exposure=inventory, source_shares=shares, coefficient_per_target=scales,
        validation=exposure(validation),
        validation_sha256=_digest([(ex.task_id, ex.ids, ex.mask) for ex in validation]),
    )
    return batches, heldout, plan, report


def forward(engine, batch):
    weight = engine.core.embed_tokens.weight
    device = weight.device
    packed = build_packed_metadata(batch.lengths, device)
    sched = build_sweep2_schedule(packed, batch.predictors.to(device),
                                  target_mask_cpu=batch.predictors.numpy())
    hidden = engine.forward_packed(packed, sched, input_ids=batch.ids.to(device))
    return hidden[sched.loss_subindices], batch.labels.to(device), weight


@torch.no_grad()
def validate(engine, heldout):
    engine.eval()
    metrics = {}
    for source, batches in heldout.items():
        tokens, correct, nll = 0, 0, 0.0
        for batch in batches:
            loss, hits = sharded_tied_ce_loss(*forward(engine, batch), compute_accuracy=True)
            size = batch.labels.numel()
            nll += float(loss) * size
            tokens += size
            correct += hits
        if not math.isfinite(nll):
            raise FloatingPointError(f"Non-finite validation loss for {source}")
        metrics[source] = dict(targets=tokens, ce=nll / tokens, perplexity=math.exp(nll / tokens),
                               correct=correct, accuracy=correct / tokens)
    engine.train()
    return metrics


def backward_batch(engine, batch, scales, counts, nll):
    # The source spans partition the shifted labels, so every target crosses
    # the tied head once. All spans share the packed transformer forward.
    hidden, labels, weight = forward(engine, batch)
    start = 0
    terms = []
    for source, size in batch.spans:
        end = start + size
        loss, _ = sharded_tied_ce_loss(hidden[start:end], labels[start:end], weight,
                                       compute_accuracy=False)
        counts[source] += size
        nll[source] += float(loss.detach()) * size
        terms.append(loss * (size * scales[source]))
        start = end
    if start != labels.numel():
        raise ValueError("Unaccounted training labels")
    torch.stack(terms).sum().backward()


def train_step(engine, optimizer, batches, scales, expected):
    optimizer.zero_grad(set_to_none=True)
    counts, nll = Counter(), Counter()
    for batch in batches:
        backward_batch(engine, batch, scales, counts, nll)
    if counts != {name: row["targets"] for name, row in expected.items()}:
        raise ValueError("Shifted label counts differ from the planned exposure")
    sources = {name: dict(targets=count, ce=nll[name] / count,
                          coefficient=count * scales[name], weighted_ce=nll[name] * scales[name])
               for name, count in counts.items()}
    ce = sum(row["weighted_ce"] for row in sources.values())
    if not math.isfinite(ce):
        raise FloatingPointError("Non-finite training loss")
    norm = torch.nn.utils.clip_grad_norm_(engine.parameters(), 1.0, error_if_nonfinite=True)
    clip_scale = torch.clamp(1.0 / (norm + 1e-6), max=1.0)
    optimizer.step()
    engine.sweep2_moe.reset_step_stats()
    return ce, float(norm), float(clip_scale), sources


def summarize_training(entries, report):
    steps = len(entries)
    if steps != report["steps"]:
        raise ValueError("Incomplete optimizer schedule")
    # These are scalar multipliers of the pre-Adam objective. The gradient
    # direction and Adam's moments are not attributable from CE values alone.
    by_source = {}
    for source, expected in report["source_shares"].items():
        rows = [(entry, entry["sources"][source]) for entry in entries if source in entry["sources"]]
        targets = sum(row["targets"] for _, row in rows)
        fraction = sum(row["coefficient"] for _, row in rows) / steps
        if (targets != report["exposure"][source]["targets"]
                or not math.isclose(fraction, expected, rel_tol=1e-10)):
            raise ValueError(f"Loss weight or target count mismatch for {source}")
        by_source[source] = dict(
            steps=len(rows), targets=targets, coefficient_share=fraction,
            ce=sum(row["ce"] * row["targets"] for _, row in rows) / targets,
            weighted_ce=sum(row["weighted_ce"] for _, row in rows) / steps,
            lr_clip_mass=sum(e["lr_scale"] * e["clip_scale"] * r["coefficient"] for e, r in rows),
        )
    total = sum(row["lr_clip_mass"] for row in by_source.values())
    for row in by_source.values():
        row["lr_clip_share"] = row["lr_clip_mass"] / total
    mean = sum(entry["ce"] for entry in entries) / steps
    if not math.isclose(mean, sum(row["weighted_ce"] for row in by_source.values())):
        raise ValueError("Weighted CE totals differ from the optimizer log")
    return dict(by_source=by_source, mean_weighted_ce=mean,
                clipped_steps=sum(e["clip_scale"] < 1.0 for e in entries))


def export(engine, directory, args, identity, report):
    if checkpoint_identity(args.checkpoint) != identity:
        raise ValueError("Parent changed during training")
    count = _export_414_safetensors(
        engine, directory, step=report["steps"], bridge_parent=args.checkpoint,
        extra_meta=dict(skill_pilot=report["protocol_sha256"], parent=identity,
                        arm=args.arm, plan_sha256=report["plan_sha256"]),
    )
    if count != 414:
        raise ValueError("Incomplete export")
    frozen = {"engine." + k for k, p in engine.named_parameters() if not p.requires_grad}
    changed = []
    with (safe_open(args.checkpoint / "model.safetensors", framework="pt") as base,
          safe_open(directory / "model.safetensors", framework="pt") as result):
        if set(base.keys()) != set(result.keys()):
            raise ValueError("Unexpected export keys")
        for key in base.keys():
            old = base.get_tensor(key)
            new = result.get_tensor(key)
            if old.dtype != new.dtype or old.shape != new.shape or not torch.isfinite(new).all():
                raise ValueError(f"Invalid output tensor: {key}")
            if not torch.equal(old, new):
                if not key.startswith("engine.") or key in frozen:
                    raise ValueError(f"Frozen weight changed: {key}")
                changed.append(key)
    if not changed:
        raise ValueError("Training produced an unchanged checkpoint")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["model"]["sha256"] = _sha256(directory / "model.safetensors")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    result = checkpoint_identity(directory)
    result["name"] = args.output.name
    report.update(checkpoint=result, changed_tensors=len(changed), frozen_language=sorted(frozen))


def train(args, directory, identity, batches, heldout, plan, report):
    runtime.configure_torch(torch)
    torch.manual_seed(args.seed)
    device = torch.device(runtime.DEVICE)
    if device.type != "cuda":
        raise ValueError("Pilot training requires CUDA")
    engine, info = load_and_configure_rl_v3_engine(args.checkpoint, device=device)
    if (checkpoint_identity(args.checkpoint) != identity or info["language_tensors"] != 386
            or info["bridge_tensors_in_source"] != 28 or not info["has_moe"]):
        raise ValueError("Expected an unchanged RL v3 parent with its multimodal bridge")
    optimizer, stats = configure_rl_v3_optimizer(engine, **report["protocol"]["optimizer"])
    if optimizer.state or not optimizer.bf16_stochastic_round:
        raise ValueError("Expected a fresh AdamW8bit optimizer with stochastic rounding")
    base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    report.update(features=info, optimizer_parameters=stats, before=validate(engine, heldout))
    print("[before]", json.dumps(report["before"]), flush=True)
    start = time.monotonic()
    path = directory / "metrics.jsonl"
    entries = []
    with path.open("x", encoding="utf-8") as metrics:
        for i, (step, expected) in enumerate(zip(batches, plan, strict=True), 1):
            scale = cosine_warmup_lr_scale(i, len(batches), warmup_steps=report["protocol"]["warmup"])
            _set_optimizer_lr_scale(optimizer, base_lrs, scale)
            lrs = {group["group_name"]: float(group["lr"]) for group in optimizer.param_groups}
            ce, norm, clip_scale, sources = train_step(
                engine, optimizer, step, report["coefficient_per_target"], expected["exposure"]
            )
            if i == 1 and norm <= 0:
                raise RuntimeError("No first-step gradient")
            entry = dict(step=i, lr_scale=scale, group_lrs=lrs, ce=ce, grad_norm=norm,
                         clip_scale=clip_scale, sources=sources,
                         exposure=expected["exposure"], plan_step_sha256=_digest(expected),
                         seconds=time.monotonic() - start)
            entries.append(entry)
            metrics.write(json.dumps(entry, allow_nan=False) + "\n")
            metrics.flush()
            print(f"[pilot] {args.arm} {i}/{len(batches)} CE={ce:.5f} norm={norm:.4f}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    report["training"] = summarize_training(entries, report)
    report["optimizer_state_steps"] = dict(Counter(int(s["step"]) for s in optimizer.state.values()))
    if not report["optimizer_state_steps"].get(len(entries)):
        raise RuntimeError("No optimizer parameter was updated at every step")
    report.update(after=validate(engine, heldout), metrics_sha256=_sha256(path),
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    if args.arm == "overfit":
        first, last = report["before"]["practice"], report["after"]["practice"]
        report["overfit_passed"] = last["ce"] < first["ce"] and last["accuracy"] == 1.0
    else:
        export(engine, directory, args, identity, report)
    report["complete"] = True


def protocol(args, steps):
    data = {"practice": args.practice_dir}
    if args.arm != "overfit":
        data["replay"] = args.replay_dir
    return dict(
        schema="atsa-skill-pilot-v2", seed=args.seed, arm=args.arm,
        steps=steps, source_shares={"practice": 1.0} if args.arm == "overfit" else loss_shares(args.shares),
        bf16_stochastic_round=True, clip_norm=1.0,
        per_step=args.per_step, micro_tokens=args.micro_tokens,
        optimizer=dict(lr=args.lr, proc_lr=2 * args.lr, loop_mem_lr=3 * args.lr,
                       router_lr_scale=0.25, source_lr_scale=0.2, lexical_lr_scale=0.0,
                       weight_decay=0.01, use_8bit=True),
        warmup=max(1, round(0.05 * steps)), adaptive_eps=DEFAULT_ADAPTIVE_STOP_EPS, max_loops=4,
        trainer_sha256=_sha256(Path(__file__)), tokenizer_sha256=_sha256(runtime.DONOR_DIR / "tokenizer.json"),
        inputs={name: _sha256(path / "manifest.json") for name, path in data.items()},
    )


def run(args):
    if os.path.lexists(args.output):
        raise FileExistsError(f"Output path already exists: {args.output}")
    for path in (args.checkpoint, args.practice_dir, args.replay_dir, runtime.PARENTS_ROOT):
        if path and args.output.resolve().is_relative_to(path.resolve()):
            raise ValueError("Output must be outside the input and parent directories")
    identity = checkpoint_identity(args.checkpoint)
    if identity["model_sha256"] != args.parent_sha256:
        raise ValueError("Parent model differs from the frozen digest")
    tok = _math_tokenizer()
    batches, heldout, plan, report = prepare(args, tok)
    if args.expect_paired_sha256 and args.expect_paired_sha256 != report["paired_sha256"]:
        raise ValueError("Paired labels, replay or microbatch schedule changed")
    settings = protocol(args, len(batches))
    report.update(parent=identity, protocol=settings, protocol_sha256=_digest(settings),
                  complete=False, preflight=args.preflight)
    print("[plan]", json.dumps(report, sort_keys=True), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / args.output.name
        staging.mkdir()
        publish(staging / "plan.json", plan)
        if not args.preflight:
            train(args, staging, identity, batches, heldout, plan, report)
        publish(staging / "report.json", report)
        if os.path.lexists(args.output):
            raise FileExistsError(args.output)
        staging.rename(args.output)
    print("[result]", json.dumps(report, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--parent-sha256", required=True)
    parser.add_argument("--practice-dir", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("overfit", "direct", "fade"), required=True)
    parser.add_argument("--epochs", type=int, default=3, help="Passes over the practice set")
    parser.add_argument("--shares", nargs=len(SOURCES), metavar=tuple(s.upper() for s in SOURCES),
                        type=float, default=DEFAULT_PERCENTAGES,
                        help="Positive loss percentages totalling 100 (default: 60 10 15 10 2.5 2.5)")
    parser.add_argument("--expect-paired-sha256", help="Require the preflight or partner schedule digest")
    parser.add_argument("--per-step", type=int, default=128, help="Practice examples per optimizer step")
    parser.add_argument("--overfit-steps", type=int, default=24)
    parser.add_argument("--micro-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--preflight", action="store_true", help="Only build and verify the CPU schedule")
    args = parser.parse_args()
    if args.arm != "overfit" and not args.replay_dir:
        parser.error("--replay-dir is required for direct and fade")
    if not 0 < args.lr or not math.isfinite(args.lr) or args.epochs < 1 or args.overfit_steps < 1:
        parser.error("Invalid optimization settings")
    if args.per_step < 1 or not 1 <= args.micro_tokens <= runtime.DENSE_TOKEN_LIMIT:
        parser.error("Invalid batch sizes")
    run(args)


if __name__ == "__main__":
    main()

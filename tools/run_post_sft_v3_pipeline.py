# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Automated post-SFT v3 pipeline: Wait -> Verify & Export 414-tensor Parent -> Launch Stage 4 RL v3.

Never overwrites an existing `/data/turing-language-lab/omni-modal/parents/*` directory.
Redirects child logs directly to disk files to keep terminal stdout O(1).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from safetensors import safe_open
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import runtime_config as runtime

DEFAULT_SFT_RUN_DIR = runtime.SFT_V3_RUN_DIR
DEFAULT_PARENTS_ROOT = runtime.PARENTS_ROOT
DEFAULT_RL_OUT_DIR = runtime.RL_V3_OUT_DIR
DEFAULT_124M_DATA_DIR = runtime.FINEWEB_124M_DIR
DEFAULT_124M_OUT_DIR = runtime.PRETRAIN_124M_RUNS_DIR / "atsa_vark"
DEFAULT_PYTHON = Path(sys.executable)


def build_124m_vark_ablation_commands(
    *,
    python_bin: Path,
    data_dir: Path = DEFAULT_124M_DATA_DIR,
    out_dir: Path = DEFAULT_124M_OUT_DIR,
    total_tokens: int = 1_000_000_000,
) -> tuple[list[str], list[str]]:
    """Build exact matched 1.0B FineWeb-Edu 124M `atsa_vark` pretraining & evaluation commands."""
    train_cmd = [
        str(python_bin),
        "-B",
        "-u",
        str(ROOT / "tools/pretrain_124m_ablation.py"),
        "--arch",
        "atsa_vark",
        "--data-dir",
        str(data_dir),
        "--out-dir",
        str(out_dir),
        "--total-tokens",
        str(total_tokens),
        "--seq-len",
        "2048",
        "--micro-batch",
        "4",
        "--grad-accum",
        "32",
        "--max-lr",
        "6e-4",
        "--min-lr",
        "6e-5",
        "--warmup-ratio",
        "0.03",
        "--weight-decay",
        "0.1",
        "--grad-clip",
        "1.0",
        "--seed",
        "20261212",
        "--k-cycle",
        "1,4,4,4",
        "--early-stop-eps",
        "0.025",
        "--log-every",
        "25",
        "--val-every",
        "380",
        "--val-batches",
        "32",
        "--save-every",
        "1000",
        "--bf16-params",
        "--resume",
    ]
    eval_cmd = [
        str(python_bin),
        "-B",
        "-u",
        str(ROOT / "tools/eval_124m_ablation.py"),
        "--checkpoint",
        str(out_dir / "final"),
        "--val-shard",
        str(data_dir / "val_000.bin"),
        "--output-json",
        str(out_dir / "eval_report.json"),
        "--limit",
        "500",
    ]
    return train_cmd, eval_cmd


def verify_checkpoint_safetensors(ckpt_dir: Path, *, expected_tensors: int = 414) -> dict[str, Any]:
    """Validate safetensors inventory, 28 multimodal bridge tensors, and absence of NaN/Inf."""
    st_path = ckpt_dir / "model.safetensors"
    mf_path = ckpt_dir / "manifest.json"
    if not st_path.is_file():
        raise FileNotFoundError(f"missing model.safetensors: {st_path}")
    if not mf_path.is_file():
        raise FileNotFoundError(f"missing manifest.json: {mf_path}")

    bridge_cnt = 0
    loop_spec_cnt = 0
    total_cnt = 0
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        total_cnt = len(keys)
        for k in keys:
            if k.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")):
                bridge_cnt += 1
            if "loop_query_embed" in k or "loop_router_bias" in k or "loop_refine_" in k:
                loop_spec_cnt += 1
            t = f.get_tensor(k)
            if not torch.isfinite(t).all():
                raise ValueError(f"non-finite values detected in tensor {k!r} of {st_path}")

    if expected_tensors > 0 and total_cnt != expected_tensors:
        raise ValueError(f"expected {expected_tensors} tensors in {st_path}, found {total_cnt}")
    if bridge_cnt != 28:
        raise ValueError(f"expected 28 multimodal bridge tensors in {st_path}, found {bridge_cnt}")
    if loop_spec_cnt < 8:
        raise ValueError(f"expected >=8 loop-refinement/specialization tensors, found {loop_spec_cnt}")

    return {
        "total_tensors": total_cnt,
        "bridge_tensors": bridge_cnt,
        "loop_spec_tensors": loop_spec_cnt,
        "size_bytes": st_path.stat().st_size,
    }


def export_immutable_parent(
    src_ckpt: Path,
    parent_dir: Path,
    *,
    symlink_path: Path | None = None,
    expected_tensors: int = 414,
) -> dict[str, Any]:
    """Export verified `src_ckpt` to a new named parent directory without overwriting existing parents."""
    info = verify_checkpoint_safetensors(src_ckpt, expected_tensors=expected_tensors)
    if parent_dir.exists():
        if (parent_dir / "model.safetensors").is_file():
            existing = verify_checkpoint_safetensors(parent_dir, expected_tensors=expected_tensors)
            print(f"[export] parent already exists and verified: {parent_dir} ({existing})", flush=True)
            return existing
        raise FileExistsError(f"refusing to overwrite non-empty parent directory: {parent_dir}")

    tmp_dir = parent_dir.parent / f".{parent_dir.name}.tmp.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copy2(src_ckpt / "model.safetensors", tmp_dir / "model.safetensors")
        shutil.copy2(src_ckpt / "manifest.json", tmp_dir / "manifest.json")
        os.replace(tmp_dir, parent_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    if symlink_path is not None:
        symlink_path.parent.mkdir(parents=True, exist_ok=True)
        if symlink_path.is_symlink() or symlink_path.exists():
            symlink_path.unlink()
        symlink_path.symlink_to(parent_dir)

    print(f"[export] created immutable parent {parent_dir} ({info})", flush=True)
    return info


def build_stage4_rl_v3_command(
    *,
    python_bin: Path,
    init_parent: Path,
    rl_out_dir: Path,
    pareto_export_dir: Path,
    loss_mode: str = "sapo",
    max_steps: int = 10000,
    group_size: int = 6,
    max_turns: int = runtime.RL_MAX_TURNS,
    max_turn_tokens: int = runtime.RL_MAX_TURN_TOKENS,
    direct_answer_prob: float = 0.5,
    time_limit_hours: float | None = None,
    max_episode_tokens: int = runtime.RL_MAX_EPISODE_TOKENS,
    max_long_episode_tokens: int = 49152,
    long_turn_tokens: int = 2560,
    policy_reference_tokens: int = 640,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    ahpo_neg_scale_min: float = 1.0,
    max_pack_tokens: int = runtime.RL_MAX_PACK_TOKENS,
    pass2_loops: str = "adaptive",
    early_stop_eps: float = 0.025,
    bptt_loops: int = 4,
    save_every: int = 250,
    seed: int = 20261220,
) -> list[str]:
    return [
        str(python_bin),
        str(ROOT / "stages/stage4_rl/train_unified_rl.py"),
        "--init-checkpoint",
        str(init_parent),
        "--omni-bridge-parent",
        str(init_parent),
        "--out-dir",
        str(rl_out_dir),
        "--export-pareto-dir",
        str(pareto_export_dir),
        "--sampler",
        "stratified",
        "--loss-mode",
        str(loss_mode),
        "--sapo-tau-pos",
        "1.0",
        "--sapo-tau-neg",
        "1.05",
        "--tis-cap",
        "2.0",
        "--mis-threshold",
        "0.5",
        "--ahpo-neg-scale-min",
        str(ahpo_neg_scale_min),
        "--router-lr-scale",
        "0.25",
        "--max-pack-tokens",
        str(max_pack_tokens),
        "--pass2-loops",
        pass2_loops,
        "--adaptive-max-loops",
        "4",
        "--early-stop-eps",
        str(early_stop_eps),
        "--bptt-loops",
        str(bptt_loops),
        "--tasks-per-step",
        "4",
        "--group-size",
        str(group_size),
        "--ppo-epochs",
        "2",
        "--max-turns",
        str(max_turns),
        "--max-turn-tokens",
        str(max_turn_tokens),
        "--direct-answer-prob",
        str(direct_answer_prob),
        "--max-episode-tokens",
        str(max_episode_tokens),
        "--max-long-episode-tokens",
        str(max_long_episode_tokens),
        "--long-turn-tokens",
        str(long_turn_tokens),
        "--policy-reference-tokens",
        str(policy_reference_tokens),
        "--temperature",
        str(temperature),
        "--top-p",
        str(top_p),
        "--top-k",
        str(top_k),
        "--turn-credit-beta",
        "0.0",
        "--partial-test-scale",
        "0.0",
        "--loop-efficiency-bonus",
        "0.0",
        "--kl-beta",
        "0.02",
        "--kl-target",
        "0.04",
        "--sft-replay-weight",
        "0.10",
        "--cpt-replay-weight",
        "0.05",
        "--max-resample-attempts",
        "2",
        "--warmup-steps",
        "50",
        "--min-lr-ratio",
        "0.25",
        "--keep-last-checkpoints",
        "4",
        "--max-steps",
        str(max_steps),
        *(["--time-limit-hours", str(time_limit_hours)] if time_limit_hours is not None else []),
        "--save-every",
        str(save_every),
        "--seed",
        str(seed),
    ]


def wait_for_sft_completion(
    ckpt_dir: Path,
    *,
    service_name: str | None = "atsa-sft-v3-256k-final.service",
    poll_seconds: float = 60.0,
) -> None:
    """Wait until `service_name` exits cleanly and `ckpt_dir/model.safetensors` is present."""
    while True:
        ready_files = (ckpt_dir / "model.safetensors").is_file() and (ckpt_dir / "manifest.json").is_file()
        svc_active = False
        if service_name:
            res = subprocess.run(
                ["systemctl", "--user", "is-active", service_name],
                capture_output=True,
                text=True,
                check=False,
            )
            svc_active = res.stdout.strip() in ("active", "activating")
        if ready_files and not svc_active:
            print(f"[wait] SFT checkpoint ready and service stopped: {ckpt_dir}", flush=True)
            return
        print(
            f"[wait] waiting for {ckpt_dir.name} (files={ready_files}, svc_active={svc_active})...",
            flush=True,
        )
        time.sleep(max(1.0, poll_seconds))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SFT v3 9000 parent and launch Stage 4 RL v3.")
    parser.add_argument("--sft-ckpt", type=Path, default=DEFAULT_SFT_RUN_DIR / "step-009000")
    parser.add_argument("--wait-service", type=str, default="atsa-sft-v3-256k-final.service")
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--parent-name", type=str, default="sft-v3-vark-9000")
    parser.add_argument("--rl-out-dir", type=Path, default=DEFAULT_RL_OUT_DIR)
    parser.add_argument("--pareto-parent-name", type=str, default="stage4-rl-v3-pareto")
    parser.add_argument("--rl-max-steps", type=int, default=10000)
    parser.add_argument("--rl-time-limit-hours", type=float, default=None)
    parser.add_argument("--rl-max-turn-tokens", type=int, default=runtime.RL_MAX_TURN_TOKENS)
    parser.add_argument("--rl-direct-answer-prob", type=float, default=0.5)
    parser.add_argument("--rl-temperature", type=float, default=1.0)
    parser.add_argument("--rl-top-p", type=float, default=1.0)
    parser.add_argument("--rl-top-k", type=int, default=0)
    parser.add_argument("--rl-ahpo-neg-scale-min", type=float, default=1.0)
    parser.add_argument("--rl-max-long-episode-tokens", type=int, default=49152)
    parser.add_argument("--rl-long-turn-tokens", type=int, default=2560)
    parser.add_argument("--rl-policy-reference-tokens", type=int, default=640)
    parser.add_argument(
        "--skip-124m-vark",
        action="store_true",
        help="Skip the pre-RL controlled 124M `atsa_vark` Adaptive-K ablation (default: run before RL).",
    )
    parser.add_argument("--python-bin", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    parent_dir = DEFAULT_PARENTS_ROOT / args.parent_name
    pareto_dir = DEFAULT_PARENTS_ROOT / args.pareto_parent_name
    symlink_path = ROOT / "models" / f"omni-{args.parent_name}"

    train_124m_cmd, eval_124m_cmd = build_124m_vark_ablation_commands(python_bin=args.python_bin)
    cmd = build_stage4_rl_v3_command(
        python_bin=args.python_bin,
        init_parent=parent_dir,
        rl_out_dir=args.rl_out_dir,
        pareto_export_dir=pareto_dir,
        max_steps=args.rl_max_steps,
        time_limit_hours=args.rl_time_limit_hours,
        max_turn_tokens=args.rl_max_turn_tokens,
        direct_answer_prob=args.rl_direct_answer_prob,
        temperature=args.rl_temperature,
        top_p=args.rl_top_p,
        top_k=args.rl_top_k,
        ahpo_neg_scale_min=args.rl_ahpo_neg_scale_min,
        max_long_episode_tokens=args.rl_max_long_episode_tokens,
        long_turn_tokens=args.rl_long_turn_tokens,
        policy_reference_tokens=args.rl_policy_reference_tokens,
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "sft_ckpt": str(args.sft_ckpt),
                    "parent_dir": str(parent_dir),
                    "symlink_path": str(symlink_path),
                    "run_124m_vark_before_rl": not args.skip_124m_vark,
                    "ablation_124m_train_cmd": train_124m_cmd,
                    "ablation_124m_eval_cmd": eval_124m_cmd,
                    "rl_cmd": cmd,
                },
                indent=2,
            )
        )
        return

    if not args.no_wait:
        wait_for_sft_completion(
            args.sft_ckpt,
            service_name=(args.wait_service or None),
            poll_seconds=args.poll_seconds,
        )

    export_immutable_parent(args.sft_ckpt, parent_dir, symlink_path=symlink_path)

    env = dict(os.environ)
    env["ATSA_EXTENDED_TRITON"] = "1"
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONUNBUFFERED"] = "1"

    if not args.skip_124m_vark:
        DEFAULT_124M_OUT_DIR.mkdir(parents=True, exist_ok=True)
        ablation_log = DEFAULT_124M_OUT_DIR / "train_and_eval.log"
        if not (DEFAULT_124M_OUT_DIR / "final" / "model.safetensors").is_file():
            print(f"[124M] running controlled 1.0B `atsa_vark` pretraining -> {ablation_log}", flush=True)
            with ablation_log.open("a", encoding="utf-8") as af:
                rc = subprocess.call(train_124m_cmd, cwd=str(ROOT), env=env, stdout=af, stderr=subprocess.STDOUT)
            if rc != 0:
                raise SystemExit(rc)
        if not (DEFAULT_124M_OUT_DIR / "eval_report.json").is_file():
            print(f"[124M] evaluating `atsa_vark` (multi-K + Adaptive-K + benchmarks) -> {ablation_log}", flush=True)
            with ablation_log.open("a", encoding="utf-8") as af:
                rc = subprocess.call(eval_124m_cmd, cwd=str(ROOT), env=env, stdout=af, stderr=subprocess.STDOUT)
            if rc != 0:
                raise SystemExit(rc)

    args.rl_out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.rl_out_dir / "train_rl_v3.log"
    print(f"[launch] starting Stage 4 RL v3 -> {log_path}", flush=True)
    with log_path.open("a", encoding="utf-8") as lf:
        rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()

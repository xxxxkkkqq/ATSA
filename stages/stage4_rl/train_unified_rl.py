# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unified Pure-Text Variable-K RL Trainer (DAPO / Dr.GRPO + RLOO + Native ChatML Sandbox).

Unifies single-turn direct reasoning and multi-turn Python-sandbox agentic reasoning in ONE
clean, pure-text trainer over `master-corpus-v1/rl/` (RL v3):
  - Pure `OmniLanguageEngine` (zero frozen ViT/Whisper overhead -> >2 GiB VRAM saved)
  - Native Variable-K Pass-2 (`--pass2-loops 1,2,4` + `--bptt-loops 2`) so RL directly
    tests and rewards deeper latent loops on verifiable reasoning tasks
  - Standard ChatML `<tool_call>` Linux `/dev/shm` Python sandbox (`AsyncMicroSandboxPool`)
    matching SFT v3 (zero fake Windows PowerShell / zero fake SERP theater)
  - Unbiased RLOO (no std-div length bias) + Asymmetric Clip-Higher (`0.20 / 0.28`)
  - Zero per-step PCIe WARP weight swap; anti-forgetting via pure Late-2026 GPT/Claude
    SFT v3 (`SFTv3ReplayStream`, strict assistant-only loss masking) + optional CPT replay
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from safetensors.torch import load_file, save_file
import torch
from torchao.optim import AdamW8bit
from transformers import AutoTokenizer

from src.agentic_rl import AsyncMicroSandboxPool
from src.core.blocks import build_packed_metadata
from src.core.ce_loss import build_sweep2_schedule, sharded_tied_ce_loss
from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.omni_core import OmniLanguageEngine
from src.omni_optimizer import bind_adamw8bit
from src.omni_source_decode import SourceDecodeCache
from src.omni_sweep_decode import SweepDecodeCache
from src.rlvr_core import (
    compute_rloo_advantages,
    sharded_rloo_kl_loss,
    sharded_selected_logprobs,
)
from src.rlvr_verifiers import has_explicit_cot_leak, score_verifiable_task
from stages.stage2_omni_sft.train_frontier_cpt_var_k import (
    SFTv3ReplayStream,
    ShardTokenStream,
    build_eos_isolated_pt_batch,
)

DEFAULT_RL_DIR = Path("/data/turing-language-lab/omni-modal/master-corpus-v1/rl")
DEFAULT_SFT_V3_DIR = Path("/data/turing-language-lab/omni-modal/master-corpus-v1/sft")
DEFAULT_CPT_DIR = Path("/data/turing-language-lab/omni-modal/master-corpus-v1/pt_cpt_core_fp")
DEFAULT_TOKENIZER_DIR = Path("/home/xkq/桌面/ATSA/models/qwen3.5-0.8b-base")
DEFAULT_OUT_DIR = Path("/data/turing-language-lab/omni-modal/stage4-unified-rl-v3")

TIER_FILES = {
    1: "rl_tier1_competition_entry.jsonl",
    2: "rl_tier2_hard_olympiad_grad.jsonl",
    3: "rl_tier3_hle_phd_frontier.jsonl",
    4: "rl_tier4_research_frontier_2026.jsonl",
}

UNIFIED_SYSTEM_PROMPT = (
    "You are an autonomous mathematical, formal-proof, and software reasoning engine.\n"
    "You may answer directly when confident, OR call the Python sandbox to compute, verify, or test code:\n"
    '<tool_call>\n{"name": "run_python", "arguments": {"code": "<python code>"}}\n</tool_call>\n'
    "When finished, output your final answer clearly without calling any further tool."
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL | re.IGNORECASE)


def parse_python_tool_call(text: str) -> str | None:
    """Extract Python code if the assistant emitted a standard ChatML `<tool_call>` for `run_python`."""
    m = _TOOL_CALL_RE.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1), strict=False)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    name = str(obj.get("name") or obj.get("tool") or "").strip().lower()
    if name not in ("run_python", "python", "execute_python", "bash_python"):
        return None
    args = obj.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args, strict=False)
        except ValueError:
            args = {"code": args}
    if not isinstance(args, dict):
        args = obj
    code = str(args.get("code") or args.get("script") or args.get("python") or "").strip()
    return code if code else None


class TieredRLTaskSampler:
    """Lightweight O(1)-state tier-aware coverage sampler over `master-corpus-v1/rl/`."""

    def __init__(
        self,
        rl_dir: Path,
        tiers: tuple[int, ...] = (1, 2, 3, 4),
        exclude_verifiers: frozenset[str] = frozenset({"docker_swe_test"}),
        seed: int = 20261215,
    ) -> None:
        self.rl_dir = Path(rl_dir)
        self.seed = int(seed)
        self.epoch = 0
        self.cursor = 0
        self.tasks: list[dict[str, Any]] = []
        for t in tiers:
            fname = TIER_FILES.get(int(t))
            if not fname:
                continue
            p = self.rl_dir / fname
            if not p.is_file():
                continue
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    vt = str(rec.get("verifier_type") or rec.get("verifier") or "math").lower()
                    if vt in exclude_verifiers:
                        continue
                    self.tasks.append(rec)
        if not self.tasks:
            raise FileNotFoundError(f"No RL tasks loaded from {self.rl_dir} for tiers={tiers}")
        self._order = list(range(len(self.tasks)))
        self._shuffle_epoch(0)

    def _shuffle_epoch(self, epoch: int) -> None:
        rng = random.Random(self.seed + epoch * 7919)
        self._order = list(range(len(self.tasks)))
        rng.shuffle(self._order)

    def next_task(self) -> dict[str, Any]:
        if self.cursor >= len(self._order):
            self.epoch += 1
            self.cursor = 0
            self._shuffle_epoch(self.epoch)
        idx = self._order[self.cursor]
        self.cursor += 1
        return self.tasks[idx]

    def state_dict(self) -> dict[str, int]:
        return {"seed": self.seed, "epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.seed = int(state["seed"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self._shuffle_epoch(self.epoch)


def build_chatml_prompt_ids(tok: Any, prompt_text: str) -> list[int]:
    rendered = (
        f"<|im_start|>system\n{UNIFIED_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return list(tok.encode(rendered, add_special_tokens=False))


@torch.no_grad()
def _generate_turn_tokens(
    engine: OmniLanguageEngine,
    prefix_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eos_ids: frozenset[int],
    dev: torch.device,
) -> list[int]:
    """O(T) KV/GDN-cached autoregressive generation through `OmniLanguageEngine` at current `sweep2_num_loops`."""
    if max_new_tokens <= 0 or not prefix_ids:
        return []
    src_cache = SourceDecodeCache(engine, fused_norms=True)
    swp_cache = SweepDecodeCache(
        engine, max_new_tokens=max_new_tokens, fused_norms=True, packed_kv_projection=True
    )
    ev = src_cache.prefill([prefix_ids])
    last_h = swp_cache.prefill(ev, [len(prefix_ids)])[0].float()

    weight_t = engine.core.embed_tokens.weight.float().T
    generated: list[int] = []
    for _ in range(max_new_tokens):
        logits = torch.matmul(last_h, weight_t)
        if temperature <= 0.0:
            nxt = int(logits.argmax(dim=-1).item())
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            if 0.0 < top_p < 1.0:
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cdf = torch.cumsum(sorted_p, dim=-1)
                keep = cdf <= top_p
                keep[0] = True
                filtered = sorted_p * keep
                filtered = filtered / filtered.sum().clamp_min(1e-12)
                nxt = int(sorted_idx[torch.multinomial(filtered, 1)].item())
            else:
                nxt = int(torch.multinomial(probs, 1).item())
        generated.append(nxt)
        if nxt in eos_ids:
            break
        nxt_t = torch.tensor([nxt], device=dev, dtype=torch.long)
        ev_step = src_cache.step(nxt_t)
        last_h = swp_cache.step(ev_step)[0].float()
    return generated


def rollout_unified_episode(
    engine: OmniLanguageEngine,
    tok: Any,
    task: dict[str, Any],
    sandbox: AsyncMicroSandboxPool,
    *,
    max_turns: int,
    max_turn_tokens: int,
    temperature: float,
    top_p: float,
    eos_ids: frozenset[int],
    dev: torch.device,
) -> dict[str, Any]:
    """Run one unified episode: direct answer (1 turn) or multi-turn Python sandbox up to `max_turns`."""
    seq_ids = build_chatml_prompt_ids(tok, str(task.get("prompt") or ""))
    sup_mask = [False] * len(seq_ids)
    all_assistant_ids: list[int] = []
    final_text = ""
    turns_used = 0

    for _ in range(max(1, max_turns)):
        turns_used += 1
        gen_ids = _generate_turn_tokens(
            engine,
            seq_ids,
            max_new_tokens=max_turn_tokens,
            temperature=temperature,
            top_p=top_p,
            eos_ids=eos_ids,
            dev=dev,
        )
        seq_ids.extend(gen_ids)
        sup_mask.extend([True] * len(gen_ids))
        all_assistant_ids.extend(gen_ids)
        turn_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        final_text = turn_text

        if has_explicit_cot_leak(turn_text, gen_ids):
            break
        code = parse_python_tool_call(turn_text) if turns_used < max_turns else None
        if code is None:
            break
        obs = sandbox.execute_batch([code])[0]
        tool_block = f"\n<|im_start|>tool\n{obs[:4000]}<|im_end|>\n<|im_start|>assistant\n"
        tool_ids = list(tok.encode(tool_block, add_special_tokens=False))
        seq_ids.extend(tool_ids)
        sup_mask.extend([False] * len(tool_ids))

    reward = float(score_verifiable_task(task, final_text, all_assistant_ids))
    return {
        "input_ids": seq_ids,
        "target_mask": sup_mask,
        "reward": reward,
        "turns": turns_used,
    }


def _policy_loss_for_group(
    engine: OmniLanguageEngine,
    episodes: list[dict[str, Any]],
    advantages: list[float],
    *,
    clip_low: float,
    clip_high: float,
    dev: torch.device,
) -> tuple[torch.Tensor, float]:
    """Packed DAPO-style asymmetric clip-higher RLOO policy gradient over sharded vocabulary."""
    inp_parts: list[torch.Tensor] = []
    tgt_parts: list[torch.Tensor] = []
    pm_parts: list[torch.Tensor] = []
    adv_parts: list[torch.Tensor] = []
    lengths: list[int] = []
    for ep, adv in zip(episodes, advantages):
        if abs(adv) < 1e-8:
            continue
        ids = torch.tensor(ep["input_ids"], device=dev, dtype=torch.long)
        mask = torch.tensor(ep["target_mask"], device=dev, dtype=torch.bool)
        if ids.numel() < 2 or not bool(mask[1:].any().item()):
            continue
        pm = mask[1:]
        n_sup = int(pm.sum().item())
        inp_parts.append(ids[:-1])
        tgt_parts.append(ids[1:])
        pm_parts.append(pm)
        adv_parts.append(torch.full((n_sup,), float(adv), device=dev, dtype=torch.float32))
        lengths.append(int(ids.numel() - 1))

    if not inp_parts:
        return torch.zeros((), device=dev, dtype=torch.float32), 0.0

    inp = torch.cat(inp_parts, dim=0)
    tgt = torch.cat(tgt_parts, dim=0)
    pred_mask = torch.cat(pm_parts, dim=0)
    token_advs = torch.cat(adv_parts, dim=0)
    packed = build_packed_metadata(lengths, dev)
    schedule = build_sweep2_schedule(packed, pred_mask)
    engine.configure_long_context_chunking(inp.numel() > 16384)
    h = engine.forward_packed(packed, schedule, input_ids=inp)
    sup_h = h[schedule.loss_subindices]
    sup_tgt = tgt[pred_mask]
    weight = engine.core.embed_tokens.weight
    old_lp = sharded_selected_logprobs(sup_h.detach(), sup_tgt, weight)
    pg_loss, _ = sharded_rloo_kl_loss(
        sup_h,
        sup_tgt,
        weight,
        old_lp,
        old_lp,
        token_advs,
        eps_low=clip_low,
        eps_high=clip_high,
        kl_beta=0.0,
    )
    return pg_loss, float(sup_tgt.numel())


def _save_rl_checkpoint(
    engine: OmniLanguageEngine,
    sampler: TieredRLTaskSampler,
    out_dir: Path,
    step: int,
    bridge_parent: Path | None = None,
) -> None:
    ckpt_dir = out_dir / f"step-{step:06d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        f"engine.{k}": v.detach().cpu().contiguous()
        for k, v in engine.named_parameters()
    }
    preserved_bridge = 0
    if bridge_parent is not None and (bridge_parent / "model.safetensors").is_file():
        for bk, bv in load_file(str(bridge_parent / "model.safetensors")).items():
            if bk.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2.")) and bk not in tensors:
                tensors[bk] = bv.contiguous()
                preserved_bridge += 1
    tmp_model = ckpt_dir / "model.safetensors.tmp"
    save_file(tensors, str(tmp_model))
    os.replace(tmp_model, ckpt_dir / "model.safetensors")
    manifest = {
        "schema": CHECKPOINT_SCHEMA,
        "step": step,
        "model": {
            "file": "model.safetensors",
            "tensors": {
                k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                for k, v in tensors.items()
            },
            "preserved_multimodal_bridge_tensors": preserved_bridge,
        },
    }
    tmp_manifest = ckpt_dir / "manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, ckpt_dir / "manifest.json")
    (ckpt_dir / "sampler_state.json").write_text(
        json.dumps(sampler.state_dict(), indent=2), encoding="utf-8"
    )
    print(f"[save] {ckpt_dir} ({len(tensors)} tensors, schema={CHECKPOINT_SCHEMA})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Pure-Text Variable-K RL Trainer (RL v3).")
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--omni-bridge-parent",
        type=Path,
        default=Path("/data/turing-language-lab/omni-modal/parents/stage4b-agentic-v2-cov"),
    )
    parser.add_argument("--rl-dir", type=Path, default=DEFAULT_RL_DIR)
    parser.add_argument("--tiers", type=str, default="1,2,3,4")
    parser.add_argument("--sft-v3-dir", type=Path, default=DEFAULT_SFT_V3_DIR)
    parser.add_argument("--sft-replay-weight", type=float, default=0.10)
    parser.add_argument("--cpt-dir", type=Path, default=DEFAULT_CPT_DIR)
    parser.add_argument("--cpt-replay-weight", type=float, default=0.05)
    parser.add_argument("--eos-id", type=int, default=248044)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--pass2-loops", type=str, default="1,2,4")
    parser.add_argument("--bptt-loops", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-turn-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=1.5e-6)
    parser.add_argument("--proc-lr", type=float, default=3.0e-6)
    parser.add_argument("--mem-lr", type=float, default=1.5e-5)
    parser.add_argument("--clip-low", type=float, default=0.20)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()

    dev = torch.device("cuda:0")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=True, local_files_only=True)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = frozenset({int(x) for x in (tok.eos_token_id, im_end_id) if x is not None and int(x) >= 0})

    engine = OmniLanguageEngine(gradient_checkpointing=True, long_context_chunking=False).to(
        device=dev, dtype=torch.bfloat16
    )
    engine.memory.enable_rms_gate(init_gain=0.05)
    engine.core.controller.enable_loop_step_conditioning(max_loops=8, init_anchor_alpha=0.25)
    engine.memory.to(device=dev)
    engine.sweep2_bptt_loops = args.bptt_loops

    raw_state = load_file(str(args.init_checkpoint / "model.safetensors"))
    if any("sweep2_moe" in k for k in raw_state):
        engine.attach_sweep2_moe(num_experts=24, top_k=4, expert_dim=256)
        engine.sweep2_moe.to(device=dev, dtype=torch.bfloat16)
    lang_state = {
        (k[len("engine.") :] if k.startswith("engine.") else k): v
        for k, v in raw_state.items()
        if not k.startswith(("vision.", "audio.", "reader_sweep1.", "reader_sweep2."))
    }
    engine.load_state_dict(lang_state, strict=False)
    for pname in ("slot_code", "gate_weight", "gate_bias", "read_gate_weight", "read_gate_bias", "mem_gain"):
        p_obj = getattr(engine.memory, pname, None)
        if isinstance(p_obj, torch.nn.Parameter):
            p_obj.data = p_obj.data.to(device=dev, dtype=torch.float32)
    for pname in ("loop_step_embed", "loop_anchor_logit"):
        p_obj = getattr(engine.core.controller, pname, None)
        if isinstance(p_obj, torch.nn.Parameter):
            p_obj.data = p_obj.data.to(device=dev, dtype=torch.float32)

    mem_params, proc_params, base_params = [], [], []
    for name, p in engine.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("memory.") or "controller" in name or "norm" in name or "router" in name:
            mem_params.append(p)
        elif "procedure" in name or "sweep2_moe" in name:
            proc_params.append(p)
        else:
            base_params.append(p)
    optimizer = bind_adamw8bit(
        AdamW8bit(
            [
                {"params": mem_params, "lr": args.mem_lr, "weight_decay": 0.0},
                {"params": proc_params, "lr": args.proc_lr, "weight_decay": 0.01},
                {"params": base_params, "lr": args.lr, "weight_decay": 0.01},
            ]
        )
    )
    tiers = tuple(int(x.strip()) for x in args.tiers.split(",") if x.strip())
    k_choices = tuple(int(x.strip()) for x in args.pass2_loops.split(",") if x.strip())
    sampler = TieredRLTaskSampler(args.rl_dir, tiers=tiers, seed=args.seed)
    sft_replay = (
        SFTv3ReplayStream(args.sft_v3_dir, args.tokenizer_dir, seq_len=4096, seed=args.seed)
        if args.sft_replay_weight > 0.0 and args.sft_v3_dir.is_dir()
        else None
    )
    cpt_replay = (
        ShardTokenStream(args.cpt_dir, split="train", seq_len=4096)
        if args.cpt_replay_weight > 0.0 and (args.cpt_dir / "manifest.json").is_file()
        else None
    )
    sandbox = AsyncMicroSandboxPool(max_workers=2)
    t0 = time.time()

    try:
        for step in range(1, args.max_steps + 1):
            k_step = rng.choice(k_choices)
            engine.sweep2_num_loops = k_step
            task = sampler.next_task()

            engine.eval()
            group = [
                rollout_unified_episode(
                    engine,
                    tok,
                    task,
                    sandbox,
                    max_turns=args.max_turns,
                    max_turn_tokens=args.max_turn_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    eos_ids=eos_ids,
                    dev=dev,
                )
                for _ in range(args.group_size)
            ]
            rewards = [ep["reward"] for ep in group]
            advs_t, has_signal = compute_rloo_advantages(rewards)
            advs = [float(x) for x in advs_t.tolist()]

            if has_signal:
                engine.train()
                optimizer.zero_grad(set_to_none=True)
                pg_loss, n_toks = _policy_loss_for_group(
                    engine, group, advs, clip_low=args.clip_low, clip_high=args.clip_high, dev=dev
                )
                if n_toks > 0:
                    pg_loss.backward()

                rep_loss_val = 0.0
                if sft_replay is not None and args.sft_replay_weight > 0.0:
                    inp_r, packed_r, sched_r, tgt_r = sft_replay.next_batch(dev)
                    if tgt_r.numel() > 0:
                        engine.configure_long_context_chunking(inp_r.numel() > 16384)
                        h_r = engine.forward_packed(packed_r, sched_r, input_ids=inp_r)
                        rloss, _ = sharded_tied_ce_loss(
                            h_r[sched_r.loss_subindices], tgt_r, engine.core.embed_tokens.weight
                        )
                        (rloss * args.sft_replay_weight).backward()
                        rep_loss_val += float(rloss.item())
                if cpt_replay is not None and args.cpt_replay_weight > 0.0:
                    arr = cpt_replay.next_chunk()
                    arr_t = torch.from_numpy(arr).to(device=dev, dtype=torch.long)
                    inp_c, tgt_c = arr_t[:-1], arr_t[1:]
                    packed_c, pm_c = build_eos_isolated_pt_batch(inp_c, args.eos_id, dev)
                    if bool(pm_c.any()):
                        engine.configure_long_context_chunking(inp_c.numel() > 16384)
                        sched_c = build_sweep2_schedule(packed_c, pm_c)
                        h_c = engine.forward_packed(packed_c, sched_c, input_ids=inp_c)
                        closs, _ = sharded_tied_ce_loss(
                            h_c[sched_c.loss_subindices], tgt_c[pm_c], engine.core.embed_tokens.weight
                        )
                        (closs * args.cpt_replay_weight).backward()
                        rep_loss_val += float(closs.item())

                torch.nn.utils.clip_grad_norm_(engine.parameters(), 1.0)
                optimizer.step()
                if engine.sweep2_moe is not None:
                    engine.sweep2_moe.update_load_balance_biases()

                if step % 10 == 0 or step == 1:
                    mean_r = sum(rewards) / len(rewards)
                    mean_t = sum(ep["turns"] for ep in group) / len(group)
                    print(
                        f"step={step}/{args.max_steps} K={k_step} mean_r={mean_r:.3f} "
                        f"turns={mean_t:.2f} pg_loss={float(pg_loss.item()):.4f} "
                        f"rep_loss={rep_loss_val:.4f} elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )

            if step % args.save_every == 0 or step == args.max_steps:
                _save_rl_checkpoint(
                    engine, sampler, args.out_dir, step, bridge_parent=args.omni_bridge_parent
                )
    finally:
        sandbox.close()


if __name__ == "__main__":
    main()

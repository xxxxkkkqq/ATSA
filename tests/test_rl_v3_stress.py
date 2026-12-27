# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Opt-in, in-memory CUDA stress test using a trusted local RL checkpoint and replay streams.

Set ATSA_RL_STRESS_CHECKPOINT to a complete RL step directory. Select 4 (default),
5 or 6 tasks with ATSA_RL_STRESS_TASKS, each with six independent draws. The
synthetic labels drive backward passes only. This test never writes a checkpoint.
"""

from argparse import Namespace
import json
import math
import os
from pathlib import Path
import random
import time
from unittest.mock import patch

import pytest
from safetensors.torch import load_file
import torch

from src import runtime_config as runtime
from src.cpt_streams import DEFAULT_EOS_ID, SFTv3ReplayStream, ShardTokenStream
from src.rl_v3 import rollout
from src.rl_v3.objectives import compute_turn_credit_advantages
from src.rl_v3.targeted_replay import TargetedReplay
from src.rlvr_core import HostWARPAnchorBuffer
from stages.stage4_rl.train_unified_rl import (
    VerifiedTrajectoryReplayBuffer,
    _check_replay_filter_resume,
    _load_general_replay_filter,
    _run_wave_ppo_updates,
)


SFT_WEIGHT = 0.10
CPT_WEIGHT = 0.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA source decode required")
@torch.no_grad()
def test_variable_tool_append_after_slot_reordering():
    from src.omni_source_decode import SourceDecodeCache
    from tests.test_omni_long_context import _build_compact_cuda_engine

    dev = torch.device("cuda:0")
    engine = _build_compact_cuda_engine(dev, seed=432)
    cache = SourceDecodeCache(engine, merge_projections=False, fused_norms=False)
    block = engine.core.stem["0"]
    rng = random.Random(430)
    cache.prefill([rng.choices(range(256), k=n) for n in (1, 6, 3, 4, 17, 2, 30)])
    for kept, lengths in [([5, 3, 0, 6, 2], [2, 21, 1, 5, 3]), ([4, 0, 2], [11, 4, 1])]:
        cache.select(torch.tensor(kept, dtype=torch.long, device=dev))
        chunks = [rng.choices(range(256), k=n) for n in lengths]
        flat = torch.tensor([token for chunk in chunks for token in chunk], device=dev)
        projected = block.linear_attn._fused_in_proj(block.input_layernorm(engine.core.embed_tokens(flat)))[0]
        # Update each three-token window one token at a time, keeping the
        # original left zero on the row with one prompt and one appended ID.
        expected = cache.gdn_conv["0"].clone()
        for row, extra in enumerate(projected.split(lengths)):
            for token in extra:
                expected[row] = torch.cat([expected[row, :, 1:], token[:, None]], dim=1)
        cache.append_tokens(chunks)
        torch.testing.assert_close(cache.gdn_conv["0"], expected, rtol=0, atol=0)


@torch.no_grad()
def _full_wave(engine, *, task_count, prompt_size, turns):
    """Drive all slots to the budget, even when the sampled token is EOS."""
    rng = random.Random(246)
    prompts = [rng.choices(range(100, 20000), k=prompt_size) for _ in range(task_count)]
    episodes = []
    for prompt in prompts:
        for _ in range(6):
            episodes.append({
                "input_ids": prompt.copy(), "target_mask": [False] * prompt_size,
                "turn_token_counts": [], "behavior_logprobs": [], "sampling_logprobs": [],
                "has_rollout_logprobs": True,
            })
    engine.eval()
    engine.gradient_checkpointing = False
    cache = rollout.EngineDecodeCache(engine, max_new_tokens=12288 + 2048 - prompt_size)
    logits = cache.prefill_grouped(prompts, group_size=6)
    for index, length in enumerate(turns):
        more = index + 1 < len(turns)
        tokens, policy, sampling, snapshots, _ = rollout._decode_batched_turn(
            cache, logits, ep_budgets=[length] * len(episodes), stop_ids=frozenset(),
            temperature=1.0, top_k=0, top_p=1.0, capture_snapshots=more,
        )
        chunks = []
        for slot, episode in enumerate(episodes):
            assert len(tokens[slot]) == len(policy[slot]) == len(sampling[slot]) == length
            episode["input_ids"].extend(tokens[slot])
            episode["target_mask"].extend([True] * length)
            episode["turn_token_counts"].append(length)
            episode["behavior_logprobs"].extend(policy[slot])
            episode["sampling_logprobs"].extend(sampling[slot])
            if more:
                # As in the real tool loop, the cached prefix excludes the final sampled ID.
                cached_length = snapshots[slot].src_len
                assert cached_length == len(episode["input_ids"]) - 1
                episode["input_ids"].extend(rng.choices(range(100, 20000), k=32))
                episode["target_mask"].extend([False] * 32)
                chunks.append(episode["input_ids"][cached_length:])
        if more:
            cache.restore_snapshots(snapshots)
            del snapshots
            logits = cache.append_tokens(chunks)
    assert len(episodes) == task_count * 6
    assert all(len(ep["input_ids"]) == 12288 for ep in episodes)
    engine.gradient_checkpointing = True
    return episodes


def _restore_stress_streams(checkpoint: Path, state: dict) -> tuple[SFTv3ReplayStream, ShardTokenStream]:
    args = Namespace(
        resume_checkpoint=checkpoint, eos_id=DEFAULT_EOS_ID,
        sft_v3_dir=runtime.SFT_V3_DIR, cpt_dir=runtime.CPT_DIR, tokenizer_dir=runtime.DONOR_DIR,
        sft_replay_weight=SFT_WEIGHT, cpt_replay_weight=CPT_WEIGHT,
    )
    manifest_path = checkpoint / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes()) if manifest_path.is_file() else {}
    _check_replay_filter_resume(args, state, manifest.get("metadata", {}))

    # Resolve the audited task release from the saved targeted pool. The stress
    # wave itself always exercises ordinary SFT and CPT, regardless of draw parity.
    saved = state.get("round_state") or {}
    targeted = None
    if "general_replay_filter" in saved:
        targeted = TargetedReplay.restore(None, saved.get("targeted_replay"), DEFAULT_EOS_ID)
        if targeted is not None:
            release = json.loads((targeted.directory / "manifest.json").read_bytes())
            args.admitted_rl_dir = Path(release["eval_jsonl"]).parent
    replay_filter, _ = _load_general_replay_filter(args, saved, targeted)
    sft = SFTv3ReplayStream(args.sft_v3_dir, args.tokenizer_dir, seed=state["metadata"]["seed"], replay_filter=replay_filter)
    cpt = ShardTokenStream(args.cpt_dir, split="train", seq_len=4096, replay_filter=replay_filter)
    sft.load_state_dict(state["sft_replay"])
    cpt.load_state_dict(state["cpt_replay"])
    return sft, cpt


@pytest.mark.skipif(not os.environ.get("ATSA_RL_STRESS_CHECKPOINT"), reason="opt-in GPU stress")
def test_production_12k_ppo_and_replay():
    checkpoint = Path(os.environ["ATSA_RL_STRESS_CHECKPOINT"])
    task_count = int(os.environ.get("ATSA_RL_STRESS_TASKS", "4"))
    if task_count not in (4, 5, 6):
        pytest.fail("ATSA_RL_STRESS_TASKS must be 4, 5 or 6")
    dev = torch.device("cuda:0")
    runtime.configure_torch(torch)
    torch.manual_seed(246)
    engine, info = rollout.load_and_configure_rl_v3_engine(checkpoint, device=dev)
    assert info["total_checkpoint_tensors"] == 414
    optimizer, _ = rollout.configure_rl_v3_optimizer(engine)
    state = torch.load(checkpoint / "train_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    sft, cpt = _restore_stress_streams(checkpoint, state)
    del state
    anchor = HostWARPAnchorBuffer(engine)
    try:
        anchor.load_state_dict_tensors(load_file(str(checkpoint / "warp_state.safetensors")))
        # Count captures without storing references to the cache or graph inputs.
        capture = rollout.capture_cached_step

        def counted_capture(*args, **kwargs):
            nonlocal graph_count
            graph_count += 1
            return capture(*args, **kwargs)

        with patch.object(rollout, "capture_cached_step", new=counted_capture):
            for size, turns in [(10240, [2048]), (1024, [992] * 9 + [2048])]:
                graph_count = 0
                torch.cuda.reset_peak_memory_stats(dev)
                start = time.monotonic()
                wave = _full_wave(engine, task_count=task_count, prompt_size=size, turns=turns)
                torch.cuda.synchronize(dev)
                assert graph_count >= len(turns)
                elapsed = time.monotonic() - start
                print(f"tasks={task_count} slots={len(wave)} turns={len(turns)} graphs={graph_count} "
                      f"tok/s={len(wave) * sum(turns) / elapsed:.1f} "
                      f"peak_allocated_GiB={torch.cuda.max_memory_allocated(dev) / 2**30:.3f} "
                      f"peak_reserved_GiB={torch.cuda.max_memory_reserved(dev) / 2**30:.3f}", flush=True)
        # One complete six-draw group with the production microbatch limit, plus
        # one intact full-size verified replay item. No partial episodes are packed.
        group = wave[:6]
        labels = [1, 0, 0, 0, 0, 0]
        for ep, label in zip(group, labels, strict=True):
            ep["reward"] = label
        advantages, turn_advantages, signal = compute_turn_credit_advantages(labels, group)
        assert signal
        replay = VerifiedTrajectoryReplayBuffer()
        assert replay.consider_group({"task_id": "stress"}, group)
        torch.cuda.reset_peak_memory_stats(dev)
        policy_loss, tokens, replay_loss, updated, metrics = _run_wave_ppo_updates(
            engine, optimizer, [(group, advantages, turn_advantages)],
            sft_replay=sft, sft_replay_weight=SFT_WEIGHT, cpt_replay=cpt, cpt_replay_weight=CPT_WEIGHT,
            verified_replay=replay, verified_replay_weight=0.05, replay_rng=random.Random(1),
            eos_id=DEFAULT_EOS_ID, clip_low=None, clip_high=None, dev=dev, warp_anchor=anchor,
            loss_mode="sapo", dual_clip_c=3.0, kl_beta=0.02, kl_target=0.0,
            ppo_epochs=2, grad_clip_norm=1.0, kl_probe_episodes=group[:1],
        )
        anchor.update_ema(engine, async_cpu=True)
        anchor.wait_ema()
        assert updated and metrics["ppo_epochs_run"] == 2
        assert tokens == sum(sum(ep["target_mask"]) for ep in group)
        assert {"sft_ce", "cpt_ce", "online_ce"} <= metrics.keys()
        assert metrics["grad_norm"] > 0 and replay_loss > 0
        assert all(math.isfinite(value) for value in [policy_loss, replay_loss, *metrics.values()])
        print(f"PPO tokens={tokens} replay_loss={replay_loss:.4f} "
              f"peak_allocated_GiB={torch.cuda.max_memory_allocated(dev) / 2**30:.3f} "
              f"peak_reserved_GiB={torch.cuda.max_memory_reserved(dev) / 2**30:.3f}", flush=True)
    finally:
        anchor.close()

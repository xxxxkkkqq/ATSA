# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for SFT v3 / CPT audit fixes and 256K speed optimizations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import src.runtime_config as runtime
from src.core.ce_loss import Sweep2Schedule
from src.core.sweep1 import ArchiveKVWorkspace, AttnFwdCache, _build_tiled_segments, _group_segments_into_runs
from src.core.sweep2 import _build_active_attn_subplan, build_sweep2_group_specs
from src.cpt_streams import SFTv3ReplayStream
from src.omni_substep_moe import SubstepSwiGLUMoEBank
from src.sft_loss_mask import encode_assistant_only_episode


class _DummyEngineForWS:
    sweep1_token_chunk = 4096


def _ref_coalesce(
    cu: list[int], mask_np: np.ndarray, coalesce_gap: int
) -> tuple[list[tuple[int, int, int]], np.ndarray, np.ndarray, list[int], list[int], int, int, bool]:
    """Original Python reference coalescing algorithm for bit-exact parity testing."""
    spans: list[tuple[int, int, int]] = []
    active_list: list[int] = []
    loss_list: list[int] = []
    offset_m = 0
    for ep in range(len(cu) - 1):
        ep_start, ep_end = cu[ep], cu[ep + 1]
        rel_targets = [i for i in range(ep_end - ep_start) if bool(mask_np[ep_start + i])]
        if not rel_targets:
            continue
        cur_a = rel_targets[0]
        cur_b = cur_a + 1
        cur_targets = [cur_a]
        for pos in rel_targets[1:]:
            if pos - cur_b < coalesce_gap:
                cur_b = pos + 1
                cur_targets.append(pos)
            else:
                spans.append((ep_start, cur_a, cur_b))
                active_list.extend(range(ep_start + cur_a, ep_start + cur_b))
                loss_list.extend(offset_m + (t - cur_a) for t in cur_targets)
                offset_m += cur_b - cur_a
                cur_a = pos
                cur_b = pos + 1
                cur_targets = [pos]
        spans.append((ep_start, cur_a, cur_b))
        active_list.extend(range(ep_start + cur_a, ep_start + cur_b))
        loss_list.extend(offset_m + (t - cur_a) for t in cur_targets)
        offset_m += cur_b - cur_a

    cu_q, cu_k = [0], [0]
    max_q, max_k = 0, 0
    for _, a, b in spans:
        lq, lk = b - a, b
        cu_q.append(cu_q[-1] + lq)
        cu_k.append(cu_k[-1] + lk)
        max_q = max(max_q, lq)
        max_k = max(max_k, lk)
    total_n = cu[-1] if cu else 0
    k_full = bool(spans) and spans[0][0] == 0 and (spans[-1][0] + spans[-1][2] == total_n)
    if k_full:
        for i in range(len(spans) - 1):
            if spans[i][0] + spans[i][2] != spans[i + 1][0]:
                k_full = False
                break
    return (
        spans,
        np.asarray(active_list, dtype=np.int64),
        np.asarray(loss_list, dtype=np.int64),
        cu_q,
        cu_k,
        max_q,
        max_k,
        k_full,
    )


def _vec_coalesce(
    cu: list[int], mask_np: np.ndarray, coalesce_gap: int
) -> tuple[list[tuple[int, int, int]], np.ndarray, np.ndarray, list[int], list[int], int, int, bool]:
    """Vectorized NumPy coalescing algorithm from src/core/ce_loss.py."""
    spans: list[tuple[int, int, int]] = []
    active_parts: list[np.ndarray] = []
    loss_parts: list[np.ndarray] = []
    offset_m = 0
    for ep in range(len(cu) - 1):
        ep_start, ep_end = cu[ep], cu[ep + 1]
        rel_targets = np.flatnonzero(mask_np[ep_start:ep_end])
        if rel_targets.size == 0:
            continue
        if rel_targets.size == 1:
            a = int(rel_targets[0])
            b = a + 1
            spans.append((ep_start, a, b))
            active_parts.append(np.asarray([ep_start + a], dtype=np.int64))
            loss_parts.append(np.asarray([offset_m], dtype=np.int64))
            offset_m += 1
            continue
        split_at = np.flatnonzero((rel_targets[1:] - rel_targets[:-1]) > coalesce_gap) + 1
        seg_starts = np.concatenate(([0], split_at))
        seg_ends = np.concatenate((split_at, [rel_targets.size]))
        for s_i, e_i in zip(seg_starts.tolist(), seg_ends.tolist(), strict=True):
            sub_t = rel_targets[s_i:e_i]
            a = int(sub_t[0])
            b = int(sub_t[-1]) + 1
            spans.append((ep_start, a, b))
            active_parts.append(np.arange(ep_start + a, ep_start + b, dtype=np.int64))
            loss_parts.append(sub_t.astype(np.int64, copy=False) + (offset_m - a))
            offset_m += b - a
    cu_q, cu_k = [0], [0]
    max_q, max_k = 0, 0
    for _, a, b in spans:
        lq, lk = b - a, b
        cu_q.append(cu_q[-1] + lq)
        cu_k.append(cu_k[-1] + lk)
        max_q = max(max_q, lq)
        max_k = max(max_k, lk)
    total_n = cu[-1] if cu else 0
    k_full = bool(spans) and spans[0][0] == 0 and (spans[-1][0] + spans[-1][2] == total_n)
    if k_full:
        for i in range(len(spans) - 1):
            if spans[i][0] + spans[i][2] != spans[i + 1][0]:
                k_full = False
                break
    active_np = np.concatenate(active_parts) if active_parts else np.empty(0, dtype=np.int64)
    loss_np = np.concatenate(loss_parts) if loss_parts else np.empty(0, dtype=np.int64)
    return spans, active_np, loss_np, cu_q, cu_k, max_q, max_k, k_full


def test_vectorized_sweep2_schedule_exact_parity() -> None:
    rng = np.random.default_rng(20261220)
    for trial in range(30):
        n_eps = int(rng.integers(1, 8))
        lens = rng.integers(1, 250, size=n_eps).tolist()
        cu = [0]
        for ln in lens:
            cu.append(cu[-1] + int(ln))
        total = cu[-1]
        p = float(rng.choice([0.0, 0.02, 0.15, 0.5, 1.0]))
        mask = rng.random(total) < p
        gap = int(rng.choice([1, 2, 4, 16, 32]))
        if trial == 0:
            # Explicit exact gap boundary test: diffs gap-1, gap, gap+1
            cu = [0, 120]
            mask = np.zeros(120, dtype=np.bool_)
            for pos in [3, 3 + gap - 1, 3 + gap - 1 + gap, 3 + gap - 1 + gap + gap + 1, 119]:
                if pos < 120:
                    mask[pos] = True
        r_spans, r_act, r_loss, r_cq, r_ck, r_mq, r_mk, r_full = _ref_coalesce(cu, mask, gap)
        v_spans, v_act, v_loss, v_cq, v_ck, v_mq, v_mk, v_full = _vec_coalesce(cu, mask, gap)
        assert v_spans == r_spans
        assert np.array_equal(v_act, r_act)
        assert np.array_equal(v_loss, r_loss)
        assert v_cq == r_cq
        assert v_ck == r_ck
        assert v_mq == r_mq
        assert v_mk == r_mk
        assert v_full == r_full


def test_build_active_attn_subplan_causal_alignment_and_no_aliasing() -> None:
    # 3 segments inside mc=500 across 3 episodes
    kv_ranges = ((0, 300), (300, 750), (1000, 1400))
    cq = torch.tensor([0, 150, 350, 500], dtype=torch.int32)
    mc = 500
    ev = torch.zeros((1400, 8), dtype=torch.bfloat16)
    pos = torch.arange(1400, dtype=torch.int64)
    ws = ArchiveKVWorkspace(_DummyEngineForWS(), ev, pos, need_kv=False)

    orig_segs = _build_tiled_segments(mc, kv_ranges, cq, ws)
    # Build expected last-attended archive index for every original row p in [0, mc)
    orig_causal_end: dict[int, tuple[int, int]] = {}
    for qs, qe, es, seg_s, _se in orig_segs:
        for p in range(qs, qe):
            orig_causal_end[p] = (es, seg_s + (p - qs))

    # Case 1: skip middle segment completely, split first segment across gap >= 64, keep last dense
    act_list = [5, 6, 10, 120, 121, 125, 360, 361, 362, 363]
    active_idx = torch.tensor(act_list, dtype=torch.long)
    total_sub_q, sub_kv, sub_cq, sub_ck, max_q, max_k, rel_t = _build_active_attn_subplan(
        mc, active_idx, kv_ranges, cq, ws, torch.device("cpu"), gap_split=64
    )
    assert len(sub_kv) == 3  # [5..10], [120..125], [360..363]
    assert rel_t is not None
    assert ws.cq_host(sub_cq) == tuple(sub_cq.tolist())

    sub_segs = _build_tiled_segments(total_sub_q, sub_kv, sub_cq, ws)
    sub_cq_list = sub_cq.tolist()
    sub_ck_list = sub_ck.tolist()
    assert max_q == max(sub_cq_list[i + 1] - sub_cq_list[i] for i in range(len(sub_kv)))
    assert max_k == max(sub_ck_list[i + 1] - sub_ck_list[i] for i in range(len(sub_kv)))

    for idx_in_act, p in enumerate(act_list):
        sub_row = int(rel_t[idx_in_act].item())
        matched = False
        for s_qs, s_qe, s_es, s_seg_s, s_se in sub_segs:
            if s_qs <= sub_row < s_qe:
                lq = s_qe - s_qs
                lk = s_se - s_es
                assert lk >= lq
                # FlashAttention bottom-right causal alignment:
                last_k_pos = s_es + (lk - lq + (sub_row - s_qs))
                assert (s_es, last_k_pos) == orig_causal_end[p]
                matched = True
                break
        assert matched

    # Case 2: completely dense active rows -> rel_t is None
    dense_act = torch.arange(360, 380, dtype=torch.long)
    total_sub_q2, sub_kv2, sub_cq2, _sub_ck2, _mq2, _mk2, rel_t2 = _build_active_attn_subplan(
        mc, dense_act, kv_ranges, cq, ws, torch.device("cpu"), gap_split=64
    )
    assert total_sub_q2 == 20
    assert rel_t2 is None
    assert ws.cq_host(sub_cq2) == (0, 20)
    # Verify old sub_cq did not get clobbered / aliased
    assert ws.cq_host(sub_cq) == tuple(sub_cq.tolist())
    ws.release_scratch()
    assert len(ws._cq_host_cache) == 0


def test_adaptive_k_index_copy_matches_where_fwd_and_bwd() -> None:
    torch.manual_seed(42)
    mc, d = 17, 8
    r_prev = torch.randn(mc, 1, d, requires_grad=True)
    w = torch.randn(d, d, requires_grad=True)
    converged = torch.tensor([i % 3 == 0 for i in range(mc)], dtype=torch.bool)
    active_idx = torch.nonzero(~converged, as_tuple=False).flatten()
    grad_out = torch.randn(mc, 1, d)

    # Uncompacted reference using torch.where
    r_ref_full = torch.tanh(r_prev @ w)
    out_ref = torch.where(converged[:, None, None], r_prev, r_ref_full)
    g_r_ref, g_w_ref = torch.autograd.grad(out_ref, (r_prev, w), grad_out)

    # Compacted path using index_select + index_copy
    r_work = torch.tanh(r_prev.index_select(0, active_idx) @ w)
    out_cmp = r_prev.index_copy(0, active_idx, r_work)
    g_r_cmp, g_w_cmp = torch.autograd.grad(out_cmp, (r_prev, w), grad_out)

    assert torch.allclose(out_cmp, out_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(g_r_cmp, g_r_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(g_w_cmp, g_w_ref, atol=1e-6, rtol=1e-6)


def test_batched_moe_load_balance_bias_exact_parity() -> None:
    torch.manual_seed(123)
    bank_batched = SubstepSwiGLUMoEBank(num_blocks=5, hidden_dim=32, num_experts=8, top_k=2, expert_dim=16)
    bank_ref = SubstepSwiGLUMoEBank(num_blocks=5, hidden_dim=32, num_experts=8, top_k=2, expert_dim=16)
    bank_ref.load_state_dict(bank_batched.state_dict())

    # Populate mixed active (0, 2, 4) and inactive (1, 3) blocks
    for b_i in (0, 2, 4):
        counts = torch.randint(0, 50, (8,), dtype=torch.float32)
        toks = float(counts.sum().item() / 2.0)
        for bank in (bank_batched, bank_ref):
            bank.blocks[b_i]._step_counts.copy_(counts)
            bank.blocks[b_i]._step_tokens.fill_(toks)

    got = bank_batched.update_load_balance_biases()

    ref_ent, ref_max, ref_min, ref_dn, ref_bs = [], [], [], [], []
    for blk in bank_ref.blocks:
        st = blk.update_load_balance_bias()
        ref_ent.append(st["load_entropy_norm"])
        ref_max.append(st["max_load_ratio"])
        ref_min.append(st["min_load_ratio"])
        ref_dn.append(float(blk.down_proj.float().norm().item()))
        ref_bs.append(float(blk.expert_bias.abs().max().item()))

    assert got["moe_load_entropy_norm"] == pytest.approx(sum(ref_ent) / len(ref_ent), rel=1e-5, abs=1e-6)
    assert got["moe_max_load_ratio"] == pytest.approx(max(ref_max), rel=1e-5, abs=1e-6)
    assert got["moe_min_load_ratio"] == pytest.approx(min(ref_min), rel=1e-5, abs=1e-6)
    assert got["moe_down_proj_norm"] == pytest.approx(sum(ref_dn) / len(ref_dn), rel=1e-5, abs=1e-6)
    assert got["moe_max_abs_bias"] == pytest.approx(max(ref_bs), rel=1e-5, abs=1e-6)
    for b_a, b_b in zip(bank_batched.blocks, bank_ref.blocks, strict=True):
        assert torch.allclose(b_a.expert_bias, b_b.expert_bias, atol=1e-7)
        assert float(b_a._step_tokens.item()) == 0.0


def test_sft_v3_replay_stream_forwards_tools_with_zero_loss_mask(tmp_path: Path) -> None:
    from transformers import AutoTokenizer

    if not runtime.DONOR_DIR.exists():
        pytest.skip("Donor tokenizer not present")
    tok = AutoTokenizer.from_pretrained(str(runtime.DONOR_DIR), trust_remote_code=True)
    rec = {
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Check weather in Tokyo."},
            {"role": "assistant", "content": "Checking Tokyo weather now."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {"name": "get_weather", "parameters": {"type": "object"}},
            }
        ],
    }
    p = tmp_path / "train_b_2k.jsonl"
    # Repeat line 3x so random seek + readline always lands on a valid JSONL record
    line = json.dumps(rec) + "\n"
    p.write_text(line * 4, encoding="utf-8")

    stream = SFTv3ReplayStream(tmp_path, runtime.DONOR_DIR, seed=7)
    res = stream._sample_from_candidates(("train_b_2k.jsonl",), max_len=1024)
    assert res is not None
    ids, mask = res
    ep = encode_assistant_only_episode(tok, rec["messages"], tools=rec["tools"])
    assert ids == ep.input_ids
    assert mask == ep.target_mask
    # Ensure tools schema is present in decoded prompt and has 0 loss on tool tokens
    decoded = tok.decode(ids)
    assert "get_weather" in decoded
    tools_pos = decoded.index("get_weather")
    assert tools_pos < decoded.index("Checking Tokyo weather now.")
    assert sum(mask) > 0
    assert sum(mask) < len(ids)


def test_sft_and_cpt_runtime_defaults_and_resume_manifest_parity() -> None:
    import stages.stage2_omni_sft.train_frontier_cpt_var_k as cpt_mod
    import stages.stage2_omni_sft.train_sft_v3_var_k as sft_mod

    assert sft_mod.DEFAULT_INIT_CKPT == runtime.PARENTS_ROOT / "frontier-cpt-vark-10800"
    assert sft_mod.DEFAULT_SFT_DIR == runtime.SFT_V3_DIR
    assert sft_mod.DEFAULT_SFT_BIN_DIR == runtime.SFT_V3_BIN_DIR
    assert sft_mod.DEFAULT_CPT_REPLAY_DIR == runtime.CPT_DIR
    assert sft_mod.DEFAULT_ANCHOR_BIN == runtime.ANCHOR_BIN
    assert sft_mod.DEFAULT_OUT_DIR == runtime.DATA_ROOT / "sft-v3-joint-curriculum"

    # Verify default paths match live step-007500/manifest.json exactly if present
    manifest_7500 = (
        runtime.DATA_ROOT / "sft-v3-joint-curriculum-fusedval" / "step-007500" / "manifest.json"
    )
    if manifest_7500.exists():
        m = json.loads(manifest_7500.read_text(encoding="utf-8"))
        rc = m.get("resume_config", {})
        expected_map = {
            "init_checkpoint": str(sft_mod.DEFAULT_INIT_CKPT),
            "sft_dir": str(sft_mod.DEFAULT_SFT_DIR),
            "sft_bin_dir": str(sft_mod.DEFAULT_SFT_BIN_DIR),
            "cpt_replay_dir": str(sft_mod.DEFAULT_CPT_REPLAY_DIR),
            "anchor_bin": str(sft_mod.DEFAULT_ANCHOR_BIN),
            "tokenizer_dir": str(runtime.DONOR_DIR),
        }
        for key, expected_val in expected_map.items():
            if key in rc:
                assert str(rc[key]) == expected_val

    assert cpt_mod.DEFAULT_INIT_CKPT == runtime.PARENTS_ROOT / "stage4b-agentic-v2-cov"
    assert cpt_mod.DEFAULT_SHARDS_DIR == runtime.CPT_DIR
    assert cpt_mod.DEFAULT_REPLAY_DIR == runtime.PREPARED_V3_DIR / "phase-2"
    assert cpt_mod.DEFAULT_OUT_DIR == runtime.DATA_ROOT / "frontier-cpt-var-k"


def test_audit_invariants_zero_hardcoding_and_trainer_hygiene() -> None:
    root = Path(__file__).resolve().parents[1]
    checked_files = [
        root / "stages/stage2_omni_sft/train_sft_v3_var_k.py",
        root / "stages/stage2_omni_sft/train_frontier_cpt_var_k.py",
        root / "src/cpt_streams.py",
        root / "src/sft_curriculum.py",
        root / "src/core/blocks.py",
        root / "src/core/sweep1.py",
        root / "src/core/sweep2.py",
        root / "src/core/memory.py",
        root / "src/core/ce_loss.py",
    ]
    for path in checked_files:
        text = path.read_text(encoding="utf-8")
        assert "/data/turing-language-lab" not in text, f"hardcoded /data path in {path}"
        assert "/home/" not in text, f"hardcoded /home path in {path}"

    cpt_text = (root / "stages/stage2_omni_sft/train_frontier_cpt_var_k.py").read_text(encoding="utf-8")
    assert 'name.endswith(".expert_bias")' in cpt_text
    assert "resume_opt_path" in cpt_text and "latest_opt_path" in cpt_text
    assert "math.isfinite(loss_accum)" in cpt_text
    assert "math.isfinite(grad_norm)" in cpt_text

    sft_text = (root / "stages/stage2_omni_sft/train_sft_v3_var_k.py").read_text(encoding="utf-8")
    assert 'resume_meta is not None and "validation_pending_step" in resume_meta' in sft_text


def test_shared_prefix_sweep2_grouping_and_run_coalescing() -> None:
    # Simulate a 180K single-episode multi-turn trajectory with 20 assistant turns after 80K
    spans = []
    active = []
    pos = 80000
    for _ in range(20):
        spans.append((0, pos, pos + 200))
        active.extend(range(pos, pos + 200))
        pos += 600
    cu_q = [0]
    cu_k = [0]
    for _, ra, rb in spans:
        cu_q.append(cu_q[-1] + (rb - ra))
        cu_k.append(cu_k[-1] + rb)
    sched = Sweep2Schedule(
        active_indices=torch.tensor(active, dtype=torch.long),
        loss_subindices=torch.arange(len(active), dtype=torch.long),
        spans=tuple(spans),
        cu_q=torch.tensor(cu_q, dtype=torch.int32),
        cu_k=torch.tensor(cu_k, dtype=torch.int32),
        max_q=200,
        max_k=max(rb for _, _, rb in spans),
        k_is_full_archive=False,
    )
    groups_old = build_sweep2_group_specs(sched, torch.device("cpu"), allow_shared_prefix=False)
    groups_new = build_sweep2_group_specs(sched, torch.device("cpu"), allow_shared_prefix=True)
    # Without shared-prefix, every turn (>65K) splits into its own group (20 groups)
    assert len(groups_old) == 20
    # With shared-prefix (max_local_win=16384), all 20 turns span ~11,600 tokens and 4000 queries -> 1 group!
    assert len(groups_new) == 1
    m_start, m_end, kv_ranges, g_cq, g_ck, g_mq, g_mk = groups_new[0]
    assert (m_start, m_end) == (0, 4000)
    assert len(kv_ranges) == 20
    assert g_mq == 200
    assert g_mk == spans[-1][2]
    assert int(g_cq[-1].item()) == 4000
    assert int(g_ck[-1].item()) == sum(se - es for es, se in kv_ranges)

    ev = torch.zeros((pos + 100, 8), dtype=torch.bfloat16)
    positions = torch.arange(pos + 100, dtype=torch.int64)
    ws = ArchiveKVWorkspace(_DummyEngineForWS(), ev, positions, need_kv=False)
    segs = _build_tiled_segments(4000, kv_ranges, g_cq, ws)
    runs = _group_segments_into_runs(segs, max_local_win=16384)
    assert len(runs) == 1 and len(runs[0]) == 20
    rel_idx = ws.rel_idx_for_run(runs[0], torch.device("cpu"))
    assert rel_idx.shape == (4000,)
    assert int(rel_idx[0].item()) == 0
    assert int(rel_idx[-1].item()) == (runs[0][-1][4] - runs[0][0][3]) - 1
    # Ensure tight max_local_win splits cleanly without overlap
    runs_split = _group_segments_into_runs(segs, max_local_win=2000)
    assert len(runs_split) > 1
    assert sum(len(r) for r in runs_split) == 20
    for r in runs_split:
        assert (r[-1][4] - r[0][3]) <= 2000


def test_attn_fwd_cache_budget_and_clear_semantics() -> None:
    cache = AttnFwdCache(budget_bytes=1024)
    assert cache.capturing is True
    # CPU tensors are ignored safely (GPU-only cache)
    t_out = torch.zeros((4, 8, 16), dtype=torch.bfloat16)
    t_lse = torch.zeros((8, 4), dtype=torch.float32)
    t_rng = torch.zeros((2,), dtype=torch.int64)
    assert cache.put(("s1", 0, 0), t_out, t_lse, t_rng) is False
    assert cache.used_bytes == 0
    # Inject synthetic entries to test prefix clearing and shape mismatch guard
    cache._store[("s1", 0, 0)] = (t_out, t_lse, t_rng, 200)
    cache._store[("s2", 0, 0, 0)] = (t_out, t_lse, t_rng, 300)
    cache.used_bytes = 500
    assert cache.pop_to_device(("s2", 0, 0, 0), torch.device("cpu"), expected_shape=(9, 8, 16)) is None
    assert cache.used_bytes == 200
    cache._store[("s2", 1, 0, 0)] = (t_out, t_lse, t_rng, 300)
    cache.used_bytes = 500
    cache.clear_prefix("s2")
    assert ("s2", 1, 0, 0) not in cache._store
    assert ("s1", 0, 0) in cache._store
    assert cache.used_bytes == 200
    cache.clear()
    assert cache.used_bytes == 0 and cache.capturing is False




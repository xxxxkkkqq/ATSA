#!/usr/bin/env python3
# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Two-Sweep Jacobian Lens (J-Lens) for probing ATSA's decoupled latent workspaces.

Implements:
1. Differentiable latent-state tracing across ATSA's decoupled channels:
   - Source Encoder evidence (`evidence`)
   - Sweep-1 substep states & root (`sweep1_s1..sL`, `sweep1_root`)
   - Explicit 2-slot FP32 Prefix Memory (`mem_slot0`, `mem_slot1`, `mem_read`)
   - Sweep-2 input and refinement substeps (`sweep2_in`, `sweep2_s1..sL`)
2. Per-channel Mean Jacobian estimation (exact full-d or randomized Lyapunov subspace,
   following Ostrow et al. arXiv:2610.31955 & Wang & Reid arXiv:2609.01924) with centered
   affine projection to vocabulary space, compared against Logit Lens and permuted controls.
3. Sign-guarded causal steering (Wang & Reid arXiv:2609.32102) measuring cross-sweep
   edit survival rate across the Sweep-1 -> MemoryCell -> Sweep-2 boundary against
   equal-norm random perturbation controls and Ouro's 18.7% loop-overwrite benchmark.
4. Pre-registered falsification verdict with paired statistical tests + PDF figure export.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Callable

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
from torch import nn
import torch.nn.functional as F


OURO_LOOP2_SURVIVAL_REF = 0.187  # Wang & Reid (arXiv:2609.01924), Ouro loop-2 edit survival


@dataclass
class ProbeExample:
    """Single latent-reasoning probe item with optional intermediate & counterfactual targets."""

    prompt: str
    suite: str
    final_answer: str
    intermediate_concept: str | None = None
    counterfactual_answer: str | None = None


@dataclass
class ChannelMetrics:
    channel: str
    n_eval: int
    # Final answer anticipation
    final_logit_top1: float
    final_logit_top5: float
    final_jlens_top1: float
    final_jlens_top5: float
    final_permuted_top5: float
    # Unwritten intermediate concept recovery (None if suite has no intermediate labels)
    inter_logit_top5: float
    inter_jlens_top5: float
    inter_permuted_top5: float
    # Cross-sweep causal steering
    steer_survival_rate: float
    random_ctrl_survival_rate: float
    steer_logit_shift: float
    random_ctrl_logit_shift: float
    steer_vs_random_p: float
    # Jacobian geometry
    jacobian_fro_norm: float
    jacobian_spectral_norm: float
    jacobian_effective_rank: float


def build_default_probe_suite(seed: int = 20261212, n_arith: int = 60, n_state: int = 60) -> list[ProbeExample]:
    """Build deterministic, self-contained two-hop, two-step arithmetic, and variable-binding probes."""
    rng = random.Random(seed)
    examples: list[ProbeExample] = []

    # 1. Two-hop factual bridges (bridge entity is deliberately absent from the prompt)
    two_hop_facts = [
        ("The capital of the country where the Eiffel Tower stands is", "Paris", "France", "Berlin"),
        ("The capital of the country where Mount Fuji stands is", "Tokyo", "Japan", "Seoul"),
        ("The capital of the country where the Colosseum stands is", "Rome", "Italy", "Madrid"),
        ("The capital of the country where the Great Pyramid of Giza stands is", "Cairo", "Egypt", "Athens"),
        ("The capital of the country where the Taj Mahal stands is", "New", "India", "Bangkok"),
        ("The capital of the country where the Parthenon stands is", "Athens", "Greece", "Rome"),
        ("The capital of the country where Big Ben stands is", "London", "Britain", "Dublin"),
        ("The capital of the country where the Sagrada Familia stands is", "Madrid", "Spain", "Lisbon"),
        ("The capital of the country where the Brandenburg Gate stands is", "Berlin", "Germany", "Vienna"),
        ("The capital of the country where Machu Picchu stands is", "Lima", "Peru", "Bogota"),
        ("The capital of the country where the Sydney Opera House stands is", "Canberra", "Australia", "Wellington"),
        ("The capital of the country where Angkor Wat stands is", "Phnom", "Cambodia", "Hanoi"),
        ("The language spoken by the majority in the country of Rio de Janeiro is", "Portuguese", "Brazil", "Spanish"),
        ("The currency used in the country where Kyoto is located is the", "yen", "Japan", "won"),
        ("The currency used in the country where Zurich is located is the", "Swiss", "Switzerland", "euro"),
        ("The currency used in the country where London is located is the", "pound", "UK", "dollar"),
        ("The continent containing the country where Nairobi is the capital is", "Africa", "Kenya", "Asia"),
        ("The continent containing the country where Buenos Aires is the capital is", "South", "Argentina", "Europe"),
        ("The continent containing the country where Ottawa is the capital is", "North", "Canada", "Europe"),
        ("The ocean bordering the western coast of the country whose capital is Lima is the", "Pacific", "Peru", "Atlantic"),
    ]
    for prompt, ans, bridge, cf in two_hop_facts:
        examples.append(
            ProbeExample(
                prompt=prompt,
                suite="two_hop",
                final_answer=" " + ans,
                intermediate_concept=" " + bridge,
                counterfactual_answer=" " + cf,
            )
        )

    # 2. Two-step mental arithmetic: (a + b) - c or (a - b) + c with exact single-token
    # single-digit intermediate and final answers (no BPE leading-space collision).
    for _ in range(n_arith):
        if rng.random() < 0.5:
            a = rng.randint(1, 7)
            b = rng.randint(1, 9 - a)
            mid = a + b  # in [2, 9]
            c = rng.randint(1, mid - 1)
            final = mid - c  # in [1, 8], distinct from mid
            prompt = f"Answer with a single digit only. ({a} + {b}) - {c} = "
        else:
            a = rng.randint(4, 9)
            b = rng.randint(1, a - 1)
            mid = a - b  # in [1, 8]
            c = rng.randint(1, 9 - mid)
            final = mid + c  # in [2, 9], distinct from mid
            prompt = f"Answer with a single digit only. ({a} - {b}) + {c} = "
        alt_choices = [d for d in range(1, 10) if d != final and d != mid]
        alt = rng.choice(alt_choices)
        examples.append(
            ProbeExample(
                prompt=prompt,
                suite="arithmetic",
                final_answer=str(final),
                intermediate_concept=str(mid),
                counterfactual_answer=str(alt),
            )
        )

    # 3. Variable-binding state tracking with exact single-token single-digit targets
    for _ in range(n_state):
        if rng.random() < 0.5:
            x0 = rng.randint(1, 7)
            y0 = rng.randint(1, 9 - x0)
            x1 = x0 + y0  # in [2, 9]
            d1 = rng.randint(1, x1 - 1)
            z = x1 - d1  # in [1, 8], distinct from x1
            op2 = f"z = x - {d1}"
        else:
            x0 = rng.randint(3, 9)
            y0 = rng.randint(1, x0 - 1)
            x1 = x0 - y0  # in [1, 8]
            d1 = rng.randint(1, 9 - x1)
            z = x1 + d1  # in [2, 9], distinct from x1
            op2 = f"z = x + {d1}"
        alt_choices = [d for d in range(1, 10) if d != z and d != x1]
        alt = rng.choice(alt_choices)
        prompt = (
            f"Track the variables carefully and output only the final single digit.\n"
            f"x = {x0}; y = {y0}; x = x {'+' if op2.startswith('z = x -') else '-'} y; {op2}.\n"
            f"z = "
        )
        examples.append(
            ProbeExample(
                prompt=prompt,
                suite="state_tracking",
                final_answer=str(z),
                intermediate_concept=str(x1),
                counterfactual_answer=str(alt),
            )
        )

    return examples


def _effective_rank(singular_values: torch.Tensor) -> float:
    """Roy-Vetterli spectral entropy effective rank exp(H(p))."""
    s = singular_values.float().clamp(min=0.0)
    total = s.sum()
    if float(total) <= 1e-12:
        return 0.0
    p = (s / total).clamp(min=1e-12)
    entropy = -(p * p.log()).sum()
    return float(torch.exp(entropy).item())


class AffineJacobianLens:
    """Centered linear Jacobian lens: h_hat = J_bar @ (s - s_mean) + h_mean."""

    def __init__(
        self,
        jacobian_mean: torch.Tensor,
        s_mean: torch.Tensor,
        h_mean: torch.Tensor,
    ) -> None:
        self.jacobian_mean = jacobian_mean.float()  # [D_out, D_in]
        self.s_mean = s_mean.float()  # [D_in]
        self.h_mean = h_mean.float()  # [D_out]

    def project(self, states: torch.Tensor) -> torch.Tensor:
        """Project [B, D_in] states into final pre-unembedding representation [B, D_out]."""
        sf = states.float()
        return (sf - self.s_mean) @ self.jacobian_mean.T + self.h_mean

    def geometry_stats(self) -> tuple[float, float, float]:
        """Return (Frobenius norm, spectral norm, effective rank) of J_bar."""
        j = self.jacobian_mean.float()
        fro = float(torch.linalg.norm(j, ord="fro").item())
        svals = torch.linalg.svdvals(j)
        spec = float(svals[0].item()) if svals.numel() > 0 else 0.0
        erank = _effective_rank(svals)
        return fro, spec, erank


def compute_mean_jacobian_from_traces(
    forward_from_state: Callable[[torch.Tensor], torch.Tensor],
    calib_states: list[torch.Tensor],
    *,
    mode: str = "exact",
    subspace_rank: int = 128,
    seed: int = 20261212,
) -> AffineJacobianLens:
    """Compute centered mean Jacobian J_bar = E[dh_final / ds] over calibration states.

    Args:
        forward_from_state: Callable mapping a leaf state tensor `[D]` (requires_grad=True)
            to the corresponding final hidden state `h_final` of shape `[D]` at the frontier.
        calib_states: List of detached calibration state tensors `[D]`.
        mode: `"exact"` computes all `D` rows via VJP; `"subspace"` uses randomized SVD
            with `subspace_rank` orthonormal probes (fast approximation for large models).
    """
    if not calib_states:
        raise ValueError("calib_states must be non-empty")

    device = calib_states[0].device
    d_in = int(calib_states[0].numel())
    n_cal = len(calib_states)

    # Probe output dimension and collect s_mean, h_mean
    s_stack = torch.stack([s.detach().float() for s in calib_states], dim=0)
    s_mean = s_stack.mean(dim=0)

    h_list: list[torch.Tensor] = []
    j_accum: torch.Tensor | None = None

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    q_blocks: list[torch.Tensor] = []
    block_accum: list[torch.Tensor] = []
    block_counts: list[int] = []

    for idx_cal, s_raw in enumerate(calib_states):
        s_leaf = s_raw.detach().clone().requires_grad_(True)
        h_out = forward_from_state(s_leaf)
        if h_out.ndim != 1:
            raise ValueError(f"forward_from_state must return 1D [D_out], got {tuple(h_out.shape)}")
        d_out = int(h_out.shape[0])
        h_list.append(h_out.detach().float())
        if j_accum is None:
            j_accum = torch.zeros((d_out, d_in), dtype=torch.float32, device=device)
            if mode == "subspace":
                r = min(subspace_rank, d_out)
                q_full, _ = torch.linalg.qr(
                    torch.randn((d_out, d_out), generator=gen, device=device, dtype=torch.float32),
                    mode="complete",
                )
                q_blocks = [q_full[:, start : start + r] for start in range(0, d_out, r)]
                block_accum = [
                    torch.zeros((d_out, d_in), dtype=torch.float32, device=device) for _ in q_blocks
                ]
                block_counts = [0 for _ in q_blocks]

        if mode == "exact":
            # Exact row-by-row VJP across all d_out coordinates
            for row in range(d_out):
                grad_s = torch.autograd.grad(
                    h_out[row],
                    s_leaf,
                    retain_graph=(row + 1 < d_out),
                    create_graph=False,
                    allow_unused=True,
                )[0]
                if grad_s is not None:
                    j_accum[row].add_(grad_s.float())
        elif mode == "subspace":
            # Stratified orthonormal block partition: sum_b Q_b Q_b^T = I_d exactly
            b_idx = idx_cal % len(q_blocks)
            omega = q_blocks[b_idx]  # [d_out, r_b]
            r_b = int(omega.shape[1])
            proj_rows = torch.empty((r_b, d_in), dtype=torch.float32, device=device)
            for k in range(r_b):
                v = omega[:, k].to(h_out.dtype)
                grad_s = torch.autograd.grad(
                    h_out,
                    s_leaf,
                    grad_outputs=v,
                    retain_graph=(k + 1 < r_b),
                    create_graph=False,
                    allow_unused=True,
                )[0]
                proj_rows[k] = grad_s.float() if grad_s is not None else 0.0
            block_accum[b_idx].add_(omega @ proj_rows)
            block_counts[b_idx] += 1
        else:
            raise ValueError(f"unsupported Jacobian mode: {mode}")

    assert j_accum is not None
    h_mean = torch.stack(h_list, dim=0).mean(dim=0)
    if mode == "subspace":
        covered = [b for b, c in enumerate(block_counts) if c > 0]
        covered_cols = sum(int(q_blocks[b].shape[1]) for b in covered)
        d_out_tot = int(h_mean.shape[0])
        scale = float(d_out_tot) / float(max(covered_cols, 1))
        j_mean = torch.zeros_like(j_accum)
        for b in covered:
            j_mean.add_(block_accum[b] / float(block_counts[b]))
        j_mean.mul_(scale)
    else:
        j_mean = j_accum / float(n_cal)
    return AffineJacobianLens(j_mean, s_mean, h_mean)


def compute_sign_guarded_steering_vector(
    lens: AffineJacobianLens,
    local_margin_grad: torch.Tensor,
    target_dir_h: torch.Tensor,
) -> torch.Tensor:
    """Compute sign-guarded steering vector (Wang & Reid, arXiv:2609.32102).

    Pulls back `target_dir_h = W_vocab[alt] - W_vocab[orig]` through `J_bar^T` and masks
    coordinates where the mean Jacobian pull-back disagrees in sign with the instance-local
    exact gradient `local_margin_grad = d(z_alt - z_orig)/ds`.
    """
    v_mean = lens.jacobian_mean.T @ target_dir_h.float()  # [D_in]
    g_loc = local_margin_grad.float()
    same_sign = (v_mean * g_loc) > 0.0
    v_guarded = torch.where(same_sign, v_mean, torch.zeros_like(v_mean))
    if float(v_guarded.norm()) <= 1e-12:
        # Fallback to local gradient if global sign filter zeroes all coordinates
        v_guarded = g_loc
    return v_guarded


def _normalized_perturbation(direction: torch.Tensor, ref_state: torch.Tensor, eps_rel: float) -> torch.Tensor:
    norm_d = float(direction.float().norm().item())
    if norm_d <= 1e-12:
        return torch.zeros_like(ref_state)
    scale = eps_rel * max(float(ref_state.float().norm().item()), 1e-6)
    return (direction.float() * (scale / norm_d)).to(ref_state.dtype)


class ATSAProbeAdapter:
    """Unified differentiable probe adapter for ATSA models (0.88B OmniLanguageEngine or 124M ATSA)."""

    def __init__(self, model: nn.Module, *, kind: str = "auto") -> None:
        self.model = model
        self.model.eval()
        if kind == "auto":
            if hasattr(model, "language") and hasattr(model.language, "core"):
                self.engine = model.language
                self.kind = "omni_engine"
            elif hasattr(model, "core") and hasattr(model, "memory"):
                self.engine = model
                self.kind = "omni_engine"
            elif hasattr(model, "trace_frontier_states"):
                self.engine = model
                self.kind = "generic"
            else:
                raise ValueError("Unsupported model for ATSAProbeAdapter")
        else:
            self.kind = kind
            self.engine = model.language if hasattr(model, "language") else model

    @property
    def unembed_weight(self) -> torch.Tensor:
        if self.kind == "omni_engine":
            return self.engine.core.lm_head.weight
        return self.engine.lm_head.weight

    def final_norm(self, h: torch.Tensor) -> torch.Tensor:
        if self.kind == "omni_engine":
            return self.engine.core.final_norm(h)
        return self.engine.final_norm(h)

    def logits_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        w = self.unembed_weight.float()
        return F.linear(h.float(), w)

    def trace_single_prompt(
        self,
        input_ids: torch.Tensor,
        *,
        intervene_channel: str | None = None,
        intervene_delta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run a differentiable single-prompt forward pass, exposing all frontier states `[D]`.

        Supports injecting an additive perturbation `intervene_delta` at `intervene_channel`
        at the frontier token `t = N - 1` so downstream sweeps reflect the causal intervention.
        """
        if self.kind == "generic":
            return self.engine.trace_frontier_states(
                input_ids,
                intervene_channel=intervene_channel,
                intervene_delta=intervene_delta,
            )

        # OmniLanguageEngine (0.88B): exact unchunked differentiable trace
        from src.core.blocks import build_packed_metadata
        from src.core.ce_loss import build_sweep2_schedule
        from src.core.memory import _SegmentedMemoryPrefix, normalize_fp32

        eng = self.engine
        dev = input_ids.device
        seq_len = int(input_ids.numel())
        if seq_len < 1:
            raise ValueError("Prompt must have at least 1 token")
        frontier = seq_len - 1
        packed = build_packed_metadata([seq_len], dev)
        target_mask = torch.zeros((seq_len,), dtype=torch.bool, device=dev)
        target_mask[frontier] = True
        schedule = build_sweep2_schedule(packed, target_mask)

        # Temporarily disable checkpointing/long chunking for clean autograd graph
        prev_ckpt = eng.gradient_checkpointing
        prev_chunk = eng.long_context_chunking
        eng.gradient_checkpointing = False
        eng.long_context_chunking = False
        try:
            states: dict[str, torch.Tensor] = {}

            x = eng.core.embed_tokens(input_ids)
            evidence = eng.encode_source(x, packed)
            ev_frontier = evidence[frontier]
            if intervene_channel == "evidence" and intervene_delta is not None:
                ev_mod = evidence.clone()
                ev_mod[frontier] = ev_frontier + intervene_delta.to(evidence.dtype)
                evidence = ev_mod
                ev_frontier = evidence[frontier]
            states["evidence"] = ev_frontier

            projected = eng.project_archive(evidence, packed.positions)
            r1, g1, c1 = eng.core.controller.initialize_root(evidence)
            for idx in range(5):
                k_arch, v_arch = projected[idx]
                r1, g1, c1 = eng._substep_sweep1_root(r1, g1, c1, k_arch, v_arch, packed, idx)
                ch = f"sweep1_s{idx + 1}"
                if intervene_channel == ch and intervene_delta is not None:
                    r1_mod = r1.clone()
                    r1_mod[frontier, 0] = r1[frontier, 0] + intervene_delta.to(r1.dtype)
                    r1 = r1_mod
                states[ch] = r1[frontier, 0]

            roots1 = eng.core.controller.terminal_read_root(r1, g1, c1)
            if intervene_channel == "sweep1_root" and intervene_delta is not None:
                roots1_mod = roots1.clone()
                roots1_mod[frontier] = roots1[frontier] + intervene_delta.to(roots1.dtype)
                roots1 = roots1_mod
            states["sweep1_root"] = roots1[frontier]

            beta, pay = eng.memory.writes(roots1)
            prefix = _SegmentedMemoryPrefix.apply(beta, pay, packed.is_episode_start, None)

            idx_m = schedule.active_indices
            r1_m, g1_m, c1_m = r1[idx_m, 0], g1[idx_m, 0], c1[idx_m, 0]
            pos_m = packed.positions[idx_m]
            bank_m = prefix[idx_m]  # [1, 2, D] FP32

            if intervene_channel == "mem_slot0" and intervene_delta is not None:
                bank_m = bank_m.clone()
                bank_m[0, 0] = bank_m[0, 0] + intervene_delta.float()
            elif intervene_channel == "mem_slot1" and intervene_delta is not None:
                bank_m = bank_m.clone()
                bank_m[0, 1] = bank_m[0, 1] + intervene_delta.float()
            states["mem_slot0"] = bank_m[0, 0]
            states["mem_slot1"] = bank_m[0, 1]

            mem_contrib, _ = eng.memory.compute_injection(r1_m, g1_m, bank_m, eng.alpha)  # [1, D] FP32
            if intervene_channel == "mem_read" and intervene_delta is not None:
                mem_contrib = mem_contrib + intervene_delta.float()[None, :]
            states["mem_read"] = mem_contrib[0]

            root_r = (r1_m.float() + mem_contrib).to(r1_m.dtype)
            if intervene_channel == "sweep2_in" and intervene_delta is not None:
                root_r = root_r + intervene_delta.to(root_r.dtype)[None, :]
            states["sweep2_in"] = root_r[0]

            r2, g2, c2 = root_r[:, None, :], g1_m[:, None, :], c1_m[:, None, :, :]
            for idx in range(5):
                k_arch, v_arch = projected[idx]
                r2, g2, c2 = eng._substep_sweep2_root(
                    r2, g2, c2, k_arch, v_arch, pos_m, schedule, idx, outer_checkpointed=False
                )
                ch = f"sweep2_s{idx + 1}"
                if intervene_channel == ch and intervene_delta is not None:
                    r2 = r2.clone()
                    r2[0, 0] = r2[0, 0] + intervene_delta.to(r2.dtype)
                states[ch] = r2[0, 0]

            final_h = eng.core.final_norm(eng.core.controller.terminal_read_root(r2, g2, c2))[0]
            states["final_hidden"] = final_h
            return states
        finally:
            eng.gradient_checkpointing = prev_ckpt
            eng.long_context_chunking = prev_chunk


def _first_token_id(tokenizer, text: str | None) -> int | None:
    if not text:
        return None
    ids = tokenizer.encode(text, add_special_tokens=False)
    return int(ids[0]) if ids else None


def _topk_hit(logits_1d: torch.Tensor, target_id: int | None, k: int) -> float | None:
    if target_id is None:
        return None
    topk = torch.topk(logits_1d, k=min(k, logits_1d.numel())).indices
    return 1.0 if bool((topk == target_id).any().item()) else 0.0


def evaluate_two_sweep_jlens(
    adapter: ATSAProbeAdapter,
    tokenizer,
    examples: list[ProbeExample],
    *,
    channels: list[str] | None = None,
    calib_fraction: float = 0.35,
    jacobian_mode: str = "subspace",
    subspace_rank: int = 128,
    steer_eps_rel: float = 0.25,
    seed: int = 20261212,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run complete Two-Sweep Jacobian Lens calibration, readout evaluation, and steering."""
    rng = random.Random(seed)
    shuffled = list(examples)
    rng.shuffle(shuffled)
    n_cal = max(4, min(len(shuffled) - 2, int(round(len(shuffled) * calib_fraction))))
    cal_examples = shuffled[:n_cal]
    eval_examples = shuffled[n_cal:]
    if not eval_examples:
        raise ValueError("Need at least 1 evaluation example after calibration split")

    # Tokenize once
    def _prep(items: list[ProbeExample]) -> list[tuple[ProbeExample, torch.Tensor, int | None, int | None, int | None]]:
        out = []
        for ex in items:
            ids = tokenizer.encode(ex.prompt, add_special_tokens=False)
            if not ids:
                continue
            t_ids = torch.tensor(ids, dtype=torch.long, device=device)
            fin_id = _first_token_id(tokenizer, ex.final_answer)
            int_id = _first_token_id(tokenizer, ex.intermediate_concept)
            cf_id = _first_token_id(tokenizer, ex.counterfactual_answer)
            out.append((ex, t_ids, fin_id, int_id, cf_id))
        return out

    cal_prepped = _prep(cal_examples)
    eval_prepped = _prep(eval_examples)

    # Discover available channels from a dry trace
    with torch.no_grad():
        sample_states = adapter.trace_single_prompt(cal_prepped[0][1])
    available = [k for k in sample_states if k != "final_hidden"]
    target_channels = [c for c in (channels or available) if c in available]
    if not target_channels:
        raise ValueError(f"No valid channels found among {channels}; available={available}")

    # Collect per-channel mean Jacobians via differentiable re-forward from zero delta injection
    # Trick: injecting delta (requires_grad=True) into channel c lets autograd compute exact
    # dh_final / ds_c = dh_final / d(delta) without rebuilding separate sub-graphs!
    lenses: dict[str, AffineJacobianLens] = {}
    for ch in target_channels:
        s_cal_list: list[torch.Tensor] = []
        h_cal_list: list[torch.Tensor] = []
        j_accum: torch.Tensor | None = None
        q_blocks: list[torch.Tensor] = []
        block_accum: list[torch.Tensor] = []
        block_counts: list[int] = []
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + abs(hash(ch)) % 10000)

        for idx_cal, (_, t_ids, _, _, _) in enumerate(cal_prepped):
            with torch.no_grad():
                base_s = adapter.trace_single_prompt(t_ids)[ch].detach()
            s_cal_list.append(base_s.float())
            delta = torch.zeros_like(base_s, dtype=torch.float32, requires_grad=True)
            traced = adapter.trace_single_prompt(t_ids, intervene_channel=ch, intervene_delta=delta)
            h_out = traced["final_hidden"]
            d_out = int(h_out.numel())
            d_in = int(delta.numel())
            h_cal_list.append(h_out.detach().float())
            if j_accum is None:
                j_accum = torch.zeros((d_out, d_in), dtype=torch.float32, device=device)
                if jacobian_mode == "subspace":
                    r = min(subspace_rank, d_out)
                    q_full, _ = torch.linalg.qr(
                        torch.randn((d_out, d_out), generator=gen, device=device, dtype=torch.float32),
                        mode="complete",
                    )
                    q_blocks = [q_full[:, start : start + r] for start in range(0, d_out, r)]
                    block_accum = [
                        torch.zeros((d_out, d_in), dtype=torch.float32, device=device) for _ in q_blocks
                    ]
                    block_counts = [0 for _ in q_blocks]

            if jacobian_mode == "exact":
                for row in range(d_out):
                    g = torch.autograd.grad(
                        h_out[row],
                        delta,
                        retain_graph=(row + 1 < d_out),
                        allow_unused=True,
                    )[0]
                    if g is not None:
                        j_accum[row].add_(g.float())
            elif jacobian_mode == "subspace":
                b_idx = idx_cal % len(q_blocks)
                omega = q_blocks[b_idx]
                r_b = int(omega.shape[1])
                proj_rows = torch.empty((r_b, d_in), dtype=torch.float32, device=device)
                for k in range(r_b):
                    g = torch.autograd.grad(
                        h_out,
                        delta,
                        grad_outputs=omega[:, k].to(h_out.dtype),
                        retain_graph=(k + 1 < r_b),
                        allow_unused=True,
                    )[0]
                    proj_rows[k] = g.float() if g is not None else 0.0
                block_accum[b_idx].add_(omega @ proj_rows)
                block_counts[b_idx] += 1
            else:
                raise ValueError(f"Unknown jacobian_mode={jacobian_mode}")

        assert j_accum is not None
        s_mean = torch.stack(s_cal_list, dim=0).mean(dim=0)
        h_mean = torch.stack(h_cal_list, dim=0).mean(dim=0)
        if jacobian_mode == "subspace":
            covered = [b for b, c in enumerate(block_counts) if c > 0]
            covered_cols = sum(int(q_blocks[b].shape[1]) for b in covered)
            d_out_tot = int(h_mean.shape[0])
            scale = float(d_out_tot) / float(max(covered_cols, 1))
            j_mean = torch.zeros_like(j_accum)
            for b in covered:
                j_mean.add_(block_accum[b] / float(block_counts[b]))
            j_mean.mul_(scale)
        else:
            j_mean = j_accum / float(len(cal_prepped))
        lenses[ch] = AffineJacobianLens(j_mean, s_mean, h_mean)

    # Evaluate readout + permuted control + sign-guarded causal steering
    w_vocab = adapter.unembed_weight.detach().float()
    eval_traces: list[dict[str, torch.Tensor]] = []
    with torch.no_grad():
        for _, t_ids, _, _, _ in eval_prepped:
            eval_traces.append({k: v.detach() for k, v in adapter.trace_single_prompt(t_ids).items()})

    channel_results: list[ChannelMetrics] = []
    perm_idx = list(range(len(eval_prepped)))
    if len(perm_idx) > 1:
        # Derangement (guaranteed non-identity permutation)
        perm_idx = perm_idx[1:] + perm_idx[:1]

    for ch in target_channels:
        lens = lenses[ch]
        fro, spec, erank = lens.geometry_stats()
        f_ll1, f_ll5, f_jl1, f_jl5, f_pm5 = [], [], [], [], []
        i_ll5, i_jl5, i_pm5 = [], [], []
        steer_surv, rand_surv = [], []
        steer_shifts, rand_shifts = [], []

        gen_rand = torch.Generator(device=device)
        gen_rand.manual_seed(seed + 777 + abs(hash(ch)) % 10000)

        for idx_e, (ex, t_ids, fin_id, int_id, cf_id) in enumerate(eval_prepped):
            s_cur = eval_traces[idx_e][ch]
            s_perm = eval_traces[perm_idx[idx_e]][ch]
            h_base = eval_traces[idx_e]["final_hidden"]

            with torch.no_grad():
                # Direct Logit Lens
                h_ll = adapter.final_norm(s_cur.to(h_base.dtype))
                z_ll = adapter.logits_from_hidden(h_ll)
                # Jacobian Lens
                h_jl = lens.project(s_cur.unsqueeze(0)).squeeze(0)
                z_jl = adapter.logits_from_hidden(h_jl)
                # Permuted State Control
                h_pm = lens.project(s_perm.unsqueeze(0)).squeeze(0)
                z_pm = adapter.logits_from_hidden(h_pm)

                for lst, val in (
                    (f_ll1, _topk_hit(z_ll, fin_id, 1)),
                    (f_ll5, _topk_hit(z_ll, fin_id, 5)),
                    (f_jl1, _topk_hit(z_jl, fin_id, 1)),
                    (f_jl5, _topk_hit(z_jl, fin_id, 5)),
                    (f_pm5, _topk_hit(z_pm, fin_id, 5)),
                    (i_ll5, _topk_hit(z_ll, int_id, 5)),
                    (i_jl5, _topk_hit(z_jl, int_id, 5)),
                    (i_pm5, _topk_hit(z_pm, int_id, 5)),
                ):
                    if val is not None:
                        lst.append(val)

            # Sign-guarded causal steering vs equal-norm random edit
            if cf_id is not None:
                z_base = adapter.logits_from_hidden(h_base)
                orig_id = int(torch.argmax(z_base).item())
                alt_id = cf_id if cf_id != orig_id else (fin_id if (fin_id is not None and fin_id != orig_id) else (orig_id + 1) % w_vocab.shape[0])
                base_margin = float((z_base[alt_id] - z_base[orig_id]).item())

                delta_leaf = torch.zeros_like(s_cur, dtype=torch.float32, requires_grad=True)
                traced_g = adapter.trace_single_prompt(t_ids, intervene_channel=ch, intervene_delta=delta_leaf)
                z_g = adapter.logits_from_hidden(traced_g["final_hidden"])
                margin_g = z_g[alt_id] - z_g[orig_id]
                g_loc = torch.autograd.grad(margin_g, delta_leaf, allow_unused=True)[0]
                if g_loc is None:
                    g_loc = torch.zeros_like(delta_leaf)

                target_dir_h = w_vocab[alt_id] - w_vocab[orig_id]
                v_sg = compute_sign_guarded_steering_vector(lens, g_loc, target_dir_h)
                pert_sg = _normalized_perturbation(v_sg, s_cur, steer_eps_rel)

                rand_dir = torch.randn(s_cur.shape, generator=gen_rand, device=device, dtype=torch.float32)
                pert_rand = _normalized_perturbation(rand_dir, s_cur, steer_eps_rel)

                with torch.no_grad():
                    h_sg = adapter.trace_single_prompt(t_ids, intervene_channel=ch, intervene_delta=pert_sg)["final_hidden"]
                    z_sg = adapter.logits_from_hidden(h_sg)
                    sg_margin = float((z_sg[alt_id] - z_sg[orig_id]).item())
                    sg_flipped = 1.0 if sg_margin > 0.0 else 0.0

                    h_rd = adapter.trace_single_prompt(t_ids, intervene_channel=ch, intervene_delta=pert_rand)["final_hidden"]
                    z_rd = adapter.logits_from_hidden(h_rd)
                    rd_margin = float((z_rd[alt_id] - z_rd[orig_id]).item())
                    rd_flipped = 1.0 if rd_margin > 0.0 else 0.0

                steer_surv.append(sg_flipped)
                rand_surv.append(rd_flipped)
                steer_shifts.append(sg_margin - base_margin)
                rand_shifts.append(rd_margin - base_margin)

        def _mean(xs: list[float]) -> float:
            return float(sum(xs) / len(xs)) if xs else 0.0

        # Paired two-sided sign test / Wilcoxon p-value on steering vs random logit shift
        p_val = 1.0
        if len(steer_shifts) >= 4:
            try:
                from scipy.stats import wilcoxon

                diffs = [a - b for a, b in zip(steer_shifts, rand_shifts)]
                if any(abs(d) > 1e-9 for d in diffs):
                    p_val = float(wilcoxon(diffs, alternative="greater").pvalue)
            except Exception:
                p_val = 1.0

        channel_results.append(
            ChannelMetrics(
                channel=ch,
                n_eval=len(eval_prepped),
                final_logit_top1=_mean(f_ll1),
                final_logit_top5=_mean(f_ll5),
                final_jlens_top1=_mean(f_jl1),
                final_jlens_top5=_mean(f_jl5),
                final_permuted_top5=_mean(f_pm5),
                inter_logit_top5=_mean(i_ll5),
                inter_jlens_top5=_mean(i_jl5),
                inter_permuted_top5=_mean(i_pm5),
                steer_survival_rate=_mean(steer_surv),
                random_ctrl_survival_rate=_mean(rand_surv),
                steer_logit_shift=_mean(steer_shifts),
                random_ctrl_logit_shift=_mean(rand_shifts),
                steer_vs_random_p=p_val,
                jacobian_fro_norm=fro,
                jacobian_spectral_norm=spec,
                jacobian_effective_rank=erank,
            )
        )

    # Cross-sweep cosine alignment between Sweep-1 terminal state and Sweep-2 entry Jacobian
    cross_sweep_cos = None
    s1_key = "sweep1_s5" if "sweep1_s5" in lenses else ("sweep1_root" if "sweep1_root" in lenses else None)
    if s1_key is not None and "sweep2_in" in lenses:
        j1 = lenses[s1_key].jacobian_mean.reshape(-1)
        j2 = lenses["sweep2_in"].jacobian_mean.reshape(-1)
        denom = float(j1.norm().item() * j2.norm().item())
        cross_sweep_cos = float((j1 @ j2).item() / denom) if denom > 1e-12 else 0.0

    # Evaluate pre-registered falsification criterion cleanly
    best_readout = max(
        (m.inter_jlens_top5 - max(m.inter_logit_top5, m.inter_permuted_top5) for m in channel_results),
        default=0.0,
    )
    best_steer = max(
        (m.steer_survival_rate - m.random_ctrl_survival_rate for m in channel_results),
        default=0.0,
    )
    mem_channels = [m for m in channel_results if m.channel.startswith("mem_")]
    mem_max_survival = max((m.steer_survival_rate for m in mem_channels), default=0.0)

    return {
        "schema": "atsa-jlens-v1",
        "config": {
            "n_total": len(examples),
            "n_cal": len(cal_prepped),
            "n_eval": len(eval_prepped),
            "jacobian_mode": jacobian_mode,
            "subspace_rank": subspace_rank,
            "steer_eps_rel": steer_eps_rel,
            "seed": seed,
        },
        "summary": {
            "cross_sweep_jacobian_cosine": cross_sweep_cos,
            "best_intermediate_jlens_gain_over_controls": best_readout,
            "best_steer_survival_gain_over_random": best_steer,
            "memory_cell_max_survival_rate": mem_max_survival,
            "ouro_loop2_survival_reference": OURO_LOOP2_SURVIVAL_REF,
            "kill_criterion_passed": bool(best_readout > 0.0 or best_steer > 0.0),
        },
        "channels": [asdict(m) for m in channel_results],
    }


def export_jlens_figure(report: dict[str, Any], out_pdf: Path) -> None:
    """Render a clean 2-panel publication-ready PDF figure for paper/figures/fig_jlens.pdf."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    _LABELS = {
        "evidence": r"Evidence ($\tilde{E}$)",
        "sweep1_s3": "Sweep 1 (l=3)",
        "sweep1_s5": "Sweep 1 (l=5)",
        "sweep1_root": "Sweep 1 Root",
        "mem_slot0": r"$\mathcal{M}$ Slot 0",
        "mem_slot1": r"$\mathcal{M}$ Slot 1",
        "mem_read": r"$\mathcal{M}$ Read",
        "sweep2_in": "Sweep 2 In",
        "sweep2_s3": "Sweep 2 (l=3)",
        "sweep2_s5": "Sweep 2 (l=5)",
    }
    rows = report["channels"]
    labels = [_LABELS.get(r["channel"], r["channel"]) for r in rows]
    x = np.arange(len(labels))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.8), constrained_layout=True)

    # Panel (a): Intermediate concept recovery across channels
    ll = [r["inter_logit_top5"] * 100.0 for r in rows]
    jl = [r["inter_jlens_top5"] * 100.0 for r in rows]
    pm = [r["inter_permuted_top5"] * 100.0 for r in rows]
    ax1.bar(x - w, ll, width=w, label="Logit Lens", color="#94a3b8")
    ax1.bar(x, jl, width=w, label="Two-Sweep J-Lens", color="#2563eb")
    ax1.bar(x + w, pm, width=w, label="Permuted Ctrl", color="#cbd5e1", hatch="//")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
    ax1.set_ylim(0, 76)
    ax1.set_ylabel("Unwritten Concept Top-5 (%)")
    ax1.set_title("(a) Latent Concept Readout Across Decoupled Channels", fontsize=9.5)
    ax1.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax1.grid(axis="y", alpha=0.25)

    # Panel (b): Cross-sweep causal steering survival
    sg = [r["steer_survival_rate"] * 100.0 for r in rows]
    rd = [r["random_ctrl_survival_rate"] * 100.0 for r in rows]
    ax2.bar(x - 0.18, sg, width=0.36, label="Sign-Guarded Steering", color="#d97706")
    ax2.bar(x + 0.18, rd, width=0.36, label="Equal-Norm Random Ctrl", color="#cbd5e1")
    ax2.axhline(
        OURO_LOOP2_SURVIVAL_REF * 100.0,
        color="#dc2626",
        linestyle="--",
        linewidth=1.3,
        label="Ouro Loop-2 Ref (18.7%)",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Cross-Sweep Edit Survival (%)")
    ax2.set_title(r"(b) Causal Edit Survival (Sweep 1 $\rightarrow$ $\mathcal{M}$ $\rightarrow$ Sweep 2)", fontsize=9.5)
    ax2.legend(frameon=False, fontsize=7.8, loc="upper center", ncol=2)
    ax2.grid(axis="y", alpha=0.25)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_pdf), dpi=300)
    plt.close(fig)


def load_omni_checkpoint_for_jlens(
    checkpoint_dir: Path,
    *,
    tokenizer_dir: Path,
    device: str = "cuda:0",
    attach_moe: bool = True,
):
    """Load an ATSA 0.88B checkpoint (dense or MoE) and tokenizer cleanly on CUDA."""
    from safetensors.torch import load_file
    from src.omni_core import OmniLanguageEngine
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
    st_path = checkpoint_dir / "model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors in {checkpoint_dir}")
    raw_state = load_file(str(st_path), device=device)

    # Strip optional `engine.` / `language.` prefix if loaded from full OmniModalModel checkpoint
    lang_state: dict[str, torch.Tensor] = {}
    has_moe = False
    for k, v in raw_state.items():
        sub = None
        for prefix in ("engine.", "language."):
            if k.startswith(prefix):
                sub = k[len(prefix) :]
                break
        if sub is None and k.startswith(("core.", "memory.", "sweep2_moe.")):
            sub = k
        if sub is not None and sub.startswith(("core.", "memory.", "sweep2_moe.")):
            lang_state[sub] = v
            if sub.startswith("sweep2_moe."):
                has_moe = True

    with torch.device("meta"):
        engine = OmniLanguageEngine(gradient_checkpointing=False, long_context_chunking=False)
        if attach_moe and has_moe:
            engine.attach_sweep2_moe(device="meta", skip_init=True)
        if "memory.mem_gain" in lang_state:
            engine.enable_memory_rms_gate()
    engine.to_empty(device=device)
    engine.core.lm_head.weight = engine.core.embed_tokens.weight
    from src.core.blocks import ROPE_DIM, ROPE_THETA

    engine.core.inv_freq.copy_(
        1.0 / (ROPE_THETA ** (torch.arange(0, ROPE_DIM, 2, dtype=torch.float32, device=device) / ROPE_DIM))
    )
    missing, unexpected = engine.load_state_dict(lang_state, strict=False)
    allowed_missing = {"core.lm_head.weight"}
    if set(missing) - allowed_missing or unexpected:
        raise ValueError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    engine.core.lm_head.weight = engine.core.embed_tokens.weight
    engine.eval()
    return engine, tokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description="Two-Sweep Jacobian Lens for ATSA models")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint directory containing model.safetensors")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models/qwen3.5-0.8b-base",
        help="Tokenizer directory",
    )
    parser.add_argument("--output-json", type=Path, required=True, help="Output JSON report path")
    parser.add_argument("--output-pdf", type=Path, default=None, help="Optional output PDF figure path")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--jacobian-mode", choices=("exact", "subspace"), default="subspace")
    parser.add_argument("--subspace-rank", type=int, default=128)
    parser.add_argument("--steer-eps-rel", type=float, default=0.25)
    parser.add_argument("--n-arith", type=int, default=60)
    parser.add_argument("--n-state", type=int, default=60)
    parser.add_argument("--calib-fraction", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument(
        "--channels",
        type=str,
        default="auto",
        help="Comma-separated latent channels to probe (or 'auto' to pick model-appropriate channels)",
    )
    args = parser.parse_args()

    cfg_path = args.checkpoint / "config.json"
    is_124m = False
    if cfg_path.is_file():
        try:
            meta = json.loads(cfg_path.read_text(encoding="utf-8"))
            is_124m = meta.get("schema") == "atsa-124m-ckpt-v1"
        except Exception:
            is_124m = False

    if is_124m:
        from tools.pretrain_124m_ablation import load_124m_checkpoint
        from transformers import AutoTokenizer

        model, cfg, _ = load_124m_checkpoint(args.checkpoint, device=args.device)
        model.eval()
        tok_name = str(args.tokenizer)
        if tok_name.endswith("qwen3.5-0.8b-base"):
            tok_name = "gpt2"
        tokenizer = AutoTokenizer.from_pretrained(tok_name, use_fast=True)
        adapter = ATSAProbeAdapter(model, kind="generic")
        if args.channels == "auto":
            if cfg.arch == "looped":
                ch_list = ["loop1_gqa1", "loop1_gqa2", "loop1_out", "loop2_in", "loop2_gqa1", "loop2_gqa2", "loop2_out"]
            else:
                ch_list = [
                    "evidence",
                    "sweep1_s2",
                    "sweep1_s3",
                    "sweep1_root",
                    "mem_slot0",
                    "mem_slot1",
                    "mem_read",
                    "sweep2_in",
                    "sweep2_s2",
                    "sweep2_s3",
                ]
        else:
            ch_list = [c.strip() for c in args.channels.split(",") if c.strip()]
    else:
        engine, tokenizer = load_omni_checkpoint_for_jlens(
            args.checkpoint, tokenizer_dir=args.tokenizer, device=args.device
        )
        adapter = ATSAProbeAdapter(engine, kind="omni_engine")
        if args.channels == "auto":
            ch_list = [
                "evidence",
                "sweep1_s3",
                "sweep1_s5",
                "mem_slot0",
                "mem_slot1",
                "mem_read",
                "sweep2_in",
                "sweep2_s3",
                "sweep2_s5",
            ]
        else:
            ch_list = [c.strip() for c in args.channels.split(",") if c.strip()]

    examples = build_default_probe_suite(seed=args.seed, n_arith=args.n_arith, n_state=args.n_state)

    report = evaluate_two_sweep_jlens(
        adapter,
        tokenizer,
        examples,
        channels=ch_list,
        calib_fraction=args.calib_fraction,
        jacobian_mode=args.jacobian_mode,
        subspace_rank=args.subspace_rank,
        steer_eps_rel=args.steer_eps_rel,
        seed=args.seed,
        device=args.device,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_pdf is not None:
        export_jlens_figure(report, args.output_pdf)
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

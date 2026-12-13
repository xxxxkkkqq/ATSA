# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CPU-safe unit tests for tools/atsa_jlens.py (Two-Sweep Jacobian Lens)."""

from __future__ import annotations

from pathlib import Path
import tempfile

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from tools.atsa_jlens import (
    ATSAProbeAdapter,
    ProbeExample,
    build_default_probe_suite,
    compute_mean_jacobian_from_traces,
    compute_sign_guarded_steering_vector,
    evaluate_two_sweep_jlens,
    export_jlens_figure,
)


class _ToyTokenizer:
    """Minimal word-level tokenizer for deterministic CPU unit testing."""

    def __init__(self, vocab: list[str]) -> None:
        self._tok2id = {w: i for i, w in enumerate(vocab)}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        toks = text.strip().split()
        return [self._tok2id.get(t, 0) for t in toks]


class _ToyTwoSweepModel(nn.Module):
    """Toy two-sweep ATSA-like model where Sweep 2 rotates MemoryCell states via an orthogonal map."""

    def __init__(self, vocab_size: int = 32, hidden_dim: int = 16, seed: int = 42) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        # Orthogonal rotation between Sweep-1/MemoryCell latent basis and output basis
        q, _ = torch.linalg.qr(torch.randn(hidden_dim, hidden_dim, generator=gen))
        self.register_buffer("rot_mem_to_out", q)
        self.final_norm = nn.Identity()

    def trace_frontier_states(
        self,
        input_ids: torch.Tensor,
        *,
        intervene_channel: str | None = None,
        intervene_delta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        embs = self.embed(input_ids)  # [N, D]
        ev = embs[-1]
        if intervene_channel == "evidence" and intervene_delta is not None:
            ev = ev + intervene_delta.to(ev.dtype)

        # Sweep 1 compresses prefix tokens into rotated coordinates (so raw Logit Lens fails!)
        s1_root = (embs.mean(dim=0) @ self.rot_mem_to_out.T)
        if intervene_channel == "sweep1_root" and intervene_delta is not None:
            s1_root = s1_root + intervene_delta.to(s1_root.dtype)

        # Exclusive prefix memory stores rotated earlier concept directly
        mem0 = (embs[0] @ self.rot_mem_to_out.T)
        if intervene_channel == "mem_slot0" and intervene_delta is not None:
            mem0 = mem0 + intervene_delta.to(mem0.dtype)

        # Sweep 2 un-rotates mem0 + s1_root back to output embedding basis
        s2_in = 0.2 * s1_root + 0.8 * mem0
        if intervene_channel == "sweep2_in" and intervene_delta is not None:
            s2_in = s2_in + intervene_delta.to(s2_in.dtype)

        final_h = s2_in @ self.rot_mem_to_out + 0.05 * ev
        return {
            "evidence": ev,
            "sweep1_root": s1_root,
            "mem_slot0": mem0,
            "sweep2_in": s2_in,
            "final_hidden": final_h,
        }


def test_exact_and_subspace_mean_jacobian_recover_linear_map() -> None:
    torch.manual_seed(0)
    d = 12
    true_j = torch.randn(d, d)
    bias = torch.randn(d)
    calib = [torch.randn(d) for _ in range(6)]

    lens_exact = compute_mean_jacobian_from_traces(
        lambda s: s @ true_j.T + bias, calib, mode="exact"
    )
    assert torch.allclose(lens_exact.jacobian_mean, true_j, atol=1e-5)

    # Full-rank subspace mode (r = d) must also recover true_j identically
    lens_sub = compute_mean_jacobian_from_traces(
        lambda s: s @ true_j.T + bias, calib, mode="subspace", subspace_rank=d
    )
    assert torch.allclose(lens_sub.jacobian_mean, true_j, atol=1e-4)

    # Low-rank stratified subspace mode (r = d // 4, n_cal >= 4) must be unbiased & exact on constant J
    calib8 = [torch.randn(d) for _ in range(8)]
    lens_low = compute_mean_jacobian_from_traces(
        lambda s: s @ true_j.T + bias, calib8, mode="subspace", subspace_rank=d // 4
    )
    assert torch.allclose(lens_low.jacobian_mean, true_j, atol=1e-4)

    x_test = torch.randn(4, d)
    pred = lens_exact.project(x_test)
    expected = x_test @ true_j.T + bias
    assert torch.allclose(pred, expected, atol=1e-5)


def test_sign_guarded_steering_masks_conflicting_coordinates() -> None:
    d = 8
    eye = torch.eye(d)
    lens = compute_mean_jacobian_from_traces(lambda s: s, [torch.zeros(d)], mode="exact")
    assert torch.allclose(lens.jacobian_mean, eye, atol=1e-6)

    target_dir = torch.tensor([1.0, -2.0, 3.0, -4.0, 0.5, 0.5, -1.0, 2.0])
    # Flip signs on odd indices in local gradient
    local_grad = torch.tensor([1.0, 2.0, 3.0, 4.0, 0.5, -0.5, -1.0, -2.0])
    v_sg = compute_sign_guarded_steering_vector(lens, local_grad, target_dir)
    # Matching indices {0, 2, 4, 6} kept; conflicting {1, 3, 5, 7} zeroed
    assert v_sg[0].item() == pytest.approx(1.0)
    assert v_sg[1].item() == pytest.approx(0.0)
    assert v_sg[2].item() == pytest.approx(3.0)
    assert v_sg[3].item() == pytest.approx(0.0)
    assert v_sg[6].item() == pytest.approx(-1.0)
    assert v_sg[7].item() == pytest.approx(0.0)


def test_default_probe_suite_determinism_and_structure() -> None:
    s1 = build_default_probe_suite(seed=123, n_arith=10, n_state=10)
    s2 = build_default_probe_suite(seed=123, n_arith=10, n_state=10)
    assert len(s1) == 40
    assert s1 == s2
    suites = {ex.suite for ex in s1}
    assert suites == {"two_hop", "arithmetic", "state_tracking"}
    assert all(ex.intermediate_concept is not None and ex.counterfactual_answer is not None for ex in s1)


def test_end_to_end_jlens_beats_controls_on_rotated_memory_and_exports_pdf() -> None:
    vocab = [f"tok{i}" for i in range(24)]
    tok = _ToyTokenizer(vocab)
    model = _ToyTwoSweepModel(vocab_size=len(vocab), hidden_dim=16, seed=7)
    # Make embeddings orthonormal so top-1 readout is crisp after un-rotation
    with torch.no_grad():
        q, _ = torch.linalg.qr(torch.randn(len(vocab), 16, generator=torch.Generator().manual_seed(99)))
        model.embed.weight.copy_(q)

    # First token encodes both the latent intermediate & target concept in rotated mem_slot0
    examples = []
    for i in range(16):
        target_tok = vocab[i % 16]
        cf_tok = vocab[(i + 5) % 16]
        examples.append(
            ProbeExample(
                prompt=f"{target_tok} tok20 tok21",
                suite="synthetic",
                final_answer=target_tok,
                intermediate_concept=target_tok,
                counterfactual_answer=cf_tok,
            )
        )

    adapter = ATSAProbeAdapter(model, kind="generic")
    report = evaluate_two_sweep_jlens(
        adapter,
        tok,
        examples,
        channels=["evidence", "sweep1_root", "mem_slot0", "sweep2_in"],
        calib_fraction=0.4,
        jacobian_mode="exact",
        steer_eps_rel=2.0,
        seed=11,
        device="cpu",
    )

    by_ch = {row["channel"]: row for row in report["channels"]}
    mem_row = by_ch["mem_slot0"]
    # J-lens un-rotates mem_slot0 cleanly -> beats both Logit Lens and permuted control!
    assert mem_row["inter_jlens_top5"] > mem_row["inter_permuted_top5"]
    assert mem_row["inter_jlens_top5"] >= mem_row["inter_logit_top5"]
    # Sign-guarded steering through mem_slot0 beats equal-norm random edits!
    assert mem_row["steer_survival_rate"] > mem_row["random_ctrl_survival_rate"]
    assert mem_row["steer_logit_shift"] > mem_row["random_ctrl_logit_shift"]
    assert report["summary"]["kill_criterion_passed"] is True

    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "fig_jlens.pdf"
        export_jlens_figure(report, pdf_path)
        assert pdf_path.is_file() and pdf_path.stat().st_size > 2000

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for Frontier CPT checkpoint loading and stream configuration."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from src import cpt_streams
from src.cpt_streams import DEFAULT_EOS_ID
from src.omni_optimizer import resume_config_with_rounding
from stages.stage2_omni_sft.train_frontier_cpt_var_k import (
    _build_cpt_bucket_stream,
    _cpt_resume_config,
    _load_cpt_language_state,
    _validate_cpt_mix_ratios,
)


class _GateEngine(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = torch.nn.Module()
        self.core.controller = torch.nn.Module()
        self.core.controller.loop_query_embed = torch.nn.Parameter(
            torch.zeros((2, 2), dtype=torch.bfloat16)
        )
        self.regular = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.bfloat16))

    def promote_precision_gates_fp32(self) -> int:
        p = self.core.controller.loop_query_embed
        p.data = p.data.float()
        return p.numel()


def test_frontier_checkpoint_fp32_gate_is_promoted_before_load() -> None:
    engine = _GateEngine()
    exact = torch.tensor([[1.000123, -2.000123], [3.000123, -4.000123]], dtype=torch.float32)
    missing, unexpected, promoted = _load_cpt_language_state(
        engine,
        {
            "core.controller.loop_query_embed": exact,
            "regular": torch.ones((2, 2), dtype=torch.bfloat16),
        },
    )
    assert missing == []
    assert unexpected == []
    assert promoted == exact.numel()
    assert engine.core.controller.loop_query_embed.dtype == torch.float32
    torch.testing.assert_close(engine.core.controller.loop_query_embed, exact, rtol=0.0, atol=0.0)


def test_frontier_exact_resume_allows_only_the_tied_head_to_be_missing() -> None:
    engine = _GateEngine()
    engine.core.embed_tokens = torch.nn.Embedding(3, 2)
    engine.core.lm_head = torch.nn.Linear(2, 3, bias=False)
    engine.core.lm_head.weight = engine.core.embed_tokens.weight
    saved = dict(engine.named_parameters())
    missing, _, _ = _load_cpt_language_state(engine, saved, exact_resume=True)
    assert missing == ["core.lm_head.weight"]
    del saved["regular"]
    with pytest.raises(RuntimeError, match="regular"):
        _load_cpt_language_state(engine, saved, exact_resume=True)


def test_frontier_replay_mixture_ratios_are_probabilities() -> None:
    _validate_cpt_mix_ratios(
        replay_ratio=0.10,
        sft_v3_ratio=0.05,
        old_pt_ratio=0.0,
        anchor_ratio=0.25,
    )
    with pytest.raises(ValueError, match="finite values"):
        _validate_cpt_mix_ratios(replay_ratio=-0.1, sft_v3_ratio=0.0, old_pt_ratio=0.0, anchor_ratio=0.0)
    with pytest.raises(ValueError, match="exceeding 1.0"):
        _validate_cpt_mix_ratios(replay_ratio=0.7, sft_v3_ratio=0.4, old_pt_ratio=0.0, anchor_ratio=0.0)


def test_frontier_resume_preserves_optimizer_rounding_and_raw_manifest() -> None:
    legacy = {"seed": 13}
    restored = resume_config_with_rounding(legacy)
    assert restored == {"seed": 13, "bf16_stochastic_round": False}
    # The raw manifest is still needed to compare with the optimizer checkpoint.
    assert legacy == {"seed": 13}
    for enabled in (False, True):
        config = _cpt_resume_config(Namespace(seed=13, bf16_stochastic_round=enabled))
        assert resume_config_with_rounding(config)["bf16_stochastic_round"] is enabled
    with pytest.raises(ValueError, match="bf16_stochastic_round"):
        resume_config_with_rounding({"bf16_stochastic_round": "false"})


@pytest.mark.parametrize("skip_tokens", [0, 6])
def test_frontier_bucket_resume_restores_original_offset_and_next_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_tokens: int
) -> None:
    eos = DEFAULT_EOS_ID
    np.asarray([1, 2, eos, 3, eos], dtype=np.uint32).tofile(tmp_path / "train0.bin")
    np.asarray([4, 5, eos, 6, 7, eos, 8, eos], dtype=np.uint32).tofile(tmp_path / "train1.bin")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"train_shards": [{"file": "train0.bin"}, {"file": "train1.bin"}]}), encoding="utf-8"
    )
    monkeypatch.setattr(cpt_streams, "_pack_pt_docs_to_gpu", lambda docs, _dev: [doc.tolist() for doc in docs])
    cpu = torch.device("cpu")
    original = _build_cpt_bucket_stream(tmp_path, eos_id=eos, seed=13, skip_tokens=skip_tokens)
    original.next_batch(cpu, seq_len=6)
    saved = original.state_dict()

    if skip_tokens:
        with pytest.raises(ValueError, match="inventory changed across resume"):
            _build_cpt_bucket_stream(tmp_path, eos_id=eos, seed=13, skip_tokens=0).load_state_dict(saved)

    # Exact resume passes no fresh stream offset. The saved inventory determines the bucket order.
    restored = _build_cpt_bucket_stream(tmp_path, eos_id=eos, seed=13, skip_tokens=0, state=saved)
    assert restored.state_dict() == saved
    for length in (6, 12, 6):
        assert restored.next_batch(cpu, seq_len=length) == original.next_batch(cpu, seq_len=length)

    invalid = {**saved, "inventory": {**saved["inventory"], "resume_shard": -1}}
    with pytest.raises(ValueError, match="inventory changed across resume"):
        _build_cpt_bucket_stream(tmp_path, eos_id=eos, seed=13, skip_tokens=0, state=invalid)

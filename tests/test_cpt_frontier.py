# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for Frontier CPT checkpoint loading and stream configuration."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src import cpt_streams
from src.cpt_streams import DEFAULT_EOS_ID
from src.omni_optimizer import resume_config_with_rounding
from stages.stage2_omni_sft import train_frontier_cpt_var_k as trainer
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


def test_pt_windows_cover_every_prediction_across_shards_and_resume(tmp_path: Path) -> None:
    rng = np.random.default_rng(73)
    data = rng.integers(0, 100, size=193, dtype=np.uint32)
    shards = []
    for i, part in enumerate(np.split(data, [12, 84, 85])):
        name = f"shard{i}.bin"
        part.tofile(tmp_path / name)
        shards.append({"file": name})
    (tmp_path / "manifest.json").write_text(json.dumps({"train_shards": shards}))
    stream = cpt_streams.ShardTokenStream(tmp_path, seq_len=11)
    start = 0
    for length in [11, *rng.integers(1, 51, size=80)]:
        expected = [data[(start + i) % len(data)] for i in range(length + 1)]
        np.testing.assert_array_equal(stream.next_chunk(length), expected)
        start += length
    legacy = stream.state_dict()
    legacy.pop("shared_boundary")
    legacy.update(shard_i=0, offset=12)
    stream.load_state_dict(legacy)
    np.testing.assert_array_equal(stream.next_chunk(), data[11:23])


def test_no_dropped_lookahead_documents_or_short_tails(tmp_path: Path, monkeypatch) -> None:
    eos = DEFAULT_EOS_ID
    data = np.arange(65539, dtype=np.uint32)
    data[-1] = eos
    path = tmp_path / "train.bin"
    data.tofile(path)
    (tmp_path / "manifest.json").write_text(json.dumps({"train_shards": [{"file": path.name}]}))
    bucket = cpt_streams.BucketedDocumentStream(tmp_path, skip_tokens=7)
    docs = [bucket._pop_fitting(65536, 65536) for _ in range(2)]
    docs.sort(key=lambda x: x[0])
    assert docs[0][-1] == docs[1][0]
    np.testing.assert_array_equal(np.concatenate([docs[0], docs[1][1:]]), data)
    monkeypatch.setattr(cpt_streams, "_pack_pt_docs_to_gpu", lambda docs, dev: docs[0])
    anchor = cpt_streams.AnchorPaperStream(path)
    first = anchor.next_batch(torch.device("cpu"), seq_len=65536)
    state = anchor.state_dict()
    second = anchor.next_batch(torch.device("cpu"), seq_len=128)
    assert first[-1] == second[0]
    np.testing.assert_array_equal(np.concatenate([first, second[1:]]), data)
    anchor.load_state_dict(state)
    np.testing.assert_array_equal(anchor.next_batch(torch.device("cpu"), seq_len=128), second)
    state.pop("shared_boundary")
    state["within_offset"] = 512
    anchor.load_state_dict(state)
    np.testing.assert_array_equal(anchor.next_batch(torch.device("cpu"), seq_len=12), data[511:523])

    # Force a later, smaller document to be chosen before the first one.
    other = tmp_path / "small.bin"
    np.array([1, 2, 3, eos, 4, eos, 5, 6, eos], dtype=np.uint32).tofile(other)
    (tmp_path / "manifest.json").write_text(json.dumps({"train_shards": [{"file": other.name}]}))
    stream = cpt_streams.BucketedDocumentStream(tmp_path, num_curriculum_bands=1, seed=3)
    assert stream.buckets[8192][0][2] > 2
    assert stream._pop_fitting(8192, 2)[0] == 4
    restored = cpt_streams.BucketedDocumentStream(tmp_path, num_curriculum_bands=1, seed=3)
    restored.load_state_dict(stream.state_dict())
    assert sorted(restored._pop_fitting(8192, 4)[0] for _ in range(2)) == [1, 5]


def test_cpt_validation_matches_flat_token_mean_and_restores_state(monkeypatch) -> None:
    engine = _GateEngine().eval()
    engine.core.embed_tokens = torch.nn.Embedding(17, 6)
    engine.long_context_chunking = True
    engine.source_checkpoint_group = 4
    engine.sweep2_num_loops = 3
    engine.sweep2_early_stop_eps = 0.03
    def set_chunking(enabled, **kwargs):
        engine.long_context_chunking = enabled

    engine.configure_long_context_chunking = set_chunking
    engine.forward_packed = lambda packed, sched, input_ids: engine.core.embed_tokens(input_ids)
    monkeypatch.setattr(cpt_streams, "build_packed_metadata", lambda lengths, dev: lengths)
    monkeypatch.setattr(
        trainer, "build_sweep2_schedule", lambda packed, mask, **kw: SimpleNamespace(loss_subindices=mask)
    )
    monkeypatch.setattr(
        trainer, "sharded_tied_ce_loss", lambda h, y, w: (torch.nn.functional.cross_entropy(h @ w.T, y), 0)
    )
    dev = torch.device("cpu")
    rng = np.random.default_rng(31)
    chunks = [rng.integers(0, 17, size=n) for n in (8, 73, 5, 47)]
    chunks.append(np.zeros(12, dtype=np.int64))
    _, mask = cpt_streams.build_eos_isolated_pt_batch(torch.zeros(9), 0, dev)
    assert not mask.any()
    pairs = [(a, b) for seq in chunks for a, b in zip(seq, seq[1:]) if a != 0]
    x, y = torch.tensor(pairs).T
    w = engine.core.embed_tokens.weight.detach().double()
    reference = torch.nn.functional.cross_entropy(w[x] @ w.T, y)
    result = trainer.evaluate_val_multi_k(engine, chunks, dev, eos_id=0)
    assert result["val_loss_k1"] == pytest.approx(reference.item(), abs=1e-5)
    assert engine.sweep2_num_loops == 3 and engine.sweep2_early_stop_eps == 0.03
    assert engine.long_context_chunking and not engine.training

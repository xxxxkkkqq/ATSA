# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Grouped rollout caches against independent per-row copies."""

import random

import pytest
import torch

from src.omni_sweep_decode import SweepDecodeCache


def test_repeated_archive_rows_and_shared_sensory_state():
    # Only the tensor copies need exercising here. Build the state after a
    # selection directly so this check also runs without CUDA model weights.
    rng = random.Random(1423)
    gen = torch.Generator().manual_seed(1423)
    for repeats in (1, 2, 3, 6):
        cache = SweepDecodeCache.__new__(SweepDecodeCache)
        cache._original_batch_size = 5
        cache.capacity = 47
        lengths = [1, 19, 4, 32, 11]
        selected = [3, 0, 3, *rng.choices(range(5), k=2)]
        cache.cache_rows = torch.tensor(selected, dtype=torch.int32)
        cache.lengths = torch.tensor([lengths[i] for i in selected], dtype=torch.int32)
        cache._maximum_length = max(lengths)
        cache.memory_state = torch.randn((len(selected), 2, 1024), generator=gen)
        shape = (5, cache.capacity, 2, 256)
        archives = [torch.randn(shape, generator=gen, dtype=torch.bfloat16) for _ in range(10)]
        cache.keys, cache.values = archives[:5], archives[5:]
        cache._has_sensory = True
        cache.sensory_batch_idx = torch.tensor([4, 1, 4, 0, 3], dtype=torch.int32)
        cache.sensory_seqlens = torch.tensor([6, 0, 6, 8, 1], dtype=torch.int32)
        cache.sensory_min_pos = torch.tensor([11, 0, 11, 1, 2])
        banks = {}
        for name in ('_s1_k', '_s1_v', '_s2_k', '_s2_v'):
            banks[name] = torch.randn((5, 8, 2, 128), generator=gen, dtype=torch.bfloat16)
            setattr(cache, name, banks[name])
        expected = {}
        for name in ('lengths', 'memory_state', 'sensory_batch_idx', 'sensory_seqlens', 'sensory_min_pos'):
            expected[name] = torch.stack([row for row in getattr(cache, name) for _ in range(repeats)])
        order = [i for i in selected for _ in range(repeats)]
        cache.repeat_interleave(repeats)
        assert cache.capacity == 47
        assert cache.cache_rows.tolist() == (selected if repeats == 1 else list(range(len(order))))
        for name, value in expected.items():
            torch.testing.assert_close(getattr(cache, name), value, rtol=0, atol=0)
        for name, bank in banks.items():
            assert getattr(cache, name) is bank
        if repeats == 1:
            assert all(a is b for a, b in zip(cache.keys + cache.values, archives, strict=True))
            continue
        cache._reserve(48)
        assert cache.capacity >= 48
        for actual, original in zip(cache.keys + cache.values, archives, strict=True):
            assert actual.is_contiguous() and actual.shape == (len(order), cache.capacity, 2, 256)
            for dst, src in enumerate(order):
                length = lengths[src]
                assert torch.equal(actual[dst, :length], original[src, :length])
                actual[dst, length].fill_(dst)
            assert [actual[i, lengths[src], 0, 0].item() for i, src in enumerate(order)] == list(range(len(order)))


def _copy_rows(cache, order):
    """Route source/memory snapshots and copy every physical KV row by hand."""
    sw = cache.sweeps
    snapshots = [cache.snapshot_slot(i) for i in order]
    for arrays in (sw.keys, sw.values):
        for index, archive in enumerate(arrays):
            arrays[index] = torch.stack([archive[s.cache_row] for s in snapshots])
    cache.restore_snapshots(snapshots)
    sw._original_batch_size = len(order)
    sw.cache_rows = torch.arange(len(order), device=cache.device, dtype=torch.int32)


def _compare_state(actual, reference):
    torch.testing.assert_close(actual.mutable_tensors(), reference.mutable_tensors(), rtol=0, atol=0)
    current, expected = actual.sweeps, reference.sweeps
    assert current.capacity == expected.capacity
    assert torch.equal(current.cache_rows, expected.cache_rows)
    lengths = current.lengths.tolist()
    for a, b in zip(current.keys + current.values, expected.keys + expected.values, strict=True):
        for row, length in enumerate(lengths):
            assert torch.equal(a[row, :length], b[row, :length])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA incremental decode required')
def test_grouped_prefill_reorder_and_continuation_match_row_copies():
    from src.omni_inference import inference_context
    from src.rl_v3.rollout import EngineDecodeCache
    from tests.test_moe_upcycle import _adaptive_engine
    from tests.test_omni_decode import LanguageOnlyOmni

    device = torch.device('cuda:0')
    rng = random.Random(837)
    prompts = [rng.choices(range(256), k=n) for n in (1, 257, 14, 254)]
    engine = _adaptive_engine(device)
    with inference_context(LanguageOnlyOmni(engine)):
        actual = EngineDecodeCache(engine, max_new_tokens=4)
        reference = EngineDecodeCache(engine, max_new_tokens=4)
        initial = reference.prefill_grouped(prompts, 1)
        order = [i for i in range(len(prompts)) for _ in range(3)]
        _copy_rows(reference, order)
        logits = actual.prefill_grouped(prompts, 3)
        assert torch.equal(logits, torch.stack([initial[i] for i in order]))
        _compare_state(actual, reference)
        tokens = torch.tensor(rng.sample(range(256), len(order)), device=device)
        assert torch.equal(actual.step(tokens), reference.step(tokens))

        selected = [7, 4, 1, 7, 9]
        actual.select(torch.tensor(selected, device=device))
        actual.source.repeat_interleave(2)
        actual.sweeps.repeat_interleave(2)
        order = [i for i in selected for _ in range(2)]
        _copy_rows(reference, order)
        _compare_state(actual, reference)
        # Different continuations for sibling rows must survive a capacity increase.
        chunks = [rng.choices(range(256), k=i + 2) for i in range(len(order))]
        previous = actual.sweeps.capacity
        assert torch.equal(actual.append_tokens(chunks), reference.append_tokens(chunks))
        assert actual.sweeps.capacity > previous
        _compare_state(actual, reference)
        for _ in range(3):
            tokens = torch.tensor(rng.sample(range(256), len(order)), device=device)
            assert torch.equal(actual.step(tokens), reference.step(tokens))
            _compare_state(actual, reference)

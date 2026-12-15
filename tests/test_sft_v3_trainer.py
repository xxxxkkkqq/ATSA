from __future__ import annotations

import py_compile
import tempfile
from pathlib import Path

import numpy as np
import torch

from stages.stage2_omni_sft.train_sft_v3_var_k import (
    BinarySFTBucketReader,
    prepare_shifted_sft_tensors,
    token_weighted_micro_scales,
)


def test_token_weighted_micro_scales_exact_unbiased_reduction() -> None:
    scales = token_weighted_micro_scales([100, 300, 600])
    assert abs(sum(scales) - 1.0) < 1e-12
    assert abs(scales[0] - 0.1) < 1e-12
    assert abs(scales[1] - 0.3) < 1e-12
    assert abs(scales[2] - 0.6) < 1e-12
    assert token_weighted_micro_scales([0, 0]) == [0.0, 0.0]


def test_binary_sft_bucket_reader_and_shifted_tensors() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ep1_ids = np.array([10, 11, 12, 13], dtype=np.uint32)
        ep1_mask = np.array([0, 0, 1, 1], dtype=np.uint8)
        ep2_ids = np.array([20, 21, 22, 23, 24], dtype=np.uint32)
        ep2_mask = np.array([0, 1, 1, 1, 0], dtype=np.uint8)

        np.concatenate([ep1_ids, ep2_ids]).tofile(root / "b_2k.ids.bin")
        np.concatenate([ep1_mask, ep2_mask]).tofile(root / "b_2k.mask.bin")
        np.save(root / "b_2k.offsets.npy", np.array([0, 4, 9], dtype=np.int64))

        reader = BinarySFTBucketReader(root, buckets=("b_2k",), max_pack_tokens=10, seed=42)
        assert len(reader) == 2
        lengths, ids_np, mask_np = reader.next_packed_batch()
        assert sum(lengths) == 9
        inp, tgt, pm, out_lens = prepare_shifted_sft_tensors(
            lengths, ids_np, mask_np, torch.device("cpu")
        )
        assert out_lens == [n - 1 for n in lengths]
        assert inp.numel() == tgt.numel() == pm.numel() == 7
        assert int(pm.sum().item()) == 5


def test_sft_v3_scripts_compile_and_no_heldout_in_phase2b() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    py_compile.compile(str(repo_root / "tools/pack_sft_v3_tokens.py"), doraise=True)
    py_compile.compile(str(repo_root / "stages/stage2_omni_sft/train_sft_v3_var_k.py"), doraise=True)

    from tools.phase2b_sources import PHASE2B_SFT_SOURCE_IDS

    for forbidden in ("arxivmath-0626", "arxivmath-1026", "arxivlean-0926"):
        assert forbidden not in PHASE2B_SFT_SOURCE_IDS

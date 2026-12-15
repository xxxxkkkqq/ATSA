from __future__ import annotations

import json
import py_compile
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.omni_checkpoint import CHECKPOINT_SCHEMA
from stages.stage2_omni_sft.train_frontier_cpt_var_k import (
    DEFAULT_EOS_ID,
    ShardTokenStream,
    build_eos_isolated_pt_batch,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="build_packed_metadata requires CUDA")
def test_eos_isolated_pt_batch_splits_documents_and_masks_cross_doc_target() -> None:
    eos_id = DEFAULT_EOS_ID
    dev = torch.device("cuda")
    # Three documents: len 3, len 4, len 2 (total 9 tokens)
    inp = torch.tensor(
        [10, 11, eos_id, 20, 21, 22, eos_id, 30, 31],
        dtype=torch.long,
        device=dev,
    )
    batch, pred_mask = build_eos_isolated_pt_batch(inp, eos_id, dev)

    assert batch.cu_seqlens_i32.cpu().tolist() == [0, 3, 7, 9]
    assert batch.max_seqlen == 4
    assert batch.is_episode_start.cpu().tolist() == [True, False, False, True, False, False, False, True, False]
    # Positions at eos_id (indices 2 and 6) MUST NOT predict the next document's first token
    assert pred_mask.cpu().tolist() == [True, True, False, True, True, True, False, True, True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="build_packed_metadata requires CUDA")
def test_eos_isolated_pt_batch_single_doc_without_eos() -> None:
    dev = torch.device("cuda")
    inp = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long, device=dev)
    batch, pred_mask = build_eos_isolated_pt_batch(inp, DEFAULT_EOS_ID, dev)
    assert batch.cu_seqlens_i32.cpu().tolist() == [0, 5]
    assert pred_mask.all().item() is True


def test_shard_token_stream_fast_forward_matches_sequential() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        np.arange(0, 25, dtype=np.uint32).tofile(root / "train_000.bin")
        np.arange(100, 130, dtype=np.uint32).tofile(root / "train_001.bin")
        np.arange(200, 220, dtype=np.uint32).tofile(root / "train_002.bin")
        (root / "manifest.json").write_text(
            json.dumps(
                {
                    "train_shards": [
                        {"file": "train_000.bin"},
                        {"file": "train_001.bin"},
                        {"file": "train_002.bin"},
                    ]
                }
            ),
            encoding="utf-8",
        )

        seq_len = 8
        for skip in (0, 1, 3, 7, 11):
            s_ref = ShardTokenStream(root, seq_len=seq_len)
            s_ff = ShardTokenStream(root, seq_len=seq_len)
            for _ in range(skip):
                s_ref.next_chunk()
            s_ff.fast_forward(skip)
            assert np.array_equal(s_ref.next_chunk(), s_ff.next_chunk()), f"mismatch at skip={skip}"


def test_checkpoint_schema_and_py_compile() -> None:
    assert CHECKPOINT_SCHEMA == "omni-checkpoint-v1"
    repo_root = Path(__file__).resolve().parents[1]
    py_compile.compile(
        str(repo_root / "stages/stage2_omni_sft/train_frontier_cpt_var_k.py"),
        doraise=True,
    )
    py_compile.compile(
        str(repo_root / "tools/build_master_pt_cpt.py"),
        doraise=True,
    )


def test_loop_step_conditioning_zero_init_and_grad() -> None:
    from src.core.memory import Controller

    ctrl = Controller()
    assert ctrl.loop_step_embedding(0, torch.bfloat16) is None
    assert ctrl.loop_anchor_alpha(1) is None

    ctrl.enable_loop_step_conditioning(max_loops=8, init_anchor_alpha=0.25)
    for i in range(8):
        emb = ctrl.loop_step_embedding(i, torch.float32)
        alpha = ctrl.loop_anchor_alpha(i)
        assert emb is not None and torch.allclose(emb, torch.zeros_like(emb))
        assert alpha is not None and abs(float(alpha.item()) - 0.25) < 1e-5

    # Verify gradient flows through both loop_step_embed and loop_anchor_logit
    r = torch.randn(2, 1, 1024)
    r_anchor = torch.randn(2, 1, 1024)
    a1 = ctrl.loop_anchor_alpha(1)
    assert a1 is not None
    out = (1.0 - a1) * r + a1 * r_anchor + ctrl.loop_step_embedding(1, torch.float32)
    out.sum().backward()
    assert ctrl.loop_step_embed.grad is not None and ctrl.loop_step_embed.grad[1].abs().sum().item() > 0
    assert ctrl.loop_anchor_logit.grad is not None and ctrl.loop_anchor_logit.grad[1].abs().item() > 0

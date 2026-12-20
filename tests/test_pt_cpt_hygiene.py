from __future__ import annotations

import json
import py_compile
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.omni_checkpoint import CHECKPOINT_SCHEMA
from src.cpt_streams import (
    AnchorPaperStream,
    BucketedDocumentStream,
    DEFAULT_EOS_ID,
    OldPTReplayStream,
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


def test_bucketed_document_stream_state_roundtrip_and_fail_closed_inventory() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Two EOS-aligned documents; the first follows a partial resume boundary.
        np.asarray([11, DEFAULT_EOS_ID, 12, 13, DEFAULT_EOS_ID, 14, 15, DEFAULT_EOS_ID], dtype=np.uint32).tofile(root / "train.bin")
        (root / "manifest.json").write_text(
            json.dumps({"train_shards": [{"file": "train.bin"}]}), encoding="utf-8"
        )
        first = BucketedDocumentStream(root, skip_tokens=1, seed=9)
        first._pop_fitting(8192, 10)
        saved = first.state_dict()
        expected = first._pop_fitting(8192, 10)
        restored = BucketedDocumentStream(root, skip_tokens=1, seed=9)
        restored.load_state_dict(saved)
        np.testing.assert_array_equal(expected, restored._pop_fitting(8192, 10))
        bad = dict(saved)
        bad["inventory"] = dict(saved["inventory"], bucket_sizes={"8192": 999})
        with pytest.raises(ValueError, match="inventory"):
            restored.load_state_dict(bad)


def test_shard_token_stream_exact_state_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        np.arange(30, dtype=np.uint32).tofile(root / "train.bin")
        (root / "manifest.json").write_text(
            json.dumps({"train_shards": [{"file": "train.bin"}]}), encoding="utf-8"
        )
        first = ShardTokenStream(root, seq_len=6)
        first.next_chunk()
        saved = first.state_dict()
        expected = first.next_chunk()
        restored = ShardTokenStream(root, seq_len=6)
        restored.load_state_dict(saved)
        np.testing.assert_array_equal(expected, restored.next_chunk())
        changed = root / "changed"
        changed.mkdir()
        np.arange(31, dtype=np.uint32).tofile(changed / "train.bin")
        (changed / "manifest.json").write_text(
            json.dumps({"train_shards": [{"file": "train.bin"}]}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="inventory"):
            ShardTokenStream(changed, seq_len=6).load_state_dict(saved)


def test_anchor_stream_state_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        values = np.asarray([1, DEFAULT_EOS_ID, 2, 3, DEFAULT_EOS_ID, 4, 5, DEFAULT_EOS_ID], dtype=np.uint32)
        values.tofile(root / "anchor.bin")
        first = AnchorPaperStream(root / "anchor.bin", seed=13)
        saved = first.state_dict()
        expected = first._papers[first._paper_idx]
        restored = AnchorPaperStream(root / "anchor.bin", seed=13)
        restored.load_state_dict(saved)
        assert restored._papers[restored._paper_idx] == expected
        broken = dict(saved, seed=14)
        with pytest.raises(ValueError, match="seed"):
            restored.load_state_dict(broken)
        modified = root / "anchor-copy.bin"
        np.asarray([1, DEFAULT_EOS_ID, 2, 3, DEFAULT_EOS_ID, 4, 6, DEFAULT_EOS_ID], dtype=np.uint32).tofile(modified)
        tampered = dict(saved, path=str(modified))
        with pytest.raises(ValueError, match="content"):
            AnchorPaperStream(modified, seed=13).load_state_dict(tampered)
        with pytest.raises(ValueError, match="shard"):
            AnchorPaperStream(root / "anchor-copy.bin", seed=13).load_state_dict(tampered)


def test_old_pt_rng_state_roundtrip(tmp_path: Path) -> None:
    for idx in range(27):
        np.arange(32, dtype=np.uint32).tofile(tmp_path / f"train_{idx:02d}.bin")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"train_shards": [{"file": f"train_{idx:02d}.bin"} for idx in range(27)]}),
        encoding="utf-8",
    )
    first = OldPTReplayStream(tmp_path, seq_len=8, seed=21)
    saved = first.state_dict()
    expected = first.next_chunk()
    restored = OldPTReplayStream(tmp_path, seq_len=8, seed=21)
    restored.load_state_dict(saved)
    np.testing.assert_array_equal(expected, restored.next_chunk())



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

# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Host-only unit tests for Phase 3 RVQ speech dataset packing and Phase 4 RLVR."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import av
import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F

from src.omni_audio import AudioMerger
from src.omni_core import OmniLanguageEngine
from src.omni_data import OmniShardDataset, _collate_episodes_cpu, align_frames_to_active_indices
from src.omni_model import OmniModalModel
from src.omni_talker import RVQ_BOOKS, RVQ_VOCAB, TalkerBlock
from src.omni_vision import OmniVisionBranch
from src.rlvr_core import (
    HostWARPAnchorBuffer,
    compute_rloo_advantages,
    configure_phase4_rlvr_parameters,
    sharded_rloo_kl_loss,
    sharded_selected_logprobs,
    slerp_tensor,
)
from src.rlvr_verifiers import (
    compute_box_iou,
    extract_last_boxed,
    has_explicit_cot_leak,
    parse_predicted_bbox,
    score_verifiable_task,
    verify_bbox_grounding,
    verify_lean4_proof,
    verify_math_answer,
    verify_python_unit_tests,
    verify_short_qa_or_mcq,
)
from src.snac_codec import DEFAULT_SNAC_DIR, SNAC24kDecoder, parse_voiceassistant_snac
from tools import prepare_phase3_rvq_dataset as p3_prep
from tools import train_omni_modal as omni_trainer
from tools import train_omni_rlvr as rlvr_trainer
from tools.prepare_omni_dataset import EncodedEpisode, OmniEpisode, encode_causal_episode, load_omni_tokenizer


def _synthesize_wav_bytes(sample_rate: int = 16000, duration_s: float = 0.5) -> bytes:
    buf = io.BytesIO()
    num_samples = int(sample_rate * duration_s)
    t = np.linspace(0.0, duration_s, num_samples, endpoint=False, dtype=np.float32)
    pcm = (0.4 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with av.open(buf, mode="w", format="wav") as container:
        stream = container.add_stream("pcm_s16le", rate=sample_rate)
        frame = av.AudioFrame.from_ndarray(pcm[None, :], format="s16", layout="mono")
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buf.getvalue()


def _build_meta_omni_and_talker() -> tuple[OmniModalModel, nn.Module]:
    with torch.device("meta"):
        engine = OmniLanguageEngine()
        vision = OmniVisionBranch()
        audio = nn.Module()
        audio.encoder = nn.Linear(8, 8, dtype=torch.bfloat16)
        audio.merger = AudioMerger()
        omni = OmniModalModel(engine=engine, vision=vision, audio=audio)

        talker = nn.Module()
        talker.cond_proj = nn.Linear(1024, 768, bias=False, dtype=torch.bfloat16)
        talker.code_embeds = nn.ModuleList(
            [nn.Embedding(RVQ_VOCAB + 2, 768, dtype=torch.bfloat16) for _ in range(RVQ_BOOKS)]
        )
        talker.blocks = nn.ModuleList([TalkerBlock(768) for _ in range(2)])
        talker.depth_mlp = nn.ModuleList(
            [nn.Linear(768, RVQ_VOCAB, bias=False, dtype=torch.bfloat16) for _ in range(RVQ_BOOKS)]
        )
        talker.norm = nn.RMSNorm(768, eps=1e-6, dtype=torch.bfloat16)
        talker.mimi = nn.Linear(8, 8, dtype=torch.float32)
    return omni, talker


class Phase3RVQPipelineTests(unittest.TestCase):
    def test_parse_voiceassistant_snac_hierarchical_layout(self) -> None:
        raw = "# 10 20 30 31 21 32 33 # 11 22 34 35 23 36 37"
        parsed = parse_voiceassistant_snac(raw)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        c0, c1, c2 = parsed
        self.assertEqual(c0.tolist(), [10, 11])
        self.assertEqual(c1.tolist(), [20, 21, 22, 23])
        self.assertEqual(c2.tolist(), [30, 31, 32, 33, 34, 35, 36, 37])

        self.assertIsNone(parse_voiceassistant_snac(""))
        self.assertIsNone(parse_voiceassistant_snac("# 1 2 3"))
        self.assertIsNone(parse_voiceassistant_snac("# 1 2 3 4 5 6 4096"))

    def test_decode_audio_bytes_24khz_resampling(self) -> None:
        raw = _synthesize_wav_bytes(sample_rate=16000, duration_s=0.5)
        wav = p3_prep.decode_audio_bytes_24khz(raw)
        self.assertEqual(wav.dtype, np.float32)
        self.assertAlmostEqual(wav.shape[0], 12000, delta=256)
        self.assertLessEqual(float(np.max(np.abs(wav))), 1.0)

    def test_snac_decoder_deterministic_cpu_forward(self) -> None:
        if not (DEFAULT_SNAC_DIR / "pytorch_model.bin").is_file():
            self.skipTest("SNAC 24 kHz weights not present on /data")
        snac = SNAC24kDecoder.from_pretrained_dir(DEFAULT_SNAC_DIR, device="cpu")
        c0 = torch.tensor([[12, 34, 56]], dtype=torch.long)
        c1 = torch.tensor([[100, 101, 102, 103, 104, 105]], dtype=torch.long)
        c2 = torch.arange(12, dtype=torch.long).unsqueeze(0)
        wav1 = snac.decode([c0, c1, c2])
        wav2 = snac.decode([c0, c1, c2])
        self.assertEqual(tuple(wav1.shape), (1, 1, 3 * 2048))
        self.assertTrue(torch.equal(wav1, wav2))
        self.assertTrue(bool(torch.isfinite(wav1).all()))

    def test_align_frames_to_active_indices_monotonic_per_episode(self) -> None:
        pred_mask = torch.tensor(
            [
                False, False, True, True, True, False,
                False, False, False, True, True, True, True, False,
            ],
            dtype=torch.bool,
        )
        # Active indices correspond to episode roots {0, 6} union pred_mask positions {2, 3, 4, 9, 10, 11, 12}
        active_indices = torch.tensor([0, 2, 3, 4, 6, 9, 10, 11, 12], dtype=torch.long)
        cu = [0, 6, 14]
        align = align_frames_to_active_indices(active_indices, pred_mask, cu, [5, 3])
        self.assertEqual(tuple(align.shape), (8,))
        ep0_tok_pos = active_indices[align[:5]].tolist()
        ep1_tok_pos = active_indices[align[5:]].tolist()
        self.assertTrue(all(2 <= p <= 4 for p in ep0_tok_pos))
        self.assertEqual(ep0_tok_pos, sorted(ep0_tok_pos))
        self.assertTrue(all(9 <= p <= 12 for p in ep1_tok_pos))
        self.assertEqual(ep1_tok_pos, sorted(ep1_tok_pos))

    def test_phase3_writer_and_omnishard_dataset_roundtrip(self) -> None:
        tokenizer = load_omni_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "phase3-shards"
            writer = p3_prep.Phase3RVQDatasetWriter(
                out_dir, max_pack_tokens=512, max_pack_rvq_frames=128
            )
            for idx in range(3):
                ep_obj = OmniEpisode(
                    episode_id=f"tts/{idx}",
                    source_id="libritts-r-clean-100",
                    item_id=str(idx),
                    modality="talker",
                    messages=(
                        ("user", f"Read aloud sentence {idx}."),
                        ("assistant", f"This is spoken test sentence number {idx}."),
                    ),
                )
                enc = encode_causal_episode(tokenizer, ep_obj, split="train", max_tokens=256)
                f_len = 7 + idx * 3
                codes = torch.randint(0, RVQ_VOCAB, (f_len, RVQ_BOOKS), dtype=torch.int16)
                writer.add(enc, codes)

            dev_ep = encode_causal_episode(
                tokenizer,
                OmniEpisode(
                    episode_id="tts-dev/0",
                    source_id="libritts-r-dev-clean",
                    item_id="d0",
                    modality="talker",
                    messages=(("user", "Read aloud."), ("assistant", "Validation speech.")),
                ),
                split="dev",
                max_tokens=256,
            )
            writer.add(dev_ep, torch.randint(0, RVQ_VOCAB, (9, RVQ_BOOKS), dtype=torch.int16))
            manifest = writer.finalize()

            self.assertEqual(manifest["phase"], 3)
            self.assertEqual(manifest["splits"]["train"]["episodes"], 3)
            self.assertEqual(manifest["splits"]["train"]["rvq_frames"], 7 + 10 + 13)

            ds = OmniShardDataset(
                out_dir,
                split="train",
                max_batch_tokens=512,
                max_batch_rvq_frames=20,
                whisper_dir=None,
            )
            try:
                ep_batches = list(ds._iter_packed_episode_batches(shuffle=False, infinite=False))
                self.assertEqual(len(ep_batches), 2)
                total_frames = 0
                for ep_batch in ep_batches:
                    b = _collate_episodes_cpu(ep_batch, ds.media, pin_memory=False)
                    self.assertIsNotNone(b)
                    assert b is not None
                    f_b = int(b["target_codes"].shape[0])
                    total_frames += f_b
                    self.assertEqual(tuple(b["target_codes"].shape), (f_b, RVQ_BOOKS))
                    cu = [0]
                    for ln in b["lengths"]:
                        cu.append(cu[-1] + ln)
                    active_set = sorted(
                        set(cu[:-1]) | set(torch.nonzero(b["pred_mask"], as_tuple=False).flatten().tolist())
                    )
                    align = align_frames_to_active_indices(
                        torch.tensor(active_set, dtype=torch.long),
                        b["pred_mask"],
                        cu,
                        b["frame_lengths"],
                    )
                    self.assertEqual(tuple(align.shape), (f_b,))
                    self.assertEqual(int(b["talker_cu_seqlens"][-1].item()), f_b)
                    self.assertEqual(
                        int(b["is_frame_start"].sum().item()),
                        int(b["talker_cu_seqlens"].numel() - 1),
                    )
                self.assertEqual(total_frames, 30)
            finally:
                ds.close()

    def test_prepare_phase3_cli_dry_run_and_trainer_arg(self) -> None:
        args = p3_prep.build_parser().parse_args(["--dry-run", "--device", "cpu"])
        summary = p3_prep.prepare_phase3_dataset(args)
        self.assertTrue(summary["dry_run"])
        self.assertGreater(summary["source_shards"]["libritts-r-clean-100"], 0)
        self.assertGreater(summary["source_shards"]["voiceassistant-400k"], 0)

        t_args = omni_trainer.parse_args(
            [
                "--phase",
                "3",
                "--mode",
                "start",
                "--data-dir",
                "/tmp/p3",
                "--output-dir",
                "/tmp/p3-out",
                "--max-batch-rvq-frames",
                "8192",
                "--dry-run",
            ]
        )
        self.assertEqual(t_args.max_batch_rvq_frames, 8192)


class Phase4RLVRTests(unittest.TestCase):
    def test_explicit_cot_leak_zero_reward_enforcement(self) -> None:
        self.assertTrue(has_explicit_cot_leak("<think>hidden step</think> \\boxed{42}"))
        self.assertTrue(has_explicit_cot_leak("Answer: \\boxed{42}", token_ids=[10, 248068, 20]))
        self.assertTrue(has_explicit_cot_leak("Answer: \\boxed{42}", token_ids=[10, 248069, 20]))
        self.assertFalse(has_explicit_cot_leak("Let us think carefully: \\boxed{42}", token_ids=[10, 20]))

        task = {"verifier": "math", "gold_answer": "42"}
        self.assertEqual(score_verifiable_task(task, "<think>x</think>\\boxed{42}"), 0.0)
        self.assertEqual(score_verifiable_task(task, "\\boxed{42}", [248068, 12]), 0.0)
        self.assertEqual(score_verifiable_task(task, "\\boxed{42}", [12, 15]), 1.0)

    def test_math_and_short_qa_verifiers(self) -> None:
        self.assertEqual(extract_last_boxed("step 1 \\boxed{a} final \\boxed{\\frac{1+x}{2}}"), "\\frac{1+x}{2}")
        self.assertEqual(verify_math_answer("The result is \\boxed{\\frac{2}{4}}.", "0.5"), 1.0)
        self.assertEqual(verify_math_answer("\\boxed{(x + 1)^2}", "x^2 + 2x + 1"), 1.0)
        self.assertEqual(verify_math_answer("\\boxed{\\sqrt{8}}", "2\\sqrt{2}"), 1.0)
        self.assertEqual(verify_math_answer("\\boxed{17}", "18"), 0.0)

        self.assertEqual(verify_short_qa_or_mcq("The correct option is (C).", "C"), 1.0)
        self.assertEqual(verify_short_qa_or_mcq("B", "C"), 0.0)
        self.assertEqual(verify_short_qa_or_mcq("1,250.0", "1250"), 1.0)

    def test_bbox_grounding_iou_verifier(self) -> None:
        box = parse_predicted_bbox("Object at <|box_start|>(100,200),(500,600)<|box_end|>.")
        self.assertEqual(box, (0.1, 0.2, 0.5, 0.6))
        self.assertAlmostEqual(compute_box_iou((0.1, 0.2, 0.5, 0.6), (0.1, 0.2, 0.5, 0.6)), 1.0)
        self.assertEqual(
            verify_bbox_grounding("<|box_start|>(105,205),(495,595)<|box_end|>", [0.1, 0.2, 0.5, 0.6]),
            1.0,
        )
        self.assertEqual(
            verify_bbox_grounding("<|box_start|>(700,700),(900,900)<|box_end|>", [0.1, 0.2, 0.5, 0.6]),
            0.0,
        )

    def test_python_unit_test_sandbox_verifier(self) -> None:
        good_resp = "```python\ndef add_pair(a, b):\n    return a + b\n```"
        bad_resp = "```python\ndef add_pair(a, b):\n    return a - b\n```"
        hang_resp = "```python\nimport time\ndef add_pair(a, b):\n    time.sleep(5)\n    return a + b\n```"
        tests = "assert add_pair(3, 4) == 7\nassert add_pair(-1, 5) == 4"
        self.assertEqual(verify_python_unit_tests(good_resp, tests, python_bin=sys.executable), 1.0)
        self.assertEqual(verify_python_unit_tests(bad_resp, tests, python_bin=sys.executable), 0.0)
        self.assertEqual(
            verify_python_unit_tests(hang_resp, tests, python_bin=sys.executable, timeout_seconds=0.4),
            0.0,
        )

    def test_lean4_kernel_verifier_valid_vs_sorry_vs_type_error(self) -> None:
        valid_lean = "```lean4\ntheorem add_zero_right_nat (n : Nat) : n + 0 = n := by\n  rfl\n```"
        sorry_lean = "```lean4\ntheorem add_zero_right_nat (n : Nat) : n + 0 = n := by\n  sorry\n```"
        wrong_lean = "```lean4\ntheorem add_zero_right_nat (n : Nat) : n + 1 = n := by\n  rfl\n```"
        self.assertEqual(
            verify_lean4_proof(valid_lean, required_header="add_zero_right_nat"),
            1.0,
        )
        self.assertEqual(
            verify_lean4_proof(sorry_lean, required_header="add_zero_right_nat"),
            0.0,
        )
        self.assertEqual(
            verify_lean4_proof(wrong_lean, required_header="add_zero_right_nat"),
            0.0,
        )

    def test_rloo_advantages_unbiased_and_zero_variance_skip(self) -> None:
        adv_zero, has_sig_zero = compute_rloo_advantages([1.0, 1.0, 1.0, 1.0])
        self.assertFalse(has_sig_zero)
        self.assertTrue(torch.equal(adv_zero, torch.zeros(4)))

        adv, has_sig = compute_rloo_advantages([1.0, 0.0, 0.0, 0.0])
        self.assertTrue(has_sig)
        # Leave-one-out: A_0 = 1 - 0 = 1.0; A_{1..3} = 0 - 1/3 = -1/3 (no std division!)
        expected = torch.tensor([1.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], dtype=torch.float32)
        self.assertTrue(torch.allclose(adv, expected, atol=1e-6))
        self.assertAlmostEqual(float(adv.sum().item()), 0.0, places=6)

    def test_warp_slerp_and_host_anchor_buffer_roundtrip(self) -> None:
        v0 = torch.tensor([2.0, 0.0], dtype=torch.float32)
        v1 = torch.tensor([0.0, 2.0], dtype=torch.float32)
        mid = slerp_tensor(v0, v1, 0.5)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(mid).item()), 2.0, places=5)
        self.assertTrue(torch.allclose(mid, torch.tensor([2.0**0.5, 2.0**0.5]), atol=1e-5))

        tiny = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 2, bias=False))
        tiny[0].requires_grad_(False)
        init_w1 = tiny[1].weight.detach().clone()
        warp = HostWARPAnchorBuffer(tiny, ema_decay=0.5, slerp_alpha=0.5, pin_memory=False)
        self.assertEqual(warp.param_names, ["1.weight"])

        with torch.no_grad():
            tiny[1].weight.add_(2.0)
        live_w1 = tiny[1].weight.detach().clone()
        warp.update_ema(tiny)
        warp.refresh_slerp_anchor(alpha=0.5)

        warp.swap_in_anchor(tiny)
        self.assertFalse(torch.allclose(tiny[1].weight, live_w1))
        warp.restore_live_policy(tiny)
        self.assertTrue(torch.allclose(tiny[1].weight, live_w1))

        exported = warp.state_dict_tensors()
        warp2 = HostWARPAnchorBuffer(tiny, ema_decay=0.5, slerp_alpha=0.5, pin_memory=False)
        warp2.load_state_dict_tensors(exported)
        self.assertTrue(torch.allclose(warp2.init_weights["1.weight"], init_w1))
        self.assertTrue(torch.allclose(warp2.ema_weights["1.weight"], warp.ema_weights["1.weight"]))

        warp2.apply_final_pareto_slerp(tiny, alpha=0.75)
        expected_final = slerp_tensor(init_w1, warp2.ema_weights["1.weight"], 0.75)
        self.assertTrue(torch.allclose(tiny[1].weight, expected_final, atol=1e-6))

    def test_pillar4_workspace_parameter_isolation_partition(self) -> None:
        omni, talker = _build_meta_omni_and_talker()
        groups, trainable = configure_phase4_rlvr_parameters(
            omni,
            talker,
            lr=2e-6,
            source_lr_scale=0.2,
            lexical_lr_scale=0.0,
        )
        self.assertEqual([g["group_name"] for g in groups], ["latent_reasoning_core", "source_and_sensory_readers"])
        self.assertAlmostEqual(groups[0]["lr"], 2e-6)
        self.assertAlmostEqual(groups[1]["lr"], 4e-7)
        self.assertFalse(omni.engine.core.embed_tokens.weight.requires_grad)
        self.assertFalse(omni.engine.core.final_norm.weight.requires_grad)
        self.assertFalse(omni.vision.patch_embed.weight.requires_grad)
        self.assertFalse(omni.audio.encoder.weight.requires_grad)
        self.assertFalse(any(p.requires_grad for p in talker.parameters()))
        self.assertTrue(all(p.requires_grad for p in omni.engine.core.controller.parameters()))
        self.assertTrue(all(p.requires_grad for p in omni.engine.core.procedure.parameters()))
        self.assertTrue(all(p.requires_grad for p in omni.engine.memory.parameters()))
        self.assertEqual(len(trainable), sum(len(g["params"]) for g in groups))

    def test_local_verifiable_task_discovery_and_rlvr_cli_dry_run(self) -> None:
        tokenizer = load_omni_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            tasks_path = Path(tmp) / "tasks.jsonl"
            tasks_path.write_text(
                json.dumps({"task_id": "t0", "verifier": "math", "prompt": "What is 6*7?", "gold_answer": "42"})
                + "\n",
                encoding="utf-8",
            )
            it = rlvr_trainer.iter_local_verifiable_tasks(tokenizer, tasks_jsonl=tasks_path)
            first = next(it)
            self.assertEqual(first["task_id"], "t0")
            prefix_ids = rlvr_trainer.encode_prompt_prefix(tokenizer, first["prompt"], 128)
            self.assertGreater(len(prefix_ids), 5)

            rc = rlvr_trainer.main(
                [
                    "--mode",
                    "start",
                    "--output-dir",
                    str(Path(tmp) / "rlvr-out"),
                    "--tasks-jsonl",
                    str(tasks_path),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for sharded_rloo_kl_loss check")
    def test_sharded_rloo_kl_loss_matches_dense_fp32_forward_and_backward(self) -> None:
        torch.manual_seed(20261206)
        device = torch.device("cuda:0")
        n_tok = 9
        h_ref = torch.randn((n_tok, 1024), device=device, dtype=torch.bfloat16, requires_grad=True)
        w_ref = (torch.randn((248320, 1024), device=device, dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
        targets = torch.randint(0, 248320, (n_tok,), device=device, dtype=torch.long)
        adv = torch.tensor([1.0, 1.0, -0.5, -0.5, 0.75, -0.25, 0.5, -1.0, 0.25], device=device, dtype=torch.float32)

        old_lp = sharded_selected_logprobs(h_ref.detach(), targets, w_ref.detach(), shard_rows=4) - 0.08
        anc_lp = old_lp + 0.05

        # Dense FP32 reference
        logits = F.linear(h_ref, w_ref).float()
        logp = -F.cross_entropy(logits, targets, reduction="none")
        ratio = torch.exp((logp - old_lp).clamp(-20.0, 20.0))
        clipped = torch.clamp(ratio, 0.80, 1.28)
        surr = -torch.minimum(ratio * adv, clipped * adv)
        log_ref = (anc_lp - logp).clamp(-20.0, 20.0)
        kl_tok = torch.exp(log_ref) - log_ref - 1.0
        loss_ref = (surr + 0.03 * kl_tok).mean()
        loss_ref.backward()

        h_sh = h_ref.detach().clone().requires_grad_(True)
        w_sh = w_ref.detach().clone().requires_grad_(True)
        loss_sh, metrics = sharded_rloo_kl_loss(
            h_sh,
            targets,
            w_sh,
            old_lp,
            anc_lp,
            adv,
            eps_low=0.20,
            eps_high=0.28,
            kl_beta=0.03,
            shard_rows=3,
        )
        loss_sh.backward()

        self.assertAlmostEqual(float(loss_ref.item()), float(loss_sh.item()), places=5)
        self.assertGreaterEqual(metrics["kl_div"], 0.0)
        assert h_ref.grad is not None and h_sh.grad is not None
        assert w_ref.grad is not None and w_sh.grad is not None
        self.assertTrue(torch.allclose(h_ref.grad, h_sh.grad, atol=2e-3, rtol=2e-2))
        self.assertTrue(torch.allclose(w_ref.grad, w_sh.grad, atol=2e-3, rtol=2e-2))


if __name__ == "__main__":
    unittest.main()

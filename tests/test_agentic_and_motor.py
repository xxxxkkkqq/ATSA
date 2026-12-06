from __future__ import annotations

from pathlib import Path
import random
import tempfile
import time
import unittest

import torch

from src.agentic_rl import (
    DEFAULT_KNOWLEDGE_DB,
    OS_PERSONAS,
    TOOL_PROTOCOLS,
    AsyncMicroSandboxPool,
    HarnessSpec,
    OfflineKnowledgeSearch,
    ParametricVariantGenerator,
    parse_harness_action,
    render_harness_system_prompt,
    sample_harness_spec,
    score_agentic_episode,
    update_curriculum_difficulty,
)
from src.omni_motor import (
    MOTOR_BINS,
    MOTOR_ZERO_BIN,
    NUM_MOTOR_KEYS,
    ActionMotorHead,
    mulaw_dequantize_delta,
    mulaw_quantize_delta,
)
from src.rlvr_core import compute_rloo_advantages
from src.rlvr_verifiers import verify_math_answer


class Phase4BAgenticRLTests(unittest.TestCase):
    def test_harness_randomization_protocols_and_parsing(self) -> None:
        rng = random.Random(42)
        seen_protocols = set()
        seen_os = set()
        for _ in range(32):
            spec = sample_harness_spec(rng)
            seen_protocols.add(spec.protocol)
            seen_os.add(spec.os_persona)
            sys_prompt = render_harness_system_prompt(spec)
            self.assertIn(spec.run_tool_name, sys_prompt)
            self.assertIn(spec.search_tool_name, sys_prompt)
            self.assertIn(spec.submit_tool_name, sys_prompt)

        self.assertEqual(seen_protocols, set(TOOL_PROTOCOLS))
        self.assertEqual(seen_os, set(OS_PERSONAS))

        json_spec = HarnessSpec("json_function", "linux_posix", "exec_py", "kb_search", "final_submit")
        act_json = parse_harness_action(
            '{"tool": "exec_py", "code": "print(6 * 7)"}', json_spec
        )
        self.assertEqual(act_json.kind, "run_python")
        self.assertEqual(act_json.payload, "print(6 * 7)")

        xml_spec = HarnessSpec("xml_tag", "windows_powershell", "run_python", "search_docs", "submit_answer")
        act_xml = parse_harness_action(
            '<tool_call name="search_docs">Chinese remainder theorem</tool_call>', xml_spec
        )
        self.assertEqual(act_xml.kind, "search_docs")
        self.assertEqual(act_xml.payload, "Chinese remainder theorem")

        fence_spec = HarnessSpec("fenced_directive", "linux_posix", "python_sandbox", "lookup_reference", "finish_task")
        act_fence = parse_harness_action("```finish_task\n1729\n```", fence_spec)
        self.assertEqual(act_fence.kind, "submit_answer")
        self.assertEqual(act_fence.payload, "1729")

    def test_async_micro_sandbox_os_virtualization_and_concurrency(self) -> None:
        win_spec = HarnessSpec("json_function", "windows_powershell", "run_python", "search_docs", "submit_answer")
        lin_spec = HarnessSpec("json_function", "linux_posix", "run_python", "search_docs", "submit_answer")

        with AsyncMicroSandboxPool(max_workers=4) as pool:
            # Valid Windows workspace path write/read
            f_win_ok = pool.submit_python(
                "from pathlib import Path\n"
                "p = Path(r'C:\\Users\\Agent\\workspace\\out.txt')\n"
                "p.write_text('42')\n"
                "print(p.read_text())",
                win_spec,
            )
            # Unadapted POSIX path inside Windows persona must return realistic Windows error
            f_win_bad = pool.submit_python(
                "open('/workspace/out.txt', 'w').write('x')",
                win_spec,
            )
            # Valid Linux workspace execution
            f_lin_ok = pool.submit_python(
                "with open('/workspace/calc.txt', 'w') as f:\n    f.write(str(2**10))\n"
                "print(open('/workspace/calc.txt').read())",
                lin_spec,
            )
            self.assertEqual(f_win_ok.result(timeout=10.0), "42")
            self.assertIn("WinError 3", f_win_bad.result(timeout=10.0))
            self.assertEqual(f_lin_ok.result(timeout=10.0), "1024")

    def test_parametric_variant_generator_unique_and_exact(self) -> None:
        gen = ParametricVariantGenerator()
        for idx, family in enumerate(ParametricVariantGenerator.FAMILIES):
            v1 = gen.generate(seed=1000 + idx, family=family, difficulty=2)
            v2 = gen.generate(seed=2000 + idx, family=family, difficulty=3)
            self.assertNotEqual(v1.prompt, v2.prompt)
            self.assertEqual(
                score_agentic_episode(
                    submitted_answers=[v1.gold_answer],
                    gold_answer=v1.gold_answer,
                    num_searches=0,
                    assistant_turns=[v1.gold_answer],
                ),
                1.0,
            )
            self.assertEqual(
                score_agentic_episode(
                    submitted_answers=[str(int(v1.gold_answer) + 1)],
                    gold_answer=v1.gold_answer,
                    num_searches=0,
                    assistant_turns=["wrong"],
                ),
                0.0,
            )

    def test_non_negative_rloo_reward_eliminates_lazy_and_guessing_hacks(self) -> None:
        # Rollout 0: solved cleanly with 1 targeted search -> 0.98
        r_clean = score_agentic_episode(
            submitted_answers=["144"],
            gold_answer="144",
            num_searches=1,
            assistant_turns=['{"tool": "search_docs", "query": "vieta"}', '{"tool": "submit_answer", "answer": "144"}'],
        )
        # Rollout 1: lazy abstention (never submits) -> 0.0
        r_lazy = score_agentic_episode(
            submitted_answers=[],
            gold_answer="144",
            num_searches=0,
            assistant_turns=['{"tool": "run_python", "code": "pass"}'],
        )
        # Rollout 2: copied wrong web answer -> 0.0
        r_copied_wrong = score_agentic_episode(
            submitted_answers=["999"],
            gold_answer="144",
            num_searches=4,
            assistant_turns=['{"tool": "submit_answer", "answer": "999"}'],
        )
        # Rollout 3: multiple brute-force submissions -> 0.0
        r_multiguess = score_agentic_episode(
            submitted_answers=["143", "144"],
            gold_answer="144",
            num_searches=0,
            assistant_turns=['{"tool": "submit_answer", "answer": "143"}', '{"tool": "submit_answer", "answer": "144"}'],
        )
        # Explicit <think> leak -> 0.0 even when answer is right
        r_leak = score_agentic_episode(
            submitted_answers=["144"],
            gold_answer="144",
            num_searches=0,
            assistant_turns=['<think>secret scratchpad</think>{"tool": "submit_answer", "answer": "144"}'],
        )
        self.assertAlmostEqual(r_clean, 0.98)
        self.assertEqual((r_lazy, r_copied_wrong, r_multiguess, r_leak), (0.0, 0.0, 0.0, 0.0))

        adv, has_signal = compute_rloo_advantages(
            torch.tensor([r_clean, r_lazy, r_copied_wrong, r_multiguess], dtype=torch.float32)
        )
        self.assertTrue(has_signal)
        self.assertGreater(float(adv[0]), 0.9)
        # All failed modes (lazy, wrong copy, multi-guess) get identical negative RLOO advantage
        self.assertLess(float(adv[1]), -0.3)
        self.assertAlmostEqual(float(adv[1]), float(adv[2]), places=6)
        self.assertAlmostEqual(float(adv[2]), float(adv[3]), places=6)

        next_diff_up, keep_easy = update_curriculum_difficulty(1, [1.0, 0.98, 1.0, 0.96])
        self.assertEqual((next_diff_up, keep_easy), (2, False))
        next_diff_down, keep_hard = update_curriculum_difficulty(3, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual((next_diff_down, keep_hard), (2, False))
        next_diff_edge, keep_edge = update_curriculum_difficulty(2, [0.98, 0.0, 0.0, 0.0])
        self.assertEqual((next_diff_edge, keep_edge), (2, True))

    def test_code_test_agentic_scoring_and_prepared_phase4b_taskbank(self) -> None:
        from tools.train_phase4b_agentic_rl import DEFAULT_TASKS_JSONL, load_curated_agentic_pool

        test_suite = (
            "def test_add():\n"
            "    assert solve_pair(2, 3) == 5\n"
            "    assert solve_pair(-4, 4) == 0\n"
            "test_add()\n"
        )
        good_code = "```python\ndef solve_pair(a: int, b: int) -> int:\n    return a + b\n```"
        bad_code = "```python\ndef solve_pair(a: int, b: int) -> int:\n    return a - b\n```"

        r_ok = score_agentic_episode(
            submitted_answers=[good_code],
            num_searches=1,
            assistant_turns=['{"tool": "search_docs", "query": "python"}', good_code],
            verifier="code_test",
            test_code=test_suite,
        )
        r_bad = score_agentic_episode(
            submitted_answers=[bad_code],
            num_searches=0,
            assistant_turns=[bad_code],
            verifier="code_test",
            test_code=test_suite,
        )
        self.assertAlmostEqual(r_ok, 0.98)
        self.assertEqual(r_bad, 0.0)

        if DEFAULT_TASKS_JSONL.is_file():
            pool = load_curated_agentic_pool(DEFAULT_TASKS_JSONL)
            self.assertGreater(len(pool), 10_000)
            verifiers = {item["verifier"] for item in pool}
            self.assertEqual(verifiers, {"math", "code_test"})

    def test_offline_knowledge_fts5_submillisecond_lookup(self) -> None:
        if DEFAULT_KNOWLEDGE_DB.is_file():
            kb = OfflineKnowledgeSearch(DEFAULT_KNOWLEDGE_DB)
            try:
                t0 = time.perf_counter()
                hits = kb.search("Chinese remainder theorem congruence", top_k=3)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.assertGreaterEqual(len(hits), 1)
                self.assertLess(dt_ms, 25.0)
                hits_py = kb.search("heapq heappush priority queue", top_k=3)
                self.assertGreaterEqual(len(hits_py), 1)
            finally:
                kb.close()
        else:
            with tempfile.TemporaryDirectory() as tmp:
                from tools.build_phase4b_knowledge_base import build_knowledge_base

                out = Path(tmp)
                build_knowledge_base(output_dir=out, max_math_docs=20)
                kb = OfflineKnowledgeSearch(out / "knowledge_fts5.sqlite")
                try:
                    self.assertGreaterEqual(len(kb.search("itertools combinations")), 1)
                finally:
                    kb.close()


class Phase5ActionMotorHeadTests(unittest.TestCase):
    def test_mulaw_cursor_quantization_roundtrip(self) -> None:
        zero_bin = mulaw_quantize_delta(torch.tensor([0.0]))
        self.assertEqual(int(zero_bin.item()), MOTOR_ZERO_BIN)
        vals = torch.tensor([-1.0, -0.25, -0.02, 0.0, 0.02, 0.25, 1.0])
        recon = mulaw_dequantize_delta(mulaw_quantize_delta(vals))
        self.assertTrue(torch.allclose(vals, recon, atol=0.015))

    def test_action_motor_head_shapes_frozen_thinker_and_bc_loss(self) -> None:
        motor = ActionMotorHead(width=768, layers=4, horizon=4)
        num_params = sum(p.numel() for p in motor.parameters())
        # Lightweight System-1 motor head (~25M - 35M parameters)
        self.assertGreater(num_params, 20_000_000)
        self.assertLess(num_params, 40_000_000)

        intent = torch.randn(2, 1024, dtype=torch.bfloat16, requires_grad=True)
        vis = torch.randn(2, 16, 1024, dtype=torch.bfloat16, requires_grad=True)
        box = torch.tensor([[0.1, 0.2, 0.4, 0.5], [0.5, 0.5, 0.9, 0.8]], dtype=torch.bfloat16)
        target_dx_dy = torch.zeros(2, 4, 2, dtype=torch.float32)
        target_keys = torch.zeros(2, 4, NUM_MOTOR_KEYS, dtype=torch.float32)
        target_keys[:, 0, 0] = 1.0  # left click
        target_burst = torch.tensor([1.0, 0.0], dtype=torch.float32)

        loss = motor.compute_bc_loss(
            intent,
            vis,
            target_dx_dy=target_dx_dy,
            target_keys=target_keys,
            target_burst=target_burst,
            target_box=box,
        )
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        # System-2 intent and visual merger inputs must stay completely detached during Stage 5A BC
        self.assertIsNone(intent.grad)
        self.assertIsNone(vis.grad)
        self.assertIsNotNone(motor.dx_head.weight.grad)

        act = motor.greedy_act(intent, vis, target_box=box)
        self.assertEqual(tuple(act["cursor_deltas"].shape), (2, 4, 2))
        self.assertEqual(tuple(act["keys_pressed"].shape), (2, 4, NUM_MOTOR_KEYS))
        self.assertEqual(tuple(act["trigger_text_burst"].shape), (2,))
        self.assertEqual(MOTOR_BINS, 257)

    def test_motor_kinematics_closed_loop_env_and_phase5_trainer(self) -> None:
        import copy
        from src.motor_env import ClosedLoopMotorEnv, synthesize_motor_chunks
        from tools import train_phase5_motor as p5

        env = ClosedLoopMotorEnv(width=384, height=256)
        for seed in (101, 102, 103, 104):
            task = env.sample_task(seed)
            bx = task.target_box
            tx, ty = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
            if task.mode == "gui_click":
                chunks = synthesize_motor_chunks(
                    start_xy=task.start_xy, target_xy=(tx, ty), action_kind="click", target_box=bx
                )
            elif task.mode == "gui_type":
                chunks = synthesize_motor_chunks(
                    start_xy=task.start_xy,
                    target_xy=(tx, ty),
                    action_kind="type_text",
                    target_box=bx,
                    burst_text=task.burst_text,
                )
            else:
                from src.omni_motor import MOTOR_CHANNELS

                req_name = MOTOR_CHANNELS[task.required_key_idx]
                hk = () if req_name == "mouse_right" else (req_name.replace("key_", ""),)
                chunks = synthesize_motor_chunks(
                    start_xy=task.start_xy,
                    target_xy=(tx, ty),
                    action_kind="dodge_skill",
                    target_box=bx,
                    hotkey_names=hk,
                )
            ev_gold = env.evaluate_rollout_chunks(
                task,
                [c.target_dx_dy for c in chunks],
                [c.target_keys for c in chunks],
                [c.target_burst >= 0.5 for c in chunks],
            )
            self.assertEqual(ev_gold["success"], 1.0)
            self.assertGreaterEqual(ev_gold["reward"], 0.55)

        # Test Stage 5B RLOO logprob + KL backward on CPU
        motor = ActionMotorHead(width=128, layers=2, horizon=4)
        ref_motor = copy.deepcopy(motor).eval()
        ref_motor.requires_grad_(False)
        intent = torch.randn(4, 1024, dtype=torch.bfloat16)
        vis = torch.randn(4, 8, 1024, dtype=torch.bfloat16)
        live_out = motor(intent, vis)
        with torch.no_grad():
            ref_out = ref_motor(intent, vis)
            sampled = p5.sample_motor_chunk_with_logprob(live_out, temperature=0.9)
        lp, kl = p5.compute_chunk_logprob_and_kl(live_out, ref_out, sampled)
        self.assertEqual(tuple(lp.shape), (4,))
        self.assertEqual(tuple(kl.shape), (4,))
        loss = -(lp.mean()) + 0.02 * kl.mean()
        loss.backward()
        self.assertIsNotNone(motor.dx_head.weight.grad)

        if p5.DEFAULT_MOTOR_DATA_DIR.is_dir():
            loader = p5.Phase5MotorShardLoader(
                p5.DEFAULT_MOTOR_DATA_DIR, split="dev", batch_size=4, max_image_dim=256
            )
            try:
                batch = next(loader.iter_batches(torch.device("cpu"), shuffle=False))
                self.assertEqual(len(batch["seqs"]), 4)
                self.assertEqual(tuple(batch["images"][0].shape[:2]), (3, 2))
                self.assertEqual(tuple(batch["target_dx_dy"].shape), (4, 4, 2))
            finally:
                loader.close()

        with tempfile.TemporaryDirectory() as tmp:
            rc_bc = p5.main(
                [
                    "--stage",
                    "bc",
                    "--mode",
                    "start",
                    "--thinker-checkpoint",
                    "/data/turing-language-lab/omni-modal/parents/phase2a-joint-40000",
                    "--output-dir",
                    str(Path(tmp) / "p5-bc"),
                    "--dry-run",
                ]
            )
            rc_rl = p5.main(
                [
                    "--stage",
                    "rl",
                    "--mode",
                    "start",
                    "--thinker-checkpoint",
                    "/data/turing-language-lab/omni-modal/parents/phase2a-joint-40000",
                    "--motor-init-checkpoint",
                    str(Path(tmp) / "mock-motor"),
                    "--output-dir",
                    str(Path(tmp) / "p5-rl"),
                    "--dry-run",
                ]
            )
            self.assertEqual((rc_bc, rc_rl), (0, 0))


class StandalonePhase3Phase4TrainersTests(unittest.TestCase):
    def test_phase_trainer_common_lr_and_parent_export(self) -> None:
        from safetensors.torch import load_file
        from src.phase_trainer_common import (
            build_optimizer,
            export_filtered_parent_checkpoint,
            get_optimizer_lr,
            resolve_recorded_checkpoint,
            set_optimizer_lr,
        )

        model = torch.nn.ModuleDict(
            {
                "keep_layer": torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16),
                "mimi": torch.nn.Linear(4, 4, bias=False, dtype=torch.float32),
            }
        )
        model["mimi"].requires_grad_(False)
        opt = build_optimizer(
            [{"params": list(model["keep_layer"].parameters()), "lr": 1e-4}],
            "adamw8bit",
            weight_decay=0.01,
        )
        self.assertIsInstance(opt.param_groups[0]["lr"], torch.Tensor)
        set_optimizer_lr(opt, 2.5e-5)
        self.assertIsInstance(opt.param_groups[0]["lr"], torch.Tensor)
        self.assertAlmostEqual(get_optimizer_lr(opt), 2.5e-5, places=9)

        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exported-talker"
            export_filtered_parent_checkpoint(
                exp_dir,
                model,
                step=100,
                phase="phase-3-talker",
                contract={"thinker_checkpoint": "/data/mock-parent"},
                exclude_prefixes=("mimi.",),
            )
            saved = load_file(str(exp_dir / "model.safetensors"), device="cpu")
            self.assertEqual(list(saved.keys()), ["keep_layer.weight"])
            resolved = resolve_recorded_checkpoint(
                None,
                mode="resume",
                resume_checkpoint_dir=exp_dir,
                contract_keys=("thinker_checkpoint",),
            )
            self.assertEqual(resolved, Path("/data/mock-parent"))

    def test_phase3_talker_standalone_cli_schedule_and_wav(self) -> None:
        import wave
        from tools import train_phase3_talker as p3

        lr_start = p3.compute_scheduled_lr(
            1,
            base_lr=1e-4,
            max_updates=1000,
            schedule="cosine",
            warmup_steps=100,
            min_lr_ratio=0.1,
        )
        lr_peak = p3.compute_scheduled_lr(
            100,
            base_lr=1e-4,
            max_updates=1000,
            schedule="cosine",
            warmup_steps=100,
            min_lr_ratio=0.1,
        )
        lr_end = p3.compute_scheduled_lr(
            1000,
            base_lr=1e-4,
            max_updates=1000,
            schedule="cosine",
            warmup_steps=100,
            min_lr_ratio=0.1,
        )
        self.assertAlmostEqual(lr_start, 1e-6, places=9)
        self.assertAlmostEqual(lr_peak, 1e-4, places=9)
        self.assertAlmostEqual(lr_end, 1e-5, places=9)

        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "synth.wav"
            p3.write_pcm16_wav(wav_p, torch.linspace(-0.5, 0.5, 2400), sample_rate=24000)
            with wave.open(str(wav_p), "rb") as wf:
                self.assertEqual(wf.getframerate(), 24000)
                self.assertEqual(wf.getnframes(), 2400)

            rc = p3.main(
                [
                    "--mode",
                    "start",
                    "--thinker-checkpoint",
                    "/data/turing-language-lab/omni-modal/parents/phase2a-joint-40000",
                    "--output-dir",
                    str(Path(tmp) / "p3-out"),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)

    def test_phase4_rlvr_standalone_prompt_truncation_and_dry_run(self) -> None:
        from src.omni_data import VISION_ANCHORS
        from src.omni_vision import IMAGE_PAD_ID
        from tools import train_phase4_rlvr as p4
        from tools.prepare_omni_dataset import format_anchor_span, load_omni_tokenizer

        tokenizer = load_omni_tokenizer()
        long_mm_prompt = (
            f"{format_anchor_span('image', 1)}\n"
            + ("unrelated context paragraph. " * 200)
            + "Put your final answer in boxed."
        )
        ids = p4.encode_prompt_prefix(tokenizer, long_mm_prompt, max_prompt_tokens=256)
        self.assertLessEqual(len(ids), 256)
        self.assertEqual(sum(1 for t in ids if t == IMAGE_PAD_ID), VISION_ANCHORS)
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        self.assertIn("Put your final answer in boxed.", decoded)

        with tempfile.TemporaryDirectory() as tmp:
            rc = p4.main(
                [
                    "--mode",
                    "start",
                    "--init-from-checkpoint",
                    "/data/turing-language-lab/omni-modal/parents/phase2a-joint-40000",
                    "--output-dir",
                    str(Path(tmp) / "p4-out"),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)

    def test_phase4b_agentic_multiturn_masking_and_dry_run(self) -> None:
        from tools import train_phase4b_agentic_rl as p4b

        seq0 = [10, 11, 20, 21, 22, 30, 31, 40, 41]
        spans0 = [(2, 5), (7, 9)]
        seq1 = [10, 12, 50, 51]
        spans1 = [(2, 4)]
        flat, mask, targets, advs = p4b.build_multiturn_supervision_arrays(
            [seq0, seq1],
            [spans0, spans1],
            [1.0, -0.5],
        )
        self.assertEqual(len(flat), len(mask))
        predicted_from_mask = [flat[i + 1] for i, m in enumerate(mask) if m]
        self.assertEqual(predicted_from_mask, [20, 21, 22, 40, 41, 50, 51])
        self.assertEqual(targets, [20, 21, 22, 40, 41, 50, 51])
        self.assertEqual(advs, [1.0, 1.0, 1.0, 1.0, 1.0, -0.5, -0.5])

        with tempfile.TemporaryDirectory() as tmp:
            rc = p4b.main(
                [
                    "--mode",
                    "start",
                    "--init-from-checkpoint",
                    "/data/turing-language-lab/omni-modal/parents/phase2a-joint-40000",
                    "--output-dir",
                    str(Path(tmp) / "p4b-out"),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()

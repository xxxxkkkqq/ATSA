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
    format_search_serp,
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

    def test_agentic_shaping_no_loop_trap_multiline_json_and_protocol_warmup(self) -> None:
        from src.agentic_rl import format_harness_action, generate_protocol_warmup_episode

        # Tool calls WITHOUT a submission MUST still score 0.0 even with format shaping enabled
        self.assertEqual(
            score_agentic_episode(
                submitted_answers=[],
                gold_answer="42",
                num_searches=0,
                assistant_turns=['{"tool": "run_python", "code": "print(42)"}'],
                valid_tool_calls=3,
                allow_format_shaping=True,
            ),
            0.0,
        )
        # Wrong unique submission gets 0.10 without tools and 0.15 with valid tool calls
        self.assertAlmostEqual(
            score_agentic_episode(
                submitted_answers=["41"],
                gold_answer="42",
                num_searches=0,
                assistant_turns=['{"tool": "submit_answer", "answer": "41"}'],
                valid_tool_calls=0,
                allow_format_shaping=True,
            ),
            0.10,
        )
        self.assertAlmostEqual(
            score_agentic_episode(
                submitted_answers=["41"],
                gold_answer="42",
                num_searches=0,
                assistant_turns=['{"tool": "run_python", "code": "print(41)"}', '{"tool": "submit_answer", "answer": "41"}'],
                valid_tool_calls=1,
                allow_format_shaping=True,
            ),
            0.15,
        )

        # Raw newlines inside JSON code strings parse cleanly (strict=False)
        xml_spec = HarnessSpec("xml_tag", "linux_posix", "run_python", "search_docs", "submit_answer")
        raw_multiline = '<tool_call>{"name": "run_python", "arguments": {"code": "x = 6\nprint(x * 7)"}}</tool_call>'
        act_ml = parse_harness_action(raw_multiline, xml_spec)
        self.assertEqual(act_ml.kind, "run_python")
        self.assertEqual(act_ml.payload, "x = 6\nprint(x * 7)")

        # Every protocol warmup mode x protocol x OS round-trips, executes accurately, and scores >= 0.98
        with AsyncMicroSandboxPool(max_workers=4) as pool:
            saw_error_recovery = False
            for seed in range(18):
                proto = TOOL_PROTOCOLS[seed % len(TOOL_PROTOCOLS)]
                os_p = OS_PERSONAS[seed % len(OS_PERSONAS)]
                spec = HarnessSpec(proto, os_p, "exec_py", "lookup_reference", "finish_task")
                demo = generate_protocol_warmup_episode(seed, spec, kb=None)
                asst_turns = [t[0] for t in demo["turns"]]
                parsed = [parse_harness_action(txt, spec) for txt in asst_turns]
                self.assertEqual(parsed[-1].kind, "submit_answer")
                self.assertEqual(parsed[-1].payload, demo["submitted_answer"])
                run_turns = [p for p in parsed if p.kind == "run_python"]
                if demo.get("has_error_recovery"):
                    saw_error_recovery = True
                    self.assertEqual(len(run_turns), 2)
                    err_out = pool.submit_python(run_turns[0].payload, spec, timeout_seconds=4.0).result(timeout=10.0)
                    self.assertIn("Traceback", err_out)
                    self.assertTrue("AssertionError" in err_out or "ZeroDivisionError" in err_out)
                else:
                    self.assertEqual(len(run_turns), 1)
                stdout = pool.submit_python(run_turns[-1].payload, spec, timeout_seconds=4.0).result(timeout=10.0)
                self.assertEqual(stdout, demo["expected_stdout"])
                n_searches = sum(1 for p in parsed if p.kind == "search_docs")
                score = score_agentic_episode(
                    submitted_answers=[parsed[-1].payload],
                    gold_answer=demo["gold_answer"],
                    num_searches=n_searches,
                    assistant_turns=asst_turns,
                    verifier=demo["verifier"],
                    test_code=demo["test_code"],
                    allow_format_shaping=False,
                )
                self.assertGreaterEqual(score, 0.98)
                self.assertEqual(
                    parse_harness_action(format_harness_action("submit_answer", "99", spec), spec).payload,
                    "99",
                )
            self.assertTrue(saw_error_recovery)

    def test_code_test_agentic_scoring_and_prepared_phase4b_taskbank(self) -> None:
        from stages.stage4_rl.train_4b_agentic_rl import DEFAULT_TASKS_JSONL, load_curated_agentic_pool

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
                self.assertTrue(all(h.get("url", "").startswith("https://") for h in hits))
                serp = format_search_serp("Chinese remainder theorem", hits)
                self.assertIn("URL: https://", serp)
                self.assertNotIn("sqlite", serp.lower())
            finally:
                kb.close()
        else:
            with tempfile.TemporaryDirectory() as tmp:
                from stages.stage4_rl.build_4b_knowledge_base import build_knowledge_base

                out = Path(tmp)
                build_knowledge_base(output_dir=out, max_math_docs=20)
                kb = OfflineKnowledgeSearch(out / "knowledge_fts5.sqlite")
                try:
                    self.assertGreaterEqual(len(kb.search("itertools combinations")), 1)
                finally:
                    kb.close()


class Phase5ActionMotorHeadTests(unittest.TestCase):
    def test_screenspot_shards_precede_rico_clicks(self) -> None:
        import io
        from unittest.mock import Mock

        from PIL import Image
        import pyarrow as pa
        import pyarrow.parquet as pq

        from stages.stage5_motor import prepare_motor_dataset as prep
        from stages.stage5_motor.train_motor import Phase5MotorShardLoader

        def row(index: int) -> dict:
            image = io.BytesIO()
            Image.new("RGB", (32, 32), (index, 0, 0)).save(image, format="PNG")
            x = 0.4 + 0.1 * index
            return {
                "image": {"bytes": image.getvalue()},
                "image_url": str(index),
                "instruction": "Search input",
                "bbox": [x, 0.4, x + 0.2, 0.6],
                "point": [x + 0.1, 0.5],
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            screenspot = root / "phase5-screenspot"
            rico = root / "phase5-rico-widget-captioning"
            screenspot.mkdir()
            rico.mkdir()
            for index in (1, 0):
                pq.write_table(
                    pa.Table.from_pylist([row(index)]), screenspot / f"test-{index:05d}-of-00002.parquet"
                )
            pq.write_table(pa.Table.from_pylist([row(1), row(2)]), rico / "train-00000.parquet")
            tokenizer = Mock()
            tokenizer.encode.return_value = [7]
            packer = prep.Phase5MotorShardPacker(root / "packed")
            rng = random.Random(5)
            test_count = prep.ingest_screenspot_eval(packer, tokenizer, root, rng)
            rico_count = prep._ingest_grounding(
                packer, tokenizer, root, rng, source_id="rico-widget-captioning"
            )
            stats = packer.finalize()
            self.assertEqual(test_count, 2)
            self.assertGreater(rico_count, 0)
            self.assertGreater(stats["excluded_cross_split_samples"], 0)
            self.assertEqual(stats["sources_by_split"]["test"], {"screenspot-eval": 2})
            self.assertEqual(stats["actions_distribution"], {"click": 2 + rico_count})
            loader = Phase5MotorShardLoader(root / "packed", split="test", batch_size=2)
            try:
                batch = next(loader.iter_batches("cpu", shuffle=False))
                endpoints = batch["prev_state"][:, :2] + batch["target_dx_dy"].sum(dim=1)
                torch.testing.assert_close(endpoints, torch.tensor([[0.5, 0.5], [0.6, 0.5]]))
            finally:
                loader.close()

    def test_motor_resume_checks_recorded_cursor_configuration(self) -> None:
        import json
        from stages.stage5_motor import train_motor as p5

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            for stage in ("bc", "rl"):
                base = ["--stage", stage, "--output-dir", tmp, "--dry-run"]
                start = p5.parse_args(base + ["--mode", "start", "--seed", "7", "--batch-size", "2"])
                saved = p5.build_phase5_contract(start, None)
                self.assertEqual(saved["seed"], 7)
                if stage == "bc":
                    self.assertEqual(saved["batch_size"], 2)
                manifest.write_text(json.dumps({"contract": saved}), encoding="utf-8")
                resume = base + ["--mode", "resume", "--checkpoint-dir", tmp]
                with self.assertRaisesRegex(ValueError, "seed"):
                    p5.main(resume + ["--seed", "8", "--batch-size", "2"])
                if stage == "bc":
                    with self.assertRaisesRegex(ValueError, "batch_size"):
                        p5.main(resume + ["--seed", "7", "--batch-size", "3"])
                self.assertEqual(p5.main(resume + ["--seed", "7", "--batch-size", "2"]), 0)
                manifest.write_text(json.dumps({"contract": {"stage": stage}}), encoding="utf-8")
                self.assertEqual(p5.main(resume), 0)

            thinker = Path(tmp) / "thinker"
            thinker.mkdir()
            (thinker / "manifest.json").write_text(json.dumps({"model": {"tensors": {}}}))
            saved_bc = {"stage": "bc", "seed": 1, "thinker_pass2_loops": 4}
            manifest.write_text(json.dumps({"contract": saved_bc}))
            warm_start = [
                "--mode", "start", "--stage", "rl", "--motor-init-checkpoint", tmp,
                "--thinker-checkpoint", str(thinker), "--output-dir", tmp, "--dry-run",
            ]
            with self.assertRaisesRegex(ValueError, "requires 4 thinker loops"):
                p5.main(warm_start)
            tensors = {"engine.core.controller.loop_query_embed": {"shape": [8, 5, 1024]}}
            (thinker / "manifest.json").write_text(json.dumps({"model": {"tensors": tensors}}))
            self.assertEqual(p5.main(warm_start), 0)

    def test_motor_shards_keep_heldout_images_disjoint_and_resume_batch_cursor(self) -> None:
        import io
        from PIL import Image

        from src.motor_env import synthesize_motor_chunks
        from stages.stage5_motor.prepare_motor_dataset import Phase5MotorShardPacker
        from stages.stage5_motor.train_motor import Phase5MotorShardLoader

        def make_png(color: tuple[int, int, int]) -> bytes:
            buffer = io.BytesIO()
            Image.new("RGB", (32, 32), color).save(buffer, format="PNG")
            return buffer.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            packer = Phase5MotorShardPacker(Path(tmp), shard_size=2)
            image_a, _, _ = packer.register_image(make_png((10, 20, 30)))
            image_b, _, _ = packer.register_image(make_png((20, 30, 40)))
            image_c, _, _ = packer.register_image(make_png((30, 40, 50)))
            image_d, _, _ = packer.register_image(make_png((40, 50, 60)))
            chunk = synthesize_motor_chunks(
                start_xy=(0.1, 0.1), target_xy=(0.2, 0.2), action_kind="move"
            )[0]

            def add(split: str, image_id: int, prompt_id: int) -> bool:
                return packer.add_sample(
                    split=split,
                    source_id="fixture",
                    action_kind="move",
                    image_id=image_id,
                    prompt_ids=[prompt_id] * prompt_id,
                    chunk=chunk,
                )

            for prompt_id, image_id in enumerate((image_a, image_a, image_b), start=1):
                self.assertTrue(add("train", image_id, prompt_id))
            self.assertFalse(add("dev", image_a, 4))
            self.assertTrue(add("dev", image_c, 5))
            self.assertFalse(add("test", image_c, 6))
            self.assertTrue(add("test", image_d, 7))
            # Recreate rows from a pre-fix pack, which assigned duplicate screenshots to both splits.
            legacy_row = {
                "source_id": "legacy-fixture",
                "action_kind": "move",
                "image_id": image_a,
                "prompt_ids": [1, 2, 3],
                "chunk": chunk,
            }
            packer._buffers["dev"].append(legacy_row)
            packer._buffers["test"].append({**legacy_row, "image_id": image_c})
            stats = packer.finalize()
            self.assertEqual(stats["excluded_cross_split_samples"], 2)

            loader = Phase5MotorShardLoader(Path(tmp), split="train", batch_size=1, seed=7)
            starts = loader.iter_batches("cpu", infinite=True)
            for cursor in range(2 * loader.batches_per_epoch):
                resumed = next(loader.iter_batches("cpu", infinite=True, start_batch=cursor))
                self.assertEqual(next(starts)["seqs"], resumed["seqs"])
            selected = loader.iter_batches("cpu", shuffle=False, max_batches=2)
            self.assertEqual([b["seqs"][0] for b in selected], [[1], [3, 3, 3]])
            full = loader.iter_batches("cpu", shuffle=False, max_batches=0)
            self.assertEqual([b["seqs"][0] for b in full], [[1], [2, 2], [3, 3, 3]])
            loader.close()

            dev_loader = Phase5MotorShardLoader(Path(tmp), split="dev", batch_size=1)
            self.assertEqual(dev_loader.excluded_overlap_samples, 1)
            self.assertEqual(dev_loader.batches_per_epoch, 1)
            dev_batch = next(dev_loader.iter_batches("cpu", shuffle=False))
            self.assertEqual(len(dev_batch["seqs"]), 1)
            dev_loader.close()

            test_loader = Phase5MotorShardLoader(Path(tmp), split="test", batch_size=1)
            self.assertEqual(test_loader.excluded_overlap_samples, 1)
            self.assertEqual(test_loader.batches_per_epoch, 1)
            test_batch = next(test_loader.iter_batches("cpu", shuffle=False))
            self.assertEqual(len(test_batch["seqs"]), 1)
            test_loader.close()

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

        # Verify `visual_mask` makes padded visual token batches invariant to zero-padding
        motor.eval()
        with torch.no_grad():
            vis_short = vis[0:1, :6, :]
            out_unpadded = motor(intent[0:1], vis_short)
            vis_padded = torch.zeros((1, 16, 1024), dtype=torch.bfloat16)
            vis_padded[:, :6, :] = vis_short
            vmask = torch.zeros((1, 16), dtype=torch.bool)
            vmask[:, :6] = True
            out_masked = motor(intent[0:1], vis_padded, visual_mask=vmask)
            self.assertTrue(
                torch.allclose(
                    out_unpadded["dx_logits"].float(),
                    out_masked["dx_logits"].float(),
                    atol=2e-2,
                    rtol=2e-2,
                )
            )

    def test_motor_kinematics_closed_loop_env_and_phase5_trainer(self) -> None:
        import copy
        from src.motor_env import ClosedLoopMotorEnv, synthesize_motor_chunks
        from stages.stage5_motor import train_motor as p5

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
        with torch.no_grad():
            logits = {key: value.float() / 0.9 for key, value in live_out.items()}
            dx = torch.distributions.Categorical(logits=logits["dx_logits"])
            dy = torch.distributions.Categorical(logits=logits["dy_logits"])
            keys = torch.distributions.Bernoulli(logits=logits["key_logits"])
            burst = torch.distributions.Bernoulli(logits=logits["burst_logits"])
            expected_lp = (
                dx.log_prob(sampled["dx_bins"]).sum(-1)
                + dy.log_prob(sampled["dy_bins"]).sum(-1)
                + keys.log_prob(sampled["keys"]).sum((-1, -2))
                + burst.log_prob(sampled["burst"])
            )
        torch.testing.assert_close(lp, expected_lp)
        # Identical live vs ref outputs must have ~0 KL, while drifting burst_logits alone must raise KL > 0
        self.assertTrue(torch.allclose(kl, torch.zeros_like(kl), atol=1e-5))
        drifted_out = dict(live_out)
        drifted_out["burst_logits"] = live_out["burst_logits"] + 3.0
        _, kl_burst_drift = p5.compute_chunk_logprob_and_kl(drifted_out, ref_out, sampled)
        self.assertTrue(bool((kl_burst_drift > 0.1).all()))
        near_certain = dict(live_out, burst_logits=torch.full_like(live_out["burst_logits"], 40.0))
        near_impossible = dict(ref_out, burst_logits=torch.full_like(ref_out["burst_logits"], -40.0))
        _, saturated_kl = p5.compute_chunk_logprob_and_kl(near_certain, near_impossible, sampled)
        torch.testing.assert_close(saturated_kl, torch.full_like(kl, 40.0 / 0.9))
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
                    "--box-provide-prob",
                    "0.5",
                    "--output-dir",
                    str(Path(tmp) / "p5-rl"),
                    "--dry-run",
                ]
            )
            # Test Stage 5B RL `--mode resume` resolves `motor_init_checkpoint` from saved checkpoint contract
            resume_ckpt = Path(tmp) / "p5-rl-ckpt"
            resume_ckpt.mkdir(parents=True, exist_ok=True)
            import json as _json

            (resume_ckpt / "manifest.json").write_text(
                _json.dumps(
                    {
                        "contract": {
                            "thinker_checkpoint": "/data/turing-language-lab/omni-modal/parents/phase2a-joint-40000",
                            "motor_init_checkpoint": str(Path(tmp) / "mock-motor"),
                        }
                    }
                ),
                encoding="utf-8",
            )
            rc_rl_resume = p5.main(
                [
                    "--stage",
                    "rl",
                    "--mode",
                    "resume",
                    "--checkpoint-dir",
                    str(resume_ckpt),
                    "--output-dir",
                    str(Path(tmp) / "p5-rl-resumed"),
                    "--dry-run",
                ]
            )
            self.assertEqual((rc_bc, rc_rl, rc_rl_resume), (0, 0, 0))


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
        from stages.stage3_talker import train_talker as p3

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
        from stages.stage4_rl import train_4a_rlvr as p4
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
        from stages.stage4_rl import train_4b_agentic_rl as p4b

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

        from tools.prepare_omni_dataset import load_omni_tokenizer

        tok = load_omni_tokenizer()
        spec = sample_harness_spec(random.Random(7))
        long_prompt = "Solve this problem: " + ("word " * 600) + "Return final integer."
        trunc_ids = p4b.format_initial_agentic_prefix(
            tok, spec, long_prompt, max_prompt_tokens=512
        )
        self.assertLessEqual(len(trunc_ids), 512)
        trunc_txt = tok.decode(trunc_ids, skip_special_tokens=False)
        self.assertIn("Return final integer.", trunc_txt)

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

    def test_phase4b_math_tir_rendering_extra_merge_and_prepared_artifacts(self) -> None:
        import json as _json
        from stages.stage4_rl import train_4b_agentic_rl as p4b
        from stages.stage4_rl.prepare_4b_math_tir_data import load_all_eval_exclusions
        from stages.stage4_rl.prepare_4b_agentic_tasks import normalize_prompt_key
        from src.contamination_free_benchmarks import normalize_decontam_fingerprint
        from src.omni_data import OmniShardDataset

        sample_demo = {
            "demo_id": "unit_tir:1",
            "problem": "Compute $7^3 + 5$.",
            "gold_answer": "348",
            "has_error_recovery": True,
            "code_turns": [
                {
                    "code": "print(7**3 + missing_var)",
                    "sandbox_out": "Traceback (most recent call last):\nNameError: name 'missing_var' is not defined",
                },
                {"code": "print(7**3 + 5)", "sandbox_out": "348"},
            ],
        }
        for idx, proto in enumerate(TOOL_PROTOCOLS):
            os_p = OS_PERSONAS[idx % len(OS_PERSONAS)]
            spec = HarnessSpec(proto, os_p, "exec_py", "lookup_ref", "finish_task")
            ep = p4b.render_tir_demo_episode(sample_demo, spec)
            asst_turns = [t[0] for t in ep["turns"]]
            parsed = [parse_harness_action(txt, spec) for txt in asst_turns]
            self.assertEqual([a.kind for a in parsed], ["run_python", "run_python", "submit_answer"])
            self.assertEqual(parsed[-1].payload, "348")
            score = score_agentic_episode(
                submitted_answers=[parsed[-1].payload],
                gold_answer="348",
                num_searches=0,
                assistant_turns=asst_turns,
                verifier="math",
                allow_format_shaping=False,
            )
            self.assertEqual(score, 1.0)

        # Deduplicated extra task merge leaves duplicates out and adds new tasks in memory
        base_pool = [
            {"task_id": "t1", "prompt": "Find 2+2.", "verifier": "math", "gold_answer": "4", "test_code": "", "family": "comp_math"}
        ]
        with tempfile.TemporaryDirectory() as tmp:
            extra_p = Path(tmp) / "extra.jsonl"
            extra_p.write_text(
                "\n".join(
                    [
                        _json.dumps({"task_id": "t1", "prompt": "Find 2+2.", "verifier": "math", "gold_answer": "4"}),
                        _json.dumps({"task_id": "t2", "prompt": "Find 3*7.", "verifier": "math", "gold_answer": "21", "agentic_family": "comp_math"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            added = p4b.merge_extra_curated_tasks(base_pool, extra_p)
            self.assertEqual(added, 1)
            self.assertEqual(len(base_pool), 2)

        # If prepared Stage 4B Math-TIR artifacts exist on disk, verify integrity & zero eval overlap
        if p4b.DEFAULT_MATH_TIR_DEMOS_JSONL.is_file():
            demos = p4b.load_math_tir_demos(p4b.DEFAULT_MATH_TIR_DEMOS_JSONL)
            self.assertGreater(len(demos), 1000)
            self.assertGreater(sum(1 for d in demos if d["has_error_recovery"]), 100)
            for d in demos[:6]:
                spec = HarnessSpec("json_function", "linux_posix", "run_python", "search_docs", "submit_answer")
                ep = p4b.render_tir_demo_episode(d, spec)
                parsed = [parse_harness_action(t[0], spec) for t in ep["turns"]]
                self.assertEqual(parsed[-1].kind, "submit_answer")
                self.assertEqual(parsed[-1].payload, d["gold_answer"])

        if (p4b.DEFAULT_MATH_SFT_REPLAY_DIR / "manifest.json").is_file():
            ds = OmniShardDataset(
                p4b.DEFAULT_MATH_SFT_REPLAY_DIR,
                split="train",
                max_batch_tokens=2048,
                max_episode_tokens=1024,
                max_batch_images=0,
                max_batch_videos=0,
                max_batch_audios=0,
                max_batch_episodes=8,
                seed=7,
            )
            try:
                ep_batch = next(ds._iter_packed_episode_batches(shuffle=False, infinite=False))
                self.assertGreater(len(ep_batch), 0)
                total_toks = 0
                for ep_ids, ep_mask, length, refs, _ in ep_batch:
                    self.assertEqual(length, len(ep_ids))
                    self.assertEqual(len(refs), 0)
                    self.assertTrue(any(ep_mask))
                    total_toks += length
                    # Verify zero <think>/<reasoning> special tokens (248068/248069)
                    flat_ids = set(ep_ids.tolist() if hasattr(ep_ids, "tolist") else ep_ids)
                    self.assertNotIn(248068, flat_ids)
                    self.assertNotIn(248069, flat_ids)
                self.assertGreater(total_toks, 0)
            finally:
                ds.close()

        if p4b.DEFAULT_EXTRA_TASKS_JSONL.is_file():
            pkeys, dfps = load_all_eval_exclusions()
            extra_tasks = p4b.load_curated_agentic_pool(p4b.DEFAULT_EXTRA_TASKS_JSONL)
            self.assertGreater(len(extra_tasks), 50)
            for item in extra_tasks:
                raw_prob = item["prompt"].split("\n\nYou may write Python/SymPy")[0].strip()
                self.assertNotIn(normalize_prompt_key(raw_prob), pkeys)
                self.assertNotIn(normalize_decontam_fingerprint(raw_prob), dfps)

    def test_eval_stage_progression_specs_stop_ids_and_dry_run(self) -> None:
        from src.phase_trainer_common import resolve_chat_stop_ids
        from tools import eval_stage_progression as esp
        from tools.prepare_omni_dataset import load_omni_tokenizer

        tok = load_omni_tokenizer()
        stop_ids, im_end_id = resolve_chat_stop_ids(tok)
        self.assertEqual(im_end_id, 248046)
        self.assertIn(248046, stop_ids)
        self.assertIn(int(tok.eos_token_id), stop_ids)

        math_task = {"verifier": "math", "gold_answer": "42"}
        self.assertEqual(
            esp.score_external_or_internal_task(
                math_task,
                "<think>\n6*7=42\n</think>\n\\boxed{42}",
                [248068, 248069],
                allow_explicit_think=False,
            ),
            0.0,
        )
        self.assertEqual(
            esp.score_external_or_internal_task(
                math_task,
                "<think>\n6*7=42\n</think>\n\\boxed{42}",
                [248068, 248069],
                allow_explicit_think=True,
            ),
            1.0,
        )

        rc = esp.main(
            [
                "--model",
                "stage1=stage1",
                "--model",
                "phase2a=omni:/data/turing-language-lab/omni-modal/parents/phase2a-joint-40000",
                "--model",
                "qwen_nothink=hf_nothink:Qwen/Qwen3.5-0.8B",
                "--model",
                "qwen_think=hf_think:Qwen/Qwen3.5-0.8B",
                "--run-agentic",
                "--max-per-domain",
                "4",
                "--dry-run",
            ]
        )
        self.assertEqual(rc, 0)

    def test_virtualize_code_for_os_escaped_and_slash_windows_paths(self) -> None:
        from src.agentic_rl import virtualize_code_for_os

        win_spec = HarnessSpec(
            "json_function", "windows_powershell", "run_python", "search_docs", "submit_answer"
        )
        lin_spec = HarnessSpec(
            "json_function", "linux_posix", "run_python", "search_docs", "submit_answer"
        )
        win_code = (
            'p1 = "C:\\\\Users\\\\Agent\\\\workspace\\\\sub\\\\escaped.txt"\n'
            'p2 = r"C:\\Users\\Agent\\workspace\\sub\\raw.txt"\n'
            'p3 = "C:/Users/Agent/workspace/slash/sub.txt"\n'
        )
        mapped_win, err_win = virtualize_code_for_os(win_code, win_spec, "/tmp/sbx_42")
        self.assertIsNone(err_win)
        assert mapped_win is not None
        self.assertIn('"/tmp/sbx_42/sub/escaped.txt"', mapped_win)
        self.assertIn('r"/tmp/sbx_42/sub/raw.txt"', mapped_win)
        self.assertIn('"/tmp/sbx_42/slash/sub.txt"', mapped_win)

        lin_code = (
            'p4 = "/workspace/linux.txt"\n'
            'keep = "/workspace_helper/untouched.txt"\n'
        )
        mapped_lin, err_lin = virtualize_code_for_os(lin_code, lin_spec, "/tmp/sbx_42")
        self.assertIsNone(err_lin)
        assert mapped_lin is not None
        self.assertIn('"/tmp/sbx_42/linux.txt"', mapped_lin)
        self.assertIn('"/workspace_helper/untouched.txt"', mapped_lin)

    def test_agentic_finalize_turn_token_preserves_submit_answer_at_ep_cap(self) -> None:
        from stages.stage4_rl import train_4b_agentic_rl as p4b
        from tools.prepare_omni_dataset import load_omni_tokenizer

        tok = load_omni_tokenizer()
        spec = HarnessSpec(
            "json_function", "linux_posix", "run_python", "search_docs", "submit_answer"
        )
        call_text = '{"tool": "submit_answer", "answer": "42"}'
        call_ids = tok.encode(call_text, add_special_tokens=False)
        prefix = [1, 2, 3]
        ep = p4b._InFlightEpisode(
            group_idx=0,
            rollout_idx=0,
            harness=spec,
            verifier="math",
            gold_answer="42",
            test_code="",
            family="math",
            seq=prefix + call_ids[:-1],
            cur_turn_start=len(prefix),
            cur_turn_tokens=len(call_ids) - 1,
        )
        terminated = p4b._advance_episode_token(
            ep,
            call_ids[-1],
            stop_ids={248046},
            im_end_id=248046,
            max_turn_tokens=256,
            max_episode_tokens=len(prefix) + len(call_ids),
            max_turns=4,
            sandbox_timeout=2.0,
            tokenizer=tok,
            sandbox_pool=None,  # type: ignore[arg-type]
            kb=None,
        )
        self.assertTrue(terminated)
        self.assertEqual(ep.state, "done")
        self.assertEqual(ep.submitted_answers, ["42"])

    def test_motor_head_box_mask_and_default_export_exclude_prefixes(self) -> None:
        from safetensors.torch import load_file
        from src.phase_trainer_common import export_filtered_parent_checkpoint

        torch.manual_seed(20261210)
        motor = ActionMotorHead(width=128, layers=2, horizon=4).eval()
        intent = torch.randn(2, 1024, dtype=torch.bfloat16)
        vis = torch.randn(2, 6, 1024, dtype=torch.bfloat16)
        boxes_a = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.25, 0.30, 0.75, 0.85]], dtype=torch.float32)
        boxes_b = torch.tensor([[float("nan"), 9.0, -5.0, 3.0], [0.25, 0.30, 0.75, 0.85]], dtype=torch.float32)
        mask = torch.tensor([False, True], dtype=torch.bool)

        out_masked_a = motor(intent, vis, target_box=boxes_a, box_mask=mask)
        out_masked_b = motor(intent, vis, target_box=boxes_b, box_mask=mask)
        out_unboxed_row0 = motor(intent[:1], vis[:1], target_box=None)
        out_boxed_row1 = motor(intent[1:], vis[1:], target_box=boxes_a[1:])

        # Masked-out dummy/NaN box row is bit-identical regardless of dummy coordinates
        self.assertTrue(torch.equal(out_masked_a["dx_logits"], out_masked_b["dx_logits"]))
        # Matches standalone unboxed / boxed forwards within BF16 precision
        self.assertTrue(
            torch.allclose(out_masked_a["dx_logits"][:1], out_unboxed_row0["dx_logits"], atol=1e-2)
        )
        self.assertTrue(
            torch.allclose(out_masked_a["dx_logits"][1:], out_boxed_row1["dx_logits"], atol=1e-2)
        )

        # Verify `export_filtered_parent_checkpoint` works without `exclude_prefixes` (Stage 5 export)
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exported-motor"
            export_filtered_parent_checkpoint(
                exp_dir,
                motor,
                step=10,
                phase="phase-5-motor-rl",
                contract={"stage": "rl"},
            )
            saved = load_file(str(exp_dir / "model.safetensors"), device="cpu")
            self.assertEqual(len(saved), len(motor.state_dict()))

    def test_stage4b_token_id_cot_leak_detection_in_scoring(self) -> None:
        from stages.stage4_rl import train_4b_agentic_rl as p4b

        spec = HarnessSpec(
            "json_function", "linux_posix", "run_python", "search_docs", "submit_answer"
        )

        def _make_ep(turn_texts: list[str], turn_ids: list[list[int]]) -> p4b._InFlightEpisode:
            return p4b._InFlightEpisode(
                group_idx=0,
                rollout_idx=0,
                harness=spec,
                verifier="math",
                gold_answer="42",
                test_code="",
                family="math",
                seq=[1, 2, 3],
                cur_turn_start=3,
                assistant_turns=list(turn_texts),
                assistant_turn_ids=[list(ids) for ids in turn_ids],
                submitted_answers=["42"],
                state="done",
            )

        clean_text = '{"tool": "submit_answer", "answer": "42"}'
        ep_clean = _make_ep([clean_text], [[101, 102, 103]])
        self.assertFalse(
            p4b.episode_has_cot_leak(ep_clean.assistant_turns, ep_clean.assistant_turn_ids)
        )
        r_clean, leak_clean = p4b.score_inflight_episode(
            ep_clean,
            sandbox_timeout=2.0,
            search_toll=0.02,
            min_correct_reward=0.70,
        )
        self.assertFalse(leak_clean)
        self.assertAlmostEqual(r_clean, 1.0, places=6)

        # Decoded text omits literal `<think>`, but raw token IDs 248068 / 248069 were generated
        for leaked_tok in (248068, 248069):
            ep_leak = _make_ep(
                ['{"tool": "run_python", "code": "print(6*7)"}', clean_text],
                [[11, leaked_tok, 12], [101, 102, 103]],
            )
            self.assertTrue(
                p4b.episode_has_cot_leak(ep_leak.assistant_turns, ep_leak.assistant_turn_ids)
            )
            r_leak, leak_flag = p4b.score_inflight_episode(
                ep_leak,
                sandbox_timeout=2.0,
                search_toll=0.02,
                min_correct_reward=0.70,
            )
            self.assertTrue(leak_flag)
            self.assertEqual(r_leak, 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_multiturn_snapshot_and_append_tokens_matches_full_prefill(self) -> None:
        from torch import nn
        from src.omni_decode import IncrementalDecodeCache
        from src.omni_inference import inference_context, next_token_logits
        from stages.stage4_rl import train_4b_agentic_rl as p4b
        from tests.test_omni_long_context import _build_compact_cuda_engine

        class _LanguageOnlyOmni(nn.Module):
            def __init__(self, engine):
                super().__init__()
                self.engine = engine

            def forward_packed(self, ids, packed, schedule):
                return self.engine.forward_packed(packed, schedule, input_ids=ids)

        device = torch.device("cuda:0")
        engine = _build_compact_cuda_engine(device)
        omni = _LanguageOnlyOmni(engine)

        prompts = [list(range(5, 22)), list(range(40, 53))]
        group_size = 2  # 4 episodes: [p0, p0, p1, p1]
        seqs = [list(prompts[0]), list(prompts[0]), list(prompts[1]), list(prompts[1])]

        with inference_context(omni):
            cache = IncrementalDecodeCache(omni, max_new_tokens=64, fused_norms=False)
            init_logits = cache.prefill_grouped(prompts, group_size=group_size)
            ref_init = next_token_logits(omni, seqs)
            torch.testing.assert_close(init_logits.float(), ref_init.float(), rtol=0.05, atol=0.04)

            # Turn 1 step 0 & step 1: all 4 episodes advance by 2 generated tokens
            for t0, t1, t2, t3 in ((110, 120, 130, 140), (111, 121, 131, 141)):
                step_toks = [t0, t1, t2, t3]
                for ep_i, tok in enumerate(step_toks):
                    seqs[ep_i].append(tok)
                cache.step(torch.tensor(step_toks, dtype=torch.long, device=device))

            # Episode 0 emits stop token `last_tok_0 = 240` right here (not yet fed to cache.step!)
            last_tok_0 = 240
            seqs[0].append(last_tok_0)
            snap_ep0 = p4b.snapshot_cache_slot(cache, 0)
            self.assertEqual(snap_ep0.src_len, len(seqs[0]) - 1)

            # Advance one more step on all 4 slots (mutating slot 0 with a dummy token!),
            # then compact finished slot 0 out via `cache.select([1, 2, 3])`.
            cache.step(torch.tensor([250, 122, 132, 142], dtype=torch.long, device=device))
            seqs[1].append(122)
            seqs[2].append(132)
            seqs[3].append(142)
            cache.select(torch.tensor([1, 2, 3], dtype=torch.long, device=device))

            # Advance remaining 3 slots (`[ep1, ep2, ep3]`); ep2 (now local slot 1) emits stop `242`
            cache.step(torch.tensor([123, 133, 143], dtype=torch.long, device=device))
            seqs[1].append(123)
            seqs[2].append(133)
            seqs[3].append(143)
            last_tok_2 = 242
            seqs[2].append(last_tok_2)
            snap_ep2 = p4b.snapshot_cache_slot(cache, 1)
            self.assertEqual(snap_ep2.src_len, len(seqs[2]) - 1)

            # Run 2 extra dummy steps on local slot 1 while ep1 & ep3 finish their turn
            for s_idx in range(2):
                cache.step(
                    torch.tensor([124 + s_idx, 251 + s_idx, 144 + s_idx], dtype=torch.long, device=device)
                )

            # Append tool observations to continuing episodes 0 and 2 (heterogeneous observation lengths)
            obs_0 = [180, 181, 182, 183, 184]
            obs_2 = [190, 191, 192]
            seqs[0].extend(obs_0)
            seqs[2].extend(obs_2)

            p4b.restore_cache_from_snapshots(cache, [snap_ep0, snap_ep2])
            obs_chunks = [seqs[0][snap_ep0.src_len :], seqs[2][snap_ep2.src_len :]]
            self.assertEqual(obs_chunks[0], [last_tok_0] + obs_0)
            self.assertEqual(obs_chunks[1], [last_tok_2] + obs_2)

            turn2_init_logits = cache.append_tokens(obs_chunks)
            ref_cache = IncrementalDecodeCache(omni, max_new_tokens=16, fused_norms=False)
            ref_turn2_init = ref_cache.prefill([seqs[0], seqs[2]])
            torch.testing.assert_close(
                turn2_init_logits.float(), ref_turn2_init.float(), rtol=0.05, atol=0.04
            )
            cos_init = torch.nn.functional.cosine_similarity(
                turn2_init_logits.float(), ref_turn2_init.float(), dim=-1
            )
            self.assertTrue(bool((cos_init > 0.998).all()), str(cos_init))

            # Turn 2 decode steps must continue matching fresh full-prefix prefill + step
            for t_ep0, t_ep2 in ((210, 220), (211, 221), (212, 222)):
                seqs[0].append(t_ep0)
                seqs[2].append(t_ep2)
                tok_t = torch.tensor([t_ep0, t_ep2], dtype=torch.long, device=device)
                got_logits = cache.step(tok_t)
                exp_logits = ref_cache.step(tok_t)
                torch.testing.assert_close(
                    got_logits.float(), exp_logits.float(), rtol=0.05, atol=0.04
                )
                cos_step = torch.nn.functional.cosine_similarity(
                    got_logits.float(), exp_logits.float(), dim=-1
                )
                self.assertTrue(bool((cos_step > 0.998).all()), str(cos_step))

    def test_stage1_staircase_includes_json_and_pipeline_forwards_shaping_cutoff(self) -> None:
        from stages.stage4_rl import run_stage4_pipeline as pipe
        from stages.stage4_rl import train_4b_agentic_rl as p4b

        rng = random.Random(2026)
        seen = {
            sample_harness_spec(rng, step=50, max_updates=1000, curriculum="staircase").protocol
            for _ in range(80)
        }
        self.assertEqual(seen, set(TOOL_PROTOCOLS))

        args_4b = p4b.parse_args(
            [
                "--mode",
                "resume",
                "--output-dir",
                "/tmp/test-4b",
                "--checkpoint-dir",
                "/tmp/test-4b/ckpt",
                "--format-shaping-until-step",
                "150",
            ]
        )
        self.assertEqual(args_4b.format_shaping_until_step, 150)

        p_args = pipe.build_parser().parse_args(
            [
                "--oversubscribe-groups-4b",
                "14",
                "--kl-beta-4b",
                "0.05",
                "--format-shaping-until-step-4b",
                "150",
            ]
        )
        pipe.validate_args(p_args)
        cmd = pipe._build_stage4b_cmd(
            p_args,
            init_ckpt=Path("/tmp/init"),
            resume_ckpt=Path("/tmp/resume"),
            containment_flags=[],
        )
        self.assertIn("--oversubscribe-groups", cmd)
        self.assertIn("14", cmd)
        self.assertIn("--kl-beta", cmd)
        self.assertIn("0.05", cmd)
        self.assertIn("--format-shaping-until-step", cmd)
        self.assertIn("150", cmd)


if __name__ == "__main__":
    unittest.main()

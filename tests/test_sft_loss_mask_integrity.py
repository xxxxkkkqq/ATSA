# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unit tests proving strict assistant-only SFT loss masking across multi-turn agentic traces & replay."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import unittest

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from src.sft_loss_mask import (
    MULTIMODAL_PAD_TOKEN_IDS,
    audit_chatml_loss_mask,
    encode_assistant_only_episode,
    verify_packed_causal_shift,
)
from stages.stage2_omni_sft.train_frontier_cpt_var_k import PriorReplayStream
from tools.phase2b_sources import is_frontier_model
from tools.plan_a_sources import (
    BROKENARXIV_0626_HELDOUT_PAPER_IDS,
    _clean_webarena_obs_content,
    normalize_chat_messages,
    unwrap_structured_text,
)


def _load_donor_tokenizer():
    from src import runtime_config as runtime

    for cand in (
        runtime.DONOR_DIR,
        runtime.SOURCES_DIR / "qwen3.5-0.8b-base",
    ):
        if cand.is_dir():
            return AutoTokenizer.from_pretrained(str(cand), trust_remote_code=True, local_files_only=True)
    raise unittest.SkipTest("Local Qwen3.5 donor tokenizer not available")


class TestSFTLossMaskIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = _load_donor_tokenizer()

    def test_multiturn_agentic_masks_only_assistant_replies_calls_and_corrections(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "run_python",
                    "description": "Execute Python code in an isolated sandbox.",
                    "parameters": {"type": "object", "properties": {"code": {"type": "string"}}},
                },
            }
        ]
        messages = [
            {"role": "system", "content": "You are an autonomous math & software engineer."},
            {"role": "user", "content": "Compute sum(k^3 for k=1..10) and verify with Python."},
            {
                "role": "assistant",
                "content": '<tool_call>\n{"name":"run_python","arguments":{"code":"print(sum(k**2 for k in range(1,11)))"}}\n</tool_call>',
            },
            {"role": "tool", "content": "[Sandbox Output]\n385"},
            {
                "role": "assistant",
                "content": 'I used k**2 instead of k**3; correcting now.\n<tool_call>\n{"name":"run_python","arguments":{"code":"print(sum(k**3 for k in range(1,11)))"}}\n</tool_call>',
            },
            {"role": "observation", "content": "[Sandbox Output]\n3025"},
            {"role": "assistant", "content": "The exact sum is \\boxed{3025}."},
        ]
        ep = encode_assistant_only_episode(self.tok, messages, tools=tools, forbid_explicit_cot=True)
        report = audit_chatml_loss_mask(self.tok, ep.input_ids, ep.target_mask)
        self.assertTrue(report["ok"], f"Loss mask violations: {report['violations']}")
        self.assertEqual(report["unmasked_non_assistant_tokens"], 0)
        self.assertEqual(ep.num_assistant_turns, 3)
        self.assertEqual(ep.num_tool_turns, 2)

        # Decode ONLY supervised tokens and confirm zero system/user/tool-def/tool-output text appears
        sup_ids = [tid for tid, m in zip(ep.input_ids, ep.target_mask) if m]
        sup_txt = self.tok.decode(sup_ids, skip_special_tokens=False)
        for forbidden in (
            "autonomous math",
            "<tools>",
            "Execute Python code",
            "Compute sum(k^3",
            "[Sandbox Output]",
            "385",
            "<|im_start|>assistant",
        ):
            self.assertNotIn(forbidden, sup_txt)
        for expected in (
            "run_python",
            "k**2",
            "correcting now",
            "k**3",
            "\\boxed{3025}",
            "<|im_end|>",
        ):
            self.assertIn(expected, sup_txt)

    def test_packed_causal_shift_and_loss_false_override(self) -> None:
        ep1 = encode_assistant_only_episode(
            self.tok,
            [
                {"role": "user", "content": "Prior prompt turn."},
                {"role": "assistant", "content": "Old model history NOT to train on.", "loss": False},
                {"role": "user", "content": "Now give the verified Opus 5.5 answer."},
                {"role": "assistant", "content": "Verified final answer: 42."},
            ],
        )
        ep2 = encode_assistant_only_episode(
            self.tok,
            [
                {"role": "system", "content": "Strict JSON tool schema."},
                {"role": "user", "content": "Fix bug in foo.py"},
                {"role": "assistant", "content": '<tool_call>\n{"name":"edit","arguments":{}}\n</tool_call>'},
                {"role": "tool", "content": "OK"},
                {"role": "assistant", "content": "Patched foo.py successfully."},
            ],
        )
        for ep in (ep1, ep2):
            rep = audit_chatml_loss_mask(self.tok, ep.input_ids, ep.target_mask)
            self.assertTrue(rep["ok"], f"Violations: {rep['violations']}")

        sup1 = self.tok.decode([t for t, m in zip(ep1.input_ids, ep1.target_mask) if m], skip_special_tokens=False)
        self.assertNotIn("Old model history", sup1)
        self.assertIn("Verified final answer: 42.", sup1)

        flat_ids, pred_mask, targets = verify_packed_causal_shift([ep1, ep2])
        self.assertEqual(int(targets.numel()), sum(ep1.target_mask) + sum(ep2.target_mask))
        # Ensure first token of ep2 is NEVER a supervised target
        self.assertFalse(bool(pred_mask[len(ep1.input_ids) - 1].item()))

    def test_forbids_explicit_think_control_tokens(self) -> None:
        with self.assertRaises(ValueError):
            encode_assistant_only_episode(
                self.tok,
                [
                    {"role": "user", "content": "Solve 1+1."},
                    {"role": "assistant", "content": "<think>1+1=2</think>2"},
                ],
                forbid_explicit_cot=True,
            )

    def test_assistant_multimodal_pad_tokens_are_zero_loss(self) -> None:
        image_pad = self.tok.encode("<|image_pad|>", add_special_tokens=False)[0]
        ep = encode_assistant_only_episode(
            self.tok,
            [
                {"role": "user", "content": "Describe the image."},
                {"role": "assistant", "content": f"The image has {self.tok.decode([image_pad])}."},
            ],
        )
        self.assertIn(image_pad, MULTIMODAL_PAD_TOKEN_IDS)
        pad_positions = [i for i, token_id in enumerate(ep.input_ids) if token_id == image_pad]
        self.assertTrue(pad_positions)
        self.assertTrue(all(not ep.target_mask[i] for i in pad_positions))
        report = audit_chatml_loss_mask(self.tok, ep.input_ids, ep.target_mask)
        self.assertTrue(report["ok"], report["violations"])

    def test_prior_replay_stream_skips_multimodal_and_preserves_target_mask(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ep_txt = encode_assistant_only_episode(
                self.tok,
                [
                    {"role": "system", "content": "System instruction."},
                    {"role": "user", "content": "What is 6*7?"},
                    {"role": "assistant", "content": "42"},
                ],
            )
            # Fake multimodal episode with <|image_pad|> tokens that MUST be skipped by PriorReplayStream
            img_pad = self.tok.encode("<|image_pad|>", add_special_tokens=False)[0]
            mm_ids = [img_pad] * 16 + list(ep_txt.input_ids)
            mm_mask = [False] * 16 + list(ep_txt.target_mask)

            flat_ids = torch.tensor(list(ep_txt.input_ids) + mm_ids, dtype=torch.int64)
            flat_mask = torch.tensor(list(ep_txt.target_mask) + mm_mask, dtype=torch.bool)
            save_file({"input_ids": flat_ids, "target_mask": flat_mask}, str(root / "train-shard-00001.safetensors"))

            con = sqlite3.connect(root / "index.sqlite")
            con.executescript(
                """
                CREATE TABLE shards (shard_id INTEGER PRIMARY KEY, split TEXT, filename TEXT);
                CREATE TABLE episodes (
                    episode_id TEXT PRIMARY KEY, source_id TEXT, split TEXT, modality TEXT,
                    shard_id INTEGER, offset INTEGER, length INTEGER, targets INTEGER
                );
                """
            )
            con.execute("INSERT INTO shards VALUES (1, 'train', 'train-shard-00001.safetensors')")
            con.execute(
                "INSERT INTO episodes VALUES ('txt1', 'mixed-math', 'train', 'text', 1, 0, ?, ?)",
                (len(ep_txt.input_ids), sum(ep_txt.target_mask)),
            )
            con.execute(
                "INSERT INTO episodes VALUES ('img1', 'grounded-epoch', 'train', 'image', 1, ?, ?, ?)",
                (len(ep_txt.input_ids), len(mm_ids), sum(mm_mask)),
            )
            con.commit()
            con.close()

            stream = PriorReplayStream(root, seq_len=512, seed=42)
            # Verify index only admitted text episode
            self.assertEqual(len(stream._shard_entries), 1)
            self.assertEqual(len(stream._shard_entries[0][1]), 1)
            self.assertEqual(stream._shard_entries[0][1][0], (0, len(ep_txt.input_ids)))

    def test_late_2026_gpt_claude_teacher_allowlist_strictness(self) -> None:
        # Allowed Late-2026 GPT-5.6/6.x & Claude-5.x (including space/hyphen/underscore forms)
        for ok_name in (
            "gpt-6.3-astra",
            "GPT-6.2 Sol",
            "GPT-6 Astra",
            "gpt-5.6-sol",
            "GPT-5.6 Terra",
            "claude-opus-5.5",
            "Opus 5.5",
            "Opus 5",
            "claude-fable-5-2",
            "Fable 5",
            "claude-sonnet-5-5",
            "pb-traj-astra_6_3_xhigh",
            "pb-traj-opus_5_5_high",
        ):
            self.assertTrue(is_frontier_model(ok_name), f"Expected frontier=True for {ok_name!r}")

        # Forbidden older/non-GPT/non-Claude models
        for bad_name in (
            "DeepSeek-V4-Pro",
            "DeepSeek-R1",
            "Qwen3.5-72B",
            "Gemini-4-Ultra",
            "Kimi K3",
            "Grok 4.7",
            "GLM 5.3",
            "Opus 4.8",
            "claude-sonnet-4-6",
            "gpt-5.5",
            "gpt-5.4",
            "Mistral-Large-3",
        ):
            self.assertFalse(is_frontier_model(bad_name), f"Expected frontier=False for {bad_name!r}")

    def test_normalize_chat_messages_strips_cot_injects_tools_and_trims_trailing_tool(self) -> None:
        raw_msgs = [
            {"role": "developer", "content": "Be exact and verify with bash."},
            {"role": "user", "content": "Fix the off-by-one bug in calc.py."},
            {
                "role": "assistant",
                "reasoning_content": "Secret explicit chain-of-thought that must NEVER appear.",
                "content": [
                    {"type": "thinking", "thinking": "Internal Claude thinking to drop."},
                    {"type": "text", "text": "<think>Nested tag</think>Inspecting calc.py."},
                    {"type": "tool_use", "id": "c1", "name": "bash", "input": {"cmd": "cat calc.py"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "c1",
                        "content": "[{'type': 'input_text', 'text': 'return n - 1'}]",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "Fixed off-by-one in calc.py.",
                "tool_calls": [
                    {"id": "c2", "function": {"name": "bash", "arguments": "{\"cmd\":\"pytest\"}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "1 passed in 0.02s"},
        ]
        tools = [{"type": "function", "function": {"name": "bash", "description": "Run shell command"}}]
        norm = normalize_chat_messages(raw_msgs, tools=tools)
        # Trailing `tool` turn MUST be trimmed (never synthesize fake closing assistant prose!)
        self.assertEqual(norm[-1][0], "assistant")
        self.assertEqual(norm[0][0], "system")
        self.assertIn("<tools>", norm[0][1])
        self.assertIn("bash", norm[0][1])
        # Unwrapped Python-repr list from tool_result must be clean text in `tool` role
        tool_turns = [c for r, c in norm if r == "tool"]
        self.assertEqual(len(tool_turns), 1)
        self.assertIn("return n - 1", tool_turns[0])
        self.assertNotIn("'type': 'input_text'", tool_turns[0])

        # Audit token-level loss mask: ZERO loss on system, tools, user, tool outputs, or thinking!
        ep = encode_assistant_only_episode(self.tok, norm, forbid_explicit_cot=True)
        report = audit_chatml_loss_mask(self.tok, ep.input_ids, ep.target_mask)
        self.assertTrue(report["ok"], f"Violations: {report['violations']}")
        self.assertEqual(report["unmasked_non_assistant_tokens"], 0)
        sup_txt = self.tok.decode([t for t, m in zip(ep.input_ids, ep.target_mask) if m], skip_special_tokens=False)
        for forbidden in (
            "Secret explicit chain-of-thought",
            "Internal Claude thinking",
            "Nested tag",
            "<tools>",
            "Be exact and verify",
            "Fix the off-by-one",
            "return n - 1",
            "1 passed in 0.02s",
        ):
            self.assertNotIn(forbidden, sup_txt)
        for expected in ("Inspecting calc.py.", "<tool_call>", "cat calc.py", "Fixed off-by-one in calc.py.", "pytest"):
            self.assertIn(expected, sup_txt)

    def test_brokenarxiv_0626_heldout_ids_exact_and_unwrap(self) -> None:
        self.assertEqual(len(BROKENARXIV_0626_HELDOUT_PAPER_IDS), 6)
        self.assertIn("2606.05830", BROKENARXIV_0626_HELDOUT_PAPER_IDS)
        self.assertEqual(
            unwrap_structured_text("[{'type': 'input_text', 'text': 'hello'}, {'type': 'thinking', 'text': 'secret'}]"),
            "hello",
        )

    def test_webarena_obs_cleaner_strips_base64_and_preserves_loss_mask(self) -> None:
        fake_png = "iVBORw0KGgo" + ("A" * 512) + "=="
        raw_obs = (
            '{"type": "tool_reference", "tool_name": "mcp__playwright__browser_navigate"}\n\n'
            '{"content": [{"type": "text", "text": "### Page\\n- Page URL: http://shop:8000/cart"}, '
            '{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "'
            + fake_png
            + '"}}], "isError": false}\n\n'
            "Inline preview: data:image/png;base64,"
            + fake_png
        )
        cleaned = _clean_webarena_obs_content(raw_obs)
        self.assertIn("Tool loaded: mcp__playwright__browser_navigate", cleaned)
        self.assertIn("http://shop:8000/cart", cleaned)
        self.assertIn("[image screenshot omitted]", cleaned)
        self.assertNotIn("iVBORw0KGgo", cleaned)
        self.assertNotIn("A" * 100, cleaned)

        err_cleaned = _clean_webarena_obs_content(
            {"isError": True, "content": [{"type": "text", "text": "Timeout waiting for selector"}]}
        )
        self.assertEqual(err_cleaned, "[Tool Error]\nTimeout waiting for selector")

        norm = normalize_chat_messages(
            [
                {"role": "system", "content": "Solve WebArena task using Playwright."},
                {"role": "user", "content": "Check the cart total."},
                {
                    "role": "assistant",
                    "content": "Opening the cart page.",
                    "tool_calls": [{"id": "t1", "name": "browser_navigate", "arguments": {"url": "http://shop:8000/cart"}}],
                },
                {"role": "tool", "call_id": "t1", "content": cleaned},
                {"role": "assistant", "content": "The cart total is $42.00."},
            ]
        )
        ep = encode_assistant_only_episode(self.tok, norm, forbid_explicit_cot=True)
        report = audit_chatml_loss_mask(self.tok, ep.input_ids, ep.target_mask)
        self.assertTrue(report["ok"], f"Violations: {report['violations']}")
        self.assertEqual(report["unmasked_non_assistant_tokens"], 0)
        sup_txt = self.tok.decode([t for t, m in zip(ep.input_ids, ep.target_mask) if m], skip_special_tokens=False)
        self.assertNotIn("[image screenshot omitted]", sup_txt)
        self.assertNotIn("Tool loaded:", sup_txt)
        self.assertIn("The cart total is $42.00.", sup_txt)

    def test_turn_boundary_windowing_preserves_chatml_and_zero_context_loss(self) -> None:
        from src.sft_loss_mask import window_chatml_messages_on_turn_boundaries

        tools = [{"type": "function", "function": {"name": "bash", "description": "Run command"}}]
        messages: list[dict[str, str]] = [
            {"role": "system", "content": "You are an autonomous SWE agent."},
            {"role": "user", "content": "Fix all failing tests in package alpha and verify each step."},
        ]
        for turn_i in range(12):
            messages.append(
                {
                    "role": "assistant",
                    "content": (
                        f"Step {turn_i}: inspecting module_{turn_i}.py.\n"
                        f'<tool_call>\n{{"name":"bash","arguments":{{"cmd":"pytest tests/test_{turn_i}.py"}}}}\n</tool_call>'
                    ),
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "content": f"[STDOUT_{turn_i}] " + ("trace line ok; " * 20),
                }
            )
        messages.append({"role": "assistant", "content": "All 12 test modules fixed and passing."})

        full_ep = encode_assistant_only_episode(self.tok, messages, tools=tools)
        self.assertGreater(len(full_ep.input_ids), 1000)

        windows = window_chatml_messages_on_turn_boundaries(
            self.tok,
            messages,
            max_tokens=520,
            tools=tools,
            context_overlap_turns=2,
            forbid_explicit_cot=True,
        )
        self.assertGreaterEqual(len(windows), 3)

        all_sup_text_parts: list[str] = []
        for w_idx, w_ep in enumerate(windows):
            self.assertLessEqual(len(w_ep.input_ids), 520, f"Window {w_idx} exceeded max_tokens")
            rep = audit_chatml_loss_mask(self.tok, w_ep.input_ids, w_ep.target_mask)
            self.assertTrue(rep["ok"], f"Window {w_idx} violations: {rep['violations']}")
            self.assertEqual(rep["unmasked_non_assistant_tokens"], 0)
            sup_txt = self.tok.decode(
                [tid for tid, m in zip(w_ep.input_ids, w_ep.target_mask) if m],
                skip_special_tokens=False,
            )
            self.assertNotIn("autonomous SWE agent", sup_txt)
            self.assertNotIn("Fix all failing tests", sup_txt)
            self.assertNotIn("[STDOUT_", sup_txt)
            all_sup_text_parts.append(sup_txt)

        joined_sup = "\n".join(all_sup_text_parts)
        for turn_i in range(12):
            self.assertIn(f"Step {turn_i}: inspecting module_{turn_i}.py.", joined_sup)
        self.assertIn("All 12 test modules fixed and passing.", joined_sup)


if __name__ == "__main__":
    unittest.main()

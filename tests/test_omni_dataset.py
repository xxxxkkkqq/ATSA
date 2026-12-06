# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Host-only unit tests for Omni-Modal data preparation and packing."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.torch import load_file

from src.omni_vision import AUDIO_PAD_ID, IMAGE_PAD_ID, VIDEO_PAD_ID
from tools.phase2b_sources import (
    has_lean_sorry_or_admit,
    iter_goedel_lean4_episodes,
    iter_matharena_episodes,
    iter_swe_parquet_episodes,
    iter_webarena_frontier_episodes,
)
from tools.prepare_omni_dataset import (
    AUDIO_ANCHORS,
    IM_END,
    PHASE2B_STAGE_SPECS,
    VIDEO_ANCHORS,
    VISION_ANCHORS,
    OmniEpisode,
    deterministic_split,
    discover_omni_sources,
    encode_causal_episode,
    build_phase2b_curriculum,
    format_anchor_span,
    interleave_encoded_streams,
    is_synthetic_persona_sample,
    load_omni_tokenizer,
    pack_episodes,
    strip_ai_boilerplate,
    strip_explicit_cot,
    write_packed_dataset,
)


class OmniDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_omni_tokenizer()

    def test_deterministic_split_isolation(self):
        seen_by_split: dict[str, set[tuple[str, str]]] = {"train": set(), "dev": set(), "test": set()}
        for idx in range(5000):
            key = ("docmatix", f"item-{idx}")
            split_a = deterministic_split(*key)
            split_b = deterministic_split(*key)
            self.assertEqual(split_a, split_b)
            self.assertIn(split_a, seen_by_split)
            seen_by_split[split_a].add(key)

        self.assertTrue(seen_by_split["train"])
        self.assertTrue(seen_by_split["dev"])
        self.assertTrue(seen_by_split["test"])
        self.assertTrue(seen_by_split["train"].isdisjoint(seen_by_split["dev"]))
        self.assertTrue(seen_by_split["train"].isdisjoint(seen_by_split["test"]))
        self.assertTrue(seen_by_split["dev"].isdisjoint(seen_by_split["test"]))

        # Verify write_packed_dataset rejects cross-split leakage for the same (source_id, item_id)
        ep_train = encode_causal_episode(
            self.tokenizer,
            OmniEpisode(
                episode_id="docmatix/dup-1",
                source_id="docmatix",
                item_id="shared-item",
                modality="image",
                messages=(
                    ("user", f"{format_anchor_span('image', 1)}\nWhat is shown?"),
                    ("assistant", "A chart."),
                ),
            ),
            split="train",
        )
        ep_dev = encode_causal_episode(
            self.tokenizer,
            OmniEpisode(
                episode_id="docmatix/dup-2",
                source_id="docmatix",
                item_id="shared-item",
                modality="image",
                messages=(
                    ("user", f"{format_anchor_span('image', 1)}\nWhat is shown?"),
                    ("assistant", "A chart."),
                ),
            ),
            split="dev",
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "split leakage"):
                write_packed_dataset(Path(tmp), [ep_train, ep_dev], phase=1)

    def test_target_mask_strictly_on_assistant_tokens(self):
        ep = OmniEpisode(
            episode_id="test/multi-turn",
            source_id="docmatix",
            item_id="multi-1",
            modality="image",
            messages=(
                ("system", "You are a concise assistant."),
                ("user", f"{format_anchor_span('image', 1)}\nDescribe the object."),
                ("assistant", "It is a red cube."),
                ("user", "What color is it?"),
                ("assistant", "Red."),
            ),
        )
        encoded = encode_causal_episode(self.tokenizer, ep, split="train")
        ids = list(encoded.input_ids)
        mask = list(encoded.target_mask)
        self.assertEqual(len(ids), len(mask))
        self.assertFalse(mask[0])

        # Reconstruct supervised tokens and verify exact match with assistant content + <|im_end|>
        supervised_tokens = [tok for tok, m in zip(ids, mask) if m]
        decoded_supervised = self.tokenizer.decode(supervised_tokens, skip_special_tokens=False)
        self.assertEqual(
            decoded_supervised,
            f"It is a red cube.{IM_END}Red.{IM_END}",
        )

        # Ensure zero supervision on pad tokens, system/user text, or role headers
        for tok, m in zip(ids, mask):
            if tok in (IMAGE_PAD_ID, VIDEO_PAD_ID, AUDIO_PAD_ID):
                self.assertFalse(m)
        unsupervised_tokens = [tok for tok, m in zip(ids, mask) if not m]
        decoded_unsupervised = self.tokenizer.decode(unsupervised_tokens, skip_special_tokens=False)
        self.assertIn("You are a concise assistant.", decoded_unsupervised)
        self.assertIn("Describe the object.", decoded_unsupervised)
        self.assertIn("What color is it?", decoded_unsupervised)
        self.assertNotIn("It is a red cube.", decoded_unsupervised)

    def test_anchor_token_counts_match_branches(self):
        img_ep = encode_causal_episode(
            self.tokenizer,
            OmniEpisode(
                episode_id="test/img-2",
                source_id="docmatix",
                item_id="img-2",
                modality="image",
                messages=(
                    ("user", f"{format_anchor_span('image', 2)}\nCompare both pages."),
                    ("assistant", "They match."),
                ),
            ),
            split="train",
        )
        self.assertEqual(img_ep.image_anchors, 2 * VISION_ANCHORS)
        self.assertEqual(img_ep.video_anchors, 0)
        self.assertEqual(img_ep.audio_anchors, 0)

        vid_ep = encode_causal_episode(
            self.tokenizer,
            OmniEpisode(
                episode_id="test/vid-1",
                source_id="nextqa-mc",
                item_id="vid-1",
                modality="video",
                messages=(
                    ("user", f"{format_anchor_span('video', 1)}\nWhat happened?"),
                    ("assistant", "A. The ball rolled."),
                ),
            ),
            split="train",
        )
        self.assertEqual(vid_ep.video_anchors, VIDEO_ANCHORS)

        aud_ep = encode_causal_episode(
            self.tokenizer,
            OmniEpisode(
                episode_id="test/aud-1",
                source_id="librispeech-clean-100",
                item_id="aud-1",
                modality="audio",
                messages=(
                    ("user", f"{format_anchor_span('audio', 1)}\nTranscribe."),
                    ("assistant", "Hello world."),
                ),
            ),
            split="train",
        )
        self.assertEqual(aud_ep.audio_anchors, AUDIO_ANCHORS)

        # Mismatched anchor counts must be rejected
        bad_img = OmniEpisode(
            episode_id="test/bad-img",
            source_id="docmatix",
            item_id="bad-img",
            modality="image",
            messages=(
                ("user", "<|vision_start|><|image_pad|><|vision_end|>\nBad."),
                ("assistant", "No."),
            ),
        )
        with self.assertRaisesRegex(ValueError, "image anchor count"):
            encode_causal_episode(self.tokenizer, bad_img, split="train")

        bad_aud = OmniEpisode(
            episode_id="test/bad-aud",
            source_id="esc50-audio",
            item_id="bad-aud",
            modality="audio",
            messages=(
                ("user", "<|audio_start|><|audio_pad|><|audio_end|>\nBad."),
                ("assistant", "No."),
            ),
        )
        with self.assertRaisesRegex(ValueError, "audio anchor count"):
            encode_causal_episode(self.tokenizer, bad_aud, split="train")

    def test_packing_preserves_episode_boundaries_and_writes_manifest(self):
        episodes = []
        for i in range(5):
            ep = encode_causal_episode(
                self.tokenizer,
                OmniEpisode(
                    episode_id=f"docmatix/pack-{i}",
                    source_id="docmatix",
                    item_id=f"pack-{i}",
                    modality="image",
                    messages=(
                        ("user", f"{format_anchor_span('image', 1)}\nQuestion {i}?"),
                        ("assistant", f"Answer {i}."),
                    ),
                ),
                split="train",
            )
            episodes.append(ep)

        ep_len = len(episodes[0].input_ids)
        # Force 2 episodes per pack so 5 episodes produce 3 packs (2, 2, 1)
        max_pack = ep_len * 2 + 1
        packs = pack_episodes(episodes, max_pack_tokens=max_pack)
        self.assertEqual([len(p) for p in packs], [2, 2, 1])

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "phase-1"
            manifest = write_packed_dataset(out_dir, episodes, phase=1, max_pack_tokens=max_pack)
            self.assertEqual(len(manifest["shards"]), 3)
            self.assertEqual(manifest["splits"]["train"]["episodes"], 5)

            con = sqlite3.connect(out_dir / "index.sqlite")
            try:
                rows = con.execute(
                    "SELECT episode_id, shard_id, offset, length, targets FROM episodes ORDER BY shard_id, offset"
                ).fetchall()
                self.assertEqual(len(rows), 5)
                for shard_info in manifest["shards"]:
                    shard_path = out_dir / shard_info["filename"]
                    tensors = load_file(str(shard_path))
                    cu = tensors["cu_seqlens"].tolist()
                    self.assertEqual(cu[0], 0)
                    self.assertEqual(cu[-1], tensors["input_ids"].numel())
                    self.assertEqual(len(cu) - 1, shard_info["num_episodes"])
                    shard_rows = [r for r in rows if r[1] == shard_info["shard_id"]]
                    for idx, (_, _, offset, length, targets) in enumerate(shard_rows):
                        self.assertEqual(cu[idx], offset)
                        self.assertEqual(cu[idx + 1] - cu[idx], length)
                        ep_mask = tensors["target_mask"][offset : offset + length]
                        self.assertEqual(int(ep_mask.sum().item()), targets)
            finally:
                con.close()

    def test_discover_omni_sources_ignores_part_and_receipt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            sources_dir = Path(tmp) / "sources"
            doc_dir = sources_dir / "docmatix"
            doc_dir.mkdir(parents=True)
            ready_file = doc_dir / "part-0.parquet"
            ready_file.write_bytes(b"ok")
            (doc_dir / "part-0.parquet.receipt.json").write_text("{}", encoding="utf-8")
            (doc_dir / "part-1.parquet.part").write_bytes(b"partial")

            found = discover_omni_sources(sources_dir)
            self.assertEqual(found, {"docmatix": [ready_file]})

    def test_anti_boilerplate_and_persona_filter(self):
        self.assertTrue(
            is_synthetic_persona_sample("Hello! I'm Omni, a real-time AI voice assistant.")
        )
        self.assertTrue(is_synthetic_persona_sample("Normal text.", split_name="identity"))
        self.assertTrue(
            is_synthetic_persona_sample("As an AI language model, I cannot have personal views.")
        )
        self.assertFalse(
            is_synthetic_persona_sample("Use `torch.compile` on the GDN scan to fuse kernels.")
        )

        raw = (
            "Certainly! That's a great question! Let's compute the eigenvalues of A:\n"
            "det(A - lambda I) = 0.\n\n"
            "I hope this helps! Let me know if you have any other questions!"
        )
        cleaned = strip_ai_boilerplate(raw)
        self.assertEqual(
            cleaned,
            "Let's compute the eigenvalues of A:\ndet(A - lambda I) = 0.",
        )

    def test_interleave_encoded_streams_mixes_modalities_by_token_blocks(self):
        omni_eps = [
            encode_causal_episode(
                self.tokenizer,
                OmniEpisode(
                    episode_id=f"docmatix/o-{i}",
                    source_id="docmatix",
                    item_id=f"o-{i}",
                    modality="image",
                    messages=(
                        ("user", f"{format_anchor_span('image', 1)}\nQ{i}?"),
                        ("assistant", f"A{i}."),
                    ),
                ),
                split="train",
            )
            for i in range(4)
        ]
        text_eps = [
            encode_causal_episode(
                self.tokenizer,
                OmniEpisode(
                    episode_id=f"mixed-math/t-{i}",
                    source_id="mixed-math",
                    item_id=f"t-{i}",
                    modality="text",
                    messages=(("user", f"Solve x+{i}=0"), ("assistant", f"x=-{i}")),
                ),
                split="train",
            )
            for i in range(4)
        ]
        mixed = list(
            interleave_encoded_streams(
                omni_eps,
                text_eps,
                primary_block_tokens=len(omni_eps[0].input_ids),
                secondary_block_tokens=len(text_eps[0].input_ids),
            )
        )
        self.assertEqual(len(mixed), 8)
        self.assertEqual(
            [e.modality for e in mixed[:4]],
            ["image", "text", "image", "text"],
        )

    def test_tool_role_masking_and_multiturn_supervision(self):
        ep = OmniEpisode(
            episode_id="test/agent-tool",
            source_id="longtail-swe-opus55",
            item_id="repo__issue-1",
            modality="text",
            messages=(
                ("system", "You are an autonomous SWE agent."),
                ("user", "Fix off-by-one bug in `parse.py`."),
                (
                    "assistant",
                    'Inspecting `parse.py`.\n<tool_call>\n{"name":"bash","arguments":{"cmd":"pytest"}}\n</tool_call>',
                ),
                ("tool", "[tool=bash]\n1 failed in 0.12s"),
                ("assistant", "Patched `parse.py`; all tests pass."),
            ),
        )
        encoded = encode_causal_episode(self.tokenizer, ep, split="train")
        self.assertEqual(len(encoded.supervised_ranges), 2)
        sup_ids = [t for t, m in zip(encoded.input_ids, encoded.target_mask) if m]
        unsup_ids = [t for t, m in zip(encoded.input_ids, encoded.target_mask) if not m]
        sup_txt = self.tokenizer.decode(sup_ids, skip_special_tokens=False)
        unsup_txt = self.tokenizer.decode(unsup_ids, skip_special_tokens=False)
        self.assertIn("<tool_call>", sup_txt)
        self.assertIn("Patched `parse.py`; all tests pass.", sup_txt)
        self.assertNotIn("1 failed in 0.12s", sup_txt)
        self.assertIn("1 failed in 0.12s", unsup_txt)

    def test_strip_explicit_cot_and_forbid_think_tokens(self):
        raw = (
            "<think>\nLet me ponder step by step...\n</think>\n"
            "Sure! Here is the closed-form integral:\n"
            "<thought>internal check</thought>\n"
            "I = pi / 4.\n\nI hope this helps!"
        )
        cleaned = strip_explicit_cot(raw)
        self.assertNotIn("<think>", cleaned)
        self.assertNotIn("ponder", cleaned)
        self.assertNotIn("<thought>", cleaned)
        self.assertEqual(cleaned, "Here is the closed-form integral:\n\nI = pi / 4.")

        dirty_ep = OmniEpisode(
            episode_id="test/dirty-cot",
            source_id="arxivmath-1026",
            item_id="p1",
            modality="text",
            messages=(
                ("user", "Compute 2 + 2."),
                ("assistant", "<think>2+2=4</think>\n4"),
            ),
        )
        with self.assertRaisesRegex(ValueError, "explicit <think> token forbidden"):
            encode_causal_episode(self.tokenizer, dirty_ep, split="train")

    def test_lean_sorry_rejection_and_frontier_converters(self):
        self.assertFalse(
            has_lean_sorry_or_admit("theorem t : 1 + 1 = 2 := by\n  -- no sorry needed\n  rfl")
        )
        self.assertTrue(has_lean_sorry_or_admit("theorem t : 1 + 1 = 2 := by\n  sorry"))
        self.assertTrue(has_lean_sorry_or_admit("lemma l : True := by admit"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1) MathArena parquet with `type == "cot"` + `tool_call` + `tool_response`
            ma_path = tmp_dir / "ma.parquet"
            ma_msgs = [
                {"role": "user", "content": "Find the minimal polynomial of sqrt(2)."},
                {"role": "assistant", "type": "cot", "content": "Secret chain of thought..."},
                {
                    "role": "assistant",
                    "type": "tool_call",
                    "tool_name": "python",
                    "tool_call_id": "c1",
                    "arguments": {"code": "import sympy as sp; print(sp.minpoly(sp.sqrt(2)))"},
                },
                {
                    "role": "tool_response",
                    "tool_name": "python",
                    "tool_call_id": "c1",
                    "content": "x**2 - 2",
                },
                {"role": "assistant", "type": "cot", "content": "Verified with sympy."},
                {
                    "role": "assistant",
                    "type": "response",
                    "content": "The minimal polynomial over Q is $x^2 - 2$, which is irreducible by Eisenstein at $p=2$.",
                },
            ]
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "problem_idx": "7",
                            "model_name": "Gemini 4 Argon",
                            "model_config": "gemini/gemini-4-argon",
                            "idx_answer": 0,
                            "all_messages": json.dumps(ma_msgs),
                            "user_message": "Find the minimal polynomial of sqrt(2).",
                            "answer": "The minimal polynomial over Q is $x^2 - 2$, irreducible over $\\mathbb{Q}$ by Eisenstein's criterion at $p = 2$.",
                            "correct": True,
                        }
                    ]
                ),
                ma_path,
            )
            ma_eps = list(
                iter_matharena_episodes("arxivmath-1026", ma_path, episode_cls=OmniEpisode)
            )
            self.assertGreaterEqual(len(ma_eps), 1)
            tir_ep = ma_eps[0]
            rendered = "".join(c for _, c in tir_ep.messages)
            self.assertNotIn("Secret chain of thought", rendered)
            self.assertNotIn("Verified with sympy", rendered)
            self.assertIn("<tool_call>", rendered)
            enc_ma = encode_causal_episode(self.tokenizer, tir_ep, split="train")
            self.assertEqual(len(enc_ma.supervised_ranges), 2)

            # 2) Goedel Lean 4 parquet: strip informal monologue and reject sorry
            g_path = tmp_dir / "goedel.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": "Complete:\n```lean4\nimport Mathlib\ntheorem add_zero_eq (n : Nat) : n + 0 = n := by sorry\n```",
                                },
                                {
                                    "role": "assistant",
                                    "content": "### Detailed Proof\nLong informal preamble...\n```lean4\nimport Mathlib\ntheorem add_zero_eq (n : Nat) : n + 0 = n := by\n  simp\n```",
                                },
                            ]
                        },
                        {
                            "messages": [
                                {"role": "user", "content": "Prove false"},
                                {
                                    "role": "assistant",
                                    "content": "```lean4\ntheorem bad : False := by sorry\n```",
                                },
                            ]
                        },
                    ]
                ),
                g_path,
            )
            g_eps = list(iter_goedel_lean4_episodes(g_path, episode_cls=OmniEpisode))
            self.assertEqual(len(g_eps), 1)
            self.assertNotIn("Long informal preamble", g_eps[0].messages[1][1])
            self.assertIn("theorem add_zero_eq", g_eps[0].messages[1][1])

            # 3) SWE parquet (`claude-opus-5.5`, `resolved == 1`)
            swe_path = tmp_dir / "swe.parquet"
            swe_traj = {
                "prompts": [
                    {"role": "system", "content": "Fix repository bugs directly."},
                    {"role": "user", "content": "Fix crash on empty list."},
                ],
                "events": [
                    {
                        "type": "tool_call",
                        "tool": "Bash",
                        "tool_call_id": "t1",
                        "input": {"command": "pytest"},
                    },
                    {
                        "type": "tool_result",
                        "tool_call_id": "t1",
                        "content": "1 passed",
                    },
                    {
                        "type": "final_message",
                        "content": "Fixed empty-list guard and verified pytest.",
                    },
                ],
            }
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "trajectory_id": "opus55-1",
                            "instance_id": "org__repo-42",
                            "model": "claude-opus-5-5",
                            "canonical_model": "claude-opus-5.5",
                            "scaffold": "claude-code",
                            "resolved": 1,
                            "trajectory": json.dumps(swe_traj),
                            "model_patch": "diff --git a/a.py b/a.py",
                        }
                    ]
                ),
                swe_path,
            )
            swe_eps = list(
                iter_swe_parquet_episodes(
                    "longtail-swe-opus55", swe_path, episode_cls=OmniEpisode
                )
            )
            self.assertEqual(len(swe_eps), 1)
            enc_swe = encode_causal_episode(self.tokenizer, swe_eps[0], split="train")
            self.assertEqual(len(enc_swe.supervised_ranges), 2)

            # 4) WebArena-Pro Harbor JSONL with base64 blob stripped
            wa_path = tmp_dir / "gemini-4-neon.jsonl"
            wa_row = {
                "cohort_id": "gemini-4-neon",
                "task_id": "10",
                "trial_id": "tr-10",
                "success": 1,
                "steps": [
                    {"source": "user", "message": "Open settings page."},
                    {
                        "source": "agent",
                        "message": "",
                        "tool_calls": [
                            {
                                "tool_call_id": "call_1",
                                "function_name": "browser_click",
                                "arguments": {"ref": "btn1"},
                            }
                        ],
                        "observation": {
                            "results": [
                                {
                                    "source_call_id": "call_1",
                                    "content": "Page opened iVBORw0KGgo" + ("A" * 200),
                                }
                            ]
                        },
                    },
                    {"source": "agent", "message": "Settings page is open."},
                ],
            }
            wa_path.write_text(json.dumps(wa_row) + "\n", encoding="utf-8")
            wa_eps = list(iter_webarena_frontier_episodes(wa_path, episode_cls=OmniEpisode))
            self.assertEqual(len(wa_eps), 1)
            self.assertNotIn("iVBORw0KGgo", wa_eps[0].messages[2][1])
            self.assertEqual(set(PHASE2B_STAGE_SPECS), {"32k", "64k", "256k"})

            # 5) Single-pass `build_phase2b_curriculum` routing & zero-<think> packing check
            sources_root = tmp_dir / "sources"
            (sources_root / "longtail-swe-opus55").mkdir(parents=True)
            (sources_root / "webarena-pro-frontier").mkdir(parents=True)
            (sources_root / "cpt-finemath-4plus").mkdir(parents=True)
            (sources_root / "longtail-swe-opus55/train.parquet").write_bytes(swe_path.read_bytes())
            (sources_root / "webarena-pro-frontier/gemini-4-neon.jsonl").write_bytes(
                wa_path.read_bytes()
            )
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "url": "https://example.org/math",
                            "text": ("Theorem 1. Let G be a finite group acting on X. " * 90),
                            "score": 4.6,
                            "token_count": 1200,
                        }
                    ]
                ),
                sources_root / "cpt-finemath-4plus/part0.parquet",
            )
            out_root = tmp_dir / "prepared-2b"
            summaries = build_phase2b_curriculum(
                self.tokenizer,
                output_dir=out_root,
                stages=("32k", "64k", "256k"),
                sources_dir=sources_root,
                mixed_dir=tmp_dir / "empty-mixed",
                phase2a_dir=tmp_dir / "empty-p2a",
                phase1_dir=tmp_dir / "empty-p1",
            )
            self.assertEqual(set(summaries.keys()), {"32k", "64k", "256k"})
            self.assertTrue((out_root / "phase-2b-32k/manifest.json").is_file())
            total_packed_eps = sum(
                s["episodes"] for s in summaries["32k"]["splits"].values()
            )
            self.assertEqual(total_packed_eps, 3)


if __name__ == "__main__":
    unittest.main()

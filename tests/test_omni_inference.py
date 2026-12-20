"""Inference CLI/control flow and CUDA parity against the existing packed core."""

from __future__ import annotations

from contextlib import nullcontext, redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.omni_inference import generate_batch, inference_context
from tools.infer_omni_modal import checkpoint_workspaces, parse_args, serialize_prompt

ROOT = Path(__file__).resolve().parents[1]


class OmniInferenceHostTest(unittest.TestCase):
    def test_cli_retains_training_streaming_configuration_without_loading_model(self):
        result = subprocess.run(
            [
                sys.executable, "-B", str(ROOT / "tools/infer_omni_modal.py"),
                "generate", "--prompt", "17+25?", "--sweep1-token-chunk", "16384", "--dry-run",
            ],
            check=True, capture_output=True, text=True,
        )
        config = json.loads(result.stdout)["config"]
        self.assertEqual(config["source_entry"], "src/phase_trainer_common.py")
        self.assertEqual(config["forward"], "OmniModalModel.forward_packed")
        self.assertTrue(config["long_context_chunking"])
        self.assertEqual(config["sweep1_token_chunk"], 16384)
        self.assertEqual(config["memory_scan_chunk"], 16384)
        self.assertEqual(config["verify_margin"], 0.0625)

    def test_checkpoint_topology_restores_single_workspace_and_rejects_multi_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps({"contract": {"sweep2_workspaces": 1}}))
            self.assertEqual(checkpoint_workspaces(root), 1)
            self.assertEqual(checkpoint_workspaces(root, 1), 1)
            with self.assertRaises(ValueError):
                checkpoint_workspaces(root, 3)
            (root / "manifest.json").write_text(json.dumps({"contract": {}}))
            self.assertEqual(checkpoint_workspaces(root), 1)
            (root / "manifest.json").write_text(json.dumps({"contract": {"sweep2_workspaces": 2}}))
            with self.assertRaises(ValueError):
                checkpoint_workspaces(root)

    def test_generation_batches_unfinished_prompts_without_truncation_and_preserves_order(self):
        first_prompt = list(range(1, 201))
        second_prompt = [8, 9]
        sampled = [SimpleNamespace(tolist=lambda: [11, 99]), SimpleNamespace(tolist=lambda: [99])]
        seen = []

        def logits(_omni, prompts, *, device, optimize, dense_token_limit):
            seen.append([list(prompt) for prompt in prompts])
            self.assertTrue(optimize)
            self.assertEqual(dense_token_limit, 8192)
            return object()

        with (
            patch("src.omni_inference._model_device", return_value="cuda:0"),
            patch("src.omni_inference._synchronize"),
            patch("src.omni_inference.inference_context", return_value=nullcontext()),
            patch("src.omni_inference.next_token_logits", side_effect=logits),
            patch("src.phase_trainer_common.sample_top_p", side_effect=sampled),
        ):
            result = generate_batch(
                object(), [first_prompt, second_prompt], max_new_tokens=8, stop_ids={99}
            )
        self.assertEqual(seen, [[first_prompt, second_prompt], [first_prompt + [11]]])
        self.assertEqual(result["token_ids"], [[11, 99], [99]])
        self.assertEqual(result["generated_tokens"], 3)
        self.assertEqual(result["decode_tokens"], 1)
        self.assertEqual(result["prompt_tokens"], 202)
        self.assertTrue(result["context_recomputed"])
        self.assertEqual(result["decode_cache"], "none")
        self.assertEqual(result["implementation"], "optimized")
        self.assertFalse(result["reference_equivalent"])
        self.assertEqual(first_prompt, list(range(1, 201)))

    def test_prompt_serialization_and_invalid_generation_options(self):
        self.assertEqual(
            serialize_prompt("hello", "brief"),
            "<|im_start|>system\nbrief<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
        )
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["benchmark", "--data-dir", "/tmp/data", "--benchmark-repeats", "0"])
        with self.assertRaises(ValueError):
            generate_batch(object(), [[]], max_new_tokens=1, stop_ids=set())
        with self.assertRaises(ValueError):
            generate_batch(object(), [[1]], max_new_tokens=0, stop_ids=set())
        with self.assertRaises(ValueError):
            generate_batch(object(), [[1]], max_new_tokens=1, stop_ids=set(), dense_token_limit=-1)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["generate", "--prompt", "hello", "--dense-token-limit", "-1"])

    def test_invalid_decode_ranking_and_verification_options_fail_before_model_loading(self):
        from src.omni_inference import next_token_logits

        invalid_options = (
            {"logits_dtype": "float32"},
            {"verify_greedy": "strict"},
            {"reference_backend": "dense"},
            {"verify_margin": -0.01},
            {"verify_margin": float("nan")},
            {"verify_margin": float("inf")},
            {"verify_greedy": "always"},
            {"decode_cache": "incremental", "verify_greedy": "adaptive", "temperature": 0.5},
            {"fused_norms": True},
        )
        with patch("src.omni_inference._model_device", side_effect=AssertionError("model access before validation")):
            for options in invalid_options:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    generate_batch(object(), [[1]], max_new_tokens=1, stop_ids=set(), **options)
            with self.assertRaises(ValueError):
                next_token_logits(object(), [[1]], logits_dtype="float32")

    def test_cli_precision_and_verification_recipe_is_validated_without_loading_model(self):
        base = ["generate", "--prompt", "hello"]
        args = parse_args(base + [
            "--decode-cache", "incremental", "--cuda-graph", "--logits-dtype", "fp32",
            "--fused-norms", "--verify-greedy", "adaptive", "--verify-margin", "0.125",
        ])
        self.assertEqual(args.logits_dtype, "fp32")
        self.assertTrue(args.fused_norms)
        self.assertTrue(args.cuda_graph)
        self.assertEqual(args.verify_greedy, "adaptive")
        self.assertEqual(args.verify_margin, 0.125)
        strict = parse_args(base + ["--decode-cache", "incremental", "--verify-greedy", "always"])
        self.assertEqual(strict.verify_greedy, "always")
        invalid = (
            ["--logits-dtype", "float32"],
            ["--verify-greedy", "always"],
            ["--fused-norms"],
            ["--verify-margin", "-0.01"],
            ["--verify-margin", "nan"],
            ["--verify-margin", "inf"],
            ["--decode-cache", "incremental", "--verify-greedy", "adaptive", "--temperature", "0.5"],
        )
        for options in invalid:
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(base + options)

    def test_always_verification_checks_prefill_and_uses_reference_argmax(self):
        # The draft sampler deliberately disagrees with the complete-prefix
        # reference. Verification must take the reference argmax directly,
        # including at the very first emission before constructing a graph.
        prompts = [[3, 4]]
        draft_ids = SimpleNamespace(tolist=lambda: [77])
        reference_ids = SimpleNamespace(tolist=lambda: [99])
        reference_logits = SimpleNamespace(argmax=lambda dim: reference_ids)
        calls = []

        class PrefillOnlyCache:
            def __init__(self, _omni, *, max_new_tokens):
                self.max_new_tokens = max_new_tokens

            def prefill(self, sequences):
                self.sequences = [list(sequence) for sequence in sequences]
                return object()

            def step(self, _tokens):
                raise AssertionError("a corrected prefill EOS must end generation")

        def reference(_omni, sequences, *, device, optimize, dense_token_limit, reference_backend):
            calls.append([list(sequence) for sequence in sequences])
            self.assertEqual(device, "cuda:0")
            self.assertFalse(optimize)
            self.assertEqual(dense_token_limit, 0)
            self.assertEqual(reference_backend, "shared_archive")
            return reference_logits

        with (
            patch("src.omni_inference._model_device", return_value="cuda:0"),
            patch("src.omni_inference._synchronize"),
            patch("src.omni_inference.inference_context", return_value=nullcontext()),
            patch("src.omni_inference.next_token_logits", side_effect=reference),
            patch("src.omni_decode.IncrementalDecodeCache", PrefillOnlyCache),
            patch("src.omni_decode.CudaGraphGreedyDecode", side_effect=AssertionError("unexpected graph capture")),
            patch("src.phase_trainer_common.sample_top_p", return_value=draft_ids) as sampler,
        ):
            result = generate_batch(
                object(), prompts, max_new_tokens=4, stop_ids={99},
                decode_cache="incremental", verify_greedy="always",
            )
        self.assertEqual(calls, [prompts])
        self.assertEqual(prompts, [[3, 4]])
        self.assertEqual(result["token_ids"], [[99]])
        self.assertEqual(result["verification_steps"], 1)
        self.assertEqual(result["verified_tokens"], 1)
        self.assertEqual(result["corrected_tokens"], 1)
        self.assertTrue(result["reference_equivalent"])
        self.assertEqual(result["logits_dtype"], "bf16")
        self.assertEqual(result["decode_tokens"], 0)
        self.assertEqual(sampler.call_count, 1)

    def test_inference_context_restores_mixed_training_modes_even_on_failure(self):
        import torch

        class FakeModule:
            pass

        class FakeOmni:
            def __init__(self):
                self.training = True
                self.engine = FakeModule()
                self.engine.training = True
                self.engine.gradient_checkpointing = True
                self.frozen_encoder = FakeModule()
                self.frozen_encoder.training = False

            def modules(self):
                return iter((self, self.engine, self.frozen_encoder))

            def eval(self):
                for module in self.modules():
                    module.training = False

        omni = FakeOmni()
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with inference_context(omni):
                self.assertFalse(torch.is_inference_mode_enabled())
                self.assertFalse(torch.is_grad_enabled())
                self.assertFalse(omni.training)
                self.assertFalse(omni.engine.gradient_checkpointing)
                raise RuntimeError("interrupted")
        self.assertFalse(torch.is_inference_mode_enabled())
        self.assertTrue(omni.training)
        self.assertTrue(omni.engine.training)
        self.assertFalse(omni.frozen_encoder.training)
        self.assertTrue(omni.engine.gradient_checkpointing)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
class OmniInferenceCudaTest(unittest.TestCase):
    def test_generation_metadata_matches_training_builders_in_every_field(self):
        from dataclasses import fields
        from src.omni_core import build_packed_metadata, build_sweep2_schedule
        from src.omni_inference import _generation_metadata

        device = torch.device("cuda:0")
        for lengths in ([1], [1, 7, 96, 2], [257, 31, 1, 128]):
            packed = build_packed_metadata(list(lengths), device)
            mask = torch.zeros(sum(lengths), dtype=torch.bool, device=device)
            mask[packed.cu_seqlens_i64[1:] - 1] = True
            schedule = build_sweep2_schedule(packed, mask)
            got_packed, got_schedule = _generation_metadata(list(lengths), device)
            for reference, received in ((packed, got_packed), (schedule, got_schedule)):
                for field in fields(reference):
                    expected, actual = getattr(reference, field.name), getattr(received, field.name)
                    if isinstance(expected, torch.Tensor):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    else:
                        self.assertEqual(actual, expected)

    def test_sparse_batched_next_token_matches_independent_full_forward(self):
        from torch import nn
        from src.omni_core import build_packed_metadata, build_sweep2_schedule
        from src.omni_inference import inference_context, next_token_logits
        from tests.test_omni_long_context import _build_compact_cuda_engine

        device = torch.device("cuda:0")
        engine = _build_compact_cuda_engine(device)

        class LanguageOnlyOmni(nn.Module):
            def __init__(self, engine):
                super().__init__()
                self.engine = engine

            def forward_packed(self, ids, packed, schedule):
                return self.engine.forward_packed(packed, schedule, input_ids=ids)

        omni = LanguageOnlyOmni(engine)
        prompts = [list(range(1, 33)), list(range(40, 56))]
        for chunked in (False, True):
            with self.subTest(long_context_chunking=chunked):
                engine.configure_long_context_chunking(
                    chunked, sweep1_token_chunk=64, memory_scan_chunk=32
                )
                with inference_context(omni):
                    baseline = next_token_logits(omni, prompts, device=device, optimize=False)
                    fast_metadata = next_token_logits(omni, prompts, device=device, dense_token_limit=0)
                    torch.testing.assert_close(fast_metadata, baseline, rtol=0, atol=0)
                    shared = next_token_logits(
                        omni, prompts, device=device, optimize=False, dense_token_limit=0,
                        reference_backend="shared_archive",
                    )
                    torch.testing.assert_close(shared, baseline, rtol=0, atol=0)
                    got = next_token_logits(omni, prompts, device=device)
                    precise = next_token_logits(omni, prompts, device=device, logits_dtype="fp32")
                    self.assertEqual(got.dtype, torch.bfloat16)
                    self.assertEqual(precise.dtype, torch.float32)
                    torch.testing.assert_close(precise, got.float(), rtol=0.004, atol=0.002)
                    self.assertTrue(bool((precise != precise.bfloat16().float()).any()))
                    self.assertEqual(engine.long_context_chunking, chunked)
                    references = []
                    for prompt in prompts:
                        ids = torch.tensor(prompt, dtype=torch.long, device=device)
                        packed = build_packed_metadata([len(prompt)], device)
                        schedule = build_sweep2_schedule(packed, torch.ones_like(ids, dtype=torch.bool))
                        hidden = omni.forward_packed(ids, packed, schedule)
                        references.append(torch.nn.functional.linear(hidden[-1:], engine.core.lm_head.weight))
                    reference = torch.cat(references)
                torch.testing.assert_close(got.float(), reference.float(), rtol=0.03, atol=0.03)
                cosine = torch.nn.functional.cosine_similarity(got.float(), reference.float(), dim=-1)
                self.assertTrue(bool((cosine > 0.999).all()))
        self.assertTrue(omni.training)
        self.assertTrue(engine.gradient_checkpointing)

        engine.configure_long_context_chunking(True)
        with patch.object(omni, "forward_packed", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                next_token_logits(omni, prompts, device=device)
        self.assertTrue(engine.long_context_chunking)

    def test_inference_then_training_reuses_packed_metadata_without_inference_tensor_cache(self):
        from torch import nn
        from src.omni_core import build_packed_metadata, build_sweep2_schedule
        from tests.test_omni_long_context import _build_compact_cuda_engine

        device = torch.device("cuda:0")
        engine = _build_compact_cuda_engine(device)
        engine.configure_long_context_chunking(True, sweep1_token_chunk=64, memory_scan_chunk=32)

        class LanguageOnlyOmni(nn.Module):
            def __init__(self, engine):
                super().__init__()
                self.engine = engine

            def forward_packed(self, ids, packed, schedule):
                return self.engine.forward_packed(packed, schedule, input_ids=ids)

        omni = LanguageOnlyOmni(engine)
        ids = torch.arange(1, 65, dtype=torch.long, device=device)
        packed = build_packed_metadata([32, 32], device)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[[15, 31, 47, 63]] = True
        schedule = build_sweep2_schedule(packed, mask)
        for _ in range(2):
            with inference_context(omni):
                inferred = omni.forward_packed(ids, packed, schedule)
                self.assertFalse(inferred.requires_grad)
                self.assertFalse(inferred.is_inference())
            omni.train()
            engine.zero_grad(set_to_none=True)
            trained = omni.forward_packed(ids, packed, schedule)
            trained.float().square().mean().backward()
            torch.testing.assert_close(trained.detach().float(), inferred.float(), rtol=0.01, atol=0.02)
            grad = engine.core.stem["0"].linear_attn.in_proj_qkv.weight.grad
            self.assertIsNotNone(grad)
            self.assertTrue(bool(torch.isfinite(grad).all()))


if __name__ == "__main__":
    unittest.main()

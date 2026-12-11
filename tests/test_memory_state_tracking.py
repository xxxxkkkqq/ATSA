"""Host checks for the deterministic state oracle and probe metric accounting."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
from types import SimpleNamespace
import unittest

from tools import eval_memory_state_tracking as probe


class CharacterTokenizer:
    def encode(self, text, *, add_special_tokens=False):
        return [ord(character) for character in text]


class MemoryStateTrackingHostTest(unittest.TestCase):
    def test_aliases_follow_cells_but_copy_is_a_snapshot_and_swap_updates_both(self):
        events = [probe.event("SET", "a", 2), probe.event("SET", "b", 3),
                  probe.event("ALIAS", "x", "a"), probe.event("ALIAS", "y", "x"),
                  probe.event("COPY", "b", "y"), probe.event("SET", "a", 7),
                  probe.event("SWAP", "a", "b"), probe.event("COPY", "c", "y")]
        cells, aliases = probe.execute_events(events)
        self.assertEqual(cells, {"a": 2, "b": 7, "c": 2})
        self.assertEqual(aliases, {"x": "a", "y": "x"})
        with self.assertRaisesRegex(ValueError, "cyclic"):
            probe.execute_events(events + [probe.event("ALIAS", "x", "y")])

    def test_cases_fill_exact_input_length_and_reuse_the_same_program_across_lengths(self):
        tokenizer = CharacterTokenizer()
        short = probe.build_case(tokenizer, context_tokens=8192, seed=123, distractors_per_block=4)
        long = probe.build_case(tokenizer, context_tokens=16384, seed=123, distractors_per_block=4)
        self.assertEqual(short, probe.build_case(tokenizer, context_tokens=8192, seed=123, distractors_per_block=4))
        for case, length in ((short, 8192), (long, 16384)):
            self.assertEqual(case["actual_input_tokens"], length)
            self.assertEqual(len(case["prompt_token_ids"]) + len(case["answer_token_ids"]) - 1, length)
            self.assertEqual({row["op"] for row in case["events"] if row["critical"]}, {"SET", "COPY", "SWAP", "ALIAS"})
            self.assertEqual(len(case["noise_segments"]), 6)
            self.assertGreater(case["last_critical_update_distance_tokens"], 0)
            self.assertTrue(all(row["distance_to_query_tokens"] >= 0 for row in case["events"]))
            cells, _ = probe.execute_events(case["events"])
            self.assertEqual(case["answer"], " ".join(str(cells[name]) for name in case["query"]))
            self.assertEqual(len(set(case["answer"].split())), 2)
        self.assertEqual(short["answer"], long["answer"])
        self.assertEqual([(row["op"], row["args"]) for row in short["events"]],
                         [(row["op"], row["args"]) for row in long["events"]])
        self.assertGreater(long["earliest_critical_update_distance_tokens"],
                           short["earliest_critical_update_distance_tokens"])
        with self.assertRaisesRegex(ValueError, "cannot fit"):
            probe.build_case(tokenizer, context_tokens=128, seed=123)

    def test_beta_statistics_weight_tokens_instead_of_averaging_chunk_means(self):
        stats = probe.BetaStatistics()
        stats.add_block(1, [0.2, 0.1], [0.04, 0.01], [0.2, 0.1], [0.2, 0.1])
        stats.add_block(3, [0.3, 0.9], [0.03, 0.27], [0.1, 0.3], [0.1, 0.3])
        report = stats.report()
        self.assertEqual(report["tokens_observed"], 4)
        self.assertAlmostEqual(report["slots"][0]["mean"], 0.125)
        self.assertAlmostEqual(report["slots"][1]["mean"], 0.25)
        self.assertEqual(report["observed_slowest_slot"], 0)
        self.assertTrue(report["beta_is_dynamic"])
        with self.assertRaisesRegex(FloatingPointError, "non-finite"):
            stats.add_block(1, [float("nan"), 0.1], [0.1, 0.1], [0.1, 0.1], [0.1, 0.1])

    def test_bypass_restores_alpha_on_error_and_temporary_method_restores_class_method(self):
        class Memory:
            def read(self, query, bank):
                return query, bank

        memory = Memory()
        engine = SimpleNamespace(alpha=0.1, memory=memory)
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with probe.memory_intervention(engine, "bypass_memory"):
                self.assertEqual(engine.alpha, 0.0)
                raise RuntimeError("stop")
        self.assertEqual(engine.alpha, 0.1)
        with probe._temporary_method(memory, "read", lambda q, b: "patched"):
            self.assertEqual(memory.read(None, None), "patched")
        self.assertNotIn("read", memory.__dict__)
        self.assertEqual(memory.read(1, 2), (1, 2))

    def test_summary_distinguishes_teacher_forcing_and_reports_failed_full_as_inconclusive(self):
        def metrics(nll, correct, generated=False):
            return {"teacher_forced_nll": nll, "answer_tokens": 3,
                    "teacher_forced_correct_tokens": correct,
                    "teacher_forced_all_answer_tokens_correct": correct == 3,
                    "generated_exact_match": generated}

        row = {"actual_input_tokens": 32768, "modes": {
            "full": metrics(1.0, 2), "bypass_memory": metrics(1.2, 1),
            "slow_slot_state_zero": metrics(1.1, 2)}}
        result = probe.summarize_cases([row])["32768"]
        self.assertEqual(result["status"], "inconclusive_full_model_failed_all_cases")
        self.assertAlmostEqual(result["paired"]["bypass_memory"]["ablation_minus_full_mean_nll"], 0.2)
        self.assertIn("generated_exact_match_accuracy", result["modes"]["full"])
        row["modes"]["full"] = metrics(0.1, 3, True)
        result = probe.summarize_cases([row])["32768"]
        self.assertEqual(result["status"], "exploratory_paired_comparison")
        self.assertEqual(result["paired"]["bypass_memory"]["full_only_all_answer_correct"], 1)

    def test_cli_short_probe_runs_without_loading_numerical_code(self):
        args = probe.parse_args(["--contexts", "2048", "--cases-per-length", "1"])
        self.assertEqual(args.contexts, [2048])
        with redirect_stdout(io.StringIO()):
            self.assertEqual(probe.main(["--dry-run", "--unit", "atsa-native-memory.service",
                                         "--maximum", "4294967296"]), 0)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            probe.parse_args(["--generation-tokens", "-1"])


if __name__ == "__main__":
    unittest.main()

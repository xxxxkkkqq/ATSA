# SPDX-License-Identifier: Apache-2.0
"""Model-free regression tests for the target-shift numerical diagnostic."""

from fractions import Fraction as F
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import analyze_target_shift as bounds


DATA = Path(__file__).resolve().parents[1] / "tools" / "target_shift.json"
FORMAT = "Return a single exact number without units, as an integer or a fraction in lowest terms."


def _schedule(width, height, extra, budget):
    within = sum(min(height, budget // (x + extra)) for x in range(1, width + 1))
    return within, width * height - within


# Independent solutions in question order. For the walk, E[i] = i (last-i) / (2p).
GOLD = {
    "inspection-1": (F(21, 21 + 34), F(21, 84)),
    "inspection-2": (F(27, 27 + 39), F(27, 96)),
    "tank-1": (1820 // 7 + 13 * 23, F(1560 + 445 - 299, 1000)),
    "tank-2": (2310 // 6 + 17 * 38, F(1925 + 275 - 646, 100)),
    "recorder-1": _schedule(12, 9, 3, 46),
    "recorder-2": _schedule(14, 11, 2, 54),
    "springs-1": (F(35 * 91, 35 + 91), F(800, 35) + F(800, 91)),
    "springs-2": (F(44 * 77, 44 + 77), F(900, 44) + F(900, 77)),
    "microstates-1": (comb(7, 3) * 64, F(comb(7, 3) * 64, 5**7)),
    "microstates-2": (comb(8, 3) * 8, F(comb(8, 3) * 8, 3**8)),
    "walk_time-1": (4 * 7 * 4, 112 * F(35, 1000)),
    "walk_time-2": (5 * 8 * F(9, 2), 180 * F(42, 60)),
}


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _history(*events):
    turns = []
    for kind, status, body in events:
        feedback = f"<|im_end|>\n<|im_start|>tool\n{body}<|im_end|>\n<|im_start|>assistant\n"
        turns.append(dict(assistant="<tool_call>...</tool_call>", feedback_chatml=feedback))
    return dict(turns=turns + [dict(assistant="", feedback_chatml="")],
                python_results=[e[0] for e in events] + [None],
                turn_tool_status=[e[1] for e in events] + ["none"],
                python_succeeded=any(e[0] and e[1] == "ok" for e in events))


def _report(step=1, submissions=None, outputs=None):
    rows = []
    pairs = json.loads(DATA.read_bytes())
    for i in (0, 1):
        for pair in pairs:
            name, family = pair["pair_id"], pair["family"]
            key = f"{name}/{i}"
            gold = str(GOLD[name][i])
            value = gold if submissions is None else submissions.get(key)
            final = value if value is not None else "3 or 4"
            body = (outputs or {}).get(key)
            history = _history() if body is None else _history(
                ("other_output" if body == "[]" else "single_value", "ok", body))
            history["turns"][-1]["assistant"] = final
            rows.append(dict(
                task_id=f"target_shift/{key}", pair_id=name, family=family, target=i, split="eval",
                rl_track="stem_logic_long" if family in ("springs", "microstates") else "math_tir",
                prompt=f"{pair['scenario']} {pair['questions'][i]} {FORMAT}", prompt_tokens=1,
                input_ids=[len(rows) + 1, 100], ground_truth=gold, verifier_type="math",
                verifier_payload={"exact_fraction" if "/" in gold else "exact_integer": True},
                final_answer=final, submitted_value=value, reward=float(value == gold),
                tool_calls=int(body is not None), python_called=body is not None, python_failed=False,
                **history))
    protocol = dict(schema="atsa-target-shift-v1", dataset_sha256=sha256(DATA.read_bytes()).hexdigest(),
                    task_ids=[r["task_id"] for r in rows], wave_size=12,
                    prompt_sha256=_digest([r["input_ids"][:1] for r in rows]),
                    evaluator_sha256="a" * 64, knowledge_sha256="b" * 64,
                    decode=dict(group_size=1, temperature=0.0))
    checkpoint = dict(step=step, name=f"step-{step:06d}-round-{step:06d}", model_sha256=_digest(step))
    calls = sum(r["tool_calls"] for r in rows)
    summary = dict(episodes=24, pairs=12, correct=sum(int(r["reward"]) for r in rows),
                   valid_values=sum(r["submitted_value"] is not None for r in rows),
                   python_succeeded=calls, python_called=calls, python_failed=0, tool_calls=calls)
    return dict(complete=True, protocol=protocol, protocol_sha256=_digest(protocol),
                checkpoint=checkpoint, records=rows, summary=summary)


class TargetBoundsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def write(self, report):
        path = self.root / f"{report['checkpoint']['step']}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        return path

    def test_boundary_inclusion_and_pair_weights(self):
        for name, (x, y) in GOLD.items():
            pair = bounds.RULES[name]
            self.assertTrue(pair.consistent(F(x), F(y)), name)
            for i, target in enumerate(pair.targets):
                for edge in (target.lower, target.upper):
                    self.assertEqual("bounds" in target.violations(F(edge)), not name.startswith("recorder"))
                edited = [F(x), F(y)]
                edited[i] += target.quantum or 1
                self.assertFalse(target.violations(edited[i]), (name, i))
                self.assertFalse(pair.consistent(*edited), (name, i))
        self.assertEqual(bounds.RULES["walk_time-2"].targets[0].violations(F(227, 2)), [])
        self.assertEqual(bounds.RULES["tank-1"].targets[1].violations(F("1.7061")), ["granularity"])

    def test_python_history_and_feedback_roles(self):
        first = ("single_value", "ok", "  −1/4\n")
        second = ("single_value", "ok", ".75")
        failure = ("name", "error", "NameError")
        many = ("other_output", "ok", "1 2")
        self.assertEqual(bounds.last_python(_history(first, failure)), "-1/4")
        self.assertEqual(bounds.last_python(_history(first, second, (None, "ok", "5"))), ".75")
        self.assertIsNone(bounds.last_python(_history(first, many, failure)))
        self.assertEqual(bounds.last_python(_history(first, many, second)), ".75")
        for event in [("single_value", "error", "1"), ("other_output", "ok", "1"),
                      ("name", "ok", "1"), ("unknown_kind", "error", "1"),
                      *(("single_value", "ok", v) for v in ("1/0", "1e3", "3 + 4", "7" * 257))]:
            with self.subTest(event=event), self.assertRaises(ValueError):
                bounds.last_python(_history(event))
        for role in ("tool", "assistant"):
            row = _history(first)
            turn = row["turns"][0]
            turn["feedback_chatml"] = turn["feedback_chatml"].replace(role, "user")
            with self.assertRaises(ValueError):
                bounds.last_python(row)

    def test_feedback_after_assistant_eos_and_exhausted_context(self):
        row = _history(("single_value", "ok", "7"))
        turn = row["turns"][0]
        turn["feedback_chatml"] = turn["feedback_chatml"].removeprefix("<|im_end|>")
        self.assertEqual(bounds.last_python(row), "7")
        # A successful last execution can exceed the remaining feedback budget.
        row["python_results"][-1] = "single_value"
        row["turn_tool_status"][-1] = "ok"
        with self.assertRaises(ValueError):
            bounds.last_python(row)
        row.update(context_limit_hit=True, budget_exhausted=True, ended_on_tool_call=True)
        self.assertIsNone(bounds.last_python(row))

    def test_v1_final_answer_forms_and_wrong_value_substitution(self):
        report = _report()
        for index, text in enumerate([r"\boxed{\frac{21}{55}}", "work\nFinal Answer: +9 / 22",
                                      r"\[559\]", "Final Answer: 1,031.", r"\fbox{61}"]):
            row = report["records"][index]
            row["turns"][-1]["assistant"] = row["final_answer"] = text
        missing = _report(2, {"inspection-1/0": "2/7"})
        missing["records"][1]["final_answer"] = None
        missing["records"][2]["final_answer"] = "1118/2"
        missing["records"][3]["final_answer"] = "1031.0"
        result = bounds.analyze([self.write(report), self.write(missing)])["results"]
        self.assertEqual([r["strict_correct"] for r in result], [24, 0])
        self.assertEqual(result[1]["submitted_value"]["counts"]["valid"], 1)
        # Both candidates have reward zero. The original final answer distinguishes them.
        missing["records"][0]["submitted_value"] = "3/7"
        with self.assertRaises(ValueError):
            bounds.analyze([self.write(missing)])
        missing["records"][0]["final_answer"] = "2/7\n3/7"
        with self.assertRaises(ValueError):
            bounds.analyze([self.write(missing)])

    def test_cli_exact_counts_and_independent_sources(self):
        submitted = {"inspection-1/0": "1/55", "inspection-1/1": "1/84", "inspection-2/0": "1/5",
                     "tank-1/0": "560", "tank-1/1": "853/500", "recorder-1/0": "-1/2",
                     "recorder-1/1": "47", "microstates-1/0": "13/18", "walk_time-1/1": "98/25",
                     "springs-1/0": "455/18", "springs-1/1": "2880/91"}
        outputs = {"inspection-1/0": "2/110", "inspection-1/1": "[]", "tank-1/0": "559",
                   "tank-1/1": "1.706", "microstates-1/0": "0.7222222222222222",
                   "microstates-1/1": "448/15625", "walk_time-1/0": "112"}
        mixed = _report(2, submitted, outputs)
        # The strict verifier accepts a bare last line, the paired submission parser skips it.
        walk = mixed["records"][10]
        walk["turns"][-1]["assistant"] = walk["final_answer"] = "3\n112"
        walk["reward"] = 1.0
        mixed["summary"]["correct"] += 1
        cmd = [sys.executable, "-B", "-S", bounds.__file__, self.write(mixed), self.write(_report())]
        report = json.loads(subprocess.check_output(cmd, cwd=self.root))
        row, perfect = report["results"]
        self.assertEqual((row["step"], perfect["step"], perfect["strict_correct"]), (2, 1, 24))
        self.assertEqual(perfect["submitted_value"]["counts"]["union_pairs"], 0)
        self.assertEqual(perfect["last_python"]["counts"]["complete"], 0)
        self.assertEqual((row["strict_correct"], row["python_successes"]), (6, 7))
        self.assertEqual(row["overlap"], dict(same=2, different=2, submission_only=7, python_only=2, neither=11))
        self.assertEqual(row["display_only_ids"], ["microstates-1/0"])
        finals = row["submitted_value"]
        self.assertEqual(finals["counts"], dict(
            targets=24, valid=11, missing=13, wrong=6, hit=3, missed=3, outside_bounds=1,
            granularity_only=1, reasons_including_overlap=dict(integer=2, granularity=2, bounds=1, domain=1),
            pairs=12, complete=4, wrong_pairs=3, single_hit_pairs=1, relation_hits=2,
            extra_pairs=1, union_pairs=2, missed_pairs=1))
        self.assertEqual(finals["extra_pair_ids"], ["tank-1"])
        self.assertEqual(finals["missed_pair_ids"], ["inspection-1"])
        self.assertIsNone(finals["pairs"]["microstates-1"]["failed"])
        py = row["last_python"]["counts"]
        self.assertEqual((py["valid"], py["wrong"], py["hit"], py["complete"]), (6, 2, 1, 2))

    def test_incomplete_duplicate_or_conflicting_metadata(self):
        clean = self.write(_report())
        with self.assertRaises(ValueError):
            bounds.analyze([clean, clean])
        for key, value in [
            ("complete", 1), ("protocol_sha256", "0" * 64), ("checkpoint.step", True),
            ("protocol.schema", "v0"), ("protocol.dataset_sha256", "0" * 64),
            ("protocol.decode.group_size", True), ("protocol.decode.temperature", 0.1),
            ("records.0.target", False), ("records.0.input_ids.0", 77), ("records.0.reward", True),
            ("records.0.prompt", "changed"), ("records.0.ground_truth", "1/3"),
            ("records.0.rl_track", "stem_logic_long"), ("records.0.verifier_payload", {"exact_integer": True}),
            ("records.0.python_results", []), ("records.0.python_succeeded", 0),
            ("records.0.submitted_value", "42/110"), ("records.0.submitted_value", "1/3"),
            ("records.0.final_answer", None), ("summary.python_failed", 1), ("summary.correct", 23),
            ("records", _report()["records"][:-1]), ("records.1", _report()["records"][0]),
        ]:
            report = _report()
            parent = report
            *parts, last = [int(p) if p.isdigit() else p for p in key.split(".")]
            for part in parts:
                parent = parent[part]
            parent[last] = value
            if key.startswith("protocol."):
                report["protocol_sha256"] = _digest(report["protocol"])
            with self.subTest(key=key), self.assertRaises(ValueError):
                bounds.analyze([self.write(report)])
        other = _report(2)
        other["protocol"]["knowledge_sha256"] = "c" * 64
        other["protocol_sha256"] = _digest(other["protocol"])
        with self.assertRaises(ValueError):
            bounds.analyze([self.write(_report()), self.write(other)])

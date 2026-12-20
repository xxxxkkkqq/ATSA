"""Regression tests for DAPO question preservation and independent eval repair."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from stages.stage4_rl.prepare_4a_rlvr_tasks import (
    MATH_PROMPT_SUFFIX,
    clean_math_prompt,
    extract_math_tasks,
    extract_user_prompt,
)


PROBLEM = r"Points \(A\), \(B\), and \(C\) are on a circle with radius \(r\). Find the value of \(k + m + n + p\)."
RAW_DAPO = (
    "Solve the following math problem step by step. The last line of your response should be of the form "
    "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n"
    + PROBLEM
    + '\n\nRemember to put your answer on its own line after "Answer:".'
)


def write_dapo(path: Path, *, gold: str = "8", system_first: bool = False) -> None:
    messages = [{"role": "user", "content": RAW_DAPO}]
    if system_first:
        messages.insert(0, {"role": "system", "content": "This is a system instruction, not a problem."})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([{
        "prompt": messages,
        "reward_model": {"ground_truth": gold},
        "extra_info": {"index": "circle-problem"},
    }]), path)


class RlvrMathPromptTest(unittest.TestCase):
    def test_dapo_prefixed_formatting_instruction_does_not_delete_following_problem(self):
        cleaned = clean_math_prompt(RAW_DAPO)
        self.assertEqual(cleaned, PROBLEM + MATH_PROMPT_SUFFIX)
        self.assertNotIn("$Answer", cleaned)
        self.assertNotIn("step by step", cleaned)
        self.assertNotIn('after "Answer:"', cleaned)

    def test_cleaning_is_idempotent_and_does_not_erase_multiline_problem(self):
        question = "A sequence has first term 3.\nThe last line contains 7 numbers.\nWhat is their sum?"
        cleaned = clean_math_prompt(question)
        self.assertEqual(cleaned, question + MATH_PROMPT_SUFFIX)
        self.assertEqual(clean_math_prompt(cleaned), cleaned)
        self.assertEqual(clean_math_prompt(""), "")
        self.assertEqual(clean_math_prompt("Solve the following math problem step by step."), "")

    def test_extract_user_messages_ignores_system_and_assistant(self):
        messages = [
            {"role": "system", "content": "Instructions"},
            {"role": "user", "content": "First problem context"},
            {"role": "assistant", "content": "Answer leakage"},
            {"role": "user", "content": "Follow-up question"},
        ]
        self.assertEqual(extract_user_prompt(messages), "First problem context\n\nFollow-up question")
        self.assertEqual(extract_user_prompt("  standalone problem  "), "standalone problem")

    def test_builder_reads_the_user_problem_and_keeps_its_statement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources"
            write_dapo(sources / "rlvr-dapo-math/dapo-math-17k.parquet", system_first=True)
            tasks = extract_math_tasks(sources, root / "mixed", set(), target_count=10)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["task_id"], "dapo:circle-problem")
        self.assertEqual(tasks[0]["prompt"], PROBLEM + MATH_PROMPT_SUFFIX)
        self.assertEqual(tasks[0]["gold_answer"], "8")


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
from collections import Counter

import pytest

from tools import probe_atsa_english as probe


class Tokens:
    pieces = ["x", "\n\n", "Rook", ".\n\n", "Question: ", "-3", "\r\n Q:", " ", "<|im_start|>"]
    all_special_ids = [8, 9, 10]

    def __len__(self):
        return len(self.pieces) + 2

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(self.pieces[i] for i in ids)


def sample(ids, group="word", answer="rook"):
    task = dict(task="case", style="plain", group=group, answer=answer)
    return probe.record(Tokens(), task, ids, [9, 10])


def test_questions_are_distinct_and_scoring_is_disjoint():
    rows = list(probe.questions())
    assert Counter(t[0] for t in rows) == {"explain": 16, "word": 16, "python": 16}
    assert len({t[2] for t in rows}) == len({t[:2] for t in rows}) == 48
    for group, _, question, answer in rows:
        assert question.isascii() and "<|" not in question
        if group == "explain":
            assert answer is None
        else:
            assert probe.exact(answer, group, answer) == (True, True)


def test_later_continuation_is_separate_from_the_first_answer():
    row = sample([1, 2, 3, 4] + [0] * 380)
    assert row["first"]["correct"] and row["first"]["tokens"] == 3
    assert not row["full"]["correct"] and row["stop"] is None
    assert row["first"]["cycle"] is None
    assert row["full"]["cycle"] == {"start": 4, "period": 1, "length": 380}
    assert sample([2, 6, 0, 10])["first"]["correct"]
    assert not sample([2, 4, 0, 10])["first"]["correct"]


def test_first_body_can_itself_loop_or_be_empty():
    row = sample([0] * 128 + [1, 5, 9], "explain", None)
    assert row["first"]["cycle"]["length"] == 128 and not row["first"]["clean"]
    assert not sample([9])["first"]["nonempty"]
    assert not sample([7, 7, 10])["full"]["clean"]
    assert not sample([8, 10])["full"]["clean"]
    assert not sample([7] * 383 + [2])["first"]["correct"]
    assert sample([7] * 382 + [2, 10])["full"]["closed"]


@pytest.mark.parametrize("bad", [[], [2], [9, 10], [-1, 9], [True, 10], [0] * 384 + [10]])
def test_bad_decode_boundaries_are_rejected(bad):
    with pytest.raises(ValueError):
        sample(bad)


def test_exact_denominators_and_malformed_answers():
    for value in ("-03", "-3.", "-3\n-3", "x-3", "-3?", "-3.0"):
        assert probe.exact(value, "python", "-3") == (False, False)
    assert probe.exact("ROOK", "word", "rook") == (True, True)
    assert probe.exact("robin", "word", "rook") == (True, False)
    rows = [sample([5, 9], "python", "-3"), sample([0, 9], "explain", None), sample([1, 2, 9])]
    summary = probe.summarize(rows)["plain"]
    assert summary["explain"]["full"]["scored"] == 0
    assert summary["overall"]["full"]["scored"] == summary["overall"]["first"]["correct"] == 2
    assert summary["overall"]["boundaries"] == 0 and summary["overall"]["cuts"] == 0

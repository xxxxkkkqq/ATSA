# SPDX-License-Identifier: Apache-2.0

"""Replay complete English teacher turns, with optional unsupervised dialogue history."""

from collections import Counter
import json
from pathlib import Path
import random
import re
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from src.rl_v3.general_replay import GeneralReplayFilter


_SOURCES = ("dolci-instruct-sft-opus5.5", "dolci-think-sft-opus5.5")
_DEPENDENT = re.compile(
    r"(?i)\b(?:it|its|this|these|those|they|them|their|he|him|his|she|her|former|latter|"
    r"above|below|prior|following|attached|attachment|uploaded|given|rephrase|summarize|again|"
    r"continue|instead|(?:that|else|more|another|same)(?=\s*\?))\b"
)
_EXCLUDE = re.compile(
    r"(?i)https?://|www\.|[<>@`]|\b(?:previous(?:ly)?|earlier|you (?:asked|mentioned)|"
    r"as (?:discussed|mentioned)|real[- ]time|as an AI|I can't|I cannot|I'm sorry)\b"
)
_REQUEST = re.compile(r"(?i)^(?:explain|give|tell|describe|write|list|show|compare|help|please)\b")
_ENGLISH = re.compile(
    r"(?i)\b(?:a|an|the|and|or|it|their|i|you|why|to|in|for|with|please|is|are|where|when|what|"
    r"my|if|explain|would|could|which|can|how|who|give|that|of|we|this|on|as|from|has|does|was|not)\b"
)
_WORD = re.compile(r"[a-z]{5,}")


class _Pair(NamedTuple):
    question: str
    answer: str
    topics: frozenset[str]
    vocabulary: frozenset[str]


class ShortDialogues:
    def __init__(
        self, sft_dir: Path, tokenizer: Any, *, replay_filter: "GeneralReplayFilter | None" = None,
    ) -> None:
        self._pairs: list[_Pair] = []
        self.rows_skipped = 0
        path = sft_dir / "train_b_2k.jsonl"
        if not path.is_file():
            return
        seen = set()
        frequency: Counter[str] = Counter()
        with path.open("rb") as stream:
            for line in stream:
                if b"dolci-" not in line:
                    continue
                if replay_filter is not None and replay_filter.exclude_sft(path.name, stream.tell() - len(line)):
                    self.rows_skipped += 1
                    continue
                try:
                    row = json.loads(line)
                    user, assistant = row["messages"]
                    question, answer = user["content"].strip(), assistant["content"].strip()
                except (ValueError, KeyError, TypeError, AttributeError):
                    continue
                if row.get("source_dataset") not in _SOURCES or row.get("tools"):
                    continue
                if user.get("role") != "user" or assistant.get("role") != "assistant":
                    continue
                if assistant.get("loss") is False or question.casefold() in seen:
                    continue
                if not question.endswith("?") and not _REQUEST.match(question):
                    continue
                if "\n" in question or question.count("?") > 1 or _DEPENDENT.search(question):
                    continue
                if any(
                    not _ENGLISH.search(s) or _EXCLUDE.search(s)
                    or sum(ch.isascii() for ch in s) < 0.95 * len(s)
                    for s in (question, answer)
                ):
                    continue
                lines = [line.strip() for line in answer.splitlines() if line.strip()]
                if len(lines) != len(set(lines)):
                    continue
                if len(tokenizer.encode(question, add_special_tokens=False)) > 64:
                    continue
                if len(tokenizer.encode(answer, add_special_tokens=False)) >= 256:
                    continue
                seen.add(question.casefold())
                query = frozenset(_WORD.findall(question.lower()))
                reply = frozenset(_WORD.findall(answer.lower()))
                frequency.update(query | reply)
                self._pairs.append(_Pair(question, answer, query & reply, query | reply))
        cutoff = max(3, len(self._pairs) // 50)
        self._common = {word for word, count in frequency.items() if count > cutoff}

    def messages(self, seed: int) -> list[dict[str, Any]]:
        if not self._pairs:
            return []
        rng = random.Random(seed)
        current = rng.choice(self._pairs)
        history = []
        mode = rng.choice(("single", "related", "switch", "switch"))
        if mode != "single":
            pool = [p for p in self._pairs if p != current and current.answer not in p.answer]
            if mode == "related":
                # Require a rare word in both questions and both teacher answers.
                topics = current.topics - self._common
                related = [p for p in pool if not topics.isdisjoint(p.topics)]
                if related:
                    history.append(rng.choice(related))
            if not history:
                terms = current.vocabulary - self._common
                other = [p for p in pool if terms.isdisjoint(p.vocabulary)]
                history = rng.sample(other, min(len(other), rng.randint(1, 2)))
        messages = []
        for pair in [*history, current]:
            messages.append({"role": "user", "content": pair.question, "loss": False})
            messages.append({"role": "assistant", "content": pair.answer, "loss": pair is current})
        return messages

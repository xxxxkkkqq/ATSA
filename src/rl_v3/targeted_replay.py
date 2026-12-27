# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Optional fixed-budget replay of complete training examples from weak domains."""

from __future__ import annotations

from collections import Counter
import hashlib
from itertools import accumulate
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.core.blocks import build_packed_metadata
from src.core.ce_loss import build_sweep2_schedule
from src.omni_data import _extract_episode_targets
from src.rl_v3.tasks import MODEL_CHECK_KINDS, PAIRED_REPLAY_KINDS
from src.sft_loss_mask import THINK_END_TOKEN_ID, THINK_START_TOKEN_ID


REPLAY_LIMIT = 4096
REPLAY_SCHEMA = "atsa-targeted-replay-v1"
GIT_CONTRACT_KINDS = ("git_contract", "git_contract_retry")
_CHECKSUM_KINDS = (*MODEL_CHECK_KINDS, *GIT_CONTRACT_KINDS, "advanced_math")
_CHECKSUM_PREFIXES = tuple(f"{kind}:" for kind in _CHECKSUM_KINDS)
# Qwen3.5-0.8B-Base tokenizer.json. Replay reads the donor token stream directly.
_FIRST_SPECIAL_ID = 248044
_IM_START, _IM_END, _NEWLINE = 248045, 248046, 198
_CHATML_HEADERS = {
    "system": (_IM_START, 8678, _NEWLINE),
    "user": (_IM_START, 846, _NEWLINE),
    "assistant": (_IM_START, 74455, _NEWLINE),
    "tool": (_IM_START, 13766, _NEWLINE),
}
_TOOL_OPEN, _TOOL_CLOSE = 248058, 248059
_TRACEBACK_PREFIX = (6347, 1371, 318, 3444, 3110, 1562, 1483, 1590)
_EXIT_CODE_PREFIX = (58, 13259, 1970)
MODEL_CHECK_LAYOUTS = {
    "model_check": (4, (0,), "wrong_model"),
    "model_confirm": (4, (), None),
}
# Direct repairs use one or two read/edit pairs. Retries fail at the public
# test or at the following boundary check, after an incomplete first edit.
_GIT_MASKS = {
    ("git_contract", 6): ((0,), "initial_public_test"),
    ("git_contract", 8): ((0,), "initial_public_test"),
    ("git_contract_retry", 9): ((0, 2, 3), "partial_public_test"),
    ("git_contract_retry", 10): ((0, 2, 4), "partial_boundary_check"),
}
PROGRAMMATIC_TEMPLATE = "verified_programmatic_template"
LOCAL_DEMO_TEACHER = "gpt-6.3-astra"
LOCAL_DEMO_DATE = "2026-12-25"
LOCAL_MATH_SOURCE = "atsa/local-math-20261225"
LOCAL_REPAIR_SOURCE = "atsa/local-repair-20261225"
_TRANSFER_SOURCES = {
    "quantitative": "atsa/quantitative-transfer-20261225",
    "graph": "atsa/finite-graphs-20261225",
    "science": "atsa/quantitative-science-20261225",
}
# Interleave one ordinary replay after each pair. A full cycle gives half
# the SFT batches to normal replay, 1/4 to math and 1/8 each to edits and retries.
_PAIRS = (
    ("sft_math", "cpt_math"),
    ("sft_edit", "cpt_patch"),
    ("sft_math", "cpt_math"),
    ("sft_retry", "cpt_patch"),
)
_BASE_POOLS = {name for pair in _PAIRS for name in pair}
_TRANSFER_TOPICS = ("quantitative", "graph", "science")
_TOPIC_BY_SOURCE = {f"derived_{topic}": topic for topic in _TRANSFER_TOPICS}
_TRANSFER_POOLS = {f"{stage}_{topic}" for topic in _TRANSFER_TOPICS for stage in ("sft", "cpt")}
_ALL_WRONG_GROUPS = 10
# Original demonstrations can have masked context without an annotated failure.
# These later recovery formats, including OOD rows without an origin, require it.
_FAILURE_KINDS = frozenset({
    "clean_repair", "repeat_error", "turn_limit", "ood_repair", "correct_calculation",
    "python_retry", "program_repair", "module_partial_retry", "module_edit_retry",
    "module_transfer_clean", "module_transfer_retry", "model_check", *GIT_CONTRACT_KINDS,
})


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def replay_content_sha256(manifest: dict, tokens: bytes | np.ndarray) -> str:
    """Checksum the original manifest and token bytes independently of the local evaluation path."""
    if not isinstance(tokens, bytes) and not (
        isinstance(tokens, np.ndarray) and tokens.dtype == np.uint32 and tokens.flags.c_contiguous
    ):
        raise ValueError("expected replay token bytes or a contiguous uint32 array")
    content = {k: v for k, v in manifest.items() if k not in ("content_sha256", "eval_jsonl")}
    digest = hashlib.sha256(_canonical_bytes(content))
    digest.update(tokens)
    return digest.hexdigest()


def _valid_ranges(ranges: Any, size: int) -> bool:
    if not isinstance(ranges, list) or not ranges:
        return False
    previous_end = 1  # The first token has no predictor in this episode.
    for span in ranges:
        if not isinstance(span, list) or len(span) != 2:
            return False
        lo, hi = span
        if type(lo) is not int or type(hi) is not int or not previous_end <= lo < hi <= size:
            return False
        previous_end = hi
    return True


def _tool_assistant_spans(
    ids, headers, end: int, newline: tuple[int, ...], *, check_donor_tokens: bool = False,
    direct_answer: bool = False,
) -> list[tuple[int, int]]:
    """Consume the complete ChatML trajectory before trusting any action boundaries."""
    # Two prompt messages, one observation per call and one final answer.
    turns = (ids.count(end) - 1) // 2
    roles = ("system", "user") + ("assistant", "tool") * (turns - 1) + ("assistant",)
    if direct_answer:
        roles = ("user", "assistant")
    spans = []
    cursor = 0
    for role in roles:
        header = headers[role]
        start = cursor + len(header)
        if tuple(ids[cursor:start]) != header:
            raise ValueError(f"expected ChatML {role} header at token {cursor}")
        close = ids.index(end, start)
        cursor = close + 1 + len(newline)
        body = ids[start:close]
        if not body or header[0] in body or tuple(ids[close + 1:cursor]) != newline:
            raise ValueError(f"invalid ChatML {role} turn at token {start}")
        if check_donor_tokens:
            if role == "assistant" and cursor < len(ids):
                if len(body) < 5 or body[:2] != [_TOOL_OPEN, _NEWLINE] or body[-2:] != [_NEWLINE, _TOOL_CLOSE]:
                    raise ValueError(f"invalid tool call boundaries at token {start}")
                body = body[2:-2]
            # System instructions quote tool tags when describing the call format.
            allowed = (_TOOL_OPEN, _TOOL_CLOSE) if role == "system" else ()
            if any(token >= _FIRST_SPECIAL_ID and token not in allowed for token in body):
                raise ValueError(f"invalid token in ChatML {role} turn at token {start}")
        if role == "assistant":
            spans.append((start, close + 1))
    if cursor != len(ids):
        raise ValueError("unexpected tokens after final assistant turn")
    return spans


def _check_tool_mask(row: dict, spans: list[tuple[int, int]], failed: tuple[int, ...], origin: str | None) -> None:
    """The budget includes every close. Failure lengths count just the action body."""
    if row["recovery_kind"] in ("model_confirm", "advanced_math") and any(key in row for key in (
        "failure_ranges", "failure_tokens", "failure_origin", "model_error", "error_type",
    )):
        raise ValueError("unexpected failure labels on a clean trajectory")
    limit = row.get("turn_limit")
    if (row.get("direct_answer") is not False or type(limit) is not int or not 0 < limit <= REPLAY_LIMIT
            or any(hi - lo > limit for lo, hi in spans)):
        raise ValueError("incomplete or overlong tool recovery trajectory")
    failures = [(lo, hi - 1) for i, (lo, hi) in enumerate(spans) if i in failed]
    targets = [span for i, span in enumerate(spans) if i not in failed]
    # Manifest JSON treats writer tuples and saved lists alike, but distinguishes 1, 1.0 and true.
    mask = (row.get("failure_ranges", ()), row.get("failure_tokens", ()), row.get("supervised_ranges"))
    expected = (failures, [hi - lo for lo, hi in failures], targets)
    if row.get("failure_origin") != origin or _canonical_bytes(mask) != _canonical_bytes(expected):
        raise ValueError(f"invalid action mask for {row['instance']}")


def _requires_tool_checks(row: dict) -> bool:
    """Keep incomplete tool identities from falling back to legacy span validation."""
    kind, sample = row.get("recovery_kind"), row.get("sample_id")
    if kind in _CHECKSUM_KINDS or isinstance(sample, str) and sample.startswith(_CHECKSUM_PREFIXES):
        return True
    # A model pair retains its dataset in both IDs even if its kind and sample ID change.
    for key in ("source", "instance", "pair_id"):
        value = row.get(key)
        if isinstance(value, str) and value.startswith(("atsa/model-check-", "atsa/advanced-math-")):
            return True
    template = row.get("template_id")
    if row.get("source_kind") == "advanced_math" or (
        isinstance(template, str) and template.startswith("math_tir.advanced.")
    ):
        return True
    if "model_error" in row:
        return True
    if "pair_id" in row or "target_index" in row:
        # R11 is the only older paired format. Its budgeted demonstrations start with a Python exception.
        return kind != "program_repair" or ("turn_limit" in row and row.get("failure_origin") != "python_exception")
    # Earlier upstream patches have no turn budget or failures. Local Git recovery
    # examples carry the original teacher source instead of upstream provenance.
    source = row.get("source")
    upstream = (row.get("source_kind") == "upstream_git_fix" or "source_commit" in row
                or isinstance(source, str) and source.startswith("github.com/")
                and row.get("original_source") != LOCAL_REPAIR_SOURCE)
    return upstream and any(key in row for key in ("turn_limit", "failure_ranges", "failure_tokens", "failure_origin"))


def _check_tool_record(pool: str, row: dict, ids: list[int]) -> None:
    kind, instance, template = row.get("recovery_kind"), row.get("instance"), row.get("template_id")
    if (kind not in _CHECKSUM_KINDS or not isinstance(instance, str) or not instance
            or not isinstance(template, str) or not template or row.get("sample_id") != f"{kind}:{instance}"
            or "error_type" in row):
        raise ValueError(f"invalid replay tool identity in {pool}")
    spans = _tool_assistant_spans(ids, _CHATML_HEADERS, _IM_END, (_NEWLINE,), check_donor_tokens=True)
    # task-v2 uses the starter files at write time to select the Git cap.
    limit = row.get("turn_limit")
    if kind == "advanced_math":
        tier = row.get("difficulty_tier")
        level = row.get("capability_level")
        source = "atsa/advanced-math-20261227"
        identity, _, index = instance.rpartition(":")
        family = identity.removeprefix(source + ":")
        author = row.get("template_author")
        if (pool != "sft_math" or len(spans) != 2 or row.get("track") != "math_tir"
                or row.get("source_kind") != kind or row.get("source") != source
                or row.get("source_date") != "2026-12-27" or row.get("generated_on") != "2026-12-27"
                or row.get("authoring") != PROGRAMMATIC_TEMPLATE or row.get("tool_checked") is not True
                or not isinstance(author, str) or not author.strip()
                or not identity.startswith(source + ":") or not family or not index.isdecimal()
                or template != f"math_tir.advanced.{family}"
                or level not in ("L4", "L5", "L6") or type(tier) is not int
                or (tier, limit) != ((3, 2048) if level == "L4" else (4, 4096))
                or any(k in row for k in ("pair_id", "target_index", "teacher", "original_teacher"))):
            raise ValueError(f"invalid advanced math trajectory in {pool}")
        failed, origin = (), None
    elif kind in MODEL_CHECK_KINDS:
        turns, failed, origin = MODEL_CHECK_LAYOUTS[kind]
        error = row.get("model_error")
        if (len(spans) != turns or limit != 1024 or instance != f"{row['pair_id']}:{row['target_index']}"
                or (kind == "model_check" and (not isinstance(error, str) or not error))):
            raise ValueError(f"invalid model check trajectory in {pool}")
    else:
        expected_pool = "sft_edit" if kind == "git_contract" else "sft_retry"
        layout = _GIT_MASKS.get((kind, len(spans)))
        if (pool != expected_pool or layout is None or limit not in (1024, 2048)
                or any(k in row for k in ("pair_id", "target_index", "model_error"))):
            raise ValueError(f"invalid Git contract trajectory in {pool}")
        failed, origin = layout
    _check_tool_mask(row, spans, failed, origin)


def _transfer_template(pool: str, row: dict) -> bool:
    """Recognize original transfer demonstrations, including the old mislabeled form."""
    if pool not in _TRANSFER_POOLS or row.get("authoring") != PROGRAMMATIC_TEMPLATE:
        return False
    topic = pool.split("_", 1)[1]
    source = _TRANSFER_SOURCES[topic]
    sample = row.get("sample_id")
    if not isinstance(sample, str) or not sample.startswith(source + ":"):
        return False
    family, _, parameters = sample.removeprefix(source + ":").partition(":")
    return (
        bool(family and parameters) and row.get("source") == source and row.get("instance") == sample
        and row.get("template_id") in (f"math_tir.{topic}.{family}", f"stem_logic_long.{topic}.{family}")
        and row.get("generated_on") == LOCAL_DEMO_DATE and type(row.get("tool_checked")) is bool
        and ("teacher" not in row or row["teacher"] == LOCAL_DEMO_TEACHER)
        and "original_source" not in row and "original_teacher" not in row and "recovery_kind" not in row
    )


def recovery_sources(pools: dict) -> dict[str, dict]:
    """Index the checked training demonstrations whose actions may seed recovery."""
    originals = {}
    for pool in ("sft_retry", "sft_math", "sft_quantitative", "sft_science"):
        for row in pools.get(pool, ()):
            sample = row.get("sample_id")
            if (not isinstance(sample, str) or row.get("instance") != sample
                    or row.get("tool_checked") is not True or row.get("direct_answer") is not False):
                continue
            if pool in _TRANSFER_POOLS:
                if not _transfer_template(pool, row):
                    continue
                if "teacher" in row:
                    row = row.copy()
                    del row["teacher"]
            else:
                if ("authoring" in row or "original_source" in row or "original_teacher" in row
                        or "recovery_kind" in row or row.get("teacher") != LOCAL_DEMO_TEACHER
                        or row.get("generated_on") != LOCAL_DEMO_DATE
                        or row.get("recovery") is not (pool == "sft_retry")):
                    continue
                source = row.get("source")
                repair = pool == "sft_retry" and sample.startswith("git_fix_") and source == LOCAL_REPAIR_SOURCE
                math = sample.startswith("arithmetic-v2:") and source == LOCAL_MATH_SOURCE
                if not (repair or math):
                    continue
            if sample in originals:
                raise ValueError(f"ambiguous recovery source for {sample}")
            originals[sample] = row
    return originals


def _matches_recovery_source(row: dict, original: dict) -> bool:
    """A recovery record names the task dataset, while its parent may name a local demonstration file."""
    source, track = row.get("source"), row.get("track")
    if original["source"] == LOCAL_REPAIR_SOURCE:
        if track != "swe_workspace" or not isinstance(source, str) or not source.startswith("github.com/"):
            return False
        repo = source.removeprefix("github.com/")
        task_repo, _, revision = original["instance"].removeprefix("git_fix_").rpartition("_")
        return repo.count("/") == 1 and bool(revision) and task_repo == repo.replace("/", "_")
    if original["source"] == LOCAL_MATH_SOURCE:
        return source == "SagheerLab/Arithmetic-Reasoning" and track == "math_tir"
    return (
        source == original["source"] and row.get("template_id") == original["template_id"]
        and track == original["template_id"].partition(".")[0]
    )


def _normalize_template_provenance(pools: dict) -> None:
    """Repair v5 attribution in memory while leaving checkpoint inventory tied to the original files."""
    originals = recovery_sources(pools)
    for pool, rows in pools.items():
        for row in rows:
            if row.get("authoring") != PROGRAMMATIC_TEMPLATE:
                continue
            legacy = "teacher" in row
            transfer = pool in _TRANSFER_POOLS
            recovery = "recovery_kind" in row or "original_source" in row
            if row.get("generated_on") != LOCAL_DEMO_DATE or not (transfer or recovery):
                if legacy or "original_teacher" in row:
                    raise ValueError("unexpected teacher on programmatic template")
                continue
            if transfer:
                if not _transfer_template(pool, row):
                    raise ValueError("invalid transfer template source or teacher")
                row.pop("teacher", None)
                continue
            instance = row.get("instance")
            original = originals.get(instance) if isinstance(instance, str) else None
            kind = row.get("recovery_kind")
            if (original is None or row.get("original_source") != original["source"]
                    or not _matches_recovery_source(row, original)
                    or row.get("sample_id") != f"recovery:{kind}:{instance}"
                    or kind not in ("clean_repair", "repeat_error", "turn_limit")
                    or pool != ("sft_edit" if kind == "clean_repair" else "sft_retry")
                    or (legacy and row["teacher"] != LOCAL_DEMO_TEACHER)):
                raise ValueError("invalid template recovery source or teacher")
            # Older recovery writers copied the same label into both fields, even for template parents.
            expected = LOCAL_DEMO_TEACHER if legacy else original.get("teacher")
            if row.get("original_teacher") != expected or (expected is None and "original_teacher" in row):
                raise ValueError("invalid original teacher in recovery template")
            row.pop("teacher", None)
            if "teacher" not in original:
                row.pop("original_teacher", None)


def _starts_pair(row: dict) -> bool:
    return row.get("recovery_kind") in PAIRED_REPLAY_KINDS and row["target_index"] == 0


def _legacy_failure_receipt(ids: list[int], start: int) -> bool:
    # Qwen token IDs for 'Traceback (most recent call last):' or '[exit code N]'.
    if tuple(ids[start:start + len(_TRACEBACK_PREFIX)]) == _TRACEBACK_PREFIX:
        return True
    if tuple(ids[start:start + len(_EXIT_CODE_PREFIX)]) != _EXIT_CODE_PREFIX:
        return False
    cursor = start + len(_EXIT_CODE_PREFIX)
    if ids[cursor] not in (220, 471):  # space or space followed by a minus sign
        return False
    cursor += 1
    nonzero = False
    while 15 <= ids[cursor] <= 24:  # decimal digit tokens
        nonzero |= ids[cursor] != 15
        cursor += 1
    return nonzero and ids[cursor] == 60  # ']'


def _legacy_failure_length(record: dict, ids: list[int], spans: list[tuple[int, int]]) -> int:
    """Older demonstrations recorded the failure in the tool receipt only."""
    supervised = {tuple(span) for span in record["supervised_ranges"]}
    if not supervised.issubset(spans) or spans[-1] not in supervised:
        raise ValueError("incomplete assistant turn or supervised non-assistant content")
    total = 0
    for lo, hi in spans[:-1]:
        # hi follows the assistant close. Skip the newline and the tool header.
        start = hi + 1 + len(_CHATML_HEADERS["tool"])
        if _legacy_failure_receipt(ids, start):
            if (lo, hi) in supervised:
                raise ValueError("legacy failed action has loss enabled")
            total += hi - lo
    if (record.get("run_date") or record.get("recovery") is True) and not total:
        raise ValueError("missing failure receipt on legacy recovery")
    return total


def _failure_length(record: dict, tokens: np.ndarray) -> int:
    """Check declared and legacy ChatML failures, counting each close once."""
    start = record["offset"]
    ids = tokens[start:start + record["tokens"]].tolist()
    annotated = record.get("recovery_kind") in _FAILURE_KINDS or any(
        key in record for key in ("failure_ranges", "failure_tokens", "failure_origin", "error_type")
    )
    if not annotated and ("supervised_ranges" not in record or _IM_START not in ids):
        return 0
    spans = _tool_assistant_spans(
        ids, _CHATML_HEADERS, _IM_END, (_NEWLINE,), direct_answer=record.get("direct_answer") is True,
    )
    if not annotated:
        return _legacy_failure_length(record, ids, spans)
    ranges = record.get("failure_ranges")
    lengths = record.get("failure_tokens")
    if ("supervised_ranges" not in record or not _valid_ranges(ranges, record["tokens"] - 1)
            or not isinstance(lengths, list) or any(type(n) is not int for n in lengths)
            or lengths != [hi - lo for lo, hi in ranges]):
        raise ValueError(f"invalid or missing failure lengths for {record.get('sample_id')}")
    declared = [(lo, hi + 1) for lo, hi in ranges]
    declared.extend((lo, hi) for lo, hi in record["supervised_ranges"])
    if sorted(declared) != spans or tuple(record["supervised_ranges"][-1]) != spans[-1]:
        raise ValueError(f"invalid failure or supervision boundaries for {record.get('sample_id')}")
    return sum(lengths) + len(lengths)


def _check_program_pairs(pool: str, rows: list[dict]) -> None:
    """Each two-target problem occupies adjacent records in manifest order."""
    pairs = set()
    index = 0
    while index < len(rows):
        first = rows[index]
        kind = first.get("recovery_kind")
        if kind not in PAIRED_REPLAY_KINDS:
            index += 1
            continue
        pair = first.get("pair_id")
        template = first.get("template_id")
        second = rows[index + 1] if index + 1 < len(rows) else {}
        first_target = first.get("target_index")
        second_target = second.get("target_index")
        if (
            pool not in ("sft_quantitative", "sft_science") or not isinstance(pair, str) or not pair or pair in pairs
            or second.get("recovery_kind") != kind or second.get("pair_id") != pair
            or not isinstance(template, str) or not template or second.get("template_id") != template
            or type(first_target) is not int or first_target != 0
            or type(second_target) is not int or second_target != 1
        ):
            raise ValueError(f"invalid {kind} target pair in {pool}")
        pairs.add(pair)
        index += 2


class TargetedReplay:
    """Consume shuffled, pre-tokenized records only on waves that reach CE replay."""

    @classmethod
    def restore(
        cls, directory: Path | None, state: dict[str, Any] | None, eos_id: int,
        *, extend: bool = False, max_failure_tokens: int | None = None,
    ) -> TargetedReplay | None:
        if directory is None:
            if state is None:
                if max_failure_tokens is not None:
                    raise ValueError("a failure limit requires targeted replay")
                return None
            directory = Path(state["directory"])
        if state is not None and max_failure_tokens is None:
            max_failure_tokens = state.get("max_failure_tokens")
        replay = cls(directory, eos_id, max_failure_tokens=max_failure_tokens)
        if state is not None:
            if extend and state["directory"] != str(replay.directory):
                previous = cls(Path(state["directory"]), eos_id, max_failure_tokens=max_failure_tokens)
                previous.load_state_dict(state)
                replay._extend(previous)
            else:
                replay.load_state_dict(state)
        return replay

    def __init__(self, directory: Path, eos_id: int, *, max_failure_tokens: int | None = None) -> None:
        if max_failure_tokens is not None and (
            type(max_failure_tokens) is not int or not 1 <= max_failure_tokens <= REPLAY_LIMIT
        ):
            raise ValueError("invalid targeted replay max_failure_tokens")
        self.max_failure_tokens = max_failure_tokens
        self.directory = directory.resolve()
        manifest = json.loads((self.directory / "manifest.json").read_bytes())
        if (not isinstance(manifest, dict) or manifest.get("schema") != REPLAY_SCHEMA
                or type(manifest.get("eos_id")) is not int or manifest["eos_id"] != eos_id):
            raise ValueError("incompatible targeted replay schema or EOS token")
        self.inventory = {}
        for name in ("manifest.json", "tokens.bin"):
            stat = (self.directory / name).stat()
            self.inventory[name] = (stat.st_size, stat.st_mtime_ns)
        self.tokens = np.memmap(self.directory / "tokens.bin", mode="r", dtype=np.uint32)
        if np.any(self.tokens == THINK_START_TOKEN_ID) or np.any(self.tokens == THINK_END_TOKEN_ID):
            raise ValueError("reasoning marker in targeted replay")
        self.pools = manifest.get("pools")
        if not isinstance(self.pools, dict) or self.pools.keys() not in (_BASE_POOLS, _BASE_POOLS | _TRANSFER_POOLS):
            raise ValueError("targeted replay requires complete SFT/CPT pool pairs")
        for name, rows in self.pools.items():
            if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
                raise ValueError(f"invalid targeted replay pool {name}")
        # Check the on-disk attribution before normalizing legacy teacher labels in memory.
        self.content_sha256 = manifest.get("content_sha256")
        if "content_sha256" in manifest or any(
            _requires_tool_checks(row) for rows in self.pools.values() for row in rows
        ):
            if manifest.get("content_sha256") != replay_content_sha256(manifest, self.tokens):
                raise ValueError("missing or incorrect targeted replay content_sha256")
        elif max_failure_tokens is not None:
            self.content_sha256 = replay_content_sha256(manifest, self.tokens)
        _normalize_template_provenance(self.pools)
        self.has_transfer = _TRANSFER_POOLS.issubset(self.pools)
        self.all_wrong = dict.fromkeys(_TRANSFER_TOPICS, 0) if self.has_transfer else {}
        self.excluded_indices: dict[str, set[int]] = {}
        for pool, records in self.pools.items():
            _check_program_pairs(pool, records)
            for record in records:
                start, size = record.get("offset"), record.get("tokens")
                if (type(start) is not int or type(size) is not int
                        or not 2 <= size <= REPLAY_LIMIT or not 0 <= start <= len(self.tokens) - size):
                    raise ValueError(f"invalid replay record bounds in {pool}")
                if _requires_tool_checks(record):
                    _check_tool_record(pool, record, self.tokens[start:start + size].tolist())
                elif pool.startswith("sft_"):
                    if not _valid_ranges(record.get("supervised_ranges"), size):
                        raise ValueError(f"invalid replay target span in {pool}")
                else:
                    doc = self.tokens[start : start + size]
                    if doc[-1] != eos_id or np.any(doc[:-1] == eos_id):
                        raise ValueError("targeted CPT record must be one EOS-terminated document")
            excluded = set()
            if max_failure_tokens is not None:
                for index, record in enumerate(records):
                    if pool.startswith("cpt_"):
                        if any(key in record for key in ("failure_ranges", "failure_tokens", "failure_origin",
                                                         "error_type", "supervised_ranges")):
                            raise ValueError("unexpected failure or SFT annotations in CPT replay")
                        continue
                    if eos_id == _FIRST_SPECIAL_ID and self.tokens[record["offset"]] != _IM_START:
                        raise ValueError("missing initial ChatML header in targeted SFT replay")
                    if _failure_length(record, self.tokens) > max_failure_tokens:
                        excluded.add(index)
                        if record.get("recovery_kind") in PAIRED_REPLAY_KINDS:
                            excluded.add(index + 1 if _starts_pair(record) else index - 1)
                if len(excluded) == len(records):
                    raise ValueError(f"failure limit excludes the entire targeted replay pool {pool}")
            self.excluded_indices[pool] = excluded
        self.cursors = dict.fromkeys(self.pools, 0)
        # Cursors always address the original manifest. Only extended pools
        # need a custom cycle to spread new examples across their older peers.
        self.successors: dict[str, list[int]] = {}
        self.draws = 0
        self.last_batch: dict[str, Any] = {}
        self.last_sft_records: list[dict[str, Any]] = []

    def _next_index(self, name: str, index: int) -> int:
        if name in self.successors:
            return self.successors[name][index]
        return (index + 1) % len(self.pools[name])

    def _interleaved_successors(self, name: str, additions: list[dict]) -> list[int]:
        """Distribute whole pairs and singletons over one cycle starting at the old cursor."""
        records = self.pools[name]
        old_count = len(records)
        links = [self._next_index(name, index) for index in range(old_count)]
        links.extend([0] * len(additions))
        # Keep existing pairs together too, even if we resume on their second question.
        tails = []
        index = self.cursors[name]
        for _ in records:
            if not _starts_pair(records[index]):
                tails.append(index)
            index = links[index]

        groups = []
        start = old_count
        for index, row in enumerate(additions, old_count):
            if _starts_pair(row):
                links[index] = index + 1
            else:
                groups.append((start, index))
                start = index + 1

        for j, (first, last) in enumerate(groups):
            position = j * len(tails) // len(groups)
            tail = tails[position]
            links[last] = links[tail]
            links[tail] = first
            # Multiple new groups can share one insertion point. Keep manifest order.
            tails[position] = last
        return links

    def _extend(self, previous: TargetedReplay) -> None:
        """Allow new transfer pools or append-only additions to an existing release."""
        if not self.has_transfer:
            raise ValueError("expected a transfer replay release")
        start = len(previous.tokens)
        if not np.array_equal(self.tokens[:start], previous.tokens):
            raise ValueError("replay extension changed original records")
        appended = []
        for name, rows in self.pools.items():
            old = previous.pools.get(name, [])
            # Ordinary Python equality conflates integer metadata with floats and booleans.
            if _canonical_bytes(rows[:len(old)]) != _canonical_bytes(old):
                raise ValueError("replay extension changed original records")
            appended.extend((row["offset"], row["tokens"]) for row in rows[len(old):])
        # A new record cannot reuse an earlier span, skip tokens or overlap a peer.
        for offset, size in sorted(appended):
            if offset != start:
                raise ValueError("non-contiguous replay extension")
            start += size
        if not appended or start != len(self.tokens):
            raise ValueError("missing or unindexed replay extension")
        for name, old in previous.pools.items():
            additions = self.pools[name][len(old):]
            if additions:
                self.successors[name] = previous._interleaved_successors(name, additions)
            elif name in previous.successors:
                self.successors[name] = previous.successors[name].copy()
        self.cursors.update(previous.cursors)
        self.draws = previous.draws
        self.all_wrong.update(previous.all_wrong)

    def state_dict(self) -> dict[str, Any]:
        state = {
            "directory": str(self.directory), "inventory": self.inventory,
            "draws": self.draws, "cursors": self.cursors.copy(),
        }
        if self.has_transfer:
            state["all_wrong"] = self.all_wrong.copy()
        if self.successors:
            state["successors"] = {name: links.copy() for name, links in self.successors.items()}
        if self.max_failure_tokens is not None:
            state.update(max_failure_tokens=self.max_failure_tokens, content_sha256=self.content_sha256)
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["directory"] != str(self.directory) or state["inventory"] != self.inventory:
            raise ValueError("targeted replay inventory changed across resume")
        if "max_failure_tokens" in state or "content_sha256" in state:
            limit = state.get("max_failure_tokens")
            if (type(limit) is not int or limit != self.max_failure_tokens
                    or state.get("content_sha256") != self.content_sha256):
                raise ValueError("targeted replay failure limit or content changed across resume")
        cursors = state["cursors"]
        if type(state["draws"]) is not int or state["draws"] < 0 or cursors.keys() != self.pools.keys() or any(
            type(index) is not int or not 0 <= index < len(self.pools[name]) for name, index in cursors.items()
        ):
            raise ValueError("invalid targeted replay cursor")
        streaks = state.get("all_wrong", {})
        if streaks.keys() != self.all_wrong.keys() or any(
            type(count) is not int or not 0 <= count <= _ALL_WRONG_GROUPS for count in streaks.values()
        ):
            raise ValueError("invalid targeted replay streaks")
        successors = state.get("successors", {})
        if not isinstance(successors, dict) or not successors.keys() <= self.pools.keys():
            raise ValueError("invalid targeted replay successor pools")
        for name, links in successors.items():
            size = len(self.pools[name])
            if not isinstance(links, list) or len(links) != size or any(
                type(index) is not int or not 0 <= index < size for index in links
            ):
                raise ValueError(f"invalid targeted replay successors in {name}")
            # A permutation can still contain disjoint cycles that starve records.
            seen = set()
            index = 0
            for _ in range(size):
                seen.add(index)
                index = links[index]
            if len(seen) != size or index != 0:
                raise ValueError(f"targeted replay successors must form one cycle in {name}")
            for index, row in enumerate(self.pools[name]):
                if _starts_pair(row) and links[index] != index + 1:
                    raise ValueError(f"targeted replay successors split a target pair in {name}")
        self.successors = {name: links.copy() for name, links in successors.items()}
        self.all_wrong = streaks.copy()
        self.cursors = cursors.copy()
        self.draws = state["draws"]

    def record_outcome(self, task: dict[str, Any], rewards: list[float]) -> None:
        """Adjust one math slot from training outcomes only, never from held-out scores."""
        topic = _TOPIC_BY_SOURCE.get(task.get("source_kind"))
        if topic in self.all_wrong and task.get("split") == "train" and rewards:
            self.all_wrong[topic] = 0 if any(rewards) else min(_ALL_WRONG_GROUPS, self.all_wrong[topic] + 1)

    def _pair(self) -> tuple[str, str]:
        pair = _PAIRS[(self.draws // 2) % len(_PAIRS)]
        if not self.has_transfer or pair[0] != "sft_math":
            return pair
        # Five math slots per 20 CE draws: one per transfer topic, one for
        # advanced math and one that can respond to persistent zero rewards.
        cycle, slot = divmod(self.draws // 4, 5)
        if slot < len(_TRANSFER_TOPICS):
            topic = _TRANSFER_TOPICS[slot]
        elif slot == 3:
            return pair
        else:
            weak = [name for name in _TRANSFER_TOPICS if self.all_wrong[name] == _ALL_WRONG_GROUPS]
            if not weak:
                return pair
            topic = weak[cycle % len(weak)]
        return f"sft_{topic}", f"cpt_{topic}"

    def _take(self, name: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
        records = self.pools[name]
        index = self.cursors[name]
        remaining = REPLAY_LIMIT
        chosen = []
        arrays = []
        kinds = Counter()
        indices, skipped, visited = [], [], []
        # Visit at most one original cycle. Leave the first eligible non-fitting
        # document for next time, even when excluded records preceded it.
        for _ in records:
            if index in self.excluded_indices[name]:
                visited.append(index)
                skipped.append(index)
                index = self._next_index(name, index)
                continue
            record = records[index]
            start, size = record["offset"], record["tokens"]
            if size > remaining:
                break
            visited.append(index)
            indices.append(index)
            arrays.append(self.tokens[start : start + size])
            chosen.append(record)
            kind = record.get("recovery_kind") or record.get("authoring")
            if isinstance(kind, str) and kind:
                kinds[kind] += 1
            remaining -= size
            index = self._next_index(name, index)
        self.last_batch[name] = {
            "sources": sorted({item["source"] for item in chosen}),
            "examples": len(chosen), "tokens": REPLAY_LIMIT - remaining,
        }
        if kinds:
            self.last_batch[name]["kinds"] = dict(kinds)
        if self.max_failure_tokens is not None:
            self.last_batch[name].update(
                indices=indices, skipped_indices=skipped, draw=self.draws,
                cursor_before=self.cursors[name], cursor_after=index,
                content_sha256=self.content_sha256, max_failure_tokens=self.max_failure_tokens,
                successors_sha256=hashlib.sha256(_canonical_bytes(self.successors)).hexdigest(),
            )
            if skipped:
                self.last_batch[name]["visited_indices"] = visited
        self.cursors[name] = index
        return np.concatenate(arrays, dtype=np.int64), chosen

    def next_pair(self, dev: torch.device) -> tuple[tuple, np.ndarray] | None:
        """Return an SFT batch and a CPT chunk, or use the original streams on this draw."""
        self.draws += 1
        self.last_batch = {}
        self.last_sft_records = []
        if self.draws % 2 == 0:
            return None
        sft_name, cpt_name = self._pair()
        ids, records = self._take(sft_name)
        lengths = [item["tokens"] for item in records]
        cu = list(accumulate(lengths, initial=0))
        mask = torch.zeros(len(ids), dtype=torch.bool)
        for start, record in zip(cu[:-1], records, strict=True):
            for lo, hi in record["supervised_ranges"]:
                mask[start + lo : start + hi] = True
        tokens = torch.from_numpy(ids)
        pred, targets = _extract_episode_targets(tokens, mask, cu)
        packed = build_packed_metadata(lengths, dev)
        schedule = build_sweep2_schedule(packed, pred.to(dev), target_mask_cpu=pred.numpy())
        self.last_batch[sft_name]["targets"] = targets.numel()
        cpt, docs = self._take(cpt_name)
        self.last_batch[cpt_name]["targets"] = len(cpt) - len(docs)
        self.last_sft_records = records
        return (tokens.to(dev), packed, schedule, targets.to(dev)), cpt

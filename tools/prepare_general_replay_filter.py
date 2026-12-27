#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Build a content-bound exclusion index for ordinary Unified RL replay, offline."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import inspect
from importlib.metadata import version
import json
from pathlib import Path
import re
import struct
import sys
from tempfile import NamedTemporaryFile
import time
from typing import Iterator, NamedTuple
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import runtime_config as runtime  # noqa: E402
from src.rl_v3.general_replay import (  # noqa: E402
    BUCKETS, MAX_FAILURE_TOKENS, GeneralReplayFilter, canonical, create_index, failed_sft_turns, file_sha256,
    replay_inputs,
)
from src.rl_v3.targeted_replay import TargetedReplay, replay_content_sha256  # noqa: E402
from src.rl_v3.tasks import TIER_FILES, load_admitted_manifest  # noqa: E402
from src.sft_loss_mask import MULTIMODAL_PAD_TOKEN_IDS  # noqa: E402
from tools.phase2b_sources import has_lean_sorry_or_admit, is_frontier_model  # noqa: E402
from tools.prepare_omni_dataset import is_synthetic_persona_sample, strip_ai_boilerplate  # noqa: E402
from tools.prepare_targeted_replay import _instance, _require_training_extension  # noqa: E402

EOS = 248044
TARGET_SUFFIX = "Return a single exact number without units, as an integer or a fraction in lowest terms."
R12 = "31206d704d9d5d56d7807b26a55eda82e51ac5d777043fa18e56ba5963e2db51"
# Temporary BPE cache only. Each header carries the original line offset,
# number of inputs and targets, audit result, and SHA-256 of the boolean mask.
_HEADER = struct.Struct("<QIII32s")


def load_tokenizer(directory: Path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(directory), trust_remote_code=True, local_files_only=True)
    for text, expected in (("<|endoftext|>", 248044), ("<|im_start|>", 248045), ("<|im_end|>", 248046),
                           ("<think>", 248068), ("</think>", 248069)):
        if tokenizer.encode(text, add_special_tokens=False) != [expected]:
            raise ValueError("Unexpected Qwen donor special tokens")
    return tokenizer


def encode_line(line: bytes, offset: int, tokenizer) -> tuple[bytes, bytes]:
    from src.sft_loss_mask import audit_chatml_loss_mask, encode_assistant_only_episode

    try:
        row = json.loads(line)
        episode = encode_assistant_only_episode(
            tokenizer, row["messages"], tools=row.get("tools"), forbid_explicit_cot=True,
        )
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return _HEADER.pack(offset, 0, 0, 1, bytes(32)), b""
    inputs = episode.input_ids
    mask = episode.target_mask
    targets = sum(mask)
    audit = audit_chatml_loss_mask(tokenizer, inputs, mask)
    valid = audit["ok"] and targets == audit["supervised_assistant_tokens"] and not mask[0]
    header = _HEADER.pack(offset, len(inputs), targets, 0 if valid else 2, sha256(bytes(mask)).digest())
    return header, np.asarray(inputs, dtype="<u4").tobytes()


def encoding_rules(tokenizer_dir: Path) -> dict:
    import tokenizers
    import transformers

    return {
        "tokenizers": tokenizers.__version__, "transformers": transformers.__version__,
        "tokenizer": {name: file_sha256(tokenizer_dir / name) for name in ("tokenizer.json", "tokenizer_config.json")},
        "mask": file_sha256(ROOT / "src/sft_loss_mask.py"),
        "encoder": sha256((inspect.getsource(load_tokenizer) + inspect.getsource(encode_line)).encode()).hexdigest(),
        "header": _HEADER.format,
    }


def encoded_parts(sft_dir: Path, cache_dir: Path, tokenizer_dir: Path) -> Iterator[tuple[Path, int, list, Path]]:
    """Resume at independently checksummed blocks. The input JSONL stays byte-addressable."""
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    encoder = sha256(canonical(encoding_rules(tokenizer_dir))).digest()
    tokenizer = None
    started = time.monotonic()
    for name in BUCKETS:
        path = sft_dir / name
        count = 0
        with path.open("rb") as f:
            while lines := f.readlines(16 << 20):
                offset = f.tell() - sum(map(len, lines))
                key = sha256(encoder + struct.pack("<Q", offset))
                for line in lines:
                    key.update(line)
                part = cache_dir / f"{name}.{key.hexdigest()}.bin"
                checksum = part.with_suffix(".sha256")
                if not checksum.is_file() or not part.is_file() or checksum.read_text() != file_sha256(part):
                    if tokenizer is None:
                        tokenizer = load_tokenizer(tokenizer_dir)
                    cursor = offset
                    with NamedTemporaryFile(dir=cache_dir, delete=False) as out:
                        for line in lines:
                            header, tokens = encode_line(line, cursor, tokenizer)
                            out.write(header)
                            out.write(tokens)
                            cursor += len(line)
                    Path(out.name).replace(part)
                    checksum.write_text(file_sha256(part))
                    print(f"BPE {name} {count + len(lines)} rows, {f.tell()}/{path.stat().st_size} bytes, "
                          f"{time.monotonic() - started:.1f}s", flush=True)
                yield path, offset, lines, part
                count += len(lines)



def normalized(text: str) -> bytes:
    return "".join(unicodedata.normalize("NFKC", text).casefold().split()).encode()


_NUMBER = re.compile(rb"[-+]?[0-9]+(?:[.][0-9]+)?")
_NON_LETTERS = bytes(i for i in range(256) if i != ord("#") and not ord("a") <= i <= ord("z"))


class Matcher:
    """Index short anchors to bound automaton RAM. Only exact whole needles count."""

    def __init__(self, patterns: dict[bytes, set[str]], *, width: int = 1) -> None:
        from ahocorasick_rs import BytesAhoCorasick, Implementation

        self.width = width
        anchors = defaultdict(list)
        for needle, groups in sorted(patterns.items()):
            if not needle or len(needle) % width:
                raise ValueError("Invalid or unaligned replay reference")
            pos = max(0, (len(needle) - 64) // (2 * width)) * width
            anchors[needle[pos:pos + 64]].append((pos, needle, sorted(groups)))
        self.candidates = list(anchors.values())
        self.search = BytesAhoCorasick(list(anchors), implementation=Implementation.ContiguousNFA)

    def find(self, data: bytes, field: str) -> list[dict]:
        hits = []
        for index, pos, _ in self.search.find_matches_as_indexes(data, overlapping=True):
            if pos % self.width:
                continue
            for shift, needle, groups in self.candidates[index]:
                start = pos - shift
                if start >= 0 and data.startswith(needle, start):
                    hits.append({
                        "field": field, "groups": groups, "needle_sha256": sha256(needle).hexdigest(),
                        "start": start // self.width, "end": (start + len(needle)) // self.width,
                    })
        return hits


class References:
    def __init__(self) -> None:
        self.groups: dict[str, set[str]] = defaultdict(set)
        self.raw: dict[bytes, set[str]] = defaultdict(set)
        self.sources = {}
        self.pair_labels: dict[str, re.Pattern] = {}

    def add(self, group: str, text: str) -> None:
        if not text.strip():
            raise ValueError(f"Empty reference in {group}")
        self.groups[group].add(text.strip())

    def compile(self, tokenizer) -> dict:
        texts: dict[bytes, set[str]] = defaultdict(set)
        shapes: dict[bytes, set[str]] = defaultdict(set)
        paired: dict[bytes, set[str]] = defaultdict(set)
        for group, samples in sorted(self.groups.items()):
            for text in sorted(samples):
                key = normalized(text)
                texts[key].add(group)
                if group == "paired_label":
                    # Bare labels such as tank-1 can arise from removing
                    # whitespace in a formula. Confirm them in the original.
                    self.pair_labels[sha256(key).hexdigest()] = re.compile(
                        r"(?<![\w-])" + re.escape(text) + r"(?![\w-])", re.IGNORECASE
                    )
                    continue
                # Numeric variants of substantive prompts only. IDs and tiny
                # math expressions cease to be identifying once numbers vanish.
                if group.endswith(("_prompt", "_scenario", "_question")) and len(key) >= 48:
                    shape = _NUMBER.sub(b"#", key)
                    if shape != key:
                        shapes[shape].add(group)
                if group in ("paired_prompt", "paired_scenario", "paired_question"):
                    paired[_NUMBER.sub(b"#", key).translate(None, _NON_LETTERS)].add(group)
                if group in ("r12_document", "r14_document"):  # Stored tokens are already in self.raw.
                    continue
                for prefix in ("", " "):
                    ids = tokenizer.backend_tokenizer.encode(prefix + text, add_special_tokens=False).ids
                    self.raw[np.asarray(ids, dtype="<u4").tobytes()].add(group)
        self.text = Matcher(texts)
        self.shape = Matcher(shapes)
        self.paired = Matcher(paired)
        self.tokens = Matcher(self.raw, width=4)
        patterns = {"normalized": texts, "numeric_shape": shapes, "paired_letters": paired, "tokens": self.raw}
        return {
            "sources": self.sources,
            "unique_texts": {group: len(items) for group, items in self.groups.items()},
            "patterns": {name: len(items) for name, items in patterns.items()},
            "pattern_sha256": {
                name: sha256(canonical([(sha256(k).hexdigest(), sorted(v)) for k, v in sorted(items.items())])).hexdigest()
                for name, items in patterns.items()
            },
        }

    def scan(self, body: bytes, tokens: bytes, metadata: bytes = b"") -> list[dict]:
        hits = self.text.find(body, "normalized")
        shape = _NUMBER.sub(b"#", body)
        hits.extend(self.shape.find(shape, "numeric_shape"))
        hits.extend(self.paired.find(shape.translate(None, _NON_LETTERS), "paired_letters"))
        hits.extend(self.tokens.find(tokens, "tokens"))
        if metadata:
            hits.extend(self.text.find(metadata, "metadata"))
        return hits


def add_r12(ref: References, path: Path, tokenizer) -> set[str]:
    manifest = json.loads((path / "manifest.json").read_bytes())
    binary = (path / "tokens.bin").read_bytes()
    if replay_content_sha256(manifest, binary) != R12 or manifest["content_sha256"] != R12:
        raise ValueError("Expected the original R12 model-check-balanced release")
    instances = set()
    rows = [row for pool in manifest["pools"].values() for row in pool]
    cursor = 0
    for row in sorted(rows, key=lambda r: r["offset"]):
        start, stop = row["offset"] * 4, (row["offset"] + row["tokens"]) * 4
        if start != cursor or not start < stop <= len(binary):
            raise ValueError("Invalid R12 token ranges")
        cursor = stop
        raw = binary[start:stop]
        if raw.endswith(EOS.to_bytes(4, "little")):
            raw = raw[:-4]
        text = tokenizer.backend_tokenizer.decode(np.frombuffer(raw, dtype="<u4").tolist(), skip_special_tokens=False)
        ref.raw[raw].add("r12_document")
        ref.add("r12_document", text)
        ref.add("r12_id", row["sample_id"])
        if row["source"].startswith(("pb-traj-", "longtail-swe-")):
            if _instance(row["sample_id"]) != row["instance"]:
                raise ValueError("R12 project identity mismatch")
            ref.add("r12_revision", row["instance"])
        for user in re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", text, re.S):
            group = "r12_tool_template" if row["source"].startswith("pb-traj-") else "r12_prompt"
            ref.add(group, user)
        if row.get("instance"):
            instances.add(row["instance"])
    if (cursor != len(binary) or len(rows) != 2112 or len(ref.groups["r12_prompt"]) != 1173
            or len(ref.groups["r12_tool_template"]) != 2):
        raise ValueError("Incomplete R12 references")
    ref.sources["r12"] = {"content_sha256": R12, "rows": len(rows)}
    return instances


def add_verified(ref: References, path: Path, instances: set[str]) -> None:
    load_admitted_manifest(path)
    counts = Counter()
    for name in ["eval.jsonl", *(f"train/{file}" for file in TIER_FILES.values())]:
        with (path / name).open("rb") as f:
            for row in map(json.loads, f):
                if name == "eval.jsonl":
                    group = "fixed"
                else:
                    counts["train"] += 1
                    if row.get("source_kind") != "upstream_git_fix":
                        continue
                    counts["git"] += 1
                    if row["task_id"] in instances:
                        continue
                    group = "undemonstrated_git"
                    ref.add(group + "_id", row["source_commit"])
                counts[group] += 1
                ref.add(group + "_prompt", row["prompt"])
                for field in ("task_id", "source_id", "template_id"):
                    ref.add(group + "_id", row[field])
    if counts != {"train": 35684, "fixed": 72, "git": 80, "undemonstrated_git": 38}:
        raise ValueError("Incomplete V6 reference groups")
    ref.sources["v6"] = {"manifest_sha256": file_sha256(path / "manifest.json"), "rows": counts}


def add_math_task(ref: References, group: str, task: dict) -> None:
    from tools.verified_rl_advanced_math import _FORMAT

    # The upstream public questions and earlier corpora need not include our answer-format suffix.
    ref.add(group + "_question", task["prompt"].removesuffix(_FORMAT))
    ref.add(group + "_prompt", task["prompt"])
    for key in ("task_id", "source_id", "template_id"):
        ref.add(group + "_id", task[key])


def add_advanced_math(ref: References, args: argparse.Namespace, tokenizer) -> None:
    """Certify the old prefixes and add only the disjoint training, demo and probe suffixes."""
    from tools.audit_dataset_levels import _check_math_record
    from tools.build_verified_rl import read_advanced_math_holdout, require_v6_manifest
    from tools.verified_rl_advanced_math import RL_COUNT, advanced_math_demos, validate_advanced_math

    rl = args.advanced_rl_dir
    previous, current = _require_training_extension(
        rl, args.rl_dir, count=RL_COUNT, eligible=validate_advanced_math, label="advanced math",
    )
    require_v6_manifest(previous)
    for name in TIER_FILES.values():
        with (rl / "train" / name).open("rb") as stream:
            for i, line in enumerate(stream):
                if i >= previous["files"]["train/" + name]["rows"]:
                    add_math_task(ref, "v7_train", json.loads(line))
    holdout = read_advanced_math_holdout(rl, current)
    for task in holdout:
        add_math_task(ref, "v7_holdout", task)
    ref.sources["v7"] = {
        "manifest_sha256": file_sha256(rl / "manifest.json"), "rows": current["train"]["rows"],
        "advanced_train": RL_COUNT, "holdout": current["advanced_math_holdout"],
    }

    replay = TargetedReplay(args.advanced_replay_dir, EOS, max_failure_tokens=MAX_FAILURE_TOKENS)
    base = TargetedReplay(args.targeted_replay_dir, EOS, max_failure_tokens=MAX_FAILURE_TOKENS)
    replay._extend(base)
    manifest = json.loads((replay.directory / "manifest.json").read_bytes())
    original = json.loads((base.directory / "manifest.json").read_bytes())
    if (base.content_sha256 != R12 or manifest.get("parent") != {"content_sha256": R12}
            or Path(manifest["eval_jsonl"]).resolve() != (rl / "eval.jsonl").resolve()
            or replay.pools.keys() != base.pools.keys()):
        raise ValueError("unexpected R14 parent, fixed evaluation or replay pools")
    demos = {task["task_id"]: task for task in advanced_math_demos()}
    for name, old in original["pools"].items():
        rows = manifest["pools"][name]
        if canonical(rows[:len(old)]) != canonical(old):
            raise ValueError("R14 changed original on-disk replay metadata")
        for row in rows[len(old):]:
            task = demos.pop(row.get("instance"), None)
            if name != "sft_math" or row.get("recovery_kind") != "advanced_math" or task is None:
                raise ValueError("unexpected R14 replay extension")
            _check_math_record(row, task, replay.tokens)
            add_math_task(ref, "r14", task)
            ref.add("r14_id", row["sample_id"])
            start = row["offset"]
            tokens = replay.tokens[start:start + row["tokens"]]
            ref.raw[tokens.tobytes()].add("r14_document")
            ref.add("r14_document", tokenizer.backend_tokenizer.decode(tokens.tolist(), skip_special_tokens=False))
    if demos:
        raise ValueError("incomplete R14 math demonstrations")
    ref.sources["r14"] = {
        "content_sha256": replay.content_sha256, "rows": sum(map(len, replay.pools.values())),
        "advanced_demos": len(ref.groups["r14_document"]),
    }


def add_paired(ref: References, path: Path) -> None:
    pairs = json.loads(path.read_bytes())
    for pair in pairs:
        ref.add("paired_label", pair["pair_id"])
        ref.add("paired_scenario", pair["scenario"])
        for i, question in enumerate(pair["questions"]):
            ref.add("paired_id", f"target_shift/{pair['pair_id']}/{i}")
            ref.add("paired_question", question)
            ref.add("paired_prompt", f"{pair['scenario']} {question} {TARGET_SUFFIX}")
    if len(pairs) != 12 or len(ref.groups["paired_prompt"]) != 24:
        raise ValueError("Incomplete target-shift references")
    ref.sources["paired"] = {"sha256": file_sha256(path), "pairs": len(pairs)}


def add_hle(ref: References, path: Path) -> None:
    import pyarrow.parquet as pq

    tables = {}
    for name, size in (("hle", 2500), ("hle-diamond", 1000)):
        source = path / name / "data/test-00000-of-00001.parquet"
        readme = path / name / "README.md"
        parquet = pq.ParquetFile(source)
        table = {}
        for batch in parquet.iter_batches(batch_size=128, columns=["id", "question", "canary"], use_threads=False):
            for row in batch.to_pylist():
                key, text = row["id"], row["question"]
                table[key] = text
                ref.add("hle_id", key)
                ref.add("hle_question", text)
                ref.add("hle_canary", row["canary"])
        for marker in re.findall(r"hle:3r2s:[0-9a-f-]+", readme.read_text()):
            ref.add("hle_canary", marker)
        if len(table) != size or parquet.metadata.num_rows != size:
            raise ValueError(f"Incomplete {name} references")
        tables[name] = table
        ref.sources[name] = {"sha256": file_sha256(source), "readme_sha256": file_sha256(readme), "rows": size}

    diagnostics = path / "local-diagnostics/step-001202-round-001225.jsonl"
    with diagnostics.open("rb") as f:
        for row in map(json.loads, f):
            if row["mode"] != "rotated":
                continue
            text = tables[row["dataset"]][row["task_id"]]
            delta = row["delta"]
            parts = re.split(r"(?m)^([A-Z])\.\s", text)
            if parts[1::2] != list("ABCDE") or not 1 <= delta <= 4:
                raise ValueError("Invalid HLE rotation")
            choices = [choice.rstrip() for choice in parts[2::2]]
            shifted = [f"{label}. {choices[(i + delta) % 5]}" for i, label in enumerate("ABCDE")]
            ref.add("hle_rotated_question", parts[0] + "\n".join(shifted))
    combined = ref.groups["hle_question"] | ref.groups["hle_rotated_question"]
    if len(ref.groups["hle_rotated_question"]) != 40 or len(combined) != 3059 or not ref.groups["hle_canary"]:
        raise ValueError("Incomplete HLE diagnostics")
    ref.sources["rotations"] = {"sha256": file_sha256(diagnostics), "combined_unique_questions": len(combined)}



# Source/domain contracts from tools/build_master_sft.py. The upstream conversion
# records the source and sample ID. It does not preserve an independent model
# field for every trajectory, or a proof certificate for every formal example.
_SOURCES = {
    "lean4_formal": {
        "goedel-lean4-v2", "openai/math:lean_frontier_cloze", "leanprover-community/mathlib4:v4.33.1_cloze",
        "arxivlean-0326", "arxivlean-0626", "arxivlean-1126",
    },
    "swe_agent_2026": {
        "swe-rebench-py26", "swe-rebench-multi26", "longtail-swe-opus55", "longtail-swe-gpt61sol",
        "longtail-swe-gpt56sol", "longtail-swe-gpt56luna", "pb-traj-opus_5_5_high", "pb-traj-opus_5_high",
        "pb-traj-astra_6_3_xhigh", "pb-traj-astra_6_3_high", "pb-traj-astra_6_medium", "pb-traj-astra_6_2_low",
        "pb-traj-sol_6_2_medium", "pb-traj-sol_6_1_medium", "pb-traj-sol_5_6_xhigh",
    },
    "coding_agent_2026": {"gpt-5.6-sol-traces", "fable-5-traces", "claude-fable-5-claude-code",
                          "fable-5-cursor-traces", "share-codex-2026"},
    "research_math_2026": {f"arxivmath-{month:02d}26" for month in (4, 5, 8, 9, 11)},
    "research_math_disproof_2026": {f"brokenarxiv-{month:02d}26" for month in (4, 5, 6, 8, 9, 10, 11)},
    "opus55_general_reasoning": {"dolci-instruct-sft-opus5.5", "dolci-think-sft-opus5.5"},
    "formal_logic": {"tasksource/folio"},
    "web_agent_2026": {"webarena-pro-frontier"},
    "scientific_pde_2026": {"gpt6-fenicsx-pde"},
    "scientific_agent_2026": {"terminal-bench-science-2026"},
    "frontier_cs_research_2026": {"frontiercs2-2026"},
    "ml_posttrain_research_2026": {"posttrainbench-2026"},
}
_CPT_SOURCES = {
    "1_masters_15", "2_frontier_47_papers_2026", "3_frontier_lean_v4341", "4_openai_math_2026_lean",
    "5_math_logic_formal", "10_fp_logic_clean_no_elisp", "11_prolog_clean",
}
_SPECIAL_ID_PREFIXES = {
    "leanprover-community/mathlib4:v4.33.1_cloze": "mathlib433_cloze_",
    "openai/math:lean_frontier_cloze": "frontier_cloze_",
    "tasksource/folio": "folio_sft_",
}
_CONTROL = re.compile(rb"</?(?:think|thinking|thought|reasoning)>|<\|(?:im_start|im_end|endoftext)\|>")
_STYLE = re.compile(
    r"(?i)^(?:as an? (?:ai|large) language model\b|i(?: am|'m|’m) (?:chatgpt|gpt-?4|claude)\b|"
    r"my (?:training data|knowledge) (?:only goes up to|cutoff is)\b|(?:###\s*)?(?:assistant|human):\s)"
)
_TRACEBACK = re.compile(r"^(?:Traceback \(most recent call last\):|(?:SyntaxError|IndentationError|ToolError):\s)")
_LEAN_HOLE = re.compile(r":=\s*(?:by\s+)?(?:sorry|admit)\b")
_ARITHMETIC = r"(-?\d{1,12})\s*([+*/×-])\s*(-?\d{1,12})"
_CLAIM = re.compile(_ARITHMETIC + r"\s*=\s*(-?\d{1,24})\.?$")
_QUESTION = re.compile(r"(?i)(?:(?:what is|calculate|compute)\s+)?" + _ARITHMETIC + r"\s*[?=]?$")


def wrong_arithmetic(question: str, answer: str) -> bool:
    """Check only complete, unambiguous integer expressions. Never execute corpus text."""
    claim = _CLAIM.fullmatch(answer)
    if claim:
        left, op, right, result = claim.groups()
    else:
        prompt = _QUESTION.fullmatch(question)
        if not prompt or not re.fullmatch(r"-?\d{1,24}", answer):
            return False
        left, op, right = prompt.groups()
        result = answer
    a, b, value = int(left), int(right), int(result)
    if op == "/":
        return b == 0 or value * b != a
    if op == "+":
        return value != a + b
    if op == "-":
        return value != a - b
    return value != a * b


def valid_calls(text: str) -> bool:
    if "<tool_call>" not in text and "</tool_call>" not in text:
        return True
    if text.count("<tool_call>") != text.count("</tool_call>"):
        return False
    for part in text.split("<tool_call>")[1:]:
        payload, close, _ = part.partition("</tool_call>")
        if not close:
            return False
        try:
            call = json.loads(payload)
        except (ValueError, RecursionError):
            return False
        if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not call["name"].strip():
            return False
    return True


def sft_issues(row: dict, declared: dict) -> set[str]:
    issues = set()
    source = row.get("source_dataset", "")
    domain = row.get("domain", "")
    key = row.get("sample_id", "")
    prefix = _SPECIAL_ID_PREFIXES.get(source, source + "/")
    if (source not in declared or source not in _SOURCES.get(domain, ())
            or not isinstance(key, str) or not key.startswith(prefix) or len(key) == len(prefix)):
        issues.add("unverified_source")
    if source.startswith(("arxiv", "brokenarxiv")):
        fields = str(key).rsplit(":", 3)
        if len(fields) != 4 or not is_frontier_model(fields[-3]):
            issues.add("unverified_teacher")
    for field in ("model", "teacher", "model_name"):
        if row.get(field) and not is_frontier_model(str(row[field])):
            issues.add("unverified_teacher")

    messages = row["messages"]
    roles = [m["role"] for m in messages]
    if ("user" not in roles or roles[-1] != "assistant" or messages[-1].get("loss") is False
            or set(roles) - {"system", "user", "assistant", "tool"}):
        issues.add("chat_structure")
    previous = None
    for i, m in enumerate(messages):
        role, text = m["role"], m["content"].strip()
        if not text or type(m.get("loss", True)) is not bool:
            issues.add("chat_structure")
        if (role == "system" and i) or (role == "assistant" and previous not in ("user", "tool")):
            issues.add("chat_structure")
        if role == "tool" and previous not in ("assistant", "tool"):
            issues.add("chat_structure")
        if any(m.get(k) for k in ("reasoning_content", "thinking", "reasoning")):
            issues.add("explicit_reasoning")
        if role == "assistant" and m.get("loss") is not False:
            if _STYLE.match(text) or is_synthetic_persona_sample(text[:256]):
                issues.add("old_assistant_style")
            if domain == "opus55_general_reasoning" and strip_ai_boilerplate(text) != text:
                issues.add("canned_boilerplate")
            if not valid_calls(text):
                issues.add("malformed_tool_call")
            if domain == "lean4_formal" and has_lean_sorry_or_admit(text):
                issues.add("incomplete_lean")
            if _TRACEBACK.match(text):
                issues.add("assistant_error")
        previous = role
    if roles == ["user", "assistant"] and wrong_arithmetic(messages[0]["content"].strip(), messages[1]["content"].strip()):
        issues.add("wrong_arithmetic")
    return issues


def failure_mask(row: dict, tokens: bytes, issues: set[str]) -> tuple[list[int], int]:
    """Count failed assistant bodies including <|im_end|> in the actual cached encoding."""
    messages = row["messages"]
    failed = failed_sft_turns(messages)
    if not failed or issues:
        return [], 0
    ids = np.frombuffer(tokens, dtype="<u4")
    starts = np.flatnonzero(ids == 248045).tolist()
    ends = np.flatnonzero(ids == 248046).tolist()
    # A tools block may introduce a system message before the original rows.
    extra = int(bool(row.get("tools")) and messages[0]["role"] != "system")
    if len(starts) != len(ends) or len(starts) != len(messages) + extra:
        issues.add("chat_structure")
        return [], 0
    context = masked = 0
    for i in failed:
        start, end = starts[i + extra], ends[i + extra]
        if ids[start:start + 3].tolist() != [248045, 74455, 198] or end <= start + 3:
            issues.add("chat_structure")
            return [], 0
        body = ids[start + 3:end + 1]
        context += len(body)
        if messages[i].get("loss") is not False:
            masked += sum(token not in MULTIMODAL_PAD_TOKEN_IDS for token in body.tolist())
    if context > MAX_FAILURE_TOKENS:
        issues.add("long_tool_error")
        return [], 0
    return (failed, masked) if masked else ([], 0)


def cpt_documents(directory: Path, shards: list[dict], boundaries: list[dict]) -> Iterator[tuple[str, int, bytes]]:
    """Yield complete documents, carrying through both read-block and physical shard edges."""
    start = 0
    pending = bytearray()
    first = shards[0]["file"]
    for shard in shards:
        file = shard["file"]
        start_at = start + len(pending) // 4
        finished = 0
        with (directory / file).open("rb") as f:
            while block := f.read(4 << 20):
                cursor = 0
                ends = np.flatnonzero(np.frombuffer(block, dtype="<u4") == EOS)
                for pos in ends.tolist():
                    stop = (pos + 1) * 4
                    pending.extend(block[cursor:stop])
                    yield first, start, bytes(pending)
                    start += len(pending) // 4
                    pending.clear()
                    cursor = stop
                    first = file
                    finished += 1
                pending.extend(block[cursor:])
        end = start + len(pending) // 4
        if end - start_at != shard["tokens"]:
            raise ValueError(f"Changed CPT shard size: {file}")
        boundaries.append({"file": file, "start": start_at, "end": end, "documents_ending": finished,
                           "pending_tokens": len(pending) // 4})
        if not pending and len(boundaries) < len(shards):
            first = shards[len(boundaries)]["file"]
    if pending:
        raise ValueError("Missing EOS at the end of the CPT corpus")


def swe_instances(root: Path) -> dict[str, str]:
    """ReBench Python records use UUIDs, so a shared prompt or repository is insufficient."""
    import pyarrow.parquet as pq

    instances = {}
    for source in ("swe-rebench-py26", "swe-rebench-multi26"):
        paths = sorted((root / source).rglob("*.parquet"))
        if not paths:
            raise FileNotFoundError(root / source)
        for path in paths:
            with pq.ParquetFile(path, pre_buffer=False) as parquet:
                for batch in parquet.iter_batches(columns=["trajectory_id", "instance_id"], use_threads=False):
                    for row in batch.to_pylist():
                        key = f"{source}/{row['trajectory_id']}"
                        issue = row["instance_id"]
                        if not issue or not row["trajectory_id"] or instances.setdefault(key, issue) != issue:
                            raise ValueError(f"Invalid or conflicting SWE-rebench task identity: {key}")
    return instances


def sft_fingerprints(row: dict, instances: dict[str, str] | None = None) -> tuple[bytes, dict, list[bytes]]:
    """Deduplicate complete trajectories, retaining distinct tasks sharing a preamble."""
    messages = row["messages"]
    bodies = [normalized(m["content"]) for m in messages]
    digest = sha256(canonical(row.get("tools")))
    for message, body in zip(messages, bodies, strict=True):
        digest.update(canonical([message["role"], message.get("loss", True)]))
        digest.update(sha256(body).digest())
    keys = {"conversation": digest.digest()}
    if row.get("source_dataset") and row.get("sample_id"):
        source, sample = row["source_dataset"], row["sample_id"]
        keys["sample_id"] = sha256(canonical([source, sample])).digest()
        # Different PB repositories deliberately use the same instruction.
        # Keep code generation and test generation distinct for a revision.
        if source.startswith("pb-traj-") and "/" in sample:
            keys["project"] = sha256(sample.split("/", 1)[1].encode()).digest()
        elif source.startswith("longtail-swe-"):
            keys["project"] = sha256(_instance(sample).encode()).digest()
        elif source.startswith("swe-rebench-") and instances is not None:
            keys["swe_issue"] = sha256(instances[sample].encode()).digest()
        elif source == "terminal-bench-science-2026":
            task, sep, attempt = sample.rpartition(":")
            if not sep or not task or not attempt:
                raise ValueError(f"Malformed terminal task identity: {sample}")
            keys["terminal_task"] = sha256(task.encode()).digest()
        elif source.startswith(("arxiv", "brokenarxiv")):
            # Closed and tool-assisted variants may have different instructions and answers.
            # A topic number only identifies a problem inside its own monthly release.
            parts = sample.split(":")
            if len(parts) != 5 or not parts[1].isdigit():
                raise ValueError(f"Malformed math problem identity: {sample}")
            keys["math_problem"] = sha256(canonical([source, parts[1]])).digest()
    if (len(messages) == 2 and messages[0]["role"] == "user" and messages[1]["role"] == "assistant"
            and len(bodies[0]) >= 96 and not row.get("tools") and b"<tool_call>" not in bodies[1]):
        # Keep case and internal spacing for math/code questions. A short
        # shared instruction or a tool prompt is not a task identity.
        question = unicodedata.normalize("NFC", messages[0]["content"].strip())
        keys["single_prompt"] = sha256(question.encode()).digest()
    joined = b"".join(bodies)
    # Compare whole CPT documents against substantive complete SFT messages.
    # These keys never collapse different dialogues sharing one response.
    documents = [sha256(body).digest() for m, body in zip(messages, bodies, strict=True)
                 if m["role"] in ("user", "assistant") and len(body) >= 256]
    documents.append(sha256(joined).digest())
    return joined, keys, documents


def counters() -> dict:
    return {"total": Counter(), "reasons": Counter(), "reference_matches": Counter(),
            "non_identifying": Counter(), "files": {}, "sources": {}}


class MathAnswer(NamedTuple):
    file: str
    start: int
    end: int
    source: str
    teacher: str
    tokens: int
    targets: int
    checksum: str
    documents: list[bytes]


_ANSWER_LIMIT = 8


class Audit:
    def __init__(self, references: References, instances: dict[str, str] | None = None) -> None:
        self.references = references
        self.instances = instances
        self.stats = {"sft": counters(), "cpt": counters(), "cpt_boundaries": []}
        self.seen: dict[str, dict[bytes, tuple[str, int]]] = defaultdict(dict)
        self.projects: Counter[bytes] = Counter()
        self.math_answers: dict[bytes, list[MathAnswer]] = defaultdict(list)
        self.other_prompts: Counter[bytes] = Counter()

    def finish_math(self) -> Iterator[dict]:
        """Round-robin eligible closed-form answers across recorded teacher configurations."""
        stats = self.stats["sft"]
        summary = Counter()
        for digest, answers in self.math_answers.items():
            teachers = defaultdict(deque)
            for answer in answers:
                teachers[answer.teacher].append(answer)
            summary["questions"] += 1
            summary["answers"] += len(answers)
            summary["multiple_teachers"] += int(len(teachers) > 1)
            summary["capped_questions"] += int(len(answers) > _ANSWER_LIMIT)
            ranked = []
            while len(ranked) < len(answers):
                ranked.extend(queue.popleft() for queue in teachers.values() if queue)
            kept = ranked[:_ANSWER_LIMIT]
            summary["retained_teacher_pairs"] += len({a.teacher for a in kept})
            summary["retained_answers"] += len(kept)
            for i, answer in enumerate(ranked):
                if i < _ANSWER_LIMIT:
                    for value in answer.documents:
                        self.seen["document"].setdefault(value, (answer.file, answer.start))
                    continue
                stats["reasons"]["answer_frequency_limit"] += 1
                # The audit counts every otherwise clean row before selecting representatives.
                change = Counter(excluded=1, kept=-1, removed_tokens=answer.tokens, kept_tokens=-answer.tokens,
                                 removed_targets=answer.targets, kept_targets=-answer.targets)
                if answer.file in BUCKETS[:2] and answer.tokens <= 4096:
                    change["kept_4096"] = -1
                for counts in (stats["total"], stats["files"][answer.file], stats["sources"][answer.source]):
                    counts.update(change)
                yield {"kind": "sft", "file": answer.file, "start": answer.start, "end": answer.end,
                       "sha256": answer.checksum, "tokens": answer.tokens, "reasons": ["answer_frequency_limit"],
                       "prompt_sha256": digest.hex(), "representatives": [[a.file, a.start] for a in kept]}
        stats["closed_math"] = summary
        stats["other_single_prompt_multiplicity"] = Counter(map(str, self.other_prompts.values()))
        stats["project_multiplicity"] = Counter(map(str, self.projects.values()))

    def add_validation(self, sft_dir: Path, cpt_dir: Path, shard: dict, tokenizer) -> dict:
        validation = sft_dir / "val.jsonl"
        rows = 0
        with validation.open("rb") as f:
            for line in f:
                rows += 1
                where = (validation.name, f.tell() - len(line))
                _, keys, bodies = sft_fingerprints(json.loads(line), self.instances)
                for key, value in keys.items():
                    self.seen[key].setdefault(value, where)
                for value in bodies:
                    self.seen["document"].setdefault(value, where)
        if shard["file"] != "val_000.bin":
            raise ValueError("Unexpected CPT validation input")
        documents = 0
        for name, start, raw in cpt_documents(cpt_dir, [shard], []):
            documents += 1
            self.seen["tokens"].setdefault(sha256(raw[:-4]).digest(), (name, start))
            ids = np.frombuffer(raw[:-4], dtype="<u4").tolist()
            text = tokenizer.backend_tokenizer.decode(ids, skip_special_tokens=False)
            self.seen["document"].setdefault(sha256(normalized(text)).digest(), (name, start))
        return {"sft_rows": rows, "cpt_documents": documents, "sft_sha256": file_sha256(validation),
                "cpt_sha256": file_sha256(cpt_dir / shard["file"])}

    def inspect(
        self, *, kind: str, file: str, start: int, raw: bytes, body: bytes, tokens: bytes, targets: int,
        issues: set[str], keys: dict, source: str = "", metadata: bytes = b"", documents: tuple | list = (), original: str = "",
        sample_id: str = "", failed: tuple | list = (), masked: int = 0,
    ) -> Iterator[dict]:
        stats = self.stats[kind]
        is_sft = kind == "sft"
        length = len(tokens) // 4 + int(not is_sft)
        width = len(raw) if is_sft else length
        if _CONTROL.search(body) or _CONTROL.search(metadata):
            issues.add("control_markup")
        hits = []
        incidental = set()
        for hit in self.references.scan(body, tokens, metadata):
            if hit["groups"] == ["r12_tool_template"]:
                incidental.add("r12_tool_template")
                continue
            if hit["groups"] == ["paired_label"]:
                text = raw.decode(errors="replace") if is_sft else original
                if not self.references.pair_labels[hit["needle_sha256"]].search(text):
                    incidental.add("paired_label_without_boundary")
                    continue
            hits.append(hit)
            for group in hit["groups"]:
                issues.add("overlap_" + group)
                stats["reference_matches"][group + "." + hit["field"]] += 1
        stats["non_identifying"].update(incidental)
        if tokens:
            keys["tokens"] = sha256(tokens).digest()
        duplicates = {}
        for key, value in keys.items():
            prior = self.seen[key].get(value)
            if prior:
                issues.add("duplicate_" + key)
                duplicates[key] = {"first_file": prior[0], "first_start": prior[1], "sha256": value.hex()}
        counts = Counter(rows=1, tokens=length, targets=targets)
        if issues:
            counts.update(excluded=1, removed_tokens=length, removed_targets=targets)
            stats["reasons"].update(issues)
        else:
            counts.update(kept=1, kept_tokens=length, kept_targets=targets - masked)
            if masked:
                if not failed or masked >= targets:
                    raise ValueError("Invalid failed turn mask or no supervised targets left")
                counts.update(masked_rows=1, masked_turns=len(failed), masked_targets=masked)
            for key, value in keys.items():
                # Project and question identities protect validation. Neither
                # identifies a distinct training trajectory or proof.
                if key not in ("project", "single_prompt", "math_problem", "swe_issue", "terminal_task"):
                    self.seen[key][value] = (file, start)
            if "project" in keys:
                self.projects[keys["project"]] += 1
            prompt = keys.get("single_prompt")
            if prompt and source.startswith(("arxivmath-", "brokenarxiv-")):
                teacher = sample_id.rsplit(":", 3)[-3]
                self.math_answers[prompt].append(MathAnswer(
                    file, start, start + width, source, teacher, length, targets, sha256(raw).hexdigest(), documents,
                ))
            else:
                if prompt:
                    self.other_prompts[prompt] += 1
                for value in documents:
                    self.seen["document"].setdefault(value, (file, start))
        if is_sft and file in BUCKETS[:2] and 2 <= length <= 4096 and targets:
            counts.update(eligible_4096=1, kept_4096=int(not issues))
            if masked and not issues:
                counts.update(masked_rows_4096=1, masked_targets_4096=masked)
        stats["total"].update(counts)
        stats["files"].setdefault(file, Counter()).update(counts)
        if source:
            stats["sources"].setdefault(source, Counter()).update(counts)
        if issues:
            record = {"kind": kind, "file": file, "start": start, "end": start + width,
                      "sha256": sha256(raw).hexdigest(), "tokens": length, "reasons": sorted(issues)}
            if hits:
                record["matches"] = hits
            if duplicates:
                record["duplicates"] = duplicates
            yield record
        elif masked:
            yield {"kind": "sft_mask", "file": file, "start": start, "end": start + width,
                   "sha256": sha256(raw).hexdigest(), "tokens": length, "reasons": ["supervised_tool_error"],
                   "failed_turns": failed, "masked_targets": masked}

    def scan_sft(self, args) -> Iterator[dict]:
        manifest = json.loads((args.sft_dir / "manifest.json").read_bytes())
        stats = self.stats["sft"]
        headers = sha256()
        encoded = Counter()
        for path, offset, lines, part in encoded_parts(args.sft_dir, args.work_dir, args.tokenizer_dir):
            with part.open("rb") as f:
                for line in lines:
                    header = f.read(_HEADER.size)
                    start, length, targets, flag, _ = _HEADER.unpack(header)
                    tokens = f.read(length * 4)
                    if start != offset or len(tokens) != length * 4 or flag not in (0, 1, 2):
                        raise ValueError("Invalid or misaligned SFT cache")
                    headers.update(header)
                    headers.update(sha256(tokens).digest())
                    status = ("mask_passed", "encoding_error", "mask_error")[flag]
                    encoded[status] += 1
                    failed, masked = [], 0
                    row = json.loads(line) if flag != 1 else None
                    if row is None or not all(
                        isinstance(m, dict) and isinstance(m.get("content"), str) and isinstance(m.get("role"), str)
                        for m in row["messages"]
                    ):
                        issues = {status if flag == 1 else "chat_structure"}
                        keys, documents, source = {}, [], ""
                        body, metadata = normalized(line.decode(errors="replace")), b""
                    else:
                        source = row.get("source_dataset", "")
                        issues = sft_issues(row, manifest["by_source"])
                        if flag:
                            issues.add(status)
                        failed, masked = failure_mask(row, tokens, issues)
                        body, keys, documents = sft_fingerprints(row, self.instances)
                        fields = {k: v for k, v in row.items() if k != "messages"}
                        metadata = normalized(canonical(fields).decode())
                    yield from self.inspect(kind="sft", file=path.name, start=start, raw=line, body=body,
                                            tokens=tokens, targets=targets, issues=issues, keys=keys,
                                            source=source, metadata=metadata, documents=documents,
                                            sample_id=row.get("sample_id", "") if row else "",
                                            failed=failed, masked=masked)
                    offset += len(line)
                if f.read(1):
                    raise ValueError("Trailing rows in SFT cache")
            print(f"SFT {path.name} {offset}/{path.stat().st_size}, {stats['total']['rows']} rows", flush=True)
        yield from self.finish_math()
        stats["encoding"] = encoded
        stats["ids_and_masks_sha256"] = headers.hexdigest()
        for name in BUCKETS:
            expected = manifest["buckets"][Path(name).stem.removeprefix("train_")]["samples"]
            if stats["files"][name]["rows"] != expected:
                raise ValueError(f"Unexpected SFT row count in {name}")
        if stats["total"]["rows"] != manifest["total_train_samples"] or not stats["total"]["kept_4096"]:
            raise ValueError("Incomplete or unusable SFT replay corpus")

    def scan_cpt(self, directory: Path, tokenizer) -> Iterator[dict]:
        manifest = json.loads((directory / "manifest.json").read_bytes())
        stats = self.stats["cpt"]
        previous = None
        for file, start, raw in cpt_documents(directory, manifest["train_shards"], self.stats["cpt_boundaries"]):
            if file != previous:
                print(f"CPT {file} {start}/{manifest['train_tokens']} tokens", flush=True)
                previous = file
            tokens = raw[:-4]
            ids = np.frombuffer(tokens, dtype="<u4")
            text = tokenizer.backend_tokenizer.decode(ids.tolist(), skip_special_tokens=False)
            body = normalized(text)
            yield from self.inspect(kind="cpt", file=file, start=start, raw=raw, body=body, tokens=tokens,
                                    targets=len(ids), issues=cpt_issues(text, ids),
                                    keys={"document": sha256(body).digest()}, original=text)
        if stats["total"]["tokens"] != manifest["train_tokens"] or not stats["total"]["kept_targets"]:
            raise ValueError("Incomplete or unusable CPT replay corpus")


def cpt_issues(text: str, tokens: np.ndarray) -> set[str]:
    issues = set()
    if not text.strip() or not len(tokens):
        issues.add("empty_document")
    if len(tokens) and int(tokens.max()) >= EOS:
        issues.add("special_token")
    if _STYLE.match(text.lstrip()):
        issues.add("old_assistant_style")
    if _LEAN_HOLE.search(text):
        issues.add("incomplete_lean")
    if wrong_arithmetic("", text.strip()):
        issues.add("wrong_arithmetic")
    return issues



def main() -> None:
    data = runtime.DATA_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-dir", type=Path, default=data / "master-corpus-v1/sft")
    parser.add_argument("--sources-dir", type=Path, default=runtime.SOURCES_DIR)
    parser.add_argument("--cpt-dir", type=Path, default=data / "master-corpus-v1/pt_cpt_core_fp")
    parser.add_argument("--tokenizer-dir", type=Path, default=runtime.DONOR_DIR)
    parser.add_argument("--rl-dir", type=Path, default=data / "rl-verified-v6-20261226-projects")
    parser.add_argument("--targeted-replay-dir", type=Path, default=data / "rl-targeted-replay-20261227-model-check-balanced")
    parser.add_argument("--extend-dir", type=Path, help="Previous V6/R12 general replay index")
    parser.add_argument("--advanced-rl-dir", type=Path, help="V7 training and independent holdout release")
    parser.add_argument("--advanced-replay-dir", type=Path, help="R14 replay release extending R12")
    parser.add_argument("--hle-dir", type=Path, default=data / "benchmarks/heldout-hle-20261226")
    parser.add_argument("--paired", type=Path, default=ROOT / "tools/target_shift.json")
    parser.add_argument("--work-dir", type=Path, required=True, help="Private local cache of audited BPE blocks")
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for the index and manifest")
    args = parser.parse_args()
    extension = (args.extend_dir, args.advanced_rl_dir, args.advanced_replay_dir)
    if any(extension) and not all(extension):
        parser.error("--extend-dir, --advanced-rl-dir and --advanced-replay-dir must be supplied together")
    if args.out_dir.exists():
        parser.error("--out-dir already exists")
    inputs = replay_inputs(args.sft_dir, args.cpt_dir, args.tokenizer_dir)
    sft = json.loads((args.sft_dir / "manifest.json").read_bytes())
    cpt = json.loads((args.cpt_dir / "manifest.json").read_bytes())
    if (sft["schema"] != "atsa-master-sft-v3-pure-gpt-claude-2026"
            or cpt["schema"] != "atsa-master-pt-cpt-core-fp-v1"
            or set(cpt["sources_included"]) != _CPT_SOURCES
            or Path(cpt["tokenizer"]).resolve() != args.tokenizer_dir.resolve()):
        raise ValueError("Expected the master SFT v3 and core FP corpora and their original donor tokenizer")
    rules = {
        "builder_sha256": file_sha256(Path(__file__)),
        "tool_failure_rules_sha256": file_sha256(ROOT / "src/rl_v3/general_replay.py"),
        "failed_actions": {"max_tokens_including_closes": MAX_FAILURE_TOKENS,
                           "policy": "mask complete exception-triggering assistant turns; exclude cumulative overrun"},
        "source_checks_sha256": file_sha256(ROOT / "tools/phase2b_sources.py"),
        "style_checks_sha256": file_sha256(ROOT / "tools/prepare_omni_dataset.py"),
        "project_checks_sha256": file_sha256(ROOT / "tools/prepare_targeted_replay.py"),
        "unicode": unicodedata.unidata_version,
        "ahocorasick_rs": version("ahocorasick_rs"),
        "encoding": encoding_rules(args.tokenizer_dir),
        "normalized": "NFKC, casefold, remove whitespace, UTF-8; body concatenates all message contents",
        "numeric_shape": "signed numbers replaced by # in prompts/questions/scenarios >=48 normalized bytes",
        "paired_letters": "paired text after numeric masking, retaining ASCII letters and # only",
        "paired_label": "raw contiguous label with word boundaries; normalized candidates alone are counted separately",
        "projects": "val protects PB mode+revision and longtail instance; R12 checks revision; distinct train traces kept",
        "tokens": "little-endian uint32, aligned exact BPE incl leading space variants; CPT terminal EOS omitted",
        "dedup": "first clean source ID, complete conversation, token stream or normalized CPT document",
        "closed_math": {"max_answers": _ANSWER_LIMIT, "order": "round-robin per teacher in corpus order",
                        "scope": "ArXivMath/BrokenArXiv, >=96 normalized bytes, NFC exact single prompt, no tools"},
        "cross_source": "CPT against complete SFT bodies and >=256-byte user/assistant messages",
        "validation": "SFT source ID, conversation, single prompt, monthly math problem, SWE issue, terminal task; "
                      "CPT normalized and exact token stream",
        "sft_sources": {domain: sorted(names) for domain, names in _SOURCES.items()},
        "cpt_sources": cpt["sources_included"],
        "coordinates": "half-open: bucket-local JSONL bytes or global CPT tokens including EOS in manifest order",
    }
    tokenizer = load_tokenizer(args.tokenizer_dir)
    ref = References()
    instances = add_r12(ref, args.targeted_replay_dir, tokenizer)
    add_verified(ref, args.rl_dir, instances)
    add_paired(ref, args.paired)
    add_hle(ref, args.hle_dir)
    corpus = dict(sft_dir=args.sft_dir, cpt_dir=args.cpt_dir, tokenizer_dir=args.tokenizer_dir)
    previous = None
    if args.extend_dir is not None:
        previous = GeneralReplayFilter.load(args.extend_dir, **corpus)
        if previous.manifest["references"]["sources"] != ref.sources:
            raise ValueError("reference sources differ from the parent index")
        add_advanced_math(ref, args, tokenizer)
    references = ref.compile(tokenizer)
    if previous is not None:
        references["parent_content_sha256"] = previous.content_sha256
    issues = swe_instances(args.sources_dir)
    references["swe_instances"] = {"rows": len(issues), "sha256": sha256(canonical(issues)).hexdigest()}
    audit = Audit(ref, issues)
    references["validation"] = audit.add_validation(args.sft_dir, args.cpt_dir, cpt["val_shard"], tokenizer)
    print(json.dumps(references, sort_keys=True), flush=True)

    def records() -> Iterator[dict]:
        yield from audit.scan_sft(args)
        yield from audit.scan_cpt(args.cpt_dir, tokenizer)
        if replay_inputs(args.sft_dir, args.cpt_dir, args.tokenizer_dir) != inputs:
            raise ValueError("Replay inputs changed during the scan")

    def validate(staging: Path) -> None:
        index = GeneralReplayFilter.load(staging, **corpus)
        if previous is not None:
            index.verify_extension(previous)

    create_index(args.out_dir, inputs=inputs, rules=rules, references=references, stats=audit.stats,
                 records=records(), validate=validate)
    digest = json.loads((args.out_dir / "manifest.json").read_bytes())["content_sha256"]
    result = {kind: audit.stats[kind]["total"] for kind in ("sft", "cpt")}
    print(json.dumps({"content_sha256": digest, **result}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

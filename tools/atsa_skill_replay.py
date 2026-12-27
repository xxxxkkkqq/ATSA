# SPDX-License-Identifier: Apache-2.0
"""Build the English STEM replay and retention splits for the frozen GF3 skill pilot.

Both retention splits come from historical training streams. 'eval' is held out
from this pilot only. The 60 verified math-tool demonstrations are training-only.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import runtime_config as runtime
from src.rl_v3.general_replay import GeneralReplayFilter, canonical
from src.rlvr_verifiers import has_explicit_cot_leak, has_lean_sorry_or_admit
from src.sft_loss_mask import audit_chatml_loss_mask, encode_assistant_only_episode


GF3 = "e1be540570cfebde4700368896295fd2cb3c55f54a0a2d782c147e77a0ea7829"
MATH_EPISODES = "d3db70a38377ebe126225c61f5274741ba02c864a1361d8354bd78d7f09be5d6"
SCHEMA = "atsa-skill-replay-v1"
# The pilot is a fixed corpus. Bind the manifest as well as each split so a
# recomputed checksum cannot silently replace a question, mask or source.
MANIFEST_SHA256 = "51467d8a46a1d51d72a075e5767602bf65588953bed47bbed961370031676c42"
OPUS = "dolci-instruct-sft-opus5.5"
EOS = 248044
MAX_INPUT = 2048
# source, minimum training targets, number of pilot-held-out records
_BUDGET = {
    "math": ("sft", 24000, 12),
    "physics": ("sft", 3000, 4),
    "python": ("code", 7500, 16),
    "mathlib": ("lean", 7500, 16),
    "paper": ("cpt", 6600, 3),
    "formal": ("cpt", 6800, 6),
    "functional": ("cpt", 5600, 7),
}
_ENGLISH = re.compile(
    r"(?i)\b(?:a|an|are|is|in|for|if|with|have|from|as|what|you|we|that|and|to|the|of|this|how|does|can)\b"
)
_NOT_ENGLISH = re.compile(
    r"[\u0400-\u1cff\u2e80-\u31ff\u3400-\u9fff\ua000-\ud7ff\uf900-\ufaff\U00020000-\U000323af\ufffd]"
    r"|(?i:</?(?:think|thought|reasoning|thinking)\b|\b(?:chain[- ]of[- ]thought|step by step)\b)"
)
_MATH = re.compile(
    r"(?i)\b(?:probability|statistics|polynomial|quadratic|equations?|inequality|system|average|ratio|"
    r"mean|percent|solve|optimization|derivative|function|integral|geometry|percentage|expected|variance|"
    r"distance|speed|intersection|curve|angles?|side|perimeter|volumes?|areas?|dimensions?|factor)\b"
)
_PHYSICS = re.compile(
    r"(?i)\b(?:velocity|force|power|resistor|voltage|speed|acceleration|distance|current|circuit|"
    r"magnetic|impulse|capacitance|resistance|inertia|entropy|ideal gas|refractive|electric|photon|"
    r"frequency|mechanical|optics|torque|momentum|wavelength|gravity|friction|kinetic|oscillation)\b"
)
_PYTHON = re.compile(r"```python\s*\n(.*?)\n```", re.S)


def _identity(text: str) -> str:
    return sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def _english(text: str, minimum: int) -> bool:
    return not _NOT_ENGLISH.search(text) and len(_ENGLISH.findall(text)) >= minimum


def _classify(row: dict) -> str | None:
    if [m["role"] for m in row["messages"]] != ["user", "assistant"]:
        return None
    question, answer = [m["content"] for m in row["messages"]]
    if not _english(question, 2) or _NOT_ENGLISH.search(answer):
        return None
    sample, source = row["sample_id"], row["source_dataset"]
    if (
        row["domain"] == "lean4_formal"
        and source.startswith("leanprover-community/")
        and source.endswith(":v4.33.1_cloze")
        and sample.startswith("mathlib433_cloze_")
        and answer.startswith("```lean4\n")
        and answer.endswith("```")
        and not has_lean_sorry_or_admit(answer)
    ):
        return "mathlib"
    if source != OPUS or row["domain"] != "opus55_general_reasoning":
        return None
    if sample.startswith(OPUS + "/coding:"):
        programs = _PYTHON.findall(answer)
        if len(programs) == 1:
            try:
                ast.parse(programs[0])
            except SyntaxError:
                return None
            return "python"
    if not _english(answer, 3) or "=" not in answer or not re.search(r"\d", question):
        return None
    if re.search(
        r"(?i)\b(?:image|figure|diagram|enzyme|molecular|protein|cell|genome|genetic|assay)\b",
        question,
    ):
        return None
    if re.search(r"(?i)\b(?:missing|not provided|picture|attached)\b", answer):
        return None
    if sample.startswith(OPUS + "/math:") and _MATH.search(question):
        return "math"
    if sample.startswith(OPUS + "/science:") and _PHYSICS.search(question):
        return "physics"
    return None


def _sft_candidates(replay_filter):
    path = runtime.SFT_V3_DIR / "train_b_2k.jsonl"
    groups = defaultdict(list)
    with path.open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            if b"dolci-instruct-sft-opus5.5/" not in raw and b"mathlib433_cloze_" not in raw:
                continue
            start = stream.tell() - len(raw)
            if replay_filter.exclude_sft(path.name, start):
                continue
            row = json.loads(raw)
            topic = _classify(row)
            if topic is None:
                continue
            # This subset contains only a question and a completed response.
            if replay_filter.masked_turns(path.name, start):
                raise ValueError("Unexpected masked turn in a two-message SFT task")
            digest = sha256(raw).hexdigest()
            groups[topic].append((digest, line, start, len(raw)))
    return groups


def _sft_rows(tok, topic, candidates):
    path = runtime.SFT_V3_DIR / "train_b_2k.jsonl"
    modules = set()
    with path.open("rb") as stream:
        for digest, line, start, size in sorted(candidates):
            stream.seek(start)
            raw = stream.read(size)
            if sha256(raw).hexdigest() != digest:
                raise ValueError("Changed SFT row")
            row = json.loads(raw)
            messages = row["messages"]
            question = messages[0]["content"]
            if topic == "mathlib":
                module = re.search(r"in module `([^`]+)`", question)
                if not module or module[1] in modules:
                    continue
            ep = encode_assistant_only_episode(tok, messages, tools=row.get("tools"))
            lower = 50 if topic == "mathlib" else 95
            upper = 800 if topic == "physics" else 620
            if len(ep.input_ids) > MAX_INPUT or not lower <= sum(ep.target_mask) <= upper:
                continue
            if topic == "mathlib":
                modules.add(module[1])
            origin = dict(
                file=path.name,
                line=line,
                byte_start=start,
                byte_end=start + size,
                sha256=digest,
                domain=row["domain"],
                source_dataset=row["source_dataset"],
                sample_id=row["sample_id"],
                topic=topic,
                question_sha256=_identity(question),
            )
            yield _record(
                row["sample_id"], _BUDGET[topic][0], ep.input_ids, ep.target_mask, origin, tok
            )


def _cpt_rows(tok, replay_filter, topic):
    # Keep only complete, EOS-terminated documents in the original shard.
    # A shard's first document could begin in its predecessor, so skip it.
    shard = {"paper": 1, "formal": 1, "functional": 19}[topic]
    manifest = json.loads((runtime.CPT_DIR / "manifest.json").read_bytes())
    name = manifest["train_shards"][shard]["file"]
    tokens = np.memmap(runtime.CPT_DIR / name, mode="r", dtype="<u4")
    bounds = (np.flatnonzero(tokens == EOS) + 1).tolist()
    spans = [(a, b) for a, b in zip(bounds, bounds[1:]) if 300 <= b - a <= MAX_INPUT]
    # Deterministic ordering disperses neighboring source documents.
    spans.sort(key=lambda pair: sha256(canonical(pair)).digest())
    for start, end in spans:
        skip, take = replay_filter.cpt_span(shard, start)
        if skip or take < end - start:
            continue
        doc = tokens[start:end]
        if doc[:-1].max() >= EOS:
            continue
        text = tok.decode(doc[:-1].tolist(), skip_special_tokens=False)
        if topic == "paper":
            if (
                not text.startswith("% Title:")
                or not _english(text, 16)
                or re.search(
                    r"(?i)\\(?:input|include)\{|draft|omitted|under construction|warning:", text
                )
            ):
                continue
        elif topic == "formal":
            if not (
                text.startswith("-- Module:")
                and "theorem " in text
                and _english(text, 6)
                and not has_lean_sorry_or_admit(text)
            ):
                continue
        elif not (
            "module " in text
            and "::" in text
            and "--" in text
            and _english(text, 10)
            and re.search(
                r"(?i)\b(?:array|list|algorithm|sort|matrix|vector|graph|gradient|tree|map)\b",
                text,
            )
            and not re.search(
                r"(?i)\b(?:not working|todo|fixme|undefined|unfinished|music)\b", text
            )
        ):
            continue
        origin = dict(
            file=name,
            shard=shard,
            token_start=start,
            token_end=end,
            topic=topic,
            sha256=sha256(doc).hexdigest(),
            question_sha256=_identity(text),
        )
        yield _record(
            f"cpt:{name}:{start}",
            "cpt",
            doc.tolist(),
            [False] + [True] * (end - start - 1),
            origin,
            tok,
        )


def _math_rows(tok, directory):
    path = directory / "episodes.jsonl"
    episodes = path.read_bytes()
    if sha256(episodes).hexdigest() != MATH_EPISODES:
        raise ValueError("Expected the verified math-execution-v1 episodes")
    start = 0
    for line, raw in enumerate(episodes.splitlines(keepends=True), 1):
        row = json.loads(raw)
        ep = encode_assistant_only_episode(tok, row["messages"])
        if list(ep.input_ids) != row["input_ids"] or list(ep.target_mask) != row["target_mask"]:
            raise ValueError("Tool episode differs from the approved assistant loss mask")
        origin = dict(
            file=path.name,
            line=line,
            byte_start=start,
            byte_end=start + len(raw),
            sha256=sha256(raw).hexdigest(),
            topic="execution",
            evidence=row["row"],
            question_sha256=_identity(row["messages"][1]["content"]),
        )
        yield _record(row["task_id"], "math_tool", ep.input_ids, ep.target_mask, origin, tok)
        start += len(raw)


def _record(task_id, source, ids, mask, origin, tok):
    text = tok.decode(ids, skip_special_tokens=False)
    if (
        not 2 <= len(ids) == len(mask) <= MAX_INPUT
        or mask[0]
        or not any(mask)
        or has_explicit_cot_leak(text, ids)
        or _NOT_ENGLISH.search(text)
    ):
        raise ValueError(f"Invalid replay: {task_id}")
    if source != "cpt" and not audit_chatml_loss_mask(tok, ids, mask)["ok"]:
        raise ValueError(f"Invalid assistant mask: {task_id}")
    return dict(
        task_id=task_id, source=source, input_ids=list(ids), target_mask=list(mask), origin=origin
    )


def _select(tok, replay_filter, execution):
    groups = _sft_candidates(replay_filter)
    splits = {"train": list(_math_rows(tok, execution)), "eval": []}
    prompts = {row["origin"]["question_sha256"] for row in splits["train"]}
    for topic, (source, budget, eval_count) in _BUDGET.items():
        rows = (
            _cpt_rows(tok, replay_filter, topic)
            if source == "cpt"
            else _sft_rows(tok, topic, groups[topic])
        )
        targets = 0
        for row in rows:
            key = row["origin"]["question_sha256"]
            if key in prompts:
                continue
            prompts.add(key)
            if eval_count:
                splits["eval"].append(row)
                eval_count -= 1
            else:
                splits["train"].append(row)
                targets += sum(row["target_mask"])
                if targets >= budget:
                    break
        else:
            raise ValueError(f"Insufficient {topic} retention data: {targets}/{budget} targets")
    return splits


def _inventory(rows, data):
    totals = {}
    for row in rows:
        bucket = totals.setdefault(row["source"], dict(records=0, tokens=0, targets=0))
        bucket["records"] += 1
        bucket["tokens"] += len(row["input_ids"])
        bucket["targets"] += sum(row["target_mask"])
    return dict(sha256=sha256(data).hexdigest(), by_source=totals, records=len(rows))


def _release(splits, gf):
    rows = splits["train"] + splits["eval"]
    outputs = {
        tuple(t for t, active in zip(r["input_ids"], r["target_mask"], strict=True) if active)
        for r in rows
    }
    if (
        len(outputs) != len(rows)
        or len({r["task_id"] for r in rows}) != len(rows)
        or len({r["origin"]["question_sha256"] for r in rows}) != len(rows)
        or len({tuple(r["input_ids"]) for r in rows}) != len(rows)
    ):
        raise ValueError("Repeated replay question or episode")
    manifest = dict(
        schema=SCHEMA,
        language="en",
        math_episodes_sha256=MATH_EPISODES,
        general_replay_filter=dict(content_sha256=gf.content_sha256, inputs=gf.manifest["inputs"]),
    )
    files = {}
    for split, records in splits.items():
        data = b"".join(canonical(r) + b"\n" for r in records)
        files[f"{split}.jsonl"] = data
        manifest[split] = _inventory(records, data)
    if manifest["train"]["by_source"]["math_tool"] != dict(
        records=60, tokens=31840, targets=11099
    ):
        raise ValueError("Incorrect math tool inventory")
    files["manifest.json"] = canonical(manifest) + b"\n"
    return manifest, files


def read_replay(directory: Path, split: str) -> list[dict]:
    """Read one published split after checking the frozen manifest and split digest."""
    if split not in ("train", "eval"):
        raise ValueError(f"Invalid replay split: {split}")
    raw_manifest = (directory / "manifest.json").read_bytes()
    if sha256(raw_manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected skill replay manifest")
    manifest = json.loads(raw_manifest)
    content = (directory / f"{split}.jsonl").read_bytes()
    if sha256(content).hexdigest() != manifest[split]["sha256"]:
        raise ValueError(f"Invalid replay split content: {split}")
    return [json.loads(line) for line in content.splitlines()]


def publish(directory: Path, *, gf3: Path, execution: Path, verify=False):
    from tools.build_verified_rl_admission import _math_tokenizer

    if not verify and (directory.exists() or directory.is_symlink()):
        raise FileExistsError(directory)
    replay_filter = GeneralReplayFilter.load(
        gf3, sft_dir=runtime.SFT_V3_DIR, cpt_dir=runtime.CPT_DIR, tokenizer_dir=runtime.DONOR_DIR
    )
    if replay_filter.content_sha256 != GF3:
        raise ValueError("Expected the frozen pilot GF3 index")
    splits = _select(_math_tokenizer(), replay_filter, execution)
    manifest, files = _release(splits, replay_filter)
    if sha256(files["manifest.json"]).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Rebuilt manifest differs from the frozen replay pilot")
    if verify:
        for name, content in files.items():
            if (directory / name).read_bytes() != content:
                raise ValueError(f"Replay file differs: {name}")
        return manifest
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=".skill-replay-") as tmp:
        staging = Path(tmp)
        for name, data in files.items():
            (staging / name).write_bytes(data)
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(directory)
        staging.rename(directory)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--gf3", type=Path, default=runtime.DATA_ROOT / "rl-general-filter-20261227-v3"
    )
    parser.add_argument(
        "--execution", type=Path, default=runtime.DATA_ROOT / "datasets/math-execution-20261228-v1"
    )
    parser.add_argument("--verify", action="store_true")
    manifest = publish(**vars(parser.parse_args()))
    print(json.dumps({key: manifest[key] for key in ("train", "eval")}, sort_keys=True))


if __name__ == "__main__":
    main()

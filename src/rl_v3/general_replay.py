# SPDX-License-Identifier: Apache-2.0

"""Content-checked exclusions in the physical coordinates of the original replay streams."""

from __future__ import annotations

from bisect import bisect_right
from contextlib import ExitStack
import gzip
from hashlib import file_digest, sha256
from itertools import accumulate
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Callable, Iterable


BUCKETS = tuple(f"train_b_{size}.jsonl" for size in ("2k", "8k", "32k", "long"))
SCHEMA = "atsa-general-replay-filter-v2"
_INDEX = "exclusions.jsonl.gz"
_EOS = 248044
MAX_FAILURE_TOKENS = 256
_TOOL_RESULT_HEADER = re.compile(r"^\[(?:tool|id)=[^\]\n]+\]\r?\n")
_STATUS = re.compile(
    r"^(?:<returncode>-?[1-9]\d*</returncode>\s*<output>\s*|"
    r"(?:Exit code:? -?[1-9]\d*|\[exit code -?[1-9]\d*\])\r?\n)"
)
_TRACEBACK = re.compile(r"^(?:Traceback \(most recent call last\):|(?:SyntaxError|IndentationError|TabError|ToolError):\s)")


def failed_sft_turns(messages: list[dict]) -> list[int]:
    """Only an exception at the start of the corresponding tool receipt is evidence.

    A nonzero status alone can be intentional (e.g. diff or a negative test).
    Consecutive tool replies belong to the same assistant turn.
    """
    failures = []
    action = None
    for i, message in enumerate(messages):
        if message["role"] != "tool":
            action = i if message["role"] == "assistant" else None
            continue
        if action is None:
            continue
        reply = _TOOL_RESULT_HEADER.sub("", message["content"].strip()).lstrip()
        if _TRACEBACK.match(_STATUS.sub("", reply)):
            failures.append(action)
            action = None
    return failures


def canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _shards(cpt_dir: Path) -> list[dict]:
    manifest = json.loads((cpt_dir / "manifest.json").read_bytes())
    if manifest.get("eos_id") != _EOS or manifest.get("dtype", "uint32") != "uint32":
        raise ValueError("Expected Qwen uint32 CPT shards with EOS 248044")
    shards = manifest["train_shards"]
    if not shards or len({s["file"] for s in shards}) != len(shards):
        raise ValueError("Missing or duplicate CPT shards")
    for shard in shards:
        name, size = shard["file"], shard["tokens"]
        if Path(name).name != name or type(size) is not int or size <= 0:
            raise ValueError("Invalid CPT shard")
        if (cpt_dir / name).stat().st_size != size * 4:
            raise ValueError(f"CPT shard length mismatch: {name}")
    return shards


def replay_inputs(sft_dir: Path, cpt_dir: Path, tokenizer_dir: Path) -> dict:
    """Bind the filter to bytes, including the fast tokenizer's extra special tokens."""
    buckets = [name for name in BUCKETS if (sft_dir / name).is_file()]
    if not buckets:
        raise ValueError("Missing SFT replay buckets")
    tokenizer_files = ["tokenizer.json", "tokenizer_config.json"]
    for name in ("special_tokens_map.json", "added_tokens.json"):
        if (tokenizer_dir / name).is_file():
            tokenizer_files.append(name)
    files = {
        "sft": (sft_dir, ["manifest.json", *buckets]),
        "cpt": (cpt_dir, ["manifest.json", *(s["file"] for s in _shards(cpt_dir))]),
        "tokenizer": (tokenizer_dir, tokenizer_files),
    }
    return {
        key: {name: file_sha256(directory / name) for name in names}
        for key, (directory, names) in files.items()
    }


def create_index(
    path: Path,
    *,
    inputs: dict,
    rules: dict,
    references: dict,
    stats: dict,
    records: Iterable[dict],
    validate: Callable[[Path], None] | None = None,
) -> None:
    """Stream the evidence and publish a complete directory in a single rename."""
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as staging:
        directory = Path(staging)
        count = 0
        with (directory / _INDEX).open("wb") as f:
            with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as writer:
                for record in records:
                    writer.write(canonical(record) + b"\n")
                    count += 1
        manifest = {
            "schema": SCHEMA,
            "inputs": inputs,
            "rules": rules,
            "references": references,
            "stats": stats,
            "index": {"rows": count, "sha256": file_sha256(directory / _INDEX)},
        }
        manifest["content_sha256"] = sha256(canonical(manifest)).hexdigest()
        (directory / "manifest.json").write_bytes(canonical(manifest) + b"\n")
        if validate is not None:
            validate(directory)
        directory.rename(path)


def _check_cpt_record(record: dict, shards: list[dict], starts: list[int], handles: list) -> None:
    """Verify the source bytes and both document boundaries, including split shards."""
    lo, hi = record["start"], record["end"]
    first = bisect_right(starts, lo) - 1
    if record.get("file") != shards[first]["file"] or record.get("tokens") != hi - lo:
        raise ValueError("CPT exclusion does not match its source shard or length")
    if lo:
        idx = bisect_right(starts, lo - 1) - 1
        handles[idx].seek(4 * (lo - 1 - starts[idx]))
        if int.from_bytes(handles[idx].read(4), "little") != _EOS:
            raise ValueError("CPT exclusion starts inside a document")
    digest = sha256()
    for i in range(first, bisect_right(starts, hi - 1)):
        pos = max(starts[i], lo)
        handles[i].seek(4 * (pos - starts[i]))
        raw = handles[i].read(4 * (min(starts[i + 1], hi) - pos))
        digest.update(raw)
        tokens = memoryview(raw).cast("I")
        if hi <= starts[i + 1]:
            if tokens[-1] != _EOS:
                raise ValueError("CPT exclusion ends inside a document")
            tokens = tokens[:-1]
        if _EOS in tokens:
            raise ValueError("CPT exclusion must cover a single document")
    if record.get("sha256") != digest.hexdigest():
        raise ValueError("CPT exclusion checksum mismatch")


class GeneralReplayFilter:
    """Access by original byte offsets and shard cursors. Filtering consumes no RNG."""

    def __init__(self, content_sha256: str, buckets: list[str], lengths: list[int]) -> None:
        self.content_sha256 = content_sha256
        self.manifest: dict = {}
        self._verified_parent: str | None = None
        self._sft = {name: set() for name in buckets}
        self._masks: dict[tuple[str, int], tuple[int, ...]] = {}
        self._shards = list(accumulate(lengths, initial=0))
        self._bounds: list[int] = []

    @classmethod
    def load(
        cls, path: Path, *, sft_dir: Path, cpt_dir: Path, tokenizer_dir: Path
    ) -> GeneralReplayFilter:
        manifest = json.loads((path / "manifest.json").read_bytes())
        digest = manifest.pop("content_sha256", None)
        if manifest.get("schema") != SCHEMA or digest != sha256(canonical(manifest)).hexdigest():
            raise ValueError("Invalid general replay filter manifest or content_sha256")
        if manifest["index"]["sha256"] != file_sha256(path / _INDEX):
            raise ValueError("General replay exclusion index checksum mismatch")
        inputs = replay_inputs(sft_dir, cpt_dir, tokenizer_dir)
        if inputs != manifest["inputs"]:
            raise ValueError("General replay sources or tokenizer changed")
        buckets = [name for name in BUCKETS if name in inputs["sft"]]
        shards = _shards(cpt_dir)
        result = cls(digest, buckets, [s["tokens"] for s in shards])
        result.manifest = manifest
        excluded = 0
        excluded_bytes = dict.fromkeys(buckets, 0)
        masked_targets = 0
        count = 0
        with ExitStack() as stack:
            sft = {name: stack.enter_context((sft_dir / name).open("rb")) for name in buckets}
            cpt = [stack.enter_context((cpt_dir / s["file"]).open("rb")) for s in shards]
            lines = stack.enter_context(gzip.open(path / _INDEX, "rb"))
            for line in lines:
                record = json.loads(line)
                count += 1
                lo, hi = record["start"], record["end"]
                if (
                    type(lo) is not int
                    or type(hi) is not int
                    or not 0 <= lo < hi
                    or not isinstance(record.get("reasons"), list) or not record["reasons"]
                    or not all(isinstance(reason, str) and reason for reason in record["reasons"])
                ):
                    raise ValueError("Invalid general replay exclusion")
                if record["kind"] in ("sft", "sft_mask"):
                    name = record.get("file")
                    if name not in sft or lo in result._sft[name] or (name, lo) in result._masks:
                        raise ValueError("Invalid or repeated SFT exclusion")
                    f = sft[name]
                    f.seek(max(0, lo - 1))
                    if lo and f.read(1) != b"\n":
                        raise ValueError("SFT exclusion starts inside a JSONL row")
                    raw = f.readline()
                    if len(raw) != hi - lo or sha256(raw).hexdigest() != record.get("sha256"):
                        raise ValueError("SFT exclusion must cover one complete JSONL row")
                    if record["kind"] == "sft":
                        result._sft[name].add(lo)
                        excluded_bytes[name] += len(raw)
                        continue
                    messages = json.loads(raw)["messages"]
                    failed = failed_sft_turns(messages)
                    targets = record.get("masked_targets")
                    if (not failed or canonical(failed) != canonical(record.get("failed_turns"))
                            or type(targets) is not int or not 0 < targets <= MAX_FAILURE_TOKENS
                            or messages[-1]["role"] != "assistant" or messages[-1].get("loss") is False):
                        raise ValueError("SFT mask disagrees with the tool receipts or target budget")
                    result._masks[name, lo] = tuple(failed)
                    masked_targets += targets
                elif record["kind"] == "cpt":
                    if (result._bounds and lo < result._bounds[-1]) or hi > result._shards[-1]:
                        raise ValueError("Overlapping, out-of-order or oversized CPT exclusion")
                    _check_cpt_record(record, shards, result._shards, cpt)
                    result._bounds.extend((lo, hi))
                    excluded += hi - lo
                else:
                    raise ValueError("Unknown general replay exclusion kind")
        if type(manifest["index"]["rows"]) is not int or count != manifest["index"]["rows"] or excluded == result._shards[-1]:
            raise ValueError("Incomplete index or no CPT tokens left")
        if not any((sft_dir / name).stat().st_size > excluded_bytes[name] for name in BUCKETS[:2] if name in buckets):
            raise ValueError("No short SFT replay rows left")
        sft_stats = manifest["stats"]["sft"]["total"]
        cpt_stats = manifest["stats"]["cpt"]["total"]
        if (sft_stats.get("excluded", 0) != sum(map(len, result._sft.values()))
                or sft_stats.get("masked_rows", 0) != len(result._masks)
                or sft_stats.get("masked_targets", 0) != masked_targets
                or not 0 < sft_stats["kept_4096"] <= sft_stats["kept"]
                or cpt_stats.get("excluded", 0) != len(result._bounds) // 2
                or cpt_stats.get("removed_tokens", 0) != excluded
                or cpt_stats["kept_tokens"] != result._shards[-1] - excluded):
            raise ValueError("Inconsistent general replay filter totals")
        return result

    def verify_extension(self, previous: GeneralReplayFilter) -> None:
        """Permit old physical cursors only after validating the complete V6/R12 -> V7/R14 transition."""
        before, after = previous.manifest, self.manifest
        old, new = before["references"], after["references"]
        if (new.get("parent_content_sha256") != previous.content_sha256
                or previous.content_sha256 == self.content_sha256
                or new["sources"].keys() - old["sources"].keys() != {"v7", "r14"}
                or any(canonical(new["sources"].get(k)) != canonical(v) for k, v in old["sources"].items())
                or any(canonical(new[k]) != canonical(old[k]) for k in ("swe_instances", "validation"))
                or any(new["unique_texts"].get(k) != v for k, v in old["unique_texts"].items())
                or before["inputs"] != after["inputs"]):
            raise ValueError("general replay extension changed its parent, references or inputs")
        # The builder, index loader and project reader gained the extension path.
        # Bind their new hashes to the running code, and compare all other rules exactly.
        root = Path(__file__).resolve().parents[2]
        rules = dict(before["rules"])
        rules.update(builder_sha256=file_sha256(root / "tools/prepare_general_replay_filter.py"),
                     tool_failure_rules_sha256=file_sha256(Path(__file__)),
                     project_checks_sha256=file_sha256(root / "tools/prepare_targeted_replay.py"))
        if (canonical(rules) != canonical(after["rules"])
                or before["stats"]["sft"]["ids_and_masks_sha256"] != after["stats"]["sft"]["ids_and_masks_sha256"]):
            raise ValueError("general replay extension changed rules or SFT encoding")
        if any(not offsets <= self._sft[name] for name, offsets in previous._sft.items()):
            raise ValueError("general replay extension restored excluded SFT rows")
        for (name, start), turns in previous._masks.items():
            if not self.exclude_sft(name, start) and self.masked_turns(name, start) != turns:
                raise ValueError("general replay extension restored masked SFT targets")
        spans = set(zip(self._bounds[::2], self._bounds[1::2], strict=True))
        if not spans.issuperset(zip(previous._bounds[::2], previous._bounds[1::2], strict=True)):
            raise ValueError("general replay extension restored excluded CPT documents")
        self._verified_parent = previous.content_sha256

    def accepts_checkpoint(self, digest: str) -> bool:
        return digest == self.content_sha256 or (self._verified_parent is not None and digest == self._verified_parent)

    def exclude_sft(self, bucket: str, byte_offset: int) -> bool:
        return byte_offset in self._sft[bucket]

    def masked_turns(self, bucket: str, byte_offset: int) -> tuple[int, ...]:
        return self._masks.get((bucket, byte_offset), ())

    def cpt_span(self, shard_i: int, offset: int) -> tuple[int, int]:
        """Return (skip, take) within this shard. (0, 0) marks the end of a shard."""
        if not 0 <= shard_i < len(self._shards) - 1:
            raise ValueError("CPT shard index out of range")
        pos = self._shards[shard_i] + offset
        end = self._shards[shard_i + 1]
        if offset < 0 or pos > end:
            raise ValueError("CPT shard offset out of range")
        i = bisect_right(self._bounds, pos)
        if i < len(self._bounds):
            end = min(end, self._bounds[i])
        if i % 2:
            return end - pos, 0
        return 0, end - pos

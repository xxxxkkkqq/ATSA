# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Download a finite list of pinned prepared shards without loading remote code."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import TypedDict
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/language-corpus"
FLOOR = 60 * 1024**3

IDENTITY_FIELDS = ("repo", "revision", "filename", "bytes", "sha256")
REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
REVISION = re.compile(r"[0-9a-fA-F]{40}")
DIGEST = re.compile(r"[0-9a-fA-F]{64}")
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")


class DownloadItem(TypedDict):
    source_id: str
    repo: str
    revision: str
    filename: str
    bytes: int
    sha256: str


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    sync_dir(path.parent)


def source_component(value):
    """Reject plan identifiers that are not one literal directory component."""
    if not isinstance(value, str) or value in ("", ".", ".."):
        raise ValueError("invalid source identifier: " + repr(value))
    if any(character in value for character in ("/", "\\", "\0")):
        raise ValueError("invalid source identifier: " + repr(value))
    return value


def source_filename(value):
    """Reject filenames that are absolute, escaping or non-POSIX relative paths."""
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise ValueError("invalid source filename: " + repr(value))
    if any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError("invalid source filename: " + repr(value))
    return value


def validated(item: object) -> DownloadItem:
    """Return the finite pinned identity of one plan record or reject it."""
    if not isinstance(item, dict):
        raise ValueError("download plan entry must be a record")
    missing = [key for key in ("source_id", *IDENTITY_FIELDS) if key not in item]
    if missing:
        raise ValueError("download plan entry missing fields: " + ", ".join(missing))
    repository = item["repo"]
    if not isinstance(repository, str) or REPOSITORY.fullmatch(repository) is None:
        raise ValueError("invalid source repository: " + repr(repository))
    revision = item["revision"]
    if not isinstance(revision, str) or REVISION.fullmatch(revision) is None:
        raise ValueError("invalid pinned revision: " + repr(revision))
    size = item["bytes"]
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError("invalid source byte length: " + repr(size))
    digest = item["sha256"]
    if not isinstance(digest, str) or DIGEST.fullmatch(digest) is None:
        raise ValueError("invalid source SHA256: " + repr(digest))
    return {
        "source_id": source_component(item["source_id"]),
        "repo": repository,
        "revision": revision,
        "filename": source_filename(item["filename"]),
        "bytes": size,
        "sha256": digest,
    }


def artifact_paths(directory, filename):
    destination = directory / Path(filename).name
    receipt = destination.with_suffix(destination.suffix + ".receipt.json")
    part = destination.with_suffix(destination.suffix + ".part")
    partial_identity = part.with_suffix(part.suffix + ".json")
    return (
        destination,
        receipt,
        part,
        partial_identity,
        receipt.with_name(receipt.name + ".tmp"),
        partial_identity.with_name(partial_identity.name + ".tmp"),
    )


def validate_plan(plan: object) -> list[DownloadItem]:
    """Validate every entry and destination before any transfer or directory write."""
    if not isinstance(plan, list):
        raise ValueError("download plan must be a list of records")
    items = [validated(item) for item in plan]
    claimed = set()
    for item in items:
        paths = artifact_paths(DATA / "sources" / item["source_id"], item["filename"])
        if claimed.intersection(paths):
            raise ValueError("duplicate download destination: " + str(paths[0]))
        claimed.update(paths)
    return items


def existing_json(path, label):
    """Read owned JSON metadata without following a symlink; keep the cause."""
    if path.is_symlink():
        raise RuntimeError("symlinked " + label + " is not allowed: " + str(path))
    if not path.is_file():
        raise RuntimeError("unrecognized " + label + ": " + str(path))
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError("unreadable " + label + ": " + str(path)) from error


def receipt_identity(path):
    receipt = existing_json(path, "source receipt")
    if not isinstance(receipt, dict) or not isinstance(receipt.get("identity"), dict):
        raise RuntimeError("unrecognized source receipt: " + str(path))
    return receipt["identity"]


def partial_identity(path):
    identity = existing_json(path, "download partial identity")
    if not isinstance(identity, dict):
        raise RuntimeError("unrecognized download partial identity: " + str(path))
    return identity


def checked_directory(path):
    path = Path(path)
    if path == DATA or not path.is_relative_to(DATA):
        raise RuntimeError("corpus path outside the corpus root: " + str(path))
    chain = []
    for current in (*reversed(path.parents), path):
        if current.is_symlink():
            label = "corpus root" if current == DATA else "corpus directory"
            raise RuntimeError("symlinked " + label + " is not allowed: " + str(current))
        if current.exists() and not current.is_dir():
            raise RuntimeError("corpus component is not a directory: " + str(current))
        if current.is_relative_to(DATA):
            chain.append(current)
    return chain


def create_directories(chain):
    """Create the validated chain in order; nothing here can escape the corpus root."""
    for path in chain:
        if not path.exists():
            path.mkdir()


def require_resume_range(header, offset, size):
    """Require an exact open-ended continuation of the declared pinned size."""
    match = CONTENT_RANGE.fullmatch(header.strip()) if isinstance(header, str) else None
    if match is None:
        raise RuntimeError("server returned malformed resume Content-Range: " + repr(header))
    start, end, total = (int(value) for value in match.groups())
    if (start, total, end) != (offset, size, size - 1):
        raise RuntimeError("server did not honor exact resume range: " + header)


def inspect_existing(paths, identity):
    destination, receipt, part, partial_metadata, receipt_tmp, partial_tmp = paths
    for path, label in (
        (destination, "source destination"),
        (receipt, "source receipt"),
        (part, "download partial"),
        (partial_metadata, "download partial identity"),
        (receipt_tmp, "source receipt temporary"),
        (partial_tmp, "download partial identity temporary"),
    ):
        if path.is_symlink():
            raise RuntimeError("symlinked " + label + " is not allowed: " + str(path))
    recognized = receipt.exists()
    if recognized and receipt_identity(receipt) != identity:
        raise RuntimeError("unrecognized source receipt; will not overwrite " + str(destination))
    if part.exists() and not part.is_file():
        raise RuntimeError("unrecognized download partial: " + str(part))
    if part.exists() and not partial_metadata.exists():
        raise RuntimeError("unrecognized download partial")
    if partial_metadata.exists() and partial_identity(partial_metadata) != identity:
        raise RuntimeError("unrecognized download partial identity")
    if partial_tmp.exists() and partial_identity(partial_tmp) != identity:
        raise RuntimeError("unrecognized download partial identity temporary")
    if receipt_tmp.exists() and receipt_identity(receipt_tmp) != identity:
        raise RuntimeError("unrecognized source receipt temporary")
    if destination.exists():
        if not recognized or not destination.is_file():
            raise RuntimeError(
                "unrecognized existing source; will not overwrite " + str(destination)
            )
        if destination.stat().st_size != identity["bytes"]:
            raise RuntimeError("existing committed source size mismatch")
        print(json.dumps({"source": str(destination), "status": "already_present"}), flush=True)
        return True
    return False


def download(item: DownloadItem) -> None:
    item = validated(item)
    chain = checked_directory(DATA / "sources" / item["source_id"])
    paths = artifact_paths(chain[-1], item["filename"])
    destination, receipt, part, part_identity, _, _ = paths
    identity = {key: item[key] for key in IDENTITY_FIELDS}
    if inspect_existing(paths, identity):
        return
    create_directories(chain)
    atomic_json(part_identity, identity)
    offset = part.stat().st_size if part.exists() else 0
    if offset > item["bytes"]:
        raise RuntimeError("download partial exceeds upstream size")
    disk = os.statvfs(DATA)
    if disk.f_bavail * disk.f_frsize - (item["bytes"] - offset) < FLOOR + 1024**3:
        raise RuntimeError("selected source would cross disk floor plus 1 GiB write margin")
    url = (
        "https://hf-mirror.com/datasets/"
        + item["repo"]
        + "/resolve/"
        + item["revision"]
        + "/"
        + item["filename"]
    )
    started = time.monotonic()
    if offset < item["bytes"]:
        headers = {
            "User-Agent": "Turing-Language-Lab-corpus-preparation/1.0",
            "Accept-Encoding": "identity",
        }
        if offset:
            headers["Range"] = "bytes=" + str(offset) + "-"
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=45
        ) as response:
            if offset:
                if response.status != 206:
                    raise RuntimeError("server did not honor exact resume range")
                require_resume_range(response.headers.get("Content-Range"), offset, item["bytes"])
            elif response.status != 200:
                raise RuntimeError("unexpected download response")
            with part.open("ab") as stream:
                since_sync = 0
                while True:
                    block = response.read(1024**2)
                    if not block:
                        break
                    if stream.tell() + len(block) > item["bytes"]:
                        raise RuntimeError("upstream byte length exceeded")
                    stream.write(block)
                    since_sync += len(block)
                    if since_sync >= 64 * 1024**2:
                        stream.flush()
                        os.fdatasync(stream.fileno())
                        os.posix_fadvise(stream.fileno(), 0, stream.tell(), os.POSIX_FADV_DONTNEED)
                        since_sync = 0
                stream.flush()
                os.fsync(stream.fileno())
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    if part.stat().st_size != item["bytes"]:
        raise RuntimeError("incomplete download; exact partial retained for resume")
    import pyarrow.parquet as pq

    source = pq.ParquetFile(part)
    metadata = {
        "records": source.metadata.num_rows,
        "row_groups": source.metadata.num_row_groups,
        "schema": str(source.schema_arrow),
    }
    source.close()
    atomic_json(
        receipt,
        {
            "identity": identity,
            "url": url,
            "path": str(destination),
            "downloaded_at": datetime.now().astimezone().isoformat(),
            "seconds": time.monotonic() - started,
            "resumed_at_bytes": offset,
            "sha256_verified_once": True,
            **metadata,
        },
    )
    os.rename(part, destination)
    sync_dir(destination.parent)
    part_identity.unlink()
    print(
        json.dumps({"source": str(destination), "status": "downloaded", **metadata}),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("plan")
    parser.add_argument("--source", action="append")
    args = parser.parse_args()
    if os.environ.get("HF_ENDPOINT") != "https://hf-mirror.com":
        raise RuntimeError("required HF mirror endpoint missing")
    plan = validate_plan(json.loads(Path(args.plan).read_text()))
    for item in plan:
        if not args.source or item["source_id"] in args.source:
            download(item)


if __name__ == "__main__":
    main()

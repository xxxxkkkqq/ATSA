# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Acquire the pinned Omni-Modal candidate sources under /data/turing-language-lab/omni-modal."""

from __future__ import annotations

import argparse
from datetime import datetime
import http.client
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import download_corpus, resource_guard  # noqa: E402

OMNI_BASE = Path("/data/turing-language-lab/omni-modal")
DEFAULT_PLAN = OMNI_BASE / "source-plan.json"


def _inspect_non_parquet(path: Path) -> dict[str, object]:
    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".jsonl"):
        with path.open("rb") as stream:
            records = sum(1 for _ in stream)
        return {"format": "jsonl", "records": records}
    if suffix.endswith(".json"):
        return {"format": "json"}
    if suffix.endswith(".zip"):
        return {"format": "zip"}
    if suffix.endswith(".tar.gz") or suffix.endswith(".tgz"):
        return {"format": "tar.gz"}
    return {"format": suffix.lstrip(".") or "binary"}


def download_item(item: download_corpus.DownloadItem, base_dir: Path) -> None:
    if item["filename"].endswith(".parquet"):
        download_corpus.DATA = base_dir
        download_corpus.download(item)
        return

    item = download_corpus.validated(item)
    download_corpus.DATA = base_dir
    chain = download_corpus.checked_directory(base_dir / "sources" / item["source_id"])
    paths = download_corpus.artifact_paths(chain[-1], item["filename"])
    destination, receipt, part, part_identity, _, _ = paths
    identity = {key: item[key] for key in download_corpus.IDENTITY_FIELDS}
    if download_corpus.inspect_existing(paths, identity):
        return
    download_corpus.create_directories(chain)
    download_corpus.atomic_json(part_identity, identity)
    offset = part.stat().st_size if part.exists() else 0
    if offset > item["bytes"]:
        raise RuntimeError("download partial exceeds upstream size")
    disk = os.statvfs(base_dir)
    if disk.f_bavail * disk.f_frsize - (item["bytes"] - offset) < download_corpus.FLOOR + 1024**3:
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
            "User-Agent": "Turing-Language-Lab-omni-acquisition/1.0",
            "Accept-Encoding": "identity",
        }
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=60
        ) as response:
            if offset:
                if response.status != 206:
                    raise RuntimeError("server did not honor exact resume range")
                download_corpus.require_resume_range(
                    response.headers.get("Content-Range"), offset, item["bytes"]
                )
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
    metadata = _inspect_non_parquet(part)
    download_corpus.atomic_json(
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
    download_corpus.sync_dir(destination.parent)
    part_identity.unlink()
    print(
        json.dumps({"source": str(destination), "status": "downloaded", **metadata}),
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--plan-sha256", default=None)
    parser.add_argument("--base-dir", type=Path, default=OMNI_BASE)
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--unit")
    parser.add_argument("--maximum", type=int)
    args = parser.parse_args(argv)

    if (args.unit is None) != (args.maximum is None):
        parser.error("--unit and --maximum must be provided together")
    if args.unit is not None:
        resource_guard.verify_membership(args.unit, args.maximum)

    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    raw = args.plan.read_bytes()

    download_corpus.DATA = args.base_dir
    plan = download_corpus.validate_plan(json.loads(raw))
    selected = [item for item in plan if not args.source or item["source_id"] in args.source]
    if not selected:
        raise ValueError("no matching sources in Omni source plan")

    for index, item in enumerate(selected):
        for attempt in range(12):
            try:
                download_item(item, args.base_dir)
                break
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == 11:
                    raise
                retry_after = error.headers.get("Retry-After") if error.headers else None
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else min(120.0, 5.0 * (2**attempt))
                )
                print(
                    json.dumps(
                        {
                            "source_id": item["source_id"],
                            "filename": item["filename"],
                            "retry": attempt + 1,
                            "http_status": error.code,
                            "sleep_seconds": delay,
                        }
                    ),
                    flush=True,
                )
                time.sleep(delay)
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionResetError,
                http.client.IncompleteRead,
                RuntimeError,
                OSError,
            ) as error:
                if attempt == 11:
                    raise
                delay = min(120.0, 5.0 * (2**attempt))
                print(
                    json.dumps(
                        {
                            "source_id": item["source_id"],
                            "filename": item["filename"],
                            "retry": attempt + 1,
                            "error": type(error).__name__,
                            "sleep_seconds": delay,
                        }
                    ),
                    flush=True,
                )
                time.sleep(delay)
        if index + 1 < len(selected):
            time.sleep(0.5)

    print(
        json.dumps(
            {
                "complete_shards": len(selected),
                "bytes": sum(item["bytes"] for item in selected),
                "plan_sha256": args.plan_sha256,
                "scope": "omni-modal candidate sources only",
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

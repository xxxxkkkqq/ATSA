"""Build the Phase 4B offline SQLite FTS5 BM25 theorem & API documentation index.

Sources (zero benchmark answer leakage):
  1. Python 3.12 standard library & scientific modules (`math`, `cmath`, `fractions`,
     `decimal`, `itertools`, `functools`, `collections`, `heapq`, `bisect`, `statistics`,
     `re`, `pathlib`, `sympy`, `numpy`) extracted via `inspect`.
  2. High-score (`score >= 4.4`) expository mathematical theorem, definition, lemma, and
     algorithmic reference passages from `cpt-finemath-4plus` (strictly excluding homework
     answers, `\\boxed{}`, and multiple-choice options).
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Iterator

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_SOURCES_DIR = Path("/data/turing-language-lab/omni-modal/sources")
DEFAULT_OUTPUT_DIR = Path("/data/turing-language-lab/omni-modal/prepared-v3/phase-4b-knowledge")

_DOC_MODULES: tuple[str, ...] = (
    "math",
    "cmath",
    "fractions",
    "decimal",
    "itertools",
    "functools",
    "collections",
    "heapq",
    "bisect",
    "statistics",
    "re",
    "pathlib",
    "sympy",
    "numpy",
)

_EXPOSITORY_MATH_RE = re.compile(
    r"\b(?:theorem|lemma|corollary|proposition|definition|formula|identity|algorithm|recurrence|congruence)\b",
    re.IGNORECASE,
)
_ANSWER_LEAK_RE = re.compile(
    r"(?:\\boxed\s*\{|final\s+answer\s+is|correct\s+option\s+is|\banswer\s*:\s*[A-E]\b)",
    re.IGNORECASE,
)


def iter_python_api_docs() -> Iterator[tuple[str, str, str]]:
    """Yield `(domain, title, body)` entries for Python & scientific library callables."""
    for mod_name in _DOC_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        mod_doc = inspect.getdoc(mod) or ""
        if len(mod_doc) >= 40:
            yield ("python_stdlib", f"{mod_name} (module overview)", mod_doc[:2400])

        seen_names: set[str] = set()
        for attr_name in sorted(dir(mod)):
            if attr_name.startswith("_") or attr_name in seen_names:
                continue
            seen_names.add(attr_name)
            try:
                obj = getattr(mod, attr_name)
            except Exception:
                continue
            if not (callable(obj) or inspect.isclass(obj)):
                continue
            doc = inspect.getdoc(obj)
            if not doc or len(doc) < 32:
                continue
            try:
                sig = str(inspect.signature(obj))
            except (ValueError, TypeError):
                sig = "(...)"
            title = f"{mod_name}.{attr_name}{sig}"
            body = f"{title}\n\n{doc[:2000]}"
            yield ("python_api", f"{mod_name}.{attr_name}", body)
            if len(seen_names) >= 350:
                break


def iter_finemath_expository_docs(
    sources_dir: Path,
    *,
    max_docs: int = 12000,
    min_score: float = 4.4,
) -> Iterator[tuple[str, str, str]]:
    """Yield clean theorem/definition reference passages from `cpt-finemath-4plus`."""
    fm_dir = sources_dir / "cpt-finemath-4plus"
    if not fm_dir.is_dir():
        return
    emitted = 0
    seen_titles: set[str] = set()
    for pf_path in sorted(fm_dir.glob("*.parquet")):
        with pq.ParquetFile(pf_path, pre_buffer=False) as pf:
            cols = [c for c in ("text", "score") if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=512, columns=cols, use_threads=False):
                for row in batch.to_pylist():
                    score = float(row.get("score") or 0.0)
                    if score < min_score:
                        continue
                    text = str(row.get("text") or "").strip()
                    if len(text) < 200 or _ANSWER_LEAK_RE.search(text):
                        continue
                    if not _EXPOSITORY_MATH_RE.search(text):
                        continue
                    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                    if not lines:
                        continue
                    raw_title = re.sub(r"^#+\s*", "", lines[0])[:120].strip()
                    if len(raw_title) < 6 or raw_title.lower() in seen_titles:
                        continue
                    seen_titles.add(raw_title.lower())
                    snippet = "\n".join(lines[:28])[:2400]
                    yield ("math_reference", raw_title, snippet)
                    emitted += 1
                    if emitted >= max_docs:
                        pa.default_memory_pool().release_unused()
                        return
                pa.default_memory_pool().release_unused()


def build_knowledge_base(
    *,
    sources_dir: Path = DEFAULT_SOURCES_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    max_math_docs: int = 12000,
) -> dict[str, object]:
    t0 = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / "knowledge_fts5.sqlite"
    tmp_path = output_dir / "knowledge_fts5.sqlite.tmp"
    if tmp_path.exists():
        tmp_path.unlink()

    con = sqlite3.connect(tmp_path)
    try:
        con.execute("PRAGMA synchronous=OFF")
        con.execute("PRAGMA journal_mode=MEMORY")
        con.execute(
            "CREATE VIRTUAL TABLE docs_fts USING fts5("
            "domain, title, body, tokenize='porter unicode61'"
            ")"
        )
        counts: dict[str, int] = {}
        batch_rows: list[tuple[str, str, str]] = []

        for domain, title, body in iter_python_api_docs():
            batch_rows.append((domain, title, body))
            counts[domain] = counts.get(domain, 0) + 1
            if len(batch_rows) >= 500:
                con.executemany("INSERT INTO docs_fts VALUES (?, ?, ?)", batch_rows)
                batch_rows.clear()

        for domain, title, body in iter_finemath_expository_docs(
            sources_dir, max_docs=max_math_docs
        ):
            batch_rows.append((domain, title, body))
            counts[domain] = counts.get(domain, 0) + 1
            if len(batch_rows) >= 500:
                con.executemany("INSERT INTO docs_fts VALUES (?, ?, ?)", batch_rows)
                batch_rows.clear()

        if batch_rows:
            con.executemany("INSERT INTO docs_fts VALUES (?, ?, ?)", batch_rows)
            batch_rows.clear()

        con.execute("INSERT INTO docs_fts(docs_fts) VALUES('optimize')")
        con.commit()
    finally:
        con.close()

    tmp_path.replace(db_path)
    elapsed = time.monotonic() - t0
    manifest = {
        "schema": "omni-phase4b-knowledge-fts5-v1",
        "db_file": str(db_path),
        "total_documents": sum(counts.values()),
        "by_domain": counts,
        "build_seconds": round(elapsed, 3),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-dir", type=Path, default=DEFAULT_SOURCES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-math-docs", type=int, default=12000)
    args = parser.parse_args(argv)
    build_knowledge_base(
        sources_dir=args.sources_dir,
        output_dir=args.output_dir,
        max_math_docs=args.max_math_docs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

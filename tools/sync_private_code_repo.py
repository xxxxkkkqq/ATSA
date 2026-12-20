# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Export and optionally push a clean code-only snapshot to the ATSA GitHub repository.

Deliberately excludes all Markdown/LaTeX documentation (`PROGRESS.md`, `README.md`,
`AGENTS.md`, `docs/**`, `paper/**`), internal checkpoint manifests (`models/parent-manifest.json`),
`legacy-archive/`, `.agents/`, `.claude/`, `.scratch/`, and model binaries so that GitHub
contains strictly source code, stage trainers, tests, donor config metadata, and licenses.
Also enforces a privacy & zero-secret gate before committing or pushing.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REMOTE = os.environ.get("ATSA_GITHUB_REMOTE", "https://github.com/xxxxkkkqq/ATSA.git")
DEFAULT_AUTHOR_NAME = os.environ.get("ATSA_GIT_AUTHOR_NAME", "xxxxkkkqq")
DEFAULT_AUTHOR_EMAIL = os.environ.get(
    "ATSA_GIT_AUTHOR_EMAIL", "195301948+xxxxkkkqq@users.noreply.github.com"
)

ROOT_FILES = (
    ".gitignore",
    "pyproject.toml",
    "LICENSE",
    "NOTICE",
)

CODE_PACKAGES = (
    "src",
    "stages",
    "tools",
    "tests",
)

DONOR_META_FILES = (
    "LICENSE",
    "config.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
)

FORBIDDEN_SUFFIXES = frozenset(
    {
        ".md",
        ".tex",
        ".pdf",
        ".aux",
        ".bbl",
        ".blg",
        ".log",
        ".out",
        ".bib",
        ".sty",
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".onnx",
        ".sqlite",
        ".db",
    }
)

FORBIDDEN_TOP_LEVEL = frozenset(
    {
        "docs",
        "paper",
        "ara",
        "legacy-archive",
        ".scratch",
        ".agents",
        ".claude",
        ".codex",
        ".aws",
        "README.md",
        "PROGRESS.md",
        "AGENTS.md",
    }
)

FORBIDDEN_REL_PATHS = frozenset({"models/parent-manifest.json", "skills-lock.json"})

_PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("home_path", re.compile(r"/home/[A-Za-z0-9_.-]+")),
    ("token", re.compile(r"(?:ghp_|gho_|github_pat_|hf_[A-Za-z0-9]{12}|sk-[A-Za-z0-9]{16})")),
    ("private_email", re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|qq|163|outlook|hotmail|icloud|localhost)\b")),
)


def _scan_snapshot_privacy(dest: Path) -> list[str]:
    """Fail closed if any exported code file leaks local home paths, tokens, or personal emails."""
    findings: list[str] = []
    for path in sorted(dest.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(dest).as_posix()
        if rel == "tools/sync_private_code_repo.py":
            continue
        if path.suffix.lower() not in {".py", ".toml", ".json", ".txt", ""}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, pat in _PRIVACY_PATTERNS:
            for lineno, line in enumerate(text.splitlines(), start=1):
                if pat.search(line):
                    findings.append(f"[{label}] {rel}:{lineno}")
    return findings


def build_code_snapshot(dest: Path, root: Path = ROOT) -> list[str]:
    """Populate `dest` with Python source, stage entrypoints, tests, licenses, and minimal donor config."""
    copied: list[str] = []
    for rel in ROOT_FILES:
        src = root / rel
        if src.is_file():
            shutil.copy2(src, dest / rel)
            copied.append(rel)

    for sub in CODE_PACKAGES:
        src_root = root / sub
        if not src_root.is_dir():
            continue
        for py in sorted(src_root.rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            rel = py.relative_to(root)
            out_path = dest / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(py, out_path)
            copied.append(rel.as_posix())

    for lic in ("FLA_LICENSE", "TORCHAO_LICENSE"):
        src_lic = root / "src" / lic
        if src_lic.is_file():
            (dest / "src").mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_lic, dest / "src" / lic)
            copied.append(f"src/{lic}")

    donor_src = root / "models" / "qwen3.5-0.8b-base"
    if donor_src.is_dir():
        donor_out = dest / "models" / "qwen3.5-0.8b-base"
        donor_out.mkdir(parents=True, exist_ok=True)
        for meta in DONOR_META_FILES:
            src_meta = donor_src / meta
            if src_meta.is_file():
                shutil.copy2(src_meta, donor_out / meta)
                copied.append(f"models/qwen3.5-0.8b-base/{meta}")

    forbidden = [
        p.relative_to(dest).as_posix()
        for p in dest.rglob("*")
        if p.is_file()
        and (
            p.suffix.lower() in FORBIDDEN_SUFFIXES
            or p.relative_to(dest).parts[0] in FORBIDDEN_TOP_LEVEL
            or p.relative_to(dest).as_posix() in FORBIDDEN_REL_PATHS
        )
    ]
    if forbidden:
        raise RuntimeError(f"forbidden documentation or weight files in snapshot: {forbidden}")

    privacy_hits = _scan_snapshot_privacy(dest)
    if privacy_hits:
        raise RuntimeError(f"privacy audit failed on snapshot: {privacy_hits[:10]}")

    return sorted(copied)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", default=DEFAULT_REMOTE, help="GitHub remote URL.")
    parser.add_argument("--branch", default="main", help="Target branch name.")
    parser.add_argument(
        "--author-name",
        default=DEFAULT_AUTHOR_NAME,
        help="Sanitized git author/committer name for the snapshot.",
    )
    parser.add_argument(
        "--author-email",
        default=DEFAULT_AUTHOR_EMAIL,
        help="Sanitized git author/committer email (GitHub noreply recommended).",
    )
    parser.add_argument(
        "--message",
        default="chore: sync clean code-only ATSA snapshot",
        help="Commit message for the code-only snapshot.",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Optional destination directory to materialize the code-only snapshot without pushing.",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Clone existing branch history, apply clean tree, commit, and push.",
    )
    parser.add_argument(
        "--rewrite-history",
        action="store_true",
        help="Force-push a single orphan root commit on --branch (purges all historical blobs on that branch).",
    )
    args = parser.parse_args(argv)

    if args.export_dir is not None and not args.push:
        out_dir = args.export_dir
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        files = build_code_snapshot(out_dir)
        print(f"Exported {len(files)} code-only files to {out_dir} (zero docs/papers/weights/privacy hits).")
        return 0

    with tempfile.TemporaryDirectory(prefix="atsa_code_sync_") as tmp:
        work = Path(tmp) / "repo"
        if args.push and args.rewrite_history:
            work.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "init", "-b", args.branch], cwd=work, check=True)
            subprocess.run(["git", "remote", "add", "origin", args.remote], cwd=work, check=True)
        elif args.push:
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--no-tags",
                    "--branch",
                    args.branch,
                    "--single-branch",
                    args.remote,
                    str(work),
                ],
                check=True,
            )
            for child in list(work.iterdir()):
                if child.name == ".git":
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        else:
            work.mkdir(parents=True, exist_ok=True)

        files = build_code_snapshot(work)
        print(f"Prepared {len(files)} code-only files (zero docs/papers/weights/privacy hits).")
        if not args.push:
            return 0

        subprocess.run(["git", "config", "user.name", args.author_name], cwd=work, check=True)
        subprocess.run(["git", "config", "user.email", args.author_email], cwd=work, check=True)
        subprocess.run(["git", "add", "-A"], cwd=work, check=True)
        diff = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=work,
            capture_output=True,
            text=True,
            check=True,
        )
        if not diff.stdout.strip():
            print("Remote repository is already up to date.")
            return 0
        subprocess.run(["git", "commit", "-m", args.message], cwd=work, check=True)
        push_cmd = ["git", "push"]
        if args.rewrite_history:
            push_cmd.append("--force")
        push_cmd.extend(["origin", f"HEAD:{args.branch}"])
        subprocess.run(push_cmd, cwd=work, check=True)
        print(f"Pushed updated code-only snapshot to {args.remote} ({args.branch}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

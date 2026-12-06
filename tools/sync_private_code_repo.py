"""Export and optionally push a clean code-only snapshot to the private GitHub archive.

Deliberately excludes all Markdown/LaTeX documentation (`PROGRESS.md`, `README.md`,
`AGENTS.md`, `docs/**`), `legacy-archive/`, `.scratch/`, and model binaries so that
private GitHub history contains strictly source code, tests, JSON schemas, and licenses.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REMOTE = "https://github.com/xxxxkkkqq/Turing-Language-Lab.git"

ROOT_FILES = (
    ".gitignore",
    "pyproject.toml",
    "LICENSE",
    "NOTICE",
)

DONOR_META_FILES = (
    "LICENSE",
    "config.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
)


def build_code_snapshot(dest: Path) -> list[str]:
    """Populate `dest` with code, tests, licenses, and minimal JSON metadata."""
    copied: list[str] = []
    for rel in ROOT_FILES:
        src = ROOT / rel
        if src.is_file():
            shutil.copy2(src, dest / rel)
            copied.append(rel)

    for sub in ("src", "tools", "tests"):
        out_sub = dest / sub
        out_sub.mkdir(parents=True, exist_ok=True)
        for py in sorted((ROOT / sub).glob("*.py")):
            shutil.copy2(py, out_sub / py.name)
            copied.append(f"{sub}/{py.name}")

    for lic in ("FLA_LICENSE", "TORCHAO_LICENSE"):
        src_lic = ROOT / "src" / lic
        if src_lic.is_file():
            shutil.copy2(src_lic, dest / "src" / lic)
            copied.append(f"src/{lic}")

    manifest_src = ROOT / "models" / "parent-manifest.json"
    if manifest_src.is_file():
        (dest / "models").mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_src, dest / "models" / "parent-manifest.json")
        copied.append("models/parent-manifest.json")

    donor_out = dest / "models" / "qwen3.5-0.8b-base"
    donor_out.mkdir(parents=True, exist_ok=True)
    for meta in DONOR_META_FILES:
        src_meta = ROOT / "models" / "qwen3.5-0.8b-base" / meta
        if src_meta.is_file():
            shutil.copy2(src_meta, donor_out / meta)
            copied.append(f"models/qwen3.5-0.8b-base/{meta}")

    forbidden = [
        str(p.relative_to(dest))
        for p in dest.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".md", ".tex", ".pdf", ".safetensors", ".bin", ".pt", ".sqlite"}
    ]
    if forbidden:
        raise RuntimeError(f"forbidden documentation or weight files in snapshot: {forbidden}")
    return sorted(copied)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", default=DEFAULT_REMOTE, help="Private GitHub remote URL.")
    parser.add_argument("--branch", default="main", help="Target branch name.")
    parser.add_argument(
        "--message",
        default="chore: sync code-only snapshot",
        help="Commit message for the code-only snapshot.",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Clone existing private branch history, apply clean tree, commit, and push.",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="tll_code_sync_") as tmp:
        work = Path(tmp) / "repo"
        if args.push:
            subprocess.run(
                ["git", "clone", "--branch", args.branch, "--single-branch", args.remote, str(work)],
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
        print(f"Prepared {len(files)} code-only files (zero .md/.tex/weights).")
        if not args.push:
            return

        subprocess.run(["git", "config", "user.name", "Keqin Xie"], cwd=work, check=True)
        subprocess.run(["git", "config", "user.email", "xkq@localhost"], cwd=work, check=True)
        subprocess.run(["git", "add", "-A"], cwd=work, check=True)
        diff = subprocess.run(["git", "status", "--porcelain"], cwd=work, capture_output=True, text=True, check=True)
        if not diff.stdout.strip():
            print("Private repository is already up to date.")
            return
        subprocess.run(["git", "commit", "-m", args.message], cwd=work, check=True)
        subprocess.run(["git", "push", "origin", f"HEAD:{args.branch}"], cwd=work, check=True)
        print(f"Pushed updated code-only snapshot to {args.remote} ({args.branch}).")


if __name__ == "__main__":
    main()

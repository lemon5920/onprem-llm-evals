"""The corpus list (`corpora.toml`) and fetching each corpus at its pinned commit.

A corpus is a set of files in one git repository at one commit. `fetch`
checks out only the corpus paths, with a blobless partial clone, so the
Kubernetes website repository does not have to be downloaded whole.
"""

import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CORPORA_FILE = Path("corpora.toml")
DEFAULT_CORPORA_DIR = Path(".corpora")
SOURCE_SUFFIXES = (".md", ".mdx")


@dataclass(frozen=True)
class Corpus:
    name: str
    repo: str
    commit: str
    paths: tuple[str, ...]
    format: str
    licence: str

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "repo": self.repo,
            "commit": self.commit,
            "paths": list(self.paths),
            "format": self.format,
            "licence": self.licence,
        }


def load_corpora(path: Path) -> list[Corpus]:
    data = tomllib.loads(path.read_text())
    corpora = [
        Corpus(
            name=entry["name"],
            repo=entry["repo"],
            commit=entry["commit"],
            paths=tuple(entry["paths"]),
            format=entry["format"],
            licence=entry["licence"],
        )
        for entry in data["corpus"]
    ]
    names = [corpus.name for corpus in corpora]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate corpus names in {path}: {names}")
    return corpora


def select(corpora: list[Corpus], names: list[str] | None) -> list[Corpus]:
    if not names:
        return corpora
    known = {corpus.name: corpus for corpus in corpora}
    missing = [name for name in names if name not in known]
    if missing:
        raise ValueError(f"unknown corpus {missing}; known: {sorted(known)}")
    return [known[name] for name in names]


def checkout_dir(corpus: Corpus, corpora_dir: Path) -> Path:
    return corpora_dir / corpus.name


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def fetch(corpus: Corpus, corpora_dir: Path) -> str:
    """Check out the corpus paths at its commit. Returns what was done.

    Converges: an existing checkout at the right commit is left alone, and one
    at another commit or with other paths is moved to the pinned state.
    """
    target = checkout_dir(corpus, corpora_dir)
    if (target / ".git").is_dir():
        head = _git(target, "rev-parse", "HEAD")
        paths = _git(target, "sparse-checkout", "list").splitlines()
        if head == corpus.commit and paths == list(corpus.paths):
            return "up to date"
    else:
        target.mkdir(parents=True, exist_ok=True)
        _git(target, "init", "--quiet")
        _git(target, "remote", "add", "origin", corpus.repo)
    _git(target, "sparse-checkout", "set", "--no-cone", *corpus.paths)
    _git(target, "fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", corpus.commit)
    _git(target, "checkout", "--quiet", "--detach", corpus.commit)
    return f"checked out {corpus.commit[:12]}"


def source_files(corpus: Corpus, corpora_dir: Path) -> list[tuple[str, Path]]:
    """`(path in the repo, local file)` for every source file, sorted by path."""
    root = checkout_dir(corpus, corpora_dir)
    if not (root / ".git").is_dir():
        raise FileNotFoundError(f"{root} not found; run `rag fetch` first")
    head = _git(root, "rev-parse", "HEAD")
    if head != corpus.commit:
        raise RuntimeError(
            f"{root} is at {head}, not the pinned {corpus.commit}; run `rag fetch`"
        )
    files: list[tuple[str, Path]] = []
    for entry in corpus.paths:
        base = root / entry
        candidates = [base] if base.is_file() else sorted(base.rglob("*"))
        for path in candidates:
            if path.is_file() and path.suffix in SOURCE_SUFFIXES:
                files.append((path.relative_to(root).as_posix(), path))
    return sorted(files)

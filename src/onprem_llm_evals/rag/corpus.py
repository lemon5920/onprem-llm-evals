"""The corpus list (`corpora.toml`) and fetching each corpus at its pinned commit.

A corpus is a set of files in one git repository at one commit. `fetch`
checks out only the corpus paths, with a blobless partial clone, so the
Kubernetes website repository does not have to be downloaded whole.
"""

import json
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


# What `fetch` last checked out, written after the checkout succeeds: the commit and the paths as
# corpora.toml gives them. Convergence compares against this rather than against the pattern file.
FETCHED = "onprem-llm-evals-fetched.json"
# git 2.34's `sparse-checkout set` had no --no-cone option and wrote it into the pattern file as a pattern
# (`rag fetch` before this file ran `set --no-cone`). It matches only a path named `--no-cone`, which none
# of the pinned corpora has, so a pattern file holding it selects the same files as one without it.
STRAY_NO_CONE = "--no-cone"


def _pattern_file(target: Path) -> Path:
    return target / ".git" / "info" / "sparse-checkout"


def _fetched_paths(target: Path) -> list[str]:
    """The paths of the last checkout: from `FETCHED`, or, for a checkout from before that file, the
    pattern file without blank lines, comments, and the stray `--no-cone` line."""
    marker = target / ".git" / FETCHED
    if marker.is_file():
        return json.loads(marker.read_text())["paths"]
    patterns = _pattern_file(target)
    if not patterns.is_file():
        return []
    lines = [line.strip() for line in patterns.read_text().splitlines()]
    return [line for line in lines if line and not line.startswith("#") and line != STRAY_NO_CONE]


def _set_patterns(target: Path, paths: tuple[str, ...]) -> None:
    """Non-cone sparse checkout of `paths`, the way every git version reads it (git-read-tree, "SPARSE
    CHECKOUT"): `core.sparseCheckout` on, `core.sparseCheckoutCone` off, the patterns in info/sparse-checkout.
    Not `git sparse-checkout set --no-cone`: git 2.34 has no such option for `set`."""
    _git(target, "config", "core.sparseCheckout", "true")
    _git(target, "config", "core.sparseCheckoutCone", "false")
    _pattern_file(target).parent.mkdir(parents=True, exist_ok=True)
    _pattern_file(target).write_text("".join(f"{path}\n" for path in paths))


def fetch(corpus: Corpus, corpora_dir: Path) -> str:
    """Check out the corpus paths at its commit. Returns what was done.

    Converges: an existing checkout at the right commit is left alone, and one
    at another commit or with other paths is moved to the pinned state; the
    message then says which of the two differed.
    """
    target = checkout_dir(corpus, corpora_dir)
    was = ""
    if (target / ".git").is_dir():
        head = _git(target, "rev-parse", "HEAD")
        paths = _fetched_paths(target)
        if head == corpus.commit and paths == list(corpus.paths):
            return "up to date"
        differs = ([f"HEAD was {head[:12]}"] if head != corpus.commit else []) + (
            [f"paths were {paths}"] if paths != list(corpus.paths) else [])
        was = f" ({'; '.join(differs)})"
    else:
        target.mkdir(parents=True, exist_ok=True)
        _git(target, "init", "--quiet")
        _git(target, "remote", "add", "origin", corpus.repo)
    _set_patterns(target, corpus.paths)
    _git(target, "fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", corpus.commit)
    _git(target, "checkout", "--quiet", "--detach", corpus.commit)
    # checkout does not touch the working tree when HEAD is already the commit; this applies new patterns.
    _git(target, "read-tree", "-mu", "HEAD")
    (target / ".git" / FETCHED).write_text(json.dumps({"commit": corpus.commit, "paths": list(corpus.paths)}) + "\n")
    return f"checked out {corpus.commit[:12]}{was}"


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

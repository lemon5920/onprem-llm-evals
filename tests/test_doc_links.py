"""Every relative link in the repo's Markdown points at a file that exists, and every #anchor at a heading in it.

Anchors follow GitHub's rule (github-slugger): lower case, punctuation removed, spaces turned into hyphens, CJK
kept, and a repeated heading gets -1, -2... in document order. Renaming a heading without fixing the links to it
fails here."""

import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)")
HEADING = re.compile(r"^(#{1,6}) +(.*?)\s*$")
INLINE_CODE = re.compile(r"`[^`]*`")


def slug(text: str) -> str:
    kept = (ch for ch in text.lower()
            if ch in " -_" or ch.isalnum() or unicodedata.category(ch).startswith("M"))
    return "".join(kept).replace(" ", "-")


def prose(text: str):
    """(line number, line) outside fenced code blocks."""
    fence = False
    for n, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        if not fence:
            yield n, line


def anchors(text: str) -> set[str]:
    seen: dict[str, int] = {}
    for _, line in prose(text):
        m = HEADING.match(line)
        if not m:
            continue
        base = s = slug(m.group(2))
        while s in seen:
            seen[base] += 1
            s = f"{base}-{seen[base]}"
        seen[s] = 0
    return set(seen)


def markdown_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md"], cwd=REPO,
                         capture_output=True, text=True, check=True).stdout.split()
    return sorted(REPO / p for p in out if (REPO / p).is_file())


def broken_links(path: Path) -> list[str]:
    bad = []
    for n, line in prose(path.read_text()):
        for target in LINK.findall(INLINE_CODE.sub("", line)):
            if re.match(r"[a-z][a-z0-9+.-]*:", target):  # https:, mailto:
                continue
            file, _, anchor = target.partition("#")
            dest = (path.parent / file).resolve() if file else path
            where = f"{path.relative_to(REPO)}:{n}: {target}"
            if not dest.exists():
                bad.append(f"{where} (no such file)")
            elif anchor and dest.suffix == ".md" and anchor not in anchors(dest.read_text()):
                bad.append(f"{where} (no such heading)")
    return bad


def test_the_docs_are_covered():
    names = {p.relative_to(REPO).as_posix() for p in markdown_files()}
    assert {"README.md", "AGENTS.md", "docs/status.md", "docs/results/agent-tasks.md"} <= names


@pytest.mark.parametrize("path", markdown_files(), ids=lambda p: p.relative_to(REPO).as_posix())
def test_relative_links_and_anchors_exist(path):
    assert broken_links(path) == []


@pytest.mark.parametrize("heading, anchor", [
    ("2026-12-05 在 VM 上比較取樣預設值與 AWQ", "2026-12-05-在-vm-上比較取樣預設值與-awq"),
    ("明確送 1.05 與不送（2026-12-05 量測）", "明確送-105-與不送2026-12-05-量測"),
    ("`--on-tool-call-text` 的量測結果", "--on-tool-call-text-的量測結果"),
    ("2026-12-03 在 VM 上比較單獨一輪與 `parallel_tool_calls`",
     "2026-12-03-在-vm-上比較單獨一輪與-parallel_tool_calls"),
    ("判斷答案是否正確（LLM judge）", "判斷答案是否正確llm-judge"),
])
def test_slug_matches_github(heading, anchor):
    assert slug(heading) == anchor


def test_repeated_headings_are_numbered_and_code_blocks_are_skipped():
    text = "# 紀錄\n\n```\n# 紀錄\n```\n\n## 紀錄\n\n### 紀錄\n"
    assert anchors(text) == {"紀錄", "紀錄-1", "紀錄-2"}


def test_a_broken_anchor_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "REPO", tmp_path)
    (tmp_path / "a.md").write_text("# A\n\n[ok](b.md#b) [bad](b.md#c) [gone](c.md) [web](https://x.test/#y) `[no](z.md)`\n")
    (tmp_path / "b.md").write_text("# B\n")
    assert broken_links(tmp_path / "a.md") == ["a.md:3: b.md#c (no such heading)", "a.md:3: c.md (no such file)"]

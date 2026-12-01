"""Chunkers: fixed-length windows (the baseline), paragraph packing, and heading sections.

Every chunker returns `(start, end)` ranges of a document's canonical text,
so a chunk's text is always exactly `text[start:end]` and its position stays
meaningful for any other chunker or question bank.

- `fixed`: windows of `size` characters, each overlapping the previous one by
  `overlap` characters; the last one ends at the end of the text.
- `paragraph`: the text is cut into blocks (see `blocks`), and consecutive
  blocks are packed greedily into a chunk until the next one would push it
  past `max_size`. A block longer than `max_size` is first split (see
  `SPLIT_ORDER`), and its pieces are packed like blocks.
- `heading`: top-down over the heading tree. A section that fits in
  `max_size` together with its subsections is one chunk. Otherwise its own
  text, up to its first subsection, is packed by the paragraph rules, and
  each subsection is handled the same way. Text before the first heading is
  a section of its own. A chunk never extends past its section.

`paragraph` and `heading` tile the text: their chunks are contiguous, never
overlap, and cover `[0, len(text))`, whitespace between blocks included. A
gold answer span is then always coverable by the union of retrieved chunks.
"""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from onprem_llm_evals.rag.parse import FENCE, Document, Heading, heading_path

Span = tuple[int, int]

CHUNKERS = ("fixed", "paragraph", "heading")
# How an over-long block is cut, coarsest first. Each piece still over the cap
# is cut by the next unit.
SPLIT_ORDER = {
    "table": ("row", "character"),
    "code": ("line", "character"),
    "prose": ("sentence", "line", "character"),
}
# The end of a sentence: terminal punctuation, any closing marks, then the
# whitespace that follows, which stays with the sentence.
SENTENCE_END = re.compile(r"[.!?。！？][\"')\]*_`]*\s+")


@dataclass(frozen=True)
class Split:
    spans: list[Span]
    # Blocks longer than the cap, by kind, plus `character`: pieces that had
    # to be cut at a character because no row, line, or sentence fit.
    forced: Counter[str] = field(default_factory=Counter)


class Chunker(Protocol):
    def settings(self) -> dict[str, Any]: ...

    def split(self, text: str, headings: Sequence[Heading]) -> Split: ...


@dataclass(frozen=True)
class FixedLengthChunker:
    size: int = 1000
    overlap: int = 200

    def __post_init__(self) -> None:
        if self.size <= 0 or not 0 <= self.overlap < self.size:
            raise ValueError(
                f"need size > 0 and 0 <= overlap < size, got {self.size}, {self.overlap}"
            )

    def settings(self) -> dict[str, Any]:
        return {
            "method": "fixed_length",
            "unit": "character",
            "size": self.size,
            "overlap": self.overlap,
        }

    def spans(self, length: int) -> list[Span]:
        """`(start, end)` windows covering `[0, length)`; the last one ends at `length`."""
        windows: list[Span] = []
        start = 0
        while start < length:
            end = min(start + self.size, length)
            windows.append((start, end))
            if end == length:
                break
            start = end - self.overlap
        return windows

    def split(self, text: str, headings: Sequence[Heading]) -> Split:
        return Split(self.spans(len(text)))


def _check_cap(max_size: int) -> None:
    if max_size <= 0:
        raise ValueError(f"need max_size > 0, got {max_size}")


@dataclass(frozen=True)
class ParagraphChunker:
    max_size: int = 1000

    def __post_init__(self) -> None:
        _check_cap(self.max_size)

    def settings(self) -> dict[str, Any]:
        return {
            "method": "paragraph",
            "unit": "character",
            "max_size": self.max_size,
            "overlap": 0,
            "blocks": "split at blank lines; a fenced code block, a table, and a heading line are one block each",
            "split_order": SPLIT_ORDER,
        }

    def split(self, text: str, headings: Sequence[Heading]) -> Split:
        forced: Counter[str] = Counter()
        units = _units(text, blocks(text, headings), self.max_size, forced)
        return Split(pack(units, self.max_size), forced)


@dataclass(frozen=True)
class HeadingChunker:
    max_size: int = 1000

    def __post_init__(self) -> None:
        _check_cap(self.max_size)

    def settings(self) -> dict[str, Any]:
        return {
            **ParagraphChunker(self.max_size).settings(),
            "method": "heading",
            "sections": (
                "a section with all its subsections is one chunk when it fits; otherwise its text "
                "before the first subsection is packed by the paragraph rules and each subsection "
                "recurses; text before the first heading is a section of its own"
            ),
        }

    def split(self, text: str, headings: Sequence[Heading]) -> Split:
        forced: Counter[str] = Counter()
        all_blocks = blocks(text, headings)
        spans: list[Span] = []

        def pack_range(start: int, end: int) -> None:
            inside = [b for b in all_blocks if start <= b.start and b.end <= end]
            spans.extend(pack(_units(text, inside, self.max_size, forced), self.max_size))

        def section(index: int) -> None:
            start, end = headings[index].start, _section_end(headings, index, len(text))
            if end - start <= self.max_size:
                spans.append((start, end))
                return
            children = _children(headings, index, end)
            pack_range(start, headings[children[0]].start if children else end)
            for child in children:
                section(child)

        first = headings[0].start if headings else len(text)
        if first > 0:
            if first <= self.max_size:
                spans.append((0, first))
            else:
                pack_range(0, first)
        for root in _children(headings, -1, len(text)):
            section(root)
        return Split(spans, forced)


def make_chunker(name: str, size: int, overlap: int | None) -> Chunker:
    """The chunker `rag index --chunker` names. Only `fixed` takes an overlap."""
    if name == "fixed":
        return FixedLengthChunker(size, 200 if overlap is None else overlap)
    if overlap:
        raise ValueError(f"the {name} chunker takes no overlap, got {overlap}")
    if name == "paragraph":
        return ParagraphChunker(size)
    if name == "heading":
        return HeadingChunker(size)
    raise ValueError(f"unknown chunker {name!r}; known: {CHUNKERS}")


def chunker_from_settings(settings: dict[str, Any]) -> Chunker:
    """Rebuild the chunker an index description names, to re-chunk its documents."""
    method = settings["method"]
    if method == "fixed_length":
        return FixedLengthChunker(settings["size"], settings["overlap"])
    return make_chunker(method, settings["max_size"], None)


@dataclass(frozen=True)
class Block:
    start: int
    end: int
    kind: str  # prose, heading, code, or table


def _lines(text: str, start: int, end: int) -> list[Span]:
    spans = []
    while start < end:
        newline = text.find("\n", start, end)
        stop = end if newline < 0 else newline + 1
        spans.append((start, stop))
        start = stop
    return spans


def blocks(text: str, headings: Sequence[Heading]) -> list[Block]:
    """Blocks that tile the text. A block runs from its first line to the next
    block's first line, so the blank lines after it belong to it.

    A fenced code block (fences as the parser reads them) is one block, blank
    lines inside it included; so is a run of table lines (starting with `|`)
    and each heading line the parser recorded. Other lines group into prose
    blocks that end at a blank line or where another kind of block starts.
    """
    heading_starts = {heading.start for heading in headings}
    starts: list[tuple[int, str]] = []
    open_kind: str | None = None  # the kind a following line may continue
    fence: str | None = None
    for start, end in _lines(text, 0, len(text)):
        line = text[start:end].rstrip("\n")
        if fence is not None:
            stripped = line.strip()
            if stripped.startswith(fence) and stripped.strip(fence[0]) == "":
                fence = None
            continue
        if not line.strip():
            open_kind = None
            continue
        fence_match = FENCE.match(line)
        if fence_match:
            fence = fence_match.group(1)
            starts.append((start, "code"))
            open_kind = None
            continue
        if start in heading_starts:
            starts.append((start, "heading"))
            open_kind = None
            continue
        kind = "table" if line.lstrip().startswith("|") else "prose"
        if kind != open_kind:
            starts.append((start, kind))
            open_kind = kind
    if not starts:
        return [Block(0, len(text), "prose")] if text else []
    starts[0] = (0, starts[0][1])
    ends = [start for start, _ in starts[1:]] + [len(text)]
    return [Block(start, end, kind) for (start, kind), end in zip(starts, ends)]


def _pieces(text: str, start: int, end: int, unit: str) -> list[Span]:
    if unit in ("row", "line"):
        return _lines(text, start, end)
    if unit == "sentence":
        cuts = [m.end() for m in SENTENCE_END.finditer(text, start, end) if m.end() < end]
        bounds = [start, *cuts, end]
        return list(zip(bounds, bounds[1:]))
    raise ValueError(unit)


def _cut(text: str, span: Span, units: Sequence[str], cap: int, forced: Counter[str]) -> list[Span]:
    start, end = span
    if end - start <= cap:
        return [span]
    if units[0] == "character":
        forced["character"] += 1
        return [(s, min(s + cap, end)) for s in range(start, end, cap)]
    return [
        piece
        for part in _pieces(text, start, end, units[0])
        for piece in _cut(text, part, units[1:], cap, forced)
    ]


def _units(text: str, block_list: Sequence[Block], cap: int, forced: Counter[str]) -> list[Span]:
    """The blocks, each one longer than the cap replaced by its pieces."""
    units: list[Span] = []
    for block in block_list:
        if block.end - block.start <= cap:
            units.append((block.start, block.end))
            continue
        kind = "prose" if block.kind == "heading" else block.kind
        forced[kind] += 1
        units.extend(_cut(text, (block.start, block.end), SPLIT_ORDER[kind], cap, forced))
    return units


def pack(units: Sequence[Span], cap: int) -> list[Span]:
    """Greedily join contiguous units into spans of at most `cap` characters."""
    spans: list[Span] = []
    for start, end in units:
        if spans and end - spans[-1][0] <= cap:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return spans


def _section_end(headings: Sequence[Heading], index: int, length: int) -> int:
    level = headings[index].level
    return next((h.start for h in headings[index + 1:] if h.level <= level), length)


def _children(headings: Sequence[Heading], index: int, end: int) -> list[int]:
    """Indexes of the headings directly under heading `index` (-1: the document)."""
    children = []
    child = index + 1
    while child < len(headings) and headings[child].start < end:
        children.append(child)
        child_end = _section_end(headings, child, end)
        child = next((j for j in range(child + 1, len(headings)) if headings[j].start >= child_end), len(headings))
    return children


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    corpus: str
    index: int
    start: int
    end: int
    text: str
    # Heading titles in effect at the chunk's first character, outermost first.
    headings: tuple[str, ...]


def chunk_document(document: Document, chunker: Chunker) -> list[Chunk]:
    return [
        Chunk(
            doc_id=document.doc_id,
            corpus=document.corpus,
            index=index,
            start=start,
            end=end,
            text=document.text[start:end],
            headings=heading_path(document.headings, start),
        )
        for index, (start, end) in enumerate(chunker.split(document.text, document.headings).spans)
    ]

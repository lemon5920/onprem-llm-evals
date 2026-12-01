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
  a section of its own. A chunk never extends past its section. With
  `min_size` above 0, a chunk shorter than `min_size` is then merged into a
  neighbour where the structure allows it (see `HeadingChunker.split`).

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
    # Chunks under the heading chunker's `min_size`: `merged`, or kept because
    # no neighbour may join them (`kept_no_allowed_neighbour`) or every
    # allowed neighbour would push the merge past the cap (`kept_over_cap`).
    short: Counter[str] = field(default_factory=Counter)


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
    min_size: int = 0

    def __post_init__(self) -> None:
        _check_cap(self.max_size)
        if not 0 <= self.min_size < self.max_size:
            raise ValueError(f"need 0 <= min_size < max_size, got {self.min_size}, {self.max_size}")

    def settings(self) -> dict[str, Any]:
        settings = {
            **ParagraphChunker(self.max_size).settings(),
            "method": "heading",
            "sections": (
                "a section with all its subsections is one chunk when it fits; otherwise its text "
                "before the first subsection is packed by the paragraph rules and each subsection "
                "recurses; text before the first heading is a section of its own"
            ),
        }
        if self.min_size:
            settings["min_size"] = self.min_size
            settings["merge"] = MERGE_RULE
        return settings

    def split(self, text: str, headings: Sequence[Heading]) -> Split:
        forced: Counter[str] = Counter()
        all_blocks = blocks(text, headings)
        # Each chunk with the section that emitted it: a heading index, or -1
        # for the document root, whose own text is the preamble.
        owned: list[tuple[Span, int]] = []

        def pack_range(start: int, end: int, owner: int) -> None:
            inside = [b for b in all_blocks if start <= b.start and b.end <= end]
            owned.extend((span, owner) for span in pack(_units(text, inside, self.max_size, forced), self.max_size))

        def section(index: int) -> None:
            start, end = headings[index].start, _section_end(headings, index, len(text))
            if end - start <= self.max_size:
                owned.append(((start, end), index))
                return
            children = _children(headings, index, end)
            pack_range(start, headings[children[0]].start if children else end, index)
            for child in children:
                section(child)

        first = headings[0].start if headings else len(text)
        if first > 0:
            if first <= self.max_size:
                owned.append(((0, first), -1))
            else:
                pack_range(0, first, -1)
        for root in _children(headings, -1, len(text)):
            section(root)
        if not self.min_size:
            return Split([span for span, _ in owned], forced)
        parents = _parents(headings)
        joinable = [_joinable(left, right, parents) for left, right in zip(owned, owned[1:])]
        spans, short = _merge_short([span for span, _ in owned], joinable, self.min_size, self.max_size)
        return Split(spans, forced, short)


MERGE_RULE = (
    "a chunk shorter than min_size joins the next chunk, else the previous one, when the merge stays "
    "within max_size and the two may join: pieces of one section's own text; a section's own text and "
    "the first chunk of its first subsection; or the end of a section and the start of its next sibling "
    "under the same parent; the document is the root, its own text the preamble"
)


def _parents(headings: Sequence[Heading]) -> list[int]:
    """Each heading's parent: the nearest earlier heading of a lower level, or -1."""
    parents, stack = [], []
    for index, heading in enumerate(headings):
        while stack and headings[stack[-1]].level >= heading.level:
            stack.pop()
        parents.append(stack[-1] if stack else -1)
        stack.append(index)
    return parents


def _joinable(left: tuple[Span, int], right: tuple[Span, int], parents: list[int]) -> bool:
    """Whether two adjacent chunks may be merged, from the sections that emitted them."""
    (_, left_owner), (_, right_owner) = left, right
    if left_owner == right_owner:
        return True
    if right_owner == -1:
        return False
    parent = parents[right_owner]
    return left_owner == parent or (left_owner != -1 and parents[left_owner] == parent)


def _merge_short(
    spans: list[Span], joinable: list[bool], min_size: int, cap: int
) -> tuple[list[Span], Counter[str]]:
    """Merge each span under `min_size` into the next span, else the previous
    one, across joinable boundaries, while the result stays within `cap`."""
    groups = [list(span) for span in spans]
    links = list(joinable)  # links[i]: whether groups[i] and groups[i + 1] may join
    short: Counter[str] = Counter()

    def neighbours(index: int) -> list[int]:
        return [t for t, ok in ((index + 1, index + 1 < len(groups) and links[index]),
                                (index - 1, index > 0 and links[index - 1])) if ok]

    def fits(index: int, target: int) -> bool:
        return max(groups[index][1], groups[target][1]) - min(groups[index][0], groups[target][0]) <= cap

    index = 0
    while index < len(groups):
        start, end = groups[index]
        target = next((t for t in neighbours(index) if fits(index, t)), None) if end - start < min_size else None
        if target is None:
            index += 1
            continue
        short["merged"] += 1
        left = min(index, target)
        groups[left] = [groups[left][0], groups[left + 1][1]]
        del groups[left + 1]
        del links[left]
        index = left
    for index, (start, end) in enumerate(groups):
        if end - start < min_size:
            short["kept_over_cap" if neighbours(index) else "kept_no_allowed_neighbour"] += 1
    return [(start, end) for start, end in groups], short


def make_chunker(name: str, size: int, overlap: int | None, min_size: int = 0) -> Chunker:
    """The chunker `rag index --chunker` names. Only `fixed` takes an overlap,
    and only `heading` a minimum size."""
    if min_size and name != "heading":
        raise ValueError(f"only the heading chunker takes a minimum size, got {min_size} for {name}")
    if name == "fixed":
        return FixedLengthChunker(size, 200 if overlap is None else overlap)
    if overlap:
        raise ValueError(f"the {name} chunker takes no overlap, got {overlap}")
    if name == "paragraph":
        return ParagraphChunker(size)
    if name == "heading":
        return HeadingChunker(size, min_size)
    raise ValueError(f"unknown chunker {name!r}; known: {CHUNKERS}")


def chunker_from_settings(settings: dict[str, Any]) -> Chunker:
    """Rebuild the chunker an index description names, to re-chunk its documents."""
    method = settings["method"]
    if method == "fixed_length":
        return FixedLengthChunker(settings["size"], settings["overlap"])
    return make_chunker(method, settings["max_size"], None, settings.get("min_size", 0))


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

"""Fixed-length chunking with overlap, the baseline chunker.

Windows are measured in characters of the canonical text. A chunk's text is
always exactly `document.text[start:end]`, so its position stays meaningful
for any later chunker or question bank.
"""

from dataclasses import dataclass
from typing import Any

from onprem_llm_evals.rag.parse import Document, heading_path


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

    def spans(self, length: int) -> list[tuple[int, int]]:
        """`(start, end)` windows covering `[0, length)`; the last one ends at `length`."""
        windows: list[tuple[int, int]] = []
        start = 0
        while start < length:
            end = min(start + self.size, length)
            windows.append((start, end))
            if end == length:
                break
            start = end - self.overlap
        return windows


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


def chunk_document(document: Document, chunker: FixedLengthChunker) -> list[Chunk]:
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
        for index, (start, end) in enumerate(chunker.spans(len(document.text)))
    ]

"""`rag chunk-stats`: what an index's chunks look like, read back from Qdrant.

For each corpus: the chunk count, the distribution of chunk length in
characters and in tokens (the embedding server's count, stored per point),
how many chunks are under 100 characters, how many are a single heading line
and nothing else, how many blocks the chunker had to split because they were
longer than its cap, what became of chunks under the heading chunker's
`min_size`, and the largest chunk against the embedding model's input limit.

It also checks the stored chunks. Re-chunking the index's documents with the
chunker the index description names must give exactly the stored
`(doc_id, start, end)` ranges, and the stored chunks of each document must
cover its text with no gap; for a chunker without overlap they must not
overlap either. Any failure exits 1.
"""

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals.load import percentile
from onprem_llm_evals.rag import qdrant
from onprem_llm_evals.rag.chunk import Span, chunker_from_settings
from onprem_llm_evals.rag.index import read_index
from onprem_llm_evals.rag.questions import load_documents
from onprem_llm_evals.rag.retrieval_eval import table

SHORT = 100
FIELDS = ["corpus", "doc_id", "start", "end", "tokens"]


def spread(values: list[int]) -> dict[str, int | None]:
    return {
        "min": min(values, default=None),
        "p10": percentile(values, 10),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "max": max(values, default=None),
    }


def gaps_and_overlaps(spans: list[Span], length: int) -> tuple[int, int]:
    """Characters of `[0, length)` no span covers, and characters covered more than once."""
    gaps = overlaps = 0
    reach = 0
    for start, end in sorted(spans):
        gaps += max(0, start - reach)
        overlaps += max(0, min(end, reach) - start)
        reach = max(reach, end)
    return gaps + max(0, length - reach), overlaps


async def chunk_stats(rag_dir: Path, collection: str, qdrant_client: httpx.AsyncClient) -> dict[str, Any]:
    index = read_index(rag_dir, collection)
    chunker = chunker_from_settings(index["chunker"])
    limit = index["embedding"].get("max_input_tokens")
    documents = load_documents(rag_dir, collection)
    stored: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for point in await qdrant.scroll_payloads(qdrant_client, collection, FIELDS):
        stored[point["corpus"]].append(point)

    corpora = []
    for corpus in [c["name"] for c in index["corpora"]]:
        points = stored.get(corpus, [])
        by_doc: dict[str, list[Span]] = defaultdict(list)
        for point in points:
            by_doc[point["doc_id"]].append((point["start"], point["end"]))
        forced: Counter[str] = Counter()
        short: Counter[str] = Counter()
        mismatched = gaps = overlaps = heading_only = 0
        for document in (d for d in documents.values() if d.corpus == corpus):
            result = chunker.split(document.text, document.headings)
            forced.update(result.forced)
            short.update(result.short)
            heading_starts = {heading.start for heading in document.headings}
            heading_only += sum(
                1 for start, end in by_doc.get(document.doc_id, [])
                if start in heading_starts and "\n" not in document.text[start:end].strip()
            )
            mismatched += sorted(result.spans) != sorted(by_doc.get(document.doc_id, []))
            doc_gaps, doc_overlaps = gaps_and_overlaps(by_doc.get(document.doc_id, []), len(document.text))
            gaps += doc_gaps
            overlaps += doc_overlaps
        chars = [point["end"] - point["start"] for point in points]
        tokens = [point["tokens"] for point in points if point.get("tokens") is not None]
        corpora.append({
            "corpus": corpus,
            "chunks": len(points),
            "chars": spread(chars),
            "tokens": spread(tokens),
            "under_100_chars": sum(1 for c in chars if c < SHORT),
            "heading_only": heading_only,
            "forced_splits": dict(sorted(forced.items())),
            "short_chunks": dict(sorted(short.items())),
            "documents_not_matching_rechunk": mismatched,
            "gap_chars": gaps,
            "overlap_chars": overlaps,
        })
    return {
        "collection": collection,
        "index_run_id": index["index_run_id"],
        "chunker": index["chunker"],
        "max_input_tokens": limit,
        "corpora": corpora,
    }


def problems(stats: dict[str, Any]) -> list[str]:
    found = []
    limit = stats["max_input_tokens"]
    no_overlap = stats["chunker"].get("overlap") == 0
    for row in stats["corpora"]:
        name = row["corpus"]
        if row["documents_not_matching_rechunk"]:
            found.append(f"{name}: {row['documents_not_matching_rechunk']} documents' stored chunks differ from a re-chunk")
        if row["gap_chars"]:
            found.append(f"{name}: {row['gap_chars']} characters are in no chunk")
        if no_overlap and row["overlap_chars"]:
            found.append(f"{name}: {row['overlap_chars']} characters are in more than one chunk")
        if limit is not None and (row["tokens"]["max"] or 0) > limit:
            found.append(f"{name}: a chunk has {row['tokens']['max']} tokens, over the limit of {limit}")
    return found


def _five(values: dict[str, int | None]) -> str:
    return "/".join("-" if v is None else str(v) for v in values.values())


def report(stats: dict[str, Any]) -> list[str]:
    lines = [
        f"{stats['collection']} (index {stats['index_run_id']}): {stats['chunker']['method']}, "
        f"embedding input limit {stats['max_input_tokens']} tokens",
        "chars and tokens are min/p10/p50/p90/max",
    ]
    header = [
        "corpus", "chunks", "chars", "tokens", f"<{SHORT} chars", "heading only", "forced splits", "gap", "overlap",
        "rechunk",
    ]
    if any(row["short_chunks"] for row in stats["corpora"]):
        header.append("under min_size")
    body = []
    for row in stats["corpora"]:
        forced = " ".join(f"{kind}={count}" for kind, count in row["forced_splits"].items()) or "none"
        rechunk = "same" if not row["documents_not_matching_rechunk"] else f"{row['documents_not_matching_rechunk']} differ"
        cells = [
            row["corpus"], str(row["chunks"]), _five(row["chars"]), _five(row["tokens"]),
            str(row["under_100_chars"]), str(row["heading_only"]), forced, str(row["gap_chars"]),
            str(row["overlap_chars"]), rechunk,
        ]
        if len(header) > len(cells):
            cells.append(" ".join(f"{kind}={count}" for kind, count in row["short_chunks"].items()) or "none")
        body.append(cells)
    return lines + table([header, *body])

"""Stage durations of one question, read from its span tree.

The input is trace records as `trace.jsonl` stores them. A question's tree
is a root span (`rag.ask` or `rag.question`) with `rag.embed_query`,
`rag.retrieve` (one per scope; its children `rag.dense`, `rag.bm25` and
`rag.fuse`), `rag.rerank`, and `chat.completions`. Generation splits at the
first streamed chunk that carries text:

- prefill: from sending the request to the first text chunk (the TTFT, which
  includes opening a connection when the request opened one);
- decode: from the first text chunk to the last.

A stage the strategy does not run (BM25 for `dense`, say) is absent, not 0.
"""

from collections.abc import Iterable, Sequence
from typing import Any

SPAN_STAGES = {
    "embed_ms": "rag.embed_query",
    "retrieve_ms": "rag.retrieve",
    "dense_ms": "rag.dense",
    "bm25_ms": "rag.bm25",
    "fuse_ms": "rag.fuse",
    "rerank_ms": "rag.rerank",
    "generate_ms": "chat.completions",
}

# The rows of the stage table: each is a measured stage or the remainder of a
# parent stage, so the rows of one question add up to its total.
TABLE = (
    ("embed", ("embed_ms",), ()),
    ("dense search", ("dense_ms",), ()),
    ("bm25", ("bm25_ms",), ()),
    ("fusion", ("fuse_ms",), ()),
    ("retrieve, rest", ("retrieve_ms",), ("dense_ms", "bm25_ms", "fuse_ms")),
    ("rerank", ("rerank_ms",), ()),
    ("prefill", ("prefill_ms",), ()),
    ("decode", ("decode_ms",), ()),
    ("generate, rest", ("generate_ms",), ("prefill_ms", "decode_ms")),
    ("other", ("total_ms",), ("embed_ms", "retrieve_ms", "rerank_ms", "generate_ms")),
)


def _ms(ns: int) -> float:
    return round(ns / 1e6, 3)


def _descendants(spans: Sequence[dict[str, Any]], root_id: str) -> list[dict[str, Any]]:
    children: dict[str, list[dict[str, Any]]] = {}
    for span in spans:
        if span["parent_id"] is not None:
            children.setdefault(span["parent_id"], []).append(span)
    found, frontier = [], [root_id]
    while frontier:
        for child in children.get(frontier.pop(), []):
            found.append(child)
            frontier.append(child["span_id"])
    return found


def durations(spans: Sequence[dict[str, Any]], root: dict[str, Any]) -> dict[str, float]:
    """Milliseconds per stage under `root`; a stage that ran several times (one
    `rag.retrieve` per scope) is the sum."""
    below = _descendants(spans, root["span_id"])
    found: dict[str, float] = {"total_ms": _ms(root["end_ns"] - root["start_ns"])}
    for key, name in SPAN_STAGES.items():
        matching = [s for s in below if s["name"] == name]
        if matching:
            found[key] = _ms(sum(s["end_ns"] - s["start_ns"] for s in matching))
    text_chunks = [
        event["since_request_start_ns"]
        for span in below if span["name"] == "http.response_body"
        for event in span["events"] if event["name"] == "chunk" and event["attributes"].get("content_chars")
    ]
    if text_chunks:
        found["prefill_ms"] = _ms(min(text_chunks))
        found["decode_ms"] = _ms(max(text_chunks) - min(text_chunks))
    return found


def table_value(measured: dict[str, float], plus: Iterable[str], minus: Iterable[str]) -> float | None:
    """A table row's value for one question: None when its stage did not run."""
    if any(key not in measured for key in plus):
        return None
    return sum(measured[key] for key in plus) - sum(measured.get(key, 0.0) for key in minus)


def rerank_pairs(spans: Sequence[dict[str, Any]], root: dict[str, Any]) -> dict[str, int]:
    """Passage pairs the question's rerank needed, and how many the server scored
    (the rest came from the score cache)."""
    found = [s for s in _descendants(spans, root["span_id"]) if s["name"] == "rag.rerank"]
    return {key: sum(int(s["attributes"].get(key) or 0) for s in found) for key in ("pairs", "scored")}

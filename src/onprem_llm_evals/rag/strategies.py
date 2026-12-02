"""Retrieval strategies: how one question's ranking is built in each scope.

- `dense`: Qdrant exact cosine search on the question's embedding.
- `bm25`: Okapi BM25 over the same points (see `bm25`).
- `hybrid`: reciprocal rank fusion of the dense and BM25 rankings, each to
  the run's depth: a passage scores the sum of 1/(k + rank) over the lists
  it appears in, with no score normalisation; ties by point id.
- `+rerank` (over `dense` or `hybrid`): a cross-encoder rescores the first
  stage's top N; those N come first, by rerank score, and the rest follow in
  first-stage order, so the ranking keeps the run's depth.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from onprem_llm_evals.rag import bm25, qdrant, rerank
from onprem_llm_evals.trace import Span, Tracer

FIRST_STAGES = ("dense", "bm25", "hybrid")
RRF_K = 60
# BM25 hits carry these payload fields; `path` and `headings` label a passage in a prompt.
POINT_FIELDS = ["corpus", "doc_id", "path", "start", "end", "headings", "tokens", "text"]


@dataclass(frozen=True)
class Strategy:
    first: str = "dense"
    reranker: rerank.Settings | None = None
    bm25_settings: bm25.Settings = field(default_factory=bm25.Settings)
    rrf_k: int = RRF_K

    def __post_init__(self) -> None:
        if self.first not in FIRST_STAGES:
            raise ValueError(f"unknown strategy {self.first!r}; known: {FIRST_STAGES}")
        if self.reranker is not None and self.first == "bm25":
            raise ValueError("rerank runs over dense or hybrid, not bm25")
        if self.rrf_k <= 0:
            raise ValueError(f"the fusion constant must be positive, got {self.rrf_k}")

    @property
    def label(self) -> str:
        return self.first + ("+rerank" if self.reranker else "")

    @property
    def uses_bm25(self) -> bool:
        return self.first in ("bm25", "hybrid")

    def describe(self) -> dict[str, Any]:
        described: dict[str, Any] = {"name": self.label, "first_stage": self.first}
        if self.uses_bm25:
            described["bm25"] = self.bm25_settings.describe()
        if self.first == "hybrid":
            described["fusion"] = {
                "method": "reciprocal rank fusion",
                "lists": ["dense", "bm25"],
                "list_depth": "the run's depth",
                "k": self.rrf_k,
                "score": "sum of 1/(k + rank) over the lists that contain the passage; no normalisation",
                "ties": "point id",
            }
        if self.reranker:
            described["rerank"] = self.reranker.describe()
        return described


def fuse(rankings: Sequence[Sequence[qdrant.Hit]], k: int, depth: int) -> list[qdrant.Hit]:
    scores: dict[int, float] = defaultdict(float)
    payloads: dict[int, dict[str, Any]] = {}
    for ranking in rankings:
        for rank_number, hit in enumerate(ranking, start=1):
            scores[hit.point_id] += 1 / (k + rank_number)
            payloads.setdefault(hit.point_id, hit.payload)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:depth]
    return [qdrant.Hit(point_id, score, payloads[point_id]) for point_id, score in ranked]


def reorder(ranking: Sequence[qdrant.Hit], scores: dict[int, float], top: int) -> list[qdrant.Hit]:
    """The first `top` hits by rerank score (ties by first-stage rank), then the rest."""
    marked = [
        qdrant.Hit(hit.point_id, hit.score, {**hit.payload, "first_stage_rank": number, "first_stage_score": hit.score})
        for number, hit in enumerate(ranking, start=1)
    ]
    head = sorted(marked[:top], key=lambda hit: (-scores[hit.point_id], hit.payload["first_stage_rank"]))
    return [qdrant.Hit(hit.point_id, scores[hit.point_id], hit.payload) for hit in head] + marked[top:]


class Retriever:
    """Ranks one question in both scopes with a strategy. Built once per run."""

    def __init__(
        self,
        strategy: Strategy,
        collection: str,
        qdrant_client: httpx.AsyncClient,
        rerank_client: httpx.AsyncClient | None,
        points: Sequence[dict[str, Any]] = (),
        cache: rerank.ScoreCache | None = None,
    ) -> None:
        self.strategy = strategy
        self.collection = collection
        self.qdrant_client = qdrant_client
        self.rerank_client = rerank_client
        self.cache = cache
        self.payloads = {point["id"]: {k: v for k, v in point.items() if k != "id"} for point in points}
        self.indexes = bm25.build(points, strategy.bm25_settings) if strategy.uses_bm25 else {}

    async def rank(
        self,
        question: str,
        corpus: str,
        vector: list[float],
        depth: int,
        scopes: Sequence[str],
        tracer: Tracer,
        parent: Span,
    ) -> dict[str, list[qdrant.Hit]]:
        rankings = {}
        for scope in scopes:
            scope_corpus = corpus if scope == "corpus" else None
            attributes = {"scope": scope, "corpus": scope_corpus, "depth": depth, "strategy": self.strategy.label}
            with tracer.span("rag.retrieve", parent, attributes) as span:
                rankings[scope] = await self._first_stage(question, scope_corpus, vector, depth, tracer, span)
                span.attributes["hits"] = len(rankings[scope])
        if self.strategy.reranker:
            rankings = await self._rerank(question, rankings, tracer, parent)
        return rankings

    async def _first_stage(
        self, question: str, corpus: str | None, vector: list[float], depth: int, tracer: Tracer, parent: Span
    ) -> list[qdrant.Hit]:
        """Each list and the fusion is its own child span, so their times add up to the stage's."""
        lists = []
        if self.strategy.first in ("dense", "hybrid"):
            with tracer.span("rag.dense", parent):
                lists.append(await qdrant.search(self.qdrant_client, self.collection, vector, depth, corpus))
        if self.strategy.uses_bm25:
            with tracer.span("rag.bm25", parent):
                lists.append([
                    qdrant.Hit(point_id, score, self.payloads[point_id])
                    for point_id, score in self.indexes[corpus].search(question, depth)
                ])
        if self.strategy.first == "hybrid":
            with tracer.span("rag.fuse", parent):
                return fuse(lists, self.strategy.rrf_k, depth)
        return lists[0]

    async def _rerank(
        self, question: str, rankings: dict[str, list[qdrant.Hit]], tracer: Tracer, parent: Span
    ) -> dict[str, list[qdrant.Hit]]:
        """One request per question: every passage in either scope's top N, once."""
        settings = self.strategy.reranker
        assert settings is not None and self.rerank_client is not None
        texts = {hit.point_id: hit.payload["text"] for ranking in rankings.values() for hit in ranking[:settings.top]}
        passages = list(texts.values())
        found = self.cache.get(question, passages) if self.cache else [None] * len(passages)
        missing = [i for i, score in enumerate(found) if score is None]
        attributes = {"model": settings.model, "pairs": len(passages), "scored": len(missing)}
        with tracer.span("rag.rerank", parent, attributes):
            fresh = await rerank.scores(self.rerank_client, settings.model, question, [passages[i] for i in missing])
        for i, score in zip(missing, fresh):
            found[i] = score
        if self.cache and missing:
            self.cache.put(question, [passages[i] for i in missing], fresh)
        by_id = dict(zip(texts, found))
        return {scope: reorder(ranking, by_id, settings.top) for scope, ranking in rankings.items()}

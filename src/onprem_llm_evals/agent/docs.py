"""`search_docs` over the RAG pipeline: the same index checks and `Retriever`
as `rag ask`, through HTTP to the embedding server, Qdrant, and the reranker."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals.agent.tools import Passage
from onprem_llm_evals.mcp.protocol import ToolFailure
from onprem_llm_evals.rag import embed, prompt
from onprem_llm_evals.rag.ask import describe_retrieval, open_retriever, retrieval_workload
from onprem_llm_evals.rag.index import read_index
from onprem_llm_evals.rag.strategies import Retriever, Strategy
from onprem_llm_evals.trace import Tracer


@dataclass(frozen=True)
class RetrievalSettings:
    rag_dir: Path
    collection: str
    strategy: Strategy
    depth: int
    embedding_manifest: Path
    reranker_manifest: Path
    rerank_cache: Path | None


class RetrievalDocsSearch:
    """Built once when the server starts; every search embeds the query and ranks it."""

    def __init__(
        self, settings: RetrievalSettings, index: dict[str, Any], retriever: Retriever,
        embed_client: httpx.AsyncClient, embedding: embed.EmbeddingSettings,
    ) -> None:
        self.settings = settings
        self.index = index
        self.retriever = retriever
        self.embed_client = embed_client
        self.embedding = embedding
        self.corpora = [corpus["name"] for corpus in index["corpora"]]

    @classmethod
    async def open(
        cls,
        settings: RetrievalSettings,
        embed_client: httpx.AsyncClient,
        qdrant_client: httpx.AsyncClient,
        rerank_client: httpx.AsyncClient | None,
    ) -> "RetrievalDocsSearch":
        """Refuses an embedding server or collection that does not match the index, as `rag ask` does."""
        index = read_index(settings.rag_dir, settings.collection)
        await describe_retrieval(index, embed_client, qdrant_client, settings.embedding_manifest, settings.collection)
        retriever, _ = await open_retriever(
            settings.strategy, index, settings.collection, qdrant_client, Tracer(),
            rerank_client, settings.reranker_manifest, settings.rerank_cache,
        )
        embedding = embed.EmbeddingSettings.for_model(index["embedding"]["model"])
        return cls(settings, index, retriever, embed_client, embedding)

    async def search(self, query: str, corpus: str | None, k: int) -> list[Passage]:
        tracer = Tracer()
        scope = "all" if corpus is None else "corpus"
        with tracer.span("rag.search") as root:
            vector = (await embed.embed(self.embed_client, self.embedding.model, self.embedding.query_prefix + query)).vector
            rankings = await self.retriever.rank(query, corpus or "", vector, self.settings.depth, [scope], tracer, root)
        return [
            Passage(
                rank=rank, score=hit.score, corpus=hit.payload["corpus"], doc_id=hit.payload["doc_id"],
                start=hit.payload["start"], end=hit.payload["end"],
                label=prompt.source_label(hit.payload["corpus"], hit.payload["path"], hit.payload["headings"]),
                text=hit.payload["text"],
            )
            for rank, hit in enumerate(rankings[scope][:k], start=1)
        ]

    def describe(self) -> dict[str, Any]:
        return {
            "collection": self.settings.collection,
            "index_run_id": self.index.get("index_run_id"),
            "corpora": self.corpora,
            "retrieval": retrieval_workload(self.settings.strategy, self.settings.depth, self.embedding),
            "rerank_cache": "on" if self.retriever.cache else "off",
        }


class UnavailableDocsSearch:
    """Stands in when the retrieval stack could not be opened; every search says why."""

    corpora: list[str] = []

    def __init__(self, reason: str) -> None:
        self.reason = reason

    async def search(self, query: str, corpus: str | None, k: int) -> list[Passage]:
        raise ToolFailure(f"the documentation index is unavailable: {self.reason}")

    def describe(self) -> dict[str, Any]:
        return {"unknown": f"retrieval unavailable: {self.reason}"}

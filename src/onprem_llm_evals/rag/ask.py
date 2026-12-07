"""Answer one question from the index: embed it, retrieve with a strategy,
take the top k, generate with citations.

Each ask is one run. The trace is one tree: `rag.ask` with the children
`rag.embed_query`, `rag.retrieve` (and `rag.rerank` when reranking), and
`chat.completions`, so the time spent in each stage is a span duration.

This module also holds what every retrieving command shares: the checks that
the embedding server and Qdrant match the index, and building a `Retriever`.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals.chat import ChatRequest, call, describe_server, sampling_options, request_result
from onprem_llm_evals.rag import embed, prompt, qdrant, rerank, stages
from onprem_llm_evals.rag.index import read_index
from onprem_llm_evals.rag.parse import Heading
from onprem_llm_evals.rag.questions import load_documents
from onprem_llm_evals.rag.strategies import POINT_FIELDS, Retriever, Strategy
from onprem_llm_evals.run_record import SCHEMA_VERSION, describe_client, new_run_dir, write_run
from onprem_llm_evals.trace import Tracer


# The pipeline `rag ask` and `rag eval-generation` default to: the best
# retrieval measured in ticket #7, `rag-paragraph` with hybrid + rerank,
# whose first stage ranks 200 passages per list.
DEFAULT_COLLECTION = "rag-paragraph"
DEFAULT_STRATEGY = "hybrid"
DEFAULT_DEPTH = 200


class IndexMismatch(Exception):
    pass


@dataclass(frozen=True)
class AskSettings:
    question: str
    k: int
    corpus: str | None
    rag_dir: Path
    collection: str
    model: str
    max_tokens: int
    temperature: float
    strategy: Strategy = Strategy()
    depth: int = DEFAULT_DEPTH
    repetition_penalty: float | None = None  # sent only when given
    source_label: str = prompt.DEFAULT_SOURCE_LABEL


def check_embedding_server(index: dict[str, Any], server: dict[str, Any]) -> None:
    """Refuse to embed a question with a different model than the one that built the index."""
    model = index["embedding"]["model"]
    served = server["endpoint"].get("models")
    if isinstance(served, list) and model not in [entry.get("id") for entry in served]:
        raise IndexMismatch(
            f"index was built with {model}; the embedding endpoint serves "
            f"{[entry.get('id') for entry in served]}"
        )
    built = index.get("embedding_server", {}).get("manifest", {}).get("model", {})
    now = server.get("manifest", {}).get("model", {})
    built_rev = built.get("snapshot", {}).get("revision") if isinstance(built, dict) else None
    now_rev = now.get("snapshot", {}).get("revision") if isinstance(now, dict) else None
    if built_rev and now_rev and built_rev != now_rev:
        raise IndexMismatch(
            f"index was built with {model} revision {built_rev}; the server runs {now_rev}"
        )


async def describe_retrieval(
    index: dict[str, Any],
    embed_client: httpx.AsyncClient,
    qdrant_client: httpx.AsyncClient,
    embedding_manifest: Path,
    collection: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The embedding server and Qdrant as they are now, refusing any mismatch with the index.

    Returns the `embedding_server` and `vector_db` blocks of a run record.
    """
    embedding_server, warning = await describe_server(embed_client, embedding_manifest)
    if warning:
        print(warning.replace("server manifest", "embedding server manifest"), file=sys.stderr)
    check_embedding_server(index, embedding_server)
    vector_db: dict[str, Any] = {
        "url_port": qdrant_client.base_url.port, **await qdrant.version(qdrant_client)
    }
    info = await qdrant.collection_info(qdrant_client, collection)
    vector_db["points_count"] = info.get("points_count")
    if info.get("points_count") != index["totals"]["points"]:
        raise IndexMismatch(
            f"collection {collection} has {info.get('points_count')} points; "
            f"the index description says {index['totals']['points']}; rebuild with `rag index`"
        )
    return embedding_server, vector_db


async def describe_reranker(client: httpx.AsyncClient, manifest: Path, model: str) -> dict[str, Any]:
    """The reranker server's facts, refusing one that does not serve the model."""
    server, warning = await describe_server(client, manifest)
    if warning:
        print(warning.replace("server manifest", "reranker server manifest"), file=sys.stderr)
    served = server["endpoint"].get("models")
    if not isinstance(served, list) or model not in [entry.get("id") for entry in served]:
        raise IndexMismatch(f"the reranker endpoint does not serve {model}; it reports {served}")
    return server


async def open_retriever(
    strategy: Strategy,
    index: dict[str, Any],
    collection: str,
    qdrant_client: httpx.AsyncClient,
    tracer: Tracer,
    rerank_client: httpx.AsyncClient | None = None,
    reranker_manifest: Path = rerank.DEFAULT_MANIFEST,
    rerank_cache: Path | None = None,
) -> tuple[Retriever, dict[str, Any]]:
    """A retriever for the strategy, and the run record's `environment` entries
    it adds (`reranker_server` when reranking).

    BM25 reads every point's payload once, in a `rag.read_points` span, and
    refuses a collection whose point count differs from the index's.
    """
    environment: dict[str, Any] = {}
    if strategy.reranker:
        if rerank_client is None:
            raise ValueError("a rerank strategy needs a reranker endpoint")
        environment["reranker_server"] = await describe_reranker(
            rerank_client, reranker_manifest, strategy.reranker.model
        )
    points: list[dict[str, Any]] = []
    if strategy.uses_bm25:
        with tracer.span("rag.read_points", attributes={"collection": collection}) as span:
            points = await qdrant.scroll_payloads(qdrant_client, collection, POINT_FIELDS)
            span.attributes["points"] = len(points)
        if len(points) != index["totals"]["points"]:
            raise IndexMismatch(
                f"read {len(points)} points from {collection}; the index description says "
                f"{index['totals']['points']}"
            )
    cache = None
    if strategy.reranker and rerank_cache is not None:
        cache = rerank.cache_for(rerank_cache, strategy.reranker.model, environment["reranker_server"]["manifest"])
    return Retriever(strategy, collection, qdrant_client, rerank_client, points, cache), environment


def retrieval_workload(
    strategy: Strategy, depth: int, embedding: embed.EmbeddingSettings
) -> dict[str, Any]:
    """The search settings every retrieving command records."""
    return {
        "depth": depth,
        "distance": qdrant.DISTANCE,
        "search_params": qdrant.SEARCH_PARAMS,
        "query_prefix": embedding.query_prefix,
        "strategy": strategy.describe(),
    }


def ranked_passages(hits: list[qdrant.Hit]) -> list[dict[str, Any]]:
    """Each hit's rank, point, score, and position; a reranked hit also keeps
    its first-stage rank and score."""
    return [
        {
            "rank": rank_number,
            "point_id": hit.point_id,
            "score": hit.score,
            "doc_id": hit.payload["doc_id"],
            "start": hit.payload["start"],
            "end": hit.payload["end"],
            "tokens": hit.payload.get("tokens"),
            **{key: hit.payload[key] for key in ("first_stage_rank", "first_stage_score") if key in hit.payload},
        }
        for rank_number, hit in enumerate(hits, start=1)
    ]


def document_headings(rag_dir: Path, collection: str, source_label: str) -> dict[str, tuple[Heading, ...]] | None:
    """Every document's headings, which the `covered` label needs; None for `start`, which reads none."""
    if source_label == "start":
        return None
    return {doc_id: document.headings for doc_id, document in load_documents(rag_dir, collection).items()}


def label(hit: qdrant.Hit, source_label: str = prompt.DEFAULT_SOURCE_LABEL,
          headings: dict[str, tuple[Heading, ...]] | None = None) -> str:
    """The label line of one source, by the named rule (prompt.SOURCE_LABELS)."""
    where = (hit.payload["corpus"], hit.payload["path"], hit.payload["headings"])
    if source_label == "start":
        return prompt.source_label(*where)
    if source_label != "covered" or headings is None:
        raise ValueError(f"source label {source_label!r} needs the documents' headings")
    opened = prompt.opened_sections(headings[hit.payload["doc_id"]], hit.payload["start"], hit.payload["end"])
    return prompt.covered_label(*where, opened)


def sources(hits: list[qdrant.Hit], source_label: str = prompt.DEFAULT_SOURCE_LABEL,
            headings: dict[str, tuple[Heading, ...]] | None = None) -> list[prompt.Source]:
    """The prompt's numbered sources, in rank order."""
    return [
        prompt.Source(number=rank, label=label(hit, source_label, headings), text=hit.payload["text"])
        for rank, hit in enumerate(hits, start=1)
    ]


def index_workload(index: dict[str, Any]) -> dict[str, Any]:
    """The parts of the index description that can change an answer.

    Build timings stay out, so `runs diff` of two asks shows settings only.
    """
    totals = index.get("totals", {})
    return {
        key: index.get(key)
        for key in (
            "index_run_id", "collection", "corpora", "parser", "chunker", "embedding", "vector_db",
        )
    } | {
        "counts": {key: totals.get(key) for key in ("documents", "chunks", "points")},
        "embedding_server_manifest": index.get("embedding_server", {}).get("manifest"),
    }


async def ask(
    settings: AskSettings,
    llm_client: httpx.AsyncClient,
    embed_client: httpx.AsyncClient,
    qdrant_client: httpx.AsyncClient,
    server_manifest: Path,
    embedding_manifest: Path,
    runs_dir: Path,
    rerank_client: httpx.AsyncClient | None = None,
    reranker_manifest: Path = rerank.DEFAULT_MANIFEST,
    rerank_cache: Path | None = None,
) -> int:
    if not 1 <= settings.k <= settings.depth:
        raise ValueError(f"k must be between 1 and the depth {settings.depth}, got {settings.k}")
    index = read_index(settings.rag_dir, settings.collection)
    corpora = [c["name"] for c in index["corpora"]]
    if settings.corpus is not None and settings.corpus not in corpora:
        raise IndexMismatch(f"corpus {settings.corpus!r} is not in the index; it has {corpora}")
    embedding = embed.EmbeddingSettings.for_model(index["embedding"]["model"])
    scope = "all" if settings.corpus is None else "corpus"
    headings = document_headings(settings.rag_dir, settings.collection, settings.source_label)

    tracer = Tracer()
    server, warning = await describe_server(llm_client, server_manifest)
    if warning:
        print(warning, file=sys.stderr)
    embedding_server, vector_db = await describe_retrieval(
        index, embed_client, qdrant_client, embedding_manifest, settings.collection
    )
    retriever, environment = await open_retriever(
        settings.strategy, index, settings.collection, qdrant_client, tracer,
        rerank_client, reranker_manifest, rerank_cache,
    )

    with tracer.span("rag.ask", attributes={"k": settings.k, "corpus": settings.corpus}) as root:
        with tracer.span("rag.embed_query", root, {"model": embedding.model}) as embed_span:
            query = await embed.embed(
                embed_client, embedding.model, embedding.query_prefix + settings.question
            )
            embed_span.attributes["tokens"] = query.tokens
        rankings = await retriever.rank(
            settings.question, settings.corpus or "", query.vector, settings.depth, [scope], tracer, root
        )
        hits = rankings[scope][: settings.k]
        _print_retrieved(settings, hits)
        request = ChatRequest(
            model=settings.model,
            messages=prompt.messages(settings.question, sources(hits, settings.source_label, headings)),
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
            stream=True,
            options=sampling_options(settings.repetition_penalty),
        )
        print("Answer:")
        result = await call(
            llm_client, request, tracer, lambda text: print(text, end="", flush=True), parent=root
        )
        print()

    cited = prompt.cited_numbers(result.content) if result.error is None else []
    if result.error:
        print(f"error: {result.error}", file=sys.stderr)
    _print_citations(hits, cited)
    trace = tracer.to_jsonl_records()
    durations = stages.durations(trace, next(span for span in trace if span["span_id"] == root.span_id))
    print("timings: " + "  ".join(f"{name}={value:.1f}" for name, value in durations.items()))

    record = {
        "schema_version": SCHEMA_VERSION,
        "command": "rag ask",
        "started_at": tracer.started_at(),
        "environment": {
            "client": describe_client(),
            "server": server,
            "embedding_server": embedding_server,
            "vector_db": vector_db,
            **environment,
        },
        "workload": {
            "question": settings.question,
            "index": index_workload(index),
            "retrieval": {
                "k": settings.k,
                "corpus": settings.corpus,
                **retrieval_workload(settings.strategy, settings.depth, embedding),
                **({"rerank_cache": "on" if retriever.cache else "off"} if settings.strategy.reranker else {}),
            },
            "prompt": prompt.describe(settings.source_label),
            "request": request.parameters(),
        },
        "results": {
            "query_tokens": query.tokens,
            "retrieved": [
                {**passage, "corpus": hit.payload["corpus"], "headings": hit.payload["headings"]}
                for passage, hit in zip(ranked_passages(hits), hits)
            ],
            "answer": result.content,
            "cited": cited,
            "cited_unknown": [n for n in cited if not 1 <= n <= len(hits)],
            "durations": durations,
            "requests": [request_result(result)],
            **({"rerank_cache": retriever.cache.describe()} if retriever.cache else {}),
        },
    }
    run_id, run_dir = new_run_dir(runs_dir, tracer)
    record = {"run_id": run_id, **record}
    write_run(run_dir, record, tracer)
    print(f"run_id={run_id} dir={run_dir}")
    return 1 if result.error else 0


def _locator(hit: qdrant.Hit) -> str:
    payload = hit.payload
    return f"{payload['doc_id']} [{payload['start']}:{payload['end']}]"


def _print_retrieved(settings: AskSettings, hits: list[qdrant.Hit]) -> None:
    scope = settings.corpus or "all corpora"
    print(f"Retrieved {len(hits)} of k={settings.k} from {scope} ({settings.strategy.label}):")
    for rank, hit in enumerate(hits, start=1):
        headings = " > ".join(hit.payload["headings"])
        print(f"[{rank}] score={hit.score:.4f}  {_locator(hit)}")
        if headings:
            print(f"    {headings}")
        for line in hit.payload["text"].strip().splitlines():
            print(f"    | {line}")
    print()


def _print_citations(hits: list[qdrant.Hit], cited: list[int]) -> None:
    print("Sources:")
    for rank, hit in enumerate(hits, start=1):
        mark = "cited" if rank in cited else "not cited"
        print(f"[{rank}] {mark}: {_locator(hit)}")
    for number in cited:
        if not 1 <= number <= len(hits):
            print(f"[{number}] cited, but there is no source {number}")


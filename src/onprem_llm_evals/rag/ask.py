"""Answer one question from the index: embed it, retrieve top-k, generate with citations.

Each ask is one run. The trace is one tree: `rag.ask` with the children
`rag.embed_query`, `rag.retrieve`, and `chat.completions`, so the time spent
in each stage is a span duration.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals.chat import ChatRequest, call, describe_server, request_result
from onprem_llm_evals.rag import embed, prompt, qdrant
from onprem_llm_evals.rag.index import read_index
from onprem_llm_evals.run_record import SCHEMA_VERSION, describe_client, new_run_dir, write_run
from onprem_llm_evals.trace import Span, Tracer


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


def _ms(span: Span) -> float:
    assert span.end_ns is not None
    return round((span.end_ns - span.start_ns) / 1e6, 1)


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
) -> int:
    index = read_index(settings.rag_dir, settings.collection)
    corpora = [c["name"] for c in index["corpora"]]
    if settings.corpus is not None and settings.corpus not in corpora:
        raise IndexMismatch(f"corpus {settings.corpus!r} is not in the index; it has {corpora}")
    embedding = embed.EmbeddingSettings.for_model(index["embedding"]["model"])

    tracer = Tracer()
    server, warning = await describe_server(llm_client, server_manifest)
    if warning:
        print(warning, file=sys.stderr)
    embedding_server, vector_db = await describe_retrieval(
        index, embed_client, qdrant_client, embedding_manifest, settings.collection
    )

    with tracer.span("rag.ask", attributes={"k": settings.k, "corpus": settings.corpus}) as root:
        with tracer.span("rag.embed_query", root, {"model": embedding.model}) as embed_span:
            query = await embed.embed(
                embed_client, embedding.model, embedding.query_prefix + settings.question
            )
            embed_span.attributes["tokens"] = query.tokens
        retrieve_attributes = {"k": settings.k, "corpus": settings.corpus, "exact": True}
        with tracer.span("rag.retrieve", root, retrieve_attributes) as retrieve_span:
            hits = await qdrant.search(
                qdrant_client, settings.collection, query.vector, settings.k, settings.corpus
            )
            retrieve_span.attributes["hits"] = len(hits)
        sources = [
            prompt.Source(
                number=rank,
                label=prompt.source_label(
                    hit.payload["corpus"], hit.payload["path"], hit.payload["headings"]
                ),
                text=hit.payload["text"],
            )
            for rank, hit in enumerate(hits, start=1)
        ]
        _print_retrieved(settings, hits)
        request = ChatRequest(
            model=settings.model,
            messages=prompt.messages(settings.question, sources),
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
            stream=True,
        )
        print("Answer:")
        result = await call(
            llm_client, request, tracer, lambda text: print(text, end="", flush=True), parent=root
        )
        print()

    generate_span = next(
        span for span in tracer.spans
        if span.parent_id == root.span_id and span.name == "chat.completions"
    )
    cited = prompt.cited_numbers(result.content) if result.error is None else []
    if result.error:
        print(f"error: {result.error}", file=sys.stderr)
    _print_citations(hits, cited)
    durations = {
        "embed_query_ms": _ms(embed_span),
        "retrieve_ms": _ms(retrieve_span),
        "generate_ms": _ms(generate_span),
        "total_ms": _ms(root),
    }
    print("timings: " + "  ".join(f"{name}={value}" for name, value in durations.items()))

    record = {
        "schema_version": SCHEMA_VERSION,
        "command": "rag ask",
        "started_at": tracer.started_at(),
        "environment": {
            "client": describe_client(),
            "server": server,
            "embedding_server": embedding_server,
            "vector_db": vector_db,
        },
        "workload": {
            "question": settings.question,
            "index": index_workload(index),
            "retrieval": {
                "k": settings.k,
                "corpus": settings.corpus,
                "distance": qdrant.DISTANCE,
                "search_params": qdrant.SEARCH_PARAMS,
                "query_prefix": embedding.query_prefix,
            },
            "prompt": {"template_sha256": prompt.TEMPLATE_SHA256, "template": prompt.TEMPLATE},
            "request": request.parameters(),
        },
        "results": {
            "query_tokens": query.tokens,
            "retrieved": [_hit_record(rank, hit) for rank, hit in enumerate(hits, start=1)],
            "answer": result.content,
            "cited": cited,
            "cited_unknown": [n for n in cited if not 1 <= n <= len(hits)],
            "durations": durations,
            "requests": [request_result(result)],
        },
    }
    run_id, run_dir = new_run_dir(runs_dir, tracer)
    record = {"run_id": run_id, **record}
    write_run(run_dir, record, tracer)
    print(f"run_id={run_id} dir={run_dir}")
    return 1 if result.error else 0


def _hit_record(rank: int, hit: qdrant.Hit) -> dict[str, Any]:
    payload = hit.payload
    return {
        "number": rank,
        "point_id": hit.point_id,
        "score": hit.score,
        "corpus": payload["corpus"],
        "doc_id": payload["doc_id"],
        "start": payload["start"],
        "end": payload["end"],
        "headings": payload["headings"],
        "tokens": payload.get("tokens"),
    }


def _locator(hit: qdrant.Hit) -> str:
    payload = hit.payload
    return f"{payload['doc_id']} [{payload['start']}:{payload['end']}]"


def _print_retrieved(settings: AskSettings, hits: list[qdrant.Hit]) -> None:
    scope = settings.corpus or "all corpora"
    print(f"Retrieved {len(hits)} of k={settings.k} from {scope} (exact cosine search):")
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


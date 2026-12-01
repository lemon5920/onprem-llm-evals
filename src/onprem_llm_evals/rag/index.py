"""Build the RAG index: parse, chunk, embed, and write every corpus into one collection.

The build is one run. Its run record names every setting that shapes the
index, its trace has a span per corpus and stage, and it writes
`.rag/<collection>/index.json`, which `rag ask` embeds in its own records.
`.rag/<collection>/documents/<corpus>.jsonl` holds each document's canonical
text and headings, the text that chunk offsets refer to.
"""

import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals.chat import describe_server
from onprem_llm_evals.load import percentile
from onprem_llm_evals.rag import embed, qdrant
from onprem_llm_evals.rag.chunk import Chunk, Chunker, chunk_document
from onprem_llm_evals.rag.corpus import Corpus, source_files
from onprem_llm_evals.rag.parse import Document, parse
from onprem_llm_evals.run_record import SCHEMA_VERSION, describe_client, new_run_dir, write_run
from onprem_llm_evals.trace import Span, Tracer

DEFAULT_RAG_DIR = Path(".rag")
DEFAULT_COLLECTION = "rag-baseline"
# `rag index` builds into a collection named after its chunker unless told
# otherwise, so a new chunker never overwrites the baseline by default.
CHUNKER_COLLECTIONS = {"fixed": DEFAULT_COLLECTION, "paragraph": "rag-paragraph", "heading": "rag-heading"}


def default_collection(chunker: str, min_size: int = 0) -> str:
    """The collection `rag index` builds into without `--collection`."""
    name = CHUNKER_COLLECTIONS[chunker]
    return f"{name}-min{min_size}" if min_size else name
INDEX_FILE = "index.json"
STAGES = ("parse", "chunk", "embed", "write")


def index_dir(rag_dir: Path, collection: str) -> Path:
    return rag_dir / collection


def read_index(rag_dir: Path, collection: str) -> dict[str, Any]:
    path = index_dir(rag_dir, collection) / INDEX_FILE
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"{path} not found; run `rag index` first") from None


@dataclass
class CorpusBuild:
    corpus: Corpus
    documents: int = 0
    chunks: int = 0
    source_chars: int = 0
    text_chars: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    chunk_chars: list[int] = field(default_factory=list)
    chunk_tokens: list[int] = field(default_factory=list)
    stage_ns: dict[str, int] = field(default_factory=lambda: dict.fromkeys(STAGES, 0))

    def summary(self) -> dict[str, Any]:
        return {
            **self.corpus.describe(),
            "documents": self.documents,
            "chunks": self.chunks,
            "source_chars": self.source_chars,
            "text_chars": self.text_chars,
            "dropped": dict(sorted(self.dropped.items())),
            "chunk_chars": distribution(self.chunk_chars),
            "chunk_tokens": distribution(self.chunk_tokens),
            "stage_ms": {stage: round(ns / 1e6, 1) for stage, ns in self.stage_ns.items()},
        }


def distribution(values: list[int]) -> dict[str, Any]:
    return {
        "n": len(values),
        "sum": sum(values),
        "min": min(values, default=None),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values, default=None),
    }


def payload(chunk: Chunk, document: Document, tokens: int) -> dict[str, Any]:
    return {
        "corpus": chunk.corpus,
        "doc_id": chunk.doc_id,
        "path": document.path,
        "title": document.title,
        "chunk_index": chunk.index,
        "start": chunk.start,
        "end": chunk.end,
        "headings": list(chunk.headings),
        "tokens": tokens,
        "text": chunk.text,
    }


def _document_record(document: Document) -> dict[str, Any]:
    return {
        "doc_id": document.doc_id,
        "corpus": document.corpus,
        "path": document.path,
        "title": document.title,
        "headings": [[h.start, h.level, h.title] for h in document.headings],
        "dropped": document.dropped,
        "text": document.text,
    }


@dataclass(frozen=True)
class IndexSettings:
    corpora: list[Corpus]
    chunker: Chunker
    embedding: embed.EmbeddingSettings
    corpora_dir: Path
    rag_dir: Path
    collection: str
    concurrency: int


async def build(
    settings: IndexSettings,
    embed_client: httpx.AsyncClient,
    qdrant_client: httpx.AsyncClient,
    embedding_manifest: Path,
    runs_dir: Path,
) -> tuple[str, dict[str, Any]]:
    """Build the collection from scratch. Returns the run id and the index description."""
    tracer = Tracer()
    # Read before the build, which takes minutes: the git state is the code that ran.
    client = describe_client()
    embedding_server, warning = await describe_server(embed_client, embedding_manifest)
    if warning:
        print(warning, file=sys.stderr)
    vector_db = {"url_port": qdrant_client.base_url.port, **await qdrant.version(qdrant_client)}
    probe = await embed.embed(embed_client, settings.embedding.model, "dimension probe")
    vector_size = len(probe.vector)
    await qdrant.recreate_collection(qdrant_client, settings.collection, vector_size)
    out_dir = index_dir(settings.rag_dir, settings.collection)
    (out_dir / "documents").mkdir(parents=True, exist_ok=True)

    builds: list[CorpusBuild] = []
    next_id = 0
    with tracer.span("rag.index", attributes={"collection": settings.collection}) as root:
        for corpus in settings.corpora:
            with tracer.span("rag.corpus", root, {"corpus": corpus.name}) as corpus_span:
                result = CorpusBuild(corpus)
                next_id = await _build_corpus(
                    settings, result, next_id, embed_client, qdrant_client, tracer, corpus_span
                )
            builds.append(result)
            _print_corpus(result)

    info = await qdrant.collection_info(qdrant_client, settings.collection)
    totals = {
        "documents": sum(b.documents for b in builds),
        "chunks": sum(b.chunks for b in builds),
        "points": info.get("points_count"),
        "stage_ms": {
            stage: round(sum(b.stage_ns[stage] for b in builds) / 1e6, 1) for stage in STAGES
        },
        "chunk_tokens": distribution([t for b in builds for t in b.chunk_tokens]),
    }
    description = {
        "collection": settings.collection,
        "corpora": [b.corpus.describe() for b in builds],
        "parser": {"module": "onprem_llm_evals.rag.parse", "formats": sorted({c.format for c in settings.corpora})},
        "chunker": settings.chunker.settings(),
        "embedding": {**settings.embedding.describe(), "vector_size": vector_size},
        "vector_db": {"distance": qdrant.DISTANCE, "vector_size": vector_size},
    }
    environment = {
        "client": client,
        "embedding_server": embedding_server,
        "vector_db": vector_db,
    }
    results = {
        "corpora": [b.summary() for b in builds],
        "totals": totals,
        "embedding_tokens_per_s": _rate(totals["chunk_tokens"]["sum"], totals["stage_ms"]["embed"]),
        "embedding_chunks_per_s": _rate(totals["chunks"], totals["stage_ms"]["embed"]),
    }
    record = {
        "schema_version": SCHEMA_VERSION,
        "command": "rag index",
        "started_at": tracer.started_at(),
        "environment": environment,
        "workload": {"index": description, "embedding_concurrency": settings.concurrency},
        "results": results,
    }
    run_id, run_dir = new_run_dir(runs_dir, tracer)
    record = {"run_id": run_id, **record}
    write_run(run_dir, record, tracer)

    index_file = {
        "index_run_id": run_id,
        "built_at": tracer.started_at(),
        **description,
        "embedding_server": embedding_server,
        "vector_db_server": vector_db,
        "totals": totals,
        "per_corpus": {b.corpus.name: {"documents": b.documents, "chunks": b.chunks} for b in builds},
    }
    (out_dir / INDEX_FILE).write_text(json.dumps(index_file, indent=2, ensure_ascii=False) + "\n")
    _print_totals(totals, results)
    print(f"run_id={run_id} dir={run_dir}")
    return run_id, index_file


def _rate(count: int, ms: float) -> float | None:
    return round(count / (ms / 1e3), 1) if ms else None


async def _build_corpus(
    settings: IndexSettings,
    result: CorpusBuild,
    next_id: int,
    embed_client: httpx.AsyncClient,
    qdrant_client: httpx.AsyncClient,
    tracer: Tracer,
    parent: Span,
) -> int:
    corpus = result.corpus
    with tracer.span("rag.parse", parent) as span:
        documents = [
            parse(corpus.name, rel, path.read_text(), corpus.format)
            for rel, path in source_files(corpus, settings.corpora_dir)
        ]
        documents_file = index_dir(settings.rag_dir, settings.collection) / "documents" / f"{corpus.name}.jsonl"
        with documents_file.open("w") as out:
            for document in documents:
                out.write(json.dumps(_document_record(document), ensure_ascii=False) + "\n")
        span.attributes["documents"] = len(documents)
    result.stage_ns["parse"] += span.end_ns - span.start_ns
    result.documents = len(documents)
    for document in documents:
        result.source_chars += document.source_chars
        result.text_chars += len(document.text)
        result.dropped.update(document.dropped)

    with tracer.span("rag.chunk", parent, settings.chunker.settings()) as span:
        by_id = {document.doc_id: document for document in documents}
        chunks = [c for document in documents for c in chunk_document(document, settings.chunker)]
        span.attributes["chunks"] = len(chunks)
    result.stage_ns["chunk"] += span.end_ns - span.start_ns
    result.chunks = len(chunks)

    for batch_start in range(0, len(chunks), qdrant.UPSERT_BATCH):
        batch = chunks[batch_start:batch_start + qdrant.UPSERT_BATCH]
        attributes = {"first_chunk": batch_start, "chunks": len(batch)}
        with tracer.span("rag.embed", parent, attributes) as span:
            texts = [settings.embedding.passage_prefix + chunk.text for chunk in batch]
            embeddings = await embed.embed_many(
                embed_client, settings.embedding.model, texts, settings.concurrency
            )
            span.attributes["tokens"] = sum(e.tokens for e in embeddings)
        result.stage_ns["embed"] += span.end_ns - span.start_ns
        with tracer.span("rag.write", parent, attributes) as span:
            points = [
                {
                    "id": next_id + offset,
                    "vector": embedding.vector,
                    "payload": payload(chunk, by_id[chunk.doc_id], embedding.tokens),
                }
                for offset, (chunk, embedding) in enumerate(zip(batch, embeddings, strict=True))
            ]
            await qdrant.upsert(qdrant_client, settings.collection, points)
        result.stage_ns["write"] += span.end_ns - span.start_ns
        next_id += len(batch)
        result.chunk_chars.extend(len(chunk.text) for chunk in batch)
        result.chunk_tokens.extend(e.tokens for e in embeddings)
        print(
            f"  {corpus.name}: embedded and wrote {batch_start + len(batch)}/{len(chunks)} chunks",
            file=sys.stderr,
        )
    return next_id


def _print_corpus(result: CorpusBuild) -> None:
    stages = "  ".join(f"{stage}={ns / 1e9:.1f}s" for stage, ns in result.stage_ns.items())
    tokens = distribution(result.chunk_tokens)
    print(
        f"{result.corpus.name}: documents={result.documents} chunks={result.chunks} "
        f"tokens_max={tokens['max']}  {stages}"
    )


def _print_totals(totals: dict[str, Any], results: dict[str, Any]) -> None:
    stages = "  ".join(f"{stage}={ms / 1e3:.1f}s" for stage, ms in totals["stage_ms"].items())
    print(
        f"total: documents={totals['documents']} chunks={totals['chunks']} "
        f"points={totals['points']}  {stages}"
    )
    print(
        f"embedding: {results['embedding_chunks_per_s']} chunks/s "
        f"{results['embedding_tokens_per_s']} tokens/s; "
        f"largest chunk {totals['chunk_tokens']['max']} tokens"
    )

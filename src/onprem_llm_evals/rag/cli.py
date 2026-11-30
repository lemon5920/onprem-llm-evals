"""`rag`: fetch the corpora, build the index, ask a question, verify the search."""

import argparse
import asyncio
import sys
from pathlib import Path

import httpx

from onprem_llm_evals import chat, server_manifest
from onprem_llm_evals.rag import embed, qdrant
from onprem_llm_evals.rag.ask import AskSettings, IndexMismatch, ask
from onprem_llm_evals.rag.chunk import FixedLengthChunker
from onprem_llm_evals.rag.corpus import (
    DEFAULT_CORPORA_DIR,
    DEFAULT_CORPORA_FILE,
    fetch,
    load_corpora,
    select,
)
from onprem_llm_evals.rag.index import (
    DEFAULT_COLLECTION,
    DEFAULT_RAG_DIR,
    IndexSettings,
    build,
    read_index,
)
from onprem_llm_evals.rag.verify import DEFAULT_QUESTIONS, verify
from onprem_llm_evals.run_record import DEFAULT_RUNS_DIR

DEFAULT_EMBEDDING_MANIFEST = Path(".server/embedding-manifest.json")
TIMEOUT = httpx.Timeout(300.0, connect=10.0)


def _client(base_url: str, transport: httpx.AsyncBaseTransport | None) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=base_url, timeout=TIMEOUT, transport=transport)


def _add_corpus_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corpora-file", type=Path, default=DEFAULT_CORPORA_FILE)
    parser.add_argument("--corpora-dir", type=Path, default=DEFAULT_CORPORA_DIR)


def _add_index_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rag-dir", type=Path, default=DEFAULT_RAG_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--qdrant-url", default=qdrant.DEFAULT_URL)
    parser.add_argument("--embedding-base-url", default=embed.DEFAULT_BASE_URL)
    parser.add_argument("--embedding-manifest", type=Path, default=DEFAULT_EMBEDDING_MANIFEST)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch_parser = commands.add_parser("fetch", help="check out each corpus at its pinned commit")
    _add_corpus_flags(fetch_parser)
    fetch_parser.add_argument("--corpus", action="append", help="repeatable; default: all")

    index_parser = commands.add_parser(
        "index", help="build the collection from scratch: parse, chunk, embed, write"
    )
    _add_corpus_flags(index_parser)
    _add_index_flags(index_parser)
    index_parser.add_argument("--corpus", action="append", help="repeatable; default: all")
    index_parser.add_argument("--chunk-size", type=int, default=1000)
    index_parser.add_argument("--chunk-overlap", type=int, default=200)
    index_parser.add_argument("--embedding-model", default=embed.DEFAULT_MODEL)
    index_parser.add_argument("--embedding-concurrency", type=int, default=embed.DEFAULT_CONCURRENCY)

    ask_parser = commands.add_parser("ask", help="retrieve passages and answer with citations")
    _add_index_flags(ask_parser)
    ask_parser.add_argument("question")
    ask_parser.add_argument("--corpus", help="retrieve from this corpus only")
    ask_parser.add_argument("-k", type=int, default=5)
    ask_parser.add_argument("--base-url", default=chat.DEFAULT_BASE_URL)
    ask_parser.add_argument("--model", default=chat.DEFAULT_MODEL)
    ask_parser.add_argument("--max-tokens", type=int, default=512)
    ask_parser.add_argument("--temperature", type=float, default=0.0)
    ask_parser.add_argument("--server-manifest", type=Path, default=server_manifest.DEFAULT_PATH)

    verify_parser = commands.add_parser(
        "verify-search",
        help="compare Qdrant's exact top-k with a brute-force search over the stored vectors",
    )
    _add_index_flags(verify_parser)
    verify_parser.add_argument("-k", type=int, default=10)
    verify_parser.add_argument(
        "--question", action="append",
        help="repeatable, as TEXT or CORPUS=TEXT; default: a built-in set of 8",
    )
    return parser


def main(argv: list[str] | None = None, transport: httpx.AsyncBaseTransport | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "fetch":
            return _fetch(args)
        return asyncio.run(_async_main(args, transport))
    except (FileNotFoundError, ValueError, RuntimeError, IndexMismatch) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _fetch(args: argparse.Namespace) -> int:
    for corpus in select(load_corpora(args.corpora_file), args.corpus):
        print(f"{corpus.name}: {fetch(corpus, args.corpora_dir)}")
    return 0


async def _async_main(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None) -> int:
    async with (
        _client(args.embedding_base_url, transport) as embed_client,
        _client(args.qdrant_url, transport) as qdrant_client,
    ):
        if args.command == "index":
            settings = IndexSettings(
                corpora=select(load_corpora(args.corpora_file), args.corpus),
                chunker=FixedLengthChunker(args.chunk_size, args.chunk_overlap),
                embedding=embed.EmbeddingSettings.for_model(args.embedding_model),
                corpora_dir=args.corpora_dir,
                rag_dir=args.rag_dir,
                collection=args.collection,
                concurrency=args.embedding_concurrency,
            )
            await build(settings, embed_client, qdrant_client, args.embedding_manifest, args.runs_dir)
            return 0
        if args.command == "ask":
            settings = AskSettings(
                question=args.question,
                k=args.k,
                corpus=args.corpus,
                rag_dir=args.rag_dir,
                collection=args.collection,
                model=args.model,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
            async with _client(args.base_url, transport) as llm_client:
                return await ask(
                    settings, llm_client, embed_client, qdrant_client,
                    args.server_manifest, args.embedding_manifest, args.runs_dir,
                )
        return await _verify(args, embed_client, qdrant_client)


async def _verify(
    args: argparse.Namespace, embed_client: httpx.AsyncClient, qdrant_client: httpx.AsyncClient
) -> int:
    index = read_index(args.rag_dir, args.collection)
    indexed = {corpus["name"] for corpus in index["corpora"]}
    if args.question:
        questions = []
        for raw in args.question:
            corpus, sep, text = raw.partition("=")
            questions.append((text, corpus) if sep and corpus in indexed else (raw, None))
    else:
        questions = [(text, corpus) for text, corpus in DEFAULT_QUESTIONS if corpus in indexed]
    settings = embed.EmbeddingSettings.for_model(index["embedding"]["model"])
    checks = await verify(
        questions, args.k, args.collection, settings.model, settings.query_prefix,
        embed_client, qdrant_client,
    )
    failed = [check for check in checks if not check.ok]
    print(f"{len(checks) - len(failed)} of {len(checks)} searches match the brute-force top-{args.k}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

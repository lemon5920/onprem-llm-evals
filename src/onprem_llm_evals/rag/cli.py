"""`rag`: fetch the corpora, build the index, ask a question, verify the search,
check the question bank, and evaluate retrieval against it."""

import argparse
import asyncio
import math
import sys
from pathlib import Path

import httpx

from onprem_llm_evals import chat, server_manifest
from onprem_llm_evals.rag import (
    bm25,
    chunk_stats,
    embed,
    eval_compare,
    generation_compare,
    generation_eval,
    judge,
    prompt,
    qdrant,
    questions,
    rerank,
    retrieval_eval,
    source_labels,
)
from onprem_llm_evals.rag.strategies import FIRST_STAGES, RRF_K, Strategy
from onprem_llm_evals.rag.ask import (
    DEFAULT_COLLECTION as PIPELINE_COLLECTION,
    DEFAULT_DEPTH as PIPELINE_DEPTH,
    DEFAULT_STRATEGY as PIPELINE_STRATEGY,
    AskSettings,
    IndexMismatch,
    ask,
)
from onprem_llm_evals.rag.chunk import CHUNKERS, make_chunker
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
    default_collection,
    read_index,
)
from onprem_llm_evals.rag.verify import DEFAULT_QUESTIONS, verify
from onprem_llm_evals.run_record import DEFAULT_RUNS_DIR

DEFAULT_EMBEDDING_MANIFEST = Path(".server/embedding-manifest.json")
TIMEOUT = httpx.Timeout(300.0, connect=10.0)


# Qdrant closes an idle keep-alive connection after about 5 s, the same as
# httpx's default expiry, so a request sent after a 5 s pause (a long rerank,
# an embedding batch) could go out on a connection the server is closing.
# Dropping idle connections sooner avoids that race.
LIMITS = httpx.Limits(keepalive_expiry=2.0)


def http_client(base_url: str, transport: httpx.AsyncBaseTransport | None) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=base_url, timeout=TIMEOUT, transport=transport, limits=LIMITS)


def _add_corpus_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corpora-file", type=Path, default=DEFAULT_CORPORA_FILE)
    parser.add_argument("--corpora-dir", type=Path, default=DEFAULT_CORPORA_DIR)


def add_index_flags(parser: argparse.ArgumentParser, collection: str | None = DEFAULT_COLLECTION) -> None:
    parser.add_argument("--rag-dir", type=Path, default=DEFAULT_RAG_DIR)
    parser.add_argument("--collection", default=collection)
    parser.add_argument("--qdrant-url", default=qdrant.DEFAULT_URL)
    parser.add_argument("--embedding-base-url", default=embed.DEFAULT_BASE_URL)
    parser.add_argument("--embedding-manifest", type=Path, default=DEFAULT_EMBEDDING_MANIFEST)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)


def add_strategy_flags(parser: argparse.ArgumentParser, first: str, rerank_on: bool) -> None:
    parser.add_argument("--strategy", choices=FIRST_STAGES, default=first, help=f"first-stage retrieval; default {first}")
    parser.add_argument(
        "--rerank", action=argparse.BooleanOptionalAction, default=rerank_on,
        help=f"rerank the first stage's top N (dense or hybrid); default {'on' if rerank_on else 'off'}",
    )
    parser.add_argument("--rerank-top", type=int, default=rerank.DEFAULT_TOP)
    parser.add_argument("--rrf-k", type=int, default=RRF_K, help="hybrid: the reciprocal rank fusion constant")
    parser.add_argument("--bm25-k1", type=float, default=bm25.K1)
    parser.add_argument("--bm25-b", type=float, default=bm25.B)
    parser.add_argument("--reranker-base-url", default=rerank.DEFAULT_BASE_URL)
    parser.add_argument("--reranker-model", default=rerank.DEFAULT_MODEL)
    parser.add_argument("--reranker-manifest", type=Path, default=rerank.DEFAULT_MANIFEST)
    parser.add_argument("--rerank-cache", type=Path, default=rerank.DEFAULT_CACHE,
                        help="scores of pairs already scored by the same model, revision, and dtype")
    parser.add_argument("--no-rerank-cache", action="store_true", help="score every pair on the server")


def strategy_from_args(args: argparse.Namespace) -> Strategy:
    return Strategy(
        first=args.strategy,
        reranker=rerank.Settings(args.reranker_model, args.rerank_top) if args.rerank else None,
        bm25_settings=bm25.Settings(args.bm25_k1, args.bm25_b),
        rrf_k=args.rrf_k,
    )


def _repetition_penalty(value: str) -> float | None:
    """A positive finite number, or `server` for none (the request leaves the field out)."""
    if value == chat.SERVER_DEFAULT:
        return None
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number or {chat.SERVER_DEFAULT!r}, got {value!r}") from None
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive finite number, got {value}")
    return number


def _add_repetition_penalty_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--repetition-penalty", type=_repetition_penalty, default=chat.DEFAULT_REPETITION_PENALTY,
        metavar="FLOAT|server",
        help=f"repetition_penalty sent with every request (default: {chat.DEFAULT_REPETITION_PENALTY}); "
             f"'{chat.SERVER_DEFAULT}' sends none, so the server's default applies, as before 2026-12-05 (vLLM "
             "takes it from the model's generation_config.json, which the server manifest records)",
    )


def _add_generation_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", default=chat.DEFAULT_BASE_URL)
    parser.add_argument("--model", default=chat.DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=generation_eval.DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    _add_repetition_penalty_flag(parser)
    parser.add_argument(
        "--source-label", choices=list(prompt.SOURCE_LABELS), default=prompt.DEFAULT_SOURCE_LABEL,
        help="each source's label line: 'start', the heading path where the passage starts (the default, as "
             "before the choice); 'covered', that path then the sections that begin inside the passage",
    )
    parser.add_argument("--server-manifest", type=Path, default=server_manifest.DEFAULT_PATH)
    parser.add_argument(
        "--depth", type=int, default=PIPELINE_DEPTH,
        help=f"passages each first-stage list ranks before fusion and rerank; default {PIPELINE_DEPTH}",
    )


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
    add_index_flags(index_parser, collection=None)
    index_parser.add_argument("--corpus", action="append", help="repeatable; default: all")
    index_parser.add_argument("--chunker", choices=CHUNKERS, default="fixed")
    index_parser.add_argument(
        "--chunk-size", type=int, default=1000,
        help="characters per window (fixed) or the most per chunk (paragraph, heading)",
    )
    index_parser.add_argument("--chunk-overlap", type=int, help="fixed only; default 200")
    index_parser.add_argument(
        "--min-chunk-size", type=int, default=0,
        help="heading only: merge chunks shorter than this into an allowed neighbour; default 0 (off)",
    )
    index_parser.add_argument("--embedding-model", default=embed.DEFAULT_MODEL)
    index_parser.add_argument("--embedding-concurrency", type=int, default=embed.DEFAULT_CONCURRENCY)

    ask_parser = commands.add_parser("ask", help="retrieve passages and answer with citations")
    add_index_flags(ask_parser, collection=PIPELINE_COLLECTION)
    ask_parser.add_argument("question")
    ask_parser.add_argument("--corpus", help="retrieve from this corpus only")
    ask_parser.add_argument("-k", type=int, default=generation_eval.DEFAULT_K)
    _add_generation_flags(ask_parser)
    add_strategy_flags(ask_parser, PIPELINE_STRATEGY, rerank_on=True)

    verify_parser = commands.add_parser(
        "verify-search",
        help="compare Qdrant's exact top-k with a brute-force search over the stored vectors",
    )
    add_index_flags(verify_parser)
    verify_parser.add_argument("-k", type=int, default=10)
    verify_parser.add_argument(
        "--question", action="append",
        help="repeatable, as TEXT or CORPUS=TEXT; default: a built-in set of 8",
    )
    stats_parser = commands.add_parser(
        "chunk-stats",
        help="chunk length and token distributions per corpus, read from Qdrant; checks the stored chunks",
    )
    stats_parser.add_argument("--rag-dir", type=Path, default=DEFAULT_RAG_DIR)
    stats_parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    stats_parser.add_argument("--qdrant-url", default=qdrant.DEFAULT_URL)

    questions_parser = commands.add_parser("questions", help="validate or resolve the question bank")
    question_commands = questions_parser.add_subparsers(dest="questions_command", required=True)
    for name, text in (
        ("check", "validate the bank against the index's canonical texts; exit 1 on any problem"),
        ("resolve", "fill missing span offsets from their quotes and copy answers onto variants"),
    ):
        sub = question_commands.add_parser(name, help=text)
        sub.add_argument("--bank", type=Path, default=questions.DEFAULT_BANK)
        if name == "check":
            sub.add_argument("--facts", type=Path,
                             help=f"the key facts file, checked against the bank; default: {questions.FACTS_NAME} next to the bank")
            sub.add_argument("--labels", type=Path,
                             help=f"the judge's labelled set, checked against the bank and the facts; default: {judge.LABELS_NAME} next to the bank")
        sub.add_argument("--rag-dir", type=Path, default=DEFAULT_RAG_DIR)
        sub.add_argument("--collection", default=DEFAULT_COLLECTION)

    eval_parser = commands.add_parser(
        "eval-retrieval", help="score retrieval against the question bank and write a run record"
    )
    add_index_flags(eval_parser)
    eval_parser.add_argument("--bank", type=Path, default=questions.DEFAULT_BANK)
    eval_parser.add_argument("--depth", type=int, default=retrieval_eval.DEFAULT_DEPTH)
    add_strategy_flags(eval_parser, "dense", rerank_on=False)
    eval_parser.add_argument(
        "--gold", choices=list(retrieval_eval.GOLD), default=retrieval_eval.DEFAULT_GOLD,
        help="answer spans to score against: direct (the primary gold set) or all",
    )

    report_parser = commands.add_parser(
        "eval-report", help="print a retrieval eval run's tables, recomputed from its rankings"
    )
    report_parser.add_argument("run_id")
    report_parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    report_parser.add_argument(
        "--gold", choices=list(retrieval_eval.GOLD), default=retrieval_eval.DEFAULT_GOLD,
        help="answer spans to score against: direct (the primary gold set) or all",
    )
    report_parser.add_argument("-k", type=int, action="append", help="repeatable; default: the run's ks")

    compare_parser = commands.add_parser(
        "eval-compare", help="put retrieval eval runs on the same bank side by side"
    )
    compare_parser.add_argument("run_id", nargs="+")
    compare_parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    compare_parser.add_argument(
        "--gold", choices=list(retrieval_eval.GOLD), default=retrieval_eval.DEFAULT_GOLD,
        help="answer spans to score against: direct (the primary gold set) or all",
    )
    compare_parser.add_argument("-k", type=int, action="append", help="repeatable; default: 1 3 5 10 20")

    agree_parser = commands.add_parser(
        "eval-agree",
        help="compare two runs of one retrieval configuration (e.g. on two machines) ranking by ranking",
    )
    agree_parser.add_argument("run_a")
    agree_parser.add_argument("run_b")
    agree_parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    agree_parser.add_argument(
        "--gold", choices=list(retrieval_eval.GOLD), default=retrieval_eval.DEFAULT_GOLD,
        help="answer spans to score against: direct (the primary gold set) or all",
    )

    paired_parser = commands.add_parser(
        "eval-paired", help="compare two retrieval eval runs on the same bank question by question"
    )
    paired_parser.add_argument("run_a")
    paired_parser.add_argument("run_b")
    paired_parser.add_argument("-k", type=int, default=5)
    paired_parser.add_argument("--budget", type=int, default=5000, help="characters")
    paired_parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    paired_parser.add_argument(
        "--gold", choices=list(retrieval_eval.GOLD), default=retrieval_eval.DEFAULT_GOLD,
        help="answer spans to score against: direct (the primary gold set) or all",
    )

    misses_parser = commands.add_parser(
        "eval-misses", help="list the questions a retrieval eval run missed at k"
    )
    misses_parser.add_argument("run_id")
    misses_parser.add_argument("--scope", choices=list(retrieval_eval.SCOPES), default="corpus")
    misses_parser.add_argument("-k", type=int, default=5)
    misses_parser.add_argument("--criterion", choices=list(retrieval_eval.CRITERIA), default="strict")
    misses_parser.add_argument("--corpus", action="append", help="repeatable; default: all")
    misses_parser.add_argument("--excerpt", type=int, default=240, help="characters of each passage to print")
    misses_parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    misses_parser.add_argument(
        "--gold", choices=list(retrieval_eval.GOLD), default=retrieval_eval.DEFAULT_GOLD,
        help="answer spans to score against: direct (the primary gold set) or all",
    )
    misses_parser.add_argument("--rag-dir", type=Path, default=DEFAULT_RAG_DIR)
    generation_parser = commands.add_parser(
        "eval-generation", help="answer every bank question with the pipeline and write one run record"
    )
    add_index_flags(generation_parser, collection=PIPELINE_COLLECTION)
    generation_parser.add_argument("--bank", type=Path, default=questions.DEFAULT_BANK)
    generation_parser.add_argument("-k", type=int, default=generation_eval.DEFAULT_K, help="passages given to the model")
    generation_parser.add_argument("--scope", choices=list(retrieval_eval.SCOPES), default=generation_eval.DEFAULT_SCOPE)
    _add_generation_flags(generation_parser)
    add_strategy_flags(generation_parser, PIPELINE_STRATEGY, rerank_on=True)

    generation_report_parser = commands.add_parser(
        "eval-generation-report", help="print a generation eval run's checks, hit table, and stage table"
    )
    generation_report_parser.add_argument("run_id")
    generation_report_parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    generation_report_parser.add_argument(
        "--wording", action="store_true",
        help="also list, per zh-TW question, the Simplified characters and mainland terms each table finds",
    )
    labels_parser = commands.add_parser(
        "eval-labels",
        help="offline: whether each source label names the section its answer is in, and what --source-label "
             "covered would change, for a generation run",
    )
    labels_parser.add_argument("run_id")
    labels_parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    labels_parser.add_argument("--rag-dir", type=Path, default=DEFAULT_RAG_DIR)
    labels_parser.add_argument("--examples", type=int, default=0, help="show this many mismatches per corpus")
    labels_parser.add_argument("--list", choices=list(source_labels.RULES), help="list the mismatched question ids by this rule")
    generation_compare_parser = commands.add_parser(
        "eval-generation-compare",
        help="two generation runs of the same bank side by side: answers, judged outcomes, decode time",
    )
    generation_compare_parser.add_argument("run_a")
    generation_compare_parser.add_argument("run_b")
    generation_compare_parser.add_argument("--judge-a", help="a judge run of run_a; with --judge-b, compare outcomes")
    generation_compare_parser.add_argument("--judge-b", help="a judge run of run_b")
    generation_compare_parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)

    answers_parser = commands.add_parser(
        "eval-answers", help="list the answers of a generation eval run in one cell, with trace ids"
    )
    answers_parser.add_argument("run_id")
    answers_parser.add_argument("--corpus")
    answers_parser.add_argument("--language", choices=list(questions.LANGUAGES))
    answers_parser.add_argument("--hit", choices=["yes", "no"], help="whether the k passages contain a gold span")
    answers_parser.add_argument("--gold", choices=list(retrieval_eval.GOLD), default=retrieval_eval.DEFAULT_GOLD)
    answers_parser.add_argument(
        "--check", action="append", default=[],
        help=f"repeatable NAME=true|false; NAME one of {list(generation_eval.CHECKS)}",
    )
    answers_parser.add_argument("--trace", action="store_true", help="print each question's span tree")
    answers_parser.add_argument("--judge", help="a judge run of this generation run: print its verdicts")
    answers_parser.add_argument("--outcome", choices=list(judge.OUTCOMES), help="with --judge: only this outcome")
    answers_parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    judge_parser = commands.add_parser(
        "eval-judge", help="judge every answer of a generation run against the key facts with an LLM"
    )
    judge_parser.add_argument("generation_run")
    judge_parser.add_argument("--facts", type=Path, default=Path("questions") / questions.FACTS_NAME)
    judge_parser.add_argument("--base-url", default=chat.DEFAULT_BASE_URL)
    judge_parser.add_argument("--model", required=True, help="the judge model, as the server names it")
    judge_parser.add_argument("--max-tokens", type=int, default=judge.DEFAULT_MAX_TOKENS)
    _add_repetition_penalty_flag(judge_parser)
    judge_parser.add_argument(
        "--control", type=Path,
        help=f"also judge these mismatched pairs, whose right verdict is not_stated, e.g. questions/{judge.CONTROL_NAME}",
    )
    judge_parser.add_argument("--server-manifest", type=Path, default=server_manifest.DEFAULT_PATH)
    judge_parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)

    judge_report_parser = commands.add_parser(
        "eval-judge-report", help="a judge run's outcome-by-retrieval table, its calibration, and its repeatability"
    )
    judge_report_parser.add_argument("run_id")
    judge_report_parser.add_argument(
        "--labels", type=Path, help=f"score the judge against this labelled set, e.g. questions/{judge.LABELS_NAME}"
    )
    judge_report_parser.add_argument("--against", help="another judge run of the same answers: count repeats")
    judge_report_parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    return parser


def main(argv: list[str] | None = None, transport: httpx.AsyncBaseTransport | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "fetch":
            return _fetch(args)
        if args.command == "questions":
            return _questions(args)
        if args.command == "eval-report":
            return retrieval_eval.print_report(args.runs_dir, args.run_id, args.k, args.gold)
        if args.command == "eval-compare":
            return eval_compare.print_compare(args.runs_dir, args.run_id, args.k, args.gold)
        if args.command == "eval-agree":
            return eval_compare.print_agree(args.runs_dir, args.run_a, args.run_b, args.gold)
        if args.command == "eval-paired":
            return eval_compare.print_paired(args.runs_dir, args.run_a, args.run_b, args.k, args.budget, args.gold)
        if args.command == "eval-misses":
            return retrieval_eval.print_misses(
                args.runs_dir, args.rag_dir, args.run_id, args.scope, args.k, args.criterion,
                args.corpus, args.excerpt, args.gold,
            )
        if args.command == "eval-generation-compare":
            return generation_compare.print_compare(args.runs_dir, args.run_a, args.run_b, args.judge_a, args.judge_b)
        if args.command == "eval-labels":
            record = generation_eval.read_generation_run(args.runs_dir, args.run_id)
            documents = questions.load_documents(args.rag_dir, record["workload"]["index"]["collection"])
            print(f"run {args.run_id}: source label {generation_eval.source_label_name(record)}")
            for line in source_labels.report(record, documents, args.examples):
                print(line)
            if args.list:
                print(f"\nmismatched questions ({args.list}): " +
                      ", ".join(source_labels.mismatch_ids(record, documents, args.list)))
            return 0
        if args.command == "eval-generation-report":
            return generation_eval.print_report(args.runs_dir, args.run_id, args.wording)
        if args.command == "eval-answers":
            hit = None if args.hit is None else args.hit == "yes"
            if args.outcome and not args.judge:
                raise ValueError("--outcome needs --judge")
            judged = judge.outcomes_by_id(args.runs_dir, args.judge, args.run_id) if args.judge else None
            return generation_eval.print_answers(
                args.runs_dir, args.run_id, args.corpus, args.language, hit, args.gold, args.check, args.trace,
                judged, args.outcome,
            )
        if args.command == "eval-judge-report":
            return judge.print_report(args.runs_dir, args.run_id, args.labels, args.against)
        if args.command == "eval-judge":
            return asyncio.run(_judge(args, transport))
        if args.command == "chunk-stats":
            return asyncio.run(_chunk_stats(args, transport))
        return asyncio.run(_async_main(args, transport))
    except retrieval_eval.InvalidBank as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (
        FileNotFoundError, ValueError, RuntimeError, IndexMismatch, eval_compare.BankMismatch, rerank.RerankError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _fetch(args: argparse.Namespace) -> int:
    for corpus in select(load_corpora(args.corpora_file), args.corpus):
        print(f"{corpus.name}: {fetch(corpus, args.corpora_dir)}")
    return 0


def _questions(args: argparse.Namespace) -> int:
    entries = questions.read_bank(args.bank)
    documents = questions.load_documents(args.rag_dir, args.collection)
    if args.questions_command == "resolve":
        errors = questions.resolve(entries, documents)
        questions.write_bank(args.bank, entries)
        for error in errors:
            print(error, file=sys.stderr)
        print(f"{args.bank}: {len(entries)} entries, {len(errors)} span(s) not resolved")
        return 1 if errors else 0
    problems = questions.check(entries, documents)
    for problem in problems:
        print(problem)
    spans = [span for entry in entries for span in entry.get("answers") or []]
    print(
        f"{args.bank}: {len(entries)} entries, {len(spans)} spans, "
        f"{len(problems)} problem(s) against {args.collection}"
    )
    facts_path = args.facts or args.bank.with_name(questions.FACTS_NAME)
    fact_problems = []
    if facts_path.exists() or args.facts:
        facts = questions.read_facts(facts_path)
        fact_problems = questions.check_facts(facts, entries)
        for problem in fact_problems:
            print(problem)
        print(
            f"{facts_path}: {len(facts)} questions, {sum(len(line.get('facts') or []) for line in facts)} facts, "
            f"{len(fact_problems)} problem(s) against {args.bank}"
        )
    else:
        print(f"{facts_path}: no key facts file; not checked")
    labels_path = args.labels or args.bank.with_name(judge.LABELS_NAME)
    label_problems = []
    if (labels_path.exists() or args.labels) and facts_path.exists():
        labels = judge.read_labels(labels_path)
        facts, _ = judge.read_facts(facts_path)
        label_problems = judge.check_labels(labels, facts, entries)
        for problem in label_problems:
            print(problem)
        print(
            f"{labels_path}: {len({line.get('id') for line in labels})} answers, {len(labels)} labelled facts, "
            f"{len(label_problems)} problem(s) against {args.bank} and {facts_path}"
        )
    else:
        print(f"{labels_path}: no judge labels file; not checked")
    control_path = args.bank.with_name(judge.CONTROL_NAME)
    control_problems = []
    if control_path.exists() and facts_path.exists():
        control = judge.read_labels(control_path)
        facts, _ = judge.read_facts(facts_path)
        control_problems = judge.check_control(control, facts, entries)
        for problem in control_problems:
            print(problem)
        print(f"{control_path}: {len(control)} control pairs, {len(control_problems)} problem(s)")
    return 1 if problems or fact_problems or label_problems or control_problems else 0


async def _judge(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None) -> int:
    settings = judge.JudgeSettings(
        generation_run=args.generation_run, facts=args.facts, model=args.model, max_tokens=args.max_tokens,
        control=args.control, repetition_penalty=args.repetition_penalty,
    )
    async with http_client(args.base_url, transport) as client:
        return await judge.judge(settings, client, args.server_manifest, args.runs_dir)


async def _chunk_stats(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None) -> int:
    async with http_client(args.qdrant_url, transport) as qdrant_client:
        stats = await chunk_stats.chunk_stats(args.rag_dir, args.collection, qdrant_client)
    for line in chunk_stats.report(stats):
        print(line)
    found = chunk_stats.problems(stats)
    for problem in found:
        print(f"problem: {problem}")
    return 1 if found else 0


async def _async_main(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None) -> int:
    async with (
        http_client(args.embedding_base_url, transport) as embed_client,
        http_client(args.qdrant_url, transport) as qdrant_client,
    ):
        if args.command == "index":
            settings = IndexSettings(
                corpora=select(load_corpora(args.corpora_file), args.corpus),
                chunker=make_chunker(args.chunker, args.chunk_size, args.chunk_overlap, args.min_chunk_size),
                embedding=embed.EmbeddingSettings.for_model(args.embedding_model),
                corpora_dir=args.corpora_dir,
                rag_dir=args.rag_dir,
                collection=args.collection or default_collection(args.chunker, args.min_chunk_size),
                concurrency=args.embedding_concurrency,
            )
            await build(settings, embed_client, qdrant_client, args.embedding_manifest, args.runs_dir)
            return 0
        if args.command in ("ask", "eval-retrieval", "eval-generation"):
            strategy = strategy_from_args(args)
            async with http_client(args.reranker_base_url, transport) as rerank_client:
                reranking = (
                    rerank_client if strategy.reranker else None,
                    args.reranker_manifest,
                    None if args.no_rerank_cache else args.rerank_cache,
                )
                if args.command == "eval-retrieval":
                    settings = retrieval_eval.EvalSettings(
                        bank=args.bank, rag_dir=args.rag_dir, collection=args.collection, depth=args.depth,
                        gold=args.gold, strategy=strategy,
                    )
                    return await retrieval_eval.evaluate(
                        settings, embed_client, qdrant_client, args.embedding_manifest, args.runs_dir, *reranking
                    )
                async with http_client(args.base_url, transport) as llm_client:
                    if args.command == "ask":
                        settings = AskSettings(
                            question=args.question, k=args.k, corpus=args.corpus, rag_dir=args.rag_dir,
                            collection=args.collection, model=args.model, max_tokens=args.max_tokens,
                            temperature=args.temperature, strategy=strategy, depth=args.depth,
                            repetition_penalty=args.repetition_penalty, source_label=args.source_label,
                        )
                        return await ask(
                            settings, llm_client, embed_client, qdrant_client,
                            args.server_manifest, args.embedding_manifest, args.runs_dir, *reranking,
                        )
                    settings = generation_eval.GenerationSettings(
                        bank=args.bank, rag_dir=args.rag_dir, collection=args.collection, model=args.model,
                        strategy=strategy, k=args.k, scope=args.scope, depth=args.depth,
                        max_tokens=args.max_tokens, temperature=args.temperature,
                        repetition_penalty=args.repetition_penalty, source_label=args.source_label,
                    )
                    return await generation_eval.evaluate(
                        settings, llm_client, embed_client, qdrant_client,
                        args.server_manifest, args.embedding_manifest, args.runs_dir, *reranking,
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

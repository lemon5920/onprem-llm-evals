"""Retrieval eval: score the index against the question bank.

Each question is embedded once and searched to a fixed depth in two scopes:
`corpus` (filtered to the question's corpus) and `all` (no filter). The run
record keeps every question's ranking as `(rank, point_id, score, doc_id,
start, end, tokens)` next to its answer spans, so recall at any k up to the
depth, and the list of misses, can be recomputed later without a server.

Headline numbers count English originals only: a zh-TW variant shares its
original's answers, so counting both would count that question twice. The
variants are compared with their originals in a paired table instead.

This is a quality eval. Stage durations are in the trace only.
"""

import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals.chat import describe_server
from onprem_llm_evals.rag import embed, qdrant, questions, rerank, score
from onprem_llm_evals.rag.ask import IndexMismatch, describe_retrieval, index_workload
from onprem_llm_evals.rag.strategies import POINT_FIELDS, Retriever, Strategy
from onprem_llm_evals.rag.index import read_index
from onprem_llm_evals.run_record import SCHEMA_VERSION, describe_client, new_run_dir, read_run, write_run
from onprem_llm_evals.trace import Tracer

COMMAND = "rag eval-retrieval"
DEFAULT_DEPTH = 20
SCOPES = {
    "corpus": "retrieval filtered to the question's corpus",
    "all": "retrieval over every corpus, no filter",
}
CRITERIA = {
    "strict": "some answer span lies entirely inside the union of the top-k passages from its document",
    "loose": "some top-k passage overlaps some answer span by at least one character",
}
BUDGET = (
    "strict hit within the longest prefix of the ranking whose passages total at most B characters; "
    "depth_limited counts questions whose whole ranking fit, so the depth, not B, ended the prefix"
)
MRR = (
    f"mean of 1/rank, where rank is the smallest k that is a hit; 0 when no hit within "
    f"the top {score.MRR_CUTOFF}"
)
GOLD = {
    "direct": "only the answer spans graded direct: the span alone states the answer",
    "all": "every answer span, graded direct or indirect",
}
DEFAULT_GOLD = "direct"
BREAKDOWNS = ("type", "names_api")
HEADLINE = "English originals only (variant_of is null); zh-TW variants appear only in the paired table"
PAIRED = (
    "strict hits of each English original and its zh-TW variant, per scope and k: "
    "both hit, English only, zh-TW only, neither"
)
PAIR_OUTCOMES = ("both", "en_only", "zh_only", "neither")
ALL = "all"


class InvalidBank(Exception):
    pass


@dataclass(frozen=True)
class EvalSettings:
    bank: Path
    rag_dir: Path
    collection: str
    depth: int = DEFAULT_DEPTH
    gold: str = DEFAULT_GOLD
    strategy: Strategy = Strategy()


def with_gold(results: list[dict[str, Any]], gold: str) -> list[dict[str, Any]]:
    """The questions with their answers cut down to the gold set.

    Every score is computed from what this returns, so a table always says
    which gold it used. A run whose spans carry no grade can only be scored
    against `all`."""
    if gold not in GOLD:
        raise ValueError(f"unknown gold set {gold!r}; known: {list(GOLD)}")
    if gold == "all":
        return results
    ungraded = [q["id"] for q in results if any("grade" not in span for span in q["answers"])]
    if ungraded:
        raise ValueError(
            f"{len(ungraded)} questions (e.g. {ungraded[0]}) have spans without a grade; "
            "this run predates span grades, so score it with --gold all"
        )
    return [{**q, "answers": [span for span in q["answers"] if span["grade"] == "direct"]} for q in results]


def gold_line(gold: str) -> str:
    return f"gold={gold}: {GOLD[gold]}"


def _passages(items: Sequence[dict[str, Any]]) -> list[score.Passage]:
    return [score.Passage(item["doc_id"], item["start"], item["end"]) for item in items]


def rank(question: dict[str, Any], scope: str, criterion: str) -> int | None:
    """Recomputed from the stored ranking, never read from a stored rank."""
    ranking = question["scopes"][scope]["ranking"]
    return score.RANKERS[criterion](_passages(question["answers"]), _passages(ranking))


def _corpora(results: list[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(question["corpus"] for question in results))


def originals(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [q for q in results if q["variant_of"] is None]


def groups(results: list[dict[str, Any]]) -> Iterator[tuple[str, str | None, str | None, list[dict[str, Any]]]]:
    """`(corpus, dimension, value, questions)` over English originals: each corpus
    and all corpora, then each breakdown value within each corpus and within all."""
    results = originals(results)
    corpora = _corpora(results)
    for corpus in [*corpora, ALL]:
        yield corpus, None, None, [q for q in results if corpus in (ALL, q["corpus"])]
    for dimension in BREAKDOWNS:
        values = sorted({str(q[dimension]).lower() for q in results})
        for value in values:
            for corpus in [*corpora, ALL]:
                members = [
                    q for q in results
                    if corpus in (ALL, q["corpus"]) and str(q[dimension]).lower() == value
                ]
                if members:
                    yield corpus, dimension, value, members


def metrics(results: list[dict[str, Any]], ks: Sequence[int]) -> list[dict[str, Any]]:
    rows = []
    for scope in SCOPES:
        for criterion in CRITERIA:
            for corpus, dimension, value, members in groups(results):
                ranks = [rank(q, scope, criterion) for q in members]
                rows.append({
                    "scope": scope, "criterion": criterion, "corpus": corpus,
                    "dimension": dimension, "value": value, **score.summarize(ranks, ks),
                })
    return rows


def context(results: list[dict[str, Any]], ks: Sequence[int]) -> list[dict[str, Any]]:
    rows = []
    for scope in SCOPES:
        for corpus, dimension, _, members in groups(results):
            if dimension is not None:
                continue
            sizes = [
                [(item["end"] - item["start"], item.get("tokens")) for item in q["scopes"][scope]["ranking"]]
                for q in members
            ]
            rows.append({
                "scope": scope, "corpus": corpus, "n": len(members),
                "top_k": [score.context_cost(sizes, k) for k in ks],
            })
    return rows


def hit_at_k(question: dict[str, Any], scope: str, k: int) -> bool:
    found = rank(question, scope, "strict")
    return found is not None and found <= k


def within_budget(question: dict[str, Any], scope: str, budget: int) -> tuple[bool, int, bool]:
    """Whether the question is a strict hit at the budget, how many passages
    fit in it, and whether the whole ranking fit (the depth ended the prefix)."""
    ranking = question["scopes"][scope]["ranking"]
    fit = score.budget_prefix([item["end"] - item["start"] for item in ranking], budget)
    found = rank(question, scope, "strict")
    return found is not None and found <= fit, fit, fit == len(ranking)


def budgets(results: list[dict[str, Any]], amounts: Sequence[int]) -> list[dict[str, Any]]:
    rows = []
    for scope in SCOPES:
        for corpus, dimension, _, members in groups(results):
            if dimension is not None:
                continue
            cells = []
            for amount in amounts:
                outcomes = [within_budget(q, scope, amount) for q in members]
                hits = sum(1 for hit, _, _ in outcomes if hit)
                interval = score.wilson(hits, len(members))
                cells.append({
                    "budget": amount, "n": len(members), "hits": hits,
                    "recall": hits / len(members) if members else None,
                    "low": interval[0] if interval else None,
                    "high": interval[1] if interval else None,
                    "mean_passages": sum(fit for _, fit, _ in outcomes) / len(members) if members else None,
                    "depth_limited": sum(1 for _, _, limited in outcomes if limited),
                })
            rows.append({"scope": scope, "corpus": corpus, "n": len(members), "budgets": cells})
    return rows


def paired(results: list[dict[str, Any]], ks: Sequence[int]) -> list[dict[str, Any]]:
    """Per scope, corpus (and all), and k: how each original and variant pair fared."""
    by_id = {q["id"]: q for q in results}
    pairs = [(by_id[q["variant_of"]], q) for q in results if q["variant_of"] is not None]
    corpora = list(dict.fromkeys(original["corpus"] for original, _ in pairs))
    rows = []
    for scope in SCOPES:
        for corpus in [*corpora, ALL]:
            members = [p for p in pairs if corpus in (ALL, p[0]["corpus"])]
            if not members:
                continue
            for k in ks:
                counts = dict.fromkeys(PAIR_OUTCOMES, 0)
                for original, variant in members:
                    en, zh = hit_at_k(original, scope, k), hit_at_k(variant, scope, k)
                    outcome = "both" if en and zh else "en_only" if en else "zh_only" if zh else "neither"
                    counts[outcome] += 1
                rows.append({"scope": scope, "corpus": corpus, "k": k, "pairs": len(members), **counts})
    return rows


def _cell(entry: dict[str, Any]) -> str:
    return f"{entry['recall']:.3f} [{entry['low']:.2f},{entry['high']:.2f}]"


def table(rows: list[list[str]]) -> list[str]:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows]


def _metric_rows(rows: list[dict[str, Any]], ks: Sequence[int], labels: list[str]) -> list[str]:
    header = [*labels, "n", *(f"recall@{k}" for k in ks), "MRR"]
    body = []
    for row in rows:
        label = [row["corpus"]] if len(labels) == 1 else [row["corpus"], str(row["value"])]
        body.append([*label, str(row["n"]), *(_cell(r) for r in row["recall"]), f"{row['mrr']:.3f}"])
    return table([header, *body])


def budget_lines(rows: list[dict[str, Any]], labels: Sequence[str] = ()) -> list[str]:
    """Budget rows as a table; `labels`, when given, name each row's run."""
    header = ["corpus", *(["run"] if labels else []), "n", *(f"{b['budget']} chars" for b in rows[0]["budgets"])]
    body = []
    for index, row in enumerate(rows):
        cells = [f"{_cell(b)} {b['mean_passages']:.1f}" for b in row["budgets"]]
        body.append([row["corpus"], *([labels[index]] if labels else []), str(row["n"]), *cells])
    lines = table([header, *body])
    limited = [
        f"{row['corpus']} {b['budget']}: {b['depth_limited']}"
        for row in rows for b in row["budgets"] if b["depth_limited"]
    ]
    if limited:
        lines.append("depth-limited questions (the whole ranking fit the budget): " + ", ".join(limited))
    return lines


def report(results: list[dict[str, Any]], ks: Sequence[int], amounts: Sequence[int] = score.BUDGETS) -> list[str]:
    """The printed tables: per scope, strict and loose by corpus, strict within
    character budgets, context cost, the strict breakdowns (all over English
    originals), then the paired table of originals and variants. Recall cells
    are `rate [95% Wilson interval]`."""
    rows = metrics(results, ks)
    costs = context(results, ks)
    budget_rows = budgets(results, amounts)
    lines = []
    for scope, scope_text in SCOPES.items():
        lines.append(f"== scope={scope}: {scope_text}")
        for criterion, criterion_text in CRITERIA.items():
            primary = " (primary)" if criterion == "strict" else ""
            lines.append(f"-- {criterion} hit{primary}: {criterion_text}")
            selected = [r for r in rows if r["scope"] == scope and r["criterion"] == criterion and r["dimension"] is None]
            lines += _metric_rows(selected, ks, ["corpus"])
            lines.append("")
        lines.append(
            "-- strict hit within a character budget: the longest prefix of the ranking that fits, "
            "then the mean number of passages in it"
        )
        lines += budget_lines([r for r in budget_rows if r["scope"] == scope])
        lines.append("")
        lines.append("-- context cost of the top-k: mean total characters / mean total tokens per question")
        header = ["corpus", "n", *(f"top-{k}" for k in ks)]
        body = []
        for cost in (c for c in costs if c["scope"] == scope):
            cells = [
                f"{c['chars']:.0f} / {c['tokens']:.0f}" if c["tokens"] is not None else f"{c['chars']:.0f} / -"
                for c in cost["top_k"]
            ]
            body.append([cost["corpus"], str(cost["n"]), *cells])
        lines += table([header, *body])
        lines.append("")
        for dimension in BREAKDOWNS:
            lines.append(f"-- strict hit by {dimension}")
            selected = [r for r in rows if r["scope"] == scope and r["criterion"] == "strict" and r["dimension"] == dimension]
            lines += _metric_rows(selected, ks, ["corpus", dimension])
            lines.append("")
        pairs = [r for r in paired(results, ks) if r["scope"] == scope]
        if pairs:
            lines.append("-- strict hit, English original vs its zh-TW variant: both / English only / zh-TW only / neither")
            header = ["corpus", "pairs", *(f"k={k}" for k in ks)]
            body = []
            for corpus in dict.fromkeys(r["corpus"] for r in pairs):
                cells = [r for r in pairs if r["corpus"] == corpus]
                body.append([corpus, str(cells[0]["pairs"]),
                             *("/".join(str(r[o]) for o in PAIR_OUTCOMES) for r in cells)])
            lines += table([header, *body])
            lines.append("")
    return lines


def _question_result(entry: dict[str, Any], query_tokens: int, scopes: dict[str, Any]) -> dict[str, Any]:
    return {
        **{key: entry[key] for key in ("id", "corpus", "language", "type", "names_api", "variant_of", "question")},
        "answers": entry["answers"],
        "query_tokens": query_tokens,
        "scopes": scopes,
    }


def _ranking(hits: list[qdrant.Hit]) -> list[dict[str, Any]]:
    """Each hit's rank, point, score, and position; a reranked run also keeps
    each hit's first-stage rank and score."""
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


def load_valid_bank(settings: EvalSettings, index: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    entries, described = questions.read_bank_and_describe(settings.bank)
    indexed = {corpus["name"] for corpus in index["corpora"]}
    documents = questions.load_documents(settings.rag_dir, settings.collection)
    problems = questions.check(entries, documents)
    missing = sorted({e.get("corpus") for e in entries} - indexed, key=str)
    if missing:
        problems.append(f"corpora {missing} are in the bank but not in the index")
    if problems:
        raise InvalidBank(
            f"{settings.bank} does not match {settings.collection}'s documents:\n  " + "\n  ".join(problems)
        )
    return entries, described


async def evaluate(
    settings: EvalSettings,
    embed_client: httpx.AsyncClient,
    qdrant_client: httpx.AsyncClient,
    embedding_manifest: Path,
    runs_dir: Path,
    rerank_client: httpx.AsyncClient | None = None,
    reranker_manifest: Path = rerank.DEFAULT_MANIFEST,
    rerank_cache: Path | None = None,
) -> int:
    if not 1 <= settings.depth:
        raise ValueError(f"depth must be at least 1, got {settings.depth}")
    index = read_index(settings.rag_dir, settings.collection)
    # Read before the run, which takes minutes with a reranker: the record
    # describes the code and the bank that ran, not what is there at the end.
    client = describe_client()
    entries, bank = load_valid_bank(settings, index)
    embedding = embed.EmbeddingSettings.for_model(index["embedding"]["model"])
    ks = [k for k in score.KS if k <= settings.depth]

    tracer = Tracer()
    embedding_server, vector_db = await describe_retrieval(
        index, embed_client, qdrant_client, embedding_manifest, settings.collection
    )
    strategy = settings.strategy
    environment_extra: dict[str, Any] = {}
    if strategy.reranker:
        if rerank_client is None:
            raise ValueError("a rerank strategy needs a reranker endpoint")
        environment_extra["reranker_server"] = await _describe_reranker(
            rerank_client, reranker_manifest, strategy.reranker.model
        )
    points: list[dict[str, Any]] = []
    if strategy.uses_bm25:
        with tracer.span("rag.read_points", attributes={"collection": settings.collection}) as span:
            points = await qdrant.scroll_payloads(qdrant_client, settings.collection, POINT_FIELDS)
            span.attributes["points"] = len(points)
        if len(points) != index["totals"]["points"]:
            raise IndexMismatch(
                f"read {len(points)} points from {settings.collection}; the index description says "
                f"{index['totals']['points']}"
            )
    cache = None
    if strategy.reranker and rerank_cache is not None:
        cache = rerank.cache_for(rerank_cache, strategy.reranker.model, environment_extra["reranker_server"]["manifest"])
    retriever = Retriever(strategy, settings.collection, qdrant_client, rerank_client, points, cache)
    results = []
    root_attributes = {"questions": len(entries), "depth": settings.depth}
    with tracer.span("rag.eval_retrieval", attributes=root_attributes) as root:
        for number, entry in enumerate(entries, start=1):
            with tracer.span("rag.question", root, {"id": entry["id"], "corpus": entry["corpus"]}) as span:
                with tracer.span("rag.embed_query", span, {"model": embedding.model}) as embed_span:
                    query = await embed.embed(
                        embed_client, embedding.model, embedding.query_prefix + entry["question"]
                    )
                    embed_span.attributes["tokens"] = query.tokens
                rankings = await retriever.rank(
                    entry["question"], entry["corpus"], query.vector, settings.depth, list(SCOPES), tracer, span
                )
                scopes = {scope: {"ranking": _ranking(rankings[scope])} for scope in SCOPES}
            results.append(_question_result(entry, query.tokens, scopes))
            if number % 25 == 0 or number == len(entries):
                print(f"retrieved {number}/{len(entries)}", file=sys.stderr)
    scored = with_gold(results, settings.gold)
    for question, gold_question in zip(results, scored):
        for scope in SCOPES:
            for criterion in CRITERIA:
                question["scopes"][scope][f"{criterion}_rank"] = rank(gold_question, scope, criterion)

    print(gold_line(settings.gold))
    for line in report(scored, ks):
        print(line)
    record = {
        "schema_version": SCHEMA_VERSION,
        "command": COMMAND,
        "started_at": tracer.started_at(),
        "environment": {
            "client": client,
            "embedding_server": embedding_server,
            "vector_db": vector_db,
            **environment_extra,
        },
        "workload": {
            "questions": bank,
            "index": index_workload(index),
            "retrieval": {
                "depth": settings.depth,
                "scopes": SCOPES,
                "distance": qdrant.DISTANCE,
                "search_params": qdrant.SEARCH_PARAMS,
                "query_prefix": embedding.query_prefix,
                "strategy": strategy.describe(),
            },
            "scoring": {
                "ks": ks,
                "headline_population": HEADLINE,
                "paired": PAIRED,
                "criteria": CRITERIA,
                "primary": "strict",
                "gold": {"set": settings.gold, "definition": GOLD[settings.gold]},
                "mrr": MRR,
                "budgets": list(score.BUDGETS),
                "budget": BUDGET,
                "interval": {"method": "wilson", "confidence": 0.95, "z": score.Z_95},
            },
        },
        "results": {
            "questions": results,
            "metrics": metrics(scored, ks),
            "context": context(scored, ks),
            "budgets": budgets(scored, score.BUDGETS),
            "paired": paired(scored, ks),
            **({"rerank_cache": {"path": str(rerank_cache), "hits": cache.hits, "misses": cache.misses}} if cache else {}),
        },
    }
    run_id, run_dir = new_run_dir(runs_dir, tracer)
    record = {"run_id": run_id, **record}
    write_run(run_dir, record, tracer)
    print(f"run_id={run_id} dir={run_dir}")
    return 0


async def _describe_reranker(client: httpx.AsyncClient, manifest: Path, model: str) -> dict[str, Any]:
    """The reranker server's facts, refusing one that does not serve the model."""
    server, warning = await describe_server(client, manifest)
    if warning:
        print(warning.replace("server manifest", "reranker server manifest"), file=sys.stderr)
    served = server["endpoint"].get("models")
    if not isinstance(served, list) or model not in [entry.get("id") for entry in served]:
        raise IndexMismatch(f"the reranker endpoint does not serve {model}; it reports {served}")
    return server


def strategy_label(record: dict[str, Any]) -> str:
    """A run's strategy; runs from before strategies existed are dense."""
    return record["workload"]["retrieval"].get("strategy", {}).get("name", "dense")


def read_eval_run(runs_dir: Path, run_id: str) -> dict[str, Any]:
    record = read_run(runs_dir / run_id)
    if record.get("command") != COMMAND:
        raise ValueError(f"run {run_id} is a {record.get('command')!r} run, not {COMMAND!r}")
    return record


def print_report(runs_dir: Path, run_id: str, ks: Sequence[int] | None, gold: str = DEFAULT_GOLD) -> int:
    record = read_eval_run(runs_dir, run_id)
    depth = record["workload"]["retrieval"]["depth"]
    ks = sorted(set(ks)) if ks else record["workload"]["scoring"]["ks"]
    if any(not 1 <= k <= depth for k in ks):
        raise ValueError(f"k must be between 1 and the run's depth {depth}")
    scored = with_gold(record["results"]["questions"], gold)
    print(f"run {run_id}: {record['workload']['questions']['path']} sha256={record['workload']['questions']['sha256'][:12]}")
    print(gold_line(gold))
    for line in report(scored, ks):
        print(line)
    return 0


def _excerpt(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def print_misses(
    runs_dir: Path,
    rag_dir: Path,
    run_id: str,
    scope: str,
    k: int,
    criterion: str,
    corpora: list[str] | None,
    excerpt: int,
    gold: str = DEFAULT_GOLD,
) -> int:
    """Each question that is not a hit at k, with its gold spans and what was retrieved."""
    record = read_eval_run(runs_dir, run_id)
    depth = record["workload"]["retrieval"]["depth"]
    if not 1 <= k <= depth:
        raise ValueError(f"k must be between 1 and the run's depth {depth}")
    built = record["workload"]["index"]
    index = read_index(rag_dir, built["collection"])
    if index["index_run_id"] != built["index_run_id"]:
        raise IndexMismatch(
            f"run {run_id} used index {built['index_run_id']}; {rag_dir}/{built['collection']} "
            f"now holds {index['index_run_id']}, so its texts may not match the run's offsets"
        )
    scored = with_gold(record["results"]["questions"], gold)
    results = [q for q in scored if not corpora or q["corpus"] in corpora]
    needed = {q["corpus"] for q in results} if scope == "corpus" else None
    documents = questions.load_documents(rag_dir, built["collection"], needed)
    misses = []
    for question in results:
        found = rank(question, scope, criterion)
        if found is None or found > k:
            misses.append((question, found))
    variants = sum(1 for q, _ in misses if q["variant_of"] is not None)
    print(
        f"run {run_id} scope={scope} {criterion} k={k} gold={gold}: {len(misses)} of {len(results)} questions missed "
        f"({len(misses) - variants} English originals, {variants} zh-TW variants)"
    )
    for question, found in misses:
        where = f"rank {found}" if found is not None else f"no hit in top {depth}"
        print()
        variant = f"zh-TW variant of {question['variant_of']}, " if question["variant_of"] else ""
        print(f"[{question['id']}] ({variant}{question['type']}, {where}) {question['question']}")
        for span in question["answers"]:
            document = documents[span["doc_id"]]
            headings = " > ".join(document.heading_path(span["start"]))
            grade = f", {span['grade']}" if "grade" in span else ""
            print(f"  gold ({span['source']}{grade}): {span['doc_id']} [{span['start']}:{span['end']}]  {headings}")
            print(f"    {_excerpt(span['quote'], excerpt)!r}")
        for item in question["scopes"][scope]["ranking"][:k]:
            document = documents[item["doc_id"]]
            headings = " > ".join(document.heading_path(item["start"]))
            print(f"  {item['rank']:>2}. {item['score']:.4f} {item['doc_id']} [{item['start']}:{item['end']}]  {headings}")
            print(f"      {_excerpt(document.text[item['start']:item['end']], excerpt)}")
    return 0

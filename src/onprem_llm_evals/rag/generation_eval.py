"""Generation eval: answer every bank question with the pipeline and record what judging it needs.

Each entry is embedded, retrieved with the strategy in one scope, cut to the
top k, put into the prompt, and generated at the run's settings, one question
at a time. The run record keeps, per question, the k passages the model saw
(by point and `(doc_id, start, end)`), whether they contain a gold span under
the strict criterion, the full answer and its citations, the request's
outcome, and the stage durations read from the question's span tree.

Each question is its own trace (a `rag.question` root), so a question's
spans can be listed by its `trace_id`.

The deterministic checks (`checks`) and the report tables are recomputed from
the record, without a server or a model.
"""

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals import jsonl
from onprem_llm_evals.chat import ChatRequest, call, describe_server, sampling_options, request_result
from onprem_llm_evals.host import memory_free_percent, swap_usage
from onprem_llm_evals.load import percentile
from onprem_llm_evals.rag import embed, language, prompt, qdrant, rerank, score, stages
from onprem_llm_evals.rag.ask import (
    DEFAULT_DEPTH,
    DEFAULT_STRATEGY,
    describe_retrieval,
    document_headings,
    index_workload,
    open_retriever,
    ranked_passages,
    retrieval_workload,
    sources,
)
from onprem_llm_evals.rag.index import read_index
from onprem_llm_evals.rag.parse import Heading
from onprem_llm_evals.rag.retrieval_eval import GOLD, SCOPES, load_valid_bank, passages, table
from onprem_llm_evals.rag.strategies import Retriever, Strategy
from onprem_llm_evals.run_record import SCHEMA_VERSION, describe_client, new_run_dir, read_run, write_run
from onprem_llm_evals.trace import Span, Tracer

COMMAND = "rag eval-generation"
DEFAULT_K = 5
DEFAULT_SCOPE = "corpus"
DEFAULT_MAX_TOKENS = 512
GOLD_IN_PASSAGES = "strict: some gold span lies entirely inside the union of the k passages from its document"
# Beside the strict hit, never in place of it (#25, 2026-12-05): the answer's material reached the model in
# part. Every strict hit is a loose hit, so the strict counts do not move.
LOOSE_HIT = ("loose: some of the k passages overlaps some gold span of any grade (direct or indirect) "
             "by at least one character")
CHECKS = {
    "answered": "the request succeeded, the answer is not empty, and generation did not stop at max_tokens",
    "abstained": "the answer contains an abstention sentence of the prompt (either language)",
    "citations_in_range": "every cited number is between 1 and k (true when nothing is cited)",
    "cites_direct_gold": "the cited passages contain a direct gold span (strict)",
    "chinese": (
        "zh-TW questions only: outside code, at least one CJK character and at least as many CJK characters "
        "as Latin words"
    ),
    "no_simplified": "zh-TW questions only: the answer uses none of the table's Simplified-only characters",
    # Beside no_simplified, never in place of it (#25, 2026-12-05); the tables are rag/zh/.
    "no_simplified_wide": "zh-TW questions only: outside code, none of the wide table's Simplified-only characters",
    "no_mainland_clear": "zh-TW questions only: outside code, no mainland term labelled clear",
    "no_mainland_disputed": "zh-TW questions only: outside code, no mainland term labelled disputed",
}
ALL = "all"
SAMPLE_EVERY = 25


@dataclass(frozen=True)
class GenerationSettings:
    bank: Path
    rag_dir: Path
    collection: str
    model: str
    strategy: Strategy = field(default_factory=lambda: Strategy(DEFAULT_STRATEGY, rerank.Settings()))
    k: int = DEFAULT_K
    scope: str = DEFAULT_SCOPE
    depth: int = DEFAULT_DEPTH
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = 0.0
    repetition_penalty: float | None = None  # sent only when given
    source_label: str = prompt.DEFAULT_SOURCE_LABEL


def _host() -> dict[str, Any]:
    return {"memory_free_percent": memory_free_percent(), "swap": swap_usage()}


def gold_in_passages(answers: Sequence[dict[str, Any]], given: Sequence[dict[str, Any]]) -> dict[str, bool]:
    """Per gold set, whether the passages contain one of its spans (strict)."""
    found = {}
    for gold in GOLD:
        spans = [s for s in answers if gold == "all" or s["grade"] == gold]
        found[gold] = score.strict_rank(passages(spans), passages(given)) is not None
    return found


def loose_hit(question: dict[str, Any]) -> bool:
    """`LOOSE_HIT`, recomputed from the question's answers and passages, so records from before it qualify."""
    return score.loose_rank(passages(question["answers"]), passages(question["passages"])) is not None


def check_model_served(server: dict[str, Any], model: str) -> None:
    """Refuse before the first question when the LLM server does not serve the
    model: every request would fail, and the run would hold 150 errors."""
    served = server["endpoint"]["models"]
    if isinstance(served, list):
        ids = [entry.get("id") for entry in served]
        if model not in ids:
            raise ValueError(f"the LLM server serves {ids}, not {model!r}; pass --model")


async def evaluate(
    settings: GenerationSettings,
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
    if settings.scope not in SCOPES:
        raise ValueError(f"unknown scope {settings.scope!r}; known: {list(SCOPES)}")
    if not 1 <= settings.k <= settings.depth:
        raise ValueError(f"k must be between 1 and the depth {settings.depth}, got {settings.k}")
    index = read_index(settings.rag_dir, settings.collection)
    client = describe_client()
    entries, bank = load_valid_bank(settings.bank, settings.rag_dir, settings.collection, index)
    embedding = embed.EmbeddingSettings.for_model(index["embedding"]["model"])
    samples = [{"question": 0, **_host()}]

    tracer = Tracer()
    server, warning = await describe_server(llm_client, server_manifest)
    if warning:
        print(warning, file=sys.stderr)
    check_model_served(server, settings.model)
    embedding_server, vector_db = await describe_retrieval(
        index, embed_client, qdrant_client, embedding_manifest, settings.collection
    )
    retriever, environment = await open_retriever(
        settings.strategy, index, settings.collection, qdrant_client, tracer,
        rerank_client, reranker_manifest, rerank_cache,
    )
    request = ChatRequest(
        model=settings.model, messages=[], max_tokens=settings.max_tokens,
        temperature=settings.temperature, stream=True, options=sampling_options(settings.repetition_penalty),
    )
    headings = document_headings(settings.rag_dir, settings.collection, settings.source_label)
    results, roots = [], []
    for number, entry in enumerate(entries, start=1):
        attributes = {"id": entry["id"], "corpus": entry["corpus"], "language": entry["language"]}
        with tracer.span("rag.question", attributes=attributes) as root:
            results.append(await _answer(entry, settings, request, embedding, retriever, root, tracer,
                                         llm_client, embed_client, headings))
        roots.append(root.span_id)
        if number % SAMPLE_EVERY == 0 or number == len(entries):
            samples.append({"question": number, **_host()})
            print(f"answered {number}/{len(entries)}", file=sys.stderr)
    trace = tracer.to_jsonl_records()
    by_span = {span["span_id"]: span for span in trace}
    for question, root_id in zip(results, roots):
        question["durations"] = stages.durations(trace, by_span[root_id])
        if settings.strategy.reranker:
            question["rerank"] = stages.rerank_pairs(trace, by_span[root_id])

    record = {
        "schema_version": SCHEMA_VERSION,
        "command": COMMAND,
        "started_at": tracer.started_at(),
        "environment": {
            "client": client,
            "server": server,
            "embedding_server": embedding_server,
            "vector_db": vector_db,
            **environment,
        },
        "workload": {
            "questions": bank,
            "index": index_workload(index),
            "retrieval": {
                **retrieval_workload(settings.strategy, settings.depth, embedding),
                "k": settings.k,
                "scope": {"name": settings.scope, "definition": SCOPES[settings.scope]},
                **({"rerank_cache": "on" if retriever.cache else "off"} if settings.strategy.reranker else {}),
            },
            "prompt": prompt.describe(settings.source_label),
            "request": request.parameters(),
            "concurrency": 1,
            "scoring": {"gold_in_passages": GOLD_IN_PASSAGES, "gold": GOLD, "checks": CHECKS,
                        "simplified_only_characters": len(language.SIMPLIFIED_ONLY),
                        "zh_tables": language.describe_tables()},
        },
        "observations": {"memory": samples},
        "results": {
            "questions": results,
            **({"rerank_cache": retriever.cache.describe()} if retriever.cache else {}),
        },
    }
    run_id, run_dir = new_run_dir(runs_dir, tracer)
    record = {"run_id": run_id, **record}
    write_run(run_dir, record, tracer)
    for line in report(record):
        print(line)
    print(f"run_id={run_id} dir={run_dir}")
    return 1 if any(q["error"] for q in results) else 0


# A failure of the embedding server, Qdrant, or the reranker on one question
# becomes that question's error, as a failed generation request already does,
# so one transient error does not lose the rest of the run.
RETRIEVAL_ERRORS = (embed.EmbeddingError, qdrant.QdrantError, rerank.RerankError, httpx.HTTPError, KeyError, ValueError)


async def _answer(
    entry: dict[str, Any],
    settings: GenerationSettings,
    request: ChatRequest,
    embedding: embed.EmbeddingSettings,
    retriever: Retriever,
    root: Span,
    tracer: Tracer,
    llm_client: httpx.AsyncClient,
    embed_client: httpx.AsyncClient,
    headings: dict[str, tuple[Heading, ...]] | None = None,
) -> dict[str, Any]:
    """One question's record entry: retrieve, generate, and what came back."""
    question = {
        **{key: entry[key] for key in ("id", "corpus", "language", "type", "names_api", "variant_of", "question")},
        "answers": entry["answers"],
        "trace_id": root.trace_id,
    }
    try:
        with tracer.span("rag.embed_query", root, {"model": embedding.model}) as embed_span:
            query = await embed.embed(embed_client, embedding.model, embedding.query_prefix + entry["question"])
            embed_span.attributes["tokens"] = query.tokens
        rankings = await retriever.rank(
            entry["question"], entry["corpus"], query.vector, settings.depth, [settings.scope], tracer, root
        )
    except RETRIEVAL_ERRORS as error:
        failure = f"retrieval: {type(error).__name__}: {error}"
        print(f"{entry['id']}: {failure}", file=sys.stderr)
        return {**question, "query_tokens": None, "passages": [], "gold_in_passages": dict.fromkeys(GOLD, False),
                "answer": "", "cited": [], "error": failure, "finish_reason": None,
                "prompt_tokens": None, "completion_tokens": None, "chunks": None}
    hits = rankings[settings.scope][: settings.k]
    asked = replace(request, messages=prompt.messages(entry["question"], sources(hits, settings.source_label, headings)))
    result = await call(llm_client, asked, tracer, parent=root)
    given = ranked_passages(hits)
    outcome = request_result(result)
    del outcome["trace_id"]
    return {
        **question,
        "query_tokens": query.tokens,
        "passages": given,
        "gold_in_passages": gold_in_passages(entry["answers"], given),
        "answer": result.content,
        "cited": prompt.cited_numbers(result.content) if result.error is None else [],
        **outcome,
    }


def checks(question: dict[str, Any]) -> dict[str, bool | None]:
    """The deterministic checks of one recorded answer. The zh-TW-only checks
    are None on English questions and on empty answers, which have no language."""
    answer, k = question["answer"], len(question["passages"])
    cited = [n for n in question["cited"] if 1 <= n <= k]
    direct = [s for s in question["answers"] if s["grade"] == "direct"]
    chinese = question["language"] == "zh-TW" and bool(answer.strip())
    return {
        "answered": question["error"] is None and bool(answer.strip()) and question["finish_reason"] != "length",
        "abstained": prompt.abstention(answer) is not None,
        "citations_in_range": len(cited) == len(question["cited"]),
        "cites_direct_gold": score.strict_rank(
            passages(direct), passages([question["passages"][n - 1] for n in cited])
        ) is not None,
        "chinese": language.is_chinese(answer) if chinese else None,
        "no_simplified": not language.simplified_only(answer) if chinese else None,
        "no_simplified_wide": not language.simplified_wide(answer) if chinese else None,
        "no_mainland_clear": not _terms(answer, language.CLEAR) if chinese else None,
        "no_mainland_disputed": not _terms(answer, language.DISPUTED) if chinese else None,
    }


def _terms(answer: str, label: str) -> list[language.Found]:
    return [found for found in language.mainland_terms(answer) if found.label == label]


def wording_lines(results: list[dict[str, Any]]) -> list[str]:
    """Per zh-TW question with an answer: what each wording table finds, and how many questions each flags."""
    rows, flagged = [], {"old table": 0, "wide table": 0, "clear terms": 0, "disputed terms": 0}
    for q in results:
        if q["language"] != "zh-TW" or not q["answer"].strip():
            continue
        found = {
            "old table": "".join(language.simplified_only(q["answer"])),
            "wide table": "".join(language.simplified_wide(q["answer"])),
            "clear terms": " ".join(f"{f.written}→{f.taiwan.split(' ')[0]}" for f in _terms(q["answer"], language.CLEAR)),
            "disputed terms": " ".join(f"{f.written}→{f.taiwan.split(' ')[0]}"
                                       for f in _terms(q["answer"], language.DISPUTED)),
        }
        for name, text in found.items():
            flagged[name] += bool(text)
        rows.append([q["id"], *(text or "-" for text in found.values())])
    summary = ", ".join(f"{name} {n}" for name, n in flagged.items())
    return [f"-- zh-TW wording, outside code: questions flagged of {len(rows)}: {summary}",
            *table([["question", *flagged], *rows])]


def _groups(results: list[dict[str, Any]]) -> list[tuple[str, str, list[dict[str, Any]]]]:
    """`(corpus, language, questions)`: per corpus, each language in it and, when
    it has more than one, all of them; then the same over all corpora."""
    corpora = list(dict.fromkeys(q["corpus"] for q in results))
    rows = []
    for corpus in [*corpora, ALL]:
        members = [q for q in results if corpus in (ALL, q["corpus"])]
        languages = list(dict.fromkeys(q["language"] for q in members))
        for lang in languages:
            rows.append((corpus, lang, [q for q in members if q["language"] == lang]))
        if len(languages) > 1:
            rows.append((corpus, ALL, members))
    return rows


def _count(members: list[dict[str, Any]], test: Callable[[dict[str, Any]], bool]) -> int:
    return sum(1 for q in members if test(q))


def check_rows(results: list[dict[str, Any]]) -> list[list[str]]:
    header = ["corpus", "language", "n", *CHECKS]
    body = []
    for corpus, lang, members in _groups(results):
        computed = [checks(q) for q in members]
        cells = []
        for name in CHECKS:
            values = [c[name] for c in computed if c[name] is not None]
            cells.append(f"{sum(values)}/{len(values)}" if values else "-")
        body.append([corpus, lang, str(len(members)), *cells])
    return [header, *body]


def hit_rows(results: list[dict[str, Any]]) -> list[list[str]]:
    header = ["corpus", "language", "n", "hit", "hit:abstained", "hit:cites_gold", "miss", "miss:abstained",
              "miss:answered", "hit(all gold)", "loose hit"]
    body = []
    for corpus, lang, members in _groups(results):
        hit = [q for q in members if q["gold_in_passages"]["direct"]]
        miss = [q for q in members if not q["gold_in_passages"]["direct"]]
        body.append([
            corpus, lang, str(len(members)), str(len(hit)),
            str(_count(hit, lambda q: checks(q)["abstained"])),
            str(_count(hit, lambda q: checks(q)["cites_direct_gold"])),
            str(len(miss)),
            str(_count(miss, lambda q: checks(q)["abstained"])),
            str(_count(miss, lambda q: checks(q)["answered"] and not checks(q)["abstained"])),
            str(_count(members, lambda q: q["gold_in_passages"]["all"])),
            str(_count(members, loose_hit)),
        ])
    return [header, *body]


def stage_rows(results: list[dict[str, Any]]) -> list[list[str]]:
    """Mean, median, p90, and share of the summed total time per stage row."""
    total = sum(q["durations"]["total_ms"] for q in results)
    header = ["stage", "n", "mean_ms", "median_ms", "p90_ms", "share"]
    body = []
    for name, plus, minus in (*stages.TABLE, ("total", ("total_ms",), ())):
        values = [v for q in results if (v := stages.table_value(q["durations"], plus, minus)) is not None]
        if not values:
            continue
        body.append([
            name, str(len(values)), f"{sum(values) / len(values):.1f}", f"{percentile(values, 50):.1f}",
            f"{percentile(values, 90):.1f}", f"{100 * sum(values) / total:.1f}%" if total else "-",
        ])
    return [header, *body]


def source_label_name(record: dict[str, Any]) -> str:
    """How the run labeled its sources; records from before the choice used `start`."""
    return record["workload"].get("prompt", {}).get("source_label", {}).get("name", "start")


def report(record: dict[str, Any]) -> list[str]:
    results = record["results"]["questions"]
    retrieval = record["workload"]["retrieval"]
    lines = [
        f"strategy={retrieval['strategy']['name']} k={retrieval['k']} scope={retrieval['scope']['name']} "
        f"template={record['workload']['prompt']['template_sha256'][:12]} "
        f"source_label={source_label_name(record)} questions={len(results)}",
        "",
        "-- deterministic checks: passed / applicable (" + "; ".join(f"{k}: {v}" for k, v in CHECKS.items()) + ")",
        *table(check_rows(results)),
        "",
        "-- direct gold in the k passages given (strict), and what the answer did; last column: " + LOOSE_HIT,
        *table(hit_rows(results)),
        "",
        "-- stage durations per question, from the trace; share is of the summed total",
        *table(stage_rows(results)),
    ]
    reranked = [q["rerank"] for q in results if q.get("rerank")]
    cached = sum(r["pairs"] - r["scored"] for r in reranked)
    if cached:
        lines.append(
            f"note: {cached} of {sum(r['pairs'] for r in reranked)} rerank pairs came from the cache; "
            "rerank time covers only the pairs scored on the server, so it is not the reranker's latency"
        )
    return lines


def read_generation_run(runs_dir: Path, run_id: str) -> dict[str, Any]:
    record = read_run(runs_dir / run_id)
    if record.get("command") != COMMAND:
        raise ValueError(f"run {run_id} is a {record.get('command')!r} run, not {COMMAND!r}")
    return record


def print_report(runs_dir: Path, run_id: str, wording: bool = False) -> int:
    record = read_generation_run(runs_dir, run_id)
    print(f"run {run_id}: {record['workload']['questions']['path']} "
          f"sha256={record['workload']['questions']['sha256'][:12]}")
    for line in report(record):
        print(line)
    if wording:
        print()
        for line in wording_lines(record["results"]["questions"]):
            print(line)
    return 0


def _parse_flag(text: str) -> tuple[str, bool]:
    name, sep, value = text.partition("=")
    if not sep or name not in CHECKS or value not in ("true", "false"):
        raise ValueError(f"--check takes NAME=true or NAME=false with NAME one of {list(CHECKS)}; got {text!r}")
    return name, value == "true"


def select(
    results: list[dict[str, Any]],
    corpus: str | None = None,
    lang: str | None = None,
    hit: bool | None = None,
    gold: str = "direct",
    wanted: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """The questions in one cell: every given filter must hold."""
    conditions = [_parse_flag(text) for text in wanted]
    chosen = []
    for q in results:
        computed = checks(q)
        if corpus and q["corpus"] != corpus or lang and q["language"] != lang:
            continue
        if hit is not None and q["gold_in_passages"][gold] != hit:
            continue
        if any(computed[name] is None or computed[name] != value for name, value in conditions):
            continue
        chosen.append(q)
    return chosen


def _span_tree(spans: list[dict[str, Any]], trace_id: str) -> list[str]:
    mine = [s for s in spans if s["trace_id"] == trace_id]
    depth = {}
    lines = []
    for span in sorted(mine, key=lambda s: s["start_ns"]):
        depth[span["span_id"]] = depth.get(span["parent_id"], -1) + 1
        attributes = {k: v for k, v in span["attributes"].items() if not k.startswith("gen_ai.request")}
        lines.append(f"    {'  ' * depth[span['span_id']]}{span['name']} "
                     f"{(span['end_ns'] - span['start_ns']) / 1e6:.1f} ms {attributes}")
    return lines


def print_answers(
    runs_dir: Path,
    run_id: str,
    corpus: str | None,
    lang: str | None,
    hit: bool | None,
    gold: str,
    wanted: Sequence[str],
    show_trace: bool,
    judged: dict[str, dict[str, Any]] | None = None,
    outcome: str | None = None,
) -> int:
    """Each question in the cell with its trace id, checks, passages, and full
    answer; with a judge run's questions (`judged`), its outcome and verdicts,
    and only the given outcome when one is given."""
    record = read_generation_run(runs_dir, run_id)
    chosen = select(record["results"]["questions"], corpus, lang, hit, gold, wanted)
    if judged is not None:
        chosen = [q for q in chosen if outcome is None or judged[q["id"]]["outcome"] == outcome]
    spans = read_trace(runs_dir / run_id) if show_trace else []
    print(f"run {run_id}: {len(chosen)} of {len(record['results']['questions'])} questions")
    for q in chosen:
        computed = checks(q)
        print()
        print(f"[{q['id']}] trace_id={q['trace_id']} {q['corpus']} {q['language']} "
              f"gold_in_passages={q['gold_in_passages']} finish={q['finish_reason']} "
              f"tokens={q['prompt_tokens']}+{q['completion_tokens']}")
        print(f"  question: {q['question']}")
        print("  checks: " + " ".join(f"{k}={v}" for k, v in computed.items() if v is not None))
        if judged is not None:
            verdict = judged[q["id"]]
            print(f"  judge: outcome={verdict['outcome']}"
                  + (f" ({verdict['wrong']})" if verdict["wrong"] else "")
                  + (" abstention_appended" if verdict["abstention_appended"] else ""))
            for fact in verdict["facts"]:
                shown = fact["verdict"] or ("malformed" if fact["malformed"] else f"error: {fact['error']}")
                print(f"    fact {fact['fact_index']}: {shown}: {fact['fact']}")
                if fact["reason"]:
                    print(f"      reason: {fact['reason']}")
        for item in q["passages"]:
            mark = "cited" if item["rank"] in q["cited"] else "     "
            print(f"  [{item['rank']}] {mark} {item['score']:.4f} {item['doc_id']} [{item['start']}:{item['end']}]")
        print("  durations: " + " ".join(f"{k}={v:.1f}" for k, v in q["durations"].items()))
        print("  answer:")
        for line in (q["answer"] or q["error"] or "").splitlines():
            print(f"    | {line}")
        if show_trace:
            print("  trace:")
            for line in _span_tree(spans, q["trace_id"]):
                print(line)
    return 0


def read_trace(run_dir: Path) -> list[dict[str, Any]]:
    return jsonl.read(run_dir / "trace.jsonl")

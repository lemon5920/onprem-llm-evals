"""LLM judge: does each answer of a generation run state its question's key facts?

`rag eval-judge` reads a generation run record and `questions/facts.jsonl`
and asks a judge model one narrow question per (answer, fact): does the
answer state the fact, not state it, or contradict it? The judge sees the
question, the fact, and the answer, never the passages, and replies in a
two-line format that is parsed strictly: anything else is recorded as
malformed, never guessed. Variants are judged against their original's
English facts.

An answer's outcome follows from its facts' verdicts:

- `correct`: every fact stated and none contradicted;
- `wrong`: some fact contradicted (`contradicted`) or not stated (`incomplete`);
- `abstained`: the answer is only the prompt's abstention sentence, decided by
  code without asking the judge;
- `unjudged`: some verdict is missing because the judge's output was
  malformed or its request failed;
- `no_answer`: the generation request failed.

An answer that answers and also appends the abstention sentence is judged on
its content and flagged (`abstention_appended`).

The report crosses the outcome with retrieval (whether the k passages held a
direct gold span) and, given the labelled set (`questions/judge-labels.jsonl`,
two independent labellers and a third pass on disagreements), scores the
judge against the labels.
"""

import hashlib
import re
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals import jsonl
from onprem_llm_evals.chat import ChatRequest, call, describe_server, sampling_options
from onprem_llm_evals.rag import prompt
from onprem_llm_evals.rag.generation_eval import LOOSE_HIT, _groups, loose_hit, read_generation_run
from onprem_llm_evals.rag.retrieval_eval import table
from onprem_llm_evals.run_record import SCHEMA_VERSION, describe_client, new_run_dir, read_run, write_run
from onprem_llm_evals.trace import Tracer

COMMAND = "rag eval-judge"
DEFAULT_MAX_TOKENS = 128
LABELS_NAME = "judge-labels.jsonl"
VERDICTS = ("stated", "not_stated", "contradicted")
MALFORMED = "malformed"
OUTCOMES = ("correct", "wrong", "abstained", "unjudged", "no_answer")
LABELLERS = ("A", "B")
RESOLUTIONS = ("agreed", "third_pass")

SYSTEM = """\
You check one fact against one answer. The answer replies to a question about \
software documentation. Decide whether the answer states the fact.

STATED: the answer conveys the fact's content, in any wording or language, \
possibly with more detail. A code example that unambiguously shows it counts. \
The answer must commit to it; a vague mention is not enough.
CONTRADICTED: the answer asserts something incompatible with the fact, \
including a different answer to the point the fact settles: another function \
or option as the way to do it, the opposite yes or no, a different value or \
behaviour. If the answer both states the fact and asserts something \
incompatible with it, the verdict is CONTRADICTED.
NOT_STATED: neither. The answer is silent on the fact, too vague, or about \
something else.

Judge only this fact. Do not use outside knowledge. Ignore citation marks \
such as [1].

Reply with exactly two lines and nothing else:
VERDICT: STATED or NOT_STATED or CONTRADICTED
REASON: one sentence"""

USER = """\
Question: {question}

Fact: {fact}

Answer:
{answer}"""

TEMPLATE = "\n\n---\n\n".join((SYSTEM, USER))
TEMPLATE_SHA256 = hashlib.sha256(TEMPLATE.encode()).hexdigest()

_VERDICT_LINE = re.compile(r"VERDICT: (STATED|NOT_STATED|CONTRADICTED)")
_REASON_LINE = re.compile(r"REASON: (\S.*)")


def parse(text: str) -> tuple[str | None, str | None]:
    """`(verdict, reason)` from the judge's reply, or `(None, None)` unless the
    reply is exactly the two lines (surrounding blank space aside)."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines) != 2:
        return None, None
    verdict, reason = _VERDICT_LINE.fullmatch(lines[0]), _REASON_LINE.fullmatch(lines[1])
    if not verdict or not reason:
        return None, None
    return verdict.group(1).lower(), reason.group(1)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def pure_abstention(answer: str) -> bool:
    return answer.strip() in prompt.ABSTENTION.values()


def outcome(question: dict[str, Any], verdicts: list[str | None]) -> tuple[str, str | None]:
    """`(outcome, kind of wrong)` for one generated answer and its facts' verdicts."""
    if question["error"] is not None:
        return "no_answer", None
    if pure_abstention(question["answer"]):
        return "abstained", None
    if any(v is None for v in verdicts):
        return "unjudged", None
    if "contradicted" in verdicts:
        return "wrong", "contradicted"
    if all(v == "stated" for v in verdicts):
        return "correct", None
    return "wrong", "incomplete"


def messages(question: str, fact: str, answer: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.format(question=question, fact=fact, answer=answer.strip())},
    ]


def read_facts(path: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Fact texts per English original, and the file's path and SHA-256."""
    data = path.read_bytes()
    facts = {line["id"]: [f["fact"] for f in line["facts"]] for line in jsonl.records(data.decode())}
    return facts, {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


@dataclass(frozen=True)
class JudgeSettings:
    generation_run: str
    facts: Path
    model: str
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = 0.0
    repetition_penalty: float | None = None  # sent only when given
    # Mismatched (answer, fact) pairs whose right verdict is not_stated.
    control: Path | None = None


async def _ask(
    client: httpx.AsyncClient, request: ChatRequest, tracer: Tracer, root: Any,
    question: str, fact: str, answer: str,
) -> dict[str, Any]:
    """One judge request and what came back, parsed strictly."""
    asked = replace(request, messages=messages(question, fact, answer))
    started = time.perf_counter_ns()
    result = await call(client, asked, tracer, parent=root)
    elapsed = (time.perf_counter_ns() - started) / 1e6
    verdict, reason = (None, None)
    if result.error is None and result.finish_reason != "length":
        verdict, reason = parse(result.content)
    return {
        "fact": fact, "verdict": verdict, "reason": reason,
        "malformed": result.error is None and verdict is None, "error": result.error,
        "raw": result.content, "finish_reason": result.finish_reason,
        "prompt_tokens": result.usage.prompt_tokens if result.usage else None,
        "completion_tokens": result.usage.completion_tokens if result.usage else None,
        "duration_ms": round(elapsed, 3), "trace_id": result.trace_id,
    }


def read_control(path: Path, generation: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The control pairs and the file they came from; raises ValueError, before anything is judged, when a
    pair names a question the generation run lacks or an answer other than the run's.

    A control file pairs the answers of one generation run (its `generation_run`); a later run of the same
    bank gives other answers, so the file does not apply to it."""
    data = path.read_bytes()
    lines = list(jsonl.records(data.decode()))
    by_id = {q["id"]: q for q in generation["results"]["questions"]}
    missing = [line["id"] for line in lines if line["id"] not in by_id]
    if missing:
        raise ValueError(f"control: {', '.join(missing)} not in generation run {generation['run_id']}")
    differ = [line["id"] for line in lines if sha256(by_id[line["id"]]["answer"]) != line["answer_sha256"]]
    if differ:
        made_for = sorted({line.get("generation_run", "?") for line in lines})
        raise ValueError(
            f"control {differ[0]}: the generation run's answer is not the one the control names "
            f"({len(differ)} of {len(lines)} pairs differ); {path} was made from generation run(s) "
            f"{', '.join(made_for)}, not {generation['run_id']}; leave out --control for this run")
    return lines, {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


async def judge(
    settings: JudgeSettings, client: httpx.AsyncClient, server_manifest: Path, runs_dir: Path,
) -> int:
    generation = read_generation_run(runs_dir, settings.generation_run)
    facts, facts_file = read_facts(settings.facts)
    control_lines, control_file = read_control(settings.control, generation) if settings.control else ([], None)
    server, warning = await describe_server(client, server_manifest)
    if warning:
        print(warning, file=sys.stderr)
    served = server["endpoint"]["models"]
    if isinstance(served, list) and settings.model not in [m.get("id") for m in served]:
        raise ValueError(f"the judge server serves {[m.get('id') for m in served]}, not {settings.model!r}; pass --model")
    tracer = Tracer()
    request = ChatRequest(model=settings.model, messages=[], max_tokens=settings.max_tokens,
                          temperature=settings.temperature, stream=True,
                          options=sampling_options(settings.repetition_penalty))
    results = []
    generated = generation["results"]["questions"]
    for number, q in enumerate(generated, start=1):
        original = q["variant_of"] or q["id"]
        texts = facts[original]
        judged = []
        if q["error"] is None and not pure_abstention(q["answer"]):
            with tracer.span("rag.judge_answer", attributes={"id": q["id"]}) as root:
                for index, fact in enumerate(texts):
                    asked = await _ask(client, request, tracer, root, q["question"], fact, q["answer"])
                    judged.append({"fact_index": index, **asked})
        result_outcome, wrong = outcome(q, [j["verdict"] for j in judged])
        results.append({
            **{key: q[key] for key in ("id", "corpus", "language", "variant_of", "question", "trace_id")},
            "answer_sha256": sha256(q["answer"]),
            "finish_reason": q["finish_reason"],
            "gold_in_passages": q["gold_in_passages"],
            "outcome": result_outcome,
            "wrong": wrong,
            "abstention_appended": (
                result_outcome not in ("abstained", "no_answer") and prompt.abstention(q["answer"]) is not None
            ),
            "facts": judged,
        })
        if number % 25 == 0 or number == len(generated):
            print(f"judged {number}/{len(generated)}", file=sys.stderr)

    control = []
    if control_lines:
        by_id = {q["id"]: q for q in generated}
        for line in control_lines:
            q = by_id[line["id"]]
            with tracer.span("rag.judge_control", attributes={"id": line["id"]}) as root:
                asked = await _ask(client, request, tracer, root, q["question"], line["fact"], q["answer"])
            control.append({**{key: line[key] for key in ("id", "fact_from", "fact_index")}, **asked})
        print(f"judged {len(control)} control pairs", file=sys.stderr)

    record = {
        "schema_version": SCHEMA_VERSION,
        "command": COMMAND,
        "started_at": tracer.started_at(),
        "environment": {"client": describe_client(), "server": server},
        "workload": {
            "generation_run": {
                "run_id": settings.generation_run,
                "answer_template_sha256": generation["workload"]["prompt"]["template_sha256"],
                "answer_model": generation["workload"]["request"].get("model"),
                "questions": generation["workload"]["questions"],
            },
            "facts": facts_file,
            "control": control_file,
            "prompt": {"template_sha256": TEMPLATE_SHA256, "template": TEMPLATE, "sees": "question, fact, answer"},
            "request": request.parameters(),
            "concurrency": 1,
            "scoring": {
                "verdicts": list(VERDICTS),
                "parse": "exactly two non-blank lines, `VERDICT: <STATED|NOT_STATED|CONTRADICTED>` and "
                         "`REASON: <text>`; anything else, or a reply cut at max_tokens, is malformed",
                "outcomes": {
                    "correct": "every fact stated and none contradicted",
                    "wrong": "some fact contradicted, or some fact not stated",
                    "abstained": "the answer is only an abstention sentence; the judge is not asked",
                    "unjudged": "some fact's verdict is malformed or its request failed",
                    "no_answer": "the generation request failed",
                },
                "variants": "judged against their original's English facts",
                "control": "an answer paired with a fact of a question in another corpus; the right verdict "
                           "is not_stated by construction",
            },
        },
        "results": {"questions": results, "control": control},
    }
    run_id, run_dir = new_run_dir(runs_dir, tracer)
    record = {"run_id": run_id, **record}
    write_run(run_dir, record, tracer)
    for line in attribution_report(record, loose_hits(generation)):
        print(line)
    print(f"run_id={run_id} dir={run_dir}")
    return 0


def read_judge_run(runs_dir: Path, run_id: str) -> dict[str, Any]:
    record = read_run(runs_dir / run_id)
    if record.get("command") != COMMAND:
        raise ValueError(f"run {run_id} is a {record.get('command')!r} run, not {COMMAND!r}")
    return record


# --- attribution ------------------------------------------------------------

def _strict(q: dict[str, Any]) -> bool:
    return q["gold_in_passages"]["direct"]


def cells(hit: Callable[[dict[str, Any]], bool]) -> tuple[tuple[str, Callable[[dict[str, Any]], bool]], ...]:
    """The attribution cells for one definition of a retrieval hit."""
    return (
        ("hit, correct", lambda q: hit(q) and q["outcome"] == "correct"),
        ("hit, wrong", lambda q: hit(q) and q["outcome"] == "wrong"),
        ("miss, wrong", lambda q: not hit(q) and q["outcome"] == "wrong"),
        ("miss, correct", lambda q: not hit(q) and q["outcome"] == "correct"),
        ("hit, abstained", lambda q: hit(q) and q["outcome"] == "abstained"),
        ("miss, abstained", lambda q: not hit(q) and q["outcome"] == "abstained"),
        ("unjudged", lambda q: q["outcome"] in ("unjudged", "no_answer")),
    )


CELLS = cells(_strict)


def attribution_rows(results: list[dict[str, Any]], hit: Callable[[dict[str, Any]], bool] = _strict) -> list[list[str]]:
    table_cells = cells(hit)
    header = ["corpus", "language", "n", *(name for name, _ in table_cells), "appended abstention"]
    body = [header]
    for corpus, lang, members in _groups(results):
        body.append([
            corpus, lang, str(len(members)),
            *(str(sum(1 for q in members if test(q))) for _, test in table_cells),
            str(sum(1 for q in members if q["abstention_appended"])),
        ])
    return body


def loose_hits(generation: dict[str, Any]) -> dict[str, bool]:
    """Each question's loose hit (generation_eval.LOOSE_HIT), from its generation run."""
    return {q["id"]: loose_hit(q) for q in generation["results"]["questions"]}


def attribution_report(record: dict[str, Any], loose: dict[str, bool] | None = None) -> list[str]:
    """The judge's summary and the outcome-by-retrieval table; with `loose` (by question id, from the
    generation run), the same table again with the loose hit."""
    results = record["results"]["questions"]
    calls = [f for q in results for f in q["facts"]]
    malformed = sum(1 for f in calls if f["malformed"])
    errors = sum(1 for f in calls if f["error"])
    seconds = sum(f["duration_ms"] for f in calls) / 1000
    wrong = Counter(q["wrong"] for q in results if q["outcome"] == "wrong")
    lines = [
        f"judge={record['workload']['request']['model']} prompt={record['workload']['prompt']['template_sha256'][:12]} "
        f"generation_run={record['workload']['generation_run']['run_id']} answers={len(results)}",
        f"judge calls={len(calls)} malformed={malformed} failed={errors} time={seconds:.1f}s "
        f"({seconds / len(calls) if calls else 0:.2f}s per call)",
        "",
        "-- outcome by retrieval: hit = the k passages hold a direct gold span (strict); "
        "correct = every key fact stated, none contradicted",
        *table(attribution_rows(results)),
        f"wrong answers: {wrong['contradicted']} contradict a fact, {wrong['incomplete']} leave a fact unstated",
    ]
    if loose is not None:
        moved = [q["id"] for q in results if loose[q["id"]] and not _strict(q)]
        lines += [
            "",
            f"-- the same, hit = {LOOSE_HIT}",
            *table(attribution_rows(results, lambda q: loose[q["id"]])),
            f"loose hits that are not strict hits: {len(moved)} ({' '.join(moved) or 'none'})",
        ]
    return lines


# --- labels and calibration --------------------------------------------------

LABEL_KEYS = ("id", "fact_index", "fact", "language", "generation_run", "answer_sha256", "answer",
              "label", "reason", "labellers", "resolution")


def read_labels(path: Path) -> list[dict[str, Any]]:
    return jsonl.read(path)


def check_labels(labels: list[dict[str, Any]], facts: dict[str, list[str]], entries: list[dict[str, Any]]) -> list[str]:
    """Problems in the labelled set against the bank and the key facts."""
    by_id = {entry["id"]: entry for entry in entries}
    problems, seen = [], set()
    for number, line in enumerate(labels, start=1):
        where = f"labels line {number}"
        if not isinstance(line, dict) or set(line) != set(LABEL_KEYS):
            problems.append(f"{where}: keys must be exactly {list(LABEL_KEYS)}")
            continue
        entry = by_id.get(line["id"])
        if entry is None:
            problems.append(f"{where}: {line['id']} is not in the bank")
            continue
        original = entry.get("variant_of") or entry["id"]
        texts = facts.get(original, [])
        key = (line["id"], line["fact_index"])
        if key in seen:
            problems.append(f"{where}: {line['id']} fact {line['fact_index']} is labelled twice")
        seen.add(key)
        if not isinstance(line["fact_index"], int) or not 0 <= line["fact_index"] < len(texts):
            problems.append(f"{where}: {line['id']} has no fact {line['fact_index']}")
        elif line["fact"] != texts[line["fact_index"]]:
            problems.append(f"{where}: the fact text differs from {original}'s fact {line['fact_index']}")
        if line["language"] != entry["language"]:
            problems.append(f"{where}: language {line['language']!r} differs from the bank's {entry['language']!r}")
        if sha256(line["answer"]) != line["answer_sha256"]:
            problems.append(f"{where}: answer_sha256 is not the SHA-256 of the answer")
        if line["label"] not in VERDICTS:
            problems.append(f"{where}: label {line['label']!r} is not one of {list(VERDICTS)}")
        labellers = line["labellers"]
        if not isinstance(labellers, dict) or set(labellers) != set(LABELLERS) or \
                any(v not in VERDICTS for v in labellers.values()):
            problems.append(f"{where}: labellers must give A and B a label each")
        elif line["resolution"] not in RESOLUTIONS:
            problems.append(f"{where}: resolution must be one of {list(RESOLUTIONS)}")
        elif (line["resolution"] == "agreed") != (labellers["A"] == labellers["B"]):
            problems.append(f"{where}: resolution {line['resolution']!r} does not match the two labels")
        elif line["resolution"] == "agreed" and line["label"] != labellers["A"]:
            problems.append(f"{where}: an agreed label must be the labellers' label")
    return problems


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Cohen's kappa of (label, judged) pairs over the categories either uses."""
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[c] * right[c] for c in set(left) | set(right)) / (n * n)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def summary(pairs: list[tuple[str, str]], classes: tuple[str, ...]) -> dict[str, Any]:
    """Agreement, kappa, and per class precision (of the judge's verdicts of
    that class, how many the labels share) and recall (of the labels of that
    class, how many the judge finds), as (hits, out of)."""
    return {
        "n": len(pairs),
        "agree": sum(1 for a, b in pairs if a == b),
        "kappa": kappa(pairs),
        "precision": {c: (sum(1 for a, b in pairs if a == b == c), sum(1 for _, b in pairs if b == c)) for c in classes},
        "recall": {c: (sum(1 for a, b in pairs if a == b == c), sum(1 for a, _ in pairs if a == c)) for c in classes},
    }


BINARY = ("stated", "not_stated")


def binary(verdict: str) -> str:
    """Stated or not: what decides correct against wrong. Malformed stays malformed."""
    return verdict if verdict in ("stated", MALFORMED) else "not_stated"


def label_outcomes(record: dict[str, Any], labels: list[dict[str, Any]]) -> dict[str, str]:
    """Each judged answer's outcome as the labels decide it: code-decided
    outcomes (abstained, no_answer) as they are, the rest from the labelled
    facts when every fact is labelled."""
    labelled: dict[str, dict[int, str]] = {}
    for line in labels:
        labelled.setdefault(line["id"], {})[line["fact_index"]] = line["label"]
    found = {}
    for q in record["results"]["questions"]:
        if q["outcome"] in ("abstained", "no_answer"):
            found[q["id"]] = q["outcome"]
        elif q["id"] in labelled and len(labelled[q["id"]]) == len(q["facts"]):
            found[q["id"]] = outcome({"error": None, "answer": "x"}, [labelled[q["id"]][i] for i in range(len(q["facts"]))])[0]
    return found


def calibration(record: dict[str, Any], labels: list[dict[str, Any]]) -> dict[str, Any]:
    """The judge against the labels, only on the pairs it was asked; the
    "always STATED" judge on the same pairs as the baseline."""
    by_id = {q["id"]: q for q in record["results"]["questions"]}
    pairs, languages, decided, missing = [], [], 0, 0
    for line in labels:
        q = by_id.get(line["id"])
        if q is None:
            missing += 1
            continue
        if q["answer_sha256"] != line["answer_sha256"]:
            raise ValueError(f"{line['id']}: the judged answer is not the labelled answer (SHA-256 differs)")
        if q["outcome"] in ("abstained", "no_answer"):
            decided += 1
            continue
        fact = q["facts"][line["fact_index"]]
        pairs.append((line["label"], fact["verdict"] if fact["verdict"] is not None else MALFORMED))
        languages.append(line["language"])
    by_labels = label_outcomes(record, labels)
    answers = [(by_labels[q["id"]], q["outcome"]) for q in record["results"]["questions"]
               if q["id"] in by_labels and q["outcome"] not in ("abstained", "no_answer")]
    return {
        "decided_by_code": decided,
        "not_in_run": missing,
        "malformed": sum(1 for _, b in pairs if b == MALFORMED),
        "three": summary(pairs, VERDICTS),
        "three_baseline": summary([(a, "stated") for a, _ in pairs], VERDICTS),
        "binary": summary([(binary(a), binary(b)) for a, b in pairs], BINARY),
        "binary_baseline": summary([(binary(a), "stated") for a, _ in pairs], BINARY),
        "answers": summary(answers, ("correct", "wrong")),
        "answers_baseline": summary([(a, "correct") for a, _ in answers], ("correct", "wrong")),
        "per_language": {
            lang: summary([p for p, l in zip(pairs, languages) if l == lang], VERDICTS)
            for lang in sorted(set(languages))
        },
        "confusion": {
            label: [sum(1 for a, b in pairs if a == label and b == c) for c in (*VERDICTS, MALFORMED)]
            for label in VERDICTS
        },
    }


def _frac(hits: int, n: int) -> str:
    return f"{hits}/{n} = {hits / n:.3f}" if n else "-"


def _kappa(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def calibration_report(found: dict[str, Any]) -> list[str]:
    three, base = found["three"], found["three_baseline"]
    if not three["n"]:
        return ["-- calibration: no labelled pair was judged"]
    rows = [["measure", "judge", "always STATED"]]
    rows.append(["three verdicts: agreement", _frac(three["agree"], three["n"]), _frac(base["agree"], base["n"])])
    rows.append(["three verdicts: kappa", _kappa(three["kappa"]), _kappa(base["kappa"])])
    for c in VERDICTS:
        rows.append([f"{c}: precision", _frac(*three["precision"][c]), _frac(*base["precision"][c])])
        rows.append([f"{c}: recall", _frac(*three["recall"][c]), _frac(*base["recall"][c])])
    bi, bbase = found["binary"], found["binary_baseline"]
    rows.append(["stated or not: agreement", _frac(bi["agree"], bi["n"]), _frac(bbase["agree"], bbase["n"])])
    rows.append(["stated or not: kappa", _kappa(bi["kappa"]), _kappa(bbase["kappa"])])
    for c in BINARY:
        rows.append([f"{c} (binary): precision", _frac(*bi["precision"][c]), _frac(*bbase["precision"][c])])
        rows.append([f"{c} (binary): recall", _frac(*bi["recall"][c]), _frac(*bbase["recall"][c])])
    ans, abase = found["answers"], found["answers_baseline"]
    rows.append(["answer outcome: agreement", _frac(ans["agree"], ans["n"]), _frac(abase["agree"], abase["n"])])
    rows.append(["answer outcome: kappa", _kappa(ans["kappa"]), _kappa(abase["kappa"])])
    for c in ("correct", "wrong"):
        rows.append([f"{c} answers: precision", _frac(*ans["precision"][c]), _frac(*abase["precision"][c])])
        rows.append([f"{c} answers: recall", _frac(*ans["recall"][c]), _frac(*abase["recall"][c])])
    lines = [
        f"-- calibration: {three['n']} labelled pairs the judge was asked; {found['decided_by_code']} labelled pairs "
        f"decided by code (pure abstentions, failed answers) are left out; {found['not_in_run']} labels are not in "
        f"this run; malformed replies {found['malformed']} (counted as disagreements)",
        *table(rows),
        "per language (three verdicts): " + "  ".join(
            f"{lang} {_frac(s['agree'], s['n'])} kappa {_kappa(s['kappa'])}" for lang, s in found["per_language"].items()),
        "confusion (rows: label; columns: judge)",
        *table([["label", *VERDICTS, MALFORMED],
                *([label, *map(str, row)] for label, row in found["confusion"].items())]),
    ]
    return lines


def control_report(record: dict[str, Any]) -> list[str]:
    control = record["results"].get("control") or []
    if not control:
        return ["-- control: none in this run"]
    counts = Counter(c["verdict"] if c["verdict"] is not None else MALFORMED for c in control)
    wrong = counts["stated"] + counts["contradicted"]
    return [
        f"-- control: {len(control)} mismatched pairs (answer with another corpus's fact; right verdict not_stated): "
        + "  ".join(f"{c} {counts[c]}" for c in (*VERDICTS, MALFORMED))
        + f"; said STATED or CONTRADICTED on {_frac(wrong, len(control))}"
    ]


def reference_report(record: dict[str, Any], labels: list[dict[str, Any]]) -> list[str]:
    """The outcome-by-retrieval table with the labels' outcomes in place of the
    judge's, and how many answers the two put in the same cell."""
    by_labels = label_outcomes(record, labels)
    results = record["results"]["questions"]
    if len(by_labels) < len(results):
        return [f"-- reference: the labels decide {len(by_labels)} of {len(results)} answers; no reference table"]
    reference = [{**q, "outcome": by_labels[q["id"]], "wrong": None} for q in results]
    same = sum(1 for q in results if q["outcome"] == by_labels[q["id"]])
    disagree = [q["id"] for q in results if q["outcome"] != by_labels[q["id"]]]
    return [
        "-- reference: the same table with the labels deciding each answer",
        *table(attribution_rows(reference)),
        f"answers in the same cell as the judge's: {same}/{len(results)}; differ: {' '.join(disagree) or 'none'}",
    ]


CONTROL_NAME = "judge-control.jsonl"
CONTROL_KEYS = ("id", "fact_from", "fact_index", "fact", "generation_run", "answer_sha256", "expected")


def check_control(control: list[dict[str, Any]], facts: dict[str, list[str]], entries: list[dict[str, Any]]) -> list[str]:
    """Problems in the control pairs: each pairs a bank question's answer with
    a fact of an English original in another corpus, expected not_stated."""
    by_id = {entry["id"]: entry for entry in entries}
    problems, seen = [], set()
    for number, line in enumerate(control, start=1):
        where = f"control line {number}"
        if not isinstance(line, dict) or set(line) != set(CONTROL_KEYS):
            problems.append(f"{where}: keys must be exactly {list(CONTROL_KEYS)}")
            continue
        entry, source = by_id.get(line["id"]), by_id.get(line["fact_from"])
        if entry is None or source is None:
            problems.append(f"{where}: {line['id']} or {line['fact_from']} is not in the bank")
            continue
        if source.get("variant_of"):
            problems.append(f"{where}: fact_from {line['fact_from']} is a variant; name its original")
        elif not 0 <= line["fact_index"] < len(facts.get(line["fact_from"], [])) or \
                facts[line["fact_from"]][line["fact_index"]] != line["fact"]:
            problems.append(f"{where}: the fact is not {line['fact_from']}'s fact {line['fact_index']}")
        if entry["corpus"] == source["corpus"]:
            problems.append(f"{where}: {line['id']} and {line['fact_from']} are in the same corpus")
        if line["expected"] != "not_stated":
            problems.append(f"{where}: expected must be not_stated")
        if line["id"] in seen:
            problems.append(f"{where}: {line['id']} has two control pairs")
        seen.add(line["id"])
    return problems


def repeat_report(record: dict[str, Any], other: dict[str, Any]) -> list[str]:
    """How many verdicts and raw outputs another run of the same judge repeats."""
    mine = {(q["id"], f["fact_index"]): f for q in record["results"]["questions"] for f in q["facts"]}
    theirs = {(q["id"], f["fact_index"]): f for q in other["results"]["questions"] for f in q["facts"]}
    shared = mine.keys() & theirs.keys()
    same_verdict = sum(1 for k in shared if mine[k]["verdict"] == theirs[k]["verdict"])
    same_raw = sum(1 for k in shared if mine[k]["raw"] == theirs[k]["raw"])
    outcomes = sum(1 for a, b in zip(record["results"]["questions"], other["results"]["questions"])
                   if a["id"] == b["id"] and a["outcome"] == b["outcome"])
    return [f"-- repeat against {other['run_id']}: verdicts {same_verdict}/{len(shared)} identical, "
            f"raw outputs {same_raw}/{len(shared)}, answer outcomes {outcomes}/{len(record['results']['questions'])}"]


def print_report(runs_dir: Path, run_id: str, labels_path: Path | None, against: str | None) -> int:
    record = read_judge_run(runs_dir, run_id)
    generation_run = record["workload"]["generation_run"]["run_id"]
    try:
        loose = loose_hits(read_generation_run(runs_dir, generation_run))
    except FileNotFoundError:
        loose = None
    for line in attribution_report(record, loose):
        print(line)
    if loose is None:
        print(f"-- loose hit: generation run {generation_run} is not in {runs_dir}; no loose table")
    if labels_path is not None:
        labels = read_labels(labels_path)
        print()
        for line in calibration_report(calibration(record, labels)):
            print(line)
        print()
        for line in reference_report(record, labels):
            print(line)
    print()
    for line in control_report(record):
        print(line)
    if against:
        print()
        for line in repeat_report(record, read_judge_run(runs_dir, against)):
            print(line)
    return 0


def outcomes_by_id(runs_dir: Path, run_id: str, generation_run: str) -> dict[str, dict[str, Any]]:
    """The judge run's questions by id, for listing a generation run's answers by outcome."""
    record = read_judge_run(runs_dir, run_id)
    if record["workload"]["generation_run"]["run_id"] != generation_run:
        raise ValueError(f"judge run {run_id} judged {record['workload']['generation_run']['run_id']}, "
                         f"not {generation_run}")
    return {q["id"]: q for q in record["results"]["questions"]}


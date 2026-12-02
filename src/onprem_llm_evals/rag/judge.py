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
import json
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals.chat import ChatRequest, call, describe_server
from onprem_llm_evals.rag import prompt
from onprem_llm_evals.rag.generation_eval import _groups, read_generation_run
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
    facts = {line["id"]: [f["fact"] for f in line["facts"]] for line in map(json.loads, data.decode().splitlines())}
    return facts, {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}


@dataclass(frozen=True)
class JudgeSettings:
    generation_run: str
    facts: Path
    model: str
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = 0.0


async def judge(
    settings: JudgeSettings, client: httpx.AsyncClient, server_manifest: Path, runs_dir: Path,
) -> int:
    generation = read_generation_run(runs_dir, settings.generation_run)
    facts, facts_file = read_facts(settings.facts)
    server, warning = await describe_server(client, server_manifest)
    if warning:
        print(warning, file=sys.stderr)
    served = server["endpoint"]["models"]
    if isinstance(served, list) and settings.model not in [m.get("id") for m in served]:
        raise ValueError(f"the judge server serves {[m.get('id') for m in served]}, not {settings.model!r}; pass --model")
    tracer = Tracer()
    request = ChatRequest(model=settings.model, messages=[], max_tokens=settings.max_tokens,
                          temperature=settings.temperature, stream=True)
    results = []
    generated = generation["results"]["questions"]
    for number, q in enumerate(generated, start=1):
        original = q["variant_of"] or q["id"]
        texts = facts[original]
        judged = []
        if q["error"] is None and not pure_abstention(q["answer"]):
            with tracer.span("rag.judge_answer", attributes={"id": q["id"]}) as root:
                for index, fact in enumerate(texts):
                    asked = replace(request, messages=messages(q["question"], fact, q["answer"]))
                    started = time.perf_counter_ns()
                    result = await call(client, asked, tracer, parent=root)
                    elapsed = (time.perf_counter_ns() - started) / 1e6
                    verdict, reason = (None, None)
                    if result.error is None and result.finish_reason != "length":
                        verdict, reason = parse(result.content)
                    judged.append({
                        "fact_index": index, "fact": fact, "verdict": verdict, "reason": reason,
                        "malformed": result.error is None and verdict is None, "error": result.error,
                        "raw": result.content, "finish_reason": result.finish_reason,
                        "prompt_tokens": result.usage.prompt_tokens if result.usage else None,
                        "completion_tokens": result.usage.completion_tokens if result.usage else None,
                        "duration_ms": round(elapsed, 3), "trace_id": result.trace_id,
                    })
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
            },
        },
        "results": {"questions": results},
    }
    run_id, run_dir = new_run_dir(runs_dir, tracer)
    record = {"run_id": run_id, **record}
    write_run(run_dir, record, tracer)
    for line in attribution_report(record):
        print(line)
    print(f"run_id={run_id} dir={run_dir}")
    return 0


def read_judge_run(runs_dir: Path, run_id: str) -> dict[str, Any]:
    record = read_run(runs_dir / run_id)
    if record.get("command") != COMMAND:
        raise ValueError(f"run {run_id} is a {record.get('command')!r} run, not {COMMAND!r}")
    return record


# --- attribution ------------------------------------------------------------

CELLS = (
    ("hit, correct", lambda q: q["gold_in_passages"]["direct"] and q["outcome"] == "correct"),
    ("hit, wrong", lambda q: q["gold_in_passages"]["direct"] and q["outcome"] == "wrong"),
    ("miss, wrong", lambda q: not q["gold_in_passages"]["direct"] and q["outcome"] == "wrong"),
    ("miss, correct", lambda q: not q["gold_in_passages"]["direct"] and q["outcome"] == "correct"),
    ("hit, abstained", lambda q: q["gold_in_passages"]["direct"] and q["outcome"] == "abstained"),
    ("miss, abstained", lambda q: not q["gold_in_passages"]["direct"] and q["outcome"] == "abstained"),
    ("unjudged", lambda q: q["outcome"] in ("unjudged", "no_answer")),
)


def attribution_rows(results: list[dict[str, Any]]) -> list[list[str]]:
    header = ["corpus", "language", "n", *(name for name, _ in CELLS), "appended abstention"]
    body = [header]
    for corpus, lang, members in _groups(results):
        body.append([
            corpus, lang, str(len(members)),
            *(str(sum(1 for q in members if test(q))) for _, test in CELLS),
            str(sum(1 for q in members if q["abstention_appended"])),
        ])
    return body


def attribution_report(record: dict[str, Any]) -> list[str]:
    results = record["results"]["questions"]
    calls = [f for q in results for f in q["facts"]]
    malformed = sum(1 for f in calls if f["malformed"])
    errors = sum(1 for f in calls if f["error"])
    seconds = sum(f["duration_ms"] for f in calls) / 1000
    wrong = Counter(q["wrong"] for q in results if q["outcome"] == "wrong")
    return [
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


# --- labels and calibration --------------------------------------------------

LABEL_KEYS = ("id", "fact_index", "fact", "language", "generation_run", "answer_sha256", "answer",
              "label", "reason", "labellers", "resolution")


def read_labels(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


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


def calibration(record: dict[str, Any], labels: list[dict[str, Any]]) -> dict[str, Any]:
    """The judge's verdicts against the labels, on the labelled pairs it was asked about."""
    by_id = {q["id"]: q for q in record["results"]["questions"]}
    pairs, by_language, skipped = [], {}, Counter()
    for line in labels:
        q = by_id.get(line["id"])
        if q is None:
            skipped["not in the judge run"] += 1
            continue
        if q["answer_sha256"] != line["answer_sha256"]:
            raise ValueError(f"{line['id']}: the judged answer is not the labelled answer (SHA-256 differs)")
        if q["outcome"] in ("abstained", "no_answer"):
            skipped[f"{q['outcome']} (decided without the judge)"] += 1
            continue
        fact = q["facts"][line["fact_index"]]
        judged = fact["verdict"] if fact["verdict"] is not None else MALFORMED
        pairs.append((line["label"], judged))
        by_language.setdefault(line["language"], []).append((line["label"], judged))
    classes = [*VERDICTS, MALFORMED]
    confusion = {label: Counter(j for l, j in pairs if l == label) for label in VERDICTS}
    answers = {}
    for line in labels:
        answers.setdefault(line["id"], {})[line["fact_index"]] = line["label"]
    answer_pairs = []
    for qid, labelled in answers.items():
        q = by_id.get(qid)
        if q is None or q["outcome"] in ("abstained", "no_answer") or len(labelled) != len(q["facts"]):
            continue
        expected = outcome({"error": None, "answer": "x"}, [labelled[i] for i in range(len(q["facts"]))])[0]
        answer_pairs.append((expected, q["outcome"]))
    return {
        "n": len(pairs),
        "agreement": sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else None,
        "kappa": kappa(pairs),
        "malformed": sum(1 for _, b in pairs if b == MALFORMED),
        "per_class": {c: (sum(1 for a, b in pairs if a == c and b == c), sum(1 for a, _ in pairs if a == c))
                      for c in VERDICTS},
        "per_language": {lang: (sum(1 for a, b in items if a == b), len(items))
                         for lang, items in sorted(by_language.items())},
        "confusion": {label: [confusion[label][c] for c in classes] for label in VERDICTS},
        "classes": classes,
        "answers": (sum(1 for a, b in answer_pairs if a == b), len(answer_pairs)),
        "skipped": dict(skipped),
    }


def calibration_report(found: dict[str, Any]) -> list[str]:
    if not found["n"]:
        return ["-- calibration: no labelled pair was judged"]
    lines = [
        f"-- calibration against the labels: {found['n']} labelled pairs the judge was asked about"
        + (f" (skipped: {found['skipped']})" if found["skipped"] else ""),
        f"agreement {found['agreement']:.3f}  kappa {found['kappa']:.3f}  malformed {found['malformed']}  "
        f"answer outcome agreement {found['answers'][0]}/{found['answers'][1]}",
        "per class (judge agrees / labelled): " + "  ".join(
            f"{c} {a}/{n}" for c, (a, n) in found["per_class"].items()),
        "per language: " + "  ".join(f"{lang} {a}/{n}" for lang, (a, n) in found["per_language"].items()),
        "confusion (rows: label; columns: judge)",
        *table([["label", *found["classes"]], *([label, *map(str, row)] for label, row in found["confusion"].items())]),
    ]
    return lines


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
    for line in attribution_report(record):
        print(line)
    if labels_path is not None:
        print()
        for line in calibration_report(calibration(record, read_labels(labels_path))):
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


"""The retrieval question bank: format, offline validation, and quote resolution.

The bank is a JSONL file, one question per line. Each answer is a span of a
document's canonical text, `(doc_id, start, end)`, with the quoted text kept
next to the offsets so a parser change that moves the text is caught by
`check` instead of silently scoring against the wrong passage. Any one span of
a question answers it on its own.

Spans are written as a document plus a quote; `resolve` turns the quote into
offsets and refuses a quote that is absent or occurs more than once. Each span
records its `source` (see SOURCES).
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onprem_llm_evals import jsonl
from onprem_llm_evals.rag.index import index_dir
from onprem_llm_evals.rag.parse import Heading, heading_path

DEFAULT_BANK = Path("questions/retrieval.jsonl")
# Key facts: the reference answer of each English original (see `check_facts`),
# in this file next to the bank.
FACTS_NAME = "facts.jsonl"
FACTS_PER_QUESTION = (1, 3)
FACT_KEYS = ("fact", "support")
SUPPORT_KEYS = ("doc_id", "start", "end", "quote")
LANGUAGES = ("en", "zh-TW")
# Where a span came from:
# - authored: written with the question, before any retrieval ran against the bank;
# - pooled: a passage retrieved in a run's top 10 that answers the question on its own;
# - review: added during review, not taken from a retrieved ranking.
SOURCES = ("authored", "pooled", "review")
# How well a span answers on its own, from a review of every span against the
# official documentation sites. The primary gold set is the `direct` spans.
GRADES = {
    "direct": "the span alone states the answer; a reader needs nothing else",
    "indirect": "on topic and the answer can be worked out, but the span does not state it, "
                "or it answers only part of a two-part question",
}
TYPES = {
    "definition": "what a term, option, property, or return value means, stated in prose",
    "table-row": "the definition sits in one row of a table (props, options, fields)",
    "how-to": "how to do a task; the answer is a procedure or a code sample with its sentence",
    "behavior": "what happens in a given situation: defaults, edge cases, ordering, side effects",
    "caveat": "a limitation, pitfall, or rule the docs warn about",
}
ENTRY_KEYS = ("id", "corpus", "language", "type", "names_api", "variant_of", "question", "answers")
SPAN_KEYS = ("doc_id", "start", "end", "source", "grade", "quote")


@dataclass(frozen=True)
class DocumentText:
    doc_id: str
    corpus: str
    title: str | None
    text: str
    headings: tuple[Heading, ...]

    def heading_path(self, offset: int) -> tuple[str, ...]:
        return heading_path(self.headings, offset)


def load_documents(rag_dir: Path, collection: str, corpora: set[str] | None = None) -> dict[str, DocumentText]:
    """Canonical texts written by `rag index`, keyed by doc_id."""
    directory = index_dir(rag_dir, collection) / "documents"
    if not directory.is_dir():
        raise FileNotFoundError(f"{directory} not found; run `rag index` first")
    documents: dict[str, DocumentText] = {}
    for path in sorted(directory.glob("*.jsonl")):
        if corpora is not None and path.stem not in corpora:
            continue
        with path.open() as lines:
            for line in lines:
                record = json.loads(line)
                documents[record["doc_id"]] = DocumentText(
                    doc_id=record["doc_id"],
                    corpus=record["corpus"],
                    title=record.get("title"),
                    text=record["text"],
                    headings=tuple(Heading(*heading) for heading in record["headings"]),
                )
    return documents


def read_bank(path: Path) -> list[dict[str, Any]]:
    return read_bank_and_describe(path)[0]


def read_bank_and_describe(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The entries and the run record's description of them, from one read of
    the file, so a run's recorded SHA-256 is that of the bank it scored."""
    data = path.read_bytes()
    entries = []
    for number, line in enumerate(jsonl.lines(data.decode()), start=1):
        if line.strip():
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: {error}") from None
    described = {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "entries": len(entries)}
    return entries, described


def write_bank(path: Path, entries: list[dict[str, Any]]) -> None:
    """One entry per line, keys in a fixed order, so diffs stay line-sized."""
    lines = []
    for entry in entries:
        ordered = {key: entry.get(key) for key in ENTRY_KEYS}
        ordered["answers"] = [
            {key: span.get(key) for key in SPAN_KEYS} for span in entry.get("answers") or []
        ]
        lines.append(json.dumps(ordered, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n")


def bank_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def occurrences(text: str, quote: str) -> list[int]:
    found, start = [], text.find(quote)
    while start != -1:
        found.append(start)
        start = text.find(quote, start + 1)
    return found


def locate(document: DocumentText, quote: str) -> int:
    """The quote's start offset; it must occur exactly once in the document."""
    if not quote:
        raise ValueError(f"{document.doc_id}: empty quote")
    found = occurrences(document.text, quote)
    if not found:
        raise ValueError(f"{document.doc_id}: quote not found: {quote[:80]!r}")
    if len(found) > 1:
        raise ValueError(
            f"{document.doc_id}: quote occurs {len(found)} times (at {found[:5]}); "
            f"extend it until it is unique: {quote[:80]!r}"
        )
    return found[0]


def resolve(entries: list[dict[str, Any]], documents: dict[str, DocumentText]) -> list[str]:
    """Fill `start`/`end` of spans that lack them, and copy each English
    question's answers onto its variants. Returns one message per failure;
    entries that fail keep their spans unresolved."""
    errors: list[str] = []
    for entry in entries:
        for span in entry.get("answers") or []:
            if span.get("start") is not None and span.get("end") is not None:
                continue
            document = documents.get(span.get("doc_id", ""))
            if document is None:
                errors.append(f"{entry.get('id')}: no document {span.get('doc_id')!r}")
                continue
            try:
                start = locate(document, span.get("quote") or "")
            except ValueError as error:
                errors.append(f"{entry.get('id')}: {error}")
                continue
            span["start"], span["end"] = start, start + len(span["quote"])
            span.setdefault("source", "authored")
    by_id = {entry.get("id"): entry for entry in entries}
    for entry in entries:
        original = by_id.get(entry.get("variant_of"))
        if original is not None:
            entry["answers"] = [dict(span) for span in original.get("answers") or []]
    return errors


def _span_problems(entry_id: str, corpus: str, span: dict[str, Any], documents: dict[str, DocumentText]) -> list[str]:
    where = f"{entry_id}: {span.get('doc_id')} [{span.get('start')}:{span.get('end')}]"
    problems = []
    if set(span) != set(SPAN_KEYS):
        problems.append(f"{where}: span keys are {sorted(span)}, want {sorted(SPAN_KEYS)}")
    if span.get("source") not in SOURCES:
        problems.append(f"{where}: source {span.get('source')!r} is not one of {SOURCES}")
    if span.get("grade") not in GRADES:
        problems.append(f"{where}: grade {span.get('grade')!r} is not one of {list(GRADES)}")
    document = documents.get(span.get("doc_id", ""))
    if document is None:
        return problems + [f"{where}: document not in the index"]
    if document.corpus != corpus:
        problems.append(f"{where}: document is in corpus {document.corpus}, the question in {corpus}")
    start, end, quote = span.get("start"), span.get("end"), span.get("quote")
    if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(document.text)):
        return problems + [f"{where}: offsets out of range (document has {len(document.text)} characters)"]
    if document.text[start:end] != quote:
        found = occurrences(document.text, quote or "")
        if found:
            hint = f"the quote now occurs at {found[:5]}; re-anchor it"
        else:
            hint = "the quote no longer occurs anywhere in the document"
        problems.append(f"{where}: quote does not match the canonical text; {hint}")
    return problems


def check(entries: list[dict[str, Any]], documents: dict[str, DocumentText]) -> list[str]:
    """Every problem with the bank, one message each; empty when it is valid."""
    problems: list[str] = []
    ids = [entry.get("id") for entry in entries]
    for entry_id in sorted({i for i in ids if ids.count(i) > 1}, key=str):
        problems.append(f"{entry_id}: id is used {ids.count(entry_id)} times")
    by_id = {entry.get("id"): entry for entry in entries}
    corpora = {document.corpus for document in documents.values()}
    for entry in entries:
        entry_id = str(entry.get("id"))
        if set(entry) != set(ENTRY_KEYS):
            problems.append(f"{entry_id}: keys are {sorted(entry)}, want {sorted(ENTRY_KEYS)}")
        if not isinstance(entry.get("id"), str) or not entry.get("id"):
            problems.append(f"{entry_id}: id must be a non-empty string")
        if entry.get("corpus") not in corpora:
            problems.append(f"{entry_id}: corpus {entry.get('corpus')!r} is not in the index")
        if entry.get("language") not in LANGUAGES:
            problems.append(f"{entry_id}: language {entry.get('language')!r} is not one of {LANGUAGES}")
        if entry.get("type") not in TYPES:
            problems.append(f"{entry_id}: type {entry.get('type')!r} is not one of {list(TYPES)}")
        if not isinstance(entry.get("names_api"), bool):
            problems.append(f"{entry_id}: names_api must be true or false")
        if not isinstance(entry.get("question"), str) or not entry.get("question", "").strip():
            problems.append(f"{entry_id}: question is empty")
        answers = entry.get("answers")
        if not isinstance(answers, list) or not answers:
            problems.append(f"{entry_id}: needs at least one answer span")
            answers = []
        for span in answers:
            problems += _span_problems(entry_id, str(entry.get("corpus")), span, documents)
        if answers and not any(span.get("grade") == "direct" for span in answers):
            problems.append(f"{entry_id}: needs at least one direct answer span")
        keys = [(s.get("doc_id"), s.get("start"), s.get("end")) for s in answers]
        if len(set(keys)) != len(keys):
            problems.append(f"{entry_id}: the same span is listed twice")
        problems += _variant_problems(entry, by_id)
    return problems


def _variant_problems(entry: dict[str, Any], by_id: dict[Any, dict[str, Any]]) -> list[str]:
    entry_id, target = entry.get("id"), entry.get("variant_of")
    if target is None:
        if entry.get("language") != "en":
            return [f"{entry_id}: a {entry.get('language')} question must be a variant_of an English one"]
        return []
    original = by_id.get(target)
    if original is None:
        return [f"{entry_id}: variant_of {target!r} is not in the bank"]
    problems = []
    if original.get("language") != "en" or original.get("variant_of") is not None:
        problems.append(f"{entry_id}: variant_of {target} must be an English original")
    if entry.get("language") == "en":
        problems.append(f"{entry_id}: a variant must not be English")
    for key in ("corpus", "type", "names_api"):
        if entry.get(key) != original.get(key):
            problems.append(f"{entry_id}: {key} differs from {target}")
    if entry.get("answers") != original.get("answers"):
        problems.append(f"{entry_id}: answers differ from {target}; run `rag questions resolve`")
    return problems


def read_facts(path: Path) -> list[dict[str, Any]]:
    """One line per English original: `id` and `facts`, each fact a sentence
    an answer must state plus the direct spans that support it."""
    return read_bank(path)


def check_facts(facts: list[dict[str, Any]], entries: list[dict[str, Any]]) -> list[str]:
    """Every problem with the facts file against the bank, one message each.

    Each English original has 1 to 3 facts and no other question has any
    (a zh-TW variant uses its original's facts); each support names a direct
    span of that question by `(doc_id, start, end)`, and its quote lies inside
    that span's text.
    """
    low, high = FACTS_PER_QUESTION
    problems: list[str] = []
    originals = {e.get("id"): e for e in entries if e.get("variant_of") is None}
    seen: set[Any] = set()
    for line in facts:
        entry_id = line.get("id")
        if entry_id in seen:
            problems.append(f"{entry_id}: facts listed twice")
        seen.add(entry_id)
        if set(line) != {"id", "facts"}:
            problems.append(f"{entry_id}: keys are {sorted(line)}, want ['facts', 'id']")
        entry = originals.get(entry_id)
        if entry is None:
            problems.append(f"{entry_id}: not an English original in the bank")
            continue
        listed = line.get("facts")
        if not isinstance(listed, list) or not low <= len(listed) <= high:
            problems.append(f"{entry_id}: needs {low} to {high} facts, has {len(listed) if isinstance(listed, list) else listed!r}")
            listed = listed if isinstance(listed, list) else []
        spans = {(s.get("doc_id"), s.get("start"), s.get("end")): s for s in entry.get("answers") or []}
        for number, fact in enumerate(listed, start=1):
            where = f"{entry_id} fact {number}"
            if not isinstance(fact, dict):
                problems.append(f"{where}: must be an object with {list(FACT_KEYS)}")
                continue
            if set(fact) != set(FACT_KEYS):
                problems.append(f"{where}: keys are {sorted(fact)}, want {sorted(FACT_KEYS)}")
            if not isinstance(fact.get("fact"), str) or not fact.get("fact", "").strip():
                problems.append(f"{where}: the fact is empty")
            if not fact.get("support"):
                problems.append(f"{where}: no supporting span")
            supports = fact.get("support") or []
            if not isinstance(supports, list) or not all(isinstance(item, dict) for item in supports):
                problems.append(f"{where}: support must be a list of objects with {list(SUPPORT_KEYS)}")
                continue
            for support in supports:
                key = (support.get("doc_id"), support.get("start"), support.get("end"))
                span = spans.get(key)
                if set(support) != set(SUPPORT_KEYS):
                    problems.append(f"{where}: support keys are {sorted(support)}, want {sorted(SUPPORT_KEYS)}")
                if span is None:
                    problems.append(f"{where}: {key[0]} [{key[1]}:{key[2]}] is not an answer span of {entry_id}")
                elif span.get("grade") != "direct":
                    problems.append(f"{where}: {key[0]} [{key[1]}:{key[2]}] is {span.get('grade')}, not direct")
                elif not support.get("quote") or support["quote"] not in (span.get("quote") or ""):
                    problems.append(f"{where}: the quote is not inside {key[0]} [{key[1]}:{key[2]}]: {str(support.get('quote'))[:80]!r}")
    for entry_id in originals:
        if entry_id not in seen:
            problems.append(f"{entry_id}: no facts")
    return problems


def describe(path: Path, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """What the run record keeps about the bank: enough to tell two banks apart."""
    return {"path": str(path), "sha256": bank_sha256(path), "entries": len(entries)}

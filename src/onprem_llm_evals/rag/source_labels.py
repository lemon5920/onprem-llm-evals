"""Whether a source's label points at the section its answer is in; offline, from a generation run.

A passage's label (prompt.source_label) is the heading path where the passage starts. When the passage runs
into the next section, an answer in that section sits under a heading the label does not name. This reads a
generation run and the index's documents (`.rag/<collection>/documents/`, the headings), calls no model, and
reports, per question that had a direct answer in its passages and answered without abstaining:

- an answer passage: one of the k passages that overlaps a `direct` gold span;
- where its answer is: the heading path at the span's first character inside the passage;
- the label points at it when every heading of that path began at or before the passage start (so the path
  is within the label's); otherwise it is a mismatch: the answer is in a section that begins inside the
  passage, which the label does not name. A passage with several direct spans points at its answer when
  one of them does;
- cited: the answer cites one of the question's answer passages.

A question with several answer passages is a mismatch by one of three rules: `all` (every answer passage),
`top` (the best-ranked answer passage), `any` (at least one). With a second rule (`--preview covered`), it
also rebuilds every label of the run's passages both ways and reports what would change.
"""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from onprem_llm_evals.rag import prompt
from onprem_llm_evals.rag.generation_eval import checks
from onprem_llm_evals.rag.parse import Heading
from onprem_llm_evals.rag.questions import DocumentText

RULES = {
    "all": "every answer passage of the question is a mismatch",
    "top": "the best-ranked answer passage is a mismatch",
    "any": "at least one answer passage is a mismatch",
}


def heading_stack(headings: Sequence[Heading], offset: int) -> list[Heading]:
    """The headings in effect at `offset`, outermost first (parse.heading_path, as headings)."""
    stack: list[Heading] = []
    for heading in headings:
        if heading.start > offset:
            break
        while stack and stack[-1].level >= heading.level:
            stack.pop()
        stack.append(heading)
    return stack


@dataclass(frozen=True)
class AnswerPassage:
    question: str
    corpus: str
    rank: int
    cited: bool
    label: str              # the `start` label the run gave the model
    answer_path: tuple[str, ...]
    opened: tuple[str, ...]  # the outermost headings of the answer path that began inside the passage
    mismatch: bool
    covered_label: str
    covered_points: bool    # the `covered` label names the outermost section of the answer path that began inside
    covered_names_own: bool  # it names the deepest heading of the answer path that began inside


def answer_passages(record: dict[str, Any], documents: dict[str, DocumentText]) -> dict[str, list[AnswerPassage]]:
    """Per question in the analysis (a direct answer in the passages, answered, no abstention), its answer passages."""
    found: dict[str, list[AnswerPassage]] = {}
    for q in record["results"]["questions"]:
        result = checks(q)
        if not (q["gold_in_passages"]["direct"] and result["answered"] and not result["abstained"]):
            continue
        spans = [s for s in q["answers"] if s["grade"] == "direct"]
        rows = []
        for passage in q["passages"]:
            inside = [s for s in spans if s["doc_id"] == passage["doc_id"]
                      and s["start"] < passage["end"] and s["end"] > passage["start"]]
            if not inside:
                continue
            document = documents[passage["doc_id"]]
            start_path = [h.title for h in heading_stack(document.headings, passage["start"])]
            opened_all = prompt.opened_sections(document.headings, passage["start"], passage["end"])
            shown = prompt.shown_sections(opened_all)
            best = None
            for span in inside:
                stack = heading_stack(document.headings, max(span["start"], passage["start"]))
                new = [h for h in stack if h.start > passage["start"]]
                candidate = (not new, bool(new) and new[0] in shown, bool(new) and new[-1] in shown, stack, new)
                if best is None or candidate[:3] > best[:3]:
                    best = candidate
            under_label, named, named_own, stack, new = best
            rows.append(AnswerPassage(
                question=q["id"], corpus=q["corpus"], rank=passage["rank"], cited=passage["rank"] in q["cited"],
                label=prompt.source_label(q["corpus"], _path(document), start_path),
                answer_path=tuple(h.title for h in stack), opened=tuple(h.title for h in new[:1]),
                mismatch=not under_label,
                covered_label=prompt.covered_label(q["corpus"], _path(document), start_path, opened_all),
                covered_points=under_label or named,
                covered_names_own=under_label or named_own,
            ))
        if rows:
            found[q["id"]] = rows
    return found


def _path(document: DocumentText) -> str:
    """The document's path within its corpus, as the index payload has it."""
    return document.doc_id.split("/", 1)[1]


def question_mismatch(rows: list[AnswerPassage], rule: str) -> bool:
    if rule == "all":
        return all(r.mismatch for r in rows)
    if rule == "top":
        return min(rows, key=lambda r: r.rank).mismatch
    if rule == "any":
        return any(r.mismatch for r in rows)
    raise ValueError(f"unknown rule {rule!r}; known: {list(RULES)}")


def cited_table(found: dict[str, list[AnswerPassage]]) -> list[str]:
    """Per rule, cited / questions among mismatches and among the rest, overall and per corpus."""
    corpora = sorted({rows[0].corpus for rows in found.values()})
    lines = [f"{'rule':5} {'corpus':16} {'mismatch: cited/n':>18} {'rest: cited/n':>14}"]
    for rule in RULES:
        for corpus in [None, *corpora]:
            cells = Counter()
            for rows in found.values():
                if corpus and rows[0].corpus != corpus:
                    continue
                side = "mismatch" if question_mismatch(rows, rule) else "rest"
                cells[side, "n"] += 1
                cells[side, "cited"] += any(r.cited for r in rows)
            lines.append(f"{rule:5} {corpus or 'all':16} "
                         f"{cells['mismatch', 'cited']:>8}/{cells['mismatch', 'n']:<9} "
                         f"{cells['rest', 'cited']:>6}/{cells['rest', 'n']:<7}")
    return lines


def preview(record: dict[str, Any], documents: dict[str, DocumentText]) -> list[str]:
    """Every passage the run gave the model, labeled `start` and `covered`: how many labels change and by how
    many characters (a character count; tokens are not counted here)."""
    changed, total, extra, per_question = 0, 0, 0, defaultdict(int)
    for q in record["results"]["questions"]:
        for passage in q["passages"]:
            document = documents[passage["doc_id"]]
            path = [h.title for h in heading_stack(document.headings, passage["start"])]
            start = prompt.source_label(q["corpus"], _path(document), path)
            opened = prompt.opened_sections(document.headings, passage["start"], passage["end"])
            covered = prompt.covered_label(q["corpus"], _path(document), path, opened)
            total += 1
            if covered != start:
                changed += 1
                extra += len(covered) - len(start)
                per_question[q["id"]] += len(covered) - len(start)
    questions = len(record["results"]["questions"])
    longest = max(per_question.values(), default=0)
    return [
        f"passages: {total}; labels that change under covered: {changed} ({100 * changed / total:.0f}%)",
        f"characters added: {extra} in all; {extra / questions:.0f} per prompt on average; "
        f"{longest} in the prompt that gains most; prompts that change: {len(per_question)}/{questions}",
    ]


def _by_rule_covered(found: dict[str, list[AnswerPassage]]) -> list[str]:
    """Per rule, of the mismatched questions, those whose every mismatched answer passage the covered label names."""
    lines = []
    for rule in RULES:
        ids = [i for i, rows in found.items() if question_mismatch(rows, rule)]
        outer = sum(all(r.covered_points for r in found[i] if r.mismatch) for i in ids)
        own = sum(all(r.covered_names_own for r in found[i] if r.mismatch) for i in ids)
        lines.append(f"  mismatched questions by {rule}: {len(ids)}; every mismatched answer passage named, "
                     f"outermost: {outer}, own section: {own}")
    return lines


def report(record: dict[str, Any], documents: dict[str, DocumentText], examples: int = 0) -> list[str]:
    found = answer_passages(record, documents)
    passages = [r for rows in found.values() for r in rows]
    mismatched = [r for r in passages if r.mismatch]
    lines = [
        f"questions with a direct answer in the passages, answered, no abstention: {len(found)}",
        f"answer passages: {len(passages)}; label does not reach the answer's section: {len(mismatched)}",
        "rules: " + "; ".join(f"{k}: {v}" for k, v in RULES.items()),
        "cited: the answer cites one of the question's answer passages",
        "",
        *cited_table(found),
        "",
        "-- covered labels (offline preview; no model is called)",
        *preview(record, documents),
        "mismatched answer passages whose covered label names, of the headings above the answer that begin "
        f"inside the passage, the outermost: {sum(r.covered_points for r in mismatched)}/{len(mismatched)}; "
        f"the innermost (the answer's own section): {sum(r.covered_names_own for r in mismatched)}/{len(mismatched)}",
        *_by_rule_covered(found),
    ]
    if examples:
        lines += ["", f"-- mismatched answer passages, up to {examples} per corpus"]
        shown = Counter()
        for r in mismatched:
            if shown[r.corpus] >= examples:
                continue
            shown[r.corpus] += 1
            lines += [f"{r.question} passage {r.rank} ({'cited' if r.cited else 'not cited'}); "
                      f"answer under {' > '.join(r.answer_path)}",
                      f"  start:   {r.label}", f"  covered: {r.covered_label}"]
    return lines


def mismatch_ids(record: dict[str, Any], documents: dict[str, DocumentText], rule: str) -> list[str]:
    return [i for i, rows in answer_passages(record, documents).items() if question_mismatch(rows, rule)]

"""The label line of a source: `start` (the heading path where the passage starts, as every record before the
choice) and `covered` (that path, then the sections that begin inside the passage)."""

import pytest

from onprem_llm_evals.rag import prompt
from onprem_llm_evals.rag.parse import Heading

HEADINGS = (Heading(0, 1, "Doc"), Heading(10, 2, "A"), Heading(20, 3, "A.x"), Heading(50, 2, "B"),
            Heading(60, 3, "B.x"), Heading(90, 1, "Next"), Heading(95, 2, "Next.a"))


@pytest.mark.parametrize("start, end, opened", [
    (25, 95, ["B", "Next"]),   # B.x is inside B, which began inside; Next is a level up
    (10, 40, ["A.x"]),         # A itself starts the passage, so it is in the start path
    (21, 49, []),
    (0, 10, []),
    (55, 100, ["B.x", "Next"]),
])
def test_the_sections_a_passage_runs_into_are_those_not_inside_another_that_does(start, end, opened):
    assert [h.title for h in prompt.opened_sections(HEADINGS, start, end)] == opened


def test_covered_adds_the_opened_sections_and_past_four_keeps_the_outermost():
    assert prompt.covered_label("lodash", "doc/README.md", ["A", "_.create", "Example"], []) == \
        "lodash: doc/README.md > A > _.create > Example"
    assert prompt.covered_label("lodash", "doc/README.md", ["A", "_.create", "Example"],
                                [Heading(5, 3, "_.defaults(object)")]) == \
        "lodash: doc/README.md > A > _.create > Example | then: _.defaults(object)"
    # A function's own subsections, then the next function: the next function is kept.
    opened = [Heading(i, 4, t) for i, t in enumerate(["Since", "Arguments", "Returns", "Example", "Aliases"])]
    opened.append(Heading(9, 3, "_.uniqBy(array)"))
    assert prompt.covered_label("lodash", "doc/README.md", ["A", "_.uniq(array)"], opened) == \
        "lodash: doc/README.md > A > _.uniq(array) | then: Since | Arguments | Returns | _.uniqBy(array) | +2 more"


def test_start_keeps_the_template_and_hash_of_the_records_before_the_choice():
    assert prompt.template("start") is prompt.TEMPLATE
    assert prompt.describe()["template_sha256"] == "e7fafac03c8f146901c6a9079c8d843af9ba2fff1b267830c791c936a98a12fd"
    covered = prompt.describe("covered")
    assert covered["template_sha256"] != prompt.TEMPLATE_SHA256 and covered["source_label"]["name"] == "covered"
    with pytest.raises(ValueError):
        prompt.template("middle")


from onprem_llm_evals.rag import source_labels  # noqa: E402
from onprem_llm_evals.rag.questions import DocumentText  # noqa: E402

#   0 # Doc / 10 ## A (intro 10-49) / 50 ## B (50-89) / 90 ## C
TEXT = "x" * 120
DOC = DocumentText("c/doc.md", "c", "Doc", TEXT,
                   (Heading(0, 1, "Doc"), Heading(10, 2, "A"), Heading(50, 2, "B"), Heading(90, 2, "C")))


def question(qid, passages, spans, cited, answer="It is so [1]."):
    return {"id": qid, "corpus": "c", "language": "en", "question": "q?", "answers": [
        {"doc_id": "c/doc.md", "start": s, "end": e, "grade": "direct", "source": "authored", "quote": ""}
        for s, e in spans],
        "passages": [{"rank": r, "doc_id": "c/doc.md", "start": s, "end": e} for r, (s, e) in enumerate(passages, 1)],
        "gold_in_passages": {"direct": True, "all": True}, "answer": answer, "cited": cited, "error": None,
        "finish_reason": "stop"}


def test_a_mismatch_is_an_answer_under_a_heading_that_begins_inside_the_passage():
    record = {"results": {"questions": [
        question("under-label", [(12, 60)], [(20, 30)], [1]),           # answer in A, where the passage starts
        question("next-section", [(12, 70)], [(55, 65)], []),           # answer in B, which begins inside
        question("two-passages", [(12, 70), (50, 89)], [(55, 65)], [2]),  # B again; passage 2 starts at B
        question("abstained", [(12, 70)], [(55, 65)], [], answer="The sources do not contain the answer."),
    ]}}
    found = source_labels.answer_passages(record, {"c/doc.md": DOC})
    assert sorted(found) == ["next-section", "two-passages", "under-label"]
    assert [r.mismatch for r in found["two-passages"]] == [True, False]
    assert found["next-section"][0].covered_label == "c: doc.md > Doc > A | then: B"
    assert found["next-section"][0].covered_points and found["next-section"][0].covered_names_own
    rules = {rule: sorted(i for i, rows in found.items() if source_labels.question_mismatch(rows, rule))
             for rule in source_labels.RULES}
    assert rules == {"all": ["next-section"], "top": ["next-section", "two-passages"],
                     "any": ["next-section", "two-passages"]}
    report = source_labels.report(record, {"c/doc.md": DOC})
    assert "answer passages: 4; label does not reach the answer's section: 2" in report
    assert any(line.startswith("all   all") and "0/1" in line and "2/2" in line for line in report)

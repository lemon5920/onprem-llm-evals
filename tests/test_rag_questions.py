"""The question bank: quote resolution and offline validation."""

import json
from pathlib import Path

import pytest

from onprem_llm_evals.rag import cli, questions

TEXTS = {
    "alpha/a.md": ("alpha", "# A\n\n## Arrays\n\nchunk splits an array. Groups of size n.\n\nchunk is fast."),
    "alpha/b.md": ("alpha", "# B\n\nzip pairs values.\n"),
    "beta/c.md": ("beta", "# C\n\nPods run containers.\n"),
}


@pytest.fixture
def rag_dir(tmp_path: Path) -> Path:
    directory = tmp_path / ".rag" / "rag-baseline" / "documents"
    directory.mkdir(parents=True)
    for corpus in ("alpha", "beta"):
        with (directory / f"{corpus}.jsonl").open("w") as out:
            for doc_id, (doc_corpus, text) in TEXTS.items():
                if doc_corpus == corpus:
                    headings = [[i, len(line.split()[0]), line.lstrip("# ")]
                                for i, line in _lines(text) if line.startswith("#")]
                    out.write(json.dumps({"doc_id": doc_id, "corpus": corpus, "title": None,
                                          "headings": headings, "text": text}) + "\n")
    return tmp_path / ".rag"


def _lines(text: str):
    offset = 0
    for line in text.split("\n"):
        yield offset, line
        offset += len(line) + 1


def entry(entry_id: str, quote: str, doc_id: str = "alpha/a.md", **fields) -> dict:
    return {
        "id": entry_id, "corpus": "alpha", "language": "en", "type": "definition",
        "names_api": False, "variant_of": None, "question": "How do I group items?",
        "answers": [{"doc_id": doc_id, "quote": quote, "source": "authored", "grade": "direct"}],
    } | fields


def documents(rag_dir: Path) -> dict:
    return questions.load_documents(rag_dir, "rag-baseline")


def test_resolve_fills_offsets_and_copies_answers_to_variants(rag_dir):
    entries = [
        entry("q1", "Groups of size n."),
        entry("q1-zh", "", language="zh-TW", variant_of="q1", question="如何分組？"),
    ]
    entries[1]["answers"] = []
    assert questions.resolve(entries, documents(rag_dir)) == []
    span = entries[0]["answers"][0]
    text = TEXTS["alpha/a.md"][1]
    assert text[span["start"]:span["end"]] == "Groups of size n."
    assert entries[1]["answers"] == entries[0]["answers"]
    assert questions.check(entries, documents(rag_dir)) == []


def test_resolve_refuses_absent_and_ambiguous_quotes(rag_dir):
    entries = [entry("q1", "chunk"), entry("q2", "not in the text")]
    errors = questions.resolve(entries, documents(rag_dir))
    assert "occurs 2 times" in errors[0]
    assert "not found" in errors[1]
    assert "start" not in entries[0]["answers"][0]


def resolved(rag_dir: Path, *entries: dict) -> list[dict]:
    entries_list = list(entries)
    assert questions.resolve(entries_list, documents(rag_dir)) == []
    return entries_list


def test_check_says_whether_a_moved_quote_still_occurs(rag_dir):
    entries = resolved(rag_dir, entry("q1", "Groups of size n."), entry("q2", "zip pairs", doc_id="alpha/b.md"))
    entries[0]["answers"][0]["start"] += 1
    entries[0]["answers"][0]["end"] += 1
    entries[1]["answers"][0]["quote"] = "zip pears"
    problems = questions.check(entries, documents(rag_dir))
    assert len(problems) == 2
    assert "now occurs at [39]" in problems[0]
    assert "no longer occurs" in problems[1]


def test_check_catches_ids_corpora_variants_and_fields(rag_dir):
    entries = resolved(
        rag_dir,
        entry("q1", "Groups of size n."),
        entry("q1", "zip pairs", doc_id="alpha/b.md"),
        entry("q3", "Pods run", doc_id="beta/c.md"),
        entry("q4", "zip pairs", doc_id="alpha/b.md", language="zh-TW", variant_of="missing"),
        entry("q5", "zip pairs", doc_id="alpha/b.md", type="trivia", names_api="no"),
        entry("q6", "zip pairs", doc_id="alpha/b.md", language="zh-TW"),
    )
    entries[0]["answers"].append(dict(entries[0]["answers"][0]))
    problems = "\n".join(questions.check(entries, documents(rag_dir)))
    assert "q1: id is used 2 times" in problems
    assert "q1: the same span is listed twice" in problems
    assert "q3: beta/c.md" in problems and "document is in corpus beta" in problems
    assert "q4: variant_of 'missing' is not in the bank" in problems
    assert "q5: type 'trivia'" in problems and "q5: names_api must be true or false" in problems
    assert "q6: a zh-TW question must be a variant_of an English one" in problems


def test_check_requires_a_variant_to_share_answers(rag_dir):
    entries = resolved(rag_dir, entry("q1", "Groups of size n."))
    variant = entry("q1-zh", "zip pairs", doc_id="alpha/b.md", language="zh-TW", variant_of="q1")
    entries.append(variant)
    questions.resolve([variant], documents(rag_dir))
    assert any("answers differ from q1" in p for p in questions.check(entries, documents(rag_dir)))


def test_cli_resolve_then_check(rag_dir, capsys):
    bank = rag_dir.parent / "bank.jsonl"
    bank.write_text(json.dumps(entry("q1", "Pods run containers.", doc_id="beta/c.md", corpus="beta")) + "\n")
    flags = ["--bank", str(bank), "--rag-dir", str(rag_dir)]
    assert cli.main(["questions", "check", *flags]) == 1
    assert cli.main(["questions", "resolve", *flags]) == 0
    assert cli.main(["questions", "check", *flags]) == 0
    assert "1 entries, 1 spans, 0 problem(s)" in capsys.readouterr().out
    line = json.loads(bank.read_text())
    assert list(line) == list(questions.ENTRY_KEYS)
    assert list(line["answers"][0]) == list(questions.SPAN_KEYS)


def test_check_accepts_the_three_sources_only(rag_dir):
    entries = resolved(rag_dir, entry("q1", "Groups of size n."), entry("q2", "zip pairs", doc_id="alpha/b.md"))
    entries[0]["answers"][0]["source"] = "review"
    entries[1]["answers"][0]["source"] = "guess"
    problems = questions.check(entries, documents(rag_dir))
    assert problems == [
        "q2: alpha/b.md [5:14]: source 'guess' is not one of ('authored', 'pooled', 'review')"
    ]


def test_check_requires_a_grade_and_one_direct_span(rag_dir):
    entries = resolved(rag_dir, entry("q1", "Groups of size n."), entry("q2", "zip pairs values.", "alpha/b.md"))
    entries[0]["answers"][0]["grade"] = "maybe"
    entries[1]["answers"][0]["grade"] = "indirect"

    problems = questions.check(entries, documents(rag_dir))

    assert any("q1" in p and "grade 'maybe'" in p for p in problems)
    assert "q2: needs at least one direct answer span" in problems

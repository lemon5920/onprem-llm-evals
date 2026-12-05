"""Generation eval pieces that need no server: the deterministic checks, the
language tests, stage durations from a span tree, and the key facts file."""

from pathlib import Path

import pytest

from onprem_llm_evals.rag import generation_eval, language, prompt, questions, stages

DIRECT = {"doc_id": "d", "start": 10, "end": 20, "source": "authored", "grade": "direct", "quote": "x" * 10}
INDIRECT = {"doc_id": "e", "start": 0, "end": 5, "source": "pooled", "grade": "indirect", "quote": "y" * 5}


def passage(rank, doc_id, start, end):
    return {"rank": rank, "point_id": rank, "score": 1.0, "doc_id": doc_id, "start": start, "end": end, "tokens": 3}


def recorded(answer, cited, language_="en", finish="stop", error=None, given=None):
    return {
        "id": "q", "corpus": "c", "language": language_, "answers": [DIRECT, INDIRECT],
        "passages": given or [passage(1, "e", 0, 50), passage(2, "d", 0, 15), passage(3, "d", 15, 30)],
        "answer": answer, "cited": cited, "finish_reason": finish, "error": error,
    }


def test_a_cited_gold_span_counts_only_when_the_cited_passages_cover_a_direct_span():
    assert generation_eval.checks(recorded("a [2][3]", [2, 3]))["cites_direct_gold"]
    assert not generation_eval.checks(recorded("a [2]", [2]))["cites_direct_gold"], "covers only [10, 15)"
    assert not generation_eval.checks(recorded("a [1]", [1]))["cites_direct_gold"], "indirect is not gold"


def test_citations_out_of_range_fail_and_are_not_used_for_gold():
    checked = generation_eval.checks(recorded("a [2][3][4]", [2, 3, 4]))
    assert not checked["citations_in_range"]
    assert checked["cites_direct_gold"]
    assert generation_eval.checks(recorded("no citations", []))["citations_in_range"]


@pytest.mark.parametrize("answer, finish, error, answered", [
    ("an answer", "stop", None, True),
    ("cut off", "length", None, False),
    ("   ", "stop", None, False),
    ("", None, "ReadTimeout", False),
])
def test_answered_needs_text_a_finished_generation_and_no_error(answer, finish, error, answered):
    assert generation_eval.checks(recorded(answer, [], finish=finish, error=error))["answered"] is answered


def test_either_abstention_sentence_is_detected_exactly():
    assert generation_eval.checks(recorded(prompt.ABSTENTION["en"], []))["abstained"]
    assert generation_eval.checks(recorded(prompt.ABSTENTION["zh-TW"], [], "zh-TW"))["abstained"]
    assert not generation_eval.checks(recorded("The sources don't contain the answer.", []))["abstained"]


def test_chinese_checks_apply_to_zh_tw_questions_only():
    english = generation_eval.checks(recorded("Use `_.chunk` [1].", [1]))
    assert english["chinese"] is None and english["no_simplified"] is None
    traditional = generation_eval.checks(recorded("使用 `_.chunk` 把陣列分組 [1]。", [1], "zh-TW"))
    assert traditional["chinese"] and traditional["no_simplified"]
    simplified = generation_eval.checks(recorded("使用 `_.chunk` 把数组分组，这个函数会返回新数组 [1]。", [1], "zh-TW"))
    assert simplified["chinese"] and not simplified["no_simplified"]
    english_reply = generation_eval.checks(recorded("Use `_.chunk` to split the array [1].", [1], "zh-TW"))
    assert not english_reply["chinese"]


def test_chinese_ignores_code_and_counts_bare_api_names_as_words():
    assert language.counts("```js\nconst 这个 = 1\n```\nuseState Hook 會回傳狀態") == (5, 2)
    assert language.is_chinese("useState Hook 會回傳狀態")
    assert not language.is_chinese("Use the useState Hook 會")
    assert language.simplified_only("`这个` 這個") == []
    assert language.simplified_only("这个组件，这个") == ["这", "个", "组"]


def test_the_simplified_table_has_no_traditional_characters_in_it():
    simplified, traditional = set(language.SIMPLIFIED_ONLY), set(language.SIMPLIFIED_ONLY.values())
    assert not simplified & traditional
    assert len(language.SIMPLIFIED_ONLY) == 228


def test_the_wide_table_holds_the_old_one_and_known_misses_and_leaves_out_what_taiwan_writes():
    assert set(language.SIMPLIFIED_ONLY) <= set(language.SIMPLIFIED_WIDE)
    assert {"径", "挂", "创", "义"} <= set(language.SIMPLIFIED_WIDE) - set(language.SIMPLIFIED_ONLY)
    assert not set("后里并么着干只台床群") & set(language.SIMPLIFIED_WIDE)
    assert not set(language.SIMPLIFIED_WIDE) & set(language.SIMPLIFIED_WIDE.values())


def test_the_wide_checks_sit_beside_the_old_one():
    old_misses = generation_eval.checks(recorded("用路径來掛載 [1]。", [1], "zh-TW"))
    assert old_misses["no_simplified"] and not old_misses["no_simplified_wide"]
    english = generation_eval.checks(recorded("Use `_.chunk` [1].", [1]))
    assert {english[name] for name in ("no_simplified_wide", "no_mainland_clear", "no_mainland_disputed")} == {None}


def found(text):
    return [(f.written, f.label) for f in language.mainland_terms(text)]


def test_mainland_terms_are_found_in_either_script_and_labelled():
    assert found("先獲取字段，再调用函数返回数据") == [
        ("獲取", "disputed"), ("字段", "clear"), ("调用", "clear"), ("函数", "disputed"), ("返回", "disputed"),
        ("数据", "disputed")]
    assert found("字段 字段") == [("字段", "clear")], "each term once"
    checked = generation_eval.checks(recorded("這個組件會返回 [1]。", [1], "zh-TW"))
    assert not checked["no_mainland_clear"] and not checked["no_mainland_disputed"]
    assert checked["no_simplified"] and checked["no_simplified_wide"]


def test_a_taiwan_word_holds_its_characters_and_code_is_not_read():
    assert found("數字段落與文字段落") == [], "數字 and 文字段 are blockers, so 字段 is not read across them"
    assert found("強調用法") == []
    assert found("用戶端") == [] and found("大數據") == []
    assert found("`字段` and ```\n调用\n```") == []
    assert found("用戶體驗") == [("用戶體驗", "clear")], "the longest term wins over 用戶"


def test_text_written_in_taiwan_has_no_wide_table_character_and_no_clear_term():
    bank = questions.read_bank(Path(__file__).parents[1] / questions.DEFAULT_BANK)
    bank = [q for q in bank if q["language"] == "zh-TW"]
    assert len(bank) == 30
    for text in [q["question"] for q in bank] + [prompt.SYSTEM["zh-TW"]]:
        assert language.simplified_wide(text) == []
        assert [f for f in language.mainland_terms(text) if f.label == language.CLEAR] == []


def test_the_tables_are_described_by_file_size_and_hash():
    tables = language.describe_tables()
    assert tables["simplified_wide"]["size"] == len(language.SIMPLIFIED_WIDE) > 3000
    assert sum(tables["mainland_terms"]["labels"].values()) == tables["mainland_terms"]["size"]
    assert all(len(t["sha256"]) == 64 for t in tables.values())


def span(name, span_id, parent, start, end, events=()):
    return {"trace_id": "t", "span_id": span_id, "parent_id": parent, "name": name, "start_ns": start,
            "end_ns": end, "attributes": {}, "events": list(events)}


def chunk(at_ms, chars):
    return {"name": "chunk", "since_request_start_ns": int(at_ms * 1e6), "attributes": {"content_chars": chars}}


MS = 1_000_000
TREE = [
    span("rag.question", "q", None, 0, 1000 * MS),
    span("rag.embed_query", "e", "q", 0, 20 * MS),
    span("rag.retrieve", "r", "q", 20 * MS, 120 * MS),
    span("rag.dense", "rd", "r", 20 * MS, 50 * MS),
    span("rag.bm25", "rb", "r", 50 * MS, 100 * MS),
    span("rag.fuse", "rf", "r", 100 * MS, 101 * MS),
    span("rag.rerank", "k", "q", 120 * MS, 420 * MS),
    span("chat.completions", "c", "q", 430 * MS, 990 * MS),
    span("http.response_headers", "h", "c", 430 * MS, 440 * MS),
    span("http.response_body", "b", "c", 440 * MS, 990 * MS,
         [chunk(5, 0), chunk(200, 3), chunk(300, 2), chunk(550, 4), chunk(555, 0)]),
    span("rag.question", "other", None, 1000 * MS, 2000 * MS),
    span("rag.embed_query", "e2", "other", 1000 * MS, 1500 * MS),
]


def test_durations_read_each_stage_and_split_generation_at_the_first_and_last_text_chunk():
    measured = stages.durations(TREE, TREE[0])

    assert measured == {
        "total_ms": 1000.0, "embed_ms": 20.0, "retrieve_ms": 100.0, "dense_ms": 30.0, "bm25_ms": 50.0,
        "fuse_ms": 1.0, "rerank_ms": 300.0, "generate_ms": 560.0, "prefill_ms": 200.0, "decode_ms": 350.0,
    }


def test_the_stage_table_rows_add_up_to_the_total():
    measured = stages.durations(TREE, TREE[0])
    rows = {name: stages.table_value(measured, plus, minus) for name, plus, minus in stages.TABLE}

    assert rows["retrieve, rest"] == pytest.approx(19.0)
    assert rows["generate, rest"] == pytest.approx(10.0)
    assert rows["other"] == pytest.approx(20.0)
    assert sum(rows.values()) == pytest.approx(measured["total_ms"])


def test_a_stage_that_did_not_run_has_no_row_value():
    measured = stages.durations(TREE, TREE[10])
    assert measured == {"total_ms": 1000.0, "embed_ms": 500.0}
    assert stages.table_value(measured, ("rerank_ms",), ()) is None


def stage_record(total, rerank):
    return {"durations": {"total_ms": total, "rerank_ms": rerank}}


def test_stage_rows_report_mean_median_p90_and_share_of_the_summed_total():
    rows = generation_eval.stage_rows([stage_record(100, 10), stage_record(300, 90)])
    by_name = {row[0]: row for row in rows[1:]}
    assert by_name["rerank"] == ["rerank", "2", "50.0", "10.0", "90.0", "25.0%"]
    assert by_name["total"][1:4] == ["2", "200.0", "100.0"]


BANK = [
    {"id": "a1", "variant_of": None, "answers": [DIRECT, INDIRECT]},
    {"id": "a1-zh", "variant_of": "a1", "answers": [DIRECT, INDIRECT]},
]


def fact(text="An answer states this.", doc_id="d", start=10, end=20, quote="xxx"):
    return {"fact": text, "support": [{"doc_id": doc_id, "start": start, "end": end, "quote": quote}]}


def test_valid_facts_have_no_problems():
    assert questions.check_facts([{"id": "a1", "facts": [fact(), fact("Another.")]}], BANK) == []


@pytest.mark.parametrize("facts, problem", [
    ([], "a1: no facts"),
    ([{"id": "a1", "facts": []}], "needs 1 to 3 facts, has 0"),
    ([{"id": "a1", "facts": [fact()] * 4}], "needs 1 to 3 facts, has 4"),
    ([{"id": "a1", "facts": [fact()]}, {"id": "a1-zh", "facts": [fact()]}], "a1-zh: not an English original"),
    ([{"id": "a1", "facts": [fact(doc_id="e", start=0, end=5, quote="y")]}], "is indirect, not direct"),
    ([{"id": "a1", "facts": [fact(start=11)]}], "d [11:20] is not an answer span of a1"),
    ([{"id": "a1", "facts": [fact(quote="xxy")]}], "the quote is not inside d [10:20]"),
    ([{"id": "a1", "facts": [fact(text=" ")]}], "a1 fact 1: the fact is empty"),
    ([{"id": "a1", "facts": [{"fact": "x", "support": []}]}], "a1 fact 1: no supporting span"),
])
def test_facts_problems_are_reported(facts, problem):
    found = questions.check_facts(facts, BANK)
    assert any(problem in line for line in found), found


@pytest.mark.parametrize("question, lang", [
    ("How do I split an array?", "en"),
    ("What does `_.chunk` do?", "en"),
    ("如何把陣列分組？", "zh-TW"),
    ("`useState` 會回傳什麼？", "zh-TW"),
])
def test_the_system_message_follows_the_question_language(question, lang):
    (system, user) = prompt.messages(question, [prompt.Source(1, "c: p", "text")])
    assert prompt.question_language(question) == lang
    assert system["content"] == prompt.SYSTEM[lang]
    assert system["content"].endswith(prompt.ABSTENTION[lang])
    assert prompt.SYSTEM[lang] in prompt.TEMPLATE
    assert user["content"].endswith(f"Question: {question}")


def test_the_english_system_message_has_no_chinese_and_the_chinese_one_no_simplified():
    assert not prompt.CJK.search(prompt.SYSTEM["en"])
    assert language.simplified_only(prompt.SYSTEM["zh-TW"]) == []

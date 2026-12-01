"""BM25 on a tiny corpus with hand-computed scores."""

import math

import pytest

from onprem_llm_evals.rag import bm25


@pytest.mark.parametrize("text, tokens", [
    ("cloneDeep", ["clonedeep", "clone", "deep"]),
    ("max_wait", ["max_wait", "max", "wait"]),
    ("HTTPServer", ["httpserver", "http", "server"]),
    ("Use _.debounce(func, [wait=0])", ["use", "_", "debounce", "func", "wait", "0"]),
    ("a-b.c", ["a", "b", "c"]),
    ("陣列切成", ["陣列", "列切", "切成"]),
    ("用useState的值", ["用", "usestate", "use", "state", "的值"]),
    ("Pods", ["pods"]),
])
def test_tokenizer(text, tokens):
    assert bm25.tokenize(text) == tokens


# d0: apple banana (2 tokens), d1: apple apple cherry (3), d2: cherry (1); avgdl = 2.
CHUNKS = [(10, "apple banana"), (11, "apple apple cherry"), (12, "cherry")]
IDF_DF2 = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))


def term(tf, length, k1=1.2, b=0.75, average=2.0):
    return tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average))


def test_scores_match_hand_computed_values():
    index = bm25.Index(CHUNKS, bm25.Settings())

    assert index.average == 2.0
    assert index.idf("apple") == pytest.approx(IDF_DF2)
    assert index.search("apple", 10) == [
        (11, pytest.approx(IDF_DF2 * term(2, 3))),
        (10, pytest.approx(IDF_DF2 * term(1, 2))),
    ]
    assert term(1, 2) == pytest.approx(1.0)


def test_scores_sum_over_distinct_query_terms():
    index = bm25.Index(CHUNKS, bm25.Settings())

    ranked = dict(index.search("apple cherry cherry", 10))

    assert ranked[11] == pytest.approx(IDF_DF2 * (term(2, 3) + term(1, 3)))
    assert ranked[12] == pytest.approx(IDF_DF2 * term(1, 1))
    assert ranked[10] == pytest.approx(IDF_DF2 * term(1, 2))


def test_ties_are_broken_by_point_id_and_unmatched_chunks_are_left_out():
    index = bm25.Index([(7, "same words"), (3, "same words"), (5, "other")], bm25.Settings())
    assert [pid for pid, _ in index.search("same", 10)] == [3, 7]
    assert index.search("absent", 10) == []


def test_k1_and_b_are_settings():
    index = bm25.Index(CHUNKS, bm25.Settings(k1=2.0, b=0.0))
    ((_, score), *_) = index.search("cherry", 1)
    assert score == pytest.approx(IDF_DF2 * term(1, 1, k1=2.0, b=0.0))


def test_each_scope_has_its_own_statistics():
    points = [
        {"id": 1, "corpus": "a", "text": "hooks hooks state"},
        {"id": 2, "corpus": "a", "text": "state"},
        {"id": 3, "corpus": "b", "text": "pods"},
    ]

    indexes = bm25.build(points, bm25.Settings())

    assert set(indexes) == {"a", "b", None}
    assert len(indexes["a"].ids) == 2 and len(indexes[None].ids) == 3
    assert indexes["a"].idf("state") == pytest.approx(math.log(1 + 0.5 / 2.5))
    assert indexes[None].idf("state") == pytest.approx(math.log(1 + 1.5 / 2.5))
    assert [pid for pid, _ in indexes["b"].search("state", 5)] == []

"""Scoring on small synthetic rankings with hand-computed answers."""

import pytest

from onprem_llm_evals.rag.score import (
    Passage,
    context_cost,
    loose_rank,
    mrr,
    recall,
    strict_rank,
    wilson,
)

A, B = "corpus/a.md", "corpus/b.md"


def test_a_span_cut_across_two_adjacent_chunks_needs_both():
    span = [Passage(A, 90, 110)]
    ranking = [Passage(A, 0, 100), Passage(B, 0, 100), Passage(A, 100, 200)]
    assert strict_rank(span, ranking) == 3
    assert loose_rank(span, ranking) == 1


def test_a_gap_between_chunks_is_not_covered():
    span = [Passage(A, 90, 110)]
    assert strict_rank(span, [Passage(A, 0, 95), Passage(A, 100, 200)]) is None
    assert loose_rank(span, [Passage(A, 0, 95), Passage(A, 100, 200)]) == 1


def test_one_chunk_that_contains_the_span_is_a_strict_hit():
    span = [Passage(A, 90, 110)]
    assert strict_rank(span, [Passage(A, 50, 150)]) == 1
    assert strict_rank(span, [Passage(A, 90, 110)]) == 1


def test_offsets_in_another_document_never_count():
    span = [Passage(A, 90, 110)]
    ranking = [Passage(B, 0, 1000), Passage(B, 50, 150)]
    assert strict_rank(span, ranking) is None
    assert loose_rank(span, ranking) is None


def test_touching_ends_do_not_overlap():
    span = [Passage(A, 100, 200)]
    assert loose_rank(span, [Passage(A, 0, 100), Passage(A, 200, 300), Passage(A, 199, 250)]) == 3


def test_any_one_span_is_enough():
    spans = [Passage(A, 10, 20), Passage(B, 500, 600)]
    ranking = [Passage(B, 450, 550), Passage(A, 0, 50), Passage(B, 550, 700)]
    assert loose_rank(spans, ranking) == 1
    assert strict_rank(spans, ranking) == 2


def test_recall_and_mrr_from_ranks():
    ranks = [1, 3, None, 2]
    assert [recall(ranks, k)["hits"] for k in (1, 3, 5)] == [1, 3, 3]
    assert recall(ranks, 1)["recall"] == 0.25
    assert recall(ranks, 3)["recall"] == 0.75
    assert recall(ranks, 3)["n"] == 4
    assert mrr(ranks) == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)
    assert mrr([]) is None


def test_wilson_interval_matches_hand_computed_values():
    low, high = wilson(3, 4)
    assert low == pytest.approx(0.3006, abs=1e-4)
    assert high == pytest.approx(0.9544, abs=1e-4)
    assert wilson(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)
    assert wilson(0, 0) is None
    interval = recall([1, None], 1)
    assert (interval["low"], interval["high"]) == pytest.approx(wilson(1, 2))


def test_context_cost_is_the_mean_total_of_the_top_k():
    sizes = [[(1000, 250), (800, 200)], [(500, 100), (1000, 300)]]
    assert context_cost(sizes, 1) == {"k": 1, "chars": 750, "tokens": 175}
    assert context_cost(sizes, 2) == {"k": 2, "chars": 1650, "tokens": 425}
    assert context_cost([[(10, None)]], 1)["tokens"] is None


def test_a_span_longer_than_the_overlap_needs_both_overlapping_chunks():
    # Fixed-length chunks of 1000 with 200 overlap: [0, 1000), [800, 1800).
    span = [Passage(A, 700, 1100)]
    assert strict_rank(span, [Passage(A, 800, 1800), Passage(A, 0, 1000)]) == 2
    assert strict_rank(span, [Passage(A, 800, 1800), Passage(A, 1600, 2600)]) is None

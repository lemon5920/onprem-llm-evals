"""Scoring on small synthetic rankings with hand-computed answers."""

import pytest

from onprem_llm_evals.rag.eval_compare import agreement, paired
from onprem_llm_evals.rag.retrieval_eval import budgets, rank, with_gold, within_budget
from onprem_llm_evals.rag.score import (
    Passage,
    budget_prefix,
    context_cost,
    loose_rank,
    mrr,
    recall,
    sign_test,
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


def test_mrr_counts_ranks_past_the_cutoff_as_misses():
    assert mrr([1, 20, 21, None]) == pytest.approx((1 + 1 / 20) / 4)


@pytest.mark.parametrize("budget, fit", [(299, 0), (300, 1), (699, 1), (700, 2), (1200, 3), (5000, 3)])
def test_budget_prefix_is_the_longest_prefix_within_the_budget(budget, fit):
    assert budget_prefix([300, 400, 500], budget) == fit


def question(qid, ranking, gold, corpus="c", variant_of=None):
    items = [{"doc_id": A, "start": s, "end": e} for s, e in ranking]
    return {
        "id": qid, "corpus": corpus, "variant_of": variant_of, "type": "how-to", "names_api": False,
        "question": qid, "answers": [{"doc_id": A, "start": gold[0], "end": gold[1]}],
        "scopes": {"corpus": {"ranking": items}, "all": {"ranking": items}},
    }


def test_a_budget_hit_needs_the_answer_inside_the_passages_that_fit():
    # Three 400-character passages; the answer is in the second.
    q = question("q", [(0, 400), (400, 800), (800, 1200)], (450, 500))

    assert within_budget(q, "corpus", 799) == (False, 1, False)
    assert within_budget(q, "corpus", 800) == (True, 2, False)
    assert within_budget(q, "corpus", 5000) == (True, 3, True)


def test_budget_rows_count_hits_passages_and_depth_limited_questions():
    hit_second = question("a", [(0, 400), (400, 800), (800, 1200)], (450, 500))
    hit_never = question("b", [(0, 400), (400, 800)], (2000, 2100))
    variant = question("a-zh", [(400, 800)], (450, 500), variant_of="a")

    rows = budgets([hit_second, hit_never, variant], [400, 1000])

    (row,) = [r for r in rows if (r["scope"], r["corpus"]) == ("corpus", "c")]
    assert row["n"] == 2
    at_400, at_1000 = row["budgets"]
    assert (at_400["hits"], at_400["mean_passages"], at_400["depth_limited"]) == (0, 1.0, 0)
    assert (at_1000["hits"], at_1000["mean_passages"], at_1000["depth_limited"]) == (1, 2.0, 1)
    assert at_1000["recall"] == 0.5


@pytest.mark.parametrize("only_a, only_b, p", [
    (0, 0, 1.0),
    (5, 0, 2 / 32),
    (3, 1, 10 / 16),
    (2, 10, 2 * (1 + 12 + 66) / 4096),
    (6, 6, 1.0),
])
def test_sign_test_is_the_exact_two_sided_binomial(only_a, only_b, p):
    assert sign_test(only_a, only_b) == pytest.approx(p)


def test_paired_counts_outcomes_and_lists_flips_over_english_originals():
    gold = (450, 500)
    first, second = [(400, 800), (0, 400)], [(0, 400), (400, 800)]
    a = [question("x", first, gold), question("y", second, gold), question("z", first, gold),
         question("x-zh", first, gold, variant_of="x")]
    b = [question("x", second, gold), question("y", first, gold), question("z", first, gold),
         question("x-zh", second, gold, variant_of="x")]

    result = paired(a, b, "corpus", 1, 400)

    row = next(r for r in result["rows"] if (r["test"], r["corpus"]) == ("k=1", "all"))
    assert (row["n"], row["both"], row["only_a"], row["only_b"], row["neither"]) == (3, 1, 1, 1, 0)
    assert row["p"] == 1.0
    assert [qa["id"] for qa, _ in result["flips"]["k=1"]["only_a"]] == ["x"]
    assert [qa["id"] for qa, _ in result["flips"]["k=1"]["only_b"]] == ["y"]
    budget_row = next(r for r in result["rows"] if (r["test"], r["corpus"]) == ("400 chars", "c"))
    assert budget_row["only_a"] == 1 and budget_row["only_b"] == 1


def test_the_direct_gold_set_scores_only_direct_spans():
    q = question("q", [(0, 400), (400, 800)], (450, 500))
    q["answers"] = [
        {"doc_id": A, "start": 10, "end": 20, "grade": "indirect"},
        {"doc_id": A, "start": 450, "end": 500, "grade": "direct"},
    ]

    (direct,) = with_gold([q], "direct")
    (everything,) = with_gold([q], "all")

    assert rank(direct, "corpus", "strict") == 2
    assert rank(everything, "corpus", "strict") == 1
    assert len(q["answers"]) == 2, "the stored question is not changed"


def test_a_run_without_grades_can_only_be_scored_against_all_spans():
    q = question("q", [(0, 400)], (10, 20))
    assert with_gold([q], "all") == [{**q, "all_answers": q["answers"]}]
    with pytest.raises(ValueError, match="--gold all"):
        with_gold([q], "direct")


def scored(qid, spans_and_scores, gold):
    q = question(qid, [span for span, _ in spans_and_scores], gold)
    for item, (_, value) in zip(q["scopes"]["corpus"]["ranking"], spans_and_scores):
        item["score"] = value
    return q


def test_agreement_counts_rankings_that_keep_their_top_and_rank_and_measures_score_gaps():
    spans = [(i * 100, i * 100 + 100) for i in range(12)]
    gold = (150, 160)  # inside the second passage
    same = [(span, 1.0 - i / 100) for i, span in enumerate(spans)]
    # Ranks 4 and 5 swap: the top 5 holds the same passages in another order.
    swapped = same[:3] + [same[4], same[3]] + same[5:]
    # The answer passage drops to rank 3 (same top-5 set) and a new passage
    # replaces rank 10.
    moved = [same[0], same[2], same[1]] + same[3:9] + [((5000, 5100), 0.5)] + same[10:]
    a = [scored("x", same, gold), scored("y", same, gold), scored("z", same, gold)]
    b = [scored("x", [(s, v + 0.25) for s, v in same], gold), scored("y", swapped, gold),
         scored("z", moved, gold)]

    found = agreement(a, b, "corpus")

    assert found["n"] == 3
    assert (found["top5_order"], found["top5_set"]) == (1, 3)
    assert (found["top10_order"], found["top10_set"]) == (1, 2)
    assert found["same_rank"] == 2
    assert found["differ"] == ["y", "z"]
    diffs = found["diffs"]["score"]
    # 12 shared passages in x (each 0.25 apart), 12 in y, 11 in z.
    assert len(diffs) == 35
    assert max(diffs) == pytest.approx(0.25)
    assert "first_stage_score" not in found["diffs"]


def graded(qid, ranking, spans):
    """A question whose answer spans carry grades: `spans` is [(start, end, grade)]."""
    q = question(qid, ranking, (0, 1))
    q["answers"] = [{"doc_id": A, "start": s, "end": e, "grade": g} for s, e, g in spans]
    return q


@pytest.mark.parametrize("ranking, spans, strict, loose_any", [
    # react-hook-form-001: the passage holds an indirect span only.
    ([(0, 400)], [(100, 200, "indirect"), (900, 950, "direct")], None, 1),
    # react-004: the passage starts inside the direct span (86% of it overlaps).
    ([(1000, 1400), (34, 600)], [(0, 241, "direct")], None, 2),
    # Already a strict hit: loose_any is never later.
    ([(500, 900), (0, 400)], [(100, 200, "direct")], 2, 2),
    # Nothing overlaps.
    ([(500, 900)], [(100, 200, "direct"), (300, 400, "indirect")], None, None),
])
def test_loose_any_counts_indirect_spans_and_partial_overlap_and_leaves_strict_as_it_was(ranking, spans, strict, loose_any):
    (q,) = with_gold([graded("q", ranking, spans)], "direct")
    assert rank(q, "corpus", "strict") == strict
    assert rank(q, "corpus", "loose_any") == loose_any
    # The indirect spans change nothing but loose_any.
    (direct_only,) = with_gold([graded("q", ranking, [s for s in spans if s[2] == "direct"])], "direct")
    assert rank(direct_only, "corpus", "strict") == strict
    assert rank(direct_only, "corpus", "loose") == rank(q, "corpus", "loose")

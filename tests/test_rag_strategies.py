"""Fusion and reordering on hand-built rankings."""

import pytest

from onprem_llm_evals.rag.qdrant import Hit
from onprem_llm_evals.rag.strategies import Strategy, fuse, reorder


def hits(*ids):
    return [Hit(pid, 0.0, {"id": pid}) for pid in ids]


def test_fusion_sums_reciprocal_ranks_and_breaks_ties_by_point_id():
    fused = fuse([hits(1, 2, 3), hits(3, 4)], k=60, depth=10)

    scores = {hit.point_id: hit.score for hit in fused}
    assert scores[3] == pytest.approx(1 / 63 + 1 / 61)
    assert scores[1] == pytest.approx(1 / 61)
    assert scores[4] == pytest.approx(1 / 62)
    assert [hit.point_id for hit in fused] == [3, 1, 2, 4]  # 2 and 4 tie at 1/62
    assert [hit.point_id for hit in fuse([hits(1, 2, 3), hits(3, 4)], k=60, depth=2)] == [3, 1]


def test_reorder_reranks_the_top_and_keeps_the_rest_in_first_stage_order():
    ranking = hits(1, 2, 3, 4, 5)

    reordered = reorder(ranking, {1: 0.1, 2: 0.9, 3: 0.9}, top=3)

    assert [hit.point_id for hit in reordered] == [2, 3, 1, 4, 5]
    assert [hit.payload["first_stage_rank"] for hit in reordered] == [2, 3, 1, 4, 5]
    assert reordered[0].score == 0.9 and reordered[3].score == 0.0


@pytest.mark.parametrize("first, rerank_too, label", [
    ("dense", False, "dense"), ("hybrid", True, "hybrid+rerank"), ("bm25", False, "bm25"),
])
def test_strategy_labels_and_settings(first, rerank_too, label):
    from onprem_llm_evals.rag.rerank import Settings
    strategy = Strategy(first, Settings() if rerank_too else None)
    assert strategy.label == label
    assert ("fusion" in strategy.describe()) == (first == "hybrid")


def test_rerank_over_bm25_is_refused():
    from onprem_llm_evals.rag.rerank import Settings
    with pytest.raises(ValueError, match="not bm25"):
        Strategy("bm25", Settings())

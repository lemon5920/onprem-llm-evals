"""Check Qdrant's exact search against a brute-force search in plain Python.

For each question, the query vector is scored against every stored vector
(read back from Qdrant) by cosine similarity, and the top k is compared with
what Qdrant returns, with and without the question's corpus filter.
"""

import math
import operator
from dataclasses import dataclass

import httpx

from onprem_llm_evals.rag import embed, qdrant

# Score agreement allowed between Qdrant (float32) and Python (float64).
SCORE_TOLERANCE = 1e-5

DEFAULT_QUESTIONS: tuple[tuple[str, str], ...] = (
    ("How do I split an array into groups of a given size?", "lodash"),
    ("What does debounce do with the maxWait option?", "lodash"),
    ("Why should I not mutate state directly?", "react"),
    ("如何在 React 中保留或重置元件的 state？", "react"),
    ("How do I validate a field with a custom rule?", "react-hook-form"),
    ("useFieldArray 的 key 為什麼要用 field.id？", "react-hook-form"),
    ("What happens to a Pod when its node fails?", "kubernetes"),
    ("如何限制容器可以使用的 CPU 與記憶體？", "kubernetes"),
)


@dataclass(frozen=True)
class Check:
    question: str
    corpus: str | None
    qdrant_ids: list[int]
    brute_ids: list[int]
    max_score_diff: float
    ok: bool


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector]


def brute_force_top_k(
    query: list[float], points: list[tuple[int, str, list[float]]], k: int, corpus: str | None
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """`(point id, cosine score)` of the k best points, best first, ties by id,
    and the points past rank k that tie the k-th score within the tolerance.

    A group of tied points can straddle the cutoff, and then any of its members
    may fill the last ranks; the second list lets `compare` accept them."""
    q = _normalize(query)
    scored = [
        (point_id, sum(map(operator.mul, q, _normalize(vector))))
        for point_id, point_corpus, vector in points
        if corpus is None or point_corpus == corpus
    ]
    scored.sort(key=lambda item: (-item[1], item[0]))
    top, rest = scored[:k], scored[k:]
    tied = [item for item in rest if top and top[-1][1] - item[1] <= SCORE_TOLERANCE]
    return top, tied


def compare(
    question: str,
    corpus: str | None,
    got: list[qdrant.Hit],
    expected: list[tuple[int, float]],
    tied: list[tuple[int, float]] = (),
) -> Check:
    """Agree when both lists have the same length, the scores match rank by rank,
    and the ids match except where two candidates tie within the tolerance. A
    candidate is any point in `expected`, or in `tied`: past the cutoff but tied
    with the k-th score."""
    diffs = [abs(hit.score - score) for hit, (_, score) in zip(got, expected)]
    max_diff = max(diffs, default=0.0)
    same_length = len(got) == len(expected)
    scores_match = same_length and max_diff <= SCORE_TOLERANCE
    ids_match = all(
        hit.point_id == point_id
        or any(
            other_id == hit.point_id and abs(other_score - score) <= SCORE_TOLERANCE
            for other_id, other_score in (*expected, *tied)
        )
        for hit, (point_id, score) in zip(got, expected)
    )
    return Check(
        question=question,
        corpus=corpus,
        qdrant_ids=[hit.point_id for hit in got],
        brute_ids=[point_id for point_id, _ in expected],
        max_score_diff=max_diff,
        ok=scores_match and ids_match,
    )


async def verify(
    questions: list[tuple[str, str | None]],
    k: int,
    collection: str,
    model: str,
    query_prefix: str,
    embed_client: httpx.AsyncClient,
    qdrant_client: httpx.AsyncClient,
) -> list[Check]:
    points = await qdrant.scroll_vectors(qdrant_client, collection)
    corpora = sorted({corpus for _, corpus, _ in points})
    print(f"read {len(points)} stored vectors from {collection} ({', '.join(corpora)})")
    checks: list[Check] = []
    for question, corpus in questions:
        query = await embed.embed(embed_client, model, query_prefix + question)
        for scope in dict.fromkeys((corpus, None)):
            got = await qdrant.search(qdrant_client, collection, query.vector, k, scope)
            expected, tied = brute_force_top_k(query.vector, points, k, scope)
            check = compare(question, scope, got, expected, tied)
            checks.append(check)
            print(
                f"{'ok  ' if check.ok else 'DIFF'} corpus={scope or 'all'} "
                f"max_score_diff={check.max_score_diff:.2e} qdrant={check.qdrant_ids} "
                f"brute_force={check.brute_ids}  {question}"
            )
    return checks

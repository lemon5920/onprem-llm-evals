"""Score a ranked list of retrieved passages against a question's answer spans.

Scoring sees only `(doc_id, start, end)` of each retrieved passage, never a
chunk id or the chunker, so any chunker or retriever is scored the same way.

- Strict hit at k: some answer span lies entirely inside the union of the
  top-k passages from its document. A span cut across two adjacent chunks is
  covered once both are retrieved.
- Loose hit at k: some top-k passage overlaps some answer span by at least
  one character.

A question's rank is the smallest k at which it becomes a hit, or None when it
is not a hit within the retrieved depth. recall@k is the fraction of questions
with rank <= k; MRR is the mean of 1/rank, counting a rank past
`MRR_CUTOFF` or None as 0, so it does not change with the retrieved depth.

Passages differ in length between chunkers, so k passages are not the same
amount of context. A question is a strict hit at a budget of B characters
when it is a strict hit within the longest prefix of its ranking whose
passages total at most B characters.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

KS = (1, 3, 5, 10, 20)
MRR_CUTOFF = 20
BUDGETS = (1000, 3000, 5000, 10000)
CRITERIA = ("strict", "loose")
# Two-sided 95% normal quantile, for the Wilson score interval.
Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Passage:
    doc_id: str
    start: int
    end: int


def _covered(span: Passage, intervals: list[tuple[int, int]]) -> bool:
    """Whether the union of half-open intervals contains all of `span`."""
    reach = span.start
    for start, end in sorted(intervals):
        if start > reach:
            break
        reach = max(reach, end)
        if reach >= span.end:
            return True
    return False


def strict_rank(answers: Sequence[Passage], ranking: Sequence[Passage]) -> int | None:
    seen: dict[str, list[tuple[int, int]]] = {}
    for rank, passage in enumerate(ranking, start=1):
        seen.setdefault(passage.doc_id, []).append((passage.start, passage.end))
        if any(
            span.doc_id == passage.doc_id and _covered(span, seen[span.doc_id]) for span in answers
        ):
            return rank
    return None


def loose_rank(answers: Sequence[Passage], ranking: Sequence[Passage]) -> int | None:
    for rank, passage in enumerate(ranking, start=1):
        if any(
            span.doc_id == passage.doc_id
            and max(span.start, passage.start) < min(span.end, passage.end)
            for span in answers
        ):
            return rank
    return None


RANKERS = {"strict": strict_rank, "loose": loose_rank}


def wilson(hits: int, n: int, z: float = Z_95) -> tuple[float, float] | None:
    """Wilson score interval for a binomial proportion; None when n is 0."""
    if n == 0:
        return None
    p = hits / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def recall(ranks: Sequence[int | None], k: int) -> dict[str, float | int | None]:
    n = len(ranks)
    hits = sum(1 for rank in ranks if rank is not None and rank <= k)
    interval = wilson(hits, n)
    return {
        "k": k,
        "n": n,
        "hits": hits,
        "recall": hits / n if n else None,
        "low": interval[0] if interval else None,
        "high": interval[1] if interval else None,
    }


def mrr(ranks: Sequence[int | None]) -> float | None:
    if not ranks:
        return None
    return sum(1 / rank for rank in ranks if rank is not None and rank <= MRR_CUTOFF) / len(ranks)


def budget_prefix(lengths: Sequence[int], budget: int) -> int:
    """How many leading passages fit in `budget` characters together."""
    total = 0
    for count, length in enumerate(lengths):
        total += length
        if total > budget:
            return count
    return len(lengths)


def sign_test(only_a: int, only_b: int) -> float:
    """Exact two-sided sign test on discordant pairs: the probability, under
    Binomial(n, 1/2) with n = only_a + only_b, of a split at least as uneven."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1))
    return min(1.0, 2 * tail / 2**n)


def summarize(ranks: Sequence[int | None], ks: Iterable[int] = KS) -> dict[str, object]:
    return {"n": len(ranks), "recall": [recall(ranks, k) for k in ks], "mrr": mrr(ranks)}


def context_cost(sizes: Sequence[Sequence[tuple[int, int | None]]], k: int) -> dict[str, float | None]:
    """Mean total characters and tokens of the top-k passages per question.

    `sizes[q]` lists `(characters, tokens)` of question q's ranked passages.
    Tokens are None when any of the k passages has no token count.
    """
    if not sizes:
        return {"k": k, "chars": None, "tokens": None}
    chars = [sum(c for c, _ in ranked[:k]) for ranked in sizes]
    token_lists = [[t for _, t in ranked[:k]] for ranked in sizes]
    tokens = None
    if all(t is not None for ts in token_lists for t in ts):
        tokens = sum(sum(ts) for ts in token_lists) / len(token_lists)  # type: ignore[arg-type]
    return {"k": k, "chars": sum(chars) / len(chars), "tokens": tokens}

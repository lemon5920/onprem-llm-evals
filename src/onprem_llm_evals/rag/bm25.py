"""Okapi BM25 over an index's chunks, hand-written.

The chunk set is exactly the index's points, read from their Qdrant payloads,
so BM25 ranks the same passages as dense search. Statistics (document
frequency, average length, chunk count) belong to the searched scope: one
index per corpus for the `corpus` scope and one over the whole collection for
the `all` scope.

score(q, d) = sum over the distinct query terms t present in d of
    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

|d| is the number of tokens the tokenizer emits for the chunk. The idf form
is the one Lucene uses, which stays positive for terms in more than half the
chunks. Ties are broken by point id.
"""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

K1 = 1.2
B = 0.75
TOKENIZER = (
    "lowercase; split on anything that is not a letter, digit, or underscore; also emit the "
    "parts of camelCase and snake_case identifiers; CJK runs as character bigrams (a single "
    "CJK character as itself); no stemming, no stop words"
)
IDF = "ln(1 + (N - df + 0.5) / (df + 0.5))"

_CJK = "぀-ヿ㐀-䶿一-鿿가-힯豈-﫿"
# A run of CJK characters, or a run of other word characters (letters,
# digits, underscore).
_RUN = re.compile(rf"[{_CJK}]+|[^\W{_CJK}]+")
_CJK_RUN = re.compile(rf"[{_CJK}]+")
# Identifier parts: an acronym before a capitalised word, a capitalised or
# lowercase word, an acronym, or digits.
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _RUN.finditer(text):
        run = match.group()
        if _CJK_RUN.fullmatch(run):
            tokens += [run] if len(run) == 1 else [run[i:i + 2] for i in range(len(run) - 1)]
            continue
        tokens.append(run.lower())
        parts = [part.lower() for piece in run.split("_") for part in _PART.findall(piece)]
        if len(parts) > 1:
            tokens += parts
    return tokens


@dataclass(frozen=True)
class Settings:
    k1: float = K1
    b: float = B

    def describe(self) -> dict[str, Any]:
        return {"k1": self.k1, "b": self.b, "idf": IDF, "tokenizer": TOKENIZER,
                "query_terms": "distinct", "statistics": "per searched scope", "ties": "point id"}


class Index:
    """An inverted index over one scope's chunks."""

    def __init__(self, chunks: Iterable[tuple[int, str]], settings: Settings) -> None:
        self.settings = settings
        self.ids: list[int] = []
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for point_id, text in chunks:
            row = len(self.ids)
            terms = Counter(tokenize(text))
            self.ids.append(point_id)
            self.lengths.append(sum(terms.values()))
            for term, count in terms.items():
                self.postings[term].append((row, count))
        self.average = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0

    def idf(self, term: str) -> float:
        n, df = len(self.ids), len(self.postings.get(term, ()))
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """`(point id, score)` of the k best chunks with any query term, best first."""
        k1, b = self.settings.k1, self.settings.b
        scores: dict[int, float] = defaultdict(float)
        for term in dict.fromkeys(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for row, tf in postings:
                norm = k1 * (1 - b + b * self.lengths[row] / self.average)
                scores[row] += idf * tf * (k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], self.ids[item[0]]))
        return [(self.ids[row], score) for row, score in ranked[:k]]


def build(points: Sequence[dict[str, Any]], settings: Settings) -> dict[str | None, Index]:
    """One index per corpus (keyed by corpus name) and one over all points (key None)."""
    by_corpus: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for point in points:
        by_corpus[point["corpus"]].append((point["id"], point["text"]))
    indexes: dict[str | None, Index] = {
        corpus: Index(chunks, settings) for corpus, chunks in by_corpus.items()
    }
    indexes[None] = Index(((p["id"], p["text"]) for p in points), settings)
    return indexes

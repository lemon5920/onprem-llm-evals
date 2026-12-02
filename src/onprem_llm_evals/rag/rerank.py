"""Score (query, passage) pairs with a cross-encoder served over HTTP.

The server is Infinity (scripts/serve-reranker.sh) with `POST /v1/rerank`.
One request carries a query and its passages; the response gives each
passage's raw relevance score (the model's logit) by input index.
"""

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8002/v1"
DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_MANIFEST = Path(".server/reranker-manifest.json")
DEFAULT_TOP = 50
DEFAULT_CACHE = Path(".cache/rerank-scores.sqlite")


class RerankError(Exception):
    pass


@dataclass(frozen=True)
class Settings:
    model: str = DEFAULT_MODEL
    top: int = DEFAULT_TOP

    def describe(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "top": self.top,
            "input": "the question and the chunk text, one pair per passage",
            "score": "the cross-encoder's raw relevance logit",
            "order": (
                f"the first stage's top {self.top} by score, ties by first-stage rank, "
                "then the rest in first-stage order"
            ),
        }


class ScoreCache:
    """Scores already computed by the same model, revision, and dtype.

    The reranker scores a pair identically every time (a repeat of 600 pairs
    matched bit for bit), so a rerun can reuse a score instead of asking the
    server again. The key covers everything a score depends on: the model,
    its revision and dtype as the server manifest records them, the query,
    and the passage text.
    """

    def __init__(self, path: Path, model: str, revision: str, dtype: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.prefix = [model, revision, dtype]
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, score REAL NOT NULL)")
        self.hits = self.misses = 0

    def describe(self) -> dict[str, Any]:
        """The run record's `rerank_cache`: where the scores came from and how many were reused."""
        return {"path": str(self.path), "hits": self.hits, "misses": self.misses}

    def _key(self, query: str, passage: str) -> str:
        return hashlib.sha256(json.dumps([*self.prefix, query, passage]).encode()).hexdigest()

    def get(self, query: str, passages: list[str]) -> list[float | None]:
        found = []
        for passage in passages:
            row = self.db.execute("SELECT score FROM scores WHERE key = ?", (self._key(query, passage),)).fetchone()
            found.append(row[0] if row else None)
        self.hits += sum(1 for score in found if score is not None)
        self.misses += sum(1 for score in found if score is None)
        return found

    def put(self, query: str, passages: list[str], values: list[float]) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO scores (key, score) VALUES (?, ?)",
            [(self._key(query, passage), value) for passage, value in zip(passages, values)],
        )
        self.db.commit()


def cache_for(path: Path, model: str, manifest: dict[str, Any]) -> ScoreCache:
    """A cache keyed by the revision and dtype the server manifest records."""
    revision = manifest.get("model", {}).get("snapshot", {}).get("revision")
    argv = manifest.get("launch", {}).get("argv", [])
    dtype = argv[argv.index("--dtype") + 1] if "--dtype" in argv[:-1] else None
    if not revision or not dtype:
        raise RerankError("the reranker server manifest gives no model revision or dtype; run with --no-rerank-cache")
    return ScoreCache(path, model, revision, dtype)


async def scores(client: httpx.AsyncClient, model: str, query: str, passages: list[str]) -> list[float]:
    if not passages:
        return []
    response = await client.post(
        "/rerank",
        json={"model": model, "query": query, "documents": passages,
              "return_documents": False, "raw_scores": True},
    )
    if response.is_error:
        raise RerankError(f"POST /rerank -> {response.status_code}: {response.text}")
    found: list[float | None] = [None] * len(passages)
    for result in response.json()["results"]:
        found[result["index"]] = float(result["relevance_score"])
    if any(score is None for score in found):
        raise RerankError(f"POST /rerank returned {sum(s is not None for s in found)} of {len(passages)} scores")
    return found  # type: ignore[return-value]

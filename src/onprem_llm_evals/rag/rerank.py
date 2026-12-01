"""Score (query, passage) pairs with a cross-encoder served over HTTP.

The server is Infinity (scripts/serve-reranker.sh) with `POST /v1/rerank`.
One request carries a query and its passages; the response gives each
passage's raw relevance score (the model's logit) by input index.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8002/v1"
DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_MANIFEST = Path(".server/reranker-manifest.json")
DEFAULT_TOP = 50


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

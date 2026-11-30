"""Call an OpenAI-compatible /embeddings endpoint with raw HTTP.

Each request carries one input, so `usage.prompt_tokens` is that input's
token count. The index build records it per chunk, which is how it shows that
no chunk reaches the model's input limit. Several requests run at once; on
vLLM this gives the same throughput as one request with many inputs.
"""

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8001/v1"
DEFAULT_MODEL = "BAAI/bge-m3"
DEFAULT_CONCURRENCY = 8

# From the BAAI/bge-m3 model card: dense retrieval needs no instruction on the
# query or the passage, and the model accepts up to 8192 tokens.
MODEL_CARD = {
    "BAAI/bge-m3": {"query_prefix": "", "passage_prefix": "", "max_input_tokens": 8192},
}


class EmbeddingError(Exception):
    pass


@dataclass(frozen=True)
class Embedding:
    vector: list[float]
    tokens: int


@dataclass(frozen=True)
class EmbeddingSettings:
    model: str
    query_prefix: str
    passage_prefix: str
    max_input_tokens: int | None

    @classmethod
    def for_model(cls, model: str) -> "EmbeddingSettings":
        card = MODEL_CARD.get(model, {})
        return cls(
            model=model,
            query_prefix=card.get("query_prefix", ""),
            passage_prefix=card.get("passage_prefix", ""),
            max_input_tokens=card.get("max_input_tokens"),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
            "max_input_tokens": self.max_input_tokens,
            "input": "chunk text",
        }


async def embed(client: httpx.AsyncClient, model: str, text: str) -> Embedding:
    response = await client.post(
        "/embeddings", json={"model": model, "input": [text], "encoding_format": "float"}
    )
    if response.is_error:
        raise EmbeddingError(f"POST /embeddings -> {response.status_code}: {response.text}")
    data = response.json()
    (item,) = data["data"]
    return Embedding(vector=item["embedding"], tokens=data["usage"]["prompt_tokens"])


async def embed_many(
    client: httpx.AsyncClient,
    model: str,
    texts: Sequence[str],
    concurrency: int = DEFAULT_CONCURRENCY,
    on_done: Callable[[int], None] | None = None,
) -> list[Embedding]:
    """Embed every text, at most `concurrency` requests in flight, in input order."""
    results: list[Embedding | None] = [None] * len(texts)
    semaphore = asyncio.Semaphore(concurrency)

    async def one(index: int) -> None:
        async with semaphore:
            results[index] = await embed(client, model, texts[index])
        if on_done:
            on_done(index)

    await asyncio.gather(*(one(index) for index in range(len(texts))))
    return [result for result in results if result is not None]

"""A Qdrant client over its REST API, limited to what the RAG pipeline uses."""

from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_URL = "http://127.0.0.1:6333"
DISTANCE = "Cosine"
# Exact search scans every vector instead of walking the HNSW graph, so the
# baseline's retrieval has no approximation error.
SEARCH_PARAMS = {"exact": True}
UPSERT_BATCH = 256


class QdrantError(Exception):
    pass


@dataclass(frozen=True)
class Hit:
    point_id: int
    score: float
    payload: dict[str, Any]


async def _request(client: httpx.AsyncClient, method: str, path: str, **kwargs: Any) -> Any:
    response = await client.request(method, path, **kwargs)
    if response.is_error:
        raise QdrantError(f"{method} {path} -> {response.status_code}: {response.text}")
    return response.json()


async def version(client: httpx.AsyncClient) -> dict[str, Any]:
    data = await _request(client, "GET", "/")
    return {"version": data.get("version"), "commit": data.get("commit")}


async def recreate_collection(client: httpx.AsyncClient, name: str, size: int) -> None:
    exists = await _request(client, "GET", f"/collections/{name}/exists")
    if exists["result"]["exists"]:
        await _request(client, "DELETE", f"/collections/{name}")
    await _request(
        client,
        "PUT",
        f"/collections/{name}",
        json={"vectors": {"size": size, "distance": DISTANCE}},
    )


async def collection_info(client: httpx.AsyncClient, name: str) -> dict[str, Any]:
    return (await _request(client, "GET", f"/collections/{name}"))["result"]


async def upsert(client: httpx.AsyncClient, name: str, points: list[dict[str, Any]]) -> None:
    await _request(
        client, "PUT", f"/collections/{name}/points", params={"wait": "true"},
        json={"points": points},
    )


def corpus_filter(corpus: str | None) -> dict[str, Any] | None:
    if corpus is None:
        return None
    return {"must": [{"key": "corpus", "match": {"value": corpus}}]}


async def search(
    client: httpx.AsyncClient,
    name: str,
    vector: list[float],
    k: int,
    corpus: str | None = None,
) -> list[Hit]:
    body: dict[str, Any] = {
        "query": vector,
        "limit": k,
        "params": SEARCH_PARAMS,
        "with_payload": True,
    }
    query_filter = corpus_filter(corpus)
    if query_filter:
        body["filter"] = query_filter
    data = await _request(client, "POST", f"/collections/{name}/points/query", json=body)
    return [
        Hit(point_id=point["id"], score=point["score"], payload=point["payload"])
        for point in data["result"]["points"]
    ]


async def scroll_vectors(
    client: httpx.AsyncClient, name: str, page: int = 1000
) -> list[tuple[int, str, list[float]]]:
    """Every point's id, corpus, and stored vector."""
    points: list[tuple[int, str, list[float]]] = []
    offset = None
    while True:
        body: dict[str, Any] = {
            "limit": page,
            "with_payload": ["corpus"],
            "with_vector": True,
        }
        if offset is not None:
            body["offset"] = offset
        data = await _request(client, "POST", f"/collections/{name}/points/scroll", json=body)
        for point in data["result"]["points"]:
            points.append((point["id"], point["payload"]["corpus"], point["vector"]))
        offset = data["result"].get("next_page_offset")
        if offset is None:
            return points

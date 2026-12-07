"""The rag commands end to end against fake servers and a local git repository."""

import asyncio
import contextlib
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path

import httpx
import pytest

from onprem_llm_evals import runs
from onprem_llm_evals.agent import cli as agent_cli
from onprem_llm_evals.agent.docs import RetrievalDocsSearch
from onprem_llm_evals.agent.tools import search_docs_tool
from onprem_llm_evals.mcp.protocol import CallContext
from onprem_llm_evals.rag import bm25, cli, corpus, generation_eval, prompt
from onprem_llm_evals.rag.ask import IndexMismatch, check_embedding_server
from onprem_llm_evals.rag.qdrant import Hit
from onprem_llm_evals.rag.strategies import fuse
from onprem_llm_evals.rag.verify import brute_force_top_k, compare

LLM_MODEL = "org/llm-4bit"
# The prompt template hash of every generation record before --source-label (start).
E7FAFAC = "e7fafac03c8f146901c6a9079c8d843af9ba2fff1b267830c791c936a98a12fd"
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
DIMENSIONS = 16
ANSWER = "Use `_.chunk` [1]. It splits arrays [1][2]. See also [9]."

DOCS = {
    "alpha": {
        "doc/README.md": "# Alpha\n\n## Arrays\n\nchunk splits an array into groups.\n\n"
        + "zip groups values. " * 40
        + "\n",
    },
    "beta": {
        "docs/pods.md": "---\ntitle: Pods\n---\n\nA pod runs {{< glossary_tooltip text=\"containers\" >}}.\n\n"
        + "nodes schedule pods. " * 30
        + "\n",
        "docs/limits.md": "---\ntitle: Limits\n---\n\nSet cpu and memory limits.\n",
    },
}


def git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True,
        # A HOME without a .gitconfig keeps the user's settings (signing, hooks) out.
        env={**os.environ, "HOME": str(cwd), "GIT_CONFIG_NOSYSTEM": "1",
             "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
             "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"},
    )
    return result.stdout.strip()


def make_repo(root: Path, files: dict[str, str]) -> str:
    root.mkdir(parents=True)
    git(root, "init", "--quiet")
    git(root, "config", "uploadpack.allowFilter", "true")
    git(root, "config", "uploadpack.allowAnySHA1InWant", "true")
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    (root / "unrelated.txt").write_text("not part of the corpus\n")
    git(root, "add", ".")
    git(root, "commit", "--quiet", "-m", "docs")
    return git(root, "rev-parse", "HEAD")


def fake_vector(text: str) -> list[float]:
    """A deterministic bag-of-words vector, so related texts score higher."""
    vector = [0.0] * DIMENSIONS
    for word in text.lower().split():
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIMENSIONS] += 1.0
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class FakeQdrant:
    def __init__(self) -> None:
        self.collections: dict[str, dict[int, dict]] = {}

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        parts = path.strip("/").split("/")
        if path == "/":
            return httpx.Response(200, json={"version": "1.20.2", "commit": "abc"})
        name = parts[1]
        if parts[2:] == ["exists"]:
            return httpx.Response(200, json={"result": {"exists": name in self.collections}})
        if len(parts) == 2 and request.method == "DELETE":
            del self.collections[name]
            return httpx.Response(200, json={"result": True})
        if len(parts) == 2 and request.method == "PUT":
            assert body == {"vectors": {"size": DIMENSIONS, "distance": "Cosine"}}
            self.collections[name] = {}
            return httpx.Response(200, json={"result": True})
        if len(parts) == 2:
            return httpx.Response(
                200, json={"result": {"points_count": len(self.collections[name])}}
            )
        points = self.collections[name]
        if parts[2:] == ["points"]:
            assert request.url.params["wait"] == "true"
            for point in body["points"]:
                points[point["id"]] = point
            return httpx.Response(200, json={"result": {"status": "completed"}})
        if parts[2:] == ["points", "query"]:
            assert body["params"] == {"exact": True}
            wanted = None
            if "filter" in body:
                wanted = body["filter"]["must"][0]["match"]["value"]
            ranked = sorted(
                (
                    (sum(a * b for a, b in zip(body["query"], p["vector"])), pid)
                    for pid, p in points.items()
                    if wanted is None or p["payload"]["corpus"] == wanted
                ),
                key=lambda item: (-item[0], item[1]),
            )[: body["limit"]]
            return httpx.Response(200, json={"result": {"points": [
                {"id": pid, "score": score, "payload": points[pid]["payload"]}
                for score, pid in ranked
            ]}})
        if parts[2:] == ["points", "scroll"]:
            ids = sorted(points)
            start = body.get("offset") or 0
            page = [pid for pid in ids if pid >= start][: body["limit"]]
            rest = [pid for pid in ids if pid > page[-1]] if page else []
            return httpx.Response(200, json={"result": {
                "points": [
                    {"id": pid,
                     "payload": {key: points[pid]["payload"][key] for key in body["with_payload"]},
                     **({"vector": points[pid]["vector"]} if body["with_vector"] else {})}
                    for pid in page
                ],
                "next_page_offset": rest[0] if rest else None,
            }})
        raise AssertionError(f"unexpected Qdrant request {request.method} {path}")


def models_response(model: str, max_len: int, owner: str = "vllm") -> httpx.Response:
    return httpx.Response(200, json={"data": [
        {"id": model, "root": model, "owned_by": owner, "max_model_len": max_len}
    ]})


class Servers:
    """The LLM on 8000, the embedding server on 8001, and Qdrant on 6333."""

    def __init__(self) -> None:
        self.qdrant = FakeQdrant()
        self.chat_bodies: list[dict] = []
        self.embedded: list[str] = []
        self.reranked: list[dict] = []
        self.answer = lambda question: ANSWER

    def handle(self, request: httpx.Request) -> httpx.Response:
        port = request.url.port
        if port == 6333:
            return self.qdrant.handle(request)
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": "0.33.0"})
        if port == 8001:
            if request.url.path == "/v1/models":
                return models_response(EMBED_MODEL, 8192)
            body = json.loads(request.content)
            (text,) = body["input"]
            self.embedded.append(text)
            return httpx.Response(200, json={
                "data": [{"index": 0, "embedding": fake_vector(text)}],
                "usage": {"prompt_tokens": len(text.split()) + 2, "total_tokens": 0},
            })
        if port == 8002:
            if request.url.path == "/v1/models":
                return models_response(RERANK_MODEL, 8192)
            body = json.loads(request.content)
            self.reranked.append(body)
            words = set(body["query"].lower().split())
            return httpx.Response(200, json={"results": [
                {"index": i, "relevance_score": float(len(words & set(doc.lower().split()))) - i / 1000}
                for i, doc in reversed(list(enumerate(body["documents"])))
            ]})
        if request.url.path == "/v1/models":
            return models_response(LLM_MODEL, 8192)
        body = json.loads(request.content)
        self.chat_bodies.append(body)
        events = [
            {"choices": [{"delta": {"content": self.answer(body["messages"][-1]["content"].rpartition("Question: ")[2])},
                          "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 300, "completion_tokens": 12}},
        ]
        sse = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)


def manifest(model: str, port: int) -> dict:
    return {
        "schema_version": 1,
        "started_at": "2026-11-30T00:00:00.000+00:00",
        "engine": {"name": "vllm", "version": "0.33.0+cpu"},
        "backend": {"name": "mlx", "version": "0.32.4"},
        "packages": {"vllm": "0.33.0+cpu"},
        "model": {"id": model, "snapshot": {"revision": f"rev-{port}"}},
        "launch": {"argv": ["vllm", "serve", model, "--port", str(port), "--max-model-len", "8192"],
                   "env": {}},
        "hardware": {"chip": "Apple M1 Pro"},
        "os": {"name": "macOS"},
    }


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    entries = []
    for name, files in DOCS.items():
        commit = make_repo(tmp_path / "remotes" / name, files)
        paths = json.dumps(sorted({path.split("/")[0] + "/" for path in files}) if name == "beta"
                           else sorted(files))
        fmt = "lodash" if name == "alpha" else "hugo"
        entries.append(
            f'[[corpus]]\nname = "{name}"\nrepo = "file://{tmp_path / "remotes" / name}"\n'
            f'commit = "{commit}"\npaths = {paths}\nformat = "{fmt}"\nlicence = "MIT"\n'
        )
    (tmp_path / "corpora.toml").write_text("\n".join(entries))
    (tmp_path / "embedding-manifest.json").write_text(json.dumps(manifest(EMBED_MODEL, 8001)))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest(LLM_MODEL, 8000)))
    reranker = manifest(RERANK_MODEL, 8002)
    reranker["launch"]["argv"] += ["--dtype", "float16"]
    (tmp_path / "reranker-manifest.json").write_text(json.dumps(reranker))
    return tmp_path


def flags(workspace: Path) -> list[str]:
    return [
        "--rag-dir", str(workspace / ".rag"),
        "--runs-dir", str(workspace / "runs"),
        "--embedding-manifest", str(workspace / "embedding-manifest.json"),
    ]


def corpus_flags(workspace: Path) -> list[str]:
    return ["--corpora-file", str(workspace / "corpora.toml"),
            "--corpora-dir", str(workspace / ".corpora")]


def run_dirs(workspace: Path) -> list[Path]:
    return sorted((workspace / "runs").glob("*"))


def build_index(workspace: Path, servers: Servers, *extra: str) -> None:
    assert cli.main(["fetch", *corpus_flags(workspace)]) == 0
    code = cli.main(
        ["index", *corpus_flags(workspace), *flags(workspace), "--chunk-size", "200",
         "--chunk-overlap", "50", *extra],
        transport=servers.transport(),
    )
    assert code == 0


def test_fetch_checks_out_only_corpus_paths_and_converges(workspace, capsys):
    assert cli.main(["fetch", *corpus_flags(workspace)]) == 0
    assert cli.main(["fetch", *corpus_flags(workspace)]) == 0

    out = capsys.readouterr().out
    assert out.count("checked out") == 2
    assert out.count("up to date") == 2
    assert (workspace / ".corpora/beta/docs/pods.md").is_file()
    assert not (workspace / ".corpora/beta/unrelated.txt").exists()


def test_fetch_needs_no_sparse_checkout_option_of_a_particular_git(workspace, capsys, monkeypatch):
    """git 2.34 has no `sparse-checkout set --no-cone`; fetch must not depend on the builtin at all."""
    real = corpus._git

    def git(cwd, *args):
        assert args[0] != "sparse-checkout", args
        return real(cwd, *args)

    monkeypatch.setattr(corpus, "_git", git)
    assert cli.main(["fetch", *corpus_flags(workspace)]) == 0
    assert (workspace / ".corpora/beta/.git/info/sparse-checkout").read_text() == "docs/\n"
    assert cli.main(["fetch", *corpus_flags(workspace)]) == 0
    assert capsys.readouterr().out.count("up to date") == 2


def test_a_checkout_made_by_git_2_34_with_a_stray_no_cone_pattern_is_up_to_date_and_untouched(workspace, capsys):
    """Before the record file, git 2.34 wrote `--no-cone` into the patterns; it selects no file, so such a
    checkout is the pinned state and fetch leaves it as it is."""
    assert cli.main(["fetch", *corpus_flags(workspace)]) == 0
    beta = workspace / ".corpora/beta"
    (beta / ".git" / corpus.FETCHED).unlink()
    (beta / ".git/info/sparse-checkout").write_text("--no-cone\ndocs/\n")
    before = sorted(p.relative_to(beta) for p in beta.rglob("*") if ".git" not in p.parts)
    assert cli.main(["fetch", *corpus_flags(workspace)]) == 0
    assert capsys.readouterr().out.count("up to date") == 2
    assert sorted(p.relative_to(beta) for p in beta.rglob("*") if ".git" not in p.parts) == before
    assert (beta / ".git/info/sparse-checkout").read_text() == "--no-cone\ndocs/\n"


def test_fetch_moves_a_checkout_with_other_paths_and_says_what_differed(workspace, capsys):
    assert cli.main(["fetch", *corpus_flags(workspace)]) == 0
    beta = workspace / ".corpora/beta"
    (beta / ".git" / corpus.FETCHED).unlink()  # a checkout from before the record
    (beta / ".git/info/sparse-checkout").write_text("other/\n")
    corpus._git(beta, "read-tree", "-mu", "HEAD")
    assert not (beta / "docs/pods.md").exists()
    assert cli.main(["fetch", *corpus_flags(workspace)]) == 0
    out = capsys.readouterr().out
    assert "beta: checked out" in out and "(paths were ['other/'])" in out
    assert (beta / "docs/pods.md").is_file() and not (beta / "unrelated.txt").exists()
    assert cli.main(["fetch", *corpus_flags(workspace)]) == 0
    assert capsys.readouterr().out.count("up to date") == 2


def test_index_writes_offsets_counts_and_a_run_record(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    out = capsys.readouterr().out

    assert "alpha: documents=1" in out
    assert "beta: documents=2" in out
    index = json.loads((workspace / ".rag/rag-baseline/index.json").read_text())
    texts = {}
    for name in DOCS:
        for line in (workspace / f".rag/rag-baseline/documents/{name}.jsonl").read_text().splitlines():
            document = json.loads(line)
            texts[document["doc_id"]] = document["text"]
    points = servers.qdrant.collections["rag-baseline"]
    assert len(points) == index["totals"]["points"] == index["totals"]["chunks"]
    for point in points.values():
        payload = point["payload"]
        assert texts[payload["doc_id"]][payload["start"]:payload["end"]] == payload["text"]
        assert payload["tokens"] == len(payload["text"].split()) + 2
    assert {p["payload"]["corpus"] for p in points.values()} == {"alpha", "beta"}

    (run_dir,) = run_dirs(workspace)
    record = json.loads((run_dir / "run.json").read_text())
    assert record["command"] == "rag index"
    assert record["run_id"] == index["index_run_id"]
    workload = record["workload"]["index"]
    assert workload["chunker"] == {"method": "fixed_length", "unit": "character",
                                   "size": 200, "overlap": 50}
    assert workload["embedding"]["model"] == EMBED_MODEL
    assert workload["embedding"]["vector_size"] == DIMENSIONS
    assert [c["commit"] for c in workload["corpora"]] == [
        git(workspace / "remotes" / name, "rev-parse", "HEAD") for name in DOCS
    ]
    assert record["environment"]["embedding_server"]["manifest"]["model"]["id"] == EMBED_MODEL
    assert record["environment"]["vector_db"]["version"] == "1.20.2"
    beta = record["results"]["corpora"][1]
    assert beta["documents"] == 2
    assert beta["dropped"]["front_matter"] == 2
    assert set(beta["stage_ms"]) == {"parse", "chunk", "embed", "write"}
    assert beta["chunk_chars"]["max"] <= 200
    spans = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    assert {span["name"] for span in spans} == {
        "rag.index", "rag.corpus", "rag.parse", "rag.chunk", "rag.embed", "rag.write"
    }


@pytest.mark.parametrize("chunker", ["paragraph", "heading"])
def test_a_structural_chunker_builds_its_own_collection_and_tiles_each_document(workspace, capsys, chunker):
    servers = Servers()
    build_index(workspace, servers)
    baseline = dict(servers.qdrant.collections["rag-baseline"])
    code = cli.main(
        ["index", *corpus_flags(workspace), *flags(workspace), "--chunker", chunker, "--chunk-size", "120"],
        transport=servers.transport(),
    )
    assert code == 0

    assert servers.qdrant.collections["rag-baseline"] == baseline
    index = json.loads((workspace / f".rag/rag-{chunker}/index.json").read_text())
    assert index["collection"] == f"rag-{chunker}"
    assert index["chunker"]["method"] == chunker
    assert index["chunker"]["max_size"] == 120
    assert index["chunker"]["overlap"] == 0
    record = json.loads((run_dirs(workspace)[-1] / "run.json").read_text())
    assert record["workload"]["index"]["chunker"] == index["chunker"]
    by_doc: dict[str, list[tuple[int, int]]] = {}
    for point in servers.qdrant.collections[f"rag-{chunker}"].values():
        payload = point["payload"]
        by_doc.setdefault(payload["doc_id"], []).append((payload["start"], payload["end"]))
    texts = {}
    for name in DOCS:
        for line in (workspace / f".rag/rag-{chunker}/documents/{name}.jsonl").read_text().splitlines():
            document = json.loads(line)
            texts[document["doc_id"]] = document["text"]
    assert set(by_doc) == set(texts)
    for doc_id, spans in by_doc.items():
        ends = [0]
        for start, end in sorted(spans):
            assert start == ends[-1] and end - start <= 120
            ends.append(end)
        assert ends[-1] == len(texts[doc_id])
    capsys.readouterr()

    code = cli.main(
        ["chunk-stats", "--rag-dir", str(workspace / ".rag"), "--collection", f"rag-{chunker}"],
        transport=servers.transport(),
    )

    out = capsys.readouterr().out
    assert code == 0, out
    assert "problem" not in out
    assert f"rag-{chunker}" in out and "alpha" in out and "beta" in out


def test_a_minimum_chunk_size_builds_its_own_collection_next_to_heading(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    index_flags = ["index", *corpus_flags(workspace), *flags(workspace), "--chunker", "heading", "--chunk-size", "120"]
    assert cli.main(index_flags, transport=servers.transport()) == 0
    heading = dict(servers.qdrant.collections["rag-heading"])

    assert cli.main([*index_flags, "--min-chunk-size", "40"], transport=servers.transport()) == 0

    assert servers.qdrant.collections["rag-heading"] == heading
    index = json.loads((workspace / ".rag/rag-heading-min40/index.json").read_text())
    assert index["chunker"]["min_size"] == 40 and "merge" in index["chunker"]
    assert "min_size" not in json.loads((workspace / ".rag/rag-heading/index.json").read_text())["chunker"]
    assert len(servers.qdrant.collections["rag-heading-min40"]) <= len(heading)
    capsys.readouterr()
    stats = ["chunk-stats", "--rag-dir", str(workspace / ".rag"), "--collection", "rag-heading-min40"]
    assert cli.main(stats, transport=servers.transport()) == 0
    out = capsys.readouterr().out
    assert "under min_size" in out and "problem" not in out

    paragraph = ["index", *corpus_flags(workspace), *flags(workspace), "--chunker", "paragraph", "--min-chunk-size", "40"]
    assert cli.main(paragraph, transport=servers.transport()) == 2
    assert "only the heading chunker" in capsys.readouterr().err


def test_chunk_stats_finds_overlap_in_a_fixed_index_and_flags_a_moved_chunk(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    stats_flags = ["chunk-stats", "--rag-dir", str(workspace / ".rag")]
    assert cli.main(stats_flags, transport=servers.transport()) == 0
    assert "problem" not in capsys.readouterr().out

    point = next(iter(servers.qdrant.collections["rag-baseline"].values()))
    point["payload"]["end"] -= 1

    assert cli.main(stats_flags, transport=servers.transport()) == 1
    assert "differ from a re-chunk" in capsys.readouterr().out


def test_index_refuses_an_overlap_for_a_structural_chunker(workspace, capsys):
    code = cli.main(
        ["index", *corpus_flags(workspace), *flags(workspace), "--chunker", "heading", "--chunk-overlap", "50"],
        transport=Servers().transport(),
    )
    assert code == 2
    assert "no overlap" in capsys.readouterr().err


def pipeline_flags(workspace: Path) -> list[str]:
    """The test index is `rag-baseline`; the reranker's manifest and cache live in the workspace."""
    return [*flags(workspace), "--collection", "rag-baseline", "--server-manifest", str(workspace / "manifest.json"),
            "--model", LLM_MODEL, "--reranker-manifest", str(workspace / "reranker-manifest.json"),
            "--rerank-cache", str(workspace / "cache.sqlite")]


def ask(workspace: Path, servers: Servers, question: str, *extra: str) -> tuple[int, dict, list[dict]]:
    before = set(run_dirs(workspace))
    code = cli.main(
        ["ask", question, *pipeline_flags(workspace), *extra],
        transport=servers.transport(),
    )
    (run_dir,) = set(run_dirs(workspace)) - before
    record = json.loads((run_dir / "run.json").read_text())
    spans = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    return code, record, spans


def test_ask_prints_sources_and_records_everything_that_shapes_the_answer(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    capsys.readouterr()

    code, record, spans = ask(workspace, servers, "How do I split an array into groups?", "-k", "3")
    out = capsys.readouterr().out

    assert code == 0
    assert "Retrieved 3 of k=3 from all corpora (hybrid+rerank)" in out
    assert "[1] score=" in out
    assert ANSWER in out
    assert "[1] cited: " in out
    assert "[3] not cited: " in out
    assert "[9] cited, but there is no source 9" in out
    assert servers.embedded[-1] == "How do I split an array into groups?"

    (body,) = servers.chat_bodies
    user = body["messages"][1]["content"]
    assert user.startswith("Sources:\n\n[1] ")
    assert "\n\n[3] " in user
    assert user.endswith("Question: How do I split an array into groups?")

    workload = record["workload"]
    assert record["command"] == "rag ask"
    assert workload["question"] == "How do I split an array into groups?"
    retrieval = workload["retrieval"]
    assert {key: retrieval[key] for key in ("k", "corpus", "depth", "distance", "search_params", "query_prefix")} == {
        "k": 3, "corpus": None, "depth": 200, "distance": "Cosine", "search_params": {"exact": True}, "query_prefix": "",
    }
    assert retrieval["strategy"]["name"] == "hybrid+rerank"
    assert workload["prompt"]["template_sha256"] == prompt.TEMPLATE_SHA256
    assert workload["prompt"]["abstention"] == prompt.ABSTENTION
    assert workload["index"]["chunker"]["size"] == 200
    assert workload["index"]["corpora"][0]["commit"]
    assert workload["index"]["embedding_server_manifest"]["model"]["id"] == EMBED_MODEL
    assert workload["request"]["model"] == LLM_MODEL
    environment = record["environment"]
    assert environment["server"]["manifest"]["model"]["id"] == LLM_MODEL
    assert environment["embedding_server"]["manifest"]["model"]["id"] == EMBED_MODEL
    assert environment["vector_db"]["version"] == "1.20.2"
    assert environment["reranker_server"]["manifest"]["model"]["id"] == RERANK_MODEL
    results = record["results"]
    assert [hit["rank"] for hit in results["retrieved"]] == [1, 2, 3]
    assert results["cited"] == [1, 2, 9]
    assert results["cited_unknown"] == [9]
    assert [hit["first_stage_rank"] >= 1 for hit in results["retrieved"]] == [True] * 3
    assert set(results["durations"]) == {
        "total_ms", "embed_ms", "retrieve_ms", "dense_ms", "bm25_ms", "fuse_ms", "rerank_ms",
        "generate_ms", "prefill_ms", "decode_ms",
    }

    by_name = {span["name"]: span for span in spans}
    root = by_name["rag.ask"]
    for name in ("rag.embed_query", "rag.retrieve", "rag.rerank", "chat.completions"):
        assert by_name[name]["parent_id"] == root["span_id"]
        assert by_name[name]["trace_id"] == root["trace_id"]
    for name in ("rag.dense", "rag.bm25", "rag.fuse"):
        assert by_name[name]["parent_id"] == by_name["rag.retrieve"]["span_id"]
    assert by_name["rag.read_points"]["parent_id"] is None
    assert by_name["rag.embed_query"]["end_ns"] <= by_name["rag.retrieve"]["start_ns"]
    assert by_name["rag.retrieve"]["end_ns"] <= by_name["rag.rerank"]["start_ns"]
    assert by_name["rag.rerank"]["end_ns"] <= by_name["chat.completions"]["start_ns"]


def test_ask_runs_any_strategy_and_records_only_the_stages_it_ran(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)

    code, record, spans = ask(workspace, servers, "How do I split an array into groups?",
                              "--strategy", "dense", "--no-rerank", "-k", "2")

    assert code == 0
    assert record["workload"]["retrieval"]["strategy"] == {"name": "dense", "first_stage": "dense"}
    assert "reranker_server" not in record["environment"]
    assert not servers.reranked
    assert set(record["results"]["durations"]) == {
        "total_ms", "embed_ms", "retrieve_ms", "dense_ms", "generate_ms", "prefill_ms", "decode_ms",
    }
    assert {span["name"] for span in spans} >= {"rag.ask", "rag.dense", "chat.completions"}
    assert not {"rag.bm25", "rag.fuse", "rag.rerank", "rag.read_points"} & {span["name"] for span in spans}


def test_ask_with_a_corpus_retrieves_only_from_it(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)

    _, record, _ = ask(workspace, servers, "pods and nodes", "--corpus", "beta", "-k", "10")

    retrieved = record["results"]["retrieved"]
    assert retrieved
    assert {hit["corpus"] for hit in retrieved} == {"beta"}
    assert record["workload"]["retrieval"]["corpus"] == "beta"


def test_ask_refuses_a_corpus_that_is_not_indexed(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers, "--corpus", "alpha")

    code = cli.main(
        ["ask", "q", *pipeline_flags(workspace), "--corpus", "beta"],
        transport=servers.transport(),
    )

    assert code == 2
    assert "not in the index" in capsys.readouterr().err


def test_verify_search_agrees_with_qdrant_and_catches_a_wrong_answer(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    questions = ["--question", "alpha=split an array", "--question", "beta=pod limits"]

    assert cli.main(["verify-search", *flags(workspace), "-k", "3", *questions],
                    transport=servers.transport()) == 0
    assert "4 of 4 searches match" in capsys.readouterr().out

    points = servers.qdrant.collections["rag-baseline"]
    first = min(points)
    points[first]["vector"] = [-x for x in points[first]["vector"]]
    original = servers.qdrant.handle

    def stale(request: httpx.Request) -> httpx.Response:
        response = original(request)
        if request.url.path.endswith("/points/scroll"):
            data = response.json()
            for point in data["result"]["points"]:
                if point["id"] == first:
                    point["vector"] = [-x for x in point["vector"]]
            return httpx.Response(200, json=data)
        return response

    servers.qdrant.handle = stale
    code = cli.main(["verify-search", *flags(workspace), "-k", "100", *questions],
                    transport=servers.transport())
    assert code == 1


BANK = [
    {"id": "a1", "corpus": "alpha", "language": "en", "type": "how-to", "names_api": False,
     "variant_of": None, "question": "split an array into groups",
     "answers": [{"doc_id": "alpha/doc/README.md", "quote": "chunk splits an array into groups.",
                  "source": "authored", "grade": "direct"}]},
    {"id": "b1", "corpus": "beta", "language": "en", "type": "how-to", "names_api": False,
     "variant_of": None, "question": "cpu and memory limits",
     "answers": [{"doc_id": "beta/docs/limits.md", "quote": "Set cpu and memory limits.",
                  "source": "authored", "grade": "direct"}]},
    {"id": "b1-zh", "corpus": "beta", "language": "zh-TW", "type": "how-to", "names_api": False,
     "variant_of": "b1", "question": "如何限制 cpu 與記憶體", "answers": []},
]


def eval_retrieval(workspace: Path, servers: Servers, *extra: str) -> tuple[int, dict, list[dict]]:
    before = set(run_dirs(workspace))
    code = cli.main(
        ["eval-retrieval", *flags(workspace), "--bank", str(workspace / "bank.jsonl"), *extra],
        transport=servers.transport(),
    )
    new_runs = set(run_dirs(workspace)) - before
    if not new_runs:
        return code, {}, []
    (run_dir,) = new_runs
    record = json.loads((run_dir / "run.json").read_text())
    spans = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    return code, record, spans


def resolved_bank(workspace: Path) -> Path:
    bank = workspace / "bank.jsonl"
    bank.write_text("".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in BANK))
    rag = ["--bank", str(bank), "--rag-dir", str(workspace / ".rag")]
    assert cli.main(["questions", "resolve", *rag]) == 0
    assert cli.main(["questions", "check", *rag]) == 0
    return bank


def test_eval_retrieval_records_rankings_that_rescore_without_a_server(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    bank = resolved_bank(workspace)
    embedded = len(servers.embedded)
    capsys.readouterr()

    code, record, spans = eval_retrieval(workspace, servers, "--depth", "5")
    out = capsys.readouterr().out

    assert code == 0
    assert len(servers.embedded) - embedded == 3
    assert "== scope=corpus" in out and "== scope=all" in out
    assert "-- strict hit (primary)" in out and "-- loose hit" in out
    assert "recall@5" in out and "recall@10" not in out
    assert "-- strict hit by names_api" in out
    workload = record["workload"]
    assert record["command"] == "rag eval-retrieval"
    assert workload["questions"] == {
        "path": str(bank), "sha256": hashlib.sha256(bank.read_bytes()).hexdigest(), "entries": 3,
    }
    assert workload["retrieval"]["depth"] == 5
    assert list(workload["retrieval"]["scopes"]) == ["corpus", "all"]
    assert workload["retrieval"]["search_params"] == {"exact": True}
    assert workload["scoring"]["ks"] == [1, 3, 5]
    assert workload["index"]["chunker"]["size"] == 200
    assert workload["index"]["embedding_server_manifest"]["model"]["id"] == EMBED_MODEL
    assert record["environment"]["vector_db"]["points_count"] == len(servers.qdrant.collections["rag-baseline"])

    results = {q["id"]: q for q in record["results"]["questions"]}
    points = servers.qdrant.collections["rag-baseline"]
    for question in results.values():
        filtered = question["scopes"]["corpus"]["ranking"]
        assert [item["rank"] for item in filtered] == list(range(1, len(filtered) + 1))
        assert {points[item["point_id"]]["payload"]["corpus"] for item in filtered} == {question["corpus"]}
        assert len(question["scopes"]["all"]["ranking"]) == 5
        for item in filtered:
            payload = points[item["point_id"]]["payload"]
            assert (item["doc_id"], item["start"], item["end"], item["tokens"]) == (
                payload["doc_id"], payload["start"], payload["end"], payload["tokens"])
    assert results["b1-zh"]["answers"] == results["b1"]["answers"]
    limits = results["b1"]["scopes"]["corpus"]
    assert limits["strict_rank"] == next(
        item["rank"] for item in limits["ranking"] if item["doc_id"] == "beta/docs/limits.md")
    rows = record["results"]["metrics"]
    beta = next(r for r in rows if (r["scope"], r["criterion"], r["corpus"], r["dimension"])
                == ("corpus", "strict", "beta", None))
    assert beta["n"] == 1
    assert [r["k"] for r in beta["recall"]] == [1, 3, 5]
    assert {r["n"] for r in rows if r["corpus"] == "all" and r["dimension"] is None} == {2}
    assert {r["dimension"] for r in rows} == {None, "type", "names_api"}
    assert {c["n"] for c in record["results"]["context"] if c["corpus"] == "all"} == {2}
    assert "English originals only" in workload["scoring"]["headline_population"]
    english_hit = limits["strict_rank"] is not None and limits["strict_rank"] <= 1
    variant = results["b1-zh"]["scopes"]["corpus"]
    variant_hit = variant["strict_rank"] is not None and variant["strict_rank"] <= 1
    (pair,) = [r for r in record["results"]["paired"]
               if (r["scope"], r["corpus"], r["k"]) == ("corpus", "beta", 1)]
    expected = ("both" if english_hit and variant_hit else "en_only" if english_hit
                else "zh_only" if variant_hit else "neither")
    assert pair["pairs"] == 1
    assert pair[expected] == 1
    assert sum(pair[o] for o in ("both", "en_only", "zh_only", "neither")) == 1
    assert {r["corpus"] for r in record["results"]["paired"]} == {"beta", "all"}
    assert "-- strict hit, English original vs its zh-TW variant" in out

    names = [span["name"] for span in spans]
    assert names.count("rag.question") == 3
    assert names.count("rag.embed_query") == 3
    assert names.count("rag.retrieve") == 6
    assert names[0] == "rag.eval_retrieval"

    code, again, _ = eval_retrieval(workspace, servers, "--depth", "5")
    assert code == 0
    assert again["results"]["questions"] == record["results"]["questions"]
    assert again["results"]["metrics"] == record["results"]["metrics"]
    assert runs.differences(record, again) == []

    capsys.readouterr()
    assert cli.main(["eval-report", record["run_id"], "--runs-dir", str(workspace / "runs"),
                     "-k", "2"]) == 0
    report_out = capsys.readouterr().out
    assert "recall@2" in report_out and "gold=direct:" in report_out
    assert workload["scoring"]["gold"]["set"] == "direct"
    assert cli.main(["eval-report", record["run_id"], "--runs-dir", str(workspace / "runs"), "--gold", "all"]) == 0
    assert "gold=all:" in capsys.readouterr().out
    assert cli.main(["eval-misses", record["run_id"], "--scope", "all", "-k", "1",
                     "--criterion", "loose", *flags(workspace)[:4]]) == 0
    misses = capsys.readouterr().out
    assert "scope=all loose k=1 gold=direct:" in misses
    assert cli.main(["eval-misses", record["run_id"], "-k", "1", "--corpus", "beta",
                     "--criterion", "loose", *flags(workspace)[:4]]) == 0
    beta_misses = capsys.readouterr().out
    assert variant["loose_rank"] != 1
    assert "[b1-zh] (zh-TW variant of b1, how-to, " in beta_misses
    assert "zh-TW variants)" in beta_misses
    assert cli.main(["eval-misses", record["run_id"], "-k", "6", *flags(workspace)[:4]]) == 2
    assert "between 1 and the run's depth 5" in capsys.readouterr().err


def test_compare_and_paired_read_runs_on_one_bank_and_refuse_two_banks(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    assert cli.main(
        ["index", *corpus_flags(workspace), *flags(workspace), "--chunker", "heading", "--chunk-size", "120"],
        transport=servers.transport(),
    ) == 0
    bank = resolved_bank(workspace)
    _, shallow, _ = eval_retrieval(workspace, servers, "--depth", "20")
    _, deep, _ = eval_retrieval(workspace, servers, "--depth", "40")
    _, heading, _ = eval_retrieval(workspace, servers, "--depth", "40", "--collection", "rag-heading")
    assert deep["results"]["metrics"] == shallow["results"]["metrics"]
    assert {r["corpus"] for r in deep["results"]["budgets"]} == {"alpha", "beta", "all"}
    assert [b["budget"] for b in deep["results"]["budgets"][0]["budgets"]] == [1000, 3000, 5000, 10000]
    runs_flag = ["--runs-dir", str(workspace / "runs")]
    capsys.readouterr()

    assert cli.main(["eval-compare", deep["run_id"], heading["run_id"], *runs_flag]) == 0
    out = capsys.readouterr().out
    assert "rag-baseline" in out and "rag-heading" in out
    assert "-- strict hit within a character budget" in out
    assert cli.main(["eval-paired", deep["run_id"], heading["run_id"], "-k", "1", "--budget", "300", *runs_flag]) == 0
    out = capsys.readouterr().out
    assert "A = rag-baseline/dense, B = rag-heading/dense" in out
    assert "-- k=1, hit only in A" in out and "-- 300 chars, hit only in B" in out

    entries = [json.loads(line) for line in bank.read_text().splitlines()]
    entries[0]["answers"][0]["source"] = "pooled"
    bank.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries))
    _, edited, _ = eval_retrieval(workspace, servers, "--depth", "40")
    for command in (["eval-compare", deep["run_id"], edited["run_id"]],
                    ["eval-paired", deep["run_id"], edited["run_id"]]):
        assert cli.main([*command, *runs_flag]) == 2
        assert "different question banks" in capsys.readouterr().err


def test_strategies_rank_the_same_points_and_record_only_their_settings(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    resolved_bank(workspace)
    rerank_flags = ["--reranker-manifest", str(workspace / "reranker-manifest.json"), "--rerank-top", "3",
                    "--rerank-cache", str(workspace / "cache.sqlite")]

    _, dense, _ = eval_retrieval(workspace, servers, "--depth", "6")
    _, lexical, _ = eval_retrieval(workspace, servers, "--depth", "6", "--strategy", "bm25")
    _, hybrid, _ = eval_retrieval(workspace, servers, "--depth", "6", "--strategy", "hybrid")
    _, reranked, spans = eval_retrieval(
        workspace, servers, "--depth", "6", "--strategy", "hybrid", "--rerank", *rerank_flags
    )

    points = servers.qdrant.collections["rag-baseline"]
    indexes = bm25.build(
        [{"id": pid, "corpus": p["payload"]["corpus"], "text": p["payload"]["text"]} for pid, p in points.items()],
        bm25.Settings(),
    )
    by_id = {name: {q["id"]: q for q in run["results"]["questions"]} for name, run in
             (("dense", dense), ("bm25", lexical), ("hybrid", hybrid), ("rerank", reranked))}
    for qid, question in by_id["bm25"].items():
        for scope in ("corpus", "all"):
            expected = indexes[question["corpus"] if scope == "corpus" else None].search(question["question"], 6)
            assert [i["point_id"] for i in question["scopes"][scope]["ranking"]] == [pid for pid, _ in expected]
            fused = fuse(
                [[Hit(i["point_id"], i["score"], {}) for i in by_id[name][qid]["scopes"][scope]["ranking"]]
                 for name in ("dense", "bm25")],
                60, 6,
            )
            hybrid_ranking = by_id["hybrid"][qid]["scopes"][scope]["ranking"]
            assert [i["point_id"] for i in hybrid_ranking] == [h.point_id for h in fused]
            reranked_ranking = by_id["rerank"][qid]["scopes"][scope]["ranking"]
            assert [i["first_stage_rank"] for i in reranked_ranking[3:]] == list(range(4, len(hybrid_ranking) + 1))
            assert sorted(i["point_id"] for i in reranked_ranking[:3]) == sorted(i["point_id"] for i in hybrid_ranking[:3])
            assert [i["point_id"] for i in reranked_ranking[3:]] == [i["point_id"] for i in hybrid_ranking[3:]]
    assert len(servers.reranked) == 3
    assert [span["name"] for span in spans].count("rag.rerank") == 3
    pairs = sum(len(body["documents"]) for body in servers.reranked)
    assert reranked["results"]["rerank_cache"]["misses"] == pairs

    _, cached, _ = eval_retrieval(
        workspace, servers, "--depth", "6", "--strategy", "hybrid", "--rerank", *rerank_flags
    )
    assert len(servers.reranked) == 3, "every pair came from the cache"
    assert cached["results"]["rerank_cache"] == {"path": str(workspace / "cache.sqlite"), "hits": pairs, "misses": 0}
    assert cached["results"]["questions"] == reranked["results"]["questions"]
    assert runs.differences(reranked, cached) == []

    strategy = reranked["workload"]["retrieval"]["strategy"]
    assert strategy["name"] == "hybrid+rerank"
    assert strategy["fusion"]["k"] == 60 and strategy["bm25"]["k1"] == 1.2 and strategy["rerank"]["top"] == 3
    assert reranked["environment"]["reranker_server"]["manifest"]["model"]["id"] == RERANK_MODEL
    assert dense["workload"]["retrieval"]["strategy"] == {"name": "dense", "first_stage": "dense"}
    for other in (lexical, hybrid):
        changed = [path for path, _, _ in runs.differences(dense, other)]
        assert changed and all(path.startswith("workload.retrieval.strategy.") for path in changed), changed
    changed = [path for path, _, _ in runs.differences(hybrid, reranked)]
    assert all(path.startswith(("workload.retrieval.strategy.", "environment.reranker_server")) for path in changed)

    code, _, _ = eval_retrieval(workspace, servers, "--strategy", "bm25", "--rerank", *rerank_flags)
    assert code == 2
    assert "not bm25" in capsys.readouterr().err


def test_the_record_names_the_bank_that_was_scored_even_if_it_changes_mid_run(workspace):
    servers = Servers()
    build_index(workspace, servers)
    bank = resolved_bank(workspace)
    scored = hashlib.sha256(bank.read_bytes()).hexdigest()
    handle = servers.handle

    def edit_bank_on_first_search(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/points/query") and bank.read_bytes().endswith(b"\n"):
            bank.write_bytes(bank.read_bytes().rstrip(b"\n"))
        return handle(request)

    servers.handle = edit_bank_on_first_search
    code, record, _ = eval_retrieval(workspace, servers)

    assert code == 0
    assert hashlib.sha256(bank.read_bytes()).hexdigest() != scored
    assert record["workload"]["questions"]["sha256"] == scored


def test_eval_misses_lists_gold_and_retrieved_passages(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    bank = resolved_bank(workspace)
    entries = [json.loads(line) for line in bank.read_text().splitlines()]
    entries[0]["question"] = "zip"
    bank.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries))
    code, record, _ = eval_retrieval(workspace, servers, "--depth", "1")
    assert code == 0
    capsys.readouterr()

    assert cli.main(["eval-misses", record["run_id"], "-k", "1", "--corpus", "alpha",
                     *flags(workspace)[:4]]) == 0
    out = capsys.readouterr().out
    assert record["results"]["questions"][0]["scopes"]["corpus"]["strict_rank"] is None
    assert "1 of 1 questions missed" in out
    assert "[a1] (how-to, no hit in top 1) zip" in out
    assert "gold (authored, direct): alpha/doc/README.md [" in out
    assert "'chunk splits an array into groups.'" in out
    assert "\n   1. " in out
    assert "zip groups values." in out


def test_eval_retrieval_refuses_a_bank_that_does_not_match_the_index(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    bank = resolved_bank(workspace)
    entries = [json.loads(line) for line in bank.read_text().splitlines()]
    entries[0]["answers"][0]["start"] += 1
    bank.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries))

    code, record, _ = eval_retrieval(workspace, servers)

    assert code == 2
    assert record == {}
    assert "quote does not match the canonical text" in capsys.readouterr().err


def test_eval_retrieval_refuses_a_collection_with_a_different_point_count(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    resolved_bank(workspace)
    points = servers.qdrant.collections["rag-baseline"]
    del points[max(points)]

    code, record, _ = eval_retrieval(workspace, servers)

    assert code == 2
    assert record == {}
    assert "the index description says" in capsys.readouterr().err


def test_compare_accepts_ties_in_either_order():
    got = [Hit(2, 0.9, {}), Hit(1, 0.9, {}), Hit(3, 0.5, {})]
    assert compare("q", None, got, [(1, 0.9), (2, 0.9), (3, 0.5)]).ok
    assert not compare("q", None, got, [(1, 0.9), (2, 0.9), (4, 0.5)]).ok
    assert not compare("q", None, got[:2], [(1, 0.9), (2, 0.9), (3, 0.5)]).ok


def test_brute_force_top_k_filters_by_corpus_and_normalizes():
    points = [(0, "a", [1.0, 0.0]), (1, "b", [2.0, 0.1]), (2, "a", [0.0, 3.0])]

    assert [pid for pid, _ in brute_force_top_k([1.0, 0.0], points, 2, None)[0]] == [0, 1]
    assert [pid for pid, _ in brute_force_top_k([1.0, 0.0], points, 2, "a")[0]] == [0, 2]


def tie_across_cutoff() -> tuple[list[tuple[int, str, list[float]]], list[float]]:
    """Point 0 is best; points 1 to 4 share one vector, so they tie; point 5 is worse."""
    points = [(0, "a", [1.0, 0.0]), *((i, "a", [1.0, 1.0]) for i in range(1, 5)), (5, "a", [0.0, 1.0])]
    return points, [1.0, 0.2]


def test_a_tie_group_crossing_the_cutoff_accepts_any_of_its_members():
    points, query = tie_across_cutoff()
    expected, tied = brute_force_top_k(query, points, 3, None)
    assert [pid for pid, _ in expected] == [0, 1, 2]
    assert [pid for pid, _ in tied] == [3, 4]
    tie_score = expected[1][1]
    got = [Hit(0, expected[0][1], {}), Hit(4, tie_score, {}), Hit(3, tie_score, {})]

    assert compare("q", None, got, expected, tied).ok
    assert not compare("q", None, got, expected).ok


def test_an_untied_id_or_a_different_score_still_fails():
    points, query = tie_across_cutoff()
    expected, tied = brute_force_top_k(query, points, 3, None)
    tie_score = expected[1][1]

    untied_id = [Hit(0, expected[0][1], {}), Hit(1, tie_score, {}), Hit(5, tie_score, {})]
    assert not compare("q", None, untied_id, expected, tied).ok
    wrong_score = [Hit(0, expected[0][1], {}), Hit(1, tie_score, {}), Hit(3, tie_score - 1e-3, {})]
    assert not compare("q", None, wrong_score, expected, tied).ok


def test_a_different_embedding_model_or_revision_is_refused():
    index = {
        "embedding": {"model": EMBED_MODEL},
        "embedding_server": {"manifest": manifest(EMBED_MODEL, 8001)},
    }
    same = {"endpoint": {"models": [{"id": EMBED_MODEL}]}, "manifest": manifest(EMBED_MODEL, 8001)}
    check_embedding_server(index, same)

    with pytest.raises(IndexMismatch):
        check_embedding_server(index, {**same, "endpoint": {"models": [{"id": "other/model"}]}})
    moved = manifest(EMBED_MODEL, 8001)
    moved["model"]["snapshot"]["revision"] = "newer"
    with pytest.raises(IndexMismatch):
        check_embedding_server(index, {**same, "manifest": moved})


def test_cited_numbers_reads_brackets_and_lists():
    assert prompt.cited_numbers("a [2] b [1][2] c [3, 4] d [5，6]") == [2, 1, 3, 4, 5, 6]


def test_cited_numbers_ignores_indexes_in_code_and_after_names():
    answer = (
        "Use `_.cloneDeep` [2].\n\n```js\nconsole.log(deep[0] === objects[0]); // [7]\n```\n"
        "`deep[0]` is new, and deep[1] too [3]."
    )
    assert prompt.cited_numbers(answer) == [2, 3]
    assert prompt.cited_numbers("state 會被保留[4]，也可以重置[1][5]。") == [4, 1, 5]
    assert prompt.cited_numbers("The default is 5[1]. Kubernetes 1.27[2] adds it.") == [1, 2]
    assert prompt.cited_numbers("設為 3[1]。") == [1]
    assert prompt.cited_numbers("call fn()[0] or a[0][1] in prose") == []


def eval_generation(workspace: Path, servers: Servers, *extra: str) -> tuple[int, dict, list[dict]]:
    before = set(run_dirs(workspace))
    code = cli.main(
        ["eval-generation", *pipeline_flags(workspace), "--bank", str(workspace / "bank.jsonl"), *extra],
        transport=servers.transport(),
    )
    (run_dir,) = set(run_dirs(workspace)) - before
    record = json.loads((run_dir / "run.json").read_text())
    spans = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    return code, record, spans


GENERATED = {
    "split an array into groups": "Use chunk [1][2]. See [7].",
    "cpu and memory limits": prompt.ABSTENTION["en"],
    "如何限制 cpu 與記憶體": "设置 cpu 与内存限制 [1]。",
}


def test_eval_generation_records_what_judging_an_answer_needs(workspace, capsys):
    servers = Servers()
    servers.answer = GENERATED.__getitem__
    build_index(workspace, servers)
    resolved_bank(workspace)
    capsys.readouterr()

    code, record, spans = eval_generation(workspace, servers, "-k", "2")
    out = capsys.readouterr().out

    assert code == 0
    assert record["command"] == "rag eval-generation"
    workload = record["workload"]
    assert workload["retrieval"]["k"] == 2 and workload["retrieval"]["depth"] == 200
    assert workload["retrieval"]["scope"]["name"] == "corpus"
    assert workload["retrieval"]["strategy"]["name"] == "hybrid+rerank"
    assert workload["prompt"]["template_sha256"] == prompt.TEMPLATE_SHA256
    assert workload["request"] == {"model": LLM_MODEL, "max_tokens": 512, "temperature": 0.0, "stream": True,
                                   "stream_options": {"include_usage": True}, "repetition_penalty": 1.05}
    assert workload["questions"]["entries"] == 3
    assert set(record["environment"]) == {"client", "server", "embedding_server", "vector_db", "reranker_server"}

    by_id = {q["id"]: q for q in record["results"]["questions"]}
    assert list(by_id) == ["a1", "b1", "b1-zh"]
    for question in by_id.values():
        assert [p["rank"] for p in question["passages"]] == [1, 2]
        assert {p["doc_id"].split("/")[0] for p in question["passages"]} == {question["corpus"]}
        assert question["finish_reason"] == "stop" and question["prompt_tokens"] == 300
        assert set(question["durations"]) >= {"embed_ms", "dense_ms", "bm25_ms", "fuse_ms", "rerank_ms",
                                              "prefill_ms", "decode_ms", "total_ms"}
    assert by_id["a1"]["answer"] == GENERATED["split an array into groups"]
    assert by_id["a1"]["cited"] == [1, 2, 7]
    assert by_id["b1"]["gold_in_passages"] == {"direct": True, "all": True}
    assert len(servers.chat_bodies) == 3
    assert all(body["messages"][1]["content"].count("\n\n[") == 2 for body in servers.chat_bodies)

    roots = [span for span in spans if span["name"] == "rag.question"]
    assert [root["parent_id"] for root in roots] == [None] * 3
    assert [root["trace_id"] for root in roots] == [q["trace_id"] for q in by_id.values()]
    assert len({root["trace_id"] for root in roots}) == 3

    a1, b1, zh = (generation_eval.checks(by_id[i]) for i in ("a1", "b1", "b1-zh"))
    assert not a1["citations_in_range"] and a1["chinese"] is None
    assert b1["abstained"] and b1["answered"] and b1["citations_in_range"]
    assert zh["chinese"] and not zh["no_simplified"]
    assert "-- deterministic checks" in out and "-- stage durations per question" in out

    run_id = record["run_id"]
    runs_flags = ["--runs-dir", str(workspace / "runs")]
    assert cli.main(["eval-generation-report", run_id, *runs_flags]) == 0
    report = capsys.readouterr().out
    assert "rerank" in report and "prefill" in report and "share" in report

    assert cli.main(["eval-answers", run_id, *runs_flags, "--check", "abstained=true"]) == 0
    listed = capsys.readouterr().out
    assert "1 of 3 questions" in listed and "[b1] trace_id=" in listed

    assert cli.main(["eval-answers", run_id, *runs_flags, "--language", "zh-TW",
                     "--check", "no_simplified=false", "--trace"]) == 0
    listed = capsys.readouterr().out
    assert "[b1-zh]" in listed and "rag.rerank" in listed and "chat.completions" in listed
    assert "| 设置 cpu 与内存限制 [1]。" in listed

    assert cli.main(["eval-generation-report", run_id, *runs_flags, "--wording"]) == 0
    wording = capsys.readouterr().out.split("-- zh-TW wording")[1]
    assert "questions flagged of 1: old table 1, wide table 1, clear terms 1, disputed terms 1" in wording
    assert "内存→記憶體" in wording and "设置→設定" in wording

    assert cli.main(["eval-answers", run_id, *runs_flags, "--check", "bogus=true"]) == 2

    _, again, _ = eval_generation(workspace, servers, "-k", "2")
    assert again["results"]["rerank_cache"]["misses"] == 0
    assert [q["answer"] for q in again["results"]["questions"]] == [q["answer"] for q in by_id.values()]
    assert runs.differences(record, again) == []


def test_eval_generation_refuses_a_model_the_server_does_not_serve(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    resolved_bank(workspace)
    before = set(run_dirs(workspace))
    capsys.readouterr()

    code = cli.main(
        ["eval-generation", *pipeline_flags(workspace), "--bank", str(workspace / "bank.jsonl"),
         "--model", "someone/another-model"],
        transport=servers.transport(),
    )

    assert code != 0
    assert "not 'someone/another-model'; pass --model" in capsys.readouterr().err
    assert not servers.chat_bodies
    assert set(run_dirs(workspace)) == before


def test_eval_generation_takes_a_scope_and_any_strategy(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    resolved_bank(workspace)

    code, record, spans = eval_generation(workspace, servers, "--scope", "all", "--strategy", "dense", "--no-rerank")

    assert code == 0
    assert record["workload"]["retrieval"]["scope"]["name"] == "all"
    assert record["workload"]["retrieval"]["strategy"]["name"] == "dense"
    assert not servers.reranked
    assert all(len(q["passages"]) == 5 for q in record["results"]["questions"])
    assert "rag.rerank" not in {span["name"] for span in spans}


def test_a_retrieval_failure_is_one_questions_error_and_the_run_is_still_written(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    resolved_bank(workspace)
    handle = servers.handle
    reranks = []

    def fail_second_rerank(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8002 and request.url.path == "/v1/rerank":
            reranks.append(request)
            if len(reranks) == 2:
                return httpx.Response(503, text="busy")
        return handle(request)

    servers.handle = fail_second_rerank
    code, record, _ = eval_generation(workspace, servers, "--no-rerank-cache")

    assert code == 1
    by_id = {q["id"]: q for q in record["results"]["questions"]}
    assert by_id["b1"]["error"].startswith("retrieval: RerankError")
    assert by_id["b1"]["passages"] == [] and by_id["b1"]["answer"] == ""
    assert by_id["a1"]["error"] is None and by_id["b1-zh"]["error"] is None
    assert len(servers.chat_bodies) == 2
    assert generation_eval.checks(by_id["b1"])["answered"] is False


def test_the_rerank_cache_is_a_workload_setting_and_the_report_says_when_it_was_used(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    resolved_bank(workspace)

    _, scored, _ = eval_generation(workspace, servers, "--no-rerank-cache")
    _, primed, _ = eval_generation(workspace, servers)
    _, cached, _ = eval_generation(workspace, servers)
    capsys.readouterr()

    assert scored["workload"]["retrieval"]["rerank_cache"] == "off"
    assert [path for path, _, _ in runs.differences(scored, cached)] == ["workload.retrieval.rerank_cache"]
    assert all(q["rerank"]["pairs"] == q["rerank"]["scored"] > 0 for q in scored["results"]["questions"])
    assert all(q["rerank"]["scored"] == 0 for q in cached["results"]["questions"])
    assert primed["results"]["rerank_cache"]["misses"] > 0 and cached["results"]["rerank_cache"]["misses"] == 0

    runs_flags = ["--runs-dir", str(workspace / "runs")]
    assert cli.main(["eval-generation-report", scored["run_id"], *runs_flags]) == 0
    assert "came from the cache" not in capsys.readouterr().out
    assert cli.main(["eval-generation-report", cached["run_id"], *runs_flags]) == 0
    assert "rerank pairs came from the cache" in capsys.readouterr().out

    assert cli.main(["eval-answers", cached["run_id"], *runs_flags, "--hit", "no", "--gold", "all"]) == 0
    missed = [q["id"] for q in cached["results"]["questions"] if not q["gold_in_passages"]["all"]]
    assert f"{len(missed)} of 3 questions" in capsys.readouterr().out


def test_questions_check_validates_the_facts_file_next_to_the_bank(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    bank = resolved_bank(workspace)
    capsys.readouterr()
    rag = ["questions", "check", "--bank", str(bank), "--rag-dir", str(workspace / ".rag")]

    assert cli.main(rag) == 0
    assert "facts.jsonl: no key facts file; not checked" in capsys.readouterr().out

    span = next(json.loads(line) for line in bank.read_text().splitlines())["answers"][0]
    support = {key: span[key] for key in ("doc_id", "start", "end")} | {"quote": span["quote"][:10]}
    facts = [{"id": "a1", "facts": [{"fact": "chunk splits an array.", "support": [support]}]}]
    (workspace / "facts.jsonl").write_text("".join(json.dumps(line) + "\n" for line in facts))
    assert cli.main(rag) == 1
    out = capsys.readouterr().out
    assert "b1: no facts" in out and "1 problem(s)" in out

    facts.append({"id": "b1", "facts": ["a bare string"]})
    (workspace / "facts.jsonl").write_text("".join(json.dumps(line) + "\n" for line in facts))
    assert cli.main(rag) == 1
    assert "b1 fact 1: must be an object" in capsys.readouterr().out


def test_search_docs_returns_the_passages_rag_ask_retrieves(workspace, capsys):
    servers = Servers()
    build_index(workspace, servers)
    question = "How do I split an array into groups?"
    _, record, _ = ask(workspace, servers, question, "-k", "3")
    args = agent_cli.build_parser().parse_args([
        "serve", *flags(workspace), "--collection", "rag-baseline",
        "--reranker-manifest", str(workspace / "reranker-manifest.json"), "--rerank-cache", str(workspace / "cache.sqlite"),
    ])

    async def search():
        async with contextlib.AsyncExitStack() as stack:
            docs = await agent_cli.open_docs(args, servers.transport(), stack)
            assert isinstance(docs, RetrievalDocsSearch)
            result = await search_docs_tool(docs).handler({"query": question, "k": 3}, CallContext())
            return docs, result

    docs, result = asyncio.run(search())
    passages = result.structured["passages"]
    assert [(p["doc_id"], p["start"], p["end"]) for p in passages] == [
        (r["doc_id"], r["start"], r["end"]) for r in record["results"]["retrieved"]
    ]
    assert passages[0]["source"].startswith("alpha: doc/README.md")
    assert docs.corpora == ["alpha", "beta"]
    described = docs.describe()
    assert described["retrieval"]["strategy"] == record["workload"]["retrieval"]["strategy"]
    assert described["collection"] == "rag-baseline" and described["rerank_cache"] == "on"


def test_eval_generation_sends_1_05_by_default_and_server_sends_none_as_before(workspace, capsys):
    servers = Servers()
    servers.answer = GENERATED.__getitem__
    build_index(workspace, servers)
    resolved_bank(workspace)

    _, default, _ = eval_generation(workspace, servers, "-k", "2")
    assert default["workload"]["request"]["repetition_penalty"] == 1.05
    assert servers.chat_bodies and all(body["repetition_penalty"] == 1.05 for body in servers.chat_bodies)
    sent_default = list(servers.chat_bodies)
    servers.chat_bodies.clear()

    # `server`: the request of the records before 2026-12-05, field for field without repetition_penalty.
    _, before, _ = eval_generation(workspace, servers, "-k", "2", "--repetition-penalty", "server")
    assert "repetition_penalty" not in before["workload"]["request"]
    key = lambda body: json.dumps(body, sort_keys=True)  # noqa: E731 - requests may go out in another order
    assert sorted(({k: v for k, v in body.items() if k != "repetition_penalty"} for body in sent_default), key=key) == \
        sorted(servers.chat_bodies, key=key)
    servers.chat_bodies.clear()

    code, record, _ = eval_generation(workspace, servers, "-k", "2", "--repetition-penalty", "1.0")
    assert code == 0
    assert record["workload"]["request"]["repetition_penalty"] == 1.0
    assert servers.chat_bodies and all(body["repetition_penalty"] == 1.0 for body in servers.chat_bodies)
    capsys.readouterr()


def test_eval_generation_labels_by_start_unless_told_and_records_the_rule(workspace, capsys):
    servers = Servers()
    servers.answer = GENERATED.__getitem__
    build_index(workspace, servers)
    resolved_bank(workspace)

    _, default, _ = eval_generation(workspace, servers, "-k", "2")
    sent_default = list(servers.chat_bodies)
    servers.chat_bodies.clear()
    _, start, _ = eval_generation(workspace, servers, "-k", "2", "--source-label", "start")
    # `start` is the prompt of every record before the choice: same requests, same template and hash.
    assert servers.chat_bodies == sent_default
    for record in (default, start):
        assert record["workload"]["prompt"]["template_sha256"] == E7FAFAC
        assert record["workload"]["prompt"]["source_label"]["name"] == "start"
    servers.chat_bodies.clear()

    _, covered, _ = eval_generation(workspace, servers, "-k", "2", "--source-label", "covered")
    described = covered["workload"]["prompt"]
    assert described["source_label"]["name"] == "covered" and described["template_sha256"] != E7FAFAC
    assert described["template"].startswith(start["workload"]["prompt"]["template"] + "\n\n---\n\nSource label:")
    labels = [line for body in servers.chat_bodies for line in body["messages"][1]["content"].splitlines()
              if re.match(r"\[\d+\] ", line)]
    assert labels and any(" | then: " in line for line in labels), labels
    report = generation_eval.report(covered)
    assert "source_label=covered" in report[0]
    capsys.readouterr()

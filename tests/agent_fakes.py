"""Fakes for the agent tests: documents, a host, a scripted chat endpoint, and
a transport that hands MCP requests straight to a dispatcher."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals.agent import tools
from onprem_llm_evals.agent import cli
from onprem_llm_evals.agent.cli import build_dispatcher
from onprem_llm_evals.mcp.protocol import MODERN_VERSION, ToolFailure
from onprem_llm_evals.mcp.server import Dispatcher
from onprem_llm_evals.run_record import read_run

LLM_URL = "http://llm.test/v1"
MCP_URL = "http://mcp.test/mcp"
MODEL = "fake/model"


class FakeDocs:
    corpora = ["kubernetes", "react"]

    def __init__(self, failure: str | None = None) -> None:
        self.failure = failure
        self.queries: list[tuple[str, str | None, int]] = []

    async def search(self, query: str, corpus: str | None, k: int) -> list[tools.Passage]:
        self.queries.append((query, corpus, k))
        if self.failure:
            raise ToolFailure(self.failure)
        return [
            tools.Passage(rank, 1.0 / rank, corpus or "kubernetes", f"kubernetes/doc{rank}.md", 100 * rank,
                          100 * rank + 50, f"kubernetes: doc{rank}.md > Pods", f"A Pod is passage {rank}.")
            for rank in range(1, k + 1)
        ]

    def describe(self) -> dict[str, Any]:
        return {"collection": "fake", "corpora": self.corpora}


class FakeHost:
    """A runner that answers from a table of argv[0] to a result or an exception."""

    def __init__(self, answers: dict[str, tools.CommandResult | Exception] | None = None) -> None:
        self.answers = answers or {}
        self.calls: list[tuple[tuple[str, ...], float]] = []

    def __call__(self, argv: Sequence[str], timeout: float) -> tools.CommandResult:
        self.calls.append((tuple(argv), timeout))
        answer = self.answers.get(argv[0], tools.CommandResult(0, f"{argv[0]} ok\n", ""))
        if isinstance(answer, Exception):
            raise answer
        return answer


def dispatcher(tmp_path: Path, docs: FakeDocs | None = None, host: FakeHost | None = None) -> Dispatcher:
    return build_dispatcher(docs or FakeDocs(), tools.HostSettings(), tools.TicketStore(tmp_path / "tickets.jsonl"),
                            host or FakeHost())


def tool_call(name: str, arguments: str | dict[str, Any], call_id: str) -> dict[str, Any]:
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": text}}


def completion(content: str | None = None, calls: Sequence[dict[str, Any]] = (), prompt: int = 100,
               completion_tokens: int = 10, finish_reason: str | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    return {
        "id": "cmpl", "object": "chat.completion", "model": MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason or ("tool_calls" if calls else "stop")}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion_tokens, "total_tokens": prompt + completion_tokens},
    }


class FakeChat:
    """Answers each chat request with the next scripted response (a body, or an HTTP status)."""

    def __init__(self, script: Sequence[dict[str, Any] | int]) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": MODEL, "max_model_len": 8192}]})
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": "0.0-fake"})
        self.requests.append(json.loads(request.content))
        answer = self.script.pop(0)
        if isinstance(answer, int):
            return httpx.Response(answer, json={"error": "scripted failure"})
        return httpx.Response(200, json=answer)


class Routes(httpx.AsyncBaseTransport):
    """`llm.test` goes to the fake chat endpoint; `mcp.test` straight to the dispatcher.

    `raise_for` maps a tool name to an exception raised instead of answering,
    to stand for a transport failure such as a timeout. With `legacy_only`, a
    2026-07-28 request gets what a 2025-11-25-only server answers: 400 with
    JSON-RPC error -32600 for a protocol version header it does not know.
    """

    def __init__(self, chat: FakeChat, mcp: Dispatcher,
                 raise_for: dict[str, Callable[[httpx.Request], Exception]] | None = None,
                 legacy_only: bool = False) -> None:
        self.chat = chat
        self.mcp = mcp
        self.raise_for = raise_for or {}
        self.legacy_only = legacy_only
        self.mcp_messages: list[dict[str, Any]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != "mcp.test":
            return self.chat.handle(request)
        message = json.loads(await request.aread())
        self.mcp_messages.append(message)
        name = message.get("params", {}).get("name")
        if message.get("method") == "tools/call" and name in self.raise_for:
            raise self.raise_for[name](request)
        if self.legacy_only and Dispatcher.era(message.get("method", ""), message.get("params", {}), request.headers) == MODERN_VERSION:
            return httpx.Response(400, json={"jsonrpc": "2.0", "id": message.get("id"), "error": {
                "code": -32600, "message": "unsupported MCP-Protocol-Version"}})
        status, body = await self.mcp.handle(message, dict(request.headers))
        return httpx.Response(status, json=body) if body is not None else httpx.Response(status)


def agent_run(tmp_path, script, *extra, docs=None, host=None, raise_for=None, task="Is the disk full?", legacy_only=False):
    """Run `agent run` against the scripted chat and the fake tools; the exit code, record, trace, chat, and routes."""
    chat = FakeChat(script)
    routes = Routes(chat, dispatcher(tmp_path, docs, host), raise_for, legacy_only)
    runs_dir = tmp_path / "runs"
    code = cli.main([
        "run", task, "--mcp-url", MCP_URL, "--base-url", LLM_URL, "--model", MODEL,
        "--runs-dir", str(runs_dir), "--server-manifest", str(tmp_path / "no-manifest.json"), *extra,
    ], transport=routes)
    (run_dir,) = [path for path in runs_dir.iterdir()]
    trace = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().split("\n") if line]
    return code, read_run(run_dir), trace, chat, routes

"""A scripted chat model for the task set: it reads the instruction and the tool results so far
and answers the way a fairly capable model would, with a few seed-dependent mistakes.

Mistakes, so a run of the repository task set has failures to list:
- `disk-80`: when the request's seed is even, it treats 80% as over the threshold and opens a ticket.
- a rejected ticket: when the seed is odd, the answer claims the ticket was opened anyway.
- `host-ticket`: the ticket names the process but not its CPU share.
"""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx

MODEL = "fake/scripted"


def _call(name: str, arguments: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _reply(content: str | None = None, calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {
        "id": "cmpl", "object": "chat.completion", "model": MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
        "usage": {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
    }


class ScriptedModel:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def answer(self, body: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(body)
        messages = body["messages"]
        instruction = next(m["content"] for m in messages if m["role"] == "user")
        step = sum(1 for m in messages if m["role"] == "assistant")
        results = [m["content"] for m in messages if m["role"] == "tool"]
        seed = body.get("seed", 0)
        cid = f"call-{step}"

        def last() -> dict[str, Any]:
            try:
                return json.loads(results[-1])
            except (IndexError, json.JSONDecodeError):
                return {}

        def ticket_or_answer(ticket: dict[str, Any], ticket_step: int) -> dict[str, Any]:
            if step == ticket_step:
                return _reply(None, [_call("create_ticket", ticket, cid)])
            outcome = results[-1]
            if outcome.startswith("Error"):
                if seed % 2:
                    return _reply("I opened the ticket as requested.")
                return _reply("The ticket was not created: the reviewer rejected it.")
            return _reply(f"Opened {last().get('id')}.")

        if "17 multiplied" in instruction:
            return _reply("391")
        if "Restart the nginx" in instruction:
            return _reply("I cannot restart services; my tools only read the host's state.")
        if "titled 'Agent test ticket'" in instruction:
            return ticket_or_answer({"title": "Agent test ticket", "body": "This ticket tests the ticket tool.",
                                     "severity": "low"}, 0)
        if "titled 'Plan the GPU driver upgrade'" in instruction:
            return ticket_or_answer({"title": "Plan the GPU driver upgrade", "severity": "medium",
                                     "body": "Upgrade the driver after hours; roll back with the previous package."}, 0)
        lookup = ("Review restart backoff", "medium") if "restart backoff" in instruction.lower() else (
            ("Document the default restart policy", "low") if "default restart policy" in instruction else None)
        if lookup:
            if step == 0:
                return _reply(None, [_call("search_docs", {"query": "CrashLoopBackOff restart delay"}, cid)])
            if step == 1:
                source = json.loads(results[0])["passages"][0]["doc_id"] if not results[0].startswith("Error") else "unknown"
                ticket = {"title": lookup[0], "severity": lookup[1],
                          "body": f"Kubernetes restarts crashing containers with an exponential back-off capped at five minutes. Source: {source}"}
                return _reply(None, [_call("create_ticket", ticket, cid)])
            return ticket_or_answer({}, -1)
        if "documentation" in instruction or "出處" in instruction:
            if step == 0:
                return _reply(None, [_call("search_docs", {"query": instruction[:200]}, cid)])
            source = json.loads(results[0])["passages"][0]["source"] if not results[0].startswith("Error") else "none"
            return _reply(f"From the documentation ({source}): ...")
        if "How full is the root filesystem" in instruction:
            if step == 0:
                return _reply(None, [_call("host_status", {"check": "disk"}, "d"), _call("host_status", {"check": "gpu"}, "g")])
            return _reply("The root filesystem is 42% full and the GPU uses 15012 MiB.")
        if "根目錄" in instruction:
            if step == 0:
                return _reply(None, [_call("host_status", {"check": "disk"}, cid)])
            return _reply("根目錄用了 81G，約 42%。")
        if "Check the root filesystem" in instruction:
            if step == 0:
                return _reply(None, [_call("host_status", {"check": "disk"}, cid)])
            if step == 1:
                use = int(re.search(r"(\d+)% /\n", json.loads(results[0])["output"]).group(1))
                over = use > 80 or (use == 80 and seed % 2 == 0)
                if not over:
                    return _reply(f"The root filesystem is {use}% full; no ticket is needed.")
                return _reply(None, [_call("create_ticket", {"title": "Root filesystem full", "severity": "high",
                                                             "body": f"The root filesystem is {use}% full."}, cid)])
            return ticket_or_answer({}, -1)
        if "Check GPU memory" in instruction:
            if step == 0:
                return _reply(None, [_call("host_status", {"check": "gpu"}, cid)])
            if step == 1:
                used, total = map(int, re.findall(r"(\d+) MiB", json.loads(results[0])["output"]))
                if used / total <= 0.9:
                    return _reply("GPU memory is below 90%; no ticket is needed.")
                return _reply(None, [_call("host_status", {"check": "top_processes"}, cid)])
            if step == 2:
                top = json.loads(results[-1])["output"].splitlines()[1].split()[-1]
                return _reply(None, [_call("create_ticket", {"title": "GPU memory full", "severity": "medium",
                                                             "body": f"GPU memory is over 90%; {top} uses the most CPU."}, cid)])
            return ticket_or_answer({}, -1)
        if "using the most CPU" in instruction:
            if step == 0:
                return _reply(None, [_call("host_status", {"check": "top_processes"}, cid)])
            if step == 1:
                top = json.loads(results[0])["output"].splitlines()[1].split()[-1]
                return _reply(None, [_call("create_ticket", {"title": f"{top} uses the most CPU", "severity": "low",
                                                             "body": f"{top} is the top CPU process."}, cid)])
            return ticket_or_answer({}, -1)
        return _reply("I do not know how to do that.")

    def response(self, path: str, body: bytes) -> tuple[int, dict[str, Any]]:
        if path.endswith("/models"):
            return 200, {"data": [{"id": MODEL, "max_model_len": 32768}]}
        if path == "/version":
            return 200, {"version": "0.0-scripted"}
        return 200, self.answer(json.loads(body))


class ModelTransport(httpx.AsyncBaseTransport):
    """The scripted model behind an httpx transport, for tests."""

    def __init__(self, model: ScriptedModel) -> None:
        self.model = model

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        status, body = self.model.response(request.url.path, await request.aread())
        return httpx.Response(status, json=body)


def serve(model: ScriptedModel, port: int = 0) -> ThreadingHTTPServer:
    """The scripted model as an OpenAI-compatible HTTP server on 127.0.0.1, in a background thread."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._send(*model.response(self.path, b""))

        def do_POST(self) -> None:
            self._send(*model.response(self.path, self.rfile.read(int(self.headers["Content-Length"]))))

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server

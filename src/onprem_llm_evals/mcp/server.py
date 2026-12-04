"""A minimal MCP server: tools only, over Streamable HTTP, answering with plain JSON.

It is dual-era. A request that carries the 2026-07-28 per-request metadata
(or names that version in its `MCP-Protocol-Version` header, or is
`server/discover`) is served statelessly by that revision. Anything else is
served by 2025-11-25, whose clients open with the `initialize` handshake.

`Dispatcher` turns one decoded JSON-RPC message and its HTTP headers into a
status and a body. `McpHttpServer` is the transport: one endpoint path that
takes POST, checks origin, content type, and size, and runs every tool on one
asyncio loop in a background thread, so tools can share async HTTP clients.

What the server does not do: sessions (no `MCP-Session-Id`, in either era),
GET streams (405), SSE responses, `subscriptions/listen`, resources, prompts,
logging, tasks, or multi round-trip requests.
"""

import asyncio
import json
import sys
import threading
import time
import traceback
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from onprem_llm_evals.mcp import jsonschema
from onprem_llm_evals.mcp.protocol import (
    HEADER_MISMATCH,
    INVALID_PARAMS,
    INVALID_REQUEST,
    LEGACY_VERSION,
    META_CLIENT_CAPABILITIES,
    META_PROTOCOL_VERSION,
    META_SERVER_INFO,
    METHOD_NOT_FOUND,
    MODERN_VERSION,
    PARSE_ERROR,
    SUPPORTED_VERSIONS,
    UNSUPPORTED_PROTOCOL_VERSION,
    CallContext,
    RpcError,
    Tool,
    ToolFailure,
    ToolResult,
    decode_header_value,
    error_response,
    error_result,
    is_request_id,
    result_response,
)

ENDPOINT = "/mcp"
MAX_BODY_BYTES = 1 << 20
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
# Caching hints on `server/discover` and `tools/list` (2026-07-28). The tools
# are fixed for the life of the process, but a restart may change them, so
# results are stale at once; nothing in them is specific to a caller.
TTL_MS = 0
CACHE_SCOPE = "public"

Reply = tuple[int, dict[str, Any] | None]


def _unsupported(request_id: Any, requested: Any) -> Reply:
    error = RpcError(UNSUPPORTED_PROTOCOL_VERSION, "Unsupported protocol version",
                     {"supported": SUPPORTED_VERSIONS, "requested": requested})
    return 400, error_response(request_id, error)


class Dispatcher:
    """Serves `server/discover`, `tools/list`, and `tools/call` (2026-07-28), and
    `initialize`, `ping`, `tools/list`, and `tools/call` (2025-11-25)."""

    def __init__(
        self, tools: Sequence[Tool], server_info: dict[str, Any], meta: dict[str, Any] | None = None
    ) -> None:
        names = [tool.name for tool in tools]
        if len(set(names)) != len(names):
            raise ValueError(f"tool names must be unique: {names}")
        self.tools = {tool.name: tool for tool in tools}
        self.server_info = server_info
        self.meta = meta or {}

    async def handle(self, message: Any, headers: Mapping[str, str] | None = None) -> Reply:
        """The HTTP status and the JSON body (None for 202 Accepted) for one message."""
        headers = {name.lower(): value for name, value in (headers or {}).items()}
        if not isinstance(message, dict):
            return 400, error_response(None, RpcError(INVALID_REQUEST, "the body must be one JSON-RPC message object"))
        request_id = message.get("id")
        readable_id = request_id if is_request_id(request_id) else None
        if message.get("jsonrpc") != "2.0":
            return 400, error_response(readable_id, RpcError(INVALID_REQUEST, 'jsonrpc must be "2.0"'))
        if "method" not in message:
            if ("result" in message or "error" in message) and readable_id is not None:
                return 202, None  # a response to a server request; this server sends none
            return 400, error_response(readable_id, RpcError(INVALID_REQUEST, "not a request, notification, or response"))
        method = message["method"]
        params = message.get("params", {})
        if not isinstance(method, str) or not isinstance(params, dict):
            return 400, error_response(readable_id, RpcError(INVALID_REQUEST, "method must be a string and params an object"))
        if "id" not in message:
            return 202, None  # notifications/initialized, notifications/cancelled, and the rest need no answer
        if readable_id is None:
            return 400, error_response(None, RpcError(INVALID_REQUEST, "id must be a string or an integer"))
        if self.era(method, params, headers) == MODERN_VERSION:
            return await self._modern(request_id, method, params, headers)
        return await self._legacy(request_id, method, params, headers)

    @staticmethod
    def era(method: str, params: dict[str, Any], headers: Mapping[str, str]) -> str:
        """Which revision serves a request: what it carries, never what came before it."""
        meta = params.get("_meta")
        if (
            (isinstance(meta, dict) and META_PROTOCOL_VERSION in meta)
            or headers.get("mcp-protocol-version") == MODERN_VERSION
            or method == "server/discover"
        ):
            return MODERN_VERSION
        return LEGACY_VERSION

    async def _modern(self, request_id: Any, method: str, params: dict[str, Any], headers: Mapping[str, str]) -> Reply:
        meta = params.get("_meta")
        meta = meta if isinstance(meta, dict) else {}
        version = meta.get(META_PROTOCOL_VERSION)
        missing = [key for key, kind in ((META_PROTOCOL_VERSION, str), (META_CLIENT_CAPABILITIES, dict))
                   if not isinstance(meta.get(key), kind)]
        if missing:
            return 400, error_response(request_id, RpcError(INVALID_PARAMS, f"_meta is missing or has a malformed {', '.join(missing)}"))
        if version != MODERN_VERSION:
            return _unsupported(request_id, version)
        mismatches = self._header_mismatches(method, params, version, headers)
        if mismatches:
            return 400, error_response(request_id, RpcError(HEADER_MISMATCH, "Header mismatch: " + "; ".join(mismatches)))
        if method == "server/discover":
            result: dict[str, Any] = {
                "supportedVersions": SUPPORTED_VERSIONS,
                "capabilities": {"tools": {"listChanged": False}},
                "ttlMs": TTL_MS,
                "cacheScope": CACHE_SCOPE,
                "_meta": dict(self.meta),
            }
        elif method == "tools/list":
            result = {"tools": self._definitions(), "ttlMs": TTL_MS, "cacheScope": CACHE_SCOPE}
        elif method == "tools/call":
            try:
                result = (await self._call_tool(params)).to_json()
            except RpcError as error:
                return 200, error_response(request_id, error)
        else:
            return 404, error_response(request_id, RpcError(METHOD_NOT_FOUND, f"Method not found: {method}"))
        result["resultType"] = "complete"
        result["_meta"] = {**result.get("_meta", {}), META_SERVER_INFO: self.server_info}
        return 200, result_response(request_id, result)

    @staticmethod
    def _header_mismatches(method: str, params: dict[str, Any], version: str, headers: Mapping[str, str]) -> list[str]:
        """The standard request headers must be present and say what the body says."""
        expected = {"mcp-protocol-version": version, "mcp-method": method}
        if method == "tools/call":
            expected["mcp-name"] = params.get("name")
        problems = []
        for name, body_value in expected.items():
            sent = headers.get(name)
            if sent is None:
                problems.append(f"the {name} header is missing")
                continue
            value = decode_header_value(sent) if name == "mcp-name" else sent
            if value != body_value:
                problems.append(f"{name} header value {sent!r} does not match body value {body_value!r}")
        return problems

    async def _legacy(self, request_id: Any, method: str, params: dict[str, Any], headers: Mapping[str, str]) -> Reply:
        # A handshake-era client sends the negotiated version after `initialize`;
        # an absent header is accepted, as for clients older than 2025-06-18.
        sent = headers.get("mcp-protocol-version")
        if method != "initialize" and sent is not None and sent != LEGACY_VERSION:
            return _unsupported(request_id, sent)
        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self._definitions()}
            elif method == "tools/call":
                result = (await self._call_tool(params)).to_json()
            else:
                raise RpcError(METHOD_NOT_FOUND, f"Method not found: {method}")
        except RpcError as error:
            return 200, error_response(request_id, error)
        return 200, result_response(request_id, result)

    def _definitions(self) -> list[dict[str, Any]]:
        return [tool.definition() for tool in self.tools.values()]

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        problems = jsonschema.errors(params, {
            "type": "object",
            "properties": {
                "protocolVersion": {"type": "string"},
                "capabilities": {"type": "object"},
                "clientInfo": {"type": "object", "required": ["name", "version"]},
            },
            "required": ["protocolVersion", "capabilities", "clientInfo"],
        }, "params")
        if problems:
            raise RpcError(INVALID_PARAMS, "Invalid initialize params", problems)
        # The handshake reaches one version; a client asking for another gets it and decides.
        result: dict[str, Any] = {
            "protocolVersion": LEGACY_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": self.server_info,
        }
        if self.meta:
            result["_meta"] = self.meta
        return result

    async def _call_tool(self, params: dict[str, Any]) -> ToolResult:
        name = params.get("name")
        arguments = params.get("arguments", {})
        meta = params.get("_meta", {})
        if not isinstance(name, str):
            raise RpcError(INVALID_PARAMS, "tools/call needs a tool name")
        if not isinstance(arguments, dict) or not isinstance(meta, dict):
            raise RpcError(INVALID_PARAMS, "tools/call arguments and _meta must be objects")
        tool = self.tools.get(name)
        if tool is None:
            raise RpcError(INVALID_PARAMS, f"Unknown tool: {name}")
        problems = jsonschema.errors(arguments, tool.input_schema, "arguments")
        if problems:
            return error_result(f"Invalid arguments for {name}: " + "; ".join(problems))
        try:
            return await tool.handler(arguments, CallContext(meta))
        except ToolFailure as failure:
            return error_result(f"{name}: {failure}")
        except Exception as error:  # a failing tool is a tool execution error, which the model can see
            traceback.print_exc(file=sys.stderr)
            return error_result(f"{name} failed: {type(error).__name__}: {error}")


def _origin_is_local(origin: str) -> bool:
    try:
        return urlsplit(origin).hostname in LOCAL_HOSTS
    except ValueError:
        return False


class _Handler(BaseHTTPRequestHandler):
    server: "McpHttpServer"
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        if self.path != ENDPOINT:
            self._reply(404, None)
            return
        refusal = self._refusal()
        if refusal is not None:
            status, text = refusal
            self._reply(status, error_response(None, RpcError(INVALID_REQUEST, text)))
            return
        length = int(self.headers["Content-Length"])
        try:
            message = json.loads(self.rfile.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            self._reply(400, error_response(None, RpcError(PARSE_ERROR, f"Parse error: {error}")))
            return
        if isinstance(message, list):
            self._reply(400, error_response(None, RpcError(INVALID_REQUEST, "batches are not part of MCP")))
            return
        started = time.perf_counter()
        status, body = self.server.run(self.server.dispatcher.handle(message, dict(self.headers.items())))
        self.server.log(message, dict(self.headers.items()), body, time.perf_counter() - started)
        self._reply(status, body)

    def _refusal(self) -> tuple[int, str] | None:
        """The checks before the body is read: origin, content type, accept, length."""
        origin = self.headers.get("Origin")
        if origin is not None and not _origin_is_local(origin):
            return 403, f"origin {origin} is not allowed"
        if self.headers.get_content_type() != "application/json":
            return 415, "Content-Type must be application/json"
        accept = self.headers.get("Accept", "*/*")
        if not any(kind in accept for kind in ("application/json", "*/*", "application/*")):
            return 406, "this server answers with application/json"
        length = self.headers.get("Content-Length")
        if length is None or not length.isdigit():
            return 411, "Content-Length is required"
        if int(length) > MAX_BODY_BYTES:
            return 413, f"the body is larger than {MAX_BODY_BYTES} bytes"
        return None

    def do_GET(self) -> None:
        # No stream for server-initiated messages: the specification's answer is 405.
        self._reply(405, None, {"Allow": "POST"})

    def do_DELETE(self) -> None:
        self._reply(405, None, {"Allow": "POST"})

    def _reply(self, status: int, body: dict[str, Any] | None, headers: dict[str, str] | None = None) -> None:
        payload = b"" if body is None else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        if body is not None:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        pass  # McpHttpServer.log writes one line per message instead


class McpHttpServer(ThreadingHTTPServer):
    """Serves a dispatcher on 127.0.0.1. Port 0 picks a free port (see `port`)."""

    daemon_threads = True

    def __init__(self, dispatcher: Dispatcher, port: int, loop: asyncio.AbstractEventLoop, quiet: bool = False) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.dispatcher = dispatcher
        self.loop = loop
        self.quiet = quiet

    @property
    def port(self) -> int:
        return self.server_address[1]

    def run(self, coroutine: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result()

    def log(self, message: Any, headers: dict[str, str], body: dict[str, Any] | None, seconds: float) -> None:
        if self.quiet or not isinstance(message, dict):
            return
        method = message.get("method", "response")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        detail = f" {params.get('name')}" if method == "tools/call" else ""
        era = Dispatcher.era(method, params, {k.lower(): v for k, v in headers.items()}) if "id" in message else "-"
        outcome = "accepted" if body is None else f"error {body['error'].get('code')}" if "error" in body else "ok"
        if body and body.get("result", {}).get("isError"):
            outcome = "isError"
        print(f"mcp [{era}] {method}{detail} {outcome} {seconds * 1000:.0f} ms", file=sys.stderr, flush=True)


class LoopThread:
    """One asyncio loop in a daemon thread, where every tool runs."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, name="mcp-tools", daemon=True)
        self._thread.start()

    def run(self, coroutine: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result()

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=5)


class RunningServer:
    """A server serving in a background thread; for tests and in-process use.

    Given a `tools_loop`, the tools run on it and it is left running at
    close, so servers started one after another can share tool clients.
    """

    def __init__(self, dispatcher: Dispatcher, port: int = 0, quiet: bool = True, tools_loop: LoopThread | None = None) -> None:
        self._owns_loop = tools_loop is None
        self.tools_loop = tools_loop or LoopThread()
        self.http = McpHttpServer(dispatcher, port, self.tools_loop.loop, quiet)
        # A short poll interval, so close() returns at once when servers are started one after another.
        self._thread = threading.Thread(target=self.http.serve_forever, args=(0.05,), name="mcp-http", daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.http.port}{ENDPOINT}"

    def close(self) -> None:
        self.http.shutdown()
        self.http.server_close()
        self._thread.join(timeout=5)
        if self._owns_loop:
            self.tools_loop.stop()

    def __enter__(self) -> "RunningServer":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


"""A minimal MCP client over Streamable HTTP: connect, list tools, call a tool.

`connect` speaks 2026-07-28 first: it sends `server/discover` with the
per-request metadata and headers. A server that answers it is used
statelessly from then on. A server that refuses it without one of the
2026-07-28 error codes (-32020, -32021, -32022), for example with an empty
400, a 404, or a JSON-RPC "method not found", is taken to be a handshake-era
server, and the client falls back to the 2025-11-25 `initialize` handshake,
as the 2026-07-28 Streamable HTTP page's Backward Compatibility section says.
A refusal with one of those codes comes from a 2026-07-28 server and is an
error, not a reason to fall back. `mode` can force either era.

Every JSON-RPC message is one POST. A response may come back as one JSON
object or as an SSE stream that ends with the response; both are read.
Failures raise one of three errors so the caller can tell them apart:
`McpTimeout` (no answer in time), `McpTransportError` (HTTP or connection
failure, or a body that is not the expected response), and `RpcError` (the
server answered with a JSON-RPC error).
"""

import itertools
import json
import re
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from onprem_llm_evals.chat import iter_sse_data
from onprem_llm_evals.mcp.protocol import (
    LEGACY_VERSION,
    META_CLIENT_CAPABILITIES,
    META_CLIENT_INFO,
    META_PROTOCOL_VERSION,
    META_SERVER_INFO,
    METHOD_HEADER,
    MODERN_ERRORS,
    MODERN_VERSION,
    NAME_HEADER,
    PARAM_HEADER_PREFIX,
    PROTOCOL_VERSION_HEADER,
    SESSION_HEADER,
    RpcError,
    encode_header_value,
    notification,
    request,
)

ACCEPT = "application/json, text/event-stream"
Mode = Literal["auto", "modern", "legacy"]
# RFC 9110 field-name token: what an `x-mcp-header` name may contain.
_TOKEN = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_SAFE_INTEGER = 2**53 - 1


class McpTransportError(Exception):
    pass


class McpTimeout(McpTransportError):
    pass


class _LegacyServer(Exception):
    """`server/discover` was refused in a way that means the server only speaks the handshake."""


@dataclass(frozen=True)
class ServerIdentity:
    """What the server said about itself, and how the session was opened."""

    protocol_version: str
    negotiation: str
    supported_versions: list[str] | None
    server_info: dict[str, Any]
    capabilities: dict[str, Any]
    meta: dict[str, Any]
    instructions: str | None

    def describe(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "negotiation": self.negotiation,
            "supported_versions": self.supported_versions,
            "server_info": self.server_info,
            "capabilities": self.capabilities,
            "meta": self.meta,
            "instructions": self.instructions,
        }


def header_parameters(schema: dict[str, Any]) -> list[tuple[tuple[str, ...], str]]:
    """Each `x-mcp-header` annotation as (property path, header name).

    Raises ValueError for an annotation 2026-07-28 rules out: a name that is
    not an HTTP token or repeats another (ignoring case), a type other than
    string, integer, or boolean, or a place not reachable through `properties`.
    """
    found: list[tuple[tuple[str, ...], str]] = []

    def walk(node: dict[str, Any], path: tuple[str, ...]) -> None:
        for key, child in (node.get("properties") or {}).items():
            if not isinstance(child, dict):
                continue
            if "x-mcp-header" in child:
                name = child["x-mcp-header"]
                if not isinstance(name, str) or not _TOKEN.match(name):
                    raise ValueError(f"x-mcp-header {name!r} on {'.'.join((*path, key))} is not an HTTP field name")
                if child.get("type") not in ("string", "integer", "boolean"):
                    raise ValueError(f"x-mcp-header on {'.'.join((*path, key))} needs a string, integer, or boolean")
                found.append(((*path, key), name))
            walk(child, (*path, key))

    def count(node: Any) -> int:
        if isinstance(node, dict):
            return sum(1 for key, value in node.items() if key == "x-mcp-header" and not isinstance(value, dict)) + sum(count(v) for v in node.values())
        if isinstance(node, list):
            return sum(count(v) for v in node)
        return 0

    walk(schema, ())
    if count(schema) != len(found):
        raise ValueError("an x-mcp-header annotation is not reachable from the root through properties alone")
    names = [name.lower() for _, name in found]
    if len(set(names)) != len(names):
        raise ValueError(f"x-mcp-header names repeat: {names}")
    return found


def _header_text(value: Any) -> str | None:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int) and abs(value) <= _SAFE_INTEGER:
        return str(value)
    if isinstance(value, str):
        return encode_header_value(value)
    return None


class McpClient:
    def __init__(
        self,
        url: str,
        client_info: dict[str, str],
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        mode: Mode = "auto",
    ) -> None:
        self.url = url
        self.client_info = client_info
        self.timeout = timeout
        self.mode = mode
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=5.0), transport=transport)
        self._ids = itertools.count(1)
        self._session_id: str | None = None
        self._header_params: dict[str, list[tuple[tuple[str, ...], str]]] = {}
        self.identity: ServerIdentity | None = None
        self.rejected_tools: dict[str, str] = {}

    async def __aenter__(self) -> "McpClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    @property
    def modern(self) -> bool:
        return self.identity is not None and self.identity.protocol_version == MODERN_VERSION

    async def connect(self) -> ServerIdentity:
        """Open the session: 2026-07-28 when the server speaks it, otherwise the 2025-11-25 handshake."""
        if self.mode == "legacy":
            return await self._handshake("initialize")
        try:
            return await self._discover()
        except _LegacyServer as refusal:
            if self.mode == "modern":
                raise McpTransportError(f"the server does not speak {MODERN_VERSION}: {refusal}") from None
            return await self._handshake(f"initialize, after server/discover was refused: {refusal}")

    async def _discover(self) -> ServerIdentity:
        status, reply = await self._send("server/discover", {}, modern=True)
        if reply is not None and "result" in reply:
            result = self._result("server/discover", reply)
            supported = result.get("supportedVersions")
            if not isinstance(supported, list) or MODERN_VERSION not in supported:
                raise _LegacyServer(f"it lists versions {supported}")
            meta = dict(result.get("_meta") or {})
            server_info = meta.pop(META_SERVER_INFO, {})
            self.identity = ServerIdentity(
                protocol_version=MODERN_VERSION, negotiation="server/discover", supported_versions=supported,
                server_info=server_info, capabilities=result.get("capabilities", {}), meta=meta,
                instructions=result.get("instructions"),
            )
            return self.identity
        error = reply.get("error") if reply is not None else None
        if isinstance(error, dict) and error.get("code") in MODERN_ERRORS:
            raise RpcError(error["code"], error.get("message", ""), error.get("data"))
        detail = f"JSON-RPC error {error.get('code')}" if isinstance(error, dict) else "no JSON-RPC error"
        raise _LegacyServer(f"HTTP {status} with {detail}")

    async def _handshake(self, negotiation: str) -> ServerIdentity:
        """The 2025-11-25 opening: `initialize`, then `notifications/initialized`."""
        result = await self._request("initialize", {
            "protocolVersion": LEGACY_VERSION,
            "capabilities": {},
            "clientInfo": self.client_info,
        }, initializing=True)
        version = result.get("protocolVersion")
        if version != LEGACY_VERSION:
            raise McpTransportError(
                f"the server answered protocol version {version!r}; this client's handshake speaks {LEGACY_VERSION}"
            )
        self.identity = ServerIdentity(
            protocol_version=version, negotiation=negotiation, supported_versions=None,
            server_info=result.get("serverInfo", {}), capabilities=result.get("capabilities", {}),
            meta=result.get("_meta", {}), instructions=result.get("instructions"),
        )
        await self._notify("notifications/initialized")
        return self.identity

    async def list_tools(self) -> list[dict[str, Any]]:
        """Every tool, following `nextCursor` until the server stops returning one.

        On 2026-07-28 a tool whose `x-mcp-header` annotations break the rules is
        left out, with the reason in `rejected_tools` and a warning on stderr.
        """
        if self.identity is None:
            raise McpTransportError("call connect before listing tools")
        if "tools" not in self.identity.capabilities:
            raise McpTransportError("the server does not declare the tools capability")
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            result = await self._request("tools/list", {"cursor": cursor} if cursor else {})
            tools.extend(result.get("tools", []))
            cursor = result.get("nextCursor")
            if not cursor:
                break
        if not self.modern:
            return tools
        kept = []
        for tool in tools:
            try:
                self._header_params[tool["name"]] = header_parameters(tool.get("inputSchema", {}))
            except ValueError as error:
                self.rejected_tools[tool["name"]] = str(error)
                print(f"warning: MCP tool {tool['name']} left out: {error}", file=sys.stderr)
                continue
            kept.append(tool)
        return kept

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        meta: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """The `CallToolResult`. A tool's own failure comes back in it with `isError`."""
        params: dict[str, Any] = {"name": name, "arguments": arguments}
        if meta:
            params["_meta"] = dict(meta)
        headers = {}
        for path, header in self._header_params.get(name, []) if self.modern else []:
            value: Any = arguments
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            text = _header_text(value)
            if text is not None:
                headers[PARAM_HEADER_PREFIX + header] = text
        result = await self._request("tools/call", params, timeout=timeout, extra_headers=headers)
        if not isinstance(result.get("content"), list):
            raise McpTransportError(f"tools/call {name}: the result has no content list")
        return result

    def _envelope(self, method: str, params: dict[str, Any], modern: bool, initializing: bool) -> tuple[dict[str, Any], dict[str, str]]:
        """The request's params and headers for its era."""
        headers = {"Accept": ACCEPT, "Content-Type": "application/json"}
        if modern:
            params = {**params, "_meta": {
                **params.get("_meta", {}),
                META_PROTOCOL_VERSION: MODERN_VERSION,
                META_CLIENT_INFO: self.client_info,
                META_CLIENT_CAPABILITIES: {},
            }}
            headers[PROTOCOL_VERSION_HEADER] = MODERN_VERSION
            headers[METHOD_HEADER] = method
            if method == "tools/call":
                headers[NAME_HEADER] = encode_header_value(params["name"])
        else:
            if not initializing:
                headers[PROTOCOL_VERSION_HEADER] = LEGACY_VERSION
            if self._session_id:
                headers[SESSION_HEADER] = self._session_id
        return params, headers

    async def _send(
        self, method: str, params: dict[str, Any], modern: bool, initializing: bool = False,
        timeout: float | None = None, extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any] | None]:
        """POST one request; the HTTP status and the JSON-RPC response, if the body is one."""
        request_id = next(self._ids)
        params, headers = self._envelope(method, params, modern, initializing)
        effective = timeout if timeout is not None else self.timeout
        try:
            async with self._http.stream(
                "POST", self.url, json=request(request_id, method, params),
                headers={**headers, **(extra_headers or {})}, timeout=httpx.Timeout(effective, connect=5.0),
            ) as response:
                if initializing and SESSION_HEADER in response.headers:
                    self._session_id = response.headers[SESSION_HEADER]
                return response.status_code, await self._read_reply(response, request_id, method)
        except httpx.TimeoutException as error:
            # On 2026-07-28 closing the response is the cancellation; 2025-11-25 asks for a notification.
            if not modern:
                await self._cancel(request_id, f"no answer in {effective:g} s")
            raise McpTimeout(f"{method}: no answer in {effective:g} s ({type(error).__name__})") from error
        except httpx.HTTPError as error:
            raise McpTransportError(f"{method}: {type(error).__name__}: {error}") from error

    async def _request(
        self, method: str, params: dict[str, Any], initializing: bool = False,
        timeout: float | None = None, extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        status, reply = await self._send(method, params, self.modern, initializing, timeout, extra_headers)
        if reply is None:
            raise McpTransportError(f"{method}: HTTP {status} without a JSON-RPC response")
        if "error" in reply:
            error = reply["error"] if isinstance(reply["error"], dict) else {}
            raise RpcError(error.get("code", 0), error.get("message", "no message"), error.get("data"))
        return self._result(method, reply)

    @staticmethod
    def _result(method: str, reply: dict[str, Any]) -> dict[str, Any]:
        result = reply.get("result")
        if not isinstance(result, dict):
            raise McpTransportError(f"{method}: the response has no result object")
        # Absent means complete (a 2025-11-25 server); this client asks for nothing else.
        kind = result.get("resultType", "complete")
        if kind != "complete":
            raise McpTransportError(f"{method}: unsupported resultType {kind!r}")
        return result

    async def _read_reply(self, response: httpx.Response, request_id: int, method: str) -> dict[str, Any] | None:
        """The JSON-RPC response in the body; None when an error status has no such body."""
        kind = response.headers.get("content-type", "").split(";")[0].strip()
        if kind == "text/event-stream" and response.is_success:
            async for message in _sse_messages(response):
                if message.get("id") == request_id and ("result" in message or "error" in message):
                    return message
            raise McpTransportError(f"{method}: the event stream ended without the response")
        body = await response.aread()
        reply: Any = None
        if kind == "application/json":
            try:
                reply = json.loads(body)
            except json.JSONDecodeError:
                reply = None
        if not isinstance(reply, dict) or ("result" not in reply and "error" not in reply):
            if response.is_error:
                return None
            raise McpTransportError(f"{method}: HTTP {response.status_code} with no JSON-RPC response: {body[:200]!r}")
        if response.is_error and "error" not in reply:
            raise McpTransportError(f"{method}: HTTP {response.status_code} with a result")
        if reply.get("id") not in (request_id, None):
            raise McpTransportError(f"{method}: response id {reply.get('id')!r} does not match request id {request_id}")
        return reply

    async def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        _, headers = self._envelope(method, {}, modern=False, initializing=False)
        try:
            response = await self._http.post(self.url, json=notification(method, params), headers=headers)
        except httpx.HTTPError as error:
            raise McpTransportError(f"{method}: {type(error).__name__}: {error}") from error
        if response.status_code != 202:
            raise McpTransportError(f"{method}: expected 202 Accepted, got {response.status_code}")

    async def _cancel(self, request_id: int, reason: str) -> None:
        """Tell a 2025-11-25 server the client stopped waiting, as that revision asks; best effort."""
        try:
            await self._notify("notifications/cancelled", {"requestId": request_id, "reason": reason})
        except McpTransportError:
            pass


async def _sse_messages(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    async for data in iter_sse_data(response.aiter_lines()):
        if not data.strip():
            continue  # the priming event carries an id and empty data
        message = json.loads(data)
        if isinstance(message, dict):
            yield message

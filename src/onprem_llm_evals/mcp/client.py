"""A minimal MCP client over Streamable HTTP: initialize, list tools, call a tool.

Every JSON-RPC message is one POST. A response may come back as one JSON
object or as an SSE stream that ends with the response; both are read.
Failures raise one of three errors so the caller can tell them apart:
`McpTimeout` (no answer in time), `McpTransportError` (HTTP or connection
failure, or a body that is not the expected response), and `RpcError` (the
server answered with a JSON-RPC error).
"""

import itertools
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from onprem_llm_evals.chat import iter_sse_data
from onprem_llm_evals.mcp.protocol import (
    PROTOCOL_VERSION,
    PROTOCOL_VERSION_HEADER,
    SESSION_HEADER,
    RpcError,
    notification,
    request,
)

ACCEPT = "application/json, text/event-stream"


class McpTransportError(Exception):
    pass


class McpTimeout(McpTransportError):
    pass


@dataclass(frozen=True)
class ServerIdentity:
    """What the server said about itself in its `InitializeResult`."""

    protocol_version: str
    server_info: dict[str, Any]
    capabilities: dict[str, Any]
    meta: dict[str, Any]
    instructions: str | None

    def describe(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "server_info": self.server_info,
            "capabilities": self.capabilities,
            "meta": self.meta,
            "instructions": self.instructions,
        }


class McpClient:
    def __init__(
        self,
        url: str,
        client_info: dict[str, str],
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.url = url
        self.client_info = client_info
        self.timeout = timeout
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=5.0), transport=transport)
        self._ids = itertools.count(1)
        self._session_id: str | None = None
        self.identity: ServerIdentity | None = None

    async def __aenter__(self) -> "McpClient":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def initialize(self) -> ServerIdentity:
        """The handshake: `initialize`, then the `notifications/initialized` notification."""
        result = await self._request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": self.client_info,
        }, initializing=True)
        version = result.get("protocolVersion")
        if version != PROTOCOL_VERSION:
            raise McpTransportError(
                f"the server answered protocol version {version!r}; this client speaks {PROTOCOL_VERSION}"
            )
        self.identity = ServerIdentity(
            protocol_version=version,
            server_info=result.get("serverInfo", {}),
            capabilities=result.get("capabilities", {}),
            meta=result.get("_meta", {}),
            instructions=result.get("instructions"),
        )
        await self._notify("notifications/initialized")
        return self.identity

    async def list_tools(self) -> list[dict[str, Any]]:
        """Every tool, following `nextCursor` until the server stops returning one."""
        if self.identity is None:
            raise McpTransportError("call initialize before listing tools")
        if "tools" not in self.identity.capabilities:
            raise McpTransportError("the server does not declare the tools capability")
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            result = await self._request("tools/list", {"cursor": cursor} if cursor else {})
            tools.extend(result.get("tools", []))
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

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
            params["_meta"] = meta
        result = await self._request("tools/call", params, timeout=timeout)
        if not isinstance(result.get("content"), list):
            raise McpTransportError(f"tools/call {name}: the result has no content list")
        return result

    def _headers(self, initializing: bool) -> dict[str, str]:
        headers = {"Accept": ACCEPT, "Content-Type": "application/json"}
        if not initializing:
            headers[PROTOCOL_VERSION_HEADER] = PROTOCOL_VERSION
        if self._session_id:
            headers[SESSION_HEADER] = self._session_id
        return headers

    async def _request(
        self, method: str, params: dict[str, Any], initializing: bool = False, timeout: float | None = None
    ) -> dict[str, Any]:
        request_id = next(self._ids)
        message = request(request_id, method, params)
        effective = timeout if timeout is not None else self.timeout
        try:
            async with self._http.stream(
                "POST", self.url, json=message, headers=self._headers(initializing),
                timeout=httpx.Timeout(effective, connect=5.0),
            ) as response:
                if initializing and SESSION_HEADER in response.headers:
                    self._session_id = response.headers[SESSION_HEADER]
                reply = await self._read_reply(response, request_id, method)
        except httpx.TimeoutException as error:
            await self._cancel(request_id, f"no answer in {effective:g} s")
            raise McpTimeout(f"{method}: no answer in {effective:g} s ({type(error).__name__})") from error
        except httpx.HTTPError as error:
            raise McpTransportError(f"{method}: {type(error).__name__}: {error}") from error
        if "error" in reply:
            error = reply["error"] if isinstance(reply["error"], dict) else {}
            raise RpcError(error.get("code", 0), error.get("message", "no message"), error.get("data"))
        if not isinstance(reply.get("result"), dict):
            raise McpTransportError(f"{method}: the response has no result object")
        return reply["result"]

    async def _read_reply(self, response: httpx.Response, request_id: int, method: str) -> dict[str, Any]:
        kind = response.headers.get("content-type", "").split(";")[0].strip()
        if kind == "text/event-stream" and response.is_success:
            async for message in _sse_messages(response):
                if message.get("id") == request_id and ("result" in message or "error" in message):
                    return message
            raise McpTransportError(f"{method}: the event stream ended without the response")
        body = await response.aread()
        if kind != "application/json":
            raise McpTransportError(f"{method}: HTTP {response.status_code} with content type {kind!r}: {body[:200]!r}")
        try:
            reply = json.loads(body)
        except json.JSONDecodeError as error:
            raise McpTransportError(f"{method}: HTTP {response.status_code}, body is not JSON: {error}") from error
        if not isinstance(reply, dict) or ("result" not in reply and "error" not in reply):
            raise McpTransportError(f"{method}: HTTP {response.status_code}, not a JSON-RPC response: {body[:200]!r}")
        if response.is_error and "error" not in reply:
            raise McpTransportError(f"{method}: HTTP {response.status_code}")
        if reply.get("id") not in (request_id, None):
            raise McpTransportError(f"{method}: response id {reply.get('id')!r} does not match request id {request_id}")
        return reply

    async def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        try:
            response = await self._http.post(self.url, json=notification(method, params), headers=self._headers(False))
        except httpx.HTTPError as error:
            raise McpTransportError(f"{method}: {type(error).__name__}: {error}") from error
        if response.status_code != 202:
            raise McpTransportError(f"{method}: expected 202 Accepted, got {response.status_code}")

    async def _cancel(self, request_id: int, reason: str) -> None:
        """Tell the server the client stopped waiting, as the specification asks; best effort."""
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

"""The parts of MCP this project speaks: JSON-RPC 2.0 messages, the error
codes, the per-request metadata, the request headers, and the tool types.

Two revisions, chosen per request (see `server.Dispatcher`):

- 2026-07-28, the current one (https://modelcontextprotocol.io/specification/2026-07-28):
  stateless. Every request carries its protocol version and the client's
  capabilities in `params._meta`, HTTP requests mirror the method and tool
  name into headers, `server/discover` replaces the handshake, and every
  result has a `resultType`.
- 2025-11-25, the last revision with the `initialize` handshake
  (https://modelcontextprotocol.io/specification/2025-11-25), kept for
  clients that only speak the handshake.
"""

import base64
import binascii
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from onprem_llm_evals.mcp import jsonschema

MODERN_VERSION = "2026-07-28"
LEGACY_VERSION = "2025-11-25"
# What `server/discover` and an unsupported-version error list, newest first.
SUPPORTED_VERSIONS = [MODERN_VERSION, LEGACY_VERSION]

PROTOCOL_VERSION_HEADER = "MCP-Protocol-Version"
METHOD_HEADER = "Mcp-Method"
NAME_HEADER = "Mcp-Name"
PARAM_HEADER_PREFIX = "Mcp-Param-"
SESSION_HEADER = "MCP-Session-Id"

# Per-request and per-result `_meta` keys of 2026-07-28.
META_PROTOCOL_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
META_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
META_SERVER_INFO = "io.modelcontextprotocol/serverInfo"

# The `_meta` key on `tools/call` that names the agent run making the call.
RUN_ID_META = "onprem-llm-evals/run_id"

# JSON-RPC 2.0 error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
# MCP 2026-07-28 codes; a client that receives one knows the server is modern.
HEADER_MISMATCH = -32020
MISSING_REQUIRED_CLIENT_CAPABILITY = -32021
UNSUPPORTED_PROTOCOL_VERSION = -32022
MODERN_ERRORS = {HEADER_MISMATCH, MISSING_REQUIRED_CLIENT_CAPABILITY, UNSUPPORTED_PROTOCOL_VERSION}

_BASE64_START, _BASE64_END = "=?base64?", "?="


def encode_header_value(value: str) -> str:
    """A header value as 2026-07-28 sends it: plain when it is visible ASCII or
    inner spaces and tabs, otherwise the Base64 sentinel form."""
    plain = (
        all(c in "\t " or 0x21 <= ord(c) <= 0x7E for c in value)
        and value == value.strip()
        and not (value.startswith(_BASE64_START) and value.endswith(_BASE64_END))
    )
    if plain:
        return value
    return _BASE64_START + base64.b64encode(value.encode()).decode() + _BASE64_END


def decode_header_value(value: str) -> str | None:
    """The value a header stands for; None when a Base64 sentinel does not decode."""
    if not (value.startswith(_BASE64_START) and value.endswith(_BASE64_END) and len(value) >= 11):
        return value
    try:
        return base64.b64decode(value[len(_BASE64_START):-len(_BASE64_END)], validate=True).decode()
    except (binascii.Error, UnicodeDecodeError):
        return None


class RpcError(Exception):
    """A JSON-RPC error object: raised by a handler, or received by the client."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"{message} (JSON-RPC error {code})")
        self.code = code
        self.message = message
        self.data = data

    def to_json(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            error["data"] = self.data
        return error


def is_request_id(value: Any) -> bool:
    """MCP request ids are strings or integers, never null."""
    return isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))


def request(request_id: int | str, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def notification(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        message["params"] = params
    return message


def result_response(request_id: int | str, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def error_response(request_id: int | str | None, error: RpcError) -> dict[str, Any]:
    """An error response; the id is left out when the request's id could not be read."""
    message: dict[str, Any] = {"jsonrpc": "2.0"}
    if request_id is not None:
        message["id"] = request_id
    message["error"] = error.to_json()
    return message


class ToolFailure(Exception):
    """An expected failure a tool reports to the model as is, such as a backend that is down."""


@dataclass(frozen=True)
class ToolResult:
    """A `CallToolResult`: text for the model, an optional JSON object, and the error flag."""

    text: str
    structured: dict[str, Any] | None = None
    is_error: bool = False

    def to_json(self) -> dict[str, Any]:
        result: dict[str, Any] = {"content": [{"type": "text", "text": self.text}], "isError": self.is_error}
        if self.structured is not None:
            result["structuredContent"] = self.structured
        return result


def structured_result(data: dict[str, Any]) -> ToolResult:
    """A successful result whose text block is the JSON serialization of its structured content,
    as the specification recommends for clients that read only text."""
    return ToolResult(text=json.dumps(data, ensure_ascii=False), structured=data)


def error_result(message: str) -> ToolResult:
    return ToolResult(text=message, is_error=True)


@dataclass(frozen=True)
class CallContext:
    """What a tool may read about the call besides its arguments: the request's `_meta`."""

    meta: dict[str, Any] = field(default_factory=dict)


ToolHandler = Callable[[dict[str, Any], CallContext], Awaitable[ToolResult]]


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    description: str
    input_schema: dict[str, Any]
    annotations: dict[str, Any]
    handler: ToolHandler

    def __post_init__(self) -> None:
        if self.input_schema.get("type") != "object":
            raise jsonschema.SchemaError(f"{self.name}: inputSchema must be an object schema")
        jsonschema.check_schema(self.input_schema)

    def definition(self) -> dict[str, Any]:
        """The tool as `tools/list` returns it."""
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "inputSchema": self.input_schema,
            "annotations": self.annotations,
        }

"""The parts of MCP revision 2025-11-25 this project speaks: JSON-RPC 2.0
messages, the error codes, and the tool types.

Specification: https://modelcontextprotocol.io/specification/2025-11-25
(Basic: Overview and Lifecycle; Transports: Streamable HTTP; Server: Tools;
the Schema Reference). Revision 2026-07-28 removed the `initialize` handshake;
this project implements the handshake revision.
"""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from onprem_llm_evals.mcp import jsonschema

PROTOCOL_VERSION = "2025-11-25"
PROTOCOL_VERSION_HEADER = "MCP-Protocol-Version"
SESSION_HEADER = "MCP-Session-Id"
# The `_meta` key on `tools/call` that names the agent run making the call.
RUN_ID_META = "onprem-llm-evals/run_id"

# JSON-RPC 2.0 error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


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

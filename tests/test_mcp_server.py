"""The hand-written MCP server in both eras: 2026-07-28 (stateless, per-request
metadata and headers) and 2025-11-25 (the handshake); JSON-RPC handling, tool
errors versus protocol errors, and the HTTP transport's checks."""

import asyncio
import json

import httpx
import pytest
from agent_fakes import FakeDocs, FakeHost, dispatcher

from onprem_llm_evals.mcp import jsonschema
from onprem_llm_evals.mcp.protocol import (
    LEGACY_VERSION,
    MODERN_VERSION,
    CallContext,
    Tool,
    ToolResult,
    decode_header_value,
    encode_header_value,
)
from onprem_llm_evals.mcp.server import Dispatcher, RunningServer

INIT = {"protocolVersion": LEGACY_VERSION, "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}
MODERN_META = {
    "io.modelcontextprotocol/protocolVersion": MODERN_VERSION,
    "io.modelcontextprotocol/clientInfo": {"name": "test", "version": "1"},
    "io.modelcontextprotocol/clientCapabilities": {},
}


def handle(d: Dispatcher, message, headers=None):
    return asyncio.run(d.handle(message, headers))


def modern(method, params=None, request_id=1, meta=None, **header_overrides):
    """A 2026-07-28 request and the headers a conforming client sends with it."""
    params = {**(params or {}), "_meta": MODERN_META if meta is None else meta}
    headers = {"MCP-Protocol-Version": MODERN_VERSION, "Mcp-Method": method}
    if method == "tools/call":
        headers["Mcp-Name"] = params.get("name")
    for name, value in header_overrides.items():
        name = name.replace("_", "-")
        if value is None:
            headers.pop(name, None)
        else:
            headers[name] = value
    return rpc(method, params, request_id), headers


def rpc(method, params=None, request_id=1):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


# 2025-11-25: requests with no 2026-07-28 metadata, opened by the handshake.

def test_initialize_answers_the_pinned_revision_with_the_tools_capability_and_settings(tmp_path):
    status, body = handle(dispatcher(tmp_path), rpc("initialize", {**INIT, "protocolVersion": "2024-11-05"}))
    result = body["result"]
    assert status == 200 and body["id"] == 1
    assert result["protocolVersion"] == LEGACY_VERSION, "an unsupported request gets the version the handshake reaches"
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"]["name"] == "onprem-llm-evals-tools"
    settings = result["_meta"]["onprem-llm-evals/settings"]
    assert set(settings) == {"search_docs", "host_status", "create_ticket"}
    assert settings["host_status"]["checks"]["disk"]["argv"] == ["df", "-h"]


@pytest.mark.parametrize("params", [{}, {**INIT, "clientInfo": "x"}, {"protocolVersion": 1, "capabilities": {}, "clientInfo": {"name": "a", "version": "1"}}])
def test_initialize_with_bad_params_is_invalid_params(tmp_path, params):
    status, body = handle(dispatcher(tmp_path), rpc("initialize", params))
    assert status == 200 and body["error"]["code"] == -32602 and body["id"] == 1


def test_tools_list_returns_schemas_and_marks_only_create_ticket_as_having_a_side_effect(tmp_path):
    _, body = handle(dispatcher(tmp_path), rpc("tools/list"))
    tools = {tool["name"]: tool for tool in body["result"]["tools"]}
    assert list(tools) == ["search_docs", "host_status", "create_ticket"]
    for tool in tools.values():
        assert tool["inputSchema"]["type"] == "object" and tool["inputSchema"]["additionalProperties"] is False
    assert {name: tool["annotations"]["readOnlyHint"] for name, tool in tools.items()} == {
        "search_docs": True, "host_status": True, "create_ticket": False,
    }
    assert tools["create_ticket"]["annotations"]["destructiveHint"] is False
    assert tools["search_docs"]["inputSchema"]["properties"]["corpus"]["enum"] == ["kubernetes", "react"]
    assert tools["host_status"]["inputSchema"]["properties"]["check"]["enum"] == [
        "uptime", "kernel", "memory", "disk", "gpu", "top_processes",
    ]


def test_ping_and_unknown_methods(tmp_path):
    d = dispatcher(tmp_path)
    assert handle(d, rpc("ping")) == (200, {"jsonrpc": "2.0", "id": 1, "result": {}})
    status, body = handle(d, rpc("resources/list", request_id="abc"))
    assert status == 200 and body["id"] == "abc" and body["error"]["code"] == -32601


def test_notifications_and_responses_are_accepted_without_a_body(tmp_path):
    d = dispatcher(tmp_path)
    assert handle(d, {"jsonrpc": "2.0", "method": "notifications/initialized"}) == (202, None)
    assert handle(d, {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 3}}) == (202, None)
    assert handle(d, {"jsonrpc": "2.0", "id": 9, "result": {}}) == (202, None)


@pytest.mark.parametrize("message, has_id", [
    ([], False),
    ("text", False),
    ({"id": 1, "method": "ping"}, True),
    ({"jsonrpc": "1.0", "id": 1, "method": "ping"}, True),
    ({"jsonrpc": "2.0", "id": None, "method": "ping"}, False),
    ({"jsonrpc": "2.0", "id": True, "method": "ping"}, False),
    ({"jsonrpc": "2.0", "id": 1.5, "method": "ping"}, False),
    ({"jsonrpc": "2.0", "id": 1, "method": 7}, True),
    ({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": [1]}, True),
    ({"jsonrpc": "2.0", "id": 1}, True),
])
def test_malformed_messages_are_invalid_requests(tmp_path, message, has_id):
    status, body = handle(dispatcher(tmp_path), message)
    assert status == 400 and body["error"]["code"] == -32600
    assert ("id" in body) is has_id


def test_unknown_tools_and_malformed_calls_are_protocol_errors(tmp_path):
    d = dispatcher(tmp_path)
    for params, text in [
        ({"name": "rm", "arguments": {}}, "Unknown tool: rm"),
        ({"arguments": {}}, "tools/call needs a tool name"),
        ({"name": "host_status", "arguments": ["uptime"]}, "must be objects"),
    ]:
        status, body = handle(d, rpc("tools/call", params))
        assert status == 200 and body["error"]["code"] == -32602 and text in body["error"]["message"]


def test_arguments_that_break_the_schema_are_tool_errors_the_model_can_read(tmp_path):
    host = FakeHost()
    _, body = handle(dispatcher(tmp_path, host=host), rpc("tools/call", {"name": "host_status", "arguments": {"check": "reboot"}}))
    result = body["result"]
    assert result["isError"] is True
    assert "'reboot' is not one of" in result["content"][0]["text"]
    assert host.calls == [], "nothing ran"


def test_a_tool_that_raises_becomes_an_error_result(tmp_path):
    async def broken(arguments, context):
        raise KeyError("boom")

    tool = Tool("broken", "Broken", "Always fails", {"type": "object", "additionalProperties": False}, {}, broken)
    _, body = handle(Dispatcher([tool], {"name": "t", "version": "1"}), rpc("tools/call", {"name": "broken"}))
    assert body["result"]["isError"] is True
    assert body["result"]["content"][0]["text"] == "broken failed: KeyError: 'boom'"


def test_tool_names_must_be_unique_and_schemas_fully_checked():
    async def noop(arguments, context):
        return ToolResult("ok")

    tool = Tool("t", "T", "", {"type": "object"}, {}, noop)
    with pytest.raises(ValueError):
        Dispatcher([tool, tool], {"name": "t", "version": "1"})
    with pytest.raises(jsonschema.SchemaError):
        Tool("p", "P", "", {"type": "object", "properties": {"x": {"type": "string", "pattern": "^a"}}}, {}, noop)


def test_schema_validation_reports_every_problem_with_its_path():
    schema = {
        "type": "object",
        "properties": {
            "q": {"type": "string", "minLength": 1, "maxLength": 3},
            "k": {"type": "integer", "minimum": 1, "maximum": 8},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["q"],
        "additionalProperties": False,
    }
    assert jsonschema.errors({"q": "ab", "k": 3.0, "tags": ["x"]}, schema) == []
    assert jsonschema.errors({"q": "", "k": True, "tags": [1], "extra": 1}, schema) == [
        "$.q: shorter than 1 characters",
        "$.k: expected integer, got bool True",
        "$.tags[0]: expected string, got int 1",
        "$: unexpected property 'extra'; allowed: ['k', 'q', 'tags']",
    ]
    assert jsonschema.errors({"k": 9}, schema) == ["$: missing required property 'q'", "$.k: 9 is greater than 8"]
    assert jsonschema.errors("x", schema) == ["$: expected object, got str 'x'"]


# 2026-07-28: stateless, every request carries its version, capabilities, and headers.

SERVER_INFO = {"name": "onprem-llm-evals-tools", "title": "onprem-llm-evals agent tools"}


def test_discover_lists_both_versions_with_caching_hints_and_the_server_identity(tmp_path):
    status, body = handle(dispatcher(tmp_path), *modern("server/discover"))
    result = body["result"]
    assert status == 200 and result["resultType"] == "complete"
    assert result["supportedVersions"] == [MODERN_VERSION, LEGACY_VERSION]
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert (result["ttlMs"], result["cacheScope"]) == (0, "public")
    assert result["_meta"]["io.modelcontextprotocol/serverInfo"].items() >= SERVER_INFO.items()
    assert set(result["_meta"]["onprem-llm-evals/settings"]) == {"search_docs", "host_status", "create_ticket"}


def test_modern_requests_need_no_handshake_and_every_result_is_complete_and_signed(tmp_path):
    d = dispatcher(tmp_path)
    _, listed = handle(d, *modern("tools/list"))
    result = listed["result"]
    assert [t["name"] for t in result["tools"]] == ["search_docs", "host_status", "create_ticket"]
    assert (result["resultType"], result["ttlMs"], result["cacheScope"]) == ("complete", 0, "public")
    assert result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "onprem-llm-evals-tools"
    _, called = handle(d, *modern("tools/call", {"name": "host_status", "arguments": {"check": "uptime"}}))
    assert called["result"]["resultType"] == "complete" and called["result"]["isError"] is False
    assert called["result"]["structuredContent"]["exit_code"] == 0
    assert "protocolVersion" not in called["result"]


@pytest.mark.parametrize("meta, missing", [
    ({}, "io.modelcontextprotocol/protocolVersion, io.modelcontextprotocol/clientCapabilities"),
    ({k: v for k, v in MODERN_META.items() if "Capabilities" not in k}, "io.modelcontextprotocol/clientCapabilities"),
    ({**MODERN_META, "io.modelcontextprotocol/protocolVersion": 2026}, "io.modelcontextprotocol/protocolVersion"),
])
def test_a_modern_request_without_its_required_meta_is_invalid_params_with_400(tmp_path, meta, missing):
    status, body = handle(dispatcher(tmp_path), *modern("tools/list", meta=meta))
    assert status == 400 and body["error"]["code"] == -32602 and body["id"] == 1
    assert body["error"]["message"] == f"_meta is missing or has a malformed {missing}"


@pytest.mark.parametrize("version", ["1900-01-01", LEGACY_VERSION])
def test_an_unsupported_version_in_the_meta_lists_what_the_server_supports(tmp_path, version):
    meta = {**MODERN_META, "io.modelcontextprotocol/protocolVersion": version}
    status, body = handle(dispatcher(tmp_path), *modern("tools/list", meta=meta, MCP_Protocol_Version=version))
    assert status == 400 and body["error"]["code"] == -32022
    assert body["error"]["data"] == {"supported": [MODERN_VERSION, LEGACY_VERSION], "requested": version}


@pytest.mark.parametrize("method, overrides, problem", [
    ("tools/list", {"MCP_Protocol_Version": None}, "the mcp-protocol-version header is missing"),
    ("tools/list", {"MCP_Protocol_Version": "2026-07-29"}, "mcp-protocol-version header value '2026-07-29' does not match body value '2026-07-28'"),
    ("tools/list", {"Mcp_Method": None}, "the mcp-method header is missing"),
    ("tools/list", {"Mcp_Method": "tools/call"}, "mcp-method header value 'tools/call' does not match body value 'tools/list'"),
    ("tools/call", {"Mcp_Name": None}, "the mcp-name header is missing"),
    ("tools/call", {"Mcp_Name": "search_docs"}, "mcp-name header value 'search_docs' does not match body value 'host_status'"),
    ("tools/call", {"Mcp_Name": "=?base64?!!!?="}, "mcp-name header value '=?base64?!!!?=' does not match body value 'host_status'"),
])
def test_headers_that_are_missing_or_disagree_with_the_body_are_a_header_mismatch(tmp_path, method, overrides, problem):
    host = FakeHost()
    params = {"name": "host_status", "arguments": {"check": "uptime"}} if method == "tools/call" else None
    status, body = handle(dispatcher(tmp_path, host=host), *modern(method, params, **overrides))
    assert status == 400 and body["error"]["code"] == -32020
    assert body["error"]["message"] == f"Header mismatch: {problem}"
    assert host.calls == []


def test_a_base64_tool_name_header_is_decoded_before_it_is_compared(tmp_path):
    encoded = encode_header_value(" host_status")
    assert encoded.startswith("=?base64?")
    message, headers = modern("tools/call", {"name": " host_status", "arguments": {}}, Mcp_Name=encoded)
    _, body = handle(dispatcher(tmp_path), message, headers)
    assert body["error"] == {"code": -32602, "message": "Unknown tool:  host_status"}, "past the headers, to the tool lookup"


def test_header_values_encode_as_the_specification_shows():
    for value, expected in [
        ("us-west1", "us-west1"),
        ("Hello, 世界", "=?base64?SGVsbG8sIOS4lueVjA==?="),
        (" padded ", "=?base64?IHBhZGRlZCA=?="),
        ("line1\nline2", "=?base64?bGluZTEKbGluZTI=?="),
        ("=?base64?literal?=", "=?base64?PT9iYXNlNjQ/bGl0ZXJhbD89?="),
    ]:
        assert encode_header_value(value) == expected
        assert decode_header_value(expected) == value


@pytest.mark.parametrize("method", ["ping", "initialize", "resources/list", "subscriptions/listen"])
def test_methods_outside_the_modern_tools_set_are_404_method_not_found(tmp_path, method):
    status, body = handle(dispatcher(tmp_path), *modern(method))
    assert status == 404 and body["error"]["code"] == -32601


def test_modern_tool_errors_and_protocol_errors_keep_their_split(tmp_path):
    d = dispatcher(tmp_path)
    status, unknown = handle(d, *modern("tools/call", {"name": "rm", "arguments": {}}))
    assert status == 200 and unknown["error"]["code"] == -32602
    _, bad = handle(d, *modern("tools/call", {"name": "host_status", "arguments": {"check": "reboot"}}))
    assert bad["result"]["isError"] is True and bad["result"]["resultType"] == "complete"


def test_the_era_comes_from_what_each_request_carries(tmp_path):
    d = dispatcher(tmp_path)
    assert Dispatcher.era("tools/list", {"_meta": MODERN_META}, {}) == MODERN_VERSION
    assert Dispatcher.era("tools/list", {}, {"mcp-protocol-version": MODERN_VERSION}) == MODERN_VERSION
    assert Dispatcher.era("server/discover", {}, {}) == MODERN_VERSION
    assert Dispatcher.era("tools/list", {}, {"mcp-protocol-version": LEGACY_VERSION}) == LEGACY_VERSION
    assert Dispatcher.era("tools/list", {}, {}) == LEGACY_VERSION
    status, body = handle(d, rpc("server/discover"))
    assert status == 400 and body["error"]["code"] == -32602, "discover is modern, so its metadata is required"
    # A modern request between handshake-era ones changes nothing for either.
    assert handle(d, rpc("ping"))[0] == 200
    assert handle(d, *modern("tools/list"))[1]["result"]["resultType"] == "complete"
    assert "resultType" not in handle(d, rpc("tools/list"))[1]["result"]


def test_a_handshake_era_request_with_another_version_header_is_unsupported(tmp_path):
    status, body = handle(dispatcher(tmp_path), rpc("tools/list"), {"MCP-Protocol-Version": "2025-06-18"})
    assert status == 400 and body["error"]["code"] == -32022
    assert body["error"]["data"]["requested"] == "2025-06-18"
    assert handle(dispatcher(tmp_path), rpc("tools/list"), {"MCP-Protocol-Version": LEGACY_VERSION})[0] == 200


# The HTTP transport, on a loopback port.

def post(server, body, **headers):
    base = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return httpx.post(server.url, content=content, headers={**base, **headers})


@pytest.fixture
def server(tmp_path):
    with RunningServer(dispatcher(tmp_path)) as running:
        yield running


def test_http_answers_requests_with_json_and_notifications_with_202(server):
    response = post(server, rpc("initialize", INIT))
    assert response.status_code == 200 and response.headers["content-type"] == "application/json"
    assert response.json()["result"]["protocolVersion"] == LEGACY_VERSION
    accepted = post(server, {"jsonrpc": "2.0", "method": "notifications/initialized"}, **{"MCP-Protocol-Version": LEGACY_VERSION})
    assert accepted.status_code == 202 and accepted.content == b""
    assert "mcp-session-id" not in response.headers


@pytest.mark.parametrize("body, headers, status, code", [
    (b"{not json", {}, 400, -32700),
    (b"\xff\xfe", {}, 400, -32700),
    ([rpc("ping")], {}, 400, -32600),
    (rpc("ping"), {"Content-Type": "text/plain"}, 415, -32600),
    (rpc("ping"), {"Accept": "text/html"}, 406, -32600),
    (rpc("ping"), {"Origin": "http://evil.example"}, 403, -32600),
    (rpc("ping"), {"MCP-Protocol-Version": "2025-06-18"}, 400, -32022),
    (rpc("tools/list"), {"MCP-Protocol-Version": MODERN_VERSION}, 400, -32602),
])
def test_http_refuses_what_the_transport_rules_out(server, body, headers, status, code):
    response = post(server, body, **headers)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_http_allows_local_origins_and_a_missing_version_header(server):
    assert post(server, rpc("ping"), Origin="http://localhost:6274").status_code == 200
    assert post(server, rpc("ping"), Origin="http://127.0.0.1:3000", **{"MCP-Protocol-Version": LEGACY_VERSION}).status_code == 200


def test_http_serves_a_modern_request_with_its_headers_and_maps_unknown_methods_to_404(server):
    message, headers = modern("tools/call", {"name": "host_status", "arguments": {"check": "kernel"}})
    response = post(server, message, **headers)
    assert response.status_code == 200 and response.json()["result"]["resultType"] == "complete"
    message, headers = modern("ping")
    assert post(server, message, **headers).status_code == 404
    message, headers = modern("tools/list", Mcp_Method=None)
    assert post(server, message, **headers).json()["error"]["code"] == -32020


def test_http_has_no_get_stream_and_one_endpoint(server):
    get = httpx.get(server.url, headers={"Accept": "text/event-stream"})
    assert get.status_code == 405 and get.headers["allow"] == "POST"
    assert httpx.delete(server.url).status_code == 405
    assert httpx.post(server.url.replace("/mcp", "/other"), json=rpc("ping")).status_code == 404


def test_call_context_carries_the_request_meta(tmp_path):
    seen = []

    async def record(arguments, context: CallContext):
        seen.append(context.meta)
        return ToolResult("ok")

    tool = Tool("r", "R", "", {"type": "object"}, {}, record)
    handle(Dispatcher([tool], {"name": "t", "version": "1"}), rpc("tools/call", {"name": "r", "_meta": {"a/b": 1}}))
    assert seen == [{"a/b": 1}]

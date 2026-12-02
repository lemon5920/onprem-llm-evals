"""The hand-written MCP server: JSON-RPC handling, tool errors versus protocol
errors, the HTTP transport's checks, and the client against it on loopback."""

import asyncio
import json

import httpx
import pytest
from agent_fakes import FakeDocs, FakeHost, dispatcher

from onprem_llm_evals.mcp import jsonschema
from onprem_llm_evals.mcp.client import McpClient, McpTimeout, McpTransportError
from onprem_llm_evals.mcp.protocol import (
    PROTOCOL_VERSION,
    CallContext,
    RpcError,
    Tool,
    ToolResult,
)
from onprem_llm_evals.mcp.server import Dispatcher, RunningServer

INIT = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}


def handle(d: Dispatcher, message):
    return asyncio.run(d.handle(message))


def rpc(method, params=None, request_id=1):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def test_initialize_answers_the_pinned_revision_with_the_tools_capability_and_settings(tmp_path):
    status, body = handle(dispatcher(tmp_path), rpc("initialize", {**INIT, "protocolVersion": "2024-11-05"}))
    result = body["result"]
    assert status == 200 and body["id"] == 1
    assert result["protocolVersion"] == PROTOCOL_VERSION, "an unsupported request gets the version the server speaks"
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
    assert response.json()["result"]["protocolVersion"] == PROTOCOL_VERSION
    accepted = post(server, {"jsonrpc": "2.0", "method": "notifications/initialized"}, **{"MCP-Protocol-Version": PROTOCOL_VERSION})
    assert accepted.status_code == 202 and accepted.content == b""
    assert "mcp-session-id" not in response.headers


@pytest.mark.parametrize("body, headers, status, code", [
    (b"{not json", {}, 400, -32700),
    (b"\xff\xfe", {}, 400, -32700),
    ([rpc("ping")], {}, 400, -32600),
    (rpc("ping"), {"Content-Type": "text/plain"}, 415, -32600),
    (rpc("ping"), {"Accept": "text/html"}, 406, -32600),
    (rpc("ping"), {"Origin": "http://evil.example"}, 403, -32600),
    (rpc("ping"), {"MCP-Protocol-Version": "2026-07-28"}, 400, -32600),
])
def test_http_refuses_what_the_transport_rules_out(server, body, headers, status, code):
    response = post(server, body, **headers)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_http_allows_local_origins_and_a_missing_version_header(server):
    assert post(server, rpc("ping"), Origin="http://localhost:6274").status_code == 200
    assert post(server, rpc("ping"), Origin="http://127.0.0.1:3000", **{"MCP-Protocol-Version": PROTOCOL_VERSION}).status_code == 200


def test_http_has_no_get_stream_and_one_endpoint(server):
    get = httpx.get(server.url, headers={"Accept": "text/event-stream"})
    assert get.status_code == 405 and get.headers["allow"] == "POST"
    assert httpx.delete(server.url).status_code == 405
    assert httpx.post(server.url.replace("/mcp", "/other"), json=rpc("ping")).status_code == 404


# The client against the real server on loopback.

def test_client_and_server_end_to_end_over_loopback(tmp_path):
    docs, host = FakeDocs(), FakeHost()

    async def scenario(url):
        async with McpClient(url, {"name": "test", "version": "1"}) as client:
            identity = await client.initialize()
            listed = await client.list_tools()
            search = await client.call_tool("search_docs", {"query": "What is a Pod?", "corpus": "kubernetes", "k": 2})
            ticket = await client.call_tool(
                "create_ticket", {"title": "Disk full", "body": "/ is at 99%", "severity": "high"},
                meta={"onprem-llm-evals/run_id": "run-1"},
            )
            bad = await client.call_tool("host_status", {"check": "shutdown"})
            with pytest.raises(RpcError) as unknown:
                await client.call_tool("nope", {})
            return identity, listed, search, ticket, bad, unknown.value

    with RunningServer(dispatcher(tmp_path, docs, host)) as running:
        identity, listed, search, ticket, bad, unknown = asyncio.run(scenario(running.url))
    assert identity.protocol_version == PROTOCOL_VERSION
    assert identity.server_info["name"] == "onprem-llm-evals-tools"
    assert [tool["name"] for tool in listed] == ["search_docs", "host_status", "create_ticket"]
    assert docs.queries == [("What is a Pod?", "kubernetes", 2)]
    passages = search["structuredContent"]["passages"]
    assert [(p["rank"], p["doc_id"], p["start"], p["end"]) for p in passages] == [
        (1, "kubernetes/doc1.md", 100, 150), (2, "kubernetes/doc2.md", 200, 250),
    ]
    assert json.loads(search["content"][0]["text"]) == search["structuredContent"]
    assert ticket["structuredContent"]["id"] == "TKT-0001"
    stored = [json.loads(line) for line in (tmp_path / "tickets.jsonl").read_text().splitlines()]
    assert [(t["id"], t["severity"], t["run_id"]) for t in stored] == [("TKT-0001", "high", "run-1")]
    assert bad["isError"] is True and host.calls == []
    assert unknown.code == -32602


def test_client_times_out_and_tells_the_server_it_stopped_waiting(tmp_path):
    started = []

    async def slow(arguments, context):
        started.append(True)
        await asyncio.sleep(2)
        return ToolResult("late")

    tool = Tool("slow", "Slow", "", {"type": "object", "additionalProperties": False}, {}, slow)
    seen = []
    d = Dispatcher([tool], {"name": "t", "version": "1"})
    original = d.handle

    async def watching(message):
        seen.append(message.get("method") if isinstance(message, dict) else None)
        return await original(message)

    d.handle = watching

    async def scenario(url):
        async with McpClient(url, {"name": "test", "version": "1"}) as client:
            await client.initialize()
            with pytest.raises(McpTimeout):
                await client.call_tool("slow", {}, timeout=0.2)

    with RunningServer(d) as running:
        asyncio.run(scenario(running.url))
    assert started and seen[-1] == "notifications/cancelled"


def test_client_reports_an_unreachable_server_and_a_wrong_version():
    async def unreachable():
        async with McpClient("http://127.0.0.1:9/mcp", {"name": "t", "version": "1"}, timeout=2) as client:
            await client.initialize()

    with pytest.raises(McpTransportError):
        asyncio.run(unreachable())

    def old_server(request):
        message = json.loads(request.content)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": {
            "protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "old", "version": "1"},
        }})

    async def wrong_version():
        async with McpClient("http://mcp.test/mcp", {"name": "t", "version": "1"}, transport=httpx.MockTransport(old_server)) as client:
            await client.initialize()

    with pytest.raises(McpTransportError, match="2025-03-26"):
        asyncio.run(wrong_version())


def test_client_reads_a_response_sent_as_an_event_stream():
    def streaming(request):
        message = json.loads(request.content)
        if "id" not in message:
            return httpx.Response(202)
        if message["method"] == "initialize":
            result = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}}, "serverInfo": {"name": "s", "version": "1"}}
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": result},
                                  headers={"MCP-Session-Id": "abc"})
        assert request.headers["MCP-Session-Id"] == "abc"
        events = (
            "id: 1\ndata:\n\n"
            'data: {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}}\n\n'
            f'data: {json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": {"content": [{"type": "text", "text": "hi"}]}})}\n\n'
        )
        return httpx.Response(200, content=events.encode(), headers={"Content-Type": "text/event-stream"})

    async def scenario():
        async with McpClient("http://mcp.test/mcp", {"name": "t", "version": "1"}, transport=httpx.MockTransport(streaming)) as client:
            await client.initialize()
            return await client.call_tool("any", {})

    assert asyncio.run(scenario())["content"] == [{"type": "text", "text": "hi"}]


def test_call_context_carries_the_request_meta(tmp_path):
    seen = []

    async def record(arguments, context: CallContext):
        seen.append(context.meta)
        return ToolResult("ok")

    tool = Tool("r", "R", "", {"type": "object"}, {}, record)
    handle(Dispatcher([tool], {"name": "t", "version": "1"}), rpc("tools/call", {"name": "r", "_meta": {"a/b": 1}}))
    assert seen == [{"a/b": 1}]

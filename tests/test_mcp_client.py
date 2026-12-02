"""The MCP client: 2026-07-28 first, the 2025-11-25 handshake when the server
refuses `server/discover` the way a handshake-era server does, `x-mcp-header`,
and the real server on loopback in both eras."""

import asyncio
import json

import httpx
import pytest
from agent_fakes import FakeDocs, FakeHost, dispatcher

from onprem_llm_evals.mcp.client import McpClient, McpTimeout, McpTransportError, header_parameters
from onprem_llm_evals.mcp.protocol import LEGACY_VERSION, MODERN_VERSION, RpcError, Tool, ToolResult
from onprem_llm_evals.mcp.server import Dispatcher, RunningServer

INFO = {"name": "test", "version": "1"}


def run(coroutine):
    return asyncio.run(coroutine)


class Recorder(httpx.AsyncBaseTransport):
    """Hands each request to `answer(message, headers)` and keeps both."""

    def __init__(self, answer):
        self.answer = answer
        self.seen: list[tuple[dict, httpx.Headers]] = []

    async def handle_async_request(self, request):
        message = json.loads(await request.aread())
        self.seen.append((message, request.headers))
        answer = self.answer(message, request.headers)
        if asyncio.iscoroutine(answer):
            answer = await answer
        return answer


def to_dispatcher(d: Dispatcher):
    async def answer(message, headers):
        status, body = await d.handle(message, dict(headers))
        return httpx.Response(status, json=body) if body is not None else httpx.Response(status)
    return answer


def legacy_server(refusal):
    """A 2025-11-25-only server: `refusal` answers a 2026-07-28 request; the rest goes to a dispatcher."""
    d = dispatcher_for_legacy()

    async def answer(message, headers):
        if Dispatcher.era(message.get("method", ""), message.get("params", {}), headers) == MODERN_VERSION:
            return refusal(message)
        return await to_dispatcher(d)(message, headers)
    return answer


def dispatcher_for_legacy():
    async def echo(arguments, context):
        return ToolResult("ok")
    return Dispatcher([Tool("echo", "Echo", "", {"type": "object"}, {}, echo)], {"name": "old", "version": "1"})


def test_auto_mode_uses_2026_07_28_with_its_metadata_and_headers(tmp_path):
    recorder = Recorder(to_dispatcher(dispatcher(tmp_path)))

    async def scenario():
        async with McpClient("http://mcp.test/mcp", INFO, transport=recorder) as client:
            identity = await client.connect()
            await client.list_tools()
            await client.call_tool("host_status", {"check": "uptime"}, meta={"onprem-llm-evals/run_id": "r"})
            return identity

    identity = run(scenario())
    assert (identity.protocol_version, identity.negotiation) == (MODERN_VERSION, "server/discover")
    assert identity.supported_versions == [MODERN_VERSION, LEGACY_VERSION]
    assert identity.server_info["name"] == "onprem-llm-evals-tools"
    assert "io.modelcontextprotocol/serverInfo" not in identity.meta and "onprem-llm-evals/settings" in identity.meta
    assert [m["method"] for m, _ in recorder.seen] == ["server/discover", "tools/list", "tools/call"]
    for message, headers in recorder.seen:
        meta = message["params"]["_meta"]
        assert meta["io.modelcontextprotocol/protocolVersion"] == MODERN_VERSION
        assert meta["io.modelcontextprotocol/clientCapabilities"] == {}
        assert meta["io.modelcontextprotocol/clientInfo"] == INFO
        assert headers["mcp-protocol-version"] == MODERN_VERSION and headers["mcp-method"] == message["method"]
        assert "mcp-session-id" not in headers
    call, call_headers = recorder.seen[2]
    assert call_headers["mcp-name"] == "host_status"
    assert call["params"]["_meta"]["onprem-llm-evals/run_id"] == "r"


@pytest.mark.parametrize("refusal, detail", [
    (lambda m: httpx.Response(400), "HTTP 400 with no JSON-RPC error"),
    (lambda m: httpx.Response(404, text="not found"), "HTTP 404 with no JSON-RPC error"),
    (lambda m: httpx.Response(405), "HTTP 405 with no JSON-RPC error"),
    (lambda m: httpx.Response(400, json={"jsonrpc": "2.0", "id": m["id"], "error": {"code": -32600, "message": "bad header"}}),
     "HTTP 400 with JSON-RPC error -32600"),
    (lambda m: httpx.Response(200, json={"jsonrpc": "2.0", "id": m["id"], "error": {"code": -32601, "message": "Method not found"}}),
     "HTTP 200 with JSON-RPC error -32601"),
    (lambda m: httpx.Response(200, json={"jsonrpc": "2.0", "id": m["id"], "result": {"supportedVersions": ["2025-11-25"]}}),
     "it lists versions ['2025-11-25']"),
])
def test_auto_mode_falls_back_to_the_handshake_when_discover_is_refused_like_a_legacy_server(refusal, detail):
    recorder = Recorder(legacy_server(refusal))

    async def scenario():
        async with McpClient("http://mcp.test/mcp", INFO, transport=recorder) as client:
            identity = await client.connect()
            tools = await client.list_tools()
            result = await client.call_tool("echo", {})
            return identity, tools, result

    identity, tools, result = run(scenario())
    assert identity.protocol_version == LEGACY_VERSION and identity.supported_versions is None
    assert identity.negotiation == f"initialize, after server/discover was refused: {detail}"
    assert [t["name"] for t in tools] == ["echo"] and result["content"][0]["text"] == "ok"
    methods = [m["method"] for m, _ in recorder.seen]
    assert methods == ["server/discover", "initialize", "notifications/initialized", "tools/list", "tools/call"]
    for message, headers in recorder.seen[1:]:
        assert "_meta" not in message.get("params", {}) and "mcp-method" not in headers
    assert "mcp-protocol-version" not in recorder.seen[1][1], "initialize carries no version header"
    assert all(h["mcp-protocol-version"] == LEGACY_VERSION for _, h in recorder.seen[2:])


@pytest.mark.parametrize("code", [-32020, -32021, -32022])
def test_a_modern_error_to_discover_means_a_modern_server_so_there_is_no_fallback(code):
    def refuse(message, headers):
        return httpx.Response(400, json={"jsonrpc": "2.0", "id": message["id"], "error": {
            "code": code, "message": "modern refusal", "data": {"supported": ["2027-01-01"], "requested": MODERN_VERSION}}})

    recorder = Recorder(refuse)

    async def scenario():
        async with McpClient("http://mcp.test/mcp", INFO, transport=recorder) as client:
            await client.connect()

    with pytest.raises(RpcError) as raised:
        run(scenario())
    assert raised.value.code == code
    assert [m["method"] for m, _ in recorder.seen] == ["server/discover"]


def test_forced_modes(tmp_path):
    async def connect(mode, answer):
        async with McpClient("http://mcp.test/mcp", INFO, transport=Recorder(answer), mode=mode) as client:
            return await client.connect()

    with pytest.raises(McpTransportError, match="does not speak 2026-07-28: HTTP 400"):
        run(connect("modern", legacy_server(lambda m: httpx.Response(400))))
    legacy = run(connect("legacy", to_dispatcher(dispatcher(tmp_path))))
    assert (legacy.protocol_version, legacy.negotiation) == (LEGACY_VERSION, "initialize")


def test_a_result_type_other_than_complete_is_refused(tmp_path):
    def answer(message, headers):
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": {"resultType": "input_required"}})

    async def scenario():
        async with McpClient("http://mcp.test/mcp", INFO, transport=Recorder(answer)) as client:
            await client.connect()

    with pytest.raises(McpTransportError, match="unsupported resultType 'input_required'"):
        run(scenario())


def test_x_mcp_header_parameters_are_mirrored_and_bad_annotations_drop_the_tool():
    good = {"type": "object", "properties": {
        "region": {"type": "string", "x-mcp-header": "Region"},
        "options": {"type": "object", "properties": {"dry": {"type": "boolean", "x-mcp-header": "Dry"}}},
        "count": {"type": "integer", "x-mcp-header": "Count"},
        "query": {"type": "string"},
    }}
    bad = {"type": "object", "properties": {"ratio": {"type": "number", "x-mcp-header": "Ratio"}}}
    tools = [
        {"name": "sql", "inputSchema": good},
        {"name": "bad", "inputSchema": bad},
    ]

    def answer(message, headers):
        method = message["method"]
        if method == "server/discover":
            result = {"supportedVersions": [MODERN_VERSION], "capabilities": {"tools": {}}}
        elif method == "tools/list":
            result = {"tools": tools, "ttlMs": 0, "cacheScope": "public"}
        else:
            result = {"content": [{"type": "text", "text": "ok"}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": {"resultType": "complete", **result}})

    recorder = Recorder(answer)

    async def scenario():
        async with McpClient("http://mcp.test/mcp", INFO, transport=recorder) as client:
            await client.connect()
            listed = await client.list_tools()
            await client.call_tool("sql", {"region": "Hello, 世界", "options": {"dry": True}, "query": "x"})
            return listed, client.rejected_tools

    listed, rejected = run(scenario())
    assert [t["name"] for t in listed] == ["sql"]
    assert rejected == {"bad": "x-mcp-header on ratio needs a string, integer, or boolean"}
    _, headers = recorder.seen[-1]
    assert headers["mcp-param-region"] == "=?base64?SGVsbG8sIOS4lueVjA==?="
    assert headers["mcp-param-dry"] == "true"
    assert "mcp-param-count" not in headers, "a parameter not in the arguments has no header"


@pytest.mark.parametrize("schema, problem", [
    ({"properties": {"a": {"type": "string", "x-mcp-header": "bad name"}}}, "is not an HTTP field name"),
    ({"properties": {"a": {"type": "string", "x-mcp-header": "A"}, "b": {"type": "string", "x-mcp-header": "a"}}}, "repeat"),
    ({"properties": {"a": {"type": "array", "items": {"type": "string", "x-mcp-header": "A"}}}}, "not reachable"),
    ({"oneOf": [{"properties": {"a": {"type": "string", "x-mcp-header": "A"}}}]}, "not reachable"),
])
def test_x_mcp_header_annotations_the_specification_rules_out(schema, problem):
    with pytest.raises(ValueError, match=problem):
        header_parameters(schema)


# The client against the real server on loopback.

@pytest.mark.parametrize("mode, version", [("auto", MODERN_VERSION), ("legacy", LEGACY_VERSION)])
def test_client_and_server_end_to_end_over_loopback(tmp_path, mode, version):
    docs, host = FakeDocs(), FakeHost()

    async def scenario(url):
        async with McpClient(url, INFO, mode=mode) as client:
            identity = await client.connect()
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
        identity, listed, search, ticket, bad, unknown = run(scenario(running.url))
    assert identity.protocol_version == version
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
    assert ("resultType" in search) is (version == MODERN_VERSION)


@pytest.mark.parametrize("mode, cancelled", [("auto", False), ("legacy", True)])
def test_a_timeout_closes_the_request_and_only_the_handshake_era_sends_cancelled(tmp_path, mode, cancelled):
    async def slow(arguments, context):
        await asyncio.sleep(2)
        return ToolResult("late")

    tool = Tool("slow", "Slow", "", {"type": "object", "additionalProperties": False}, {}, slow)
    seen = []
    d = Dispatcher([tool], {"name": "t", "version": "1"})
    original = d.handle

    async def watching(message, headers=None):
        seen.append(message.get("method") if isinstance(message, dict) else None)
        return await original(message, headers)

    d.handle = watching

    async def scenario(url):
        async with McpClient(url, INFO, mode=mode) as client:
            await client.connect()
            with pytest.raises(McpTimeout):
                await client.call_tool("slow", {}, timeout=0.2)

    with RunningServer(d) as running:
        run(scenario(running.url))
    assert ("notifications/cancelled" in seen) is cancelled


def test_client_reports_an_unreachable_server_and_a_wrong_handshake_version():
    async def unreachable():
        async with McpClient("http://127.0.0.1:9/mcp", INFO, timeout=2) as client:
            await client.connect()

    with pytest.raises(McpTransportError):
        run(unreachable())

    def old_server(message, headers):
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": {
            "protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "old", "version": "1"},
        }})

    async def wrong_version():
        async with McpClient("http://mcp.test/mcp", INFO, transport=Recorder(old_server)) as client:
            await client.connect()

    with pytest.raises(McpTransportError, match="2025-03-26"):
        run(wrong_version())


def test_client_reads_a_response_sent_as_an_event_stream():
    def streaming(message, headers):
        if "id" not in message:
            return httpx.Response(202)
        if message["method"] == "initialize":
            result = {"protocolVersion": LEGACY_VERSION, "capabilities": {"tools": {}}, "serverInfo": {"name": "s", "version": "1"}}
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": result},
                                  headers={"MCP-Session-Id": "abc"})
        assert headers["MCP-Session-Id"] == "abc"
        events = (
            "id: 1\ndata:\n\n"
            'data: {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}}\n\n'
            f'data: {json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": {"content": [{"type": "text", "text": "hi"}]}})}\n\n'
        )
        return httpx.Response(200, content=events.encode(), headers={"Content-Type": "text/event-stream"})

    async def scenario():
        async with McpClient("http://mcp.test/mcp", INFO, transport=Recorder(streaming), mode="legacy") as client:
            await client.connect()
            return await client.call_tool("any", {})

    assert run(scenario())["content"] == [{"type": "text", "text": "hi"}]

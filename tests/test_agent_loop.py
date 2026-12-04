"""`agent run` against a scripted chat endpoint and the tools behind a dispatcher:
what it prints, what it sends back to the model, and what the run records."""

import asyncio
import json

import httpx
import pytest
from agent_fakes import LLM_URL, MCP_URL, MODEL, FakeChat, FakeDocs, FakeHost, Routes, agent_run, completion, dispatcher, tool_call

from onprem_llm_evals import runs
from onprem_llm_evals.agent import cli, gate, loop, tools
from onprem_llm_evals.mcp.client import McpClient
from onprem_llm_evals.trace import Tracer


def test_a_direct_answer_takes_one_step_and_records_the_settings(tmp_path, capsys):
    code, record, trace, chat, routes = agent_run(tmp_path, [completion("The disk is fine.")])
    out = capsys.readouterr().out
    assert code == 0
    assert "step 1: answer (prompt 100 tokens, completion 10, finish_reason=stop)" in out
    assert "Answer:\nThe disk is fine." in out
    assert "stop: answer after 1 step(s); tool calls 0, errors 0" in out

    (sent,) = chat.requests
    assert sent["temperature"] == 0.0 and sent["stream"] is False and sent["tool_choice"] == "auto"
    assert [t["function"]["name"] for t in sent["tools"]] == ["search_docs", "host_status", "create_ticket"]
    assert sent["tools"][1]["function"]["parameters"]["properties"]["check"]["enum"][0] == "uptime"
    assert [m["role"] for m in sent["messages"]] == ["system", "user"]
    assert [m["method"] for m in routes.mcp_messages] == ["server/discover", "tools/list"]

    assert record["command"] == "agent run"
    mcp = record["environment"]["mcp_server"]
    assert (mcp["protocol_version"], mcp["negotiation"]) == ("2026-07-28", "server/discover")
    assert mcp["supported_versions"] == ["2026-07-28", "2025-11-25"]
    assert mcp["server_info"]["name"] == "onprem-llm-evals-tools"
    assert "onprem-llm-evals/settings" in mcp["meta"]
    workload = record["workload"]
    assert workload["task"] == "Is the disk full?"
    # tool_choice is the native format's field, so it is recorded with the format, not the request.
    assert workload["request"] == {"model": MODEL, "max_tokens": loop.DEFAULT_MAX_TOKENS, "temperature": 0.0, "stream": False}
    assert workload["tools"]["format"]["tool_choice"] == "auto"
    assert workload["tools"]["sha256"] == loop.tools_sha256(workload["tools"]["definitions"])
    assert workload["tools"]["format"]["name"] == "native"
    assert (workload["max_steps"], workload["gate"]) == (8, {"name": "allow_all"})
    results = record["results"]
    assert (results["stop_reason"], results["steps_taken"], results["answer"]) == ("answer", 1, "The disk is fine.")
    assert results["tokens"] == {"prompt": 100, "completion": 10}
    assert [m["role"] for m in results["messages"]] == ["system", "user", "assistant"]
    assert results["requests"][0]["prompt_tokens"] == 100


def test_one_tool_call_runs_through_mcp_and_its_result_goes_back_as_a_tool_message(tmp_path, capsys):
    docs = FakeDocs()
    script = [
        completion(None, [tool_call("search_docs", {"query": "pod", "k": 1}, "c1")]),
        completion("A Pod is passage 1 [kubernetes/doc1.md]."),
    ]
    code, record, trace, chat, _ = agent_run(tmp_path, script, docs=docs)
    out = capsys.readouterr().out
    assert code == 0 and docs.queries == [("pod", None, 1)]
    assert '  -> search_docs {"query": "pod", "k": 1}' in out
    assert "     <- " in out and "A Pod is passage 1." in out

    second = chat.requests[1]["messages"]
    assert second[2] == {"role": "assistant", "content": "", "tool_calls": [tool_call("search_docs", {"query": "pod", "k": 1}, "c1")]}
    assert second[3]["role"] == "tool" and second[3]["tool_call_id"] == "c1"
    assert json.loads(second[3]["content"])["passages"][0]["doc_id"] == "kubernetes/doc1.md"

    (step1, step2) = record["results"]["steps"]
    (entry,) = step1["tool_calls"]
    assert (entry["name"], entry["outcome"], entry["result_chars"]) == ("search_docs", "ok", len(second[3]["content"]))
    assert entry["duration_ms"] > 0
    assert step2["tool_calls"] == [] and step2["content"].startswith("A Pod")
    assert record["results"]["tokens"] == {"prompt": 200, "completion": 20}


def test_several_calls_in_one_turn_run_in_order_and_the_ticket_names_the_run(tmp_path, capsys):
    host = FakeHost()
    script = [
        completion("Checking.", [
            tool_call("host_status", {"check": "disk"}, "a"),
            tool_call("create_ticket", {"title": "Disk check", "body": "ran df", "severity": "low"}, "b"),
        ]),
        completion("Opened TKT-0001."),
    ]
    code, record, _, chat, routes = agent_run(tmp_path, script, host=host)
    assert code == 0 and host.calls[0][0] == ("df", "-h")
    calls = [m for m in routes.mcp_messages if m.get("method") == "tools/call"]
    assert [c["params"]["name"] for c in calls] == ["host_status", "create_ticket"]
    assert all(c["params"]["_meta"]["onprem-llm-evals/run_id"] == record["run_id"] for c in calls)
    (ticket,) = [json.loads(line) for line in (tmp_path / "tickets.jsonl").read_text().splitlines()]
    assert ticket["run_id"] == record["run_id"]
    roles = [(m["role"], m.get("tool_call_id")) for m in chat.requests[1]["messages"]]
    assert roles[2:] == [("assistant", None), ("tool", "a"), ("tool", "b")]


def test_bad_arguments_and_unknown_tools_go_back_to_the_model_as_errors_and_are_counted(tmp_path, capsys):
    host = FakeHost()
    script = [
        completion(None, [
            tool_call("search_docs", '{"query": ', "j"),
            tool_call("host_status", {"check": "reboot"}, "s"),
            tool_call("host_status", '["disk"]', "l"),
            tool_call("delete_everything", {}, "u"),
        ]),
        completion("I could not check."),
    ]
    code, record, trace, chat, routes = agent_run(tmp_path, script, host=host)
    out = capsys.readouterr().out
    assert code == 0 and host.calls == []
    replies = {m["tool_call_id"]: m["content"] for m in chat.requests[1]["messages"] if m["role"] == "tool"}
    assert replies["j"].startswith("Error: the arguments are not valid JSON")
    assert replies["s"].startswith("Error: invalid arguments for host_status: arguments.check: 'reboot' is not one of")
    assert replies["l"] == "Error: the arguments must be a JSON object, not list."
    assert replies["u"].startswith("Error: there is no tool named 'delete_everything'")
    assert [m["method"] for m in routes.mcp_messages].count("tools/call") == 0, "nothing invalid reached the server"
    assert record["results"]["errors"] == {
        "malformed_call": 0, "invalid_json": 1, "invalid_arguments": 2, "unknown_tool": 1,
        "policy_denied": 0, "own_turn_required": 0, "approval_rejected": 0, "approval_missing": 0, "tool_error": 0, "timeout": 0, "protocol_error": 0, "transport_error": 0,
    }
    assert "     <- invalid_json: Error: the arguments are not valid JSON" in out
    spans = [s for s in trace if s["name"] == "agent.tool_call"]
    assert [s["attributes"]["tool.outcome"] for s in spans] == ["invalid_json", "invalid_arguments", "invalid_arguments", "unknown_tool"]
    assert all(s["status"] == "error" and s["attributes"]["tool.is_error"] for s in spans)
    # Calls stopped before the gate were neither checked nor sent.
    assert all("gate.outcome" not in s["attributes"] and s["attributes"]["tool.executed"] is False for s in spans)
    assert all(c["gate"] is None and c["executed"] is False for c in record["results"]["steps"][0]["tool_calls"])
    assert sum(record["results"]["gate_outcomes"].values()) == 0


def test_tool_errors_timeouts_and_refusals_are_results_the_model_sees(tmp_path):
    host = FakeHost({"uptime": FileNotFoundError("uptime")})
    script = [
        completion(None, [
            tool_call("search_docs", {"query": "x"}, "e"),
            tool_call("host_status", {"check": "uptime"}, "m"),
            tool_call("host_status", {"check": "disk"}, "t"),
        ]),
        completion("Nothing worked."),
    ]
    timeouts = {"host_status": lambda request: httpx.ReadTimeout("slow", request=request)}

    code, record, _, chat, _ = agent_run(tmp_path, script, docs=FakeDocs(failure="index down"), host=host)
    replies = {m["tool_call_id"]: m["content"] for m in chat.requests[1]["messages"] if m["role"] == "tool"}
    assert replies["e"] == "Error: search_docs: index down"
    assert replies["m"] == "Error: check 'uptime': uptime is not installed on this host"
    assert record["results"]["errors"]["tool_error"] == 2

    code, record, _, chat, _ = agent_run(tmp_path / "t", script, raise_for=timeouts, docs=FakeDocs())
    replies = {m["tool_call_id"]: m["content"] for m in chat.requests[1]["messages"] if m["role"] == "tool"}
    assert replies["t"] == f"Error: host_status did not answer within {loop.DEFAULT_TOOL_TIMEOUT_S:g} s."
    assert record["results"]["errors"]["timeout"] == 2 and code == 0


def test_the_step_limit_stops_the_loop_and_leaves_the_last_calls_unrun(tmp_path, capsys):
    host = FakeHost()
    script = [completion(None, [tool_call("host_status", {"check": "uptime"}, f"c{i}")]) for i in range(3)]
    code, record, trace, chat, _ = agent_run(tmp_path, script, "--max-steps", "3", host=host)
    out = capsys.readouterr().out
    assert code == 1 and len(chat.requests) == 3 and len(host.calls) == 2
    assert "stop: step limit of 3 reached with 1 tool call(s) not run" in out
    # The printed steps name the calls that were not run, as they name the ones that were.
    assert 'step 3: 1 tool call(s)' in out and '  -> host_status {"check": "uptime"} (not run)' in out
    assert "stop: step_limit after 3 step(s); tool calls 2, errors 0" in out
    results = record["results"]
    assert (results["stop_reason"], results["answer"]) == ("step_limit", None)
    assert results["steps"][-1]["tool_calls"] == [{"id": "c2", "name": "host_status", "arguments": '{"check": "uptime"}', "outcome": "not_run"}]
    assert record["workload"]["max_steps"] == 3


def test_a_failed_model_call_stops_the_run(tmp_path, capsys):
    code, record, _, _, _ = agent_run(tmp_path, [500])
    assert code == 1 and record["results"]["stop_reason"] == "model_error"
    assert "step 1: model call failed: EndpointError" in capsys.readouterr().out


def test_every_model_and_tool_call_is_a_span_in_one_trace(tmp_path):
    script = [completion(None, [tool_call("host_status", {"check": "kernel"}, "k")]), completion("Linux.")]
    _, record, trace, _, _ = agent_run(tmp_path, script)
    assert len({span["trace_id"] for span in trace}) == 1
    (root,) = [span for span in trace if span["parent_id"] is None]
    assert root["name"] == "agent.run" and root["attributes"]["agent.stop_reason"] == "answer"
    children = [span["name"] for span in trace if span["parent_id"] == root["span_id"]]
    assert children == ["mcp.connect", "mcp.tools_list", "chat.completions", "agent.tool_call", "chat.completions"]
    models = [span for span in trace if span["name"] == "chat.completions"]
    assert [m["attributes"]["agent.step"] for m in models] == [1, 2]
    assert models[0]["attributes"]["gen_ai.usage.input_tokens"] == 100
    (tool,) = [span for span in trace if span["name"] == "agent.tool_call"]
    assert tool["attributes"] | {"tool.result_chars": 0} == {
        "agent.step": 1, "tool.name": "host_status", "tool.call_id": "k", "tool.arguments": '{"check": "kernel"}',
        "gate.outcome": "allow_all", "tool.outcome": "ok", "tool.is_error": False, "tool.executed": True,
        "tool.result_chars": 0,
    }
    (sending,) = [span for span in trace if span["parent_id"] == tool["span_id"]]
    assert sending["name"] == "mcp.tools_call" and sending["attributes"] == {"tool.name": "host_status", "tool.outcome": "ok"}
    assert tool["attributes"]["tool.result_chars"] > 0 and tool["end_ns"] > tool["start_ns"]
    assert record["results"]["steps"][0]["tool_calls"][0]["span_id"] == tool["span_id"]


def test_runs_diff_of_two_agent_runs_shows_settings_only(tmp_path):
    _, first, _, _, _ = agent_run(tmp_path / "a", [completion("yes")])
    _, second, _, _, _ = agent_run(tmp_path / "b", [completion(None, [tool_call("host_status", {"check": "disk"}, "d")]), completion("no")])
    _, third, _, _, _ = agent_run(tmp_path / "c", [completion("yes")], "--max-steps", "4", task="Other task")
    for record in (first, second, third):  # each test run has its own ticket file
        record["environment"]["mcp_server"]["meta"]["onprem-llm-evals/settings"]["create_ticket"]["path"] = "tickets.jsonl"
    assert runs.differences(first, second) == []
    assert [path for path, _, _ in runs.differences(first, third)] == ["workload.max_steps", "workload.task"]


def test_a_server_that_only_speaks_the_handshake_is_used_through_it_and_the_record_says_so(tmp_path, capsys):
    script = [completion(None, [tool_call("host_status", {"check": "uptime"}, "u")]), completion("Up.")]
    code, record, trace, _, routes = agent_run(tmp_path, script, legacy_only=True)
    assert code == 0
    assert [m["method"] for m in routes.mcp_messages] == [
        "server/discover", "initialize", "notifications/initialized", "tools/list", "tools/call",
    ]
    mcp = record["environment"]["mcp_server"]
    assert mcp["protocol_version"] == "2025-11-25" and mcp["supported_versions"] is None
    assert mcp["negotiation"] == "initialize, after server/discover was refused: HTTP 400 with JSON-RPC error -32600"
    (connect,) = [span for span in trace if span["name"] == "mcp.connect"]
    assert connect["attributes"]["mcp.protocol_version"] == "2025-11-25"
    assert "(protocol 2025-11-25)" in capsys.readouterr().out


def test_an_unreachable_mcp_server_fails_before_any_model_call(tmp_path, capsys):
    chat = FakeChat([])

    def down(request):
        if request.url.host == "mcp.test":
            raise httpx.ConnectError("refused", request=request)
        return chat.handle(request)

    code = cli.main(["run", "t", "--mcp-url", MCP_URL, "--base-url", LLM_URL, "--runs-dir", str(tmp_path / "runs"),
                     "--server-manifest", str(tmp_path / "none.json")], transport=httpx.MockTransport(down))
    assert code == 2 and chat.requests == []
    assert "error: MCP server at http://mcp.test/mcp" in capsys.readouterr().err
    assert list((tmp_path / "runs").iterdir()) == []


def test_a_gate_given_to_the_agent_can_refuse_a_call_before_it_runs(tmp_path):
    class NoWrites:
        feedback = gate.FEEDBACK

        async def check(self, tool, arguments, place, tracer, span):
            return gate.PolicyAllowed("reads") if tool != "create_ticket" else gate.PolicyDenied("writes")

        def describe(self):
            return {"name": "no_writes"}

    chat = FakeChat([
        completion(None, [tool_call("create_ticket", {"title": "t", "body": "b", "severity": "low"}, "x")]),
        completion("Not allowed."),
    ])
    routes = Routes(chat, dispatcher(tmp_path))

    async def scenario():
        tracer = Tracer()
        async with McpClient(MCP_URL, {"name": "t", "version": "1"}, transport=routes) as mcp, \
                httpx.AsyncClient(base_url=LLM_URL, transport=routes) as llm:
            await mcp.connect()
            definitions = await mcp.list_tools()
            agent = loop.Agent(loop.AgentSettings(model=MODEL), llm, mcp, definitions, tracer, "run-x",
                               gate=NoWrites(), emit=lambda line: None)
            with tracer.span("agent.run") as root:
                return await agent.run("open a ticket", root)

    outcome = asyncio.run(scenario())
    assert outcome.errors == {"policy_denied": 1} and outcome.stop_reason == "answer"
    assert outcome.messages[3]["content"] == gate.FEEDBACK["policy_denied"].format(rule="writes")
    assert [m.get("method") for m in routes.mcp_messages].count("tools/call") == 0
    assert not (tmp_path / "tickets.jsonl").exists()


@pytest.mark.parametrize("steps", [0, -1])
def test_the_step_limit_must_allow_one_model_call(steps):
    with pytest.raises(ValueError):
        loop.AgentSettings(model=MODEL, max_steps=steps)


def test_printed_steps_and_the_answer_cannot_control_the_terminal(tmp_path, capsys):
    # JSON strings may carry C1 controls and bidirectional overrides raw, so the text the model wrote is escaped,
    # and so is a tool's output.
    raw = '{"check": "disk", "note": "\u009b8m\u202e"}'
    script = [
        completion(None, [
            tool_call("host_status", {"check": "disk"}, "a"),
            tool_call("host_status", raw, "b"),
            tool_call("no_such\u009b2J", "{}", "c"),
        ]),
        completion("Done.\x1b[2J\nSecond line\u2028."),
    ]
    agent_run(tmp_path, script, host=FakeHost({"df": tools.CommandResult(0, "out\x1b]0;title\x07\n", "")}))
    out = capsys.readouterr().out
    assert not any(c in out for c in "\x1b\x07\u009b\u202e\u2028")
    assert "\\u001b]0;title\\u0007" in out  # the result is JSON, which escapes C0 controls
    assert '-> host_status {"check": "disk", "note": "\\u009b8m\\u202e"}' in out
    assert "-> no_such\\u009b2J {}" in out
    assert "Done.\\u001b[2J\nSecond line\\u2028." in out


def two_reads():
    return [
        completion(None, [tool_call("host_status", {"check": "disk"}, "a"), tool_call("host_status", {"check": "memory"}, "b")]),
        completion("Fine."),
    ]


def test_by_default_the_request_carries_no_parallel_tool_calls_field(tmp_path):
    _, record, _, chat, _ = agent_run(tmp_path, two_reads())
    for sent in chat.requests:
        # The same fields as before the option existed.
        assert sorted(sent) == ["max_tokens", "messages", "model", "stream", "temperature", "tool_choice", "tools"]
    assert "parallel_tool_calls" not in record["workload"]["tools"]["format"]


def test_no_parallel_tool_calls_is_sent_with_every_request_and_recorded_with_the_format(tmp_path, capsys):
    _, default, _, _, _ = agent_run(tmp_path / "a", two_reads())
    code, record, _, chat, routes = agent_run(tmp_path / "b", two_reads(), "--no-parallel-tool-calls")
    assert code == 0 and len(chat.requests) == 2
    for sent in chat.requests:
        assert sent["parallel_tool_calls"] is False and sent["tool_choice"] == "auto"
        assert sorted(sent) == ["max_tokens", "messages", "model", "parallel_tool_calls", "stream", "temperature",
                                "tool_choice", "tools"]
    assert 'requests carry "parallel_tool_calls": false' in capsys.readouterr().out
    assert record["workload"]["tools"]["format"]["parallel_tool_calls"] is False
    assert record["workload"]["request"] == default["workload"]["request"]
    # An engine that still answers with two calls: both run, as without the option.
    assert [m["params"]["arguments"]["check"] for m in routes.mcp_messages if m.get("method") == "tools/call"] == ["disk", "memory"]
    assert record["results"]["tool_calls"] == 2
    for r in (default, record):
        r["environment"]["mcp_server"]["meta"]["onprem-llm-evals/settings"]["create_ticket"]["path"] = "tickets.jsonl"
    assert [path for path, _, _ in runs.differences(default, record)] == ["workload.tools.format.parallel_tool_calls"]


def test_no_parallel_tool_calls_with_the_prompt_format_is_refused_before_anything_starts(tmp_path, capsys):
    chat = FakeChat([])
    routes = Routes(chat, dispatcher(tmp_path))
    code = cli.main(["run", "t", "--mcp-url", MCP_URL, "--base-url", LLM_URL, "--runs-dir", str(tmp_path / "runs"),
                     "--server-manifest", str(tmp_path / "none.json"), "--tool-format", "prompt", "--no-parallel-tool-calls"],
                    transport=routes)
    assert code == 2 and "--no-parallel-tool-calls needs --tool-format native" in capsys.readouterr().err
    assert chat.requests == [] and routes.mcp_messages == [] and not (tmp_path / "runs").exists()


def test_a_seed_is_sent_on_every_model_call_and_recorded_and_absent_without_one(tmp_path):
    script = [completion(None, [tool_call("host_status", {"check": "disk"}, "c1")]), completion("Fine.")]
    _, record, _, chat, _ = agent_run(tmp_path / "seeded", script, "--seed", "1234", "--temperature", "0.7")
    assert [request["seed"] for request in chat.requests] == [1234, 1234]
    assert record["workload"]["request"]["seed"] == 1234 and record["workload"]["request"]["temperature"] == 0.7
    _, record, _, chat, _ = agent_run(tmp_path / "unseeded", [completion("Fine.")])
    assert "seed" not in chat.requests[0] and "seed" not in record["workload"]["request"]

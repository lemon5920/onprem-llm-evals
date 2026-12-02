"""The three tools against fakes: documents, a scripted host, and a ticket file."""

import asyncio
import json
import sys

import pytest
from agent_fakes import FakeDocs, FakeHost

from onprem_llm_evals.agent import tools
from onprem_llm_evals.mcp.protocol import CallContext


def call(tool, arguments, meta=None):
    return asyncio.run(tool.handler(arguments, CallContext(meta or {})))


def test_search_docs_returns_passages_with_sources_and_ranges_defaulting_to_three():
    docs = FakeDocs()
    result = call(tools.search_docs_tool(docs), {"query": "What is a Pod?"})
    assert docs.queries == [("What is a Pod?", None, tools.DEFAULT_K)]
    assert not result.is_error
    first = result.structured["passages"][0]
    assert first == {"rank": 1, "source": "kubernetes: doc1.md > Pods", "doc_id": "kubernetes/doc1.md",
                     "start": 100, "end": 150, "score": 1.0, "text": "A Pod is passage 1."}
    assert len(result.structured["passages"]) == 3
    assert json.loads(result.text) == result.structured


def test_search_docs_offers_only_the_indexed_corpora_and_a_small_k():
    schema = tools.search_docs_tool(FakeDocs()).input_schema
    assert schema["properties"]["corpus"]["enum"] == ["kubernetes", "react"]
    assert schema["properties"]["k"]["maximum"] == tools.MAX_K
    assert schema["required"] == ["query"]


@pytest.mark.parametrize("name", list(tools.CHECKS))
def test_each_check_runs_its_fixed_argv_with_the_timeout(name):
    host = FakeHost()
    result = call(tools.host_status_tool(tools.HostSettings(timeout_s=3.0), host), {"check": name})
    assert host.calls == [(tools.CHECKS[name].argv, 3.0)]
    assert result.structured["check"] == name and result.structured["exit_code"] == 0


def test_host_status_caps_output_and_says_so():
    host = FakeHost({"df": tools.CommandResult(0, "x" * 50, "")})
    result = call(tools.host_status_tool(tools.HostSettings(output_cap_chars=20), host), {"check": "disk"})
    assert result.structured["output"] == "x" * 20 and result.structured["truncated"] is True


def test_top_processes_keeps_the_header_and_ten_rows_without_calling_that_truncation():
    lines = "".join(f"row {i}\n" for i in range(30))
    host = FakeHost({"ps": tools.CommandResult(0, lines, "")})
    result = call(tools.host_status_tool(tools.HostSettings(), host), {"check": "top_processes"})
    assert result.structured["output"].splitlines() == [f"row {i}" for i in range(11)]
    assert result.structured["truncated"] is False


def test_a_failing_command_reports_its_exit_code_but_is_not_a_tool_error():
    host = FakeHost({"free": tools.CommandResult(1, "", "free: not supported")})
    result = call(tools.host_status_tool(tools.HostSettings(), host), {"check": "memory"})
    assert not result.is_error
    assert (result.structured["exit_code"], result.structured["stderr"]) == (1, "free: not supported")


def test_a_missing_command_and_a_timeout_are_tool_errors():
    host = FakeHost({"nvidia-smi": FileNotFoundError("nvidia-smi"), "uptime": tools.CommandResult(None, "", "", timed_out=True)})
    tool = tools.host_status_tool(tools.HostSettings(timeout_s=2), host)
    missing = call(tool, {"check": "gpu"})
    assert missing.is_error and "nvidia-smi is not installed" in missing.text
    slow = call(tool, {"check": "uptime"})
    assert slow.is_error and "did not finish in 2 s" in slow.text


def test_the_default_runner_uses_no_shell_and_enforces_its_timeout():
    done = tools.run_command([sys.executable, "-c", "import sys; print('a;b'); sys.exit(3)"], 10)
    assert (done.exit_code, done.stdout, done.timed_out) == (3, "a;b\n", False)
    slow = tools.run_command([sys.executable, "-c", "import time; time.sleep(5)"], 0.2)
    assert slow.timed_out and slow.exit_code is None
    with pytest.raises(FileNotFoundError):
        tools.run_command(["definitely-not-a-command-xyz"], 1)


def test_create_ticket_appends_one_line_per_ticket_with_the_run_that_opened_it(tmp_path):
    store = tools.TicketStore(tmp_path / "nested" / "tickets.jsonl")
    tool = tools.create_ticket_tool(store)
    first = call(tool, {"title": "Disk", "body": "full", "severity": "high"}, {"onprem-llm-evals/run_id": "r1"})
    second = call(tool, {"title": "GPU", "body": "hot", "severity": "low"})
    assert first.structured["id"] == "TKT-0001" and second.structured["id"] == "TKT-0002"
    lines = store.path.read_text().splitlines()
    assert len(lines) == 2
    tickets = [json.loads(line) for line in lines]
    assert [(t["id"], t["title"], t["body"], t["severity"], t["run_id"]) for t in tickets] == [
        ("TKT-0001", "Disk", "full", "high", "r1"), ("TKT-0002", "GPU", "hot", "low", None),
    ]
    assert all(t["created_at"].endswith("+00:00") for t in tickets)
    assert tool.input_schema["properties"]["severity"]["enum"] == list(tools.SEVERITIES)

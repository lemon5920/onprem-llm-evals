"""One agent run, from connecting to the MCP server to the written run record and trace.

`agent run` makes one; a task set makes one per task and repeat, each with
its own MCP server, ticket store, and approver.
"""

import hashlib
import importlib.metadata
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals import chat
from onprem_llm_evals.agent import gate, loop, policy
from onprem_llm_evals.mcp.client import McpClient, McpTransportError
from onprem_llm_evals.mcp.protocol import RpcError
from onprem_llm_evals.run_record import SCHEMA_VERSION, new_run_dir, write_run
from onprem_llm_evals.trace import Tracer


def _version() -> str:
    return importlib.metadata.version("onprem-llm-evals")


LLM_TIMEOUT = httpx.Timeout(300.0, connect=10.0)


@dataclass(frozen=True)
class Environment:
    """What stays the same across the runs of one invocation: the client and the LLM server."""
    client: dict[str, Any]
    server: dict[str, Any]


@dataclass(frozen=True)
class Done:
    run_id: str
    run_dir: Path
    record: dict[str, Any]
    outcome: loop.Outcome


async def run_once(
    task: str, settings: loop.AgentSettings, tool_format: loop.ToolCallFormat, tool_gate: gate.ToolGate,
    llm: httpx.AsyncClient, mcp_url: str, mcp_transport: httpx.AsyncBaseTransport | None,
    environment: Environment, runs_dir: Path, policy_path: Path | None = None,
    parallel_tool_calls_off: bool = False, emit: Callable[[str], None] = print,
    on_tool_call_text: str = loop.DEFAULT_ON_TOOL_CALL_TEXT,
) -> Done | None:
    """One agent run: connect to the MCP server, run the loop, write the run record and trace.

    Returns None, with the reason on standard error and no run record, when the
    MCP server cannot be reached or its tools do not fit the policy.
    """
    tracer = Tracer()
    # The run id exists before the first tool call, so a ticket can name the run that opened it.
    run_id, run_dir = new_run_dir(runs_dir, tracer)
    client_info = {"name": "onprem-llm-evals-agent", "version": _version()}
    async with McpClient(mcp_url, client_info, transport=mcp_transport) as mcp:
        with tracer.span("agent.run", attributes={"run_id": run_id, "max_steps": settings.max_steps}) as root:
            try:
                with tracer.span("mcp.connect", root) as connecting:
                    identity = await mcp.connect()
                    connecting.attributes["mcp.protocol_version"] = identity.protocol_version
                    connecting.attributes["mcp.negotiation"] = identity.negotiation
                with tracer.span("mcp.tools_list", root) as listing:
                    definitions = await mcp.list_tools()
                    listing.attributes["tools"] = len(definitions)
            except (McpTransportError, RpcError) as error:
                print(f"error: MCP server at {mcp_url}: {error}", file=sys.stderr)
                run_dir.rmdir()
                return None
            if isinstance(tool_gate, gate.PolicyGate):
                try:
                    tool_gate.policy.check_tools(definitions)
                except policy.PolicyError as error:
                    print(f"error: {error}", file=sys.stderr)
                    run_dir.rmdir()
                    return None
            emit(f"MCP server {identity.server_info.get('name')} {identity.server_info.get('version')} "
                 f"(protocol {identity.protocol_version}); tools: {', '.join(t['name'] for t in definitions)}")
            if parallel_tool_calls_off:
                emit('requests carry "parallel_tool_calls": false')
            if on_tool_call_text != loop.DEFAULT_ON_TOOL_CALL_TEXT:
                emit(f"on tool-call text: {on_tool_call_text}")
            if isinstance(tool_gate, gate.PolicyGate):
                emit(f"policy {policy_path} (sha256 {tool_gate.policy.sha256[:12]}), approver {tool_gate.approver.name}, "
                     f"approval timeout {tool_gate.timeout_s:g} s")
            agent = loop.Agent(settings, llm, mcp, definitions, tracer, run_id,
                               tool_format=tool_format, gate=tool_gate, emit=emit, on_tool_call_text=on_tool_call_text)
            outcome = await agent.run(task, root)
            root.attributes["agent.stop_reason"] = outcome.stop_reason

    if outcome.answer is not None:
        emit("Answer:")
        emit(gate.visible(outcome.answer, keep="\n\t"))
    errors = {kind: outcome.errors[kind] for kind in loop.ERROR_KINDS}
    tokens = outcome.tokens()
    outcomes = outcome.gate_outcomes()
    emit(f"stop: {outcome.stop_reason} after {len(outcome.steps)} step(s); tool calls {outcome.tool_calls()}, "
         f"errors {sum(errors.values())}; tokens prompt {tokens['prompt']} completion {tokens['completion']}")
    if isinstance(tool_gate, gate.PolicyGate):
        emit("gate: " + ", ".join(f"{name} {n}" for name, n in outcomes.items() if n and name != "allow_all"))

    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "command": "agent run",
        "started_at": tracer.started_at(),
        "environment": {
            "client": environment.client,
            "server": environment.server,
            "mcp_server": {"port": httpx.URL(mcp_url).port, **identity.describe()},
        },
        "workload": {
            "task": task,
            "system_prompt": {
                "text": settings.system_prompt,
                "sha256": hashlib.sha256(settings.system_prompt.encode()).hexdigest(),
            },
            "request": settings.request([], agent.request_tools).parameters(),
            "tools": {
                "format": agent.format.describe(),
                "sha256": loop.tools_sha256(definitions),
                "definitions": definitions,
            },
            "max_steps": settings.max_steps,
            "tool_timeout_s": settings.tool_timeout_s,
            "gate": agent.gate.describe(),
            "on_tool_call_text": loop.describe_on_tool_call_text(agent.on_tool_call_text),
        },
        "results": {
            "stop_reason": outcome.stop_reason,
            "steps_taken": len(outcome.steps),
            "answer": outcome.answer,
            "tool_calls": outcome.tool_calls(),
            "tool_call_text_replies": outcome.tool_call_text_replies(),
            "errors": errors,
            "gate_outcomes": outcomes,
            "tokens": tokens,
            "time_ms": loop.time_ms(tracer, root),
            "steps": outcome.steps,
            "messages": outcome.messages,
            "requests": [chat.request_result(result) for result in outcome.results],
        },
    }
    write_run(run_dir, record, tracer)
    return Done(run_id, run_dir, record, outcome)

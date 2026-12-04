"""`agent`: serve the three tools over MCP, and run the agent on one task.

    agent serve        the MCP server on 127.0.0.1 (search_docs, host_status, create_ticket)
    agent run "TASK"   the agent loop against a chat server and the MCP server
    agent compare      two sets of agent runs side by side, task by task

Each `agent run` is one run: `runs/<run_id>/run.json` and `trace.jsonl`.
"""

import argparse
import asyncio
import contextlib
import hashlib
import importlib.metadata
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from onprem_llm_evals import chat, server_manifest
from onprem_llm_evals.agent import compare, gate, loop, policy, tools
from onprem_llm_evals.agent.prompt_format import PromptFormat
from onprem_llm_evals.agent.docs import RetrievalDocsSearch, RetrievalSettings, UnavailableDocsSearch
from onprem_llm_evals.mcp.client import McpClient, McpTransportError
from onprem_llm_evals.mcp.protocol import RpcError
from onprem_llm_evals.mcp.server import ENDPOINT, Dispatcher, LoopThread, McpHttpServer
from onprem_llm_evals.rag.ask import DEFAULT_COLLECTION, DEFAULT_DEPTH, DEFAULT_STRATEGY
from onprem_llm_evals.rag.cli import add_index_flags, add_strategy_flags, http_client, strategy_from_args
from onprem_llm_evals.run_record import DEFAULT_RUNS_DIR, SCHEMA_VERSION, describe_client, new_run_dir, write_run
from onprem_llm_evals.trace import Tracer

TOOL_FORMATS = {"native": loop.NativeFormat, "prompt": PromptFormat}
APPROVERS = {
    "terminal": lambda: gate.TerminalApprover(gate.TerminalInput.standard()),
    "approve": lambda: gate.ScriptedApprover(approve=True),
    "deny": lambda: gate.ScriptedApprover(approve=False),
}

DEFAULT_PORT = 8003
DEFAULT_MCP_URL = f"http://127.0.0.1:{DEFAULT_PORT}{ENDPOINT}"
DEFAULT_TICKET_STORE = Path(".agent/tickets.jsonl")
SERVER_NAME = "onprem-llm-evals-tools"
SETTINGS_META = "onprem-llm-evals/settings"


def _version() -> str:
    return importlib.metadata.version("onprem-llm-evals")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="serve search_docs, host_status, and create_ticket over MCP on 127.0.0.1")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument("--ticket-store", type=Path, default=DEFAULT_TICKET_STORE)
    serve.add_argument("--host-timeout", type=float, default=tools.DEFAULT_TIMEOUT_S, help="seconds per host check")
    serve.add_argument("--host-output-cap", type=int, default=tools.OUTPUT_CAP_CHARS, help="characters of output kept per check")
    add_index_flags(serve, collection=DEFAULT_COLLECTION)
    serve.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    add_strategy_flags(serve, DEFAULT_STRATEGY, rerank_on=True)

    run = commands.add_parser("run", help="give the agent one task; print each step; write a run record")
    run.add_argument("task")
    run.add_argument("--mcp-url", default=DEFAULT_MCP_URL)
    run.add_argument("--base-url", default=chat.DEFAULT_BASE_URL)
    run.add_argument("--model", default=chat.DEFAULT_MODEL)
    run.add_argument("--max-tokens", type=int, default=loop.DEFAULT_MAX_TOKENS)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--seed", type=int, help="sent as the request's seed on every model call (default: not sent)")
    run.add_argument("--max-steps", type=int, default=loop.DEFAULT_MAX_STEPS)
    run.add_argument("--tool-format", choices=sorted(TOOL_FORMATS), default="native",
                     help="native: the request's tools field and the engine's tool calls; "
                          "prompt: tools in the system message, calls parsed from the text")
    run.add_argument("--no-parallel-tool-calls", action="store_true",
                     help="send \"parallel_tool_calls\": false with each request, asking for at most one tool call "
                          "per reply; native format only (default: the field is not sent)")
    run.add_argument("--tool-timeout", type=float, default=loop.DEFAULT_TOOL_TIMEOUT_S, help="seconds per tool call")
    run.add_argument("--policy", type=Path, metavar="FILE",
                     help="a tool policy (TOML); without one every tool call runs")
    run.add_argument("--approver", choices=sorted(APPROVERS),
                     help="who answers when the policy asks: terminal (a person; the default), "
                          "approve or deny (every call, for unattended runs); needs --policy")
    run.add_argument("--approval-timeout", type=float, metavar="SECONDS",
                     help=f"seconds to wait for a person's answer (default {gate.DEFAULT_APPROVAL_TIMEOUT_S:g}); needs --policy")
    run.add_argument("--server-manifest", type=Path, default=server_manifest.DEFAULT_PATH)
    run.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)

    comparing = commands.add_parser(
        "compare", help="compare the agent runs of two tool-call formats task by task (offline; judges nothing)")
    comparing.add_argument("run_ids", nargs="*", metavar="RUN_ID")
    comparing.add_argument("--since", metavar="RUN_ID", help="also every run whose id sorts at or after this one")
    comparing.add_argument("--against", nargs="+", metavar="RUN_ID",
                           help="compare the runs named before this flag with these instead of splitting by format")
    comparing.add_argument("--labels", nargs=2, metavar=("FIRST", "SECOND"), help="names for the two sets")
    comparing.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    return parser


def main(argv: list[str] | None = None, transport: httpx.AsyncBaseTransport | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        return serve(args, transport)
    if args.command == "compare":
        return compare.main(args.runs_dir, args.run_ids, args.since, args.against, args.labels)
    return asyncio.run(run(args, transport))


async def open_docs(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None, stack: contextlib.AsyncExitStack) -> tools.DocsSearch:
    """The retrieval `rag ask` uses, or a stand-in that reports why it could not be opened."""
    strategy = strategy_from_args(args)
    settings = RetrievalSettings(
        rag_dir=args.rag_dir, collection=args.collection, strategy=strategy, depth=args.depth,
        embedding_manifest=args.embedding_manifest, reranker_manifest=args.reranker_manifest,
        rerank_cache=None if args.no_rerank_cache else args.rerank_cache,
    )
    embed_client = await stack.enter_async_context(http_client(args.embedding_base_url, transport))
    qdrant_client = await stack.enter_async_context(http_client(args.qdrant_url, transport))
    rerank_client = None
    if strategy.reranker:
        rerank_client = await stack.enter_async_context(http_client(args.reranker_base_url, transport))
    try:
        return await RetrievalDocsSearch.open(settings, embed_client, qdrant_client, rerank_client)
    except Exception as error:  # any failure leaves the other two tools usable
        reason = f"{type(error).__name__}: {error}"
        print(f"warning: search_docs is unavailable ({reason}); it will answer every call with an error", file=sys.stderr)
        return UnavailableDocsSearch(reason)


def build_dispatcher(docs: tools.DocsSearch, host: tools.HostSettings, store: tools.TicketStore,
                     runner: tools.Runner = tools.run_command) -> Dispatcher:
    return Dispatcher(
        [tools.search_docs_tool(docs), tools.host_status_tool(host, runner), tools.create_ticket_tool(store)],
        server_info={"name": SERVER_NAME, "title": "onprem-llm-evals agent tools", "version": _version()},
        meta={SETTINGS_META: {
            "search_docs": docs.describe(),
            "host_status": host.describe(),
            "create_ticket": store.describe(),
        }},
    )


def serve(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None = None) -> int:
    tools_loop = LoopThread()
    stack = contextlib.AsyncExitStack()
    docs = tools_loop.run(open_docs(args, transport, stack))
    host = tools.HostSettings(timeout_s=args.host_timeout, output_cap_chars=args.host_output_cap)
    dispatcher = build_dispatcher(docs, host, tools.TicketStore(args.ticket_store))
    server = McpHttpServer(dispatcher, args.port, tools_loop.loop)
    print(f"MCP server ({SERVER_NAME} {_version()}) on http://127.0.0.1:{server.port}{ENDPOINT}; "
          f"tools: {', '.join(dispatcher.tools)}; tickets: {args.ticket_store}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        tools_loop.run(stack.aclose())
        tools_loop.stop()
    return 0


def build_gate(args: argparse.Namespace) -> gate.ToolGate:
    """The gate the flags ask for; raises PolicyError or ValueError for flags or a file that cannot be used."""
    if args.policy is None:
        if args.approver is not None or args.approval_timeout is not None:
            raise ValueError("--approver and --approval-timeout need --policy")
        return gate.AllowAll()
    rules = policy.load(args.policy)
    timeout = gate.DEFAULT_APPROVAL_TIMEOUT_S if args.approval_timeout is None else args.approval_timeout
    return gate.PolicyGate(rules, APPROVERS[args.approver or "terminal"](), timeout)


def build_format(args: argparse.Namespace) -> loop.ToolCallFormat:
    """The tool-call format the flags ask for; raises ValueError for a combination that cannot be sent."""
    if args.tool_format == "native":
        return loop.NativeFormat(parallel_tool_calls=False if args.no_parallel_tool_calls else None)
    if args.no_parallel_tool_calls:
        raise ValueError("--no-parallel-tool-calls needs --tool-format native: "
                         "the prompt format sends no tools field for it to apply to")
    return TOOL_FORMATS[args.tool_format]()


async def run(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None = None) -> int:
    try:
        tool_gate = build_gate(args)
        tool_format = build_format(args)
    except (policy.PolicyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    settings = loop.AgentSettings(
        model=args.model, max_tokens=args.max_tokens, temperature=args.temperature,
        max_steps=args.max_steps, tool_timeout_s=args.tool_timeout, seed=args.seed,
    )
    async with httpx.AsyncClient(base_url=args.base_url, timeout=LLM_TIMEOUT, transport=transport) as llm:
        server, warning = await chat.describe_server(llm, args.server_manifest)
        if warning:
            print(warning, file=sys.stderr)
        done = await run_once(
            args.task, settings, tool_format, tool_gate, llm, args.mcp_url, transport,
            Environment(describe_client(), server), args.runs_dir, policy_path=args.policy,
            parallel_tool_calls_off=args.no_parallel_tool_calls,
        )
    if done is None:
        return 2
    print(f"run_id={done.run_id} dir={done.run_dir}")
    return 0 if done.outcome.stop_reason == "answer" else 1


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
            if isinstance(tool_gate, gate.PolicyGate):
                emit(f"policy {policy_path} (sha256 {tool_gate.policy.sha256[:12]}), approver {tool_gate.approver.name}, "
                     f"approval timeout {tool_gate.timeout_s:g} s")
            agent = loop.Agent(settings, llm, mcp, definitions, tracer, run_id,
                               tool_format=tool_format, gate=tool_gate, emit=emit)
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
        },
        "results": {
            "stop_reason": outcome.stop_reason,
            "steps_taken": len(outcome.steps),
            "answer": outcome.answer,
            "tool_calls": outcome.tool_calls(),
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


if __name__ == "__main__":
    sys.exit(main())

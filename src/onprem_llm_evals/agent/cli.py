"""`agent`: serve the three tools over MCP, and run the agent on one task.

    agent serve        the MCP server on 127.0.0.1 (search_docs, host_status, create_ticket)
    agent run "TASK"   the agent loop against a chat server and the MCP server
    agent compare      two sets of agent runs side by side, task by task
    agent taskset run  every task of a task set, N times each, from fixed state; a success table
    agent taskset report RUN_ID      the table of a task-set record again
    agent taskset failures RUN_ID    the runs of a task-set record that did not pass, with their traces
    agent taskset recheck RUN_ID     judge a task-set record's runs again from their records; no model, no tools
    agent taskset classify RUN_ID... the runs that did not pass, grouped by kind of failure; offline

Each `agent run` is one run: `runs/<run_id>/run.json` and `trace.jsonl`. A
task set writes one such run per task and repeat, and a record of its own.
"""

import argparse
import asyncio
import contextlib
import importlib.metadata
import sys
from pathlib import Path

import httpx

from onprem_llm_evals import chat, server_manifest
from onprem_llm_evals.agent import compare, gate, loop, policy, taskfail, taskrun, taskset, tools
from onprem_llm_evals.agent.runner import LLM_TIMEOUT, Environment, run_once
from onprem_llm_evals.agent.prompt_format import PromptFormat
from onprem_llm_evals.agent.docs import RetrievalDocsSearch, RetrievalSettings, UnavailableDocsSearch
from onprem_llm_evals.mcp.server import ENDPOINT, Dispatcher, LoopThread, McpHttpServer
from onprem_llm_evals.rag.ask import DEFAULT_COLLECTION, DEFAULT_DEPTH, DEFAULT_STRATEGY
from onprem_llm_evals.rag.cli import add_index_flags, add_strategy_flags, http_client, strategy_from_args
from onprem_llm_evals.run_record import DEFAULT_RUNS_DIR, describe_client

TOOL_FORMATS = {"native": loop.NativeFormat, "prompt": PromptFormat}
APPROVERS = {
    "terminal": lambda: gate.TerminalApprover(gate.TerminalInput.standard()),
    "approve": lambda: gate.ScriptedApprover(approve=True),
    "deny": lambda: gate.ScriptedApprover(approve=False),
}

DEFAULT_PORT = 8003
DEFAULT_MCP_URL = f"http://127.0.0.1:{DEFAULT_PORT}{ENDPOINT}"
DEFAULT_TICKET_STORE = Path(".agent/tickets.jsonl")
DEFAULT_TASKS = Path("tasks/agent.toml")
DEFAULT_TASKSET_POLICY = Path("policies/own-turn-ask.toml")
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
    add_feedback_flag(run, "; needs --policy")
    add_tool_call_text_flag(run)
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

    sets = commands.add_parser("taskset", help="run a fixed task set and report the agent's success rate")
    set_commands = sets.add_subparsers(dest="taskset_command", required=True)
    set_run = set_commands.add_parser("run", help="every task, N times each, each from its own fresh state")
    set_run.add_argument("--tasks", type=Path, default=DEFAULT_TASKS, help="the task set (TOML)")
    set_run.add_argument("--only", nargs="+", metavar="TASK_ID", help="only these tasks (default: all)")
    set_run.add_argument("--repeats", type=int, default=taskrun.DEFAULT_REPEATS, help="runs per task")
    set_run.add_argument("--seed", type=int, default=taskrun.DEFAULT_BASE_SEED,
                         help="the base seed each repeat's seed is derived from")
    set_run.add_argument("--base-url", default=chat.DEFAULT_BASE_URL)
    set_run.add_argument("--model", default=chat.DEFAULT_MODEL)
    set_run.add_argument("--max-tokens", type=int, default=loop.DEFAULT_MAX_TOKENS)
    set_run.add_argument("--temperature", type=float, default=taskrun.DEFAULT_TEMPERATURE)
    set_run.add_argument("--max-steps", type=int, default=loop.DEFAULT_MAX_STEPS,
                         help="the step limit of tasks that do not set their own")
    set_run.add_argument("--tool-format", choices=sorted(TOOL_FORMATS), default="native")
    set_run.add_argument("--no-parallel-tool-calls", action="store_true",
                         help="send \"parallel_tool_calls\": false with each request; native format only")
    set_run.add_argument("--tool-timeout", type=float, default=loop.DEFAULT_TOOL_TIMEOUT_S, help="seconds per tool call")
    set_run.add_argument("--policy", type=Path, default=DEFAULT_TASKSET_POLICY, metavar="FILE",
                         help="the tool policy; each task's approver answers when it asks")
    set_run.add_argument("--approval-timeout", type=float, default=gate.DEFAULT_APPROVAL_TIMEOUT_S, metavar="SECONDS")
    add_feedback_flag(set_run)
    add_tool_call_text_flag(set_run)
    set_run.add_argument("--server-manifest", type=Path, default=server_manifest.DEFAULT_PATH)
    add_index_flags(set_run, collection=DEFAULT_COLLECTION)  # also --runs-dir
    set_run.add_argument("--depth", type=int, default=DEFAULT_DEPTH)
    add_strategy_flags(set_run, DEFAULT_STRATEGY, rerank_on=True)
    for name, help_text in (("report", "the success table of a task-set record"),
                            ("failures", "the runs that did not pass, each with its failed conditions and trace")):
        reading = set_commands.add_parser(name, help=help_text)
        reading.add_argument("run_id", metavar="RUN_ID", help="the task set's own run id")
        reading.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
        if name == "failures":
            reading.add_argument("--task", metavar="TASK_ID", help="only this task's runs")
    rechecking = set_commands.add_parser(
        "recheck", help="judge every run of a task-set record again from its run record and ticket store; "
                        "writes a new task-set record; never calls the model or the tools")
    rechecking.add_argument("run_id", metavar="RUN_ID", help="the task set's own run id")
    rechecking.add_argument("--tasks", type=Path, metavar="FILE",
                            help="judge with this task set (default: the task set text stored in the record)")
    rechecking.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    classifying = set_commands.add_parser(
        "classify", help="group the runs that did not pass by kind of failure, and list the answers that do not "
                         "match the ticket store; reads records only")
    classifying.add_argument("run_ids", nargs="+", metavar="RUN_ID", help="task-set records (run or recheck)")
    classifying.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    return parser


def add_tool_call_text_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--on-tool-call-text", choices=list(loop.ON_TOOL_CALL_TEXT), default=loop.DEFAULT_ON_TOOL_CALL_TEXT,
                        help="a reply with no tool call that holds <tool_call> text the server did not parse: "
                             "answer (take it as the final answer) or retry (ask the model to send the call again; "
                             f"the retry takes a step) (default {loop.DEFAULT_ON_TOOL_CALL_TEXT})")


def add_feedback_flag(parser: argparse.ArgumentParser, needs: str = "") -> None:
    parser.add_argument("--feedback", choices=list(gate.FEEDBACK_VERSIONS),
                        help="the version of the text a blocked tool call returns to the model "
                             f"(default {gate.DEFAULT_FEEDBACK}){needs}")


def main(argv: list[str] | None = None, transport: httpx.AsyncBaseTransport | None = None,
         docs: tools.DocsSearch | None = None) -> int:
    """`docs` replaces the retrieval `agent taskset run` would open (tests pass a stub)."""
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        return serve(args, transport)
    if args.command == "compare":
        return compare.main(args.runs_dir, args.run_ids, args.since, args.against, args.labels)
    if args.command == "taskset":
        return taskset_main(args, transport, docs)
    return asyncio.run(run(args, transport))


def taskset_main(args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None, docs: tools.DocsSearch | None) -> int:
    if args.taskset_command == "recheck":
        return recheck(args)
    if args.taskset_command == "classify":
        try:
            print(taskfail.report(taskfail.load(args.runs_dir, args.run_ids), args.runs_dir))
        except (OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        return 0
    if args.taskset_command != "run":
        try:
            record = taskrun.read_set(args.runs_dir, args.run_id)
            print(taskrun.table(record) if args.taskset_command == "report"
                  else taskrun.failures(record, args.runs_dir, args.task))
        except (OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        return 0
    try:
        tasks = taskset.load(args.tasks)
        if args.only:
            tasks = tasks.select(args.only)
        rules = policy.load(args.policy)
        build_format(args)  # refuses a combination that cannot be sent
        if args.repeats < 1:
            raise ValueError(f"--repeats must be at least 1, got {args.repeats}")
        settings = loop.AgentSettings(model=args.model, max_tokens=args.max_tokens, temperature=args.temperature,
                                      max_steps=args.max_steps, tool_timeout_s=args.tool_timeout)
        if args.approval_timeout <= 0:
            raise ValueError(f"--approval-timeout must be positive, got {args.approval_timeout:g}")
    except (taskset.TaskSetError, policy.PolicyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    config = taskrun.Config(
        settings=settings, make_format=lambda: build_format(args), parallel_tool_calls_off=args.no_parallel_tool_calls,
        policy=rules, policy_path=args.policy, approval_timeout_s=args.approval_timeout,
        repeats=args.repeats, base_seed=args.seed, feedback=args.feedback or gate.DEFAULT_FEEDBACK,
        on_tool_call_text=args.on_tool_call_text,
    )
    tools_loop = LoopThread()
    stack = contextlib.AsyncExitStack()
    try:
        if docs is None:
            docs = tools_loop.run(open_docs(args, transport, stack))
        needs_docs = [t.id for t in tasks.tasks if "search_docs" in t.expect.called or t.expect.ticket_cites_search]
        if isinstance(docs, UnavailableDocsSearch) and needs_docs:
            # Their failures would be the retrieval stack's, counted as the model's.
            print(f"error: search_docs is unavailable, and these tasks need it: {', '.join(needs_docs)}; "
                  "start the retrieval services or leave the tasks out with --only", file=sys.stderr)
            return 2
        done = asyncio.run(_taskset_run(tasks, config, docs, tools_loop, args, transport))
    finally:
        tools_loop.run(stack.aclose())
        tools_loop.stop()
    if done is None:
        return 2
    set_dir, record = done
    print()
    print(taskrun.table(record))
    print(f"run_id={record['run_id']} dir={set_dir}")
    errors = sum(entry["outcome"] == "error" for entry in record["results"]["runs"])
    return 1 if errors else 0


def recheck(args: argparse.Namespace) -> int:
    try:
        source = taskrun.read_set(args.runs_dir, args.run_id)
        stored = source["workload"]["task_set"]
        tasks = taskset.load(args.tasks) if args.tasks else taskset.parse(stored["text"], stored["path"])
        set_dir, record = taskrun.recheck(source, tasks, args.runs_dir)
    except (OSError, ValueError, taskset.TaskSetError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(taskrun.changes(record))
    print()
    print(taskrun.table(record))
    print(f"run_id={record['run_id']} dir={set_dir}")
    return 0


async def _taskset_run(tasks: taskset.TaskSet, config: taskrun.Config, docs: tools.DocsSearch, tools_loop: LoopThread,
                       args: argparse.Namespace, transport: httpx.AsyncBaseTransport | None):
    async with httpx.AsyncClient(base_url=args.base_url, timeout=LLM_TIMEOUT, transport=transport) as llm:
        server, warning = await chat.describe_server(llm, args.server_manifest)
        if warning:
            print(warning, file=sys.stderr)
        return await taskrun.run_set(tasks, config, docs, tools_loop, llm, Environment(describe_client(), server),
                                     args.runs_dir, build_dispatcher)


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
        if args.feedback is not None:
            raise ValueError(f"--feedback {args.feedback} needs --policy: without one no call is blocked")
        return gate.AllowAll()
    rules = policy.load(args.policy)
    timeout = gate.DEFAULT_APPROVAL_TIMEOUT_S if args.approval_timeout is None else args.approval_timeout
    return gate.PolicyGate(rules, APPROVERS[args.approver or "terminal"](), timeout, args.feedback or gate.DEFAULT_FEEDBACK)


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
            parallel_tool_calls_off=args.no_parallel_tool_calls, on_tool_call_text=args.on_tool_call_text,
        )
    if done is None:
        return 2
    print(f"run_id={done.run_id} dir={done.run_dir}")
    return 0 if done.outcome.stop_reason == "answer" else 1


if __name__ == "__main__":
    sys.exit(main())

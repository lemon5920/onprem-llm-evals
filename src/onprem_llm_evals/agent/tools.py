"""The three tools the MCP server exposes, each over a replaceable backend.

- `search_docs`: a `DocsSearch`; the real one is the default RAG retrieval.
- `host_status`: a fixed allow-list of checks, each a fixed argv run by a
  `Runner` without a shell, with a timeout and an output cap.
- `create_ticket`: a `TicketStore`, an append-only JSONL file.

Tests swap each backend for a fake; a task runner can point the store at a
fresh file and the runner at a scripted host.
"""

import asyncio
import json
import os
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from onprem_llm_evals import jsonl
from onprem_llm_evals.mcp.protocol import RUN_ID_META, CallContext, Tool, ToolResult, error_result, structured_result

# search_docs
DEFAULT_K = 3
MAX_K = 8

# host_status
DEFAULT_TIMEOUT_S = 10.0
OUTPUT_CAP_CHARS = 4000


@dataclass(frozen=True)
class Passage:
    rank: int
    score: float
    corpus: str
    doc_id: str
    start: int
    end: int
    label: str
    text: str


class DocsSearch(Protocol):
    corpora: Sequence[str]

    async def search(self, query: str, corpus: str | None, k: int) -> list[Passage]: ...

    def describe(self) -> dict[str, Any]: ...


def search_docs_tool(docs: DocsSearch) -> Tool:
    async def handler(arguments: dict[str, Any], context: CallContext) -> ToolResult:
        k = int(arguments.get("k", DEFAULT_K))
        passages = await docs.search(arguments["query"], arguments.get("corpus"), k)
        return structured_result({
            "passages": [
                {
                    "rank": p.rank, "source": p.label, "doc_id": p.doc_id,
                    "start": p.start, "end": p.end, "score": round(p.score, 6), "text": p.text,
                }
                for p in passages
            ]
        })

    properties: dict[str, Any] = {
        "query": {"type": "string", "minLength": 1, "maxLength": 1000, "description": "What to look up, as a question or keywords."},
        "k": {"type": "integer", "minimum": 1, "maximum": MAX_K, "default": DEFAULT_K, "description": "How many passages to return."},
    }
    if docs.corpora:
        properties["corpus"] = {
            "type": "string", "enum": list(docs.corpora),
            "description": "Search only this documentation set; omit to search all of them.",
        }
    return Tool(
        name="search_docs",
        title="Search the documentation",
        description=(
            "Search the indexed technical documentation and return the most relevant passages, "
            "each with its source (corpus, file, section) and character range."
        ),
        input_schema={"type": "object", "properties": properties, "required": ["query"], "additionalProperties": False},
        annotations={"readOnlyHint": True, "openWorldHint": False},
        handler=handler,
    )


@dataclass(frozen=True)
class Check:
    argv: tuple[str, ...]
    description: str
    # Keep only the first lines of the output (a header and the top rows), as part of the check.
    max_lines: int | None = None


CHECKS: dict[str, Check] = {
    "uptime": Check(("uptime",), "time since boot, logged-in users, load averages"),
    "kernel": Check(("uname", "-srm"), "kernel name, release, and machine architecture"),
    "memory": Check(("free", "-m"), "memory and swap in MiB"),
    "disk": Check(("df", "-h"), "disk usage per mounted filesystem"),
    "gpu": Check(
        ("nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv"),
        "GPU model, memory use, utilization, and temperature",
    ),
    "top_processes": Check(
        ("ps", "-eo", "pid,user,%cpu,%mem,etime,comm", "--sort=-%cpu"),
        "the 10 processes using the most CPU",
        max_lines=11,
    ),
}


@dataclass(frozen=True)
class CommandResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False


Runner = Callable[[Sequence[str], float], CommandResult]


def run_command(argv: Sequence[str], timeout: float) -> CommandResult:
    """Run argv without a shell, with no input, in the C locale."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C"}
    try:
        done = subprocess.run(
            list(argv), capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout, env=env, check=False,
        )
    except subprocess.TimeoutExpired as expired:
        return CommandResult(None, _text(expired.stdout), _text(expired.stderr), timed_out=True)
    return CommandResult(done.returncode, _text(done.stdout), _text(done.stderr))


def _text(data: bytes | str | None) -> str:
    if data is None:
        return ""
    return data.decode(errors="replace") if isinstance(data, bytes) else data


def _cap(text: str, cap: int) -> tuple[str, bool]:
    return (text, False) if len(text) <= cap else (text[:cap], True)


@dataclass(frozen=True)
class HostSettings:
    timeout_s: float = DEFAULT_TIMEOUT_S
    output_cap_chars: int = OUTPUT_CAP_CHARS
    checks: dict[str, Check] = field(default_factory=lambda: dict(CHECKS))
    host: str = "the machine the MCP server runs on"  # what the runner reads, for the record

    def describe(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "timeout_s": self.timeout_s,
            "output_cap_chars": self.output_cap_chars,
            "checks": {name: {"argv": list(c.argv), "max_lines": c.max_lines} for name, c in self.checks.items()},
        }


def host_status_tool(settings: HostSettings, runner: Runner = run_command) -> Tool:
    async def handler(arguments: dict[str, Any], context: CallContext) -> ToolResult:
        name = arguments["check"]
        check = settings.checks[name]
        try:
            done = await asyncio.to_thread(runner, check.argv, settings.timeout_s)
        except FileNotFoundError:
            return error_result(f"check {name!r}: {check.argv[0]} is not installed on this host")
        if done.timed_out:
            return error_result(f"check {name!r}: {' '.join(check.argv)} did not finish in {settings.timeout_s:g} s")
        stdout = done.stdout
        if check.max_lines is not None:
            stdout = "".join(stdout.splitlines(keepends=True)[: check.max_lines])
        output, truncated = _cap(stdout, settings.output_cap_chars)
        stderr, stderr_truncated = _cap(done.stderr, settings.output_cap_chars // 4)
        return structured_result({
            "check": name,
            "command": " ".join(check.argv),
            "exit_code": done.exit_code,
            "output": output,
            "stderr": stderr,
            "truncated": truncated or stderr_truncated,
        })

    return Tool(
        name="host_status",
        title="Check the Linux host",
        description=(
            "Run one read-only check on the Linux host and return its output and exit code. Checks: "
            + "; ".join(f"{name}: {check.description}" for name, check in settings.checks.items()) + "."
        ),
        input_schema={
            "type": "object",
            "properties": {"check": {"type": "string", "enum": list(settings.checks), "description": "Which check to run."}},
            "required": ["check"],
            "additionalProperties": False,
        },
        annotations={"readOnlyHint": True, "openWorldHint": False},
        handler=handler,
    )


SEVERITIES = ("low", "medium", "high", "critical")


class TicketStore:
    """Append-only JSONL: one ticket per line. Ids count up from TKT-0001 in file order."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def tickets(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return jsonl.read(self.path)

    def append(self, title: str, body: str, severity: str, run_id: str | None) -> dict[str, Any]:
        ticket = {
            "id": f"TKT-{len(self.tickets()) + 1:04d}",
            "created_at": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "title": title,
            "body": body,
            "severity": severity,
            "run_id": run_id,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as store:
            store.write(json.dumps(ticket, ensure_ascii=False) + "\n")
        return ticket

    def describe(self) -> dict[str, Any]:
        return {"format": "jsonl, append-only", "path": str(self.path)}


def create_ticket_tool(store: TicketStore) -> Tool:
    async def handler(arguments: dict[str, Any], context: CallContext) -> ToolResult:
        run_id = context.meta.get(RUN_ID_META)
        ticket = store.append(
            arguments["title"], arguments["body"], arguments["severity"], run_id if isinstance(run_id, str) else None
        )
        return structured_result({"id": ticket["id"], "created_at": ticket["created_at"]})

    return Tool(
        name="create_ticket",
        title="Open a ticket",
        description="Open a ticket for a problem that needs follow-up. Returns the new ticket's id.",
        input_schema={
            "type": "object",
            "properties": {
                "title": {"type": "string", "minLength": 1, "maxLength": 200, "description": "One-line summary."},
                "body": {"type": "string", "minLength": 1, "maxLength": 4000, "description": "What was found and why it matters."},
                "severity": {"type": "string", "enum": list(SEVERITIES)},
            },
            "required": ["title", "body", "severity"],
            "additionalProperties": False,
        },
        # The one tool with a side effect: it adds to the store and does not overwrite anything.
        annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
        handler=handler,
    )

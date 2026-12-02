"""Drive `agent serve` with the official MCP Python SDK, to show it is a real MCP server.

Runs with the SDK's own environment, not the project's:

    .engines/mcp-sdk/bin/python -I scripts/mcp-interop.py http://127.0.0.1:8003/mcp

It connects three times: in the SDK's default `auto` mode (it sends
`server/discover` and falls back to the `initialize` handshake only if the
server refuses it), pinned to `2026-07-28` (no discovery, no fallback), and in
`legacy` mode (the handshake only). Each time it checks the protocol version
the session uses, lists the tools, and calls each one: a host check, a
ticket, a search, and three calls that must fail as tool errors or protocol
errors. It prints what came back and exits 1 on any surprise.
"""

import asyncio
import importlib.metadata
import json
import sys

from mcp import Client
from mcp.shared.exceptions import MCPError


MODES = {"auto": "2026-07-28", "2026-07-28": "2026-07-28", "legacy": "2025-11-25"}


async def session(url: str, mode: str) -> list[str]:
    problems: list[str] = []
    async with Client(url, mode=mode) as client:
        info = client.server_info
        print(f"[{mode}] protocol {client.protocol_version}; server {info.name if info else None} {info.version if info else None}")
        if client.protocol_version != MODES[mode]:
            problems.append(f"{mode}: protocol {client.protocol_version}, expected {MODES[mode]}")
        print(f"[{mode}] capabilities {client.server_capabilities.model_dump(exclude_none=True)}")
        listed = await client.list_tools()
        for tool in listed.tools:
            hints = tool.annotations.model_dump(exclude_none=True) if tool.annotations else {}
            print(f"[{mode}] tool {tool.name}: required {tool.input_schema.get('required')}; annotations {hints}")
        if [t.name for t in listed.tools] != ["search_docs", "host_status", "create_ticket"]:
            problems.append(f"{mode}: unexpected tool list")

        calls = [
            ("host_status", {"check": "uptime"}, False),
            ("create_ticket", {"title": "interop check", "body": "opened by the MCP Python SDK", "severity": "low"}, False),
            ("search_docs", {"query": "What is a Pod?"}, None),  # isError when no index is reachable
            ("host_status", {"check": "rm -rf /"}, True),
            ("create_ticket", {"title": "x"}, True),
        ]
        for name, arguments, expect_error in calls:
            result = await client.call_tool(name, arguments)
            text = " ".join(block.text for block in result.content if block.type == "text")
            print(f"[{mode}] call {name} {json.dumps(arguments)} -> isError={result.is_error} "
                  f"structured={'yes' if result.structured_content is not None else 'no'}: {text[:160]}")
            if expect_error is not None and result.is_error != expect_error:
                problems.append(f"{mode}: {name} isError={result.is_error}, expected {expect_error}")
        try:
            await client.call_tool("no_such_tool", {})
            problems.append(f"{mode}: an unknown tool did not raise")
        except MCPError as error:
            print(f"[{mode}] call no_such_tool -> JSON-RPC error {error.error.code}: {error.error.message}")
    return problems


async def main(url: str) -> int:
    print(f"mcp {importlib.metadata.version('mcp')} against {url}")
    problems = []
    for mode in MODES:
        problems += await session(url, mode)
    for problem in problems:
        print(f"PROBLEM: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8003/mcp")))

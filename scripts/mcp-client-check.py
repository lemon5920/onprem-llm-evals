"""Drive an MCP server with this project's client in each of its modes.

    uv run python scripts/mcp-client-check.py http://127.0.0.1:8013/mcp

For each mode (auto, modern, legacy) it connects, prints the protocol
version and how the session was opened, lists the tools, and calls `add`
with 2 and 3 (the tool scripts/mcp-sdk-server.py serves). Exits 1 if a call
fails or a session opens with an unexpected version.
"""

import asyncio
import sys

from onprem_llm_evals.mcp.client import McpClient
from onprem_llm_evals.mcp.protocol import LEGACY_VERSION, MODERN_VERSION

EXPECTED = {"auto": MODERN_VERSION, "modern": MODERN_VERSION, "legacy": LEGACY_VERSION}


async def check(url: str, mode: str) -> bool:
    async with McpClient(url, {"name": "onprem-llm-evals-check", "version": "0"}, mode=mode) as client:
        identity = await client.connect()
        tools = await client.list_tools()
        result = await client.call_tool("add", {"a": 2, "b": 3})
    text = " ".join(block.get("text", "") for block in result["content"])
    print(f"[{mode}] protocol {identity.protocol_version} via {identity.negotiation}; "
          f"server {identity.server_info.get('name')} {identity.server_info.get('version')}; "
          f"tools {[t['name'] for t in tools]}; add(2, 3) -> isError={result.get('isError', False)} "
          f"resultType={result.get('resultType')} text={text!r} structured={result.get('structuredContent')}")
    return identity.protocol_version == EXPECTED[mode] and not result.get("isError") and "5" in text


async def main(url: str) -> int:
    results = [await check(url, mode) for mode in EXPECTED]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8013/mcp")))

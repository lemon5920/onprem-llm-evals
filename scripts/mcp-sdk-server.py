"""An MCP server built with the official Python SDK, for checking this
project's client against it (the other direction of scripts/mcp-interop.py).

Runs with the SDK's own environment, not the project's:

    .engines/mcp-sdk/bin/python -I scripts/mcp-sdk-server.py [PORT] [--json]

It serves one tool, `add`, on 127.0.0.1:PORT/mcp (default 8013). Without
`--json` the SDK answers each request with an SSE stream; with it, with one
JSON object.
"""

import sys

from mcp.server.mcpserver import MCPServer

server = MCPServer("sdk-check")


@server.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


if __name__ == "__main__":
    port = int(next((arg for arg in sys.argv[1:] if arg.isdigit()), "8013"))
    server.run("streamable-http", host="127.0.0.1", port=port, json_response="--json" in sys.argv)

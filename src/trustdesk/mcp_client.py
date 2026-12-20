"""Connect the agent to the TrustDesk MCP server.

The app and the evals run the server in the same process and talk to it over MCP's
in-memory transport: the real MCP protocol (list tools, call tools, JSON results),
without starting a new process for every tool call.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.shared.memory import create_connected_server_and_client_session

from .mcp_server import create_server
from .store import Store

logging.getLogger("mcp").setLevel(logging.WARNING)   # hide per-request INFO lines


@asynccontextmanager
async def customer_tools(store: Store, customer_id: str):
    """Yield LangChain tools backed by an MCP session bound to one customer."""
    server = create_server(store, customer_id)
    async with create_connected_server_and_client_session(server) as session:
        yield await load_mcp_tools(session)

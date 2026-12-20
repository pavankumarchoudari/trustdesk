"""TrustDesk MCP server: the agent's hands.

Each server instance is bound to ONE customer when it's created. The customer id is
never a tool parameter, so the AI can't ask for someone else's orders, even if a
customer tries to trick it. Manager actions (approving refunds) are not tools at all.

Run it over stdio for any MCP client (Claude Desktop, MCP Inspector, ...):
    TRUSTDESK_CUSTOMER_ID=C001 python -m trustdesk.mcp_server
The web app connects to the same server in memory, which avoids starting a process per call.
"""

from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP

from . import policy
from .store import Store


def create_server(store: Store, customer_id: str) -> FastMCP:
    mcp = FastMCP("trustdesk", instructions="Order support tools for the logged-in customer of ShopEasy.")

    @mcp.tool()
    def list_my_orders() -> dict:
        """List all orders on the customer's account with item, total (₹) and status."""
        return store.list_orders(customer_id)

    @mcp.tool()
    def get_order_status(order_id: int) -> dict:
        """Get the status, item, total and delivery date of one of the customer's orders."""
        return store.order_status(customer_id, order_id)

    @mcp.tool()
    def cancel_order(order_id: int) -> dict:
        """Cancel an order. Only works if it hasn't shipped yet (status placed or packed)."""
        return store.cancel_order(customer_id, order_id)

    @mcp.tool()
    def request_refund(order_id: int, reason: str) -> dict:
        """Request a refund for a DELIVERED order within the return window.
        Small refunds are approved automatically; larger ones go to a manager for approval."""
        return store.request_refund(customer_id, order_id, reason)

    @mcp.tool()
    def get_refund_status(order_id: int) -> dict:
        """Check whether an order has a refund request and its status."""
        return store.refund_status(customer_id, order_id)

    @mcp.tool()
    def policy_outline() -> dict:
        """Table of contents of the store policy (section ids and titles).
        Call this first for any policy question, then read the relevant section."""
        return {"ok": True, "sections": policy.outline()}

    @mcp.tool()
    def read_policy_section(section_id: str) -> dict:
        """Read one section of the store policy by its id, for example '2.1'."""
        return policy.read_section(section_id)

    @mcp.tool()
    def escalate_to_human(summary: str) -> dict:
        """Hand the conversation to a human support agent. Use when the customer asks for a
        human, is upset, or the problem can't be solved with the other tools."""
        return store.escalate(customer_id, summary)

    return mcp


def main() -> None:  # pragma: no cover - started by MCP clients
    from .db import connect, reset_demo

    customer_id = os.environ.get("TRUSTDESK_CUSTOMER_ID")
    if not customer_id:
        raise SystemExit("Set TRUSTDESK_CUSTOMER_ID (e.g. C001) to choose the logged-in customer.")
    conn = connect(os.environ.get("TRUSTDESK_DB", "trustdesk.db"))
    if not conn.execute("SELECT name FROM sqlite_master WHERE name='orders'").fetchone():
        reset_demo(conn)
    create_server(Store(conn), customer_id).run("stdio")


if __name__ == "__main__":  # pragma: no cover
    main()

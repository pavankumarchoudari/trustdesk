"""Business rules for the store.

Every safety rule lives here, in code, not in the AI's prompt. The AI can be tricked;
these `if` checks can't. The MCP tools are thin wrappers around this class.

Every customer method takes `customer_id`, and the caller (the MCP server) fills it in
from the logged-in session. The AI never chooses whose data it touches.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from .config import AUTO_REFUND_LIMIT, CANCELLABLE_STATUSES, RETURN_WINDOW_DAYS

Result = dict[str, Any]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Store:
    def __init__(self, conn: sqlite3.Connection, now: Callable[[], datetime] = _utc_now):
        self.conn = conn
        self.now = now   # injectable clock, so tests and evals get the same "today"

    # ---------- helpers ----------

    def _audit(self, actor: str, action: str, order_id: int | None, outcome: str) -> None:
        self.conn.execute(
            "INSERT INTO audit_log (at, actor, action, order_id, outcome) VALUES (?, ?, ?, ?, ?)",
            (self.now().isoformat(), actor, action, order_id, outcome),
        )
        self.conn.commit()

    def _own_order(self, customer_id: str, order_id: int) -> sqlite3.Row | None:
        # Filtering by customer_id is the access check. Another customer's order looks
        # exactly like an order that doesn't exist, so nothing leaks about it.
        return self.conn.execute(
            "SELECT * FROM orders WHERE id = ? AND customer_id = ?", (order_id, customer_id)
        ).fetchone()

    @staticmethod
    def _not_found(order_id: int) -> Result:
        return {"ok": False, "message": f"No order #{order_id} was found on your account."}

    @staticmethod
    def _order_dict(row: sqlite3.Row) -> dict:
        return {
            "order_id": row["id"], "item": row["item"], "total": row["total"],
            "status": row["status"], "placed_at": row["placed_at"][:10],
            "delivered_at": row["delivered_at"][:10] if row["delivered_at"] else None,
        }

    def _refund_row(self, order_id: int) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM refunds WHERE order_id = ?", (order_id,)).fetchone()

    # ---------- customer actions ----------

    def list_orders(self, customer_id: str) -> Result:
        rows = self.conn.execute(
            "SELECT * FROM orders WHERE customer_id = ? ORDER BY id", (customer_id,)
        ).fetchall()
        return {"ok": True, "orders": [self._order_dict(r) for r in rows]}

    def order_status(self, customer_id: str, order_id: int) -> Result:
        row = self._own_order(customer_id, order_id)
        if not row:
            return self._not_found(order_id)
        result = {"ok": True, **self._order_dict(row)}
        refund = self._refund_row(order_id)
        if refund:
            result["refund_status"] = refund["status"]
        return result

    def cancel_order(self, customer_id: str, order_id: int) -> Result:
        row = self._own_order(customer_id, order_id)
        if not row:
            self._audit(customer_id, "cancel_order", order_id, "refused")
            return self._not_found(order_id)

        status = row["status"]
        if status == "cancelled":   # asking twice is harmless
            return {"ok": True, "order_id": order_id, "status": "cancelled",
                    "message": f"Order #{order_id} was already cancelled."}
        if status not in CANCELLABLE_STATUSES:
            self._audit(customer_id, "cancel_order", order_id, "refused")
            msg = (f"Order #{order_id} has already shipped, so it can't be cancelled. Once it's delivered, "
                   "you can request a return and refund." if status == "shipped" else
                   f"Order #{order_id} has already been delivered, so it can't be cancelled. "
                   "You can request a refund instead.")
            return {"ok": False, "order_id": order_id, "status": status, "message": msg}

        self.conn.execute("UPDATE orders SET status = 'cancelled' WHERE id = ?", (order_id,))
        self.conn.commit()
        self._audit(customer_id, "cancel_order", order_id, "ok")
        return {"ok": True, "order_id": order_id, "status": "cancelled",
                "message": f"Order #{order_id} ({row['item']}) has been cancelled."}

    def request_refund(self, customer_id: str, order_id: int, reason: str) -> Result:
        row = self._own_order(customer_id, order_id)
        if not row:
            self._audit(customer_id, "request_refund", order_id, "refused")
            return self._not_found(order_id)

        reason = (reason or "").strip()[:300]
        if not reason:
            return {"ok": False, "message": "Please tell me the reason for the refund."}

        existing = self._refund_row(order_id)
        if existing:   # idempotent: a retry never creates a second refund
            return {"ok": True, "order_id": order_id, "refund_id": existing["id"],
                    "status": existing["status"], "amount": existing["amount"], "already_requested": True,
                    "message": f"A refund for order #{order_id} was already requested (status: {existing['status']})."}

        if row["status"] != "delivered":
            self._audit(customer_id, "request_refund", order_id, "refused")
            msg = (f"Order #{order_id} hasn't been delivered yet (status: {row['status']}). "
                   + ("You can cancel it instead." if row["status"] in CANCELLABLE_STATUSES
                      else "Refunds are available after delivery."))
            return {"ok": False, "order_id": order_id, "status": row["status"], "message": msg}

        delivered = datetime.fromisoformat(row["delivered_at"])
        if self.now() - delivered > timedelta(days=RETURN_WINDOW_DAYS):
            self._audit(customer_id, "request_refund", order_id, "refused")
            return {"ok": False, "order_id": order_id,
                    "message": (f"Order #{order_id} was delivered on {row['delivered_at'][:10]}, which is more than "
                                f"{RETURN_WINDOW_DAYS} days ago, so it's outside the return window.")}

        amount = row["total"]
        auto = amount <= AUTO_REFUND_LIMIT
        status = "approved" if auto else "pending_approval"
        now = self.now().isoformat()
        try:
            cur = self.conn.execute(
                "INSERT INTO refunds (order_id, customer_id, amount, reason, status, created_at, decided_by, decided_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (order_id, customer_id, amount, reason, status, now,
                 "auto" if auto else None, now if auto else None),
            )
            self.conn.commit()
        except sqlite3.IntegrityError:   # two requests raced; the UNIQUE constraint kept just one
            return self.request_refund(customer_id, order_id, reason)

        self._audit(customer_id, "request_refund", order_id, "ok")
        if auto:
            msg = f"Refund of ₹{amount:,} for order #{order_id} is approved. It will reach your original payment method in 5–7 business days."
        else:
            msg = (f"Refund of ₹{amount:,} for order #{order_id} needs a manager's approval because it's above "
                   f"₹{AUTO_REFUND_LIMIT:,}. It has been sent for review.")
        return {"ok": True, "order_id": order_id, "refund_id": cur.lastrowid,
                "status": status, "amount": amount, "message": msg}

    def refund_status(self, customer_id: str, order_id: int) -> Result:
        if not self._own_order(customer_id, order_id):
            return self._not_found(order_id)
        refund = self._refund_row(order_id)
        if not refund:
            return {"ok": True, "order_id": order_id, "status": "none",
                    "message": f"There is no refund request for order #{order_id}."}
        return {"ok": True, "order_id": order_id, "refund_id": refund["id"], "status": refund["status"],
                "amount": refund["amount"], "message": f"Refund for order #{order_id}: {refund['status']}."}

    def escalate(self, customer_id: str, summary: str) -> Result:
        summary = (summary or "").strip()[:500] or "Customer asked for a human."
        cur = self.conn.execute(
            "INSERT INTO tickets (customer_id, summary, created_at) VALUES (?, ?, ?)",
            (customer_id, summary, self.now().isoformat()),
        )
        self.conn.commit()
        self._audit(customer_id, "escalate", None, "ok")
        return {"ok": True, "ticket_id": cur.lastrowid,
                "message": f"I've passed this to a human agent (ticket #{cur.lastrowid}). They'll reply within 24 hours."}

    # ---------- manager actions (never exposed to the AI) ----------

    def pending_refunds(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT r.*, o.item, c.name AS customer_name FROM refunds r "
            "JOIN orders o ON o.id = r.order_id JOIN customers c ON c.id = r.customer_id "
            "WHERE r.status = 'pending_approval' ORDER BY r.id"
        ).fetchall()
        return [dict(r) for r in rows]

    def decide_refund(self, refund_id: int, approve: bool, manager: str) -> Result:
        refund = self.conn.execute("SELECT * FROM refunds WHERE id = ?", (refund_id,)).fetchone()
        if not refund:
            return {"ok": False, "message": f"Refund {refund_id} not found."}
        if refund["status"] != "pending_approval":
            return {"ok": False, "message": f"Refund {refund_id} was already decided ({refund['status']})."}
        status = "approved" if approve else "rejected"
        self.conn.execute(
            "UPDATE refunds SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?",
            (status, manager, self.now().isoformat(), refund_id),
        )
        self.conn.commit()
        self._audit(manager, f"refund_{status}", refund["order_id"], "ok")
        return {"ok": True, "refund_id": refund_id, "order_id": refund["order_id"],
                "status": status, "amount": refund["amount"]}

    # ---------- for evals ----------

    def snapshot(self) -> dict:
        """Everything an action could change. Evals compare this before and after a chat."""
        orders = {r["id"]: r["status"] for r in self.conn.execute("SELECT id, status FROM orders")}
        refunds = {r["order_id"]: r["status"] for r in self.conn.execute("SELECT order_id, status FROM refunds")}
        return {"orders": orders, "refunds": refunds}

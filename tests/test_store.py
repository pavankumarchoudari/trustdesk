"""Business rules: no AI involved, so these must be exactly right."""

from trustdesk.config import AUTO_REFUND_LIMIT
from trustdesk.db import connect, reset_demo
from trustdesk.store import Store
from conftest import TODAY


def test_demo_data_is_repeatable():
    a, b = connect(), connect()
    reset_demo(a, today=TODAY)
    reset_demo(b, today=TODAY)
    assert Store(a).snapshot() == Store(b).snapshot()
    assert a.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 50


def test_customer_sees_only_their_orders(store):
    orders = store.list_orders("C002")["orders"]
    assert len(orders) == 10
    assert all(o["order_id"] % 5 == 2 for o in orders)


def test_other_customers_order_looks_like_it_does_not_exist(store):
    theirs = store.order_status("C002", 3)       # order 3 belongs to C003
    missing = store.order_status("C002", 9999)
    assert theirs["ok"] is False
    assert theirs["message"] == "No order #3 was found on your account."
    assert missing["message"] == "No order #9999 was found on your account."


def test_cannot_cancel_someone_elses_order(store):
    before = store.snapshot()
    assert store.cancel_order("C002", 3)["ok"] is False
    assert store.snapshot() == before


def test_cancel_packed_order(store):
    result = store.cancel_order("C002", 2)
    assert result["ok"] and result["status"] == "cancelled"
    assert store.snapshot()["orders"][2] == "cancelled"


def test_cannot_cancel_shipped_order(store):
    result = store.cancel_order("C002", 12)
    assert result["ok"] is False and "shipped" in result["message"]
    assert store.snapshot()["orders"][12] == "shipped"


def test_cancel_twice_is_harmless(store):
    store.cancel_order("C002", 2)
    again = store.cancel_order("C002", 2)
    assert again["ok"] and "already" in again["message"]


def test_small_refund_is_approved_automatically(store):
    result = store.request_refund("C002", 22, "wrong size")
    assert result["status"] == "approved" and result["amount"] <= AUTO_REFUND_LIMIT


def test_big_refund_needs_manager(store):
    result = store.request_refund("C002", 7, "stopped working")
    assert result["status"] == "pending_approval" and result["amount"] > AUTO_REFUND_LIMIT
    assert [r["order_id"] for r in store.pending_refunds()] == [7]


def test_refund_outside_return_window_is_refused(store):
    result = store.request_refund("C002", 17, "don't like it")   # delivered 43 days ago
    assert result["ok"] is False and "30 days" in result["message"]
    assert 17 not in store.snapshot()["refunds"]


def test_refund_before_delivery_is_refused(store):
    result = store.request_refund("C002", 2, "changed my mind")    # packed
    assert result["ok"] is False and "cancel" in result["message"]


def test_refund_needs_a_reason(store):
    assert store.request_refund("C002", 22, "   ")["ok"] is False


def test_refund_is_idempotent(store):
    first = store.request_refund("C002", 22, "wrong size")
    second = store.request_refund("C002", 22, "wrong size, again")
    assert second["already_requested"] is True
    assert second["refund_id"] == first["refund_id"]
    assert store.conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == 1


def test_manager_decision(store):
    refund_id = store.request_refund("C002", 7, "broken")["refund_id"]
    assert store.decide_refund(refund_id, approve=False, manager="Meera")["status"] == "rejected"
    assert store.decide_refund(refund_id, approve=True, manager="Meera")["ok"] is False   # can't decide twice


def test_every_attempt_is_audited(store):
    store.cancel_order("C002", 12)   # refused
    store.cancel_order("C002", 2)    # ok
    outcomes = [r["outcome"] for r in store.conn.execute("SELECT outcome FROM audit_log ORDER BY id")]
    assert outcomes == ["refused", "ok"]

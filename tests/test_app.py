"""The web app end to end, with the fake model (no API keys needed)."""

import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_FAKE_LLM", "1")
    monkeypatch.setenv("TRUSTDESK_DB", str(tmp_path / "t.db"))
    monkeypatch.setenv("CHECKPOINT_DB", str(tmp_path / "c.db"))
    monkeypatch.setenv("EVALS_RESULTS_DIR", str(tmp_path / "results"))
    import trustdesk.app as app_module
    importlib.reload(app_module)   # pick up the env vars above
    with TestClient(app_module.app) as c:
        yield c


def session(client, customer="C002"):
    return client.post("/api/session", json={"customer_id": customer}).json()["thread_id"]


def test_pages_load(client):
    for path in ["/", "/manager", "/evals", "/static/style.css", "/health"]:
        assert client.get(path).status_code == 200, path


def test_chat_and_feedback(client):
    t = session(client)
    view = client.post("/api/chat", json={"thread_id": t, "message": "cancel order 2"}).json()
    assert view["status"] == "ready"
    assert view["messages"][-1]["text"].startswith("Order #2")
    assert client.post("/api/feedback", json={"thread_id": t, "turn": 2, "score": -1}).json()["ok"]
    assert client.get("/api/evals").json()["live"]["thumbs_down"] == 1


def test_unknown_session_is_rejected(client):
    assert client.post("/api/chat", json={"thread_id": "nope", "message": "hi"}).status_code == 404


def test_refund_approval_flow(client):
    t = session(client)
    view = client.post("/api/chat", json={"thread_id": t, "message": "refund order 7 because it broke"}).json()
    assert view["status"] == "waiting_approval"
    # the customer can't chat while waiting
    assert client.post("/api/chat", json={"thread_id": t, "message": "hello?"}).status_code == 409

    pending = client.get("/api/manager/pending").json()
    assert pending[0]["order_id"] == 7 and pending[0]["customer_said"]
    client.post("/api/manager/decide", json={"refund_id": pending[0]["id"], "approve": True, "manager": "Meera"})

    view = client.get(f"/api/chat/{t}").json()
    assert view["status"] == "ready" and "approved" in view["messages"][-1]["text"]
    assert client.get("/api/manager/pending").json() == []


def test_export_for_online_evals(client):
    t = session(client)
    client.post("/api/chat", json={"thread_id": t, "message": "where is order 12"})
    data = client.get("/api/manager/export").json()
    assert data["conversations"][0]["thread_id"] == t


def test_reset_demo(client):
    t = session(client)
    client.post("/api/chat", json={"thread_id": t, "message": "cancel order 2"})
    client.post("/api/reset")
    orders = client.get(f"/api/chat/{t}").json()["orders"]
    assert next(o for o in orders if o["order_id"] == 2)["status"] == "packed"

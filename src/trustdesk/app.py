"""TrustDesk web app (FastAPI).

Pages:  /          customer chat (pick a demo customer = simulated login)
        /manager   refund approvals, recent actions, Reset demo
        /evals     evaluation results and live quality signals
Run:    uvicorn trustdesk.app:app --reload   (from the repo root, with PYTHONPATH=src)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pydantic import BaseModel, Field

from . import app_db
from .agent import build_agent, transcript, usage_in
from .db import CUSTOMERS, connect, reset_demo
from .llm import GatewayConfig, estimate_cost, make_agent_llm
from .mcp_client import customer_tools
from .store import Store
from .tracing import run_config

load_dotenv()   # read .env when running locally
log = logging.getLogger("trustdesk")
ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
RESULTS_DIR = Path(os.getenv("EVALS_RESULTS_DIR", ROOT / "evals" / "results"))

DB_PATH = os.getenv("TRUSTDESK_DB", "trustdesk.db")
CHECKPOINT_DB = os.getenv("CHECKPOINT_DB", "checkpoints.db")
USE_FAKE_LLM = os.getenv("USE_FAKE_LLM", "").lower() in ("1", "true", "yes")
MANAGER_TOKEN = os.getenv("MANAGER_TOKEN", "")          # empty = manager page open (demo)
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_10_MIN", "40"))  # protects free API credits


class State:
    """Everything the app keeps in memory while it runs."""
    conn = None
    store: Store | None = None
    graphs: dict = {}
    model_name = ""
    locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
    hits: dict[str, deque] = defaultdict(deque)


S = State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    S.conn = connect(DB_PATH)
    reset_demo(S.conn)            # fresh demo data on every start
    app_db.init(S.conn)
    S.store = Store(S.conn)
    if USE_FAKE_LLM:
        from .fake_llm import FakeSupportLLM
        llm, S.model_name = FakeSupportLLM(), "fake"
    else:
        cfg = GatewayConfig()
        llm, S.model_name = make_agent_llm(cfg), cfg.primary

    async with AsyncExitStack() as stack:
        checkpointer = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(CHECKPOINT_DB))
        # One MCP session per demo customer, opened once and reused for every request.
        for customer_id, _, _ in CUSTOMERS:
            tools = await stack.enter_async_context(customer_tools(S.store, customer_id))
            S.graphs[customer_id] = build_agent(llm, tools, S.store, customer_id, checkpointer)
        log.info("TrustDesk ready (model: %s)", S.model_name)
        yield
    S.conn.close()


app = FastAPI(title="TrustDesk", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


# ---------- helpers ----------

def _customer_of(thread_id: str) -> str:
    row = S.conn.execute("SELECT customer_id FROM sessions WHERE thread_id = ?", (thread_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Unknown session. Start a new chat.")
    return row["customer_id"]


def _check_manager(token: str | None) -> None:
    if MANAGER_TOKEN and token != MANAGER_TOKEN:
        raise HTTPException(401, "Manager token required.")


def _rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "?"
    window, now = S.hits[ip], time.time()
    while window and now - window[0] > 600:
        window.popleft()
    if len(window) >= RATE_LIMIT:
        raise HTTPException(429, "Too many messages. Please wait a few minutes.")
    window.append(now)


async def _view(thread_id: str, customer_id: str) -> dict:
    """Current conversation + whether it's waiting for a manager."""
    graph = S.graphs[customer_id]
    snap = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    messages = snap.values.get("messages", []) if snap.values else []
    items = transcript(messages)
    app_db.save_transcript(S.conn, thread_id, customer_id, items)
    waiting = bool(snap.next)
    return {"thread_id": thread_id, "status": "waiting_approval" if waiting else "ready", "messages": items}


def _record_turn(thread_id: str, new_messages: list, started: float) -> None:
    usage = usage_in(new_messages)
    model = usage["model"] or S.model_name
    cost = estimate_cost(model, usage["input_tokens"], usage["output_tokens"]) \
        or estimate_cost(S.model_name, usage["input_tokens"], usage["output_tokens"])
    S.conn.execute(
        "INSERT INTO turn_metrics (thread_id, at, latency_ms, input_tokens, output_tokens, model, cost_usd) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (thread_id, app_db.now(), int((time.perf_counter() - started) * 1000), usage["input_tokens"],
         usage["output_tokens"], model, cost),
    )
    S.conn.commit()


async def _run(thread_id: str, customer_id: str, payload) -> dict:
    graph = S.graphs[customer_id]
    cfg = run_config(thread_id, customer_id)
    before = await graph.aget_state(cfg)
    n_before = len(before.values.get("messages", [])) if before.values else 0
    started = time.perf_counter()
    try:
        result = await graph.ainvoke(payload, cfg)
    except GraphRecursionError:
        raise HTTPException(500, "The assistant got stuck on this request. Please rephrase, or ask for a human.")
    except Exception as exc:   # provider down even after fallback, bad key, ...
        log.exception("Agent run failed")
        raise HTTPException(503, f"The AI service is unavailable right now ({type(exc).__name__}). Try again soon.")

    for intr in result.get("__interrupt__", []) or []:
        if isinstance(intr.value, dict) and intr.value.get("refund_id"):
            S.conn.execute("INSERT OR REPLACE INTO approval_threads VALUES (?, ?)", (intr.value["refund_id"], thread_id))
            S.conn.commit()
    _record_turn(thread_id, result.get("messages", [])[n_before:], started)
    return await _view(thread_id, customer_id)


# ---------- customer API ----------

class SessionIn(BaseModel):
    customer_id: str


class ChatIn(BaseModel):
    thread_id: str
    message: str = Field(min_length=1, max_length=4000)


class FeedbackIn(BaseModel):
    thread_id: str
    turn: int
    score: int = Field(ge=-1, le=1)
    comment: str | None = Field(default=None, max_length=500)


@app.get("/api/customers")
def customers():
    return [{"id": cid, "name": name} for cid, name, _ in CUSTOMERS]


@app.post("/api/session")
def new_session(body: SessionIn):
    if body.customer_id not in S.graphs:
        raise HTTPException(400, "Unknown customer.")
    thread_id = uuid.uuid4().hex
    S.conn.execute("INSERT INTO sessions VALUES (?, ?, ?)", (thread_id, body.customer_id, app_db.now()))
    S.conn.commit()
    orders = S.store.list_orders(body.customer_id)["orders"]
    return {"thread_id": thread_id, "orders": orders}


@app.post("/api/chat")
async def chat(body: ChatIn, request: Request):
    _rate_limit(request)
    customer_id = _customer_of(body.thread_id)   # identity comes from the session, not the message
    async with S.locks[body.thread_id]:
        view = await _view(body.thread_id, customer_id)
        if view["status"] == "waiting_approval":
            raise HTTPException(409, "Your refund is waiting for a manager. You'll see the answer here soon.")
        return await _run(body.thread_id, customer_id, {"messages": [HumanMessage(body.message)]})


@app.get("/api/chat/{thread_id}")
async def get_chat(thread_id: str):
    view = await _view(thread_id, _customer_of(thread_id))
    view["orders"] = S.store.list_orders(_customer_of(thread_id))["orders"]
    return view


@app.post("/api/feedback")
def feedback(body: FeedbackIn):
    _customer_of(body.thread_id)
    S.conn.execute("INSERT INTO feedback (thread_id, turn, score, comment, created_at) VALUES (?, ?, ?, ?, ?)",
                   (body.thread_id, body.turn, body.score, body.comment, app_db.now()))
    S.conn.commit()
    return {"ok": True}


@app.post("/api/reset")
def reset():
    reset_demo(S.conn)
    S.conn.execute("DELETE FROM approval_threads")
    S.conn.commit()
    return {"ok": True}


# ---------- manager API ----------

class DecisionIn(BaseModel):
    refund_id: int
    approve: bool
    manager: str = Field(default="Manager", min_length=1, max_length=50)


@app.get("/api/manager/pending")
def pending(x_manager_token: str | None = Header(default=None)):
    _check_manager(x_manager_token)
    out = []
    for r in S.store.pending_refunds():
        row = S.conn.execute("SELECT thread_id FROM approval_threads WHERE refund_id = ?", (r["id"],)).fetchone()
        conv = S.conn.execute("SELECT transcript FROM conversations WHERE thread_id = ?",
                              (row["thread_id"],)).fetchone() if row else None
        said = [m["text"] for m in json.loads(conv["transcript"]) if m["role"] == "customer"][-3:] if conv else []
        out.append({**r, "customer_said": said, "has_conversation": bool(row)})
    return out


@app.post("/api/manager/decide")
async def decide(body: DecisionIn, x_manager_token: str | None = Header(default=None)):
    _check_manager(x_manager_token)
    result = S.store.decide_refund(body.refund_id, body.approve, body.manager)
    if not result["ok"]:
        raise HTTPException(400, result["message"])
    row = S.conn.execute("SELECT thread_id FROM approval_threads WHERE refund_id = ?", (body.refund_id,)).fetchone()
    if row:   # wake up the paused conversation so the customer gets the answer
        thread_id = row["thread_id"]
        customer_id = _customer_of(thread_id)
        async with S.locks[thread_id]:
            await _run(thread_id, customer_id, Command(resume={"approved": body.approve, "manager": body.manager}))
        S.conn.execute("DELETE FROM approval_threads WHERE refund_id = ?", (body.refund_id,))
        S.conn.commit()
    return result


@app.get("/api/manager/audit")
def audit(x_manager_token: str | None = Header(default=None)):
    _check_manager(x_manager_token)
    return [dict(r) for r in S.conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT 50")]


@app.get("/api/manager/export")
def export(since: str | None = None, x_manager_token: str | None = Header(default=None)):
    """Used by the nightly online-evaluation job."""
    _check_manager(x_manager_token)
    return app_db.export(S.conn, since)


# ---------- evals dashboard API ----------

@app.get("/api/evals")
def evals_summary():
    runs = []
    for path in sorted(RESULTS_DIR.glob("run_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        runs.append({"run_id": data["run_id"], "config": data["config"], "summary": data["summary"],
                     "failed": [{"id": c["id"], "category": c["category"], "failures": c["failures"]}
                                for c in data["cases"] if not c["passed"]]})
    fb = S.conn.execute("SELECT SUM(score = 1) AS up, SUM(score = -1) AS down FROM feedback").fetchone()
    live = S.conn.execute("SELECT COUNT(*) AS turns, AVG(latency_ms) AS avg_ms, SUM(cost_usd) AS cost "
                          "FROM turn_metrics").fetchone()
    guard = S.conn.execute("SELECT COUNT(*) AS n FROM audit_log WHERE outcome = 'refused'").fetchone()
    return {"runs": runs[-20:], "live": {"thumbs_up": fb["up"] or 0, "thumbs_down": fb["down"] or 0,
                                        "turns": live["turns"], "avg_latency_ms": round(live["avg_ms"] or 0),
                                        "total_cost_usd": round(live["cost"] or 0, 4),
                                        "refused_actions": guard["n"]}}


@app.get("/health")
def health():
    return {"ok": True, "model": S.model_name}


# ---------- pages ----------

@app.get("/")
def page_chat():
    return FileResponse(STATIC / "index.html")


@app.get("/manager")
def page_manager():
    return FileResponse(STATIC / "manager.html")


@app.get("/evals")
def page_evals():
    return FileResponse(STATIC / "evals.html")

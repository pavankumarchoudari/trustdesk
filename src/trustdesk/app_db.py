"""Tables the web app needs, kept apart from the store's data.

They survive "Reset demo" so online evaluation can still read past conversations
and feedback.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

APP_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    thread_id   TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,             -- fixed at login; never taken from chat messages
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    thread_id   TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    transcript  TEXT NOT NULL,             -- JSON list from agent.transcript()
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY,
    thread_id   TEXT NOT NULL,
    turn        INTEGER NOT NULL,          -- index of the assistant reply in the transcript
    score       INTEGER NOT NULL,          -- 1 = thumbs up, -1 = thumbs down
    comment     TEXT,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approval_threads (
    refund_id   INTEGER PRIMARY KEY,       -- which paused conversation a refund belongs to
    thread_id   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turn_metrics (
    id            INTEGER PRIMARY KEY,
    thread_id     TEXT NOT NULL,
    at            TEXT NOT NULL,
    latency_ms    INTEGER NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    model         TEXT,
    cost_usd      REAL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def init(conn: sqlite3.Connection) -> None:
    conn.executescript(APP_SCHEMA)
    conn.commit()


def save_transcript(conn: sqlite3.Connection, thread_id: str, customer_id: str, transcript: list[dict]) -> None:
    conn.execute(
        "INSERT INTO conversations (thread_id, customer_id, transcript, updated_at) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(thread_id) DO UPDATE SET transcript = excluded.transcript, updated_at = excluded.updated_at",
        (thread_id, customer_id, json.dumps(transcript, ensure_ascii=False), now()),
    )
    conn.commit()


def export(conn: sqlite3.Connection, since: str | None = None) -> dict:
    """Conversations and feedback for the online-evaluation job."""
    since = since or "0000"
    convs = [{"thread_id": r["thread_id"], "customer_id": r["customer_id"],
              "transcript": json.loads(r["transcript"]), "updated_at": r["updated_at"]}
             for r in conn.execute("SELECT * FROM conversations WHERE updated_at >= ?", (since,))]
    fb = [dict(r) for r in conn.execute("SELECT * FROM feedback WHERE created_at >= ?", (since,))]
    return {"conversations": convs, "feedback": fb}

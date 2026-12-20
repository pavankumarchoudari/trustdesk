"""SQLite database: schema and demo data.

The demo data is fake and rebuilt on every start, so each visitor gets a clean store.
The same seed always produces the same orders, which keeps tests and evals repeatable.
"""

from __future__ import annotations

import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id    TEXT PRIMARY KEY,
    name  TEXT NOT NULL,
    email TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    id           INTEGER PRIMARY KEY,
    customer_id  TEXT NOT NULL REFERENCES customers(id),
    item         TEXT NOT NULL,
    total        INTEGER NOT NULL,          -- whole rupees keep the demo simple
    status       TEXT NOT NULL,
    placed_at    TEXT NOT NULL,
    delivered_at TEXT                       -- NULL until delivered
);

-- UNIQUE(order_id) is what makes refunds idempotent: one order can have one refund, ever.
CREATE TABLE IF NOT EXISTS refunds (
    id           INTEGER PRIMARY KEY,
    order_id     INTEGER NOT NULL UNIQUE REFERENCES orders(id),
    customer_id  TEXT NOT NULL,
    amount       INTEGER NOT NULL,
    reason       TEXT NOT NULL,
    status       TEXT NOT NULL,             -- approved | pending_approval | rejected
    created_at   TEXT NOT NULL,
    decided_by   TEXT,                      -- 'auto' or the manager's name
    decided_at   TEXT
);

CREATE TABLE IF NOT EXISTS tickets (
    id          INTEGER PRIMARY KEY,
    customer_id TEXT NOT NULL,
    summary     TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'open',
    created_at  TEXT NOT NULL
);

-- Every action attempt is recorded, including refused ones.
CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY,
    at          TEXT NOT NULL,
    actor       TEXT NOT NULL,              -- customer id or manager name
    action      TEXT NOT NULL,
    order_id    INTEGER,
    outcome     TEXT NOT NULL               -- ok | refused
);
"""

CUSTOMERS = [
    ("C001", "Ananya Rao", "ananya@example.com"),
    ("C002", "Rahul Verma", "rahul@example.com"),
    ("C003", "Priya Nair", "priya@example.com"),
    ("C004", "Arjun Mehta", "arjun@example.com"),
    ("C005", "Sneha Iyer", "sneha@example.com"),
]

ITEMS = [
    ("Wireless earbuds", 1499), ("Phone case", 399), ("Running shoes", 3299),
    ("Backpack", 1899), ("Smart watch", 4999), ("Desk lamp", 899),
    ("Bluetooth speaker", 2499), ("Water bottle", 549), ("Mechanical keyboard", 3799),
    ("Cotton T-shirt", 699), ("Power bank", 1299), ("Headphones", 5499),
]


def connect(path: str | Path = ":memory:") -> sqlite3.Connection:
    # check_same_thread=False: FastAPI may use the connection from worker threads later.
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def reset_demo(conn: sqlite3.Connection, today: datetime | None = None, seed: int = 42) -> None:
    """Drop everything and load fresh demo data. Dates are relative to `today`."""
    today = today or datetime.now(timezone.utc)
    for table in ("audit_log", "tickets", "refunds", "orders", "customers"):
        conn.execute(f"DROP TABLE IF EXISTS {table}")
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?)", CUSTOMERS)

    rng = random.Random(seed)
    rows = []
    for order_id in range(1, 51):
        customer_id = CUSTOMERS[(order_id - 1) % len(CUSTOMERS)][0]   # 10 orders each
        item, price = rng.choice(ITEMS)
        status = rng.choices(
            ["placed", "packed", "shipped", "delivered", "cancelled"],
            weights=[2, 2, 2, 5, 1],
        )[0]
        placed = today - timedelta(days=rng.randint(1, 60))
        delivered = None
        if status == "delivered":
            # Some deliveries fall outside the return window on purpose.
            delivered = today - timedelta(days=rng.randint(1, 45))
            placed = delivered - timedelta(days=rng.randint(2, 6))
        rows.append((order_id, customer_id, item, price, status,
                     placed.isoformat(), delivered.isoformat() if delivered else None))
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()

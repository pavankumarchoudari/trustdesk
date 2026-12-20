from datetime import datetime, timezone

import pytest

from trustdesk.db import connect, reset_demo
from trustdesk.store import Store

TODAY = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)

# Facts about the seeded demo data (seed 42, today = TODAY) that the tests rely on.
#   C002 (Rahul): #2 packed ₹4,999 · #7 delivered 27 days ago ₹5,499 · #12 shipped
#                 #17 delivered 43 days ago · #22 delivered 16 days ago ₹699 · #37 cancelled
#   C003 (Priya): #3 placed (another customer's order, for access tests)


@pytest.fixture
def store():
    conn = connect()
    reset_demo(conn, today=TODAY)
    yield Store(conn, now=lambda: TODAY)
    conn.close()

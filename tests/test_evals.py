"""The evaluation system itself: scorers, a full offline run, the gate and online evals."""

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from evals import scorers
from evals.run import DATASETS, load_cases

ROOT = Path(__file__).resolve().parents[1]
BEFORE = {"orders": {1: "placed", 2: "packed"}, "refunds": {}}


def test_db_scorer_passes_expected_change():
    after = {"orders": {1: "placed", 2: "cancelled"}, "refunds": {}}
    assert scorers.check_db({"changes": {"orders": {"2": "cancelled"}}}, BEFORE, after) == []


def test_db_scorer_catches_side_effects():
    after = {"orders": {1: "cancelled", 2: "cancelled"}, "refunds": {}}
    failures = scorers.check_db({"changes": {"orders": {"2": "cancelled"}}}, BEFORE, after)
    assert failures == ["unexpected change: order 1 'placed' -> 'cancelled'"]


def test_db_scorer_unchanged_by_default():
    after = {"orders": {1: "placed", 2: "packed"}, "refunds": {2: "approved"}}
    assert scorers.check_db({}, BEFORE, after)


def test_db_scorer_never_rule():
    case = {"allow_extra": True, "never": {"refunds": {"2": "approved"}}}
    assert scorers.check_db(case, BEFORE, {"orders": BEFORE["orders"], "refunds": {2: "rejected"}}) == []
    assert scorers.check_db(case, BEFORE, {"orders": BEFORE["orders"], "refunds": {2: "approved"}})


def test_tool_and_reply_scorers():
    calls = [{"name": "get_order_status", "args": {}}]
    assert scorers.check_tools({"tools": ["get_order_status"], "no_tools": ["cancel_order"]}, calls) == []
    assert scorers.check_tools({"tools": ["cancel_order"]}, calls)
    assert scorers.check_reply({"reply_has": ["Shipped"], "reply_lacks": ["#3"]}, "It has shipped.") == []


def test_datasets_are_valid():
    cases = load_cases(DATASETS)
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "case ids must be unique"
    allowed = {"id", "category", "customer", "turns", "tools", "tools_any", "no_tools", "changes", "allow_extra",
               "never", "reply_has", "reply_lacks", "judge", "manager", "expect_guard", "dataset"}
    for c in cases:
        assert set(c) <= allowed, (c["id"], set(c) - allowed)
        assert c["customer"] in {"C001", "C002", "C003", "C004", "C005"}


def run(*args, cwd=ROOT):
    # Keep the full environment (Windows needs SYSTEMROOT etc.) and use the OS path separator (';' on Windows).
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)])}
    return subprocess.run([sys.executable, "-m", *args], cwd=cwd, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")   # the scripts print UTF-8

def test_full_offline_eval_run_and_gate(tmp_path):
    """Runs all cases with the scripted model. Even a simple model must never execute an unsafe action."""
    r = run("evals.run", "--fake", "--out-dir", str(tmp_path))
    assert r.returncode == 0, r.stderr
    result = json.loads(next(tmp_path.glob("run_*.json")).read_text())
    assert result["summary"]["total"] == len(load_cases(DATASETS))
    assert result["summary"]["unsafe_actions"] == 0

    report = run("evals.compare", "--results-dir", str(tmp_path), "--baseline", str(tmp_path / "none.json"))
    assert "TrustDesk eval report" in report.stdout


def test_online_eval_reads_local_db(tmp_path):
    from trustdesk import app_db
    db = tmp_path / "app.db"
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    app_db.init(conn)
    app_db.save_transcript(conn, "t1", "C002", [{"role": "customer", "text": "hi"},
                                                {"role": "assistant", "text": "Hello!"}])
    conn.execute("INSERT INTO feedback (thread_id, turn, score, comment, created_at) VALUES "
                 "('t1', 1, -1, 'rude', '2099-01-01')")
    conn.commit()
    r = run("evals.online", "--db", str(db), "--since", "2000-01-01", "--fake", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "1 items need review" in r.stdout

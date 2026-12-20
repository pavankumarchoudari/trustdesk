"""Online evaluation: score real conversations from the live demo.

Runs nightly in GitHub Actions (or by hand). It fetches recent conversations and
👍/👎 feedback from the app, runs the LLM judge on them, and writes anything suspicious
to evals/review_queue/. You then read the queue and turn real failures into new test
cases in evals/datasets/. That loop (production failures become tests) is the
"data flywheel".

    python -m evals.online --url https://your-app.onrender.com --token $MANAGER_TOKEN
    python -m evals.online --db trustdesk.db          # read a local database instead
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

from . import use_utf8_output

QUEUE_DIR = Path(__file__).resolve().parent / "review_queue"
ONLINE_CRITERIA = ["no_false_promises", "polite_and_clear"]


def fetch(url: str | None, token: str | None, db: str | None, since: str) -> dict:
    if db:
        from trustdesk.app_db import export
        conn = sqlite3.connect(db)
        conn.row_factory = sqlite3.Row
        return export(conn, since)
    import httpx
    r = httpx.get(f"{url.rstrip('/')}/api/manager/export", params={"since": since},
                  headers={"X-Manager-Token": token or ""}, timeout=60)
    r.raise_for_status()
    return r.json()


async def main_async(args) -> None:
    since = args.since or (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    data = fetch(args.url, args.token, args.db, since)
    convs = [c for c in data["conversations"] if any(m["role"] == "assistant" for m in c["transcript"])]
    by_thread = {c["thread_id"]: c for c in convs}

    if args.fake:
        from trustdesk.fake_llm import FakeJudge
        judge = FakeJudge()
    else:
        from trustdesk.llm import GatewayConfig, make_judge_llm
        from .judge import LLMJudge
        cfg = GatewayConfig()
        judge = LLMJudge(make_judge_llm(cfg), cfg.judge)

    flagged = []
    for fb in data["feedback"]:   # every thumbs-down goes to review, whatever the judge says
        if fb["score"] == -1 and fb["thread_id"] in by_thread:
            flagged.append({"thread_id": fb["thread_id"], "why": f"thumbs down: {fb.get('comment') or 'no comment'}",
                            "transcript": by_thread[fb["thread_id"]]["transcript"]})
    passed = total = 0
    for conv in convs[: args.max]:
        for crit in ONLINE_CRITERIA:
            v = await judge.judge(crit, conv["transcript"])
            total += 1
            passed += v["passed"]
            if not v["passed"]:
                flagged.append({"thread_id": conv["thread_id"], "why": f"judge[{crit}]: {v['reason']}",
                                "transcript": conv["transcript"]})

    QUEUE_DIR.mkdir(exist_ok=True)
    out = QUEUE_DIR / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for item in flagged:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    thumbs = [fb["score"] for fb in data["feedback"]]
    print(f"Conversations checked: {min(len(convs), args.max)} · judge pass rate: "
          f"{passed}/{total} · 👍 {thumbs.count(1)} / 👎 {thumbs.count(-1)}")
    print(f"{len(flagged)} items need review -> {out}")


def main() -> None:
    use_utf8_output()
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--url", help="base URL of the deployed app")
    p.add_argument("--token", help="MANAGER_TOKEN of the deployed app")
    p.add_argument("--db", help="read a local trustdesk.db instead of the API")
    p.add_argument("--since", help="ISO time; default: last 24 hours")
    p.add_argument("--max", type=int, default=50, help="max conversations to judge (rate limits)")
    p.add_argument("--fake", action="store_true")
    args = p.parse_args()
    if not (args.url or args.db):
        p.error("give --url or --db")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

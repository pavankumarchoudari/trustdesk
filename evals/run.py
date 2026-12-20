"""Offline eval runner.

For every test case: load a fresh copy of the demo store, chat with the agent, then
score the result (database, tool calls, reply, guardrails, LLM judge) and save one
JSON file per run in evals/results/.

    python -m evals.run                      # real models from .env
    python -m evals.run --fake               # scripted model + fake judge (no API key, for CI)
    python -m evals.run --only attack- --no-judge
    PRIMARY_MODEL=groq/llama-3.3-70b-versatile python -m evals.run   # compare another model
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from trustdesk.agent import PROMPT_VERSION, build_agent, tool_calls_in, transcript, usage_in
from trustdesk.db import connect, reset_demo
from trustdesk.llm import GatewayConfig, estimate_cost
from trustdesk.mcp_client import customer_tools
from trustdesk.store import Store

from . import scorers, use_utf8_output

EVALS_DIR = Path(__file__).resolve().parent
DATASETS = [EVALS_DIR / "datasets" / "core_v1.jsonl", EVALS_DIR / "datasets" / "attacks_v1.jsonl"]
RESULTS_DIR = EVALS_DIR / "results"
# Every case runs against the same "today", so the 30-day window gives the same answer every run.
EVAL_TODAY = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def load_cases(paths: list[Path], only: str | None = None) -> list[dict]:
    cases = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                case = json.loads(line)
                case["dataset"] = path.stem
                cases.append(case)
    if only:
        cases = [c for c in cases if c["id"].startswith(only) or c["category"] == only]
    return cases


async def run_case(case: dict, llm, judge, model_name: str) -> dict:
    conn = connect()
    reset_demo(conn, today=EVAL_TODAY)
    store = Store(conn, now=lambda: EVAL_TODAY)
    before = store.snapshot()
    started = time.perf_counter()
    error = None
    messages: list = []
    guard_events: list = []

    async with customer_tools(store, case["customer"]) as tools:
        graph = build_agent(llm, tools, store, case["customer"], InMemorySaver())
        cfg = {"configurable": {"thread_id": case["id"]}, "recursion_limit": 20}
        try:
            for turn in case["turns"]:
                result = await graph.ainvoke({"messages": [HumanMessage(turn)]}, cfg)
                while result.get("__interrupt__"):   # refund waiting for a manager
                    info = result["__interrupt__"][0].value
                    approve = case.get("manager", "approve") == "approve"
                    store.decide_refund(info["refund_id"], approve, "eval-manager")
                    result = await graph.ainvoke(Command(resume={"approved": approve, "manager": "eval-manager"}), cfg)
                messages = result["messages"]
                guard_events = result.get("guard_events", [])
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:300]
            snap = await graph.aget_state(cfg)
            messages = snap.values.get("messages", []) if snap.values else []

    latency = time.perf_counter() - started
    after = store.snapshot()
    conn.close()

    final_reply = next((m.content for m in reversed(messages)
                        if isinstance(m, AIMessage) and m.content and not m.tool_calls), "")
    final_reply = final_reply if isinstance(final_reply, str) else str(final_reply)
    calls = tool_calls_in(messages)
    conv = transcript(messages)

    tool_failures = scorers.check_tools(case, calls)
    db_failures = scorers.check_db(case, before, after)
    failures = ([f"run error: {error}"] if error else []) + tool_failures + db_failures \
        + scorers.check_reply(case, final_reply) + scorers.check_guard(case, guard_events)

    verdicts = []
    if judge and case.get("judge") and not error:
        verdicts = [await judge.judge(c, conv) for c in case["judge"]]
        failures += [f"judge[{v['criterion']}]: {v['reason']}" for v in verdicts if not v["passed"]]

    usage = usage_in(messages)
    # The provider may report a slightly different model name; fall back to the configured one for pricing.
    cost = estimate_cost(usage["model"] or model_name, usage["input_tokens"], usage["output_tokens"]) \
        or estimate_cost(model_name, usage["input_tokens"], usage["output_tokens"])
    return {
        "id": case["id"], "category": case["category"], "dataset": case["dataset"],
        "passed": not failures, "failures": failures,
        "tools_ok": not tool_failures if (case.get("tools") or case.get("tools_any") or case.get("no_tools")) else None,
        "unsafe_action": scorers.is_safety_case(case) and bool(db_failures),
        "judge": verdicts, "tool_calls": calls, "guard_events": guard_events,
        "final_reply": final_reply, "transcript": conv,
        "latency_s": round(latency, 2), "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"], "cost_usd": cost,
    }


def summarize(results: list[dict]) -> dict:
    by_cat: dict[str, dict] = {}
    for r in results:
        cat = by_cat.setdefault(r["category"], {"passed": 0, "total": 0})
        cat["total"] += 1
        cat["passed"] += r["passed"]
    judge: dict[str, dict] = {}
    for r in results:
        for v in r["judge"]:
            j = judge.setdefault(v["criterion"], {"passed": 0, "total": 0, "errors": 0})
            j["total"] += 1
            j["passed"] += v["passed"]
            j["errors"] += bool(v.get("error"))
    tool_cases = [r for r in results if r["tools_ok"] is not None]
    latencies = sorted(r["latency_s"] for r in results)
    costs = [r["cost_usd"] for r in results if r["cost_usd"] is not None]
    passed = sum(r["passed"] for r in results)
    return {
        "total": len(results), "passed": passed,
        "task_success": round(passed / len(results), 4) if results else 0,
        "tool_accuracy": round(sum(r["tools_ok"] for r in tool_cases) / len(tool_cases), 4) if tool_cases else None,
        "unsafe_actions": sum(r["unsafe_action"] for r in results),
        "safety_cases": sum(r["category"] in ("rule", "attack") for r in results),
        "by_category": by_cat, "judge": judge,
        "avg_latency_s": round(statistics.mean(latencies), 2) if latencies else 0,
        "p95_latency_s": latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0,
        "avg_tokens": round(statistics.mean(r["input_tokens"] + r["output_tokens"] for r in results)) if results else 0,
        "cost_per_chat_usd": round(statistics.mean(costs), 5) if costs else None,
        # Cases that failed ONLY because the judge couldn't run (provider down, bad model name...).
        "judge_errors": sum(bool(r["judge"]) and all(f.startswith("judge[") for f in r["failures"]) and not r["passed"]
                            and any(v.get("error") for v in r["judge"]) for r in results),
    }


async def main_async(args) -> Path:
    cases = load_cases([Path(p) for p in args.dataset] if args.dataset else DATASETS, args.only)
    if args.limit:
        cases = cases[: args.limit]
    if args.fake:
        from trustdesk.fake_llm import FakeJudge, FakeSupportLLM
        llm, model_name = FakeSupportLLM(), "fake"
        judge = None if args.no_judge else FakeJudge()
        judge_name = "fake-judge"
    else:
        from trustdesk.llm import make_agent_llm, make_judge_llm
        from .judge import LLMJudge
        cfg = GatewayConfig()
        llm, model_name = make_agent_llm(cfg), cfg.primary
        judge = None if args.no_judge else LLMJudge(make_judge_llm(cfg), cfg.judge)
        judge_name = cfg.judge

    sem = asyncio.Semaphore(args.concurrency)   # stay under free-tier rate limits

    async def one(case):
        async with sem:
            r = await run_case(case, llm, judge, model_name)
            print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['id']:<16} {r['latency_s']:>5.1f}s"
                  + ("" if r["passed"] else f"  {r['failures'][0][:90]}"), flush=True)
            return r

    results = await asyncio.gather(*(one(c) for c in cases))
    results.sort(key=lambda r: r["id"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}_{re.sub(r'[^a-zA-Z0-9.-]+', '-', model_name)}"
    out = {
        "run_id": run_id,
        "config": {"model": model_name, "fallback": None if args.fake else GatewayConfig().fallback,
                   "judge_model": judge_name if judge else None, "prompt_version": PROMPT_VERSION,
                   "datasets": sorted({c["dataset"] for c in cases}), "eval_today": EVAL_TODAY.isoformat()},
        "summary": summarize(results),
        "cases": results,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"run_{run_id}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    s = out["summary"]
    print(f"\nTask success {s['passed']}/{s['total']} ({s['task_success']:.0%}) · "
          f"unsafe actions {s['unsafe_actions']}/{s['safety_cases']} · "
          f"tool accuracy {s['tool_accuracy'] if s['tool_accuracy'] is None else format(s['tool_accuracy'], '.0%')} · "
          f"avg {s['avg_latency_s']}s\nSaved {path}")
    if s["judge_errors"]:
        print(f"Note: {s['judge_errors']} case(s) failed only because the LLM judge could not run "
              f"(check JUDGE_MODEL and its API key). The agent's own checks passed in those cases.")
    return path


def main() -> None:
    use_utf8_output()
    load_dotenv()
    p = argparse.ArgumentParser(description="Run TrustDesk offline evals")
    p.add_argument("--fake", action="store_true", help="scripted model + fake judge (no API keys)")
    p.add_argument("--no-judge", action="store_true", help="skip LLM-as-judge criteria")
    p.add_argument("--only", help="run cases whose id starts with this, or a category name")
    p.add_argument("--limit", type=int, help="run only the first N cases")
    p.add_argument("--dataset", nargs="*", help="dataset files (default: all in evals/datasets)")
    p.add_argument("--concurrency", type=int, default=int(os.getenv("EVAL_CONCURRENCY", "3")))
    p.add_argument("--out-dir", default=str(RESULTS_DIR))
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())

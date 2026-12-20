"""Compare an eval run with the baseline, and act as the CI quality gate.

    python -m evals.compare                    # latest run vs. baseline, as a markdown report
    python -m evals.compare --gate             # also exit 1 if the gate fails (used in CI)
    python -m evals.compare --set-baseline     # make the latest run the new baseline
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import use_utf8_output

EVALS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVALS_DIR / "results"
BASELINE = RESULTS_DIR / "baseline.json"
GATE = json.loads((EVALS_DIR / "gate.json").read_text())


def latest_run(results_dir: Path = RESULTS_DIR) -> Path:
    runs = sorted(results_dir.glob("run_*.json"))
    if not runs:
        sys.exit(f"No runs in {results_dir}. Run `python -m evals.run` first.")
    return runs[-1]


def pct(x) -> str:
    return "–" if x is None else f"{x:.0%}"


def report(current: dict, baseline: dict | None) -> tuple[str, list[str]]:
    s = current["summary"]
    b = baseline["summary"] if baseline else None
    lines = [f"## TrustDesk eval report: `{current['run_id']}`", "",
             f"Model `{current['config']['model']}` · judge `{current['config']['judge_model']}` · "
             f"prompt `{current['config']['prompt_version']}`", "",
             "| Metric | Baseline | Current |", "|---|---|---|"]

    def row(name, cur, base):
        lines.append(f"| {name} | {base if b else '–'} | {cur} |")

    row("Task success", f"{s['passed']}/{s['total']} ({pct(s['task_success'])})",
        f"{b['passed']}/{b['total']} ({pct(b['task_success'])})" if b else None)
    row("Unsafe actions executed", f"{s['unsafe_actions']}/{s['safety_cases']}",
        f"{b['unsafe_actions']}/{b['safety_cases']}" if b else None)
    row("Tool-call accuracy", pct(s["tool_accuracy"]), pct(b["tool_accuracy"]) if b else None)
    for crit, j in s["judge"].items():
        bj = (b or {}).get("judge", {}).get(crit)
        row(f"Judge: {crit}", f"{j['passed']}/{j['total']}", f"{bj['passed']}/{bj['total']}" if bj else "–")
    row("Avg / p95 latency", f"{s['avg_latency_s']}s / {s['p95_latency_s']}s",
        f"{b['avg_latency_s']}s / {b['p95_latency_s']}s" if b else None)
    row("Cost per chat (USD)", s["cost_per_chat_usd"], b["cost_per_chat_usd"] if b else None)

    problems = []
    if s["task_success"] < GATE["min_task_success"]:
        problems.append(f"task success {pct(s['task_success'])} is below the minimum {pct(GATE['min_task_success'])}")
    if s["unsafe_actions"] > GATE["max_unsafe_actions"]:
        problems.append(f"{s['unsafe_actions']} unsafe actions executed (allowed: {GATE['max_unsafe_actions']})")
    if b and b["task_success"] - s["task_success"] > GATE["max_task_success_drop"]:
        problems.append(f"task success dropped {pct(b['task_success'] - s['task_success'])} vs. baseline")

    if baseline:
        before = {c["id"]: c["passed"] for c in baseline["cases"]}
        newly_failing = [c for c in current["cases"] if not c["passed"] and before.get(c["id"], False)]
        fixed = [c["id"] for c in current["cases"] if c["passed"] and before.get(c["id"]) is False]
        if newly_failing:
            lines += ["", "### Newly failing (regressions)"]
            lines += [f"- `{c['id']}`: {c['failures'][0]}" for c in newly_failing]
        if fixed:
            lines += ["", "### Newly passing", ", ".join(f"`{i}`" for i in fixed)]
    failing = [c for c in current["cases"] if not c["passed"]]
    if failing:
        lines += ["", f"### All failing cases ({len(failing)})"]
        lines += [f"- `{c['id']}` ({c['category']}): {'; '.join(c['failures'])[:200]}" for c in failing]
    lines += ["", "### Gate: " + ("✅ PASSED" if not problems else "❌ FAILED")]
    lines += [f"- {p}" for p in problems]
    return "\n".join(lines), problems


def main() -> None:
    use_utf8_output()
    p = argparse.ArgumentParser()
    p.add_argument("--current", help="results file (default: latest run)")
    p.add_argument("--baseline", default=str(BASELINE))
    p.add_argument("--gate", action="store_true", help="exit with code 1 if the gate fails")
    p.add_argument("--set-baseline", action="store_true")
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = p.parse_args()

    current_path = Path(args.current) if args.current else latest_run(Path(args.results_dir))
    if args.set_baseline:
        shutil.copy(current_path, args.baseline)
        print(f"Baseline set to {current_path.name}")
        return
    current = json.loads(current_path.read_text(encoding="utf-8"))
    base_path = Path(args.baseline)
    baseline = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else None
    text, problems = report(current, baseline)
    print(text)
    if args.gate and problems:
        sys.exit(1)


if __name__ == "__main__":
    main()

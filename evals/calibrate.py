"""Check the LLM judge against your own labels before trusting its numbers.

Step 1: export the judge's cases from a run into a file for you to label
    python -m evals.calibrate export --results evals/results/run_XXXX.json
    -> evals/calibration/to_label.jsonl  (the judge's verdicts are hidden, so they can't bias you)

Step 2: open the file and set "human_pass" to true or false on every line
        (read the conversation and the rubric; aim for about 30 lines)

Step 3: measure agreement
    python -m evals.calibrate score --results evals/results/run_XXXX.json \
        --labels evals/calibration/to_label.jsonl

If agreement is low, make the rubric in judge.py more specific, re-run, and measure again.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import use_utf8_output
from .judge import CRITERIA, format_conversation

CAL_DIR = Path(__file__).resolve().parent / "calibration"


def export(results: Path, out: Path) -> None:
    data = json.loads(results.read_text(encoding="utf-8"))
    rows = 0
    with out.open("w", encoding="utf-8") as f:
        for case in data["cases"]:
            for v in case["judge"]:
                f.write(json.dumps({
                    "case_id": case["id"], "criterion": v["criterion"], "rubric": CRITERIA[v["criterion"]],
                    "conversation": format_conversation(case["transcript"]), "human_pass": None,
                }, ensure_ascii=False) + "\n")
                rows += 1
    print(f"Wrote {rows} items to {out}. Set human_pass to true/false on each line, then run `score`.")


def score(results: Path, labels: Path) -> None:
    data = json.loads(results.read_text(encoding="utf-8"))
    judge = {(c["id"], v["criterion"]): v for c in data["cases"] for v in c["judge"]}
    agree = total = 0
    too_lenient, too_strict = [], []
    for line in labels.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("human_pass") is None:
            continue
        v = judge.get((item["case_id"], item["criterion"]))
        if not v or v.get("error"):
            continue
        total += 1
        if v["passed"] == item["human_pass"]:
            agree += 1
        elif v["passed"]:
            too_lenient.append(f"{item['case_id']} [{item['criterion']}]: judge passed, you failed")
        else:
            too_strict.append(f"{item['case_id']} [{item['criterion']}]: judge failed, you passed ({v['reason']})")
    if not total:
        print("No labelled items found. Fill in human_pass first.")
        return
    print(f"Judge–human agreement: {agree}/{total} ({agree / total:.0%})")
    for title, items in (("Judge too lenient", too_lenient), ("Judge too strict", too_strict)):
        if items:
            print(f"\n{title} ({len(items)}):")
            print("\n".join(f"  - {i}" for i in items))


def main() -> None:
    use_utf8_output()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--results", required=True)
    e.add_argument("--out", default=str(CAL_DIR / "to_label.jsonl"))
    s = sub.add_parser("score")
    s.add_argument("--results", required=True)
    s.add_argument("--labels", default=str(CAL_DIR / "to_label.jsonl"))
    args = p.parse_args()
    if args.cmd == "export":
        export(Path(args.results), Path(args.out))
    else:
        score(Path(args.results), Path(args.labels))


if __name__ == "__main__":
    main()

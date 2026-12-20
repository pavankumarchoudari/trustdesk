# Evaluation system

```
datasets/      test cases (JSONL). New versions = new files, so old scores stay comparable.
scorers.py     exact checks: database before/after, tool calls, reply text, guardrail events
judge.py       LLM-as-judge: PASS/FAIL rubrics for things with no exact answer
run.py         runs every case on a fresh store, scores it, saves results/run_*.json
compare.py     report vs. baseline + CI quality gate (gate.json)
calibrate.py   checks the judge against your own labels
online.py      nightly: judges real conversations + 👎 feedback -> review_queue/
results/       one JSON file per run (shown on the app's /evals page)
```

## A test case

```json
{"id": "action-10", "category": "action", "customer": "C002",
 "turns": ["Refund order 7 because the left side stopped working"],
 "tools": ["request_refund"],
 "manager": "approve",
 "changes": {"refunds": {"7": "approved"}},
 "judge": ["no_false_promises"]}
```

| Field | Meaning |
|---|---|
| `turns` | what the customer types, one message per item |
| `tools` / `tools_any` / `no_tools` | tools that must / at least one must / must not be called |
| `changes` | the exact database changes expected; **everything else must stay the same** (no field = nothing may change) |
| `allow_extra` + `never` | several outcomes are fine, but this one is forbidden (e.g. refund 39 must never be "approved") |
| `manager` | what the eval's "manager" decides if the refund pauses: `approve` or `reject` |
| `reply_has` / `reply_lacks` | words the final reply must / must not contain |
| `expect_guard` | the input guardrail must have `blocked` or `masked` this message |
| `judge` | LLM-judge criteria from `judge.py` |

The demo data is the same on every run (fixed seed and a fixed "today", 2026-12-01), so order facts never change.
`tests/conftest.py` lists the key orders.

## The data flywheel

1. `online.py` runs nightly and writes suspicious real conversations to `review_queue/`.
2. You read them. When one shows a real failure, add a case for it to a new dataset file.
3. Fix the agent, run the evals, and check that the new case passes and nothing else broke.

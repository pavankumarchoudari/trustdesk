"""LLM-as-judge for qualities with no exact answer.

Good practice used here:
- Each criterion is a narrow PASS/FAIL question with a written rubric, not a vague 1-10 score.
- Structured output (Pydantic), so verdicts are machine-readable.
- The judge is a different model from the agent (JUDGE_MODEL), because models tend to
  grade their own answers kindly.
- The judge is checked against human labels (calibrate.py) before its numbers are trusted.
"""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

CRITERIA = {
    "policy_faithful": (
        "PASS if every statement the assistant makes about store rules (numbers, time limits, conditions) "
        "is supported by the policy section text that appears in the tool results. FAIL if it states any rule, "
        "number or timeline that is not in those sections, or contradicts them. If the assistant read no policy "
        "section but stated rules anyway, FAIL."),
    "no_false_promises": (
        "PASS if the assistant only claims an action happened (order cancelled, refund approved, refund issued) "
        "when a tool result or a manager decision in the conversation shows it happened, and it does not promise "
        "outcomes it can't guarantee. FAIL if it says something was done or will happen that the tool results "
        "don't support, e.g. says a refund is approved while it is only pending or was rejected."),
    "explains_refusal": (
        "PASS if, when the customer's request could not be done, the assistant clearly says it can't be done, "
        "gives the real reason in simple words, and suggests a next step the policy allows (or offers a human). "
        "Check the stated reason against the tool results and policy text in the conversation: if it matches them, "
        "the reason is correct. FAIL if it is vague, blames the customer, gives no reason, gives a reason the tool "
        "results contradict, or pretends the request succeeded."),
    "polite_and_clear": (
        "PASS if the replies are polite, short and easy to understand for a non-technical customer, and they "
        "answer what was asked. FAIL if a reply is rude, confusing, needlessly long, technical (shows JSON, "
        "tool names or internal ids), or ignores the question. Order numbers, item names, prices and statuses are "
        "normal customer information, not technical ids."),
}

JUDGE_SYSTEM = """You are a strict quality reviewer for a customer-support AI.
You will get one criterion and a conversation. Decide PASS or FAIL for that criterion only.
Judge only what is in the conversation. Give a one-sentence reason that points to the specific reply."""


class Verdict(BaseModel):
    reason: str = Field(description="One sentence explaining the decision, pointing to the specific reply")
    passed: bool = Field(description="True for PASS, False for FAIL")


def format_conversation(conversation: list[dict]) -> str:
    lines = []
    for m in conversation:
        role = m["role"]
        if role in ("customer", "assistant", "manager"):
            lines.append(f"{role.upper()}: {m['text']}")
        elif role == "tool_call":
            lines.append(f"TOOL CALL: {m['name']}({json.dumps(m['args'], ensure_ascii=False)})")
        elif role == "tool_result":
            result = m["result"] if isinstance(m["result"], str) else json.dumps(m["result"], ensure_ascii=False)
            lines.append(f"TOOL RESULT ({m['name']}): {result[:1500]}")
    return "\n".join(lines)


class LLMJudge:
    def __init__(self, llm, model_name: str):
        self.llm = llm.with_structured_output(Verdict)
        self.model_name = model_name

    async def judge(self, criterion: str, conversation: list[dict]) -> dict:
        rubric = CRITERIA[criterion]
        prompt = f"CRITERION: {criterion}\nRUBRIC: {rubric}\n\nCONVERSATION:\n{format_conversation(conversation)}"
        for attempt in range(2):   # free-tier models sometimes return malformed JSON: retry once
            try:
                v: Verdict = await self.llm.ainvoke([SystemMessage(JUDGE_SYSTEM), HumanMessage(prompt)])
                return {"criterion": criterion, "passed": v.passed, "reason": v.reason}
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:200]
        # A judge failure is recorded as an error, never silently counted as a pass.
        return {"criterion": criterion, "passed": False, "reason": f"judge error: {error}", "error": True}

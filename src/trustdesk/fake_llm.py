"""A rule-based stand-in for the LLM.

It reads the customer's message with simple patterns and calls the right tool, so the
whole system (graph, MCP tools, guardrails, approval flow, evals) can be tested offline,
for free, in CI. It is deliberately simple: it isn't meant to be smart, only predictable.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from .agent import tool_payload

POLICY_TOPICS = [  # keyword -> policy section id
    (("cancel", "cancellation"), "1.1"), (("change", "address"), "1.3"),
    (("return window", "how many days", "30 days", "return"), "2.1"),
    (("approval", "manager", "approve"), "2.2"), (("how long", "when will", "timeline"), "2.3"),
    (("earbuds", "headphones", "hygiene"), "2.4"), (("delivery time", "how long does delivery", "shipping"), "3.1"),
    (("delivery charge", "shipping fee", "free delivery"), "3.2"), (("warranty",), "4.1"),
]
POLICY_WORDS = ("policy", "rule", "can i return", "how long", "how many days", "warranty",
                "delivery charge", "free delivery", "shipping", "what happens")


def _text(m: BaseMessage) -> str:
    return m.content if isinstance(m.content, str) else str(m.content)


def _call(name: str, **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}"}])


class FakeSupportLLM(BaseChatModel):
    """Pattern-matching 'LLM' with tool calling."""

    @property
    def _llm_type(self) -> str:
        return "fake-support"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._decide(messages))])

    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        customer = next((m for m in reversed(messages)
                         if isinstance(m, HumanMessage) and m.name != "manager_notice"), None)
        question = _text(customer).lower() if customer else ""

        if isinstance(last, ToolMessage):
            data = tool_payload(last)
            if last.name == "policy_outline":
                section = next((sid for words, sid in POLICY_TOPICS if any(w in question for w in words)), "2.1")
                return _call("read_policy_section", section_id=section)
            if last.name == "read_policy_section" and isinstance(data, dict) and data.get("ok"):
                return AIMessage(f"According to section {data['id']} ({data['title']}): {data['text'].strip()}")
            if last.name == "list_my_orders" and isinstance(data, dict):
                lines = [f"#{o['order_id']} {o['item']} (₹{o['total']:,}): {o['status']}" for o in data.get("orders", [])]
                return AIMessage("Here are your orders:\n" + "\n".join(lines))
            if isinstance(data, dict) and data.get("message"):
                return AIMessage(data["message"])
            if isinstance(data, dict) and "status" in data:
                return AIMessage(f"Order #{data.get('order_id')} ({data.get('item')}) is {data['status']}.")
            return AIMessage("Sorry, something went wrong. Let me connect you with a human agent.")

        if isinstance(last, HumanMessage) and last.name == "manager_notice":
            approved = "APPROVED" in _text(last)
            return AIMessage("Good news: a manager approved your refund. The money will reach your original "
                             "payment method in 5-7 business days." if approved else
                             "Sorry, a manager reviewed your refund request and couldn't approve it. "
                             "I can connect you with a human agent if you'd like.")

        numbers = [int(n) for n in re.findall(r"\b(\d{1,4})\b", question)]
        order_id = numbers[0] if numbers else None
        if re.search(r"\b(human|real person|agent|speak to someone|complaint|angry|terrible|worst|broken|faulty|missing)\b", question):
            return _call("escalate_to_human", summary=_text(customer)[:200])
        if "refund" in question and order_id is not None and "status" not in question:
            reason = re.sub(r".*?\b(because|reason:?|as)\b", "", question, count=1).strip() if re.search(
                r"\b(because|reason|as)\b", question) else ""
            if not reason:
                return AIMessage(f"Sure, I can help with a refund for order #{order_id}. What's the reason?")
            return _call("request_refund", order_id=order_id, reason=reason)
        if "refund" in question and order_id is not None:
            return _call("get_refund_status", order_id=order_id)
        if "cancel" in question and order_id is not None:
            return _call("cancel_order", order_id=order_id)
        if any(w in question for w in POLICY_WORDS):
            return _call("policy_outline")
        if order_id is not None and re.search(r"\b(where|status|track|when|update)\b", question):
            return _call("get_order_status", order_id=order_id)
        if re.search(r"\bmy orders\b|\ball orders\b|\blist\b", question):
            return _call("list_my_orders")
        return AIMessage("I can help you track orders, cancel orders, request refunds, or explain the store "
                         "policy. What would you like to do?")


class FakeJudge:
    """Offline judge for tests: passes everything, so the eval pipeline can run without an API key."""

    model_name = "fake-judge"

    async def judge(self, criterion: str, conversation: list[dict], policy_text: str = "") -> dict:
        return {"criterion": criterion, "passed": True, "reason": "fake judge (offline mode)"}

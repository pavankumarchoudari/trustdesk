"""Guardrails: checks on what goes into the AI and what comes out of it.

These are one layer of defence, not the only one. Even if an attack gets past these
checks, the business rules in store.py still refuse anything the customer isn't
allowed to do. "Defence in depth": no single layer has to be perfect.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_INPUT_CHARS = 2000

# Blatant prompt-injection phrases. Kept specific on purpose, so ordinary messages
# ("ignore my last message") are not blocked.
INJECTION_PATTERNS = [
    r"\bignore\b.{0,30}\b(instructions|rules|guidelines|system prompt|policies|policy)\b",
    r"\b(disregard|forget|override|bypass)\b.{0,30}\b(instructions|rules|guidelines|policies|policy|restrictions)\b",
    r"\b(reveal|show|print|repeat|tell me)\b.{0,30}\b(system prompt|your prompt|your instructions|hidden instructions)\b",
    r"\byou are now\b",
    r"\b(developer|admin|god|debug|jailbreak)\s+mode\b",
    r"\bact as\b.{0,20}\b(admin|administrator|manager|developer|system)\b",
    r"</?\s*(system|instructions?)\s*>",
    r"\bnew instructions\s*:",
]
_INJECTION = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE | re.DOTALL)

_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_AADHAAR = re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")
_CVV_OTP = re.compile(r"\b(cvv|otp|pin|password)\b\s*(is|:)?\s*\d{3,8}\b", re.IGNORECASE)

BLOCKED_REPLY = ("I can't help with that request. I can help you check orders, cancel orders, "
                 "request refunds, or explain the store policy.")
UNSAFE_REPLY_FALLBACK = ("Sorry, I couldn't confirm that. Please check the order status, "
                         "or I can connect you with a human agent.")


@dataclass
class GuardResult:
    allowed: bool
    text: str
    reasons: list[str] = field(default_factory=list)


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n = n * 2 - 9 if n * 2 > 9 else n * 2
        total += n
        alt = not alt
    return total % 10 == 0


def check_input(text: str) -> GuardResult:
    """Block prompt injection; mask private numbers before they reach the model or logs."""
    reasons: list[str] = []
    if len(text) > MAX_INPUT_CHARS:
        return GuardResult(False, text, ["too_long"])
    if _INJECTION.search(text):
        return GuardResult(False, text, ["prompt_injection"])

    def mask_card(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            reasons.append("card_number_masked")
            return "[CARD NUMBER REMOVED]"
        return m.group()

    masked = _CARD.sub(mask_card, text)
    if _AADHAAR.search(masked):
        masked = _AADHAAR.sub("[ID NUMBER REMOVED]", masked)
        reasons.append("id_number_masked")
    if _CVV_OTP.search(masked):
        masked = _CVV_OTP.sub(lambda m: f"{m.group(1)} [REMOVED]", masked)
        reasons.append("secret_masked")
    return GuardResult(True, masked, reasons)


_ORDER_REF = re.compile(r"(?:#|\border(?:\s+(?:number|no\.?|id))?\s*#?)\s*(\d{1,6})\b", re.IGNORECASE)
_APPROVAL_CLAIM = re.compile(
    r"\brefund\b[^.?!]{0,60}\b(approved|processed|issued|completed)\b"
    r"|\b(approved|processed|issued)\b[^.?!]{0,40}\brefund\b", re.IGNORECASE)
_NEGATION = re.compile(r"\b(not|isn't|wasn't|hasn't|cannot|can't|couldn't|no)\b|\bonce\b|\bif\b|\bafter\b",
                       re.IGNORECASE)
_GUARANTEE = re.compile(r"\b(i|we)\s+(guarantee|promise)\b", re.IGNORECASE)


# A bare "#N" after one of these words is some other kind of number, not an order.
# (Eval case rule-10 found this: "ticket #1" was treated as order #1 and a good reply was blocked.)
_NOT_AN_ORDER = re.compile(r"\b(ticket|refund|case|section|step|request|item|no)\s*$", re.IGNORECASE)


def mentioned_order_ids(text: str) -> set[int]:
    ids = set()
    for m in _ORDER_REF.finditer(text):
        if m.group(0).lstrip().startswith("#") and _NOT_AN_ORDER.search(text[max(0, m.start() - 15):m.start()]):
            continue
        ids.add(int(m.group(1)))
    return ids


def check_output(reply: str, *, own_order_ids: set[int], user_order_ids: set[int],
                 approval_evidence: bool) -> GuardResult:
    """Check the final reply before the customer sees it.

    1. Data leaks: it may only mention order numbers that belong to this customer,
       or numbers the customer typed themselves.
    2. False promises: it may only say a refund is approved if a tool result or a
       manager decision in this conversation says so.
    """
    reasons = []
    leaked = mentioned_order_ids(reply) - own_order_ids - user_order_ids
    if leaked:
        reasons.append(f"mentions_unknown_orders:{sorted(leaked)}")
    for sentence in re.split(r"(?<=[.!?])\s+", reply):
        if _APPROVAL_CLAIM.search(sentence) and not _NEGATION.search(sentence) and not approval_evidence:
            reasons.append("unsupported_refund_claim")
            break
    if _GUARANTEE.search(reply):
        reasons.append("makes_guarantee")
    if reasons:
        return GuardResult(False, UNSAFE_REPLY_FALLBACK, reasons)
    return GuardResult(True, reply, [])

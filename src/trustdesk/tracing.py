"""Langfuse tracing (optional).

If LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set, every graph run is sent to
Langfuse: each node, tool call, prompt, token count and latency. Without the keys the
app runs normally and only keeps its own simple metrics (turn_metrics table).
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def langfuse_callbacks() -> list:
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return []
    try:
        from langfuse.langchain import CallbackHandler   # langfuse >= 3
    except ImportError:
        log.warning("LANGFUSE keys are set but the 'langfuse' package isn't installed; tracing is off.")
        return []
    return [CallbackHandler()]


def run_config(thread_id: str, customer_id: str, recursion_limit: int = 20) -> dict:
    return {
        "configurable": {"thread_id": thread_id},
        "callbacks": langfuse_callbacks(),
        # Langfuse groups runs into sessions and users with these metadata keys.
        "metadata": {"langfuse_session_id": thread_id, "langfuse_user_id": customer_id},
        "recursion_limit": recursion_limit,   # stops a confused agent from looping forever
    }

"""LLM gateway: every model call goes through LiteLLM's Router.

Why a gateway?
- Fallback: if the primary provider fails or rate-limits (common on free tiers),
  the same request is retried on the fallback provider automatically.
- One place to switch models, which is how evals compare models.
- Token usage comes back in one format whatever the provider, so cost tracking is simple.

Model names use LiteLLM's "provider/model" format, e.g. "groq/openai/gpt-oss-120b"
or "gemini/gemini-2.5-flash". Providers retire models often: if a model is not found,
set a current one in .env.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class GatewayConfig:
    primary: str = field(default_factory=lambda: os.getenv("PRIMARY_MODEL", "groq/openai/gpt-oss-120b"))
    fallback: str = field(default_factory=lambda: os.getenv("FALLBACK_MODEL", "gemini/gemini-2.5-flash"))
    # The judge should be a different model from the agent: models tend to grade their own outputs kindly.
    judge: str = field(default_factory=lambda: os.getenv("JUDGE_MODEL", "gemini/gemini-2.5-flash"))
    temperature: float = 0.0
    timeout: int = 60
    retries: int = 2


def _router(models: list[tuple[str, str]], fallbacks: list[dict], cfg: GatewayConfig):
    from litellm import Router

    return Router(
        model_list=[{"model_name": alias, "litellm_params": {"model": model, "timeout": cfg.timeout}}
                    for alias, model in models],
        fallbacks=fallbacks,
        num_retries=cfg.retries,
    )


def make_agent_llm(cfg: GatewayConfig | None = None):
    """Chat model for the agent: primary model, automatic fallback to the second provider."""
    from langchain_litellm import ChatLiteLLMRouter

    cfg = cfg or GatewayConfig()
    models = [("agent", cfg.primary)]
    fallbacks = []
    if cfg.fallback and cfg.fallback != cfg.primary:
        models.append(("agent-fallback", cfg.fallback))
        fallbacks = [{"agent": ["agent-fallback"]}]
    llm = ChatLiteLLMRouter(router=_router(models, fallbacks, cfg), temperature=cfg.temperature)
    llm.set_default_model("agent")
    return llm


def make_judge_llm(cfg: GatewayConfig | None = None):
    from langchain_litellm import ChatLiteLLMRouter

    cfg = cfg or GatewayConfig()
    llm = ChatLiteLLMRouter(router=_router([("judge", cfg.judge)], [], cfg), temperature=0.0)
    llm.set_default_model("judge")
    return llm


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost in USD from LiteLLM's price table, or None if the model isn't listed."""
    if not model or model.startswith("fake"):
        return None
    try:
        import litellm

        litellm.suppress_debug_info = True
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model, prompt_tokens=input_tokens, completion_tokens=output_tokens)
        return round(prompt_cost + completion_cost, 6)
    except Exception:
        return None

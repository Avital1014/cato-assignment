"""
Shared LLM call utility.

Model routing by task difficulty:
  - haiku  → fast extraction / classification (ConversationAgent, StakeholderAgent)
  - sonnet → deep synthesis / reasoning (NegotiationAgent)

Every call returns the raw response text plus a TraceEvent with:
  - full system prompt
  - full user message
  - full LLM response
  - token counts
  - estimated cost in USD
"""
from __future__ import annotations

from functools import lru_cache

import anthropic

from .state import TraceEvent

# Model IDs
HAIKU = "claude-haiku-4-5-20251001"
SONNET = "claude-sonnet-4-6"


@lru_cache(maxsize=1)
def _client() -> anthropic.Anthropic:
    """Single shared client. The SDK's client is thread-safe, so the two
    parallel Haiku agents can share it without contention."""
    return anthropic.Anthropic()

# Pricing per million tokens (input / output) in USD
_PRICING: dict[str, tuple[float, float]] = {
    HAIKU:  (0.80,  4.00),   # $0.80 / M input, $4.00 / M output
    SONNET: (3.00, 15.00),   # $3.00 / M input, $15.00 / M output
}


def _estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    inp_price, out_price = _PRICING.get(model, (3.00, 15.00))
    return round((input_tokens * inp_price + output_tokens * out_price) / 1_000_000, 6)


def call_llm(
    *,
    agent_name: str,
    model: str,
    system: str,
    user_message: str,
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> tuple[str, TraceEvent]:
    """
    Call Claude, return (response_text, TraceEvent).
    The TraceEvent contains the full prompt and response for observability.

    temperature defaults to 0.0: every agent here does grounded, structured work
    (extraction, classification, evidence-cited synthesis) where we want the same
    answer to the same inputs — reproducible briefs and stable evals. Callers can
    override per-call if a more exploratory task is ever added.
    """
    client = _client()
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system,
        messages=[{"role": "user", "content": user_message}],
    )
    raw = response.content[0].text.strip()
    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    cost = _estimate_cost(model, input_tokens, output_tokens)

    trace = TraceEvent(
        event_type="llm_call",
        agent=agent_name,
        model=model,
        prompt=f"SYSTEM:\n{system}\n\nUSER:\n{user_message}",
        response=raw,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost,
        details={
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop_reason": response.stop_reason,
        },
    )
    return raw, trace


def strip_code_fence(text: str) -> str:
    """Remove ```json ... ``` wrappers that Claude sometimes adds."""
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        # parts[0] = '', parts[1] = 'json\n...', parts[2] = ''
        text = parts[1]
        if text.startswith("json"):
            text = text[4:]
    return text.strip()

"""
ConversationAgent — extracts structured findings from Gong + Slack evidence.

Model: claude-haiku (fast, cheap — this is pattern extraction, not reasoning).
Input:  evidence chunks filtered to source_type in {gong, slack}
Output: ConversationFindings with citations grounded in provided chunks only.
"""
from __future__ import annotations

import json

from ..llm import HAIKU, call_llm, strip_code_fence
from ..state import ConversationFindings, EvidenceChunk, Finding, TraceEvent

# ---------------------------------------------------------------------------
# Prompt — tight and specific; no room for hallucination
# ---------------------------------------------------------------------------

SYSTEM = """\
You are a Conversation Intelligence Agent for a B2B SaaS sales team.
Analyze sales call summaries, transcripts, and account-team Slack messages.

Extract findings in these categories:
- buyer_interests: what the buyer explicitly wants or values
- objections: friction, pushback, or unresolved concerns
- urgency_signals: deadline pressure, competitive urgency, internal events
- competitors: any competitor mentioned with context
- action_items: specific commitments or next steps agreed on a call
- ambiguities: conflicting signals between two or more sources

STRICT RULES:
1. ONLY use information present in the provided evidence chunks.
2. Each finding's citations list MUST contain source_ids from the chunks below.
3. Never invent names, dates, quotes, numbers, or facts not in the chunks.
4. confidence: "high" = explicitly stated, "medium" = implied, "low" = inferred or conflicting.
5. If two chunks conflict on the same fact, add an ambiguity finding naming both source_ids.
6. Respond with JSON only — no prose, no markdown fences.

JSON schema:
{
  "buyer_interests":  [{"category":"buyer_interest","description":"...","confidence":"high|medium|low","citations":["source_id"]}],
  "objections":       [...same shape...],
  "urgency_signals":  [...],
  "competitors":      [...],
  "action_items":     [...],
  "ambiguities":      [...]
}\
"""


def _build_evidence_block(chunks: list[EvidenceChunk]) -> str:
    parts = []
    for c in chunks:
        parts.append(f"[{c.source_id} | {c.source_type} | {c.source_file}]\n{c.text}")
    return "\n\n---\n\n".join(parts)


def run(
    opportunity_id: str,
    evidence_chunks: list[EvidenceChunk],
) -> tuple[ConversationFindings, list[TraceEvent]]:

    conv_chunks = [c for c in evidence_chunks if c.source_type in ("gong", "slack")]

    trace_start = TraceEvent(
        event_type="agent_start",
        agent="ConversationAgent",
        details={"opportunity_id": opportunity_id, "chunks_available": len(conv_chunks)},
    )

    if not conv_chunks:
        return ConversationFindings(opportunity_id=opportunity_id), [
            trace_start,
            TraceEvent(event_type="agent_end", agent="ConversationAgent",
                       details={"note": "no conversation evidence available"}),
        ]

    user_message = (
        f"Opportunity: {opportunity_id}\n\n"
        f"Evidence chunks ({len(conv_chunks)} total):\n\n"
        f"{_build_evidence_block(conv_chunks)}"
    )

    raw, llm_trace = call_llm(
        agent_name="ConversationAgent",
        model=HAIKU,
        system=SYSTEM,
        user_message=user_message,
        max_tokens=4096,
    )

    data = json.loads(strip_code_fence(raw))
    findings = ConversationFindings(
        opportunity_id=opportunity_id,
        buyer_interests=[Finding(**f) for f in data.get("buyer_interests", [])],
        objections=[Finding(**f) for f in data.get("objections", [])],
        urgency_signals=[Finding(**f) for f in data.get("urgency_signals", [])],
        competitors=[Finding(**f) for f in data.get("competitors", [])],
        action_items=[Finding(**f) for f in data.get("action_items", [])],
        ambiguities=[Finding(**f) for f in data.get("ambiguities", [])],
    )

    trace_end = TraceEvent(
        event_type="agent_end",
        agent="ConversationAgent",
        details={
            "chunks_used": len(conv_chunks),
            "findings": {k: len(v) for k, v in data.items()},
            "cost_usd": llm_trace.cost_usd,
        },
    )
    return findings, [trace_start, llm_trace, trace_end]

"""
StakeholderAgent — classifies the buying committee from CRM + call evidence.

Model: claude-haiku (classification task — cheap and fast).
Input:  CRM contacts + gong/slack evidence chunks (truncated to top 15)
Output: StakeholderMap with roles, key concerns, gap analysis, citations.
"""
from __future__ import annotations

import json

from ..llm import HAIKU, call_llm, strip_code_fence
from ..state import DealSnapshot, EvidenceChunk, Stakeholder, StakeholderMap, TraceEvent

SYSTEM = """\
You are a Stakeholder Intelligence Agent for a B2B SaaS sales team.
Classify each CRM contact into a buying-committee role and identify gaps.

Roles (pick exactly one per contact):
  economic_buyer | champion | blocker | procurement | legal | technical | unknown

STRICT RULES:
1. Base every classification on the provided CRM data and evidence. Do not invent people.
2. key_concern must be one sentence grounded in the provided data.
3. citations must list source_ids from the evidence that support the classification.
4. If a role is absent from the contacts list, add it to missing_roles.
5. gap_analysis: 2-3 sentences on stakeholder risk for this deal stage.
6. Respond with JSON only — no prose, no markdown fences.

JSON schema:
{
  "stakeholders": [
    {
      "contact_id": "CON-XXXX",
      "full_name": "...",
      "title": "...",
      "role": "economic_buyer|champion|blocker|procurement|legal|technical|unknown",
      "sentiment": "...",
      "influence_level": "...",
      "key_concern": "...",
      "citations": ["source_id"]
    }
  ],
  "missing_roles": ["..."],
  "gap_analysis": "..."
}\
"""


def run(
    opportunity_id: str,
    deal_snapshot: DealSnapshot,
    evidence_chunks: list[EvidenceChunk],
) -> tuple[StakeholderMap, list[TraceEvent]]:

    trace_start = TraceEvent(
        event_type="agent_start",
        agent="StakeholderAgent",
        details={"opportunity_id": opportunity_id, "contacts": len(deal_snapshot.contacts)},
    )

    contacts_block = "\n".join(
        f"- {c.contact_id} | {c.full_name} | {c.title} | "
        f"CRM role: {c.role_in_deal} | influence: {c.influence_level} | "
        f"sentiment: {c.sentiment} | notes: {c.notes}"
        for c in deal_snapshot.contacts
    )

    # Top 15 conversation chunks — enough context without blowing the prompt
    conv_chunks = [c for c in evidence_chunks if c.source_type in ("gong", "slack")][:15]
    evidence_block = "\n\n---\n\n".join(
        f"[{c.source_id}]\n{c.text[:500]}" for c in conv_chunks
    )

    user_message = (
        f"Opportunity: {opportunity_id} — {deal_snapshot.opportunity_name}\n"
        f"Stage: {deal_snapshot.stage} | Account: {deal_snapshot.account_name}\n\n"
        f"CRM Contacts:\n{contacts_block}\n\n"
        f"Evidence (call summaries and messages):\n{evidence_block}"
    )

    raw, llm_trace = call_llm(
        agent_name="StakeholderAgent",
        model=HAIKU,
        system=SYSTEM,
        user_message=user_message,
        max_tokens=3000,
    )

    data = json.loads(strip_code_fence(raw))
    smap = StakeholderMap(
        opportunity_id=opportunity_id,
        stakeholders=[Stakeholder(**s) for s in data.get("stakeholders", [])],
        missing_roles=data.get("missing_roles", []),
        gap_analysis=data.get("gap_analysis", ""),
    )

    trace_end = TraceEvent(
        event_type="agent_end",
        agent="StakeholderAgent",
        details={
            "stakeholders_classified": len(smap.stakeholders),
            "missing_roles": smap.missing_roles,
            "cost_usd": llm_trace.cost_usd,
        },
    )
    return smap, [trace_start, llm_trace, trace_end]

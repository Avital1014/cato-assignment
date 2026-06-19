"""
NegotiationAgent — synthesizes all signals into a prioritized action plan.

Model: claude-sonnet (multi-step reasoning, policy enforcement, synthesis).
Input:  DealSnapshot + ConversationFindings + StakeholderMap + pricing evidence
Output: List[RecommendedAction] + synthesis dict (summary, buyer goals, warnings)
"""
from __future__ import annotations

import json

from ..llm import SONNET, call_llm, strip_code_fence
from ..state import (
    ConversationFindings,
    DealSnapshot,
    EvidenceChunk,
    RecommendedAction,
    StakeholderMap,
    TraceEvent,
)

SYSTEM = """\
You are a Negotiation Strategy Agent for a B2B SaaS enterprise sales team.
Synthesize CRM data, conversation intelligence, and stakeholder analysis into
a prioritized internal action plan for an upcoming negotiation meeting.

APPROVAL POLICY — apply strictly:
- Discount > 10%: needs Deal Desk approval → sensitivity=needs_approval, approval_category=pricing
- Discount > 15%: needs Deal Desk + Sales Leader approval → same flags
- Negative renewal uplift: needs Deal Desk approval → same flags
- Liability cap changes: needs Legal approval → approval_category=legal
- Customer-facing concession language: must not be generated without approved status
  → sensitivity=needs_approval, approval_category=customer_facing
- Low-confidence or conflicting recommendations → approval_category=low_confidence

STRICT GROUNDING RULES:
1. Every rationale must cite the source_id(s) that support it.
2. Do not invent numbers, discount figures, quotes, names, or dates not in the input.
3. If a fact is uncertain, label confidence accordingly and flag it in confidence_warnings.
4. Never generate customer-facing concession language — only internal strategy.

Respond with JSON only — no prose, no markdown fences.

JSON schema:
{
  "executive_summary": "3-4 sentence paragraph about deal state and critical path",
  "negotiation_state": "2-3 sentences on where negotiations stand and key open issues",
  "buyer_goals": ["goal 1", "goal 2", "..."],
  "recommended_actions": [
    {
      "action_id": "ACT-001",
      "priority": "high|medium|low",
      "action": "imperative sentence — what to do",
      "rationale": "why, citing source_ids",
      "owner": "role or name",
      "due_date": "YYYY-MM-DD or null",
      "sensitivity": "standard|needs_approval|restricted",
      "approval_category": null,
      "citations": ["source_id_1", "source_id_2"]
    }
  ],
  "missing_information": ["gap 1", "..."],
  "confidence_warnings": ["warning 1", "..."]
}\
"""


def _format_findings(f: ConversationFindings) -> str:
    sections = {
        "Buyer Interests": f.buyer_interests,
        "Objections": f.objections,
        "Urgency Signals": f.urgency_signals,
        "Competitors": f.competitors,
        "Action Items": f.action_items,
        "Ambiguities": f.ambiguities,
    }
    lines = []
    for label, items in sections.items():
        if items:
            lines.append(f"{label}:")
            for item in items:
                lines.append(
                    f"  [{item.confidence}] {item.description} "
                    f"(src: {', '.join(item.citations)})"
                )
    return "\n".join(lines) or "No conversation findings."


def _format_stakeholders(s: StakeholderMap) -> str:
    lines = [f"Gap Analysis: {s.gap_analysis}"]
    if s.missing_roles:
        lines.append(f"Missing Roles: {', '.join(s.missing_roles)}")
    for st in s.stakeholders:
        lines.append(
            f"  {st.full_name} ({st.title}) | role={st.role} | "
            f"sentiment={st.sentiment} | concern: {st.key_concern}"
        )
    return "\n".join(lines)


def run(
    opportunity_id: str,
    deal_snapshot: DealSnapshot,
    findings: ConversationFindings,
    stakeholder_map: StakeholderMap,
    evidence_chunks: list[EvidenceChunk],
    requires_approval_for: list[str],
) -> tuple[list[RecommendedAction], dict, list[TraceEvent]]:

    trace_start = TraceEvent(
        event_type="agent_start",
        agent="NegotiationAgent",
        details={"opportunity_id": opportunity_id, "approval_gates": requires_approval_for},
    )

    # Only send pricing chunks — already permission-filtered by retriever
    pricing_chunks = [c for c in evidence_chunks if c.source_type == "pricing"]
    pricing_block = (
        "\n\n".join(c.text for c in pricing_chunks)
        if pricing_chunks else "No pricing evidence available to this user."
    )

    user_message = (
        f"Opportunity: {opportunity_id} — {deal_snapshot.opportunity_name}\n"
        f"Stage: {deal_snapshot.stage} | ACV: ${deal_snapshot.acv:,.0f} | "
        f"Close: {deal_snapshot.close_date} | Risk: {deal_snapshot.risk_level}\n"
        f"Competitor: {deal_snapshot.primary_competitor}\n"
        f"CRM Next Step: {deal_snapshot.next_step}\n"
        f"Account Health: {deal_snapshot.account_health}\n"
        f"Strategic Notes: {deal_snapshot.strategic_notes}\n"
        f"Active Approval Gates: {', '.join(requires_approval_for) or 'none'}\n\n"
        f"=== CONVERSATION INTELLIGENCE ===\n{_format_findings(findings)}\n\n"
        f"=== STAKEHOLDER MAP ===\n{_format_stakeholders(stakeholder_map)}\n\n"
        f"=== PRICING EVIDENCE (permission-filtered) ===\n{pricing_block}"
    )

    raw, llm_trace = call_llm(
        agent_name="NegotiationAgent",
        model=SONNET,
        system=SYSTEM,
        user_message=user_message,
        max_tokens=5000,
    )

    data = json.loads(strip_code_fence(raw))
    actions = [RecommendedAction(**a) for a in data.get("recommended_actions", [])]
    synthesis = {
        "executive_summary": data.get("executive_summary", ""),
        "negotiation_state": data.get("negotiation_state", ""),
        "buyer_goals": data.get("buyer_goals", []),
        "missing_information": data.get("missing_information", []),
        "confidence_warnings": data.get("confidence_warnings", []),
    }

    trace_end = TraceEvent(
        event_type="agent_end",
        agent="NegotiationAgent",
        details={
            "actions_generated": len(actions),
            "actions_needing_approval": sum(1 for a in actions if a.sensitivity == "needs_approval"),
            "cost_usd": llm_trace.cost_usd,
        },
    )
    return actions, synthesis, [trace_start, llm_trace, trace_end]

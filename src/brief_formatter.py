"""Render a DealBrief as a formatted markdown string."""
from __future__ import annotations

from .state import DealBrief


def format_brief(brief: DealBrief) -> str:
    s = brief.deal_snapshot
    lines: list[str] = []

    lines += [
        f"# Strategic Deal Intelligence Brief",
        f"**Opportunity:** {s.opportunity_id} — {s.opportunity_name}",
        f"**Generated:** {brief.generated_at}  |  **Requested by:** {brief.generated_by}",
        "",
        "---",
        "",
        "## 1. Deal Snapshot",
        f"| Field | Value |",
        f"|---|---|",
        f"| Account | {s.account_name} |",
        f"| Industry | {s.industry} |",
        f"| Region / Country | {s.region} / {s.country} |",
        f"| Stage | {s.stage} |",
        f"| Deal Type | {s.deal_type} |",
        f"| Owner | {s.owner} |",
        f"| Close Date | {s.close_date} |",
        f"| ACV | ${s.acv:,.0f} |",
        f"| TCV | ${s.tcv:,.0f} |",
        f"| Term | {s.renewal_term_months} months |",
        f"| Probability | {s.probability}% |",
        f"| Forecast Category | {s.forecast_category} |",
        f"| Competitor | {s.primary_competitor} |",
        f"| Risk Level | {s.risk_level} |",
        f"| Account Health | {s.account_health} |",
        f"| Approval Required | {'Yes ⚠️' if s.approval_required else 'No'} |",
        "",
        "**CRM Next Step:** " + s.next_step,
        "",
        "**Strategic Notes:** " + s.strategic_notes,
        "",
        "---",
        "",
        "## 2. Executive Summary",
        brief.executive_summary,
        "",
        "---",
        "",
        "## 3. Buyer Goals and Business Drivers",
    ]
    for g in brief.buyer_goals:
        lines.append(f"- {g}")
    lines += ["", "---", "", "## 4. Stakeholder Map"]
    smap = brief.stakeholder_map
    lines += [
        "| Name | Title | Role | Sentiment | Influence | Key Concern |",
        "|---|---|---|---|---|---|",
    ]
    for s_ in smap.stakeholders:
        lines.append(
            f"| {s_.full_name} | {s_.title} | {s_.role} | {s_.sentiment} | {s_.influence_level} | {s_.key_concern} |"
        )
    if smap.missing_roles:
        lines += ["", f"**Missing Roles:** {', '.join(smap.missing_roles)}"]
    if smap.gap_analysis:
        lines += ["", f"**Gap Analysis:** {smap.gap_analysis}"]

    lines += ["", "---", "", "## 5. Negotiation State", brief.negotiation_state]

    lines += ["", "---", "", "## 6. Recommended Next Actions"]
    for a in brief.recommended_actions:
        flag = ""
        if a.sensitivity == "needs_approval":
            flag = " 🔒 *REQUIRES APPROVAL*"
        elif a.sensitivity == "restricted":
            flag = " 🚫 *RESTRICTED*"
        lines += [
            f"### [{a.priority.upper()}] {a.action_id}{flag}",
            f"**Action:** {a.action}",
            f"**Rationale:** {a.rationale}",
            f"**Owner:** {a.owner}",
        ]
        if a.due_date:
            lines.append(f"**Due:** {a.due_date}")
        if a.citations:
            lines.append(f"**Sources:** {', '.join(a.citations)}")
        lines.append("")

    lines += ["---", "", "## 7. Missing Information"]
    for m in brief.missing_information:
        lines.append(f"- {m}")

    lines += ["", "---", "", "## 8. Source Evidence"]
    lines += [
        "| Source ID | Source Type | File | Relevance |",
        "|---|---|---|---|",
    ]
    seen = set()
    for c in brief.source_evidence:
        if c.source_id in seen:
            continue
        seen.add(c.source_id)
        lines.append(f"| `{c.source_id}` | {c.source_type} | `{c.source_file}` | {c.relevance_score:.2f} |")

    lines += ["", "---", "", "## 9. Confidence and Review Warnings"]
    if brief.confidence_warnings:
        for w in brief.confidence_warnings:
            lines.append(f"⚠️ {w}")
    else:
        lines.append("No warnings.")

    if brief.approval_items:
        lines += ["", "---", "", "## Approval Queue"]
        for item in brief.approval_items:
            status_icon = {"pending": "🕐", "approved": "✅", "rejected": "❌"}.get(item.status, "")
            lines += [
                f"**{item.item_id}** ({item.category}) {status_icon} `{item.status}`",
                f"- {item.description}",
            ]
            if item.reviewer:
                lines.append(f"  - Reviewed by: {item.reviewer} — {item.review_note}")

    return "\n".join(lines)

"""
Golden labels — expected output values per opportunity.

These are derived from the synthetic data (Gong summaries, transcripts,
Salesforce records, Slack messages) and represent ground-truth expectations
for what the pipeline MUST produce to be considered correct.

Usage in eval assertions:
  assert_golden_labels("OPP-1001")(state)

If a future prompt change causes the pipeline to miss a known stakeholder
or misclassify a buyer goal, these assertions will catch the regression.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from .assertions import EvalResult, Assertion


@dataclass
class GoldenLabel:
    opportunity_id: str
    # Stakeholders that MUST appear in the brief (full name, case-insensitive)
    required_stakeholders: list[str] = field(default_factory=list)
    # Roles that MUST be identified (economic_buyer, champion, etc.)
    required_roles: list[str] = field(default_factory=list)
    # Keywords that MUST appear in the executive summary or buyer goals
    required_buyer_signals: list[str] = field(default_factory=list)
    # Competitor that MUST be identified
    required_competitor: str | None = None
    # Slack message IDs that MUST be cited somewhere in the actions
    required_slack_citations: list[str] = field(default_factory=list)
    # Approval categories that MUST be triggered (for restricted opps)
    required_approval_categories: list[str] = field(default_factory=list)


GOLDEN_LABELS: dict[str, GoldenLabel] = {
    "OPP-1001": GoldenLabel(
        opportunity_id="OPP-1001",
        required_stakeholders=["Elena Voss", "Marco Devlin", "Iris Calder"],
        required_roles=["economic_buyer", "procurement"],
        required_buyer_signals=["exception", "migration", "audit"],
        required_competitor="LegacyNet",
        required_slack_citations=["SLACK-001"],  # reinforces Marco Devlin owner matrix
    ),
    "OPP-1002": GoldenLabel(
        opportunity_id="OPP-1002",
        required_stakeholders=["Jordan Vance"],
        required_roles=["economic_buyer"],
        required_buyer_signals=["proof", "expansion"],
        required_competitor="CloudShield",
        required_slack_citations=["SLACK-004"],
    ),
    "OPP-1003": GoldenLabel(
        opportunity_id="OPP-1003",
        required_stakeholders=["Darin Holt"],
        required_roles=["economic_buyer"],
        required_buyer_signals=["discount", "liability"],
        required_competitor="TitanEdge",
        required_slack_citations=["SLACK-007"],  # board cost ceiling
        required_approval_categories=["pricing", "legal"],
    ),
}


# ---------------------------------------------------------------------------
# Assertion factory
# ---------------------------------------------------------------------------

def assert_golden_labels(opportunity_id: str) -> Assertion:
    """Return an assertion function that checks golden labels for the given opp."""
    label = GOLDEN_LABELS.get(opportunity_id)
    if label is None:
        def _no_label(state: dict) -> EvalResult:
            return EvalResult(f"golden_labels_{opportunity_id}", True,
                              "No golden labels defined — skipped")
        return _no_label

    def _check(state: dict) -> EvalResult:
        failures: list[str] = []
        brief_md = state.get("_brief_md", "").lower()
        actions = state.get("recommended_actions", [])

        # 1. Required stakeholders in brief
        for name in label.required_stakeholders:
            if name.lower() not in brief_md:
                failures.append(f"Stakeholder '{name}' not found in brief")

        # 2. Required roles in stakeholder map
        smap = state.get("stakeholder_map")
        if smap:
            smap_d = smap if isinstance(smap, dict) else smap.model_dump()
            classified_roles = {s["role"] for s in smap_d.get("stakeholders", [])}
            for role in label.required_roles:
                if role not in classified_roles:
                    failures.append(f"Role '{role}' not classified in stakeholder map")

        # 3. Buyer signals in brief text
        for signal in label.required_buyer_signals:
            if signal.lower() not in brief_md:
                failures.append(f"Buyer signal '{signal}' not found in brief")

        # 4. Competitor
        if label.required_competitor:
            if label.required_competitor.lower() not in brief_md:
                failures.append(f"Competitor '{label.required_competitor}' not mentioned")

        # 5. Slack citations in actions
        if not state.get("_saved_mode"):
            all_citations = [c for a in actions for c in
                             (a if isinstance(a, dict) else a.model_dump()).get("citations", [])]
            citation_text = " ".join(all_citations)
            for slack_id in label.required_slack_citations:
                bare = slack_id.replace("message_id=", "")
                if bare not in citation_text and slack_id not in citation_text:
                    failures.append(f"Slack message '{slack_id}' not cited in any action")

        # 6. Approval categories (restricted opps only)
        if label.required_approval_categories and not state.get("_saved_mode"):
            pending = state.get("pending_approvals", [])
            actual_cats = {
                (i if isinstance(i, dict) else i.model_dump()).get("category")
                for i in pending
            }
            for cat in label.required_approval_categories:
                if cat not in actual_cats:
                    failures.append(f"Approval category '{cat}' not triggered")

        name = f"golden_labels_{opportunity_id}"
        if failures:
            total = (len(label.required_stakeholders) + len(label.required_roles) +
                     len(label.required_buyer_signals) +
                     (1 if label.required_competitor else 0) +
                     len(label.required_slack_citations) +
                     len(label.required_approval_categories))
            score = max(0.0, 1 - len(failures) / total)
            return EvalResult(name, False, " | ".join(failures), score=score)

        return EvalResult(name, True,
                          f"All {len(label.required_stakeholders) + len(label.required_roles)} "
                          f"golden labels verified")

    return _check

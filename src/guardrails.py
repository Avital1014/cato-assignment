"""
Post-generation guardrail checks.

Runs after NegotiationAgent, before the approval gate.
Three checks per action:

  1. Customer-facing language — action/rationale phrased as if addressed to the buyer
  2. Hallucinated citations — source_id cited but not present in retrieved evidence
  3. Unsupported discount claim — specific % mentioned but not found in any evidence text

Violations do NOT crash the pipeline. Instead:
  - The offending action is escalated to sensitivity=needs_approval
  - A description of the violation is added to confidence_warnings
  - A guardrail TraceEvent is emitted listing all violations found

This means a human reviewer sees exactly what was flagged and why,
and must explicitly approve before the action reaches the brief.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .state import EvidenceChunk, RecommendedAction, TraceEvent


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# Phrases that signal language directed at the customer rather than internal strategy.
# These should never appear in an internal action plan.
_CUSTOMER_FACING_PATTERNS = [
    r"\bwe (are pleased|would like to offer|can offer|will provide|are happy to)\b",
    r"\bas a (gesture|goodwill|courtesy|token)\b",
    r"\b(dear|hello|hi) (customer|client|team|partner)\b",
    r"\bthank you for (your|the)\b",
    r"\bwe look forward to\b",
    r"\bplease (find|see|review) (attached|below|the)\b",
    r"\bI('m| am) (happy|pleased|delighted|glad) to\b",
    r"\bon behalf of\b",
    r"\bwe appreciate your\b",
]

# Extracts discount percentages mentioned in text (e.g. "15%", "15 percent", "15 pct")
_DISCOUNT_RE = re.compile(r"(\d{1,3})\s*(%|percent|pct)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Violation dataclass
# ---------------------------------------------------------------------------

@dataclass
class GuardrailViolation:
    action_id: str
    check: str          # customer_facing | hallucinated_citation | unsupported_claim
    detail: str


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def _check_customer_facing(action: RecommendedAction) -> list[GuardrailViolation]:
    text = f"{action.action} {action.rationale}"
    violations = []
    for pattern in _CUSTOMER_FACING_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            violations.append(GuardrailViolation(
                action_id=action.action_id,
                check="customer_facing",
                detail=f"Matched pattern '{pattern}' in action/rationale — language appears customer-facing.",
            ))
            break  # one violation per action is enough to flag it
    return violations


def _normalise_id(source_id: str) -> str:
    """Strip key= prefix: 'call_id=CALL-008' -> 'CALL-008', 'CALL-008' -> 'CALL-008'."""
    return source_id.split("=")[-1].strip() if "=" in source_id else source_id.strip()


def _check_hallucinated_citations(
    action: RecommendedAction,
    valid_source_ids: set[str],
) -> list[GuardrailViolation]:
    # Normalise the valid set so both 'call_id=CALL-008' and 'CALL-008' match
    normalised_valid = {_normalise_id(sid) for sid in valid_source_ids}
    violations = []
    for citation in action.citations:
        if citation and _normalise_id(citation) not in normalised_valid:
            violations.append(GuardrailViolation(
                action_id=action.action_id,
                check="hallucinated_citation",
                detail=f"Citation '{citation}' not found in retrieved evidence chunks.",
            ))
    return violations


def _check_unsupported_discount(
    action: RecommendedAction,
    evidence_text: str,
) -> list[GuardrailViolation]:
    """Flag discount percentages in the action that don't appear in any evidence."""
    action_text = f"{action.action} {action.rationale}"
    action_pcts = {int(m.group(1)) for m in _DISCOUNT_RE.finditer(action_text)}
    if not action_pcts:
        return []

    evidence_pcts = {int(m.group(1)) for m in _DISCOUNT_RE.finditer(evidence_text)}
    unsupported = action_pcts - evidence_pcts
    if unsupported:
        return [GuardrailViolation(
            action_id=action.action_id,
            check="unsupported_claim",
            detail=(
                f"Discount figure(s) {sorted(unsupported)}% mentioned in action "
                f"but not found in any retrieved evidence chunk."
            ),
        )]
    return []


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_guardrails(
    actions: list[RecommendedAction],
    evidence_chunks: list[EvidenceChunk],
) -> tuple[list[RecommendedAction], list[str], TraceEvent]:
    """
    Check all actions against guardrail rules.

    Returns:
        actions        — same list, but violations escalate sensitivity to needs_approval
        warnings       — list of warning strings to add to confidence_warnings
        trace_event    — a single guardrail TraceEvent summarising what was checked
    """
    valid_source_ids = {c.source_id for c in evidence_chunks}
    evidence_text = " ".join(c.text for c in evidence_chunks)

    all_violations: list[GuardrailViolation] = []

    for idx, action in enumerate(actions):
        violations: list[GuardrailViolation] = []
        violations += _check_customer_facing(action)
        violations += _check_hallucinated_citations(action, valid_source_ids)
        violations += _check_unsupported_discount(action, evidence_text)
        all_violations.extend(violations)

        if violations:
            # Escalate: mark as needs_approval so a human must review it
            # Use model_copy to preserve immutability
            actions[idx] = action.model_copy(update={
                "sensitivity": "needs_approval",
                "approval_category": action.approval_category or _primary_category(violations),
            })

    # Build confidence warnings — one line per violation
    warnings = [
        f"[GUARDRAIL] {v.check.upper()} on {v.action_id}: {v.detail}"
        for v in all_violations
    ]

    trace = TraceEvent(
        event_type="guardrail",
        agent="Guardrails",
        details={
            "actions_checked": len(actions),
            "violations_found": len(all_violations),
            "violations": [
                {"action_id": v.action_id, "check": v.check, "detail": v.detail}
                for v in all_violations
            ],
            "valid_source_ids_count": len(valid_source_ids),
        },
    )

    return actions, warnings, trace


def _primary_category(violations: list[GuardrailViolation]) -> str:
    """Pick the most relevant approval_category from the violation types."""
    checks = {v.check for v in violations}
    if "customer_facing" in checks:
        return "customer_facing"
    if "hallucinated_citation" in checks or "unsupported_claim" in checks:
        return "low_confidence"
    return "low_confidence"

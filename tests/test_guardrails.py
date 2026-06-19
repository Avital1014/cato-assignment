"""
Unit tests for guardrails.py — no LLM, no network.

Run from project root:
    pytest tests/test_guardrails.py -v
"""
import pytest
from src.guardrails import run_guardrails, _check_customer_facing, _check_hallucinated_citations, _check_unsupported_discount
from src.state import RecommendedAction, EvidenceChunk


def _action(action_id="ACT-001", action="Brief the team internally", rationale="Based on CALL-001", citations=None, sensitivity="standard"):
    return RecommendedAction(
        action_id=action_id,
        priority="high",
        action=action,
        rationale=rationale,
        owner="AE",
        sensitivity=sensitivity,
        citations=citations or ["CALL-001"],
    )


def _chunk(source_id="CALL-001", text="15% discount discussed"):
    return EvidenceChunk(
        chunk_id=source_id, source_id=source_id, source_type="gong",
        source_file="file.tsv", opportunity_id="OPP-1001",
        text=text, relevance_score=0.9,
    )


# ---------------------------------------------------------------------------
# Customer-facing language checks
# ---------------------------------------------------------------------------

def test_clean_action_passes_customer_facing():
    action = _action(action="Prepare internal pricing memo", rationale="Deal Desk needs approval before proceeding")
    violations = _check_customer_facing(action)
    assert violations == []


def test_we_are_pleased_flagged():
    action = _action(action="We are pleased to offer a 12% discount", rationale="Based on CALL-001")
    violations = _check_customer_facing(action)
    assert len(violations) == 1
    assert violations[0].check == "customer_facing"


def test_as_a_gesture_flagged():
    action = _action(action="Propose package", rationale="As a gesture of goodwill, extend the trial period")
    violations = _check_customer_facing(action)
    assert len(violations) == 1
    assert violations[0].check == "customer_facing"


def test_customer_facing_in_rationale_caught():
    action = _action(action="Standard action", rationale="We look forward to your response")
    violations = _check_customer_facing(action)
    assert len(violations) == 1


def test_internal_language_passes():
    action = _action(
        action="Escalate pricing scenario PN-4004 to Deal Desk for approval",
        rationale="Discount exceeds 15% threshold per CALL-021 — requires dual approval"
    )
    assert _check_customer_facing(action) == []


# ---------------------------------------------------------------------------
# Hallucinated citation checks
# ---------------------------------------------------------------------------

def test_valid_citation_passes():
    action = _action(citations=["CALL-001"])
    valid_ids = {"CALL-001", "CALL-002"}
    assert _check_hallucinated_citations(action, valid_ids) == []


def test_invented_citation_flagged():
    action = _action(citations=["CALL-999"])
    valid_ids = {"CALL-001", "CALL-002"}
    violations = _check_hallucinated_citations(action, valid_ids)
    assert len(violations) == 1
    assert violations[0].check == "hallucinated_citation"
    assert "CALL-999" in violations[0].detail


def test_multiple_citations_one_invalid():
    action = _action(citations=["CALL-001", "CALL-999", "SLACK-001"])
    valid_ids = {"CALL-001", "SLACK-001"}
    violations = _check_hallucinated_citations(action, valid_ids)
    assert len(violations) == 1
    assert "CALL-999" in violations[0].detail


def test_empty_citations_passes():
    action = _action(citations=[])
    assert _check_hallucinated_citations(action, {"CALL-001"}) == []


# ---------------------------------------------------------------------------
# Unsupported discount claim checks
# ---------------------------------------------------------------------------

def test_discount_present_in_evidence_passes():
    action = _action(action="Propose 15% discount", rationale="PN-4004 supports 15%")
    violations = _check_unsupported_discount(action, "The pricing note shows 15% discount scenario")
    assert violations == []


def test_invented_discount_flagged():
    action = _action(action="Offer 22% discount to close by end of quarter", rationale="strategic")
    violations = _check_unsupported_discount(action, "Standard discount is 10% per policy")
    assert len(violations) == 1
    assert violations[0].check == "unsupported_claim"
    assert "22" in violations[0].detail


def test_no_discount_mentioned_passes():
    action = _action(action="Schedule executive briefing", rationale="Build relationship with CISO")
    assert _check_unsupported_discount(action, "no pricing discussed") == []


# ---------------------------------------------------------------------------
# run_guardrails integration — escalation behaviour
# ---------------------------------------------------------------------------

def test_clean_run_no_violations():
    actions = [_action(citations=["CALL-001"])]
    chunks = [_chunk("CALL-001")]
    checked, warnings, trace = run_guardrails(actions, chunks)
    assert warnings == []
    assert checked[0].sensitivity == "standard"
    assert trace.details["violations_found"] == 0


def test_violation_escalates_to_needs_approval():
    action = _action(action="We are pleased to offer 15% discount", citations=["CALL-001"])
    chunks = [_chunk("CALL-001", text="15% discount is on the table")]
    checked, warnings, trace = run_guardrails([action], chunks)
    assert checked[0].sensitivity == "needs_approval"
    assert checked[0].approval_category == "customer_facing"
    assert len(warnings) == 1
    assert "[GUARDRAIL]" in warnings[0]


def test_hallucinated_citation_escalates():
    action = _action(citations=["CALL-999"])  # not in evidence
    chunks = [_chunk("CALL-001")]
    checked, warnings, trace = run_guardrails([action], chunks)
    assert checked[0].sensitivity == "needs_approval"
    assert "hallucinated_citation" in warnings[0].lower()


def test_already_needs_approval_stays_needs_approval():
    action = _action(sensitivity="needs_approval", citations=["CALL-999"])
    chunks = [_chunk("CALL-001")]
    checked, warnings, _ = run_guardrails([action], chunks)
    assert checked[0].sensitivity == "needs_approval"


def test_trace_event_emitted():
    actions = [_action(citations=["CALL-001"])]
    chunks = [_chunk("CALL-001")]
    _, _, trace = run_guardrails(actions, chunks)
    assert trace.event_type == "guardrail"
    assert trace.agent == "Guardrails"
    assert "actions_checked" in trace.details

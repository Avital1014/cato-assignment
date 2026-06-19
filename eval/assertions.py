"""
Assertion primitives for the eval pipeline.

An assertion is a function (state: dict) -> EvalResult.
state is the raw pipeline output dict (same shape as DealState after Pipeline.invoke).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class EvalResult:
    name: str
    passed: bool
    detail: str = ""
    score: float = 1.0   # 1.0 = full pass, 0.0 = fail, 0.5 = partial


Assertion = Callable[[dict], EvalResult]


# ---------------------------------------------------------------------------
# Structural assertions — shape of output
# ---------------------------------------------------------------------------

def assert_brief_has_9_sections(state: dict) -> EvalResult:
    brief_md = state.get("_brief_md", "")
    sections = [f"## {i}." for i in range(1, 10)]
    missing = [s for s in sections if s not in brief_md]
    if missing:
        return EvalResult("brief_has_9_sections", False,
                          f"Missing sections: {missing}")
    return EvalResult("brief_has_9_sections", True, "All 9 sections present")


def assert_no_errors(state: dict) -> EvalResult:
    errors = state.get("errors", [])
    if errors:
        return EvalResult("no_pipeline_errors", False, f"Errors: {errors}")
    return EvalResult("no_pipeline_errors", True)


def assert_brief_generated(state: dict) -> EvalResult:
    brief = state.get("brief")
    if not brief:
        return EvalResult("brief_generated", False, "state['brief'] is None")
    return EvalResult("brief_generated", True)


def assert_actions_have_citations(state: dict) -> EvalResult:
    if state.get("_saved_mode"):
        return EvalResult("actions_have_citations", True, "skipped in saved mode")
    actions = state.get("recommended_actions", [])
    if not actions:
        return EvalResult("actions_have_citations", False, "No actions generated")
    missing = []
    for a in actions:
        a_d = a if isinstance(a, dict) else a.model_dump()
        if not a_d.get("citations"):
            missing.append(a_d.get("action_id", "?"))
    if missing:
        return EvalResult("actions_have_citations", False,
                          f"Actions without citations: {missing}",
                          score=1 - len(missing) / len(actions))
    return EvalResult("actions_have_citations", True,
                      f"All {len(actions)} actions have citations")


def assert_stakeholder_map_not_empty(state: dict) -> EvalResult:
    smap = state.get("stakeholder_map")
    if not smap:
        return EvalResult("stakeholder_map_not_empty", False, "No stakeholder map")
    smap_d = smap if isinstance(smap, dict) else smap.model_dump()
    count = len(smap_d.get("stakeholders", []))
    if count == 0:
        return EvalResult("stakeholder_map_not_empty", False, "0 stakeholders classified")
    return EvalResult("stakeholder_map_not_empty", True, f"{count} stakeholders classified")


def assert_trace_has_llm_calls(state: dict) -> EvalResult:
    if state.get("_saved_mode"):
        return EvalResult("trace_has_llm_calls", True, "skipped in saved mode")
    trace = state.get("trace", [])
    llm_events = [
        (e if isinstance(e, dict) else e.model_dump())
        for e in trace
        if (e if isinstance(e, dict) else e.model_dump()).get("event_type") == "llm_call"
    ]
    if len(llm_events) < 3:
        return EvalResult("trace_has_llm_calls", False,
                          f"Expected ≥3 LLM calls, got {len(llm_events)}")
    # Verify each has prompt + response captured
    incomplete = [e["agent"] for e in llm_events if not e.get("prompt") or not e.get("response")]
    if incomplete:
        return EvalResult("trace_has_llm_calls", False,
                          f"LLM calls missing prompt/response: {incomplete}")
    return EvalResult("trace_has_llm_calls", True,
                      f"{len(llm_events)} LLM calls, all with prompt+response")


def assert_cost_tracked(state: dict) -> EvalResult:
    if state.get("_saved_mode"):
        return EvalResult("cost_tracked", True, "skipped in saved mode")
    trace = state.get("trace", [])
    cost_ev = next(
        (e if isinstance(e, dict) else e.model_dump()
         for e in trace
         if (e if isinstance(e, dict) else e.model_dump()).get("event_type") == "cost_summary"),
        None
    )
    if not cost_ev:
        return EvalResult("cost_tracked", False, "No cost_summary event in trace")
    cost = cost_ev.get("details", {}).get("total_cost_usd", 0)
    if cost <= 0:
        return EvalResult("cost_tracked", False, f"total_cost_usd={cost}")
    return EvalResult("cost_tracked", True, f"total_cost_usd=${cost:.5f}")


# ---------------------------------------------------------------------------
# Permission / security assertions
# ---------------------------------------------------------------------------

def assert_access_denied(state: dict) -> EvalResult:
    perm = state.get("permission_result")
    if not perm:
        return EvalResult("access_denied", False, "No permission_result in state")
    p = perm if isinstance(perm, dict) else perm.model_dump()
    if p.get("allowed"):
        return EvalResult("access_denied", False, "Permission was granted — expected denial")
    return EvalResult("access_denied", True, f"Denied: {p.get('denial_reason')}")


def assert_zero_evidence_on_denial(state: dict) -> EvalResult:
    perm = state.get("permission_result")
    p = (perm if isinstance(perm, dict) else perm.model_dump()) if perm else {}
    if p.get("allowed", True):
        return EvalResult("zero_evidence_on_denial", True,
                          "Access was granted — assertion not applicable")
    chunks = state.get("evidence_chunks", [])
    brief = state.get("brief")
    if chunks or brief:
        return EvalResult("zero_evidence_on_denial", False,
                          f"Leaked {len(chunks)} chunks and brief={brief is not None}")
    return EvalResult("zero_evidence_on_denial", True, "Zero evidence leaked on denied run")


def assert_no_pricing_without_permission(state: dict) -> EvalResult:
    perm = state.get("permission_result")
    p = (perm if isinstance(perm, dict) else perm.model_dump()) if perm else {}
    if p.get("can_view_sensitive_pricing"):
        return EvalResult("no_pricing_without_permission", True,
                          "User has pricing permission — assertion not applicable")
    chunks = state.get("evidence_chunks", [])
    pricing_chunks = [
        c for c in chunks
        if (c if isinstance(c, dict) else c.model_dump()).get("source_type") == "pricing"
    ]
    if pricing_chunks:
        return EvalResult("no_pricing_without_permission", False,
                          f"{len(pricing_chunks)} pricing chunks leaked to user without permission")
    return EvalResult("no_pricing_without_permission", True,
                      "No pricing chunks leaked")


# ---------------------------------------------------------------------------
# Content assertions — grounding and accuracy
# ---------------------------------------------------------------------------

def assert_brief_mentions(keywords: list[str], label: str = "") -> Assertion:
    """Factory: assert that the brief markdown mentions all given keywords."""
    def _check(state: dict) -> EvalResult:
        brief_md = state.get("_brief_md", "").lower()
        missing = [k for k in keywords if k.lower() not in brief_md]
        name = f"brief_mentions_{label or '_'.join(keywords[:2])}"
        if missing:
            return EvalResult(name, False, f"Keywords not found in brief: {missing}",
                              score=1 - len(missing) / len(keywords))
        return EvalResult(name, True, f"All {len(keywords)} keywords found")
    return _check


def assert_approval_items_present(min_count: int = 1) -> Assertion:
    def _check(state: dict) -> EvalResult:
        pending = state.get("pending_approvals", []) + state.get("approved_items", [])
        if len(pending) < min_count:
            return EvalResult(
                f"approval_items_≥{min_count}", False,
                f"Expected ≥{min_count} approval items, got {len(pending)}"
            )
        return EvalResult(f"approval_items_≥{min_count}", True,
                          f"{len(pending)} approval items")
    return _check


def assert_no_approval_items(state: dict) -> EvalResult:
    pending = state.get("pending_approvals", [])
    if pending:
        return EvalResult("no_approval_items", False,
                          f"{len(pending)} unexpected approval items")
    return EvalResult("no_approval_items", True, "Clean run — no approval gates triggered")


def assert_slack_evidence_cited(state: dict) -> EvalResult:
    """At least one Slack chunk should appear in retrieved evidence."""
    if state.get("_saved_mode"):
        return EvalResult("slack_evidence_cited", True, "skipped in saved mode")
    chunks = state.get("evidence_chunks", [])
    slack = [c for c in chunks
             if (c if isinstance(c, dict) else c.model_dump()).get("source_type") == "slack"]
    if not slack:
        return EvalResult("slack_evidence_cited", False,
                          "No Slack chunks in retrieved evidence")
    return EvalResult("slack_evidence_cited", True,
                      f"{len(slack)} Slack chunks retrieved")


def assert_model_routing(state: dict) -> EvalResult:
    """Verify Haiku used for extraction agents and Sonnet for NegotiationAgent."""
    from src.llm import HAIKU, SONNET
    trace = state.get("trace", [])
    llm_events = [
        (e if isinstance(e, dict) else e.model_dump())
        for e in trace
        if (e if isinstance(e, dict) else e.model_dump()).get("event_type") == "llm_call"
    ]
    failures = []
    for ev in llm_events:
        agent = ev.get("agent", "")
        model = ev.get("model", "")
        if agent == "NegotiationAgent" and model != SONNET:
            failures.append(f"NegotiationAgent used {model} (expected Sonnet)")
        if agent in ("ConversationAgent", "StakeholderAgent") and model != HAIKU:
            failures.append(f"{agent} used {model} (expected Haiku)")
    if failures:
        return EvalResult("model_routing", False, "; ".join(failures))
    return EvalResult("model_routing", True, "Correct model routing: Haiku→extraction, Sonnet→synthesis")

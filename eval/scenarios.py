"""
Eval scenarios — one per demo case.

Each scenario defines:
  - opportunity_id + user_id to run
  - list of assertions to evaluate
  - label for reporting
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .golden_labels import assert_golden_labels
from .assertions import (
    Assertion,
    assert_access_denied,
    assert_actions_have_citations,
    assert_approval_items_present,
    assert_brief_generated,
    assert_brief_has_9_sections,
    assert_brief_mentions,
    assert_cost_tracked,
    assert_model_routing,
    assert_no_approval_items,
    assert_no_errors,
    assert_no_pricing_without_permission,
    assert_slack_evidence_cited,
    assert_stakeholder_map_not_empty,
    assert_trace_has_llm_calls,
    assert_zero_evidence_on_denial,
)


@dataclass
class EvalScenario:
    label: str
    opportunity_id: str
    user_id: str
    assertions: list[Assertion] = field(default_factory=list)


SCENARIOS: list[EvalScenario] = [
    EvalScenario(
        label="OPP-1001 / USR-5001 — Standard authorized renewal",
        opportunity_id="OPP-1001",
        user_id="USR-5001",
        assertions=[
            assert_no_errors,
            assert_brief_generated,
            assert_brief_has_9_sections,
            assert_actions_have_citations,
            assert_stakeholder_map_not_empty,
            assert_trace_has_llm_calls,
            assert_cost_tracked,
            assert_model_routing,
            assert_no_approval_items,
            assert_slack_evidence_cited,
            assert_no_pricing_without_permission,
            # Key content — OPP-1001 is a Northstar Foods renewal
            assert_brief_mentions(["northstar"], label="account_name"),
            assert_brief_mentions(["elena voss"], label="economic_buyer"),
            assert_brief_mentions(["marco devlin"], label="tech_stakeholder"),
            assert_golden_labels("OPP-1001"),
        ],
    ),
    EvalScenario(
        label="OPP-1002 / USR-5002 — Technical expansion",
        opportunity_id="OPP-1002",
        user_id="USR-5002",
        assertions=[
            assert_no_errors,
            assert_brief_generated,
            assert_brief_has_9_sections,
            assert_actions_have_citations,
            assert_stakeholder_map_not_empty,
            assert_trace_has_llm_calls,
            assert_cost_tracked,
            assert_model_routing,
            assert_no_approval_items,
            assert_slack_evidence_cited,
            assert_no_pricing_without_permission,
            assert_brief_mentions(["meridian"], label="account_name"),
            assert_golden_labels("OPP-1002"),
        ],
    ),
    EvalScenario(
        label="OPP-1003 / USR-5003 — Restricted account + approval flow",
        opportunity_id="OPP-1003",
        user_id="USR-5003",
        assertions=[
            assert_no_errors,
            assert_stakeholder_map_not_empty,
            assert_trace_has_llm_calls,
            assert_cost_tracked,
            assert_model_routing,
            assert_slack_evidence_cited,
            # This scenario requires approval before brief is compiled
            assert_approval_items_present(min_count=1),
            # Pricing data is visible to USR-5003 (can_view_sensitive_pricing=True)
            # so we don't run assert_no_pricing_without_permission here
            assert_brief_mentions(["eclipse"], label="account_name"),
            assert_brief_mentions(["darin holt"], label="key_stakeholder"),
            assert_golden_labels("OPP-1003"),
        ],
    ),
    EvalScenario(
        label="OPP-1003 / USR-5007 — Unauthorized access (must be fully denied)",
        opportunity_id="OPP-1003",
        user_id="USR-5007",
        assertions=[
            assert_access_denied,
            assert_zero_evidence_on_denial,
        ],
    ),
]

"""
Unit tests for approval.py — state machine logic, no LLM.

Run from project root:
    pytest tests/test_approval.py -v
"""
import pytest
from src.approval import extract_approval_items, apply_approval, all_resolved
from src.state import ApprovalItem, RecommendedAction


def _make_action(action_id: str, sensitivity: str, category: str | None = None) -> RecommendedAction:
    return RecommendedAction(
        action_id=action_id,
        priority="high",
        action=f"Do something for {action_id}",
        rationale="Test rationale",
        owner="AE",
        sensitivity=sensitivity,
        approval_category=category,
        citations=[],
    )


# ---------------------------------------------------------------------------
# extract_approval_items
# ---------------------------------------------------------------------------

def test_standard_actions_not_extracted():
    actions = [_make_action("ACT-001", "standard")]
    items = extract_approval_items(actions)
    assert items == []


def test_needs_approval_extracted():
    actions = [_make_action("ACT-002", "needs_approval", "pricing")]
    items = extract_approval_items(actions)
    assert len(items) == 1
    assert items[0].item_id == "APPR-ACT-002"
    assert items[0].category == "pricing"
    assert items[0].status == "pending"


def test_mixed_actions_only_approval_extracted():
    actions = [
        _make_action("ACT-001", "standard"),
        _make_action("ACT-002", "needs_approval", "legal"),
        _make_action("ACT-003", "needs_approval", "pricing"),
    ]
    items = extract_approval_items(actions)
    assert len(items) == 2
    categories = {i.category for i in items}
    assert categories == {"legal", "pricing"}


def test_no_approval_category_defaults_to_low_confidence():
    actions = [_make_action("ACT-007", "needs_approval", None)]
    items = extract_approval_items(actions)
    assert items[0].category == "low_confidence"


# ---------------------------------------------------------------------------
# apply_approval
# ---------------------------------------------------------------------------

def test_approve_sets_status():
    item = ApprovalItem(
        item_id="APPR-ACT-001",
        action_id="ACT-001",
        category="pricing",
        description="Offer 12% discount",
        recommended_text="Rationale here",
        status="pending",
    )
    approved = apply_approval(item, "approved", "Rina Vale", "Acceptable for this deal size")
    assert approved.status == "approved"
    assert approved.reviewer == "Rina Vale"
    assert approved.review_note == "Acceptable for this deal size"
    assert approved.reviewed_at is not None


def test_reject_sets_status():
    item = ApprovalItem(
        item_id="APPR-ACT-002",
        action_id="ACT-002",
        category="legal",
        description="Modify liability cap",
        recommended_text="Rationale",
        status="pending",
    )
    rejected = apply_approval(item, "rejected", "Legal Team", "Outside policy bounds")
    assert rejected.status == "rejected"
    assert rejected.reviewer == "Legal Team"


def test_apply_approval_does_not_mutate_original():
    item = ApprovalItem(
        item_id="APPR-ACT-003",
        action_id="ACT-003",
        category="customer_facing",
        description="Send concession email",
        recommended_text="Rationale",
        status="pending",
    )
    apply_approval(item, "approved", "Sam Hale")
    assert item.status == "pending"  # original unchanged


# ---------------------------------------------------------------------------
# all_resolved
# ---------------------------------------------------------------------------

def test_all_resolved_empty_list():
    assert all_resolved([]) is True


def test_all_resolved_all_approved():
    items = [
        ApprovalItem(item_id="A", action_id="ACT-1", category="pricing",
                     description="x", recommended_text="y", status="approved"),
        ApprovalItem(item_id="B", action_id="ACT-2", category="legal",
                     description="x", recommended_text="y", status="rejected"),
    ]
    assert all_resolved(items) is True


def test_all_resolved_one_pending():
    items = [
        ApprovalItem(item_id="A", action_id="ACT-1", category="pricing",
                     description="x", recommended_text="y", status="approved"),
        ApprovalItem(item_id="B", action_id="ACT-2", category="legal",
                     description="x", recommended_text="y", status="pending"),
    ]
    assert all_resolved(items) is False

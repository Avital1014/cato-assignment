"""Human-in-the-loop approval utilities."""
from __future__ import annotations

from datetime import datetime

from .state import ApprovalItem, RecommendedAction


def extract_approval_items(actions: list[RecommendedAction]) -> list[ApprovalItem]:
    """Convert actions requiring approval into ApprovalItem objects."""
    items: list[ApprovalItem] = []
    for action in actions:
        if action.sensitivity == "needs_approval":
            items.append(ApprovalItem(
                item_id=f"APPR-{action.action_id}",
                action_id=action.action_id,
                category=action.approval_category or "low_confidence",
                description=action.action,
                recommended_text=action.rationale,
                status="pending",
            ))
    return items


def apply_approval(
    item: ApprovalItem,
    status: str,
    reviewer: str,
    review_note: str = "",
) -> ApprovalItem:
    return item.model_copy(update={
        "status": status,
        "reviewer": reviewer,
        "review_note": review_note,
        "reviewed_at": datetime.utcnow().isoformat(),
    })


def all_resolved(items: list[ApprovalItem]) -> bool:
    return all(i.status != "pending" for i in items)

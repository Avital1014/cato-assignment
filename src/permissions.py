"""Permission enforcement — deterministic, no LLM."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .state import PermissionResult

_DATA_DIR = Path(os.getenv("DATA_DIR", "data/synthetic_data"))


@lru_cache(maxsize=1)
def _load_permissions() -> pd.DataFrame:
    return pd.read_csv(_DATA_DIR / "policies" / "access_permissions.tsv", sep="\t")


@lru_cache(maxsize=1)
def _load_opportunities() -> pd.DataFrame:
    return pd.read_csv(_DATA_DIR / "salesforce" / "opportunities.tsv", sep="\t")


@lru_cache(maxsize=1)
def _load_accounts() -> pd.DataFrame:
    return pd.read_csv(_DATA_DIR / "salesforce" / "accounts.tsv", sep="\t")


def check_access(user_id: str, opportunity_id: str) -> PermissionResult:
    """Validate whether user_id may access opportunity_id and which sources are allowed."""
    perms = _load_permissions()
    opps = _load_opportunities()

    user_row = perms[perms["user_id"] == user_id]
    if user_row.empty:
        return PermissionResult(
            user_id=user_id,
            user_name="Unknown",
            role="unknown",
            opportunity_id=opportunity_id,
            allowed=False,
            denial_reason=f"User {user_id} not found in access permissions.",
        )
    user = user_row.iloc[0]

    opp_row = opps[opps["opportunity_id"] == opportunity_id]
    if opp_row.empty:
        return PermissionResult(
            user_id=user_id,
            user_name=user["user_name"],
            role=user["role"],
            opportunity_id=opportunity_id,
            allowed=False,
            denial_reason=f"Opportunity {opportunity_id} not found.",
        )
    opp = opp_row.iloc[0]
    account_id = opp["account_id"]

    # Check account access
    allowed_accounts = [a.strip() for a in str(user["allowed_account_ids"]).split(",")]
    if account_id not in allowed_accounts:
        return PermissionResult(
            user_id=user_id,
            user_name=user["user_name"],
            role=user["role"],
            opportunity_id=opportunity_id,
            allowed=False,
            denial_reason=f"User {user_id} is not authorized to access account {account_id}.",
        )

    # Check restricted account access
    is_restricted = str(opp.get("restricted_access", "false")).lower() == "true"
    can_view_restricted = str(user.get("can_view_restricted_account", "false")).lower() == "true"
    if is_restricted and not can_view_restricted:
        return PermissionResult(
            user_id=user_id,
            user_name=user["user_name"],
            role=user["role"],
            opportunity_id=opportunity_id,
            allowed=False,
            denial_reason=(
                f"Opportunity {opportunity_id} belongs to a restricted account. "
                f"User {user_id} does not have restricted account access."
            ),
        )

    allowed_source_types = [s.strip() for s in str(user["allowed_source_types"]).split(",")]
    can_view_sensitive_pricing = str(user.get("can_view_sensitive_pricing", "false")).lower() == "true"

    # Determine what requires approval (from deal_desk_policy context)
    requires_approval_for: list[str] = []
    if str(opp.get("approval_required", "false")).lower() == "true":
        requires_approval_for.extend(["pricing", "legal", "customer_facing"])

    return PermissionResult(
        user_id=user_id,
        user_name=user["user_name"],
        role=user["role"],
        opportunity_id=opportunity_id,
        allowed=True,
        allowed_source_types=allowed_source_types,
        can_view_sensitive_pricing=can_view_sensitive_pricing,
        can_view_restricted_account=can_view_restricted,
        can_request_approval=str(user.get("can_request_approval", "false")).lower() == "true",
        requires_approval_for=requires_approval_for,
    )

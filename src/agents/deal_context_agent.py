"""DealContextAgent — deterministic Salesforce data loader, no LLM."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ..state import ContactInfo, DealSnapshot, TraceEvent

DATA_DIR = Path(os.getenv("DATA_DIR", "data/synthetic_data"))


@lru_cache(maxsize=1)
def _opps() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "salesforce" / "opportunities.tsv", sep="\t")


@lru_cache(maxsize=1)
def _accounts() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "salesforce" / "accounts.tsv", sep="\t")


@lru_cache(maxsize=1)
def _contacts() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "salesforce" / "contacts.tsv", sep="\t")


def run(opportunity_id: str) -> tuple[DealSnapshot, TraceEvent]:
    opp_df = _opps()
    acc_df = _accounts()
    con_df = _contacts()

    opp_row = opp_df[opp_df["opportunity_id"] == opportunity_id].iloc[0]
    account_id = opp_row["account_id"]
    acc_row = acc_df[acc_df["account_id"] == account_id].iloc[0]
    contacts_df = con_df[con_df["account_id"] == account_id]

    contacts = [
        ContactInfo(
            contact_id=str(r["contact_id"]),
            full_name=str(r["full_name"]),
            title=str(r["title"]),
            role_in_deal=str(r["role_in_deal"]),
            influence_level=str(r["influence_level"]),
            sentiment=str(r["sentiment"]),
            notes=str(r["notes"]),
        )
        for _, r in contacts_df.iterrows()
    ]

    snapshot = DealSnapshot(
        opportunity_id=opportunity_id,
        opportunity_name=str(opp_row["opportunity_name"]),
        account_id=account_id,
        account_name=str(opp_row["account_name"]),
        industry=str(opp_row["industry"]),
        region=str(opp_row["region"]),
        country=str(opp_row["country"]),
        stage=str(opp_row["stage"]),
        deal_type=str(opp_row["type"]),
        owner=str(opp_row["owner"]),
        close_date=str(opp_row["close_date"]),
        acv=float(opp_row["acv"]),
        tcv=float(opp_row["tcv"]),
        renewal_term_months=int(opp_row["renewal_term_months"]),
        probability=int(opp_row["probability"]),
        forecast_category=str(opp_row["forecast_category"]),
        next_step=str(opp_row["next_step"]),
        primary_competitor=str(opp_row["primary_competitor"]),
        risk_level=str(opp_row["risk_level"]),
        approval_required=str(opp_row.get("approval_required", "false")).lower() == "true",
        restricted_access=str(opp_row.get("restricted_access", "false")).lower() == "true",
        account_health=str(acc_row["account_health"]),
        strategic_notes=str(acc_row["strategic_notes"]),
        contacts=contacts,
    )

    trace = TraceEvent(
        event_type="agent_end",
        agent="DealContextAgent",
        details={
            "opportunity_id": opportunity_id,
            "contacts_loaded": len(contacts),
            "stage": snapshot.stage,
            "acv": snapshot.acv,
        },
    )
    return snapshot, trace

"""LangGraph state schema and all shared Pydantic models."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# Permission models
# ---------------------------------------------------------------------------

class PermissionResult(BaseModel):
    user_id: str
    user_name: str
    role: str
    opportunity_id: str
    allowed: bool
    allowed_source_types: list[str] = Field(default_factory=list)
    can_view_sensitive_pricing: bool = False
    can_view_restricted_account: bool = False
    can_request_approval: bool = False
    denial_reason: Optional[str] = None
    requires_approval_for: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Evidence / RAG models
# ---------------------------------------------------------------------------

class EvidenceChunk(BaseModel):
    chunk_id: str
    source_type: str          # gong | slack | pricing | policies | salesforce
    source_file: str
    source_id: str            # e.g. call_id=CALL-008, message_id=SLACK-003
    opportunity_id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    relevance_score: float = 0.0


# ---------------------------------------------------------------------------
# Deal snapshot (from Salesforce — deterministic)
# ---------------------------------------------------------------------------

class ContactInfo(BaseModel):
    contact_id: str
    full_name: str
    title: str
    role_in_deal: str
    influence_level: str
    sentiment: str
    notes: str


class DealSnapshot(BaseModel):
    opportunity_id: str
    opportunity_name: str
    account_id: str
    account_name: str
    industry: str
    region: str
    country: str
    stage: str
    deal_type: str
    owner: str
    close_date: str
    acv: float
    tcv: float
    renewal_term_months: int
    probability: int
    forecast_category: str
    next_step: str
    primary_competitor: str
    risk_level: str
    approval_required: bool
    restricted_access: bool
    account_health: str
    strategic_notes: str
    contacts: list[ContactInfo] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Conversation Intelligence Agent output
# ---------------------------------------------------------------------------

class Finding(BaseModel):
    category: str             # buyer_interest | objection | urgency | competitor | action_item
    description: str
    confidence: Literal["high", "medium", "low"]
    citations: list[str]      # list of source_ids


class ConversationFindings(BaseModel):
    opportunity_id: str
    buyer_interests: list[Finding] = Field(default_factory=list)
    objections: list[Finding] = Field(default_factory=list)
    urgency_signals: list[Finding] = Field(default_factory=list)
    competitors: list[Finding] = Field(default_factory=list)
    action_items: list[Finding] = Field(default_factory=list)
    ambiguities: list[Finding] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stakeholder Map Agent output
# ---------------------------------------------------------------------------

class Stakeholder(BaseModel):
    contact_id: str
    full_name: str
    title: str
    role: Literal["economic_buyer", "champion", "blocker", "procurement", "legal", "technical", "unknown"]
    sentiment: str
    influence_level: str
    key_concern: str
    citations: list[str] = Field(default_factory=list)


class StakeholderMap(BaseModel):
    opportunity_id: str
    stakeholders: list[Stakeholder] = Field(default_factory=list)
    missing_roles: list[str] = Field(default_factory=list)
    gap_analysis: str = ""


# ---------------------------------------------------------------------------
# Negotiation Strategy Agent output
# ---------------------------------------------------------------------------

class RecommendedAction(BaseModel):
    action_id: str
    priority: Literal["high", "medium", "low"]
    action: str
    rationale: str
    owner: str
    due_date: Optional[str] = None
    sensitivity: Literal["standard", "needs_approval", "restricted"]
    approval_category: Optional[str] = None  # pricing | legal | customer_facing | low_confidence
    citations: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Human-in-the-loop approval
# ---------------------------------------------------------------------------

class ApprovalItem(BaseModel):
    item_id: str
    action_id: str
    category: str             # pricing | legal | customer_facing | low_confidence
    description: str
    recommended_text: str
    status: Literal["pending", "approved", "rejected"] = "pending"
    reviewer: Optional[str] = None
    review_note: Optional[str] = None
    reviewed_at: Optional[str] = None


# ---------------------------------------------------------------------------
# Full brief
# ---------------------------------------------------------------------------

class DealBrief(BaseModel):
    opportunity_id: str
    generated_at: str
    generated_by: str         # user_id
    deal_snapshot: DealSnapshot
    executive_summary: str
    buyer_goals: list[str]
    stakeholder_map: StakeholderMap
    negotiation_state: str
    recommended_actions: list[RecommendedAction]
    missing_information: list[str]
    source_evidence: list[EvidenceChunk]
    confidence_warnings: list[str]
    approval_items: list[ApprovalItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Trace events
# ---------------------------------------------------------------------------

class TraceEvent(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    event_type: str           # agent_start | agent_end | retrieval | approval | permission_check | error
    agent: Optional[str] = None
    model: Optional[str] = None          # which LLM model was used
    prompt: Optional[str] = None         # full prompt sent to LLM
    response: Optional[str] = None       # raw LLM response text
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cost_usd: Optional[float] = None     # estimated cost
    details: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# LangGraph state
# ---------------------------------------------------------------------------

class DealState(TypedDict):
    opportunity_id: str
    user_id: str
    permission_result: Optional[PermissionResult]
    deal_snapshot: Optional[DealSnapshot]
    evidence_chunks: list[EvidenceChunk]
    conversation_findings: Optional[ConversationFindings]
    stakeholder_map: Optional[StakeholderMap]
    recommended_actions: list[RecommendedAction]
    pending_approvals: list[ApprovalItem]
    approved_items: list[ApprovalItem]
    brief: Optional[DealBrief]
    synthesis: Optional[dict]   # executive_summary, buyer_goals, negotiation_state, etc.
    trace: list[TraceEvent]
    errors: list[str]

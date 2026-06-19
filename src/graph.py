"""
Pure-Python multi-agent orchestration pipeline.
Implements the same graph logic as the LangGraph design without the
langgraph/langchain-core dependency (which requires uuid_utils DLL).

Flow:
  permission_check
    ├─ DENIED → denied (END)
    └─ ALLOWED →
          deal_context + retrieval (sequential)
            → conversation
            → stakeholder
            → negotiation
            → approval_check
                ├─ needs_approval → approval_wait (END, Streamlit resumes)
                └─ compile → brief_compile (END)
"""
from __future__ import annotations

import concurrent.futures
from datetime import datetime
from typing import Any

from .agents import (
    conversation_agent,
    deal_context_agent,
    negotiation_agent,
    stakeholder_agent,
)
from .approval import extract_approval_items
from .guardrails import run_guardrails
from .prompt_injection import scan_and_sanitize
from .brief_formatter import format_brief
from .rag.retriever import retrieve_evidence
from .state import (
    ApprovalItem,
    DealBrief,
    DealState,
    TraceEvent,
)
from . import permissions as perm_module


# ---------------------------------------------------------------------------
# Individual node functions
# ---------------------------------------------------------------------------

def permission_check_node(state: dict) -> dict:
    trace_start = TraceEvent(
        event_type="permission_check",
        agent="PermissionChecker",
        details={"user_id": state["user_id"], "opportunity_id": state["opportunity_id"]},
    )
    result = perm_module.check_access(state["user_id"], state["opportunity_id"])
    trace_end = TraceEvent(
        event_type="agent_end",
        agent="PermissionChecker",
        details={"allowed": result.allowed, "denial_reason": result.denial_reason},
    )
    state["permission_result"] = result
    state["trace"] = state.get("trace", []) + [trace_start, trace_end]
    if not result.allowed:
        state["errors"] = state.get("errors", []) + [result.denial_reason or "Access denied"]
    return state


def deal_context_node(state: dict) -> dict:
    trace_start = TraceEvent(
        event_type="agent_start", agent="DealContextAgent",
        details={"opportunity_id": state["opportunity_id"]},
    )
    snapshot, trace_end = deal_context_agent.run(state["opportunity_id"])
    state["deal_snapshot"] = snapshot
    state["trace"] = state.get("trace", []) + [trace_start, trace_end]
    return state


def retrieval_node(state: dict) -> dict:
    permission = state["permission_result"]
    opp_id = state["opportunity_id"]

    # Primary query — broad deal context
    query = (
        f"Deal context, buyer goals, objections, pricing, negotiation strategy "
        f"for opportunity {opp_id}"
    )
    trace_start = TraceEvent(
        event_type="retrieval", agent="Retriever",
        details={"query": query, "opportunity_id": opp_id},
    )
    chunks = retrieve_evidence(permission, query, n_results=50)

    # Prompt injection scan — sanitize user-generated content before agents see it
    chunks, _detections, injection_trace = scan_and_sanitize(chunks)
    state["trace"] = state.get("trace", []) + [injection_trace]

    # Dedicated Slack query — short informal messages score lower on generic queries
    # so we retrieve them separately to guarantee inclusion
    if "slack" in permission.allowed_source_types:
        slack_query = f"account team updates informal notes latest news {opp_id}"
        slack_chunks = retrieve_evidence(permission, slack_query, n_results=10)
        # Merge, deduplicating by source_id
        existing_ids = {c.source_id for c in chunks}
        for c in slack_chunks:
            if c.source_type == "slack" and c.source_id not in existing_ids:
                chunks.append(c)
                existing_ids.add(c.source_id)

    trace_end = TraceEvent(
        event_type="agent_end", agent="Retriever",
        details={"chunks_retrieved": len(chunks), "source_types": list({c.source_type for c in chunks})},
    )
    state["evidence_chunks"] = chunks
    state["trace"] = state.get("trace", []) + [trace_start, trace_end]
    return state


def conversation_node(state: dict) -> dict:
    findings, new_traces = conversation_agent.run(
        state["opportunity_id"], state.get("evidence_chunks", []),
    )
    state["conversation_findings"] = findings
    state["trace"] = state.get("trace", []) + new_traces
    return state


def stakeholder_node(state: dict) -> dict:
    smap, new_traces = stakeholder_agent.run(
        state["opportunity_id"],
        state["deal_snapshot"],
        state.get("evidence_chunks", []),
    )
    state["stakeholder_map"] = smap
    state["trace"] = state.get("trace", []) + new_traces
    return state


def negotiation_node(state: dict) -> dict:
    permission = state["permission_result"]
    actions, synthesis, new_traces = negotiation_agent.run(
        opportunity_id=state["opportunity_id"],
        deal_snapshot=state["deal_snapshot"],
        findings=state["conversation_findings"],
        stakeholder_map=state["stakeholder_map"],
        evidence_chunks=state.get("evidence_chunks", []),
        requires_approval_for=permission.requires_approval_for,
    )
    pending = extract_approval_items(actions)
    state["recommended_actions"] = actions
    state["pending_approvals"] = pending
    state["synthesis"] = synthesis
    state["trace"] = state.get("trace", []) + new_traces
    return state


def guardrail_node(state: dict) -> dict:
    actions = state.get("recommended_actions", [])
    chunks = state.get("evidence_chunks", [])
    checked_actions, warnings, trace_event = run_guardrails(actions, chunks)
    state["recommended_actions"] = checked_actions
    # Merge guardrail warnings into synthesis confidence_warnings
    synthesis = state.get("synthesis") or {}
    existing = synthesis.get("confidence_warnings", [])
    synthesis["confidence_warnings"] = existing + warnings
    state["synthesis"] = synthesis
    state["trace"] = state.get("trace", []) + [trace_event]
    return state


def brief_compile_node(state: dict) -> dict:
    synthesis = state.get("synthesis", {})
    brief = DealBrief(
        opportunity_id=state["opportunity_id"],
        generated_at=datetime.utcnow().isoformat(),
        generated_by=state["user_id"],
        deal_snapshot=state["deal_snapshot"],
        executive_summary=synthesis.get("executive_summary", ""),
        buyer_goals=synthesis.get("buyer_goals", []),
        stakeholder_map=state["stakeholder_map"],
        negotiation_state=synthesis.get("negotiation_state", ""),
        recommended_actions=state.get("recommended_actions", []),
        missing_information=synthesis.get("missing_information", []),
        source_evidence=state.get("evidence_chunks", []),
        confidence_warnings=synthesis.get("confidence_warnings", []),
        approval_items=state.get("pending_approvals", []) + state.get("approved_items", []),
    )
    trace = TraceEvent(
        event_type="agent_end", agent="BriefCompiler",
        details={"opportunity_id": state["opportunity_id"], "sections": 9},
    )
    state["brief"] = brief
    state["trace"] = state.get("trace", []) + [trace]
    return state


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def _safe_node(name: str, fn, state: dict) -> dict:
    """Wrap a node call with error capture — partial failure doesn't crash the pipeline."""
    try:
        return fn(state)
    except Exception as exc:
        state["errors"] = state.get("errors", []) + [f"{name}: {exc}"]
        state["trace"] = state.get("trace", []) + [
            TraceEvent(event_type="error", agent=name,
                       details={"error": str(exc), "type": type(exc).__name__})
        ]
        return state


def _cost_summary(trace: list[TraceEvent]) -> dict:
    total_cost = 0.0
    total_input = 0
    total_output = 0
    by_model: dict[str, dict] = {}
    for ev in trace:
        ev_d = ev if isinstance(ev, dict) else ev.model_dump()
        if ev_d.get("event_type") == "llm_call" and ev_d.get("cost_usd"):
            model = ev_d.get("model", "unknown")
            cost = ev_d.get("cost_usd", 0)
            inp = ev_d.get("input_tokens", 0)
            out = ev_d.get("output_tokens", 0)
            total_cost += cost
            total_input += inp
            total_output += out
            if model not in by_model:
                by_model[model] = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            by_model[model]["calls"] += 1
            by_model[model]["input_tokens"] += inp
            by_model[model]["output_tokens"] += out
            by_model[model]["cost_usd"] = round(by_model[model]["cost_usd"] + cost, 6)
    return {
        "total_cost_usd": round(total_cost, 6),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "by_model": by_model,
    }


class Pipeline:
    """Pure-Python multi-agent orchestration pipeline."""

    def invoke(self, initial_state: dict, status_cb=None) -> dict:
        """
        Run the full pipeline.

        status_cb: optional callable(str) — called with a human-readable step
                   description before each major step, e.g. for Streamlit status UI.
        """
        def _status(msg: str):
            if status_cb:
                status_cb(msg)

        state = dict(initial_state)

        # 1. Permission check (deterministic — never skip)
        _status("Checking access permissions…")
        state = permission_check_node(state)
        if not state["permission_result"].allowed:
            state["trace"] = state.get("trace", []) + [
                TraceEvent(event_type="error", agent="PermissionChecker",
                           details={"message": "Access denied — run terminated."})
            ]
            return state

        # 2. Deterministic data loading
        _status("Loading deal context from CRM…")
        state = _safe_node("DealContextAgent", deal_context_node, state)
        _status("Retrieving evidence from vector database…")
        state = _safe_node("Retriever", retrieval_node, state)

        # 3. ConversationAgent and StakeholderAgent are independent — run in parallel
        _status("Analyzing conversations and mapping stakeholders (parallel)…")
        trace_len_before = len(state.get("trace", []))
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            conv_future = pool.submit(_safe_node, "ConversationAgent", conversation_node, dict(state))
            stak_future = pool.submit(_safe_node, "StakeholderAgent", stakeholder_node, dict(state))
            conv_state = conv_future.result()
            stak_state = stak_future.result()

        state["conversation_findings"] = conv_state.get("conversation_findings")
        state["stakeholder_map"] = stak_state.get("stakeholder_map")
        state["errors"] = (state.get("errors", []) +
                           conv_state.get("errors", []) +
                           stak_state.get("errors", []))
        # Each parallel branch received a copy of state, so their trace arrays include
        # all pre-existing events. Slice to get only the new events each branch added.
        state["trace"] = (state.get("trace", []) +
                          conv_state.get("trace", [])[trace_len_before:] +
                          stak_state.get("trace", [])[trace_len_before:])

        _status("Synthesizing negotiation strategy…")
        state = _safe_node("NegotiationAgent", negotiation_node, state)

        # 4. Guardrail checks — post-generation, before approval gate
        _status("Running guardrails…")
        state = _safe_node("Guardrails", guardrail_node, state)

        # 5. Cost summary trace event
        cost_summary = _cost_summary(state.get("trace", []))
        state["trace"] = state.get("trace", []) + [
            TraceEvent(event_type="cost_summary", agent="Pipeline", details=cost_summary)
        ]

        # 6. Approval gate
        pending = state.get("pending_approvals", [])
        if pending:
            _status(f"Waiting for approval ({len(pending)} item(s))…")
            state["trace"] = state.get("trace", []) + [
                TraceEvent(event_type="approval", agent="ApprovalGate",
                           details={"pending_count": len(pending),
                                    "message": "Awaiting human approval before brief compilation."})
            ]
            return state

        # 7. Compile brief
        _status("Compiling brief…")
        state = brief_compile_node(state)
        return state


def get_compiled_graph() -> Pipeline:
    return Pipeline()

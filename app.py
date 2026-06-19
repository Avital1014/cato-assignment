"""Streamlit UI for the Cato Strategic Deal Intelligence Assistant."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.approval import apply_approval, all_resolved
from src.brief_formatter import format_brief
from src.graph import get_compiled_graph
from src.persistence import save_run, list_runs, load_run
from src.state import ApprovalItem, DealState

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Cato Deal Intelligence",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Demo presets
# ---------------------------------------------------------------------------

DEMO_SCENARIOS = {
    "OPP-1001 — Northstar Foods (Authorized)": ("OPP-1001", "USR-5001"),
    "OPP-1002 — Meridian Appliances (Authorized)": ("OPP-1002", "USR-5002"),
    "OPP-1003 — Eclipse BioMaterials (Authorized + Approval)": ("OPP-1003", "USR-5003"),
    "OPP-1003 — Eclipse BioMaterials (UNAUTHORIZED)": ("OPP-1003", "USR-5007"),
}

USER_LABELS = {
    "USR-5001": "Maya Levin (Account Owner)",
    "USR-5002": "Owen Patel (Account Owner)",
    "USR-5003": "Nora Chen (Restricted Account Owner)",
    "USR-5004": "Sam Hale (Sales Leader)",
    "USR-5005": "Rina Vale (Deal Desk Approver)",
    "USR-5007": "Harper Noor (Unauthorized Requester)",
}

# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

def _init_session():
    defaults = {
        "run_state": None,
        "brief_md": None,
        "approval_reviewer": "Demo Reviewer",
        "last_trace_path": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _run_pipeline(opp_id: str, user_id: str, status_cb=None) -> dict:
    graph = get_compiled_graph()
    initial: DealState = {
        "opportunity_id": opp_id,
        "user_id": user_id,
        "permission_result": None,
        "deal_snapshot": None,
        "evidence_chunks": [],
        "conversation_findings": None,
        "stakeholder_map": None,
        "recommended_actions": [],
        "pending_approvals": [],
        "approved_items": [],
        "brief": None,
        "synthesis": None,
        "trace": [],
        "errors": [],
    }
    result = graph.invoke(initial, status_cb=status_cb)
    return result


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

_init_session()

with st.sidebar:
    st.title("🔷 Deal Intelligence")
    st.caption("Cato Networks — GTM AI Engineer Demo")
    st.divider()

    st.subheader("Demo Scenarios")

    OPP_LABELS = {
        "OPP-1001": "OPP-1001 — Northstar Foods",
        "OPP-1002": "OPP-1002 — Meridian Appliances",
        "OPP-1003": "OPP-1003 — Eclipse BioMaterials (restricted)",
    }

    opp_id = st.selectbox(
        "Opportunity",
        list(OPP_LABELS.keys()),
        format_func=lambda x: OPP_LABELS[x],
    )
    user_id = st.selectbox(
        "Account Owner / Requester",
        list(USER_LABELS.keys()),
        format_func=lambda x: f"{x} — {USER_LABELS[x]}",
    )

    st.divider()
    generate_btn = st.button("⚡ Generate Brief", type="primary", use_container_width=True)

    st.divider()
    st.subheader("Past Runs")
    runs = list_runs()
    if runs:
        run_labels = {p.name: p for p in runs[:10]}
        selected_run = st.selectbox("Load saved run", ["—"] + list(run_labels.keys()))
        if selected_run != "—" and st.button("Load", use_container_width=True):
            loaded = load_run(run_labels[selected_run])
            st.session_state["run_state"] = loaded
            brief_data = loaded.get("brief")
            if brief_data:
                from src.state import DealBrief
                brief_obj = DealBrief.model_validate(brief_data)
                st.session_state["brief_md"] = format_brief(brief_obj)
    else:
        st.caption("No saved runs yet.")

# ---------------------------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------------------------

if generate_btn:
    with st.status("Running multi-agent pipeline…", expanded=True) as status_box:
        try:
            def _update_status(msg: str):
                status_box.update(label=msg)

            result = _run_pipeline(opp_id, user_id, status_cb=_update_status)
            st.session_state["run_state"] = result
            if result.get("brief"):
                st.session_state["brief_md"] = format_brief(result["brief"])
                status_box.update(label="Brief ready.", state="complete", expanded=False)
            else:
                st.session_state["brief_md"] = None
                pending = result.get("pending_approvals", [])
                perm = result.get("permission_result")
                perm_allowed = perm.allowed if perm is not None else True
                if pending:
                    status_box.update(label=f"Awaiting approval for {len(pending)} item(s).", state="complete", expanded=False)
                elif not perm_allowed:
                    status_box.update(label="Access denied.", state="error", expanded=False)
                else:
                    status_box.update(label="Done.", state="complete", expanded=False)
            path = save_run(opp_id, user_id, {
                k: (v.model_dump() if hasattr(v, "model_dump") else v)
                for k, v in result.items()
                if k not in ("evidence_chunks",)
            })
            st.session_state["last_trace_path"] = str(path)
        except Exception as e:
            status_box.update(label=f"Pipeline error: {e}", state="error")
            st.error(f"Pipeline error: {e}")
            raise

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

run_state = st.session_state.get("run_state")

if run_state is None:
    st.title("Strategic Deal Intelligence Assistant")
    st.info("Select an opportunity and user in the sidebar, then click **Generate Brief**.")

    st.subheader("Available Demo Scenarios")
    for label, (opp, usr) in DEMO_SCENARIOS.items():
        st.markdown(f"- **{label}** — `{opp}` as `{usr}`")
    st.stop()

# ---------------------------------------------------------------------------
# Permission denied screen
# ---------------------------------------------------------------------------

perm = run_state.get("permission_result")
if perm and not (perm.get("allowed") if isinstance(perm, dict) else perm.allowed):
    st.error("🚫 Access Denied")
    denial = (perm.get("denial_reason") if isinstance(perm, dict) else perm.denial_reason) or "Unknown reason."
    st.warning(denial)
    st.caption("No deal data, source summaries, or evidence have been retrieved or displayed.")
    with st.expander("Permission trace"):
        for ev in run_state.get("trace", []):
            ev_d = ev if isinstance(ev, dict) else ev.model_dump()
            st.json(ev_d)
    st.stop()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_brief, tab_approvals, tab_traces, tab_evidence = st.tabs([
    "📄 Brief", "🔒 Approvals", "🔍 Agent Traces", "📚 Source Evidence"
])

# ---- Brief tab ----
with tab_brief:
    if st.session_state.get("brief_md"):
        st.markdown(st.session_state["brief_md"])
        col_md, col_pdf = st.columns(2)
        with col_md:
            st.download_button(
                "⬇️ Download (.md)",
                data=st.session_state["brief_md"],
                file_name=f"brief_{opp_id}_{user_id}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with col_pdf:
            try:
                from src.pdf_export import brief_md_to_pdf
                pdf_bytes = brief_md_to_pdf(
                    st.session_state["brief_md"],
                    title=f"Deal Brief {opp_id}",
                )
                st.download_button(
                    "⬇️ Download (.pdf)",
                    data=pdf_bytes,
                    file_name=f"brief_{opp_id}_{user_id}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.button("⬇️ Download (.pdf)", disabled=True, use_container_width=True,
                          help=f"PDF export unavailable: {e}")
    else:
        # Check if awaiting approvals
        pending = run_state.get("pending_approvals", [])
        if pending:
            st.warning("⏳ Brief is pending approval of flagged recommendations. Go to the **Approvals** tab.")
        else:
            st.info("Brief not yet generated.")

# ---- Approvals tab ----
with tab_approvals:
    pending_raw = run_state.get("pending_approvals", [])
    approved_raw = run_state.get("approved_items", [])

    # Normalize to dicts
    def _to_dict(x):
        return x if isinstance(x, dict) else x.model_dump()

    pending_items = [_to_dict(i) for i in pending_raw]
    approved_items = [_to_dict(i) for i in approved_raw]

    if not pending_items and not approved_items:
        st.success("No approval items for this brief — all recommendations are within standard policy.")
    else:
        st.subheader("Pending Approvals")
        reviewer = st.text_input("Reviewer name", value=st.session_state.get("approval_reviewer", "Demo Reviewer"))
        st.session_state["approval_reviewer"] = reviewer

        updated_pending = []
        newly_approved = []
        newly_rejected = []

        for item in pending_items:
            if item["status"] != "pending":
                approved_items.append(item)
                continue

            with st.container(border=True):
                cat_icon = {"pricing": "💰", "legal": "⚖️", "customer_facing": "📣", "low_confidence": "⚠️"}.get(
                    item["category"], "🔒"
                )
                st.markdown(f"**{cat_icon} {item['item_id']}** — `{item['category']}`")
                st.markdown(f"**Action:** {item['description']}")
                st.markdown(f"**Rationale:** {item['recommended_text']}")
                note = st.text_input("Review note (optional)", key=f"note_{item['item_id']}")
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("✅ Approve", key=f"approve_{item['item_id']}", type="primary"):
                        item["status"] = "approved"
                        item["reviewer"] = reviewer
                        item["review_note"] = note
                        item["reviewed_at"] = datetime.utcnow().isoformat()
                        newly_approved.append(item)
                        continue
                with col2:
                    if st.button("❌ Reject", key=f"reject_{item['item_id']}"):
                        item["status"] = "rejected"
                        item["reviewer"] = reviewer
                        item["review_note"] = note
                        item["reviewed_at"] = datetime.utcnow().isoformat()
                        newly_rejected.append(item)
                        continue
                updated_pending.append(item)

        # Update session state
        run_state["pending_approvals"] = updated_pending
        run_state["approved_items"] = approved_items + newly_approved + newly_rejected
        st.session_state["run_state"] = run_state

        # If all resolved, compile brief
        all_items = updated_pending + approved_items + newly_approved + newly_rejected
        if all_items and all(i["status"] != "pending" for i in all_items):
            if not st.session_state.get("brief_md"):
                with st.spinner("Compiling brief after approvals…"):
                    from src.graph import brief_compile_node
                    from src.state import RecommendedAction, DealBrief
                    # Reconstruct actions with approval context
                    approved_ids = {i["action_id"] for i in newly_approved + approved_items if i["status"] == "approved"}
                    actions = run_state.get("recommended_actions", [])
                    updated_state = dict(run_state)
                    updated_state["synthesis"] = run_state.get("synthesis", {})
                    compiled = brief_compile_node(updated_state)
                    brief_obj = compiled["brief"]
                    # Attach approval items to brief
                    brief_obj.approval_items = [
                        ApprovalItem.model_validate(i) for i in all_items
                    ]
                    md = format_brief(brief_obj)
                    st.session_state["brief_md"] = md
                    run_state["brief"] = brief_obj.model_dump()
                    st.session_state["run_state"] = run_state
                    save_run(opp_id, user_id, run_state)
                st.success("Brief compiled! Switch to the **Brief** tab.")
                st.rerun()

        if approved_items or newly_approved or newly_rejected:
            st.subheader("Resolved Approvals")
            for item in approved_items + newly_approved + newly_rejected:
                icon = "✅" if item["status"] == "approved" else "❌"
                st.markdown(f"{icon} **{item['item_id']}** — {item.get('reviewer', '')} — {item.get('review_note', '')}")

# ---- Traces tab ----
with tab_traces:
    st.subheader("Agent Invocation Trace")
    trace_events = run_state.get("trace", [])

    # Cost summary banner
    cost_ev = next((e for e in trace_events
                    if (e if isinstance(e, dict) else e.model_dump()).get("event_type") == "cost_summary"), None)
    if cost_ev:
        cost_d = (cost_ev if isinstance(cost_ev, dict) else cost_ev.model_dump()).get("details", {})
        cols = st.columns(3)
        cols[0].metric("Total Cost", f"${cost_d.get('total_cost_usd', 0):.4f}")
        cols[1].metric("Input Tokens", f"{cost_d.get('total_input_tokens', 0):,}")
        cols[2].metric("Output Tokens", f"{cost_d.get('total_output_tokens', 0):,}")
        with st.expander("Cost breakdown by model"):
            st.json(cost_d.get("by_model", {}))
        st.divider()

    if not trace_events:
        st.info("No trace events.")

    ICONS = {
        "agent_start": "▶️", "agent_end": "✅", "llm_call": "🤖",
        "retrieval": "🔍", "approval": "🔒", "permission_check": "🛡️",
        "cost_summary": "💰", "error": "❌", "guardrail": "🚧",
        "prompt_injection_scan": "🛡️",
    }
    for i, ev in enumerate(trace_events):
        ev_d = ev if isinstance(ev, dict) else ev.model_dump()
        etype = ev_d.get("event_type", "")
        icon = ICONS.get(etype, "•")
        agent = ev_d.get("agent", "")
        model_tag = f" [{ev_d['model']}]" if ev_d.get("model") else ""
        cost_tag = f" ${ev_d['cost_usd']:.5f}" if ev_d.get("cost_usd") else ""
        label = f"{icon} [{i+1}] {agent}{model_tag}{cost_tag} — {etype}"

        with st.expander(label, expanded=(etype == "error")):
            if ev_d.get("prompt"):
                st.markdown("**Prompt sent to LLM:**")
                st.code(ev_d["prompt"], language="text")
            if ev_d.get("response"):
                st.markdown("**LLM response:**")
                st.code(ev_d["response"], language="json")
            if ev_d.get("input_tokens"):
                st.caption(
                    f"Tokens: {ev_d['input_tokens']:,} in / {ev_d.get('output_tokens',0):,} out"
                    f" | Cost: ${ev_d.get('cost_usd', 0):.5f}"
                )
            if ev_d.get("details"):
                st.json(ev_d["details"])

    if st.session_state.get("last_trace_path"):
        st.caption(f"Saved to: `{st.session_state['last_trace_path']}`")

# ---- Evidence tab ----
with tab_evidence:
    st.subheader("Retrieved Evidence Chunks")
    chunks_raw = run_state.get("evidence_chunks", [])
    if not chunks_raw:
        st.info("No evidence retrieved (permission denied or no results).")
    else:
        # Group by source type
        import pandas as pd
        rows = []
        for c in chunks_raw:
            cd = c if isinstance(c, dict) else c.model_dump()
            rows.append({
                "source_id": cd["source_id"],
                "source_type": cd["source_type"],
                "source_file": cd["source_file"],
                "relevance": cd["relevance_score"],
                "text_preview": cd["text"][:200] + ("…" if len(cd["text"]) > 200 else ""),
            })
        df = pd.DataFrame(rows).sort_values("relevance", ascending=False)
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Full Chunk Text")
        for c in sorted(chunks_raw, key=lambda x: -(x if isinstance(x, dict) else x.model_dump()).get("relevance_score", 0))[:20]:
            cd = c if isinstance(c, dict) else c.model_dump()
            with st.expander(f"`{cd['source_id']}` | {cd['source_type']} | score={cd['relevance_score']:.3f}"):
                st.markdown(f"**File:** `{cd['source_file']}`")
                st.text(cd["text"])

"""Quick smoke test — run from project root."""
from dotenv import load_dotenv
load_dotenv()

from src.graph import get_compiled_graph, brief_compile_node
from src.approval import apply_approval

graph = get_compiled_graph()
r = graph.invoke({
    "opportunity_id": "OPP-1001", "user_id": "USR-5001",
    "permission_result": None, "deal_snapshot": None,
    "evidence_chunks": [], "conversation_findings": None,
    "stakeholder_map": None, "recommended_actions": [],
    "pending_approvals": [], "approved_items": [],
    "brief": None, "synthesis": None, "trace": [], "errors": [],
})

print("=== TRACE EVENTS ===")
for ev in r["trace"]:
    ev_d = ev if isinstance(ev, dict) else ev.model_dump()
    model = ev_d.get("model", "")
    cost  = ev_d.get("cost_usd")
    inp   = ev_d.get("input_tokens")
    out   = ev_d.get("output_tokens")
    parts = [f"[{ev_d['event_type']}]", ev_d.get("agent", "")]
    if model: parts.append(f"model={model}")
    if cost:  parts.append(f"cost=${cost:.5f}")
    if inp:   parts.append(f"tokens={inp}in/{out}out")
    print("  " + " ".join(str(p) for p in parts if p))

print()
print("=== COST SUMMARY ===")
cost_ev = next(
    (e for e in r["trace"]
     if (e if isinstance(e, dict) else e.model_dump()).get("event_type") == "cost_summary"),
    None
)
if cost_ev:
    d = (cost_ev if isinstance(cost_ev, dict) else cost_ev.model_dump())["details"]
    print(f"Total cost: ${d['total_cost_usd']:.5f}")
    print(f"Total tokens: {d['total_input_tokens']:,} in / {d['total_output_tokens']:,} out")
    for model, stats in d["by_model"].items():
        print(f"  {model}: {stats['calls']} calls, ${stats['cost_usd']:.5f}")

print()
print(f"Errors: {r['errors']}")
print(f"Pending approvals: {len(r['pending_approvals'])}")
print(f"Actions generated: {len(r['recommended_actions'])}")

# Verify prompt+response are captured in LLM trace events
llm_events = [
    (e if isinstance(e, dict) else e.model_dump())
    for e in r["trace"]
    if (e if isinstance(e, dict) else e.model_dump()).get("event_type") == "llm_call"
]
print(f"\nLLM call trace events: {len(llm_events)}")
for ev in llm_events:
    has_prompt   = bool(ev.get("prompt"))
    has_response = bool(ev.get("response"))
    print(f"  {ev['agent']} [{ev['model']}] prompt={has_prompt} response={has_response}")

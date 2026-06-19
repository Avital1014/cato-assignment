"""
Eval runner — executes all scenarios and prints a scored report.

Usage:
    python -m eval.runner                 # run all 4 scenarios (calls live LLM)
    python -m eval.runner --from-saved    # score saved sample_outputs only (no LLM cost)
    python -m eval.runner --scenario 0    # run a single scenario by index
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

# Force UTF-8 output on Windows so assertion names with special chars don't crash
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Ensure project root is on the path when run as a module
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from eval.assertions import EvalResult
from eval.scenarios import SCENARIOS, EvalScenario
from src.brief_formatter import format_brief
from src.graph import get_compiled_graph
from src.state import DealBrief, DealState


# ---------------------------------------------------------------------------
# State builders
# ---------------------------------------------------------------------------

def _empty_state(opp_id: str, user_id: str) -> DealState:
    return {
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


def _run_live(scenario: EvalScenario) -> dict:
    graph = get_compiled_graph()
    state = graph.invoke(_empty_state(scenario.opportunity_id, scenario.user_id))
    # Attach rendered brief markdown for content assertions
    if state.get("brief"):
        brief_obj = state["brief"]
        if not isinstance(brief_obj, DealBrief):
            brief_obj = DealBrief.model_validate(brief_obj)
        state["_brief_md"] = format_brief(brief_obj)
    else:
        state["_brief_md"] = ""
    return state


def _load_saved(scenario: EvalScenario) -> dict | None:
    """Try to find a matching saved run in sample_outputs/ or traces/."""
    root = Path(__file__).parent.parent

    # Check sample_outputs first (committed artifacts)
    opp = scenario.opportunity_id
    user = scenario.user_id

    # For the denial scenario we have a JSON
    if not scenario.assertions or scenario.assertions[0].__name__ == "assert_access_denied":
        denial_path = root / "sample_outputs" / f"denial_{opp}_unauthorized.json"
        if denial_path.exists():
            data = json.loads(denial_path.read_text())
            # Reconstruct minimal state from the denial artifact
            from src.state import PermissionResult
            return {
                "permission_result": PermissionResult(
                    user_id=user,
                    user_name="Harper Noor",
                    role="unknown",
                    opportunity_id=opp,
                    allowed=False,
                    denial_reason=data.get("denial_reason", ""),
                ),
                "evidence_chunks": [],
                "brief": None,
                "_brief_md": "",
                "errors": [],
                "trace": [],
                "pending_approvals": [],
                "approved_items": [],
                "recommended_actions": [],
            }

    # For brief scenarios load the .md artifact
    brief_path = root / "sample_outputs" / f"brief_{opp}_{user}.md"
    if not brief_path.exists():
        # Try the generic authorized path for OPP-1003
        brief_path = root / "sample_outputs" / f"brief_{opp}_authorized.md"
    if not brief_path.exists():
        return None

    brief_md = brief_path.read_text(encoding="utf-8")

    # For OPP-1003 also load approval flow
    approval_path = root / "sample_outputs" / f"approval_flow_{opp}.json"
    pending_approvals = []
    if approval_path.exists():
        flow = json.loads(approval_path.read_text())
        pending_approvals = flow.get("pending_approvals", [])

    # Reconstruct a minimal state dict that assertions can work against
    from src.state import PermissionResult
    perm = PermissionResult(
        user_id=user,
        user_name="Saved Run User",
        role="ae",
        opportunity_id=opp,
        allowed=True,
        allowed_source_types=["gong", "salesforce", "slack", "pricing", "policy"],
        can_view_sensitive_pricing=(user == "USR-5003"),
        can_view_restricted_account=(user in ("USR-5003", "USR-5005")),
    )

    # Fake a minimal state — no live trace, no cost data
    return {
        "permission_result": perm,
        "brief": {"opportunity_id": opp},  # non-None sentinel
        "_brief_md": brief_md,
        "evidence_chunks": _fake_chunks_from_md(brief_md),
        "errors": [],
        "trace": [],            # no live trace in saved artifacts
        "pending_approvals": pending_approvals,
        "approved_items": [],
        "recommended_actions": [],
        "stakeholder_map": _fake_stakeholder_map_from_md(brief_md),
    }


def _fake_chunks_from_md(brief_md: str) -> list[dict]:
    """Extract source rows from the brief's Source Evidence table."""
    import re
    chunks = []
    for line in brief_md.splitlines():
        m = re.match(r"\|\s*`([^`]+)`\s*\|\s*(\w+)\s*\|", line)
        if m:
            source_id, source_type = m.group(1), m.group(2)
            chunks.append({"source_id": source_id, "source_type": source_type,
                           "source_file": "", "text": "", "relevance_score": 0.5,
                           "opportunity_id": "", "metadata": {}})
    return chunks


def _fake_stakeholder_map_from_md(brief_md: str) -> dict:
    """Return non-empty stakeholder map if the section has table rows."""
    import re
    stakeholders = []
    in_section = False
    for line in brief_md.splitlines():
        if "## 4. Stakeholder Map" in line:
            in_section = True
            continue
        if in_section and line.startswith("## "):
            break
        if in_section and line.startswith("| ") and "---" not in line and "Name" not in line:
            cols = [c.strip() for c in line.split("|") if c.strip()]
            if len(cols) >= 3:
                stakeholders.append({"full_name": cols[0], "title": cols[1],
                                     "role": cols[2], "sentiment": "", "influence_level": "",
                                     "key_concern": "", "citations": [], "contact_id": ""})
    return {"opportunity_id": "", "stakeholders": stakeholders,
            "missing_roles": [], "gap_analysis": ""}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def run_scenario(scenario: EvalScenario, live: bool) -> tuple[dict, list[EvalResult]]:
    if live:
        state = _run_live(scenario)
    else:
        state = _load_saved(scenario)
        if state is None:
            print(f"  [SKIP] No saved artifact found for {scenario.label}")
            return {}, []
        # Mark state as saved-mode so trace/cost/action assertions can skip gracefully
        state["_saved_mode"] = True

    results = []
    for assertion in scenario.assertions:
        try:
            result = assertion(state)
        except Exception as exc:
            result = EvalResult(
                name=getattr(assertion, "__name__", str(assertion)),
                passed=False,
                detail=f"Assertion raised: {exc}",
            )
        results.append(result)

    return state, results


def _print_report(scenario: EvalScenario, results: list[EvalResult], elapsed: float):
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    avg_score = sum(r.score for r in results) / total if total else 0
    status = "PASS" if passed == total else f"PARTIAL {passed}/{total}"

    print(f"\n{'='*70}")
    print(f"  [{status}]  {scenario.label}")
    print(f"  Score: {avg_score:.0%}  |  elapsed: {elapsed:.1f}s")
    print(f"{'='*70}")
    for r in results:
        icon = "  OK " if r.passed else "  FAIL"
        score_tag = f" [{r.score:.0%}]" if r.score < 1.0 else ""
        print(f"{icon} {r.name}{score_tag}")
        if not r.passed or r.detail:
            print(f"         {r.detail}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Eval pipeline for Cato Deal Intelligence")
    parser.add_argument("--from-saved", action="store_true",
                        help="Score saved sample_outputs only — no LLM calls")
    parser.add_argument("--scenario", type=int, default=None,
                        help="Run only scenario at this index (0-based)")
    args = parser.parse_args()

    live = not args.from_saved
    scenarios = SCENARIOS
    if args.scenario is not None:
        scenarios = [SCENARIOS[args.scenario]]

    mode = "LIVE (real LLM calls)" if live else "SAVED ARTIFACTS (no LLM calls)"
    print(f"\nCato Deal Intelligence — Eval Pipeline")
    print(f"Mode: {mode}")
    print(f"Scenarios: {len(scenarios)}")

    all_results: list[EvalResult] = []
    for scenario in scenarios:
        t0 = time.time()
        _, results = run_scenario(scenario, live=live)
        elapsed = time.time() - t0
        if results:
            _print_report(scenario, results, elapsed)
            all_results.extend(results)

    if all_results:
        total_pass = sum(1 for r in all_results if r.passed)
        total = len(all_results)
        avg = sum(r.score for r in all_results) / total
        print(f"\n{'='*70}")
        print(f"  OVERALL: {total_pass}/{total} assertions passed  |  avg score: {avg:.0%}")
        print(f"{'='*70}\n")
        sys.exit(0 if total_pass == total else 1)


if __name__ == "__main__":
    main()

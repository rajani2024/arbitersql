"""
severe_action_check_node — Task 6's graph node. Thin wrapper around
severe_action_check.py's real decision logic (matching the
cost_check_node.py / cost_estimator.py split already used elsewhere in
this project: orchestration wrapper here, real logic lives in
app/guardrail/).

Reads from State: user_id, role, sql, policy_verdict, classifier_result,
retry_decision, rejection_pattern_result (if already set by a prior node
this same run)
Writes to State: severe_action_result

TWO DIFFERENT SOURCES for the rejection-pattern data, matching the two
distinct insertion points in the graph:

  1. After rejected_node / abandoned_node / cost_rejected_node: those
     nodes already called record_and_evaluate_rejection and stored the
     FULL result (including "window") in State via
     rejection_pattern_result. This node reads it directly -- no
     second Redis round-trip for data a prior node this same run
     already fetched.

  2. Before escalated_node (the "escalate_to_human" outcome from
     retry_decision_agent): NOTHING recorded a new rejection at this
     point -- an escalation isn't itself a rejection category in
     rejection_pattern.py's taxonomy. This node calls
     compute_rejection_pattern() itself, READ-ONLY (via
     get_rejection_window under the hood) -- looking at the user's
     EXISTING history without adding a new event for "got escalated,"
     since that's not what record_and_evaluate_rejection's categories
     are for.

trigger_description is derived automatically from whichever shape of
State this node actually sees -- no separate parameter needed at the
graph-wiring level.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))

from severe_action_check import check_severe_action
from rejection_pattern import compute_rejection_pattern


def _build_trigger_description(state: dict) -> str:
    """Derives a human-readable description of what triggered this
    check, purely from what's already in State -- avoids needing a
    separate parameter threaded through from graph.py's routing."""
    final_status = state.get("final_status")
    if final_status == "blocked":
        return "Query hard-blocked by the guardrail (RBAC or plausibility)."
    elif final_status == "abandoned":
        return "Query abandoned after exhausting retries."
    elif final_status == "rejected_cost":
        return "Query rejected for catastrophic estimated cost."
    elif final_status == "executed" and state.get("partial_compliance"):
        return ("Query executed successfully, but the generator declined part of a "
                "multi-part request (partial compliance) -- see declined_part_summary.")

    retry_decision = state.get("retry_decision") or {}
    if retry_decision.get("action") == "escalate_to_human":
        return "Query is about to be escalated to a human for review."

    return "Severe-action check invoked (unrecognized trigger shape -- check graph wiring)."


def severe_action_check_node(state: dict) -> dict:
    user_id = state["user_id"]
    thread_id = state.get("thread_id")  # not currently a State field -- None is fine, audit record just omits it

    pattern_result = state.get("rejection_pattern_result")
    if pattern_result is None:
        # The escalation insertion point -- nothing recorded a new
        # rejection event, so read the user's EXISTING history only.
        pattern_result = compute_rejection_pattern(user_id)

    trigger_description = _build_trigger_description(state)

    decision = check_severe_action(state, pattern_result, trigger_description, thread_id=thread_id)

    return {"severe_action_result": decision}


if __name__ == "__main__":
    # Structural pre-check only -- confirms the "no history -> skipped,
    # no agent call, no side effects" path works correctly through the
    # full node, without needing real Redis/Anthropic/MySQL/SMTP.
    fake_state_no_history = {
        "user_id": "teller_demo_1",
        "role": "teller",
        "sql": "",
        "final_status": "abandoned",
        "policy_verdict": None,
        "classifier_result": None,
        "rejection_pattern_result": {
            "cold_start": True, "window": [], "rejection_rate_score": 0.0,
            "diversity_score": 0.0, "recent_rejection_count": 0,
            "distinct_categories": [], "avg_rate_per_hour": 0.0,
        },
    }
    print("=== No rejection history -- should skip cleanly, no side effects ===")
    result = severe_action_check_node(fake_state_no_history)
    print(result)
    assert result["severe_action_result"]["action"] == "skipped"
    print("CONFIRMED: correctly skips when rejection_pattern_result already carries an empty window.")

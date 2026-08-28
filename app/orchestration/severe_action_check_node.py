"""
The graph node that runs the severe-action check. It is a thin wrapper
around severe_action_check.py's decision logic (orchestration wrapper
here, real logic in app/guardrail/). It reads ``user_id``, ``role``,
``sql``, ``policy_verdict``, ``classifier_result``, ``retry_decision``
and ``rejection_pattern_result`` from State and writes
``severe_action_result``.

The rejection-pattern data comes from one of two sources depending on
the insertion point: after a rejection node, it is already in State
(``rejection_pattern_result``, including the raw window), so the node
reads it directly; before escalation, nothing recorded a rejection, so
the node calls ``compute_rejection_pattern`` read-only against the
user's existing history. The trigger description is derived from the
shape of State, so no extra parameter is needed at the graph-wiring
level.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))

from severe_action_check import check_severe_action
from rejection_pattern import compute_rejection_pattern


def _build_trigger_description(state: dict) -> str:
    """Derive a human-readable description of what triggered this check
    from the current State.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``final_status``,
        ``partial_compliance`` and ``retry_decision``.

    Returns
    -------
    str
        A sentence describing the trigger (a hard block, an abandon, a
        cost rejection, a partial-compliance execute, or an imminent
        escalation), or a fallback sentence for an unrecognized State
        shape.

    Example
    -------
    >>> _build_trigger_description({"final_status": "abandoned"})
    'Query abandoned after exhausting retries.'
    """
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
    """Run the severe-action check for the current request and record its
    decision in State.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``user_id``, ``thread_id`` and
        ``rejection_pattern_result``, and passes the whole State through
        to ``check_severe_action``.

    Returns
    -------
    dict
        A State update ``{"severe_action_result": {"action":
        "block"|"no_action"|"skipped", "reasoning": str, ...}}``.

    Example
    -------
    >>> severe_action_check_node({"user_id": "teller_demo_1", "final_status": "abandoned", "rejection_pattern_result": {"window": []}})
    {'severe_action_result': {'action': 'skipped', 'reasoning': '...'}}
    """
    user_id = state["user_id"]
    thread_id = state.get("thread_id")  # None is fine; the audit record just omits it

    pattern_result = state.get("rejection_pattern_result")
    if pattern_result is None:
        # The escalation insertion point: nothing recorded a new
        # rejection, so read the user's existing history only.
        pattern_result = compute_rejection_pattern(user_id)

    trigger_description = _build_trigger_description(state)

    decision = check_severe_action(state, pattern_result, trigger_description, thread_id=thread_id)

    return {"severe_action_result": decision}


if __name__ == "__main__":
    # Exercises the "no history -> skipped, no agent call, no side
    # effects" path through the full node, without real
    # Redis/Anthropic/MySQL/SMTP.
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

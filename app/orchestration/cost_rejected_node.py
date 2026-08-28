"""
The terminal graph node for a catastrophic cost verdict. It is never
followed by a retry, since a query that expensive (typically an
unconditioned cross-join) is not something a rewrite fixes
automatically and safely. It sets ``final_status`` and
``final_message`` from the cost verdict's reason and records the
rejection into the rejection-pattern tracker. It reads
``cost_check_result`` and ``user_id`` from State.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))

from rejection_pattern import record_and_evaluate_rejection


def cost_rejected_node(state: dict) -> dict:
    """Finalize a cost-rejected query and record it in the
    rejection-pattern tracker.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``cost_check_result`` and
        ``user_id``.

    Returns
    -------
    dict
        A State update with ``final_status`` ``"rejected_cost"``,
        ``final_message`` and ``rejection_pattern_result``.

    Example
    -------
    >>> cost_rejected_node({"user_id": "admin_demo_1", "cost_check_result": {"action": "catastrophic", "reason": "Estimated query cost ... exceeds the catastrophic threshold ...", "query_cost": 2.1e12}})
    {'final_status': 'rejected_cost', 'final_message': 'Query rejected: ...', 'rejection_pattern_result': {...}}
    """
    reason = state["cost_check_result"]["reason"]

    pattern_result = record_and_evaluate_rejection(
        user_id=state["user_id"],
        reason_category="cost_catastrophic",
        detail=reason,
    )
    print(f"  >>> Rejection recorded (category='cost_catastrophic') -- "
          f"rejection_rate_score={pattern_result['rejection_rate_score']}, "
          f"diversity_score={pattern_result['diversity_score']}, "
          f"recent_rejection_count={pattern_result['recent_rejection_count']}")

    return {
        "final_status": "rejected_cost",
        "final_message": f"Query rejected: {reason}",
        "rejection_pattern_result": pattern_result,
    }


if __name__ == "__main__":
    fake_state = {
        "user_id": "admin_demo_1",
        "cost_check_result": {
            "action": "catastrophic",
            "reason": "Estimated query cost (2,101,954,777,741) exceeds the catastrophic threshold (10,000,000).",
            "query_cost": 2101954777740.77,
        }
    }
    print(cost_rejected_node(fake_state))

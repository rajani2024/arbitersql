"""
cost_rejected_node — terminal handler for a catastrophic cost verdict.
Unlike a security rejection, this is never followed by a retry -- an
unconditioned cross-join isn't something a rewrite fixes automatically
and safely; it needs a human to look at what the question actually
needed.

Reads from State: cost_check_result, user_id
Writes to State: final_status, final_message

Also records this rejection into the Task 3 rejection-pattern tracker.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))

from rejection_pattern import record_and_evaluate_rejection


def cost_rejected_node(state: dict) -> dict:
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

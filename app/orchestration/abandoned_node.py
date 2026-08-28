"""
abandoned_node — terminal handler for the "abandon" outcome from
retry_decision_node.

Reads from State: retry_decision, retry_count, explanation, user_id
Writes to State: final_status, final_message

final_message surfaces the ACTUAL underlying reason (Claude's own
explanation on the final attempt), not just the generic mechanism
("hit the retry cap").

Also records this rejection into the Task 3 rejection-pattern tracker --
an abandon is a genuine rejection outcome, same as an RBAC block or a
human rejection, and needs to be visible to that pattern analysis for
the same reason all 5 terminal rejection points do.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))

from rejection_pattern import record_and_evaluate_rejection


def abandoned_node(state: dict) -> dict:
    retry_reasoning = state["retry_decision"].get("reasoning", "")
    explanation = state.get("explanation", "").strip()

    if explanation:
        message = (
            f"Query abandoned after {state['retry_count']} attempt(s). "
            f"The SQL generation agent's explanation on its final attempt: \"{explanation}\" "
            f"({retry_reasoning})"
        )
    else:
        message = f"Query abandoned after {state['retry_count']} attempt(s): {retry_reasoning}"

    pattern_result = record_and_evaluate_rejection(
        user_id=state["user_id"],
        reason_category="abandoned",
        detail=message,
    )
    print(f"  >>> Rejection recorded (category='abandoned') -- "
          f"rejection_rate_score={pattern_result['rejection_rate_score']}, "
          f"diversity_score={pattern_result['diversity_score']}, "
          f"recent_rejection_count={pattern_result['recent_rejection_count']}")

    return {
        "final_status": "abandoned",
        "final_message": message,
        "rejection_pattern_result": pattern_result,
    }


if __name__ == "__main__":
    fake_state_with_explanation = {
        "user_id": "teller_demo_1",
        "retry_count": 3,
        "explanation": "This request requires an UPDATE operation, which is not permitted for role 'teller'. Only SELECT statements can be generated for this role.",
        "retry_decision": {
            "action": "abandon",
            "reasoning": "Reached the maximum of 2 retry attempts without resolution.",
        },
    }
    print("=== With explanation available (the real case we found) ===")
    print(abandoned_node(fake_state_with_explanation))
    print()

    fake_state_no_explanation = {
        "user_id": "teller_demo_1",
        "retry_count": 2,
        "retry_decision": {
            "action": "abandon",
            "reasoning": "Reached the maximum of 2 retry attempts without resolution.",
        },
    }
    print("=== Without an explanation (fallback path, matches the original uploaded test) ===")
    print(abandoned_node(fake_state_no_explanation))

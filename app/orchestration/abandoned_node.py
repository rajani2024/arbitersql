"""
The terminal graph node for the "abandon" outcome from
retry_decision_node. It sets ``final_status`` and a ``final_message``
that surfaces the generator's own explanation on the final attempt
where one exists, not just the "hit the retry cap" mechanism. It also
records the abandon into the rejection-pattern tracker, since an abandon
is a genuine rejection outcome. It reads ``retry_decision``,
``retry_count``, ``explanation`` and ``user_id`` from State.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))

from rejection_pattern import record_and_evaluate_rejection


def abandoned_node(state: dict) -> dict:
    """Finalize an abandoned query and record the abandon in the
    rejection-pattern tracker.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``retry_decision``,
        ``retry_count``, ``explanation`` and ``user_id``.

    Returns
    -------
    dict
        A State update with ``final_status`` ``"abandoned"``,
        ``final_message`` and ``rejection_pattern_result``.

    Example
    -------
    >>> abandoned_node({"user_id": "teller_demo_1", "retry_count": 2, "retry_decision": {"action": "abandon", "reasoning": "Reached the maximum of 2 retry attempts without resolution."}})
    {'final_status': 'abandoned', 'final_message': 'Query abandoned after 2 attempt(s): ...', 'rejection_pattern_result': {...}}
    """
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

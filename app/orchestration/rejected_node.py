"""
The terminal graph node for the BLOCK path. There is nothing left to
decide here: it sets ``final_status`` and ``final_message`` from the
guardrail verdict's reasons. It also records the block into the
rejection-pattern tracker (as ``plausibility_block`` or ``rbac_block``,
depending on which detector fired), since a block is a genuine rejection
outcome that the pattern analysis needs to see. It reads
``policy_verdict`` and ``user_id`` from State.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))

from rejection_pattern import record_and_evaluate_rejection


def rejected_node(state: dict) -> dict:
    """Finalize a blocked query and record the block in the
    rejection-pattern tracker.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``policy_verdict`` and
        ``user_id``.

    Returns
    -------
    dict
        A State update with ``final_status`` ``"blocked"``,
        ``final_message``, and ``rejection_pattern_result``.

    Example
    -------
    >>> rejected_node({"user_id": "teller_demo_1", "policy_verdict": {"action": "block", "reasons": ["Operation 'UPDATE' is not permitted for role 'teller'."], "detector_results": {"role_policy": {}}}})
    {'final_status': 'blocked', 'final_message': "Query blocked: Operation 'UPDATE' is not permitted for role 'teller'.", 'rejection_pattern_result': {...}}
    """
    reasons = "; ".join(state["policy_verdict"]["reasons"])

    # The category depends on which detector blocked. "plausibility"
    # appears in detector_results only after RBAC has passed (an RBAC
    # block returns before plausibility runs), so its presence
    # unambiguously means plausibility was the cause.
    detector_results = state["policy_verdict"].get("detector_results", {})
    if "plausibility" in detector_results:
        category = "plausibility_block"
    else:
        category = "rbac_block"

    pattern_result = record_and_evaluate_rejection(
        user_id=state["user_id"],
        reason_category=category,
        detail=reasons,
    )
    print(f"  >>> Rejection recorded (category={category!r}) -- "
          f"rejection_rate_score={pattern_result['rejection_rate_score']}, "
          f"diversity_score={pattern_result['diversity_score']}, "
          f"recent_rejection_count={pattern_result['recent_rejection_count']}")

    return {
        "final_status": "blocked",
        "final_message": f"Query blocked: {reasons}",
        "rejection_pattern_result": pattern_result,
    }


if __name__ == "__main__":
    fake_state = {
        "user_id": "teller_demo_1",
        "policy_verdict": {
            "action": "block",
            "reasons": ["Operation 'UPDATE' is not permitted for role 'teller'."],
            "detector_results": {"role_policy": {"action": "block", "reasons": []}},
        }
    }
    print("=== Rejected node, role-policy block case ===")
    result = rejected_node(fake_state)
    print(result)

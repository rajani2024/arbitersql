"""
rejected_node — handles the BLOCK path.

Reads from State: policy_verdict, user_id
Writes to State: final_status, final_message

Deliberately simple and permanent -- unlike flagged_pending_node (a
placeholder awaiting the real retry agent), this genuinely IS the
finished behavior for a hard block: there's nothing more to decide,
just report why.

Also records this rejection into the Task 3 rejection-pattern tracker --
a BLOCK is a genuine rejection outcome, same as abandon/cost-catastrophic/
human-rejected, and needs to be visible to that pattern analysis for the
same reason all 5 terminal rejection points do.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))

from rejection_pattern import record_and_evaluate_rejection


def rejected_node(state: dict) -> dict:
    reasons = "; ".join(state["policy_verdict"]["reasons"])

    # Which detector caused the block determines the category --
    # "plausibility" is only present in detector_results once RBAC has
    # already passed (context_policy_engine.py returns immediately on an
    # RBAC block, before plausibility ever runs) -- so its presence
    # unambiguously means plausibility, not RBAC, was what blocked here.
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

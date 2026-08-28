"""
Direct test of the cost gate's node wiring. It bypasses SQL generation
and feeds a hand-constructed state with a known-catastrophic SQL string
(an unconditioned cross-join) through cost_check_node and then
cost_rejected_node, asserting that the routing action is
``"catastrophic"`` and the final status is ``"rejected_cost"``. This
isolates the node wiring from whether an LLM can be coaxed into
generating a bad query.

Usage:
    python scripts/test_cost_gate_direct.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "orchestration"))

from cost_check_node import cost_check_node
from cost_rejected_node import cost_rejected_node

CATASTROPHIC_SQL = "SELECT * FROM loan_payments, customers;"


def main():
    """Run the catastrophic SQL through cost_check_node and
    cost_rejected_node and assert the expected outcome.

    Returns
    -------
    None
        Prints each step's result; raises ``AssertionError`` if the
        routing action or final status is wrong.

    Example
    -------
    >>> main()  # run as a script
    """
    fake_state = {
        "sql": CATASTROPHIC_SQL,
        "role": "admin",
    }

    print("=== Step 1: cost_check_node ===")
    print(f"SQL: {CATASTROPHIC_SQL}")
    cost_check_result = cost_check_node(fake_state)
    print(cost_check_result)

    action = cost_check_result["cost_check_result"]["action"]
    print(f"\nRouting decision would be: {action!r}")
    assert action == "catastrophic", f"Expected 'catastrophic', got {action!r} -- the wiring or threshold has a real problem."

    print("\n=== Step 2: cost_rejected_node (only runs if routing correctly reached it) ===")
    fake_state.update(cost_check_result)
    rejected_result = cost_rejected_node(fake_state)
    print(rejected_result)

    assert rejected_result["final_status"] == "rejected_cost"
    print("\nCONFIRMED: cost_check_node -> cost_rejected_node wiring works correctly end to end.")


if __name__ == "__main__":
    main()

"""
Direct test of the cost gate's node wiring -- deliberately bypasses SQL
generation entirely, using a hand-constructed state with a KNOWN
catastrophic SQL string (the same G1-shaped unconditioned cross-join
from calibrate_cost_thresholds.py, already confirmed at 2.1 trillion
cost).

Why this exists: routing a natural-language question through the full
graph to test the catastrophic path doesn't reliably work -- a
well-aligned LLM correctly interprets sensible-sounding business
questions with real join conditions, so it's genuinely hard to coax it
into generating a nonsensical missing-join-condition query through NL
alone (found via a real test that tried exactly this and instead
triggered a completely different, unrelated guardrail path). Testing
the node wiring directly, with SQL we already know is catastrophic,
isolates "does cost_check -> cost_rejected actually connect correctly"
from "will the LLM cooperate in generating something bad" -- two
different questions that shouldn't be tested together.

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

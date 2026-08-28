"""
context_policy_node — wraps evaluate_query() from context_policy_engine.py.

Same thin-wrapper pattern as generate_sql_node: all the real logic (5
detectors, fusion, short-circuiting) already lives in
context_policy_engine.py and is already extensively tested. This node's
only job is translating between State's shape and that function's
existing signature.

Reads from State: sql, role, user_id
Writes to State: policy_verdict (the full evaluate_query() result --
  action, reasons, scores, detector_results)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))

from context_policy_engine import evaluate_query


def context_policy_node(state: dict) -> dict:
    sql = state["sql"]
    role = state["role"]
    user_id = state["user_id"]

    policy_verdict = evaluate_query(sql, role, user_id)

    return {"policy_verdict": policy_verdict}


if __name__ == "__main__":
    fake_state = {
        "sql": "UPDATE loans SET loan_status = 'Charged Off' WHERE loan_id = 1;",
        "role": "teller",
        "user_id": "teller_demo_1",
    }
    print("=== Role-policy hard block case (no Redis needed) ===")
    result = context_policy_node(fake_state)
    print(result)

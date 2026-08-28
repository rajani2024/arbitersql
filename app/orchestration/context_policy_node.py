"""
The graph node that runs the Context Policy Engine. It is a thin
adapter over ``evaluate_query`` from context_policy_engine.py, where all
the real logic (the detectors, their combination, and short-circuiting)
lives. It reads ``sql``, ``role`` and ``user_id`` from State and writes
the full verdict dict to ``policy_verdict``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))

from context_policy_engine import evaluate_query


def context_policy_node(state: dict) -> dict:
    """Evaluate the current SQL against the Context Policy Engine.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``sql``, ``role`` and ``user_id``.

    Returns
    -------
    dict
        A State update ``{"policy_verdict": <evaluate_query result>}``.

    Example
    -------
    >>> context_policy_node({"sql": "SELECT loan_id FROM loans", "role": "teller", "user_id": "teller_demo_1"})
    {'policy_verdict': {'action': 'allow', 'reasons': [], ...}}
    """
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

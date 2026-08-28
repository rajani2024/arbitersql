"""
The graph node that runs the EXPLAIN-based cost gate between an approved
query and execution. It is only reached for queries the security
guardrail has already allowed, so no EXPLAIN call is spent on a query
about to be rejected. It reads ``sql`` and ``role`` from State and
writes the cost verdict (action, reason, query_cost) to
``cost_check_result``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from cost_estimator import explain_query, compute_cost_verdict


def cost_check_node(state: dict) -> dict:
    """Run EXPLAIN for the current query and turn it into a cost verdict.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``sql`` and ``role``.

    Returns
    -------
    dict
        A State update ``{"cost_check_result": {"action":
        "allow"|"catastrophic", "reason": str | None, "query_cost": float
        | None}}``.

    Example
    -------
    >>> cost_check_node({"sql": "SELECT loan_id FROM loans WHERE grade = 'A'", "role": "teller"})
    {'cost_check_result': {'action': 'allow', 'reason': None, 'query_cost': 2.1}}
    """
    sql = state["sql"]
    role = state["role"]

    explain_result = explain_query(sql, role)
    verdict = compute_cost_verdict(explain_result)

    return {
        "cost_check_result": {
            "action": verdict["action"],
            "reason": verdict["reason"],
            "query_cost": verdict["query_cost"],
        }
    }

"""
cost_check_node — runs between context_policy's ALLOW outcome and
execute. Only reached for queries the security guardrail has already
approved -- no point spending an EXPLAIN call on something about to be
rejected for security reasons anyway.

Reads from State: sql, role
Writes to State: cost_check_result (the full explain_query() + verdict)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from cost_estimator import explain_query, compute_cost_verdict


def cost_check_node(state: dict) -> dict:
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

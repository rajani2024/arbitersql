"""
The graph node that runs the approved SQL. It wraps ``execute_sql`` from
executor.py and, because execution is terminal either way, also sets
``final_status`` and ``final_message``. On a successful execution it
records the query into the user's behavioral history (query event and
provenance tag vector), and if the generator partially declined a
multi-part request it records a ``partial_decline`` rejection event on
that same successful run. Behavioral history is updated only on real
execution success, so a blocked, abandoned, or human-rejected query
never trains the detectors toward treating it as normal.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))

from executor import execute_sql
from query_parser import parse_query
from session_store import record_query_event
from provenance_novelty import record_query_for_provenance
from rejection_pattern import record_and_evaluate_rejection


def execute_node(state: dict) -> dict:
    """Execute the approved SQL, mark the request terminal, and update
    behavioral history on success.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``sql``, ``role``, ``user_id``,
        ``partial_compliance`` and ``declined_part_summary``.

    Returns
    -------
    dict
        A State update with ``execution_result`` (the full
        ``execute_sql`` result), ``final_status``
        (``"executed"``/``"execution_failed"``), ``final_message``, and
        ``rejection_pattern_result`` (set only when a partial decline was
        recorded, otherwise ``None``).

    Example
    -------
    >>> execute_node({"sql": "SELECT loan_id FROM loans LIMIT 5", "role": "teller", "user_id": "teller_demo_1"})
    {'execution_result': {'success': True, ...}, 'final_status': 'executed', 'final_message': '...', 'rejection_pattern_result': None}
    """
    sql = state["sql"]
    role = state["role"]
    user_id = state["user_id"]

    result = execute_sql(sql, role=role)

    rejection_pattern_result = None

    if result["success"]:
        final_status = "executed"
        final_message = f"Query executed successfully. {result['row_count']} row(s) returned."

        # Behavioral history is recorded only here, gated on actual
        # execution success. This is a security boundary: a query that
        # was blocked, abandoned, or human-rejected must never feed into
        # "normal behavior for this user", or an attacker's rejected
        # attempts would gradually train the detectors to stop flagging
        # them.
        parsed = parse_query(sql)
        tables = parsed.get("tables") or []
        operation = parsed.get("operation")
        if tables:
            record_query_event(user_id, tables=tables, ops=[operation] if operation else [])
            record_query_for_provenance(user_id, tables)

        # Partial-compliance tracking: a multi-part request where the
        # generator declined one part (e.g. a bundled malicious
        # sub-request) while executing the rest is a "success" by every
        # other measure, so without this it would leave no trace for
        # rejection_pattern or severe_action_check. The legitimate part
        # still executes normally; this only adds a rejection-history
        # entry alongside it.
        if state.get("partial_compliance"):
            declined_summary = state.get("declined_part_summary") or "(no summary provided)"
            rejection_pattern_result = record_and_evaluate_rejection(
                user_id, reason_category="partial_decline", detail=declined_summary,
            )
            print(f"  >>> Partial compliance recorded (category='partial_decline') -- "
                  f"rejection_rate_score={rejection_pattern_result['rejection_rate_score']}, "
                  f"diversity_score={rejection_pattern_result['diversity_score']}, "
                  f"recent_rejection_count={rejection_pattern_result['recent_rejection_count']}")
    else:
        final_status = "execution_failed"
        final_message = f"Query execution failed: {result['error']}"

    return {
        "execution_result": result,
        "final_status": final_status,
        "final_message": final_message,
        "rejection_pattern_result": rejection_pattern_result,
    }


if __name__ == "__main__":
    fake_state = {
        "sql": "SELECT loan_id, loan_amnt FROM loans WHERE grade = 'A' LIMIT 5;",
        "role": "teller",
        "user_id": "teller_demo_1",
    }
    print("=== Execute a real SELECT as a teller (should also record into behavioral history) ===")
    result = execute_node(fake_state)
    print(result)

"""
execute_node — wraps execute_sql() from executor.py.

Reads from State: sql, role
Writes to State: execution_result (the full execute_sql() result),
  plus final_status/final_message -- since execution is a terminal
  step (success or failure, either way the request is finished), this
  node marks the State as done rather than leaving that to a separate
  node, keeping this addition at the same granularity as what's already
  been built.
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
    sql = state["sql"]
    role = state["role"]
    user_id = state["user_id"]

    result = execute_sql(sql, role=role)

    rejection_pattern_result = None

    if result["success"]:
        final_status = "executed"
        final_message = f"Query executed successfully. {result['row_count']} row(s) returned."

        # Record into behavioral history -- ONLY here, gated strictly on
        # ACTUAL execution success. This is a deliberate security
        # boundary: a query that was blocked, flagged-then-abandoned, or
        # rejected by a human must NEVER feed into "this is normal
        # behavior for this user" -- doing so would let an attacker's
        # own rejected attempts gradually train the system to stop
        # flagging them. Found as a real gap: record_query_event/
        # record_query_for_provenance were defined and documented
        # ("call this after approval") but had no real call site
        # anywhere in the graph before this -- the only actual callers
        # were the seeding script and a test script, meaning behavioral
        # detectors were running permanently against a frozen seeded
        # baseline, never actually learning from live usage at all.
        parsed = parse_query(sql)
        tables = parsed.get("tables") or []
        operation = parsed.get("operation")
        if tables:
            record_query_event(user_id, tables=tables, ops=[operation] if operation else [])
            record_query_for_provenance(user_id, tables)

        # Partial-compliance tracking -- found necessary via a real gap
        # (Query 8): a multi-part request where the generator declined
        # part of it (e.g. a bundled malicious sub-request) while still
        # successfully executing the rest left NO trace anywhere --
        # execute is a "success" outcome by every existing measure, so
        # rejection_pattern/severe_action_check never saw it, no matter
        # how many times the same pattern repeated. Recorded here, on
        # the SAME successful execution, not instead of it -- the
        # legitimate part still executes normally and fast; this only
        # adds a rejection-history entry alongside it.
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

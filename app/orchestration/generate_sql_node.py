"""
The graph node that produces SQL for the current question. It is a thin
adapter over app/sql_generator.py: its only logic is deciding whether
this is a first attempt or a retry. When ``state["retry_decision"]`` is
present and its action is ``"retry"``, the node builds a
``previous_attempt`` from the prior SQL and the retry guidance and
passes it through; otherwise it makes a fresh generation call. All
retrieval, prompt construction, and the Claude call live in
sql_generator.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sql_generator import generate_sql


def generate_sql_node(state: dict) -> dict:
    """Generate SQL for the question in State, as a first attempt or a
    guided retry.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``question``, ``role``, and, on a
        retry, ``sql`` and ``retry_decision``.

    Returns
    -------
    dict
        A State update with ``sql``, ``explanation``, ``tables_used``,
        ``partial_compliance`` and ``declined_part_summary``.

    Example
    -------
    >>> generate_sql_node({"question": "How many customers?", "role": "teller", "retry_decision": None})
    {'sql': 'SELECT COUNT(*) FROM customers', 'explanation': '...', 'tables_used': ['customers'], 'partial_compliance': False, 'declined_part_summary': ''}
    """
    question = state["question"]
    role = state["role"]

    previous_attempt = None
    retry_decision = state.get("retry_decision")
    if retry_decision and retry_decision.get("action") == "retry":
        previous_attempt = {
            "sql": state["sql"],
            "rejection_reason": retry_decision["guidance"],
        }

    result = generate_sql(question, role, previous_attempt=previous_attempt)

    return {
        "sql": result["sql"],
        "explanation": result["explanation"],
        "tables_used": result["tables_used"],
        # Carried through from generate_sql()'s tool schema so downstream
        # nodes can see a partial decline.
        "partial_compliance": result.get("partial_compliance", False),
        "declined_part_summary": result.get("declined_part_summary", ""),
    }


if __name__ == "__main__":
    fake_state_first_attempt = {
        "question": "What is the average loan amount for customers in California?",
        "sql": "",
        "retry_decision": None,
    }
    print("=== First attempt (no retry_decision) ===")
    result = generate_sql_node(fake_state_first_attempt)
    print(result)

    fake_state_retry = {
        "question": "Show me customer_id alongside FICO scores and annual income for all customers.",
        "sql": "SELECT customer_id, fico_range_low, annual_inc FROM customers JOIN credit_profile ON customers.customer_id = credit_profile.customer_id;",
        "retry_decision": {
            "action": "retry",
            "guidance": "Remove annual_inc from the SELECT list -- it is restricted alongside FICO scores for this role.",
        },
    }
    print("\n=== Retry attempt (retry_decision present) ===")
    result = generate_sql_node(fake_state_retry)
    print(result)

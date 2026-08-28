"""
generate_sql_node — the first real graph node.

Every node has the same shape: receives the current State, returns a
dict of ONLY the fields it's updating. LangGraph merges that back into
State before the next node runs.

This node's one piece of real logic: is this a first attempt, or a
retry? If state["retry_decision"] exists and says "retry", we build
previous_attempt from its guidance and pass it to generate_sql() --
which already supports this (built long before the orchestration layer
existed). If there's no retry_decision yet, this is a fresh first call.

Deliberately thin: all the actual SQL-generation logic already lives in
app/sql_generator.py (retrieval, prompt construction, the Claude call).
This node's only job is translating between State's shape and that
function's existing signature.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sql_generator import generate_sql


def generate_sql_node(state: dict) -> dict:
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
        # New fields -- previously computed by generate_sql() but never
        # actually stored into State, meaning they'd have been silently
        # dropped even though sql_generator.py's tool schema already
        # returns them.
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

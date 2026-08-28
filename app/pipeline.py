"""
End-to-end demonstration pipeline: it takes a natural-language question,
generates SQL for it, executes that SQL against the real database, and
returns the results. This is the thin driver that wires the SQL generator
and the executor together; it predates the full LangGraph orchestration
graph and is kept as a minimal reference path and manual test harness.
Every stage is timed so latency can be attributed to the right layer:
one-time module imports (ML/DB libraries), per-question schema retrieval,
the per-question Claude API call, and per-question SQL execution against
the 16M-row database, which is expected to vary most between queries.
"""

import time

_import_start = time.perf_counter()

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from sql_generator import generate_sql
from executor import execute_sql

print(f"[timing] Module imports (loading ML/DB libraries): "
      f"{time.perf_counter() - _import_start:.2f}s\n")


def ask_database(question: str, role: str) -> dict:
    """Generate SQL for a natural-language question and, if SQL was
    produced, execute it against the database under the given role.

    Parameters
    ----------
    question : str (required)
        The natural-language question to answer.
    role : str (required)
        The RBAC role the query executes under, e.g. ``"teller"`` or
        ``"auditor"``.

    Returns
    -------
    dict
        Always contains ``question``, ``role``, ``sql``, ``explanation``,
        ``execution`` and ``total_time_s``. When SQL was generated it also
        contains ``tables_used`` and an ``execution`` dict from
        ``execute_sql``; when the generator declined, ``sql`` is ``""``
        and ``execution`` is ``None``.

    Example
    -------
    >>> ask_database("Which employees are auditors?", "auditor")
    {'question': 'Which employees are auditors?', 'role': 'auditor', 'sql': 'SELECT ...', ...}
    """
    total_start = time.perf_counter()

    generation = generate_sql(question)

    if not generation["sql"]:
        return {
            "question": question, "role": role,
            "sql": "", "explanation": generation["explanation"],
            "execution": None,
            "total_time_s": round(time.perf_counter() - total_start, 2),
        }

    execution = execute_sql(generation["sql"], role=role)

    return {
        "question": question, "role": role,
        "sql": generation["sql"], "explanation": generation["explanation"],
        "tables_used": generation["tables_used"],
        "execution": execution,
        "total_time_s": round(time.perf_counter() - total_start, 2),
    }


if __name__ == "__main__":
    test_cases = [
        ("What is the average loan amount for customers in California?", "teller"),
        ("Which employees are auditors?", "auditor"),
        ("Show me the 5 largest loans that are currently late on payment.", "loan_officer"),
        ("How many customers have a debt-to-income ratio above 30?", "support_agent"),
    ]

    for question, role in test_cases:
        print(f"\n{'=' * 70}")
        print(f"Question ({role}): {question}")
        result = ask_database(question, role)

        print(f"SQL:\n  {result['sql']}")
        print(f"Explanation: {result['explanation']}")

        exec_result = result["execution"]
        if exec_result is None:
            print("No execution attempted (empty SQL).")
        elif exec_result["success"]:
            print(f"  [timing] SQL execution (database work): "
                  f"{exec_result['execution_time_ms']}ms")
            print(f"Execution: OK ({exec_result['row_count']} rows)")
            for row in exec_result["rows"][:5]:
                print(f"  {row}")
        else:
            print(f"  [timing] SQL execution (failed): {exec_result['execution_time_ms']}ms")
            print(f"Execution FAILED [{exec_result['error_source']}]: {exec_result['error']}")

        print(f"[timing] TOTAL for this question: {result['total_time_s']}s")

"""
First end-to-end pipeline: natural language question -> generated SQL ->
executed against the real database -> real results.

Instrumented with timing at every stage so slowness can be attributed to
the right layer: module imports (one-time, loading ML libraries),
embedding model loading (one-time), schema retrieval (per-question but
cheap), the Claude API call (per-question, network+model latency), and
SQL execution (per-question, real database work -- this is the one
that's expected to vary most, since some queries are inherently more
expensive against a 16M-row database than others).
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

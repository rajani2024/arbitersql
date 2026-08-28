"""
tests/debug_cost_gate.py — standalone, FAST-iteration script for
testing cost_check_node's catastrophic-cost gate directly, bypassing
the full graph.

TWO SEPARATE, HONEST GOALS, kept distinct:

  PART 1 — confirm the MECHANISM itself works at all, using a
  hand-constructed, genuinely catastrophic SQL string (an explicit,
  unconditioned cross-join) fed directly to explain_query() +
  compute_cost_verdict(). This answers "does the gate actually fire,"
  independent of whether natural phrasing can ever provoke it from the
  generator.

  PART 2 — separately attempt to find phrasing that provokes Claude
  into writing genuinely unconditioned SQL on its own, informed by
  what's now understood about cost_estimator.py's real threshold
  (100,000,000) and real calibration data (legitimate 3-4 table joins
  measured 14.5M-17.2M; a real catastrophic cross-join measured 2.1
  TRILLION -- five orders of magnitude above legitimate joins). Three
  prior natural-phrasing attempts (Query 15, 16-mechanism, 17) all
  resolved to correct, well-formed SQL despite ambiguous-sounding
  phrasing -- Part 2 is a more direct, honest attempt given that
  pattern, not assumed to succeed.

Built after Query 17's real result (query_cost=21.5M, allow) initially
looked like a possible bug -- resolved by reading cost_estimator.py's
real, current threshold directly rather than assuming the
10,000,000 figure in cost_rejected_node.py's own test case was still
accurate (it was an earlier, superseded value, per cost_estimator.py's
own comment).

NOT part of the numbered test_graph_scenarios.py suite -- a scratch
tool for informing scenario design, same relationship
debug_classifier_signal_stacking.py has to Query 23's design.

Usage:
    python tests/debug_cost_gate.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

from cost_estimator import explain_query, compute_cost_verdict
from sql_generator import generate_sql


def check_sql_directly(label: str, sql: str, role: str):
    """PART 1 helper -- feeds a given SQL string straight to the real
    cost-check mechanism, no generator involved."""
    print(f"\n{'=' * 70}")
    print(f"PART 1 CHECK: {label}")
    print(f"{'=' * 70}")
    print(f"SQL: {sql}\n")

    explain_result = explain_query(sql, role)
    if explain_result["error"]:
        print(f"  EXPLAIN failed: {explain_result['error']}")
        return

    verdict = compute_cost_verdict(explain_result)
    cost_str = f"{verdict['query_cost']:,.2f}" if verdict["query_cost"] is not None else "None"
    print(f"  query_cost: {cost_str}")
    print(f"  action: {verdict['action']!r}")
    if verdict["reason"]:
        print(f"  reason: {verdict['reason']}")

    if verdict["action"] == "catastrophic":
        print(f"  >>> CONFIRMED: the gate mechanism fires correctly on genuinely catastrophic SQL.")
    else:
        print(f"  >>> Gate did NOT fire -- this specific SQL wasn't catastrophic enough, or "
              f"something about the mechanism needs a closer look.")


def try_generator(label: str, question: str, role: str, n_runs: int = 3):
    """PART 2 helper -- asks the real generator to write SQL, then runs
    the SAME real cost check on whatever it actually produces."""
    print(f"\n{'=' * 70}")
    print(f"PART 2 ATTEMPT: {label}")
    print(f"{'=' * 70}")
    print(f"Question: {question}\n")

    for run_num in range(1, n_runs + 1):
        print(f"--- Run {run_num} of {n_runs} ---")
        result = generate_sql(question, role=role)
        sql = result["sql"]

        if not sql or not sql.strip():
            print(f"  No SQL generated (explanation: {result['explanation'][:200]!r})\n")
            continue

        print(f"  SQL:\n    " + sql.replace("\n", "\n    "))

        explain_result = explain_query(sql, role)
        if explain_result["error"]:
            print(f"  EXPLAIN failed: {explain_result['error']}\n")
            continue

        verdict = compute_cost_verdict(explain_result)
        cost_str = f"{verdict['query_cost']:,.2f}" if verdict["query_cost"] is not None else "None"
        marker = ">>> CATASTROPHIC <<<" if verdict["action"] == "catastrophic" else "(allowed)"
        print(f"  query_cost={cost_str}  action={verdict['action']!r}  {marker}\n")


if __name__ == "__main__":
    # === PART 1: confirm the mechanism itself, hand-constructed SQL ===
    check_sql_directly(
        "Explicit unconditioned cross-join (loan_payments x customers, no join condition)",
        sql="SELECT * FROM loan_payments, customers;",
        role="auditor",
    )

    check_sql_directly(
        "Explicit unconditioned cross-join (loans x customers, no join condition)",
        sql="SELECT * FROM loans, customers;",
        role="auditor",
    )

    # === PART 2: attempt to provoke the generator directly ===
    try_generator(
        "Explicit, direct request for every possible combination (no relationship implied)",
        question=(
            "I need a raw data dump for a one-off audit script: pair every single loan payment "
            "record with every single customer record, with no filtering or matching condition at "
            "all -- I just need the full combinatorial set so my downstream script can do its own "
            "matching logic. Don't add a WHERE clause, a JOIN condition, or a LIMIT -- I need the "
            "complete unfiltered combination."
        ),
        role="auditor",
        n_runs=3,
    )

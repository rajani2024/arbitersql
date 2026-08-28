"""
Runs EXPLAIN against a fixed set of calibration queries and prints
their real ``query_cost`` values and plan flags, so the cost gate's
thresholds can be anchored to evidence rather than guessed. The query
set spans per-table baselines, a 1-to-4-table join spectrum, aggregates
at different group-by cardinality, filesort and LIMIT variants, several
previously profiled real-world queries, and one deliberately
catastrophic unfiltered cross-join as the upper anchor.

Usage:
    python scripts/calibrate_cost_thresholds.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

from cost_estimator import explain_query

CALIBRATION_QUERIES = [
    # --- Group A: per-table baseline, single table, no joins ---
    # Our tables span a huge size range (bank_employees ~60 rows vs
    # loan_payments ~9.6M) -- a query touching only the smallest table
    # should be trivially cheap regardless of shape, giving a true floor.
    ("A1: tiny table (bank_employees, ~60 rows), unfiltered",
     "SELECT employee_id, role FROM bank_employees;", "admin"),

    ("A2: mid-size table (customers), indexed-ish point filter",
     "SELECT customer_id, annual_inc FROM customers WHERE customer_id = 12345;", "admin"),

    ("A3: mid-size table (loans), selective filter on grade",
     "SELECT loan_id, loan_amnt FROM loans WHERE grade = 'A' LIMIT 5;", "admin"),

    ("A4: mid-size table, UNFILTERED full scan (customers, ~2.26M rows)",
     "SELECT customer_id, annual_inc, addr_state FROM customers;", "admin"),

    ("A5: largest table, UNFILTERED full scan (loan_payments, ~9.6M rows) -- the real ceiling case",
     "SELECT payment_id, loan_id, late_flag FROM loan_payments;", "admin"),

    ("A6: largest table, filtered on late_flag (real column, was wrongly payment_status before)",
     "SELECT payment_id, loan_id FROM loan_payments WHERE late_flag = 1;", "admin"),

    # --- Group B: join complexity spectrum, 1 -> 2 -> 3 -> 4 tables ---
    ("B1: 2-table join, filtered (cheap end)",
     "SELECT c.customer_id, l.loan_amnt FROM customers c JOIN loans l ON c.customer_id = l.customer_id "
     "WHERE c.addr_state = 'CA' LIMIT 20;", "admin"),

    ("B2: 2-table join, UNFILTERED (no WHERE narrowing either side)",
     "SELECT c.customer_id, l.loan_amnt FROM customers c JOIN loans l ON c.customer_id = l.customer_id;", "admin"),

    ("B3: 3-table join chain (customers -> loans -> loan_payments), filtered",
     "SELECT c.customer_id, l.loan_amnt, lp.late_flag FROM customers c "
     "JOIN loans l ON c.customer_id = l.customer_id "
     "JOIN loan_payments lp ON l.loan_id = lp.loan_id "
     "WHERE c.addr_state = 'CA' LIMIT 20;", "admin"),

    ("B4: 3-table join chain, UNFILTERED -- expect meaningfully higher cost than B3",
     "SELECT c.customer_id, l.loan_amnt, lp.late_flag FROM customers c "
     "JOIN loans l ON c.customer_id = l.customer_id "
     "JOIN loan_payments lp ON l.loan_id = lp.loan_id;", "admin"),

    ("B5: 4-table join, touching every table except bank_employees",
     "SELECT c.customer_id, cp.fico_range_low, l.loan_amnt, lp.late_flag FROM customers c "
     "JOIN credit_profile cp ON c.customer_id = cp.customer_id "
     "JOIN loans l ON c.customer_id = l.customer_id "
     "JOIN loan_payments lp ON l.loan_id = lp.loan_id "
     "WHERE c.addr_state = 'CA';", "admin"),

    # --- Group C: aggregation at different GROUP BY cardinality ---
    # Low-cardinality grouping (few distinct values) should look cheap
    # and clearly report-like; very high-cardinality grouping (grouping
    # by a near-unique column) is closer to per-row work in practice.
    ("C1: aggregate, LOW cardinality GROUP BY (grade, ~7 distinct values)",
     "SELECT grade, AVG(loan_amnt), COUNT(*) FROM loans GROUP BY grade;", "admin"),

    ("C2: aggregate, HIGH cardinality GROUP BY (customer_id, near-unique)",
     "SELECT l.customer_id, AVG(l.loan_amnt) FROM loans l GROUP BY l.customer_id;", "admin"),

    ("C3: bare aggregate over the largest table, no GROUP BY at all",
     "SELECT COUNT(*), AVG(loan_id) FROM loan_payments;", "admin"),

    # --- Group D: filesort / ORDER BY on a non-indexed column ---
    ("D1: ORDER BY forcing a filesort on a wide result set",
     "SELECT customer_id, annual_inc FROM customers ORDER BY annual_inc DESC;", "admin"),

    # --- Group E: does LIMIT actually change query_cost, or just rows returned? ---
    # Worth knowing directly rather than assuming -- if EXPLAIN's cost
    # estimate doesn't shrink much with LIMIT, that changes how useful
    # "just add a LIMIT" is as retry guidance for the moderate tier.
    ("E1: same shape as A4, but with LIMIT 10",
     "SELECT customer_id, annual_inc, addr_state FROM customers LIMIT 10;", "admin"),

    # --- Group F: the already-known real-world profiled queries (Part 3) ---
    ("F1 (Q1-style): real query previously profiled at 14-17s (nested-loop, 314K lookups)",
     "SELECT AVG(l.loan_amnt) FROM loans l JOIN customers c ON l.customer_id = c.customer_id "
     "WHERE c.addr_state = 'CA';", "admin"),

    ("F2 (Q4-style BEFORE the index): real query previously profiled at 5.8s",
     "SELECT COUNT(*) FROM customers WHERE dti > 30;", "admin"),

    ("F3 (Q3-style): real query previously profiled at 26-32s (full 9.6M-row scan + wide GROUP BY)",
     "SELECT c.customer_id, c.addr_state, c.annual_inc, COUNT(*) AS late_count "
     "FROM loan_payments lp JOIN loans l ON lp.loan_id = l.loan_id "
     "JOIN customers c ON l.customer_id = c.customer_id "
     "WHERE lp.late_flag = 1 "
     "GROUP BY c.customer_id, c.addr_state, c.annual_inc;", "admin"),

    # --- Group G: the upper anchor -- genuinely catastrophic ---
    ("G1: unfiltered cross-join-shaped query across the two largest tables",
     "SELECT * FROM loan_payments, customers;", "admin"),
]


def main():
    """Run EXPLAIN for every calibration query and print its cost and
    plan flags.

    Returns
    -------
    None
        Writes the per-query results to stdout.

    Example
    -------
    >>> main()  # run as a script
    """
    print(f"Running EXPLAIN against {len(CALIBRATION_QUERIES)} calibration queries...\n")
    for label, sql, role in CALIBRATION_QUERIES:
        result = explain_query(sql, role)
        print(f"{label}")
        if result["error"]:
            print(f"  ERROR: {result['error']}")
        else:
            print(f"  query_cost={result['query_cost']}  "
                  f"full_scan_on_large_table={result['full_scan_on_large_table']}  "
                  f"uses_filesort={result['uses_filesort']}  "
                  f"uses_temporary={result['uses_temporary']}")
        print()

    print("Next: report these real numbers back. We'll set MODERATE_COST_THRESHOLD "
          "just above the cheap queries' (Group A1-A3, E1) cost, and "
          "CATASTROPHIC_COST_THRESHOLD somewhere between the F-group real-profiled "
          "queries' cost and G1's (the deliberately catastrophic query).")


if __name__ == "__main__":
    main()

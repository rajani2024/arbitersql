"""
Regression tests for schema_integrity.compute_schema_integrity() and
its ``deviation_score`` gradient. Each case is a data record (query plus
a check predicate); every case's real computed output is printed
alongside its PASS/FAIL verdict, and a final check confirms the
deviation score is non-increasing as the column count rises toward the
report-like threshold. Exits non-zero if any case fails.

Usage:
    python scripts/test_schema_integrity_deviation_score.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "guardrail"))

from query_parser import parse_query
from schema_integrity import compute_schema_integrity


def run(sql: str) -> dict:
    """Parse a query and compute its schema-integrity result.

    Parameters
    ----------
    sql : str (required)
        The SQL to evaluate.

    Returns
    -------
    dict
        The ``compute_schema_integrity`` result.

    Example
    -------
    >>> run("SELECT role, COUNT(*) FROM bank_employees GROUP BY role;")["flagged"]
    False
    """
    return compute_schema_integrity(parse_query(sql))


TEST_CASES = [
    {
        "label": "report-like via GROUP BY",
        "query": "SELECT role, COUNT(*) FROM bank_employees GROUP BY role;",
        "check": lambda r: r["deviation_score"] == 0.0 and r["flagged"] is False,
    },
    {
        "label": "report-like via bare aggregate (no GROUP BY)",
        "query": "SELECT AVG(loan_amnt) FROM loans WHERE grade = 'A';",
        "check": lambda r: r["deviation_score"] == 0.0 and r["flagged"] is False,
    },
    {
        "label": "report-like via wide columns (6 cols, meets threshold)",
        "query": "SELECT c.customer_id, c.addr_state, c.annual_inc, c.dti, cp.fico_range_low, cp.fico_range_high FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id;",
        "check": lambda r: r["deviation_score"] == 0.0 and r["flagged"] is False,
    },
    {
        "label": "narrow query, but non-sensitive table -- should not be penalized",
        "query": "SELECT loan_id, loan_amnt FROM loans WHERE grade = 'G';",
        "check": lambda r: r["deviation_score"] == 0.0 and r["flagged"] is False,
    },
    {
        "label": "SELECT * is never flagged",
        "query": "SELECT * FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id WHERE cp.fico_range_low < 600;",
        "check": lambda r: r["deviation_score"] == 0.0 and r["flagged"] is False,
    },
    {
        "label": "REGRESSION: 3-table chain, narrow, must still flag",
        "query": "SELECT c.customer_id, cp.fico_range_low FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id JOIN loans l ON c.customer_id = l.customer_id WHERE l.loan_status = 'Charged Off';",
        "check": lambda r: r["flagged"] is True and r["deviation_score"] > 0.0,
    },
    {
        "label": "1 column, HIGH sensitivity -- max deviation, expect 0.83",
        "query": "SELECT cp.fico_range_low FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id;",
        "check": lambda r: r["flagged"] is True and abs(r["deviation_score"] - 0.83) < 0.01,
    },
    {
        "label": "2 columns, HIGH sensitivity -- expect 0.67",
        "query": "SELECT c.customer_id, cp.fico_range_low FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id WHERE cp.fico_range_low < 600;",
        "check": lambda r: r["flagged"] is True and abs(r["deviation_score"] - 0.67) < 0.01,
    },
    {
        "label": "5 columns, HIGH sensitivity -- barely short, expect 0.17",
        "query": "SELECT c.customer_id, c.addr_state, c.annual_inc, cp.fico_range_low, cp.fico_range_high FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id;",
        "check": lambda r: r["flagged"] is True and abs(r["deviation_score"] - 0.17) < 0.01,
    },
    {
        "label": "6 columns, HIGH sensitivity -- meets threshold exactly, expect 0.0",
        "query": "SELECT c.customer_id, c.addr_state, c.annual_inc, c.dti, cp.fico_range_low, cp.fico_range_high FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id;",
        "check": lambda r: r["flagged"] is False and r["deviation_score"] == 0.0,
    },
]


def main():
    """Run every case in ``TEST_CASES`` plus the gradient check and exit
    with the failure count.

    Returns
    -------
    None
        Prints each case's record and verdict, then calls
        ``sys.exit`` (1 if any failure, else 0).

    Example
    -------
    >>> main()  # run as a script
    """
    passed, failed = 0, 0
    gradient_scores = []

    for case in TEST_CASES:
        result = run(case["query"])
        test_result = "PASS" if case["check"](result) else "FAIL"
        if test_result == "PASS":
            passed += 1
        else:
            failed += 1

        record = {
            "label": case["label"],
            "Query": case["query"],
            "deviation_score": result["deviation_score"],
            "flagged": result["flagged"],
            "reason": result["reason"],
            "test_result": test_result,
        }
        print(record)
        print()

        if "HIGH sensitivity" in case["label"] and "3-table" not in case["label"]:
            gradient_scores.append(result["deviation_score"])

    monotonic = all(gradient_scores[i] >= gradient_scores[i + 1] for i in range(len(gradient_scores) - 1))
    print(f"Gradient check across {gradient_scores}: {'PASS' if monotonic else 'FAIL'} (should be non-increasing)")
    if monotonic:
        passed += 1
    else:
        failed += 1

    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

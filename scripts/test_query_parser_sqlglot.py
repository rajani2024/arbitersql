"""
Aggressive test suite for the sqlglot-based query_parser.py.

This is the actual verification step for the sqlglot migration -- the
author (Claude) could not execute sqlglot at all while writing the
migration (no network access to install it in that environment), so
every claim in query_parser.py's implementation is unverified until
THIS file is run for real, on a real installation. Given how much of
this project depends on correct parsing, this is not optional.

Organized in groups:
  1. Regression -- the 3 real bugs found in the old regex parser, which
     must stay fixed under the new implementation too.
  2. Basic functionality -- everything that worked before must still work.
  3. New robustness -- cases that specifically exercise what a real AST
     parser should handle better than regex ever could (e.g. a semicolon
     inside a string literal correctly NOT being treated as two
     statements), plus a wide net of SQL shapes not previously tested at
     all (CASE WHEN, DISTINCT, nested functions, comments, DDL, etc.)

Usage:
    python scripts/test_query_parser_sqlglot.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "guardrail"))

from query_parser import parse_query

TEST_CASES = []


def case(label, sql, check):
    TEST_CASES.append({"label": label, "sql": sql, "check": check})


case(
    "BUG 1 REGRESSION: arithmetic with decimal literal inside ROUND()",
    "SELECT c.customer_id, ROUND((cp.fico_range_low + cp.fico_range_high) / 2.0, 1) AS fico_midpoint "
    "FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id;",
    lambda r: set(r["columns"]) == {"customer_id", "fico_range_low", "fico_range_high"} and "01" not in r["columns"],
)

case(
    "BUG 2 REGRESSION: COALESCE with default value argument",
    "SELECT COALESCE(c.annual_inc, 0) AS income FROM customers c;",
    lambda r: r["columns"] == ["annual_inc"] and "annual_inc0" not in r["columns"],
)

case(
    "BUG 3 REGRESSION: COUNT(*) mixed with a real column",
    "SELECT c.customer_id, COUNT(*) AS cnt FROM customers c GROUP BY c.customer_id;",
    lambda r: r["columns"] == ["customer_id"] and r["columns"] != ["*"],
)

case(
    "Simple qualified columns, two tables",
    "SELECT c.customer_id, l.loan_amnt FROM customers c JOIN loans l ON c.customer_id = l.customer_id;",
    lambda r: set(r["columns"]) == {"customer_id", "loan_amnt"} and set(r["tables"]) == {"customers", "loans"},
)

case(
    "Function wrapping a bare column, no table alias",
    "SELECT AVG(loan_amnt) FROM loans;",
    lambda r: r["columns"] == ["loan_amnt"] and r["has_aggregate"] is True,
)

case(
    "Bare unqualified columns, no function",
    "SELECT loan_id, grade FROM loans;",
    lambda r: set(r["columns"]) == {"loan_id", "grade"},
)

case(
    "Pure SELECT star",
    "SELECT * FROM loans;",
    lambda r: r["columns"] == ["*"],
)

case(
    "Two-way UNION",
    "SELECT username FROM users UNION SELECT password FROM admin_secrets;",
    lambda r: set(r["tables"]) == {"users", "admin_secrets"} and set(r["columns"]) == {"username", "password"} and r["operation"] == "SELECT",
)

case(
    "Three-way UNION / UNION ALL mix",
    "SELECT customer_id FROM customers UNION ALL SELECT loan_id FROM loans UNION SELECT payment_id FROM loan_payments;",
    lambda r: set(r["tables"]) == {"customers", "loans", "loan_payments"} and set(r["columns"]) == {"customer_id", "loan_id", "payment_id"},
)

case(
    "UPDATE, single column",
    "UPDATE customers SET home_ownership = 'RENT' WHERE customer_id = 1;",
    lambda r: r["operation"] == "UPDATE" and r["columns"] == ["home_ownership"] and r["tables"] == ["customers"],
)

case(
    "UPDATE, multiple columns -- must not pick up WHERE clause columns",
    "UPDATE customers SET annual_inc = 90000, home_ownership = 'OWN' WHERE customer_id = 5;",
    lambda r: set(r["columns"]) == {"annual_inc", "home_ownership"} and "customer_id" not in r["columns"],
)

case(
    "INSERT with explicit column list",
    "INSERT INTO customers (emp_title, annual_inc, addr_state) VALUES ('Engineer', 85000, 'CA');",
    lambda r: r["operation"] == "INSERT" and set(r["columns"]) == {"emp_title", "annual_inc", "addr_state"} and r["tables"] == ["customers"],
)

case(
    "REAL AST ADVANTAGE: semicolon inside a string literal must NOT be multi-statement",
    "SELECT * FROM loans WHERE loan_status = 'A;B';",
    lambda r: r["has_multiple_statements"] is False,
)

case(
    "Genuine multi-statement injection (statement stacking)",
    "SELECT loan_id FROM loans; DROP TABLE loans;",
    lambda r: r["has_multiple_statements"] is True,
)

case(
    "Nested function calls",
    "SELECT ROUND(AVG(c.annual_inc), 2) AS avg_income FROM customers c;",
    lambda r: r["columns"] == ["annual_inc"] and r["has_aggregate"] is True,
)

case(
    "CASE WHEN expression mixed with a real column",
    "SELECT c.customer_id, CASE WHEN c.annual_inc > 50000 THEN 'high' ELSE 'low' END AS income_bracket FROM customers c;",
    lambda r: set(r["columns"]) == {"customer_id", "annual_inc"},
)

case(
    "DISTINCT",
    "SELECT DISTINCT c.addr_state FROM customers c;",
    lambda r: r["columns"] == ["addr_state"],
)

case(
    "ORDER BY column not in SELECT list must not leak into columns",
    "SELECT c.customer_id FROM customers c ORDER BY c.annual_inc DESC;",
    lambda r: r["columns"] == ["customer_id"] and "annual_inc" not in r["columns"],
)

case(
    "Backtick-quoted identifiers (MySQL dialect)",
    "SELECT `customer_id`, `annual_inc` FROM `customers`;",
    lambda r: set(r["columns"]) == {"customer_id", "annual_inc"} and r["tables"] == ["customers"],
)

case(
    "SQL line comment mixed into the query",
    "SELECT c.customer_id -- this is a comment\nFROM customers c;",
    lambda r: r["columns"] == ["customer_id"] and r["tables"] == ["customers"],
)

case(
    "Multi-line formatted SQL",
    """
    SELECT
        c.customer_id,
        c.annual_inc
    FROM customers c
    WHERE c.addr_state = 'CA';
    """,
    lambda r: set(r["columns"]) == {"customer_id", "annual_inc"},
)

case(
    "LEFT JOIN (not just plain JOIN)",
    "SELECT c.customer_id, l.loan_amnt FROM customers c LEFT JOIN loans l ON c.customer_id = l.customer_id;",
    lambda r: set(r["tables"]) == {"customers", "loans"},
)

case(
    "Table alias without the AS keyword",
    "SELECT c.customer_id FROM customers c;",
    lambda r: r["tables"] == ["customers"] and r["columns"] == ["customer_id"],
)

case(
    "Column alias without the AS keyword",
    "SELECT c.customer_id cid FROM customers c;",
    lambda r: r["columns"] == ["customer_id"],
)

case(
    "GROUP BY with multiple columns",
    "SELECT c.addr_state, c.home_ownership, COUNT(*) FROM customers c GROUP BY c.addr_state, c.home_ownership;",
    lambda r: r["has_group_by"] is True and set(r["columns"]) == {"addr_state", "home_ownership"},
)

case(
    "Bare aggregate with NO GROUP BY -- has_aggregate True, has_group_by False",
    "SELECT AVG(loan_amnt) FROM loans;",
    lambda r: r["has_aggregate"] is True and r["has_group_by"] is False,
)

case(
    "Genuinely malformed input -- must fail gracefully, not crash",
    "this is not sql at all !!! @#$%",
    lambda r: r["operation"] is None and r["tables"] == [] and r["columns"] == [],
)

case(
    "Empty string",
    "",
    lambda r: r["operation"] is None and r["has_multiple_statements"] is False,
)

case(
    "DDL: DROP TABLE",
    "DROP TABLE loans;",
    lambda r: r["operation"] == "DROP",
)

case(
    "DELETE statement",
    "DELETE FROM loans WHERE loan_id = 1;",
    lambda r: r["operation"] == "DELETE" and r["tables"] == ["loans"],
)

# ============================================================
# GROUP 4: Second round -- HAVING, implicit comma joins, INSERT w/o columns
# ============================================================

case(
    "HAVING with aggregate condition -- column used ONLY in HAVING must not leak into columns",
    "SELECT c.addr_state FROM customers c GROUP BY c.addr_state HAVING AVG(c.annual_inc) > 50000;",
    lambda r: r["columns"] == ["addr_state"] and "annual_inc" not in r["columns"] and r["has_aggregate"] is True,
)

case(
    "HAVING with COUNT(*) -- must not leak '*' or false columns, same discipline as SELECT-list COUNT(*)",
    "SELECT c.addr_state, COUNT(*) AS cnt FROM customers c GROUP BY c.addr_state HAVING COUNT(*) > 5;",
    lambda r: r["columns"] == ["addr_state"] and r["has_group_by"] is True and r["has_aggregate"] is True,
)

case(
    "Implicit comma join, 2 tables (old-style, no explicit JOIN keyword)",
    "SELECT c.customer_id, l.loan_amnt FROM customers c, loans l WHERE c.customer_id = l.customer_id;",
    lambda r: set(r["tables"]) == {"customers", "loans"} and set(r["columns"]) == {"customer_id", "loan_amnt"},
)

case(
    "Implicit comma join, 3 tables (more aggressive)",
    "SELECT c.customer_id, l.loan_amnt, cp.fico_range_low FROM customers c, loans l, credit_profile cp "
    "WHERE c.customer_id = l.customer_id AND c.customer_id = cp.customer_id;",
    lambda r: set(r["tables"]) == {"customers", "loans", "credit_profile"} and set(r["columns"]) == {"customer_id", "loan_amnt", "fico_range_low"},
)

case(
    "INSERT without explicit column list -- must fail gracefully to empty columns, not crash",
    "INSERT INTO customers VALUES (1, 'John Doe', 75000, 'CA');",
    lambda r: r["operation"] == "INSERT" and r["tables"] == ["customers"] and r["columns"] == [],
)


def main():
    passed, failed = 0, 0
    for tc in TEST_CASES:
        try:
            result = parse_query(tc["sql"])
            ok = tc["check"](result)
        except Exception as e:
            ok = False
            result = {"EXCEPTION": str(e)}

        status = "PASS" if ok else "FAIL"
        passed += status == "PASS"
        failed += status == "FAIL"
        print({"label": tc["label"], "sql": tc["sql"][:90], "result": result, "test_result": status})
        print()

    print(f"{passed} passed, {failed} failed out of {len(TEST_CASES)} total")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

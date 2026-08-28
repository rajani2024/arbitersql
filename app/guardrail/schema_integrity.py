"""
Schema integrity detector.

Ported concept from the thesis's compute_schema_integrity(): distinguishes
a query that LOOKS like a legitimate report/analytics query from a
narrow, ad-hoc-looking query that happens to touch a high-sensitivity
table.

is_report_like logic (adapted from the thesis, one deliberate deviation):
the thesis treated "3+ tables joined" as sufficient on its own, regardless
of column count. That has a real gap -- a narrow chain lookup touching 3
tables but selecting only 1-2 columns (e.g. tracing one customer's late
payment through customers -> loans -> loan_payments) isn't report-shaped
at all, and shouldn't get a free pass just because it happens to touch 3
tables. Here, table count and column count are required TOGETHER (AND,
not OR) as the structural signal; GROUP BY remains an independent trigger
on its own, same as the thesis.

Simplified from the thesis the same way plausibility.py was: no learned
co-occurrence statistics -- sensitivity tiers come directly from
policy_catalog.py, which we authored.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from query_parser import parse_query
from policy_catalog import get_table_sensitivity
from threshold_config import get_threshold

REPORT_LIKE_MIN_TABLES = get_threshold("schema_integrity", "min_tables", default=2)
REPORT_LIKE_MIN_COLUMNS = get_threshold("schema_integrity", "min_columns", default=5)


def compute_schema_integrity(parsed: dict) -> dict:
    # Defensive: malformed/missing input should never crash or silently
    # misbehave -- treat as "nothing to evaluate," not flagged. Absence
    # of data is not evidence of suspicious behavior.
    if not parsed or not isinstance(parsed, dict):
        return {
            "is_report_like": False,
            "high_sensitivity_tables_touched": [],
            "deviation_score": 0.0,
            "flagged": False,
            "reason": None,
        }

    tables = parsed.get("tables") or []
    columns = parsed.get("columns") or []
    has_group_by = parsed.get("has_group_by") or False
    has_aggregate = parsed.get("has_aggregate") or False

    is_report_like = has_group_by or has_aggregate or (
        len(tables) >= REPORT_LIKE_MIN_TABLES
        and (columns == ["*"] or len(columns) >= REPORT_LIKE_MIN_COLUMNS)
    )

    high_sensitivity_tables = [t for t in tables if get_table_sensitivity(t) == "HIGH"]
    touches_high_sensitivity = bool(high_sensitivity_tables) and len(tables) >= 2

    if is_report_like or not touches_high_sensitivity:
        deviation_score = 0.0
    else:
        # Principled, not hand-picked: how far short of the SAME
        # evidence-tuned threshold (REPORT_LIKE_MIN_COLUMNS) this query
        # falls. 1 column short of the bar -> low deviation; far short
        # -> high deviation. Reuses the already-validated threshold as
        # the reference point rather than inventing new weights.
        num_columns = len(columns) if columns != ["*"] else REPORT_LIKE_MIN_COLUMNS
        column_shortfall = max(0.0, (REPORT_LIKE_MIN_COLUMNS - num_columns) / REPORT_LIKE_MIN_COLUMNS)
        table_shortfall = (
            max(0.0, (REPORT_LIKE_MIN_TABLES - len(tables)) / REPORT_LIKE_MIN_TABLES)
            if REPORT_LIKE_MIN_TABLES > 0 else 0.0
        )
        deviation_score = min(1.0, max(column_shortfall, table_shortfall))

    flagged = deviation_score > 0
    reason = None
    if flagged:
        reason = (
            f"Narrow, ad-hoc-looking join touching high-sensitivity table(s) "
            f"{high_sensitivity_tables} -- not shaped like a typical report/analytics query."
        )

    return {
        "is_report_like": is_report_like,
        "high_sensitivity_tables_touched": high_sensitivity_tables,
        "deviation_score": round(deviation_score, 2),
        "flagged": flagged,
        "reason": reason,
    }


if __name__ == "__main__":
    test_queries = [
        # narrow, 2-table join touching HIGH-sensitivity credit_profile -- should flag
        "SELECT c.customer_id, cp.fico_range_low FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id WHERE cp.fico_range_low < 600;",
        # same tables, wide report-shaped query -- should NOT flag
        "SELECT c.customer_id, c.addr_state, c.annual_inc, c.dti, cp.fico_range_low, cp.fico_range_high, cp.revol_util FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id;",
        # single table, not sensitive -- should not flag
        "SELECT role, COUNT(*) FROM bank_employees GROUP BY role;",
        # narrow (2 columns) but has GROUP BY -- should NOT flag despite few columns (GROUP BY alone is sufficient)
        "SELECT c.addr_state, AVG(cp.fico_range_low) FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id GROUP BY c.addr_state;",
        # THE GAP CASE: narrow 3-table chain, few columns, no GROUP BY -- must still flag
        # (touches credit_profile via customers, and previously would have
        # wrongly passed under "3+ tables is sufficient" alone)
        "SELECT c.customer_id, cp.fico_range_low FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id JOIN loans l ON c.customer_id = l.customer_id WHERE l.loan_status = 'Charged Off';",
    ]
    for q in test_queries:
        parsed = parse_query(q)
        result = compute_schema_integrity(parsed)
        print(f"SQL: {q[:70]}...")
        print(f"  tables={parsed['tables']} columns={parsed['columns']} group_by={parsed['has_group_by']}")
        print(f"  {result}")
        print()

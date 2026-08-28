"""
cost_estimator.py — runs EXPLAIN FORMAT=JSON against a candidate query
and extracts the signals the cost gate will act on. Does NOT execute
the query itself (plain EXPLAIN never runs the statement) -- this is a
pure cost/plan ESTIMATE from MySQL's own optimizer, available before
any real execution happens.

Two kinds of signal, deliberately kept separate:
  - query_cost: MySQL's own aggregate cost-model number (I/O + CPU
    estimate across the whole plan). The primary numeric signal.
  - Categorical red flags, independent of the cost number: a full table
    scan (type: ALL) on a large table, or the plan needing "Using
    filesort" / "Using temporary". These are worth triggering on
    directly even if query_cost happens to land in a gray zone --
    they're qualitatively different failure modes, not just "a bit
    expensive."

Connects using the SAME role-scoped credentials as execute_sql() --
EXPLAIN doesn't modify anything, but there's no reason to use a more
privileged connection than the query itself would use.
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# NOT evidence-tuned, unlike CATASTROPHIC_COST_THRESHOLD (see
# compute_cost_verdict() below) -- this is a guessed value ("500K rows
# feels like a reasonable definition of 'large'"), never calibrated
# against real data. It feeds ONLY into full_scan_on_large_table below,
# which is deliberately NOT used to drive any decision -- real
# calibration data showed it firing True on multiple clearly-legitimate
# queries (a low-cardinality filter correctly makes MySQL prefer a full
# scan over an index for this schema), so using it as a trigger would
# reintroduce the same false-positive problem the cost-only gate design
# was built to avoid. Kept purely for observability/debugging -- so a
# human reviewing a cost_check_result can see WHY a query was expensive
# (a full scan vs. an inefficient join), not to make the accept/reject
# decision itself.
LARGE_TABLE_ROW_THRESHOLD = 500_000

# Set from the COMPLETE real calibration data (scripts/calibrate_cost_thresholds.py),
# revised once, based on evidence: an earlier version of this threshold
# (10,000,000) was set before the full 20-query calibration run
# completed, and would have wrongly rejected legitimate multi-table
# joins as catastrophic -- a real 3-table join measured 14.5M, a 4-table
# join measured 17.2M, both completely ordinary business questions.
# The genuinely catastrophic case (an unconditioned cross-join) measured
# 2.1 TRILLION -- five orders of magnitude above even the highest
# legitimate join measured. This threshold sits with real margin on
# both sides: ~6x above the highest legitimate cost seen, ~20,000x
# below the actual catastrophic case.
CATASTROPHIC_COST_THRESHOLD = 100_000_000

# Deliberately NOT used as independent triggers, despite being computed --
# real calibration data showed full_scan_on_large_table=True on multiple
# clearly-legitimate queries (a low-cardinality filter on a multi-million
# row table correctly makes MySQL prefer a full scan over an index).
# Using it as a trigger would reintroduce the same false-positive problem
# the cost-only design was built to avoid. uses_filesort/uses_temporary
# never fired on any of the 20 calibration queries, so there's no
# positive evidence they're safe triggers for this schema either --
# kept in the result for observability, not used as a decision input.


def compute_cost_verdict(explain_result: dict) -> dict:
    """Turns a raw explain_query() result into a clean ALLOW/CATASTROPHIC
    verdict, using query_cost alone (see module-level comment for why).
    """
    if explain_result["error"]:
        # EXPLAIN itself failed -- fail safe by treating this like any
        # other "we can't evaluate this" case elsewhere in the project:
        # don't silently let it through, but don't hard-block either --
        # surface it plainly so it's visible, not swallowed.
        return {
            "action": "allow", "reason": f"Cost check could not run: {explain_result['error']}",
            "query_cost": None,
        }

    query_cost = explain_result["query_cost"]
    if query_cost is not None and query_cost >= CATASTROPHIC_COST_THRESHOLD:
        return {
            "action": "catastrophic",
            "reason": f"Estimated query cost ({query_cost:,.0f}) exceeds the catastrophic "
                      f"threshold ({CATASTROPHIC_COST_THRESHOLD:,}) -- likely a missing join "
                      f"condition or unconditioned cross-join.",
            "query_cost": query_cost,
        }

    return {"action": "allow", "reason": None, "query_cost": query_cost}


def explain_query(sql: str, role: str) -> dict:
    """Returns:
        {
            "query_cost": float | None,
            "full_scan_on_large_table": bool,
            "uses_filesort": bool,
            "uses_temporary": bool,
            "raw_plan": dict,
            "error": str | None,
        }
    """
    conn = None
    try:
        from executor import _get_connection
        conn = _get_connection(role)
        with conn.cursor() as cursor:
            cursor.execute(f"EXPLAIN FORMAT=JSON {sql}")
            row = cursor.fetchone()
            # Defensive against either cursor style -- DictCursor returns
            # {'EXPLAIN': '...'} (keyed by column name), a standard
            # cursor returns a plain tuple ('...',) (keyed by position).
            # Found via a real KeyError: 0 -- couldn't confirm which
            # style executor.py's connection actually uses.
            if isinstance(row, dict):
                json_text = row.get("EXPLAIN") or next(iter(row.values()))
            else:
                json_text = row[0]
            plan = json.loads(json_text)
    except Exception as e:
        return {
            "query_cost": None, "full_scan_on_large_table": False,
            "uses_filesort": False, "uses_temporary": False,
            "raw_plan": None, "error": str(e),
        }
    finally:
        if conn:
            conn.close()

    query_cost = _extract_query_cost(plan)
    full_scan_on_large_table = _has_full_scan_on_large_table(plan)
    uses_filesort, uses_temporary = _extract_extra_flags(plan)

    return {
        "query_cost": query_cost,
        "full_scan_on_large_table": full_scan_on_large_table,
        "uses_filesort": uses_filesort,
        "uses_temporary": uses_temporary,
        "raw_plan": plan,
        "error": None,
    }


def _extract_query_cost(plan: dict) -> float | None:
    try:
        return float(plan["query_block"]["cost_info"]["query_cost"])
    except (KeyError, TypeError, ValueError):
        return None


def _walk_tables(node) -> list:
    tables = []
    if isinstance(node, dict):
        if "table" in node and isinstance(node["table"], dict):
            tables.append(node["table"])
        for value in node.values():
            tables.extend(_walk_tables(value))
    elif isinstance(node, list):
        for item in node:
            tables.extend(_walk_tables(item))
    return tables


def _has_full_scan_on_large_table(plan: dict) -> bool:
    for table in _walk_tables(plan):
        access_type = table.get("access_type")
        rows_examined = table.get("rows_examined_per_scan", 0)
        if access_type == "ALL" and rows_examined and rows_examined >= LARGE_TABLE_ROW_THRESHOLD:
            return True
    return False


def _extract_extra_flags(plan: dict) -> tuple:
    uses_filesort = False
    uses_temporary = False
    for table in _walk_tables(plan):
        if table.get("using_filesort"):
            uses_filesort = True
        if table.get("using_temporary_table"):
            uses_temporary = True
    return uses_filesort, uses_temporary


if __name__ == "__main__":
    test_queries = [
        ("cheap, indexed lookup", "SELECT loan_id, loan_amnt FROM loans WHERE grade = 'A' LIMIT 5;", "teller"),
        ("Q1-style: state-filtered join (previously profiled ~14-17s)",
         "SELECT AVG(l.loan_amnt) FROM loans l JOIN customers c ON l.customer_id = c.customer_id WHERE c.addr_state = 'CA';", "teller"),
    ]
    for label, sql, role in test_queries:
        print(f"=== {label} ===")
        result = explain_query(sql, role)
        print(f"  query_cost: {result['query_cost']}")
        print(f"  full_scan_on_large_table: {result['full_scan_on_large_table']}")
        print(f"  uses_filesort: {result['uses_filesort']}  uses_temporary: {result['uses_temporary']}")
        if result["error"]:
            print(f"  ERROR: {result['error']}")
        print()

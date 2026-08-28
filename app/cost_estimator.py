"""
Cost estimator for the cost gate: it runs EXPLAIN FORMAT=JSON against a
candidate query and extracts the signals the gate acts on, without ever
executing the query (plain EXPLAIN does not run the statement). The
result is a pure plan estimate from MySQL's own optimizer, available
before any real execution. Two kinds of signal are kept separate:
query_cost, MySQL's aggregate I/O + CPU cost-model number, which is the
primary numeric input to the accept/reject decision; and categorical
plan flags (a full table scan on a large table, "Using filesort",
"Using temporary"), which are computed for observability but are not
used as decision triggers. EXPLAIN connects with the same role-scoped
credentials execute_sql() would use for the query itself.
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Row count above which a table is treated as "large" for the
# full_scan_on_large_table plan flag. This is an uncalibrated estimate,
# and the flag it feeds is reported for observability only, never used as
# a decision trigger: on this schema a low-cardinality filter can
# legitimately make MySQL prefer a full scan over an index, so triggering
# on it would produce false positives.
LARGE_TABLE_ROW_THRESHOLD = 500_000

# Calibrated from scripts/calibrate_cost_thresholds.py against real
# queries. It sits with wide margin on both sides: roughly 6x above the
# most expensive legitimate multi-table join measured (~17M) and about
# four orders of magnitude below the one genuinely catastrophic case
# measured (an unconditioned cross-join, ~2.1 trillion).
CATASTROPHIC_COST_THRESHOLD = 100_000_000

# full_scan_on_large_table, uses_filesort and uses_temporary are computed
# and returned for observability but are not used as decision triggers:
# the full-scan flag fired on legitimate queries during calibration, and
# the filesort/temporary flags never fired at all, so there is no
# evidence either way that they are safe triggers for this schema.


def compute_cost_verdict(explain_result: dict) -> dict:
    """Turn a raw explain_query() result into an allow/catastrophic
    verdict based on query_cost alone.

    Parameters
    ----------
    explain_result : dict (required)
        The dict returned by ``explain_query``, containing at least
        ``error`` and ``query_cost``.

    Returns
    -------
    dict
        ``{"action": "allow"|"catastrophic", "reason": str | None,
        "query_cost": float | None}``. ``"catastrophic"`` is returned
        only when ``query_cost`` is known and at least
        ``CATASTROPHIC_COST_THRESHOLD``; an EXPLAIN failure yields
        ``"allow"`` with the error surfaced in ``reason``.

    Example
    -------
    >>> compute_cost_verdict({"error": None, "query_cost": 2_100_000_000_000})
    {'action': 'catastrophic', 'reason': 'Estimated query cost ...', 'query_cost': 2100000000000.0}
    """
    if explain_result["error"]:
        # EXPLAIN could not run. Surface the failure in the reason rather
        # than silently allowing or hard-blocking an unevaluable query.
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
    """Run EXPLAIN FORMAT=JSON for a query under the given role and pull
    out the cost number and plan flags. The query itself is not executed.

    Parameters
    ----------
    sql : str (required)
        The candidate SQL statement to explain.
    role : str (required)
        The RBAC role whose role-scoped connection EXPLAIN runs on.

    Returns
    -------
    dict
        ``{"query_cost": float | None, "full_scan_on_large_table": bool,
        "uses_filesort": bool, "uses_temporary": bool, "raw_plan": dict |
        None, "error": str | None}``. On any failure the flags are
        ``False``/``None`` and ``error`` holds the message.

    Example
    -------
    >>> explain_query("SELECT loan_id FROM loans WHERE grade = 'A' LIMIT 5", "teller")
    {'query_cost': 2.1, 'full_scan_on_large_table': False, ..., 'error': None}
    """
    conn = None
    try:
        from executor import _get_connection
        conn = _get_connection(role)
        with conn.cursor() as cursor:
            cursor.execute(f"EXPLAIN FORMAT=JSON {sql}")
            row = cursor.fetchone()
            # Handle either cursor style: a DictCursor returns
            # {'EXPLAIN': '...'} keyed by column name, a standard cursor
            # returns a ('...',) tuple keyed by position.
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
    """Pull the top-level ``query_cost`` out of a parsed EXPLAIN plan.

    Parameters
    ----------
    plan : dict (required)
        The parsed EXPLAIN FORMAT=JSON output.

    Returns
    -------
    float | None
        The plan's aggregate query cost, or ``None`` if the field is
        absent or unparseable.

    Example
    -------
    >>> _extract_query_cost({"query_block": {"cost_info": {"query_cost": "42.5"}}})
    42.5
    """
    try:
        return float(plan["query_block"]["cost_info"]["query_cost"])
    except (KeyError, TypeError, ValueError):
        return None


def _walk_tables(node) -> list:
    """Recursively collect every ``table`` object anywhere in an EXPLAIN
    plan tree.

    Parameters
    ----------
    node : dict | list | any (required)
        A node of the parsed plan; typically the whole plan dict on the
        first call.

    Returns
    -------
    list
        The ``table`` sub-dicts found, in traversal order.

    Example
    -------
    >>> _walk_tables({"query_block": {"table": {"table_name": "loans"}}})
    [{'table_name': 'loans'}]
    """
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
    """Report whether any table in the plan is accessed by a full scan
    (``access_type == "ALL"``) while examining at least
    ``LARGE_TABLE_ROW_THRESHOLD`` rows per scan.

    Parameters
    ----------
    plan : dict (required)
        The parsed EXPLAIN plan.

    Returns
    -------
    bool
        ``True`` if such a scan is present, otherwise ``False``.

    Example
    -------
    >>> _has_full_scan_on_large_table(plan)
    False
    """
    for table in _walk_tables(plan):
        access_type = table.get("access_type")
        rows_examined = table.get("rows_examined_per_scan", 0)
        if access_type == "ALL" and rows_examined and rows_examined >= LARGE_TABLE_ROW_THRESHOLD:
            return True
    return False


def _extract_extra_flags(plan: dict) -> tuple:
    """Report whether the plan uses a filesort or a temporary table
    anywhere.

    Parameters
    ----------
    plan : dict (required)
        The parsed EXPLAIN plan.

    Returns
    -------
    tuple
        ``(uses_filesort, uses_temporary)``, both ``bool``.

    Example
    -------
    >>> _extract_extra_flags(plan)
    (False, False)
    """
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

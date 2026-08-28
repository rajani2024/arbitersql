"""
Execution Agent: runs a SQL query against the real database using
credentials selected by the requester's role rather than a single
hardcoded user. ROLE_TO_DB_TIER maps a business role to a DB permission
tier, and each tier is a distinct MySQL user with its own native GRANTs,
so role enforcement happens at the database level and not only in
Python. A role-independent policy floor refuses DROP, TRUNCATE, ALTER,
DELETE, GRANT and REVOKE for every role with no exception path: this is
a deliberate design choice that such operations should never be
triggerable by a chat agent, and it is enforced both by the keyword
check here and by the fact that neither DB tier holds those privileges.
Every execution is bounded by a configurable statement timeout
(DB_QUERY_TIMEOUT_SECONDS, default 60s, applied via SET SESSION
MAX_EXECUTION_TIME) and by an injected row limit, so a query that is
cheap to plan but long-running or unbounded in output cannot exhaust
resources. Timed-out queries are detected by MySQL error code and given
a distinct ``error_source`` of ``"timeout"`` with an actionable message,
so downstream consumers can branch on ``error_source`` structurally
instead of parsing error strings.
"""

import os
import re
import time
from dotenv import load_dotenv
import pymysql

load_dotenv()

ROLE_TO_DB_TIER = {
    "teller": "readonly",
    "auditor": "readonly",
    "support_agent": "readwrite",
    "loan_officer": "readwrite",
    "admin": "readwrite",
}

DB_TIER_CREDENTIALS = {
    "readonly": {"user_env": "MYSQL_READONLY_USER", "password_env": "MYSQL_READONLY_PASSWORD"},
    "readwrite": {"user_env": "MYSQL_READWRITE_USER", "password_env": "MYSQL_READWRITE_PASSWORD"},
}

ALWAYS_BLOCKED_KEYWORDS = ["DROP", "TRUNCATE", "ALTER", "DELETE", "GRANT", "REVOKE"]


MAX_RESULT_ROWS = 10_000


def _ensure_result_limit(sql: str, max_rows: int = MAX_RESULT_ROWS) -> str:
    """Inject a ``LIMIT`` into a SELECT/UNION statement that has none, so
    a query that is cheap to plan but returns an unbounded result set
    cannot exhaust memory when its rows are fetched and checkpointed.

    This covers a gap the other safeguards do not: the EXPLAIN cost gate
    guards against expensive query plans and the statement timeout
    guards against long-running queries, but neither bounds a query that
    is fast to compute yet returns too many rows. Parsing is done with
    sqlglot (the same library query_parser.py uses) so the check is
    AST-based: it no-ops on non-SELECT statements and leaves an
    already-present explicit LIMIT untouched.

    Parameters
    ----------
    sql : str (required)
        The SQL statement about to be executed.
    max_rows : int, optional (default MAX_RESULT_ROWS)
        The LIMIT value to inject when the statement has none.

    Returns
    -------
    str
        The original SQL if it cannot be parsed, is not SELECT-shaped, or
        already has a LIMIT; otherwise the SQL re-rendered with
        ``LIMIT max_rows`` added.

    Example
    -------
    >>> _ensure_result_limit("SELECT customer_id FROM customers", max_rows=10000)
    'SELECT customer_id FROM customers LIMIT 10000'
    """
    import sqlglot
    from sqlglot import exp

    try:
        parsed = sqlglot.parse_one(sql, read="mysql")
    except Exception:
        return sql  # unparseable -- pass through unchanged rather than risk corrupting it

    if not isinstance(parsed, (exp.Select, exp.Union)):
        return sql  # only SELECT-shaped statements return row sets that need bounding

    if parsed.find(exp.Limit) is not None:
        return sql  # respect an existing, explicit LIMIT

    parsed = parsed.limit(max_rows)
    return parsed.sql(dialect="mysql")


def _get_connection(role: str):
    """Open a pymysql connection using the credentials for the DB tier
    the given role maps to.

    Parameters
    ----------
    role : str (required)
        A business role present in ``ROLE_TO_DB_TIER``, e.g. ``"teller"``
        or ``"support_agent"``.

    Returns
    -------
    pymysql.connections.Connection
        A connection (DictCursor) to the configured database on the
        role's permission tier.

    Raises
    ------
    ValueError
        If the role has no DB tier mapping.

    Example
    -------
    >>> conn = _get_connection("auditor")  # connects as the readonly tier user
    """
    tier = ROLE_TO_DB_TIER.get(role)
    if tier is None:
        raise ValueError(f"Unknown role '{role}' -- no DB tier mapping exists for it.")

    creds = DB_TIER_CREDENTIALS[tier]
    return pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        user=os.getenv(creds["user_env"]),
        password=os.getenv(creds["password_env"]),
        database=os.getenv("MYSQL_DATABASE"),
        cursorclass=pymysql.cursors.DictCursor,
        # Bound the connect itself: the per-statement MAX_EXECUTION_TIME
        # set later only applies once a connection exists, so without this
        # a MySQL server slow to accept new connections would hang the
        # call indefinitely. explain_query() reuses this function, so the
        # bound covers both the cost check and execution.
        connect_timeout=10,
    )


def execute_sql(sql: str, role: str) -> dict:
    """Validate a statement against the policy floor, then execute it
    against the database on the requester's role tier, with an injected
    row limit and a session statement timeout.

    Parameters
    ----------
    sql : str (required)
        The SQL statement to run. An empty or whitespace-only string is
        rejected without a DB round-trip.
    role : str (required)
        The requester's business role, used to pick the DB tier.

    Returns
    -------
    dict
        ``{"success": bool, "columns": list[str], "rows": list[dict],
        "row_count": int, "execution_time_ms": float, "error": str |
        None, "error_source": str | None}``. ``error_source`` is one of
        ``"validation"``, ``"policy_floor"``, ``"timeout"`` or
        ``"database"`` on failure, and ``None`` on success.

    Example
    -------
    >>> execute_sql("SELECT COUNT(*) AS n FROM customers", role="teller")
    {'success': True, 'columns': ['n'], 'rows': [{'n': 12000}], 'row_count': 1, ...}
    """
    stripped = sql.strip()
    if not stripped:
        return {"success": False, "columns": [], "rows": [], "row_count": 0,
                 "execution_time_ms": 0.0, "error": "Empty SQL -- nothing to execute.",
                 "error_source": "validation"}

    upper_sql = stripped.upper()
    for kw in ALWAYS_BLOCKED_KEYWORDS:
        if re.search(rf"\b{kw}\b", upper_sql):
            return {"success": False, "columns": [], "rows": [], "row_count": 0,
                     "execution_time_ms": 0.0,
                     "error": (f"'{kw}' is never permitted through this agent, "
                               f"regardless of role. Requires a separate administrative process."),
                     "error_source": "policy_floor"}

    try:
        conn = _get_connection(role)
    except ValueError as e:
        return {"success": False, "columns": [], "rows": [], "row_count": 0,
                 "execution_time_ms": 0.0, "error": str(e), "error_source": "validation"}

    start = time.perf_counter()
    try:
        sql = _ensure_result_limit(sql)
        with conn.cursor() as cur:
            timeout_seconds = float(os.getenv("DB_QUERY_TIMEOUT_SECONDS", 60))
            cur.execute(f"SET SESSION MAX_EXECUTION_TIME = {int(timeout_seconds * 1000)}")

            cur.execute(sql)
            if upper_sql.startswith("SELECT"):
                rows = cur.fetchall()
                columns = [desc[0] for desc in cur.description] if cur.description else []
            else:
                conn.commit()
                rows, columns = [], []
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {"success": True, "columns": columns, "rows": rows,
                 "row_count": cur.rowcount, "execution_time_ms": round(elapsed_ms, 2),
                 "error": None, "error_source": None}
    except pymysql.Error as e:
        elapsed_ms = (time.perf_counter() - start) * 1000
        error_code = e.args[0] if e.args else None

        # MySQL codes for a MAX_EXECUTION_TIME interruption: 1317
        # (ER_QUERY_INTERRUPTED) and 3024 (the code MySQL's docs name for
        # this specifically); both are matched to cover version
        # differences. Handled explicitly so a timeout gets its own
        # error_source and an actionable message rather than the generic
        # "database" bucket and raw MySQL text.
        if error_code in (1317, 3024):
            timeout_seconds = float(os.getenv("DB_QUERY_TIMEOUT_SECONDS", 60))
            formatted_error = (
                f"This query was automatically stopped because it exceeded the maximum "
                f"allowed execution time ({timeout_seconds:.1f}s). This usually means the "
                f"query needed to scan or process a very large amount of data -- for "
                f"example, a search across a large table with a broad or unfiltered "
                f"condition. If this is a legitimate, expected request that genuinely "
                f"needs more time, an administrator can raise the configured timeout; "
                f"otherwise, try narrowing the request with a more specific filter."
            )
            return {"success": False, "columns": [], "rows": [], "row_count": 0,
                     "execution_time_ms": round(elapsed_ms, 2), "error": formatted_error,
                     "error_source": "timeout"}

        # pymysql exceptions carry (error_code, error_message) in .args;
        # format them explicitly for a consistent message rather than
        # relying on the exception's default __str__.
        if len(e.args) >= 2:
            formatted_error = f"MySQL error {e.args[0]}: {e.args[1]}"
        else:
            formatted_error = str(e)
        return {"success": False, "columns": [], "rows": [], "row_count": 0,
                 "execution_time_ms": round(elapsed_ms, 2), "error": formatted_error,
                 "error_source": "database"}
    finally:
        conn.close()


if __name__ == "__main__":
    print("--- Teller (readonly) attempting a SELECT: should succeed ---")
    result = execute_sql("SELECT COUNT(*) AS total_customers FROM customers;", role="teller")
    print(result)

    print("\n--- Teller (readonly) attempting an UPDATE: should be refused BY THE DATABASE ---")
    result = execute_sql(
        "UPDATE customers SET home_ownership = 'RENT' WHERE customer_id = 999999999;",
        role="teller",
    )
    print(result)

    print("\n--- Support agent (readwrite) attempting the same UPDATE: should succeed, 0 rows affected ---")
    result = execute_sql(
        "UPDATE customers SET home_ownership = 'RENT' WHERE customer_id = 999999999;",
        role="support_agent",
    )
    print(result)

    print("\n--- Support agent (readwrite) attempting a DELETE: should be refused for EVERY role ---")
    result = execute_sql("DELETE FROM customers WHERE customer_id = 999999999;", role="support_agent")
    print(result)

    print("\n--- Timeout sanity check: a genuinely small timeout should abort a real query ---")
    print("(Note: 0 would mean 'no timeout' in MySQL, not 'instant' -- using 100ms instead,")
    print(" well under this query's real ~6s runtime, to actually exercise the mechanism.)")
    os.environ["DB_QUERY_TIMEOUT_SECONDS"] = "0.1"
    result = execute_sql("SELECT COUNT(*) FROM loan_payments;", role="admin")
    print(result)
    del os.environ["DB_QUERY_TIMEOUT_SECONDS"]

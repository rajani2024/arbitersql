"""
Execution Agent — runs a SQL query against the real database, using
credentials selected by the REQUESTER'S ROLE, not one hardcoded user.

Design: ROLE_TO_DB_TIER maps a business role (from bank_employees) to a
DB permission tier. Each tier is a real, distinct MySQL user with its own
native GRANTs -- enforcement happens at the database level, not just in
Python. This is deliberately simple (2 tiers) for now; Week 2's Context
Policy Engine replaces this with fine-grained, per-table/per-column,
context-aware rules. Today's job is proving the executor is genuinely
role-aware in principle, not building the final RBAC system.

One rule is NOT role-dependent, by deliberate design choice: DROP,
TRUNCATE, ALTER, DELETE, GRANT, and REVOKE are refused for every role,
with no exception path. Bulk-destructive or schema-altering operations
shouldn't be triggerable by a chat agent under any role -- that class of
action warrants a separate, more deliberate administrative process. This
is a considered design opinion, not a neutral technical fact, and it's
enforced at two independent layers: the code check below, AND the fact
that neither DB tier is granted these privileges at all.

CONFIGURABLE STATEMENT TIMEOUT: every execution is bounded by
DB_QUERY_TIMEOUT_SECONDS (from .env, default 60s), applied via MySQL's
own SET SESSION MAX_EXECUTION_TIME. This is the safety net for queries
the cost gate allowed but that turn out to genuinely run long -- rather
than trying to predict every slow case in advance (which real
calibration data showed doesn't cleanly separate from ordinary
legitimate queries for this schema), a timeout bounds the worst case
without penalizing normal usage. Applies to every execution, not just
ones that passed a cost check -- a general safety net, not a targeted one.
A timed-out query surfaces as a normal pymysql.Error, but is detected
specifically (by MySQL error code) and given its own error_source
("timeout") plus a genuinely descriptive, actionable message -- not
folded into the generic "database" error bucket with just the raw
MySQL text. Downstream consumers (including a future explainability
layer) can branch on error_source structurally rather than parsing
error strings.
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
    """Defensive safeguard: if a SELECT/UNION query has no LIMIT clause,
    inject one. Found necessary via a REAL, reproduced crash: a
    legitimate, well-formed query with no WHERE/LIMIT (asking for data
    on "each customer") returned an effectively unbounded result set --
    cheap for MySQL's query planner (no missing join, no cross join, so
    the EXPLAIN-based cost gate in cost_check_node never flagged it),
    but the FULL result set, once fetched into Python and handed to
    LangGraph's Redis checkpointer for persistence, caused a genuine
    MemoryError trying to base64-encode it (confirmed via a real
    traceback and graph.get_state() showing execute_node's own
    checkpoint write as the exact failure point).

    This is a REAL, DISTINCT gap from the two safeguards that already
    existed: the EXPLAIN-based cost gate protects against expensive
    QUERY PLANS (missing joins, cross joins); the statement timeout
    protects against queries that take too LONG to compute. Neither
    protects against a query that's cheap and fast to compute but
    returns too MANY rows.

    Uses sqlglot (already a project dependency, same library
    query_parser.py relies on) to check/inject via the AST, not fragile
    string concatenation -- correctly no-ops on non-SELECT statements
    and respects an already-present, explicit LIMIT rather than
    overriding it.

    NOTE: could not be directly tested in the sandbox this was written
    in (sqlglot could not be installed there due to a network/proxy
    limitation unrelated to the package itself) -- based on documented
    sqlglot API knowledge, the same API query_parser.py already uses
    successfully throughout this project. Needs real verification.
    """
    import sqlglot
    from sqlglot import exp

    try:
        parsed = sqlglot.parse_one(sql, read="mysql")
    except Exception:
        return sql  # can't parse it -- don't risk breaking it further, let it through as-is

    if not isinstance(parsed, (exp.Select, exp.Union)):
        return sql  # only SELECT-shaped statements return row sets that need bounding

    if parsed.find(exp.Limit) is not None:
        return sql  # respect an existing, explicit LIMIT -- don't override it

    parsed = parsed.limit(max_rows)
    return parsed.sql(dialect="mysql")


def _get_connection(role: str):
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
        # Found necessary via a real, reproduced hang: MAX_EXECUTION_TIME
        # (set below, per-statement) only takes effect AFTER a connection
        # is already established -- connect() itself had NO bound at all.
        # If MySQL is slow or unable to accept a NEW connection (e.g.
        # stale connections accumulated from earlier test runs, one of
        # which was hard-killed via Ctrl+C without a clean close), this
        # call could hang indefinitely with zero protection, completely
        # invisible to the statement-timeout safety net documented above.
        # Also used by cost_estimator.py's explain_query(), which reuses
        # this same function -- so this one fix protects cost_check_node
        # AND execute_node simultaneously, not just one of them.
        connect_timeout=10,
    )


def execute_sql(sql: str, role: str) -> dict:
    """Returns:
    {
        "success": bool, "columns": list[str], "rows": list[dict],
        "row_count": int, "execution_time_ms": float, "error": str | None,
    }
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

        # Codes observed/documented for MAX_EXECUTION_TIME interruption --
        # 1317 (ER_QUERY_INTERRUPTED, the code actually observed in real
        # testing) and 3024 (the code MySQL's own docs name for this
        # specifically, kept as a second match in case a different MySQL
        # version surfaces it instead). Detected explicitly so this gets
        # a distinct, structured error_source -- not just folded into the
        # generic "database" bucket -- and a genuinely descriptive
        # message, not just the raw MySQL text. A future explainability
        # layer should be able to branch on error_source structurally,
        # not by parsing error strings.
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

        # pymysql exceptions carry (error_code, error_message) in .args --
        # extract them explicitly for a clean, consistent message instead
        # of relying on the exception's default tuple-ish __str__.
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

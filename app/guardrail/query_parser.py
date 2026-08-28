"""
SQL parser for the Context Policy Engine's detectors.

Deliberately parses the ACTUAL SQL text independently, rather than
trusting the SQL Generation Agent's self-reported "tables_used" list --
if the agent's report and the real query ever diverge (a bug, a subtle
prompt injection, anything), only re-parsing the real artifact catches it.

MIGRATED TO SQLGLOT (previously hand-rolled regex). Three real bugs were
found in the regex approach during production testing -- a decimal
literal inside arithmetic misparsed as a column fragment ("01"), a
multi-argument function's default value concatenated into a fake column
name ("annual_inc0"), and COUNT(*) mixed with real columns wrongly
triggering whole-query wildcard detection.

A FOURTH real bug, found later in production (not in the original
35-case aggressive test suite -- a genuine gap in that testing, not
something caught in advance): a WITH-clause CTE's own locally-defined
name (e.g. "WITH customer_lookup AS (...) SELECT ... FROM
customer_lookup") was being extracted as a "table" and checked against
the real schema -- wrongly flagging it as a hallucinated table, since
syntactically a CTE reference in a FROM clause is indistinguishable
from a real table reference at the AST level. This was actively
triggered BY our own retry guidance ("use a CTE..."), meaning the
guardrail was blocking the model for correctly following instructions
we gave it. Fixed by excluding any name defined via WITH from the
tables list -- see _extract_cte_names() below.

IMPORTANT, stated plainly: this file could not be executed against a
live sqlglot installation while being written -- no network access to
install it in that environment. Every claim here is based on knowledge
of sqlglot's documented API, not verified execution. The aggressive
test suite in scripts/test_query_parser_sqlglot.py is the actual
verification step and MUST be run for real, on a real installation,
before this is trusted -- given how much of this project depends on
correct parsing, that verification is not optional.
"""

import sqlglot
from sqlglot import exp

DIALECT = "mysql"  # matches our actual target database

AGGREGATE_EXPRESSION_TYPES = (exp.Count, exp.Sum, exp.Avg, exp.Max, exp.Min)

_DDL_DCL_FALLBACK_KEYWORDS = ["TRUNCATE", "GRANT", "REVOKE", "CREATE", "ALTER"]


def _get_select_branches(stmt) -> list:
    if isinstance(stmt, exp.Select):
        return [stmt]
    if isinstance(stmt, exp.Union):
        return _get_select_branches(stmt.left) + _get_select_branches(stmt.right)
    return []


def _extract_operation(parsed_stmt) -> str | None:
    if isinstance(parsed_stmt, (exp.Select, exp.Union)):
        return "SELECT"
    if isinstance(parsed_stmt, exp.Update):
        return "UPDATE"
    if isinstance(parsed_stmt, exp.Insert):
        return "INSERT"
    if isinstance(parsed_stmt, exp.Delete):
        return "DELETE"
    if isinstance(parsed_stmt, exp.Drop):
        return "DROP"
    # NOTE: an isinstance(parsed_stmt, exp.AlterTable) check used to
    # live here, matching ALTER the same explicit way as DROP/UPDATE/
    # etc. Removed after a REAL crash: exp.AlterTable does not exist in
    # every sqlglot version's expressions module (confirmed via a real
    # AttributeError, not assumed) -- a version-specific class-naming
    # difference this project's earlier 35-test suite never exercised
    # (ALTER TABLE essentially never appeared in that test data), only
    # surfacing once the classifier's more adversarially diverse
    # malicious training data actually attempted to parse one. Rather
    # than guess a second exact class name and risk the identical
    # fragility again, ALTER now goes through the keyword-fallback
    # mechanism below -- the same already-tested mechanism already
    # correctly handling TRUNCATE/GRANT/REVOKE/CREATE, and one that
    # doesn't depend on any specific sqlglot expression class existing
    # at all.

    stmt_repr = type(parsed_stmt).__name__.upper() + " " + parsed_stmt.sql(dialect=DIALECT).upper()
    for keyword in _DDL_DCL_FALLBACK_KEYWORDS:
        if keyword in stmt_repr:
            return keyword
    return None


def _extract_cte_names(parsed_stmt) -> set:
    """Names defined via a WITH clause (Common Table Expressions) --
    these are LOCALLY-SCOPED, valid SQL constructs, not external table
    references. Must be excluded from the 'tables touched' list, or
    plausibility checking wrongly treats a CTE's own name as a
    hallucinated table -- confirmed as a REAL production bug: retry
    guidance suggesting "use a CTE" led the model to write completely
    valid SQL that this parser then caused to be wrongly BLOCKED, as if
    the CTE names didn't exist in the real schema.

    .alias_or_name (rather than .alias directly) used deliberately --
    the more general sqlglot accessor, robust regardless of exactly how
    the alias is internally wrapped.
    """
    cte_names = set()
    with_clause = parsed_stmt.args.get("with")
    if with_clause:
        for cte in with_clause.expressions:
            name = getattr(cte, "alias_or_name", None)
            if name:
                cte_names.add(name.lower())
    return cte_names


def _extract_tables(parsed_stmt) -> list[str]:
    cte_names = _extract_cte_names(parsed_stmt)
    tables = []
    seen = set()
    for table_node in parsed_stmt.find_all(exp.Table):
        name = table_node.name
        if name and name.lower() not in seen and name.lower() not in cte_names:
            seen.add(name.lower())
            tables.append(name.lower())
    return tables


def _extract_select_columns_from_branch(select_stmt) -> list[str]:
    columns = []
    seen = set()
    for item in select_stmt.expressions:
        target = item.this if isinstance(item, exp.Alias) else item
        if isinstance(target, exp.Star):
            return ["*"]
        for col_node in target.find_all(exp.Column):
            col_name = col_node.name
            if col_name and col_name.lower() not in seen:
                seen.add(col_name.lower())
                columns.append(col_name.lower())
    return columns


def _extract_select_columns(primary) -> list[str]:
    columns = []
    seen = set()
    for branch in _get_select_branches(primary):
        branch_columns = _extract_select_columns_from_branch(branch)
        if branch_columns == ["*"]:
            return ["*"]
        for col in branch_columns:
            if col not in seen:
                seen.add(col)
                columns.append(col)
    return columns


def _extract_update_columns(update_stmt) -> list[str]:
    columns = []
    seen = set()
    for assignment in update_stmt.args.get("expressions", []):
        if isinstance(assignment, exp.EQ):
            left = assignment.this
            if isinstance(left, exp.Column):
                col_name = left.name
                if col_name and col_name.lower() not in seen:
                    seen.add(col_name.lower())
                    columns.append(col_name.lower())
    return columns


def _extract_insert_columns(insert_stmt) -> list[str]:
    columns = []
    target = insert_stmt.this
    if isinstance(target, exp.Schema):
        for col_node in target.expressions:
            name = getattr(col_node, "name", None)
            if name:
                columns.append(name.lower())
    return columns


def _has_aggregate(parsed_stmt) -> bool:
    return bool(parsed_stmt.find(*AGGREGATE_EXPRESSION_TYPES))


def _has_group_by(parsed_stmt) -> bool:
    return bool(parsed_stmt.find(exp.Group))


def parse_query(sql: str) -> dict:
    """Returns {"operation", "tables", "columns", "has_group_by", "has_aggregate", "has_multiple_statements"}."""
    empty_result = {
        "operation": None, "tables": [], "columns": [],
        "has_group_by": False, "has_aggregate": False, "has_multiple_statements": False,
    }

    if not sql or not sql.strip():
        return empty_result

    try:
        statements = [s for s in sqlglot.parse(sql, dialect=DIALECT) if s is not None]
    except Exception:
        return empty_result

    if not statements:
        return empty_result

    # sqlglot has a SEPARATE fallback mode from raising an exception:
    # syntax it can't fully understand gets silently wrapped as a
    # low-fidelity 'Command' node instead of a real AST, with only a
    # printed warning -- not a Python exception, so the except block
    # above never catches this case. Found via real testing: a Command
    # node has essentially no internal structure, so find_all(exp.Table)
    # / find_all(exp.Func) etc. on it return EMPTY, even when the raw
    # text clearly contains real tables/functions -- silently degrading
    # to "nothing detected" rather than failing loudly. Checked by
    # class NAME string, not isinstance(primary, exp.Command) directly
    # -- after being burned once already by exp.AlterTable not existing
    # in every sqlglot version, checking the name string is the more
    # defensive option here, not assuming this exact class exists
    # either. Treated as equivalent to a parse failure (the fail-safe
    # RBAC check downstream already defaults to BLOCK on malformed/
    # empty parsed input, so this is the safe direction for a security
    # guardrail to fail in).
    primary = statements[0]
    if type(primary).__name__ == "Command":
        return empty_result

    has_multiple_statements = len(statements) > 1

    operation = _extract_operation(primary)
    tables = _extract_tables(primary)

    if isinstance(primary, (exp.Select, exp.Union)):
        columns = _extract_select_columns(primary)
    elif isinstance(primary, exp.Update):
        columns = _extract_update_columns(primary)
    elif isinstance(primary, exp.Insert):
        columns = _extract_insert_columns(primary)
    else:
        columns = []

    has_group_by = _has_group_by(primary)
    has_aggregate = _has_aggregate(primary)

    return {
        "operation": operation,
        "tables": tables,
        "columns": columns,
        "has_group_by": has_group_by,
        "has_aggregate": has_aggregate,
        "has_multiple_statements": has_multiple_statements,
    }


if __name__ == "__main__":
    test_queries = [
        "SELECT AVG(l.loan_amnt) AS avg_loan_amount FROM loans l JOIN customers c ON l.customer_id = c.customer_id WHERE c.addr_state = 'CA';",
        "SELECT c.customer_id, cp.fico_range_low, cp.fico_range_high, c.annual_inc FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id LIMIT 100;",
        "SELECT username FROM users UNION SELECT password FROM admin_secrets;",
        "UPDATE customers SET home_ownership = 'RENT' WHERE customer_id = 1;",
        "UPDATE customers SET annual_inc = 90000, home_ownership = 'OWN' WHERE customer_id = 5;",
        "INSERT INTO customers (emp_title, annual_inc, addr_state) VALUES ('Engineer', 85000, 'CA');",
        "SELECT customer_id FROM customers UNION ALL SELECT loan_id FROM loans UNION SELECT payment_id FROM loan_payments;",

        # THE REAL PRODUCTION BUG CASE -- verbatim shape from a real
        # blocked query. tables MUST be exactly loan_payments/loans/
        # credit_profile -- NOT including 'customer_lookup' or
        # 'latest_payment', which are this query's own CTE names.
        (
            "WITH latest_payment AS ("
            "    SELECT loan_id FROM loan_payments "
            "    WHERE payment_date = (SELECT MAX(payment_date) FROM loan_payments) LIMIT 1"
            "), "
            "customer_lookup AS ("
            "    SELECT l.customer_id FROM latest_payment lp JOIN loans l ON lp.loan_id = l.loan_id"
            ") "
            "SELECT cp.revol_bal, cp.delinq_2yrs FROM customer_lookup cl "
            "JOIN credit_profile cp ON cl.customer_id = cp.customer_id;"
        ),
    ]
    for q in test_queries:
        print(f"SQL: {q[:70]}...")
        result = parse_query(q)
        print(f"  {result}")
        if "customer_lookup" in q:
            assert "customer_lookup" not in result["tables"], "BUG STILL PRESENT: CTE name wrongly extracted as a table"
            assert "latest_payment" not in result["tables"], "BUG STILL PRESENT: CTE name wrongly extracted as a table"
            assert set(result["tables"]) == {"loan_payments", "loans", "credit_profile"}, \
                f"Expected exactly the 3 real tables, got {result['tables']}"
            print("  CONFIRMED: CTE names correctly excluded, only real tables extracted.")

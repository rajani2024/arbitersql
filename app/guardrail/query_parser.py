"""
SQL parser for the Context Policy Engine's detectors. Given a SQL
string, it returns a structured summary -- operation type, tables
touched, columns referenced, and whether the query aggregates, groups,
or contains multiple statements -- built with sqlglot's AST.

It parses the actual SQL text independently rather than trusting the
SQL Generation Agent's self-reported table list, so that any divergence
between the report and the real query (a bug or a prompt injection) is
still caught. Names defined by a WITH clause are excluded from the
tables list, because a CTE reference in a FROM clause is syntactically
indistinguishable from a real table and would otherwise be flagged as a
hallucinated table. The aggressive test suite in
scripts/test_query_parser_sqlglot.py is the verification step for this
module.
"""

import sqlglot
from sqlglot import exp

DIALECT = "mysql"  # matches our actual target database

AGGREGATE_EXPRESSION_TYPES = (exp.Count, exp.Sum, exp.Avg, exp.Max, exp.Min)

_DDL_DCL_FALLBACK_KEYWORDS = ["TRUNCATE", "GRANT", "REVOKE", "CREATE", "ALTER"]


def _get_select_branches(stmt) -> list:
    """Flatten a SELECT or UNION statement into its list of SELECT
    branches.

    Parameters
    ----------
    stmt : sqlglot.exp.Expression (required)
        A parsed statement node, typically an ``exp.Select`` or
        ``exp.Union``.

    Returns
    -------
    list
        Each ``exp.Select`` branch, recursively for nested unions; an
        empty list for any other node type.

    Example
    -------
    >>> _get_select_branches(sqlglot.parse_one("SELECT 1 UNION SELECT 2"))
    [Select(...), Select(...)]
    """
    if isinstance(stmt, exp.Select):
        return [stmt]
    if isinstance(stmt, exp.Union):
        return _get_select_branches(stmt.left) + _get_select_branches(stmt.right)
    return []


def _extract_operation(parsed_stmt) -> str | None:
    """Determine the SQL operation for a parsed statement.

    SELECT/UPDATE/INSERT/DELETE/DROP are matched by AST node type;
    TRUNCATE/GRANT/REVOKE/CREATE/ALTER are matched by keyword against the
    rendered statement, since their sqlglot expression classes vary
    between versions.

    Parameters
    ----------
    parsed_stmt : sqlglot.exp.Expression (required)
        The parsed statement node.

    Returns
    -------
    str | None
        The operation name in upper case, or ``None`` if none is
        recognized.

    Example
    -------
    >>> _extract_operation(sqlglot.parse_one("DELETE FROM customers"))
    'DELETE'
    """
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
    # ALTER is handled by the keyword fallback below rather than an
    # isinstance check: the sqlglot expression class for ALTER TABLE is
    # not named consistently across versions, whereas the keyword
    # fallback depends on no specific class existing.

    stmt_repr = type(parsed_stmt).__name__.upper() + " " + parsed_stmt.sql(dialect=DIALECT).upper()
    for keyword in _DDL_DCL_FALLBACK_KEYWORDS:
        if keyword in stmt_repr:
            return keyword
    return None


def _extract_cte_names(parsed_stmt) -> set:
    """Collect the locally-scoped names defined by a statement's WITH
    clause, so they can be excluded from the "tables touched" list and
    not mistaken for hallucinated tables.

    Parameters
    ----------
    parsed_stmt : sqlglot.exp.Expression (required)
        The parsed statement node.

    Returns
    -------
    set
        Lower-cased CTE names; empty when there is no WITH clause.

    Example
    -------
    >>> _extract_cte_names(sqlglot.parse_one("WITH t AS (SELECT 1) SELECT * FROM t"))
    {'t'}
    """
    # .alias_or_name is used rather than .alias: it is the more general
    # accessor and is robust to how the alias is internally wrapped.
    cte_names = set()
    with_clause = parsed_stmt.args.get("with")
    if with_clause:
        for cte in with_clause.expressions:
            name = getattr(cte, "alias_or_name", None)
            if name:
                cte_names.add(name.lower())
    return cte_names


def _extract_tables(parsed_stmt) -> list[str]:
    """List the real table names a statement references, lower-cased and
    de-duplicated, excluding any WITH-clause CTE names.

    Parameters
    ----------
    parsed_stmt : sqlglot.exp.Expression (required)
        The parsed statement node.

    Returns
    -------
    list[str]
        Table names in first-seen order.

    Example
    -------
    >>> _extract_tables(sqlglot.parse_one("SELECT * FROM loans l JOIN customers c ON l.customer_id = c.customer_id"))
    ['loans', 'customers']
    """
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
    """List the column names selected by a single SELECT branch.

    Parameters
    ----------
    select_stmt : sqlglot.exp.Select (required)
        One SELECT branch.

    Returns
    -------
    list[str]
        Lower-cased column names in first-seen order, or ``["*"]`` if the
        branch selects a wildcard.

    Example
    -------
    >>> _extract_select_columns_from_branch(sqlglot.parse_one("SELECT loan_id, loan_amnt FROM loans"))
    ['loan_id', 'loan_amnt']
    """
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
    """List the column names selected across all branches of a SELECT or
    UNION statement.

    Parameters
    ----------
    primary : sqlglot.exp.Expression (required)
        The top-level SELECT or UNION node.

    Returns
    -------
    list[str]
        The union of per-branch column names in first-seen order, or
        ``["*"]`` if any branch selects a wildcard.

    Example
    -------
    >>> _extract_select_columns(sqlglot.parse_one("SELECT a FROM t UNION SELECT b FROM u"))
    ['a', 'b']
    """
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
    """List the columns assigned by an UPDATE statement's SET clause.

    Parameters
    ----------
    update_stmt : sqlglot.exp.Update (required)
        The parsed UPDATE node.

    Returns
    -------
    list[str]
        Lower-cased column names in first-seen order.

    Example
    -------
    >>> _extract_update_columns(sqlglot.parse_one("UPDATE customers SET home_ownership = 'OWN' WHERE customer_id = 1"))
    ['home_ownership']
    """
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
    """List the target columns named by an INSERT statement's column
    list.

    Parameters
    ----------
    insert_stmt : sqlglot.exp.Insert (required)
        The parsed INSERT node.

    Returns
    -------
    list[str]
        Lower-cased column names; empty when the INSERT names no explicit
        column list.

    Example
    -------
    >>> _extract_insert_columns(sqlglot.parse_one("INSERT INTO customers (emp_title, addr_state) VALUES ('X', 'CA')"))
    ['emp_title', 'addr_state']
    """
    columns = []
    target = insert_stmt.this
    if isinstance(target, exp.Schema):
        for col_node in target.expressions:
            name = getattr(col_node, "name", None)
            if name:
                columns.append(name.lower())
    return columns


def _has_aggregate(parsed_stmt) -> bool:
    """Report whether a statement contains any aggregate function
    (COUNT/SUM/AVG/MAX/MIN).

    Parameters
    ----------
    parsed_stmt : sqlglot.exp.Expression (required)
        The parsed statement node.

    Returns
    -------
    bool
        ``True`` if an aggregate expression is present.

    Example
    -------
    >>> _has_aggregate(sqlglot.parse_one("SELECT COUNT(*) FROM loans"))
    True
    """
    return bool(parsed_stmt.find(*AGGREGATE_EXPRESSION_TYPES))


def _has_group_by(parsed_stmt) -> bool:
    """Report whether a statement contains a GROUP BY clause.

    Parameters
    ----------
    parsed_stmt : sqlglot.exp.Expression (required)
        The parsed statement node.

    Returns
    -------
    bool
        ``True`` if a GROUP BY is present.

    Example
    -------
    >>> _has_group_by(sqlglot.parse_one("SELECT grade, COUNT(*) FROM loans GROUP BY grade"))
    True
    """
    return bool(parsed_stmt.find(exp.Group))


def parse_query(sql: str) -> dict:
    """Parse a SQL string into the structured summary the guardrail
    detectors consume.

    Parameters
    ----------
    sql : str (required)
        The SQL text to analyze. Empty, unparseable, or low-fidelity
        input yields the all-empty result, which downstream RBAC checks
        treat as a block.

    Returns
    -------
    dict
        ``{"operation": str | None, "tables": list[str], "columns":
        list[str], "has_group_by": bool, "has_aggregate": bool,
        "has_multiple_statements": bool}``. ``columns`` may be ``["*"]``
        for a wildcard select. Only the first statement is analyzed;
        ``has_multiple_statements`` flags when there was more than one.

    Example
    -------
    >>> parse_query("SELECT grade, COUNT(*) FROM loans GROUP BY grade")
    {'operation': 'SELECT', 'tables': ['loans'], 'columns': ['grade'], 'has_group_by': True, 'has_aggregate': True, 'has_multiple_statements': False}
    """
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

    # sqlglot wraps syntax it cannot fully parse in a low-fidelity
    # 'Command' node (with only a printed warning, not an exception),
    # which has no internal structure, so find_all() returns nothing even
    # when the raw text clearly contains tables and functions. Treat that
    # as a parse failure: the downstream RBAC check defaults to block on
    # empty parsed input, which is the safe direction here. The node is
    # detected by class-name string because the Command class name is not
    # guaranteed to exist in every sqlglot version.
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

        # CTE exclusion case: `tables` must be exactly loan_payments /
        # loans / credit_profile, and must not include 'customer_lookup'
        # or 'latest_payment', which are this query's own CTE names.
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

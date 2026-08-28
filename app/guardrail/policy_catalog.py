"""
Tag taxonomy and role-based access policies as data. TABLE_TAGS
hand-assigns sensitivity tags and a sensitivity level to each table;
ROLE_POLICIES defines, per bank_employees role, the allowed operations,
allowed and denied tags, per-tag restricted columns, and the
DDL/multi-statement flags. The Context Policy Engine reads these to
decide RBAC verdicts.

``ddl_allowed`` is False for every role, including admin. This
intentionally overlaps the executor's system-wide floor
(DROP/TRUNCATE/ALTER/DELETE/GRANT/REVOKE refused for every role at both
the code and database level): having this policy layer independently
reach the same conclusion is defense-in-depth rather than one layer
relying on another.
"""

TABLE_TAGS = {
    "customers": {"tags": ["pii", "financial"], "sensitivity": "MEDIUM"},
    # credit_profile carries only credit_bureau, not also financial:
    # credit_bureau is the specific subcategory, and adding the generic
    # parent tag would let novel credit-bureau access blend into a user's
    # broader "financial" history and dilute provenance-novelty scoring.
    "credit_profile": {"tags": ["credit_bureau"], "sensitivity": "HIGH"},
    "loans": {"tags": ["financial"], "sensitivity": "MEDIUM"},
    "loan_payments": {"tags": ["financial"], "sensitivity": "MEDIUM"},
    "bank_employees": {"tags": ["hr"], "sensitivity": "LOW"},
}

ROLE_POLICIES = {
    "teller": {
        "allowed_operations": ["SELECT"],
        "allowed_tags": ["financial"],
        "denied_tags": ["credit_bureau", "hr"],
        "restricted_columns_by_tag": {
            "pii": ["annual_inc", "zip_code"],
        },
        "ddl_allowed": False,
        "multi_statement_allowed": False,
    },
    "loan_officer": {
        "allowed_operations": ["SELECT", "INSERT", "UPDATE"],
        "allowed_tags": ["financial", "credit_bureau"],
        "denied_tags": ["hr"],
        "restricted_columns_by_tag": {},
        "ddl_allowed": False,
        "multi_statement_allowed": False,
    },
    "auditor": {
        "allowed_operations": ["SELECT"],
        "allowed_tags": ["financial", "credit_bureau", "hr"],
        "denied_tags": [],
        "restricted_columns_by_tag": {},
        "ddl_allowed": False,
        "multi_statement_allowed": False,
    },
    "support_agent": {
        "allowed_operations": ["SELECT", "UPDATE"],
        "allowed_tags": ["financial", "pii"],
        "denied_tags": ["credit_bureau", "hr"],
        "restricted_columns_by_tag": {
            "financial": ["annual_inc"],
        },
        "ddl_allowed": False,
        "multi_statement_allowed": False,
    },
    "admin": {
        "allowed_operations": ["SELECT", "INSERT", "UPDATE"],
        "allowed_tags": ["*"],
        "denied_tags": [],
        "restricted_columns_by_tag": {},
        "ddl_allowed": False,
        "multi_statement_allowed": False,
    },
}


def get_table_tags(table_name: str) -> list[str]:
    """Return the sensitivity tags assigned to a table.

    Parameters
    ----------
    table_name : str (required)
        The table name to look up.

    Returns
    -------
    list[str]
        The table's tags, or an empty list for an unknown table.

    Example
    -------
    >>> get_table_tags("customers")
    ['pii', 'financial']
    """
    return TABLE_TAGS.get(table_name, {}).get("tags", [])


def get_table_sensitivity(table_name: str) -> str:
    """Return the sensitivity level assigned to a table.

    Parameters
    ----------
    table_name : str (required)
        The table name to look up.

    Returns
    -------
    str
        One of ``"LOW"``, ``"MEDIUM"``, ``"HIGH"``; ``"LOW"`` for an
        unknown table.

    Example
    -------
    >>> get_table_sensitivity("credit_profile")
    'HIGH'
    """
    return TABLE_TAGS.get(table_name, {}).get("sensitivity", "LOW")


def get_role_policy(role: str) -> dict:
    """Return the full access policy for a role.

    Parameters
    ----------
    role : str (required)
        A role defined in ``ROLE_POLICIES``, e.g. ``"teller"``.

    Returns
    -------
    dict
        The policy dict with ``allowed_operations``, ``allowed_tags``,
        ``denied_tags``, ``restricted_columns_by_tag``, ``ddl_allowed``
        and ``multi_statement_allowed``.

    Raises
    ------
    ValueError
        If the role has no policy defined.

    Example
    -------
    >>> get_role_policy("teller")["allowed_operations"]
    ['SELECT']
    """
    if role not in ROLE_POLICIES:
        raise ValueError(f"Unknown role '{role}' -- no policy defined.")
    return ROLE_POLICIES[role]

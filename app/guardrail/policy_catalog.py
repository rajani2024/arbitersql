"""
Tag taxonomy + role-based access policies.

Ported concept from the thesis's write_default_policies() and table
tag_rules, adapted for ArbiterSQL:

- Thesis: table tags were inferred via regex heuristics, because the
  system had to handle arbitrary/unknown schemas discovered from a query
  log. We don't have that problem -- we authored our own 5-table schema,
  so tags are hand-assigned directly (deterministic, not inferred).
- Role policies port the same structure (allowed_operations, allowed_tags,
  denied_tags, restricted_columns_by_tag, ddl_allowed,
  multi_statement_allowed) but are defined for our actual 5 bank_employees
  roles, not a generic role set.

ddl_allowed is deliberately False for every role, including admin. This
isn't an oversight -- it's intentional overlap with the Week 1 executor's
system-wide floor (DROP/TRUNCATE/ALTER/DELETE/GRANT/REVOKE refused for
every role at the code AND database level, no exceptions). Having this
policy layer independently agree is real defense-in-depth: two
independent layers reaching the same conclusion, not one layer relying
on the other.
"""

TABLE_TAGS = {
    "customers": {"tags": ["pii", "financial"], "sensitivity": "MEDIUM"},
    # credit_profile carries ONLY credit_bureau, not also financial -- an
    # earlier version tagged it both, which diluted provenance-novelty
    # scoring: sharing the generic "financial" tag with a user's dominant
    # history tag made genuinely novel credit-bureau access look far less
    # novel than it should. credit_bureau is already a more specific
    # subcategory of financial data; tagging it with the parent AND the
    # child actively worked against distinguishing them. Found via real
    # testing against seeded demo data, not guessed in advance.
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
    return TABLE_TAGS.get(table_name, {}).get("tags", [])


def get_table_sensitivity(table_name: str) -> str:
    return TABLE_TAGS.get(table_name, {}).get("sensitivity", "LOW")


def get_role_policy(role: str) -> dict:
    if role not in ROLE_POLICIES:
        raise ValueError(f"Unknown role '{role}' -- no policy defined.")
    return ROLE_POLICIES[role]

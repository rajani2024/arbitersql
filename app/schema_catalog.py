"""
Schema catalog — a structured data dictionary describing the business
database. This is the single source of truth the schema-retrieval layer
embeds and searches, and (in Week 2) the same source the Context Policy
Engine uses for sensitivity-tag enforcement.

Keeping this as a plain Python data structure (not hardcoded prompt text)
means it's the one place to update if the schema changes, and it's
reusable across multiple parts of the system -- a real "policy-as-data"
pattern, not a one-off.
"""

SCHEMA_CATALOG = [
    {
        "table": "customers",
        "description": (
            "One row per loan applicant/borrower. Contains demographic, "
            "employment, and address information collected at loan "
            "application time."
        ),
        "columns": [
            {"name": "customer_id", "type": "BIGINT", "description": "Primary key, unique customer identifier."},
            {"name": "emp_title", "type": "VARCHAR(200)", "description": "Borrower's self-reported job title."},
            {"name": "emp_length", "type": "VARCHAR(20)", "description": "Years employed, e.g. '10+ years'."},
            {"name": "home_ownership", "type": "VARCHAR(20)", "description": "MORTGAGE, RENT, OWN, or OTHER."},
            {"name": "annual_inc", "type": "DECIMAL(14,2)", "description": "Self-reported annual income.", "sensitive": True},
            {"name": "verification_status", "type": "VARCHAR(30)", "description": "Whether income was verified by the lender."},
            {"name": "addr_state", "type": "CHAR(2)", "description": "US state abbreviation."},
            {"name": "zip_code", "type": "VARCHAR(10)", "description": "Partial ZIP code.", "sensitive": True},
            {"name": "dti", "type": "DECIMAL(6,2)", "description": "Debt-to-income ratio."},
            {"name": "earliest_cr_line", "type": "DATE", "description": "Date of the borrower's earliest reported credit line."},
            {"name": "application_type", "type": "VARCHAR(20)", "description": "Individual or Joint App."},
        ],
    },
    {
        "table": "credit_profile",
        "description": (
            "One row per customer (1:1 with customers), containing credit "
            "bureau history and risk indicators. Considered highly "
            "sensitive financial data."
        ),
        "columns": [
            {"name": "customer_id", "type": "BIGINT", "description": "Primary key, foreign key to customers."},
            {"name": "fico_range_low", "type": "SMALLINT", "description": "Lower bound of the borrower's FICO credit score range.", "sensitive": True},
            {"name": "fico_range_high", "type": "SMALLINT", "description": "Upper bound of the borrower's FICO credit score range.", "sensitive": True},
            {"name": "delinq_2yrs", "type": "SMALLINT", "description": "Number of delinquencies in the past 2 years."},
            {"name": "open_acc", "type": "SMALLINT", "description": "Number of currently open credit lines."},
            {"name": "pub_rec", "type": "SMALLINT", "description": "Number of derogatory public records."},
            {"name": "revol_bal", "type": "DECIMAL(14,2)", "description": "Total revolving credit balance."},
            {"name": "revol_util", "type": "DECIMAL(6,2)", "description": "Revolving credit utilization rate (%)."},
            {"name": "total_acc", "type": "SMALLINT", "description": "Total number of credit lines ever opened."},
            {"name": "mort_acc", "type": "SMALLINT", "description": "Number of mortgage accounts."},
            {"name": "pub_rec_bankruptcies", "type": "SMALLINT", "description": "Number of public record bankruptcies."},
        ],
    },
    {
        "table": "loans",
        "description": (
            "One row per loan (1:1 with customers in this dataset). "
            "Contains loan terms, amount, status, and purpose."
        ),
        "columns": [
            {"name": "loan_id", "type": "BIGINT", "description": "Primary key, unique loan identifier."},
            {"name": "customer_id", "type": "BIGINT", "description": "Foreign key to customers."},
            {"name": "loan_amnt", "type": "DECIMAL(12,2)", "description": "Original loan amount."},
            {"name": "term", "type": "VARCHAR(10)", "description": "Loan term, e.g. '36 months' or '60 months'."},
            {"name": "int_rate", "type": "DECIMAL(5,2)", "description": "Interest rate (%)."},
            {"name": "installment", "type": "DECIMAL(10,2)", "description": "Fixed monthly payment amount."},
            {"name": "grade", "type": "CHAR(1)", "description": "Lender-assigned risk grade, A (safest) to G (riskiest)."},
            {"name": "sub_grade", "type": "VARCHAR(3)", "description": "Finer-grained risk grade, e.g. 'A1'-'G5'."},
            {"name": "issue_d", "type": "DATE", "description": "Date the loan was issued/funded."},
            {"name": "loan_status", "type": "VARCHAR(60)", "description": "Current status, e.g. 'Fully Paid', 'Charged Off', 'Current'.", "sensitive": True},
            {"name": "purpose", "type": "VARCHAR(50)", "description": "Stated purpose, e.g. 'debt_consolidation', 'credit_card'."},
            {"name": "title", "type": "VARCHAR(200)", "description": "Borrower-provided free-text loan title."},
        ],
    },
    {
        "table": "loan_payments",
        "description": (
            "One row per monthly installment payment made against a loan. "
            "Large table (millions of rows) -- generated payment history, "
            "not present in the original source data."
        ),
        "columns": [
            {"name": "payment_id", "type": "BIGINT", "description": "Primary key."},
            {"name": "loan_id", "type": "BIGINT", "description": "Foreign key to loans."},
            {"name": "payment_date", "type": "DATE", "description": "Date the payment was made."},
            {"name": "payment_amount", "type": "DECIMAL(10,2)", "description": "Total amount paid that month."},
            {"name": "principal_component", "type": "DECIMAL(10,2)", "description": "Portion of the payment applied to principal."},
            {"name": "interest_component", "type": "DECIMAL(10,2)", "description": "Portion of the payment applied to interest."},
            {"name": "late_flag", "type": "TINYINT(1)", "description": "1 if the payment was late, 0 otherwise."},
        ],
    },
    {
        "table": "bank_employees",
        "description": (
            "Internal staff directory. Used for role-based access control "
            "(RBAC) -- determines what data a given employee is permitted "
            "to query."
        ),
        "columns": [
            {"name": "employee_id", "type": "INT", "description": "Primary key."},
            {"name": "employee_name", "type": "VARCHAR(100)", "description": "Employee's full name."},
            {"name": "role", "type": "VARCHAR(30)", "description": "One of: teller, loan_officer, auditor, support_agent, admin."},
            {"name": "branch_state", "type": "CHAR(2)", "description": "US state of the employee's branch."},
            {"name": "email", "type": "VARCHAR(255)", "description": "Employee's unique email address."},
            {"name": "account_status", "type": "ENUM('active','disabled')", "description": "Whether this account is currently allowed to authenticate. 'disabled' accounts are blocked -- see Task 6's autonomous severe-action system."},
            {"name": "created_at", "type": "TIMESTAMP", "description": "When this employee record was created."},
        ],
    },
]


def render_table_document(table_entry: dict) -> str:
    """Turn one table's catalog entry into a text document for embedding."""
    lines = [
        f"Table: {table_entry['table']}",
        f"Description: {table_entry['description']}",
        "Columns:",
    ]
    for col in table_entry["columns"]:
        sensitivity = " [SENSITIVE]" if col.get("sensitive") else ""
        lines.append(f"  - {col['name']} ({col['type']}): {col['description']}{sensitivity}")
    return "\n".join(lines)


# Explicit foreign-key relationships, separate from the free-text column
# descriptions above (those are for the LLM to read; this is for the
# retriever to reason over programmatically). Used to expand a
# semantically-retrieved table set to include tables it would need to
# JOIN against -- relevance for joins is structural, not topical, so
# embedding similarity alone can't reliably capture it.
TABLE_RELATIONSHIPS = {
    "customers": ["credit_profile", "loans"],
    "credit_profile": ["customers"],
    "loans": ["customers", "loan_payments"],
    "loan_payments": ["loans"],
    "bank_employees": [],  # standalone -- no FK relationships to business tables
}


def expand_with_related_tables(table_names: list[str]) -> list[str]:
    """Given a set of table names, return them plus any table directly
    FK-linked to one of them (deduplicated, order-preserving)."""
    expanded = list(table_names)
    for name in table_names:
        for related in TABLE_RELATIONSHIPS.get(name, []):
            if related not in expanded:
                expanded.append(related)
    return expanded

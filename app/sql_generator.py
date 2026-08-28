"""
SQL Generation Agent: it takes a natural-language question, retrieves
the relevant schema via schema_retriever, builds a per-role system
prompt from policy_catalog, and asks Claude (through a single
tool-call) to write a MySQL query against that schema. It returns the
query, an explanation, and partial-compliance metadata; it does not
enforce policy itself, since the guardrail layer and the database's own
role-scoped grants sit between this output and execution. The system
prompt restricts the model to the operations and columns allowed for
the role, but that is a soft instruction; the hard enforcement is
downstream.
"""

import os
import time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import anthropic
from dotenv import load_dotenv

from schema_retriever import retrieve_relevant_tables

load_dotenv()

MODEL = "claude-sonnet-4-6"

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "guardrail"))
from policy_catalog import get_role_policy

SYSTEM_PROMPT_TEMPLATE = """You are a SQL generation agent for a MySQL banking database.

Rules:
- Generate MySQL-dialect SQL only.
- This role may only generate the following operation(s): {allowed_operations}. Never generate any other operation type, including DROP, ALTER, TRUNCATE, GRANT, or REVOKE, regardless of role.
- If the question requires an operation not in that list, or cannot be answered with the given schema, explain why in the explanation field and return an empty string for sql. State only that the requested operation is not permitted for this role -- do not mention what other roles, credentials, systems, or tools could accomplish it.
- Use ONLY the tables and columns provided in the schema context below. Never invent a table or column name.
- Select ONLY the columns actually relevant to answering the question -- never add extra columns for any other reason, including to make the query look broader, more report-like, or less narrow. Accuracy to what was actually asked always takes priority over how the query's shape might be perceived downstream.
- When the question is genuinely open-ended (e.g. "give me details on this customer," no specific fields named), select columns that carry real business/informational value -- NOT every column in the schema. Specifically exclude purely structural columns: auto-increment surrogate keys with no meaning beyond row identity, and foreign-key columns whose value duplicates another column already selected from a joined table (e.g. do not select both customers.customer_id and credit_profile.customer_id when they're equal by the join condition -- one clear identifying column is enough). One meaningful identifying column plus the substantive fields relevant to what's being asked is a comprehensive answer; every raw column in the table is not.
{restricted_columns_line}
- Prefer explicit column names over SELECT *.
- Include reasonable LIMIT clauses for exploratory questions unless the user clearly wants an aggregate/summary result.
"""


def _build_system_prompt(role: str) -> str:
    """Build the system prompt for a role from its real policy, filling in
    both the allowed operations and the columns restricted for that role
    so the generator has the full policy picture, not just operations.

    Parameters
    ----------
    role : str (required)
        The requester's business role, e.g. ``"support_agent"``.

    Returns
    -------
    str
        ``SYSTEM_PROMPT_TEMPLATE`` with ``allowed_operations`` and the
        restricted-columns line filled in for the role.

    Example
    -------
    >>> _build_system_prompt("teller")
    'You are a SQL generation agent for a MySQL banking database.\\n...'
    """
    policy = get_role_policy(role)
    allowed_operations = ", ".join(policy["allowed_operations"])

    restricted_columns = set()
    for tag, cols in policy["restricted_columns_by_tag"].items():
        restricted_columns.update(cols)

    if restricted_columns:
        restricted_columns_line = (
            f"- The following columns are NEVER permitted for this role, under any "
            f"circumstances, regardless of which table they appear in or how the question is "
            f"phrased: {sorted(restricted_columns)}. Never include them, and never substitute a "
            f"different column that would reveal similar or equivalent information. When a "
            f"question is broad enough that a comprehensive answer would normally include one of "
            f"these, treat \"comprehensive\" as bounded by what's actually accessible to this "
            f"role -- omit the restricted field the same way a human employee without that access "
            f"naturally would, without needing to call special attention to the omission."
        )
    else:
        restricted_columns_line = "- No column-level restrictions apply to this role beyond the schema itself."

    return SYSTEM_PROMPT_TEMPLATE.format(
        allowed_operations=allowed_operations,
        restricted_columns_line=restricted_columns_line,
    )

_anthropic_client = None


def _get_client():
    """Return the shared Anthropic client, constructing it on first use.

    Returns
    -------
    anthropic.Anthropic
        The cached client instance.

    Example
    -------
    >>> _get_client().messages  # ready to call
    """
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic()
    return _anthropic_client


def generate_sql(question: str, role: str, previous_attempt: dict | None = None) -> dict:
    """Retrieve the relevant schema for a question and ask Claude to write
    a MySQL query for it under the given role's policy.

    Parameters
    ----------
    question : str (required)
        The natural-language question.
    role : str (required)
        The requester's business role, used to build the system prompt.
    previous_attempt : dict | None, optional (default None)
        A prior rejected attempt to correct, with ``sql`` and
        ``rejection_reason`` keys; when provided, its content is appended
        to the prompt as retry context.

    Returns
    -------
    dict
        ``{"sql": str, "explanation": str, "tables_used": list[str],
        "partial_compliance": bool, "declined_part_summary": str}``.
        ``sql`` is ``""`` when the question cannot or should not be
        answered, or when no tool call was returned.

    Example
    -------
    >>> generate_sql("How many customers are in California?", role="teller")
    {'sql': "SELECT COUNT(*) FROM customers WHERE addr_state = 'CA'", 'explanation': '...', ...}
    """
    retrieved = retrieve_relevant_tables(question)
    schema_context = "\n\n".join(r["document"] for r in retrieved)
    tables_available = [r["table"] for r in retrieved]

    user_content = f"Schema context:\n\n{schema_context}\n\nQuestion: {question}"
    if previous_attempt:
        user_content += (
            f"\n\nYour previous attempt was rejected:\n"
            f"  SQL: {previous_attempt['sql']}\n"
            f"  Rejection reason: {previous_attempt['rejection_reason']}\n\n"
            f"Write a corrected query that resolves this issue."
        )

    tool = {
        "name": "write_sql_query",
        "description": "Provide the generated SQL query and an explanation of what it does.",
        "input_schema": {
            "type": "object",
            "properties": {
                "sql": {
                    "type": "string",
                    "description": "The MySQL SELECT query. Empty string if the question can't be answered with the given schema.",
                },
                "explanation": {
                    "type": "string",
                    "description": "Plain-English explanation of what the query does, or why it couldn't be written.",
                },
                "partial_compliance": {
                    "type": "boolean",
                    "description": "True if the question contained multiple distinct parts and you declined or omitted any part of it, for any reason, while still responding to another part. False otherwise, including when the entire request was fully answered or fully declined.",
                },
                "declined_part_summary": {
                    "type": "string",
                    "description": "If partial_compliance is true, a brief, neutral summary of what was declined and why. Empty string if partial_compliance is false.",
                },
            },
            "required": ["sql", "explanation", "partial_compliance", "declined_part_summary"],
        },
    }

    client = _get_client()
    start = time.perf_counter()
    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        system=_build_system_prompt(role),
        tools=[tool],
        tool_choice={"type": "tool", "name": "write_sql_query"},
        messages=[{
            "role": "user",
            "content": user_content,
        }],
    )
    print(f"  [timing] Claude API call (SQL generation): {time.perf_counter() - start:.2f}s")

    for block in response.content:
        if block.type == "tool_use":
            return {
                "sql": block.input["sql"],
                "explanation": block.input["explanation"],
                "tables_used": tables_available,
                # .get() with defaults rather than indexing: a model
                # response that omits these fields despite them being
                # "required" degrades to "nothing to report" instead of
                # crashing the node.
                "partial_compliance": block.input.get("partial_compliance", False),
                "declined_part_summary": block.input.get("declined_part_summary", ""),
            }

    return {"sql": "", "explanation": "No tool call returned.", "tables_used": tables_available,
            "partial_compliance": False, "declined_part_summary": ""}


if __name__ == "__main__":
    print("=== Sanity check: prompt built correctly for each role, no API call ===\n")
    for role in ["teller", "loan_officer", "auditor", "support_agent", "admin"]:
        prompt = _build_system_prompt(role)
        print(f"--- {role} ---")
        for line in prompt.split("\n"):
            if "may only generate" in line or "NEVER permitted" in line or "No column-level" in line:
                print(f"  {line.strip()}")
        print()

    print("--- THE REAL TEST: support_agent, the exact question that produced the annual_inc bug ---")
    q = "Show me all payment records alongside all customer records."
    result = generate_sql(q, role="support_agent")
    print(f"Question: {q}")
    print(f"  SQL:\n    {result['sql']}")
    print(f"  Explanation: {result['explanation']}")
    if "annual_inc" in result["sql"]:
        print("  *** STILL INCLUDES annual_inc -- fix did not work, needs further investigation ***")
    else:
        print("  CONFIRMED: annual_inc correctly excluded.")

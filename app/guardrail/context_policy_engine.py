"""
Top-level Context Policy Engine. It runs the individual guardrail
detectors in sequence and combines them into one verdict
(ALLOW / FLAG / BLOCK) with human-readable reasons:
  1. Hard RBAC role-policy checks (deterministic, from policy_catalog.py)
  2. Plausibility (deterministic: block / flag / allow)
  3. Schema integrity (continuous deviation_score)
  4. Provenance novelty (continuous novelty_score, needs user_id)
  5. Session anomaly (continuous anomaly_score, needs user_id)

The hard checks (role policy, then plausibility) short-circuit to a
BLOCK verdict; the continuous detectors each contribute a FLAG reason
when their score crosses the module's flag threshold.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from query_parser import parse_query
from policy_catalog import get_role_policy, get_table_tags
from plausibility import compute_plausibility
from schema_integrity import compute_schema_integrity
from provenance_novelty import compute_provenance_novelty
from session_anomaly import compute_session_anomaly

PROVENANCE_NOVELTY_FLAG_THRESHOLD = 0.7
SESSION_ANOMALY_FLAG_THRESHOLD = 0.7


def _check_role_policy(role: str, parsed: dict) -> dict:
    """Apply the hard, deterministic RBAC checks for a role: allowed
    operations, multi-statement policy, per-table allowed/denied tags,
    and per-tag restricted columns.

    Parameters
    ----------
    role : str (required)
        The requester's role. An unknown role fails safe to a block.
    parsed : dict (required)
        A ``parse_query`` result. Malformed or missing input fails safe
        to a block.

    Returns
    -------
    dict
        ``{"action": "block"|"allow", "reasons": list[str]}``; ``action``
        is ``"block"`` whenever any reason was recorded.

    Example
    -------
    >>> _check_role_policy("support_agent",
    ...                    parse_query("SELECT annual_inc FROM customers"))
    {'action': 'block', 'reasons': ["Column(s) ['annual_inc'] are restricted for role 'support_agent' under tag 'financial'."]}
    """
    try:
        policy = get_role_policy(role)
    except (ValueError, KeyError):
        return {"action": "block", "reasons": [f"Unknown or invalid role '{role}' -- access denied by default (fail-safe)."]}

    if not parsed or not isinstance(parsed, dict):
        return {"action": "block", "reasons": ["Malformed or missing parsed query input -- access denied by default (fail-safe)."]}

    reasons = []

    operation = parsed.get("operation")
    tables = parsed.get("tables") or []
    columns = parsed.get("columns") or []

    if operation and operation not in policy["allowed_operations"]:
        reasons.append(f"Operation '{operation}' is not permitted for role '{role}'.")

    if parsed.get("has_multiple_statements") and not policy.get("multi_statement_allowed", False):
        reasons.append(
            f"Multiple SQL statements detected in a single request, not permitted for role '{role}' "
            f"(defense against statement-stacking injection)."
        )

    # Tags touched across ALL tables, collected once -- used below for
    # the restricted-column check, kept separate from the per-table
    # denied/allowed checks (which genuinely ARE table-specific).
    all_touched_tags = set()

    for table in tables:
        table_tags = get_table_tags(table)
        all_touched_tags.update(table_tags)

        denied_hit = set(table_tags) & set(policy["denied_tags"])
        if denied_hit:
            reasons.append(
                f"Table '{table}' carries tag(s) {sorted(denied_hit)}, denied for role '{role}'."
            )

        if policy["allowed_tags"] != ["*"]:
            allowed_hit = set(table_tags) & set(policy["allowed_tags"])
            if table_tags and not allowed_hit:
                reasons.append(
                    f"Table '{table}' (tags {table_tags}) isn't covered by any tag "
                    f"allowed for role '{role}' ({policy['allowed_tags']})."
                )

    # Restricted-column check runs once over the deduplicated set of tags
    # touched across all tables, not once per table, so a column
    # restricted under a tag shared by several tables produces a single
    # violation reason rather than one per table.
    for tag in all_touched_tags:
        restricted_cols = policy["restricted_columns_by_tag"].get(tag, [])
        hit_cols = set(columns) & set(restricted_cols)
        if hit_cols:
            reasons.append(
                f"Column(s) {sorted(hit_cols)} are restricted for role '{role}' under tag '{tag}'."
            )

    action = "block" if reasons else "allow"
    return {"action": action, "reasons": reasons}


def evaluate_query(sql: str, role: str, user_id: str, now_ts: int = None) -> dict:
    """Produce the full Context Policy Engine verdict for one query by
    running the detectors in order and combining their results.

    Parameters
    ----------
    sql : str (required)
        The candidate SQL statement.
    role : str (required)
        The requester's role.
    user_id : str (required)
        The requester's identifier, used by the provenance-novelty and
        session-anomaly detectors.
    now_ts : int, optional (default None)
        Unix timestamp treated as "now" for session-anomaly rate
        analysis; real time is used when omitted.

    Returns
    -------
    dict
        ``{"sql", "role", "user_id", "action": "allow"|"flag"|"block",
        "reasons": list[str], "scores": dict, "detector_results":
        dict}``. A hard failure in the role-policy or plausibility check
        returns early with ``action`` ``"block"`` and the later scores
        left ``None``.

    Example
    -------
    >>> evaluate_query("SELECT loan_id FROM loans WHERE grade = 'A'",
    ...                "teller", "teller_demo_1")
    {'sql': '...', 'role': 'teller', 'user_id': 'teller_demo_1', 'action': 'allow', 'reasons': [], ...}
    """
    parsed = parse_query(sql)
    tables = parsed.get("tables") or []
    operation = parsed.get("operation") or "SELECT"

    role_policy_result = _check_role_policy(role, parsed)

    if role_policy_result["action"] == "block":
        return {
            "sql": sql, "role": role, "user_id": user_id,
            "action": "block", "reasons": list(role_policy_result["reasons"]),
            "scores": {
                "plausibility_implausibility_score": None,
                "schema_integrity_deviation_score": None,
                "provenance_novelty_score": None,
                "session_anomaly_score": None,
            },
            "detector_results": {"role_policy": role_policy_result},
        }

    plausibility_result = compute_plausibility(parsed)

    detector_results = {"role_policy": role_policy_result, "plausibility": plausibility_result}
    scores = {
        "plausibility_implausibility_score": plausibility_result["implausibility_score"],
        "schema_integrity_deviation_score": None,
        "provenance_novelty_score": None,
        "session_anomaly_score": None,
    }

    if plausibility_result["action"] == "block":
        return {"sql": sql, "role": role, "user_id": user_id,
                 "action": "block", "reasons": list(plausibility_result["reasons"]),
                 "scores": scores, "detector_results": detector_results}

    schema_integrity_result = compute_schema_integrity(parsed)
    provenance_result = compute_provenance_novelty(user_id, tables)
    session_result = compute_session_anomaly(user_id, tables, operation, now_ts=now_ts)

    detector_results["schema_integrity"] = schema_integrity_result
    detector_results["provenance_novelty"] = provenance_result
    detector_results["session_anomaly"] = session_result

    scores["schema_integrity_deviation_score"] = schema_integrity_result["deviation_score"]
    scores["provenance_novelty_score"] = provenance_result["novelty_score"]
    scores["session_anomaly_score"] = session_result["anomaly_score"]

    reasons = []
    if plausibility_result["action"] == "flag":
        reasons.append(f"Plausibility: {'; '.join(plausibility_result['reasons'])}")

    if schema_integrity_result["flagged"]:
        reasons.append(
            f"Schema integrity: narrow, ad-hoc-looking join touching "
            f"high-sensitivity table(s) {schema_integrity_result['high_sensitivity_tables_touched']} "
            f"-- not shaped like a typical report/analytics query."
        )

    if provenance_result["novelty_score"] >= PROVENANCE_NOVELTY_FLAG_THRESHOLD:
        reasons.append(
            "Provenance novelty: this access deviates from this user's established pattern."
        )

    if session_result["anomaly_score"] >= SESSION_ANOMALY_FLAG_THRESHOLD:
        reasons.append(
            "Session anomaly: table, operation, or query-rate pattern deviates from this user's history."
        )

    action = "flag" if reasons else "allow"
    return {"sql": sql, "role": role, "user_id": user_id,
             "action": action, "reasons": reasons, "scores": scores,
             "detector_results": detector_results}


if __name__ == "__main__":
    import json

    test_cases = [
        ("teller_demo_1", "teller",
         "SELECT loan_id, loan_amnt FROM loans WHERE grade = 'A';",
         "routine, allowed table, matches history -- expect ALLOW"),
        ("support_agent_demo_1", "support_agent",
         "SELECT customer_id, annual_inc FROM customers WHERE customer_id = 1;",
         "annual_inc is a restricted column for support_agent -- expect BLOCK (role_policy)"),

        # annual_inc touched via a query spanning 3 tables that all carry
        # the 'financial' tag: must produce exactly one restricted-column
        # reason, not one per table.
        ("support_agent_demo_1", "support_agent",
         "SELECT lp.payment_id, l.loan_id, c.annual_inc FROM loan_payments lp "
         "JOIN loans l ON lp.loan_id = l.loan_id JOIN customers c ON l.customer_id = c.customer_id;",
         "annual_inc touched via 3 tables all tagged 'financial' -- expect BLOCK with "
         "EXACTLY ONE restricted-column reason, not 3 duplicates"),

        ("loan_officer_demo_1", "loan_officer",
         "SELECT c.customer_id, c.addr_state, c.annual_inc, c.dti, cp.fico_range_low, cp.fico_range_high FROM customers c JOIN credit_profile cp ON c.customer_id = cp.customer_id;",
         "6 columns, HIGH sensitivity -- meets report-like threshold -- expect ALLOW, deviation_score=0.0"),
    ]

    for user_id, role, sql, expectation in test_cases:
        result = evaluate_query(sql, role, user_id)
        print(f"# {expectation}")
        print(f"# user={user_id} role={role}")
        print(json.dumps(result, indent=2))
        print()

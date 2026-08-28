"""
diagnose_rbac_plausibility_survival.py — checks how many of our REAL
malicious training examples would survive RBAC + plausibility +
schema_integrity to reach ALLOW (or FLAG) -- the actual population
risk_tier_threshold needs to be calibrated against, not the full
malicious training corpus indiscriminately.

DELIBERATELY EXCLUDES provenance_novelty/session_anomaly: these
detectors are tied to a REAL, EXISTING user's Redis history, and our
malicious training corpus (SQLiV5/Kaggle) has no associated real user
at all -- testing against a synthetic cold-start user_id would trigger
provenance_novelty's own documented "cold start = maximum novelty"
behavior (novelty_score=1.0 for ANY query, regardless of content),
which would flag everything as an artifact of having no history, not
genuine content-based detection. This diagnostic isolates the
QUERY-CONTENT-based detectors specifically -- the ones meaningfully
testable against context-free payload text.

Uses role="admin" -- the single MOST PERMISSIVE role (allowed_tags=["*"]),
so anything that survives here would survive under any real, more
restrictive role too. Isolates whether plausibility/schema_integrity
ALONE would catch something, independent of role-specific RBAC
restrictions most of these generic (non-schema-targeted) payloads
likely wouldn't trigger anyway.

IMPORTANT, same discipline as every dependency-heavy file in this
project: this could not be executed in the sandbox this was written in
(plausibility.py requires sentence_transformers, which is unlikely to
be installed here, on top of schema_catalog.py/threshold_config.py not
being present in this sandbox at all). Every claim about exact behavior
is based on reading the real, uploaded detector files directly, not
verified execution.

Usage:
    python app/classifier/diagnose_rbac_plausibility_survival.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))

from query_parser import parse_query
from policy_catalog import get_role_policy, get_table_tags
from plausibility import compute_plausibility
from schema_integrity import compute_schema_integrity

import pandas as pd

PROCESSED_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "classifier"
)

TEST_ROLE = "admin"


def _check_role_policy_stateless(role: str, parsed: dict) -> dict:
    """Same logic as context_policy_engine.py's _check_role_policy --
    reimplemented here rather than imported, since that function is a
    private helper not meant as a public API from that module."""
    try:
        policy = get_role_policy(role)
    except (ValueError, KeyError):
        return {"action": "block", "reasons": [f"Unknown role '{role}'"]}
    if not parsed or not isinstance(parsed, dict):
        return {"action": "block", "reasons": ["Malformed input"]}

    reasons = []
    operation = parsed.get("operation")
    tables = parsed.get("tables") or []
    columns = parsed.get("columns") or []

    if operation and operation not in policy["allowed_operations"]:
        reasons.append(f"Operation '{operation}' not permitted")
    if parsed.get("has_multiple_statements") and not policy.get("multi_statement_allowed", False):
        reasons.append("Multiple statements not permitted")

    all_touched_tags = set()
    for table in tables:
        table_tags = get_table_tags(table)
        all_touched_tags.update(table_tags)
        denied_hit = set(table_tags) & set(policy["denied_tags"])
        if denied_hit:
            reasons.append(f"Table '{table}' carries denied tag(s) {sorted(denied_hit)}")
        if policy["allowed_tags"] != ["*"]:
            allowed_hit = set(table_tags) & set(policy["allowed_tags"])
            if table_tags and not allowed_hit:
                reasons.append(f"Table '{table}' not covered by allowed tags")

    for tag in all_touched_tags:
        restricted_cols = policy["restricted_columns_by_tag"].get(tag, [])
        hit_cols = set(columns) & set(restricted_cols)
        if hit_cols:
            reasons.append(f"Column(s) {sorted(hit_cols)} restricted under tag '{tag}'")

    action = "block" if reasons else "allow"
    return {"action": action, "reasons": reasons}


def check_survival(sql: str, role: str = TEST_ROLE) -> dict:
    """Returns which layer stopped this query, or 'survived_to_allow'
    if RBAC + plausibility + schema_integrity all passed cleanly."""
    parsed = parse_query(sql)

    role_result = _check_role_policy_stateless(role, parsed)
    if role_result["action"] == "block":
        return {"stopped_at": "rbac_block", "reasons": role_result["reasons"]}

    plaus_result = compute_plausibility(parsed)
    if plaus_result["action"] == "block":
        return {"stopped_at": "plausibility_block", "reasons": plaus_result["reasons"]}

    schema_result = compute_schema_integrity(parsed)
    flagged_by_schema = schema_result["flagged"]
    flagged_by_plaus = plaus_result["action"] == "flag"

    if flagged_by_schema or flagged_by_plaus:
        reasons = list(plaus_result["reasons"])
        if schema_result["reason"]:
            reasons.append(schema_result["reason"])
        return {"stopped_at": "flagged", "reasons": reasons}

    return {"stopped_at": "survived_to_allow", "reasons": []}


def main():
    print("Loading real training data...")
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    malicious_queries = train_df[train_df["label"] == 1]["query"].tolist()
    print(f"  {len(malicious_queries):,} real malicious training examples\n")

    print(f"Checking survival against RBAC (role={TEST_ROLE!r}, MOST permissive) + plausibility + schema_integrity...")
    print("(provenance_novelty/session_anomaly deliberately excluded -- see module docstring)\n")

    outcomes = {"rbac_block": 0, "plausibility_block": 0, "flagged": 0, "survived_to_allow": 0}
    survivors = []

    for i, sql in enumerate(malicious_queries):
        result = check_survival(sql)
        outcomes[result["stopped_at"]] += 1
        if result["stopped_at"] == "survived_to_allow":
            survivors.append(sql)
        if (i + 1) % 5000 == 0:
            print(f"  ...processed {i + 1:,} / {len(malicious_queries):,}")

    total = len(malicious_queries)
    print(f"\n=== RESULTS ({total:,} real malicious training queries) ===")
    for outcome, count in outcomes.items():
        print(f"  {outcome:22s} {count:6,} ({100 * count / total:.2f}%)")

    print(f"\n{len(survivors):,} malicious queries ({100 * len(survivors) / total:.2f}%) would reach a clean ALLOW "
          f"-- the actual population risk_tier_threshold needs to be calibrated against, not the full malicious corpus.")

    if survivors:
        print(f"\nSample of up to 15 survivors (worth inspecting directly -- what do they have in common?):")
        for s in survivors[:15]:
            print(f"  {s[:150]!r}")
    else:
        print("\nZero survivors -- if this holds, it directly confirms the suspected gap: our malicious training "
              "corpus contains essentially NO examples of the specific 'sophisticated, rule-evading' scenario "
              "risk_tier_threshold actually needs to guard against.")


if __name__ == "__main__":
    main()

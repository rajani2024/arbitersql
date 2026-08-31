"""
Unit tests for app/guardrail/plausibility.py -- scoped deliberately to
what's genuinely testable with ZERO external dependencies.

IMPORTANT SCOPE NOTE: near-miss/foreign table-and-column detection
requires a real, loaded sentence-transformers embedding model -- that
is an integration-level concern (a real ML model dependency), not a
true unit test, and is NOT covered here. What IS covered: the disjoint-
join detection (_find_disconnected_groups, pure graph traversal, no
embedding needed) and compute_plausibility's fully-clean-query path
(which the module's own code never routes through the embedding model
at all, per its own "PERFORMANCE NOTE" docstring).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app" / "guardrail"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app"))

from plausibility import _find_disconnected_groups, compute_plausibility


# [UT_PL-01]
def test_single_table_has_no_disconnection_to_check():
    print(f"  [UT_PL-01]")
    assert _find_disconnected_groups(["loans"]) == []


# [UT_PL-02]
def test_connected_tables_via_real_fk_no_disconnection():
    print(f"  [UT_PL-02]")
    # customers <-> loans is a real, direct FK per schema_catalog.py
    assert _find_disconnected_groups(["customers", "loans"]) == []


# [UT_PL-03]
def test_disconnected_tables_flagged():
    print(f"  [UT_PL-03]")
    # bank_employees has NO real FK relationship to customers
    result = _find_disconnected_groups(["bank_employees", "customers"])
    assert len(result) == 1


# [UT_PL-04]
def test_indirect_path_without_bridge_table_referenced_is_flagged():
    print(f"  [UT_PL-04]")
    # loan_payments and customers connect only via loans as a bridge --
    # if loans is NOT itself among the referenced tables, this is
    # correctly flagged as disconnected. Matches real, observed
    # behavior from this project's own testing (Query 2/3): a query
    # joining loan_payments directly to credit_profile, without loans
    # explicitly in the join, was flagged the same way in a real run.
    result = _find_disconnected_groups(["loan_payments", "customers"])
    assert len(result) == 1


# [UT_PL-05]
def test_bridge_table_explicitly_included_resolves_the_path():
    print(f"  [UT_PL-05]")
    # With loans explicitly included alongside both endpoints, the full
    # chain is genuinely connected -- no disconnection.
    assert _find_disconnected_groups(["loan_payments", "loans", "customers"]) == []


# [UT_PL-06]
def test_clean_query_no_unknowns_allows_without_touching_embedding_model():
    print(f"  [UT_PL-06]")
    # A fully clean, known query -- exercises compute_plausibility's
    # OWN logic without ever reaching the embedding-model code path.
    parsed = {"tables": ["customers", "loans"], "columns": ["customer_id", "loan_amnt"]}
    result = compute_plausibility(parsed)
    print(f"  Real result: {result}")
    assert result["action"] == "allow"
    assert result["implausibility_score"] == 0.0


# [UT_PL-07]
def test_malformed_input_treated_as_nothing_to_evaluate():
    print(f"  [UT_PL-07]")
    result = compute_plausibility(None)
    print(f"  Real result: {result}")
    assert result["action"] == "allow"
    assert result["reasons"] == []

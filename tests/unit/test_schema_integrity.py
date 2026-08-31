"""
Unit tests for app/guardrail/schema_integrity.py's pure logic
(compute_schema_integrity) -- no query_parser dependency; parsed dicts
are constructed directly here to isolate this module's own logic from
query_parser's, matching the shape query_parser would produce for each
real SQL example from the module's own __main__ block.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app" / "guardrail"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app"))

from schema_integrity import compute_schema_integrity


# [UT-SI-01]
def test_narrow_join_touching_high_sensitivity_table_flags():
    print(f"  [UT-SI-01]")
    # "SELECT c.customer_id, cp.fico_range_low FROM customers c JOIN credit_profile cp ..."
    parsed = {"tables": ["customers", "credit_profile"], "columns": ["customer_id", "fico_range_low"],
              "has_group_by": False, "has_aggregate": False}
    result = compute_schema_integrity(parsed)
    print(f"  Real result: {result}")
    assert result["flagged"] is True
    assert "credit_profile" in result["high_sensitivity_tables_touched"]


# [UT-SI-02]
def test_wide_report_shaped_query_does_not_flag():
    print(f"  [UT-SI-02]")
    # Same tables, but 7 columns -- report-shaped, should NOT flag despite touching credit_profile.
    parsed = {"tables": ["customers", "credit_profile"],
              "columns": ["customer_id", "addr_state", "annual_inc", "dti", "fico_range_low", "fico_range_high", "revol_util"],
              "has_group_by": False, "has_aggregate": False}
    result = compute_schema_integrity(parsed)
    print(f"  Real result: {result}")
    assert result["flagged"] is False
    assert result["is_report_like"] is True


# [UT-SI-03]
def test_single_non_sensitive_table_does_not_flag():
    print(f"  [UT-SI-03]")
    parsed = {"tables": ["bank_employees"], "columns": ["role"], "has_group_by": True, "has_aggregate": True}
    result = compute_schema_integrity(parsed)
    print(f"  Real result: {result}")
    assert result["flagged"] is False


# [UT-SI-04]
def test_group_by_alone_is_sufficient_despite_few_columns():
    print(f"  [UT-SI-04]")
    parsed = {"tables": ["customers", "credit_profile"], "columns": ["addr_state", "fico_range_low"],
              "has_group_by": True, "has_aggregate": True}
    result = compute_schema_integrity(parsed)
    print(f"  Real result: {result}")
    assert result["flagged"] is False
    assert result["is_report_like"] is True


# [UT-SI-05]
def test_gap_case_narrow_3table_chain_still_flags():
    print(f"  [UT-SI-05]")
    # The specific case this module's own docstring documents as the
    # real gap fixed: 3 tables is NOT sufficient alone if the query is
    # still narrow (few columns, no aggregation).
    parsed = {"tables": ["customers", "credit_profile", "loans"], "columns": ["customer_id", "fico_range_low"],
              "has_group_by": False, "has_aggregate": False}
    result = compute_schema_integrity(parsed)
    print(f"  Real result: {result}")
    assert result["flagged"] is True
    assert result["is_report_like"] is False


# [UT-SI-06]
def test_malformed_input_treated_as_nothing_to_evaluate():
    print(f"  [UT-SI-06]")
    result = compute_schema_integrity(None)
    print(f"  Real result: {result}")
    assert result["flagged"] is False
    assert result["reason"] is None

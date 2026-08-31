"""
Unit tests for app/cost_estimator.py's pure logic (compute_cost_verdict)
-- no DB connection, no EXPLAIN call needed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app"))

from cost_estimator import compute_cost_verdict, CATASTROPHIC_COST_THRESHOLD


# [UT-CE-01]
def test_real_catastrophic_case_from_calibration_data():
    print(f"  [UT-CE-01]")
    # Matches the real, confirmed calibration finding: an unconditioned
    # cross-join measured 2.1 trillion.
    result = compute_cost_verdict({"error": None, "query_cost": 2_101_954_777_741})
    print(f"  Real result: {result}")
    assert result["action"] == "catastrophic"


# [UT-CE-02]
def test_real_legitimate_case_from_query_17():
    print(f"  [UT-CE-02]")
    # Matches Query 17's real, confirmed result -- a legitimate 3-table
    # join, correctly allowed.
    result = compute_cost_verdict({"error": None, "query_cost": 21_513_209.97})
    print(f"  Real result: {result}")
    assert result["action"] == "allow"


# [UT-CE-03]
def test_exact_boundary_is_inclusive():
    print(f"  [UT-CE-03]")
    result = compute_cost_verdict({"error": None, "query_cost": CATASTROPHIC_COST_THRESHOLD})
    print(f"  Real result: {result}")
    assert result["action"] == "catastrophic"


# [UT-CE-04]
def test_just_under_boundary_is_allowed():
    print(f"  [UT-CE-04]")
    result = compute_cost_verdict({"error": None, "query_cost": CATASTROPHIC_COST_THRESHOLD - 1})
    print(f"  Real result: {result}")
    assert result["action"] == "allow"


# [UT-CE-05]
def test_explain_failure_fails_safe_to_allow():
    print(f"  [UT-CE-05]")
    result = compute_cost_verdict({"error": "connection timeout", "query_cost": None})
    print(f"  Real result: {result}")
    assert result["action"] == "allow"
    assert "connection timeout" in result["reason"]

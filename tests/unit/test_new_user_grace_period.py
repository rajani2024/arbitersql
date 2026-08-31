"""
Unit tests for app/guardrail/new_user_grace_period.py's pure logic
(compute_grace_period_status) -- no DB, no external dependencies.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app" / "guardrail"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app"))

from new_user_grace_period import compute_grace_period_status

NOW = 1_000_000_000
HOUR = 3600


# [UT-GP-01]
def test_brand_new_account_within_grace_period():
    print(f"  [UT-GP-01]")
    result = compute_grace_period_status(NOW - 1 * HOUR, NOW)
    print(f"  Real result: {result}")
    assert result["within_grace_period"] is True
    assert result["reason"] == "new_account"


# [UT-GP-02]
def test_exactly_at_boundary_is_inclusive():
    print(f"  [UT-GP-02]")
    result = compute_grace_period_status(NOW - 24 * HOUR, NOW)
    print(f"  Real result: {result}")
    assert result["within_grace_period"] is True


# [UT-GP-03]
def test_just_past_boundary_is_excluded():
    print(f"  [UT-GP-03]")
    result = compute_grace_period_status(NOW - int(24.01 * HOUR), NOW)
    print(f"  Real result: {result}")
    assert result["within_grace_period"] is False
    assert result["reason"] == "established_account"


# [UT-GP-04]
def test_long_established_account_not_in_grace_period():
    print(f"  [UT-GP-04]")
    result = compute_grace_period_status(NOW - 365 * 24 * HOUR, NOW)
    print(f"  Real result: {result}")
    assert result["within_grace_period"] is False


# [UT-GP-05]
def test_unresolvable_user_defaults_to_not_lenient():
    print(f"  [UT-GP-05]")
    result = compute_grace_period_status(None, NOW)
    print(f"  Real result: {result}")
    assert result["within_grace_period"] is False
    assert result["reason"] == "user_not_found"
    assert result["account_age_hours"] is None


# [UT-GP-06]
def test_custom_grace_period_override():
    print(f"  [UT-GP-06]")
    result = compute_grace_period_status(NOW - 30 * HOUR, NOW, grace_period_hours=48)
    print(f"  Real result: {result}")
    assert result["within_grace_period"] is True

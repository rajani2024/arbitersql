"""
Unit tests for app/guardrail/provenance_novelty.py's pure logic
(compute_provenance_novelty_from_vectors) -- no Redis, no external
dependencies.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app" / "guardrail"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app"))

from provenance_novelty import compute_provenance_novelty_from_vectors


# [UT-PN-01]
def test_cold_start_no_grace_check_defaults_cautious():
    print(f"  [UT-PN-01]")
    result = compute_provenance_novelty_from_vectors({"financial": 2}, {}, None)
    print(f"  Real result: {result}")
    assert result["novelty_score"] == 1.0
    assert result["cold_start"] is True


# [UT-PN-02]
def test_cold_start_within_grace_period_is_lenient():
    print(f"  [UT-PN-02]")
    grace = {"within_grace_period": True, "reason": "new_account", "account_age_hours": 2.0, "grace_period_hours": 24}
    result = compute_provenance_novelty_from_vectors({"financial": 2}, {}, grace)
    print(f"  Real result: {result}")
    assert result["novelty_score"] == 0.0
    assert result["grace_period_applied"] is True


# [UT-PN-03]
def test_cold_start_past_grace_period_stays_cautious():
    print(f"  [UT-PN-03]")
    grace = {"within_grace_period": False, "reason": "established_account", "account_age_hours": 500.0, "grace_period_hours": 24}
    result = compute_provenance_novelty_from_vectors({"financial": 2}, {}, grace)
    print(f"  Real result: {result}")
    assert result["novelty_score"] == 1.0


# [UT-PN-04]
def test_identical_pattern_to_history_zero_novelty():
    print(f"  [UT-PN-04]")
    result = compute_provenance_novelty_from_vectors({"financial": 2, "pii": 1}, {"financial": 4, "pii": 2})
    print(f"  Real result: {result}")
    assert result["novelty_score"] == 0.0
    assert result["cold_start"] is False


# [UT-PN-05]
def test_mild_shift_produces_partial_novelty():
    print(f"  [UT-PN-05]")
    result = compute_provenance_novelty_from_vectors({"financial": 1, "credit_bureau": 3}, {"financial": 10, "pii": 5})
    print(f"  Real result: {result}")
    assert 0.0 < result["novelty_score"] < 1.0


# [UT-PN-06]
def test_total_departure_no_overlap_maximum_novelty():
    print(f"  [UT-PN-06]")
    result = compute_provenance_novelty_from_vectors({"hr": 5}, {"financial": 10, "pii": 5})
    print(f"  Real result: {result}")
    assert result["novelty_score"] == 1.0

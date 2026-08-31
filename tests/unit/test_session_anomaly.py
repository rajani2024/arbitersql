"""
Unit tests for app/guardrail/session_anomaly.py's pure logic
(compute_session_anomaly_from_window) -- no Redis, no external
dependencies.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app" / "guardrail"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app"))

from session_anomaly import compute_session_anomaly_from_window

NOW = 1_000_000_000


# [UT-SA-01]
def test_cold_start_no_grace_check_defaults_cautious():
    print(f"  [UT-SA-01]")
    result = compute_session_anomaly_from_window([], ["loans"], "SELECT", NOW, None)
    print(f"  Real result: {result}")
    assert result["anomaly_score"] == 1.0
    assert result["cold_start"] is True


# [UT-SA-02]
def test_cold_start_within_grace_period_is_lenient():
    print(f"  [UT-SA-02]")
    grace = {"within_grace_period": True, "reason": "new_account"}
    result = compute_session_anomaly_from_window([], ["loans"], "SELECT", NOW, grace)
    print(f"  Real result: {result}")
    assert result["anomaly_score"] == 0.0
    assert result["grace_period_applied"] is True


# [UT-SA-03]
def test_cold_start_past_grace_period_stays_cautious():
    print(f"  [UT-SA-03]")
    grace = {"within_grace_period": False, "reason": "established_account"}
    result = compute_session_anomaly_from_window([], ["loans"], "SELECT", NOW, grace)
    print(f"  Real result: {result}")
    assert result["anomaly_score"] == 1.0
    assert result["grace_period_applied"] is False


# [UT-SA-04]
def test_normal_matching_pattern_low_anomaly():
    print(f"  [UT-SA-04]")
    window = [{"ts": NOW - 3600 * h, "tables": ["loans"], "ops": ["SELECT"]} for h in range(1, 20)]
    result = compute_session_anomaly_from_window(window, ["loans"], "SELECT", NOW)
    print(f"  Real result: {result}")
    assert result["table_novelty"] == 0.0
    assert result["operation_novelty"] == 0.0
    assert result["cold_start"] is False


# [UT-SA-05]
def test_novel_table_flagged():
    print(f"  [UT-SA-05]")
    window = [{"ts": NOW - 3600 * h, "tables": ["loans"], "ops": ["SELECT"]} for h in range(1, 20)]
    result = compute_session_anomaly_from_window(window, ["credit_profile"], "SELECT", NOW)
    print(f"  Real result: {result}")
    assert result["table_novelty"] == 1.0
    assert result["anomaly_score"] == 1.0


# [UT-SA-06]
def test_novel_operation_flagged():
    print(f"  [UT-SA-06]")
    window = [{"ts": NOW - 3600 * h, "tables": ["loans"], "ops": ["SELECT"]} for h in range(1, 20)]
    result = compute_session_anomaly_from_window(window, ["loans"], "UPDATE", NOW)
    print(f"  Real result: {result}")
    assert result["operation_novelty"] == 1.0


# [UT-SA-07]
def test_rate_spike_detected():
    print(f"  [UT-SA-07]")
    window = ([{"ts": NOW - 3600 * h, "tables": ["loans"], "ops": ["SELECT"]} for h in range(2, 40)]
              + [{"ts": NOW - 60 * m, "tables": ["loans"], "ops": ["SELECT"]} for m in range(1, 21)])
    result = compute_session_anomaly_from_window(window, ["loans"], "SELECT", NOW)
    print(f"  Real result: {result}")
    assert result["rate_anomaly_score"] > 0.0
    assert result["recent_query_count"] == 20

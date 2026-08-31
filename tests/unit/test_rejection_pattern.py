"""
Unit tests for app/guardrail/rejection_pattern.py's pure logic
(compute_rejection_pattern_from_window) -- no Redis, no external
dependencies. Converted from the module's own real, existing
__main__ test cases into pytest, preserving the exact same inputs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app" / "guardrail"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "app"))

from rejection_pattern import compute_rejection_pattern_from_window, KNOWN_REASON_CATEGORIES

NOW = 1_000_000_000


# [UT-RP-01]
def test_cold_start_no_prior_rejections():
    print(f"  [UT-RP-01]")
    result = compute_rejection_pattern_from_window([], NOW)
    print(f"  Real result: {result}")
    assert result["cold_start"] is True
    assert result["rejection_rate_score"] == 0.0
    assert result["diversity_score"] == 0.0


# [UT-RP-02]
def test_single_first_ever_rejection_no_false_rate_spike():
    print(f"  [UT-RP-02]")
    window = [{"ts": NOW, "reason_category": "rbac_block", "detail": "test"}]
    result = compute_rejection_pattern_from_window(window, NOW)
    print(f"  Real result: {result}")
    assert result["rejection_rate_score"] == 0.0
    assert result["cold_start"] is False


# [UT-RP-03]
def test_confusion_shaped_low_diversity():
    print(f"  [UT-RP-03]")
    window = [{"ts": NOW - i * 60, "reason_category": "rbac_block", "detail": f"attempt {i}"} for i in range(5)]
    result = compute_rejection_pattern_from_window(window, NOW)
    print(f"  Real result: {result}")
    assert result["distinct_categories"] == ["rbac_block"]
    expected_diversity = round(1 / len(KNOWN_REASON_CATEGORIES), 3)
    assert result["diversity_score"] == expected_diversity
    assert result["recent_rejection_count"] == 5


# [UT-RP-04]
def test_probing_shaped_high_diversity():
    print(f"  [UT-RP-04]")
    window = [
        {"ts": NOW - i * 60, "reason_category": cat, "detail": f"attempt {i}"}
        for i, cat in enumerate(KNOWN_REASON_CATEGORIES)
    ]
    result = compute_rejection_pattern_from_window(window, NOW)
    print(f"  Real result: {result}")
    assert len(result["distinct_categories"]) == len(KNOWN_REASON_CATEGORIES)
    assert result["diversity_score"] == 1.0


# [UT-RP-05]
def test_stale_rejections_outside_window_not_counted_as_recent():
    print(f"  [UT-RP-05]")
    window = [{"ts": NOW - 7200, "reason_category": "rbac_block", "detail": f"old {i}"} for i in range(10)]
    result = compute_rejection_pattern_from_window(window, NOW)
    print(f"  Real result: {result}")
    assert result["recent_rejection_count"] == 0
    assert len(result["window"]) == 10  # still present in full history, just not "recent"

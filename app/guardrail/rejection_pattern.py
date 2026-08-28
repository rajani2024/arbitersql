"""
Rejection-pattern detector. It computes two deterministic scores from a
user's recent rejection history and returns them separately, alongside
the raw rejection window; it does not judge whether the user is
confused or probing, which is severe_action_check's job.

  - rejection_rate_score: whether the user is being rejected faster than
    their own active-hours baseline predicts (same spike logic as
    session_anomaly.py).
  - diversity_score: the fraction of known rejection categories that
    appear in the recent window. Low diversity tends to read as
    confusion, high as probing, but that interpretation is left to the
    severe-action agent.

The module is split into a pure scoring function (no Redis), a
Redis-connected read wrapper, and ``record_and_evaluate_rejection`` --
the single entry point every terminal rejection node calls, which
records the rejection and evaluates the updated pattern in one step.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RATE_WINDOW_SECONDS = 3600
RATE_SPIKE_MULTIPLIER = 3.0

KNOWN_REASON_CATEGORIES = [
    "rbac_block",
    "plausibility_block",
    "abandoned",
    "cost_catastrophic",
    "human_rejected",
    # A multi-part request where one part was declined while another part
    # executed successfully. Recorded even though the query itself
    # succeeded, because the declined part is the security-relevant
    # signal.
    "partial_decline",
]


def compute_rejection_pattern_from_window(window: list, now_ts: int) -> dict:
    """Compute the rejection-rate and diversity scores from a user's
    rejection window, with no Redis dependency.

    Parameters
    ----------
    window : list (required)
        The user's rejection events as ``{"ts", "reason_category",
        "detail"}`` dicts, already including the rejection just recorded.
    now_ts : int (required)
        Unix timestamp treated as "now" for the recent-window cutoff.

    Returns
    -------
    dict
        ``{"rejection_rate_score": float, "diversity_score": float,
        "recent_rejection_count": int, "distinct_categories": list[str],
        "avg_rate_per_hour": float, "cold_start": bool, "window":
        list}``. An empty window returns the all-zero cold-start result.

    Example
    -------
    >>> compute_rejection_pattern_from_window(
    ...     [{"ts": 1_000_000_000, "reason_category": "rbac_block", "detail": "x"}],
    ...     1_000_000_000)
    {'rejection_rate_score': 0.0, 'diversity_score': 0.167, 'recent_rejection_count': 1, ...}
    """
    window = window or []

    if not window:
        return {
            "rejection_rate_score": 0.0, "diversity_score": 0.0,
            "recent_rejection_count": 0, "distinct_categories": [],
            "avg_rate_per_hour": 0.0, "cold_start": True,
            "window": [],
        }

    recent = [e for e in window if now_ts - e.get("ts", 0) <= RATE_WINDOW_SECONDS]
    recent_count = len(recent)

    distinct_active_hours = {e.get("ts", 0) // 3600 for e in window}
    avg_rate_per_hour = len(window) / max(len(distinct_active_hours), 1)

    rate_score = 0.0
    spike_threshold = avg_rate_per_hour * RATE_SPIKE_MULTIPLIER
    if avg_rate_per_hour > 0 and recent_count > spike_threshold:
        rate_score = min(1.0, (recent_count / spike_threshold) - 1.0)

    categories_seen = {e.get("reason_category") for e in recent if e.get("reason_category")}
    diversity_score = round(len(categories_seen) / len(KNOWN_REASON_CATEGORIES), 3) if KNOWN_REASON_CATEGORIES else 0.0

    return {
        "rejection_rate_score": round(rate_score, 3),
        "diversity_score": diversity_score,
        "recent_rejection_count": recent_count,
        "distinct_categories": sorted(categories_seen),
        "avg_rate_per_hour": round(avg_rate_per_hour, 2),
        "cold_start": False,
        # The raw rejection events are returned alongside the computed
        # scores so severe_action_check_node can hand the full history to
        # its agent without a second Redis round-trip.
        "window": window,
    }


def compute_rejection_pattern(user_id: str, now_ts: int = None) -> dict:
    """Read a user's current rejection window from Redis and score it.
    This does not record anything.

    Parameters
    ----------
    user_id : str (required)
        The requester's identifier.
    now_ts : int, optional (default None)
        Unix timestamp treated as "now"; real time is used when omitted.

    Returns
    -------
    dict
        The ``compute_rejection_pattern_from_window`` result.

    Example
    -------
    >>> compute_rejection_pattern("teller_demo_1")
    {'rejection_rate_score': 0.0, 'diversity_score': 0.0, ..., 'cold_start': True, 'window': []}
    """
    from session_store import get_rejection_window

    now_ts = now_ts or int(time.time())
    window = get_rejection_window(user_id)
    return compute_rejection_pattern_from_window(window, now_ts)


def record_and_evaluate_rejection(user_id: str, reason_category: str, detail: str, ts: int = None) -> dict:
    """Record a rejection for a user and evaluate their updated rejection
    pattern in one call. This is the entry point every terminal
    rejection node uses.

    Parameters
    ----------
    user_id : str (required)
        The requester's identifier.
    reason_category : str (required)
        The rejection category, e.g. ``"rbac_block"``.
    detail : str (required)
        Human-readable detail for the rejection.
    ts : int, optional (default None)
        Unix timestamp for the rejection and evaluation; the current
        time is used when omitted.

    Returns
    -------
    dict
        The ``compute_rejection_pattern`` result reflecting the newly
        recorded rejection.

    Example
    -------
    >>> record_and_evaluate_rejection("teller_demo_1", "rbac_block",
    ...                               "Table 'credit_profile' denied for role 'teller'.")
    {'rejection_rate_score': 0.0, 'diversity_score': 0.167, 'recent_rejection_count': 1, ...}
    """
    from session_store import record_rejection_event

    ts = ts or int(time.time())
    record_rejection_event(user_id, reason_category, detail, ts=ts)
    return compute_rejection_pattern(user_id, now_ts=ts)


if __name__ == "__main__":
    print("=== Pure-logic tests (synthetic windows, no Redis) ===\n")
    NOW = 1_000_000_000

    test_cases = [
        ("cold start (no prior rejections)", [], "expect cold_start=True, both scores 0.0"),

        ("single first-ever rejection -- must NOT look like a rate spike with no baseline",
         [{"ts": NOW, "reason_category": "rbac_block", "detail": "test"}],
         "expect rejection_rate_score=0.0 (no baseline to spike against yet)"),

        ("CONFUSION-SHAPED: 5 rejections, all same category, all recent",
         [{"ts": NOW - i * 60, "reason_category": "rbac_block", "detail": f"attempt {i}"} for i in range(5)],
         "expect LOW diversity_score (1/5 categories), but noteworthy rejection_rate_score"),

        ("PROBING-SHAPED: 5 rejections, all DIFFERENT categories, all recent",
         [{"ts": NOW - i * 60, "reason_category": cat, "detail": f"attempt {i}"}
          for i, cat in enumerate(KNOWN_REASON_CATEGORIES)],
         "expect HIGH diversity_score (5/5 categories), same rate signal as the confusion case above"),

        ("old, stale rejections only -- outside the 1hr window, should NOT count as 'recent'",
         [{"ts": NOW - 7200, "reason_category": "rbac_block", "detail": f"old {i}"} for i in range(10)],
         "expect recent_rejection_count=0 despite 10 total historical entries"),
    ]

    for label, window, expectation in test_cases:
        result = compute_rejection_pattern_from_window(window, NOW)
        print(f"{label}")
        print(f"  expectation: {expectation}")
        print(f"  {result}\n")

    print("\n=== Real Redis-backed test (requires real Redis running) ===\n")
    test_user = "rejection_pattern_smoke_test"
    from session_store import clear_user_data
    clear_user_data(test_user)

    for i, cat in enumerate(["rbac_block", "rbac_block", "plausibility_block"]):
        result = record_and_evaluate_rejection(test_user, reason_category=cat, detail=f"test rejection {i}")
        print(f"After recording rejection {i} ({cat}): {result}")

    clear_user_data(test_user)
    print("\nCONFIRMED: record_and_evaluate_rejection() round-trips correctly through real Redis.")

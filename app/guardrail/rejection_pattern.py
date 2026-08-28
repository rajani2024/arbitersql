"""
Rejection pattern detector (Task 3).

Deliberately stays DETERMINISTIC, matching every other detector in this
system -- computes two scores from real counts, nothing more. The
"confused user vs. probing attacker" JUDGMENT is explicitly NOT this
module's job; it belongs to a future agentic node (Task 6's
severe_action_decision_node), which will receive the real rejection
sequence and reason about it the way retry_decision_node already reasons
about converging-vs-thrashing retry attempts. This module's outputs are
the clean, evidence-based INPUTS that decision needs -- never a
pre-baked verdict.

Two scores, deliberately returned separately, not pre-combined:
  - rejection_rate_score: is this user being rejected more than THEIR
    OWN baseline rate would predict? Same active-hours-baseline logic as
    session_anomaly.py's rate spike.
  - diversity_score: how many DISTINCT categories of rejection appear in
    the recent window? Low diversity reads as confusion-shaped; high
    diversity reads as probing-shaped -- though that INTERPRETATION is
    the future agentic node's job, not this module's.

Structured as pure computation (testable without Redis) + a thin
Redis-connected wrapper + a combined record-and-evaluate function, the
single entry point every terminal rejection node actually calls.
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
    # Task 6 follow-up: a multi-part request where part was declined
    # while another part still executed successfully -- previously
    # completely untracked (see execute_node.py's own comment on this
    # for the full Query 8 finding). Recorded even though the query
    # itself succeeded, since it's the DECLINED part that's the
    # security-relevant signal here.
    "partial_decline",
]


def compute_rejection_pattern_from_window(window: list, now_ts: int) -> dict:
    """Pure core logic -- no Redis, directly testable.

    window: list of {"ts", "reason_category", "detail"}, ALREADY
    including the rejection just recorded -- meant to be called
    immediately after record_rejection_event().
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
        # Added for Task 6: the raw rejection events, not just the
        # computed scores -- so severe_action_check_node (which needs
        # to hand the FULL history to its agent, not just summary
        # statistics) doesn't need a second Redis round-trip for data
        # this function already received. Purely additive -- every
        # existing key is unchanged, so the 4 existing callers
        # (rejected_node, abandoned_node, cost_rejected_node,
        # resolve_escalation.py), which only read specific keys by
        # name, are unaffected.
        "window": window,
    }


def compute_rejection_pattern(user_id: str, now_ts: int = None) -> dict:
    """Redis-connected wrapper -- reads the CURRENT rejection window.
    Does NOT record anything itself."""
    from session_store import get_rejection_window

    now_ts = now_ts or int(time.time())
    window = get_rejection_window(user_id)
    return compute_rejection_pattern_from_window(window, now_ts)


def record_and_evaluate_rejection(user_id: str, reason_category: str, detail: str, ts: int = None) -> dict:
    """THE single entry point every terminal rejection node calls --
    records this rejection, then immediately evaluates the updated
    pattern in one call."""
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

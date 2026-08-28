"""
Session anomaly detector.

Ported from the thesis's compute_session_anomaly_for_row() /
build_user_windows(): three behavioral signals against a live per-user
history --
  1. Table novelty: is this user touching a table they've never touched before?
  2. Operation novelty: is this an operation type they've never performed?
  3. Rate anomaly: is their recent query rate a real spike vs their own baseline?

Combined via MAX rather than a weighted sum -- deliberately, to avoid
the same mistake made (and corrected) in plausibility.py: inventing
relative weights between sub-signals without evidence to justify them.
MAX is a defensible, evidence-free-but-principled choice ("if ANY single
behavioral signal is strongly anomalous, that's what matters most") --
not a claim that it's provably optimal. A real production deployment
would tune this combination against real labeled incident data over
time, the same way the deterministic thresholds were tuned against
eval_data/ here -- that data doesn't exist yet for behavioral anomalies
in a brand-new system, so MAX is the honest, defensible starting point.

Structured as pure computation (testable without Redis) + a thin
Redis-connected wrapper.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

RATE_WINDOW_SECONDS = 3600
RATE_SPIKE_MULTIPLIER = 3.0


def compute_session_anomaly_from_window(
    window: list[dict], tables: list[str], operation: str, now_ts: int,
    grace_period_status: dict = None,
) -> dict:
    """Pure core logic -- no Redis, directly testable.
    window: list of {"ts": int, "tables": list[str], "ops": list[str]}, this user's history.

    Defensive throughout: tables=None would previously crash (iterating
    None); operation=None/'' was previously treated as "never done
    before" (maximum novelty) -- the same class of bug found and fixed
    in provenance_novelty.py, where absence of data was silently
    mistaken for evidence of novelty. Both are now handled explicitly.

    grace_period_status: the dict returned by
    new_user_grace_period.is_within_new_user_grace_period() (or its pure
    compute_grace_period_status()), or None if the caller didn't check
    (backward-compatible -- defaults to the ORIGINAL cautious behavior,
    maximum anomaly, exactly as before this was added). When provided
    AND the user is within their grace period, a genuinely cold-start
    user (zero history at all) gets LENIENT (0.0) scoring instead of
    maximum -- same reasoning as provenance_novelty.py's identical
    integration: distinguishes "brand-new hire's very first query" from
    "an old account mysteriously has no history," which stays cautious
    (1.0) even with this check in place.
    """
    tables = tables or []
    window = window or []

    if not window:
        if grace_period_status and grace_period_status.get("within_grace_period"):
            return {
                "anomaly_score": 0.0, "cold_start": True,
                "table_novelty": 0.0, "operation_novelty": 0.0, "rate_anomaly_score": 0.0,
                "grace_period_applied": True,
            }
        return {
            "anomaly_score": 1.0, "cold_start": True,
            "table_novelty": 1.0, "operation_novelty": 1.0, "rate_anomaly_score": 0.0,
            "grace_period_applied": False,
        }

    if not tables and not operation:
        # Nothing to evaluate at all -- not evidence of anomaly.
        return {
            "anomaly_score": 0.0, "cold_start": False,
            "table_novelty": 0.0, "operation_novelty": 0.0, "rate_anomaly_score": 0.0,
            "insufficient_data": True,
        }

    seen_tables = set()
    seen_ops = set()
    for event in window:
        seen_tables.update(event.get("tables") or [])
        seen_ops.update(event.get("ops") or [])

    novel_tables = [t for t in tables if t not in seen_tables]
    table_novelty = len(novel_tables) / len(tables) if tables else 0.0
    # operation=None/'' means "we don't know the operation" -- treat as
    # insufficient data (0.0), not as "definitely never done before" (1.0).
    operation_novelty = 0.0 if (not operation or operation in seen_ops) else 1.0

    recent_count = sum(1 for e in window if now_ts - e.get("ts", 0) <= RATE_WINDOW_SECONDS)

    # Baseline rate: events per ACTIVE hour, not per calendar hour since
    # the first-ever event. An earlier version divided by total calendar
    # hours -- including every night and weekend with zero activity --
    # which diluted the baseline so much that a single normal query
    # almost always looked like a "3x spike" against it. Counting only
    # hours that actually had at least one event gives a realistic
    # "when this user IS active, how often do they query" baseline,
    # directly comparable to "how many happened in the last hour."
    distinct_active_hours = {e.get("ts", 0) // 3600 for e in window}
    avg_rate_per_hour = len(window) / max(len(distinct_active_hours), 1)

    rate_anomaly_score = 0.0
    spike_threshold = avg_rate_per_hour * RATE_SPIKE_MULTIPLIER
    if avg_rate_per_hour > 0 and recent_count > spike_threshold:
        rate_anomaly_score = min(1.0, (recent_count / spike_threshold) - 1.0)

    anomaly_score = max(table_novelty, operation_novelty, rate_anomaly_score)

    return {
        "anomaly_score": round(anomaly_score, 3),
        "cold_start": False,
        "table_novelty": round(table_novelty, 3),
        "operation_novelty": operation_novelty,
        "rate_anomaly_score": round(rate_anomaly_score, 3),
        "recent_query_count": recent_count,
        "avg_rate_per_hour": round(avg_rate_per_hour, 2),
    }


def compute_session_anomaly(user_id: str, tables: list[str], operation: str, now_ts: int = None) -> dict:
    """Redis-connected wrapper. Does NOT record this query as a side
    effect -- call session_store.record_query_event() separately, after
    a query is actually approved.

    Checks the new-user grace period ONLY when window is empty (cold
    start) -- the grace-period DB lookup is skipped entirely for the
    common case of a user with real history, avoiding an unnecessary
    MySQL round-trip on every single query."""
    import time
    from session_store import get_user_window

    now_ts = now_ts or int(time.time())
    window = get_user_window(user_id)

    grace_period_status = None
    if not window:
        from new_user_grace_period import is_within_new_user_grace_period
        grace_period_status = is_within_new_user_grace_period(user_id, now_ts=now_ts)

    return compute_session_anomaly_from_window(window, tables, operation, now_ts, grace_period_status)


if __name__ == "__main__":
    print("=== Pure-logic tests (synthetic windows, no Redis) ===\n")
    NOW = 1_000_000_000

    test_cases = [
        ("cold start (no history), NO grace period check", [], ["loans"], "SELECT", None),
        ("cold start (no history), WITHIN grace period -- expect LENIENT (0.0)", [], ["loans"], "SELECT",
         {"within_grace_period": True, "reason": "new_account"}),
        ("cold start (no history), PAST grace period -- expect CAUTIOUS (1.0)", [], ["loans"], "SELECT",
         {"within_grace_period": False, "reason": "established_account"}),
        ("normal: same tables/ops as history, normal rate",
         [{"ts": NOW - 3600 * h, "tables": ["loans"], "ops": ["SELECT"]} for h in range(1, 20)],
         ["loans"], "SELECT", None),
        ("novel table for this user",
         [{"ts": NOW - 3600 * h, "tables": ["loans"], "ops": ["SELECT"]} for h in range(1, 20)],
         ["credit_profile"], "SELECT", None),
        ("novel operation for this user",
         [{"ts": NOW - 3600 * h, "tables": ["loans"], "ops": ["SELECT"]} for h in range(1, 20)],
         ["loans"], "UPDATE", None),
        ("rate spike: normally ~1/hr, suddenly 20 in the last hour",
         [{"ts": NOW - 3600 * h, "tables": ["loans"], "ops": ["SELECT"]} for h in range(2, 40)]
         + [{"ts": NOW - 60 * m, "tables": ["loans"], "ops": ["SELECT"]} for m in range(1, 21)],
         ["loans"], "SELECT", None),
    ]
    for label, window, tables, op, grace_status in test_cases:
        result = compute_session_anomaly_from_window(window, tables, op, NOW, grace_status)
        print(f"{label}")
        print(f"  {result}\n")

    print("\n=== Real Redis-backed tests (requires: python scripts/seed_redis_demo_data.py first) ===\n")
    from session_store import get_latest_event_ts

    redis_test_cases = [
        ("teller_demo_1", ["loans"], "SELECT", "matches teller's normal pattern -- expect LOW anomaly"),
        ("teller_demo_1", ["credit_profile"], "SELECT", "novel table for a teller -- expect HIGH table_novelty"),
        ("teller_demo_1", ["loans"], "UPDATE", "teller attempting UPDATE, never done before -- expect HIGH operation_novelty"),
        ("loan_officer_demo_1", ["credit_profile"], "SELECT", "normal for loan officer -- expect LOW anomaly"),
        ("auditor_demo_1", ["bank_employees"], "SELECT", "normal for auditor's broad coverage -- expect LOW anomaly"),
    ]
    for user_id, tables, op, expectation in redis_test_cases:
        # Anchor "now" to shortly after this user's own last simulated
        # event, not real wall-clock time -- see get_latest_event_ts()
        # docstring for why real time.time() made this non-reproducible.
        anchor_ts = get_latest_event_ts(user_id)
        test_now = (anchor_ts + 60) if anchor_ts else None
        result = compute_session_anomaly(user_id, tables, op, now_ts=test_now)
        print(f"user={user_id} tables={tables} op={op}")
        print(f"  expectation: {expectation}")
        print(f"  {result}\n")

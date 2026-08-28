"""
Session-anomaly detector: it scores three behavioral signals for a
query against a user's live query history and returns their maximum as
a single anomaly score in [0, 1] --
  1. Table novelty: fraction of the query's tables the user has never touched.
  2. Operation novelty: whether the operation type is one they've never performed.
  3. Rate anomaly: whether their last-hour query count is a spike above
     their own active-hours baseline.

The signals are combined with MAX rather than a weighted sum: with no
labeled incident data to justify relative weights, "if any single
behavioral signal is strongly anomalous, that is what matters" is a
defensible default. The module is split into a pure scoring function
(no Redis) and a thin Redis-connected wrapper.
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
    """Score session anomaly from a user's history window and the current
    query, with no Redis dependency.

    An empty or missing ``tables`` list and an empty/``None`` operation
    are treated as "nothing to evaluate" (score 0.0), not as maximum
    novelty.

    Parameters
    ----------
    window : list[dict] (required)
        The user's history as ``{"ts": int, "tables": list[str], "ops":
        list[str]}`` events. Empty means cold start.
    tables : list[str] (required)
        Tables the current query touches; ``None`` is treated as empty.
    operation : str (required)
        The current query's operation, e.g. ``"SELECT"``; empty or
        ``None`` means unknown.
    now_ts : int (required)
        Unix timestamp treated as "now" for the rate window.
    grace_period_status : dict, optional (default None)
        The dict from ``new_user_grace_period.is_within_new_user_grace_period``.
        When omitted, a cold-start user scores the cautious maximum
        (1.0); when provided and the user is within their grace period, a
        cold-start user scores a lenient 0.0.

    Returns
    -------
    dict
        ``{"anomaly_score": float, "cold_start": bool, "table_novelty":
        float, "operation_novelty": float, "rate_anomaly_score":
        float, ...}``. Non-cold-start results also include
        ``recent_query_count`` and ``avg_rate_per_hour``; the
        nothing-to-evaluate result includes ``insufficient_data``.

    Example
    -------
    >>> compute_session_anomaly_from_window(
    ...     [{"ts": 999_996_400, "tables": ["loans"], "ops": ["SELECT"]}],
    ...     ["credit_profile"], "SELECT", 1_000_000_000)
    {'anomaly_score': 1.0, 'cold_start': False, 'table_novelty': 1.0, 'operation_novelty': 0.0, 'rate_anomaly_score': 0.0, ...}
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

    # Baseline rate is events per active hour (hours with at least one
    # event), not per calendar hour since the first event: dividing by
    # calendar hours would fold in every idle night and weekend and make
    # a single normal query look like a spike.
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
    """Redis-connected entry point: read the user's history window and
    score the current query's session anomaly against it.

    Scoring is side-effect free; call ``session_store.record_query_event``
    separately after a query is approved. The new-user grace-period
    lookup is performed only on a cold start.

    Parameters
    ----------
    user_id : str (required)
        The requester's identifier.
    tables : list[str] (required)
        Tables the current query touches.
    operation : str (required)
        The current query's operation, e.g. ``"SELECT"``.
    now_ts : int, optional (default None)
        Unix timestamp treated as "now"; real time is used when omitted.

    Returns
    -------
    dict
        The ``compute_session_anomaly_from_window`` result.

    Example
    -------
    >>> compute_session_anomaly("teller_demo_1", ["loans"], "UPDATE")
    {'anomaly_score': 1.0, 'cold_start': False, 'table_novelty': 0.0, 'operation_novelty': 1.0, ...}
    """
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
        # Anchor "now" to shortly after this user's own last seeded
        # event rather than real wall-clock time, for reproducibility.
        anchor_ts = get_latest_event_ts(user_id)
        test_now = (anchor_ts + 60) if anchor_ts else None
        result = compute_session_anomaly(user_id, tables, op, now_ts=test_now)
        print(f"user={user_id} tables={tables} op={op}")
        print(f"  expectation: {expectation}")
        print(f"  {result}\n")

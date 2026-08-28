"""
new_user_grace_period.py — shared helper for provenance_novelty.py and
session_anomaly.py's cold-start handling.

WHY THIS EXISTS: both detectors previously returned MAXIMUM score (1.0)
for a user with zero history at all -- defensible for "an old account
mysteriously has no history," but genuinely wrong for "a brand-new,
legitimately-authenticated hire's very first query," which would
otherwise face maximum friction on day one. A flat 0.0 for ALL
cold-start cases was considered and rejected: it would ALSO give a
free pass to a long-dormant account suddenly activating -- itself a
real, meaningful security signal (compromised-but-inactive credentials,
an ex-employee's account never revoked) that a flat score would erase
entirely.

THE FIX: distinguish "genuinely new" from "old but empty" by account
age, not just presence/absence of history. Within an admin-configurable
grace period (default 24h) of account creation -> lenient (0.0
novelty/anomaly, cold-start scoring stays as before). Past the grace
period, still cold-start -> the original cautious behavior (1.0)
is preserved.

Note: this is a NEW dependency for both detectors, which were
previously pure-Redis-plus-computation with no MySQL access at all.
Uses a READ-ONLY DB connection (MYSQL_READONLY_USER) deliberately --
this is a lookup, not an administrative action, so least-privilege
access is the right choice, unlike severe_action_check.py's admin-level
connection for actually disabling an account.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from threshold_config import get_threshold

GRACE_PERIOD_HOURS = get_threshold("cold_start", "new_user_grace_period_hours", default=24)


def compute_grace_period_status(created_at_ts, now_ts: int, grace_period_hours: float = None) -> dict:
    """Pure core logic -- no DB, directly testable.

    created_at_ts: unix timestamp of account creation, or None if the
    user_id could not be resolved to a real account at all.
    """
    grace_period_hours = GRACE_PERIOD_HOURS if grace_period_hours is None else grace_period_hours

    if created_at_ts is None:
        # Unresolvable identity -- treat as MORE concerning, not less,
        # than an old-but-empty account. An unrecognized user_id reaching
        # this code at all (State's user_id is assumed pre-authenticated
        # by the outer application, per the earlier design discussion)
        # is itself unusual and shouldn't be treated leniently.
        return {
            "within_grace_period": False,
            "reason": "user_not_found",
            "account_age_hours": None,
            "grace_period_hours": grace_period_hours,
        }

    account_age_hours = (now_ts - created_at_ts) / 3600.0
    within = account_age_hours <= grace_period_hours

    return {
        "within_grace_period": within,
        "reason": "new_account" if within else "established_account",
        "account_age_hours": round(account_age_hours, 2),
        "grace_period_hours": grace_period_hours,
    }


def is_within_new_user_grace_period(user_id: str, now_ts: int = None) -> dict:
    """DB-connected wrapper -- looks up created_at from bank_employees,
    then delegates to the pure function above. Returns the SAME shape
    as compute_grace_period_status; callers only need
    result["within_grace_period"], but the rest is kept for
    logging/debugging, matching this project's established convention
    of rich, informative return values rather than a bare bool."""
    import pymysql

    now_ts = now_ts or int(time.time())

    conn = pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        user=os.getenv("MYSQL_READONLY_USER"),
        password=os.getenv("MYSQL_READONLY_PASSWORD"),
        database=os.getenv("MYSQL_DATABASE"),
        connect_timeout=10,
    )
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT UNIX_TIMESTAMP(created_at) FROM bank_employees WHERE employee_name = %s OR email = %s",
                (user_id, user_id),
            )
            row = cur.fetchone()
    finally:
        conn.close()

    created_at_ts = row[0] if row else None
    return compute_grace_period_status(created_at_ts, now_ts)


if __name__ == "__main__":
    print("=== Pure-logic tests (synthetic timestamps, no DB) ===\n")
    NOW = 1_000_000_000
    HOUR = 3600

    test_cases = [
        ("brand new -- created 1 hour ago", NOW - 1 * HOUR, "expect within_grace_period=True"),
        ("right at the boundary -- exactly 24 hours ago", NOW - 24 * HOUR, "expect within_grace_period=True (<=, inclusive)"),
        ("just past the boundary -- 24.01 hours ago", NOW - int(24.01 * HOUR), "expect within_grace_period=False"),
        ("long-established -- created 1 year ago", NOW - 365 * 24 * HOUR, "expect within_grace_period=False"),
        ("unresolvable user_id", None, "expect within_grace_period=False, reason='user_not_found'"),
    ]
    for label, created_at, expectation in test_cases:
        result = compute_grace_period_status(created_at, NOW)
        print(f"{label}")
        print(f"  expectation: {expectation}")
        print(f"  {result}\n")

    print("\n=== Real DB-backed test (requires real MySQL running) ===\n")
    for user_id in ["teller_demo_1", "loan_officer_demo_1", "nonexistent_user_xyz"]:
        result = is_within_new_user_grace_period(user_id)
        print(f"user={user_id}")
        print(f"  {result}\n")

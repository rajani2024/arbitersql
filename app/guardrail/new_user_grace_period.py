"""
Shared cold-start helper for provenance_novelty.py and
session_anomaly.py. Both detectors score a user with no history at the
cautious maximum by default, which is right for an old account that
mysteriously has no history but wrong for a legitimately onboarded
hire's first query. This module distinguishes the two by account age:
within an admin-configurable grace period (default 24h) of account
creation, the cold-start case is scored leniently; past it, the
cautious behavior is preserved. A long-dormant account suddenly
activating therefore still reads as a signal.

The lookup uses a read-only MySQL connection (MYSQL_READONLY_USER),
since it is a read, not an administrative action. The module is split
into a pure function (no DB) and a DB-connected wrapper.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from threshold_config import get_threshold

GRACE_PERIOD_HOURS = get_threshold("cold_start", "new_user_grace_period_hours", default=24)


def compute_grace_period_status(created_at_ts, now_ts: int, grace_period_hours: float = None) -> dict:
    """Decide whether an account is within its new-user grace period,
    with no DB dependency.

    Parameters
    ----------
    created_at_ts : int | None (required)
        Unix timestamp of account creation, or ``None`` if the user_id
        could not be resolved to a real account.
    now_ts : int (required)
        Unix timestamp treated as "now".
    grace_period_hours : float, optional (default None)
        Grace-period length in hours; ``GRACE_PERIOD_HOURS`` is used when
        omitted.

    Returns
    -------
    dict
        ``{"within_grace_period": bool, "reason":
        "new_account"|"established_account"|"user_not_found",
        "account_age_hours": float | None, "grace_period_hours":
        float}``. An unresolvable identity returns
        ``within_grace_period`` ``False``.

    Example
    -------
    >>> compute_grace_period_status(1_000_000_000 - 3600, 1_000_000_000)
    {'within_grace_period': True, 'reason': 'new_account', 'account_age_hours': 1.0, 'grace_period_hours': 24}
    """
    grace_period_hours = GRACE_PERIOD_HOURS if grace_period_hours is None else grace_period_hours

    if created_at_ts is None:
        # An unresolvable identity is treated as more concerning than an
        # old-but-empty account: user_id is assumed pre-authenticated by
        # the outer application, so an unrecognized one reaching here is
        # itself unusual and is not scored leniently.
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
    """Look up a user's account creation time and decide whether they are
    within the new-user grace period.

    Parameters
    ----------
    user_id : str (required)
        The requester's identifier, matched against ``employee_name`` or
        ``email`` in ``bank_employees``.
    now_ts : int, optional (default None)
        Unix timestamp treated as "now"; real time is used when omitted.

    Returns
    -------
    dict
        The same shape as ``compute_grace_period_status``. Callers
        typically read only ``within_grace_period``; the rest is kept
        for logging.

    Example
    -------
    >>> is_within_new_user_grace_period("teller_demo_1")
    {'within_grace_period': False, 'reason': 'established_account', 'account_age_hours': 512.0, 'grace_period_hours': 24}
    """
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

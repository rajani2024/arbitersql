"""
scripts/clear_rejection_history_for_user.py — clears ONLY a user's
rejection history (session:rejections:{user_id} in Redis), leaving
session_window/tag_vector completely untouched.

Built specifically because clear_user_data() is too broad for this use
case: it wipes ALL of a user's Redis history together, including the
established session_window/tag_vector that other scenarios (e.g. Query
1) depend on. Using it here would silently reintroduce the exact bug
this project already found and fixed once (an accidentally-wiped
behavioral history causing an unrelated, otherwise-clean query to
escalate on provenance_novelty/session_anomaly).

Shows the rejection window BEFORE and AFTER clearing -- real evidence
of what was actually removed, not a blind action -- matching this
project's established pattern (tests/inspect_user_redis_state.py).

Placed under scripts/, not tests/ -- this is a general-purpose,
reusable operational utility (same category as
scripts/resolve_escalation.py, scripts/list_pending_escalations.py),
not part of the numbered test scenario suite.

Usage:
    python scripts/clear_rejection_history_for_user.py teller_demo_1
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "guardrail"))


def main():
    if len(sys.argv) != 2:
        print("Usage: python scripts/clear_rejection_history_for_user.py <user_id>")
        sys.exit(1)

    user_id = sys.argv[1]
    now_ts = int(time.time())

    from session_store import get_rejection_window, clear_rejection_history
    from rejection_pattern import compute_rejection_pattern

    print(f"=== Rejection history for {user_id!r} BEFORE clearing ===")
    before_window = get_rejection_window(user_id)
    if not before_window:
        print("  Already empty -- nothing to clear.")
        print("\nNo action taken.")
        return

    print(f"  {len(before_window)} event(s):")
    for i, event in enumerate(before_window, 1):
        ts = event.get("ts", 0)
        age_hours = (now_ts - ts) / 3600.0 if ts else None
        age_str = f"{age_hours:.2f}h ago" if age_hours is not None else "unknown age"
        print(f"    {i}. category={event.get('reason_category')!r}  ({age_str})  "
              f"detail={event.get('detail', '')[:150]!r}")

    before_pattern = compute_rejection_pattern(user_id, now_ts=now_ts)
    print(f"\n  Computed pattern before: diversity_score={before_pattern.get('diversity_score')}  "
          f"recent_rejection_count={before_pattern.get('recent_rejection_count')}")

    print(f"\n=== Clearing session:rejections:{user_id} (ONLY this key -- "
          f"session:events and session:tags are NOT touched) ===")
    clear_rejection_history(user_id)

    print(f"\n=== Rejection history for {user_id!r} AFTER clearing ===")
    after_window = get_rejection_window(user_id)
    if not after_window:
        print("  EMPTY -- confirmed cleared.")
    else:
        print(f"  WARNING: {len(after_window)} event(s) still present -- clear may not have worked as expected.")
        for i, event in enumerate(after_window, 1):
            print(f"    {i}. category={event.get('reason_category')!r}")

    after_pattern = compute_rejection_pattern(user_id, now_ts=now_ts)
    print(f"\n  Computed pattern after: cold_start={after_pattern.get('cold_start')}  "
          f"diversity_score={after_pattern.get('diversity_score')}  "
          f"recent_rejection_count={after_pattern.get('recent_rejection_count')}")

    print(f"\nDone. {user_id!r}'s rejection history is now clean; "
          f"session_window/tag_vector were NOT modified.")


if __name__ == "__main__":
    main()

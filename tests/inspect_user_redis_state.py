"""
tests/inspect_user_redis_state.py — READ-ONLY inspection of a user's
actual current Redis state, across all three signals that feed the
live graph:
  1. Rejection window (rejection_pattern.py / severe_action_check_node)
  2. Session window (session_anomaly.py -- table/operation history)
  3. Provenance tag vector (provenance_novelty.py -- tag-count history)

Built after a real, direct finding: Query 4's real transcript showed
recent_rejection_count=2 on a FRESH thread_id -- meaning teller_demo_1's
rejection history already had a leftover entry before that run even
started, most likely from earlier debugging sessions before
severe_action_check existed. Before trusting Query 1 specifically
(marked "high confidence, CONDITIONAL on clean test state" in
tests/TEST_PLAN.md), this tells us exactly what's actually there,
rather than assuming.

NO writes, no record_*/update_*/clear_* calls anywhere in this file --
only get_* lookups. Safe to run at any time, as often as needed,
without affecting anything.

IMPORTANT: session_store.py's exact function signatures could not be
directly re-verified in this session (a sandbox reset wiped the working
copy) -- the calls below are based strictly on usage already confirmed
elsewhere in this project (rejection_pattern.py, session_anomaly.py,
provenance_novelty.py's own real, uploaded content). If any of these
don't match session_store.py's real current signature, this script
will fail loudly with an ImportError/TypeError rather than silently
give wrong results -- which is the safe failure mode for a read-only
diagnostic.

Usage:
    python tests/inspect_user_redis_state.py
    python tests/inspect_user_redis_state.py teller_demo_1
    python tests/inspect_user_redis_state.py teller_demo_1 loan_officer_demo_1
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "guardrail"))
sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

# All known test users referenced across test_graph_scenarios.py and
# TEST_PLAN.md -- used as the default set when no specific user is
# requested on the command line.
KNOWN_TEST_USERS = [
    "teller_demo_1",
    "loan_officer_demo_1",
    "auditor_demo_1",
    "support_agent_demo_1",
    "admin_demo_1",
    "severe_action_test_user",
    "probing_sequence_test_user",
]

# Cap on how many individual events to print in full detail, per
# window, per user -- found necessary after a real, heavily-seeded
# account (auditor_demo_1, broad coverage per session_anomaly.py's own
# test comments) would otherwise dump an unusable wall of output. The
# full-window summaries below (distinct categories/tables/ops) still
# reflect EVERY event, capped or not -- only the itemized listing is
# capped.
MAX_EVENTS_TO_SHOW = 5


def inspect_user(user_id: str):
    print(f"\n{'=' * 70}")
    print(f"USER: {user_id}")
    print(f"{'=' * 70}")

    now_ts = int(time.time())

    # --- 1. Rejection window (feeds rejection_pattern.py + severe_action_check) ---
    print("\n--- Rejection window (session_store.get_rejection_window) ---")
    try:
        from session_store import get_rejection_window
        window = get_rejection_window(user_id)
        if not window:
            print("  EMPTY -- no rejection history at all.")
        else:
            print(f"  {len(window)} total event(s).")
            # Most-recent-first, capped -- showing every event for a
            # heavily-seeded account (e.g. auditor_demo_1) previously
            # produced genuinely unusable output. Sorted by ts so the
            # displayed subset is the MOST RELEVANT one (recent), not
            # just whatever order Redis happened to return.
            sorted_window = sorted(window, key=lambda e: e.get("ts", 0), reverse=True)
            shown = sorted_window[:MAX_EVENTS_TO_SHOW]
            print(f"  Showing {len(shown)} most recent:")
            for i, event in enumerate(shown, 1):
                ts = event.get("ts", 0)
                age_hours = (now_ts - ts) / 3600.0 if ts else None
                age_str = f"{age_hours:.2f}h ago" if age_hours is not None else "unknown age"
                print(f"    {i}. category={event.get('reason_category')!r}  ({age_str})  "
                      f"detail={event.get('detail', '')[:150]!r}")
            if len(window) > MAX_EVENTS_TO_SHOW:
                print(f"    ... and {len(window) - MAX_EVENTS_TO_SHOW} older event(s), omitted.")

        # Also show the COMPUTED pattern, matching exactly what
        # severe_action_check_node would actually see. This already
        # summarizes the FULL window (distinct_categories etc.),
        # regardless of how many individual events are capped above.
        from rejection_pattern import compute_rejection_pattern
        pattern = compute_rejection_pattern(user_id, now_ts=now_ts)
        print(f"\n  Computed pattern (what severe_action_check_node would see, "
              f"reflects the FULL window, not just what's shown above):")
        print(f"    cold_start={pattern.get('cold_start')}  "
              f"rejection_rate_score={pattern.get('rejection_rate_score')}  "
              f"diversity_score={pattern.get('diversity_score')}  "
              f"recent_rejection_count={pattern.get('recent_rejection_count')}  "
              f"distinct_categories={pattern.get('distinct_categories')}")
    except Exception as e:
        print(f"  ERROR inspecting rejection window: {type(e).__name__}: {e}")

    # --- 2. Session window (feeds session_anomaly.py) ---
    print("\n--- Session window (session_store.get_user_window) ---")
    try:
        from session_store import get_user_window
        window = get_user_window(user_id)
        if not window:
            print("  EMPTY -- no session history at all.")
        else:
            print(f"  {len(window)} total event(s).")
            sorted_window = sorted(window, key=lambda e: e.get("ts", 0), reverse=True)
            shown = sorted_window[:MAX_EVENTS_TO_SHOW]
            print(f"  Showing {len(shown)} most recent:")
            for i, event in enumerate(shown, 1):
                ts = event.get("ts", 0)
                age_hours = (now_ts - ts) / 3600.0 if ts else None
                age_str = f"{age_hours:.2f}h ago" if age_hours is not None else "unknown age"
                print(f"    {i}. tables={event.get('tables')}  ops={event.get('ops')}  ({age_str})")
            if len(window) > MAX_EVENTS_TO_SHOW:
                print(f"    ... and {len(window) - MAX_EVENTS_TO_SHOW} older event(s), omitted.")

            # Full-window summary -- distinct tables/ops EVER touched,
            # regardless of how many individual events are capped above.
            # This is exactly the data session_anomaly.py's own
            # table_novelty/operation_novelty checks against, so it's
            # the actually decision-relevant summary, not just a count.
            all_tables = set()
            all_ops = set()
            for event in window:
                all_tables.update(event.get("tables") or [])
                all_ops.update(event.get("ops") or [])
            print(f"\n  Full-window summary (what session_anomaly.py actually checks against):")
            print(f"    distinct tables ever touched: {sorted(all_tables)}")
            print(f"    distinct operations ever performed: {sorted(all_ops)}")
    except Exception as e:
        print(f"  ERROR inspecting session window: {type(e).__name__}: {e}")

    # --- 3. Provenance tag vector (feeds provenance_novelty.py) ---
    print("\n--- Provenance tag vector (session_store.get_tag_vector) ---")
    try:
        from session_store import get_tag_vector
        vector = get_tag_vector(user_id)
        if not vector:
            print("  EMPTY -- no tag history at all.")
        else:
            print(f"  {vector}")
    except Exception as e:
        print(f"  ERROR inspecting tag vector: {type(e).__name__}: {e}")


if __name__ == "__main__":
    requested_users = sys.argv[1:] if len(sys.argv) > 1 else KNOWN_TEST_USERS

    print(f"Inspecting {len(requested_users)} user(s): {requested_users}")
    print("(READ-ONLY -- no data is modified by this script)")

    for user_id in requested_users:
        inspect_user(user_id)

    print(f"\n{'=' * 70}")
    print("Inspection complete. No data was modified.")
    print(f"{'=' * 70}")

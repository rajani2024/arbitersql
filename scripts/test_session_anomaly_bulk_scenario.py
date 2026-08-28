"""
Dedicated scenario: simulates a live BULK REQUEST BURST for a demo user,
proving session_anomaly's rate-spike detection actually fires on real
injected traffic -- not just synthetic pure-logic data. None of the
other test files exercise this specifically (the seeded 30-day baseline
history has no genuine in-window spike by design).

Uses a SEPARATE demo user ("teller_demo_burst"), not teller_demo_1 --
keeps these Redis writes from disturbing the baseline state
test_behavioral_detectors.py and context_policy_engine.py expect
teller_demo_1 to be in.

Usage:
    python scripts/test_session_anomaly_bulk_scenario.py
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "guardrail"))
sys.path.insert(0, str(Path(__file__).parent))

from session_store import record_query_event, update_tag_vector, clear_user_data, get_latest_event_ts
from policy_catalog import get_table_tags
from session_anomaly import compute_session_anomaly
from context_policy_engine import evaluate_query
from seed_redis_demo_data import seed_user, DEMO_USERS

BURST_USER = "teller_demo_burst"
BURST_EVENT_COUNT = 25
BURST_INTERVAL_SECONDS = 90


def seed_normal_baseline() -> int:
    config = DEMO_USERS["teller_demo_1"]
    count = seed_user(BURST_USER, config)
    print(f"Seeded {count} baseline events for '{BURST_USER}' (normal teller pattern).")
    return count


def simulate_burst(after_ts: int):
    for i in range(BURST_EVENT_COUNT):
        event_ts = after_ts + 60 + i * BURST_INTERVAL_SECONDS
        record_query_event(BURST_USER, tables=["loans"], ops=["SELECT"], ts=event_ts)
        for tag in get_table_tags("loans"):
            update_tag_vector(BURST_USER, {tag: 1})
    print(f"Simulated a burst of {BURST_EVENT_COUNT} rapid queries "
          f"({BURST_INTERVAL_SECONDS}s apart) for '{BURST_USER}'.")


def main():
    print("=== Setup: normal baseline, then inject a live bulk request burst ===\n")
    clear_user_data(BURST_USER)
    seed_normal_baseline()
    baseline_latest_ts = get_latest_event_ts(BURST_USER)

    before_now = baseline_latest_ts + 60
    before_result = compute_session_anomaly(BURST_USER, ["loans"], "SELECT", now_ts=before_now)
    print("\nBEFORE burst -- one routine query right after normal history:")
    print(f"  {before_result}")

    print()
    simulate_burst(baseline_latest_ts)

    burst_end_ts = baseline_latest_ts + 60 + BURST_EVENT_COUNT * BURST_INTERVAL_SECONDS
    during_now = burst_end_ts + 30
    during_result = compute_session_anomaly(BURST_USER, ["loans"], "SELECT", now_ts=during_now)
    print("\nDURING/AFTER burst -- one more routine-looking query, right after the burst:")
    print(f"  {during_result}")

    print("\n=== Full fusion function verdict for the same during-burst query ===\n")
    fusion_result = evaluate_query(
        "SELECT loan_id, loan_amnt FROM loans WHERE grade = 'A';",
        role="teller", user_id=BURST_USER, now_ts=during_now,
    )
    print(json.dumps(fusion_result, indent=2))

    print("\n=== Sanity check ===")
    if before_result["rate_anomaly_score"] == 0.0 and during_result["rate_anomaly_score"] > 0.5:
        print("PASS: rate_anomaly_score correctly jumped from 0.0 (before) to a real spike (during).")
    else:
        print(f"FAIL: expected before=0.0, during>0.5. Got before={before_result['rate_anomaly_score']}, "
              f"during={during_result['rate_anomaly_score']}.")


if __name__ == "__main__":
    main()

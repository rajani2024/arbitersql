"""
list_pending_escalations.py — human-readable view of what's currently
paused for review, and who it's waiting on. Reads ONLY our own simple
tracking layer (escalation_tracker.py) -- never needs to decode
LangGraph's raw checkpoint keys directly (which, confirmed by hand
against real redis-cli output, require base64-decoding blobs and
understanding LangGraph's internal channel/task vocabulary just to
answer "who is this pending for, and why?").

Usage:
    python scripts/list_pending_escalations.py                    # every pending escalation
    python scripts/list_pending_escalations.py --thread-id <id>   # check ONE specific thread
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "orchestration"))

from escalation_tracker import get_pending, list_all_pending


def _print_record(record: dict) -> None:
    print(f"  thread_id:  {record.get('thread_id')}")
    print(f"  user_id:    {record.get('user_id')}  (role: {record.get('role')})")
    print(f"  question:   {record.get('question')}")
    print(f"  sql:        {record.get('sql')}")
    print(f"  reasoning:  {record.get('reasoning')}")
    print(f"  paused_at:  {record.get('paused_at')}")


def main():
    parser = argparse.ArgumentParser(description="List or check pending human-review escalations.")
    parser.add_argument("--thread-id", default=None, help="Check ONE specific thread_id's status, instead of listing everything.")
    args = parser.parse_args()

    if args.thread_id:
        record = get_pending(args.thread_id)
        if record:
            print(f"PENDING -- thread_id {args.thread_id!r} is still awaiting human review:\n")
            _print_record(record)
        else:
            print(f"thread_id {args.thread_id!r} is NOT pending -- "
                  f"either already resolved, or it never paused at all.")
        return

    records = list_all_pending()
    if not records:
        print("No pending escalations right now.")
        return

    print(f"{len(records)} pending escalation(s):\n")
    for record in records:
        _print_record(record)
        print()


if __name__ == "__main__":
    main()

"""
Human-readable view of what is currently paused for human review. It
reads only the escalation_tracker.py tracking layer (not LangGraph's
raw checkpoint keys) and either lists every pending escalation or, with
``--thread-id``, reports the status of one thread.

Usage:
    python scripts/list_pending_escalations.py                    # every pending escalation
    python scripts/list_pending_escalations.py --thread-id <id>   # check one specific thread
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "orchestration"))

from escalation_tracker import get_pending, list_all_pending


def _print_record(record: dict) -> None:
    """Print one pending-escalation record as an indented field block.

    Parameters
    ----------
    record : dict (required)
        A tracking record from ``escalation_tracker`` (``thread_id``,
        ``user_id``, ``role``, ``question``, ``sql``, ``reasoning``,
        ``paused_at``).

    Returns
    -------
    None
        Writes to stdout only.

    Example
    -------
    >>> _print_record(get_pending("t-1"))
    """
    print(f"  thread_id:  {record.get('thread_id')}")
    print(f"  user_id:    {record.get('user_id')}  (role: {record.get('role')})")
    print(f"  question:   {record.get('question')}")
    print(f"  sql:        {record.get('sql')}")
    print(f"  reasoning:  {record.get('reasoning')}")
    print(f"  paused_at:  {record.get('paused_at')}")


def main():
    """Parse arguments and either list all pending escalations or report
    one thread's status.

    Returns
    -------
    None
        Writes the result to stdout.

    Example
    -------
    >>> main()  # run as a script
    """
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

"""
resolve_escalation.py — the real entry point for "a human decided."

Deliberately a SEPARATE file from graph.py. graph.py defines structure
(nodes, edges, routing, the checkpointer); resolving a paused escalation
is a genuinely different concern -- it happens asynchronously, possibly
hours later, triggered by something entirely outside this process (an
email approve/reject link -- see Task 2 -- a UI action, or, for now, a
manual CLI run). Embedding that logic inside graph.py's own test block
would blur a line that shouldn't be blurred.

This imports the ALREADY-COMPILED `graph` object from graph.py -- since
graph.py's checkpointer is Redis-backed, this works correctly even
though this script has no memory of whatever process originally paused
the execution (proven for real in
scripts/test_redis_checkpoint_part2_resume.py).

Usage:
    python scripts/resolve_escalation.py --thread-id <id> --approve
    python scripts/resolve_escalation.py --thread-id <id> --reject --note "Looks suspicious, denied."
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "orchestration"))

from langgraph.types import Command
from graph import graph
from escalation_tracker import get_pending, clear_pending

sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "guardrail"))
from rejection_pattern import record_and_evaluate_rejection


def resolve_escalation(thread_id: str, approved: bool, reviewer_note: str = "") -> dict:
    """Resumes a paused escalation with a human's real decision. Returns
    the TRUE final state -- if approved, this continues all the way
    through cost_check to actual execution, not just a status label."""
    config = {"configurable": {"thread_id": thread_id}}

    pending_record = get_pending(thread_id)
    if pending_record is None:
        raise ValueError(
            f"thread_id {thread_id!r} is not in our pending-escalation tracker -- "
            f"either it was already resolved, or this ID never paused at all."
        )
    print(f">>> Found pending record: question={pending_record.get('question')!r}, "
          f"user_id={pending_record.get('user_id')!r}, paused_at={pending_record.get('paused_at')!r}")

    state_snapshot = graph.get_state(config)
    if not state_snapshot.next:
        raise ValueError(
            f"thread_id {thread_id!r} has a tracking record but no pending pause in the "
            f"graph itself -- inconsistent state, worth investigating directly."
        )

    decision_word = "APPROVED" if approved else "REJECTED"
    print(f">>> Resuming with human decision: {decision_word}"
          + (f" -- {reviewer_note!r}" if reviewer_note else ""))

    # Only a REJECTION is a rejection-pattern event -- an approval
    # correctly leads to real execution, never recorded here (matching
    # every other terminal point: only genuine rejections get recorded).
    if not approved:
        pattern_result = record_and_evaluate_rejection(
            user_id=pending_record.get("user_id", ""),
            reason_category="human_rejected",
            detail=reviewer_note or "Rejected by human reviewer (no note provided).",
        )
        print(f">>> Rejection recorded (category='human_rejected') -- "
              f"rejection_rate_score={pattern_result['rejection_rate_score']}, "
              f"diversity_score={pattern_result['diversity_score']}, "
              f"recent_rejection_count={pattern_result['recent_rejection_count']}")

    result = graph.invoke(
        Command(resume={"approved": approved, "reviewer_note": reviewer_note}),
        config=config,
    )

    clear_pending(thread_id)
    print(f">>> Tracking record cleared -- thread_id {thread_id!r} is no longer pending.")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resolve a paused human-escalation request.")
    parser.add_argument("--thread-id", required=True, help="The thread_id that paused.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--approve", action="store_true")
    group.add_argument("--reject", action="store_true")
    parser.add_argument("--note", default="", help="Optional reviewer note.")
    args = parser.parse_args()

    final_state = resolve_escalation(
        thread_id=args.thread_id,
        approved=args.approve,
        reviewer_note=args.note,
    )

    print(f"final_status: {final_state.get('final_status')!r}")
    print(f"final_message: {final_state.get('final_message')!r}")
    execution_result = final_state.get("execution_result")
    if execution_result and execution_result.get("success"):
        print(f"columns: {execution_result['columns']}")
        print(f"rows: {execution_result['rows']}")

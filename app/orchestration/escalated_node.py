"""
escalated_node — now a REAL pause, not a terminal message.

Reads from State: question, sql, role, user_id, retry_decision
Writes to State: final_status, final_message (only once actually resumed)

Design note, learned directly from the toy proof
(scripts/test_interrupt_mechanism.py): everything BEFORE the interrupt()
call in a node re-runs every time this node is entered (both the
original pause AND the eventual resume), because LangGraph cannot
literally jump into the middle of a Python function -- it re-executes
the node from the top, and interrupt() itself recognizes "we're
resuming this specific pause point" rather than pausing again.
Consequently: everything before interrupt() here is read-only (just
building a payload from State) -- no side effects, safe to run twice.
Only the code AFTER interrupt() -- which only ever runs once, on the
real resume -- produces the actual final outcome.
"""

from langgraph.types import interrupt


def escalated_node(state: dict) -> dict:
    review_payload = {
        "question": state["question"],
        "sql": state["sql"],
        "role": state["role"],
        "user_id": state["user_id"],
        "reasoning": state["retry_decision"].get("reasoning", ""),
    }

    human_response = interrupt(review_payload)

    if human_response.get("approved"):
        return {
            "final_status": "approved_by_human",
            "final_message": f"Query approved by human reviewer: {human_response.get('reviewer_note', '')}",
        }
    else:
        return {
            "final_status": "rejected_by_human",
            "final_message": f"Query rejected by human reviewer: {human_response.get('reviewer_note', '')}",
        }

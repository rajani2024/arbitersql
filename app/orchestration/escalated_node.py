"""
The graph node that pauses execution for human review. It builds a
review payload from State and calls LangGraph's ``interrupt()``, which
suspends the graph until a human resolution resumes it. It reads
``question``, ``sql``, ``role``, ``user_id`` and ``retry_decision`` from
State and, only once resumed, writes ``final_status`` and
``final_message``.

LangGraph re-executes a node from the top on resume rather than jumping
into the middle of the function, so everything before ``interrupt()``
runs on both the pause and the resume and must stay side-effect free
(here it only reads State); only the code after ``interrupt()`` runs
once, on the resume, and produces the final outcome.
"""

from langgraph.types import interrupt


def escalated_node(state: dict) -> dict:
    """Pause the graph for human review and, on resume, record the
    reviewer's decision.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``question``, ``sql``, ``role``,
        ``user_id`` and ``retry_decision``.

    Returns
    -------
    dict
        On resume, a State update with ``final_status``
        (``"approved_by_human"`` or ``"rejected_by_human"``) and
        ``final_message``. While paused the node yields an
        ``interrupt`` rather than returning.

    Example
    -------
    >>> escalated_node(state)  # resumed with {"approved": True, "reviewer_note": "ok"}
    {'final_status': 'approved_by_human', 'final_message': 'Query approved by human reviewer: ok'}
    """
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

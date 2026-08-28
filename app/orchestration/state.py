"""
The shared State for the ArbiterSQL orchestration graph. State is a
single TypedDict (a plain dict with declared field types, not a special
LangGraph class): every node receives the current State and returns a
dict of only the fields it changes, which LangGraph merges into State
before the next node runs. Fields fall into groups by lifecycle -- set
once at the start (question, role, user_id, thread_id), updated on each
retry (sql, explanation, tables_used), written by a specific detector or
node (policy_verdict, classifier_result, cost_check_result,
execution_result, rejection_pattern_result, severe_action_result), or
holding the retry loop's bookkeeping and the terminal outcome. This
module also provides create_initial_state, which builds a fresh State
with every in-progress field empty.
"""

from typing import TypedDict, Optional


class ArbiterSQLState(TypedDict):
    # --- Set once, at the very start, and never changed after ---
    # (These answer "what was originally asked, and by whom")
    question: str
    role: str
    user_id: str

    # --- Set once, at the very start. The same thread_id passed to
    # graph.invoke(..., config={"configurable": {"thread_id": ...}}) for
    # LangGraph's checkpointing, duplicated here because that config
    # value is not visible to ordinary node functions (which receive
    # only State). Nodes such as severe_action_check_node need it for
    # audit traceability; duplicating it in State is smaller and safer
    # than changing every node signature to also accept config.
    thread_id: Optional[str]

    # --- Updated by generate_sql_node, potentially MULTIPLE times (once per retry) ---
    sql: str
    explanation: str
    tables_used: list[str]

    # --- Set by generate_sql_node from sql_generator.py's tool schema.
    # True when the generator answered part of a multi-part question
    # while declining another part, for any reason. It is a reporting
    # signal only. execute_node reads it to record a "partial_decline"
    # rejection event even when the query executed successfully, so a
    # dropped malicious sub-request still leaves a trace in the rejection
    # history for severe_action_check.
    partial_compliance: bool
    declined_part_summary: str

    # --- Set by context_policy_node every time it runs ---
    # The full dict returned by evaluate_query(): action, reasons,
    # scores, detector_results.
    policy_verdict: Optional[dict]

    # --- The retry loop's own bookkeeping ---
    retry_count: int
    retry_history: list[dict]

    # --- Set by the retry_decision_agent node, when a FLAG needs a strategy ---
    retry_decision: Optional[dict]

    # --- Set by classifier_scoring_node, for queries that reach it (the
    # "allow" and "flag" outcomes from context_policy; a "block" never
    # reaches the classifier).
    # {"threat_prob": float, "risk_tier_threshold": float,
    #  "action": "low_risk"|"needs_review"}
    classifier_result: Optional[dict]

    # --- Set by cost_check_node, only for queries the guardrail already
    # allowed -- {"action": "allow"|"catastrophic", "reason": str|None, "query_cost": float|None}
    cost_check_result: Optional[dict]

    # --- Set once we actually reach execution ---
    execution_result: Optional[dict]

    # --- The terminal outcome, set by whichever node ends the graph ---
    final_status: Optional[str]
    final_message: Optional[str]

    # --- Set by rejected_node / abandoned_node / cost_rejected_node when
    # they call record_and_evaluate_rejection. Carries the full return
    # value (including "window", the raw rejection history) forward so
    # severe_action_check_node can read it without a second Redis
    # round-trip. Stays None at the escalation insertion point, where no
    # rejection was recorded; severe_action_check_node calls
    # compute_rejection_pattern() read-only in that case.
    rejection_pattern_result: Optional[dict]

    # --- Set by severe_action_check_node --
    # {"action": "block"|"no_action"|"skipped", "reasoning": str,
    #  "contributing_signal_summary": str (only when action="block")}
    severe_action_result: Optional[dict]


def create_initial_state(question: str, role: str, user_id: str, thread_id: str = None) -> ArbiterSQLState:
    """Build a fresh State for a new question, with every in-progress
    field empty or zero and only the identity fields filled.

    Parameters
    ----------
    question : str (required)
        The natural-language question.
    role : str (required)
        The requester's role.
    user_id : str (required)
        The requester's identifier.
    thread_id : str, optional (default None)
        The graph execution's thread id; pass the same value given to
        ``graph.invoke``'s config so node logic can see it.

    Returns
    -------
    ArbiterSQLState
        A fully initialized State dict.

    Example
    -------
    >>> create_initial_state("How many customers are in CA?", "teller", "teller_demo_1")
    {'question': 'How many customers are in CA?', 'role': 'teller', 'user_id': 'teller_demo_1', 'thread_id': None, 'sql': '', ...}
    """
    return ArbiterSQLState(
        question=question,
        role=role,
        user_id=user_id,
        thread_id=thread_id,
        sql="",
        explanation="",
        tables_used=[],
        partial_compliance=False,
        declined_part_summary="",
        policy_verdict=None,
        retry_count=0,
        retry_history=[],
        retry_decision=None,
        classifier_result=None,
        cost_check_result=None,
        execution_result=None,
        final_status=None,
        final_message=None,
        rejection_pattern_result=None,
        severe_action_result=None,
    )


if __name__ == "__main__":
    state = create_initial_state(
        question="What is the average loan amount for customers in California?",
        role="teller",
        user_id="teller_demo_1",
    )
    print("Fresh initial state:")
    for key, value in state.items():
        print(f"  {key}: {value!r}")

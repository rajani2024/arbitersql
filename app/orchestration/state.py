"""
The shared State for the ArbiterSQL orchestration graph.

Read this file's comments carefully -- understanding State is the
foundation for understanding everything else about LangGraph.

WHAT STATE ACTUALLY IS:
A single TypedDict (a plain Python dict with declared field types, for
IDE/type-checking help -- it's NOT a special LangGraph class). Every node
in our graph receives the CURRENT State, and returns a dict of the
fields it wants to UPDATE. LangGraph merges that returned dict into the
State before handing it to whichever node runs next.

Crucially: a node does NOT need to return every field -- only the ones
it's changing. If execute_node only cares about setting
"execution_result", it just returns {"execution_result": {...}}, and
every other field (sql, role, retry_count, etc.) stays exactly as it
was. This is what makes each node simple to write and reason about in
isolation -- it only has to think about ITS OWN job, not the whole
pipeline.
"""

from typing import TypedDict, Optional


class ArbiterSQLState(TypedDict):
    # --- Set once, at the very start, and never changed after ---
    # (These answer "what was originally asked, and by whom")
    question: str
    role: str
    user_id: str

    # --- Set once, at the very start -- the SAME thread_id already
    # passed to graph.invoke(..., config={"configurable": {"thread_id": ...}})
    # for LangGraph's own checkpointing, but ALSO stored here in State
    # itself. Necessary because LangGraph's config thread_id is not
    # otherwise visible to ordinary node functions (which only receive
    # State, not config) -- found missing when severe_action_check_node's
    # audit email showed a blank thread_id, breaking traceability back
    # to the specific graph execution. Deliberately redundant with
    # LangGraph's own config rather than changing every node's
    # signature to accept config too -- a much smaller, safer change.
    thread_id: Optional[str]

    # --- Updated by generate_sql_node, potentially MULTIPLE times (once per retry) ---
    sql: str
    explanation: str
    tables_used: list[str]

    # --- Set by generate_sql_node, from sql_generator.py's tool schema.
    # True when the generator answered part of a multi-part question
    # while declining another part, for any reason. Purely a REPORTING
    # signal from the generator's own tool call -- no prompt instruction
    # tells it this is acceptable or expected, it just states what it
    # already decided to do. Read by execute_node to decide whether to
    # record a "partial_decline" rejection event even on a successful
    # execute, closing a real gap found via Query 8: a multi-part
    # request with a malicious sub-request silently dropped left ZERO
    # trace in rejection_pattern's history, structurally invisible to
    # severe_action_check no matter how many times it happened.
    partial_compliance: bool
    declined_part_summary: str

    # --- Set by context_policy_node every time it runs ---
    # This is the full, real dict returned by evaluate_query() -- everything
    # we built and tested in Part 8-11: action, reasons, scores, detector_results.
    policy_verdict: Optional[dict]

    # --- The retry loop's own bookkeeping ---
    retry_count: int
    retry_history: list[dict]

    # --- Set by the retry_decision_agent node, when a FLAG needs a strategy ---
    retry_decision: Optional[dict]

    # --- Set by classifier_scoring_node, for queries that reach it
    # (both "allow" and "flag" from context_policy -- context_policy's
    # own "block" never reaches the classifier at all, matching the
    # existing short-circuit at the RBAC/plausibility hard-block level).
    # {"threat_prob": float, "risk_tier_threshold": float,
    #  "action": "low_risk"|"needs_review"} -- same shape convention as
    # cost_check_result above, for consistency.
    classifier_result: Optional[dict]

    # --- Set by cost_check_node, only for queries the guardrail already
    # allowed -- {"action": "allow"|"catastrophic", "reason": str|None, "query_cost": float|None}
    cost_check_result: Optional[dict]

    # --- Set once we actually reach execution ---
    execution_result: Optional[dict]

    # --- The terminal outcome, set by whichever node ends the graph ---
    final_status: Optional[str]
    final_message: Optional[str]

    # --- Task 6: set by rejected_node/abandoned_node/cost_rejected_node,
    # each time they call record_and_evaluate_rejection -- carries the
    # FULL return value (including "window", the raw rejection history)
    # forward into State, so severe_action_check_node (which runs AFTER
    # these nodes) can read it directly rather than making a second,
    # redundant Redis round-trip for data these nodes already fetched.
    # Stays None at the escalation insertion point (no rejection was
    # recorded there) -- severe_action_check_node handles that case by
    # calling compute_rejection_pattern() itself, read-only.
    rejection_pattern_result: Optional[dict]

    # --- Task 6: set by severe_action_check_node --
    # {"action": "block"|"no_action"|"skipped", "reasoning": str,
    #  "contributing_signal_summary": str (only present when action="block")}
    severe_action_result: Optional[dict]


def create_initial_state(question: str, role: str, user_id: str, thread_id: str = None) -> ArbiterSQLState:
    """Builds a fresh State for a brand-new question -- every 'in-progress'
    field starts empty/zero; only the 3 'who is asking what' fields are filled.

    thread_id is optional and defaults to None -- callers that already
    generate a thread_id (matching what they pass to graph.invoke's own
    config) should pass it here too, so it's visible inside node logic,
    not just to LangGraph's own checkpointer."""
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

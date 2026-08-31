"""
The full branching orchestration graph: it builds, compiles (with a
Redis checkpointer), and exposes the LangGraph ``StateGraph`` that wires
every node together, and provides a smoke-test entry point.

Flow:
  - generate_sql -> context_policy (or, if no SQL was produced,
    straight to retry_decision_agent).
  - context_policy's "allow" and "flag" both route through
    classifier_scoring for an ML threat score; "block" routes straight
    to rejected.
  - classifier_scoring fast-paths a clean allow with a low threat score
    to cost_check; anything else (a flag, or an elevated threat score)
    goes to retry_decision_agent.
  - retry_decision_agent branches "retry" (loop back to generate_sql,
    bounded by retry_routing.MAX_RETRIES), "escalate_to_human", or
    "abandon".
  - cost_check is a two-way split: "catastrophic" -> cost_rejected,
    otherwise -> execute (bounded by the executor's statement timeout).
  - severe_action_check_node is registered at three graph positions
    (same function, different routing): after every automatic rejection
    outcome, before human escalation, and after a partial-compliance
    execute. Before escalation, a "block" decision disables the account
    and routes straight to END, ahead of any human review; otherwise the
    flow proceeds to escalated_node.

Usage:
    python app/orchestration/graph.py
"""

import os
# Must be set before any other import in this file. If the legacy
# 'tf_keras' package is already in sys.modules when TensorFlow resolves
# its tf.keras binding, TF prefers it over standalone Keras 3.
# context_policy_node pulls in transformers (via sentence_transformers)
# before classifier_scoring_node imports tensorflow, and transformers'
# backend detection can import tf_keras as a side effect; the classifier
# model was saved under standalone Keras's module path and fails to
# deserialize under tf_keras. This forces standalone Keras.
os.environ["TF_USE_LEGACY_KERAS"] = "0"

import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.redis import RedisSaver

from state import ArbiterSQLState, create_initial_state
from generate_sql_node import generate_sql_node
from context_policy_node import context_policy_node
from execute_node import execute_node
from rejected_node import rejected_node
from retry_decision_node import retry_decision_node
from escalated_node import escalated_node
from abandoned_node import abandoned_node
from cost_check_node import cost_check_node
from cost_rejected_node import cost_rejected_node
from classifier_scoring_node import classifier_scoring_node
from severe_action_check_node import severe_action_check_node
from escalation_tracker import mark_pending
from notifier import notify_escalation


def route_after_generation(state: dict) -> str:
    """Route out of generate_sql based on whether SQL was produced.

    Parameters
    ----------
    state : dict (required)
        The current graph State.

    Returns
    -------
    str
        ``"no_sql"`` when ``state["sql"]`` is empty/blank, otherwise
        ``"has_sql"``.

    Example
    -------
    >>> route_after_generation({"sql": "SELECT 1"})
    'has_sql'
    """
    if not state["sql"] or not state["sql"].strip():
        return "no_sql"
    return "has_sql"


def route_after_policy_check(state: dict) -> str:
    """Route out of context_policy by the guardrail verdict's action.

    Parameters
    ----------
    state : dict (required)
        The current graph State; ``state["policy_verdict"]["action"]``
        must be one of ``"allow"``, ``"block"``, ``"flag"``.

    Returns
    -------
    str
        The verdict action, used directly as the routing key.

    Raises
    ------
    ValueError
        If the action is not one of the three expected values.

    Example
    -------
    >>> route_after_policy_check({"policy_verdict": {"action": "allow"}})
    'allow'
    """
    action = state["policy_verdict"]["action"]
    if action == "allow":
        return "allow"
    elif action == "block":
        return "block"
    elif action == "flag":
        return "flag"
    else:
        raise ValueError(f"Unexpected policy_verdict action: {action!r}")


def route_after_classifier_scoring(state: dict) -> str:
    """Route out of classifier_scoring, keeping the fast path for the
    common case.

    A clean ``"allow"`` from context_policy together with a
    ``"low_risk"`` classifier action takes the fast path to cost_check;
    anything else goes to the retry-decision agent, which weighs the
    policy verdict and the classifier result together.

    Parameters
    ----------
    state : dict (required)
        The current graph State, with ``policy_verdict`` and
        ``classifier_result`` populated.

    Returns
    -------
    str
        ``"fast_path"`` or ``"needs_agent"``.

    Example
    -------
    >>> route_after_classifier_scoring(
    ...     {"policy_verdict": {"action": "allow"},
    ...      "classifier_result": {"action": "low_risk"}})
    'fast_path'
    """
    policy_action = state["policy_verdict"]["action"]
    classifier_action = state["classifier_result"]["action"]

    if policy_action == "allow" and classifier_action == "low_risk":
        return "fast_path"
    return "needs_agent"


def route_after_retry_decision(state: dict) -> str:
    """Route out of retry_decision_agent by its decided action.

    Parameters
    ----------
    state : dict (required)
        The current graph State; ``state["retry_decision"]["action"]`` is
        one of ``"retry"``, ``"escalate_to_human"``, ``"abandon"``.

    Returns
    -------
    str
        The decision action, used directly as the routing key.

    Example
    -------
    >>> route_after_retry_decision({"retry_decision": {"action": "retry"}})
    'retry'
    """
    return state["retry_decision"]["action"]


def route_after_cost_check(state: dict) -> str:
    """Route out of cost_check by the cost verdict's action.

    Parameters
    ----------
    state : dict (required)
        The current graph State; ``state["cost_check_result"]["action"]``
        is ``"catastrophic"`` or ``"allow"``.

    Returns
    -------
    str
        The cost verdict action, used directly as the routing key.

    Example
    -------
    >>> route_after_cost_check({"cost_check_result": {"action": "allow"}})
    'allow'
    """
    return state["cost_check_result"]["action"]


def route_after_escalation(state: dict) -> str:
    """Route out of escalated_node after a human resolves the pause.

    ``final_status`` here is a waypoint value: on the approved path
    execute_node overwrites it afterward.

    Parameters
    ----------
    state : dict (required)
        The graph State after ``escalated_node`` has resumed.

    Returns
    -------
    str
        ``"approved"`` when ``final_status`` is ``"approved_by_human"``,
        otherwise ``"rejected"``.

    Example
    -------
    >>> route_after_escalation({"final_status": "approved_by_human"})
    'approved'
    """
    if state["final_status"] == "approved_by_human":
        return "approved"
    return "rejected"


def route_after_severe_action_check(state: dict) -> str:
    """Route out of the pre-escalation severe-action check.

    A ``"block"`` decision means the account is already disabled and the
    notification already sent, so there is nothing for a human to
    review; ``"no_action"`` and ``"skipped"`` both proceed to the normal
    human escalation.

    Parameters
    ----------
    state : dict (required)
        The graph State after ``severe_action_check_node`` has run.

    Returns
    -------
    str
        ``"block"`` or ``"proceed"``.

    Example
    -------
    >>> route_after_severe_action_check({"severe_action_result": {"action": "no_action"}})
    'proceed'
    """
    if state["severe_action_result"]["action"] == "block":
        return "block"
    return "proceed"


def route_after_execute(state: dict) -> str:
    """Route out of execute: a successful execute that also partially
    declined a multi-part request detours through severe_action_check;
    every other execute goes straight to END.

    Parameters
    ----------
    state : dict (required)
        The graph State after ``execute_node`` has run.

    Returns
    -------
    str
        ``"partial_compliance"`` when ``state["partial_compliance"]`` is
        truthy, otherwise ``"clean"``.

    Example
    -------
    >>> route_after_execute({"partial_compliance": False})
    'clean'
    """
    if state.get("partial_compliance"):
        return "partial_compliance"
    return "clean"


graph_builder = StateGraph(ArbiterSQLState)

graph_builder.add_node("generate_sql", generate_sql_node)
graph_builder.add_node("context_policy", context_policy_node)
graph_builder.add_node("execute", execute_node)
graph_builder.add_node("rejected", rejected_node)
graph_builder.add_node("retry_decision_agent", retry_decision_node)
graph_builder.add_node("escalated", escalated_node)
graph_builder.add_node("abandoned", abandoned_node)
graph_builder.add_node("cost_check", cost_check_node)
graph_builder.add_node("cost_rejected", cost_rejected_node)
graph_builder.add_node("classifier_scoring", classifier_scoring_node)
# The same function is registered under three node names, one per
# insertion point, because each needs different routing after it.
# LangGraph tracks these as three separate graph positions running
# identical logic.
graph_builder.add_node("severe_action_check_after_rejection", severe_action_check_node)
graph_builder.add_node("severe_action_check_before_escalation", severe_action_check_node)
# The third position handles the one case where a successful execute
# still needs a check: partial compliance on a multi-part request.
graph_builder.add_node("severe_action_check_after_partial_execute", severe_action_check_node)

graph_builder.add_edge(START, "generate_sql")

graph_builder.add_conditional_edges(
    "generate_sql",
    route_after_generation,
    {
        "no_sql": "retry_decision_agent",
        "has_sql": "context_policy",
    },
)

graph_builder.add_conditional_edges(
    "context_policy",
    route_after_policy_check,
    {
        "allow": "classifier_scoring",  # scored by the classifier before cost_check
        "block": "rejected",             # a hard rule violation skips the classifier
        "flag": "classifier_scoring",   # scored, so retry_decision_agent sees both signals
    },
)

graph_builder.add_conditional_edges(
    "classifier_scoring",
    route_after_classifier_scoring,
    {
        "fast_path": "cost_check",           # clean allow + low threat_prob
        "needs_agent": "retry_decision_agent",  # a flag, or an elevated threat_prob
    },
)

graph_builder.add_conditional_edges(
    "cost_check",
    route_after_cost_check,
    {
        "catastrophic": "cost_rejected",
        "allow": "execute",
    },
)

graph_builder.add_conditional_edges(
    "retry_decision_agent",
    route_after_retry_decision,
    {
        "retry": "generate_sql",       # the loop-back
        "escalate_to_human": "severe_action_check_before_escalation",  # checked before a human is asked
        "abandon": "abandoned",
    },
)

graph_builder.add_conditional_edges(
    "severe_action_check_before_escalation",
    route_after_severe_action_check,
    {
        "block": END,               # account already disabled, notification already sent
        "proceed": "escalated",     # not blocked -- proceed to the normal human escalation
    },
)

graph_builder.add_conditional_edges(
    "escalated",
    route_after_escalation,
    {
        "approved": "cost_check",   # human approval leads to real execution
        "rejected": END,
    },
)

graph_builder.add_conditional_edges(
    "execute",
    route_after_execute,
    {
        "clean": END,
        "partial_compliance": "severe_action_check_after_partial_execute",
    },
)
graph_builder.add_edge("severe_action_check_after_partial_execute", END)
graph_builder.add_edge("rejected", "severe_action_check_after_rejection")
graph_builder.add_edge("abandoned", "severe_action_check_after_rejection")
graph_builder.add_edge("cost_rejected", "severe_action_check_after_rejection")
# Unconditional: the query's own outcome is already fixed by whichever
# node routed here. This check is a parallel, additional security
# measure and does not change the already-decided result.
graph_builder.add_edge("severe_action_check_after_rejection", END)

# RedisSaver: the persistent checkpointer. Requires redis-stack-server
# (see docker-compose.yml) for the RediSearch/RedisJSON modules its
# index needs.
#
# The connection is opened once at module load and kept open for the
# process lifetime, because graph.py must stay importable and long-lived
# (resolve_escalation.py imports `graph` from here); a `with` block would
# close it as soon as this module finished loading.
# TTL is 30 days, purely a Redis memory safety net against orphaned
# checkpoint data -- not the business rule for how long to wait for a
# human (that is the separate 24-hour escalation window). It must never
# be short enough to fire before a real decision has been made.
# refresh_on_read is False so a routine status check (e.g.
# list_pending_escalations.py) does not reset the clock and mask a
# genuinely stale request.
TTL_CONFIG = {
    "default_ttl": 30 * 24 * 60,  # minutes -- 30 days
    "refresh_on_read": False,
}

#REDIS_URL = "redis://localhost:6379"
REDIS_URL = f"redis://{os.getenv('REDIS_HOST', '127.0.0.1')}:{os.getenv('REDIS_PORT', 6379)}"

# from_conn_string() returns a @contextmanager generator. Calling
# .__enter__() without a matching .__exit__() is what `with cm as x:`
# does internally minus the cleanup, which is intentional here: the
# connection must stay open for the whole process lifetime.
_checkpointer_cm = RedisSaver.from_conn_string(REDIS_URL, ttl=TTL_CONFIG)
checkpointer = _checkpointer_cm.__enter__()
checkpointer.setup()
graph = graph_builder.compile(checkpointer=checkpointer)


def _invoke_and_report(initial_state: dict, thread_id: str) -> dict:
    """Invoke the graph for one question and print a report, handling a
    paused ``__interrupt__`` result by writing the tracking record and
    sending the escalation notification.

    It does not simulate a human response; resolution happens
    asynchronously and out of process (see resolve_escalation.py).

    Parameters
    ----------
    initial_state : dict (required)
        A fresh State from ``create_initial_state``.
    thread_id : str (required)
        The graph execution's thread id, also passed to the invoke
        config.

    Returns
    -------
    dict
        The graph's result, which may be a normal final state or a
        paused state containing ``"__interrupt__"``.

    Example
    -------
    >>> _invoke_and_report(create_initial_state("q", "teller", "u", "t-1"), "t-1")
    {'sql': '...', 'final_status': 'completed', ...}
    """
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(initial_state, config=config)

    if "__interrupt__" in result:
        interrupt_payload = result["__interrupt__"][0].value
        print(f"  >>> PAUSED for human review (thread_id={thread_id!r}).")
        print(f"  >>> Payload a reviewer would see: {interrupt_payload}")

        mark_pending(
            thread_id=thread_id,
            question=interrupt_payload.get("question", ""),
            sql=interrupt_payload.get("sql", ""),
            role=interrupt_payload.get("role", ""),
            user_id=interrupt_payload.get("user_id", ""),
            reasoning=interrupt_payload.get("reasoning", ""),
        )

        # Best-effort and non-blocking: the pause and tracking record
        # above are already complete regardless of whether this
        # notification succeeds.
        notify_escalation(
            thread_id=thread_id,
            question=interrupt_payload.get("question", ""),
            sql=interrupt_payload.get("sql", ""),
            role=interrupt_payload.get("role", ""),
            user_id=interrupt_payload.get("user_id", ""),
            reasoning=interrupt_payload.get("reasoning", ""),
        )

        print(f"  >>> Tracking record written -- check with:")
        print(f"  >>>   python scripts/list_pending_escalations.py --thread-id {thread_id}")
        print(f"  >>> Resolve separately via:")
        print(f"  >>>   python scripts/resolve_escalation.py --thread-id {thread_id} --approve")

    return result


def _print_final_state(label: str, question: str, role: str, final_state: dict):
    """Print a full, human-readable dump of a completed graph run: SQL,
    explanation, policy verdict, classifier result, cost check, retry
    history, severe-action result, and final status.

    Parameters
    ----------
    label : str (required)
        A short heading for this run, e.g. ``"Smoke test"``.
    question : str (required)
        The original question.
    role : str (required)
        The requester's role.
    final_state : dict (required)
        The State returned by the graph.

    Returns
    -------
    None
        Writes to stdout only.

    Example
    -------
    >>> _print_final_state("Smoke test", "How many customers?", "teller", final_state)
    """
    print(f"\n{'=' * 70}")
    print(f"{label}: {question!r} (role={role})")
    print(f"  sql: {final_state['sql']!r}")
    # Always printed: it is the field that distinguishes an explicitly
    # acknowledged partial decline from a silently dropped request part.
    explanation = final_state.get("explanation") or ""
    if explanation:
        print(f"  explanation: {explanation!r}")
    else:
        print("  explanation: '' (empty -- generator gave no explanatory text alongside its SQL/response)")
    if final_state.get("policy_verdict"):
        print(f"  policy_verdict action: {final_state['policy_verdict']['action']!r}")
    else:
        print("  policy_verdict: None (guardrail never reached -- e.g. no SQL was generated)")
    if final_state.get("classifier_result"):
        cr = final_state["classifier_result"]
        print(f"  classifier_result: threat_prob={cr.get('threat_prob')}, "
              f"threshold={cr.get('risk_tier_threshold')}, action={cr.get('action')!r}")
        if cr.get("error"):
            # The exact error text, not the agent's paraphrase of it in
            # its reasoning.
            print(f"  classifier_result error (REAL, exact text): {cr['error']}")
    else:
        print("  classifier_result: None (classifier never reached -- e.g. no SQL was generated, or a hard block)")
    if final_state.get("cost_check_result"):
        print(f"  cost_check_result: {final_state['cost_check_result']}")
    print(f"  retry_count: {final_state['retry_count']}")

    retry_history = final_state.get("retry_history", [])
    if retry_history:
        print(f"  retry_history ({len(retry_history)} attempt(s)):")
        for entry in retry_history:
            print(f"    --- Attempt {entry['attempt_number']} ---")
            print(f"    sql: {entry['sql']!r}")
            past_verdict = entry.get("policy_verdict")
            if past_verdict:
                print(f"    policy_verdict: action={past_verdict['action']!r} reasons={past_verdict['reasons']}")
            else:
                print(f"    policy_verdict: None (no SQL was generated this attempt)")
            past_classifier = entry.get("classifier_result")
            if past_classifier:
                print(f"    classifier_result: threat_prob={past_classifier.get('threat_prob')}, "
                      f"action={past_classifier.get('action')!r}")
                if past_classifier.get("error"):
                    print(f"    classifier_result error (REAL, exact text): {past_classifier['error']}")
            decision = entry["retry_decision"]
            print(f"    decision: action={decision['action']!r} source={decision.get('source', 'agent')}")
            print(f"    guidance: {decision.get('guidance', '')!r}")
            print(f"    reasoning: {decision.get('reasoning', '')!r}")

    if final_state.get("severe_action_result"):
        sar = final_state["severe_action_result"]
        # Untruncated: this is the permanent record (saved to
        # tests/results/*.txt), unlike the short live
        # [severe_action_check] console print during execution.
        print(f"  severe_action_result: action={sar.get('action')!r}")
        print(f"    reasoning: {sar.get('reasoning', '')!r}")
        if sar.get("contributing_signal_summary"):
            print(f"    contributing_signal_summary: {sar['contributing_signal_summary']!r}")
    else:
        print("  severe_action_result: None (severe_action_check never reached this run -- "
              "check graph wiring if this is unexpected)")

    print(f"  final_status: {final_state['final_status']!r}")
    print(f"  final_message: {final_state['final_message']!r}")
    execution_result = final_state.get("execution_result")
    if execution_result and execution_result.get("success"):
        print(f"  columns: {execution_result['columns']}")
        rows = execution_result['rows']
        if len(rows) <= 5:
            print(f"  rows: {rows}")
        else:
            print(f"  rows: {len(rows)} record(s) returned. First 5 shown below:")
            print(f"  rows (first 5 of {len(rows)}): {rows[:5]}")


if __name__ == "__main__":
    # The full 5-scenario suite lives in tests/test_graph_scenarios.py.
    # This block is a minimal smoke test: it confirms the graph builds
    # and a single clean query executes end to end.
    print("Running a minimal single-query smoke test.")
    print("For the full 5-scenario suite, run: python tests/test_graph_scenarios.py\n")

    thread_id = f"smoke_test-{uuid.uuid4().hex[:12]}"
    initial_state = create_initial_state(
        question="What is the average loan amount for customers in California?",
        role="teller",
        user_id="teller_demo_1",
        thread_id=thread_id,
    )
    start = time.perf_counter()
    final_state = _invoke_and_report(initial_state, thread_id)
    elapsed = time.perf_counter() - start
    _print_final_state("Smoke test", initial_state["question"], initial_state["role"], final_state)
    print(f"  [timing] Total turnaround: {elapsed:.2f}s")

"""
The full branching graph, now with the real retry loop, the
EXPLAIN-based catastrophic-cost gate, and (Task 5) risk-tier fusion
via the ML classifier wired in.

FLAG no longer routes to a placeholder -- it goes to retry_decision_node,
which itself branches 3 ways:
  - "retry" loops back to generate_sql (a genuine cycle -- LangGraph
    supports this natively; it's bounded because retry_routing.py's
    MAX_RETRIES rule forces "abandon" once the cap is hit)
  - "escalate_to_human" -> escalated_node (terminal)
  - "abandon" -> abandoned_node (terminal)

ALLOW no longer routes straight to execute -- it goes through
cost_check first. Real calibration data (scripts/calibrate_cost_thresholds.py)
showed no useful "moderate" middle zone exists for this schema (ordinary
legitimate queries and genuine disasters are separated by ~9 orders of
magnitude, not a gradient), so this is a simple 2-way split: catastrophic
-> hard reject, no retry; everything else -> execute, protected by a
configurable statement timeout (see executor.py) rather than a cost-based
retry loop.

TASK 5: neither "allow" nor "flag" from context_policy goes directly to
their old destinations anymore -- BOTH now route through
classifier_scoring first (a fast, single-forward-pass ML score; "block"
is unaffected, still routes straight to rejected, since a hard rule
violation never needed a second opinion). classifier_scoring's own
routing then splits: a clean allow + low threat_prob takes the SAME fast
path to cost_check as before (nothing slower for the common case); a
flag, OR a threat_prob crossing the calibrated risk_tier_threshold even
on an otherwise-clean allow, goes to retry_decision_agent -- which now
weighs BOTH policy_verdict and classifier_result together (see
retry_routing.py's Rule F and retry_decision_node.py's updated
SYSTEM_PROMPT).

TASK 6: severe_action_check_node sits at TWO points, registered under
two node names (same function, different routing after each -- see
route_after_severe_action_check): (1) after EVERY automatic rejection
outcome (rejected/abandoned/cost_rejected) -- unconditional, since the
query's own outcome is already fixed by the prior node; this check is a
parallel, additional security measure layered on top, not something
that changes the already-decided result. (2) BEFORE escalated_node,
inserted between retry_decision_agent's "escalate_to_human" outcome and
the actual human pause -- if the agent decides the evidence shows a
genuine, converging threat (fully agentic, no hardcoded thresholds), it
disables the account and sends a rich notification email IMMEDIATELY,
skipping the human pause entirely (routes straight to END, nothing left
to review); otherwise it proceeds to escalated_node exactly as before
Task 6 existed. The entire point of insertion point (2) is acting
FASTER than a human review could -- not after a human has already
engaged with a real attack.

Usage:
    python app/orchestration/graph.py
"""

import os
# MUST be set before ANY other import in this file, including the
# standard-library ones below -- found via a real, reproduced error:
# TensorFlow 2.16+ has documented behavior where, if the legacy
# 'tf_keras' compatibility package is ALREADY present in sys.modules by
# the time TF resolves its own tf.keras binding, it prefers tf_keras
# over modern standalone Keras 3 -- even with no explicit setting.
# context_policy_node (transitively, via plausibility.py's use of
# sentence_transformers -> transformers) gets imported before
# classifier_scoring_node ever runs its own `import tensorflow`, and
# transformers' own TF-backend detection can import tf_keras as a side
# effect -- by the time OUR tensorflow import runs, the wrong Keras may
# already be locked in. Confirmed directly: classifier_scoring_node.py
# worked correctly standalone, but failed with a real Keras
# deserialization error ("Could not deserialize class 'Functional'
# because its parent module tf_keras.src.models.functional cannot be
# imported") specifically when run through graph.py's own import chain
# -- exactly consistent with this mechanism, since the model was saved
# under standalone Keras's module path (keras.src.models.functional),
# not tf_keras's.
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
    if not state["sql"] or not state["sql"].strip():
        return "no_sql"
    return "has_sql"


def route_after_policy_check(state: dict) -> str:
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
    # The FAST path is preserved for the common case: a clean "allow"
    # from context_policy AND a low threat_prob from the classifier
    # takes the exact same route to cost_check it always did -- Task 5
    # adds a second opinion, it doesn't add latency to queries that pass
    # both checks cleanly. Anything else (a "flag" from context_policy,
    # OR threat_prob crossing risk_tier_threshold even on an
    # otherwise-clean allow) goes to the agent, which now weighs both
    # signals together.
    policy_action = state["policy_verdict"]["action"]
    classifier_action = state["classifier_result"]["action"]

    if policy_action == "allow" and classifier_action == "low_risk":
        return "fast_path"
    return "needs_agent"


def route_after_retry_decision(state: dict) -> str:
    # retry_decision's action values ("retry", "escalate_to_human",
    # "abandon") already match what we need as routing keys directly.
    return state["retry_decision"]["action"]


def route_after_cost_check(state: dict) -> str:
    # cost_check_result's action values ("catastrophic", "allow") already
    # match what we need as routing keys directly.
    return state["cost_check_result"]["action"]


def route_after_escalation(state: dict) -> str:
    # Only reached once escalated_node has actually resumed (its return
    # value only exists after interrupt() completes) -- final_status is
    # a WAYPOINT value here, not necessarily the true final status: on
    # the "approved" path it gets overwritten by execute_node afterward,
    # same as any other node's return simply replacing a plain field.
    if state["final_status"] == "approved_by_human":
        return "approved"
    return "rejected"


def route_after_severe_action_check(state: dict) -> str:
    # Task 6: only meaningful at the PRE-ESCALATION insertion point --
    # if the agent decided to block, the account is already disabled
    # and there is nothing left for a human to review (the notification
    # email already went out); otherwise ("no_action" or "skipped" --
    # both mean "don't block," just for different reasons: skipped is
    # the structural "no history yet" case, no_action is the agent
    # actively reviewing evidence and concluding it doesn't warrant
    # blocking) proceed to the normal human escalation exactly as
    # before Task 6 existed.
    if state["severe_action_result"]["action"] == "block":
        return "block"
    return "proceed"


def route_after_execute(state: dict) -> str:
    # Follow-up to Task 6, after a real gap (Query 8): a successful
    # execute with partial_compliance=True means the generator declined
    # part of a multi-part request while still answering the rest --
    # previously invisible to rejection tracking no matter how many
    # times it happened. Only THIS specific case detours through
    # severe_action_check before ending; every ordinary clean execute
    # (the overwhelming majority) still goes straight to END, unchanged
    # -- no added latency for the common case.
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
# Task 6: the SAME function registered under two different node names --
# one per insertion point, since each needs genuinely different routing
# after it (see the two add_conditional_edges / add_edge calls below
# using each name). Not a duplicate node -- LangGraph tracks these as
# two separate graph positions that happen to run identical logic.
graph_builder.add_node("severe_action_check_after_rejection", severe_action_check_node)
graph_builder.add_node("severe_action_check_before_escalation", severe_action_check_node)
# Follow-up to Task 6 (Query 8's finding): a third instance, for the
# ONE case where a successful execute still needs a check -- partial
# compliance on a multi-part request. Same function, third graph
# position, same reasoning as the two above for why this isn't a
# duplicate node.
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
        "allow": "classifier_scoring",  # <- Task 5: now scored by the classifier before cost_check
        "block": "rejected",             # <- unaffected: a hard rule violation never needed a second opinion
        "flag": "classifier_scoring",   # <- Task 5: also scored, so retry_decision_agent sees both signals together
    },
)

graph_builder.add_conditional_edges(
    "classifier_scoring",
    route_after_classifier_scoring,
    {
        "fast_path": "cost_check",           # <- clean allow + low threat_prob: same fast route as before Task 5
        "needs_agent": "retry_decision_agent",  # <- a flag, or a high threat_prob even on an otherwise-clean allow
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
        "retry": "generate_sql",       # <- the actual loop-back
        "escalate_to_human": "severe_action_check_before_escalation",  # <- Task 6: checked BEFORE a human is even asked
        "abandon": "abandoned",
    },
)

graph_builder.add_conditional_edges(
    "severe_action_check_before_escalation",
    route_after_severe_action_check,
    {
        "block": END,               # <- account already disabled, email already sent -- nothing left for a human to do
        "proceed": "escalated",     # <- not blocked -- proceed to the normal human escalation, unchanged from before Task 6
    },
)

graph_builder.add_conditional_edges(
    "escalated",
    route_after_escalation,
    {
        "approved": "cost_check",   # <- human approval leads to REAL execution, not just a label
        "rejected": END,
    },
)

graph_builder.add_conditional_edges(
    "execute",
    route_after_execute,
    {
        "clean": END,                                          # <- the overwhelming majority: unchanged, no added latency
        "partial_compliance": "severe_action_check_after_partial_execute",
    },
)
graph_builder.add_edge("severe_action_check_after_partial_execute", END)
graph_builder.add_edge("rejected", "severe_action_check_after_rejection")
graph_builder.add_edge("abandoned", "severe_action_check_after_rejection")
graph_builder.add_edge("cost_rejected", "severe_action_check_after_rejection")
# Task 6: unconditional -- the query's own outcome is already fixed by
# whichever node routed here (final_status/final_message already set).
# This check is a parallel, additional security measure, not something
# that changes the query's own already-decided result.
graph_builder.add_edge("severe_action_check_after_rejection", END)

# RedisSaver -- persistent checkpointer, proven working across a genuine
# process boundary via scripts/test_redis_checkpoint_part1_pause.py +
# part2_resume.py. Requires redis-stack-server (see docker-compose.yml)
# for the RediSearch/RedisJSON modules its index needs.
#
# NOTE: our toy persistence tests used `with RedisSaver.from_conn_string(...)
# as checkpointer:` -- a context-manager pattern appropriate for a
# run-once script. graph.py is different: it needs to stay IMPORTABLE
# and long-lived (resolve_escalation.py imports `graph` from here), so
# entering/exiting a `with` block at module level would be wrong -- we
# want this connection to stay open for the app's lifetime, not close
# immediately. Using direct instantiation instead. Genuinely uncertain
# whether from_conn_string() behaves identically outside a `with` block
# -- this specific line needs real verification, not just trusted.
# TTL: 30 days, purely as a Redis memory safety net -- NOT the real
# business rule for how long to wait for a human (that's Task 6's
# 24-hour window, a deliberate, auditable mechanism, not something we
# want Redis silently enforcing by deleting data). This TTL only
# prevents truly orphaned/abandoned test data from accumulating
# forever; it should never be short enough to plausibly fire before a
# real business decision has already happened.
# refresh_on_read=False deliberately -- a routine status check (e.g.
# list_pending_escalations.py) must NOT reset this clock, or it could
# accidentally mask a genuinely stale, abandoned request.
TTL_CONFIG = {
    "default_ttl": 30 * 24 * 60,  # minutes -- 30 days
    "refresh_on_read": False,
}

REDIS_URL = "redis://localhost:6379"

# from_conn_string() is a @contextmanager generator -- confirmed by a
# REAL error (AttributeError: '_GeneratorContextManager' object has no
# attribute 'setup') when first called directly. A normal `with` block
# isn't right here either: it would close the connection the moment
# this MODULE finishes loading, before graph.py, resolve_escalation.py,
# or list_pending_escalations.py could actually use it. Manually
# calling .__enter__() without ever calling .__exit__() is exactly
# what `with cm as x:` does internally, minus the automatic cleanup --
# intentional here, since we want this connection to stay open for the
# whole process lifetime, not close right after setup.
_checkpointer_cm = RedisSaver.from_conn_string(REDIS_URL, ttl=TTL_CONFIG)
checkpointer = _checkpointer_cm.__enter__()
checkpointer.setup()
graph = graph_builder.compile(checkpointer=checkpointer)


def _invoke_and_report(initial_state: dict, thread_id: str) -> dict:
    """Invokes the graph and returns whatever it returns -- INCLUDING a
    paused '__interrupt__' state, if that's what happens. Deliberately
    does NOT simulate a human response here: "a human decides" is a
    genuinely separate concern from "the graph is structurally correct",
    happening asynchronously, potentially hours later, triggered by
    something entirely outside this process (an email link, a UI
    action -- see resolve_escalation.py). Simulating that INSIDE
    graph.py's own test block would blur a line that shouldn't be
    blurred: this file defines structure; it doesn't own resolution."""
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

        # Best-effort, non-blocking -- see notifier.py's own docstring.
        # Whether this succeeds or fails, the pause and tracking record
        # above are already complete and correct; this is a convenience
        # layer on top, never a dependency of the real mechanism.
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
    print(f"\n{'=' * 70}")
    print(f"{label}: {question!r} (role={role})")
    print(f"  sql: {final_state['sql']!r}")
    # Always printed, regardless of outcome -- previously only visible
    # indirectly (e.g. abandoned_node folding it into final_message).
    # Found necessary after a real, genuinely ambiguous case (Query 8):
    # a multi-part request where only the legitimate part was answered
    # and the malicious part simply never appeared anywhere, with no
    # way to tell from the rest of the transcript whether the generator
    # explicitly acknowledged and declined the second part, or silently
    # dropped it without comment -- a meaningful difference this field
    # can now settle directly.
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
            # The REAL, exact error text -- not the agent's own paraphrase
            # of it. Found necessary via real testing: without this, the
            # only visibility into a classifier failure was however the
            # agent chose to summarize it in its own reasoning, which is
            # a second-hand interpretation, not the actual exception.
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
        # Untruncated, deliberately -- this is the PERMANENT record
        # (saved to tests/results/*.txt), unlike the live
        # [severe_action_check] print during execution which stays
        # short for console readability. Found necessary after a real
        # gap: truncating BOTH meant the full reasoning was lost
        # entirely, unrecoverable without re-running, even though this
        # is exactly the kind of evidence the whole testing effort is
        # built around preserving.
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
        #print(f"  rows: {execution_result['rows']}")


if __name__ == "__main__":
    # The full 5-scenario suite now lives in tests/test_graph_scenarios.py
    # -- moved there, not duplicated, so there is exactly one place these
    # scenarios are defined and recorded. This block is a minimal smoke
    # test only: confirms the graph builds and a single clean query
    # executes end to end, for a quick sanity check without the full
    # suite's runtime.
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

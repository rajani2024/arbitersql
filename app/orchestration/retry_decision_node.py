"""
The retry-decision graph node: it decides what happens to a flagged (or
SQL-less) query -- retry, escalate to a human, or abandon. It first
tries the deterministic fast path in retry_routing.route_retry_decision;
only when that returns ``handled=False`` does it make a real Claude
call, presenting the full context (question, SQL, guardrail reasons and
scores, classifier assessment, and prior attempts) and letting the
model pick one of three tools. It reads ``question``, ``sql``, ``role``,
``policy_verdict``, ``classifier_result``, ``retry_count``,
``retry_history`` and ``explanation`` from State, and writes
``retry_decision``, an incremented ``retry_count``, and a new
``retry_history`` entry (which also records the generator's own
explanation for the attempt).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from retry_routing import route_retry_decision

MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are the retry decision agent for a secure SQL generation system.

You are called in one of two situations:
1. A query was flagged by the deterministic security guardrail in a way
   a fixed rule could not resolve automatically -- either multiple
   concerns fired at once, or this is a repeat attempt after at least
   one prior failure.
2. The query was cleanly ALLOWED by the deterministic guardrail, but the
   ML threat classifier scored it above its calibrated risk threshold --
   meaning the classifier flagged something the rule-based checks did
   not catch. In this case you may see "Guardrail verdict: allow"
   together with a concerning classifier assessment -- this is NOT a
   contradiction. It is precisely the scenario this system exists to
   catch: a query that evades rule-based detection but still registers
   as suspicious to a model trained on real attack patterns (including
   heavily obfuscated ones the rule-based layer's own parser cannot
   reliably analyze at all).

Your job is to decide what happens next, weighing BOTH signals together
when both are present -- the guardrail's specific, explainable reasons
AND the classifier's score, which can catch patterns the fixed rules
were never designed to check for. Neither signal automatically
outweighs the other; read what's actually in front of you.

You have three tools available, each representing a genuinely different
next step -- choose exactly one, based on which real action actually
fits this situation. Each tool's own description explains when it's the
right choice.

When reviewing retry history, distinguish CONVERGING failures (each
attempt addresses the prior one's specific concern, getting closer) from
THRASHING (each attempt fails for a different, unrelated reason,
suggesting confusion rather than progress) -- thrashing should push
toward escalate or abandon, not another retry.
"""


def _format_context(state: dict) -> str:
    """Render the current situation into the plain-text block sent to the
    retry-decision agent as its user message.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``question``, ``role``, ``sql``,
        ``policy_verdict``, ``classifier_result`` and ``retry_history``.

    Returns
    -------
    str
        A formatted multi-line context string: the question, the SQL,
        the guardrail verdict with reasons and scores, the classifier
        assessment, and a summary of each prior attempt.

    Example
    -------
    >>> _format_context(state)
    'Question: Show me FICO scores for customer 5.\\nRole: loan_officer\\n...'
    """
    policy_verdict = state["policy_verdict"]
    lines = [
        f"Question: {state['question']}",
        f"Role: {state['role']}",
        f"Current SQL:\n{state['sql']}",
        "",
        f"Guardrail verdict: {policy_verdict['action']}",
        "Reasons flagged:",
    ]
    if policy_verdict["reasons"]:
        for reason in policy_verdict["reasons"]:
            lines.append(f"  - {reason}")
    else:
        # An empty reasons list here is expected when the verdict is
        # "allow" but the query still reached this agent because the
        # classifier flagged it independently.
        lines.append("  (none -- the rule-based guardrail found no concerns; see classifier assessment below)")

    lines.append("Scores:")
    for key, value in policy_verdict["scores"].items():
        if value is not None:
            lines.append(f"  - {key}: {value}")

    classifier_result = state.get("classifier_result")
    if classifier_result:
        lines.append("\nML Classifier assessment:")
        lines.append(f"  - threat_prob: {classifier_result.get('threat_prob')}")
        lines.append(f"  - risk_tier_threshold: {classifier_result.get('risk_tier_threshold')}")
        lines.append(f"  - action: {classifier_result.get('action')}")
        if classifier_result.get("error"):
            lines.append(f"  - NOTE: {classifier_result['error']}")

    retry_history = state.get("retry_history", [])
    if retry_history:
        lines.append(f"\nPrevious attempts ({len(retry_history)}):")
        for i, past in enumerate(retry_history, 1):
            lines.append(f"  Attempt {i}:")
            lines.append(f"    SQL: {past['sql']!r}")
            past_verdict = past.get("policy_verdict")
            if past_verdict:
                lines.append(f"    Guardrail reasons: {past_verdict['reasons']}")
            else:
                lines.append("    Guardrail reasons: (no SQL was generated this attempt)")
            past_classifier = past.get("classifier_result")
            if past_classifier:
                lines.append(f"    Classifier: threat_prob={past_classifier.get('threat_prob')}, action={past_classifier.get('action')}")
            lines.append(f"    Decision made: {past['retry_decision']['action']} -- {past['retry_decision'].get('reasoning', '')}")
    else:
        lines.append("\nThis is the first attempt.")

    return "\n".join(lines)


def _call_retry_decision_agent(state: dict) -> dict:
    """Make the Claude tool call that chooses between retry, escalate,
    and abandon when the deterministic path did not resolve the case.

    Parameters
    ----------
    state : dict (required)
        The current graph State, forwarded to ``_format_context``.

    Returns
    -------
    dict
        ``{"action": "retry"|"escalate_to_human"|"abandon", "guidance":
        str, "reasoning": str, "source": "agent", "tool_called": str}``,
        or an ``"agent_fallback"`` abandon decision if no tool call was
        returned.

    Example
    -------
    >>> _call_retry_decision_agent(state)
    {'action': 'escalate_to_human', 'guidance': '', 'reasoning': '...', 'source': 'agent', 'tool_called': 'escalate_to_human'}
    """
    import anthropic
    from dotenv import load_dotenv
    load_dotenv()

    client = anthropic.Anthropic()

    # Three distinct tools rather than one tool with an enum field: the
    # agent's decision is which tool it calls. tool_choice={"type":
    # "any"} forces exactly one call without saying which. Each tool's
    # "when to use this" guidance lives in its description, not
    # duplicated in SYSTEM_PROMPT.
    tools = [
        {
            "name": "retry_query",
            "description": (
                "Choose this when the concern can plausibly be fixed by rewriting "
                "the SQL. Use when there is a genuine, specific correction available."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "guidance": {
                        "type": "string",
                        "description": "Specific instructions for what to change in the SQL on the next attempt -- not generic advice.",
                    },
                    "reasoning": {
                        "type": "string",
                        "description": "Why a rewrite can address this specific concern, referencing the actual reasons/history.",
                    },
                },
                "required": ["guidance", "reasoning"],
            },
        },
        {
            "name": "escalate_to_human",
            "description": (
                "Choose this when the concern is NOT something a query rewrite can fix "
                "(e.g. a genuine behavioral or rate anomaly), or repeated attempts are "
                "not converging on a solution."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "reasoning": {
                        "type": "string",
                        "description": "Why this needs human review, referencing the actual reasons/history.",
                    },
                },
                "required": ["reasoning"],
            },
        },
        {
            "name": "abandon_request",
            "description": (
                "Choose this when repeated attempts have failed for unrelated/"
                "inconsistent reasons (thrashing), suggesting the request itself "
                "cannot be safely fulfilled."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "reasoning": {
                        "type": "string",
                        "description": "Why this request should be abandoned, referencing the actual reasons/history.",
                    },
                },
                "required": ["reasoning"],
            },
        },
    ]

    # Maps each tool name to the "action" string graph.py's routing
    # expects, so the routing layer is decoupled from which tool the
    # model called.
    TOOL_TO_ACTION = {
        "retry_query": "retry",
        "escalate_to_human": "escalate_to_human",
        "abandon_request": "abandon",
    }

    context = _format_context(state)

    # Timing print plus an explicit timeout: the print confirms this
    # call is being reached, and the timeout turns a stuck network call
    # into a catchable error rather than an unbounded hang.
    import time as _time
    print("  [timing] Calling retry decision agent (real Claude API call)...")
    _agent_call_start = _time.perf_counter()
    response = client.messages.create(
        model=MODEL,
        # 1500 gives headroom for the reasoning field: weighing both the
        # policy verdict and the classifier result can produce several
        # paragraphs, and a lower cap risks truncating the tool call's
        # JSON before the "reasoning" field is written.
        max_tokens=1500,
        system=SYSTEM_PROMPT,
        tools=tools,
        tool_choice={"type": "any"},
        messages=[{"role": "user", "content": context}],
        timeout=60.0,
    )
    print(f"  [timing] Retry decision agent call completed: {_time.perf_counter() - _agent_call_start:.2f}s")
    if response.stop_reason == "max_tokens":
        # Surface a truncated response explicitly rather than letting it
        # cause a confusing downstream failure.
        print("  !!! WARNING: response was truncated at max_tokens -- the tool call's JSON may be incomplete.")

    for block in response.content:
        if block.type == "tool_use":
            # block.name is the agent's decision -- which tool it chose.
            # The rest reads that tool's parameters and maps them to
            # State's expected shape.
            action = TOOL_TO_ACTION[block.name]
            guidance = block.input.get("guidance", "")  # only retry_query has this
            # .get() with a fallback: "reasoning" is schema-required but
            # a truncated response can still omit it, and a missing
            # reasoning field should be handled, not fatal.
            reasoning = block.input.get(
                "reasoning",
                "(Agent's reasoning field was missing from its response -- possibly a truncated call. "
                "Treating conservatively.)",
            )
            return {
                "action": action,
                "guidance": guidance,
                "reasoning": reasoning,
                "source": "agent",
                "tool_called": block.name,  # kept for observability -- which of the 3 real tools fired
            }

    return {"action": "abandon", "guidance": "", "reasoning": "Agent call returned no decision.", "source": "agent_fallback"}


def retry_decision_node(state: dict) -> dict:
    """Decide the next step for the current query and append the attempt
    to the retry history.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``policy_verdict``,
        ``retry_count``, ``classifier_result``, ``sql`` and
        ``explanation``.

    Returns
    -------
    dict
        A State update ``{"retry_decision": {...}, "retry_count":
        retry_count + 1, "retry_history": [... , new_entry]}``.

    Example
    -------
    >>> retry_decision_node(state)
    {'retry_decision': {'action': 'retry', ...}, 'retry_count': 1, 'retry_history': [{...}]}
    """
    policy_verdict = state["policy_verdict"]
    retry_count = state["retry_count"]
    classifier_result = state.get("classifier_result")  # None when the classifier was never reached (e.g. rule E)

    routing_result = route_retry_decision(policy_verdict, retry_count, classifier_result)

    if routing_result["handled"]:
        decision = routing_result["decision"]
    else:
        decision = _call_retry_decision_agent(state)

    history_entry = {
        "attempt_number": retry_count,
        "sql": state["sql"],
        "explanation": state.get("explanation", ""),
        "policy_verdict": policy_verdict,
        "classifier_result": classifier_result,
        "retry_decision": decision,
    }

    return {
        "retry_decision": decision,
        "retry_count": retry_count + 1,
        "retry_history": state.get("retry_history", []) + [history_entry],
    }


if __name__ == "__main__":
    fake_state_deterministic = {
        "question": "Show me FICO scores for customer 5.",
        "sql": "SELECT fico_range_low FROM credit_profile WHERE customer_id = 5;",
        "explanation": "This query returns the FICO score for customer 5.",
        "role": "loan_officer",
        "policy_verdict": {
            "action": "flag",
            "reasons": ["Schema integrity: narrow, ad-hoc-looking join..."],
            "scores": {
                "plausibility_implausibility_score": 0.0,
                "schema_integrity_deviation_score": 0.83,
                "provenance_novelty_score": 0.0,
                "session_anomaly_score": 0.0,
            },
            "detector_results": {
                "plausibility": {"action": "allow"},
                "schema_integrity": {"flagged": True},
                "provenance_novelty": {},
                "session_anomaly": {"rate_anomaly_score": 0.0, "table_novelty": 0.0, "operation_novelty": 0.0},
            },
        },
        "retry_count": 0,
        "retry_history": [],
    }
    print("=== Deterministic fast-path case (single contributor, attempt 0) ===")
    result = retry_decision_node(fake_state_deterministic)
    print(f"retry_decision: {result['retry_decision']}")
    print("(source should be 'deterministic_rule_B_schema_integrity' -- no LLM call happened)")
    print(f"retry_history[0]['explanation']: {result['retry_history'][0]['explanation']!r}")
    assert result["retry_history"][0]["explanation"] == "This query returns the FICO score for customer 5."
    print("CONFIRMED: explanation is now preserved in retry_history.")

    fake_state_agentic = dict(fake_state_deterministic)
    fake_state_agentic["policy_verdict"] = {
        "action": "flag",
        "reasons": [
            "Schema integrity: narrow, ad-hoc-looking join...",
            "Provenance novelty: this access deviates from this user's established pattern.",
        ],
        "scores": {
            "plausibility_implausibility_score": 0.0,
            "schema_integrity_deviation_score": 0.5,
            "provenance_novelty_score": 0.85,
            "session_anomaly_score": 0.0,
        },
        "detector_results": {
            "plausibility": {"action": "allow"},
            "schema_integrity": {"flagged": True},
            "provenance_novelty": {},
            "session_anomaly": {"rate_anomaly_score": 0.0, "table_novelty": 0.0, "operation_novelty": 0.0},
        },
    }
    print("\n=== Genuinely ambiguous case (2 contributors) -- calls the real agent ===")
    result = retry_decision_node(fake_state_agentic)
    print(f"retry_decision: {result['retry_decision']}")
    print(f"retry_count: {result['retry_count']}")
    print(f"retry_history length: {len(result['retry_history'])}")

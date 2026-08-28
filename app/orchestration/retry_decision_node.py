"""
retry_decision_node — the genuinely agentic piece of this whole system.

Logic, in order:
  1. Try the deterministic fast path (retry_routing.route_retry_decision())
     first. If it resolves the case, use that decision directly -- ZERO
     LLM calls for mechanically-clear situations.
  2. Only when the fast path returns handled=False does a real Claude
     call happen -- with the full context bundle.

Reads from State: question, sql, role, policy_verdict, retry_count,
  retry_history, explanation
Writes to State: retry_decision, retry_count (+1), retry_history (+ this attempt)

retry_history entries now also capture "explanation" (Claude's own
stated reason for this attempt's SQL, or lack of it). Found missing via
real testing: abandoned_node's final message could only report the
generic "hit the retry cap" mechanism, not WHY, because nothing had
ever preserved Claude's own explanation anywhere.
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
        # New, real case since Task 5: verdict can be "allow" (zero
        # rule-based reasons) while STILL reaching this agent, because
        # the classifier flagged it independently -- an empty list here
        # is not a bug, it means the rule-based layer found nothing.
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
    import anthropic
    from dotenv import load_dotenv
    load_dotenv()

    client = anthropic.Anthropic()

    # THREE distinct tools, not one tool with an enum field. The agent's
    # decision is which tool it calls -- tool_choice={"type": "any"}
    # forces it to call exactly one of the available tools, but
    # deliberately does NOT tell it which. This is the actual locus of
    # the model's judgment: tool SELECTION, the same structural pattern
    # used by production agentic systems (e.g. a coding agent choosing
    # between read_file/write_file/run_bash).
    #
    # Each tool's own "when to use this" guidance now lives in its
    # description field, not duplicated in SYSTEM_PROMPT -- one source
    # of truth, using the tool schema for what it's actually for.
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

    # Maps each tool NAME back to the exact "action" string graph.py's
    # routing already expects -- graph.py never needs to change, since
    # this mapping absorbs the difference between "which tool the model
    # called" and "which State value downstream routing keys off of."
    TOOL_TO_ACTION = {
        "retry_query": "retry",
        "escalate_to_human": "escalate_to_human",
        "abandon_request": "abandon",
    }

    context = _format_context(state)

    # Explicit print + timing + a real timeout -- added specifically
    # after a real, reproduced silent hang here with zero console
    # output and Ctrl+C producing no traceback (a known Windows
    # limitation: SIGINT often can't interrupt a blocked low-level
    # socket read inside a C extension, so the process just dies
    # without Python getting a chance to print anything). This call
    # previously had no timing print (unlike schema retrieval and the
    # SQL-generation call, which both do) and no timeout at all --
    # meaning a slow or genuinely stuck network call was completely
    # invisible and unbounded. Both fixed: the print confirms whether
    # this specific call is even being reached, and the timeout turns
    # an indefinite hang into a clear, catchable error.
    import time as _time
    print("  [timing] Calling retry decision agent (real Claude API call)...")
    _agent_call_start = _time.perf_counter()
    response = client.messages.create(
        model=MODEL,
        # Raised from 500 -- found via a real, reproduced crash
        # (KeyError on block.input["reasoning"]) that this system prompt's
        # own instruction to weigh BOTH policy_verdict and classifier_result
        # together (added for Task 5) can genuinely produce longer
        # reasoning than 500 tokens allows, truncating the tool call's
        # JSON mid-generation before the "reasoning" field (written after
        # "guidance" per the retry_query schema's field order) ever gets
        # written out. 1500 gives real headroom given Query 2/3's own
        # reasoning text was already several substantial paragraphs
        # BEFORE this system prompt change added more to reason about.
        max_tokens=1500,
        system=SYSTEM_PROMPT,
        tools=tools,
        tool_choice={"type": "any"},
        messages=[{"role": "user", "content": context}],
        timeout=60.0,
    )
    print(f"  [timing] Retry decision agent call completed: {_time.perf_counter() - _agent_call_start:.2f}s")
    if response.stop_reason == "max_tokens":
        # Explicit check, not just inferred from a crash -- Anthropic's
        # API tells us directly when this happens; surfacing it as a
        # clear warning turns "silent truncation, then a confusing
        # downstream crash" into "a diagnosable, visible event," even if
        # the raised max_tokens above means it's now rare.
        print("  !!! WARNING: response was truncated at max_tokens -- the tool call's JSON may be incomplete.")

    for block in response.content:
        if block.type == "tool_use":
            # block.name IS the agent's decision -- which tool it chose
            # to call. Everything else here is just reading that
            # tool's own parameters and mapping back to our State's
            # expected shape.
            action = TOOL_TO_ACTION[block.name]
            guidance = block.input.get("guidance", "")  # only retry_query has this
            # Defensive .get() with a fallback, not direct indexing --
            # found necessary via the SAME real crash: "reasoning" is
            # schema-required, but a truncated response can still omit
            # it. Missing reasoning should never crash the whole graph
            # over one optional-in-practice field -- it should be
            # visible and handled, not fatal.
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
    policy_verdict = state["policy_verdict"]
    retry_count = state["retry_count"]
    classifier_result = state.get("classifier_result")  # may be None -- e.g. Rule E's "no SQL generated" path never reaches the classifier at all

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

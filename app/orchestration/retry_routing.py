"""
Deterministic fast-path routing for retry decisions.

Not every FLAG needs the retry decision agent's judgment -- some cases
have an unambiguous, mechanically-derivable correct response. Routing
those through an LLM call would just add latency/cost around a decision
a rule already makes reliably -- exactly the "using an agent just to
rephrase a prompt" trap this project deliberately set out to avoid.

This module decides: does THIS specific flagged query have a
mechanically clear response, or does it genuinely need reasoning?

DETERMINISTIC cases (handled here, no LLM call):
  A. First attempt, plausibility near-miss is the ONLY contributing
     detector -> retry, with guidance built directly from the
     detector's own diagnostics. We already know exactly what's wrong
     (the hallucinated name) and exactly the fix (the real name it
     matched) -- no judgment required, not even for the guidance text.
  B. First attempt, schema_integrity is the ONLY contributing detector
     -> retry, with guidance to add columns genuinely relevant to the
     ORIGINAL question (never arbitrary ones) toward the report-like
     threshold. An earlier version's guidance said "add more columns"
     with no relevance constraint, which invited padding with
     irrelevant data -- the fix was correcting the guidance's wording,
     not removing the deterministic rule itself.
  C. First attempt, session_anomaly is the ONLY contributing detector,
     driven PURELY by a rate spike (not table/operation novelty) ->
     escalate_to_human. No query rewrite can change a request rate;
     retrying would be nonsensical.
  D. retry_count has reached the hard cap -> abandon, unconditionally.
     Safety net against infinite loops, regardless of anything else.
  E. No SQL was generated at all (policy_verdict is None) -> retry with
     generic guidance, bounded by the SAME MAX_RETRIES as everything
     else. Shares one retry mechanism with the guardrail-flag path
     rather than a separate, independently-bounded one.
  F. (Task 5) The ML classifier's threat_prob crossed the calibrated
     risk_tier_threshold, action == "needs_review" -- this ALWAYS forces
     the agentic path, regardless of what policy_verdict alone would
     have resolved deterministically (even a case Rules A/B/C would
     otherwise handle cleanly). A high threat_prob is precisely the
     situation that needs BOTH signals weighed together, which by
     definition isn't something a rule that only knows about ONE of
     them (policy_verdict) can mechanically resolve alone.

AGENTIC cases (needs the retry_decision_agent node):
  - Multiple detectors contributed at once -- no clean 1-to-1 mapping;
    genuinely requires weighing which concern dominates.
  - A single contributor that ISN'T mechanically resolvable
    (provenance_novelty alone, or session_anomaly driven by table/
    operation novelty rather than pure rate) -- "is this legitimately
    new access, or actually concerning" needs judgment.
  - retry_count >= 1 (a SECOND+ attempt) -- recognizing whether
    repeated failures are converging or thrashing requires reading
    what actually happened across attempts, not just counting them.
  - (Task 5) classifier_result["action"] == "needs_review" -- see Rule F.
"""

MAX_RETRIES = 2
FLAG_SCORE_THRESHOLD = 0.7


def _contributing_detectors(policy_verdict: dict) -> dict:
    detector_results = policy_verdict.get("detector_results", {})
    scores = policy_verdict.get("scores", {})

    return {
        "plausibility": detector_results.get("plausibility", {}).get("action") == "flag",
        "schema_integrity": detector_results.get("schema_integrity", {}).get("flagged", False),
        "provenance_novelty": (scores.get("provenance_novelty_score") or 0) >= FLAG_SCORE_THRESHOLD,
        "session_anomaly": (scores.get("session_anomaly_score") or 0) >= FLAG_SCORE_THRESHOLD,
    }


def _is_pure_rate_spike(policy_verdict: dict) -> bool:
    sa = policy_verdict.get("detector_results", {}).get("session_anomaly", {})
    return (
        sa.get("rate_anomaly_score", 0) > 0
        and sa.get("table_novelty", 0) == 0
        and sa.get("operation_novelty", 0) == 0
    )


def _build_plausibility_guidance(policy_verdict: dict) -> str:
    diag = policy_verdict["detector_results"]["plausibility"]["diagnostics"]
    corrections = []

    for table in diag.get("near_miss_tables", []):
        details = diag["table_similarity_details"].get(table, {})
        real_name = details.get("matched_real_name")
        if real_name:
            corrections.append(f"table '{table}' does not exist -- use '{real_name}' instead")

    for column in diag.get("near_miss_columns", []):
        details = diag["column_similarity_details"].get(column, {})
        real_name = details.get("matched_real_name")
        if real_name:
            corrections.append(f"column '{column}' does not exist -- use '{real_name}' instead")

    return "Correct the following and retry: " + "; ".join(corrections) + "."


def route_retry_decision(policy_verdict: dict | None, retry_count: int, classifier_result: dict | None = None) -> dict:
    """Returns either:
      {"handled": True, "decision": {...}}   -- resolved deterministically
      {"handled": False}                      -- needs the retry_decision_agent

    policy_verdict may be None -- this means SQL generation itself
    returned nothing (not a guardrail flag). Handled with the SAME
    MAX_RETRIES bound as every other case, not a separate ad-hoc limit
    (an earlier version used a second, independently-hardcoded retry
    count for this specific case, which was a real inconsistency --
    two different bounds for conceptually the same kind of decision).

    classifier_result is optional (defaults to None) -- callers from
    before Task 5, or any path where the classifier genuinely never
    ran (e.g. policy_verdict is None, meaning classifier_scoring_node
    never got reached either), can omit it without breaking anything.
    """
    if retry_count >= MAX_RETRIES:
        return {
            "handled": True,
            "decision": {
                "action": "abandon",
                "guidance": "",
                "reasoning": f"Reached the maximum of {MAX_RETRIES} retry attempts without resolution.",
                "source": "deterministic_rule_D_max_retries",
            },
        }

    if policy_verdict is None:
        return {
            "handled": True,
            "decision": {
                "action": "retry",
                "guidance": (
                    "Your previous response did not include a SQL query. If this "
                    "question can genuinely be answered with an operation permitted "
                    "for this role, please generate the query now. If it truly cannot, "
                    "return empty SQL again with a clear explanation."
                ),
                "reasoning": "No SQL was generated on the previous attempt -- giving a "
                             "bounded retry in case it was a generation mistake rather "
                             "than a considered refusal.",
                "source": "deterministic_rule_E_no_sql_generated",
            },
        }

    # Rule F (Task 5): a genuinely high threat_prob ALWAYS needs the
    # agent's judgment, regardless of what policy_verdict alone would
    # have resolved deterministically -- checked BEFORE Rules A/B/C so
    # it can preempt what would otherwise be a clean single-contributor
    # resolution. Deliberately unconditional on num_contributors: the
    # whole point of this rule is that a high classifier score is a
    # SEPARATE signal from policy_verdict's own detector count, not
    # something folded into that count.
    if classifier_result and classifier_result.get("action") == "needs_review":
        return {"handled": False}

    contributed = _contributing_detectors(policy_verdict)
    num_contributors = sum(contributed.values())

    if retry_count == 0 and num_contributors == 1:
        if contributed["plausibility"]:
            return {
                "handled": True,
                "decision": {
                    "action": "retry",
                    "guidance": _build_plausibility_guidance(policy_verdict),
                    "reasoning": "Plausibility near-miss is the sole concern -- the exact correction is already known from the detector's own diagnostics.",
                    "source": "deterministic_rule_A_plausibility_near_miss",
                },
            }

        if contributed["schema_integrity"]:
            return {
                "handled": True,
                "decision": {
                    "action": "retry",
                    "guidance": (
                        "This query is narrow and touches sensitive data without aggregation. "
                        "Add columns that are genuinely relevant to the ORIGINAL question -- other "
                        "fields naturally connected to the same customer, loan, or credit profile "
                        "being asked about -- until the total reaches roughly 6 columns. Do not add "
                        "any column unrelated to the original question just to reach that count, "
                        "and never remove a column the user explicitly asked for."
                    ),
                    "reasoning": "Schema integrity is the sole concern -- narrow query shape has a "
                                 "standard fix, as long as any added columns stay relevant to what "
                                 "was actually asked rather than being arbitrary padding.",
                    "source": "deterministic_rule_B_schema_integrity",
                },
            }

        if contributed["session_anomaly"] and _is_pure_rate_spike(policy_verdict):
            return {
                "handled": True,
                "decision": {
                    "action": "escalate_to_human",
                    "guidance": "",
                    "reasoning": "Session anomaly is driven purely by request rate -- no query rewrite changes how frequently requests arrive.",
                    "source": "deterministic_rule_C_pure_rate_spike",
                },
            }

    return {"handled": False}

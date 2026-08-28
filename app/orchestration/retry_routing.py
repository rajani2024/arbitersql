"""
Deterministic fast-path routing for retry decisions. It decides whether
a flagged query has a mechanically clear response or genuinely needs the
retry-decision agent, so that cases with an unambiguous answer are not
routed through an LLM call.

Deterministic cases, handled here with no LLM call:
  A. First attempt, plausibility near-miss the only contributing
     detector -> retry, with guidance built from the detector's own
     diagnostics (the hallucinated name and the real name it matched).
  B. First attempt, schema_integrity the only contributing detector ->
     retry, with guidance to add columns relevant to the original
     question toward the report-like threshold.
  C. First attempt, session_anomaly the only contributing detector and
     driven purely by a rate spike -> escalate_to_human, since no query
     rewrite changes a request rate.
  D. retry_count at the hard cap -> abandon, unconditionally.
  E. No SQL was generated (policy_verdict is None) -> retry with generic
     guidance, bounded by the same MAX_RETRIES as every other case.
  F. The classifier's action is "needs_review" -> always the agentic
     path, checked before A/B/C, because an elevated threat score is a
     separate signal that must be weighed together with the policy
     verdict.

Everything else -- multiple contributing detectors, a single
non-mechanical contributor (provenance novelty, or session anomaly from
table/operation novelty), or any second-or-later attempt -- returns
``{"handled": False}`` for the retry-decision agent.
"""

MAX_RETRIES = 2
FLAG_SCORE_THRESHOLD = 0.7


def _contributing_detectors(policy_verdict: dict) -> dict:
    """Report which flag-level detectors contributed to a FLAG verdict.

    Parameters
    ----------
    policy_verdict : dict (required)
        An ``evaluate_query`` verdict with ``detector_results`` and
        ``scores``.

    Returns
    -------
    dict
        ``{"plausibility": bool, "schema_integrity": bool,
        "provenance_novelty": bool, "session_anomaly": bool}``, each True
        when that detector flagged or crossed ``FLAG_SCORE_THRESHOLD``.

    Example
    -------
    >>> _contributing_detectors({"detector_results": {"plausibility": {"action": "flag"}}, "scores": {}})
    {'plausibility': True, 'schema_integrity': False, 'provenance_novelty': False, 'session_anomaly': False}
    """
    detector_results = policy_verdict.get("detector_results", {})
    scores = policy_verdict.get("scores", {})

    return {
        "plausibility": detector_results.get("plausibility", {}).get("action") == "flag",
        "schema_integrity": detector_results.get("schema_integrity", {}).get("flagged", False),
        "provenance_novelty": (scores.get("provenance_novelty_score") or 0) >= FLAG_SCORE_THRESHOLD,
        "session_anomaly": (scores.get("session_anomaly_score") or 0) >= FLAG_SCORE_THRESHOLD,
    }


def _is_pure_rate_spike(policy_verdict: dict) -> bool:
    """Report whether a session-anomaly flag is driven only by request
    rate, with no table or operation novelty.

    Parameters
    ----------
    policy_verdict : dict (required)
        An ``evaluate_query`` verdict.

    Returns
    -------
    bool
        ``True`` when ``rate_anomaly_score > 0`` while both
        ``table_novelty`` and ``operation_novelty`` are 0.

    Example
    -------
    >>> _is_pure_rate_spike({"detector_results": {"session_anomaly": {"rate_anomaly_score": 0.8, "table_novelty": 0, "operation_novelty": 0}}})
    True
    """
    sa = policy_verdict.get("detector_results", {}).get("session_anomaly", {})
    return (
        sa.get("rate_anomaly_score", 0) > 0
        and sa.get("table_novelty", 0) == 0
        and sa.get("operation_novelty", 0) == 0
    )


def _build_plausibility_guidance(policy_verdict: dict) -> str:
    """Build retry guidance text from a plausibility detector's near-miss
    diagnostics.

    Parameters
    ----------
    policy_verdict : dict (required)
        An ``evaluate_query`` verdict whose plausibility diagnostics
        contain ``near_miss_tables`` / ``near_miss_columns`` and the
        corresponding similarity details.

    Returns
    -------
    str
        A "Correct the following and retry: ..." sentence naming each
        hallucinated name and the real name it should be.

    Example
    -------
    >>> _build_plausibility_guidance(verdict)
    "Correct the following and retry: table 'loan' does not exist -- use 'loans' instead."
    """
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
    """Decide whether a retry situation can be resolved deterministically.

    Parameters
    ----------
    policy_verdict : dict | None (required)
        The ``evaluate_query`` verdict, or ``None`` when SQL generation
        returned nothing at all (rule E).
    retry_count : int (required)
        Number of retries already made; at ``MAX_RETRIES`` the result is
        always "abandon" (rule D).
    classifier_result : dict | None, optional (default None)
        The classifier score; when its ``action`` is ``"needs_review"``
        the agentic path is forced (rule F). Omit when the classifier
        never ran.

    Returns
    -------
    dict
        ``{"handled": True, "decision": {...}}`` when a rule resolves it,
        where ``decision`` has ``action`` / ``guidance`` / ``reasoning``
        / ``source``; otherwise ``{"handled": False}``.

    Example
    -------
    >>> route_retry_decision(None, 0)
    {'handled': True, 'decision': {'action': 'retry', ..., 'source': 'deterministic_rule_E_no_sql_generated'}}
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

    # Rule F: a "needs_review" classifier action always forces the
    # agentic path. Checked before rules A/B/C so it preempts a clean
    # single-contributor resolution, and unconditional on the detector
    # count because the classifier score is a separate signal.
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

"""
Tests for retry_routing.route_retry_decision() using policy_verdict
fixtures shaped like real evaluate_query() output. Each data-record
case feeds a verdict and retry count to the router and asserts a
predicate on the result, covering deterministic rules A-E and the cases
that fall through to the agent. No Redis needed. Exits non-zero if any
case fails.

Usage:
    python scripts/test_retry_routing.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "orchestration"))

from retry_routing import route_retry_decision


def _base_verdict():
    """Build a baseline FLAG verdict with every detector clean.

    Returns
    -------
    dict
        An ``evaluate_query``-shaped verdict that individual test cases
        mutate to exercise one rule.

    Example
    -------
    >>> _base_verdict()["action"]
    'flag'
    """
    return {
        "action": "flag",
        "scores": {
            "plausibility_implausibility_score": 0.0,
            "schema_integrity_deviation_score": 0.0,
            "provenance_novelty_score": 0.0,
            "session_anomaly_score": 0.0,
        },
        "detector_results": {
            "plausibility": {"action": "allow", "diagnostics": {
                "near_miss_tables": [], "near_miss_columns": [],
                "table_similarity_details": {}, "column_similarity_details": {},
            }},
            "schema_integrity": {"flagged": False},
            "provenance_novelty": {},
            "session_anomaly": {"rate_anomaly_score": 0.0, "table_novelty": 0.0, "operation_novelty": 0.0},
        },
    }


TEST_CASES = []

v = _base_verdict()
v["detector_results"]["plausibility"] = {
    "action": "flag",
    "diagnostics": {
        "near_miss_tables": ["loan"], "near_miss_columns": [],
        "table_similarity_details": {"loan": {"matched_real_name": "loans"}},
        "column_similarity_details": {},
    },
}
TEST_CASES.append({
    "label": "Rule A: plausibility near-miss alone, attempt 0",
    "verdict": v, "retry_count": 0,
    "check": lambda r: r["handled"] and r["decision"]["action"] == "retry" and r["decision"]["source"] == "deterministic_rule_A_plausibility_near_miss" and "loans" in r["decision"]["guidance"],
})

v = _base_verdict()
v["scores"]["schema_integrity_deviation_score"] = 0.67
v["detector_results"]["schema_integrity"] = {"flagged": True}
TEST_CASES.append({
    "label": "Rule B v2: schema_integrity alone, attempt 0 -- relevance-constrained guidance",
    "verdict": v, "retry_count": 0,
    "check": lambda r: (
        r["handled"] and r["decision"]["action"] == "retry"
        and r["decision"]["source"] == "deterministic_rule_B_schema_integrity"
        and "relevant" in r["decision"]["guidance"].lower()
        and "original question" in r["decision"]["guidance"].lower()
    ),
})

v = _base_verdict()
v["scores"]["session_anomaly_score"] = 1.0
v["detector_results"]["session_anomaly"] = {"rate_anomaly_score": 1.0, "table_novelty": 0.0, "operation_novelty": 0.0}
TEST_CASES.append({
    "label": "Rule C: session_anomaly alone, PURE rate spike, attempt 0",
    "verdict": v, "retry_count": 0,
    "check": lambda r: r["handled"] and r["decision"]["action"] == "escalate_to_human" and r["decision"]["source"] == "deterministic_rule_C_pure_rate_spike",
})

v = _base_verdict()
v["scores"]["session_anomaly_score"] = 1.0
v["detector_results"]["session_anomaly"] = {"rate_anomaly_score": 0.0, "table_novelty": 1.0, "operation_novelty": 0.0}
TEST_CASES.append({
    "label": "session_anomaly alone, but table_novelty-driven (NOT pure rate) -> agent",
    "verdict": v, "retry_count": 0,
    "check": lambda r: r["handled"] is False,
})

v = _base_verdict()
v["detector_results"]["plausibility"] = {
    "action": "flag",
    "diagnostics": {"near_miss_tables": ["loan"], "near_miss_columns": [],
                     "table_similarity_details": {"loan": {"matched_real_name": "loans"}},
                     "column_similarity_details": {}},
}
TEST_CASES.append({
    "label": "Rule D: retry_count at MAX_RETRIES -> abandon even for an otherwise-simple case",
    "verdict": v, "retry_count": 2,
    "check": lambda r: r["handled"] and r["decision"]["action"] == "abandon" and r["decision"]["source"] == "deterministic_rule_D_max_retries",
})

v = _base_verdict()
v["scores"]["provenance_novelty_score"] = 0.9
TEST_CASES.append({
    "label": "provenance_novelty alone, attempt 0 -> agent (judgment required)",
    "verdict": v, "retry_count": 0,
    "check": lambda r: r["handled"] is False,
})

TEST_CASES.append({
    "label": "Rule E: no SQL generated (policy_verdict is None), attempt 0",
    "verdict": None, "retry_count": 0,
    "check": lambda r: r["handled"] and r["decision"]["action"] == "retry" and r["decision"]["source"] == "deterministic_rule_E_no_sql_generated",
})

TEST_CASES.append({
    "label": "Rule E case at MAX_RETRIES -> abandon via Rule D, same shared bound",
    "verdict": None, "retry_count": 2,
    "check": lambda r: r["handled"] and r["decision"]["action"] == "abandon" and r["decision"]["source"] == "deterministic_rule_D_max_retries",
})

v = _base_verdict()
v["scores"]["schema_integrity_deviation_score"] = 0.5
v["detector_results"]["schema_integrity"] = {"flagged": True}
v["scores"]["provenance_novelty_score"] = 0.85
TEST_CASES.append({
    "label": "TWO contributors (schema_integrity + provenance_novelty), attempt 0 -> agent",
    "verdict": v, "retry_count": 0,
    "check": lambda r: r["handled"] is False,
})

v = _base_verdict()
v["scores"]["schema_integrity_deviation_score"] = 0.67
v["detector_results"]["schema_integrity"] = {"flagged": True}
TEST_CASES.append({
    "label": "schema_integrity alone, but attempt 1 (2nd try) -> agent, not the deterministic rule",
    "verdict": v, "retry_count": 1,
    "check": lambda r: r["handled"] is False,
})


def main():
    """Run every routing case and exit with the failure count.

    Returns
    -------
    None
        Prints each case's result and verdict, then calls ``sys.exit``
        (1 if any failure, else 0).

    Example
    -------
    >>> main()  # run as a script
    """
    passed, failed = 0, 0
    for case in TEST_CASES:
        result = route_retry_decision(case["verdict"], case["retry_count"])
        test_result = "PASS" if case["check"](result) else "FAIL"
        passed += test_result == "PASS"
        failed += test_result == "FAIL"
        print({
            "label": case["label"],
            "retry_count": case["retry_count"],
            "result": result,
            "test_result": test_result,
        })
        print()

    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

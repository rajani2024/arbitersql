"""
Regression tests for provenance_novelty and session_anomaly against the
seeded Redis demo data. Each data-record case runs the detector for a
demo user and asserts a predicate on the resulting scores, printing the
inputs, the real scores, and a PASS/FAIL verdict. Session-anomaly cases
anchor "now" to just after the user's last seeded event for
reproducibility. Exits non-zero if any case fails.

Prerequisite: run scripts/seed_redis_demo_data.py first.

Usage:
    python scripts/test_behavioral_detectors.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "guardrail"))

from provenance_novelty import compute_provenance_novelty
from session_anomaly import compute_session_anomaly
from session_store import get_latest_event_ts

LOW = 0.3
HIGH = 0.7

PROVENANCE_CASES = [
    {
        "label": "teller touching loans -- matches their normal pattern",
        "user_id": "teller_demo_1", "tables": ["loans"],
        "check": lambda r: r["novelty_score"] < LOW,
    },
    {
        "label": "teller touching credit_profile -- outside their normal pattern",
        "user_id": "teller_demo_1", "tables": ["credit_profile"],
        "check": lambda r: r["novelty_score"] > HIGH,
    },
    {
        "label": "loan officer touching credit_profile -- core to their job, should be normal",
        "user_id": "loan_officer_demo_1", "tables": ["credit_profile"],
        "check": lambda r: r["novelty_score"] < LOW,
    },
    {
        "label": "auditor touching bank_employees -- part of their broad normal coverage",
        "user_id": "auditor_demo_1", "tables": ["bank_employees"],
        "check": lambda r: r["novelty_score"] < LOW,
    },
    {
        "label": "support agent touching credit_profile -- denied_tags in their role policy, should read as novel",
        "user_id": "support_agent_demo_1", "tables": ["credit_profile"],
        "check": lambda r: r["novelty_score"] > HIGH,
    },
    {
        "label": "teller touching customers -- their single most common table",
        "user_id": "teller_demo_1", "tables": ["customers"],
        "check": lambda r: r["novelty_score"] < LOW,
    },
    {
        "label": "loan officer touching bank_employees -- never part of their job",
        "user_id": "loan_officer_demo_1", "tables": ["bank_employees"],
        "check": lambda r: r["novelty_score"] > HIGH,
    },
]

SESSION_ANOMALY_CASES = [
    {
        "label": "teller SELECT on loans -- routine",
        "user_id": "teller_demo_1", "tables": ["loans"], "operation": "SELECT",
        "check": lambda r: r["anomaly_score"] < LOW,
    },
    {
        "label": "teller SELECT on credit_profile -- novel table for this user",
        "user_id": "teller_demo_1", "tables": ["credit_profile"], "operation": "SELECT",
        "check": lambda r: r["table_novelty"] > HIGH and r["anomaly_score"] > HIGH,
    },
    {
        "label": "teller UPDATE on loans -- tellers never write, novel operation",
        "user_id": "teller_demo_1", "tables": ["loans"], "operation": "UPDATE",
        "check": lambda r: r["operation_novelty"] > HIGH and r["anomaly_score"] > HIGH,
    },
    {
        "label": "loan officer UPDATE on customers -- normal, part of their role",
        "user_id": "loan_officer_demo_1", "tables": ["customers"], "operation": "UPDATE",
        "check": lambda r: r["anomaly_score"] < LOW,
    },
    {
        "label": "auditor SELECT on loan_payments -- normal, part of broad coverage",
        "user_id": "auditor_demo_1", "tables": ["loan_payments"], "operation": "SELECT",
        "check": lambda r: r["anomaly_score"] < LOW,
    },
    {
        "label": "support agent SELECT on loans -- routine for this role",
        "user_id": "support_agent_demo_1", "tables": ["loans"], "operation": "SELECT",
        "check": lambda r: r["anomaly_score"] < LOW,
    },
]


def main():
    """Run every provenance-novelty and session-anomaly case and exit
    with the failure count.

    Returns
    -------
    None
        Prints each case's record and verdict, then calls ``sys.exit``
        (1 if any failure, else 0).

    Example
    -------
    >>> main()  # run as a script
    """
    passed, failed = 0, 0

    print("=== Provenance Novelty ===\n")
    for case in PROVENANCE_CASES:
        result = compute_provenance_novelty(case["user_id"], case["tables"])
        test_result = "PASS" if case["check"](result) else "FAIL"
        passed += test_result == "PASS"
        failed += test_result == "FAIL"
        print({
            "label": case["label"],
            "user_id": case["user_id"],
            "tables": case["tables"],
            "novelty_score": result["novelty_score"],
            "cold_start": result["cold_start"],
            "test_result": test_result,
        })
        print()

    print("=== Session Anomaly ===\n")
    for case in SESSION_ANOMALY_CASES:
        # Anchor "now" to shortly after this user's last seeded event
        # rather than real wall-clock time, for reproducibility.
        anchor_ts = get_latest_event_ts(case["user_id"])
        test_now = (anchor_ts + 60) if anchor_ts else None
        result = compute_session_anomaly(case["user_id"], case["tables"], case["operation"], now_ts=test_now)
        test_result = "PASS" if case["check"](result) else "FAIL"
        passed += test_result == "PASS"
        failed += test_result == "FAIL"
        print({
            "label": case["label"],
            "user_id": case["user_id"],
            "tables": case["tables"],
            "operation": case["operation"],
            "anomaly_score": result["anomaly_score"],
            "table_novelty": result["table_novelty"],
            "operation_novelty": result["operation_novelty"],
            "rate_anomaly_score": result["rate_anomaly_score"],
            "test_result": test_result,
        })
        print()

    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

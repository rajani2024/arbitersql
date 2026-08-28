"""
Regression tests for schema_retriever.retrieve_relevant_tables(), using
whatever relative_distance_threshold is currently in
config/guardrail_thresholds.json (not a hardcoded value here -- this
test is meant to keep passing as the config evolves from real data).

Data-driven, same format as test_schema_integrity_deviation_score.py:
each case prints its actual question, actual retrieved tables, and a
PASS/FAIL verdict -- directly inspectable, not hidden behind function
names.

Usage:
    python scripts/test_schema_retrieval.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

from schema_retriever import retrieve_relevant_tables

TEST_CASES = [
    {
        "label": "single-table question stays single-table (no FK over-expansion)",
        "question": "Which employees are auditors?",
        "required": {"bank_employees"},
        "forbidden": {"customers", "loans", "credit_profile", "loan_payments"},
    },
    {
        "label": "simple single-table aggregate question",
        "question": "What is the average loan amount?",
        "required": {"loans"},
        "forbidden": set(),
    },
    {
        "label": "2-table question via semantic match",
        "question": "What is the average loan amount for customers in California?",
        "required": {"loans", "customers"},
        "forbidden": set(),
    },
    {
        "label": "2-table question spanning payments + credit data",
        "question": "Show me late payments last month for customers with FICO below 650",
        "required": {"loan_payments", "credit_profile"},
        "forbidden": set(),
    },
    {
        "label": "question needing the loans bridge table implicitly",
        "question": "Show total interest collected on loans issued in 2016",
        "required": {"loan_payments", "loans"},
        "forbidden": set(),
    },
    {
        "label": "credit-bureau-specific question",
        "question": "How many bankruptcies do our highest-risk borrowers have?",
        "required": {"credit_profile"},
        "forbidden": {"bank_employees"},
    },
]


def main():
    passed, failed = 0, 0

    for case in TEST_CASES:
        retrieved = {m["table"] for m in retrieve_relevant_tables(case["question"])}

        meets_required = case["required"].issubset(retrieved)
        avoids_forbidden = not (case["forbidden"] & retrieved)
        test_result = "PASS" if (meets_required and avoids_forbidden) else "FAIL"

        if test_result == "PASS":
            passed += 1
        else:
            failed += 1

        print({
            "label": case["label"],
            "Question": case["question"],
            "required_tables": case["required"],
            "forbidden_tables": case["forbidden"],
            "retrieved_tables": retrieved,
            "test_result": test_result,
        })
        print()

    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

"""
Tunes schema_retriever's relative_distance_threshold against the labeled
eval set in eval_data/schema_retrieval_eval.json, and writes the winning
value to config/guardrail_thresholds.json.

To retune against real-world usage: replace eval_data/schema_retrieval_eval.json
with real, labeled question examples (same {"question", "required_tables"}
format) and rerun this script. schema_retriever.py itself never needs to
change -- it reads whatever ends up in the config file.

Optimization priority: 100% recall required (never miss a table the
question actually needs -- that breaks correctness outright), then
maximize precision (fewest unnecessary extra tables) among thresholds
achieving that.

Usage:
    python scripts/evaluate_schema_retrieval.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

from schema_retriever import retrieve_relevant_tables
from threshold_config import write_thresholds

EVAL_PATH = Path(__file__).parent.parent / "eval_data" / "schema_retrieval_eval.json"

CANDIDATE_THRESHOLDS = [1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.5, 1.6, 1.8, 2.0]


def load_eval_set():
    with open(EVAL_PATH) as f:
        data = json.load(f)
    return data["examples"]


def score(retrieved: set, required: set) -> dict:
    recall_pass = required.issubset(retrieved)
    precision = len(required) / len(retrieved) if retrieved else 0.0
    return {"recall_pass": recall_pass, "precision": precision, "retrieved": retrieved}


def evaluate_threshold(examples, threshold: float):
    results = [
        score(
            {m["table"] for m in retrieve_relevant_tables(ex["question"], threshold=threshold)},
            set(ex["required_tables"]),
        )
        for ex in examples
    ]
    recall_rate = sum(r["recall_pass"] for r in results) / len(results)
    avg_precision = sum(r["precision"] for r in results) / len(results)
    return recall_rate, avg_precision, results


def main():
    examples = load_eval_set()
    print(f"Eval set: {len(examples)} labeled questions\n")
    print(f"{'threshold':>10} {'recall':>8} {'avg precision':>15}")

    best_threshold, best_precision, best_results = None, -1, None
    for t in CANDIDATE_THRESHOLDS:
        recall_rate, avg_precision, results = evaluate_threshold(examples, t)
        print(f"{t:>10} {recall_rate:>8.0%} {avg_precision:>15.1%}")
        if recall_rate == 1.0 and avg_precision > best_precision:
            best_precision, best_threshold, best_results = avg_precision, t, results

    if best_threshold is None:
        print("\nWARNING: no threshold in the sweep achieved 100% recall -- "
              "widen the sweep range or review the eval set.")
        return

    print(f"\nSelected: relative_distance_threshold={best_threshold} "
          f"(100% recall, {best_precision:.1%} avg precision)")

    print("\nPer-question detail at selected threshold:")
    for ex, r in zip(examples, best_results):
        status = "PASS" if r["recall_pass"] else "FAIL"
        print(f"  [{status}] {ex['question']}")
        print(f"      required: {set(ex['required_tables'])} | retrieved: {r['retrieved']}")

    write_thresholds(
        component="schema_retrieval",
        values={"relative_distance_threshold": best_threshold},
        tuned_from=f"eval_data/schema_retrieval_eval.json ({len(examples)} examples)",
    )
    print("\nConfig written to config/guardrail_thresholds.json")


if __name__ == "__main__":
    main()

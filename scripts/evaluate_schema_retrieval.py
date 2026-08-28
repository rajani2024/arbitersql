"""
Tunes schema_retriever's ``relative_distance_threshold`` against the
labeled eval set in eval_data/schema_retrieval_eval.json and writes the
winning value to config/guardrail_thresholds.json. The optimization
priority is 100% recall (never miss a table a question needs), then
maximum precision (fewest extra tables) among thresholds that achieve
it. Retuning against real usage is a matter of replacing the eval-data
file and rerunning.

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
    """Load the labeled schema-retrieval eval examples.

    Returns
    -------
    list
        The ``examples`` list, each item a dict with ``question`` and
        ``required_tables``.

    Example
    -------
    >>> load_eval_set()[0]
    {'question': 'average loan amount in California', 'required_tables': ['loans', 'customers']}
    """
    with open(EVAL_PATH) as f:
        data = json.load(f)
    return data["examples"]


def score(retrieved: set, required: set) -> dict:
    """Score one retrieval result against its required tables.

    Parameters
    ----------
    retrieved : set (required)
        The table names the retriever returned.
    required : set (required)
        The table names the question actually needs.

    Returns
    -------
    dict
        ``{"recall_pass": bool, "precision": float, "retrieved": set}``;
        ``recall_pass`` is ``True`` when every required table was
        retrieved.

    Example
    -------
    >>> score({"loans", "customers", "credit_profile"}, {"loans", "customers"})
    {'recall_pass': True, 'precision': 0.666..., 'retrieved': {'loans', 'customers', 'credit_profile'}}
    """
    recall_pass = required.issubset(retrieved)
    precision = len(required) / len(retrieved) if retrieved else 0.0
    return {"recall_pass": recall_pass, "precision": precision, "retrieved": retrieved}


def evaluate_threshold(examples, threshold: float):
    """Evaluate one candidate threshold across the whole eval set.

    Parameters
    ----------
    examples : list (required)
        The labeled eval examples.
    threshold : float (required)
        The ``relative_distance_threshold`` value to test.

    Returns
    -------
    tuple
        ``(recall_rate, avg_precision, results)`` -- the fraction of
        questions with full recall, the mean precision, and the
        per-question score dicts.

    Example
    -------
    >>> recall, prec, results = evaluate_threshold(examples, 1.15)
    """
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
    """Sweep the candidate thresholds and write the best full-recall
    value to the guardrail config.

    Returns
    -------
    None
        Prints the sweep table and per-question detail, then (unless no
        threshold reached 100% recall) writes the ``schema_retrieval``
        config section.

    Example
    -------
    >>> main()  # run as a script
    """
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

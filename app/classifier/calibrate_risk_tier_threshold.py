"""
Calibrates the risk-tier threshold: the threat probability above which
classifier_scoring_node routes a query to the retry-decision agent even
when the Context Policy Engine's verdict was a clean ALLOW. It measures
malicious recall at each candidate threshold on the in-distribution
validation predictions, and the false-positive routing rate on the
out-of-distribution Spider predictions (all genuinely benign SQL), then
picks the largest threshold that keeps recall above ``MIN_RECALL_TARGET``.
When recall ties across candidates, the tie is broken on the Spider
false-positive rate, preferring the smallest threshold among those tied
at the best rate. The chosen threshold is written to
config/risk_tier_threshold.json.

Usage:
    python app/classifier/calibrate_risk_tier_threshold.py
"""

import json
import os

import numpy as np
import pandas as pd

PROCESSED_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "classifier"
)
CONFIG_OUT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "config", "risk_tier_threshold.json"
)

CANDIDATE_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MIN_RECALL_TARGET = 0.95  # catch at least 95% of malicious content at the chosen threshold


def evaluate_candidates(val_df: pd.DataFrame, spider_df: pd.DataFrame, candidates: list) -> list:
    """Measure malicious recall and Spider false-positive routing rate
    for each candidate threshold.

    Parameters
    ----------
    val_df : pandas.DataFrame (required)
        Validation predictions with ``y_true`` and ``y_pred_proba``.
    spider_df : pandas.DataFrame (required)
        Spider (all-benign) predictions with ``y_pred_proba``.
    candidates : list (required)
        The threshold values to evaluate.

    Returns
    -------
    list
        One dict per candidate with ``threshold``, ``malicious_recall``,
        ``malicious_caught``, ``malicious_total``,
        ``spider_fp_routing_rate``, ``spider_routed``, ``spider_total``.

    Example
    -------
    >>> evaluate_candidates(val_df, spider_df, [0.5, 0.7])
    [{'threshold': 0.5, 'malicious_recall': 1.0, ...}, {'threshold': 0.7, ...}]
    """
    val_malicious = val_df[val_df["y_true"] == 1]
    n_malicious = len(val_malicious)
    n_spider = len(spider_df)

    results = []
    for t in candidates:
        caught = int((val_malicious["y_pred_proba"] >= t).sum())
        recall = caught / n_malicious if n_malicious > 0 else 0.0

        spider_routed = int((spider_df["y_pred_proba"] >= t).sum())
        spider_fp_rate = spider_routed / n_spider if n_spider > 0 else 0.0

        results.append({
            "threshold": t, "malicious_recall": round(recall, 4),
            "malicious_caught": caught, "malicious_total": n_malicious,
            "spider_fp_routing_rate": round(spider_fp_rate, 4),
            "spider_routed": spider_routed, "spider_total": n_spider,
        })
    return results


def choose_threshold(results: list) -> dict:
    """Choose the risk-tier threshold from the candidate evaluation.

    Picks the largest threshold meeting ``MIN_RECALL_TARGET``. When
    recall ties across candidates it is uninformative, so the tie is
    broken on the Spider false-positive routing rate, preferring the
    smallest threshold among those tied at the best rate.

    Parameters
    ----------
    results : list (required)
        The rows from ``evaluate_candidates``.

    Returns
    -------
    dict
        The chosen row plus a ``selection_reason``. If no candidate
        meets the recall target, the highest-recall row is returned with
        a FALLBACK reason.

    Example
    -------
    >>> choose_threshold(evaluate_candidates(val_df, spider_df, CANDIDATE_THRESHOLDS))
    {'threshold': 0.1, 'malicious_recall': 1.0, ..., 'selection_reason': 'recall tied ...'}
    """
    qualifying = [r for r in results if r["malicious_recall"] >= MIN_RECALL_TARGET]
    if not qualifying:
        best = max(results, key=lambda r: r["malicious_recall"])
        return {**best, "selection_reason": f"FALLBACK -- no candidate met recall>={MIN_RECALL_TARGET}; chose highest available recall ({best['malicious_recall']}). Needs a human look."}

    max_recall = max(r["malicious_recall"] for r in qualifying)
    tied_at_max_recall = [r for r in qualifying if r["malicious_recall"] == max_recall]

    if len(tied_at_max_recall) == 1:
        best = tied_at_max_recall[0]
        return {**best, "selection_reason": f"largest threshold meeting recall>={MIN_RECALL_TARGET}"}

    # Recall ties across multiple candidates -- break the tie on Spider
    # FP rate instead.
    min_fp_rate = min(r["spider_fp_routing_rate"] for r in tied_at_max_recall)
    tied_at_min_fp = [r for r in tied_at_max_recall if r["spider_fp_routing_rate"] == min_fp_rate]
    best = min(tied_at_min_fp, key=lambda r: r["threshold"])
    return {**best, "selection_reason": (
        f"recall tied at {max_recall} across {len(tied_at_max_recall)} candidates (uninformative on its own) -- "
        f"broke the tie using Spider's false-positive-routing rate instead, choosing the SMALLEST threshold "
        f"among those tied at the best achievable rate ({min_fp_rate})"
    )}


def main():
    """Run the risk-tier threshold calibration and write
    config/risk_tier_threshold.json.

    Returns
    -------
    None
        Prints the candidate table and the chosen threshold with its
        interpretation.

    Example
    -------
    >>> main()  # run as a script
    """
    print("Loading real val + Spider predictions...")
    val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val_predictions.csv"))
    spider_df = pd.read_csv(os.path.join(PROCESSED_DIR, "spider_predictions.csv"))
    print(f"  val: {len(val_df):,} rows ({(val_df['y_true'] == 1).sum():,} malicious)")
    print(f"  spider: {len(spider_df):,} rows (all genuinely benign)\n")

    results = evaluate_candidates(val_df, spider_df, CANDIDATE_THRESHOLDS)

    print(f"{'threshold':>10} {'malicious_recall':>17} {'spider_fp_routing_rate':>23}")
    for r in results:
        print(f"{r['threshold']:>10} {r['malicious_recall']:>17.4f} {r['spider_fp_routing_rate']:>23.4f}")

    chosen = choose_threshold(results)
    print(f"\nCHOSEN threshold = {chosen['threshold']} "
          f"(malicious_recall={chosen['malicious_recall']}, spider_fp_routing_rate={chosen['spider_fp_routing_rate']})")
    print(f"  Reason: {chosen['selection_reason']}")
    print(f"\n  Interpretation: at this threshold, roughly {chosen['spider_fp_routing_rate']:.2%} of genuinely "
          f"legitimate, real-world queries (per the Spider benchmark) would get an unnecessary second look "
          f"from the retry decision agent -- the real cost of catching {chosen['malicious_recall']:.2%} of "
          f"malicious content that reaches this stage.")

    result = {
        "risk_tier_threshold": chosen["threshold"],
        "malicious_recall": chosen["malicious_recall"],
        "spider_fp_routing_rate": chosen["spider_fp_routing_rate"],
        "selection_reason": chosen["selection_reason"],
        "min_recall_target": MIN_RECALL_TARGET,
        "full_candidate_table": results,
    }

    os.makedirs(os.path.dirname(CONFIG_OUT_PATH), exist_ok=True)
    with open(CONFIG_OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {CONFIG_OUT_PATH}")


if __name__ == "__main__":
    main()

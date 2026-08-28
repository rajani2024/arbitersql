"""
calibrate_risk_tier_threshold.py — calibrates RISK_TIER_THRESHOLD: the
threat_prob level above which classifier_scoring_node routes a query
to retry_decision_agent even when context_policy_engine's own verdict
was a clean ALLOW. Same evidence-driven threshold discipline as
calibrate_cost_thresholds.py -- not assumed, derived from real data.

Uses TWO already-saved real prediction sets, deliberately for two
different purposes:
  - val_predictions.csv: in-distribution malicious/benign mix -- used
    to measure RECALL at each candidate threshold (how much of the
    malicious class would still get a second look at this threshold).
  - spider_predictions.csv: genuinely OUT-OF-DISTRIBUTION, all real
    benign SQL -- used to measure the REALISTIC false-positive-routing
    cost (how often a real, legitimate query would needlessly trigger
    an agent call). val alone would understate this cost, since val is
    drawn from the same distribution as training, not genuinely novel
    real-world traffic the way Spider is.

Selection: the LARGEST threshold (fewest unnecessary agent calls, most
conservative) that still keeps malicious recall above MIN_RECALL_TARGET
-- same "maximize efficiency subject to a quality floor" shape as
choose_min_freq() in tune_cnn_thresholds.py.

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
    """Picks the LARGEST threshold that still meets the minimum recall
    target -- UNLESS recall ties across multiple qualifying candidates
    (confirmed, via real data, to genuinely happen here: the classifier
    is confidently, uniformly correct across our entire malicious
    validation population, so recall alone cannot discriminate between
    0.1 and 0.9 at all -- every candidate ties at 1.0000). When that
    happens, the real discriminating signal is Spider's false-positive-
    routing rate instead: among candidates tied at the best (lowest)
    achievable FP rate, prefer the SMALLEST threshold -- since all tied
    candidates perform identically on both measurable metrics, the
    smaller one is the safer default (more borderline, untested cases
    still get a second look, at zero measured cost)."""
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

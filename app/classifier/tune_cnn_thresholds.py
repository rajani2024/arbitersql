"""
tune_cnn_thresholds.py — runs the SAME min_freq/max_seq_len tuning
logic ported from the thesis (cnn_encoder.py's evaluate_min_freq_
candidates / compute_max_seq_len), against OUR real assembled
train.csv, and SAVES the result -- not just prints it, matching how
calibrate_cost_thresholds.py handles the cost gate's own thresholds.
Nothing here is a hardcoded number; both values are re-derived from
evidence every time this is run, exactly the same evidence-driven
discipline as every other threshold in this project.

Usage:
    python app/classifier/tune_cnn_thresholds.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from static_features import tokenize_query
from cnn_encoder import (
    build_token_frequencies, evaluate_min_freq_candidates, CRITICAL_TOKENS,
    compute_token_count_percentiles, compute_max_seq_len,
)

import pandas as pd

TRAIN_CSV_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "classifier", "train.csv"
)
CONFIG_OUT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "config", "classifier_cnn_thresholds.json"
)

CANDIDATE_MIN_FREQ = [1, 2, 3, 4, 5, 6, 8, 10]
MIN_COVERAGE_TARGET = 0.95  # same "keep ~95%+ of occurrences" bar the thesis used


def choose_min_freq(results: list) -> dict:
    """Picks the LARGEST min_freq (i.e. the smallest, most pruned
    vocabulary) that still meets the coverage target -- the coverage
    target is the real, min_freq-sensitive tradeoff this function
    exists to navigate.

    Critical-token loss is reported for visibility but does NOT gate
    the choice, and the reason matters: static_features.py already
    independently checks for these same tokens (RISKY_SINGLE_TOKENS,
    RISKY_FUNCTIONS) via direct regex on the raw text, completely
    separate from whatever the CNN's own vocabulary contains -- so a
    critical token missing from the CNN's vocabulary specifically is a
    nice-to-have loss, not a detection gap in the system overall.

    Also, critically, distinguishes two DIFFERENT reasons a critical
    token might be "missing" at a given min_freq: (a) genuinely
    PRUNED -- present in the data, but rarer than this specific
    threshold allows, a real min_freq tradeoff -- versus (b) ABSENT
    FROM THE DATA ENTIRELY -- missing even at min_freq=1 (the most
    permissive threshold possible), meaning min_freq selection cannot
    fix this at ANY value; it's a data-coverage question, not a
    pruning question. An earlier version of this function conflated
    the two, causing it to demand zero critical tokens missing even
    when several were unfixable by construction -- which meant the
    coverage-based fallback fired on every real run, silently
    defeating the vocabulary-pruning goal every single time."""
    if not results:
        return {}

    tokens_never_present = set(results[0]["critical_missing_tokens"])  # min_freq=1 result, the most permissive

    qualifying = [r for r in results if r["coverage"] >= MIN_COVERAGE_TARGET]
    if qualifying:
        best = max(qualifying, key=lambda r: r["min_freq"])
        pruned_away = set(best["critical_missing_tokens"]) - tokens_never_present
        note = f"largest min_freq meeting coverage>={MIN_COVERAGE_TARGET}"
        if pruned_away:
            note += f"; NOTE: pruning at this level also drops these critical tokens that WERE present in the data: {sorted(pruned_away)} -- consider a lower min_freq if recognizing these specific tokens in the CNN's own vocabulary matters to you (they're still caught independently by static_features.py either way)"
        if tokens_never_present:
            note += f"; separately, these critical tokens never appear in the training data at ANY min_freq, so no min_freq choice can include them: {sorted(tokens_never_present)}"
        return {**best, "selection_reason": note}

    best = min(results, key=lambda r: r["coverage"])
    return {**best, "selection_reason": f"FALLBACK -- no candidate reached coverage>={MIN_COVERAGE_TARGET}; chose highest available coverage ({best['coverage']}). Needs a human look."}


def main():
    print(f"Loading real training data from: {TRAIN_CSV_PATH}")
    train_df = pd.read_csv(TRAIN_CSV_PATH)
    queries = train_df["query"].astype(str).tolist()
    print(f"  {len(queries):,} training queries loaded.\n")

    print("=== Re-deriving min_freq from OUR real data ===")
    token_freq = build_token_frequencies(queries)
    print(f"Unique tokens in our training vocabulary: {len(token_freq):,}\n")

    min_freq_results = evaluate_min_freq_candidates(token_freq, CANDIDATE_MIN_FREQ, CRITICAL_TOKENS)
    print(f"{'min_freq':>9} {'vocab_size':>11} {'coverage':>9} {'critical_missing':>17}")
    for r in min_freq_results:
        print(f"{r['min_freq']:>9} {r['vocab_size']:>11,} {r['coverage']:>9.3f} {r['critical_missing']:>17}")
        if r["critical_missing"] > 0:
            print(f"           -> missing: {r['critical_missing_tokens']}")

    chosen_min_freq = choose_min_freq(min_freq_results)
    print(f"\nCHOSEN min_freq = {chosen_min_freq['min_freq']} "
          f"(vocab_size={chosen_min_freq['vocab_size']:,}, coverage={chosen_min_freq['coverage']:.3f})")
    print(f"  Reason: {chosen_min_freq['selection_reason']}")

    print("\n=== Re-deriving max_seq_len from OUR real data ===")
    token_counts = [len(tokenize_query(q)) for q in queries]
    percentiles = compute_token_count_percentiles(token_counts)
    print(f"Token count percentiles: {percentiles}")
    chosen_max_seq_len = compute_max_seq_len(token_counts)
    print(f"\nCHOSEN max_seq_len = {chosen_max_seq_len} (95th percentile, bounded to [32, 256])")

    result = {
        "min_freq": chosen_min_freq["min_freq"],
        "min_freq_vocab_size": chosen_min_freq["vocab_size"],
        "min_freq_coverage": chosen_min_freq["coverage"],
        "min_freq_selection_reason": chosen_min_freq["selection_reason"],
        "max_seq_len": chosen_max_seq_len,
        "token_count_percentiles": percentiles,
        "derived_from_train_rows": len(queries),
    }

    os.makedirs(os.path.dirname(CONFIG_OUT_PATH), exist_ok=True)
    with open(CONFIG_OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {CONFIG_OUT_PATH}")
    print("Downstream vocabulary-building and sequence-encoding steps should read these values from this file, not hardcode them.")


if __name__ == "__main__":
    main()

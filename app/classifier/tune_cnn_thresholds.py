"""
Re-derives the CNN's ``min_freq`` and ``max_seq_len`` from the real
assembled train.csv and saves them to
config/classifier_cnn_thresholds.json. ``min_freq`` is chosen as the
largest value (smallest vocabulary) that still covers at least
``MIN_COVERAGE_TARGET`` of token occurrences; ``max_seq_len`` is the
95th percentile of the per-query token count, clamped to [32, 256].
Both values are computed from evidence each run, not hardcoded.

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
MIN_COVERAGE_TARGET = 0.95  # keep at least 95% of token occurrences


def choose_min_freq(results: list) -> dict:
    """Choose the largest ``min_freq`` (smallest vocabulary) that still
    meets the coverage target.

    Critical-token loss is reported but does not gate the choice, since
    static_features.py checks the same tokens independently by regex.
    The note distinguishes tokens genuinely pruned by the threshold from
    tokens absent from the data at any ``min_freq``.

    Parameters
    ----------
    results : list (required)
        The per-candidate rows from ``evaluate_min_freq_candidates``,
        ordered by ascending ``min_freq``.

    Returns
    -------
    dict
        The chosen row plus a ``selection_reason`` string; an empty dict
        if ``results`` is empty. If no candidate meets the target, the
        highest-coverage row is returned with a FALLBACK reason.

    Example
    -------
    >>> choose_min_freq(evaluate_min_freq_candidates(freq, [1, 2, 4], CRITICAL_TOKENS))
    {'min_freq': 4, 'vocab_size': 6627, 'coverage': 0.962, ..., 'selection_reason': 'largest min_freq meeting coverage>=0.95'}
    """
    if not results:
        return {}

    tokens_never_present = set(results[0]["critical_missing_tokens"])  # the most permissive (min_freq=1) result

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
    """Re-derive ``min_freq`` and ``max_seq_len`` from train.csv and
    write them to ``CONFIG_OUT_PATH``.

    Returns
    -------
    None
        Writes config/classifier_cnn_thresholds.json and prints the
        candidate evaluation table.

    Example
    -------
    >>> main()  # run as a script
    """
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

"""
Computes the 27 static features for train/val/test, fits a
StandardScaler on train only (val/test never influence the fit),
transforms all three splits, and saves the fitted scaler and the scaled
feature matrices under the processed-data directory. Persisting these
lets training skip recomputation and lets inference load the same
fitted scaler directly.

Usage:
    python app/classifier/build_static_feature_matrix.py
"""

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from static_features import compute_static_features_for_query, build_token_stats_from_train, STATIC_FEATURE_COLS, check_command_fallback

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Silence sqlglot's per-query "Falling back to parsing as a 'Command'"
# warning: _ast_facts()'s wrap-and-retry logic already handles that case,
# and an aggregated fallback-rate count is reported below instead.
logging.getLogger("sqlglot").setLevel(logging.ERROR)

PROCESSED_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "classifier"
)
SCALER_OUT_PATH = os.path.join(PROCESSED_DIR, "static_scaler.pkl")


def compute_feature_matrix(queries: list, rare_tokens: set) -> np.ndarray:
    """Compute the static feature matrix for a list of queries.

    Parameters
    ----------
    queries : list (required)
        The query strings.
    rare_tokens : set (required)
        The rare-token set from ``build_token_stats_from_train``.

    Returns
    -------
    numpy.ndarray
        An ``(len(queries), 27)`` ``float32`` array with columns in
        ``STATIC_FEATURE_COLS`` order.

    Example
    -------
    >>> compute_feature_matrix(["SELECT 1", "1' OR SLEEP(5)--"], set()).shape
    (2, 27)
    """
    rows = []
    for q in queries:
        feats = compute_static_features_for_query(q, rare_tokens=rare_tokens)
        rows.append([feats[col] for col in STATIC_FEATURE_COLS])
    return np.array(rows, dtype="float32")


def main():
    """Compute, scale, and persist the static feature matrices and the
    fitted scaler.

    Returns
    -------
    None
        Writes ``static_scaler.pkl`` and ``X_static_{train,val,test}.npy``
        to ``PROCESSED_DIR`` and prints a per-split Command-fallback
        rate.

    Example
    -------
    >>> main()  # run as a script
    """
    print("Loading train/val/test splits...")
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    print(f"  Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}\n")

    print("Building rare-token set from TRAIN ONLY (feeds f_rare_token_ratio)...")
    _, rare_tokens = build_token_stats_from_train(train_df["query"].tolist())
    print()

    print(f"Computing all {len(STATIC_FEATURE_COLS)} static features for each split...")
    X_static_train_raw = compute_feature_matrix(train_df["query"].tolist(), rare_tokens)
    X_static_val_raw = compute_feature_matrix(val_df["query"].tolist(), rare_tokens)
    X_static_test_raw = compute_feature_matrix(test_df["query"].tolist(), rare_tokens)
    print(f"  X_static_train_raw: {X_static_train_raw.shape}")
    print(f"  X_static_val_raw:   {X_static_val_raw.shape}")
    print(f"  X_static_test_raw:  {X_static_test_raw.shape}\n")

    print("Checking how many queries hit sqlglot's Command-fallback path per split "
          "(all correctly routed through wrap-and-retry regardless -- this is a rate report, not an error count)...")
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        fallback_count = sum(1 for q in split_df["query"] if check_command_fallback(str(q)))
        rate = fallback_count / len(split_df) if len(split_df) > 0 else 0.0
        print(f"  {name}: {fallback_count:,} / {len(split_df):,} ({rate:.2%})")
    print()

    print("Fitting StandardScaler on TRAIN ONLY, transforming all 3 splits "
          "(val/test never influence the fit -- same leakage discipline as the CNN vocabulary)...")
    scaler = StandardScaler()
    X_static_train = scaler.fit_transform(X_static_train_raw).astype("float32")
    X_static_val = scaler.transform(X_static_val_raw).astype("float32")
    X_static_test = scaler.transform(X_static_test_raw).astype("float32")

    print(f"\nPer-feature mean/scale learned from train (first 5 features shown):")
    for i, col in enumerate(STATIC_FEATURE_COLS[:5]):
        print(f"  {col}: mean={scaler.mean_[i]:.4f}, scale={scaler.scale_[i]:.4f}")

    print(f"\nSaving scaler to: {SCALER_OUT_PATH}")
    joblib.dump(scaler, SCALER_OUT_PATH)

    print("Saving scaled static feature matrices (.npy)...")
    np.save(os.path.join(PROCESSED_DIR, "X_static_train.npy"), X_static_train)
    np.save(os.path.join(PROCESSED_DIR, "X_static_val.npy"), X_static_val)
    np.save(os.path.join(PROCESSED_DIR, "X_static_test.npy"), X_static_test)

    print(f"\nDone. Saved to {PROCESSED_DIR}/:")
    print("  static_scaler.pkl, X_static_train.npy, X_static_val.npy, X_static_test.npy")


if __name__ == "__main__":
    main()

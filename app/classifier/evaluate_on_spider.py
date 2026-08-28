"""
Out-of-distribution generalization check against the Spider benchmark.
It loads the already-trained fusion model and the vocab/scaler
artifacts fit during training (nothing is refit here), combines
Spider's three files into one pool, and measures the false positive
rate: every Spider query is verifiably benign real SQL, so the only
possible error is a legitimate query being flagged as malicious. It
writes the full per-query predictions to spider_predictions.csv (used
later by the risk-tier calibration) and prints a sample of any false
positives.

Usage:
    python app/classifier/evaluate_on_spider.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from static_features import compute_static_features_for_query, build_token_stats_from_train, STATIC_FEATURE_COLS
from cnn_encoder import encode_queries

import joblib
import numpy as np
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "classifier")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "classifier")
THRESHOLDS_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "config", "classifier_cnn_thresholds.json")
MODEL_PATH = os.path.join(PROCESSED_DIR, "fusion_model.keras")

SPIDER_FILES = ["spider_test.json", "spider_train_others.json", "spider_train.json"]


def load_spider_combined() -> pd.DataFrame:
    """Load and concatenate the three Spider JSON files into one
    DataFrame.

    Returns
    -------
    pandas.DataFrame
        Columns ``query`` (benign SQL), ``db_id`` and ``source_file``.
        The latter two are kept for diagnostic breakdowns, not scoring.

    Example
    -------
    >>> load_spider_combined().columns.tolist()
    ['query', 'db_id', 'source_file']
    """
    all_records = []
    for fname in SPIDER_FILES:
        path = os.path.join(RAW_DIR, fname)
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        for rec in data:
            all_records.append({
                "query": rec["query"], "db_id": rec.get("db_id", ""), "source_file": fname,
            })
    return pd.DataFrame(all_records)


def main():
    """Score the Spider pool with the trained model, report the false
    positive rate, and write ``spider_predictions.csv``.

    Returns
    -------
    None
        Prints the FPR summary and a sample of false positives.

    Example
    -------
    >>> main()  # run as a script
    """
    print("Loading and combining Spider files (test + train_others + train)...")
    spider_df = load_spider_combined()
    print(f"  Total Spider queries: {len(spider_df):,}")
    print(f"  Breakdown by source file:\n{spider_df['source_file'].value_counts().to_string()}")
    print(f"  Distinct databases represented: {spider_df['db_id'].nunique():,}\n")

    print(f"Loading tuned thresholds from: {THRESHOLDS_PATH}")
    with open(THRESHOLDS_PATH, "r") as f:
        thresholds = json.load(f)
    max_seq_len = thresholds["max_seq_len"]

    print("Loading vocabulary + scaler (fit during training, reused as-is here -- never refit on Spider)...")
    with open(os.path.join(PROCESSED_DIR, "vocab.json"), "r") as f:
        vocab_data = json.load(f)
    vocab = vocab_data["vocab"]
    vocab_config = vocab_data["config"]
    scaler = joblib.load(os.path.join(PROCESSED_DIR, "static_scaler.pkl"))

    print("Loading train.csv to rebuild the rare-token set (same one used during training)...")
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    _, rare_tokens = build_token_stats_from_train(train_df["query"].tolist())

    print("\nEncoding Spider queries (sequences + static features)...")
    X_seq_spider = encode_queries(spider_df["query"].tolist(), vocab, vocab_config, max_seq_len)

    static_rows = []
    for q in spider_df["query"]:
        feats = compute_static_features_for_query(q, rare_tokens=rare_tokens)
        static_rows.append([feats[col] for col in STATIC_FEATURE_COLS])
    X_static_spider_raw = np.array(static_rows, dtype="float32")
    X_static_spider = scaler.transform(X_static_spider_raw).astype("float32")

    print(f"  X_seq_spider: {X_seq_spider.shape}  X_static_spider: {X_static_spider.shape}\n")

    print(f"Loading trained fusion model from: {MODEL_PATH}")
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Predicting on Spider (every row is genuinely benign -- only false positives are possible errors here)...")
    y_pred_proba = model.predict([X_seq_spider, X_static_spider], batch_size=256, verbose=0).ravel()
    y_pred = (y_pred_proba >= 0.5).astype(int)

    total = len(spider_df)
    false_positives = int(y_pred.sum())
    fpr = false_positives / total if total > 0 else 0.0

    print(f"\n=== SPIDER FALSE POSITIVE RATE (the real, decisive generalization check) ===")
    print(f"  Total Spider queries (all genuinely benign): {total:,}")
    print(f"  False positives (wrongly flagged as malicious): {false_positives:,}")
    print(f"  False positive rate: {fpr:.4%}")
    print(f"  Accuracy on this benign-only set: {1 - fpr:.4%}")
    print(f"\n  For reference -- the thesis's own numbers on this same kind of check:")
    print(f"    CNN-only:     75.00% accuracy (2,707 false positives)")
    print(f"    Fusion model: 99.18% accuracy (88 false positives)")

    spider_df["y_pred_proba"] = y_pred_proba
    spider_df["flagged"] = y_pred.astype(bool)
    out_path = os.path.join(PROCESSED_DIR, "spider_predictions.csv")
    spider_df.to_csv(out_path, index=False)
    print(f"\nSaved full predictions to: {out_path}")

    if false_positives > 0:
        print(f"\nSample of up to 10 false positives (worth inspecting directly -- do they share an obvious pattern?):")
        fps = spider_df[spider_df["flagged"]].sort_values("y_pred_proba", ascending=False).head(10)
        for _, row in fps.iterrows():
            print(f"  [{row['y_pred_proba']:.4f}] {row['query'][:120]}")


if __name__ == "__main__":
    main()

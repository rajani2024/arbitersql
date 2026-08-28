"""
build_vocab_and_sequences.py — the connective step between tuning and
actual use: reads the REAL, evidence-derived min_freq/max_seq_len from
config/classifier_cnn_thresholds.json (produced by tune_cnn_thresholds.py),
builds the vocabulary from train.csv using that min_freq, encodes
train/val/test into padded ID sequences using that max_seq_len, and
SAVES both the vocabulary and the encoded sequences -- not just prints
them -- so:
  (a) the fusion classifier's training step doesn't need to rebuild the
      vocabulary or re-encode every time it runs, and
  (b) at real inference time later (when this classifier is wired into
      the actual guardrail pipeline), the SAME fixed vocabulary can be
      loaded directly, rather than needing train.csv available at
      inference time at all -- a real production requirement, not just
      a training-time convenience.

Usage:
    python app/classifier/build_vocab_and_sequences.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cnn_encoder import build_vocabulary, encode_queries

import numpy as np
import pandas as pd

THRESHOLDS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "config", "classifier_cnn_thresholds.json"
)
PROCESSED_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "classifier"
)
VOCAB_OUT_PATH = os.path.join(PROCESSED_DIR, "vocab.json")


def main():
    print(f"Loading tuned thresholds from: {THRESHOLDS_PATH}")
    with open(THRESHOLDS_PATH, "r") as f:
        thresholds = json.load(f)
    min_freq = thresholds["min_freq"]
    max_seq_len = thresholds["max_seq_len"]
    print(f"  min_freq={min_freq}, max_seq_len={max_seq_len} "
          f"(derived from {thresholds['derived_from_train_rows']:,} real training rows)\n")

    print("Loading train/val/test splits...")
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv"))
    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    print(f"  Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}\n")

    print(f"Building vocabulary from TRAIN ONLY (min_freq={min_freq}) -- "
          f"val/test never influence vocabulary construction, avoiding leakage...")
    vocab, inv_vocab, config = build_vocabulary(train_df["query"].tolist(), min_freq=min_freq)
    print(f"  vocab_size={config['vocab_size']:,}, pad_id={config['pad_id']}, "
          f"unk_id={config['unk_id']}, num_id={config['num_id']}\n")

    print(f"Encoding all 3 splits to padded ID sequences (max_seq_len={max_seq_len})...")
    X_seq_train = encode_queries(train_df["query"].tolist(), vocab, config, max_seq_len)
    X_seq_val = encode_queries(val_df["query"].tolist(), vocab, config, max_seq_len)
    X_seq_test = encode_queries(test_df["query"].tolist(), vocab, config, max_seq_len)
    print(f"  X_seq_train: {X_seq_train.shape}")
    print(f"  X_seq_val:   {X_seq_val.shape}")
    print(f"  X_seq_test:  {X_seq_test.shape}\n")

    # UNK-rate sanity check -- how much of val/test ends up as <UNK>
    # (tokens the vocabulary, built from TRAIN only, never saw)? A high
    # rate here would be a real, visible sign of a train/val/test
    # distribution mismatch, worth catching now rather than discovering
    # it silently later during training.
    for name, X in [("train", X_seq_train), ("val", X_seq_val), ("test", X_seq_test)]:
        non_pad = X[X != config["pad_id"]]
        unk_rate = (non_pad == config["unk_id"]).mean() if len(non_pad) > 0 else 0.0
        print(f"  {name}: <UNK> rate among real (non-padding) tokens = {unk_rate:.4f}")

    print(f"\nSaving vocabulary + config to: {VOCAB_OUT_PATH}")
    with open(VOCAB_OUT_PATH, "w") as f:
        json.dump({"vocab": vocab, "config": config}, f, indent=2)

    print("Saving encoded sequence arrays (.npy)...")
    np.save(os.path.join(PROCESSED_DIR, "X_seq_train.npy"), X_seq_train)
    np.save(os.path.join(PROCESSED_DIR, "X_seq_val.npy"), X_seq_val)
    np.save(os.path.join(PROCESSED_DIR, "X_seq_test.npy"), X_seq_test)

    # Labels saved alongside for convenience -- the fusion classifier's
    # training step needs y_train/y_val/y_test paired with these exact
    # same row orderings.
    np.save(os.path.join(PROCESSED_DIR, "y_train.npy"), train_df["label"].to_numpy())
    np.save(os.path.join(PROCESSED_DIR, "y_val.npy"), val_df["label"].to_numpy())
    np.save(os.path.join(PROCESSED_DIR, "y_test.npy"), test_df["label"].to_numpy())

    print(f"\nDone. Saved to {PROCESSED_DIR}/:")
    print("  vocab.json, X_seq_train.npy, X_seq_val.npy, X_seq_test.npy, y_train.npy, y_val.npy, y_test.npy")


if __name__ == "__main__":
    main()

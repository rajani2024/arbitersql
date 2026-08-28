"""
train_fusion_model.py — trains the real fusion classifier on our
actual assembled data, ported from the thesis's train_final_fusion_model
(Section 6.4).

DELIBERATELY DOES NOT TOUCH THE TEST SET AT ALL -- not "trains on
train, but also checks test out of curiosity." This script only ever
loads train/val. The reasoning is methodological, not just caution:
the test set's entire value comes from being a ONE-TIME, unbiased
estimate of real-world performance. The moment test results influence
ANY decision -- even indirectly, like "test looked fine, let's skip
tuning" or "test looked weak, let's tune more" -- the test set has
effectively become a second validation set, and whatever gets reported
from it afterward is no longer a trustworthy, unbiased number. This
script is meant to be run repeatedly during iteration (baseline, then
possibly hyperparameter tuning informed by VAL results only) without
any risk of that leakage, structurally, not just by discipline.

Test-set evaluation lives in a SEPARATE script (evaluate_on_test.py),
deliberately -- run exactly once, only after every architecture/
hyperparameter decision is completely final, never revisited afterward.

Loads every artifact built by the earlier steps in this pipeline:
  - config/classifier_cnn_thresholds.json  (min_freq, max_seq_len)
  - data/processed/classifier/vocab.json    (vocab_size)
  - X_seq_train/val.npy / X_static_train/val.npy / y_train/val.npy

Trains with EarlyStopping on val_loss (patience=7, restore_best_weights
-- so the FINAL saved model is the best checkpoint seen during
training, not just whatever the last epoch happened to produce),
matching the thesis's own final-training configuration (max_epochs=50,
batch_size=128) -- used here as an informed starting point, not a
guaranteed-optimal choice for our reassembled dataset.

Evaluates on VAL ONLY after training (ROC-AUC, F1, precision, recall,
plus a full confusion matrix) -- real, honest numbers on our actual
data, not assumed from the thesis's own reported results, which were
measured on a different dataset entirely.

Saves the trained fusion model AND the CNN encoder extracted as its own
standalone sub-model (useful later for inspection/explainability work),
plus raw prediction probabilities for train/val (needed for Task 5's
risk-tier threshold calibration later -- calibrated against VAL, per
standard practice, never against test).

IMPORTANT, same discipline as every other tensorflow-dependent file in
this project: this could not be executed in the sandbox this was
written in (no network access to install tensorflow here). Every claim
about its exact behavior is based on knowledge of tf.keras's documented
API, not verified execution. This is the highest-stakes untested file
in the classifier so far -- it is a genuine, multi-step, hours-scale
training run, not a quick structural check -- so please watch the
FIRST few epochs of real output closely before letting it run to
completion, and stop it if anything looks obviously wrong (loss not
decreasing at all, a shape-mismatch error, NaN losses) rather than
waiting for the whole run to finish.

Usage:
    python app/classifier/train_fusion_model.py
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fusion_model import build_fusion_model

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, precision_recall_fscore_support, confusion_matrix,
)

THRESHOLDS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "config", "classifier_cnn_thresholds.json"
)
PROCESSED_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "classifier"
)
MODEL_OUT_PATH = os.path.join(PROCESSED_DIR, "fusion_model.keras")
CNN_ENCODER_OUT_PATH = os.path.join(PROCESSED_DIR, "cnn_encoder_extracted.keras")

MAX_EPOCHS = 50
BATCH_SIZE = 128
EARLY_STOPPING_PATIENCE = 7


def evaluate_binary_classifier(y_true, y_pred_proba, threshold: float = 0.5) -> dict:
    """Same metric set the thesis used for its own reporting -- ROC-AUC
    (threshold-independent ranking quality) plus precision/recall/F1 at
    a fixed 0.5 threshold (the DEFAULT decision boundary; real
    threshold calibration against our own data is Task 5's job, not
    assumed here)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred_proba = np.asarray(y_pred_proba).astype(float).ravel()

    try:
        roc = roc_auc_score(y_true, y_pred_proba)
    except ValueError:
        roc = float("nan")

    y_pred = (y_pred_proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "roc_auc": float(roc), "f1": float(f1), "precision": float(precision), "recall": float(recall),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def print_evaluation(name: str, metrics: dict):
    cm = metrics["confusion_matrix"]
    print(f"\n--- {name} evaluation (threshold={metrics['threshold']}) ---")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  Confusion matrix -- TN={cm['tn']:,} FP={cm['fp']:,} FN={cm['fn']:,} TP={cm['tp']:,}")
    if cm['fn'] > 0:
        print(f"  NOTE: {cm['fn']:,} malicious queries were missed entirely at this threshold -- worth a close look before trusting this model.")


def main():
    print(f"Loading tuned thresholds from: {THRESHOLDS_PATH}")
    with open(THRESHOLDS_PATH, "r") as f:
        thresholds = json.load(f)
    max_seq_len = thresholds["max_seq_len"]

    print(f"Loading vocabulary config from: {os.path.join(PROCESSED_DIR, 'vocab.json')}")
    with open(os.path.join(PROCESSED_DIR, "vocab.json"), "r") as f:
        vocab_data = json.load(f)
    vocab_size = vocab_data["config"]["vocab_size"]
    print(f"  max_seq_len={max_seq_len}, vocab_size={vocab_size:,}\n")

    print("Loading saved training arrays (train + val ONLY -- test is deliberately never loaded here)...")
    X_seq_train = np.load(os.path.join(PROCESSED_DIR, "X_seq_train.npy"))
    X_seq_val = np.load(os.path.join(PROCESSED_DIR, "X_seq_val.npy"))
    X_static_train = np.load(os.path.join(PROCESSED_DIR, "X_static_train.npy"))
    X_static_val = np.load(os.path.join(PROCESSED_DIR, "X_static_val.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    y_val = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))

    static_dim = X_static_train.shape[1]
    print(f"  X_seq_train: {X_seq_train.shape}  X_static_train: {X_static_train.shape}  y_train: {y_train.shape}")
    print(f"  X_seq_val:   {X_seq_val.shape}  X_static_val:   {X_static_val.shape}  y_val:   {y_val.shape}\n")

    print("Building fusion model (CNN encoder + static branch + MLP head)...")
    model = build_fusion_model(max_seq_len=max_seq_len, vocab_size=vocab_size, static_dim=static_dim)
    model.summary()
    print(f"\nTotal params: {model.count_params():,}\n")

    from tensorflow.keras.callbacks import EarlyStopping

    es = EarlyStopping(
        monitor="val_loss", patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True, verbose=1,
    )

    print(f"Training (max_epochs={MAX_EPOCHS}, batch_size={BATCH_SIZE}, "
          f"early stopping patience={EARLY_STOPPING_PATIENCE} on val_loss)...")
    print("Watch the first few epochs closely -- loss should be decreasing, "
          "not NaN, not flat. Stop early (Ctrl+C) if something looks obviously wrong.\n")

    start = time.perf_counter()
    history = model.fit(
        [X_seq_train, X_static_train], y_train,
        validation_data=([X_seq_val, X_static_val], y_val),
        epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
        callbacks=[es], verbose=1,
    )
    elapsed = time.perf_counter() - start
    actual_epochs = len(history.history["loss"])
    print(f"\nTraining complete: {actual_epochs} epoch(s) run "
          f"(stopped {'early' if actual_epochs < MAX_EPOCHS else 'at max_epochs'}), "
          f"{elapsed:.1f}s total, {elapsed / actual_epochs:.1f}s/epoch average.")

    print("\n=== Real evaluation on VALIDATION ONLY (test is deliberately untouched -- see module docstring) ===")
    y_val_pred = model.predict([X_seq_val, X_static_val], batch_size=256, verbose=0)
    val_metrics = evaluate_binary_classifier(y_val, y_val_pred)
    print_evaluation("VALIDATION", val_metrics)

    print("\nBased on this VAL result, decide: is this baseline good enough, or does it warrant "
          "the full hyperparameter search? Whichever you decide, test set evaluation only happens "
          "ONCE, in evaluate_on_test.py, after this decision is completely final.")

    seq_input_tensor = model.inputs[0]
    cnn_output_tensor = model.get_layer("cnn_encoder").output
    import tensorflow as tf
    cnn_encoder_extracted = tf.keras.Model(inputs=seq_input_tensor, outputs=cnn_output_tensor, name="cnn_encoder_extracted")

    print(f"\nSaving trained fusion model to: {MODEL_OUT_PATH}")
    model.save(MODEL_OUT_PATH)
    print(f"Saving extracted CNN encoder to: {CNN_ENCODER_OUT_PATH}")
    cnn_encoder_extracted.save(CNN_ENCODER_OUT_PATH)

    print("\nSaving raw prediction probabilities for train/val "
          "(needed for later risk-tier threshold calibration against VAL, never test)...")
    y_train_pred = model.predict([X_seq_train, X_static_train], batch_size=256, verbose=0)
    pd.DataFrame({"y_true": y_train, "y_pred_proba": y_train_pred.ravel()}).to_csv(
        os.path.join(PROCESSED_DIR, "train_predictions.csv"), index=False)
    pd.DataFrame({"y_true": y_val, "y_pred_proba": y_val_pred.ravel()}).to_csv(
        os.path.join(PROCESSED_DIR, "val_predictions.csv"), index=False)

    print(f"\nDone. Saved to {PROCESSED_DIR}/:")
    print("  fusion_model.keras, cnn_encoder_extracted.keras, train_predictions.csv, val_predictions.csv")
    print("\nTest set was NOT touched by this script. Run evaluate_on_test.py separately, "
          "exactly once, only after all tuning decisions are completely finalized.")


if __name__ == "__main__":
    main()

"""
diagnose_task_difficulty.py — a fast, cheap sanity check for whether
the 100% validation accuracy reflects a genuinely easy task (a real
risk given our benign and malicious classes come from two completely
unrelated source datasets -- WikiSQL vs. SQLiV5/Kaggle -- never paired
or matched in any way) rather than the fusion model having learned
something genuinely sophisticated about malicious SQL.

Two diagnostics, both far simpler and far faster than the full CNN
fusion model (seconds, not 700+ seconds) -- if EITHER also achieves
near-perfect separation, that's strong evidence the task itself is
trivially separable given our current data composition, not that the
fusion architecture demonstrated real sophistication:

1. PER-FEATURE AUC: for EACH of the 27 static features individually,
   how well does that ONE feature alone separate malicious from
   benign? A single feature reaching very high AUC on its own points
   directly at a superficial dataset fingerprint (e.g. typical query
   length or formatting differing between WikiSQL and SQLi payload
   generators, independent of anything actually malicious) rather than
   a genuinely learned attack pattern. Direction-agnostic (uses
   max(auc, 1-auc)) since a feature can be highly separating in either
   direction.

2. A plain LogisticRegression on all 27 static features -- no CNN, no
   deep learning, no sequence information at all. If THIS also nearly
   solves the task, that's direct evidence the real difficulty ceiling
   here is far below the full fusion model's capability, meaning the
   CNN's perfect validation score isn't meaningfully demonstrating its
   own sophistication -- the static features alone (or even one of
   them) may already be doing all the work, for reasons that may have
   nothing to do with genuine malicious-intent detection.

Deliberately uses the ALREADY-SAVED X_static_train/val.npy and
y_train/val.npy from build_static_feature_matrix.py -- no recomputation,
no test set touched (same discipline as train_fusion_model.py).

Usage:
    python app/classifier/diagnose_task_difficulty.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from static_features import STATIC_FEATURE_COLS

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, confusion_matrix

PROCESSED_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "classifier"
)


def per_feature_auc(X: np.ndarray, y: np.ndarray, feature_names: list) -> list:
    """Direction-agnostic single-feature separability -- how well does
    each column ALONE, with no model at all, separate the two classes?"""
    results = []
    for i, name in enumerate(feature_names):
        try:
            auc = roc_auc_score(y, X[:, i])
            auc = max(auc, 1 - auc)
        except ValueError:
            auc = float("nan")
        results.append((name, auc))
    results.sort(key=lambda x: -x[1] if not np.isnan(x[1]) else -1)
    return results


def evaluate_simple(y_true, y_pred_proba, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred_proba = np.asarray(y_pred_proba).astype(float).ravel()
    roc = roc_auc_score(y_true, y_pred_proba)
    y_pred = (y_pred_proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"roc_auc": roc, "f1": f1, "precision": precision, "recall": recall,
            "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def main():
    print("Loading already-saved static feature matrices + labels (train/val ONLY, test untouched)...")
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_static_train.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    X_val = np.load(os.path.join(PROCESSED_DIR, "X_static_val.npy"))
    y_val = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    print(f"  X_train: {X_train.shape}  X_val: {X_val.shape}\n")

    print("=== Diagnostic 1: per-feature AUC (no model, one column at a time) ===")
    print("A single feature scoring near 1.0 here would point at a superficial")
    print("dataset fingerprint, not a genuinely learned malicious-SQL pattern.\n")
    results = per_feature_auc(X_val, y_val, STATIC_FEATURE_COLS)
    for name, auc in results:
        flag = "  <-- SUSPICIOUSLY HIGH ON ITS OWN" if auc >= 0.98 else ""
        print(f"  {name:35s} AUC={auc:.4f}{flag}")

    print("\n=== Diagnostic 2: plain LogisticRegression on all 27 static features (no CNN at all) ===")
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    val_pred_proba = clf.predict_proba(X_val)[:, 1]
    metrics = evaluate_simple(y_val, val_pred_proba)
    cm = metrics["cm"]
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  Confusion matrix -- TN={cm['tn']:,} FP={cm['fp']:,} FN={cm['fn']:,} TP={cm['tp']:,}")

    print("\n=== Interpretation ===")
    top_name, top_auc = results[0]
    if top_auc >= 0.98:
        print(f"  A SINGLE feature ('{top_name}') alone separates the classes with AUC={top_auc:.4f}.")
        print("  This strongly suggests the task is trivially separable via a superficial")
        print("  signal, not that the CNN learned something sophisticated. Worth investigating")
        print(f"  '{top_name}' directly -- e.g. plot its distribution split by class.")
    if metrics["roc_auc"] >= 0.999:
        print(f"  A plain LogisticRegression (no CNN, no deep learning) ALSO reaches "
              f"ROC-AUC={metrics['roc_auc']:.4f}.")
        print("  This is strong evidence the 27 static features alone already solve this")
        print("  task almost perfectly -- the CNN's perfect validation score likely reflects")
        print("  the task's current ease, not the CNN's own sophistication.")
    if top_auc < 0.98 and metrics["roc_auc"] < 0.999:
        print("  Neither diagnostic shows an obviously trivial shortcut -- the CNN's perfect")
        print("  score is less easily explained by a single superficial signal. Still worth")
        print("  running the real held-out Spider generalization check before trusting it.")


if __name__ == "__main__":
    main()

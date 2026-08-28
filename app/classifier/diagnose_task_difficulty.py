"""
A fast diagnostic for whether near-perfect validation accuracy reflects
a genuinely easy task rather than a sophisticated learned model -- a
real risk, since the benign and malicious classes come from unrelated
source datasets that were never paired. It runs two checks against the
already-saved train/val static feature matrices (no recomputation, test
set untouched):

1. Per-feature AUC: how well each of the 27 static features alone
   separates the classes, direction-agnostic. A single feature near
   1.0 points to a superficial dataset fingerprint rather than a
   learned attack pattern.
2. A plain LogisticRegression on all 27 static features (no CNN). If
   this nearly solves the task, the static features alone are doing the
   work and the CNN's perfect score reflects task ease.

The script prints an interpretation of the two results together.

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
    """Score each feature's standalone class separability, direction-
    agnostic (``max(auc, 1 - auc)``).

    Parameters
    ----------
    X : numpy.ndarray (required)
        The static feature matrix.
    y : numpy.ndarray (required)
        Binary labels.
    feature_names : list (required)
        Column names aligned with ``X``.

    Returns
    -------
    list
        ``(feature_name, auc)`` tuples sorted by descending AUC; ``auc``
        is ``nan`` when it cannot be computed.

    Example
    -------
    >>> per_feature_auc(X_val, y_val, STATIC_FEATURE_COLS)[0]
    ('f_risky_function_count', 0.994)
    """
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
    """Compute ROC-AUC plus precision/recall/F1 and a confusion matrix
    at a fixed threshold.

    Parameters
    ----------
    y_true : array-like (required)
        True binary labels.
    y_pred_proba : array-like (required)
        Predicted positive-class probabilities.
    threshold : float, optional (default 0.5)
        Decision boundary.

    Returns
    -------
    dict
        ``{"roc_auc", "f1", "precision", "recall", "cm": {"tn", "fp",
        "fn", "tp"}}``.

    Example
    -------
    >>> evaluate_simple([0, 1], [0.1, 0.9])["roc_auc"]
    1.0
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred_proba = np.asarray(y_pred_proba).astype(float).ravel()
    roc = roc_auc_score(y_true, y_pred_proba)
    y_pred = (y_pred_proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"roc_auc": roc, "f1": f1, "precision": precision, "recall": recall,
            "cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def main():
    """Run both task-difficulty diagnostics and print an interpretation.

    Returns
    -------
    None
        Prints the per-feature AUC table, the LogisticRegression
        metrics, and a combined interpretation.

    Example
    -------
    >>> main()  # run as a script
    """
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

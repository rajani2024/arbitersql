"""
The only script in this pipeline that touches the test set. It loads
the model already trained by train_fusion_model.py (it does not
retrain), evaluates it on the held-out test split, prints the final
metrics, and saves the raw test predictions. It prompts for
confirmation that all tuning decisions were finalized against
validation first, since re-running it after seeing the result and
changing anything would turn the test set into a second validation set.

Usage:
    python app/classifier/evaluate_on_test.py
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, confusion_matrix

PROCESSED_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "classifier"
)
MODEL_PATH = os.path.join(PROCESSED_DIR, "fusion_model.keras")


def evaluate_binary_classifier(y_true, y_pred_proba, threshold: float = 0.5) -> dict:
    """Compute ROC-AUC plus precision/recall/F1 and a confusion matrix
    at a fixed decision threshold.

    Parameters
    ----------
    y_true : array-like (required)
        True binary labels.
    y_pred_proba : array-like (required)
        Predicted probabilities of the positive class.
    threshold : float, optional (default 0.5)
        Decision boundary applied to the probabilities.

    Returns
    -------
    dict
        ``{"roc_auc", "f1", "precision", "recall", "threshold",
        "confusion_matrix": {"tn", "fp", "fn", "tp"}}``.

    Example
    -------
    >>> evaluate_binary_classifier([0, 1], [0.2, 0.8])["f1"]
    1.0
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred_proba = np.asarray(y_pred_proba).astype(float).ravel()
    try:
        roc = roc_auc_score(y_true, y_pred_proba)
    except ValueError:
        roc = float("nan")
    y_pred = (y_pred_proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "roc_auc": float(roc), "f1": float(f1), "precision": float(precision), "recall": float(recall),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    """Evaluate the saved model on the test split, print the final
    metrics, and write ``test_predictions.csv``.

    Returns
    -------
    None
        Returns early without evaluating if the confirmation prompt is
        not answered ``yes``.

    Example
    -------
    >>> main()  # run as a script
    """
    print("=" * 70)
    print("FINAL TEST SET EVALUATION -- this should only ever be run ONCE,")
    print("after every tuning decision is completely finalized against VAL.")
    print("=" * 70)
    confirm = input("\nHas every architecture/hyperparameter decision already been "
                     "finalized based on VAL results alone? Type 'yes' to proceed: ")
    if confirm.strip().lower() != "yes":
        print("Stopped. Finalize decisions against VAL first, then run this once.")
        return

    print(f"\nLoading trained model from: {MODEL_PATH}")
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_PATH)

    print("Loading TEST data (only ever loaded here, in this script)...")
    X_seq_test = np.load(os.path.join(PROCESSED_DIR, "X_seq_test.npy"))
    X_static_test = np.load(os.path.join(PROCESSED_DIR, "X_static_test.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))
    print(f"  X_seq_test: {X_seq_test.shape}  X_static_test: {X_static_test.shape}  y_test: {y_test.shape}\n")

    y_test_pred = model.predict([X_seq_test, X_static_test], batch_size=256, verbose=0)
    metrics = evaluate_binary_classifier(y_test, y_test_pred)

    cm = metrics["confusion_matrix"]
    print(f"--- FINAL TEST evaluation (threshold={metrics['threshold']}) ---")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  Confusion matrix -- TN={cm['tn']:,} FP={cm['fp']:,} FN={cm['fn']:,} TP={cm['tp']:,}")
    if cm["fn"] > 0:
        print(f"  NOTE: {cm['fn']:,} malicious queries were missed entirely at this threshold.")

    pd.DataFrame({"y_true": y_test, "y_pred_proba": y_test_pred.ravel()}).to_csv(
        os.path.join(PROCESSED_DIR, "test_predictions.csv"), index=False)
    print(f"\nSaved raw predictions to: {os.path.join(PROCESSED_DIR, 'test_predictions.csv')}")
    print("\nThis is the final, reportable number for this model. Do not retrain or retune based on this result.")


if __name__ == "__main__":
    main()

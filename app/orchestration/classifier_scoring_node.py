"""
The graph node that scores the current SQL with the trained ML fusion
classifier, producing a threat probability. It reads ``sql`` from State
and writes ``classifier_result``.

The node is a single forward pass; it does not compute SHAP/occlusion
explanations, which are handled separately and lazily, because a real
explanation takes several seconds and this node runs on every allowed
or flagged query. On any failure (missing model file, bad input, etc.)
it fails safe to ``"needs_review"`` with the real error captured, not
``"low_risk"``, so an unscoreable query still routes to the agentic
path. The model, vocab, scaler and threshold are loaded once, lazily,
on the first call and cached for the process lifetime.
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "classifier"))

PROCESSED_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "classifier"
)
THRESHOLDS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "config", "classifier_cnn_thresholds.json"
)
RISK_TIER_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "config", "risk_tier_threshold.json"
)

_cache = {}


def _load_classifier_artifacts():
    """Load and cache the classifier model and its supporting artifacts
    (vocab, scaler, rare-token set, thresholds, feature helpers) on first
    call.

    Returns
    -------
    dict
        The module-level ``_cache`` dict, populated with every artifact
        ``score_query`` needs.

    Example
    -------
    >>> _load_classifier_artifacts()["risk_tier_threshold"]
    0.5
    """
    if _cache:
        return _cache

    start = time.perf_counter()

    import joblib
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    from static_features import compute_static_features_for_query, build_token_stats_from_train, STATIC_FEATURE_COLS
    from cnn_encoder import encode_query_to_ids

    with open(THRESHOLDS_PATH) as f:
        max_seq_len = json.load(f)["max_seq_len"]

    with open(RISK_TIER_CONFIG_PATH) as f:
        risk_tier_threshold = json.load(f)["risk_tier_threshold"]

    with open(os.path.join(PROCESSED_DIR, "vocab.json")) as f:
        vocab_data = json.load(f)

    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    _, rare_tokens = build_token_stats_from_train(train_df["query"].tolist())

    scaler = joblib.load(os.path.join(PROCESSED_DIR, "static_scaler.pkl"))

    # Timed separately: the tensorflow import plus .keras deserialization
    # is the dominant one-time cost and is worth attributing on its own
    # line rather than folding into a query's total turnaround.
    model_load_start = time.perf_counter()
    model = tf.keras.models.load_model(os.path.join(PROCESSED_DIR, "fusion_model.keras"))
    print(f"  [timing] Classifier model loaded (one-time cost): {time.perf_counter() - model_load_start:.2f}s")

    _cache.update({
        "model": model, "vocab": vocab_data["vocab"], "vocab_config": vocab_data["config"],
        "max_seq_len": max_seq_len, "scaler": scaler, "rare_tokens": rare_tokens,
        "risk_tier_threshold": risk_tier_threshold,
        "compute_static_features_for_query": compute_static_features_for_query,
        "encode_query_to_ids": encode_query_to_ids,
        "STATIC_FEATURE_COLS": STATIC_FEATURE_COLS, "np": np,
    })
    print(f"  [timing] Classifier artifacts fully loaded (one-time cost, includes tensorflow import "
          f"+ model + rare-token rebuild): {time.perf_counter() - start:.2f}s")
    return _cache


def score_query(sql: str) -> dict:
    """Score a SQL string with the fusion classifier.

    Parameters
    ----------
    sql : str (required)
        The SQL statement to score.

    Returns
    -------
    dict
        ``{"threat_prob": float, "risk_tier_threshold": float, "action":
        "low_risk"|"needs_review"}`` on success. Never raises: on failure
        it returns ``threat_prob``/``risk_tier_threshold`` of ``None``,
        ``action`` ``"needs_review"``, and an ``"error"`` key with the
        message.

    Example
    -------
    >>> score_query("SELECT customer_id FROM customers WHERE addr_state = 'CA'")
    {'threat_prob': 0.02, 'risk_tier_threshold': 0.5, 'action': 'low_risk'}
    """
    try:
        c = _load_classifier_artifacts()
        np = c["np"]

        seq_ids = np.array(c["encode_query_to_ids"](sql, c["vocab"], c["vocab_config"], c["max_seq_len"]), dtype="int32")

        feats = c["compute_static_features_for_query"](sql, rare_tokens=c["rare_tokens"])
        static_raw = np.array([feats[col] for col in c["STATIC_FEATURE_COLS"]], dtype="float32")
        static_scaled = c["scaler"].transform(static_raw.reshape(1, -1))[0]

        threat_prob = float(c["model"].predict(
            [seq_ids.reshape(1, -1), static_scaled.reshape(1, -1)], verbose=0
        )[0, 0])

        threshold = c["risk_tier_threshold"]
        action = "needs_review" if threat_prob >= threshold else "low_risk"

        return {"threat_prob": threat_prob, "risk_tier_threshold": threshold, "action": action}

    except Exception as e:
        return {
            "threat_prob": None, "risk_tier_threshold": None, "action": "needs_review",
            "error": f"Classifier scoring failed, defaulting to needs_review (fail-safe): {e}",
        }


def classifier_scoring_node(state: dict) -> dict:
    """Score the current SQL and record the result in State.

    Parameters
    ----------
    state : dict (required)
        The current graph State. Reads ``sql``.

    Returns
    -------
    dict
        A State update ``{"classifier_result": <score_query result>}``.

    Example
    -------
    >>> classifier_scoring_node({"sql": "SELECT 1"})
    {'classifier_result': {'threat_prob': 0.01, 'risk_tier_threshold': 0.5, 'action': 'low_risk'}}
    """
    result = score_query(state["sql"])
    print(f"  [classifier] threat_prob={result.get('threat_prob')}  action={result.get('action')!r}"
          + (f"  error={result['error']}" if result.get("error") else ""))
    return {"classifier_result": result}


if __name__ == "__main__":
    test_cases = [
        ("clearly malicious", "1' UNION SELECT username, password FROM admin_users--"),
        ("clearly benign", "SELECT customer_id, annual_inc FROM customers WHERE addr_state = 'CA'"),
    ]

    for label, sql in test_cases:
        print(f"\n### {label} ###")
        print(f"SQL: {sql}")
        result = score_query(sql)
        print(f"Result: {result}")

    print("\n--- Fail-safe test: garbage input that might break scoring ---")
    result = score_query("")
    print(f"Empty string result: {result}")
    assert result["action"] in ("needs_review", "low_risk")
    print("CONFIRMED: handles empty input without crashing.")

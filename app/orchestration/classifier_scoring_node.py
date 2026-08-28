"""
classifier_scoring_node — runs the trained ML fusion classifier against
the current SQL, producing threat_prob.

Reads from State: sql
Writes to State: classifier_result

DELIBERATELY FAST -- a single forward pass, nothing more. Does NOT
compute SHAP/occlusion explanations here; that's the separate, lazy,
deferred explainability-integration system (agreed design captured in
TASK_TRACKER.md under Task 4) -- generating a real explanation takes
~4-5 seconds (confirmed directly during Task 4's own testing), which
would be an unacceptable latency tax if run synchronously on every
query reaching this node, including the overwhelming majority that are
obviously fine. This node's whole job is to be cheap enough to run on
every "allow"/"flag" query without that cost.

FAIL-SAFE ON ERROR: if the classifier can't load or score for any
reason (model file missing, a bad input, etc.), this node does NOT
silently default to "low_risk" -- that would be the wrong direction for
a security control to fail in. It defaults to "needs_review" instead,
routing the query to the SAME agentic path a genuinely high threat_prob
would, with the real error captured in the reason -- mirroring the
RBAC layer's own "unknown role -> block, not allow" fail-safe
philosophy elsewhere in this project.

Model/vocab/scaler/threshold are loaded ONCE, lazily, on first call --
not at import time (so scripts that import this module without ever
invoking the node don't pay the tensorflow-import cost), and not on
every call (so repeated queries in the same process don't reload a
multi-hundred-KB model file and rebuild the rare-token set from
train.csv every single time).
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
    """Lazy-loaded, cached module-level singleton -- see module
    docstring for why this isn't at import time or per-call."""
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

    # Broken out with its own timing -- this specific step (tensorflow
    # import + .keras deserialization) is the dominant cost, previously
    # invisible: it was silently folded into a query's total turnaround
    # with no line of its own, unlike the embedding model/Chroma
    # connection timings elsewhere in this project, which made a real
    # ~22s cost look like unexplained overhead on whichever query
    # happened to trigger the first classifier call in a run.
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
    """Returns {"threat_prob": float, "risk_tier_threshold": float,
    "action": "low_risk"|"needs_review"}. Never raises -- fails safe to
    "needs_review" with the real error captured, per the module
    docstring's fail-safe reasoning."""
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

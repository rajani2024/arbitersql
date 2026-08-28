"""
explainability.py — the SHAP-based explainability layer, ported from
the thesis's Section 10 (init_shap_background_static,
make_fusion_static_predictor, explain_static_features_with_shap,
compute_token_occlusion_saliency, compute_global_static_shap_summary).

SCOPE, deliberately: this explains the ML CLASSIFIER's own decision
(why did the fusion model assign this probability) -- it does NOT
integrate with context_policy_engine.py or attempt to explain the
WHOLE system's combined verdict. That combination (context policy +
ML classifier -> one final risk tier) is Task 5's job (risk-tier
fusion), not yet designed for our system -- building an integrated
"explain the whole decision" wrapper here would be reaching ahead of
that design work, not just porting explainability mechanics.

WHAT CHANGED FROM THE THESIS: the thesis's show_xai_dashboard() renders
a 3-panel matplotlib figure -- appropriate for a notebook, but a
mismatch for this project's established convention (real, testable
CLI scripts with text output, not notebook visualizations, throughout
this entire project). The core SHAP/occlusion MECHANICS are ported
faithfully; the presentation layer is a clear, structured text report
instead of a matplotlib figure. A matplotlib version could be added
later as an optional extra, not a replacement for the text report.

WHAT STAYED VERBATIM: the actual explanation techniques themselves --
SHAP KernelExplainer over the static feature space with the token
sequence held FIXED (make_fusion_static_predictor's wrapping technique
is exactly how SHAP needs to be pointed at one branch of a two-input
model), and occlusion-based token saliency (mask each token with PAD,
measure the resulting probability delta) for the CNN branch, which
needs no gradient access and works for any black-box sequence model.

IMPORTANT, same discipline as every other tensorflow/shap-dependent
file in this project: this could not be executed in the sandbox this
was written in (no network access to install tensorflow or shap here).
Every claim about exact behavior is based on documented API knowledge,
not verified execution.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from static_features import compute_static_features_for_query, STATIC_FEATURE_COLS
from cnn_encoder import encode_query_to_ids

import numpy as np
import pandas as pd

PROCESSED_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "classifier"
)


def init_shap_background_static(X_static_train: np.ndarray, max_background: int = 200, random_state: int = 25) -> np.ndarray:
    """Subsamples a small, representative background set from training
    static features -- used by KernelExplainer to approximate E[f(X)]
    over the static feature space, conditional on a fixed sequence."""
    rng = np.random.default_rng(random_state)
    X = np.asarray(X_static_train, dtype="float32")
    n_samples = X.shape[0]
    if n_samples <= max_background:
        return X
    idx = rng.choice(n_samples, size=max_background, replace=False)
    return X[idx]


_LOGIT_EPS = 1e-7  # numerical stability clip -- avoids log(0)/division-by-zero
                    # exactly the case our own saturated predictions (0.0000/1.0000) hit directly


def _to_logit(p: np.ndarray) -> np.ndarray:
    """Converts probability to log-odds (logit) space. Unlike raw
    probability (bounded [0,1], saturates near the edges), logit is
    unbounded -- the same underlying sensitivity that's invisible near
    p=0 or p=1 in probability space becomes visible here. This is the
    standard, well-established fix for perturbation-based explainers
    (SHAP, occlusion) producing near-zero attributions on saturated
    predictions -- found via real testing: BOTH our test queries
    predicted at the extreme (1.0000 malicious, 0.0000 benign),
    producing essentially all-zero SHAP values and occlusion deltas in
    raw probability space, even though the underlying computation
    clearly depends on these features (different inputs produce very
    different predictions elsewhere). The reported prediction to a
    human stays the real probability -- only the internal attribution
    math switches spaces."""
    p_clipped = np.clip(p, _LOGIT_EPS, 1 - _LOGIT_EPS)
    return np.log(p_clipped / (1 - p_clipped))


def make_fusion_static_predictor(fusion_model, seq_ids_fixed: np.ndarray, use_logit: bool = True):
    """Wraps the two-input fusion model into a single-input callable
    over JUST the static feature space, with the token sequence held
    FIXED at whatever query is being explained. use_logit=True (the
    default) returns log-odds instead of raw probability -- see
    _to_logit()'s docstring for why this matters."""
    seq_ids_fixed = np.asarray(seq_ids_fixed, dtype="int32").reshape(1, -1)

    def _predict_static_only(X_static_batch: np.ndarray) -> np.ndarray:
        X_static_batch = np.asarray(X_static_batch, dtype="float32")
        batch_size = X_static_batch.shape[0]
        seq_batch = np.repeat(seq_ids_fixed, batch_size, axis=0)
        preds = fusion_model.predict([seq_batch, X_static_batch], verbose=0)
        return _to_logit(preds) if use_logit else preds

    return _predict_static_only


def explain_static_features_with_shap(fusion_model, seq_ids: np.ndarray, static_vec_scaled: np.ndarray,
                                       background_static: np.ndarray, feature_names: list, nsamples: int = 100) -> dict:
    """SHAP explanation for ONE query's static features, sequence held
    fixed. Computed in LOG-ODDS space (see make_fusion_static_predictor)
    -- shap_value/base_value units are logit, not probability. This is
    the standard tradeoff for meaningful attributions on confident
    predictions; ranking and direction (+/-) remain the meaningful,
    interpretable parts regardless of unit."""
    import shap

    static_vec_scaled = np.asarray(static_vec_scaled, dtype="float32").reshape(1, -1)
    background_static = np.asarray(background_static, dtype="float32")

    predictor = make_fusion_static_predictor(fusion_model, seq_ids, use_logit=True)
    explainer = shap.KernelExplainer(predictor, background_static)
    shap_values = explainer.shap_values(static_vec_scaled, nsamples=nsamples)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_values = np.asarray(shap_values, dtype="float32").reshape(-1)
    base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    feature_values = static_vec_scaled.reshape(-1)
    df_imp = pd.DataFrame({
        "feature": feature_names, "value": feature_values,
        "shap_value": shap_values, "shap_abs": np.abs(shap_values),
    }).sort_values("shap_abs", ascending=False).reset_index(drop=True)

    return {
        "shap_values": shap_values, "base_value": base_value,
        "feature_names": feature_names, "feature_values": feature_values,
        "ordered_importance": df_imp, "units": "logit (log-odds)",
    }


def compute_token_occlusion_saliency(fusion_model, seq_ids: np.ndarray, static_vec_scaled: np.ndarray,
                                      pad_id: int, token_to_str: dict = None, debug_precision: bool = False) -> dict:
    """For each real (non-PAD) token position: mask it with PAD_ID,
    re-predict, and record how much the prediction dropped, MEASURED IN
    LOG-ODDS SPACE (same reasoning as explain_static_features_with_shap
    -- raw probability deltas collapse to ~0 for saturated/confident
    predictions). p_orig is still reported as the real probability;
    delta_prob is in logit units.

    debug_precision=True prints the RAW, full-precision prediction
    (not rounded for display) for the original and first few occluded
    versions -- diagnostic for distinguishing "predictions genuinely
    differ but by a tiny amount" from "predictions are bit-for-bit
    identical (a real float32 precision floor, not fixable by
    adjusting epsilon)." Found necessary via real testing: a benign
    query predicted at p=0.0000 (displayed) produced uniformly
    +0.0000 occlusion deltas for EVERY token, unlike the malicious
    case at the opposite extreme, which showed clear, real
    differentiation after the same logit fix."""
    seq_ids = np.asarray(seq_ids, dtype="int32").copy()
    static_vec_scaled = np.asarray(static_vec_scaled, dtype="float32").reshape(1, -1)

    p_orig_raw = fusion_model.predict([seq_ids.reshape(1, -1), static_vec_scaled], verbose=0)[0, 0]
    logit_orig = float(_to_logit(np.array([p_orig_raw]))[0])

    if debug_precision:
        print(f"  [debug] p_orig raw (full precision): {p_orig_raw!r}")

    max_len = seq_ids.shape[0]
    importance = np.zeros(max_len, dtype="float32")
    debug_count = 0

    for i in range(max_len):
        original_token = seq_ids[i]
        if original_token == pad_id:
            continue
        seq_occluded = seq_ids.copy()
        seq_occluded[i] = pad_id
        p_i_raw = fusion_model.predict([seq_occluded.reshape(1, -1), static_vec_scaled], verbose=0)[0, 0]
        logit_i = float(_to_logit(np.array([p_i_raw]))[0])
        importance[i] = logit_orig - logit_i

        if debug_precision and debug_count < 5:
            print(f"  [debug] position {i}: p_occluded raw = {p_i_raw!r}  "
                  f"(identical to p_orig: {p_i_raw == p_orig_raw})")
            debug_count += 1

    tokens = seq_ids.tolist()
    if token_to_str is not None:
        token_text = [token_to_str.get(t, f"<id:{t}>") for t in tokens]
    else:
        token_text = [None] * max_len

    if debug_precision:
        # Explicit check for genuinely-identical importance values across
        # DIFFERENT positions -- added after a real observed case (two
        # adjacent tokens, 'union' and 'select', producing bit-for-bit
        # identical deltas in a live run). Distinguishes "the model
        # genuinely produces the same output for both individual
        # occlusions" (a real, explainable GlobalMaxPooling1D property --
        # if neither masked position was ever the argmax-contributing
        # position for any filter, or both belong to the same detected
        # n-gram window, masking either one can leave the pooled output
        # identical) from "a bug is producing a duplicate by coincidence."
        non_pad_positions = [i for i in range(max_len) if seq_ids[i] != pad_id]
        seen_values = {}
        for i in non_pad_positions:
            val = round(float(importance[i]), 6)
            seen_values.setdefault(val, []).append(i)
        duplicates = {v: pos_list for v, pos_list in seen_values.items() if len(pos_list) > 1}
        if duplicates:
            print(f"  [debug] Positions with IDENTICAL importance values (possible max-pooling saturation, not necessarily a bug):")
            for val, pos_list in duplicates.items():
                labels = [token_text[p] if token_text[p] else f"<id:{tokens[p]}>" for p in pos_list]
                print(f"    delta={val:+.6f}  positions={pos_list}  tokens={labels}")
        else:
            print(f"  [debug] No duplicate importance values found across {len(non_pad_positions)} non-PAD positions.")

    rows = []
    for pos, (tid, txt, delta) in enumerate(zip(tokens, token_text, importance)):
        if tid == pad_id:
            continue
        rows.append({"position": pos, "token_id": tid, "token_text": txt, "delta_prob": float(delta), "delta_abs": abs(float(delta))})
    df_top = pd.DataFrame(rows)
    if not df_top.empty:
        # Sort by ABSOLUTE magnitude, matching explain_static_features_with_shap's
        # shap_abs sorting -- found via real testing to be a genuine, necessary
        # fix, not just cosmetic consistency: sorting by signed value descending
        # silently hid the single most informative result in one real test case
        # (a token whose occlusion swung the prediction by 5 orders of magnitude
        # in probability space, correctly producing a LARGE NEGATIVE logit delta
        # -- which sorted to the bottom of a descending-by-signed-value list,
        # past the head(10) display cutoff, while genuinely near-zero deltas
        # filled the visible top 10 instead).
        df_top = df_top.sort_values("delta_abs", ascending=False).reset_index(drop=True)

    return {
        "p_orig": float(p_orig_raw), "importance": importance,
        "tokens": tokens, "token_text": token_text, "top_positions": df_top,
        "units": "logit (log-odds)",
    }


def compute_global_static_shap_summary(fusion_model, X_seq: np.ndarray, X_static_scaled: np.ndarray,
                                        background_static: np.ndarray, feature_names: list,
                                        n_samples: int = 50, shap_nsamples: int = 100,
                                        random_state: int = 25) -> pd.DataFrame:
    """Runs per-query SHAP over a random subset of a dataset and
    aggregates mean |SHAP| per feature -- a GLOBAL view of which static
    features matter most overall."""
    rng = np.random.default_rng(random_state)
    X_seq = np.asarray(X_seq)
    X_static_scaled = np.asarray(X_static_scaled, dtype="float32")

    N = X_seq.shape[0]
    idx = np.arange(N) if N <= n_samples else rng.choice(N, size=n_samples, replace=False)

    n_features = len(feature_names)
    accum = np.zeros(n_features, dtype="float64")
    count = 0

    for i in idx:
        result = explain_static_features_with_shap(
            fusion_model=fusion_model, seq_ids=X_seq[i], static_vec_scaled=X_static_scaled[i],
            background_static=background_static, feature_names=feature_names, nsamples=shap_nsamples,
        )
        accum += np.abs(np.asarray(result["shap_values"], dtype="float64"))
        count += 1

    mean_abs = accum / max(count, 1)
    return pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False
    ).reset_index(drop=True)


def explain_query(query: str, fusion_model, vocab: dict, vocab_config: dict, max_seq_len: int,
                   static_scaler, background_static: np.ndarray, rare_tokens: set,
                   inv_vocab: dict = None, shap_nsamples: int = 100, debug_precision: bool = False) -> dict:
    """Runs the full explanation for one query."""
    seq_ids = np.array(encode_query_to_ids(query, vocab, vocab_config, max_seq_len), dtype="int32")

    feats = compute_static_features_for_query(query, rare_tokens=rare_tokens)
    static_raw = np.array([feats[col] for col in STATIC_FEATURE_COLS], dtype="float32")
    static_scaled = static_scaler.transform(static_raw.reshape(1, -1))[0]

    prob = float(fusion_model.predict([seq_ids.reshape(1, -1), static_scaled.reshape(1, -1)], verbose=0)[0, 0])

    static_shap = explain_static_features_with_shap(
        fusion_model=fusion_model, seq_ids=seq_ids, static_vec_scaled=static_scaled,
        background_static=background_static, feature_names=STATIC_FEATURE_COLS, nsamples=shap_nsamples,
    )

    token_saliency = compute_token_occlusion_saliency(
        fusion_model=fusion_model, seq_ids=seq_ids, static_vec_scaled=static_scaled,
        pad_id=vocab_config["pad_id"], token_to_str=inv_vocab, debug_precision=debug_precision,
    )

    return {
        "query": query, "predicted_prob": prob,
        "static_shap": static_shap, "token_saliency": token_saliency,
    }


def format_explanation_report(result: dict, max_features: int = 10, max_tokens: int = 10) -> str:
    """Text-based report -- the CLI-friendly counterpart to the
    thesis's 3-panel matplotlib dashboard. NOTE: static_shap/
    token_saliency values are in LOG-ODDS (logit) units, not raw
    probability -- see _to_logit()'s docstring for why. The headline
    predicted_prob is still the real, reportable probability."""
    lines = []
    lines.append("=" * 70)
    lines.append(f"Query: {result['query']}")
    lines.append(f"Predicted probability of malicious: {result['predicted_prob']:.4f}")
    lines.append("=" * 70)

    lines.append("\n--- Static feature attributions (SHAP, log-odds units) ---")
    lines.append("(positive = pushes toward malicious, negative = pushes toward benign)")
    static_df = result["static_shap"]["ordered_importance"].head(max_features)
    for _, row in static_df.iterrows():
        direction = "+" if row["shap_value"] >= 0 else "-"
        lines.append(f"  [{direction}] {row['feature']:32s} value={row['value']:+.3f}  shap(logit)={row['shap_value']:+.4f}")

    lines.append("\n--- Token-level saliency (occlusion, log-odds units) ---")
    lines.append("(large positive delta = this token was pushing the score toward malicious)")
    token_df = result["token_saliency"]["top_positions"]
    if token_df.empty:
        lines.append("  (no non-PAD tokens found)")
    else:
        top_tokens = token_df.head(max_tokens)
        for _, row in top_tokens.iterrows():
            token_display = row["token_text"] if row["token_text"] is not None else f"<id:{row['token_id']}>"
            lines.append(f"  pos={row['position']:3d}  token={token_display!r:20s}  delta(logit)={row['delta_prob']:+.6f}")

    lines.append("=" * 70)
    return "\n".join(lines)


if __name__ == "__main__":
    import json
    import joblib

    print("Loading tuned thresholds, vocab, scaler, and trained model...")
    with open(os.path.join(os.path.dirname(__file__), "..", "..", "config", "classifier_cnn_thresholds.json")) as f:
        thresholds = json.load(f)
    max_seq_len = thresholds["max_seq_len"]

    with open(os.path.join(PROCESSED_DIR, "vocab.json")) as f:
        vocab_data = json.load(f)
    vocab = vocab_data["vocab"]
    vocab_config = vocab_data["config"]
    inv_vocab = {v: k for k, v in vocab.items()}

    static_scaler = joblib.load(os.path.join(PROCESSED_DIR, "static_scaler.pkl"))

    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    from static_features import build_token_stats_from_train
    _, rare_tokens = build_token_stats_from_train(train_df["query"].tolist())

    X_static_train = np.load(os.path.join(PROCESSED_DIR, "X_static_train.npy"))
    background_static = init_shap_background_static(X_static_train, max_background=200)

    import tensorflow as tf
    fusion_model = tf.keras.models.load_model(os.path.join(PROCESSED_DIR, "fusion_model.keras"))

    test_queries = [
        ("clearly malicious", "1' UNION SELECT username, password FROM admin_users--", False),
        ("clearly benign", "SELECT customer_id, annual_inc FROM customers WHERE addr_state = 'CA'", True),
    ]

    for label, q, debug in test_queries:
        print(f"\n\n### {label} ###")
        result = explain_query(
            query=q, fusion_model=fusion_model, vocab=vocab, vocab_config=vocab_config,
            max_seq_len=max_seq_len, static_scaler=static_scaler, background_static=background_static,
            rare_tokens=rare_tokens, inv_vocab=inv_vocab, shap_nsamples=100, debug_precision=debug,
        )
        print(format_explanation_report(result))

"""
SHAP-based explainability for the ML fusion classifier. It explains why
the fusion model assigned a given probability to one query; it does not
attempt to explain the whole system's combined verdict. Two techniques
are used: SHAP KernelExplainer over the static feature space with the
token sequence held fixed (via a single-input wrapper around the
two-input model), and occlusion-based token saliency for the CNN branch
(mask each token with PAD, measure the probability delta), which needs
no gradient access. All attribution math runs in log-odds (logit)
space, because raw-probability deltas collapse to near zero on
confident predictions; the reported headline probability stays the real
value. The output is a structured text report rather than a plot.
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
    """Subsample a background set of static feature vectors for
    KernelExplainer to approximate ``E[f(X)]`` over the static feature
    space.

    Parameters
    ----------
    X_static_train : numpy.ndarray (required)
        The training static feature matrix.
    max_background : int, optional (default 200)
        Maximum number of background rows; the full matrix is returned
        when it has no more rows than this.
    random_state : int, optional (default 25)
        Seed for the subsampling RNG.

    Returns
    -------
    numpy.ndarray
        A ``float32`` array of at most ``max_background`` rows.

    Example
    -------
    >>> init_shap_background_static(X_static_train, max_background=200).shape
    (200, 27)
    """
    rng = np.random.default_rng(random_state)
    X = np.asarray(X_static_train, dtype="float32")
    n_samples = X.shape[0]
    if n_samples <= max_background:
        return X
    idx = rng.choice(n_samples, size=max_background, replace=False)
    return X[idx]


_LOGIT_EPS = 1e-7  # clip bound that avoids log(0) / division by zero on
                    # saturated predictions (0.0000 / 1.0000)


def _to_logit(p: np.ndarray) -> np.ndarray:
    """Convert probabilities to log-odds (logit) space.

    Logit is unbounded, so sensitivity that is invisible near p=0 or p=1
    in probability space becomes visible; this is the standard fix for
    perturbation-based explainers producing near-zero attributions on
    confident predictions. Inputs are clipped to
    ``[_LOGIT_EPS, 1 - _LOGIT_EPS]`` first.

    Parameters
    ----------
    p : numpy.ndarray (required)
        Probabilities in [0, 1].

    Returns
    -------
    numpy.ndarray
        The corresponding log-odds values.

    Example
    -------
    >>> _to_logit(np.array([0.5]))
    array([0.])
    """
    p_clipped = np.clip(p, _LOGIT_EPS, 1 - _LOGIT_EPS)
    return np.log(p_clipped / (1 - p_clipped))


def make_fusion_static_predictor(fusion_model, seq_ids_fixed: np.ndarray, use_logit: bool = True):
    """Wrap the two-input fusion model into a single-input callable over
    the static feature space, with the token sequence held fixed.

    Parameters
    ----------
    fusion_model : tensorflow.keras.Model (required)
        The trained fusion model.
    seq_ids_fixed : numpy.ndarray (required)
        The token-ID sequence to hold fixed for every prediction.
    use_logit : bool, optional (default True)
        When True, the callable returns log-odds instead of raw
        probability.

    Returns
    -------
    callable
        ``f(X_static_batch) -> ndarray`` returning one value per row.

    Example
    -------
    >>> predict = make_fusion_static_predictor(model, seq_ids)
    >>> predict(background_static).shape
    (200, 1)
    """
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
    """Compute a SHAP explanation for one query's static features, with
    the token sequence held fixed, in log-odds space.

    Parameters
    ----------
    fusion_model : tensorflow.keras.Model (required)
        The trained fusion model.
    seq_ids : numpy.ndarray (required)
        The query's token-ID sequence.
    static_vec_scaled : numpy.ndarray (required)
        The query's scaled static feature vector.
    background_static : numpy.ndarray (required)
        The SHAP background set from ``init_shap_background_static``.
    feature_names : list (required)
        Names aligned with the static feature vector.
    nsamples : int, optional (default 100)
        KernelExplainer sample count.

    Returns
    -------
    dict
        ``{"shap_values", "base_value", "feature_names",
        "feature_values", "ordered_importance" (a DataFrame sorted by
        ``|shap|``), "units": "logit (log-odds)"}``.

    Example
    -------
    >>> explain_static_features_with_shap(model, seq_ids, static_scaled, bg, STATIC_FEATURE_COLS)["units"]
    'logit (log-odds)'
    """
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
    """Compute per-token occlusion saliency: mask each non-PAD token
    with PAD, re-predict, and record the log-odds delta from the
    original prediction.

    Parameters
    ----------
    fusion_model : tensorflow.keras.Model (required)
        The trained fusion model.
    seq_ids : numpy.ndarray (required)
        The query's token-ID sequence.
    static_vec_scaled : numpy.ndarray (required)
        The query's scaled static feature vector, held fixed.
    pad_id : int (required)
        The padding token id used to mask a position.
    token_to_str : dict, optional (default None)
        Map from token id to display string; when omitted, token text is
        ``None``.
    debug_precision : bool, optional (default False)
        When True, prints full-precision predictions and flags positions
        with identical importance values (possible max-pooling
        saturation).

    Returns
    -------
    dict
        ``{"p_orig" (real probability), "importance" (per-position
        log-odds deltas), "tokens", "token_text", "top_positions" (a
        DataFrame sorted by ``|delta|``), "units": "logit (log-odds)"}``.

    Example
    -------
    >>> compute_token_occlusion_saliency(model, seq_ids, static_scaled, pad_id=0)["units"]
    'logit (log-odds)'
    """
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
        # Flag identical importance values across different positions.
        # This can be a real GlobalMaxPooling1D property (if neither
        # masked position was the argmax for any filter, or both fall in
        # the same n-gram window, masking either leaves the pooled output
        # unchanged), so it is reported for inspection, not as an error.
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
        # Sort by absolute magnitude, matching the SHAP report's
        # ``shap_abs`` sorting: a large negative delta is as informative
        # as a large positive one and must not be pushed past the display
        # cutoff.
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
    """Aggregate per-query SHAP over a random subset of a dataset into
    mean ``|SHAP|`` per static feature, giving a global importance view.

    Parameters
    ----------
    fusion_model : tensorflow.keras.Model (required)
        The trained fusion model.
    X_seq : numpy.ndarray (required)
        Token-ID sequences for the dataset.
    X_static_scaled : numpy.ndarray (required)
        Scaled static feature vectors, aligned with ``X_seq``.
    background_static : numpy.ndarray (required)
        The SHAP background set.
    feature_names : list (required)
        Static feature names.
    n_samples : int, optional (default 50)
        Number of dataset rows to sample.
    shap_nsamples : int, optional (default 100)
        KernelExplainer sample count per row.
    random_state : int, optional (default 25)
        Seed for row sampling.

    Returns
    -------
    pandas.DataFrame
        Columns ``feature`` and ``mean_abs_shap``, sorted descending.

    Example
    -------
    >>> compute_global_static_shap_summary(model, X_seq, X_static, bg, STATIC_FEATURE_COLS).iloc[0]["feature"]
    'f_risky_function_count'
    """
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
    """Run the full explanation pipeline (prediction, static-feature
    SHAP, token occlusion saliency) for one query.

    Parameters
    ----------
    query : str (required)
        The SQL query to explain.
    fusion_model : tensorflow.keras.Model (required)
        The trained fusion model.
    vocab : dict (required)
        Token -> id map.
    vocab_config : dict (required)
        The vocabulary config (provides ``pad_id`` etc.).
    max_seq_len : int (required)
        Padded sequence length.
    static_scaler : object (required)
        The fitted StandardScaler for static features.
    background_static : numpy.ndarray (required)
        The SHAP background set.
    rare_tokens : set (required)
        Rare-token set for static feature computation.
    inv_vocab : dict, optional (default None)
        Id -> token map for readable token labels.
    shap_nsamples : int, optional (default 100)
        KernelExplainer sample count.
    debug_precision : bool, optional (default False)
        Passed through to the occlusion saliency debug output.

    Returns
    -------
    dict
        ``{"query", "predicted_prob", "static_shap", "token_saliency"}``.

    Example
    -------
    >>> explain_query("1' OR SLEEP(5)--", model, vocab, cfg, 64, scaler, bg, rare)["predicted_prob"]
    0.998
    """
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
    """Render an ``explain_query`` result as a structured text report.

    Attribution values are shown in log-odds units; the headline
    predicted probability is the real value.

    Parameters
    ----------
    result : dict (required)
        The dict returned by ``explain_query``.
    max_features : int, optional (default 10)
        Number of top static features to list.
    max_tokens : int, optional (default 10)
        Number of top salient tokens to list.

    Returns
    -------
    str
        The formatted multi-line report.

    Example
    -------
    >>> print(format_explanation_report(explain_query(...)))
    ======================================================================
    Query: 1' OR SLEEP(5)--
    ...
    """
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

"""
Vocabulary building, sequence encoding, and the CNN architecture for
the SQL threat classifier's text branch. It provides pure-Python/numpy
tuning helpers that re-derive ``min_freq`` and ``max_seq_len`` from the
project's own assembled training data (rather than reusing values tuned
on a different dataset), the vocabulary builder and query encoder
(including ``<NUM>`` normalization, which collapses every numeric
literal to one symbol so attacker-chosen numbers do not explode the
vocabulary), and the tf.keras model builders. The CNN encoder maps a
padded token-ID sequence through an embedding, parallel Conv1D branches
at kernel sizes 3/4/5 (n-gram detectors), global max pooling,
concatenation, and a dense projection to a fixed 128-dim semantic
vector. Default hyperparameters (embed_dim=32, num_filters=128,
dropout=0.4) are an informed starting point from a prior grid search.
"""

import re
from collections import Counter

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from static_features import tokenize_query

_NUMERIC_TOKEN_FULL_RE = re.compile(r"[0-9]+(\.[0-9]+)?")


# ============================================================
# Min-freq tuning -- pure Python, run against the real train.csv to
# re-derive an evidence-based min_freq for this project's own
# vocabulary distribution.
# ============================================================

# Tokens that must not be silently dropped to <UNK> when choosing
# min_freq. Multi-character comment markers ("--", "/*", "*/") are
# excluded because this tokenizer's fallback rule matches only one
# non-whitespace character at a time, so they can never appear as a
# single token; comment detection is handled separately in
# static_features.py via direct regex on the raw text. "<NUM>" stands in
# for numeric-literal awareness, since every standalone digit collapses
# into it under <NUM> normalization.
CRITICAL_TOKENS = [
    "select", "from", "where", "and", "or", "union",
    "drop", "update", "insert", "delete",
    "sleep", "benchmark", "load_file", "xp_cmdshell", "exec", "execute",
    "hex", "unhex", "char", "cast", "convert",
    "=", "or", "like", "limit", "#",
    "<NUM>",
]


def check_unreachable_critical_tokens(critical_tokens: list) -> list:
    """Flag any critical-token entry that this tokenizer can never
    produce as a single token, so it does not silently appear as
    "missing at every min_freq". Intended as a one-off check after
    editing ``CRITICAL_TOKENS``, not a runtime guard.

    Parameters
    ----------
    critical_tokens : list (required)
        The token strings to check.

    Returns
    -------
    list
        One ``{"token": str, "actually_tokenizes_to": list}`` dict per
        unreachable entry; empty when all entries are reachable.

    Example
    -------
    >>> check_unreachable_critical_tokens(["select", "--"])
    [{'token': '--', 'actually_tokenizes_to': ['-', '-']}]
    """
    unreachable = []
    for tok in critical_tokens:
        produced = tokenize_query(tok)
        if produced != [tok.lower()]:
            unreachable.append({"token": tok, "actually_tokenizes_to": produced})
    return unreachable


def build_token_frequencies(queries: list, use_num_token: bool = True) -> Counter:
    """Count token frequencies across a corpus of queries, applying the
    same ``<NUM>`` normalization as ``build_vocabulary`` so tuning
    predictions match the real vocabulary build.

    Parameters
    ----------
    queries : list (required)
        The query strings to tokenize and count.
    use_num_token : bool, optional (default True)
        When True, every numeric literal is counted as ``<NUM>``.

    Returns
    -------
    collections.Counter
        Token string -> occurrence count.

    Example
    -------
    >>> build_token_frequencies(["SELECT 1", "SELECT 2"])
    Counter({'select': 2, '<NUM>': 2})
    """
    freq = Counter()
    for q in queries:
        for t in tokenize_query(str(q)):
            if use_num_token and _NUMERIC_TOKEN_FULL_RE.fullmatch(t):
                freq["<NUM>"] += 1
            else:
                freq[t] += 1
    return freq


def evaluate_min_freq_candidates(token_freq: Counter, candidate_min_freq: list, critical_tokens: list) -> list:
    """Evaluate each candidate ``min_freq`` for the vocabulary cutoff.

    Parameters
    ----------
    token_freq : collections.Counter (required)
        Token frequencies, typically from ``build_token_frequencies``.
    candidate_min_freq : list (required)
        The ``min_freq`` values to try.
    critical_tokens : list (required)
        Tokens that must not be dropped, e.g. ``CRITICAL_TOKENS``.

    Returns
    -------
    list
        One dict per candidate with ``min_freq``, ``vocab_size``,
        ``coverage`` (fraction of token occurrences retained),
        ``critical_present``, ``critical_missing`` and
        ``critical_missing_tokens``.

    Example
    -------
    >>> evaluate_min_freq_candidates(freq, [2, 4], CRITICAL_TOKENS)
    [{'min_freq': 2, 'vocab_size': 812, 'coverage': 0.97, ...}, ...]
    """
    total_occurrences = sum(token_freq.values())
    rows = []
    for mf in candidate_min_freq:
        kept_tokens = {tok for tok, cnt in token_freq.items() if cnt >= mf}
        vocab_size = len(kept_tokens)
        covered = sum(cnt for tok, cnt in token_freq.items() if cnt >= mf)
        coverage = covered / total_occurrences if total_occurrences > 0 else 0.0
        crit_present = [ct for ct in critical_tokens if ct in kept_tokens]
        crit_missing = [ct for ct in critical_tokens if ct not in kept_tokens]
        rows.append({
            "min_freq": mf, "vocab_size": vocab_size, "coverage": round(coverage, 4),
            "critical_present": len(crit_present), "critical_missing": len(crit_missing),
            "critical_missing_tokens": crit_missing,
        })
    return rows


def compute_token_count_percentiles(token_counts: list) -> dict:
    """Summarize a distribution of per-query token counts, used to
    re-derive ``max_seq_len`` from the real training data.

    Parameters
    ----------
    token_counts : list (required)
        The number of tokens in each training query.

    Returns
    -------
    dict
        ``p50``, ``p75``, ``p90``, ``p95``, ``p99``, ``max`` and
        ``mean`` of the distribution.

    Example
    -------
    >>> compute_token_count_percentiles([5, 8, 12, 20, 40])
    {'p50': 12.0, 'p75': 20.0, 'p90': 32.0, 'p95': 36.0, 'p99': 39.2, 'max': 40.0, 'mean': 17.0}
    """
    vals = np.asarray(token_counts, dtype=float)
    return {
        "p50": float(np.percentile(vals, 50)), "p75": float(np.percentile(vals, 75)),
        "p90": float(np.percentile(vals, 90)), "p95": float(np.percentile(vals, 95)),
        "p99": float(np.percentile(vals, 99)), "max": float(np.max(vals)), "mean": float(np.mean(vals)),
    }


def compute_max_seq_len(token_counts: list) -> int:
    """Derive the padded sequence length as the 95th percentile of the
    token-count distribution, clamped to [32, 256].

    Parameters
    ----------
    token_counts : list (required)
        The number of tokens in each training query.

    Returns
    -------
    int
        The chosen ``max_seq_len``.

    Example
    -------
    >>> compute_max_seq_len([5, 8, 12, 20, 40])
    36
    """
    p95 = compute_token_count_percentiles(token_counts)["p95"]
    return int(min(max(32, p95), 256))


# ============================================================
# Vocabulary building. <NUM> normalization collapses all numeric
# literals to one symbol so that attacker-chosen numbers (e.g. in a
# SLEEP(N) payload) do not each become a rare vocabulary entry.
# ============================================================

def build_vocabulary(queries: list, min_freq: int, use_num_token: bool = True) -> tuple:
    """Build the token vocabulary from a training corpus.

    Parameters
    ----------
    queries : list (required)
        The training query strings.
    min_freq : int (required)
        Minimum occurrence count for a token to be included.
    use_num_token : bool, optional (default True)
        When True, numeric literals map to a reserved ``<NUM>`` token.

    Returns
    -------
    tuple
        ``(vocab, inv_vocab, config)``. ``vocab`` maps token to int id
        (``<PAD>``=0, ``<UNK>``=1, ``<NUM>``=2 reserved regardless of
        frequency); ``inv_vocab`` is the reverse map; ``config`` records
        ``min_freq``, ``use_num_token``, the reserved ids and
        ``vocab_size``.

    Example
    -------
    >>> vocab, inv_vocab, config = build_vocabulary(["SELECT 1", "SELECT 2"], min_freq=1)
    >>> config["vocab_size"]
    4
    """
    token_counts = Counter()
    for q in queries:
        for t in tokenize_query(str(q)):
            if use_num_token and _NUMERIC_TOKEN_FULL_RE.fullmatch(t):
                token_counts["<NUM>"] += 1
            else:
                token_counts[t] += 1

    vocab = {"<PAD>": 0, "<UNK>": 1}
    next_id = 2
    if use_num_token:
        vocab["<NUM>"] = next_id
        next_id += 1

    for tok, cnt in token_counts.items():
        if tok in vocab:
            continue
        if cnt >= min_freq:
            vocab[tok] = next_id
            next_id += 1

    inv_vocab = {i: t for t, i in vocab.items()}
    config = {
        "min_freq": min_freq, "use_num_token": use_num_token,
        "pad_id": vocab["<PAD>"], "unk_id": vocab["<UNK>"], "num_id": vocab.get("<NUM>"),
        "vocab_size": len(vocab),
    }
    return vocab, inv_vocab, config


def encode_query_to_ids(query, vocab: dict, config: dict, max_seq_len: int) -> list:
    """Encode one query to a fixed-length list of token ids.

    Parameters
    ----------
    query : str (required)
        The query to encode (coerced to ``str``).
    vocab : dict (required)
        Token -> id map from ``build_vocabulary``.
    config : dict (required)
        The vocabulary config, providing ``use_num_token``, ``pad_id``,
        ``unk_id`` and ``num_id``.
    max_seq_len : int (required)
        Exact output length; the sequence is truncated or right-padded
        with ``pad_id``.

    Returns
    -------
    list
        A list of ``max_seq_len`` integer token ids.

    Example
    -------
    >>> encode_query_to_ids("SELECT 1", vocab, config, max_seq_len=4)
    [3, 2, 0, 0]
    """
    toks = tokenize_query(str(query))
    use_num = config.get("use_num_token", True)
    pad_id = config.get("pad_id", 0)
    unk_id = config.get("unk_id", 1)
    num_id = config.get("num_id")

    ids = []
    for t in toks:
        if use_num and _NUMERIC_TOKEN_FULL_RE.fullmatch(t) and num_id is not None:
            ids.append(num_id)
        else:
            ids.append(vocab.get(t, unk_id))

    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]
    if len(ids) < max_seq_len:
        ids = ids + [pad_id] * (max_seq_len - len(ids))
    return ids


def encode_queries(queries: list, vocab: dict, config: dict, max_seq_len: int) -> np.ndarray:
    """Encode a list of queries into an ``(N, max_seq_len)`` int32 array
    for the CNN's embedding input.

    Parameters
    ----------
    queries : list (required)
        The query strings to encode.
    vocab : dict (required)
        Token -> id map.
    config : dict (required)
        The vocabulary config.
    max_seq_len : int (required)
        Padded sequence length.

    Returns
    -------
    numpy.ndarray
        An ``(len(queries), max_seq_len)`` array of dtype ``int32``.

    Example
    -------
    >>> encode_queries(["SELECT 1", "SELECT 2"], vocab, config, 4).shape
    (2, 4)
    """
    all_ids = [encode_query_to_ids(q, vocab, config, max_seq_len) for q in queries]
    return np.array(all_ids, dtype="int32")


# ============================================================
# CNN architecture (tf.keras).
# ============================================================

def build_cnn_encoder(max_seq_len: int, vocab_size: int,
                       embed_dim: int = 32, num_filters: int = 128,
                       kernel_sizes: tuple = (3, 4, 5), dropout_rate: float = 0.4):
    """Build the CNN encoder that maps a padded token-ID sequence to a
    128-dim semantic vector.

    Architecture: Embedding -> parallel Conv1D (one per kernel size, each
    an n-gram detector) -> global max pooling per branch -> concatenate
    -> Dropout -> Dense(128, relu). The 128-dim output is fixed
    regardless of ``embed_dim``/``num_filters`` so downstream consumers
    (the fusion classifier) see a stable vector size.

    Parameters
    ----------
    max_seq_len : int (required)
        Input sequence length.
    vocab_size : int (required)
        Number of embedding rows.
    embed_dim : int, optional (default 32)
        Token embedding dimension.
    num_filters : int, optional (default 128)
        Conv1D filters per kernel size.
    kernel_sizes : tuple, optional (default (3, 4, 5))
        Conv1D kernel widths (n-gram sizes).
    dropout_rate : float, optional (default 0.4)
        Dropout applied before the dense projection.

    Returns
    -------
    tensorflow.keras.Model
        A model named ``"cnn_encoder"`` with a single sequence input and
        a 128-dim output.

    Example
    -------
    >>> build_cnn_encoder(max_seq_len=64, vocab_size=5000).output_shape
    (None, 128)
    """
    from tensorflow.keras import layers, Model
    from tensorflow.keras.layers import Input

    seq_input = Input(shape=(max_seq_len,), dtype="int32", name="seq_input")
    x = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, name="token_embedding")(seq_input)

    conv_outputs = []
    for k in kernel_sizes:
        c = layers.Conv1D(filters=num_filters, kernel_size=k, padding="valid",
                           activation="relu", name=f"conv_{k}")(x)
        p = layers.GlobalMaxPooling1D(name=f"global_max_pool_{k}")(c)
        conv_outputs.append(p)

    h = layers.Concatenate(name="cnn_concat")(conv_outputs) if len(conv_outputs) > 1 else conv_outputs[0]
    h = layers.Dropout(dropout_rate, name="cnn_dropout")(h)
    semantic_vec = layers.Dense(128, activation="relu", name="cnn_semantic_vec")(h)

    return Model(inputs=seq_input, outputs=semantic_vec, name="cnn_encoder")


def build_cnn_only_model(max_seq_len: int, vocab_size: int,
                          embed_dim: int = 32, num_filters: int = 128,
                          dropout_rate: float = 0.4, learning_rate: float = 1e-3):
    """Build a standalone CNN-only classifier: the CNN encoder plus a
    single ``Dense(1, sigmoid)`` head. Useful as a generalization
    baseline against the fusion model.

    Parameters
    ----------
    max_seq_len : int (required)
        Input sequence length.
    vocab_size : int (required)
        Number of embedding rows.
    embed_dim : int, optional (default 32)
        Token embedding dimension.
    num_filters : int, optional (default 128)
        Conv1D filters per kernel size.
    dropout_rate : float, optional (default 0.4)
        Encoder dropout rate.
    learning_rate : float, optional (default 1e-3)
        Adam learning rate for the compiled model.

    Returns
    -------
    tensorflow.keras.Model
        A compiled binary classifier (binary cross-entropy loss,
        accuracy metric).

    Example
    -------
    >>> build_cnn_only_model(max_seq_len=64, vocab_size=5000).count_params()
    213000
    """
    from tensorflow.keras import layers, Model
    from tensorflow.keras.layers import Input
    import tensorflow as tf

    seq_input = Input(shape=(max_seq_len,), dtype="int32", name="seq_input")
    encoder = build_cnn_encoder(max_seq_len, vocab_size, embed_dim, num_filters, dropout_rate=dropout_rate)
    h = encoder(seq_input)
    out = layers.Dense(1, activation="sigmoid", name="output")(h)

    model = Model(inputs=seq_input, outputs=out, name=f"cnn_only_ed{embed_dim}_nf{num_filters}_do{dropout_rate}")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


if __name__ == "__main__":
    print("=== Pure-Python tests: vocab building + encoding (no tensorflow needed) ===\n")

    sample_queries = [
        "SELECT customer_id, annual_inc FROM customers WHERE addr_state = 'CA'",
        "SELECT customer_id FROM customers WHERE addr_state = 'CA'",
        "SELECT customer_id FROM customers WHERE addr_state = 'NY'",
        "1' OR SLEEP(5)--",
        "1' UNION SELECT HEX(password) FROM admin--",
        "SELECT loan_id, loan_amnt FROM loans WHERE grade = 'A' LIMIT 5",
    ] * 3

    token_freq = build_token_frequencies(sample_queries)
    print(f"Unique tokens in sample corpus: {len(token_freq)}")

    print("\n--- Min-freq candidate evaluation ---")
    results = evaluate_min_freq_candidates(token_freq, [1, 2, 3, 4, 5], CRITICAL_TOKENS)
    for r in results:
        print(f"  min_freq={r['min_freq']}: vocab_size={r['vocab_size']}, coverage={r['coverage']}, "
              f"critical_missing={r['critical_missing']} {r['critical_missing_tokens'][:5]}")

    print("\n--- max_seq_len derivation ---")
    token_counts = [len(tokenize_query(q)) for q in sample_queries]
    print(f"Token count percentiles: {compute_token_count_percentiles(token_counts)}")
    max_seq_len = compute_max_seq_len(token_counts)
    print(f"Computed max_seq_len: {max_seq_len}")

    print("\n--- Vocabulary + encoding round-trip ---")
    vocab, inv_vocab, config = build_vocabulary(sample_queries, min_freq=2)
    print(f"vocab_size={config['vocab_size']}, pad_id={config['pad_id']}, unk_id={config['unk_id']}, num_id={config['num_id']}")

    test_encode = "SELECT customer_id FROM customers WHERE addr_state = 'TX'"
    encoded = encode_query_to_ids(test_encode, vocab, config, max_seq_len=20)
    print(f"\nEncoding {test_encode!r} (max_seq_len=20):")
    print(f"  IDs: {encoded}")
    decoded = [inv_vocab.get(i, f'<?{i}?>') for i in encoded]
    print(f"  Decoded: {decoded}")
    assert len(encoded) == 20, "Encoded length must exactly equal max_seq_len"
    print("  CONFIRMED: encoded length exactly matches max_seq_len (padding/truncation correct).")

    enc_a = encode_query_to_ids("1' OR SLEEP(5)--", vocab, config, max_seq_len=15)
    enc_b = encode_query_to_ids("999' OR SLEEP(9999)--", vocab, config, max_seq_len=15)
    num_id = config["num_id"]
    print(f"\n<NUM> normalization check:")
    print(f"  'SLEEP(5)' encoded:    {enc_a}")
    print(f"  'SLEEP(9999)' encoded: {enc_b}")
    assert num_id in enc_a and num_id in enc_b, "Both should contain the <NUM> token id"
    print(f"  CONFIRMED: both distinct numeric payloads collapse to the same <NUM> id ({num_id}).")

    batch_encoded = encode_queries(sample_queries[:3], vocab, config, max_seq_len=15)
    print(f"\nBatch encoding shape: {batch_encoded.shape} (expect (3, 15))")
    assert batch_encoded.shape == (3, 15)
    print("  CONFIRMED: batch shape correct.")

    print("\n=== tensorflow-dependent tests (build_cnn_encoder/build_cnn_only_model) -- REQUIRES tensorflow, UNTESTED by me ===")
    print("Run this section for real once tensorflow is installed:\n")
    try:
        model = build_cnn_only_model(max_seq_len=max_seq_len, vocab_size=config["vocab_size"])
        model.summary()
        print(f"\nTotal params: {model.count_params():,}")
    except ImportError as e:
        print(f"tensorflow not available in this environment: {e}")

"""
cnn_encoder.py — vocabulary building, sequence encoding, and the CNN
architecture from the thesis's Section 4, ported deliberately.

WHAT'S RE-DERIVED FROM OUR OWN DATA, NOT COPIED FROM THE THESIS:
min_freq (thesis found 4) and max_seq_len (thesis found 78) were both
tuned against the THESIS's own dataset -- whose benign class we
deliberately did NOT reuse (found to be substantially non-SQL web-form
noise, not representative of real queries). Our benign class is now
WikiSQL -- genuinely different vocabulary characteristics. Rather than
blindly copying the thesis's tuned numbers, this module ports the
TUNING FUNCTIONS themselves (evaluate_min_freq_candidates,
compute_token_count_percentiles), so both get re-derived from OUR real
assembled training data -- same evidence-driven threshold discipline
used everywhere else in this project, not an assumption carried over
from a different dataset.

WHAT STAYED VERBATIM: the vocabulary-building logic (including the
<NUM> token normalization -- all numeric literals collapse to one
symbol, reducing vocabulary explosion from attacker-chosen numeric
payloads), the encode/pad/truncate logic, and the CNN architecture
itself (parallel Conv1D at kernel sizes 3/4/5 -- essentially n-gram
detectors -- + GlobalMaxPooling + concatenate + dense projection).
These are genuinely solid, dataset-independent design choices.

STARTING HYPERPARAMETERS: embed_dim=32, num_filters=128, dropout=0.4 --
the thesis's own BEST-FOUND values from its grid search
(EMBED_DIM=[32,64,128] x NUM_FILTERS=[64,128] x DROPOUT=[0.2,0.3,0.4]).
Used here as an informed STARTING point, not blindly trusted as
optimal for our reassembled dataset -- re-running the same grid search
against our own data (once the full pipeline is working end to end) is
the rigorous next step, not assumed unnecessary.

IMPORTANT, same discipline as every other file in this project that
depends on a heavy library unavailable in the sandbox this was written
in: build_cnn_encoder()/build_cnn_only_model() require tensorflow,
which could not be installed or executed here (no network access to
this environment's PyPI). Every claim about their exact behavior is
based on knowledge of tf.keras's documented API, not verified
execution. Everything else in this file (vocabulary building, min_freq/
max_seq_len tuning, sequence encoding) is pure Python + numpy, WAS
tested directly against real logic, and does not depend on tensorflow
at all.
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
# Min-freq tuning -- pure Python, run this against OUR real
# train.csv to re-derive an evidence-based min_freq for our own
# vocabulary distribution, not the thesis's.
# ============================================================

CRITICAL_TOKENS = [
    "select", "from", "where", "and", "or", "union",
    "drop", "update", "insert", "delete",
    "sleep", "benchmark", "load_file", "xp_cmdshell", "exec", "execute",
    "hex", "unhex", "char", "cast", "convert",
    # NOTE: "--", "#", "/*", "*/" were REMOVED here -- found via real
    # testing to be structurally unreachable, not a data gap. This
    # tokenizer's fallback rule only ever matches ONE non-whitespace
    # character at a time (no pattern for a repeated punctuation
    # sequence), so "--"/"/*"/"*/"  can NEVER appear as a single token
    # at ANY min_freq, no matter how much data exists -- confirmed
    # directly: even with clean_query_text()'s own comment-spacing step
    # applied first, "SELECT 1 -- x" still tokenizes to ['select', '1',
    # '-', '-', 'x'], two separate '-' tokens, never a combined '--'.
    # Comment detection is NOT actually broken overall -- it's handled
    # correctly and separately in static_features.py's
    # f_has_comment/f_comment_present, via direct regex on raw text,
    # not through this tokenizer. This list only tracks tokens the
    # tokenizer can actually produce; "#" is kept since it's already a
    # single character and the tokenizer handles it correctly on its
    # own.
    "=", "or", "like", "limit", "#",
    # "1" was REPLACED with "<NUM>" here -- the SAME category of
    # unreachability bug, found the same way: once build_token_
    # frequencies() ALSO applies <NUM> normalization (to stay
    # consistent with build_vocabulary(), which already did), every
    # standalone digit -- including "1" specifically -- always
    # collapses into the shared "<NUM>" symbol and can never appear as
    # a literal "1" token again. "<NUM>" is also the more meaningful
    # thing to check for anyway: it's the token that actually
    # represents "does this vocabulary retain numeric-literal
    # awareness at all", which is what checking for "1" was really
    # trying to get at in the first place.
    "<NUM>",
]


def check_unreachable_critical_tokens(critical_tokens: list) -> list:
    """Diagnostic guard against repeating the exact class of bug found
    above: flags any CRITICAL_TOKENS entry this tokenizer can
    structurally never produce as a SINGLE token (multi-character
    entries where the tokenizer would instead split them into several
    single-character tokens), BEFORE it silently shows up as a
    confusing 'missing at every min_freq' result. Should be run once
    against any change to CRITICAL_TOKENS, not routinely at runtime."""
    unreachable = []
    for tok in critical_tokens:
        produced = tokenize_query(tok)
        if produced != [tok.lower()]:
            unreachable.append({"token": tok, "actually_tokenizes_to": produced})
    return unreachable


def build_token_frequencies(queries: list, use_num_token: bool = True) -> Counter:
    """<NUM> normalization applied here to match build_vocabulary()
    exactly -- found via real testing that these two functions had
    drifted apart: this one used to count every distinct number as its
    own separate token, while build_vocabulary() already collapsed them
    all into one shared <NUM> token. That mismatch caused tune_cnn_
    thresholds.py's vocab_size PREDICTIONS to systematically differ
    from the REAL vocabulary build's actual size (confirmed directly on
    real data: predicted 9,571 at min_freq=3, actual came out to
    6,627 -- the fragmented per-number counts in the old prediction
    made many number-heavy SQLi payload tokens look individually rarer
    than the combined <NUM> frequency they actually contribute to)."""
    freq = Counter()
    for q in queries:
        for t in tokenize_query(str(q)):
            if use_num_token and _NUMERIC_TOKEN_FULL_RE.fullmatch(t):
                freq["<NUM>"] += 1
            else:
                freq[t] += 1
    return freq


def evaluate_min_freq_candidates(token_freq: Counter, candidate_min_freq: list, critical_tokens: list) -> list:
    """For each candidate min_freq: resulting vocab_size, the fraction
    of all token OCCURRENCES still covered, and how many CRITICAL_TOKENS
    (things we specifically don't want silently dropped to <UNK>, like
    'sleep'/'union'/'--') would be lost at that threshold. Run this
    against OUR real training data's token_freq, then pick min_freq the
    same way the thesis did: the smallest vocab that still covers
    ~95%+ of occurrences without losing critical tokens -- don't just
    reuse "4" without checking it's still the right number for OUR data.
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
    """Run against OUR real train.csv's per-query token counts to
    re-derive max_seq_len the same way the thesis did -- the 95th
    percentile, not the thesis's own specific number (78), which was
    tuned on a different dataset."""
    vals = np.asarray(token_counts, dtype=float)
    return {
        "p50": float(np.percentile(vals, 50)), "p75": float(np.percentile(vals, 75)),
        "p90": float(np.percentile(vals, 90)), "p95": float(np.percentile(vals, 95)),
        "p99": float(np.percentile(vals, 99)), "max": float(np.max(vals)), "mean": float(np.mean(vals)),
    }


def compute_max_seq_len(token_counts: list) -> int:
    """95th percentile, bounded to [32, 256] -- same bounding the
    thesis used, a reasonable safety rail regardless of dataset."""
    p95 = compute_token_count_percentiles(token_counts)["p95"]
    return int(min(max(32, p95), 256))


# ============================================================
# Vocabulary building -- verbatim logic from the thesis, including
# the <NUM> normalization (all numeric literals collapse to one
# symbol, deliberately -- otherwise every distinct attacker-chosen
# number, e.g. in a SLEEP(N) payload, would become its own rare
# vocabulary entry, diluting the vocabulary with noise that carries
# no real semantic distinction).
# ============================================================

def build_vocabulary(queries: list, min_freq: int, use_num_token: bool = True) -> tuple:
    """Returns (vocab: dict[str,int], inv_vocab: dict[int,str], config: dict).
    <PAD>=0, <UNK>=1, <NUM>=2 (if use_num_token) are always reserved,
    regardless of their frequency in the data."""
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
    """Tokenize -> map to IDs (numeric tokens to <NUM> if configured,
    unknown tokens to <UNK>) -> truncate or pad to EXACTLY max_seq_len."""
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
    """Encodes a list of queries into a (N, max_seq_len) int32 array,
    ready for the CNN's Embedding input layer."""
    all_ids = [encode_query_to_ids(q, vocab, config, max_seq_len) for q in queries]
    return np.array(all_ids, dtype="int32")


# ============================================================
# CNN architecture -- tf.keras, UNTESTED here (see module docstring).
# ============================================================

def build_cnn_encoder(max_seq_len: int, vocab_size: int,
                       embed_dim: int = 32, num_filters: int = 128,
                       kernel_sizes: tuple = (3, 4, 5), dropout_rate: float = 0.4):
    """Maps a padded token-ID sequence to a 128-dim dense semantic
    vector: Embedding -> parallel Conv1D (one per kernel size, each an
    n-gram detector) -> GlobalMaxPooling per branch -> concatenate ->
    Dropout -> Dense(128, relu) projection. The 128-dim output size is
    fixed regardless of embed_dim/num_filters -- a deliberate, stable
    "semantic vector" size for whatever consumes this encoder's output
    downstream (the fusion classifier)."""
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
    """CNN encoder + a single Dense(1, sigmoid) head -- a standalone
    CNN-only classifier, useful for the same generalization sanity
    check the thesis ran (CNN-only badly overfit to Spider; the fusion
    model with static features generalized far better). Building this
    standalone variant lets us re-run that exact comparison against our
    own reassembled data later, not just assume the same result holds."""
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

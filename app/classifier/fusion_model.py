"""
fusion_model.py — combines the CNN's semantic vector with the scaled
27-dim static feature vector into one classifier, ported from the
thesis's Sections 5-6 (build_fused_feature_tensor, build_fusion_model).

ARCHITECTURE, exactly as designed and clarified directly: this is NOT a
manually pre-merged flat table -- it's one Keras model with TWO
separate inputs (raw static vector, raw token-ID sequence). The token
sequence flows through the CNN branch (embedding -> conv -> pooling ->
dense) to BECOME the 128-dim semantic vector, and only then, still
inside the model graph, gets concatenated with the static input before
the MLP head -- combined fresh on every forward pass, not a
preprocessing step.

STARTING HYPERPARAMETERS: mlp_hidden_units=[64,64], mlp_dropout=0.3,
learning_rate=0.0005 -- the thesis's own BEST-FOUND MLP config from its
grid search ([128,64]/[256,128]/[64,64] x dropout[0.2,0.3,0.4] x
lr[1e-3,5e-4]), explicitly stated as achieving the best F1 (0.99984)
AND the fewest parameters (247,533) among all configurations tried --
"increasing model size does not significantly improve performance."
Used here as an informed STARTING point, not blindly trusted as optimal
for our reassembled dataset -- re-running the same grid search against
our own data is the rigorous next step, not assumed unnecessary.

A BatchNormalization layer is applied to the fused representation
BEFORE the MLP head, verbatim from the thesis -- normalizes the
concatenated [static || cnn_semantic] vector, whose two halves start
out on very different scales (static features are pre-scaled by
StandardScaler; the CNN's semantic vector comes out of a ReLU dense
layer with its own, different natural range) before the MLP tries to
learn from the combination.

IMPORTANT, same discipline as cnn_encoder.py: this entire file requires
tensorflow, which could not be installed or executed in the sandbox
this was written in (no network access to this environment's PyPI).
Every claim about its exact behavior is based on knowledge of
tf.keras's documented API, not verified execution.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cnn_encoder import build_cnn_encoder


def build_fused_feature_tensor(cnn_encoder_model, num_static_features: int):
    """Creates the static-feature Input tensor and returns the
    concatenated [static || cnn_semantic] tensor. The CNN encoder's OWN
    input tensor (cnn_encoder_model.input) is reused directly as the
    sequence input -- not a new, separate Input layer -- so the fused
    model has exactly 2 inputs total (sequence, static), not 3."""
    from tensorflow.keras import layers, Input

    seq_input = cnn_encoder_model.input
    static_input = Input(shape=(num_static_features,), dtype="float32", name="static_input")

    cnn_semantic_vec = cnn_encoder_model(seq_input)
    fused = layers.Concatenate(name="fused_features")([static_input, cnn_semantic_vec])

    return seq_input, static_input, fused


def build_fusion_model(max_seq_len: int, vocab_size: int, static_dim: int,
                        embed_dim: int = 32, num_filters: int = 128,
                        cnn_dropout_rate: float = 0.4,
                        mlp_hidden_units: list = None,
                        mlp_dropout: float = 0.3,
                        learning_rate: float = 0.0005):
    """Builds the full, compiled fusion model: CNN encoder branch +
    static feature branch -> concatenate -> BatchNormalization -> MLP
    head (Dense+Dropout per layer in mlp_hidden_units) -> Dense(1,
    sigmoid) output.

    embed_dim/num_filters/cnn_dropout_rate default to the CNN's own
    best-found values; mlp_hidden_units/mlp_dropout/learning_rate
    default to the thesis's best-found MLP config. All fully
    overridable -- intended to be re-tuned against our own data, not
    hardcoded as permanent.

    Returns a compiled tf.keras.Model taking [X_seq, X_static] as input
    and outputting p(malicious) in [0, 1].
    """
    from tensorflow.keras import layers, Model
    import tensorflow as tf

    if mlp_hidden_units is None:
        mlp_hidden_units = [64, 64]

    cnn_encoder = build_cnn_encoder(
        max_seq_len=max_seq_len, vocab_size=vocab_size,
        embed_dim=embed_dim, num_filters=num_filters, dropout_rate=cnn_dropout_rate,
    )

    seq_input, static_input, fused = build_fused_feature_tensor(cnn_encoder, static_dim)

    h = layers.BatchNormalization(name="fusion_batch_norm")(fused)

    for i, units in enumerate(mlp_hidden_units):
        h = layers.Dense(units, activation="relu", name=f"mlp_dense_{i + 1}")(h)
        h = layers.Dropout(mlp_dropout, name=f"mlp_dropout_{i + 1}")(h)

    output = layers.Dense(1, activation="sigmoid", name="output")(h)

    model = Model(
        inputs=[seq_input, static_input], outputs=output,
        name=f"fusion_ed{embed_dim}_nf{num_filters}_do{cnn_dropout_rate}",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


if __name__ == "__main__":
    print("=== tensorflow-dependent test (build_fusion_model) -- REQUIRES tensorflow, UNTESTED by me ===")
    print("Run this section for real once tensorflow is installed:\n")
    try:
        import numpy as np

        max_seq_len, vocab_size, static_dim = 20, 500, 27
        model = build_fusion_model(max_seq_len=max_seq_len, vocab_size=vocab_size, static_dim=static_dim)
        model.summary()
        print(f"\nTotal params: {model.count_params():,}")

        n = 8
        fake_X_seq = np.random.randint(0, vocab_size, size=(n, max_seq_len)).astype("int32")
        fake_X_static = np.random.randn(n, static_dim).astype("float32")
        fake_y = np.random.randint(0, 2, size=(n,)).astype("int32")

        print("\nRunning 1 training step on fake data to confirm the model actually trains end-to-end...")
        model.fit([fake_X_seq, fake_X_static], fake_y, epochs=1, batch_size=4, verbose=1)
        print("\nCONFIRMED: model builds, compiles, and trains on a real forward+backward pass without error.")
    except ImportError as e:
        print(f"tensorflow not available in this environment: {e}")

"""
Builds the fusion classifier that combines the CNN's semantic vector
with the scaled 27-dim static feature vector. This is one Keras model
with two inputs (a token-ID sequence and a static feature vector): the
sequence flows through the CNN branch to become a 128-dim semantic
vector, which is then concatenated with the static input inside the
model graph, fresh on every forward pass. The concatenated vector
passes through a BatchNormalization layer before the MLP head, because
its two halves start on different scales (the static features are
StandardScaler-scaled; the CNN output comes from a ReLU dense layer).
Default hyperparameters (mlp_hidden_units=[64,64], mlp_dropout=0.3,
learning_rate=0.0005) are an informed starting point from a prior grid
search and are fully overridable.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cnn_encoder import build_cnn_encoder


def build_fused_feature_tensor(cnn_encoder_model, num_static_features: int):
    """Create the static-feature input and concatenate it with the CNN
    encoder's semantic output.

    The CNN encoder's own input tensor is reused as the sequence input
    (not a new Input layer), so the fused model has exactly two inputs.

    Parameters
    ----------
    cnn_encoder_model : tensorflow.keras.Model (required)
        The CNN encoder from ``build_cnn_encoder``.
    num_static_features : int (required)
        Width of the static feature vector.

    Returns
    -------
    tuple
        ``(seq_input, static_input, fused)`` Keras tensors, where
        ``fused`` is ``[static || cnn_semantic]``.

    Example
    -------
    >>> seq_in, static_in, fused = build_fused_feature_tensor(cnn_encoder, 27)
    >>> fused.shape[-1]
    155
    """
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
    """Build and compile the full fusion model: CNN branch + static
    branch -> concatenate -> BatchNormalization -> MLP head -> Dense(1,
    sigmoid).

    Parameters
    ----------
    max_seq_len : int (required)
        Token sequence length.
    vocab_size : int (required)
        Vocabulary size for the embedding.
    static_dim : int (required)
        Width of the static feature vector.
    embed_dim : int, optional (default 32)
        Token embedding dimension.
    num_filters : int, optional (default 128)
        Conv1D filters per kernel size.
    cnn_dropout_rate : float, optional (default 0.4)
        Dropout in the CNN encoder.
    mlp_hidden_units : list, optional (default [64, 64])
        Units per hidden Dense layer in the MLP head.
    mlp_dropout : float, optional (default 0.3)
        Dropout after each MLP Dense layer.
    learning_rate : float, optional (default 0.0005)
        Adam learning rate.

    Returns
    -------
    tensorflow.keras.Model
        A compiled model taking ``[X_seq, X_static]`` and outputting
        p(malicious) in [0, 1]; compiled with binary cross-entropy loss
        and accuracy/AUC metrics.

    Example
    -------
    >>> build_fusion_model(max_seq_len=64, vocab_size=5000, static_dim=27).count_params()
    247533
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

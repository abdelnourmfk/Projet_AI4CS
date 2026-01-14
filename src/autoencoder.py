try:
    from tensorflow.keras.models import Sequential  # type: ignore
    from tensorflow.keras.layers import Dense, Input  # type: ignore
except (ImportError, ModuleNotFoundError):
    # fallback to standalone keras if tensorflow isn't available in the environment
    from keras.models import Sequential  # type: ignore
    from keras.layers import Dense, Input  # type: ignore


def build_autoencoder(input_dim: int) -> "Sequential":
    """Build and compile a small dense autoencoder.

    The final sigmoid output is appropriate for inputs in [0, 1] (e.g. one-hot vectors).
    """
    if not isinstance(input_dim, int) or input_dim <= 0:
        raise ValueError("input_dim must be a positive integer")

    model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(64, activation="relu"),
        Dense(input_dim, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="mse")
    return model
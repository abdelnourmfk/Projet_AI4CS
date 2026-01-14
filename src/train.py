import os
import argparse
import numpy as np

from src.vectorize import generate_synthetic_commands, one_hot_encode, save_vocab
from src.autoencoder import build_autoencoder
from src.utils import save_threshold

MODEL_DIR_DEFAULT = "models"


def train_and_save(
    normal_count=1000,
    anomaly_count=50,
    n_normal_cmds=10,
    n_anom_cmds=50,
    epochs=10,
    batch_size=32,
    out_dir: str | None = None,
    seed: int | None = None,
):
    if out_dir is None:
        out_dir = MODEL_DIR_DEFAULT
    os.makedirs(out_dir, exist_ok=True)

    combined, labels, vocab_map = generate_synthetic_commands(
        normal_count=normal_count,
        anomaly_count=anomaly_count,
        n_normal_cmds=n_normal_cmds,
        n_anom_cmds=n_anom_cmds,
        seed=seed,
    )
    # training only on normal logs
    normals = combined[labels == 0]
    x_train = one_hot_encode(normals, vocab_map)

    model = build_autoencoder(x_train.shape[1])
    model.fit(x_train, x_train, epochs=epochs, batch_size=batch_size, verbose=1)

    train_pred = model.predict(x_train, verbose=0)
    train_mse = np.mean((x_train - train_pred) ** 2, axis=1)
    threshold = float(np.percentile(train_mse, 95))

    # save model as native Keras `.keras` file (zip archive)
    model_path = os.path.join(out_dir, "autoencoder.keras")
    vocab_path = os.path.join(out_dir, "vocab.json")
    threshold_base = os.path.join(out_dir, "threshold")  # extension handled by save_threshold

    model.save(model_path)
    save_vocab(vocab_path, vocab_map)
    threshold_path = save_threshold(threshold_base, threshold)

    print("Saved model:", model_path)
    print("Saved vocab:", vocab_path)
    print("Saved threshold:", threshold_path)
    return model_path, vocab_path, threshold_path


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--normal-count", type=int, default=1000)
    p.add_argument("--anomaly-count", type=int, default=50)
    p.add_argument("--n-normal-cmds", type=int, default=10)
    p.add_argument("--n-anom-cmds", type=int, default=50)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out-dir", type=str, default=MODEL_DIR_DEFAULT)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    train_and_save(
        normal_count=args.normal_count,
        anomaly_count=args.anomaly_count,
        n_normal_cmds=args.n_normal_cmds,
        n_anom_cmds=args.n_anom_cmds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        out_dir=args.out_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    cli()
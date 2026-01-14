import numpy as np
from typing import List, Tuple
import os
import sys

from src.vectorize import one_hot_encode, load_vocab
from src.utils import load_threshold
from functools import lru_cache
try:
    from tensorflow.keras.models import load_model  # type: ignore
except ImportError:
    from keras.models import load_model  # type: ignore


@lru_cache(maxsize=1)
def _load_assets_cached(model_path: str, vocab_path: str, threshold_path: str):
    """Load model, vocab and threshold and cache them. Returns (model, vocab, threshold)."""
    vocab = load_vocab(vocab_path)
    model = load_model(model_path)
    threshold = load_threshold(threshold_path)
    return model, vocab, threshold


def detect_from_text_lines(
    lines: List[str], model_path: str, vocab_path: str, threshold_path: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run anomaly detection on provided text lines.

    Returns:
        mse: per-line mean squared reconstruction error (np.ndarray[float])
        anomalies: boolean mask (np.ndarray[bool]) where True indicates anomaly
    """
    # load assets (cached)
    model, vocab, threshold = _load_assets_cached(model_path, vocab_path, threshold_path)

    # mark unknown tokens so we can treat them as anomalies
    known_mask = np.array([line in vocab for line in lines], dtype=bool)

    X = one_hot_encode(lines, vocab)
    pred = model.predict(X, verbose=0)
    mse = np.mean((X - pred) ** 2, axis=1)
    anomalies = np.asarray(mse > threshold, dtype=bool)

    if not known_mask.all():
        # Unknown tokens => forced anomaly; set mse to NaN for visibility
        anomalies[~known_mask] = True
        mse[~known_mask] = np.nan

    return mse, anomalies


def cli(model_path: str, vocab_path: str, threshold_path: str, input_file: str):
    """Command-line entry point: print per-line mse and anomaly tag."""
    if input_file == "-":
        lines = [line.strip() for line in sys.stdin if line.strip()]
    else:
        if not os.path.exists(input_file):
            raise SystemExit(f"Input file not found: {input_file!r}")
        with open(input_file, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
    mse, anomalies = detect_from_text_lines(lines, model_path, vocab_path, threshold_path)
    for i, (line, m, a) in enumerate(zip(lines, mse, anomalies)):
        tag = "ANOMALY" if a else "OK"
        m_str = "N/A" if np.isnan(m) else f"{m:.6f}"
        print(f"{i:04d} {tag} mse={m_str} {line}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("vocab_path")
    parser.add_argument("threshold_path")
    parser.add_argument("input_file")
    args = parser.parse_args()
    cli(args.model_path, args.vocab_path, args.threshold_path, args.input_file)
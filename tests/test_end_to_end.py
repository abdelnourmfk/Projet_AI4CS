import numpy as np
import pytest

pytest.importorskip("tensorflow", reason="TensorFlow/Keras required for end-to-end tests")
import tensorflow as tf  # set seed for reproducible training

from src.train import train_and_save
from src.detect import detect_from_text_lines
from src.vectorize import generate_synthetic_commands


def test_end_to_end_detection(tmp_path):
    # make RNG deterministic
    tf.random.set_seed(1)
    np.random.seed(1)

    # small sizes for CI speed, deterministic via seed
    normal_count = 200
    anomaly_count = 20
    combined, labels, vocab = generate_synthetic_commands(
        normal_count=normal_count,
        anomaly_count=anomaly_count,
        n_normal_cmds=8,
        n_anom_cmds=40,
        seed=1,
    )

    out_dir = tmp_path / "model"
    model_path, vocab_path, threshold_path = train_and_save(
        normal_count=normal_count,
        anomaly_count=anomaly_count,
        n_normal_cmds=8,
        n_anom_cmds=40,
        epochs=20,  # increase for stable detection
        out_dir=str(out_dir),
        seed=1,
    )

    # create input lines (same ordering used in vectorize.generate)
    lines = combined.tolist()
    mse, anomalies = detect_from_text_lines(lines, model_path, vocab_path, threshold_path)
    anomalies = np.asarray(anomalies, dtype=bool)
    true_mask = labels == 1
    detected_rate = float(anomalies[true_mask].mean())
    assert detected_rate >= 0.9, f"detection rate too low: {detected_rate:.3f}"
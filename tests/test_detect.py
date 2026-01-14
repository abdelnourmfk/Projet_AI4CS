import numpy as np
import pytest

pytest.importorskip("tensorflow", reason="TensorFlow/Keras required for detect tests")

from src.train import train_and_save
from src.detect import detect_from_text_lines


def test_unknown_tokens_flagged(tmp_path):
    out_dir = tmp_path / "m"
    model_path, vocab_path, threshold_path = train_and_save(
        normal_count=50, anomaly_count=5, n_normal_cmds=6, n_anom_cmds=6, epochs=3, out_dir=str(out_dir), seed=0
    )

    lines = ["cmd0", "this_token_doesnt_exist"]
    mse, anomalies = detect_from_text_lines(lines, model_path, vocab_path, threshold_path)
    assert anomalies[0] in (True, False)
    assert bool(anomalies[1]) is True
    assert np.isnan(mse[1])
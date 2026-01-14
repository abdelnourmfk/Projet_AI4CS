from src.streamlit_app import run_detection
import pandas as pd


def test_run_detection_with_explicit_paths():
    lines = ["cmd0", "cmd1", "cmd_bad"]
    df, base = run_detection(lines, model_path="models/autoencoder.keras", vocab_path="models/vocab.json", threshold_path="models/threshold.npy")
    assert isinstance(df, pd.DataFrame)
    assert isinstance(base, float)
    assert "mse" in df.columns and "anomaly" in df.columns


def test_override_threshold_changes_results():
    lines = ["cmd0", "cmd1"]
    df_default, base = run_detection(lines)
    df_override, _ = run_detection(lines, threshold_override=base * 10)
    # With large threshold there should be equal or fewer anomalies
    assert df_override["anomaly"].sum() <= df_default["anomaly"].sum()
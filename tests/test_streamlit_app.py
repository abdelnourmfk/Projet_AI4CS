from src.streamlit_app import run_detection
import pandas as pd


def _load_lines(path: str, n: int = 10):
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    return lines[:n]


def test_run_detection_returns_dataframe():
    lines = _load_lines("data/normal_logs.txt", 5)
    df, base_threshold = run_detection(lines)
    assert isinstance(df, pd.DataFrame)
    assert set(["line", "mse", "anomaly"]).issubset(df.columns)
    assert isinstance(base_threshold, float)


def test_threshold_override_affects_anomalies():
    lines = _load_lines("data/normal_logs.txt", 10)
    df_base, _ = run_detection(lines)
    df_high, _ = run_detection(lines, threshold_override=1e6)
    # With a huge threshold we expect equal or fewer anomalies than base run
    assert df_high["anomaly"].sum() <= df_base["anomaly"].sum()
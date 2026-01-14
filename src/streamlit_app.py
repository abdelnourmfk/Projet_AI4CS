"""Streamlit UI for the autoencoder-based anomaly detector.

This replacement is a clean, focused app that:
- reuses cached asset loading from `src.detect` (via `_load_assets_cached`)
- performs batched predictions using `src.vectorize.one_hot_encode`
- caches detection results per input+assets hash in `st.session_state`
- provides uploads for model/vocab/threshold, auto-run, reset-cache, and batch-size control
- renders histogram/boxplot and an exportable CSV
"""
from typing import List, Optional, Tuple
import hashlib
import tempfile
import os

import pandas as pd
import numpy as np
import streamlit as st

from src.vectorize import one_hot_encode
from src.utils import load_threshold
from src.detect import _load_assets_cached


MODEL_PATH = "models/autoencoder.keras"
VOCAB_PATH = "models/vocab.json"
THRESHOLD_PATH = "models/threshold.npy"


def _save_upload_to_temp(uploaded) -> Optional[str]:
    if uploaded is None:
        return None
    fd, path = tempfile.mkstemp(prefix="uploaded_", suffix=os.path.splitext(uploaded.name)[1])
    with open(path, "wb") as f:
        f.write(uploaded.getvalue())
    return path


def run_detection_batch(
    lines: List[str],
    model_path: str,
    vocab_path: str,
    threshold_path: str,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run batched predictions and return (mse, anomalies, base_threshold).

    Uses cached asset loader `_load_assets_cached` to avoid reloading the model.
    """
    model, vocab, base = _load_assets_cached(model_path, vocab_path, threshold_path)
    X = one_hot_encode(lines, vocab)
    n = X.shape[0]
    if n == 0:
        return np.array([]), np.array([]), base
    preds = []
    for i in range(0, n, batch_size):
        part = X[i : i + batch_size]
        p = model.predict(part, verbose=0)
        preds.append(p)
    pred = np.vstack(preds) if preds else np.zeros_like(X)
    mse = np.mean((X - pred) ** 2, axis=1)
    anomalies = np.asarray(mse > base, dtype=bool)
    # mark unknown tokens
    known_mask = np.array([line in vocab for line in lines], dtype=bool)
    if not known_mask.all():
        anomalies[~known_mask] = True
        mse[~known_mask] = np.nan
    return mse, anomalies, float(base)


def run_detection(
    lines: List[str],
    model_path: str = MODEL_PATH,
    vocab_path: str = VOCAB_PATH,
    threshold_path: str = THRESHOLD_PATH,
    threshold_override: Optional[float] = None,
) -> Tuple[pd.DataFrame, float]:
    """Backward-compatible function used by tests. Uses run_detection_batch internally."""
    mse, anomalies, base = run_detection_batch(lines, model_path, vocab_path, threshold_path)
    if threshold_override is not None:
        computed = np.asarray(mse > threshold_override, dtype=bool)
        anomalies = np.where(np.isnan(mse), True, computed)
    df = pd.DataFrame({"line": lines, "mse": mse, "anomaly": anomalies})
    df.index.name = "index"
    return df, float(base)


def main() -> None:
    st.set_page_config(page_title="Autoencoder Anomaly Detector", layout="wide")
    st.title("Autoencoder Anomaly Detector — Clean UI 🛡️")

    st.sidebar.header("Inputs")
    source = st.sidebar.radio("Source", ("Paste", "Upload file", "Examples"))
    paste_run = False

    lines: List[str] = []
    if source == "Paste":
        text = st.sidebar.text_area("Paste one log entry per line", height=200)
        if text:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
        # Run button immediately below the paste textarea for convenience
        paste_run = st.sidebar.button("Run pasted logs", key="run_paste")
    elif source == "Upload file":
        uploaded_file = st.sidebar.file_uploader("Upload text file (one entry per line)", type=["txt"], key="logs")
        if uploaded_file:
            lines = [line.strip() for line in uploaded_file.getvalue().decode("utf-8").splitlines() if line.strip()]
    else:
        example = st.sidebar.selectbox("Example file", ("normal", "injected"))
        path_map = {"normal": "data/normal_logs.txt", "injected": "data/injected_anomalies.txt"}
        with open(path_map[example], "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

    st.sidebar.markdown("---")
    st.sidebar.header("Model / Threshold")

    uploaded_model = st.sidebar.file_uploader("Upload model (.keras/.h5)", type=["keras", "h5"], key="m_model")
    uploaded_vocab = st.sidebar.file_uploader("Upload vocab (.json)", type=["json"], key="m_vocab")
    uploaded_thresh = st.sidebar.file_uploader("Upload threshold (.npy)", type=["npy"], key="m_thresh")

    model_path = _save_upload_to_temp(uploaded_model) or MODEL_PATH
    vocab_path = _save_upload_to_temp(uploaded_vocab) or VOCAB_PATH
    thresh_path = _save_upload_to_temp(uploaded_thresh) or THRESHOLD_PATH

    # load default threshold for slider default value
    try:
        base_thresh_val = float(load_threshold(thresh_path))
    except Exception:
        base_thresh_val = 0.0

    threshold_override = st.sidebar.slider("Threshold (override)", min_value=0.0, max_value=1.0, value=float(base_thresh_val), step=1e-6)

    st.sidebar.markdown("---")
    auto_run = st.sidebar.checkbox("Auto-run when inputs change", value=False)
    batch_size = st.sidebar.slider("Prediction batch size", min_value=1, max_value=4096, value=256)

    if st.sidebar.button("Reset cache"):
        try:
            _load_assets_cached.cache_clear()
            st.session_state.pop("detection_cache", None)
            st.sidebar.success("Cache cleared")
        except Exception:
            st.sidebar.error("Failed to clear cache")

    # main area
    st.markdown("### Inputs")
    if not lines:
        st.info("No lines provided. Paste, upload, or pick an example.")
        return

    st.write(f"Loaded {len(lines)} lines")

    # build stable hash for caching (includes model/vocab paths and input text)
    h = hashlib.sha256()
    h.update(model_path.encode())
    h.update(b"|")
    h.update(vocab_path.encode())
    h.update(b"|")
    h.update(thresh_path.encode())
    h.update(b"|")
    h.update("\n".join(lines).encode("utf-8"))
    cache_key = h.hexdigest()

    if "detection_cache" not in st.session_state:
        st.session_state.detection_cache = {}

    # prominent Run buttons (main area + sidebar) for clarity
    st.markdown("---")
    run_main = st.button("Run detection", key="run_main")
    run_sidebar = st.sidebar.button("Run detection", key="run_sidebar")
    run_now = run_main or run_sidebar or paste_run or auto_run

    # only compute if not cached or user asked to run
    if cache_key not in st.session_state.detection_cache or run_now:
        with st.spinner("Running detection..."):
            try:
                mse, anomalies, base_val = run_detection_batch(lines, model_path, vocab_path, thresh_path, batch_size=batch_size)
                st.session_state.detection_cache[cache_key] = {"mse": mse, "anomalies": anomalies, "base": base_val}
            except Exception as exc:
                st.error(f"Detection failed: {exc}")
                return

    res = st.session_state.detection_cache[cache_key]
    df = pd.DataFrame({"line": lines, "mse": res["mse"], "anomaly": res["anomalies"]})
    df.index.name = "index"

    # allow re-evaluating anomalies with an override threshold without re-running model
    if threshold_override != res["base"]:
        computed = np.asarray(df["mse"] > threshold_override, dtype=bool)
        df["anomaly"] = np.where(np.isnan(df["mse"]), True, computed)

    # summary
    st.metric("Anomalies", f"{int(df['anomaly'].sum())} / {len(df)}")

    # visualization
    st.markdown("### MSE histogram")
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        vals = df["mse"].dropna()
        ax.hist(vals, bins=30, color="#4c78a8", alpha=0.8)
        ax.axvline(res["base"], color="red", linestyle="--", label=f"base {res['base']:.6f}")
        if threshold_override != res["base"]:
            ax.axvline(threshold_override, color="orange", linestyle=":", label=f"override {threshold_override:.6f}")
        ax.set_xlabel("MSE")
        ax.set_ylabel("Count")
        ax.legend()
        st.pyplot(fig)
    except Exception:
        st.info("Could not render histogram")

    st.markdown("### Results")
    df_display = df.copy()
    df_display["mse"] = df_display["mse"].map(lambda x: "N/A" if np.isnan(x) else f"{x:.6f}")
    df_display["status"] = df_display["anomaly"].map({True: "ANOMALY", False: "OK"})

    try:
        styled = (
            df_display[["status", "mse", "line", "anomaly"]]
            .style
            .apply(lambda r: ["background-color: #ffd6d6" if r["anomaly"] else "background-color: #e6ffea"] * 3, axis=1, subset=["status", "mse", "line"])
        )
        st.write(styled)
    except Exception:
        st.dataframe(df_display[["status", "mse", "line"]])

    csv = df.to_csv(index=True)
    st.download_button("Download results (CSV)", csv, file_name="detection_results.csv", mime="text/csv")


if __name__ == "__main__":
    main()

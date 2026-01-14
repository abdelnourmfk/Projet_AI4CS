import json
import numpy as np
from typing import List, Tuple, Dict


def generate_synthetic_commands(
    normal_count: int = 1000,
    anomaly_count: int = 50,
    n_normal_cmds: int = 10,
    n_anom_cmds: int = 50,
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    rng = np.random.default_rng(seed)
    normal_cmds = [f"cmd{i}" for i in range(n_normal_cmds)]
    anomaly_cmds = [f"anmd{i}" for i in range(n_anom_cmds)]
    normals = rng.choice(normal_cmds, size=normal_count)
    anomalies = rng.choice(anomaly_cmds, size=anomaly_count)
    combined = np.concatenate([normals, anomalies])
    labels = np.concatenate([np.zeros(normal_count, dtype=int), np.ones(anomaly_count, dtype=int)])
    vocab = normal_cmds + anomaly_cmds
    idx = {c: i for i, c in enumerate(vocab)}
    return combined, labels, idx


def one_hot_encode(lines: List[str] | np.ndarray, vocab_map: Dict[str, int]) -> np.ndarray:
    """Faster one-hot encoding using vectorized indexing.

    Converts a list/array of tokens into a dense one-hot numpy array. Unknown
    tokens remain all zeros for that row.
    """
    lines = np.asarray(lines)
    n = len(lines)
    vocab_size = len(vocab_map)
    X = np.zeros((n, vocab_size), dtype=float)
    # map tokens to indices (-1 for unknown)
    idxs = np.array([vocab_map.get(cmd, -1) for cmd in lines], dtype=int)
    mask = idxs >= 0
    if mask.any():
        rows = np.nonzero(mask)[0]
        cols = idxs[mask]
        X[rows, cols] = 1.0
    return X


def save_vocab(path: str, vocab_map: Dict[str, int]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab_map, f)


def load_vocab(path: str) -> Dict[str, int]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
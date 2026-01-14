import json
import os
import numpy as np
from typing import Any


def save_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_threshold(path: str, threshold: float) -> str:
    """
    Save threshold as a .npy file and return the actual path used
    (ensures we don't end up with threshold.npy.npy).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not path.endswith(".npy"):
        path = path + ".npy"
    np.save(path, np.array([threshold]))
    return path


def load_threshold(path: str) -> float:
    if not path.endswith(".npy"):
        path = path + ".npy"
    arr = np.load(path)
    return float(arr[0])
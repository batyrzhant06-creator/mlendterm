"""Shared data loading, encoding and utilities for the RK2 Digital Patient Twins project."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "heart.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = {"cp": 4, "restecg": 3, "slope": 3, "ca": 5, "thal": 4}
FEATURES = NUMERIC + BINARY + list(CATEGORICAL)
SEEDS = [0, 1, 2, 3, 4]
AGE_BANDS = [0, 50, 60, 200]
AGE_LABELS = ["<50", "50-59", "60+"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def load_heart() -> pd.DataFrame:
    """Load Cleveland heart data (303 rows), drop the one duplicate row.

    The public CSV has the label inverted w.r.t. clinical markers (target=1 patients have
    higher max heart rate, no exercise angina, fewer vessels, lower ST depression), so we
    define ``disease = 1 - target`` and verify the direction in tests/test_data.py.
    """
    df = pd.read_csv(DATA).drop_duplicates().reset_index(drop=True)
    df["disease"] = 1 - df["target"]
    df = df.drop(columns="target")
    df["age_band"] = pd.cut(df["age"], AGE_BANDS, right=False, labels=AGE_LABELS)
    return df


def encode(df: pd.DataFrame, stats: dict | None = None):
    """Encode to a flat float matrix: standardised numerics, binaries, one-hots, then label.

    Returns (matrix, column_slices, stats). `stats` holds the numeric mean/std so that decoding
    and transforming new data is consistent.
    """
    if stats is None:
        stats = {c: (float(df[c].mean()), float(df[c].std(ddof=0))) for c in NUMERIC}
    parts, slices, pos = [], {}, 0
    num = np.column_stack([(df[c].values - stats[c][0]) / stats[c][1] for c in NUMERIC])
    parts.append(num)
    slices["numeric"] = (pos, pos + num.shape[1])
    pos += num.shape[1]
    for c in BINARY + ["disease"]:
        parts.append(df[[c]].values.astype(float))
        slices[c] = (pos, pos + 1)
        pos += 1
    for c, k in CATEGORICAL.items():
        oh = np.eye(k)[df[c].values.astype(int)]
        parts.append(oh)
        slices[c] = (pos, pos + k)
        pos += k
    return np.hstack(parts).astype(np.float32), slices, stats


def decode(M: np.ndarray, slices: dict, stats: dict) -> pd.DataFrame:
    """Inverse of `encode` (argmax for one-hots, rounding for binaries, clipping to valid ranges)."""
    out = {}
    s, e = slices["numeric"]
    for i, c in enumerate(NUMERIC):
        out[c] = M[:, s + i] * stats[c][1] + stats[c][0]
    for c in BINARY + ["disease"]:
        out[c] = (M[:, slices[c][0]] > 0.5).astype(int)
    for c in CATEGORICAL:
        s, e = slices[c]
        out[c] = M[:, s:e].argmax(1)
    df = pd.DataFrame(out)
    df["age"] = df["age"].round().clip(29, 77)
    df["trestbps"] = df["trestbps"].round().clip(94, 200)
    df["chol"] = df["chol"].round().clip(126, 564)
    df["thalach"] = df["thalach"].round().clip(71, 202)
    df["oldpeak"] = df["oldpeak"].round(1).clip(0, 6.2)
    df["age_band"] = pd.cut(df["age"], AGE_BANDS, right=False, labels=AGE_LABELS)
    return df


def save_json(obj, name: str) -> None:
    (RESULTS / name).write_text(json.dumps(obj, indent=2, default=float))


def bootstrap_ci(values: np.ndarray, stat=np.mean, n: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), (n, len(values)))
    stats = np.array([stat(values[i]) for i in idx])
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))

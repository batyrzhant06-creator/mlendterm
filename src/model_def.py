"""Deployable risk model: sklearn Pipeline (no custom classes, so it unpickles anywhere)."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = {"cp": 4, "restecg": 3, "slope": 3, "ca": 5, "thal": 4}
FEATURES = NUMERIC + BINARY + list(CATEGORICAL)
MODEL_VERSION = "1.0.0"


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("bin", "passthrough", BINARY),
        ("cat", OneHotEncoder(categories=[list(range(k)) for k in CATEGORICAL.values()], handle_unknown="ignore"),
         list(CATEGORICAL)),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])


def to_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)[FEATURES]

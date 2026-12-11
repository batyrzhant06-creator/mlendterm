"""Train the deployable model, log to MLflow (if installed) and save the drift reference."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from .common import load_heart
from .model_def import FEATURES, MODEL_VERSION, build_pipeline

MODELS = Path(__file__).resolve().parents[1] / "models"


def main() -> dict:
    MODELS.mkdir(exist_ok=True)
    df = load_heart()
    X, y = df[FEATURES], df["disease"]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    scores = cross_val_score(build_pipeline(), X, y, cv=cv, scoring="roc_auc")
    model = build_pipeline().fit(X, y)
    joblib.dump(model, MODELS / "model.joblib")
    X.assign(disease=y).to_csv(MODELS / "reference.csv", index=False)
    metrics = dict(cv_auc_mean=float(scores.mean()), cv_auc_sd=float(scores.std()),
                   train_auc=float(roc_auc_score(y, model.predict_proba(X)[:, 1])), version=MODEL_VERSION)
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    try:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{MODELS.parent / 'mlflow.db'}")
        mlflow.set_experiment("digital-patient-twins")
        with mlflow.start_run(run_name=f"logreg-v{MODEL_VERSION}"):
            mlflow.log_params({"model": "LogisticRegression", "n_features": len(FEATURES), "cv": "5x5 repeated"})
            mlflow.log_metrics({k: v for k, v in metrics.items() if k != "version"})
            mlflow.log_artifact(str(MODELS / "model.joblib"))
    except Exception as exc:  # MLflow is optional at serving/build time
        print("MLflow logging skipped:", type(exc).__name__)
    print(metrics)
    return metrics


if __name__ == "__main__":
    np.random.seed(0)
    main()

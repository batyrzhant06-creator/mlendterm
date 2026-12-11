"""Risk-scoring API for the Digital Patient Twins project. NOT a medical device."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.model_def import FEATURES, MODEL_VERSION

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"
DISCLAIMER = ("Research prototype trained on 302 public Cleveland records. Not a medical device and not for "
              "clinical decisions. Do not use without review by a qualified clinician.")

app = FastAPI(title="Digital Patient Twins - risk scoring", version=MODEL_VERSION)
_model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class Patient(BaseModel):
    age: int = Field(ge=18, le=100)
    sex: int = Field(ge=0, le=1, description="0 = female, 1 = male")
    cp: int = Field(ge=0, le=3, description="chest-pain type code")
    trestbps: int = Field(ge=70, le=250, description="resting blood pressure, mm Hg")
    chol: int = Field(ge=80, le=620, description="serum cholesterol, mg/dl")
    fbs: int = Field(ge=0, le=1)
    restecg: int = Field(ge=0, le=2)
    thalach: int = Field(ge=50, le=230, description="max heart rate achieved")
    exang: int = Field(ge=0, le=1)
    oldpeak: float = Field(ge=0, le=8)
    slope: int = Field(ge=0, le=2)
    ca: int = Field(ge=0, le=4)
    thal: int = Field(ge=0, le=3)


class Prediction(BaseModel):
    risk_probability: float
    risk_band: str
    model_version: str
    disclaimer: str


def band(p: float) -> str:
    return "low" if p < 0.3 else "moderate" if p < 0.6 else "high"


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if _model is not None else "model_missing", "model_loaded": _model is not None,
            "model_version": MODEL_VERSION}


@app.post("/predict", response_model=Prediction)
def predict(p: Patient) -> Prediction:
    if _model is None:
        from fastapi import HTTPException

        raise HTTPException(status_code=503, detail="model not loaded")
    X = pd.DataFrame([p.model_dump()])[FEATURES]
    prob = float(_model.predict_proba(X)[0, 1])
    return Prediction(risk_probability=round(prob, 4), risk_band=band(prob), model_version=MODEL_VERSION,
                      disclaimer=DISCLAIMER)

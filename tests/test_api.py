import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
VALID = dict(age=58, sex=1, cp=0, trestbps=140, chol=250, fbs=0, restecg=1, thalach=120, exang=1, oldpeak=2.0,
             slope=1, ca=2, thal=3)


def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_probability_and_disclaimer():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["risk_probability"] <= 1.0
    assert body["risk_band"] in {"low", "moderate", "high"}
    assert "not a medical device" in body["disclaimer"].lower()


@pytest.mark.parametrize("field,value", [("age", 5), ("sex", 2), ("chol", 5000), ("oldpeak", -1), ("thal", 9)])
def test_out_of_range_rejected(field, value):
    r = client.post("/predict", json={**VALID, field: value})
    assert r.status_code == 422


def test_missing_field_rejected():
    bad = {k: v for k, v in VALID.items() if k != "chol"}
    assert client.post("/predict", json=bad).status_code == 422


def test_wrong_type_rejected():
    assert client.post("/predict", json={**VALID, "age": "old"}).status_code == 422


def test_risk_orders_sensibly():
    healthy = dict(age=35, sex=0, cp=2, trestbps=115, chol=190, fbs=0, restecg=0, thalach=175, exang=0, oldpeak=0.0,
                   slope=2, ca=0, thal=2)
    p_hi = client.post("/predict", json=VALID).json()["risk_probability"]
    p_lo = client.post("/predict", json=healthy).json()["risk_probability"]
    assert p_hi > p_lo

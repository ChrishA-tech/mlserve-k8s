import pytest
from fastapi.testclient import TestClient

from app.main import app

c = TestClient(app)


def test_health_ready():
    assert c.get("/healthz").status_code == 200 and c.get("/readyz").json()["status"] == "ready"


def test_predict_ok():
    r = c.post("/predict", json={"features": [0.0] * 20})
    assert r.status_code == 200 and 0 <= r.json()["probability"] <= 1


def test_rejects_wrong_length():
    assert c.post("/predict", json={"features": [0.0] * 5}).status_code == 422


def test_rejects_non_numeric():
    assert c.post("/predict", json={"features": ["a"] * 20}).status_code == 422


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "1e300", '"5"', "true", "null"])
def test_rejects_values_the_model_would_score_anyway(bad):
    body = '{"features": [' + ", ".join(["0.0"] * 19 + [bad]) + "]}"
    r = c.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422 and r.json()["detail"][0]["loc"][-1] == 19


def test_metrics_exposed():
    c.post("/predict", json={"features": [0.0] * 20})
    assert b"predict_requests_total" in c.get("/metrics").content

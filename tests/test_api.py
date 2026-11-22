import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from fastapi.testclient import TestClient
from app.main import app
c = TestClient(app)
def test_health_ready(): assert c.get("/healthz").status_code == 200 and c.get("/readyz").json()["status"] == "ready"
def test_predict_ok():
    r = c.post("/predict", json={"features": [0.0]*20}); assert r.status_code == 200 and 0 <= r.json()["probability"] <= 1
def test_rejects_wrong_length(): assert c.post("/predict", json={"features": [0.0]*5}).status_code == 422
def test_rejects_non_numeric(): assert c.post("/predict", json={"features": ["a"]*20}).status_code == 422
def test_metrics_exposed():
    c.post("/predict", json={"features": [0.0]*20}); assert b"predict_requests_total" in c.get("/metrics").content

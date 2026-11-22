"""FastAPI model service: validated input, health/readiness probes, Prometheus metrics, versioned model."""
import json, os, time, logging, joblib, numpy as np
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
log = logging.getLogger("mlserve"); logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
HERE = os.path.dirname(__file__)
MODEL = joblib.load(os.path.join(HERE, "model.joblib")); META = json.load(open(os.path.join(HERE, "metrics.json")))
THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))
REQS = Counter("predict_requests_total", "Prediction requests", ["status"])
LAT = Histogram("predict_latency_seconds", "Prediction latency", buckets=(.001, .0025, .005, .01, .025, .05, .1, .25, .5, 1))
app = FastAPI(title="mlserve", version=META["model_version"])
class Features(BaseModel):
    features: list[float] = Field(..., min_length=20, max_length=20)
@app.get("/healthz")
def healthz(): return {"status": "ok"}
@app.get("/readyz")
def readyz(): return {"status": "ready", "model_version": META["model_version"]}
@app.get("/metrics")
def metrics(): return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
@app.post("/predict")
def predict(x: Features):
    t = time.perf_counter()
    try:
        p = float(MODEL.predict_proba(np.asarray(x.features, dtype=float).reshape(1, -1))[0, 1])
    except Exception:
        REQS.labels("error").inc(); log.exception("prediction failed"); raise HTTPException(500, "prediction failed")
    LAT.observe(time.perf_counter() - t); REQS.labels("ok").inc()
    return {"probability": round(p, 6), "flag": p >= THRESHOLD, "model_version": META["model_version"]}

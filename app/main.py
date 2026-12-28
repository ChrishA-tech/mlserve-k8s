"""FastAPI model service: validated input, health/readiness probes, Prometheus metrics, versioned model."""

import json
import logging
import os
import time
from typing import Annotated

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

log = logging.getLogger("mlserve")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
HERE = os.path.dirname(__file__)
MODEL = joblib.load(os.path.join(HERE, "model.joblib"))
META = json.load(open(os.path.join(HERE, "metrics.json")))
THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))
REQS = Counter("predict_requests_total", "Prediction requests", ["status"])
LAT = Histogram(
    "predict_latency_seconds",
    "Prediction latency",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
)
app = FastAPI(title="mlserve", version=META["model_version"])


# The model gives a confident score for infinity or a huge number, so such values are refused. LightGBM also
# treats NaN as "missing", which would hide a broken client.
Number = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-1e6, le=1e6)]


class Features(BaseModel):
    features: list[Number] = Field(..., min_length=20, max_length=20)


@app.exception_handler(RequestValidationError)
def invalid(request: Request, error: RequestValidationError):
    """Say where and why, without echoing the value: NaN cannot be written as JSON and would cause a 500."""
    REQS.labels("invalid").inc()
    detail = [{"loc": e["loc"], "msg": e["msg"]} for e in error.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    return {"status": "ready", "model_version": META["model_version"]}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(x: Features):
    t = time.perf_counter()
    try:
        p = float(MODEL.predict_proba(np.asarray(x.features, dtype=float).reshape(1, -1))[0, 1])
    except Exception:
        REQS.labels("error").inc()
        log.exception("prediction failed")
        raise HTTPException(500, "prediction failed") from None
    LAT.observe(time.perf_counter() - t)
    REQS.labels("ok").inc()
    return {"probability": round(p, 6), "flag": p >= THRESHOLD, "model_version": META["model_version"]}

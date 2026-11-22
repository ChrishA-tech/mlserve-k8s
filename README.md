# mlserve: production-style ML model serving (FastAPI, Docker, Kubernetes)

A LightGBM classifier served behind a validated FastAPI service with health/readiness probes and Prometheus metrics, a hardened non-root container, Kubernetes manifests (Deployment, Service, HPA, PDB, NetworkPolicy, ConfigMap) and CI.

## Honest scope
- Model is trained on **synthetic** imbalanced data (PR-AUC 0.766, ROC-AUC 0.915); the point is the serving and deployment engineering, not the model.
- Verified here: 7 pytest tests (API validation, probes, metrics, manifest schema validation against Kubernetes 1.29, hardened security context); local load test: 4,000 requests at concurrency 32, 0 errors, 532 req/s, p50 56.6 ms, p95 93.2 ms, p99 142.3 ms (2 uvicorn workers on a 2-core machine).
- **Not verified in the build environment:** `docker build` and a live cluster deployment. Run them with the commands below before relying on them.

## Run
```
pip install -r requirements.txt pytest httpx pyyaml kubernetes-validate
python app/train.py && pytest -q
docker build -t mlserve:1.0.0 .
kind create cluster            # or minikube start
kind load docker-image mlserve:1.0.0
kubectl apply -f k8s/ && kubectl rollout status deploy/mlserve
kubectl port-forward svc/mlserve 8000:80 &
python scripts/loadtest.py http://127.0.0.1:8000
```
## Security choices
Non-root user (UID 10001), read-only root filesystem, all Linux capabilities dropped, no privilege escalation, seccomp RuntimeDefault, NetworkPolicy, pinned resource requests/limits, zero-downtime rolling updates (maxUnavailable 0), PodDisruptionBudget, HPA on CPU 70%.

# mlserve: ML model serving tested under failure (FastAPI, Docker, Kubernetes)

A LightGBM classifier served behind a validated FastAPI service with health/readiness probes and Prometheus metrics, a hardened non-root container, Kubernetes manifests (Deployment, Service, HPA, PDB, NetworkPolicy, ConfigMap) and CI.

## Cluster test

Every push deploys the service to a three-node Kubernetes cluster (kind) in CI, keeps it under load and disturbs it. Results from 27 Dec 2026, on one GitHub-hosted runner:

| Test | Requests | Failed | p95 latency | What happened |
|---|---:|---:|---:|---|
| Steady load | 6,128 | 0 | 48.0 ms | 306 requests per second |
| Rolling update | 15,268 | 0 | 68.5 ms | both pods replaced |
| Pod killed without warning | 10,079 | 0 | 71.0 ms | two ready pods again after 12.4 s |
| Broken image released, then rolled back | 12,519 | 0 | 48.0 ms | both old pods kept serving |
| Autoscaling | 20,991 | 0 | 138.3 ms | 2 pods grew to 5; the first was ready after 39.5 s |

On 28 Dec 2026 a faster CI machine failed two of these tests. The cause was the load generator, not the service: it opens a new connection per request and used up its client ports. Shrinking the port range on purpose reproduced it, with every failure reported as `EADDRNOTAVAIL`. The load pod now gets the full range, and each failed request is logged with its exact error.

CI fails if a planned change loses a single request, or if a killed pod loses more than 1%. The test is `scripts/cluster_test.py`; each run uploads its numbers as an artifact.

Rollouts lose nothing because a stopping pod keeps serving for 8 seconds while the cluster moves traffic away from it (`preStop`), and a new pod must be ready before an old one stops.

## Scope
- The model is trained on **synthetic** imbalanced data (PR-AUC 0.766, ROC-AUC 0.915). The point is the serving and deployment engineering, not the model.
- The cluster is real Kubernetes but runs inside one machine. It has not been run on a managed cloud cluster, and the latencies are not production figures.
- 7 tests cover the API, the probes, the metrics, the manifests against the Kubernetes schema and the hardened security context.

## Run
```
pip install -r requirements.txt pytest httpx pyyaml kubernetes-validate
python app/train.py && pytest -q

docker build -t mlserve:1.0.0 .
kind create cluster --config k8s-test/kind.yaml --wait 120s
kind load docker-image mlserve:1.0.0
python scripts/cluster_test.py      # deploys, then runs all five tests in about 5 minutes
```
## Security choices
Non-root user (UID 10001), read-only root filesystem, all Linux capabilities dropped, no privilege escalation, seccomp RuntimeDefault, NetworkPolicy, pinned resource requests/limits, zero-downtime rolling updates (maxUnavailable 0), PodDisruptionBudget, HPA on CPU 70%.

"""Deploy to the current cluster and check that the service survives what clusters do to it.

Needs kubectl pointing at a test cluster with the mlserve:1.0.0 image loaded (see the README).
Writes results/cluster.json and exits with an error if a check fails.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

LOAD = Path(__file__).with_name("cluster_load.py")
METRICS_SERVER = "https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.7.2/components.yaml"
# Every request uses a new connection, and Linux holds each used client port for 60 s. The default range
# (about 28,000 ports) runs out on a fast machine, so the load pod gets the full range.
CLIENT_PORTS = {"name": "net.ipv4.ip_local_port_range", "value": "32768 45000"}


def kubectl(*args: str, check: bool = True, stdin: str | None = None) -> str:
    done = subprocess.run(["kubectl", *args], capture_output=True, text=True, input=stdin, timeout=600)
    if check and done.returncode:
        raise RuntimeError(f"kubectl {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout


def wait_until(condition, timeout: float, what: str) -> float:
    start = time.monotonic()
    while not condition():
        if time.monotonic() - start > timeout:
            raise RuntimeError(f"timed out after {timeout:.0f} s waiting for {what}")
        time.sleep(0.5)
    return round(time.monotonic() - start, 1)


class Load:
    """A load run inside the cluster, on the service's own image."""

    def __init__(self, name: str, seconds: int, workers: int = 8):
        self.name, self.seconds = f"load-{name}", seconds
        kubectl("delete", "pod", self.name, "--ignore-not-found", "--now")
        kubectl(
            "run", self.name, "--image=mlserve:1.0.0", "--image-pull-policy=Never", "--restart=Never",
            "--env", f"SCRIPT={LOAD.read_text()}",
            "--overrides", json.dumps({"spec": {"securityContext": {"sysctls": [CLIENT_PORTS]}}}),
            "--command", "--", "python", "-c", "import os; exec(os.environ['SCRIPT'])",
            str(seconds), str(workers),
        )  # fmt: skip
        wait_until(lambda: self.phase() != "Pending", 60, f"{self.name} to start")
        time.sleep(3)

    def phase(self) -> str:
        return kubectl("get", "pod", self.name, "-o", "jsonpath={.status.phase}")

    def result(self) -> dict:
        wait_until(lambda: self.phase() in ("Succeeded", "Failed"), self.seconds + 60, f"{self.name} to end")
        logs = kubectl("logs", self.name)
        if self.phase() == "Failed":
            raise RuntimeError(f"{self.name} failed: {logs}")
        return json.loads(logs.strip().splitlines()[-1])


def deployment(field: str) -> int:
    return int(kubectl("get", "deploy", "mlserve", "-o", f"jsonpath={{.status.{field}}}") or 0)


def rollout() -> None:
    kubectl("rollout", "status", "deploy/mlserve", "--timeout=180s")


def pods() -> list[str]:
    return kubectl("get", "pods", "-l", "app=mlserve", "-o", "jsonpath={.items[*].metadata.name}").split()


def check_steady() -> dict:
    return Load("steady", 20).result()


def check_rolling_update() -> dict:
    load = Load("rolling", 60)
    old = set(pods())
    kubectl("rollout", "restart", "deploy/mlserve")
    rollout()
    return {**load.result(), "pods_replaced": len(old - set(pods()))}


def check_pod_loss() -> dict:
    load = Load("podloss", 40)
    victim = pods()[0]
    kubectl("delete", "pod", victim, "--grace-period=0", "--force")
    recovered = wait_until(
        lambda: victim not in pods() and deployment("readyReplicas") >= 2, 90, "a replacement pod"
    )
    return {**load.result(), "seconds_to_two_ready_pods": recovered}


def check_bad_release() -> dict:
    load = Load("badrelease", 40)
    kubectl("set", "image", "deploy/mlserve", "mlserve=mlserve:does-not-exist")
    time.sleep(15)
    ready = deployment("readyReplicas")
    kubectl("rollout", "undo", "deploy/mlserve")
    rollout()
    return {**load.result(), "ready_pods_during_bad_release": ready}


def check_autoscaling() -> dict:
    kubectl("apply", "-f", METRICS_SERVER)
    patch = [
        {"op": "add", "path": "/spec/template/spec/containers/0/args/-", "value": "--kubelet-insecure-tls"}
    ]
    kubectl("-n", "kube-system", "patch", "deploy", "metrics-server", "--type=json", "-p", json.dumps(patch))
    kubectl("-n", "kube-system", "rollout", "status", "deploy/metrics-server", "--timeout=180s")
    metric = "jsonpath={.status.currentMetrics[0].resource.current.averageUtilization}"
    wait_until(lambda: kubectl("get", "hpa", "mlserve", "-o", metric) != "", 180, "CPU metrics")
    before = deployment("readyReplicas")
    load = Load("autoscale", 90, workers=16)
    took = wait_until(lambda: deployment("readyReplicas") > before, 120, "the autoscaler to add pods")
    result = load.result()
    return {
        **result,
        "pods_before": before,
        "pods_after": deployment("readyReplicas"),
        "seconds_to_scale": took,
    }


def main() -> None:
    kubectl("apply", "-f", "k8s/")
    rollout()
    report = {"kubernetes": json.loads(kubectl("version", "-o", "json"))["serverVersion"]["gitVersion"]}
    checks = {
        "steady_load": check_steady,
        "rolling_update": check_rolling_update,
        "pod_killed": check_pod_loss,
        "bad_release": check_bad_release,
        "autoscaling": check_autoscaling,
    }
    problems = []
    for name, check in checks.items():
        r = report[name] = check()
        print(name, json.dumps(r), flush=True)
        # a killed pod can take requests in flight down with it; planned changes must not lose any
        allowed = 0.01 if name == "pod_killed" else 0.0
        if not r["requests"] or r["failed"] / r["requests"] > allowed:
            problems.append(f"{name}: {r['failed']} of {r['requests']} requests failed {r['failure_types']}")
    if report["rolling_update"]["pods_replaced"] < 2:
        problems.append("rolling_update: the pods were not replaced")
    if report["bad_release"]["ready_pods_during_bad_release"] < 2:
        problems.append("bad_release: capacity was lost")
    out = Path("results/cluster.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    if problems:
        sys.exit("\n".join(problems))


if __name__ == "__main__":
    main()

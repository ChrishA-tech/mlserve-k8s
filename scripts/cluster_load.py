"""Load generator that runs inside the cluster, using only the standard library.

Every request opens a new connection, so traffic is spread over all ready pods.
"""

import errno
import http.client
import json
import random
import sys
import threading
import time
from collections import Counter

HOST = "mlserve"
seconds, workers = float(sys.argv[1]), int(sys.argv[2])
latencies: list[float] = []
failures: list[str] = []
lock = threading.Lock()
deadline = time.monotonic() + seconds


def worker(seed: int) -> None:
    rng = random.Random(seed)
    while time.monotonic() < deadline:
        body = json.dumps({"features": [rng.gauss(0, 1) for _ in range(20)]})
        start = time.perf_counter()
        problem = None
        try:
            c = http.client.HTTPConnection(HOST, 80, timeout=5)
            c.request("POST", "/predict", body, {"Content-Type": "application/json"})
            status = c.getresponse().status
            c.close()
            if status != 200:
                problem = f"HTTP {status}"
        except OSError as e:
            problem = f"{type(e).__name__} {errno.errorcode.get(e.errno, e.errno)}"
        with lock:
            if problem:
                failures.append(problem)
            else:
                latencies.append((time.perf_counter() - start) * 1000)


threads = [threading.Thread(target=worker, args=(i,)) for i in range(workers)]
for t in threads:
    t.start()
for t in threads:
    t.join()
latencies.sort()
total = len(latencies) + len(failures)


def quantile(q: float) -> float | None:
    return round(latencies[int(q * (len(latencies) - 1))], 1) if latencies else None


print(
    json.dumps(
        {
            "requests": total,
            "failed": len(failures),
            "failure_types": dict(Counter(failures)),
            "requests_per_second": round(total / seconds, 1),
            "p50_ms": quantile(0.5),
            "p95_ms": quantile(0.95),
            "p99_ms": quantile(0.99),
        }
    )
)

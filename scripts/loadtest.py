"""Async load test against a running service (local uvicorn or k8s port-forward).

Reports p50/p95/p99 and throughput.
"""

import asyncio
import json
import random
import sys
import time

import httpx

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
N, CONC = 4000, 32


async def worker(c, q, lat, errs):
    while True:
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            return
        t = time.perf_counter()
        r = await c.post("/predict", json={"features": [random.gauss(0, 1) for _ in range(20)]})
        lat.append((time.perf_counter() - t) * 1000)
        errs.append(r.status_code != 200)


async def main():
    q = asyncio.Queue()
    [q.put_nowait(i) for i in range(N)]
    lat, errs = [], []
    async with httpx.AsyncClient(base_url=URL, timeout=10) as c:
        t0 = time.perf_counter()
        await asyncio.gather(*[worker(c, q, lat, errs) for _ in range(CONC)])
        dt = time.perf_counter() - t0
    lat.sort()
    out = {
        "requests": N,
        "concurrency": CONC,
        "errors": sum(errs),
        "rps": round(N / dt, 1),
        "p50_ms": round(lat[len(lat) // 2], 1),
        "p95_ms": round(lat[int(0.95 * len(lat))], 1),
        "p99_ms": round(lat[int(0.99 * len(lat))], 1),
    }
    print(out)
    json.dump(out, open("loadtest_result.json", "w"), indent=1)


asyncio.run(main())

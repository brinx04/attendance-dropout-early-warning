"""Measure POST /plan on a local server process: latency and requests per second.

uv run python benchmarks/api_speed.py [--runs 3] [--requests 400]
"""

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

from early_warning.evaluate import provenance


def make_body(students: int) -> bytes:
    """A made-up class. Only the size matters for timing."""
    rng = np.random.default_rng(0)
    people = []
    for i in range(students):
        week, month = int(rng.integers(0, 8)), int(rng.integers(7, 29))
        people.append(
            {
                "id": str(i), "course": "ABC"[i % 3],
                "days_without_activity": 1 if week else 12,
                "active_days_last_7": week, "active_days_last_28": month,
                "active_days_since_start": month + 5, "clicks_last_7": 20 * week,
                "clicks_last_28": 20 * month, "assessments_due": 3,
                "assessments_missed": int(rng.integers(0, 2)), "assessments_late": 1,
                "average_mark": 60 + i % 30, "credits": 60,
            }
        )  # fmt: skip
    return json.dumps({"week": 8, "capacity": 5, "students": people}).encode()


def one_run(url: str, body: bytes, requests: int, clients: int) -> dict:
    def client(n: int) -> tuple[list[float], int]:
        times, errors = [], 0
        with httpx.Client(base_url=url, headers={"content-type": "application/json"}) as c:
            for _ in range(n):
                start = time.perf_counter()
                errors += c.post("/plan", content=body).status_code != 200
                times.append(1000 * (time.perf_counter() - start))
        return times, errors

    start = time.perf_counter()
    with ThreadPoolExecutor(clients) as pool:
        results = list(pool.map(client, [requests // clients] * clients))
    seconds = time.perf_counter() - start
    times = [t for r in results for t in r[0]]
    return {
        "p50_ms": round(statistics.median(times), 1),
        "p95_ms": round(float(np.percentile(times, 95)), 1),
        "requests_per_second": round(len(times) / seconds, 1),
        "errors": sum(r[1] for r in results),
    }


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--runs", type=int, default=5)
    args.add_argument("--label", default="after")
    args.add_argument("--requests", type=int, default=400)
    args.add_argument("--clients", type=int, default=4)
    args.add_argument("--students", type=int, default=250)
    a = args.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "early_warning.api:app", "--port", str(port),
         "--log-level", "warning"],
        env=os.environ | {"POLARS_MAX_THREADS": "1"},
    )  # fmt: skip
    try:
        for _ in range(100):
            try:
                httpx.get(f"{url}/health").raise_for_status()
                break
            except httpx.HTTPError:
                time.sleep(0.1)
        body = make_body(a.students)
        one_run(url, body, 40, a.clients)  # warm up, not recorded
        runs = [one_run(url, body, a.requests, a.clients) for _ in range(a.runs)]
    finally:
        server.terminate()
        server.wait()
    about = provenance()
    result = {k: about[k] for k in ("date", "commit", "machine")} | {
        "students_per_request": a.students, "clients": a.clients, "requests": a.requests,
        "runs": runs,
    }  # fmt: skip
    Path("results").mkdir(exist_ok=True)
    path = Path("results/api_speed.json")
    saved = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(saved | {a.label: result}, indent=2) + "\n", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

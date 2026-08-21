"""
latency.py
----------
Two things live here:

  1. `Stage` -- a tiny context manager that times one pipeline step and
     appends the result to a list, so the API response can show the caller
     (and the frontend's telemetry strip) exactly where the milliseconds go.

  2. `LatencyStore` -- a fixed-size in-memory ring buffer of past request
     timings, from which /api/latency/stats computes P50 / P70 / P100. This
     is what scripts/benchmark_latency.py also drives from the outside, but
     the store lets the live API report real production numbers too, not
     just an offline benchmark run.

We report TWO numbers, on purpose, and the README explains why:
  - `retrieval_pipeline_ms`: embedding the query + FAISS search + guardrail
    checks. This is the part the task's <200ms target is actually about,
    and it is achievable because it never leaves the process.
  - `end_to_end_ms`: the full round trip including the Sarvam STT/translate
    and Groq network calls. These are third-party HTTPS calls outside our
    process; reporting them as sub-200ms would be misleading, so we measure
    and show both, honestly.
"""
import time
import threading
from collections import deque
from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class StageTiming:
    name: str
    ms: float
    ok: bool = True
    detail: Optional[str] = None


class Stage:
    """Usage: with Stage("embed_query", stages_list) as s: ..."""

    def __init__(self, name: str, sink: List[StageTiming]):
        self.name = name
        self.sink = sink
        self._start = None
        self.ok = True
        self.detail = None

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed_ms = (time.perf_counter() - self._start) * 1000
        if exc_type is not None:
            self.ok = False
            self.detail = str(exc_val)
        self.sink.append(StageTiming(name=self.name, ms=round(elapsed_ms, 3), ok=self.ok, detail=self.detail))
        return False  # never swallow exceptions


class LatencyStore:
    def __init__(self, maxlen: int = 2000):
        self._retrieval = deque(maxlen=maxlen)
        self._end_to_end = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def record(self, retrieval_ms: float, end_to_end_ms: float):
        with self._lock:
            self._retrieval.append(retrieval_ms)
            self._end_to_end.append(end_to_end_ms)

    @staticmethod
    def _percentiles(data) -> Optional[dict]:
        if not data:
            return None
        arr = np.array(data)
        return {
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p70": round(float(np.percentile(arr, 70)), 2),
            "p100": round(float(np.percentile(arr, 100)), 2),
            "n": len(arr),
        }

    def stats(self) -> dict:
        with self._lock:
            return {
                "retrieval_pipeline": self._percentiles(list(self._retrieval)),
                "end_to_end": self._percentiles(list(self._end_to_end)),
            }


def percentile_report(values: List[float]) -> dict:
    """Standalone helper used by scripts/benchmark_latency.py."""
    if not values:
        return {"p50": 0.0, "p70": 0.0, "p100": 0.0, "n": 0}
    arr = np.array(values)
    return {
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p70": round(float(np.percentile(arr, 70)), 2),
        "p100": round(float(np.percentile(arr, 100)), 2),
        "n": len(arr),
    }

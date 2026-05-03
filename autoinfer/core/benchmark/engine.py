import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import psutil


@dataclass
class BenchmarkResult:
    model_path: str
    batch_size: int
    num_threads: int
    latencies_ms: List[float] = field(default_factory=list)
    memory_mb_before: float = 0.0
    memory_mb_after: float = 0.0

    # ------------------------------------------------------------------ #
    @property
    def avg_latency_ms(self) -> float:
        return float(np.mean(self.latencies_ms)) if self.latencies_ms else 0.0

    @property
    def p50_latency_ms(self) -> float:
        return float(np.percentile(self.latencies_ms, 50)) if self.latencies_ms else 0.0

    @property
    def p95_latency_ms(self) -> float:
        return float(np.percentile(self.latencies_ms, 95)) if self.latencies_ms else 0.0

    @property
    def throughput_rps(self) -> float:
        if not self.latencies_ms or self.avg_latency_ms == 0:
            return 0.0
        return (self.batch_size * 1000.0) / self.avg_latency_ms

    @property
    def memory_delta_mb(self) -> float:
        return max(0.0, self.memory_mb_after - self.memory_mb_before)

    def to_dict(self) -> dict:
        return {
            "model_path": self.model_path,
            "batch_size": self.batch_size,
            "num_threads": self.num_threads,
            "avg_latency_ms": round(self.avg_latency_ms, 3),
            "p50_latency_ms": round(self.p50_latency_ms, 3),
            "p95_latency_ms": round(self.p95_latency_ms, 3),
            "throughput_rps": round(self.throughput_rps, 2),
            "memory_mb_before": round(self.memory_mb_before, 2),
            "memory_mb_after": round(self.memory_mb_after, 2),
            "memory_delta_mb": round(self.memory_delta_mb, 2),
        }


class BenchmarkEngine:
    """Runs timed inference over multiple iterations with warm-up."""

    def __init__(self, n_iterations: int = 50, warmup_runs: int = 10):
        self.n_iterations = n_iterations
        self.warmup_runs = warmup_runs

    # ------------------------------------------------------------------ #
    def run(self, model, inputs: Dict[str, np.ndarray]) -> BenchmarkResult:
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / 1024 / 1024

        first = next(iter(inputs.values()), None)
        batch_size = int(first.shape[0]) if first is not None else 1

        # Warm-up
        for _ in range(self.warmup_runs):
            model.run(inputs)

        latencies: List[float] = []
        for _ in range(self.n_iterations):
            t0 = time.perf_counter()
            model.run(inputs)
            latencies.append((time.perf_counter() - t0) * 1000.0)

        mem_after = process.memory_info().rss / 1024 / 1024

        return BenchmarkResult(
            model_path=getattr(model, "model_path", "unknown"),
            batch_size=batch_size,
            num_threads=getattr(model, "num_threads", 1),
            latencies_ms=latencies,
            memory_mb_before=mem_before,
            memory_mb_after=mem_after,
        )

    def run_parallel(self, model, inputs: Dict[str, np.ndarray],
                     n_workers: int = 4) -> BenchmarkResult:
        """Simulate concurrent inference with a thread pool (stress test)."""
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / 1024 / 1024

        # Warm-up
        for _ in range(self.warmup_runs):
            model.run(inputs)

        latencies: List[float] = []

        def _single():
            t0 = time.perf_counter()
            model.run(inputs)
            return (time.perf_counter() - t0) * 1000.0

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(_single) for _ in range(self.n_iterations)]
            for f in as_completed(futures):
                latencies.append(f.result())

        mem_after = process.memory_info().rss / 1024 / 1024
        first = next(iter(inputs.values()), None)
        batch_size = int(first.shape[0]) if first is not None else 1

        return BenchmarkResult(
            model_path=getattr(model, "model_path", "unknown"),
            batch_size=batch_size,
            num_threads=n_workers,
            latencies_ms=latencies,
            memory_mb_before=mem_before,
            memory_mb_after=mem_after,
        )

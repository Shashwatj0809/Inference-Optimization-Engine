import os
import tempfile
import time
import warnings
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..loader.model_loader import load_model
from ..benchmark.engine import BenchmarkEngine, BenchmarkResult
from ..optimizations.quantization import quantize_model, SUPPORTED_LEVELS
from ..evaluator.metrics import (
    EvaluationResult, compute_accuracy, compute_composite_scores, rank_results,
)

# ------------------------------------------------------------------ #

_DEFAULT_QUANT = ["FP32", "FP16", "INT8"]
_DEFAULT_BATCHES = [1, 2, 4, 8, 16, 32]
_DEFAULT_THREADS = [1]

ProgressCB = Optional[Callable[[int, int, str], None]]


class ConfigSearch:
    """
    Grid-search over (quantization × batch_size × thread_count).
    Produces a ranked list of EvaluationResult objects.
    """

    def __init__(
        self,
        quant_levels: Optional[List[str]] = None,
        batch_sizes: Optional[List[int]] = None,
        thread_counts: Optional[List[int]] = None,
        n_iterations: int = 50,
        warmup_runs: int = 10,
        alpha: float = 0.7,
        beta: float = 0.3,
    ):
        self.quant_levels = quant_levels or _DEFAULT_QUANT
        self.batch_sizes = batch_sizes or _DEFAULT_BATCHES
        self.thread_counts = thread_counts or _DEFAULT_THREADS
        self.n_iterations = n_iterations
        self.warmup_runs = warmup_runs
        self.alpha = alpha
        self.beta = beta
        self._tmp_dir = tempfile.mkdtemp(prefix="autoinfer_search_")

    # ------------------------------------------------------------------ #

    def search(
        self,
        model_path: str,
        data: Optional[List[Dict]] = None,
        task_type: str = "auto",
        progress_cb: ProgressCB = None,
    ) -> Tuple[List[EvaluationResult], Optional[EvaluationResult]]:
        """
        Run the full grid search.
        Returns (ranked_results, best_result).
        """
        results: List[EvaluationResult] = []
        total = len(self.quant_levels) * len(self.batch_sizes) * len(self.thread_counts)
        completed = 0

        for quant in self.quant_levels:
            # Quantise once per level
            try:
                q_path = quantize_model(model_path, quant, self._tmp_dir)
                quant_failed = (quant != "FP32" and q_path == model_path)
            except Exception as e:
                _cb(progress_cb, completed,
                    total + len(self.batch_sizes) * len(self.thread_counts),
                    f"[SKIP] {quant} quantization failed: {e}")
                completed += len(self.batch_sizes) * len(self.thread_counts)
                continue

            for threads in self.thread_counts:
                try:
                    model = load_model(q_path, num_threads=threads)
                except Exception as e:
                    _cb(progress_cb, completed, total, f"[ERROR] load {quant}/{threads}t: {e}")
                    completed += len(self.batch_sizes)
                    continue

                for batch_size in self.batch_sizes:
                    label = f"{quant} | batch={batch_size} | threads={threads}"
                    _cb(progress_cb, completed, total, f"Running {label}")

                    try:
                        result = self._evaluate(
                            model, quant, batch_size, threads,
                            data, task_type, quant_failed,
                        )
                        results.append(result)
                    except Exception as e:
                        _cb(progress_cb, completed, total,
                            f"[ERROR] {label}: {e}")

                    completed += 1

        if not results:
            return [], None

        compute_composite_scores(results, self.alpha, self.beta)
        ranked = rank_results(results)
        return ranked, ranked[0]

    # ------------------------------------------------------------------ #

    def _evaluate(
        self,
        model,
        quant: str,
        batch_size: int,
        threads: int,
        data: Optional[List[Dict]],
        task_type: str,
        quant_failed: bool,
    ) -> EvaluationResult:
        config = {
            "quantization": quant,
            "batch_size": batch_size,
            "num_threads": threads,
        }
        engine = BenchmarkEngine(self.n_iterations, self.warmup_runs)

        if data:
            return self._evaluate_with_data(
                model, config, data, task_type, quant_failed, engine)
        else:
            return self._evaluate_dummy(model, config, quant_failed, engine)

    def _evaluate_dummy(self, model, config, quant_failed, engine) -> EvaluationResult:
        batch_size = config["batch_size"]
        dummy = model.make_dummy_inputs(batch_size)
        bench: BenchmarkResult = engine.run(model, dummy)
        return EvaluationResult(
            config=config,
            accuracy=None,
            avg_latency_ms=bench.avg_latency_ms,
            p50_latency_ms=bench.p50_latency_ms,
            p95_latency_ms=bench.p95_latency_ms,
            throughput_rps=bench.throughput_rps,
            memory_delta_mb=bench.memory_delta_mb,
            quant_failed=quant_failed,
        )

    def _evaluate_with_data(
        self, model, config, data, task_type, quant_failed, engine,
    ) -> EvaluationResult:
        batch_size = config["batch_size"]
        predictions, ground_truth, latencies = [], [], []

        # Use up to n_iterations * batch_size samples
        cap = self.n_iterations * batch_size
        items = data[:cap]

        # Warm-up with a dummy pass
        dummy = model.make_dummy_inputs(batch_size)
        for _ in range(self.warmup_runs):
            model.run(dummy)

        for i in range(0, len(items), batch_size):
            batch = items[i: i + batch_size]
            if not batch:
                break

            inputs = _build_batch(model, batch)
            t0 = time.perf_counter()
            outputs = model.run(inputs)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            # Collect raw predictions from first output tensor
            first_out = next(iter(outputs.values()))
            flat = first_out.flatten()
            predictions.extend(flat[: len(batch)].tolist())
            ground_truth.extend(item["expected_output"] for item in batch)

        accuracy = compute_accuracy(predictions, ground_truth, task_type)

        lat = np.array(latencies) if latencies else np.array([0.0])
        avg_lat = float(np.mean(lat))
        p95_lat = float(np.percentile(lat, 95))
        p50_lat = float(np.percentile(lat, 50))
        throughput = (batch_size * 1000.0 / avg_lat) if avg_lat > 0 else 0.0

        return EvaluationResult(
            config=config,
            accuracy=accuracy,
            avg_latency_ms=avg_lat,
            p50_latency_ms=p50_lat,
            p95_latency_ms=p95_lat,
            throughput_rps=throughput,
            memory_delta_mb=0.0,
            quant_failed=quant_failed,
        )

    def cleanup(self) -> None:
        import shutil
        if os.path.exists(self._tmp_dir):
            shutil.rmtree(self._tmp_dir, ignore_errors=True)


# ------------------------------------------------------------------ #

def _build_batch(model, batch_items: List[Dict]) -> Dict[str, np.ndarray]:
    """Stack a list of data items into a batched input dict."""
    input_meta = model.get_input_meta()
    batch_inputs: Dict[str, np.ndarray] = {}

    for inp in input_meta:
        arrays = []
        # Resolve expected per-sample shape (without batch dim)
        expected_shape = [
            int(d) for d in inp.shape[1:]   # skip batch axis
            if isinstance(d, int) and d > 0
        ]

        for item in batch_items:
            raw = item["input"]
            arr = np.array(raw, dtype=np.float32)
            if expected_shape:
                try:
                    arr = arr.reshape(expected_shape)
                except ValueError:
                    pass  # keep as-is if reshape fails
            arrays.append(arr)

        batch_inputs[inp.name] = np.stack(arrays, axis=0)

    return batch_inputs


def _cb(fn: ProgressCB, done: int, total: int, msg: str) -> None:
    if fn is not None:
        fn(done, total, msg)

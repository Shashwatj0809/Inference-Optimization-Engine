from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class EvaluationResult:
    config: Dict[str, Any]
    accuracy: Optional[float]          # None when no ground-truth data
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    throughput_rps: float
    memory_delta_mb: float
    score: float = 0.0
    quant_failed: bool = False         # True when quantization fell back to FP32

    def to_dict(self) -> dict:
        return {
            "config": self.config,
            "accuracy": round(self.accuracy, 6) if self.accuracy is not None else None,
            "avg_latency_ms": round(self.avg_latency_ms, 3),
            "p50_latency_ms": round(self.p50_latency_ms, 3),
            "p95_latency_ms": round(self.p95_latency_ms, 3),
            "throughput_rps": round(self.throughput_rps, 2),
            "memory_delta_mb": round(self.memory_delta_mb, 2),
            "score": round(self.score, 6),
            "quant_failed": self.quant_failed,
        }


# ------------------------------------------------------------------ #

def compute_accuracy(predictions: List, ground_truth: List,
                     task_type: str = "auto") -> float:
    """Return an accuracy value in [0, 1] (higher is better)."""
    preds = np.array(predictions, dtype=float).flatten()
    truth = np.array(ground_truth, dtype=float).flatten()

    if len(preds) == 0 or len(truth) == 0:
        return 0.0

    n = min(len(preds), len(truth))
    preds, truth = preds[:n], truth[:n]

    effective_type = task_type
    if task_type == "auto":
        unique = np.unique(truth)
        if len(unique) <= 20 and np.all(np.equal(np.mod(truth, 1), 0)):
            effective_type = "classification"
        else:
            effective_type = "regression"

    if effective_type == "classification":
        rounded = np.round(preds).astype(int)
        return float(np.mean(rounded == truth.astype(int)))

    # Regression → normalized RMSE flipped to [0, 1]
    rmse = float(np.sqrt(np.mean((preds - truth) ** 2)))
    value_range = float(np.ptp(truth))
    if value_range == 0:
        return 1.0 if rmse == 0 else 0.0
    nrmse = rmse / value_range
    return float(max(0.0, 1.0 - nrmse))


def compute_composite_scores(
    results: List[EvaluationResult],
    alpha: float = 0.7,
    beta: float = 0.3,
) -> None:
    """
    Assign composite scores in-place using two-pass normalization.
    score = alpha * accuracy - beta * normalized_latency
    When accuracy is unavailable, accuracy term is treated as 1.0 (throughput-only mode).
    """
    latencies = [r.avg_latency_ms for r in results if r.avg_latency_ms > 0]
    max_latency = max(latencies) if latencies else 1.0

    for r in results:
        acc = r.accuracy if r.accuracy is not None else 1.0
        norm_lat = r.avg_latency_ms / max_latency if max_latency > 0 else 0.0
        r.score = alpha * acc - beta * norm_lat


def rank_results(results: List[EvaluationResult]) -> List[EvaluationResult]:
    return sorted(results, key=lambda r: r.score, reverse=True)

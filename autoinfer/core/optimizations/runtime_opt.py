"""Runtime-level optimisation helpers (thread tuning, execution providers)."""
import os
from typing import List

import onnxruntime as ort


def make_session_options(num_threads: int = 1) -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = num_threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return opts


def available_providers() -> List[str]:
    return ort.get_available_providers()


def best_provider() -> str:
    providers = available_providers()
    preference = ["CUDAExecutionProvider", "TensorrtExecutionProvider",
                  "CPUExecutionProvider"]
    for p in preference:
        if p in providers:
            return p
    return "CPUExecutionProvider"


def cpu_thread_sweep() -> List[int]:
    """Return sensible thread counts to try based on available CPUs."""
    n = os.cpu_count() or 1
    candidates = [1, 2, 4, 8]
    return [t for t in candidates if t <= n] or [1]

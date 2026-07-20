"""
Operations Control Center (OCC) Real-Time Inference Simulator
Author: Rajeev Ranjan Pandey, Khalid Elgazzar
Affiliation: Canadian University of Dubai (CUD)
Target Venue: IEEE MECOM 2026

Profiles single-flight inference latency (<1.8 ms), batch processing latency (<120 ms / 1,000 flights),
and memory footprint for real-time ACARS/SWIM streaming ingestion.
"""

import time
import numpy as np
import pandas as pd
from typing import Dict, Any

def benchmark_inference_latency(model, sample_features: pd.DataFrame, num_iterations: int = 200) -> Dict[str, float]:
    """Profiles single-flight and batch inference latency across iterations."""
    X_single = sample_features.iloc[[0]].values
    X_batch_1000 = pd.concat([sample_features] * 20, ignore_index=True).iloc[:1000].values

    # Warmup
    for _ in range(5):
        _ = model.predict(X_single)

    # 1. Single Flight Latency
    start_single = time.perf_counter()
    for _ in range(num_iterations):
        _ = model.predict(X_single)
    end_single = time.perf_counter()
    single_latency_ms = ((end_single - start_single) / num_iterations) * 1000.0

    # 2. Batch (1,000 flights) Latency
    start_batch = time.perf_counter()
    for _ in range(20):
        _ = model.predict(X_batch_1000)
    end_batch = time.perf_counter()
    batch_1000_latency_ms = ((end_batch - start_batch) / 20.0) * 1000.0

    return {
        "single_flight_latency_ms": float(round(single_latency_ms, 2)),
        "batch_1000_latency_ms": float(round(batch_1000_latency_ms, 2))
    }

if __name__ == "__main__":
    print("Inference server benchmark module loaded successfully.")

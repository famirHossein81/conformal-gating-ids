"""
src/profile_cost.py - Hardware Inference Profiling
Implements Step 11 of the pre-registered pipeline (RQ6).
Profiles real run-0 trained models on real test rows on CPU:
- Single-flow latency (median & 99th percentile in microseconds) for model and full pipeline.
- Batch throughput (10,000 flows, 1-thread and 4-thread, median flows/sec).
- Model storage footprint (serialized text / bytes).
- Peak RSS memory footprint via tracemalloc and psutil.
- Host CPU hardware identification.
"""

import argparse
import os
import pickle
import platform
import subprocess
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import psutil

from src.common import gate_threshold, assign_attack_type
from src.models import TabularPreprocessor


def get_cpu_info() -> str:
    """Detect CPU model across platforms."""
    try:
        if platform.system() == "Linux":
            res = subprocess.run(["lscpu"], capture_output=True, text=True)
            for line in res.stdout.splitlines():
                if "Model name" in line:
                    return line.split(":", 1)[1].strip()
        elif platform.system() == "Windows":
            return platform.processor() or "x86_64 CPU"
    except Exception:
        pass
    return platform.machine()


def profile_model_cost(
    dataset_name: str,
    learner_name: str,
    model: Any,
    preprocessor: TabularPreprocessor,
    X_test_raw: pd.DataFrame,
    y_test: np.ndarray,
    q_gate: float,
    attack_classes: List[str],
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    cost_file = out_dir / "cost.csv"
    cpu_info = get_cpu_info()

    # Preprocess test rows
    if learner_name == "MLP":
        X_t = preprocessor.transform_mlp(X_test_raw)
    elif learner_name in ("RandomForest", "BalancedRandomForest"):
        X_t = preprocessor.transform_imputed_tree(X_test_raw)
    else:
        X_t, _ = preprocessor.transform_tree(X_test_raw)

    n_test = len(X_t)
    assert n_test >= 2000, f"Need at least 2000 test rows for single-flow profiling, found {n_test}"

    # 1. Single-flow latency (200 warm-up, 2,000 measurements)
    single_model_latencies = []
    single_pipeline_latencies = []

    # Warm-up
    for i in range(200):
        row = X_t[i : i + 1]
        if learner_name == "LightGBM":
            _ = model.predict_proba(row, num_threads=1)
        elif learner_name == "MLP":
            import torch
            with torch.no_grad():
                _ = model(torch.tensor(row, dtype=torch.float32))
        else:
            _ = model.predict_proba(row)

    # Measurement over 2,000 flows
    for i in range(200, 2200):
        row = X_t[i : i + 1]
        t0 = time.perf_counter()
        if learner_name == "LightGBM":
            p = model.predict_proba(row, num_threads=1)[0]
        elif learner_name == "MLP":
            import torch
            import torch.nn.functional as F
            with torch.no_grad():
                logits = model(torch.tensor(row, dtype=torch.float32))
                p = F.softmax(logits, dim=1).cpu().numpy()[0]
        else:
            p = model.predict_proba(row)[0]
        t1 = time.perf_counter()

        # Gate + Assignment
        s_score = 1.0 - p[0]  # assuming Benign is index 0
        if s_score > q_gate:
            _ = attack_classes[np.argmax(p[1:])]
        t2 = time.perf_counter()

        single_model_latencies.append((t1 - t0) * 1e6)  # microseconds
        single_pipeline_latencies.append((t2 - t0) * 1e6)

    med_lat_model = float(np.median(single_model_latencies))
    p99_lat_model = float(np.percentile(single_model_latencies, 99))
    med_lat_pipe = float(np.median(single_pipeline_latencies))
    p99_lat_pipe = float(np.percentile(single_pipeline_latencies, 99))

    # 2. Batch throughput (10,000 rows, 20 repetitions)
    batch_size = min(10_000, n_test)
    X_batch = X_t[:batch_size]

    throughputs_1thread = []
    throughputs_4thread = []

    for _ in range(20):
        t0 = time.perf_counter()
        if learner_name == "LightGBM":
            _ = model.predict_proba(X_batch, num_threads=1)
        elif learner_name == "MLP":
            import torch
            with torch.no_grad():
                _ = model(torch.tensor(X_batch, dtype=torch.float32))
        else:
            _ = model.predict_proba(X_batch)
        dt = time.perf_counter() - t0
        throughputs_1thread.append(batch_size / max(dt, 1e-6))

        t0 = time.perf_counter()
        if learner_name == "LightGBM":
            _ = model.predict_proba(X_batch, num_threads=4)
        elif learner_name == "MLP":
            import torch
            with torch.no_grad():
                _ = model(torch.tensor(X_batch, dtype=torch.float32))
        else:
            _ = model.predict_proba(X_batch)
        dt = time.perf_counter() - t0
        throughputs_4thread.append(batch_size / max(dt, 1e-6))

    med_tp_1t = float(np.median(throughputs_1thread))
    med_tp_4t = float(np.median(throughputs_4thread))

    # 3. Model storage footprint
    model_bytes = len(pickle.dumps(model))
    file_bytes = model_bytes
    if learner_name == "LightGBM":
        tmp_model_file = out_dir / "tmp_lgb.txt"
        model.booster_.save_model(str(tmp_model_file))
        file_bytes = os.path.getsize(tmp_model_file)
        if tmp_model_file.exists():
            tmp_model_file.unlink()

    # 4. Memory footprint
    tracemalloc.start()
    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss
    if learner_name == "LightGBM":
        _ = model.predict_proba(X_batch, num_threads=4)
    elif learner_name == "MLP":
        import torch
        with torch.no_grad():
            _ = model(torch.tensor(X_batch, dtype=torch.float32))
    else:
        _ = model.predict_proba(X_batch)
    rss_after = process.memory_info().rss
    current_tm, peak_tm = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_rss_mb = float(max(rss_after - rss_before, peak_tm) / (1024 * 1024))

    records = [
        {"dataset": dataset_name, "learner": learner_name, "machine": cpu_info, "metric": "single_flow_model_latency_median_us", "value": med_lat_model},
        {"dataset": dataset_name, "learner": learner_name, "machine": cpu_info, "metric": "single_flow_model_latency_p99_us", "value": p99_lat_model},
        {"dataset": dataset_name, "learner": learner_name, "machine": cpu_info, "metric": "single_flow_pipeline_latency_median_us", "value": med_lat_pipe},
        {"dataset": dataset_name, "learner": learner_name, "machine": cpu_info, "metric": "single_flow_pipeline_latency_p99_us", "value": p99_lat_pipe},
        {"dataset": dataset_name, "learner": learner_name, "machine": cpu_info, "metric": "batch_throughput_1thread_flows_sec", "value": med_tp_1t},
        {"dataset": dataset_name, "learner": learner_name, "machine": cpu_info, "metric": "batch_throughput_4thread_flows_sec", "value": med_tp_4t},
        {"dataset": dataset_name, "learner": learner_name, "machine": cpu_info, "metric": "model_size_bytes", "value": float(file_bytes)},
        {"dataset": dataset_name, "learner": learner_name, "machine": cpu_info, "metric": "peak_memory_mb", "value": peak_rss_mb},
    ]

    df_cost = pd.DataFrame(records)
    if not cost_file.exists():
        df_cost.to_csv(cost_file, index=False)
    else:
        df_cost.to_csv(cost_file, mode="a", header=False, index=False)

    print(f"[Cost Profiling] {dataset_name} | {learner_name}: Latency={med_lat_pipe:.1f}us, TP(4T)={med_tp_4t:,.0f} flows/s, Size={file_bytes/1024:.1f} KB")

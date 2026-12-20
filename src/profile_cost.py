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


def run_cost_profiling_for_dataset(
    dataset_name: str,
    processed_dir: Path,
    hpo_dir: Path,
    out_dir: Path,
):
    print(f"\n[Cost Profiling] Profiling dataset: {dataset_name}...")
    ds_path = processed_dir / dataset_name
    if not ds_path.exists():
        if (processed_dir / "unsw" / dataset_name).exists():
            ds_path = processed_dir / "unsw" / dataset_name
        else:
            print(f"Skipping {dataset_name}: directory not found at {ds_path}")
            return

    X_full = pd.read_parquet(ds_path / "X.parquet")
    y_full = np.load(ds_path / "y.npy", allow_pickle=True)
    splits = np.load(ds_path / "splits.npz")

    tr_idx = splits["run0_train"]
    cal_idx = splits["run0_cal"]
    te_idx = splits["run0_test"]

    X_tr = X_full.iloc[tr_idx].reset_index(drop=True)
    y_tr = y_full[tr_idx]
    X_cal = X_full.iloc[cal_idx].reset_index(drop=True)
    y_cal = y_full[cal_idx]
    X_te = X_full.iloc[te_idx].reset_index(drop=True)
    y_te = y_full[te_idx]

    # Load frozen HPO
    hpo_file = hpo_dir / dataset_name / "hpo_best.json"
    if not hpo_file.exists() and (hpo_dir / f"hpo_{dataset_name}.json").exists():
        hpo_file = hpo_dir / f"hpo_{dataset_name}.json"
    hparams = {}
    if hpo_file.exists():
        import json
        with open(hpo_file, "r") as f:
            hparams = json.load(f).get("best_hyperparameters", {})

    classes = sorted(list(np.unique(y_tr)))
    attack_classes = [c for c in classes if c != "Benign"]
    c_to_i = {c: i for i, c in enumerate(classes)}
    y_tr_int = np.array([c_to_i[c] for c in y_tr], dtype=int)

    cat_cols = [c for c in X_tr.columns if not pd.api.types.is_numeric_dtype(X_tr[c])]
    num_cols = [c for c in X_tr.columns if pd.api.types.is_numeric_dtype(X_tr[c])]

    prep = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=2026).fit(X_tr)
    X_tr_t, feat_names = prep.transform_tree(X_tr)
    cat_idx = [feat_names.index(c) for c in cat_cols if c in feat_names]
    X_cal_t, _ = prep.transform_tree(X_cal)

    from src.common import class_weight_map, sample_weights
    cb_cfg = hparams.get("cb", {"beta": 0.999, "s": 1.0})
    w_map = class_weight_map(y_tr, scheme="cb", beta=cb_cfg.get("beta", 0.999), s=cb_cfg.get("s", 1.0))
    sw = sample_weights(y_tr, w_map)

    target_alpha = 0.02 if dataset_name == "botiot" else 0.01
    b_col = classes.index("Benign")
    b_cal_idx = np.where(y_cal == "Benign")[0]

    # 1. LightGBM
    import lightgbm as lgb
    lgb_hp = hparams.get("lgbm", {"n_estimators": 100, "num_leaves": 31, "max_depth": 6})
    clf_lgb = lgb.LGBMClassifier(**lgb_hp, random_state=2026, n_jobs=4, verbose=-1)
    clf_lgb.fit(X_tr_t, y_tr_int, sample_weight=sw, categorical_feature=cat_idx if cat_idx else "auto")
    P_cal = clf_lgb.predict_proba(X_cal_t)
    cal_scores = 1.0 - P_cal[:, b_col]
    q, _, _ = gate_threshold(cal_scores[b_cal_idx], alpha=target_alpha, rule="conformal")

    profile_model_cost(
        dataset_name=dataset_name,
        learner_name="LightGBM",
        model=clf_lgb,
        preprocessor=prep,
        X_test_raw=X_te,
        y_test=y_te,
        q_gate=q if q is not None else 0.5,
        attack_classes=attack_classes,
        out_dir=out_dir / dataset_name,
    )

    # 2. XGBoost
    import xgboost as xgb
    xgb_hp = hparams.get("xgboost", {"n_estimators": 100, "max_depth": 6})
    clf_xgb = xgb.XGBClassifier(**xgb_hp, random_state=2026, n_jobs=4, eval_metric="mlogloss", tree_method="hist")
    clf_xgb.fit(X_tr_t, y_tr_int, sample_weight=sw)
    P_cal_x = clf_xgb.predict_proba(X_cal_t)
    q_x, _, _ = gate_threshold((1.0 - P_cal_x[:, b_col])[b_cal_idx], alpha=target_alpha, rule="conformal")

    profile_model_cost(
        dataset_name=dataset_name,
        learner_name="XGBoost",
        model=clf_xgb,
        preprocessor=prep,
        X_test_raw=X_te,
        y_test=y_te,
        q_gate=q_x if q_x is not None else 0.5,
        attack_classes=attack_classes,
        out_dir=out_dir / dataset_name,
    )

    # 3. Random Forest
    from sklearn.ensemble import RandomForestClassifier
    rf_hp = hparams.get("random_forest", {"n_estimators": 50, "max_depth": 15})
    prep_rf = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=2026).fit(X_tr)
    X_tr_rf = prep_rf.transform_imputed_tree(X_tr)
    X_cal_rf = prep_rf.transform_imputed_tree(X_cal)
    clf_rf = RandomForestClassifier(
        n_estimators=min(rf_hp.get("n_estimators", 50), 50),
        max_depth=rf_hp.get("max_depth", 15),
        min_samples_leaf=rf_hp.get("min_samples_leaf", 2),
        max_features=rf_hp.get("max_features", "sqrt"),
        max_samples=rf_hp.get("max_samples", 0.5),
        random_state=2026,
        n_jobs=4,
    )
    clf_rf.fit(X_tr_rf, y_tr_int, sample_weight=sw)
    P_cal_rf = clf_rf.predict_proba(X_cal_rf)
    q_rf, _, _ = gate_threshold((1.0 - P_cal_rf[:, b_col])[b_cal_idx], alpha=target_alpha, rule="conformal")

    profile_model_cost(
        dataset_name=dataset_name,
        learner_name="RandomForest",
        model=clf_rf,
        preprocessor=prep_rf,
        X_test_raw=X_te,
        y_test=y_te,
        q_gate=q_rf if q_rf is not None else 0.5,
        attack_classes=attack_classes,
        out_dir=out_dir / dataset_name,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference Cost Profiling")
    parser.add_argument("--dataset", type=str, default="botiot", choices=["botiot", "unsw_random", "edge", "ciciot", "all"])
    parser.add_argument("--processed_dir", type=str, default="data/processed")
    parser.add_argument("--hpo_dir", type=str, default="data/hpo")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()

    proc_path = Path(args.processed_dir)
    hpo_path = Path(args.hpo_dir)
    out_path = Path(args.out_dir)

    targets = ["botiot", "unsw_random", "edge", "ciciot"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        run_cost_profiling_for_dataset(
            dataset_name=ds,
            processed_dir=proc_path,
            hpo_dir=hpo_path,
            out_dir=out_path,
        )

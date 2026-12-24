
import json, os, pickle, platform, resource, subprocess, sys, time
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn.functional as F

sys.path.insert(0, "/kaggle/working")

def get_cpu_info():
    try:
        res = subprocess.run(["lscpu"], capture_output=True, text=True)
        for line in res.stdout.splitlines():
            if "Model name" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()

bundle_path = sys.argv[1]
dataset = sys.argv[2]
learner = sys.argv[3]
threads = int(sys.argv[4])

os.environ["OMP_NUM_THREADS"] = str(threads)
os.environ["MKL_NUM_THREADS"] = str(threads)
os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
torch.set_num_threads(threads)

proc = psutil.Process(os.getpid())
rss_baseline_mb = proc.memory_info().rss / (1024 * 1024)

disk_bytes = os.path.getsize(bundle_path)
with open(bundle_path, "rb") as f:
    b = pickle.load(f)

prep = b["prep"]
model = b["model"]
X_single_df = b["X_single_df"]
X_batch_df = b["X_batch_df"]
benign_idx = b["benign_idx"]
q_gate = b["q_gate"]
classes = b["classes"]
model_bytes = b["model_bytes"]
attack_classes = [c for c in classes if c != "Benign"]
attack_indices = [i for i, c in enumerate(classes) if c != "Benign"]

rss_after_load_mb = proc.memory_info().rss / (1024 * 1024)

def preprocess_raw(df):
    if learner == "MLP":
        return prep.transform_mlp(df)
    elif learner == "RandomForest":
        return prep.transform_imputed_tree(df)
    else:
        arr, _ = prep.transform_tree(df)
        return arr

def predict_probs(X_arr):
    if learner == "LightGBM":
        return model.predict_proba(X_arr, num_threads=threads)
    elif learner == "LightGBM-2tier":
        p_att = model.l0_model.predict_proba(X_arr, num_threads=threads)[:, 1]
        p_l1 = model.l1_model.predict_proba(X_arr, num_threads=threads)
        P = np.zeros((len(X_arr), len(classes)), dtype=np.float64)
        P[:, benign_idx] = 1.0 - p_att
        for j, ac in enumerate(model.attack_classes):
            P[:, classes.index(ac)] = p_att * p_l1[:, j]
        return P
    elif learner == "XGBoost":
        model.set_params(n_jobs=threads)
        return model.predict_proba(X_arr)
    elif learner == "RandomForest":
        model.n_jobs = threads
        return model.predict_proba(X_arr)
    elif learner == "MLP":
        with torch.no_grad():
            return F.softmax(model(torch.tensor(X_arr, dtype=torch.float32)), dim=1).numpy()
    raise ValueError(learner)

# Warm-up
X1 = preprocess_raw(X_single_df)
Xb = preprocess_raw(X_batch_df)
for _ in range(50):
    _ = predict_probs(X1)
_ = predict_probs(Xb[:min(512, len(Xb))])

# Single-flow timing: 3 repeated rounds x 200 flows (total 600 flows), E2E + model-only
e2e_lats = []
mod_lats = []
for _ in range(3):
    for _ in range(200):
        t0 = time.perf_counter_ns()
        x1 = preprocess_raw(X_single_df)
        t1 = time.perf_counter_ns()
        p1 = predict_probs(x1)[0]
        if (1.0 - p1[benign_idx]) > q_gate:
            _ = attack_classes[int(np.argmax(p1[attack_indices]))]
        t2 = time.perf_counter_ns()
        mod_lats.append((t2 - t1) / 1000.0)
        e2e_lats.append((t2 - t0) / 1000.0)

# Batch throughput: 10 repetitions of full X_batch_df
n_batch = len(X_batch_df)
tp_mod = []
tp_e2e = []
for _ in range(10):
    t0 = time.perf_counter_ns()
    _ = predict_probs(Xb)
    dt_m = max((time.perf_counter_ns() - t0) / 1e9, 1e-9)
    tp_mod.append(n_batch / dt_m)

    t0 = time.perf_counter_ns()
    xb = preprocess_raw(X_batch_df)
    pb = predict_probs(xb)
    flg = (1.0 - pb[:, benign_idx]) > q_gate
    if np.any(flg):
        _ = np.argmax(pb[flg][:, attack_indices], axis=1)
    dt_e = max((time.perf_counter_ns() - t0) / 1e9, 1e-9)
    tp_e2e.append(n_batch / dt_e)

ru_peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
rss_end_mb = proc.memory_info().rss / (1024 * 1024)

out = {
    "dataset": dataset,
    "learner": learner,
    "threads": threads,
    "cpu_model": get_cpu_info(),
    "n_batch": int(n_batch),
    "model_disk_bytes": int(model_bytes),
    "bundle_disk_bytes": int(disk_bytes),
    "rss_baseline_mb": round(rss_baseline_mb, 2),
    "rss_after_load_mb": round(rss_after_load_mb, 2),
    "loaded_model_rss_delta_mb": round(max(0.0, rss_after_load_mb - rss_baseline_mb), 2),
    "process_peak_rss_mb": round(ru_peak_mb, 2),
    "rss_end_mb": round(rss_end_mb, 2),
    "single_mod_median_us": round(float(np.median(mod_lats)), 2),
    "single_mod_p99_us": round(float(np.percentile(mod_lats, 99)), 2),
    "single_e2e_median_us": round(float(np.median(e2e_lats)), 2),
    "single_e2e_iqr_us": round(float(np.percentile(e2e_lats, 75) - np.percentile(e2e_lats, 25)), 2),
    "single_e2e_p99_us": round(float(np.percentile(e2e_lats, 99)), 2),
    "batch_mod_median_fps": round(float(np.median(tp_mod)), 1),
    "batch_mod_ci_lo_fps": round(float(np.percentile(tp_mod, 2.5)), 1),
    "batch_mod_ci_hi_fps": round(float(np.percentile(tp_mod, 97.5)), 1),
    "batch_e2e_median_fps": round(float(np.median(tp_e2e)), 1),
    "batch_e2e_ci_lo_fps": round(float(np.percentile(tp_e2e, 2.5)), 1),
    "batch_e2e_ci_hi_fps": round(float(np.percentile(tp_e2e, 97.5)), 1),
}
print("JSON_RESULT:" + json.dumps(out), flush=True)

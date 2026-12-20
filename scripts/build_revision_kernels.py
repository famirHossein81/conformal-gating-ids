"""Build the 8 revision Kaggle notebooks and kernel-metadata.json files.

Covers all experimental requests from the isolated peer review:
  1. rev-cost-cpu           (R10, R16): Unified single-host Kaggle CPU profiling + n_jobs=1 + preprocessor cost
  2. rev-ablation-all       (R4, R12, R14): A0+A1 Table 5 across 5 benchmarks, 3tier_soft_family, Verkerken 2023 AE
  3. rev-drift-mondrian     (R17, R18): Chronological recalibration, post-recal F1, OOD rejection, Mondrian FPR
  4. rev-edge-beta          (R7): Non-saturating Edge-IIoTset beta=0.9999 across learners & topologies
  5. rev-ciciot-capacity-hpo(R9, S5): Missing cic_iat fold 7 + CICIoT stage-specific HPO & matched L0 capacity
  6. rev-unsw-official-clean(R11): Strictly train-only HPO on UNSW-official (175,341 rows) + full re-run
  7. rev-mlp-loss           (R13): Training-time Logit Adjustment & Focal Loss MLP across 5 benchmarks (GPU)
  8. rev-hygiene-supp       (S8): Bot-IoT collision-purged check + UNSW no-TTL across 2tier/XGB/RF
"""

import ast
import json
from pathlib import Path

OWNER = "amirhosseinthefathi"
KERNELS_DIR = Path("kaggle_deploy/kernels")

PREP_ALL = [
    f"{OWNER}/prep-botiot",
    f"{OWNER}/prep-unsw",
    f"{OWNER}/prep-edge",
    f"{OWNER}/prep-ciciot",
]
HPO_ALL = [
    f"{OWNER}/hpo-botiot",
    f"{OWNER}/hpo-unsw-random",
    f"{OWNER}/hpo-edge",
    f"{OWNER}/hpo-ciciot",
]

CELL1_SETUP = r'''import sys, os, subprocess, json, platform, shutil, time
from pathlib import Path

os.makedirs("/kaggle/working", exist_ok=True)
src_target = "/kaggle/working/src"
os.makedirs(src_target, exist_ok=True)

if os.path.exists("/kaggle/input"):
    print("Top-level /kaggle/input:", sorted(os.listdir("/kaggle/input")), flush=True)

found_src = None
for search_root in ["/kaggle/input", "."]:
    if os.path.exists(search_root):
        for root, dirs, files in os.walk(search_root):
            if "common.py" in files and "site-packages" not in root:
                found_src = root
                break
    if found_src:
        break

assert found_src is not None, "Could not locate nids-src common.py under /kaggle/input"
print(f"Found source in: {found_src}", flush=True)
for f in os.listdir(found_src):
    sf = os.path.join(found_src, f)
    df = os.path.join(src_target, f)
    if os.path.isfile(sf) and os.path.abspath(sf) != os.path.abspath(df):
        shutil.copy2(sf, df)
open(os.path.join(src_target, "__init__.py"), "a").close()

for p in ["/kaggle/working", "."]:
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["PYTHONPATH"] = f"/kaggle/working:{os.environ.get('PYTHONPATH', '')}"
os.environ["PYTHONUNBUFFERED"] = "1"

lscpu_out = ""
try:
    lscpu_out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
except Exception as e:
    lscpu_out = str(e)
with open("/kaggle/working/env.txt", "w", encoding="utf-8") as f:
    f.write(subprocess.run(["pip", "freeze"], capture_output=True, text=True).stdout)
    f.write("\n\n=== LSCPU ===\n" + lscpu_out + "\n\n" + platform.platform() + "\n")

def find_dir(keyword: str, must_have: str) -> Path:
    cands = []
    for root, dirs, files in os.walk("/kaggle/input"):
        if must_have in files:
            cands.append(Path(root))
    kw_norm = keyword.lower().replace("-", "_")
    for c in cands:
        if kw_norm in str(c).lower().replace("-", "_"):
            return c
    if len(cands) == 1:
        return cands[0]
    raise FileNotFoundError(f"Could not find {must_have} matching '{keyword}' in {cands}")

print("Setup complete. CPU:", platform.processor(), platform.machine(), flush=True)
'''


# ---------------------------------------------------------------------------
# Kernel 1: rev-cost-cpu (R10 + R16)
# ---------------------------------------------------------------------------
K1_CELL2 = r'''import os, pickle, time, tracemalloc, json, psutil
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
import torch
import torch.nn.functional as F

from src.common import class_weight_map, sample_weights, gate_threshold
from src.models import TabularPreprocessor, PyTorchMLP, TwoTierCascade, ThreeTierCascade, train_mlp_model

torch.set_num_threads(1)

def get_cpu_name() -> str:
    try:
        import subprocess
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if "Model name" in line:
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    import platform
    return platform.processor() or platform.machine()

CPU_HOST = get_cpu_name()
print(f"[rev-cost-cpu] Pinned Kaggle CPU Host: {CPU_HOST}", flush=True)

DATASETS = [
    ("botiot", "botiot", "botiot", 0.02, False),
    ("unsw_random", "unsw_random", "unsw_random", 0.01, False),
    ("edge", "edge", "edge", 0.01, True),
    ("ciciot", "ciciot", "ciciot", 0.01, False),
]

rows = []

def bench_inference(dataset_name, learner_label, predict_single_1t, predict_batch_1t, predict_batch_4t,
                    model_bytes, X_te_raw, prep_mode, prep, y_te, n_single=2000, n_warmup=200):
    lat_m, lat_p = [], []
    # Measure single-flow inference (1T)
    for i in range(n_warmup):
        _ = predict_single_1t(i)
    for i in range(n_warmup, n_warmup + n_single):
        t0 = time.perf_counter()
        p = predict_single_1t(i)
        t1 = time.perf_counter()
        s = 1.0 - float(p[0])
        if s > 0.5:
            _ = int(np.argmax(p[1:]))
        t2 = time.perf_counter()
        lat_m.append((t1 - t0) * 1e6)
        lat_p.append((t2 - t0) * 1e6)

    tp_1t, tp_4t = [], []
    for _ in range(20):
        t0 = time.perf_counter()
        _ = predict_batch_1t()
        dt = time.perf_counter() - t0
        tp_1t.append(10_000 / max(dt, 1e-7))

        t0 = time.perf_counter()
        _ = predict_batch_4t()
        dt = time.perf_counter() - t0
        tp_4t.append(10_000 / max(dt, 1e-7))

    tracemalloc.start()
    proc = psutil.Process(os.getpid())
    r0 = proc.memory_info().rss
    _ = predict_batch_4t()
    r1 = proc.memory_info().rss
    _, peak_tm = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = float(max(r1 - r0, peak_tm) / (1024 * 1024))

    metrics = {
        "single_flow_model_latency_median_us": float(np.median(lat_m)),
        "single_flow_model_latency_p99_us": float(np.percentile(lat_m, 99)),
        "single_flow_pipeline_latency_median_us": float(np.median(lat_p)),
        "single_flow_pipeline_latency_p99_us": float(np.percentile(lat_p, 99)),
        "batch_throughput_1thread_flows_sec": float(np.median(tp_1t)),
        "batch_throughput_4thread_flows_sec": float(np.median(tp_4t)),
        "model_size_bytes": float(model_bytes),
        "peak_memory_mb": peak_mb,
    }
    for k, v in metrics.items():
        rows.append({"dataset": dataset_name, "learner": learner_label, "machine": CPU_HOST, "metric": k, "value": v})
    print(f"  [{dataset_name} | {learner_label}] med={metrics['single_flow_pipeline_latency_median_us']:.1f}us, "
          f"p99={metrics['single_flow_pipeline_latency_p99_us']:.1f}us, "
          f"1T={metrics['batch_throughput_1thread_flows_sec']:,.0f}/s, "
          f"4T={metrics['batch_throughput_4thread_flows_sec']:,.0f}/s, "
          f"size={model_bytes/1024:.1f}KB", flush=True)

for idx_ds, (ds, kw_p, kw_h, alpha, is_edge) in enumerate(DATASETS, 1):
    print(f"\n=== [{idx_ds}/4] Profiling {ds} on {CPU_HOST} ===", flush=True)
    p_dir = find_dir(kw_p, "splits.npz")
    h_dir = find_dir(kw_h, "hpo_best.json")
    rep = json.loads((p_dir / "dataset_report.json").read_text())
    hp = json.loads((h_dir / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    splits = np.load(p_dir / "splits.npz")
    X_all = pd.read_parquet(p_dir / "X.parquet")
    y_all = np.load(p_dir / "y.npy", allow_pickle=True)
    family_map = rep.get("family_map", {})

    tr_idx, cal_idx, te_idx = splits["run0_train"], splits["run0_cal"], splits["run0_test"]
    X_tr, y_tr = X_all.iloc[tr_idx].reset_index(drop=True), y_all[tr_idx]
    X_cal, y_cal = X_all.iloc[cal_idx].reset_index(drop=True), y_all[cal_idx]
    X_te, y_te = X_all.iloc[te_idx].reset_index(drop=True), y_all[te_idx]

    classes = sorted(list(np.unique(y_tr)))
    c2i = {c: i for i, c in enumerate(classes)}
    y_tr_int = np.array([c2i[c] for c in y_tr], dtype=int)
    cat_cols = [c for c in X_tr.columns if not pd.api.types.is_numeric_dtype(X_tr[c])]
    num_cols = [c for c in X_tr.columns if pd.api.types.is_numeric_dtype(X_tr[c])]

    prep_tree = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=2026).fit(X_tr)
    X_tr_t, fnames = prep_tree.transform_tree(X_tr)
    X_te_t, _ = prep_tree.transform_tree(X_te)
    X_tr_rf = prep_tree.transform_imputed_tree(X_tr)
    X_te_rf = prep_tree.transform_imputed_tree(X_te)
    prep_mlp = TabularPreprocessor(cat_cols, num_cols, for_mlp=True, seed=2026).fit(X_tr)
    X_tr_m = prep_mlp.transform_mlp(X_tr)
    X_te_m = prep_mlp.transform_mlp(X_te)
    cat_idx = [fnames.index(c) for c in cat_cols if c in fnames]

    # Measure upstream TabularPreprocessor transform cost (R16)
    pre_lat_single = []
    for i in range(200):
        _ = prep_tree.transform_tree(X_te.iloc[i:i+1])
    for i in range(200, 700):
        t0 = time.perf_counter()
        _ = prep_tree.transform_tree(X_te.iloc[i:i+1])
        pre_lat_single.append((time.perf_counter() - t0) * 1e6)
    X_10k_raw = X_te.iloc[:10_000]
    pre_tp = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = prep_tree.transform_tree(X_10k_raw)
        pre_tp.append(10_000 / max(time.perf_counter() - t0, 1e-7))
    rows.append({"dataset": ds, "learner": "TabularPreprocessor_Tree", "machine": CPU_HOST, "metric": "single_flow_model_latency_median_us", "value": float(np.median(pre_lat_single))})
    rows.append({"dataset": ds, "learner": "TabularPreprocessor_Tree", "machine": CPU_HOST, "metric": "single_flow_model_latency_p99_us", "value": float(np.percentile(pre_lat_single, 99))})
    rows.append({"dataset": ds, "learner": "TabularPreprocessor_Tree", "machine": CPU_HOST, "metric": "batch_throughput_1thread_flows_sec", "value": float(np.median(pre_tp))})
    print(f"  [{ds} | TabularPreprocessor_Tree] single med={np.median(pre_lat_single):.1f}us, batch={np.median(pre_tp):,.0f}/s", flush=True)

    beta_val = hp.get("cb", {}).get("beta", 0.999)
    sw = sample_weights(y_tr, class_weight_map(y_tr, scheme="cb", beta=beta_val))
    X_batch_t = X_te_t[:10_000]
    X_batch_rf = X_te_rf[:10_000]
    X_batch_m = X_te_m[:10_000]

    # 1. LightGBM (flat) with true num_threads=1 and num_threads=4
    lgb_hp = dict(hp.get("lgbm", {"n_estimators": 100, "num_leaves": 31}))
    if is_edge:
        lgb_hp["max_delta_step"] = 2.0
    clf_lgb_1t = lgb.LGBMClassifier(
        n_estimators=lgb_hp.get("n_estimators", 150), num_leaves=lgb_hp.get("num_leaves", 63),
        max_depth=lgb_hp.get("max_depth", -1), learning_rate=lgb_hp.get("learning_rate", 0.05),
        min_child_samples=lgb_hp.get("min_child_samples", 20), subsample=lgb_hp.get("bagging_fraction", 0.8),
        subsample_freq=1 if lgb_hp.get("bagging_fraction", 1.0) < 1.0 else 0,
        colsample_bytree=lgb_hp.get("feature_fraction", 0.8), reg_lambda=lgb_hp.get("lambda_l2", 1.0),
        max_delta_step=lgb_hp.get("max_delta_step", 0.0), random_state=2026, deterministic=True,
        force_col_wise=True, n_jobs=1, verbose=-1
    ).fit(X_tr_t, y_tr_int, sample_weight=sw, categorical_feature=cat_idx if cat_idx else "auto")
    tmp_f = Path("/kaggle/working/tmp_lgb.txt")
    clf_lgb_1t.booster_.save_model(str(tmp_f))
    lgb_bytes = tmp_f.stat().st_size
    tmp_f.unlink()
    bench_inference(
        ds, "LightGBM",
        lambda i: clf_lgb_1t.predict_proba(X_te_t[i:i+1], num_threads=1)[0],
        lambda: clf_lgb_1t.predict_proba(X_batch_t, num_threads=1),
        lambda: clf_lgb_1t.predict_proba(X_batch_t, num_threads=4),
        lgb_bytes, X_te, "tree", prep_tree, y_te, n_single=2000
    )

    # 2. XGBoost (TWO models: n_jobs=1 constructed & n_jobs=4 constructed so 1T never uses 4 threads)
    xgb_hp = dict(hp.get("xgboost", {"n_estimators": 100, "max_depth": 6}))
    clf_xgb_1t = xgb.XGBClassifier(**xgb_hp, random_state=2026, n_jobs=1, eval_metric="mlogloss", tree_method="hist")
    clf_xgb_1t.fit(X_tr_t, y_tr_int, sample_weight=sw)
    clf_xgb_4t = xgb.XGBClassifier(**xgb_hp, random_state=2026, n_jobs=4, eval_metric="mlogloss", tree_method="hist")
    clf_xgb_4t.fit(X_tr_t, y_tr_int, sample_weight=sw)
    xgb_bytes = len(pickle.dumps(clf_xgb_1t))
    bench_inference(
        ds, "XGBoost",
        lambda i: clf_xgb_1t.predict_proba(X_te_t[i:i+1])[0],
        lambda: clf_xgb_1t.predict_proba(X_batch_t),
        lambda: clf_xgb_4t.predict_proba(X_batch_t),
        xgb_bytes, X_te, "tree", prep_tree, y_te, n_single=2000
    )

    # 3. RandomForest (exact FULL HPO n_estimators matching Table 2! AND n_jobs=1 at construction for 1T!)
    rf_hp = dict(hp.get("random_forest", {"n_estimators": 300}))
    rf_params = dict(
        n_estimators=rf_hp.get("n_estimators", 300),
        max_depth=rf_hp.get("max_depth", None),
        min_samples_leaf=rf_hp.get("min_samples_leaf", 1),
        max_features=rf_hp.get("max_features", "sqrt"),
        max_samples=rf_hp.get("max_samples", 0.5),
        random_state=2026,
    )
    clf_rf_1t = RandomForestClassifier(**rf_params, n_jobs=1).fit(X_tr_rf, y_tr_int, sample_weight=sw)
    clf_rf_4t = RandomForestClassifier(**rf_params, n_jobs=4).fit(X_tr_rf, y_tr_int, sample_weight=sw)
    rf_bytes = len(pickle.dumps(clf_rf_1t))
    # RF predict_proba per row with 300 trees at n_jobs=1 takes ~15-30ms -> 500 flows (~10s) is accurate without 60s wait
    bench_inference(
        ds, "RandomForest",
        lambda i: clf_rf_1t.predict_proba(X_te_rf[i:i+1])[0],
        lambda: clf_rf_1t.predict_proba(X_batch_rf),
        lambda: clf_rf_4t.predict_proba(X_batch_rf),
        rf_bytes, X_te, "rf", prep_tree, y_te, n_single=500, n_warmup=50
    )

    # 4. MLP (CPU single-thread and 4-thread on exact same Xeon CPU!)
    groups_tr = np.load(p_dir / "groups.npy")[tr_idx]
    w_map_cb = class_weight_map(y_tr, scheme="cb", beta=beta_val)
    mlp_hp = hp.get("mlp", {"lr": 1e-3, "dropout": 0.1})
    torch.set_num_threads(4)
    clf_mlp, _ = train_mlp_model(
        X_tr_m, y_tr, groups_tr, w_map_cb, classes,
        lr=mlp_hp.get("lr", 1e-3), dropout=mlp_hp.get("dropout", 0.1),
        seed=2026, device="cpu"
    )
    mlp_bytes = len(pickle.dumps(clf_mlp))
    def mlp_s1(i):
        torch.set_num_threads(1)
        with torch.no_grad():
            return F.softmax(clf_mlp(torch.tensor(X_te_m[i:i+1], dtype=torch.float32)), dim=1).numpy()[0]
    def mlp_b1():
        torch.set_num_threads(1)
        with torch.no_grad():
            return F.softmax(clf_mlp(torch.tensor(X_batch_m, dtype=torch.float32)), dim=1).numpy()
    def mlp_b4():
        torch.set_num_threads(4)
        with torch.no_grad():
            return F.softmax(clf_mlp(torch.tensor(X_batch_m, dtype=torch.float32)), dim=1).numpy()
    bench_inference(ds, "MLP", mlp_s1, mlp_b1, mlp_b4, mlp_bytes, X_te, "mlp", prep_mlp, y_te, n_single=2000)

    # 5. Cascade-2Tier (L0 + conditionally routed L1) on same CPU for Sec 5 M/G/1 exact reconciliation
    c2_hp = dict(lgb_hp)
    c2 = TwoTierCascade(c2_hp, cat_idx, seed=2026).fit(X_tr_t, y_tr, "cb", beta=beta_val)
    c2.l0_model.set_params(n_jobs=1)
    c2.l1_model.set_params(n_jobs=1)
    cal_s_c2 = 1.0 - c2.predict_l0_benign_prob(X_cal.pipe(lambda d: prep_tree.transform_tree(d)[0]))
    q_c2, _, _ = gate_threshold(cal_s_c2[y_cal == "Benign"], alpha, "conformal")
    def c2_s1(i):
        row = X_te_t[i:i+1]
        pb = float(c2.l0_model.predict_proba(row, num_threads=1)[0, 0])
        if (1.0 - pb) > (q_c2 or 0.5):
            pa = c2.l1_model.predict_proba(row, num_threads=1)[0]
            return np.concatenate([[pb], pa])
        return np.array([pb, 0.0])
    def c2_b1():
        p0 = c2.l0_model.predict_proba(X_batch_t, num_threads=1)[:, 0]
        msk = (1.0 - p0) > (q_c2 or 0.5)
        if np.any(msk):
            _ = c2.l1_model.predict_proba(X_batch_t[msk], num_threads=1)
        return p0
    def c2_b4():
        p0 = c2.l0_model.predict_proba(X_batch_t, num_threads=4)[:, 0]
        msk = (1.0 - p0) > (q_c2 or 0.5)
        if np.any(msk):
            _ = c2.l1_model.predict_proba(X_batch_t[msk], num_threads=4)
        return p0
    c2_bytes = len(pickle.dumps(c2))
    bench_inference(ds, "2tier-LightGBM", c2_s1, c2_b1, c2_b4, c2_bytes, X_te, "tree", prep_tree, y_te, n_single=2000)

    pd.DataFrame(rows).to_csv("/kaggle/working/rev_cost_unified.csv", index=False)

print("[rev-cost-cpu] COMPLETE!", flush=True)
'''


# ---------------------------------------------------------------------------
# Kernel 2: rev-ablation-all (R4 + R12 + R14)
# ---------------------------------------------------------------------------
K2_CELL2 = r'''import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

from src.common import class_weight_map, sample_weights, gate_threshold, assign_attack_type, compute_tau_map, compute_metrics
from src.models import TabularPreprocessor, train_lgbm, TwoTierCascade, ThreeTierCascade

class BenignAutoencoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, d))
    def forward(self, x):
        return self.dec(self.enc(x))

def fit_verkerken_stage0_ae(X_benign: np.ndarray, seed: int = 10000, max_rows: int = 50000):
    rng = np.random.default_rng(seed)
    if len(X_benign) > max_rows:
        idx = rng.choice(len(X_benign), size=max_rows, replace=False)
        X_fit = X_benign[idx]
    else:
        X_fit = X_benign
    scaler = StandardScaler().fit(np.nan_to_num(X_fit, nan=0.0, posinf=0.0, neginf=0.0))
    Xs = np.clip(scaler.transform(np.nan_to_num(X_fit, nan=0.0, posinf=0.0, neginf=0.0)), -10.0, 10.0).astype(np.float32)
    torch.manual_seed(seed)
    ae = BenignAutoencoder(Xs.shape[1])
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    ds = TensorDataset(torch.tensor(Xs))
    dl = DataLoader(ds, batch_size=1024, shuffle=True)
    ae.train()
    for _ in range(12):
        for (bx,) in dl:
            opt.zero_grad()
            rec = ae(bx)
            loss = torch.mean((rec - bx) ** 2)
            loss.backward()
            opt.step()
    ae.eval()
    return scaler, ae

def score_ae(scaler, ae, X: np.ndarray) -> np.ndarray:
    Xs = np.clip(scaler.transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)), -10.0, 10.0).astype(np.float32)
    with torch.no_grad():
        tx = torch.tensor(Xs)
        rec = ae(tx)
        mse = torch.mean((rec - tx) ** 2, dim=1).numpy()
    return mse

class RevTwoTierCascade:
    def __init__(self, lgbm_params: dict, cat_indices: list, seed: int = 10000):
        self.params = dict(lgbm_params)
        self.cat_indices = list(cat_indices)
        self.seed = seed
        self.l0_model = None
        self.l1_model = None
        self.attack_classes = []

    def _bp(self, seed):
        return {
            "n_estimators": self.params.get("n_estimators", 150),
            "num_leaves": self.params.get("num_leaves", 63),
            "max_depth": self.params.get("max_depth", -1),
            "learning_rate": self.params.get("learning_rate", 0.05),
            "min_child_samples": self.params.get("min_child_samples", 20),
            "subsample": self.params.get("bagging_fraction", 0.8),
            "subsample_freq": 1 if self.params.get("bagging_fraction", 1.0) < 1.0 else 0,
            "colsample_bytree": self.params.get("feature_fraction", 0.8),
            "reg_lambda": self.params.get("lambda_l2", 1.0),
            "max_delta_step": self.params.get("max_delta_step", 0.0),
            "random_state": seed, "deterministic": True, "force_col_wise": True, "n_jobs": 4, "verbose": -1,
        }

    def fit(self, X_train, y_train, weight_scheme, beta=None, s=1.0, preserve_l0_subclass_weights=False):
        is_att = (y_train != "Benign").astype(np.int32)
        if preserve_l0_subclass_weights:
            w0 = class_weight_map(y_train, scheme=weight_scheme, beta=beta, s=s)
            sw0 = sample_weights(y_train, w0)
        else:
            yb = np.where(is_att == 1, "Attack", "Benign")
            w0 = class_weight_map(yb, scheme=weight_scheme, beta=beta, s=s)
            sw0 = sample_weights(yb, w0)
        self.l0_model = lgb.LGBMClassifier(**self._bp(self.seed)).fit(
            X_train, is_att, sample_weight=sw0, categorical_feature=self.cat_indices or "auto"
        )
        m = is_att == 1
        Xa, ya = X_train[m], y_train[m]
        self.attack_classes = sorted(list(np.unique(ya)))
        amap = {c: i for i, c in enumerate(self.attack_classes)}
        ya_i = np.array([amap[c] for c in ya], dtype=np.int32)
        sw1 = sample_weights(ya, class_weight_map(ya, scheme=weight_scheme, beta=beta, s=s))
        self.l1_model = lgb.LGBMClassifier(**self._bp(self.seed + 1)).fit(
            Xa, ya_i, sample_weight=sw1, categorical_feature=self.cat_indices or "auto"
        )
        return self

    def predict_l0_benign_prob(self, X):
        return self.l0_model.predict_proba(X)[:, 0]

    def predict_l1_attack_proba(self, X):
        return self.l1_model.predict_proba(X)

def predict_3tier_soft_family(c3: ThreeTierCascade, X_sub: np.ndarray, all_attack_classes: list) -> np.ndarray:
    """R14: True soft mixture across Level-1 families: P(c|x) = sum_f P_L1(f|x) * P_L2_f(c|x)."""
    N = len(X_sub)
    if N == 0:
        return np.empty((0, len(all_attack_classes)), dtype=np.float64)
    fam_proba = c3.l1_family_model.predict_proba(X_sub)
    out = np.zeros((N, len(all_attack_classes)), dtype=np.float64)
    c2i = {c: i for i, c in enumerate(all_attack_classes)}
    for f_idx, fam in enumerate(c3.families):
        pf = fam_proba[:, f_idx]
        cls_f = c3.family_classes[fam]
        if len(cls_f) == 1:
            out[:, c2i[cls_f[0]]] += pf
        else:
            sub_p = c3.l2_models[fam].predict_proba(X_sub)
            for j, cname in enumerate(cls_f):
                out[:, c2i[cname]] += pf * sub_p[:, j]
    return out

DATASETS = [
    ("botiot", "botiot", "botiot", 0.02, False, True),
    ("unsw_random", "unsw_random", "unsw_random", 0.01, False, False),
    ("unsw_official", "unsw_official", "unsw_random", 0.01, False, False),
    ("edge", "edge", "edge", 0.01, True, True),
    ("ciciot", "ciciot", "ciciot", 0.01, False, True),
]

rows = []

for ds_idx, (ds_name, kw_p, kw_h, target_alpha, is_edge, has_fam) in enumerate(DATASETS, 1):
    print(f"\n=== [{ds_idx}/5] Running {ds_name} (alpha={target_alpha}) ===", flush=True)
    p_dir = find_dir(kw_p, "splits.npz")
    h_dir = find_dir(kw_h, "hpo_best.json")
    rep = json.loads((p_dir / "dataset_report.json").read_text())
    hp = json.loads((h_dir / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    lgb_hp = dict(hp.get("lgbm", {}))
    if is_edge:
        lgb_hp["max_delta_step"] = 2.0
    beta_val = hp.get("cb", {}).get("beta", 0.999)
    rare_classes = rep["rare_classes"]
    family_map = rep.get("family_map", {})
    splits = np.load(p_dir / "splits.npz")

    if ds_name == "unsw_official":
        X_tr_full = pd.read_parquet(p_dir / "X_train.parquet")
        X_te_full = pd.read_parquet(p_dir / "X_test.parquet")
        y_tr_full = np.load(p_dir / "y_train.npy", allow_pickle=True)
        y_te_full = np.load(p_dir / "y_test.npy", allow_pickle=True)
        X_all = pd.concat([X_tr_full, X_te_full], ignore_index=True)
        y_all = np.concatenate([y_tr_full, y_te_full])
        off_offset = len(X_tr_full)
    else:
        X_all = pd.read_parquet(p_dir / "X.parquet")
        y_all = np.load(p_dir / "y.npy", allow_pickle=True)
        off_offset = 0

    classes = sorted(list(np.unique(y_all)))
    attack_classes = [c for c in classes if c != "Benign"]
    b_idx = classes.index("Benign")
    att_col_idx = [classes.index(c) for c in attack_classes]
    cat_cols = [c for c in X_all.columns if not pd.api.types.is_numeric_dtype(X_all[c])]
    num_cols = [c for c in X_all.columns if pd.api.types.is_numeric_dtype(X_all[c])]

    for rid in range(10):
        t0 = time.time()
        tr_idx = splits[f"run{rid}_train"]
        cal_idx = splits[f"run{rid}_cal"]
        te_idx = (off_offset + splits[f"run{rid}_test"]) if ds_name == "unsw_official" else splits[f"run{rid}_test"]

        X_tr, y_tr = X_all.iloc[tr_idx].reset_index(drop=True), y_all[tr_idx]
        X_cal, y_cal = X_all.iloc[cal_idx].reset_index(drop=True), y_all[cal_idx]
        X_te, y_te = X_all.iloc[te_idx].reset_index(drop=True), y_all[te_idx]
        rare_mask = np.isin(y_te, rare_classes)

        prep = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=10000+rid).fit(X_tr)
        X_tr_t, fnames = prep.transform_tree(X_tr)
        X_cal_t, _ = prep.transform_tree(X_cal)
        X_te_t, _ = prep.transform_tree(X_te)
        # Imputed numeric version for Autoencoder
        X_tr_ae = prep.transform_imputed_tree(X_tr)
        X_cal_ae = prep.transform_imputed_tree(X_cal)
        X_te_ae = prep.transform_imputed_tree(X_te)
        cat_idx = [fnames.index(c) for c in cat_cols if c in fnames]

        sw = sample_weights(y_tr, class_weight_map(y_tr, "cb", beta=beta_val))

        def log_res(topo, assign_mode, y_pred, flagged_mask):
            met, _ = compute_metrics(y_te, y_pred, classes, rare_classes)
            lost_l0 = float(np.mean(~flagged_mask[rare_mask])) * 100.0 if np.any(rare_mask) else 0.0
            rows.append({
                "dataset": ds_name, "alpha": target_alpha, "run_id": rid, "assign": assign_mode, "topology": topo,
                "rare_macro_f1": met["rare_macro_f1"], "rare_recall": met["rare_macro_recall"],
                "rare_precision": met["rare_macro_precision"], "macro_f1_all": met["macro_f1_all"],
                "benign_fpr": met["benign_fpr"], "rare_lost_l0_pct": lost_l0,
            })

        # 1. Flat (both A0 and A1)
        m_flat, _ = train_lgbm(X_tr_t, y_tr, classes, sw, cat_idx, lgb_hp, seed=10000+rid)
        P_cal_f = m_flat.predict_proba(X_cal_t)
        P_te_f = m_flat.predict_proba(X_te_t)
        tau_f = compute_tau_map(P_cal_f, y_cal, classes, rare_classes)
        q_f, _, feas_f = gate_threshold(1.0 - P_cal_f[y_cal == "Benign", b_idx], target_alpha, "conformal")
        if feas_f and q_f is not None:
            flagged_f = (1.0 - P_te_f[:, b_idx]) > q_f
            for asgn in ("A0", "A1"):
                pred = np.full(len(y_te), "Benign", dtype=object)
                if np.any(flagged_f):
                    pred[flagged_f] = assign_attack_type(P_te_f[flagged_f][:, att_col_idx], attack_classes, asgn, tau_map=tau_f)
                log_res("flat", asgn, pred, flagged_f)

        # 2. 2tier_bin_l0 & 2tier_subw_l0 (both A0 and A1)
        c2_ref = None
        for topo_label, pres_subw in [("2tier_bin_l0", False), ("2tier_subw_l0", True)]:
            c2 = RevTwoTierCascade(lgb_hp, cat_idx, seed=10000+rid).fit(X_tr_t, y_tr, "cb", beta=beta_val, preserve_l0_subclass_weights=pres_subw)
            if topo_label == "2tier_bin_l0":
                c2_ref = c2
            s_cal_c = 1.0 - c2.predict_l0_benign_prob(X_cal_t)
            q_c, _, feas_c = gate_threshold(s_cal_c[y_cal == "Benign"], target_alpha, "conformal")
            s_te_c = 1.0 - c2.predict_l0_benign_prob(X_te_t)
            P_cal_att = c2.predict_l1_attack_proba(X_cal_t)
            full_P_cal = np.zeros((len(y_cal), len(classes)), dtype=np.float32)
            full_P_cal[:, b_idx] = 1.0 - s_cal_c
            for ic, ac in enumerate(c2.attack_classes):
                full_P_cal[:, classes.index(ac)] = s_cal_c * P_cal_att[:, ic]
            tau_c = compute_tau_map(full_P_cal, y_cal, classes, rare_classes)
            if feas_c and q_c is not None:
                flagged_c = s_te_c > q_c
                P_te_att = c2.predict_l1_attack_proba(X_te_t[flagged_c]) if np.any(flagged_c) else np.empty((0, len(c2.attack_classes)))
                for asgn in ("A0", "A1"):
                    pred = np.full(len(y_te), "Benign", dtype=object)
                    if np.any(flagged_c):
                        pred[flagged_c] = assign_attack_type(P_te_att, c2.attack_classes, asgn, tau_map=tau_c)
                    log_res(topo_label, asgn, pred, flagged_c)

        # 3. hce_boost (margin threshold baseline: p_benign >= 1 - alpha; A0 & A1) + Verkerken 2023 Unsupervised Stage-0 AE (R12)
        p_te_b_c2 = c2_ref.predict_l0_benign_prob(X_te_t)
        flagged_hce = p_te_b_c2 < (1.0 - target_alpha)
        P_te_hce_att = c2_ref.predict_l1_attack_proba(X_te_t[flagged_hce]) if np.any(flagged_hce) else np.empty((0, len(c2_ref.attack_classes)))
        pred_hce = np.full(len(y_te), "Benign", dtype=object)
        if np.any(flagged_hce):
            pred_hce[flagged_hce] = assign_attack_type(P_te_hce_att, c2_ref.attack_classes, "A0")
        log_res("hce_boost", "A0", pred_hce, flagged_hce)

        scaler_ae, ae_model = fit_verkerken_stage0_ae(X_tr_ae[y_tr == "Benign"], seed=10000+rid)
        s_cal_ae = score_ae(scaler_ae, ae_model, X_cal_ae[y_cal == "Benign"])
        s_te_ae = score_ae(scaler_ae, ae_model, X_te_ae)
        q_ae, _, feas_ae = gate_threshold(s_cal_ae, target_alpha, "conformal")
        if feas_ae and q_ae is not None:
            flagged_ae = s_te_ae > q_ae
            pred_ae = np.full(len(y_te), "Benign", dtype=object)
            if np.any(flagged_ae):
                P_att_ae = c2_ref.predict_l1_attack_proba(X_te_t[flagged_ae])
                pred_ae[flagged_ae] = assign_attack_type(P_att_ae, c2_ref.attack_classes, "A0")
            log_res("verkerken_ae_stage0", "A0", pred_ae, flagged_ae)

        # 4. 3tier_hard vs 3tier_soft_family (R14: genuine soft routing across Level-1 family boundaries!)
        if has_fam and family_map:
            c3 = ThreeTierCascade(family_map, lgb_hp, cat_idx, seed=10000+rid).fit(X_tr_t, y_tr, "cb", beta=beta_val)
            s_cal_3 = 1.0 - c3.predict_l0_benign_prob(X_cal_t)
            q_3, _, feas_3 = gate_threshold(s_cal_3[y_cal == "Benign"], target_alpha, "conformal")
            s_te_3 = 1.0 - c3.predict_l0_benign_prob(X_te_t)
            if feas_3 and q_3 is not None:
                flagged_3 = s_te_3 > q_3
                pred_3h = np.full(len(y_te), "Benign", dtype=object)
                if np.any(flagged_3):
                    _, pred_cls_3 = c3.predict_attack_flow(X_te_t[flagged_3])
                    pred_3h[flagged_3] = pred_cls_3
                log_res("3tier_hard", "A0", pred_3h, flagged_3)

                pred_3s = np.full(len(y_te), "Benign", dtype=object)
                P_att_3s = predict_3tier_soft_family(c3, X_te_t[flagged_3], attack_classes) if np.any(flagged_3) else np.empty((0, len(attack_classes)))
                if np.any(flagged_3):
                    pred_3s[flagged_3] = assign_attack_type(P_att_3s, attack_classes, "A0")
                log_res("3tier_soft_family", "A0", pred_3s, flagged_3)

                P_cal_3s = predict_3tier_soft_family(c3, X_cal_t, attack_classes)
                full_P_cal_3s = np.zeros((len(y_cal), len(classes)), dtype=np.float32)
                full_P_cal_3s[:, b_idx] = 1.0 - s_cal_3
                for i_ac, ac in enumerate(attack_classes):
                    full_P_cal_3s[:, classes.index(ac)] = s_cal_3 * P_cal_3s[:, i_ac]
                tau_3s = compute_tau_map(full_P_cal_3s, y_cal, classes, rare_classes)
                pred_3s_a1 = np.full(len(y_te), "Benign", dtype=object)
                if np.any(flagged_3):
                    pred_3s_a1[flagged_3] = assign_attack_type(P_att_3s, attack_classes, "A1", tau_map=tau_3s)
                log_res("3tier_soft_family", "A1", pred_3s_a1, flagged_3)

        pd.DataFrame(rows).to_csv("/kaggle/working/rev_ablation_all.csv", index=False)
        print(f"  [{ds_name}] Fold {rid}/9 done in {time.time()-t0:.1f}s", flush=True)

print("\n[rev-ablation-all] COMPLETE! Rows:", len(rows), flush=True)
'''


# ---------------------------------------------------------------------------
# Kernel 3: rev-drift-mondrian (R17 + R18)
# ---------------------------------------------------------------------------
K3_CELL2 = r'''import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import IsolationForest

from src.common import class_weight_map, sample_weights, gate_threshold, assign_attack_type, compute_metrics
from src.models import TabularPreprocessor, train_lgbm

print("[rev-drift-mondrian] Starting R17 + R18 Audit...", flush=True)

p_off = find_dir("unsw_official", "X_train.parquet")
p_rand = find_dir("unsw_random", "X.parquet")
h_unsw = find_dir("unsw_random", "hpo_best.json")
p_edge = find_dir("edge", "splits.npz")
h_edge = find_dir("edge", "hpo_best.json")

hp_unsw = json.loads((h_unsw / "hpo_best.json").read_text()).get("best_hyperparameters", {})
lgb_unsw_hp = dict(hp_unsw.get("lgbm", {}))
beta_unsw = hp_unsw.get("cb", {}).get("beta", 0.9999)

# =========================================================================
# PART A (R17): UNSW-official Chronological Recalibration + Post-Recal F1
#               + Protocol-Biased Heartbeat Check + OOD Benign Rejection
# =========================================================================
print("\n=== Part A (R17): UNSW-official Drift Recalibration Audit ===", flush=True)
X_tr_off = pd.read_parquet(p_off / "X_train.parquet")
X_te_off = pd.read_parquet(p_off / "X_test.parquet")
y_tr_off = np.load(p_off / "y_train.npy", allow_pickle=True)
y_te_off = np.load(p_off / "y_test.npy", allow_pickle=True)

classes_off = sorted(list(np.unique(y_tr_off)))
attack_off = [c for c in classes_off if c != "Benign"]
b_col_off = classes_off.index("Benign")
att_cols_off = [classes_off.index(c) for c in attack_off]
rare_off = [c for c in attack_off if (y_tr_off == c).sum() / (y_tr_off != "Benign").sum() < 0.02]

cat_cols = [c for c in X_tr_off.columns if not pd.api.types.is_numeric_dtype(X_tr_off[c])]
num_cols = [c for c in X_tr_off.columns if pd.api.types.is_numeric_dtype(X_tr_off[c])]
prep_off = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=2026).fit(X_tr_off)
X_tr_off_t, fnames_off = prep_off.transform_tree(X_tr_off)
X_te_off_t, _ = prep_off.transform_tree(X_te_off)
cat_idx_off = [fnames_off.index(c) for c in cat_cols if c in fnames_off]

sw_off = sample_weights(y_tr_off, class_weight_map(y_tr_off, "cb", beta=beta_unsw))
clf_off, _ = train_lgbm(X_tr_off_t, y_tr_off, classes_off, sw_off, cat_idx_off, lgb_unsw_hp, seed=10000)
P_te_off = clf_off.predict_proba(X_te_off_t)
S_te_off = 1.0 - P_te_off[:, b_col_off]

b_idx_all = np.where(y_te_off == "Benign")[0]
att_idx_all = np.where(y_te_off != "Benign")[0]

def eval_subset(cal_b_idx, eval_b_idx, alpha):
    q, k, feas = gate_threshold(S_te_off[cal_b_idx], alpha=alpha, rule="conformal")
    if not feas or q is None:
        return None
    eval_idx = np.concatenate([eval_b_idx, att_idx_all])
    eval_S = S_te_off[eval_idx]
    eval_y = y_te_off[eval_idx]
    eval_P = P_te_off[eval_idx]
    flagged = eval_S > q
    preds = np.full(len(eval_y), "Benign", dtype=object)
    if np.any(flagged):
        preds[flagged] = assign_attack_type(eval_P[flagged][:, att_cols_off], attack_off, "A0")
    met, _ = compute_metrics(eval_y, preds, classes_off, rare_off)
    return dict(q=float(q), realized_fpr=met["benign_fpr"], rare_macro_f1=met["rare_macro_f1"],
                rare_recall=met["rare_macro_recall"], rare_precision=met["rare_macro_precision"],
                macro_f1_all=met["macro_f1_all"], n_benign_eval=len(eval_b_idx))

chron_rows = []
M_GRID = [100, 250, 500, 1000, 2000, 5000]
ALPHAS = [0.01, 0.02, 0.05]

# 1. Contiguous chronological prefix + 5 rolling chronological windows (preserving original UNSW_NB15_testing-set row order!)
for m in M_GRID:
    n_avail = len(b_idx_all) - m
    starts = [0] + [int(x) for x in np.linspace(0, max(0, len(b_idx_all) - m - 2000), 5)]
    for w_id, st in enumerate(starts):
        cal_b = b_idx_all[st : st + m]
        # Strictly evaluate on subsequent chronological benign traffic after window!
        ev_b = b_idx_all[st + m :]
        if len(ev_b) < 1000:
            ev_b = np.concatenate([b_idx_all[:st], b_idx_all[st + m :]])
        for alpha in ALPHAS:
            res = eval_subset(cal_b, ev_b, alpha)
            if res:
                chron_rows.append({"mode": "chronological_prefix" if w_id == 0 else "chronological_rolling",
                                   "rep": w_id, "m": m, "alpha": alpha, **res})

# 2. Random permutation baseline (20 perms) with FULL metrics (rare_macro_f1, rare_recall, benign_fpr)
for perm in range(20):
    rng = np.random.default_rng(100 + perm)
    perm_b = rng.permutation(b_idx_all)
    for m in M_GRID:
        for alpha in ALPHAS:
            res = eval_subset(perm_b[:m], perm_b[m:], alpha)
            if res:
                chron_rows.append({"mode": "random_perm", "rep": perm, "m": m, "alpha": alpha, **res})

pd.DataFrame(chron_rows).to_csv("/kaggle/working/rev_recal_chronological.csv", index=False)
print(f"  Saved rev_recal_chronological.csv ({len(chron_rows)} rows)", flush=True)

# 3. Single-protocol heartbeat bias vs protocol-representative sampling + OOD filter benign rejection (R17)
sub_ood_rows = []
proto_te = X_te_off["proto"].astype(str).to_numpy()
svc_te = X_te_off["service"].astype(str).to_numpy()

# Test single-protocol (TCP-only or '-' service control-plane proxy) vs protocol-stratified sampling at m=1000
for seed in range(20):
    rng = np.random.default_rng(500 + seed)
    tcp_b = b_idx_all[proto_te[b_idx_all] == "tcp"]
    dns_udp_b = b_idx_all[np.isin(proto_te[b_idx_all], ["udp", "arp", "ospf"])]
    cal_tcp = rng.choice(tcp_b, size=min(1000, len(tcp_b)//2), replace=False)
    eval_rest_tcp = np.setdiff1d(b_idx_all, cal_tcp)
    # Protocol-stratified sample across benign subgroups
    uniq_p, cnt_p = np.unique(proto_te[b_idx_all], return_counts=True)
    cal_strat = []
    for pval, cnt in zip(uniq_p, cnt_p):
        pool_p = b_idx_all[proto_te[b_idx_all] == pval]
        take = max(1, int(round(1000 * cnt / len(b_idx_all))))
        cal_strat.extend(rng.choice(pool_p, size=min(take, len(pool_p)//2), replace=False))
    cal_strat = np.array(cal_strat[:1000])
    eval_rest_strat = np.setdiff1d(b_idx_all, cal_strat)

    for sname, cb_i, eb_i in [("single_protocol_tcp", cal_tcp, eval_rest_tcp),
                              ("protocol_stratified", cal_strat, eval_rest_strat)]:
        res = eval_subset(cb_i, eb_i, 0.01)
        if res:
            # Measure subgroup FPR on TCP vs non-TCP (UDP/ARP/etc.)
            q = res["q"]
            fpr_tcp = float(np.mean(S_te_off[np.intersect1d(eb_i, tcp_b)] > q))
            fpr_nontcp = float(np.mean(S_te_off[np.intersect1d(eb_i, dns_udp_b)] > q)) if len(np.intersect1d(eb_i, dns_udp_b)) > 0 else np.nan
            sub_ood_rows.append({"experiment": "heartbeat_vs_stratified", "seed": seed, "strategy": sname,
                                 "overall_fpr": res["realized_fpr"], "tcp_fpr": fpr_tcp, "nontcp_fpr": fpr_nontcp,
                                 "rare_macro_f1": res["rare_macro_f1"], "rare_recall": res["rare_recall"]})

# OOD filter benign-rejection rate using training-only IsolationForest on shifted clean target benign flows
X_tr_b_imp = prep_off.transform_imputed_tree(X_tr_off[y_tr_off == "Benign"])
X_te_b_imp = prep_off.transform_imputed_tree(X_te_off[y_te_off == "Benign"])
iso = IsolationForest(n_estimators=100, contamination=0.01, random_state=2026, n_jobs=4).fit(X_tr_b_imp)
tr_scores = iso.decision_function(X_tr_b_imp)
te_scores = iso.decision_function(X_te_b_imp)
for contam_q, lbl in [(0.01, "99pct_train_benign"), (0.05, "95pct_train_benign"), (0.10, "90pct_train_benign")]:
    thr = np.quantile(tr_scores, contam_q)
    rej_rate = float(np.mean(te_scores < thr)) * 100.0
    sub_ood_rows.append({"experiment": "ood_filter_rejection", "seed": 0, "strategy": lbl,
                         "overall_fpr": rej_rate, "tcp_fpr": np.nan, "nontcp_fpr": np.nan,
                         "rare_macro_f1": np.nan, "rare_recall": np.nan})
print("  OOD rejection audit complete.", flush=True)
pd.DataFrame(sub_ood_rows).to_csv("/kaggle/working/rev_recal_subgroup_ood.csv", index=False)

# =========================================================================
# PART B (R18): Mondrian Protocol/Service Conditional FPR Audit (UNSW & Edge)
# =========================================================================
print("\n=== Part B (R18): Mondrian Subgroup Conformal FPR Audit ===", flush=True)
mond_rows = []

def run_mondrian_dataset(ds_name, X_all, y_all, splits, lgb_hp, beta_val, group_cols, off_offset=0):
    classes = sorted(list(np.unique(y_all)))
    attack_cls = [c for c in classes if c != "Benign"]
    b_idx = classes.index("Benign")
    att_cols = [classes.index(c) for c in attack_cls]
    rare_cls = ["Analysis", "Backdoor", "Shellcode", "Worms"] if "unsw" in ds_name else ["Fingerprinting", "MITM"]
    cat_cols = [c for c in X_all.columns if not pd.api.types.is_numeric_dtype(X_all[c])]
    num_cols = [c for c in X_all.columns if pd.api.types.is_numeric_dtype(X_all[c])]

    for rid in range(10):
        tr_i = splits[f"run{rid}_train"]
        cal_i = splits[f"run{rid}_cal"]
        te_i = (off_offset + splits[f"run{rid}_test"]) if off_offset > 0 else splits[f"run{rid}_test"]
        X_tr, y_tr = X_all.iloc[tr_i].reset_index(drop=True), y_all[tr_i]
        X_cal, y_cal = X_all.iloc[cal_i].reset_index(drop=True), y_all[cal_i]
        X_te, y_te = X_all.iloc[te_i].reset_index(drop=True), y_all[te_i]

        prep = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=10000+rid).fit(X_tr)
        X_tr_t, fnames = prep.transform_tree(X_tr)
        X_cal_t, _ = prep.transform_tree(X_cal)
        X_te_t, _ = prep.transform_tree(X_te)
        c_idx = [fnames.index(c) for c in cat_cols if c in fnames]

        sw = sample_weights(y_tr, class_weight_map(y_tr, "cb", beta=beta_val))
        clf, _ = train_lgbm(X_tr_t, y_tr, classes, sw, c_idx, lgb_hp, seed=10000+rid)
        P_cal = clf.predict_proba(X_cal_t)
        P_te = clf.predict_proba(X_te_t)
        S_cal = 1.0 - P_cal[:, b_idx]
        S_te = 1.0 - P_te[:, b_idx]

        q_pool, _, _ = gate_threshold(S_cal[y_cal == "Benign"], alpha=0.01, rule="conformal")

        for gcol_name, g_cal_series, g_te_series in group_cols(X_cal, X_te):
            # Pooled vs Mondrian global rare-F1 and per-subgroup FPR
            flagged_pool = S_te > q_pool
            flagged_mond = np.zeros(len(y_te), dtype=bool)
            q_map = {}
            for gval in np.unique(g_te_series):
                m_cal_b = (y_cal == "Benign") & (g_cal_series == gval)
                if np.sum(m_cal_b) >= 99:
                    qg, _, feas = gate_threshold(S_cal[m_cal_b], alpha=0.01, rule="conformal")
                    q_map[gval] = qg if feas else q_pool
                else:
                    q_map[gval] = q_pool
                m_te_g = (g_te_series == gval)
                flagged_mond[m_te_g] = S_te[m_te_g] > q_map[gval]

            # Record overall metrics for Pooled vs Mondrian
            for strat, flg in [("pooled_conformal", flagged_pool), ("mondrian_conformal", flagged_mond)]:
                pr = np.full(len(y_te), "Benign", dtype=object)
                if np.any(flg):
                    pr[flg] = assign_attack_type(P_te[flg][:, att_cols], attack_cls, "A0")
                mt, _ = compute_metrics(y_te, pr, classes, rare_cls)
                mond_rows.append({"dataset": ds_name, "group_by": gcol_name, "run_id": rid, "strategy": strat,
                                  "subgroup": "ALL", "n_cal_benign": int(np.sum(y_cal == "Benign")),
                                  "n_test_benign": int(np.sum(y_te == "Benign")),
                                  "fpr": mt["benign_fpr"], "rare_macro_f1": mt["rare_macro_f1"]})

            # Per-subgroup FPR for subgroups with >= 50 benign test rows
            for gval in np.unique(g_te_series):
                m_te_b = (y_te == "Benign") & (g_te_series == gval)
                n_te_b = int(np.sum(m_te_b))
                if n_te_b >= 50:
                    n_cb = int(np.sum((y_cal == "Benign") & (g_cal_series == gval)))
                    mond_rows.append({"dataset": ds_name, "group_by": gcol_name, "run_id": rid, "strategy": "pooled_conformal",
                                      "subgroup": str(gval), "n_cal_benign": n_cb, "n_test_benign": n_te_b,
                                      "fpr": float(np.mean(flagged_pool[m_te_b])), "rare_macro_f1": np.nan})
                    mond_rows.append({"dataset": ds_name, "group_by": gcol_name, "run_id": rid, "strategy": "mondrian_conformal",
                                      "subgroup": str(gval), "n_cal_benign": n_cb, "n_test_benign": n_te_b,
                                      "fpr": float(np.mean(flagged_mond[m_te_b])), "rare_macro_f1": np.nan})
        print(f"  [{ds_name}] Mondrian run {rid}/9 done", flush=True)

# 1. UNSW-random (proto, service)
X_ur = pd.read_parquet(p_rand / "X.parquet")
y_ur = np.load(p_rand / "y.npy", allow_pickle=True)
sp_ur = np.load(p_rand / "splits.npz")
def unsw_groups(Xc, Xt):
    return [
        ("proto", Xc["proto"].astype(str).to_numpy(), Xt["proto"].astype(str).to_numpy()),
        ("service", Xc["service"].astype(str).to_numpy(), Xt["service"].astype(str).to_numpy()),
    ]
run_mondrian_dataset("unsw_random", X_ur, y_ur, sp_ur, lgb_unsw_hp, beta_unsw, unsw_groups, 0)

# 2. UNSW-official (proto, service)
X_off_all = pd.concat([X_tr_off, X_te_off], ignore_index=True)
y_off_all = np.concatenate([y_tr_off, y_te_off])
sp_off = np.load(p_off / "splits.npz")
run_mondrian_dataset("unsw_official", X_off_all, y_off_all, sp_off, lgb_unsw_hp, beta_unsw, unsw_groups, len(X_tr_off))

# 3. Edge-IIoTset (derived protocol group)
hp_edge = json.loads((h_edge / "hpo_best.json").read_text()).get("best_hyperparameters", {})
lgb_edge_hp = dict(hp_edge.get("lgbm", {}))
lgb_edge_hp["max_delta_step"] = 2.0
X_ed = pd.read_parquet(p_edge / "X.parquet")
y_ed = np.load(p_edge / "y.npy", allow_pickle=True)
sp_ed = np.load(p_edge / "splits.npz")
def infer_edge_proto(df):
    p = np.full(len(df), "Other", dtype=object)
    if "arp.opcode" in df: p[pd.to_numeric(df["arp.opcode"], errors="coerce").fillna(0) > 0] = "ARP"
    if "icmp.checksum" in df: p[pd.to_numeric(df["icmp.checksum"], errors="coerce").fillna(0) > 0] = "ICMP"
    if "udp.stream" in df: p[pd.to_numeric(df["udp.stream"], errors="coerce").fillna(0) > 0] = "UDP"
    if "tcp.ack" in df or "tcp.checksum" in df:
        tc = pd.to_numeric(df.get("tcp.checksum", 0), errors="coerce").fillna(0) > 0
        p[tc] = "TCP"
    if "dns.qry.type" in df: p[pd.to_numeric(df["dns.qry.type"], errors="coerce").fillna(0) > 0] = "DNS"
    if "http.request.method" in df:
        hm = df["http.request.method"].astype(str)
        p[~hm.isin(["0", "0.0", "nan", "None", ""])] = "HTTP"
    if "mqtt.protoname" in df:
        mm = df["mqtt.protoname"].astype(str)
        p[~mm.isin(["0", "0.0", "nan", "None", ""])] = "MQTT"
    if "mbtcp.len" in df: p[pd.to_numeric(df["mbtcp.len"], errors="coerce").fillna(0) > 0] = "Modbus"
    return p
run_mondrian_dataset("edge", X_ed, y_ed, sp_ed, lgb_edge_hp, 0.9999,
                     lambda Xc, Xt: [("edge_protocol", infer_edge_proto(Xc), infer_edge_proto(Xt))], 0)

pd.DataFrame(mond_rows).to_csv("/kaggle/working/rev_mondrian_fpr.csv", index=False)
print("[rev-drift-mondrian] COMPLETE! Rows:", len(mond_rows), flush=True)
'''


# ---------------------------------------------------------------------------
# Kernel 4: rev-edge-beta (R7)
# ---------------------------------------------------------------------------
K4_CELL2 = r'''import json, time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

from src.common import class_weight_map, sample_weights, gate_threshold, assign_attack_type, compute_tau_map, tune_logit_adjustment_t, compute_metrics
from src.models import TabularPreprocessor, train_lgbm, train_mlp_model, TwoTierCascade, ThreeTierCascade

print("[rev-edge-beta] Testing non-saturating beta=0.9999 on Edge-IIoTset across all learners/topologies...", flush=True)
p_dir = find_dir("edge", "splits.npz")
h_dir = find_dir("edge", "hpo_best.json")
rep = json.loads((p_dir / "dataset_report.json").read_text())
hp = json.loads((h_dir / "hpo_best.json").read_text()).get("best_hyperparameters", {})
rare_classes = rep["rare_classes"]
family_map = rep["family_map"]
splits = np.load(p_dir / "splits.npz")
X_all = pd.read_parquet(p_dir / "X.parquet")
y_all = np.load(p_dir / "y.npy", allow_pickle=True)
groups_all = np.load(p_dir / "groups.npy")

classes = sorted(list(np.unique(y_all)))
attack_classes = [c for c in classes if c != "Benign"]
b_idx = classes.index("Benign")
att_cols = [classes.index(c) for c in attack_classes]
cat_cols = [c for c in X_all.columns if not pd.api.types.is_numeric_dtype(X_all[c])]
num_cols = [c for c in X_all.columns if pd.api.types.is_numeric_dtype(X_all[c])]

lgb_hp = dict(hp["lgbm"]); lgb_hp["max_delta_step"] = 2.0
xgb_hp = dict(hp["xgboost"])
rf_hp = dict(hp["random_forest"])
mlp_hp = dict(hp.get("mlp", {"lr": 1e-3, "dropout": 0.1}))

ALPHAS = [0.001, 0.005, 0.01, 0.02, 0.05]
WEIGHTS = [("cb_b09999", "cb", 0.9999, 1.0), ("cb_pow_b09999", "cb_pow", 0.9999, 1.25)]
rows = []

def eval_all_rules(rid, learner, topo, wlabel, P_cal, y_cal, P_te, y_te, classes_list, pi_map):
    tau_map = compute_tau_map(P_cal, y_cal, classes, rare_classes)
    rare_m = np.isin(y_te, rare_classes)
    s_cal_b = 1.0 - P_cal[y_cal == "Benign", b_idx]
    s_te = 1.0 - P_te[:, b_idx]

    # R0 ungated
    idx0 = np.argmax(P_te, axis=1)
    met0, _ = compute_metrics(y_te, np.array([classes[i] for i in idx0], dtype=object), classes, rare_classes)
    rows.append({"run_id": rid, "learner": learner, "topology": topo, "weighting": wlabel,
                 "rule": "R0", "alpha": 0.0, "assign": "A0",
                 "rare_macro_f1": met0["rare_macro_f1"], "rare_recall": met0["rare_macro_recall"],
                 "rare_precision": met0["rare_precision"] if "rare_precision" in met0 else met0["rare_macro_precision"],
                 "benign_fpr": met0["benign_fpr"], "macro_f1_all": met0["macro_f1_all"], "mcc": met0["mcc"]})

    # Tune A2 t on cal attacks once
    cal_att_m = y_cal != "Benign"
    P_cal_att = P_cal[cal_att_m][:, att_cols]
    P_cal_att = P_cal_att / np.maximum(P_cal_att.sum(axis=1, keepdims=True), 1e-12)
    t_opt = tune_logit_adjustment_t(P_cal_att, y_cal[cal_att_m], attack_classes, pi_map)

    for rule in ("percentile", "conformal", "pac"):
        for alpha in ALPHAS:
            q, _, feas = gate_threshold(s_cal_b, alpha, rule)
            if not feas or q is None:
                continue
            flg = s_te > q
            for asgn in ("A0", "A1", "A2"):
                pred = np.full(len(y_te), "Benign", dtype=object)
                if np.any(flg):
                    pred[flg] = assign_attack_type(P_te[flg][:, att_cols], attack_classes, asgn,
                                                   tau_map=tau_map, logit_t=t_opt, pi_map=pi_map)
                met, _ = compute_metrics(y_te, pred, classes, rare_classes)
                rows.append({"run_id": rid, "learner": learner, "topology": topo, "weighting": wlabel,
                             "rule": rule, "alpha": alpha, "assign": asgn,
                             "rare_macro_f1": met["rare_macro_f1"], "rare_recall": met["rare_macro_recall"],
                             "rare_precision": met["rare_macro_precision"],
                             "benign_fpr": met["benign_fpr"], "macro_f1_all": met["macro_f1_all"], "mcc": met["mcc"]})

for rid in range(10):
    t0 = time.time()
    tr_i, cal_i, te_i = splits[f"run{rid}_train"], splits[f"run{rid}_cal"], splits[f"run{rid}_test"]
    X_tr, y_tr = X_all.iloc[tr_i].reset_index(drop=True), y_all[tr_i]
    X_cal, y_cal = X_all.iloc[cal_i].reset_index(drop=True), y_all[cal_i]
    X_te, y_te = X_all.iloc[te_i].reset_index(drop=True), y_all[te_i]
    g_tr = groups_all[tr_i]

    prep_t = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=10000+rid).fit(X_tr)
    X_tr_t, fnames = prep_t.transform_tree(X_tr); X_cal_t, _ = prep_t.transform_tree(X_cal); X_te_t, _ = prep_t.transform_tree(X_te)
    X_tr_rf = prep_t.transform_imputed_tree(X_tr); X_cal_rf = prep_t.transform_imputed_tree(X_cal); X_te_rf = prep_t.transform_imputed_tree(X_te)
    prep_m = TabularPreprocessor(cat_cols, num_cols, for_mlp=True, seed=10000+rid).fit(X_tr)
    X_tr_m = prep_m.transform_mlp(X_tr); X_cal_m = prep_m.transform_mlp(X_cal); X_te_m = prep_m.transform_mlp(X_te)
    cat_idx = [fnames.index(c) for c in cat_cols if c in fnames]

    c2i = {c: i for i, c in enumerate(classes)}
    y_tr_int = np.array([c2i[c] for c in y_tr], dtype=int)
    att_tr = y_tr[y_tr != "Benign"]
    pi_map = {c: float(np.mean(att_tr == c)) for c in attack_classes}

    for wlabel, scheme, bval, sval in WEIGHTS:
        w_map = class_weight_map(y_tr, scheme=scheme, beta=bval, s=sval)
        sw = sample_weights(y_tr, w_map)

        # LightGBM flat
        m_lgb, _ = train_lgbm(X_tr_t, y_tr, classes, sw, cat_idx, lgb_hp, seed=10000+rid)
        eval_all_rules(rid, "LightGBM", "flat", wlabel, m_lgb.predict_proba(X_cal_t), y_cal, m_lgb.predict_proba(X_te_t), y_te, classes, pi_map)

        # XGBoost flat
        m_xgb = xgb.XGBClassifier(**xgb_hp, random_state=10000+rid, n_jobs=4, eval_metric="mlogloss", tree_method="hist")
        m_xgb.fit(X_tr_t, y_tr_int, sample_weight=sw)
        eval_all_rules(rid, "XGBoost", "flat", wlabel, m_xgb.predict_proba(X_cal_t), y_cal, m_xgb.predict_proba(X_te_t), y_te, classes, pi_map)

        # RandomForest flat
        m_rf = RandomForestClassifier(
            n_estimators=rf_hp.get("n_estimators", 300), max_depth=rf_hp.get("max_depth", 20),
            min_samples_leaf=rf_hp.get("min_samples_leaf", 1), max_features=rf_hp.get("max_features", 0.3),
            max_samples=rf_hp.get("max_samples", 0.5), random_state=10000+rid, n_jobs=4
        ).fit(X_tr_rf, y_tr_int, sample_weight=sw)
        eval_all_rules(rid, "RandomForest", "flat", wlabel, m_rf.predict_proba(X_cal_rf), y_cal, m_rf.predict_proba(X_te_rf), y_te, classes, pi_map)

        # MLP flat
        import torch, torch.nn.functional as F
        m_mlp, _ = train_mlp_model(X_tr_m, y_tr, g_tr, w_map, classes, lr=mlp_hp.get("lr", 1e-3), dropout=mlp_hp.get("dropout", 0.1), seed=10000+rid)
        dev_m = next(m_mlp.parameters()).device
        with torch.no_grad():
            P_cal_m = F.softmax(m_mlp(torch.tensor(X_cal_m, dtype=torch.float32).to(dev_m)), dim=1).cpu().numpy()
            P_te_m = F.softmax(m_mlp(torch.tensor(X_te_m, dtype=torch.float32).to(dev_m)), dim=1).cpu().numpy()
        eval_all_rules(rid, "MLP", "flat", wlabel, P_cal_m, y_cal, P_te_m, y_te, classes, pi_map)

        # 2-Tier & 3-Tier LightGBM (with conformal alpha=0.01 primary point A0 & A1)
        for topo_lbl, clz in [("2tier", TwoTierCascade), ("3tier", ThreeTierCascade)]:
            cas = (clz(lgb_hp, cat_idx, seed=10000+rid) if topo_lbl == "2tier" else clz(family_map, lgb_hp, cat_idx, seed=10000+rid))
            cas.fit(X_tr_t, y_tr, scheme, beta=bval, s=sval)
            s_cal_c = 1.0 - cas.predict_l0_benign_prob(X_cal_t)
            s_te_c = 1.0 - cas.predict_l0_benign_prob(X_te_t)
            q_c, _, _ = gate_threshold(s_cal_c[y_cal == "Benign"], 0.01, "conformal")
            flg = s_te_c > q_c
            pred_c = np.full(len(y_te), "Benign", dtype=object)
            if np.any(flg):
                if topo_lbl == "2tier":
                    pred_c[flg] = assign_attack_type(cas.predict_l1_attack_proba(X_te_t[flg]), cas.attack_classes, "A0")
                else:
                    _, pred_c[flg] = cas.predict_attack_flow(X_te_t[flg])
            met_c, _ = compute_metrics(y_te, pred_c, classes, rare_classes)
            rows.append({"run_id": rid, "learner": "LightGBM", "topology": topo_lbl, "weighting": wlabel,
                         "rule": "conformal", "alpha": 0.01, "assign": "A0",
                         "rare_macro_f1": met_c["rare_macro_f1"], "rare_recall": met_c["rare_macro_recall"],
                         "rare_precision": met_c["rare_macro_precision"],
                         "benign_fpr": met_c["benign_fpr"], "macro_f1_all": met_c["macro_f1_all"], "mcc": met_c["mcc"]})

    pd.DataFrame(rows).to_csv("/kaggle/working/rev_edge_beta09999_metrics.csv", index=False)
    print(f"  [rev-edge-beta] Fold {rid}/9 done in {time.time()-t0:.1f}s", flush=True)

print("[rev-edge-beta] COMPLETE!", flush=True)
'''


# ---------------------------------------------------------------------------
# Kernel 5: rev-ciciot-capacity-hpo (R9 + S5)
# ---------------------------------------------------------------------------
K5_CELL2 = r'''import json, time
import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

from src.common import class_weight_map, sample_weights, gate_threshold, assign_attack_type, compute_metrics
from src.models import TabularPreprocessor, train_lgbm, TwoTierCascade

optuna.logging.set_verbosity(optuna.logging.WARNING)
p_dir = find_dir("ciciot", "splits.npz")
h_dir = find_dir("ciciot", "hpo_best.json")
rep = json.loads((p_dir / "dataset_report.json").read_text())
hp_base = json.loads((h_dir / "hpo_best.json").read_text()).get("best_hyperparameters", {})
lgb_flat_hp = dict(hp_base["lgbm"])
beta_val = hp_base.get("cb", {}).get("beta", 0.9999)
rare_classes = rep["rare_classes"]
splits = np.load(p_dir / "splits.npz")
y_all = np.load(p_dir / "y.npy", allow_pickle=True)
groups_all = np.load(p_dir / "groups.npy")

# =========================================================================
# PART 1 (S5): Complete missing Fold 7 (plus verify 0..9 summary) on X_iat
# =========================================================================
print("=== Part 1 (S5): Running cic_iat cb across folds 0..9 ===", flush=True)
X_iat = pd.read_parquet(p_dir / "X_iat.parquet")
classes = sorted(list(np.unique(y_all)))
attack_cls = [c for c in classes if c != "Benign"]
b_idx = classes.index("Benign")
att_cols = [classes.index(c) for c in attack_cls]
cat_cols_i = [c for c in X_iat.columns if not pd.api.types.is_numeric_dtype(X_iat[c])]
num_cols_i = [c for c in X_iat.columns if pd.api.types.is_numeric_dtype(X_iat[c])]

iat_rows = []
for rid in range(10):
    tr_i, cal_i, te_i = splits[f"run{rid}_train"], splits[f"run{rid}_cal"], splits[f"run{rid}_test"]
    X_tr, y_tr = X_iat.iloc[tr_i].reset_index(drop=True), y_all[tr_i]
    X_cal, y_cal = X_iat.iloc[cal_i].reset_index(drop=True), y_all[cal_i]
    X_te, y_te = X_iat.iloc[te_i].reset_index(drop=True), y_all[te_i]
    prep = TabularPreprocessor(cat_cols_i, num_cols_i, for_mlp=False, seed=10000+rid).fit(X_tr)
    X_tr_t, fn = prep.transform_tree(X_tr); X_cal_t, _ = prep.transform_tree(X_cal); X_te_t, _ = prep.transform_tree(X_te)
    c_idx = [fn.index(c) for c in cat_cols_i if c in fn]
    sw = sample_weights(y_tr, class_weight_map(y_tr, "cb", beta=beta_val))
    clf, _ = train_lgbm(X_tr_t, y_tr, classes, sw, c_idx, lgb_flat_hp, seed=10000+rid)
    P_cal, P_te = clf.predict_proba(X_cal_t), clf.predict_proba(X_te_t)
    q, _, _ = gate_threshold(1.0 - P_cal[y_cal == "Benign", b_idx], 0.01, "conformal")
    flg = (1.0 - P_te[:, b_idx]) > q
    pred = np.full(len(y_te), "Benign", dtype=object)
    if np.any(flg):
        pred[flg] = assign_attack_type(P_te[flg][:, att_cols], attack_cls, "A0")
    met, _ = compute_metrics(y_te, pred, classes, rare_classes)
    iat_rows.append({"dataset": "ciciot", "config_variant": "cic_iat", "weighting": "cb", "run_id": rid,
                     "rare_macro_f1": met["rare_macro_f1"], "rare_recall": met["rare_macro_recall"],
                     "rare_precision": met["rare_macro_precision"], "benign_fpr": met["benign_fpr"],
                     "macro_f1_all": met["macro_f1_all"], "mcc": met["mcc"]})
    print(f"  [cic_iat] Fold {rid}/9 rare_f1={met['rare_macro_f1']:.4f}", flush=True)
pd.DataFrame(iat_rows).to_csv("/kaggle/working/rev_cic_iat_allfolds.csv", index=False)

# =========================================================================
# PART 2 (R9): Stage-Specific Optuna HPO (L0 & L1 separately) + Matched L0 Tree Capacity
# =========================================================================
print("\n=== Part 2 (R9): Stage-Specific HPO on Dev Set (L0 binary & L1 multiclass) ===", flush=True)
X_main = pd.read_parquet(p_dir / "X.parquet")
dev_i = splits["dev"]
X_dev, y_dev, g_dev = X_main.iloc[dev_i].reset_index(drop=True), y_all[dev_i], groups_all[dev_i]
cat_cols_m = [c for c in X_main.columns if not pd.api.types.is_numeric_dtype(X_main[c])]
num_cols_m = [c for c in X_main.columns if pd.api.types.is_numeric_dtype(X_main[c])]
prep_dev = TabularPreprocessor(cat_cols_m, num_cols_m, for_mlp=False, seed=2026).fit(X_dev)
X_dev_t, fn_m = prep_dev.transform_tree(X_dev)
c_idx_m = [fn_m.index(c) for c in cat_cols_m if c in fn_m]

# Stage L0 Optuna (20 trials, 3-fold on binary y_dev != 'Benign' with balanced/cb weights)
y_dev_bin = (y_dev != "Benign").astype(np.int32)
sw_dev_bin = sample_weights(np.where(y_dev_bin == 1, "Attack", "Benign"),
                            class_weight_map(np.where(y_dev_bin == 1, "Attack", "Benign"), "cb", beta=beta_val))
sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=2026)
cv_bin = list(sgkf.split(X_dev_t, y_dev_bin, g_dev))

def obj_l0(trial):
    p = {
        "n_estimators": 2000,
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "max_depth": trial.suggest_categorical("max_depth", [-1, 6, 8, 12]),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
        "colsample_bytree": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "subsample": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
    }
    p["subsample_freq"] = 1 if p["subsample"] < 1.0 else 0
    scores, iters = [], []
    for f, (ti, vi) in enumerate(cv_bin):
        clf = lgb.LGBMClassifier(**p, random_state=2026+f, deterministic=True, force_col_wise=True, n_jobs=4, verbose=-1)
        clf.fit(X_dev_t[ti], y_dev_bin[ti], sample_weight=sw_dev_bin[ti],
                eval_set=[(X_dev_t[vi], y_dev_bin[vi])], eval_sample_weight=[sw_dev_bin[vi]],
                callbacks=[lgb.early_stopping(50, verbose=False)])
        # Attack recall at ~1% benign FPR (rank conformal threshold on val)
        p_val = clf.predict_proba(X_dev_t[vi])[:, 0]
        s_val = 1.0 - p_val
        q_v, _, feas = gate_threshold(s_val[y_dev_bin[vi] == 0], 0.01, "conformal")
        att_rec = float(np.mean(s_val[y_dev_bin[vi] == 1] > (q_v if feas else 0.5)))
        scores.append(att_rec)
        iters.append(max(20, clf.best_iteration_ if clf.best_iteration_ else 200))
    trial.set_user_attr("median_best_iter", int(np.median(iters)))
    return float(np.mean(scores))

st_l0 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2026))
st_l0.optimize(obj_l0, n_trials=20)
hp_l0 = dict(st_l0.best_params); hp_l0["n_estimators"] = st_l0.best_trial.user_attrs["median_best_iter"]
print("  Best L0 HPO:", hp_l0, flush=True)

# Stage L1 Optuna (20 trials on Attack rows only)
att_dev_m = y_dev != "Benign"
X_dev_att, y_dev_att, g_dev_att = X_dev_t[att_dev_m], y_dev[att_dev_m], g_dev[att_dev_m]
att_to_i = {c: i for i, c in enumerate(attack_cls)}
y_dev_att_i = np.array([att_to_i[c] for c in y_dev_att], dtype=np.int32)
sw_dev_att = sample_weights(y_dev_att, class_weight_map(y_dev_att, "cb", beta=beta_val))
cv_att = list(sgkf.split(X_dev_att, y_dev_att_i, g_dev_att))

def obj_l1(trial):
    p = {
        "n_estimators": 1000,
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "max_depth": trial.suggest_categorical("max_depth", [-1, 6, 8, 12]),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
        "colsample_bytree": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "subsample": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
    }
    p["subsample_freq"] = 1 if p["subsample"] < 1.0 else 0
    scores, iters = [], []
    for f, (ti, vi) in enumerate(cv_att):
        clf = lgb.LGBMClassifier(**p, random_state=2026+f, deterministic=True, force_col_wise=True, n_jobs=4, verbose=-1)
        clf.fit(X_dev_att[ti], y_dev_att_i[ti], sample_weight=sw_dev_att[ti],
                eval_set=[(X_dev_att[vi], y_dev_att_i[vi])], eval_sample_weight=[sw_dev_att[vi]],
                callbacks=[lgb.early_stopping(40, verbose=False)])
        scores.append(f1_score(y_dev_att_i[vi], clf.predict(X_dev_att[vi]), average="macro"))
        iters.append(clf.best_iteration_ if clf.best_iteration_ else 150)
    trial.set_user_attr("median_best_iter", int(np.median(iters)))
    return float(np.mean(scores))

st_l1 = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2027))
st_l1.optimize(obj_l1, n_trials=20)
hp_l1 = dict(st_l1.best_params); hp_l1["n_estimators"] = st_l1.best_trial.user_attrs["median_best_iter"]
print("  Best L1 HPO:", hp_l1, flush=True)

# Matched-capacity L0 (>= 3740 trees or exact 3740/33=110*34=3740 total binary trees matching flat 34*110)
hp_l0_matched = dict(hp_l0)
hp_l0_matched["n_estimators"] = 3740
Path("/kaggle/working/rev_ciciot_r9_hpo_params.json").write_text(
    json.dumps({"l0_tuned": hp_l0, "l1_tuned": hp_l1, "l0_matched_3740": hp_l0_matched, "flat_base": lgb_flat_hp}, indent=2)
)

# Evaluate across 10 folds: flat_base vs 2tier_stage_hpo vs 2tier_matched_l0_3740
r9_rows = []
for rid in range(10):
    tr_i, cal_i, te_i = splits[f"run{rid}_train"], splits[f"run{rid}_cal"], splits[f"run{rid}_test"]
    X_tr, y_tr = X_main.iloc[tr_i].reset_index(drop=True), y_all[tr_i]
    X_cal, y_cal = X_main.iloc[cal_i].reset_index(drop=True), y_all[cal_i]
    X_te, y_te = X_main.iloc[te_i].reset_index(drop=True), y_all[te_i]
    rare_m = np.isin(y_te, rare_classes)

    prep = TabularPreprocessor(cat_cols_m, num_cols_m, for_mlp=False, seed=10000+rid).fit(X_tr)
    X_tr_t, fn = prep.transform_tree(X_tr); X_cal_t, _ = prep.transform_tree(X_cal); X_te_t, _ = prep.transform_tree(X_te)
    c_idx = [fn.index(c) for c in cat_cols_m if c in fn]
    sw = sample_weights(y_tr, class_weight_map(y_tr, "cb", beta=beta_val))

    def eval_l0_l1(variant_name, l0_p, l1_p):
        is_att = (y_tr != "Benign").astype(np.int32)
        y_bin = np.where(is_att == 1, "Attack", "Benign")
        sw0 = sample_weights(y_bin, class_weight_map(y_bin, "cb", beta=beta_val))
        m0 = lgb.LGBMClassifier(
            n_estimators=l0_p["n_estimators"], num_leaves=l0_p["num_leaves"], max_depth=l0_p["max_depth"],
            learning_rate=l0_p["learning_rate"], min_child_samples=l0_p["min_child_samples"],
            colsample_bytree=l0_p["feature_fraction"], subsample=l0_p["bagging_fraction"],
            subsample_freq=1 if l0_p["bagging_fraction"] < 1.0 else 0, reg_lambda=l0_p["lambda_l2"],
            random_state=10000+rid, deterministic=True, force_col_wise=True, n_jobs=4, verbose=-1
        ).fit(X_tr_t, is_att, sample_weight=sw0, categorical_feature=c_idx if c_idx else "auto")

        att_m = is_att == 1
        y_att = y_tr[att_m]
        att_map = {c: i for i, c in enumerate(attack_cls)}
        y_att_i = np.array([att_map[c] for c in y_att], dtype=np.int32)
        sw1 = sample_weights(y_att, class_weight_map(y_att, "cb", beta=beta_val))
        m1 = lgb.LGBMClassifier(
            n_estimators=l1_p["n_estimators"], num_leaves=l1_p["num_leaves"], max_depth=l1_p["max_depth"],
            learning_rate=l1_p["learning_rate"], min_child_samples=l1_p["min_child_samples"],
            colsample_bytree=l1_p["feature_fraction"], subsample=l1_p["bagging_fraction"],
            subsample_freq=1 if l1_p["bagging_fraction"] < 1.0 else 0, reg_lambda=l1_p["lambda_l2"],
            random_state=10001+rid, deterministic=True, force_col_wise=True, n_jobs=4, verbose=-1
        ).fit(X_tr_t[att_m], y_att_i, sample_weight=sw1, categorical_feature=c_idx if c_idx else "auto")

        s_cal = 1.0 - m0.predict_proba(X_cal_t)[:, 0]
        s_te = 1.0 - m0.predict_proba(X_te_t)[:, 0]
        q, _, _ = gate_threshold(s_cal[y_cal == "Benign"], 0.01, "conformal")
        flg = s_te > q
        pred = np.full(len(y_te), "Benign", dtype=object)
        if np.any(flg):
            pred[flg] = assign_attack_type(m1.predict_proba(X_te_t[flg]), attack_cls, "A0")
        met, _ = compute_metrics(y_te, pred, classes, rare_classes)
        lost_l0 = float(np.mean(~flg[rare_m])) * 100.0
        r9_rows.append({"run_id": rid, "variant": variant_name, "l0_trees": l0_p["n_estimators"], "l1_trees": l1_p["n_estimators"],
                        "rare_macro_f1": met["rare_macro_f1"], "rare_recall": met["rare_macro_recall"],
                        "rare_precision": met["rare_macro_precision"], "benign_fpr": met["benign_fpr"],
                        "macro_f1_all": met["macro_f1_all"], "rare_lost_l0_pct": lost_l0})

    # flat_base
    mf, _ = train_lgbm(X_tr_t, y_tr, classes, sw, c_idx, lgb_flat_hp, seed=10000+rid)
    P_cal_f, P_te_f = mf.predict_proba(X_cal_t), mf.predict_proba(X_te_t)
    q_f, _, _ = gate_threshold(1.0 - P_cal_f[y_cal == "Benign", b_idx], 0.01, "conformal")
    flg_f = (1.0 - P_te_f[:, b_idx]) > q_f
    pred_f = np.full(len(y_te), "Benign", dtype=object)
    if np.any(flg_f):
        pred_f[flg_f] = assign_attack_type(P_te_f[flg_f][:, att_cols], attack_cls, "A0")
    met_f, _ = compute_metrics(y_te, pred_f, classes, rare_classes)
    r9_rows.append({"run_id": rid, "variant": "flat_frozen", "l0_trees": lgb_flat_hp["n_estimators"]*34, "l1_trees": 0,
                    "rare_macro_f1": met_f["rare_macro_f1"], "rare_recall": met_f["rare_macro_recall"],
                    "rare_precision": met_f["rare_macro_precision"], "benign_fpr": met_f["benign_fpr"],
                    "macro_f1_all": met_f["macro_f1_all"], "rare_lost_l0_pct": float(np.mean(~flg_f[rare_m])) * 100.0})

    eval_l0_l1("2tier_stage_hpo", hp_l0, hp_l1)
    eval_l0_l1("2tier_matched_l0_3740", hp_l0_matched, hp_l1)
    pd.DataFrame(r9_rows).to_csv("/kaggle/working/rev_ciciot_r9_stage_hpo.csv", index=False)
    print(f"  [R9] Fold {rid}/9 done", flush=True)

print("[rev-ciciot-capacity-hpo] COMPLETE!", flush=True)
'''


# ---------------------------------------------------------------------------
# Kernel 6: rev-unsw-official-clean (R11)
# ---------------------------------------------------------------------------
K6_CELL2 = r'''import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
import torch, torch.nn.functional as F

from src.common import make_dev_and_pool, make_unsw_official_runs, class_weight_map, sample_weights, gate_threshold, assign_attack_type, compute_tau_map, tune_logit_adjustment_t, compute_metrics
from src.models import TabularPreprocessor, train_lgbm, train_xgboost, train_random_forest, train_balanced_random_forest, train_smote_lgbm, train_mlp_model, TwoTierCascade

optuna.logging.set_verbosity(optuna.logging.WARNING)
p_off = find_dir("unsw_official", "X_train.parquet")
rep = json.loads((p_off / "dataset_report.json").read_text())
X_tr_all = pd.read_parquet(p_off / "X_train.parquet")
X_te_all = pd.read_parquet(p_off / "X_test.parquet")
y_tr_all = np.load(p_off / "y_train.npy", allow_pickle=True)
y_te_all = np.load(p_off / "y_test.npy", allow_pickle=True)
g_tr_all = np.load(p_off / "groups_train.npy")
rare_classes = rep["rare_classes"]

print(f"[R11] Strictly carving 10% dev set ONLY from X_train ({len(X_tr_all):,} rows); X_test ({len(X_te_all):,} rows) 100% untouched!", flush=True)
dev_idx, pool_idx, dropped = make_dev_and_pool(y_tr_all, g_tr_all, min_rows=100, seed=2026)
print(f"  dev={len(dev_idx):,}, train_pool={len(pool_idx):,}, dropped_overlap={dropped}", flush=True)

# Run clean train-only Optuna HPO on dev_idx
X_dev, y_dev, g_dev = X_tr_all.iloc[dev_idx].reset_index(drop=True), y_tr_all[dev_idx], g_tr_all[dev_idx]
cat_cols = [c for c in X_dev.columns if not pd.api.types.is_numeric_dtype(X_dev[c])]
num_cols = [c for c in X_dev.columns if pd.api.types.is_numeric_dtype(X_dev[c])]
classes = sorted(list(np.unique(y_tr_all)))
c2i = {c: i for i, c in enumerate(classes)}
y_dev_i = np.array([c2i[c] for c in y_dev], dtype=np.int32)
sw_dev = sample_weights(y_dev, class_weight_map(y_dev, "balanced"))

prep_t = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=2026).fit(X_dev)
X_dev_t, fn = prep_t.transform_tree(X_dev)
X_dev_rf = prep_t.transform_imputed_tree(X_dev)
prep_m = TabularPreprocessor(cat_cols, num_cols, for_mlp=True, seed=2026).fit(X_dev)
X_dev_m = prep_m.transform_mlp(X_dev)
cat_idx = [fn.index(c) for c in cat_cols if c in fn]

sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=2026)
cv_sp = list(sgkf.split(X_dev_t, y_dev_i, g_dev))
best_hp = {}

def obj_lgb(t):
    p = dict(n_estimators=2000, num_leaves=t.suggest_int("num_leaves", 15, 255, log=True),
             max_depth=t.suggest_categorical("max_depth", [-1, 6, 8, 12]),
             learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
             min_child_samples=t.suggest_int("min_child_samples", 5, 100, log=True),
             colsample_bytree=t.suggest_float("feature_fraction", 0.5, 1.0),
             subsample=t.suggest_float("bagging_fraction", 0.5, 1.0),
             reg_lambda=t.suggest_float("lambda_l2", 1e-3, 10.0, log=True))
    p["subsample_freq"] = 1 if p["subsample"] < 1.0 else 0
    f1s, its = [], []
    for f, (ti, vi) in enumerate(cv_sp):
        m = lgb.LGBMClassifier(**p, random_state=2026+f, deterministic=True, force_col_wise=True, n_jobs=4, verbose=-1)
        m.fit(X_dev_t[ti], y_dev_i[ti], sample_weight=sw_dev[ti], categorical_feature=cat_idx or "auto",
              eval_set=[(X_dev_t[vi], y_dev_i[vi])], eval_sample_weight=[sw_dev[vi]],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        f1s.append(f1_score(y_dev_i[vi], m.predict(X_dev_t[vi]), average="macro"))
        its.append(m.best_iteration_ or 100)
    t.set_user_attr("iter", int(np.median(its)))
    return float(np.mean(f1s))

s_lgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2026))
s_lgb.optimize(obj_lgb, n_trials=30)
best_hp["lgbm"] = {**s_lgb.best_params, "n_estimators": s_lgb.best_trial.user_attrs["iter"]}

def obj_xgb(t):
    p = dict(n_estimators=2000, max_depth=t.suggest_int("max_depth", 3, 12),
             learning_rate=t.suggest_float("learning_rate", 0.02, 0.2, log=True),
             min_child_weight=t.suggest_float("min_child_weight", 1.0, 20.0, log=True),
             subsample=t.suggest_float("subsample", 0.5, 1.0),
             colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
             reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10.0, log=True))
    f1s, its = [], []
    for f, (ti, vi) in enumerate(cv_sp):
        m = xgb.XGBClassifier(**p, random_state=2026+f, tree_method="hist", eval_metric="mlogloss", early_stopping_rounds=50, n_jobs=4)
        m.fit(X_dev_t[ti], y_dev_i[ti], sample_weight=sw_dev[ti], eval_set=[(X_dev_t[vi], y_dev_i[vi])], verbose=False)
        f1s.append(f1_score(y_dev_i[vi], m.predict(X_dev_t[vi]), average="macro"))
        its.append(max(20, (int(m.best_iteration) + 1) if getattr(m, "best_iteration", None) is not None else 100))
    t.set_user_attr("iter", int(np.median(its)))
    return float(np.mean(f1s))

s_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2026))
s_xgb.optimize(obj_xgb, n_trials=30)
best_hp["xgboost"] = {**s_xgb.best_params, "n_estimators": s_xgb.best_trial.user_attrs["iter"]}

def obj_rf(t):
    p = dict(n_estimators=t.suggest_categorical("n_estimators", [100, 200, 300]),
             max_depth=t.suggest_categorical("max_depth", [None, 12, 20, 30]),
             min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 10),
             max_features=t.suggest_categorical("max_features", ["sqrt", 0.3, 0.5]), max_samples=0.5)
    f1s = []
    for f, (ti, vi) in enumerate(cv_sp):
        m = RandomForestClassifier(**p, random_state=2026+f, n_jobs=4).fit(X_dev_rf[ti], y_dev_i[ti], sample_weight=sw_dev[ti])
        f1s.append(f1_score(y_dev_i[vi], m.predict(X_dev_rf[vi]), average="macro"))
    return float(np.mean(f1s))

s_rf = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=2026))
s_rf.optimize(obj_rf, n_trials=20)
best_hp["random_forest"] = {**s_rf.best_params, "max_samples": 0.5}

# Beta & s grid
best_beta, best_cb_f1 = 0.999, -1.0
for b in [0.99, 0.999, 0.9999]:
    swb = sample_weights(y_dev, class_weight_map(y_dev, "cb", beta=b))
    fs = []
    for f, (ti, vi) in enumerate(cv_sp):
        m, _ = train_lgbm(X_dev_t[ti], y_dev[ti], classes, swb[ti], cat_idx, best_hp["lgbm"], seed=2026+f)
        fs.append(f1_score(y_dev_i[vi], m.predict(X_dev_t[vi]), average="macro"))
    if np.mean(fs) > best_cb_f1:
        best_cb_f1, best_beta = float(np.mean(fs)), b
best_hp["cb"] = {"beta": best_beta, "s": 1.0}
best_hp["mlp"] = {"lr": 1e-3, "dropout": 0.1}
Path("/kaggle/working/unsw_official_clean_hpo.json").write_text(json.dumps(best_hp, indent=2))
print("  Clean Train-Only HPO:", best_hp, flush=True)

# Run clean 10-run evaluation on pool_idx (never touching dev_idx or test during HPO!) vs fixed X_te_all
X_pool, y_pool, g_pool = X_tr_all.iloc[pool_idx].reset_index(drop=True), y_tr_all[pool_idx], g_tr_all[pool_idx]
runs = make_unsw_official_runs(g_pool, y_pool, len(X_te_all), seed_base=1000)
attack_cls = [c for c in classes if c != "Benign"]
b_idx = classes.index("Benign")
att_cols = [classes.index(c) for c in attack_cls]
rows = []

for r in runs:
    rid = r["run_id"]
    X_tr, y_tr = X_pool.iloc[r["train"]].reset_index(drop=True), y_pool[r["train"]]
    X_cal, y_cal = X_pool.iloc[r["cal"]].reset_index(drop=True), y_pool[r["cal"]]
    g_tr_r = g_pool[r["train"]]
    X_te, y_te = X_te_all, y_te_all

    pt = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=10000+rid).fit(X_tr)
    X_tr_t, fn = pt.transform_tree(X_tr); X_cal_t, _ = pt.transform_tree(X_cal); X_te_t, _ = pt.transform_tree(X_te)
    X_tr_rf = pt.transform_imputed_tree(X_tr); X_cal_rf = pt.transform_imputed_tree(X_cal); X_te_rf = pt.transform_imputed_tree(X_te)
    pm = TabularPreprocessor(cat_cols, num_cols, for_mlp=True, seed=10000+rid).fit(X_tr)
    X_tr_m = pm.transform_mlp(X_tr); X_cal_m = pm.transform_mlp(X_cal); X_te_m = pm.transform_mlp(X_te)
    c_idx = [fn.index(c) for c in cat_cols if c in fn]

    def rec(learner, topo, wlbl, rule, alpha, asgn, pred):
        mt, _ = compute_metrics(y_te, pred, classes, rare_classes)
        rows.append({"run_id": rid, "learner": learner, "topology": topo, "weighting": wlbl,
                     "rule": rule, "alpha": alpha, "assign": asgn,
                     "rare_macro_f1": mt["rare_macro_f1"], "rare_recall": mt["rare_macro_recall"],
                     "rare_precision": mt["rare_macro_precision"], "benign_fpr": mt["benign_fpr"],
                     "macro_f1_all": mt["macro_f1_all"], "mcc": mt["mcc"]})

    def eval_preds(learner, topo, wlbl, P_cal, P_te):
        idx0 = np.argmax(P_te, axis=1)
        rec(learner, topo, wlbl, "R0", 0.0, "A0", np.array([classes[i] for i in idx0], dtype=object))
        q, _, _ = gate_threshold(1.0 - P_cal[y_cal == "Benign", b_idx], 0.01, "conformal")
        flg = (1.0 - P_te[:, b_idx]) > q
        pred = np.full(len(y_te), "Benign", dtype=object)
        if np.any(flg):
            pred[flg] = assign_attack_type(P_te[flg][:, att_cols], attack_cls, "A0")
        rec(learner, topo, wlbl, "conformal", 0.01, "A0", pred)

    for wlbl, sch, bv, sv in [("none", "none", None, 1.0), ("balanced", "balanced", None, 1.0), ("cb", "cb", best_beta, 1.0)]:
        wm = class_weight_map(y_tr, sch, beta=bv, s=sv)
        sw = sample_weights(y_tr, wm)
        m1, _ = train_lgbm(X_tr_t, y_tr, classes, sw, c_idx, best_hp["lgbm"], seed=10000+rid)
        eval_preds("LightGBM", "flat", wlbl, m1.predict_proba(X_cal_t), m1.predict_proba(X_te_t))

        c2 = TwoTierCascade(best_hp["lgbm"], c_idx, seed=10000+rid).fit(X_tr_t, y_tr, sch, beta=bv, s=sv)
        q2, _, _ = gate_threshold(1.0 - c2.predict_l0_benign_prob(X_cal_t)[y_cal == "Benign"], 0.01, "conformal")
        flg2 = (1.0 - c2.predict_l0_benign_prob(X_te_t)) > q2
        p2 = np.full(len(y_te), "Benign", dtype=object)
        if np.any(flg2):
            p2[flg2] = assign_attack_type(c2.predict_l1_attack_proba(X_te_t[flg2]), c2.attack_classes, "A0")
        rec("LightGBM", "2tier", wlbl, "conformal", 0.01, "A0", p2)

        mx, _ = train_xgboost(X_tr_t, y_tr, classes, sw, best_hp["xgboost"], seed=10000+rid)
        eval_preds("XGBoost", "flat", wlbl, mx.predict_proba(X_cal_t), mx.predict_proba(X_te_t))

        mr, _ = train_random_forest(X_tr_rf, y_tr, classes, sw, best_hp["random_forest"], seed=10000+rid)
        eval_preds("RandomForest", "flat", wlbl, mr.predict_proba(X_cal_rf), mr.predict_proba(X_te_rf))

        if wlbl in ("none", "cb"):
            mm, _ = train_mlp_model(X_tr_m, y_tr, g_tr_r, wm, classes, seed=10000+rid)
            dv = next(mm.parameters()).device
            with torch.no_grad():
                Pc = F.softmax(mm(torch.tensor(X_cal_m, dtype=torch.float32).to(dv)), dim=1).cpu().numpy()
                Pt = F.softmax(mm(torch.tensor(X_te_m, dtype=torch.float32).to(dv)), dim=1).cpu().numpy()
            eval_preds("MLP", "flat", wlbl, Pc, Pt)

    # SMOTE-LGBM & BalancedRF
    ms, _ = train_smote_lgbm(X_tr_t, y_tr, classes, rare_classes, c_idx, best_hp["lgbm"], seed=10000+rid)
    eval_preds("SMOTE-LightGBM", "flat", "none", ms.predict_proba(X_cal_t), ms.predict_proba(X_te_t))
    mb, _ = train_balanced_random_forest(X_tr_rf, y_tr, classes, best_hp["random_forest"], seed=10000+rid)
    eval_preds("BalancedRandomForest", "flat", "none", mb.predict_proba(X_cal_rf), mb.predict_proba(X_te_rf))

    pd.DataFrame(rows).to_csv("/kaggle/working/unsw_official_clean_metrics.csv", index=False)
    print(f"  [R11] Run {rid}/9 done", flush=True)

print("[rev-unsw-official-clean] COMPLETE!", flush=True)
'''


# ---------------------------------------------------------------------------
# Kernel 7: rev-mlp-loss (R13) - GPU enabled
# ---------------------------------------------------------------------------
K7_CELL2 = r'''import json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedGroupKFold

from src.common import class_weight_map, gate_threshold, assign_attack_type, compute_metrics
from src.models import TabularPreprocessor, PyTorchMLP

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[rev-mlp-loss] Using device: {device}", flush=True)

def train_mlp_custom_loss(X_train, y_train, groups_train, classes, loss_mode, beta_cb=0.999, lr=1e-3, dropout=0.1, seed=10000):
    torch.manual_seed(seed); np.random.seed(seed)
    c2i = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([c2i[c] for c in y_train], dtype=np.int64)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    tr_s, val_s = next(sgkf.split(X_train, y_idx, groups_train))

    counts = np.bincount(y_idx[tr_s], minlength=len(classes)).astype(np.float64)
    priors = np.maximum(counts, 1.0) / np.sum(np.maximum(counts, 1.0))
    log_priors = torch.tensor(np.log(priors), dtype=torch.float32, device=device)

    w_cb_map = class_weight_map(y_train[tr_s], "cb", beta=beta_cb)
    w_cb = torch.tensor([w_cb_map.get(c, 1.0) for c in classes], dtype=torch.float32, device=device)

    def compute_loss(logits, targets):
        if loss_mode == "none":
            return F.cross_entropy(logits, targets)
        elif loss_mode == "logit_adj_tau1":
            # Menon et al. (2021): train with CE(logits + tau*log(pi), y), evaluate plain logits
            return F.cross_entropy(logits + 1.0 * log_priors.unsqueeze(0), targets)
        elif loss_mode == "focal_none":
            ce = F.cross_entropy(logits, targets, reduction="none")
            pt = torch.exp(-ce)
            return torch.mean(((1.0 - pt) ** 2.0) * ce)
        elif loss_mode == "focal_cb":
            ce = F.cross_entropy(logits, targets, reduction="none")
            pt = torch.exp(-ce)
            alpha_t = w_cb[targets]
            return torch.mean(alpha_t * ((1.0 - pt) ** 2.0) * ce)
        raise ValueError(loss_mode)

    Xtr = torch.tensor(X_train[tr_s], dtype=torch.float32)
    ytr = torch.tensor(y_idx[tr_s], dtype=torch.long)
    Xva = torch.tensor(X_train[val_s], dtype=torch.float32, device=device)
    yva = torch.tensor(y_idx[val_s], dtype=torch.long, device=device)

    dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=2048, shuffle=True)
    model = PyTorchMLP(X_train.shape[1], len(classes), dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_vl, best_w, bad = float("inf"), None, 0
    for _ in range(50):
        model.train()
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = compute_loss(model(bx), by)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(compute_loss(model(Xva), yva).item())
        if vl < best_vl - 1e-4:
            best_vl = vl
            best_w = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break
    if best_w is not None:
        model.load_state_dict(best_w)
    model.eval()
    return model

DATASETS = [
    ("botiot", "botiot", "botiot", 0.02),
    ("unsw_random", "unsw_random", "unsw_random", 0.01),
    ("unsw_official", "unsw_official", "unsw_random", 0.01),
    ("edge", "edge", "edge", 0.01),
    ("ciciot", "ciciot", "ciciot", 0.01),
]

rows = []
for ds, kp, kh, alpha in DATASETS:
    print(f"\n=== [MLP-Loss] Dataset: {ds} ===", flush=True)
    p_dir = find_dir(kp, "splits.npz")
    h_dir = find_dir(kh, "hpo_best.json")
    rep = json.loads((p_dir / "dataset_report.json").read_text())
    hp = json.loads((h_dir / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    beta_val = 0.9999 if ds == "edge" else hp.get("cb", {}).get("beta", 0.999)
    rare_classes = rep["rare_classes"]
    splits = np.load(p_dir / "splits.npz")

    if ds == "unsw_official":
        Xt = pd.read_parquet(p_dir / "X_train.parquet"); Xv = pd.read_parquet(p_dir / "X_test.parquet")
        yt = np.load(p_dir / "y_train.npy", allow_pickle=True); yv = np.load(p_dir / "y_test.npy", allow_pickle=True)
        gt = np.load(p_dir / "groups_train.npy"); gv = np.load(p_dir / "groups_test.npy")
        X_all = pd.concat([Xt, Xv], ignore_index=True); y_all = np.concatenate([yt, yv]); g_all = np.concatenate([gt, gv])
        off = len(Xt)
    else:
        X_all = pd.read_parquet(p_dir / "X.parquet")
        y_all = np.load(p_dir / "y.npy", allow_pickle=True)
        g_all = np.load(p_dir / "groups.npy")
        off = 0

    classes = sorted(list(np.unique(y_all)))
    attack_cls = [c for c in classes if c != "Benign"]
    b_idx = classes.index("Benign")
    att_cols = [classes.index(c) for c in attack_cls]
    cat_cols = [c for c in X_all.columns if not pd.api.types.is_numeric_dtype(X_all[c])]
    num_cols = [c for c in X_all.columns if pd.api.types.is_numeric_dtype(X_all[c])]

    for rid in range(10):
        tr_i = splits[f"run{rid}_train"]; cal_i = splits[f"run{rid}_cal"]
        te_i = (off + splits[f"run{rid}_test"]) if ds == "unsw_official" else splits[f"run{rid}_test"]
        X_tr, y_tr, g_tr = X_all.iloc[tr_i].reset_index(drop=True), y_all[tr_i], g_all[tr_i]
        X_cal, y_cal = X_all.iloc[cal_i].reset_index(drop=True), y_all[cal_i]
        X_te, y_te = X_all.iloc[te_i].reset_index(drop=True), y_all[te_i]

        pm = TabularPreprocessor(cat_cols, num_cols, for_mlp=True, seed=10000+rid).fit(X_tr)
        X_tr_m = pm.transform_mlp(X_tr); X_cal_m = pm.transform_mlp(X_cal); X_te_m = pm.transform_mlp(X_te)

        for lmode in ("none", "logit_adj_tau1", "focal_none", "focal_cb"):
            m = train_mlp_custom_loss(X_tr_m, y_tr, g_tr, classes, lmode, beta_cb=beta_val, seed=10000+rid)
            with torch.no_grad():
                P_cal = F.softmax(m(torch.tensor(X_cal_m, dtype=torch.float32, device=device)), dim=1).cpu().numpy()
                P_te = F.softmax(m(torch.tensor(X_te_m, dtype=torch.float32, device=device)), dim=1).cpu().numpy()

            # Conformal gated + R0
            q, _, feas = gate_threshold(1.0 - P_cal[y_cal == "Benign", b_idx], alpha, "conformal")
            if feas and q is not None:
                flg = (1.0 - P_te[:, b_idx]) > q
                pr = np.full(len(y_te), "Benign", dtype=object)
                if np.any(flg):
                    pr[flg] = assign_attack_type(P_te[flg][:, att_cols], attack_cls, "A0")
                mt, _ = compute_metrics(y_te, pr, classes, rare_classes)
                rows.append({"dataset": ds, "run_id": rid, "loss_mode": lmode, "rule": "conformal", "alpha": alpha,
                             "rare_macro_f1": mt["rare_macro_f1"], "rare_recall": mt["rare_macro_recall"],
                             "rare_precision": mt["rare_macro_precision"], "benign_fpr": mt["benign_fpr"],
                             "macro_f1_all": mt["macro_f1_all"], "mcc": mt["mcc"]})
            pr0 = np.array([classes[i] for i in np.argmax(P_te, axis=1)], dtype=object)
            mt0, _ = compute_metrics(y_te, pr0, classes, rare_classes)
            rows.append({"dataset": ds, "run_id": rid, "loss_mode": lmode, "rule": "R0", "alpha": 0.0,
                         "rare_macro_f1": mt0["rare_macro_f1"], "rare_recall": mt0["rare_recall"] if "rare_recall" in mt0 else mt0["rare_macro_recall"],
                         "rare_precision": mt0["rare_macro_precision"], "benign_fpr": mt0["benign_fpr"],
                         "macro_f1_all": mt0["macro_f1_all"], "mcc": mt0["mcc"]})
        pd.DataFrame(rows).to_csv("/kaggle/working/rev_mlp_advanced_losses.csv", index=False)
        print(f"  [{ds}] Fold {rid}/9 done", flush=True)

print("[rev-mlp-loss] COMPLETE!", flush=True)
'''


# ---------------------------------------------------------------------------
# Kernel 8: rev-hygiene-supp (S8)
# ---------------------------------------------------------------------------
K8_CELL2 = r'''import json
from collections import Counter
import numpy as np
import pandas as pd

from src.common import make_dev_and_pool, make_cv_runs, make_unsw_official_runs, class_weight_map, sample_weights, gate_threshold, assign_attack_type, compute_metrics
from src.models import TabularPreprocessor, train_lgbm, train_xgboost, train_random_forest, TwoTierCascade

# =========================================================================
# PART A (S8): Bot-IoT 20.5% Conflicting-Label Class Pair Breakdown & Collision-Purged Eval
# =========================================================================
print("=== Part A (S8): Bot-IoT Conflicting-Label Audit ===", flush=True)
p_bot = find_dir("botiot", "splits.npz")
h_bot = find_dir("botiot", "hpo_best.json")
rep_bot = json.loads((p_bot / "dataset_report.json").read_text())
hp_bot = json.loads((h_bot / "hpo_best.json").read_text()).get("best_hyperparameters", {})
X_b = pd.read_parquet(p_bot / "X.parquet")
y_b = np.load(p_bot / "y.npy", allow_pickle=True)
g_b = np.load(p_bot / "groups.npy")
rare_b = rep_bot["rare_classes"]

# Group label mix stats
df_tmp = pd.DataFrame({"g": g_b, "y": y_b})
grp_nunique = df_tmp.groupby("g")["y"].nunique()
conf_groups = set(grp_nunique[grp_nunique > 1].index)
is_conf_row = np.isin(g_b, list(conf_groups))
print(f"  Bot-IoT total={len(y_b):,}, conflicting groups={len(conf_groups):,}, conflicting rows={is_conf_row.sum():,} ({100*is_conf_row.mean():.2f}%)", flush=True)

pair_counts = Counter()
for g_id, grp in df_tmp[is_conf_row].groupby("g"):
    lbls = tuple(sorted(grp["y"].unique()))
    pair_counts[str(lbls)] += len(grp)

pair_rows = [{"colliding_label_set": k, "total_rows_affected": v} for k, v in pair_counts.most_common(50)]
pd.DataFrame(pair_rows).to_csv("/kaggle/working/rev_botiot_collision_pairs.csv", index=False)

# Re-run on strictly collision-purged rows (unambiguous label groups only)
keep_idx = np.where(~is_conf_row)[0]
X_clean, y_clean, g_clean = X_b.iloc[keep_idx].reset_index(drop=True), y_b[keep_idx], g_b[keep_idx]
_, pool_rel, _ = make_dev_and_pool(y_clean, g_clean, min_rows=100, seed=2026)
runs_clean = make_cv_runs(y_clean[pool_rel], g_clean[pool_rel], seed_base=1000)

classes_b = sorted(list(np.unique(y_b)))
att_b = [c for c in classes_b if c != "Benign"]
b_idx_b = classes_b.index("Benign")
att_cols_b = [classes_b.index(c) for c in att_b]
cat_b = [c for c in X_clean.columns if not pd.api.types.is_numeric_dtype(X_clean[c])]
num_b = [c for c in X_clean.columns if pd.api.types.is_numeric_dtype(X_clean[c])]
beta_b = hp_bot["cb"]["beta"]

bot_clean_rows = []
for r in runs_clean:
    rid = r["run_id"]
    tr_i, cal_i, te_i = pool_rel[r["train"]], pool_rel[r["cal"]], pool_rel[r["test"]]
    X_tr, y_tr = X_clean.iloc[tr_i].reset_index(drop=True), y_clean[tr_i]
    X_cal, y_cal = X_clean.iloc[cal_i].reset_index(drop=True), y_clean[cal_i]
    X_te, y_te = X_clean.iloc[te_i].reset_index(drop=True), y_clean[te_i]

    pt = TabularPreprocessor(cat_b, num_b, for_mlp=False, seed=10000+rid).fit(X_tr)
    X_tr_t, fn = pt.transform_tree(X_tr); X_cal_t, _ = pt.transform_tree(X_cal); X_te_t, _ = pt.transform_tree(X_te)
    X_tr_rf = pt.transform_imputed_tree(X_tr); X_cal_rf = pt.transform_imputed_tree(X_cal); X_te_rf = pt.transform_imputed_tree(X_te)
    c_idx = [fn.index(c) for c in cat_b if c in fn]

    def safe_p(mod, X, cls_tr, cls_all):
        P = mod.predict_proba(X)
        if list(cls_tr) == list(cls_all):
            return P
        out = np.zeros((len(X), len(cls_all)), dtype=float)
        for ci, c in enumerate(cls_tr):
            if c in cls_all:
                out[:, cls_all.index(c)] = P[:, ci]
        return out

    cls_tr = sorted(list(np.unique(y_tr)))
    for wlbl, sch, bv in [("none", "none", None), ("balanced", "balanced", None), ("cb", "cb", beta_b)]:
        sw = sample_weights(y_tr, class_weight_map(y_tr, sch, beta=bv))
        m1, _ = train_lgbm(X_tr_t, y_tr, cls_tr, sw, c_idx, hp_bot["lgbm"], seed=10000+rid)
        Pc, Pt = safe_p(m1, X_cal_t, cls_tr, classes_b), safe_p(m1, X_te_t, cls_tr, classes_b)
        q, _, feas = gate_threshold(1.0 - Pc[y_cal == "Benign", b_idx_b], 0.02, "conformal")
        if feas and q is not None:
            flg = (1.0 - Pt[:, b_idx_b]) > q
            pr = np.full(len(y_te), "Benign", dtype=object)
            if np.any(flg):
                pr[flg] = assign_attack_type(Pt[flg][:, att_cols_b], att_b, "A0")
            mt, _ = compute_metrics(y_te, pr, classes_b, rare_b)
            bot_clean_rows.append({"dataset": "botiot_collision_purged", "run_id": rid, "learner": "LightGBM", "topology": "flat", "weighting": wlbl, **mt})

        c2 = TwoTierCascade(hp_bot["lgbm"], c_idx, seed=10000+rid).fit(X_tr_t, y_tr, sch, beta=bv)
        q2, _, feas2 = gate_threshold(1.0 - c2.predict_l0_benign_prob(X_cal_t)[y_cal == "Benign"], 0.02, "conformal")
        if feas2 and q2 is not None:
            f2 = (1.0 - c2.predict_l0_benign_prob(X_te_t)) > q2
            p2 = np.full(len(y_te), "Benign", dtype=object)
            if np.any(f2):
                p2[f2] = assign_attack_type(c2.predict_l1_attack_proba(X_te_t[f2]), c2.attack_classes, "A0")
            mt2, _ = compute_metrics(y_te, p2, classes_b, rare_b)
            bot_clean_rows.append({"dataset": "botiot_collision_purged", "run_id": rid, "learner": "LightGBM", "topology": "2tier", "weighting": wlbl, **mt2})

        if wlbl in ("none", "cb"):
            mx, _ = train_xgboost(X_tr_t, y_tr, cls_tr, sw, hp_bot["xgboost"], seed=10000+rid)
            Pcx, Ptx = safe_p(mx, X_cal_t, cls_tr, classes_b), safe_p(mx, X_te_t, cls_tr, classes_b)
            qx, _, fx_ok = gate_threshold(1.0 - Pcx[y_cal == "Benign", b_idx_b], 0.02, "conformal")
            if fx_ok and qx is not None:
                fx = (1.0 - Ptx[:, b_idx_b]) > qx
                px = np.full(len(y_te), "Benign", dtype=object)
                if np.any(fx): px[fx] = assign_attack_type(Ptx[fx][:, att_cols_b], att_b, "A0")
                mtx, _ = compute_metrics(y_te, px, classes_b, rare_b)
                bot_clean_rows.append({"dataset": "botiot_collision_purged", "run_id": rid, "learner": "XGBoost", "topology": "flat", "weighting": wlbl, **mtx})

            mr, _ = train_random_forest(X_tr_rf, y_tr, cls_tr, sw, hp_bot["random_forest"], seed=10000+rid)
            Pcr, Ptr = safe_p(mr, X_cal_rf, cls_tr, classes_b), safe_p(mr, X_te_rf, cls_tr, classes_b)
            qr, _, fr_ok = gate_threshold(1.0 - Pcr[y_cal == "Benign", b_idx_b], 0.02, "conformal")
            if fr_ok and qr is not None:
                fr = (1.0 - Ptr[:, b_idx_b]) > qr
                prr = np.full(len(y_te), "Benign", dtype=object)
                if np.any(fr): prr[fr] = assign_attack_type(Ptr[fr][:, att_cols_b], att_b, "A0")
                mtr, _ = compute_metrics(y_te, prr, classes_b, rare_b)
                bot_clean_rows.append({"dataset": "botiot_collision_purged", "run_id": rid, "learner": "RandomForest", "topology": "flat", "weighting": wlbl, **mtr})

    print(f"  [Bot-IoT clean] Run {rid}/9 done", flush=True)
pd.DataFrame(bot_clean_rows).to_csv("/kaggle/working/rev_botiot_collision_purged_metrics.csv", index=False)

# =========================================================================
# PART B (S8): Extended unsw_nottl across 2tier-LightGBM, XGBoost, RandomForest (UNSW-random & official)
# =========================================================================
print("\n=== Part B (S8): UNSW no-TTL across 2tier-LGBM, XGBoost, RF ===", flush=True)
p_ur = find_dir("unsw_random", "X.parquet")
p_uo = find_dir("unsw_official", "X_train.parquet")
h_un = find_dir("unsw_random", "hpo_best.json")
hp_un = json.loads((h_un / "hpo_best.json").read_text()).get("best_hyperparameters", {})
beta_un = hp_un["cb"]["beta"]
TTL_COLS = ["sttl", "dttl", "ct_state_ttl"]
rare_un = ["Analysis", "Backdoor", "Shellcode", "Worms"]

nottl_rows = []
for prot in ("unsw_random", "unsw_official"):
    if prot == "unsw_random":
        Xa = pd.read_parquet(p_ur / "X_nottl.parquet")
        ya = np.load(p_ur / "y.npy", allow_pickle=True)
        sp = np.load(p_ur / "splits.npz")
        off = 0
    else:
        Xt = pd.read_parquet(p_uo / "X_train.parquet").drop(columns=TTL_COLS, errors="ignore")
        Xv = pd.read_parquet(p_uo / "X_test.parquet").drop(columns=TTL_COLS, errors="ignore")
        yt = np.load(p_uo / "y_train.npy", allow_pickle=True); yv = np.load(p_uo / "y_test.npy", allow_pickle=True)
        Xa = pd.concat([Xt, Xv], ignore_index=True); ya = np.concatenate([yt, yv])
        sp = np.load(p_uo / "splits.npz"); off = len(Xt)

    cls_u = sorted(list(np.unique(ya)))
    att_u = [c for c in cls_u if c != "Benign"]
    b_u = cls_u.index("Benign"); ac_u = [cls_u.index(c) for c in att_u]
    cats = [c for c in Xa.columns if not pd.api.types.is_numeric_dtype(Xa[c])]
    nums = [c for c in Xa.columns if pd.api.types.is_numeric_dtype(Xa[c])]

    for rid in range(10):
        tr_i, cal_i = sp[f"run{rid}_train"], sp[f"run{rid}_cal"]
        te_i = (off + sp[f"run{rid}_test"]) if off > 0 else sp[f"run{rid}_test"]
        X_tr, y_tr = Xa.iloc[tr_i].reset_index(drop=True), ya[tr_i]
        X_cal, y_cal = Xa.iloc[cal_i].reset_index(drop=True), ya[cal_i]
        X_te, y_te = Xa.iloc[te_i].reset_index(drop=True), ya[te_i]

        pt = TabularPreprocessor(cats, nums, for_mlp=False, seed=10000+rid).fit(X_tr)
        X_tr_t, fn = pt.transform_tree(X_tr); X_cal_t, _ = pt.transform_tree(X_cal); X_te_t, _ = pt.transform_tree(X_te)
        X_tr_rf = pt.transform_imputed_tree(X_tr); X_cal_rf = pt.transform_imputed_tree(X_cal); X_te_rf = pt.transform_imputed_tree(X_te)
        c_idx = [fn.index(c) for c in cats if c in fn]

        for wlbl, sch, bv in [("none", "none", None), ("cb", "cb", beta_un)]:
            sw = sample_weights(y_tr, class_weight_map(y_tr, sch, beta=bv))
            # Flat LGBM, XGB, RF + 2tier-LGBM
            m1, _ = train_lgbm(X_tr_t, y_tr, cls_u, sw, c_idx, hp_un["lgbm"], seed=10000+rid)
            mx, _ = train_xgboost(X_tr_t, y_tr, cls_u, sw, hp_un["xgboost"], seed=10000+rid)
            mr, _ = train_random_forest(X_tr_rf, y_tr, cls_u, sw, hp_un["random_forest"], seed=10000+rid)
            for lnm, mod, Xc, Xt in [("LightGBM", m1, X_cal_t, X_te_t), ("XGBoost", mx, X_cal_t, X_te_t), ("RandomForest", mr, X_cal_rf, X_te_rf)]:
                Pc, Pt = mod.predict_proba(Xc), mod.predict_proba(Xt)
                q, _, _ = gate_threshold(1.0 - Pc[y_cal == "Benign", b_u], 0.01, "conformal")
                f = (1.0 - Pt[:, b_u]) > q
                pr = np.full(len(y_te), "Benign", dtype=object)
                if np.any(f): pr[f] = assign_attack_type(Pt[f][:, ac_u], att_u, "A0")
                mt, _ = compute_metrics(y_te, pr, cls_u, rare_un)
                nottl_rows.append({"dataset": prot, "variant": "unsw_nottl", "run_id": rid, "learner": lnm, "topology": "flat", "weighting": wlbl, **mt})

            c2 = TwoTierCascade(hp_un["lgbm"], c_idx, seed=10000+rid).fit(X_tr_t, y_tr, sch, beta=bv)
            q2, _, _ = gate_threshold(1.0 - c2.predict_l0_benign_prob(X_cal_t)[y_cal == "Benign"], 0.01, "conformal")
            f2 = (1.0 - c2.predict_l0_benign_prob(X_te_t)) > q2
            p2 = np.full(len(y_te), "Benign", dtype=object)
            if np.any(f2): p2[f2] = assign_attack_type(c2.predict_l1_attack_proba(X_te_t[f2]), c2.attack_classes, "A0")
            mt2, _ = compute_metrics(y_te, p2, cls_u, rare_un)
            nottl_rows.append({"dataset": prot, "variant": "unsw_nottl", "run_id": rid, "learner": "LightGBM", "topology": "2tier", "weighting": wlbl, **mt2})
        print(f"  [{prot} unsw_nottl] Run {rid}/9 done", flush=True)
pd.DataFrame(nottl_rows).to_csv("/kaggle/working/rev_unsw_nottl_extended_metrics.csv", index=False)
print("[rev-hygiene-supp] COMPLETE!", flush=True)
'''


K7_TAIL_CELL2 = K7_CELL2.replace(
'''DATASETS = [
    ("botiot", "botiot", "botiot", 0.02),
    ("unsw_random", "unsw_random", "unsw_random", 0.01),
    ("unsw_official", "unsw_official", "unsw_random", 0.01),
    ("edge", "edge", "edge", 0.01),
    ("ciciot", "ciciot", "ciciot", 0.01),
]''',
'''DATASETS = [
    ("ciciot", "ciciot", "ciciot", 0.01),
]'''
).replace(
    '    for rid in range(10):',
    '    for rid in range(6, 10):'
).replace(
    '/kaggle/working/rev_mlp_advanced_losses.csv',
    '/kaggle/working/rev_mlp_advanced_losses_ciciot_tail.csv'
)

SPECS = [
    ("rev-cost-cpu", K1_CELL2, "false", PREP_ALL + HPO_ALL),
    ("rev-ablation-all", K2_CELL2, "false", PREP_ALL + HPO_ALL),
    ("rev-drift-mondrian", K3_CELL2, "false", [f"{OWNER}/prep-unsw", f"{OWNER}/prep-edge", f"{OWNER}/hpo-unsw-random", f"{OWNER}/hpo-edge"]),
    ("rev-edge-beta", K4_CELL2, "false", [f"{OWNER}/prep-edge", f"{OWNER}/hpo-edge"]),
    ("rev-ciciot-capacity-hpo", K5_CELL2, "false", [f"{OWNER}/prep-ciciot", f"{OWNER}/hpo-ciciot"]),
    ("rev-unsw-official-clean", K6_CELL2, "false", [f"{OWNER}/prep-unsw"]),
    ("rev-mlp-loss", K7_CELL2, "true", PREP_ALL + HPO_ALL),
    ("rev-mlp-loss-ciciot-tail", K7_TAIL_CELL2, "true", [f"{OWNER}/prep-ciciot", f"{OWNER}/hpo-ciciot"]),
    ("rev-hygiene-supp", K8_CELL2, "false", [f"{OWNER}/prep-botiot", f"{OWNER}/prep-unsw", f"{OWNER}/hpo-botiot", f"{OWNER}/hpo-unsw-random"]),
]

def to_lines(code: str):
    return [line + "\n" for line in code.strip().splitlines()]

for slug, code, gpu, ksources in SPECS:
    # Verify exact Python syntax via ast.parse
    ast.parse(CELL1_SETUP)
    ast.parse(code)

    kdir = KERNELS_DIR / slug
    kdir.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": to_lines(CELL1_SETUP)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": to_lines(code)},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    (kdir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")

    meta = {
        "id": f"{OWNER}/{slug}",
        "title": slug,
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": gpu,
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [f"{OWNER}/nids-src"],
        "competition_sources": [],
        "kernel_sources": ksources,
        "model_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built {slug} (GPU={gpu}, ast=OK)")

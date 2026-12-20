"""Build Kaggle CPU kernels to regenerate clean config_variant-aware gate.csv rows and missing cic_iat fold 7."""
import ast
import json
from pathlib import Path

OWNER = "amirhosseinthefathi"
KERNELS_DIR = Path("kaggle_deploy/kernels")

CELL1_SETUP = r'''import sys, os, subprocess, json, platform, shutil, time
from pathlib import Path

os.makedirs("/kaggle/working", exist_ok=True)
src_target = "/kaggle/working/src"
os.makedirs(src_target, exist_ok=True)

found_src = None
for search_root in ["/kaggle/input", "."]:
    if os.path.exists(search_root):
        for root, dirs, files in os.walk(search_root):
            if "common.py" in files and "site-packages" not in root:
                found_src = root
                break
    if found_src:
        break
assert found_src is not None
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

print("Setup complete. CPU:", platform.processor(), flush=True)
'''

K_BOTIOT_UNSW_CELL2 = r'''import json
import numpy as np
import pandas as pd
from src.common import class_weight_map, sample_weights, gate_threshold
from src.models import TabularPreprocessor, train_lgbm

ALPHA_GRID = [0.001, 0.005, 0.01, 0.02, 0.05]
RULES = ["percentile", "conformal", "pac"]

def run_gate_regen(ds_kw: str, ds_name: str, variant_file: str, variant_name: str, out_csv: str):
    p_dir = find_dir(ds_kw, "splits.npz")
    h_dir = find_dir(ds_kw, "hpo_best.json")
    hp = json.loads((h_dir / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    cb_beta = hp.get("cb", {"beta": 0.999}).get("beta", 0.999)
    cb_pow_s = hp.get("cb_pow", {"s": 1.0}).get("s", 1.0)
    weight_schemes = ["none", "balanced", "cb"]
    if cb_pow_s != 1.0:
        weight_schemes.append("cb_pow")

    X_main = pd.read_parquet(p_dir / "X.parquet")
    X_var = pd.read_parquet(p_dir / variant_file)
    y_all = np.load(p_dir / "y.npy", allow_pickle=True)
    splits = np.load(p_dir / "splits.npz")
    classes = sorted(list(np.unique(y_all)))
    b_idx = classes.index("Benign")

    rows = []
    for cv, X_df in [("main", X_main), (variant_name, X_var)]:
        cat_cols = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
        num_cols = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]
        for run_id in range(10):
            seed = 10_000 + run_id
            tr_idx = splits[f"run{run_id}_train"]
            cal_idx = splits[f"run{run_id}_cal"]
            te_idx = splits[f"run{run_id}_test"]
            X_tr, y_tr = X_df.iloc[tr_idx].reset_index(drop=True), y_all[tr_idx]
            X_cal, y_cal = X_df.iloc[cal_idx].reset_index(drop=True), y_all[cal_idx]
            X_te, y_te = X_df.iloc[te_idx].reset_index(drop=True), y_all[te_idx]

            prep = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=seed).fit(X_tr)
            X_tr_t, fn = prep.transform_tree(X_tr)
            X_cal_t, _ = prep.transform_tree(X_cal)
            X_te_t, _ = prep.transform_tree(X_te)
            c_idx = [fn.index(c) for c in cat_cols if c in fn]

            n_cal_b = int((y_cal == "Benign").sum())
            n_te_b = int((y_te == "Benign").sum())
            cal_b_mask = (y_cal == "Benign")
            te_b_mask = (y_te == "Benign")

            for w in weight_schemes:
                w_map = class_weight_map(
                    y_tr, scheme=w,
                    beta=cb_beta if "cb" in w else None,
                    s=cb_pow_s if w == "cb_pow" else 1.0,
                )
                sw = sample_weights(y_tr, w_map)
                clf, _ = train_lgbm(X_tr_t, y_tr, classes, sw, c_idx, params=hp["lgbm"], seed=seed)
                P_cal = clf.predict_proba(X_cal_t)
                P_te = clf.predict_proba(X_te_t)
                if P_cal.shape[1] != len(classes):
                    pf = np.zeros((len(X_cal_t), len(classes)))
                    pt = np.zeros((len(X_te_t), len(classes)))
                    for ci, cls_v in enumerate(clf.classes_):
                        pf[:, cls_v] = P_cal[:, ci]
                        pt[:, cls_v] = P_te[:, ci]
                    P_cal, P_te = pf, pt

                cal_scores = 1.0 - P_cal[cal_b_mask, b_idx]
                te_scores = 1.0 - P_te[:, b_idx]

                for rule in RULES:
                    for alpha in ALPHA_GRID:
                        q, k_rank, feasible = gate_threshold(cal_scores, alpha=alpha, rule=rule)
                        fp = int(np.sum(te_b_mask & (te_scores > q))) if feasible and q is not None else 0
                        rows.append({
                            "dataset": ds_name,
                            "protocol": "standard",
                            "config_variant": cv,
                            "run_id": run_id,
                            "learner": "LightGBM",
                            "weighting": w,
                            "topology": "flat",
                            "rule": rule,
                            "alpha": alpha,
                            "n_cal_benign": n_cal_b,
                            "k": k_rank if k_rank is not None else 0,
                            "q": q if q is not None else np.nan,
                            "feasible": feasible,
                            "fp": fp,
                            "n_benign_test": n_te_b,
                        })
            print(f"[{ds_name} | {cv}] finished run {run_id}", flush=True)
    pd.DataFrame(rows).to_csv(f"/kaggle/working/{out_csv}", index=False)
    print(f"Saved /kaggle/working/{out_csv} ({len(rows)} rows)", flush=True)

run_gate_regen("botiot", "botiot", "X_agg.parquet", "botiot_agg", "rev_gate_botiot.csv")
run_gate_regen("unsw_random", "unsw_random", "X_nottl.parquet", "unsw_nottl", "rev_gate_unsw_random.csv")
'''

K_CICIOT_CELL2 = r'''import json
import numpy as np
import pandas as pd
from src.common import (
    get_code_version, class_weight_map, sample_weights,
    gate_threshold, compute_tau_map, tune_logit_adjustment_t,
    assign_attack_type, compute_metrics,
)
from src.models import TabularPreprocessor, train_lgbm

ALPHA_GRID = [0.001, 0.005, 0.01, 0.02, 0.05]
RULES = ["percentile", "conformal", "pac"]
ASSIGNMENTS = ["A0", "A1", "A2"]

p_dir = find_dir("ciciot", "splits.npz")
h_dir = find_dir("ciciot", "hpo_best.json")
rep = json.loads((p_dir / "dataset_report.json").read_text())
hp = json.loads((h_dir / "hpo_best.json").read_text()).get("best_hyperparameters", {})
cb_beta = hp.get("cb", {"beta": 0.9999}).get("beta", 0.9999)
rare_classes = rep["rare_classes"]

X_main = pd.read_parquet(p_dir / "X.parquet")
X_iat = pd.read_parquet(p_dir / "X_iat.parquet")
y_all = np.load(p_dir / "y.npy", allow_pickle=True)
splits = np.load(p_dir / "splits.npz")
classes = sorted(list(np.unique(y_all)))
attack_classes = [c for c in classes if c != "Benign"]
b_idx = classes.index("Benign")
att_cols = [classes.index(c) for c in attack_classes]
code_ver = get_code_version()

# Part 1: Missing cic_iat cb run 7 full metrics_long + gate rows (fast: single fit)
def fit_eval_one(X_df, cv, w, run_id, collect_metrics=False):
    seed = 10_000 + run_id
    tr_idx, cal_idx, te_idx = splits[f"run{run_id}_train"], splits[f"run{run_id}_cal"], splits[f"run{run_id}_test"]
    X_tr, y_tr = X_df.iloc[tr_idx].reset_index(drop=True), y_all[tr_idx]
    X_cal, y_cal = X_df.iloc[cal_idx].reset_index(drop=True), y_all[cal_idx]
    X_te, y_te = X_df.iloc[te_idx].reset_index(drop=True), y_all[te_idx]
    cat_cols = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
    num_cols = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]

    prep = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=seed).fit(X_tr)
    X_tr_t, fn = prep.transform_tree(X_tr)
    X_cal_t, _ = prep.transform_tree(X_cal)
    X_te_t, _ = prep.transform_tree(X_te)
    c_idx = [fn.index(c) for c in cat_cols if c in fn]

    w_map = class_weight_map(y_tr, scheme=w, beta=cb_beta if "cb" in w else None, s=1.0)
    sw = sample_weights(y_tr, w_map)
    clf, _ = train_lgbm(X_tr_t, y_tr, classes, sw, c_idx, params=hp["lgbm"], seed=seed)
    P_cal = clf.predict_proba(X_cal_t)
    P_te = clf.predict_proba(X_te_t)
    if P_cal.shape[1] != len(classes):
        pf = np.zeros((len(X_cal_t), len(classes)))
        pt = np.zeros((len(X_te_t), len(classes)))
        for ci, cls_v in enumerate(clf.classes_):
            pf[:, cls_v] = P_cal[:, ci]
            pt[:, cls_v] = P_te[:, ci]
        P_cal, P_te = pf, pt

    cal_b_mask = y_cal == "Benign"
    te_b_mask = y_te == "Benign"
    n_cal_b = int(cal_b_mask.sum())
    n_te_b = int(te_b_mask.sum())
    cal_scores = 1.0 - P_cal[cal_b_mask, b_idx]
    te_scores = 1.0 - P_te[:, b_idx]

    g_rows = []
    m_rows = []
    if collect_metrics:
        att_tr_mask = y_tr != "Benign"
        att_counts = pd.Series(y_tr[att_tr_mask]).value_counts().to_dict()
        n_att_tr = int(att_tr_mask.sum())
        pi_map = {c: (att_counts.get(c, 1e-6) / max(n_att_tr, 1)) for c in attack_classes}
        tau_map = compute_tau_map(P_cal, y_cal, classes, rare_classes)
        att_cal_mask = y_cal != "Benign"
        best_logit_t = tune_logit_adjustment_t(P_cal[att_cal_mask][:, att_cols], y_cal[att_cal_mask], attack_classes, pi_map)
        P_te_att = P_te[:, att_cols]

        pred_r0 = np.array([classes[i] for i in np.argmax(P_te, axis=1)], dtype=object)
        r0_m, _ = compute_metrics(y_te, pred_r0, classes, rare_classes, P=P_te)
        for km, vm in r0_m.items():
            m_rows.append({
                "code_version": code_ver, "dataset": "ciciot", "protocol": "standard",
                "run_id": run_id, "rep": run_id // 5, "fold": run_id % 5,
                "learner": "LightGBM", "weighting": w, "topology": "flat",
                "config_variant": cv, "rule": "R0", "alpha": 0.0, "assign": "A0",
                "feasible": True, "metric": km, "value": vm,
            })

    for rule in RULES:
        for alpha in ALPHA_GRID:
            q, k_rank, feasible = gate_threshold(cal_scores, alpha=alpha, rule=rule)
            fp = int(np.sum(te_b_mask & (te_scores > q))) if feasible and q is not None else 0
            g_rows.append({
                "dataset": "ciciot", "protocol": "standard", "config_variant": cv,
                "run_id": run_id, "learner": "LightGBM", "weighting": w,
                "topology": "flat", "rule": rule, "alpha": alpha,
                "n_cal_benign": n_cal_b, "k": k_rank if k_rank is not None else 0,
                "q": q if q is not None else np.nan, "feasible": feasible,
                "fp": fp, "n_benign_test": n_te_b,
            })
            if collect_metrics and feasible and q is not None:
                flagged = te_scores > q
                for assign in ASSIGNMENTS:
                    y_pred = np.full(len(y_te), "Benign", dtype=object)
                    if np.any(flagged):
                        y_pred[flagged] = assign_attack_type(
                            P_te_att[flagged], attack_classes, assign,
                            tau_map=tau_map if assign == "A1" else None,
                            logit_t=best_logit_t if assign == "A2" else 0.0,
                            pi_map=pi_map if assign == "A2" else None,
                        )
                    cm_m, _ = compute_metrics(y_te, y_pred, classes, rare_classes)
                    for km, vm in cm_m.items():
                        m_rows.append({
                            "code_version": code_ver, "dataset": "ciciot", "protocol": "standard",
                            "run_id": run_id, "rep": run_id // 5, "fold": run_id % 5,
                            "learner": "LightGBM", "weighting": w, "topology": "flat",
                            "config_variant": cv, "rule": rule, "alpha": alpha, "assign": assign,
                            "feasible": True, "metric": km, "value": vm,
                        })
    return g_rows, m_rows

g7, m7 = fit_eval_one(X_iat, "cic_iat", "cb", 7, collect_metrics=True)
pd.DataFrame(m7).to_csv("/kaggle/working/rev_ciciot_cic_iat_run7_metrics_long.csv", index=False)
print(f"Saved cic_iat cb run 7 metrics ({len(m7)} rows)", flush=True)

all_gate = list(g7)
for cv, X_df in [("main", X_main), ("cic_iat", X_iat)]:
    for run_id in range(10):
        for w in ["none", "balanced", "cb"]:
            if cv == "cic_iat" and run_id == 7 and w == "cb":
                continue
            g, _ = fit_eval_one(X_df, cv, w, run_id, collect_metrics=False)
            all_gate.extend(g)
        pd.DataFrame(all_gate).to_csv("/kaggle/working/rev_gate_ciciot.csv", index=False)
        print(f"[ciciot | {cv}] saved checkpoint through run {run_id} ({len(all_gate)} gate rows)", flush=True)
'''


def write_nb(slug: str, title: str, cell2_code: str, kernel_sources: list):
    kdir = KERNELS_DIR / slug
    kdir.mkdir(parents=True, exist_ok=True)
    ast.parse(CELL1_SETUP)
    ast.parse(cell2_code)

    nb = {
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": CELL1_SETUP.splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell2_code.splitlines(keepends=True)},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    (kdir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")
    meta = {
        "id": f"{OWNER}/{slug}",
        "title": title,
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "false",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [f"{OWNER}/nids-src"],
        "competition_sources": [],
        "kernel_sources": kernel_sources,
        "model_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built & verified {kdir}")


if __name__ == "__main__":
    write_nb(
        "rev-gate-botiot-unsw",
        "rev-gate-botiot-unsw",
        K_BOTIOT_UNSW_CELL2,
        [f"{OWNER}/prep-botiot", f"{OWNER}/prep-unsw", f"{OWNER}/hpo-botiot", f"{OWNER}/hpo-unsw-random"],
    )
    write_nb(
        "rev-gate-ciciot",
        "rev-gate-ciciot",
        K_CICIOT_CELL2,
        [f"{OWNER}/prep-ciciot", f"{OWNER}/hpo-ciciot"],
    )

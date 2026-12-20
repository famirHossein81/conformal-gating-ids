"""
src/run_experiment.py - Core Experiment Execution & Logging Engine
Implements Step 6, 7, 8, 12, 13 of the pre-registered pipeline.
Trains flat models, cascades, and imbalance baselines across 10 CV runs,
evaluates R0-R3 gates across alpha grid, logs full confusion matrices,
routing traces, gating diagnostics, and long-format metrics.
Supports checkpointing, resumption, and fast --smoke mode.
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.common import (
    get_code_version,
    class_weight_map,
    sample_weights,
    gate_threshold,
    compute_tau_map,
    tune_logit_adjustment_t,
    assign_attack_type,
    compute_metrics,
)
from src.models import (
    TabularPreprocessor,
    train_lgbm,
    train_xgboost,
    train_random_forest,
    train_balanced_random_forest,
    train_smote_lgbm,
    train_mlp_model,
    TwoTierCascade,
    ThreeTierCascade,
)

ALPHA_GRID = [0.001, 0.005, 0.01, 0.02, 0.05]
RULES = ["percentile", "conformal", "pac"]
ASSIGNMENTS = ["A0", "A1", "A2"]


def safe_predict_proba(model: Any, X: np.ndarray, n_classes: int) -> np.ndarray:
    """Safely obtain predict_proba aligned to n_classes columns."""
    P = model.predict_proba(X)
    if P.shape[1] == n_classes:
        return P
    P_full = np.zeros((len(X), n_classes), dtype=np.float64)
    if hasattr(model, "classes_"):
        for col_idx, cls_idx in enumerate(model.classes_):
            if cls_idx < n_classes:
                P_full[:, cls_idx] = P[:, col_idx]
    else:
        P_full[:, :P.shape[1]] = P
    return P_full


def run_experiment(
    processed_dir: str,
    hpo_dir: str,
    out_dir: str,
    learner_group: str,  # 'lgbm', 'xgb', 'rf', 'mlp', 'smote'
    dataset_name: str,
    protocol: str = "standard",  # 'standard' or 'unsw_official'
    smoke: bool = False,
    max_runtime_hours: float = 11.0,
    runs: Optional[List[int]] = None,
):
    start_time = time.time()
    code_ver = get_code_version()

    proc_path = Path(processed_dir)
    if not (proc_path / "splits.npz").exists():
        matches = list(proc_path.rglob("splits.npz"))
        if matches:
            proc_path = matches[0].parent
            print(f"[run_experiment] Auto-resolved nested processed path to {proc_path}")

    hpo_path = Path(hpo_dir)
    res_path = Path(out_dir) / dataset_name
    confusion_dir = res_path / "confusion"
    confusion_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset report & HPO parameters
    rep_file = proc_path / "dataset_report.json"
    if not rep_file.exists():
        matches = list(proc_path.rglob("dataset_report.json"))
        if matches:
            rep_file = matches[0]
    with open(rep_file, "r", encoding="utf-8") as f:
        report = json.load(f)

    hpo_file = hpo_path / "hpo_best.json"
    if not hpo_file.exists():
        matches = list(hpo_path.rglob("hpo_best.json"))
        if matches:
            hpo_file = matches[0]
    if hpo_file.exists():
        with open(hpo_file, "r", encoding="utf-8") as f:
            hpo_data = json.load(f)
        best_hparams = hpo_data.get("best_hyperparameters", {})
    else:
        print(f"[Warning] hpo_best.json not found in {hpo_path}. Using default empty hparams.")
        best_hparams = {}
    rare_classes = report["rare_classes"]
    family_map = report.get("family_map", {})

    # Load raw feature data and labels
    if protocol == "unsw_official":
        X_train_full = pd.read_parquet(proc_path / "X_train.parquet")
        y_train_full = np.load(proc_path / "y_train.npy", allow_pickle=True)
        groups_train_full = np.load(proc_path / "groups_train.npy")

        X_test_full = pd.read_parquet(proc_path / "X_test.parquet")
        y_test_full = np.load(proc_path / "y_test.npy", allow_pickle=True)
        groups_test_full = np.load(proc_path / "groups_test.npy")

        splits = np.load(proc_path / "splits.npz")
        # In official, test is fixed
        X_all = pd.concat([X_train_full, X_test_full], ignore_index=True)
        y_all = np.concatenate([y_train_full, y_test_full])
        groups_all = np.concatenate([groups_train_full, groups_test_full])
    else:
        X_all = pd.read_parquet(proc_path / "X.parquet")
        y_all = np.load(proc_path / "y.npy", allow_pickle=True)
        groups_all = np.load(proc_path / "groups.npy")
        splits = np.load(proc_path / "splits.npz")

    # Check for sensitivity dataset variant
    has_variant = False
    X_variant = None
    variant_name = "none"
    if dataset_name.lower() == "botiot" and (proc_path / "X_agg.parquet").exists():
        has_variant = True
        variant_name = "botiot_agg"
        X_variant = pd.read_parquet(proc_path / "X_agg.parquet")
    elif "unsw" in dataset_name.lower() and (proc_path / "X_nottl.parquet").exists():
        has_variant = True
        variant_name = "unsw_nottl"
        X_variant = pd.read_parquet(proc_path / "X_nottl.parquet")
    elif "ciciot" in dataset_name.lower() and (proc_path / "X_iat.parquet").exists():
        has_variant = True
        variant_name = "cic_iat"
        X_variant = pd.read_parquet(proc_path / "X_iat.parquet")

    classes = sorted(list(np.unique(y_all)))
    attack_classes = [c for c in classes if c != "Benign"]

    # Weight schemes to evaluate
    cb_params = best_hparams.get("cb", {"beta": 0.999, "s": 1.0})
    cb_pow_params = best_hparams.get("cb_pow", {"beta": 0.999, "s": 1.0})

    weight_schemes = ["none", "balanced", "cb"]
    if cb_pow_params.get("s", 1.0) != 1.0:
        weight_schemes.append("cb_pow")

    # Runs to execute
    n_runs = 2 if smoke else 10
    run_ids = [r for r in range(n_runs) if (runs is None or r in runs)]

    # Initialize / open CSV loggers
    metrics_csv = res_path / "metrics_long.csv"
    gate_csv = res_path / "gate.csv"
    routing_csv = res_path / "routing_trace.csv"
    train_log_csv = res_path / "train_log.csv"

    # Load existing logs to support resumption
    completed_keys = set()
    if metrics_csv.exists():
        try:
            df_existing = pd.read_csv(metrics_csv, usecols=["run_id", "learner", "weighting", "topology", "config_variant"])
            for _, r in df_existing.drop_duplicates().iterrows():
                completed_keys.add((int(r["run_id"]), str(r["learner"]), str(r["weighting"]), str(r["topology"]), str(r["config_variant"])))
        except Exception:
            pass

    print(f"[{dataset_name} | {learner_group}] Starting execution. Smoke={smoke}, completed runs/models={len(completed_keys)}")

    for run_id in run_ids:
        # Check time limit
        elapsed_hours = (time.time() - start_time) / 3600.0
        if elapsed_hours >= max_runtime_hours:
            print(f"Reached runtime limit ({elapsed_hours:.2f}h >= {max_runtime_hours}h). Stopping for checkpointing.")
            break

        rep = run_id // 5
        fold = run_id % 5
        model_seed = 10_000 + run_id

        # Extract split indices
        if protocol == "unsw_official":
            tr_idx = splits[f"run{run_id}_train"]
            cal_idx = splits[f"run{run_id}_cal"]
            # Test is offset by len(X_train_full) in the pooled array
            test_idx = len(X_train_full) + splits[f"run{run_id}_test"]
        else:
            tr_idx = splits[f"run{run_id}_train"]
            cal_idx = splits[f"run{run_id}_cal"]
            test_idx = splits[f"run{run_id}_test"]

        # Fast smoke mode subsampling
        if smoke:
            rng_s = np.random.default_rng(model_seed)
            tr_sub = []
            for c in np.unique(y_all[tr_idx]):
                c_indices = tr_idx[y_all[tr_idx] == c]
                n_take = max(1, int(len(c_indices) * 0.05))
                tr_sub.extend(rng_s.choice(c_indices, size=n_take, replace=False))
            tr_idx = np.array(tr_sub)
            cal_idx = rng_s.choice(cal_idx, size=max(50, int(len(cal_idx) * 0.05)), replace=False)
            test_idx = rng_s.choice(test_idx, size=max(50, int(len(test_idx) * 0.05)), replace=False)

        # Slice data for this run
        X_tr = X_all.iloc[tr_idx].reset_index(drop=True)
        y_tr = y_all[tr_idx]
        g_tr = groups_all[tr_idx]

        X_cal = X_all.iloc[cal_idx].reset_index(drop=True)
        y_cal = y_all[cal_idx]

        X_te = X_all.iloc[test_idx].reset_index(drop=True)
        y_te = y_all[test_idx]

        # Extract column subsets
        cat_cols = [c for c in X_tr.columns if not pd.api.types.is_numeric_dtype(X_tr[c])]
        num_cols = [c for c in X_tr.columns if pd.api.types.is_numeric_dtype(X_tr[c])]

        # Preprocessors fit strictly on train
        prep_tree = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=model_seed).fit(X_tr)
        X_tr_tree, feat_names_tree = prep_tree.transform_tree(X_tr)
        X_cal_tree, _ = prep_tree.transform_tree(X_cal)
        X_te_tree, _ = prep_tree.transform_tree(X_te)
        cat_indices_tree = [feat_names_tree.index(c) for c in cat_cols if c in feat_names_tree]

        # Imputed arrays for RF/BRF
        X_tr_imp = prep_tree.transform_imputed_tree(X_tr) if learner_group in ("rf", "all") else None
        X_cal_imp = prep_tree.transform_imputed_tree(X_cal) if learner_group in ("rf", "all") else None
        X_te_imp = prep_tree.transform_imputed_tree(X_te) if learner_group in ("rf", "all") else None

        # MLP arrays
        if learner_group in ("mlp", "all"):
            prep_mlp = TabularPreprocessor(cat_cols, num_cols, for_mlp=True, seed=model_seed).fit(X_tr)
            X_tr_mlp = prep_mlp.transform_mlp(X_tr)
            X_cal_mlp = prep_mlp.transform_mlp(X_cal)
            X_te_mlp = prep_mlp.transform_mlp(X_te)
        else:
            X_tr_mlp = X_cal_mlp = X_te_mlp = None

        # Prior attack probabilities for A2 (pi_map)
        att_tr_mask = y_tr != "Benign"
        att_counts = pd.Series(y_tr[att_tr_mask]).value_counts().to_dict()
        n_att_tr = int(att_tr_mask.sum())
        pi_map = {c: (att_counts.get(c, 1e-6) / max(n_att_tr, 1)) for c in attack_classes}

        # ---------------------------------------------------------------------
        # EXECUTE MODELS FOR REQUESTED LEARNER GROUP
        # ---------------------------------------------------------------------

        # 1. LIGHTGBM FLAT & CASCADES & SENSITIVITY
        if learner_group in ("lgbm", "all"):
            for w_scheme in weight_schemes:
                # Check if already completed
                key_flat = (run_id, "LightGBM", w_scheme, "flat", "main")
                if key_flat not in completed_keys:
                    print(f"[{dataset_name}] Run {run_id} | LGBM-flat-{w_scheme}...")
                    w_map = class_weight_map(
                        y_tr, scheme=w_scheme,
                        beta=cb_params["beta"] if "cb" in w_scheme else None,
                        s=cb_pow_params["s"] if w_scheme == "cb_pow" else 1.0,
                    )
                    sw_tr = sample_weights(y_tr, w_map)
                    model, fit_sec = train_lgbm(
                        X_tr_tree, y_tr, classes, sw_tr, cat_indices_tree,
                        params=best_hparams["lgbm"], seed=model_seed,
                    )
                    # Predictions
                    P_cal = safe_predict_proba(model, X_cal_tree, len(classes))
                    P_te = safe_predict_proba(model, X_te_tree, len(classes))
                    _evaluate_and_log_flat(
                        model_id=f"run{run_id}__lgbm__flat__{w_scheme}__main",
                        run_id=run_id, rep=rep, fold=fold,
                        learner="LightGBM", weighting=w_scheme, topology="flat", config_variant="main",
                        dataset=dataset_name, protocol=protocol, code_ver=code_ver,
                        classes=classes, attack_classes=attack_classes, rare_classes=rare_classes,
                        y_tr=y_tr, y_cal=y_cal, y_te=y_te,
                        P_cal=P_cal, P_te=P_te,
                        pi_map=pi_map, fit_sec=fit_sec,
                        confusion_dir=confusion_dir, metrics_csv=metrics_csv,
                        gate_csv=gate_csv, train_log_csv=train_log_csv,
                    )

                # 2-Tier Cascade
                key_c2 = (run_id, "LightGBM", w_scheme, "2tier", "main")
                if key_c2 not in completed_keys:
                    print(f"[{dataset_name}] Run {run_id} | LGBM-2tier-{w_scheme}...")
                    c2 = TwoTierCascade(
                        lgbm_params=best_hparams["lgbm"],
                        cat_indices=cat_indices_tree,
                        seed=model_seed,
                    )
                    c2.fit(
                        X_tr_tree, y_tr, weight_scheme=w_scheme,
                        beta=cb_params["beta"] if "cb" in w_scheme else None,
                        s=cb_pow_params["s"] if w_scheme == "cb_pow" else 1.0,
                    )
                    _evaluate_and_log_cascade_2tier(
                        c2=c2, run_id=run_id, rep=rep, fold=fold,
                        weighting=w_scheme, dataset=dataset_name, protocol=protocol, code_ver=code_ver,
                        classes=classes, attack_classes=attack_classes, rare_classes=rare_classes,
                        y_tr=y_tr, y_cal=y_cal, y_te=y_te,
                        X_cal=X_cal_tree, X_te=X_te_tree,
                        confusion_dir=confusion_dir, metrics_csv=metrics_csv,
                        gate_csv=gate_csv, routing_csv=routing_csv, train_log_csv=train_log_csv,
                    )

                # 3-Tier Cascade (Excluded for UNSW per protocol)
                if "unsw" not in dataset_name.lower():
                    key_c3 = (run_id, "LightGBM", w_scheme, "3tier", "main")
                    if key_c3 not in completed_keys:
                        print(f"[{dataset_name}] Run {run_id} | LGBM-3tier-{w_scheme}...")
                        c3 = ThreeTierCascade(
                            family_map=family_map,
                            lgbm_params=best_hparams["lgbm"],
                            cat_indices=cat_indices_tree,
                            seed=model_seed,
                        )
                        c3.fit(
                            X_tr_tree, y_tr, weight_scheme=w_scheme,
                            beta=cb_params["beta"] if "cb" in w_scheme else None,
                            s=cb_pow_params["s"] if w_scheme == "cb_pow" else 1.0,
                        )
                        _evaluate_and_log_cascade_3tier(
                            c3=c3, run_id=run_id, rep=rep, fold=fold,
                            weighting=w_scheme, dataset=dataset_name, protocol=protocol, code_ver=code_ver,
                            classes=classes, attack_classes=attack_classes, rare_classes=rare_classes,
                            y_tr=y_tr, y_cal=y_cal, y_te=y_te,
                            X_cal=X_cal_tree, X_te=X_te_tree,
                            confusion_dir=confusion_dir, metrics_csv=metrics_csv,
                            gate_csv=gate_csv, routing_csv=routing_csv, train_log_csv=train_log_csv,
                        )

                # Sensitivity Config (if available)
                if has_variant and X_variant is not None:
                    key_sens = (run_id, "LightGBM", w_scheme, "flat", variant_name)
                    if key_sens not in completed_keys:
                        print(f"[{dataset_name}] Run {run_id} | Sensitivity LGBM-flat-{w_scheme} ({variant_name})...")
                        X_tr_v = X_variant.iloc[tr_idx].reset_index(drop=True)
                        X_cal_v = X_variant.iloc[cal_idx].reset_index(drop=True)
                        X_te_v = X_variant.iloc[test_idx].reset_index(drop=True)

                        cat_v = [c for c in X_tr_v.columns if not pd.api.types.is_numeric_dtype(X_tr_v[c])]
                        num_v = [c for c in X_tr_v.columns if pd.api.types.is_numeric_dtype(X_tr_v[c])]
                        prep_v = TabularPreprocessor(cat_v, num_v, for_mlp=False, seed=model_seed).fit(X_tr_v)
                        X_tr_v_t, feat_names_v = prep_v.transform_tree(X_tr_v)
                        X_cal_v_t, _ = prep_v.transform_tree(X_cal_v)
                        X_te_v_t, _ = prep_v.transform_tree(X_te_v)
                        cat_idx_v = [feat_names_v.index(c) for c in cat_v if c in feat_names_v]

                        w_map_v = class_weight_map(
                            y_tr, scheme=w_scheme,
                            beta=cb_params["beta"] if "cb" in w_scheme else None,
                            s=cb_pow_params["s"] if w_scheme == "cb_pow" else 1.0,
                        )
                        sw_tr_v = sample_weights(y_tr, w_map_v)
                        model_v, fit_sec_v = train_lgbm(
                            X_tr_v_t, y_tr, classes, sw_tr_v, cat_idx_v,
                            params=best_hparams["lgbm"], seed=model_seed,
                        )
                        P_cal_v = safe_predict_proba(model_v, X_cal_v_t, len(classes))
                        P_te_v = safe_predict_proba(model_v, X_te_v_t, len(classes))
                        _evaluate_and_log_flat(
                            model_id=f"run{run_id}__lgbm__flat__{w_scheme}__{variant_name}",
                            run_id=run_id, rep=rep, fold=fold,
                            learner="LightGBM", weighting=w_scheme, topology="flat", config_variant=variant_name,
                            dataset=dataset_name, protocol=protocol, code_ver=code_ver,
                            classes=classes, attack_classes=attack_classes, rare_classes=rare_classes,
                            y_tr=y_tr, y_cal=y_cal, y_te=y_te,
                            P_cal=P_cal_v, P_te=P_te_v,
                            pi_map=pi_map, fit_sec=fit_sec_v,
                            confusion_dir=confusion_dir, metrics_csv=metrics_csv,
                            gate_csv=gate_csv, train_log_csv=train_log_csv,
                        )

        # 2. XGBOOST FLAT
        if learner_group in ("xgb", "all"):
            for w_scheme in weight_schemes:
                key_xgb = (run_id, "XGBoost", w_scheme, "flat", "main")
                if key_xgb not in completed_keys:
                    print(f"[{dataset_name}] Run {run_id} | XGB-flat-{w_scheme}...")
                    w_map = class_weight_map(
                        y_tr, scheme=w_scheme,
                        beta=cb_params["beta"] if "cb" in w_scheme else None,
                        s=cb_pow_params["s"] if w_scheme == "cb_pow" else 1.0,
                    )
                    sw_tr = sample_weights(y_tr, w_map)
                    model, fit_sec = train_xgboost(
                        X_tr_tree, y_tr, classes, sw_tr,
                        params=best_hparams["xgboost"], seed=model_seed,
                    )
                    P_cal = safe_predict_proba(model, X_cal_tree, len(classes))
                    P_te = safe_predict_proba(model, X_te_tree, len(classes))
                    _evaluate_and_log_flat(
                        model_id=f"run{run_id}__xgboost__flat__{w_scheme}__main",
                        run_id=run_id, rep=rep, fold=fold,
                        learner="XGBoost", weighting=w_scheme, topology="flat", config_variant="main",
                        dataset=dataset_name, protocol=protocol, code_ver=code_ver,
                        classes=classes, attack_classes=attack_classes, rare_classes=rare_classes,
                        y_tr=y_tr, y_cal=y_cal, y_te=y_te,
                        P_cal=P_cal, P_te=P_te,
                        pi_map=pi_map, fit_sec=fit_sec,
                        confusion_dir=confusion_dir, metrics_csv=metrics_csv,
                        gate_csv=gate_csv, train_log_csv=train_log_csv,
                    )

        # 3. RANDOM FOREST & BALANCED RANDOM FOREST
        if learner_group in ("rf", "all"):
            for w_scheme in weight_schemes:
                key_rf = (run_id, "RandomForest", w_scheme, "flat", "main")
                if key_rf not in completed_keys:
                    print(f"[{dataset_name}] Run {run_id} | RF-flat-{w_scheme}...")
                    w_map = class_weight_map(
                        y_tr, scheme=w_scheme,
                        beta=cb_params["beta"] if "cb" in w_scheme else None,
                        s=cb_pow_params["s"] if w_scheme == "cb_pow" else 1.0,
                    )
                    sw_tr = sample_weights(y_tr, w_map)
                    model, fit_sec = train_random_forest(
                        X_tr_imp, y_tr, classes, sw_tr,
                        params=best_hparams["random_forest"], seed=model_seed,
                    )
                    P_cal = safe_predict_proba(model, X_cal_imp, len(classes))
                    P_te = safe_predict_proba(model, X_te_imp, len(classes))
                    _evaluate_and_log_flat(
                        model_id=f"run{run_id}__rf__flat__{w_scheme}__main",
                        run_id=run_id, rep=rep, fold=fold,
                        learner="RandomForest", weighting=w_scheme, topology="flat", config_variant="main",
                        dataset=dataset_name, protocol=protocol, code_ver=code_ver,
                        classes=classes, attack_classes=attack_classes, rare_classes=rare_classes,
                        y_tr=y_tr, y_cal=y_cal, y_te=y_te,
                        P_cal=P_cal, P_te=P_te,
                        pi_map=pi_map, fit_sec=fit_sec,
                        confusion_dir=confusion_dir, metrics_csv=metrics_csv,
                        gate_csv=gate_csv, train_log_csv=train_log_csv,
                    )

            # Balanced Random Forest baseline
            key_brf = (run_id, "BalancedRandomForest", "none", "flat", "main")
            if key_brf not in completed_keys:
                print(f"[{dataset_name}] Run {run_id} | BRF baseline...")
                model, fit_sec = train_balanced_random_forest(
                    X_tr_imp, y_tr, classes,
                    params=best_hparams["random_forest"], seed=model_seed,
                )
                P_cal = safe_predict_proba(model, X_cal_imp, len(classes))
                P_te = safe_predict_proba(model, X_te_imp, len(classes))
                _evaluate_and_log_flat(
                    model_id=f"run{run_id}__brf__flat__none__main",
                    run_id=run_id, rep=rep, fold=fold,
                    learner="BalancedRandomForest", weighting="none", topology="flat", config_variant="main",
                    dataset=dataset_name, protocol=protocol, code_ver=code_ver,
                    classes=classes, attack_classes=attack_classes, rare_classes=rare_classes,
                    y_tr=y_tr, y_cal=y_cal, y_te=y_te,
                    P_cal=P_cal, P_te=P_te,
                    pi_map=pi_map, fit_sec=fit_sec,
                    confusion_dir=confusion_dir, metrics_csv=metrics_csv,
                    gate_csv=gate_csv, train_log_csv=train_log_csv,
                )

        # 4. MLP FLAT
        if learner_group in ("mlp", "all"):
            for w_scheme in weight_schemes:
                key_mlp = (run_id, "MLP", w_scheme, "flat", "main")
                if key_mlp not in completed_keys:
                    print(f"[{dataset_name}] Run {run_id} | MLP-flat-{w_scheme}...")
                    w_map = class_weight_map(
                        y_tr, scheme=w_scheme,
                        beta=cb_params["beta"] if "cb" in w_scheme else None,
                        s=cb_pow_params["s"] if w_scheme == "cb_pow" else 1.0,
                    )
                    model, fit_sec = train_mlp_model(
                        X_train=X_tr_mlp,
                        y_train=y_tr,
                        groups_train=g_tr,
                        class_weights=w_map,
                        classes=classes,
                        lr=best_hparams["mlp"].get("lr", 1e-3),
                        dropout=best_hparams["mlp"].get("dropout", 0.1),
                        batch_size=2048,
                        max_epochs=50,
                        patience=5,
                        seed=model_seed,
                    )
                    # Batch predict probabilities on GPU/CPU
                    import torch
                    import torch.nn.functional as F
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    model.eval()

                    def predict_mlp_proba(x_arr: np.ndarray) -> np.ndarray:
                        prob_list = []
                        bs = 4096
                        with torch.no_grad():
                            for i in range(0, len(x_arr), bs):
                                t_x = torch.tensor(x_arr[i : i + bs], dtype=torch.float32).to(device)
                                logits = model(t_x)
                                p = F.softmax(logits, dim=1).cpu().numpy()
                                prob_list.append(p)
                        return np.vstack(prob_list) if prob_list else np.empty((0, len(classes)))

                    P_cal = predict_mlp_proba(X_cal_mlp)
                    P_te = predict_mlp_proba(X_te_mlp)
                    _evaluate_and_log_flat(
                        model_id=f"run{run_id}__mlp__flat__{w_scheme}__main",
                        run_id=run_id, rep=rep, fold=fold,
                        learner="MLP", weighting=w_scheme, topology="flat", config_variant="main",
                        dataset=dataset_name, protocol=protocol, code_ver=code_ver,
                        classes=classes, attack_classes=attack_classes, rare_classes=rare_classes,
                        y_tr=y_tr, y_cal=y_cal, y_te=y_te,
                        P_cal=P_cal, P_te=P_te,
                        pi_map=pi_map, fit_sec=fit_sec,
                        confusion_dir=confusion_dir, metrics_csv=metrics_csv,
                        gate_csv=gate_csv, train_log_csv=train_log_csv,
                    )

        # 5. SMOTE + LIGHTGBM BASELINE
        if learner_group in ("smote", "all"):
            key_smote = (run_id, "SMOTE-LightGBM", "none", "flat", "main")
            if key_smote not in completed_keys:
                print(f"[{dataset_name}] Run {run_id} | SMOTE-LGBM baseline...")
                model, fit_sec = train_smote_lgbm(
                    X_tr_tree, y_tr, classes, rare_classes,
                    cat_indices_tree, params=best_hparams["lgbm"], seed=model_seed,
                )
                P_cal = safe_predict_proba(model, X_cal_tree, len(classes))
                P_te = safe_predict_proba(model, X_te_tree, len(classes))
                _evaluate_and_log_flat(
                    model_id=f"run{run_id}__smote__flat__none__main",
                    run_id=run_id, rep=rep, fold=fold,
                    learner="SMOTE-LightGBM", weighting="none", topology="flat", config_variant="main",
                    dataset=dataset_name, protocol=protocol, code_ver=code_ver,
                    classes=classes, attack_classes=attack_classes, rare_classes=rare_classes,
                    y_tr=y_tr, y_cal=y_cal, y_te=y_te,
                    P_cal=P_cal, P_te=P_te,
                    pi_map=pi_map, fit_sec=fit_sec,
                    confusion_dir=confusion_dir, metrics_csv=metrics_csv,
                    gate_csv=gate_csv, train_log_csv=train_log_csv,
                )

    print(f"\n[{dataset_name} | {learner_group}] Run execution complete!")


# ==============================================================================
# EVALUATION & LOGGING HELPERS
# ==============================================================================

def _append_df_to_csv(df: pd.DataFrame, csv_path: Path):
    if not csv_path.exists():
        df.to_csv(csv_path, index=False)
    else:
        df.to_csv(csv_path, mode="a", header=False, index=False)


def _evaluate_and_log_flat(
    model_id: str,
    run_id: int,
    rep: int,
    fold: int,
    learner: str,
    weighting: str,
    topology: str,
    config_variant: str,
    dataset: str,
    protocol: str,
    code_ver: str,
    classes: List[str],
    attack_classes: List[str],
    rare_classes: List[str],
    y_tr: np.ndarray,
    y_cal: np.ndarray,
    y_te: np.ndarray,
    P_cal: np.ndarray,
    P_te: np.ndarray,
    pi_map: Dict[str, float],
    fit_sec: float,
    confusion_dir: Path,
    metrics_csv: Path,
    gate_csv: Path,
    train_log_csv: Path,
):
    benign_idx = classes.index("Benign")
    cal_benign_mask = y_cal == "Benign"
    cal_benign_scores = 1.0 - P_cal[cal_benign_mask, benign_idx]
    n_cal_b = len(cal_benign_scores)

    # Attack assignment calibrations
    tau_map = compute_tau_map(P_cal, y_cal, classes, rare_classes)

    att_cal_mask = y_cal != "Benign"
    P_cal_att = P_cal[att_cal_mask][:, [classes.index(c) for c in attack_classes]]
    y_cal_att = y_cal[att_cal_mask]
    best_logit_t = tune_logit_adjustment_t(P_cal_att, y_cal_att, attack_classes, pi_map)

    # Slice test probabilities
    te_benign_scores = 1.0 - P_te[:, benign_idx]
    P_te_att = P_te[:, [classes.index(c) for c in attack_classes]]
    n_te_b = int((y_te == "Benign").sum())

    metrics_rows = []
    gate_rows = []
    cm_dict = {"labels": np.array(classes)}

    # R0: Ungated argmax
    pred_r0_idx = np.argmax(P_te, axis=1)
    pred_r0 = np.array([classes[i] for i in pred_r0_idx], dtype=object)
    r0_metrics, r0_cm = compute_metrics(y_te, pred_r0, classes, rare_classes, P=P_te)
    cm_dict["R0__none__A0"] = r0_cm

    for k_m, v_m in r0_metrics.items():
        metrics_rows.append({
            "code_version": code_ver,
            "dataset": dataset,
            "protocol": protocol,
            "run_id": run_id,
            "rep": rep,
            "fold": fold,
            "learner": learner,
            "weighting": weighting,
            "topology": topology,
            "config_variant": config_variant,
            "rule": "R0",
            "alpha": 0.0,
            "assign": "A0",
            "feasible": True,
            "metric": k_m,
            "value": v_m,
        })

    # Gates R1-R3 across alpha grid
    for rule in RULES:
        for alpha in ALPHA_GRID:
            q, k_rank, feasible = gate_threshold(cal_benign_scores, alpha=alpha, rule=rule)
            fp_count = int(np.sum((y_te == "Benign") & (te_benign_scores > q))) if feasible and q is not None else 0

            gate_rows.append({
                "dataset": dataset,
                "protocol": protocol,
                "config_variant": config_variant,
                "run_id": run_id,
                "learner": learner,
                "weighting": weighting,
                "topology": topology,
                "rule": rule,
                "alpha": alpha,
                "n_cal_benign": n_cal_b,
                "k": k_rank if k_rank is not None else 0,
                "q": q if q is not None else np.nan,
                "feasible": feasible,
                "fp": fp_count,
                "n_benign_test": n_te_b,
            })

            if not feasible or q is None:
                # Log infeasible entry
                metrics_rows.append({
                    "code_version": code_ver,
                    "dataset": dataset,
                    "protocol": protocol,
                    "run_id": run_id,
                    "rep": rep,
                    "fold": fold,
                    "learner": learner,
                    "weighting": weighting,
                    "topology": topology,
                    "config_variant": config_variant,
                    "rule": rule,
                    "alpha": alpha,
                    "assign": "A0",
                    "feasible": False,
                    "metric": "rare_macro_f1",
                    "value": np.nan,
                })
                continue

            # Flag flows as attack
            flagged_attack = te_benign_scores > q

            # Assignments A0, A1, A2
            for assign in ASSIGNMENTS:
                y_pred = np.full(len(y_te), "Benign", dtype=object)
                if np.any(flagged_attack):
                    P_sub = P_te_att[flagged_attack]
                    pred_att = assign_attack_type(
                        P_sub,
                        attack_classes=attack_classes,
                        assign_strategy=assign,
                        tau_map=tau_map if assign == "A1" else None,
                        logit_t=best_logit_t if assign == "A2" else 0.0,
                        pi_map=pi_map if assign == "A2" else None,
                    )
                    y_pred[flagged_attack] = pred_att

                cfg_metrics, cfg_cm = compute_metrics(y_te, y_pred, classes, rare_classes)
                cfg_key = f"{rule}__{alpha}__{assign}"
                cm_dict[cfg_key] = cfg_cm

                for k_m, v_m in cfg_metrics.items():
                    metrics_rows.append({
                        "code_version": code_ver,
                        "dataset": dataset,
                        "protocol": protocol,
                        "run_id": run_id,
                        "rep": rep,
                        "fold": fold,
                        "learner": learner,
                        "weighting": weighting,
                        "topology": topology,
                        "config_variant": config_variant,
                        "rule": rule,
                        "alpha": alpha,
                        "assign": assign,
                        "feasible": True,
                        "metric": k_m,
                        "value": v_m,
                    })

    # Save outputs
    np.savez_compressed(confusion_dir / f"{run_id}__{model_id}.npz", **cm_dict)
    _append_df_to_csv(pd.DataFrame(metrics_rows), metrics_csv)
    _append_df_to_csv(pd.DataFrame(gate_rows), gate_csv)
    _append_df_to_csv(pd.DataFrame([{
        "run_id": run_id,
        "model_id": model_id,
        "fit_seconds": fit_sec,
        "n_train": len(y_tr),
        "n_cal": len(y_cal),
        "n_test": len(y_te),
        "best_iter": 0,
    }]), train_log_csv)


def _evaluate_and_log_cascade_2tier(
    c2: TwoTierCascade,
    run_id: int,
    rep: int,
    fold: int,
    weighting: str,
    dataset: str,
    protocol: str,
    code_ver: str,
    classes: List[str],
    attack_classes: List[str],
    rare_classes: List[str],
    y_tr: np.ndarray,
    y_cal: np.ndarray,
    y_te: np.ndarray,
    X_cal: np.ndarray,
    X_te: np.ndarray,
    confusion_dir: Path,
    metrics_csv: Path,
    gate_csv: Path,
    routing_csv: Path,
    train_log_csv: Path,
):
    model_id = f"run{run_id}__lgbm__2tier__{weighting}__main"
    cal_p0 = c2.predict_l0_benign_prob(X_cal)
    cal_benign_mask = y_cal == "Benign"
    cal_benign_scores = 1.0 - cal_p0[cal_benign_mask]
    n_cal_b = len(cal_benign_scores)

    te_p0 = c2.predict_l0_benign_prob(X_te)
    te_benign_scores = 1.0 - te_p0
    P_te_att = c2.predict_l1_attack_proba(X_te)
    n_te_b = int((y_te == "Benign").sum())

    metrics_rows = []
    gate_rows = []
    routing_rows = []
    cm_dict = {"labels": np.array(classes)}

    # R0 Ungated: L0 says benign if p0 >= 0.5
    pred_r0 = np.full(len(y_te), "Benign", dtype=object)
    flagged_r0 = te_p0 < 0.5
    if np.any(flagged_r0):
        att_idx = np.argmax(P_te_att[flagged_r0], axis=1)
        pred_r0[flagged_r0] = [c2.attack_classes[i] for i in att_idx]

    r0_metrics, r0_cm = compute_metrics(y_te, pred_r0, classes, rare_classes)
    cm_dict["R0__none__A0"] = r0_cm

    for k_m, v_m in r0_metrics.items():
        metrics_rows.append({
            "code_version": code_ver,
            "dataset": dataset,
            "protocol": protocol,
            "run_id": run_id,
            "rep": rep,
            "fold": fold,
            "learner": "LightGBM",
            "weighting": weighting,
            "topology": "2tier",
            "config_variant": "main",
            "rule": "R0",
            "alpha": 0.0,
            "assign": "A0",
            "feasible": True,
            "metric": k_m,
            "value": v_m,
        })

    # Record R0 routing trace
    for rc in rare_classes:
        rc_mask = y_te == rc
        n_rc = int(rc_mask.sum())
        if n_rc > 0:
            lost_l0 = int(np.sum(rc_mask & (~flagged_r0)))
            wrong_last = int(np.sum(rc_mask & flagged_r0 & (pred_r0 != rc)))
            correct = int(np.sum(rc_mask & flagged_r0 & (pred_r0 == rc)))
            routing_rows.append({
                "dataset": dataset,
                "run_id": run_id,
                "topology": "2tier",
                "weighting": weighting,
                "rule": "R0",
                "alpha": 0.0,
                "class": rc,
                "n_test": n_rc,
                "lost_L0": lost_l0,
                "lost_L1": 0,
                "wrong_last": wrong_last,
                "correct": correct,
            })

    # Gates R1-R3 across alpha
    for rule in RULES:
        for alpha in ALPHA_GRID:
            q, k_rank, feasible = gate_threshold(cal_benign_scores, alpha=alpha, rule=rule)
            fp_count = int(np.sum((y_te == "Benign") & (te_benign_scores > q))) if feasible and q is not None else 0

            gate_rows.append({
                "dataset": dataset,
                "protocol": protocol,
                "config_variant": "main",
                "run_id": run_id,
                "learner": "LightGBM",
                "weighting": weighting,
                "topology": "2tier",
                "rule": rule,
                "alpha": alpha,
                "n_cal_benign": n_cal_b,
                "k": k_rank if k_rank is not None else 0,
                "q": q if q is not None else np.nan,
                "feasible": feasible,
                "fp": fp_count,
                "n_benign_test": n_te_b,
            })

            if not feasible or q is None:
                continue

            flagged = te_benign_scores > q
            y_pred = np.full(len(y_te), "Benign", dtype=object)
            if np.any(flagged):
                att_idx = np.argmax(P_te_att[flagged], axis=1)
                y_pred[flagged] = [c2.attack_classes[i] for i in att_idx]

            cfg_metrics, cfg_cm = compute_metrics(y_te, y_pred, classes, rare_classes)
            cfg_key = f"{rule}__{alpha}__A0"
            cm_dict[cfg_key] = cfg_cm

            for k_m, v_m in cfg_metrics.items():
                metrics_rows.append({
                    "code_version": code_ver,
                    "dataset": dataset,
                    "protocol": protocol,
                    "run_id": run_id,
                    "rep": rep,
                    "fold": fold,
                    "learner": "LightGBM",
                    "weighting": weighting,
                    "topology": "2tier",
                    "config_variant": "main",
                    "rule": rule,
                    "alpha": alpha,
                    "assign": "A0",
                    "feasible": True,
                    "metric": k_m,
                    "value": v_m,
                })

            # Routing trace
            for rc in rare_classes:
                rc_mask = y_te == rc
                n_rc = int(rc_mask.sum())
                if n_rc > 0:
                    lost_l0 = int(np.sum(rc_mask & (~flagged)))
                    wrong_last = int(np.sum(rc_mask & flagged & (y_pred != rc)))
                    correct = int(np.sum(rc_mask & flagged & (y_pred == rc)))
                    routing_rows.append({
                        "dataset": dataset,
                        "run_id": run_id,
                        "topology": "2tier",
                        "weighting": weighting,
                        "rule": rule,
                        "alpha": alpha,
                        "class": rc,
                        "n_test": n_rc,
                        "lost_L0": lost_l0,
                        "lost_L1": 0,
                        "wrong_last": wrong_last,
                        "correct": correct,
                    })

    np.savez_compressed(confusion_dir / f"{run_id}__{model_id}.npz", **cm_dict)
    _append_df_to_csv(pd.DataFrame(metrics_rows), metrics_csv)
    _append_df_to_csv(pd.DataFrame(gate_rows), gate_csv)
    _append_df_to_csv(pd.DataFrame(routing_rows), routing_csv)
    _append_df_to_csv(pd.DataFrame([{
        "run_id": run_id,
        "model_id": model_id,
        "fit_seconds": c2.fit_seconds,
        "n_train": len(y_tr),
        "n_cal": len(y_cal),
        "n_test": len(y_te),
        "best_iter": 0,
    }]), train_log_csv)


def _evaluate_and_log_cascade_3tier(
    c3: ThreeTierCascade,
    run_id: int,
    rep: int,
    fold: int,
    weighting: str,
    dataset: str,
    protocol: str,
    code_ver: str,
    classes: List[str],
    attack_classes: List[str],
    rare_classes: List[str],
    y_tr: np.ndarray,
    y_cal: np.ndarray,
    y_te: np.ndarray,
    X_cal: np.ndarray,
    X_te: np.ndarray,
    confusion_dir: Path,
    metrics_csv: Path,
    gate_csv: Path,
    routing_csv: Path,
    train_log_csv: Path,
):
    model_id = f"run{run_id}__lgbm__3tier__{weighting}__main"
    cal_p0 = c3.predict_l0_benign_prob(X_cal)
    cal_benign_mask = y_cal == "Benign"
    cal_benign_scores = 1.0 - cal_p0[cal_benign_mask]
    n_cal_b = len(cal_benign_scores)

    te_p0 = c3.predict_l0_benign_prob(X_te)
    te_benign_scores = 1.0 - te_p0
    n_te_b = int((y_te == "Benign").sum())

    metrics_rows = []
    gate_rows = []
    routing_rows = []
    cm_dict = {"labels": np.array(classes)}

    # R0 Ungated
    pred_r0 = np.full(len(y_te), "Benign", dtype=object)
    flagged_r0 = te_p0 < 0.5
    pred_fam_r0 = np.full(len(y_te), "Benign", dtype=object)
    if np.any(flagged_r0):
        pf, pc = c3.predict_attack_flow(X_te[flagged_r0])
        pred_fam_r0[flagged_r0] = pf
        pred_r0[flagged_r0] = pc

    r0_metrics, r0_cm = compute_metrics(y_te, pred_r0, classes, rare_classes)
    cm_dict["R0__none__A0"] = r0_cm

    for k_m, v_m in r0_metrics.items():
        metrics_rows.append({
            "code_version": code_ver,
            "dataset": dataset,
            "protocol": protocol,
            "run_id": run_id,
            "rep": rep,
            "fold": fold,
            "learner": "LightGBM",
            "weighting": weighting,
            "topology": "3tier",
            "config_variant": "main",
            "rule": "R0",
            "alpha": 0.0,
            "assign": "A0",
            "feasible": True,
            "metric": k_m,
            "value": v_m,
        })

    # R0 routing trace
    for rc in rare_classes:
        rc_mask = y_te == rc
        n_rc = int(rc_mask.sum())
        if n_rc > 0:
            true_fam = c3.family_map[rc]
            lost_l0 = int(np.sum(rc_mask & (~flagged_r0)))
            lost_l1 = int(np.sum(rc_mask & flagged_r0 & (pred_fam_r0 != true_fam)))
            wrong_last = int(np.sum(rc_mask & flagged_r0 & (pred_fam_r0 == true_fam) & (pred_r0 != rc)))
            correct = int(np.sum(rc_mask & flagged_r0 & (pred_r0 == rc)))
            routing_rows.append({
                "dataset": dataset,
                "run_id": run_id,
                "topology": "3tier",
                "weighting": weighting,
                "rule": "R0",
                "alpha": 0.0,
                "class": rc,
                "n_test": n_rc,
                "lost_L0": lost_l0,
                "lost_L1": lost_l1,
                "wrong_last": wrong_last,
                "correct": correct,
            })

    # Gates R1-R3 across alpha
    for rule in RULES:
        for alpha in ALPHA_GRID:
            q, k_rank, feasible = gate_threshold(cal_benign_scores, alpha=alpha, rule=rule)
            fp_count = int(np.sum((y_te == "Benign") & (te_benign_scores > q))) if feasible and q is not None else 0

            gate_rows.append({
                "dataset": dataset,
                "protocol": protocol,
                "config_variant": "main",
                "run_id": run_id,
                "learner": "LightGBM",
                "weighting": weighting,
                "topology": "3tier",
                "rule": rule,
                "alpha": alpha,
                "n_cal_benign": n_cal_b,
                "k": k_rank if k_rank is not None else 0,
                "q": q if q is not None else np.nan,
                "feasible": feasible,
                "fp": fp_count,
                "n_benign_test": n_te_b,
            })

            if not feasible or q is None:
                continue

            flagged = te_benign_scores > q
            y_pred = np.full(len(y_te), "Benign", dtype=object)
            pred_fam = np.full(len(y_te), "Benign", dtype=object)
            if np.any(flagged):
                pf, pc = c3.predict_attack_flow(X_te[flagged])
                pred_fam[flagged] = pf
                y_pred[flagged] = pc

            cfg_metrics, cfg_cm = compute_metrics(y_te, y_pred, classes, rare_classes)
            cfg_key = f"{rule}__{alpha}__A0"
            cm_dict[cfg_key] = cfg_cm

            for k_m, v_m in cfg_metrics.items():
                metrics_rows.append({
                    "code_version": code_ver,
                    "dataset": dataset,
                    "protocol": protocol,
                    "run_id": run_id,
                    "rep": rep,
                    "fold": fold,
                    "learner": "LightGBM",
                    "weighting": weighting,
                    "topology": "3tier",
                    "config_variant": "main",
                    "rule": rule,
                    "alpha": alpha,
                    "assign": "A0",
                    "feasible": True,
                    "metric": k_m,
                    "value": v_m,
                })

            for rc in rare_classes:
                rc_mask = y_te == rc
                n_rc = int(rc_mask.sum())
                if n_rc > 0:
                    true_fam = c3.family_map[rc]
                    lost_l0 = int(np.sum(rc_mask & (~flagged)))
                    lost_l1 = int(np.sum(rc_mask & flagged & (pred_fam != true_fam)))
                    wrong_last = int(np.sum(rc_mask & flagged & (pred_fam == true_fam) & (y_pred != rc)))
                    correct = int(np.sum(rc_mask & flagged & (y_pred == rc)))
                    routing_rows.append({
                        "dataset": dataset,
                        "run_id": run_id,
                        "topology": "3tier",
                        "weighting": weighting,
                        "rule": rule,
                        "alpha": alpha,
                        "class": rc,
                        "n_test": n_rc,
                        "lost_L0": lost_l0,
                        "lost_L1": lost_l1,
                        "wrong_last": wrong_last,
                        "correct": correct,
                    })

    np.savez_compressed(confusion_dir / f"{run_id}__{model_id}.npz", **cm_dict)
    _append_df_to_csv(pd.DataFrame(metrics_rows), metrics_csv)
    _append_df_to_csv(pd.DataFrame(gate_rows), gate_csv)
    _append_df_to_csv(pd.DataFrame(routing_rows), routing_csv)
    _append_df_to_csv(pd.DataFrame([{
        "run_id": run_id,
        "model_id": model_id,
        "fit_seconds": c3.fit_seconds,
        "n_train": len(y_tr),
        "n_cal": len(y_cal),
        "n_test": len(y_te),
        "best_iter": 0,
    }]), train_log_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Core Experiment Runner")
    parser.add_argument("--processed_dir", type=str, required=True, help="Processed dataset folder")
    parser.add_argument("--hpo_dir", type=str, required=True, help="HPO folder containing hpo_best.json")
    parser.add_argument("--out_dir", type=str, required=True, help="Results output directory")
    parser.add_argument("--learner_group", type=str, default="lgbm", choices=["lgbm", "xgb", "rf", "mlp", "smote", "all"])
    parser.add_argument("--dataset_name", type=str, required=True, help="Dataset identifier, e.g. botiot, unsw, ciciot, edge")
    parser.add_argument("--protocol", type=str, default="standard", choices=["standard", "unsw_official"])
    parser.add_argument("--smoke", action="store_true", help="Smoke test flag (2 runs, 5% subsample)")
    parser.add_argument("--max_runtime_hours", type=float, default=11.0)
    parser.add_argument("--runs", type=int, nargs="*", default=None, help="Optional subset of run_ids to execute")
    args = parser.parse_args()

    run_experiment(
        processed_dir=args.processed_dir,
        hpo_dir=args.hpo_dir,
        out_dir=args.out_dir,
        learner_group=args.learner_group,
        dataset_name=args.dataset_name,
        protocol=args.protocol,
        smoke=args.smoke,
        max_runtime_hours=args.max_runtime_hours,
        runs=args.runs,
    )

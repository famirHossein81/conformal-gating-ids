"""
src/hpo.py - Hyperparameter Tuning on Isolated Development Set
Implements Step 5 of the pre-registered pipeline.
Optuna TPE sampler (seed=2026), 30 trials per learner (4-grid for MLP),
3-fold StratifiedGroupKFold on dev set, balanced class weights,
followed by beta and s grid search on the tuned LightGBM.
Saves frozen parameters to hpo_best.json.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
import optuna

from src.common import class_weight_map, sample_weights
from src.models import (
    TabularPreprocessor,
    train_mlp_model,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_dataset(
    processed_dir: str,
    out_dir: str,
    n_trials: int = 30,
    seed: int = 2026,
):
    proc_path = Path(processed_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Load preprocessed dev set data
    print(f"[HPO] Loading development set from {proc_path}...")
    x_file = proc_path / "X.parquet"
    if not x_file.exists():
        matches = list(proc_path.rglob("X.parquet"))
        if matches:
            x_file = matches[0]
            proc_path = x_file.parent
            print(f"[HPO] Auto-resolved nested processed path to {proc_path}")

    X_full = pd.read_parquet(proc_path / "X.parquet")
    y_full = np.load(proc_path / "y.npy", allow_pickle=True)
    groups_full = np.load(proc_path / "groups.npy")
    splits = np.load(proc_path / "splits.npz")
    dev_idx = splits["dev"]

    X_dev = X_full.iloc[dev_idx].reset_index(drop=True)
    y_dev = y_full[dev_idx]
    groups_dev = groups_full[dev_idx]

    classes = sorted(list(np.unique(y_dev)))
    cat_cols = [c for c in X_dev.columns if not pd.api.types.is_numeric_dtype(X_dev[c])]
    num_cols = [c for c in X_dev.columns if pd.api.types.is_numeric_dtype(X_dev[c])]

    print(f"[HPO] Dev set: {len(y_dev):,} rows, {len(classes)} classes, {len(cat_cols)} categorical, {len(num_cols)} numeric.")

    # Compute balanced weights on dev set
    w_map_dev = class_weight_map(y_dev, scheme="balanced")
    sw_dev = sample_weights(y_dev, w_map_dev)

    # Prepare Preprocessor
    prep_tree = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=seed).fit(X_dev)
    X_tree, feat_names = prep_tree.transform_tree(X_dev)
    X_tree_imp = prep_tree.transform_imputed_tree(X_dev)

    prep_mlp = TabularPreprocessor(cat_cols, num_cols, for_mlp=True, seed=seed).fit(X_dev)
    X_mlp = prep_mlp.transform_mlp(X_dev)

    cat_indices = [feat_names.index(c) for c in cat_cols if c in feat_names]
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_dev_idx = np.array([class_to_idx[c] for c in y_dev], dtype=np.int32)

    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    cv_splits = list(sgkf.split(X_tree, y_dev_idx, groups_dev))

    best_results = {}
    all_trials = {}

    # =========================================================================
    # 1. LIGHTGBM HPO (30 trials)
    # =========================================================================
    print(f"\n[HPO] Starting LightGBM HPO ({n_trials} trials)...")

    def lgb_objective(trial: optuna.Trial) -> float:
        num_leaves = trial.suggest_int("num_leaves", 15, 255, log=True)
        max_depth = trial.suggest_categorical("max_depth", [-1, 6, 8, 12])
        learning_rate = trial.suggest_float("learning_rate", 0.02, 0.2, log=True)
        min_child_samples = trial.suggest_int("min_child_samples", 5, 100, log=True)
        feature_fraction = trial.suggest_float("feature_fraction", 0.5, 1.0)
        bagging_fraction = trial.suggest_float("bagging_fraction", 0.5, 1.0)
        lambda_l2 = trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True)

        fold_f1s = []
        best_iters = []

        for fold, (tr_idx, val_idx) in enumerate(cv_splits):
            clf = lgb.LGBMClassifier(
                n_estimators=2000,
                num_leaves=num_leaves,
                max_depth=max_depth,
                learning_rate=learning_rate,
                min_child_samples=min_child_samples,
                colsample_bytree=feature_fraction,
                subsample=bagging_fraction,
                subsample_freq=1 if bagging_fraction < 1.0 else 0,
                reg_lambda=lambda_l2,
                random_state=seed + fold,
                deterministic=True,
                force_col_wise=True,
                n_jobs=4,
                verbose=-1,
            )
            clf.fit(
                X_tree[tr_idx],
                y_dev_idx[tr_idx],
                sample_weight=sw_dev[tr_idx],
                categorical_feature=cat_indices if cat_indices else "auto",
                eval_set=[(X_tree[val_idx], y_dev_idx[val_idx])],
                eval_sample_weight=[sw_dev[val_idx]],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            val_preds = clf.predict(X_tree[val_idx])
            f1 = f1_score(y_dev_idx[val_idx], val_preds, average="macro")
            fold_f1s.append(f1)
            best_iters.append(clf.best_iteration_ if clf.best_iteration_ else 150)

        trial.set_user_attr("median_best_iter", int(np.median(best_iters)))
        return float(np.mean(fold_f1s))

    study_lgb = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study_lgb.optimize(lgb_objective, n_trials=n_trials)
    best_lgb_params = study_lgb.best_params
    best_lgb_params["n_estimators"] = study_lgb.best_trial.user_attrs["median_best_iter"]
    best_results["lgbm"] = best_lgb_params
    all_trials["lgbm"] = [t.params for t in study_lgb.trials]
    print(f"[HPO] Best LightGBM: score={study_lgb.best_value:.4f}, params={best_lgb_params}")

    # =========================================================================
    # 2. XGBOOST HPO (30 trials)
    # =========================================================================
    print(f"\n[HPO] Starting XGBoost HPO ({n_trials} trials)...")

    def xgb_objective(trial: optuna.Trial) -> float:
        max_depth = trial.suggest_int("max_depth", 3, 12)
        learning_rate = trial.suggest_float("learning_rate", 0.02, 0.2, log=True)
        min_child_weight = trial.suggest_float("min_child_weight", 1.0, 20.0, log=True)
        subsample = trial.suggest_float("subsample", 0.5, 1.0)
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.5, 1.0)
        reg_lambda = trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)

        fold_f1s = []
        best_iters = []

        for fold, (tr_idx, val_idx) in enumerate(cv_splits):
            clf = xgb.XGBClassifier(
                n_estimators=2000,
                max_depth=max_depth,
                learning_rate=learning_rate,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_lambda=reg_lambda,
                random_state=seed + fold,
                tree_method="hist",
                n_jobs=4,
                eval_metric="mlogloss" if len(classes) > 2 else "logloss",
                early_stopping_rounds=50,
            )
            clf.fit(
                X_tree[tr_idx],
                y_dev_idx[tr_idx],
                sample_weight=sw_dev[tr_idx],
                eval_set=[(X_tree[val_idx], y_dev_idx[val_idx])],
                sample_weight_eval_set=[sw_dev[val_idx]],
                verbose=False,
            )
            val_preds = clf.predict(X_tree[val_idx])
            f1 = f1_score(y_dev_idx[val_idx], val_preds, average="macro")
            fold_f1s.append(f1)
            best_iters.append(clf.best_iteration if clf.best_iteration is not None else 150)

        trial.set_user_attr("median_best_iter", int(np.median(best_iters)))
        return float(np.mean(fold_f1s))

    study_xgb = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study_xgb.optimize(xgb_objective, n_trials=n_trials)
    best_xgb_params = study_xgb.best_params
    best_xgb_params["n_estimators"] = study_xgb.best_trial.user_attrs["median_best_iter"]
    best_results["xgboost"] = best_xgb_params
    all_trials["xgboost"] = [t.params for t in study_xgb.trials]
    print(f"[HPO] Best XGBoost: score={study_xgb.best_value:.4f}, params={best_xgb_params}")

    # =========================================================================
    # 3. RANDOM FOREST HPO (30 trials)
    # =========================================================================
    print(f"\n[HPO] Starting Random Forest HPO ({n_trials} trials)...")
    is_ciciot = "ciciot" in str(proc_path).lower()
    rf_n_est = 200 if is_ciciot else 300

    def rf_objective(trial: optuna.Trial) -> float:
        max_depth = trial.suggest_categorical("max_depth", [10, 20, 30, -1])
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 10)
        max_features = trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.5])

        fold_f1s = []
        for fold, (tr_idx, val_idx) in enumerate(cv_splits):
            clf = RandomForestClassifier(
                n_estimators=rf_n_est,
                max_depth=None if max_depth == -1 else max_depth,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features,
                max_samples=0.5,
                random_state=seed + fold,
                n_jobs=4,
            )
            clf.fit(X_tree_imp[tr_idx], y_dev_idx[tr_idx], sample_weight=sw_dev[tr_idx])
            val_preds = clf.predict(X_tree_imp[val_idx])
            fold_f1s.append(f1_score(y_dev_idx[val_idx], val_preds, average="macro"))

        return float(np.mean(fold_f1s))

    study_rf = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study_rf.optimize(rf_objective, n_trials=n_trials)
    best_rf_params = study_rf.best_params
    best_rf_params["max_depth"] = None if best_rf_params["max_depth"] == -1 else best_rf_params["max_depth"]
    best_rf_params["n_estimators"] = rf_n_est
    best_rf_params["max_samples"] = 0.5
    best_results["random_forest"] = best_rf_params
    all_trials["random_forest"] = [t.params for t in study_rf.trials]
    print(f"[HPO] Best Random Forest: score={study_rf.best_value:.4f}, params={best_rf_params}")

    # =========================================================================
    # 4. MLP GRID (4 combinations: lr in {1e-3, 3e-4} x dropout in {0.1, 0.3})
    # =========================================================================
    print("\n[HPO] Running MLP grid (4 combinations)...")
    best_mlp_score = -1.0
    best_mlp_params = {}
    mlp_grid = [
        {"lr": 1e-3, "dropout": 0.1},
        {"lr": 1e-3, "dropout": 0.3},
        {"lr": 3e-4, "dropout": 0.1},
        {"lr": 3e-4, "dropout": 0.3},
    ]

    for combo in mlp_grid:
        fold_f1s = []
        for fold, (tr_idx, val_idx) in enumerate(cv_splits):
            mlp_model, _ = train_mlp_model(
                X_train=X_mlp[tr_idx],
                y_train=y_dev[tr_idx],
                groups_train=groups_dev[tr_idx],
                class_weights=w_map_dev,
                classes=classes,
                lr=combo["lr"],
                dropout=combo["dropout"],
                batch_size=2048,
                max_epochs=30,
                patience=5,
                seed=seed + fold,
            )
            # Eval on val_idx
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            mlp_model.eval()
            with torch.no_grad():
                val_t = torch.tensor(X_mlp[val_idx], dtype=torch.float32).to(device)
                logits = mlp_model(val_t)
                preds = torch.argmax(logits, dim=1).cpu().numpy()
            fold_f1s.append(f1_score(y_dev_idx[val_idx], preds, average="macro"))

        mean_f1 = float(np.mean(fold_f1s))
        print(f"  MLP combo {combo}: mean Macro-F1 = {mean_f1:.4f}")
        if mean_f1 > best_mlp_score:
            best_mlp_score = mean_f1
            best_mlp_params = combo

    best_results["mlp"] = best_mlp_params
    print(f"[HPO] Best MLP: score={best_mlp_score:.4f}, params={best_mlp_params}")

    # =========================================================================
    # 5. CLASS-BALANCED GRID ON TUNED LIGHTGBM (beta* and (beta**, s*))
    # =========================================================================
    print("\n[HPO] Running Class-Balanced (CB & CB_POW) grid on tuned LightGBM...")
    beta_candidates = [0.99, 0.999, 0.9999]
    s_candidates = [1.0, 1.25, 1.5]

    # Grid 1: beta with s = 1.0 -> beta*
    best_beta_star = 0.999
    best_beta_f1 = -1.0

    for b in beta_candidates:
        fold_f1s = []
        for fold, (tr_idx, val_idx) in enumerate(cv_splits):
            w_map_cb = class_weight_map(y_dev[tr_idx], scheme="cb", beta=b, s=1.0)
            sw_cb = sample_weights(y_dev[tr_idx], w_map_cb)

            clf = lgb.LGBMClassifier(
                n_estimators=best_lgb_params["n_estimators"],
                num_leaves=best_lgb_params["num_leaves"],
                max_depth=best_lgb_params["max_depth"],
                learning_rate=best_lgb_params["learning_rate"],
                min_child_samples=best_lgb_params["min_child_samples"],
                colsample_bytree=best_lgb_params["feature_fraction"],
                subsample=best_lgb_params["bagging_fraction"],
                subsample_freq=1 if best_lgb_params["bagging_fraction"] < 1.0 else 0,
                reg_lambda=best_lgb_params["lambda_l2"],
                random_state=seed + fold,
                deterministic=True,
                force_col_wise=True,
                n_jobs=4,
                verbose=-1,
            )
            clf.fit(
                X_tree[tr_idx],
                y_dev_idx[tr_idx],
                sample_weight=sw_cb,
                categorical_feature=cat_indices if cat_indices else "auto",
            )
            val_preds = clf.predict(X_tree[val_idx])
            fold_f1s.append(f1_score(y_dev_idx[val_idx], val_preds, average="macro"))

        mean_f1 = float(np.mean(fold_f1s))
        print(f"  CB beta={b}, s=1.0: mean Macro-F1 = {mean_f1:.4f}")
        # Prefer b=0.999 on ties
        if mean_f1 > best_beta_f1 + 1e-5 or (abs(mean_f1 - best_beta_f1) <= 1e-5 and b == 0.999):
            best_beta_f1 = mean_f1
            best_beta_star = b

    # Grid 2: (beta, s) -> (beta**, s*)
    best_beta_pow = 0.999
    best_s_pow = 1.0
    best_pow_f1 = -1.0

    for b in beta_candidates:
        for s_val in s_candidates:
            fold_f1s = []
            for fold, (tr_idx, val_idx) in enumerate(cv_splits):
                w_map_cb = class_weight_map(y_dev[tr_idx], scheme="cb_pow", beta=b, s=s_val)
                sw_cb = sample_weights(y_dev[tr_idx], w_map_cb)

                clf = lgb.LGBMClassifier(
                    n_estimators=best_lgb_params["n_estimators"],
                    num_leaves=best_lgb_params["num_leaves"],
                    max_depth=best_lgb_params["max_depth"],
                    learning_rate=best_lgb_params["learning_rate"],
                    min_child_samples=best_lgb_params["min_child_samples"],
                    colsample_bytree=best_lgb_params["feature_fraction"],
                    subsample=best_lgb_params["bagging_fraction"],
                    subsample_freq=1 if best_lgb_params["bagging_fraction"] < 1.0 else 0,
                    reg_lambda=best_lgb_params["lambda_l2"],
                    random_state=seed + fold,
                    deterministic=True,
                    force_col_wise=True,
                    n_jobs=4,
                    verbose=-1,
                )
                clf.fit(
                    X_tree[tr_idx],
                    y_dev_idx[tr_idx],
                    sample_weight=sw_cb,
                    categorical_feature=cat_indices if cat_indices else "auto",
                )
                val_preds = clf.predict(X_tree[val_idx])
                fold_f1s.append(f1_score(y_dev_idx[val_idx], val_preds, average="macro"))

            mean_f1 = float(np.mean(fold_f1s))
            print(f"  CB_POW beta={b}, s={s_val}: mean Macro-F1 = {mean_f1:.4f}")
            # Ties: prefer smaller s, then beta = 0.999
            is_better = mean_f1 > best_pow_f1 + 1e-5
            is_tie = abs(mean_f1 - best_pow_f1) <= 1e-5
            if is_better:
                best_pow_f1 = mean_f1
                best_beta_pow = b
                best_s_pow = s_val
            elif is_tie:
                if s_val < best_s_pow or (s_val == best_s_pow and b == 0.999):
                    best_pow_f1 = mean_f1
                    best_beta_pow = b
                    best_s_pow = s_val

    best_results["cb"] = {"beta": best_beta_star, "s": 1.0}
    best_results["cb_pow"] = {"beta": best_beta_pow, "s": best_s_pow}
    print(f"[HPO] Frozen CB: beta*={best_beta_star}")
    print(f"[HPO] Frozen CB_POW: (beta**={best_beta_pow}, s*={best_s_pow})")

    # Save to hpo_best.json
    final_output = {
        "best_hyperparameters": best_results,
        "all_trials": all_trials,
    }
    with open(out_path / "hpo_best.json", "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    print(f"\n[HPO] Finished! Saved hpo_best.json to {out_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HPO Tuning on Development Set")
    parser.add_argument("--processed_dir", type=str, required=True, help="Directory with X.parquet, y.npy, splits.npz")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for hpo_best.json")
    parser.add_argument("--n_trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    tune_dataset(
        processed_dir=args.processed_dir,
        out_dir=args.out_dir,
        n_trials=args.n_trials,
        seed=args.seed,
    )

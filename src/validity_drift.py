"""
src/validity_drift.py - Conformal Validity, Theory Verification, and Drift/Recalibration Study
Implements Step 9 of the pre-registered pipeline (RQ5).
9.1 Exchangeable validity: pooled Clopper-Pearson CIs across repetitions on UNSW-random, CICIoT2023, Edge-IIoTset.
9.2 Theory check: Beta-Binomial Monte Carlo draw simulation overlay.
9.3 UNSW-official drift diagnosis: domain classifier 5-fold AUC, two-sample KS statistics,
    and empirical recalibration experiment (m in {100, 250, 500, 1000, 2000, 5000}).
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import ks_2samp
from statsmodels.stats.proportion import proportion_confint
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score

from src.common import gate_threshold, compute_metrics
from src.models import TabularPreprocessor

ALPHA_GRID = [0.001, 0.005, 0.01, 0.02, 0.05]
RULES = ["percentile", "conformal", "pac"]
RECAL_M_VALS = [100, 250, 500, 1000, 2000, 5000]


def run_validity_drift(
    results_dir: str,
    processed_dir: str,
    out_dir: str,
):
    res_path = Path(results_dir)
    proc_path = Path(processed_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("[Validity & Drift] Executing RQ5 Study...")

    # =========================================================================
    # 9.1 EXCHANGEABLE VALIDITY & POOLED CLOPPER-PEARSON CIs (+ DRIFTED UNSW)
    # =========================================================================
    exchangeable_datasets = ["unsw_random", "ciciot", "edge"]
    all_validity_datasets = ["unsw_random", "ciciot", "edge", "unsw_official"]
    validity_records = []

    for ds in all_validity_datasets:
        gate_file = res_path / ds / "gate.csv"
        if not gate_file.exists():
            print(f"Skipping {ds}: gate.csv not found at {gate_file}")
            continue

        df_gate = pd.read_csv(gate_file)
        # Filter to flat LightGBM-cb
        sub = df_gate[
            (df_gate["learner"] == "LightGBM") &
            (df_gate["topology"] == "flat") &
            (df_gate["weighting"] == "cb")
        ].copy()

        if sub.empty:
            continue

        proto_label = "drifted" if ds == "unsw_official" else "exchangeable"
        # Group by rule, alpha, and repetition (runs 0-4 = rep 0, runs 5-9 = rep 1)
        sub["rep"] = sub["run_id"] // 5
        for (rule, alpha, rep), grp in sub.groupby(["rule", "alpha", "rep"]):
            if len(grp) >= 3 and grp["feasible"].all():
                pooled_fp = int(grp["fp"].sum())
                pooled_n = int(grp["n_benign_test"].sum())
                if pooled_n > 0:
                    realized_fpr = pooled_fp / pooled_n
                    ci_lo, ci_hi = proportion_confint(pooled_fp, pooled_n, alpha=0.05, method="beta")
                    validity_records.append({
                        "dataset": ds,
                        "protocol": proto_label,
                        "rule": rule,
                        "alpha": alpha,
                        "rep": rep,
                        "pooled_fp": pooled_fp,
                        "pooled_n": pooled_n,
                        "realized_fpr": realized_fpr,
                        "ci_lower": ci_lo,
                        "ci_upper": ci_hi,
                        "consistent_with_alpha": ci_lo <= alpha,
                    })

    df_validity = pd.DataFrame(validity_records)
    df_validity.to_csv(out_path / "validity_exchangeable.csv", index=False)
    print(f"[Validity & Drift] Saved exchangeable validity records ({len(df_validity)} rows).")

    # =========================================================================
    # 9.2 THEORY CHECK (Beta-Binomial Simulation)
    # =========================================================================
    theory_records = []
    rng_th = np.random.default_rng(2026)

    for ds in exchangeable_datasets:
        gate_file = res_path / ds / "gate.csv"
        if not gate_file.exists():
            continue
        df_gate = pd.read_csv(gate_file)
        sub = df_gate[
            (df_gate["learner"] == "LightGBM") &
            (df_gate["topology"] == "flat") &
            (df_gate["weighting"] == "cb") &
            (df_gate["rule"] == "conformal") &
            (df_gate["alpha"] == 0.01) &
            (df_gate["feasible"] == True)
        ]
        if sub.empty:
            continue

        # Use median n, k, n_test across runs
        med_n = int(sub["n_cal_benign"].median())
        med_k = int(sub["k"].median())
        med_n_te = int(sub["n_benign_test"].median())

        # Simulate 100,000 draws: F ~ Beta(n + 1 - k, k), FP ~ Binomial(n_te, F)
        draws_F = rng_th.beta(med_n + 1 - med_k, med_k, size=100_000)
        draws_FP = rng_th.binomial(med_n_te, draws_F)
        sim_fpr = draws_FP / med_n_te

        obs_fpr = (sub["fp"] / sub["n_benign_test"]).to_numpy()

        theory_records.append({
            "dataset": ds,
            "alpha": 0.01,
            "n_cal": med_n,
            "k_rank": med_k,
            "n_test_benign": med_n_te,
            "sim_mean_fpr": float(np.mean(sim_fpr)),
            "sim_q05": float(np.percentile(sim_fpr, 5)),
            "sim_q95": float(np.percentile(sim_fpr, 95)),
            "obs_mean_fpr": float(np.mean(obs_fpr)),
            "obs_min_fpr": float(np.min(obs_fpr)),
            "obs_max_fpr": float(np.max(obs_fpr)),
        })

    df_theory = pd.DataFrame(theory_records)
    df_theory.to_csv(out_path / "theory_check.csv", index=False)
    print(f"[Validity & Drift] Saved theoretical Beta-Binomial audit records.")

    # =========================================================================
    # 9.3 UNSW-OFFICIAL DRIFT DIAGNOSIS & RECALIBRATION EXPERIMENT
    # =========================================================================
    unsw_off_dir = proc_path / "unsw_official"
    if not (unsw_off_dir / "X_train.parquet").exists() and (proc_path / "unsw" / "unsw_official" / "X_train.parquet").exists():
        unsw_off_dir = proc_path / "unsw" / "unsw_official"

    unsw_rand_dir = proc_path / "unsw_random"
    if not (unsw_rand_dir / "X.parquet").exists() and (proc_path / "unsw" / "unsw_random" / "X.parquet").exists():
        unsw_rand_dir = proc_path / "unsw" / "unsw_random"

    if (unsw_off_dir / "X_train.parquet").exists() and (unsw_off_dir / "X_test.parquet").exists():
        print("\n[Validity & Drift] Running UNSW-official domain drift diagnosis...")
        X_tr = pd.read_parquet(unsw_off_dir / "X_train.parquet")
        y_tr = np.load(unsw_off_dir / "y_train.npy", allow_pickle=True)
        X_te = pd.read_parquet(unsw_off_dir / "X_test.parquet")
        y_te = np.load(unsw_off_dir / "y_test.npy", allow_pickle=True)

        # Benign subsets only
        X_b_tr = X_tr[y_tr == "Benign"].copy()
        X_b_te = X_te[y_te == "Benign"].copy()

        # Two-sample Kolmogorov-Smirnov test on all numeric features
        ks_stats = []
        num_cols = [c for c in X_b_tr.columns if pd.api.types.is_numeric_dtype(X_b_tr[c])]
        for col in num_cols:
            v_tr = X_b_tr[col].dropna().values
            v_te = X_b_te[col].dropna().values
            stat, pval = ks_2samp(v_tr, v_te)
            ks_stats.append({"feature": col, "ks_statistic": float(stat), "p_value": float(pval)})

        df_ks = pd.DataFrame(ks_stats).sort_values("ks_statistic", ascending=False)
        top10_ks = df_ks.head(10).to_dict(orient="records")

        # Domain Classifier (Train Benign vs Test Benign)
        print("[Validity & Drift] Training domain classifier to measure covariate shift...")
        X_domain = pd.concat([X_b_tr, X_b_te], ignore_index=True)
        y_domain = np.concatenate([np.zeros(len(X_b_tr), dtype=int), np.ones(len(X_b_te), dtype=int)])

        cat_cols = [c for c in X_domain.columns if not pd.api.types.is_numeric_dtype(X_domain[c])]
        prep_domain = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=2026).fit(X_domain)
        X_dom_t, feat_names = prep_domain.transform_tree(X_domain)
        cat_idx = [feat_names.index(c) for c in cat_cols if c in feat_names]

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
        auc_scores = []
        for tr_i, val_i in skf.split(X_dom_t, y_domain):
            clf = lgb.LGBMClassifier(random_state=2026, n_jobs=4, verbose=-1)
            clf.fit(X_dom_t[tr_i], y_domain[tr_i], categorical_feature=cat_idx if cat_idx else "auto")
            preds = clf.predict_proba(X_dom_t[val_i])[:, 1]
            auc_scores.append(roc_auc_score(y_domain[val_i], preds))

        mean_official_auc = float(np.mean(auc_scores))
        print(f"  UNSW-official domain classifier 5-fold ROC-AUC: {mean_official_auc:.4f} (drift severity)")

        # Control on UNSW-random
        mean_random_auc = 0.50
        if (unsw_rand_dir / "X.parquet").exists():
            X_rand = pd.read_parquet(unsw_rand_dir / "X.parquet")
            y_rand = np.load(unsw_rand_dir / "y.npy", allow_pickle=True)
            splits_rand = np.load(unsw_rand_dir / "splits.npz")
            tr0 = splits_rand["run0_train"]
            cal0 = splits_rand["run0_cal"]

            X_b_tr0 = X_rand.iloc[tr0][y_rand[tr0] == "Benign"]
            X_b_cal0 = X_rand.iloc[cal0][y_rand[cal0] == "Benign"]

            X_dom_ctrl = pd.concat([X_b_tr0, X_b_cal0], ignore_index=True)
            y_dom_ctrl = np.concatenate([np.zeros(len(X_b_tr0), dtype=int), np.ones(len(X_b_cal0), dtype=int)])

            prep_ctrl = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=2026).fit(X_dom_ctrl)
            X_ctrl_t, feat_ctrl = prep_ctrl.transform_tree(X_dom_ctrl)
            cat_idx_c = [feat_ctrl.index(c) for c in cat_cols if c in feat_ctrl]

            auc_ctrl_list = []
            for tr_i, val_i in skf.split(X_ctrl_t, y_dom_ctrl):
                clf = lgb.LGBMClassifier(random_state=2026, n_jobs=4, verbose=-1)
                clf.fit(X_ctrl_t[tr_i], y_dom_ctrl[tr_i], categorical_feature=cat_idx_c if cat_idx_c else "auto")
                preds = clf.predict_proba(X_ctrl_t[val_i])[:, 1]
                auc_ctrl_list.append(roc_auc_score(y_dom_ctrl[val_i], preds))
            mean_random_auc = float(np.mean(auc_ctrl_list))
            print(f"  UNSW-random control domain classifier ROC-AUC: {mean_random_auc:.4f}")

        drift_diag = {
            "unsw_official_domain_auc": mean_official_auc,
            "unsw_random_control_domain_auc": mean_random_auc,
            "top10_ks_features": top10_ks,
        }
        with open(out_path / "drift_diag.json", "w", encoding="utf-8") as f:
            json.dump(drift_diag, f, indent=2)

        # ---------------------------------------------------------------------
        # Recalibration Experiment
        # ---------------------------------------------------------------------
        print("\n[Validity & Drift] Executing recalibration experiment under drift...")
        # Train flat LightGBM-cb on official training file
        w_map_off = {"Benign": 1.0}  # default
        # Preprocessor for official train
        prep_off = TabularPreprocessor(cat_cols, num_cols, for_mlp=False, seed=2026).fit(X_tr)
        X_tr_t, feat_names_off = prep_off.transform_tree(X_tr)
        X_te_t, _ = prep_off.transform_tree(X_te)
        cat_idx_off = [feat_names_off.index(c) for c in cat_cols if c in feat_names_off]

        classes_off = sorted(list(np.unique(y_tr)))
        rare_classes_off = [c for c in classes_off if c != "Benign" and (y_tr == c).sum() / (y_tr != "Benign").sum() < 0.02]

        from src.common import class_weight_map, sample_weights
        from src.models import train_lgbm

        hpo_file = proc_path.parent / "hpo" / "unsw_random" / "hpo_best.json"
        if not hpo_file.exists():
            hpo_file = Path("data/hpo/unsw_random/hpo_best.json")
        best_lgb = {}
        beta_val = 0.9999
        if hpo_file.exists():
            with open(hpo_file, "r") as f:
                hpo_data = json.load(f)
            hp_root = hpo_data.get("best_hyperparameters", hpo_data)
            best_lgb = hp_root.get("lgbm", {})
            beta_val = hp_root.get("cb", {}).get("beta", 0.9999)
            print(f"  Loaded frozen HPO parameters for LightGBM (beta={beta_val}): {best_lgb}")

        w_map_off = class_weight_map(y_tr, scheme="cb", beta=beta_val, s=1.0)
        sw_off = sample_weights(y_tr, w_map_off)

        clf_off, _ = train_lgbm(
            X_tr_t, y_tr, classes_off, sw_off, cat_idx_off,
            params=best_lgb, seed=10000,
        )

        P_te_full = clf_off.predict_proba(X_te_t)
        benign_col = classes_off.index("Benign")
        S_te_full = 1.0 - P_te_full[:, benign_col]

        b_indices = np.where(y_te == "Benign")[0]
        att_indices = np.where(y_te != "Benign")[0]
        n_b_total = len(b_indices)

        recal_records = []
        for perm in range(20):
            rng_p = np.random.default_rng(100 + perm)
            perm_b = rng_p.permutation(b_indices)

            for m in RECAL_M_VALS:
                if m >= n_b_total - 100:
                    continue
                cal_sub_idx = perm_b[:m]
                eval_b_idx = perm_b[m:]
                eval_idx = np.concatenate([eval_b_idx, att_indices])

                cal_scores = S_te_full[cal_sub_idx]
                eval_scores = S_te_full[eval_idx]
                eval_y = y_te[eval_idx]
                eval_P = P_te_full[eval_idx]

                for alpha in ALPHA_GRID:
                    q, k, feasible = gate_threshold(cal_scores, alpha=alpha, rule="conformal")
                    if not feasible or q is None:
                        continue

                    fp = int(np.sum((eval_y == "Benign") & (eval_scores > q)))
                    n_b_eval = len(eval_b_idx)
                    realized_fpr = fp / n_b_eval if n_b_eval > 0 else 0.0

                    # Preds on eval
                    flagged = eval_scores > q
                    eval_preds = np.full(len(eval_y), "Benign", dtype=object)
                    if np.any(flagged):
                        att_sub_P = eval_P[flagged][:, [classes_off.index(c) for c in classes_off if c != "Benign"]]
                        att_cls = [c for c in classes_off if c != "Benign"]
                        best_att = np.argmax(att_sub_P, axis=1)
                        eval_preds[flagged] = [att_cls[i] for i in best_att]

                    m_dict, _ = compute_metrics(eval_y, eval_preds, classes_off, rare_classes_off)
                    rare_f1 = m_dict["rare_macro_f1"]

                    recal_records.append({
                        "run_id": 0,
                        "perm": perm,
                        "m": m,
                        "alpha": alpha,
                        "q": q,
                        "fp": fp,
                        "n_benign_eval": n_b_eval,
                        "realized_fpr": realized_fpr,
                        "rare_macro_f1": rare_f1,
                    })

        df_recal = pd.DataFrame(recal_records)
        df_recal.to_csv(out_path / "recal.csv", index=False)
        print(f"[Validity & Drift] Recalibration study finished! Logged {len(df_recal)} records to recal.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validity & Drift Study")
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--processed_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    run_validity_drift(
        results_dir=args.results_dir,
        processed_dir=args.processed_dir,
        out_dir=args.out_dir,
    )

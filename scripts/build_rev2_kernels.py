"""Build 3 parallel Kaggle CPU kernels to resolve all empirical, HPO, hygiene, conformal, ablation, and cost items from the 12-round peer review."""
import ast
import json
from pathlib import Path

OWNER = "amirhosseinthefathi"
KERNELS_DIR = Path("kaggle_deploy/kernels")

ALL_KERNEL_SOURCES = [
    f"{OWNER}/prep-botiot",
    f"{OWNER}/prep-unsw",
    f"{OWNER}/prep-edge",
    f"{OWNER}/prep-ciciot",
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

K1_CORE_CELL2 = r'''import json
import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from src.common import (
    class_weight_map, sample_weights, gate_threshold,
    compute_metrics, make_unsw_official_runs,
)
from src.models import (
    TabularPreprocessor, train_lgbm, train_xgboost, train_random_forest,
    train_smote_lgbm, train_balanced_random_forest,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
ALPHA_GRID = [0.001, 0.005, 0.01, 0.02, 0.05]
RULES = ["percentile", "conformal", "pac"]
ASSIGNMENTS = ["A0", "A1", "A2"]

# =====================================================================
# 1. Q2: Regenerate missing 7__run7__lgbm__flat__cb__cic_iat.npz
# =====================================================================
print("=== [1/4] Generating missing 7__run7__lgbm__flat__cb__cic_iat.npz ===", flush=True)
p_ci = find_dir("ciciot", "splits.npz")
h_ci = find_dir("ciciot", "hpo_best.json")
rep_ci = json.loads((p_ci / "dataset_report.json").read_text())
hp_ci = json.loads((h_ci / "hpo_best.json").read_text()).get("best_hyperparameters", {})
cb_beta_ci = hp_ci.get("cb", {"beta": 0.9999}).get("beta", 0.9999)
rare_ci = rep_ci["rare_classes"]

X_ci_iat = pd.read_parquet(p_ci / "X_iat.parquet")
y_ci = np.load(p_ci / "y.npy", allow_pickle=True)
sp_ci = np.load(p_ci / "splits.npz")
cls_ci = sorted(list(np.unique(y_ci)))
att_ci = [c for c in cls_ci if c != "Benign"]
b_ci = cls_ci.index("Benign")
att_cols_ci = [cls_ci.index(c) for c in att_ci]

rid = 7
seed = 10_000 + rid
tr_i, cal_i, te_i = sp_ci[f"run{rid}_train"], sp_ci[f"run{rid}_cal"], sp_ci[f"run{rid}_test"]
cat_c = [c for c in X_ci_iat.columns if not pd.api.types.is_numeric_dtype(X_ci_iat[c])]
num_c = [c for c in X_ci_iat.columns if pd.api.types.is_numeric_dtype(X_ci_iat[c])]
prep = TabularPreprocessor(cat_c, num_c, for_mlp=False, seed=seed).fit(X_ci_iat.iloc[tr_i].reset_index(drop=True))
X_tr_t, fn = prep.transform_tree(X_ci_iat.iloc[tr_i].reset_index(drop=True))
X_cal_t, _ = prep.transform_tree(X_ci_iat.iloc[cal_i].reset_index(drop=True))
X_te_t, _ = prep.transform_tree(X_ci_iat.iloc[te_i].reset_index(drop=True))
c_idx = [fn.index(c) for c in cat_c if c in fn]
y_tr, y_cal, y_te = y_ci[tr_i], y_ci[cal_i], y_ci[te_i]
sw = sample_weights(y_tr, class_weight_map(y_tr, scheme="cb", beta=cb_beta_ci))
clf, _ = train_lgbm(X_tr_t, y_tr, cls_ci, sw, c_idx, params=hp_ci["lgbm"], seed=seed)
P_cal = clf.predict_proba(X_cal_t)
P_te = clf.predict_proba(X_te_t)
cal_scores = 1.0 - P_cal[y_cal == "Benign", b_ci]
te_scores = 1.0 - P_te[:, b_ci]

npz_dict = {"labels": np.array(cls_ci, dtype=object)}
pred_r0 = np.array([cls_ci[i] for i in np.argmax(P_te, axis=1)], dtype=object)
_, cm_r0 = compute_metrics(y_te, pred_r0, cls_ci, rare_ci)
npz_dict["R0__0.0__A0"] = cm_r0
from src.common import compute_tau_map, tune_logit_adjustment_t, assign_attack_type
att_tr_m = y_tr != "Benign"
att_cnt = pd.Series(y_tr[att_tr_m]).value_counts().to_dict()
pi_map = {c: (att_cnt.get(c, 1e-6) / max(int(att_tr_m.sum()), 1)) for c in att_ci}
tau_map = compute_tau_map(P_cal, y_cal, cls_ci, rare_ci)
att_cal_m = y_cal != "Benign"
best_t = tune_logit_adjustment_t(P_cal[att_cal_m][:, att_cols_ci], y_cal[att_cal_m], att_ci, pi_map)
P_te_att = P_te[:, att_cols_ci]

for rule in RULES:
    for al in ALPHA_GRID:
        q, _, feas = gate_threshold(cal_scores, alpha=al, rule=rule)
        if feas and q is not None:
            flg = te_scores > q
            for asn in ASSIGNMENTS:
                yp = np.full(len(y_te), "Benign", dtype=object)
                if np.any(flg):
                    yp[flg] = assign_attack_type(
                        P_te_att[flg], att_ci, asn,
                        tau_map=tau_map if asn == "A1" else None,
                        logit_t=best_t if asn == "A2" else 0.0,
                        pi_map=pi_map if asn == "A2" else None,
                    )
                _, cm = compute_metrics(y_te, yp, cls_ci, rare_ci)
                npz_dict[f"{rule}__{al}__{asn}"] = cm
np.savez_compressed("/kaggle/working/7__run7__lgbm__flat__cb__cic_iat.npz", **npz_dict)
print("Saved /kaggle/working/7__run7__lgbm__flat__cb__cic_iat.npz", flush=True)

# =====================================================================
# 2. M3 / A7: Per-Scheme HPO (none vs cb optimizing rare_macro_f1) on unsw_random & ciciot
# =====================================================================
print("=== [2/4] Per-Scheme HPO (M3 / A7) on unsw_random & ciciot ===", flush=True)
per_scheme_params = {}
per_scheme_rows = []

for ds_kw, ds_name in [("unsw_random", "unsw_random"), ("ciciot", "ciciot")]:
    p_d = find_dir(ds_kw, "splits.npz")
    h_d = find_dir(ds_kw, "hpo_best.json")
    rep_d = json.loads((p_d / "dataset_report.json").read_text())
    hp_d = json.loads((h_d / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    cb_b = hp_d.get("cb", {"beta": 0.999}).get("beta", 0.999)
    rare_d = rep_d["rare_classes"]

    X_df = pd.read_parquet(p_d / "X.parquet")
    y_all = np.load(p_d / "y.npy", allow_pickle=True)
    g_all = np.load(p_d / "groups.npy")
    sp_d = np.load(p_d / "splits.npz")
    cls_d = sorted(list(np.unique(y_all)))
    b_d = cls_d.index("Benign")
    dev_i = sp_d["dev"]

    X_dev = X_df.iloc[dev_i].reset_index(drop=True)
    y_dev = y_all[dev_i]
    g_dev = g_all[dev_i]
    cat_d = [c for c in X_dev.columns if not pd.api.types.is_numeric_dtype(X_dev[c])]
    num_d = [c for c in X_dev.columns if pd.api.types.is_numeric_dtype(X_dev[c])]
    prep_dev = TabularPreprocessor(cat_d, num_d, for_mlp=False, seed=42).fit(X_dev)
    X_dev_t, fn_dev = prep_dev.transform_tree(X_dev)
    c_dev = [fn_dev.index(c) for c in cat_d if c in fn_dev]
    c2i = {c: i for i, c in enumerate(cls_d)}
    y_dev_i = np.array([c2i[c] for c in y_dev], dtype=np.int32)
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    cv_sp = list(sgkf.split(X_dev_t, y_dev_i, g_dev))

    per_scheme_params[ds_name] = {}
    for w_scheme in ["none", "cb"]:
        def obj(trial):
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "max_depth": trial.suggest_int("max_depth", 4, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
                "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
                "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
                "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
                "n_estimators": 300,
            }
            scores, best_iters = [], []
            for tr_f, va_f in cv_sp:
                w_m = class_weight_map(y_dev[tr_f], scheme=w_scheme, beta=cb_b if w_scheme == "cb" else None)
                sw_f = sample_weights(y_dev[tr_f], w_m)
                clf_f = lgb.LGBMClassifier(
                    **params, objective="multiclass", num_class=len(cls_d),
                    random_state=42, n_jobs=4, verbose=-1,
                )
                clf_f.fit(
                    X_dev_t[tr_f], y_dev_i[tr_f], sample_weight=sw_f,
                    categorical_feature=c_dev if c_dev else "auto",
                    eval_set=[(X_dev_t[va_f], y_dev_i[va_f])],
                    callbacks=[lgb.early_stopping(25, verbose=False)],
                )
                bi = int(getattr(clf_f, "best_iteration_", params["n_estimators"]) or params["n_estimators"])
                P_va = clf_f.predict_proba(X_dev_t[va_f])
                yp_va = np.array([cls_d[i] for i in np.argmax(P_va, axis=1)], dtype=object)
                m_va, _ = compute_metrics(y_dev[va_f], yp_va, cls_d, rare_d)
                scores.append(m_va["rare_macro_f1"])
                best_iters.append(bi)
            trial.set_user_attr("best_iters", best_iters)
            return float(np.mean(scores))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(obj, n_trials=20)
        bp = dict(study.best_params)
        bp["n_estimators"] = int(np.median(study.best_trial.user_attrs["best_iters"]))
        per_scheme_params[ds_name][w_scheme] = bp
        print(f"  [{ds_name} | {w_scheme}] tuned rare_macro_f1={study.best_value:.4f}, n_est={bp['n_estimators']}", flush=True)

        # Evaluate 10 runs with per-scheme HPO
        for rid in range(10):
            s_r = 10_000 + rid
            tr_i, cal_i, te_i = sp_d[f"run{rid}_train"], sp_d[f"run{rid}_cal"], sp_d[f"run{rid}_test"]
            pr_r = TabularPreprocessor(cat_d, num_d, for_mlp=False, seed=s_r).fit(X_df.iloc[tr_i].reset_index(drop=True))
            Xtr_r, fn_r = pr_r.transform_tree(X_df.iloc[tr_i].reset_index(drop=True))
            Xca_r, _ = pr_r.transform_tree(X_df.iloc[cal_i].reset_index(drop=True))
            Xte_r, _ = pr_r.transform_tree(X_df.iloc[te_i].reset_index(drop=True))
            ci_r = [fn_r.index(c) for c in cat_d if c in fn_r]
            ytr_r, yca_r, yte_r = y_all[tr_i], y_all[cal_i], y_all[te_i]
            sw_r = sample_weights(ytr_r, class_weight_map(ytr_r, scheme=w_scheme, beta=cb_b if w_scheme == "cb" else None))
            clf_r, _ = train_lgbm(Xtr_r, ytr_r, cls_d, sw_r, ci_r, params=bp, seed=s_r)
            Pca_r, Pte_r = clf_r.predict_proba(Xca_r), clf_r.predict_proba(Xte_r)
            q_r, _, feas_r = gate_threshold(1.0 - Pca_r[yca_r == "Benign", b_d], alpha=0.01, rule="conformal")
            sc_te = 1.0 - Pte_r[:, b_d]
            yp_r = np.full(len(yte_r), "Benign", dtype=object)
            flg = sc_te > q_r
            if np.any(flg):
                att_c = [c for c in cls_d if c != "Benign"]
                att_i = [cls_d.index(c) for c in att_c]
                yp_r[flg] = np.array([att_c[i] for i in np.argmax(Pte_r[flg][:, att_i], axis=1)], dtype=object)
            met_r, _ = compute_metrics(yte_r, yp_r, cls_d, rare_d)
            per_scheme_rows.append({
                "dataset": ds_name, "weighting": w_scheme, "run_id": rid,
                "rare_macro_f1": met_r["rare_macro_f1"], "rare_macro_recall": met_r["rare_macro_recall"],
                "benign_fpr": met_r["benign_fpr"], "macro_f1_all": met_r["macro_f1_all"], "mcc": met_r["mcc"],
            })

Path("/kaggle/working/rev2_per_scheme_hpo_params.json").write_text(json.dumps(per_scheme_params, indent=2))
pd.DataFrame(per_scheme_rows).to_csv("/kaggle/working/rev2_per_scheme_hpo.csv", index=False)
print("Saved rev2_per_scheme_hpo.csv", flush=True)

# =====================================================================
# 3. A1 / M4 / H4: UNSW-Official Clean-HPO Full (5 splits x 2 seeds) + Overlap-Purged
# =====================================================================
print("=== [3/4] UNSW-Official Clean-HPO Full & 10.4%-Overlap-Purged ===", flush=True)
p_off = find_dir("unsw_official", "X_train.parquet")
rep_off = json.loads((p_off / "dataset_report.json").read_text())
rare_off = rep_off["rare_classes"]
X_tr_off = pd.read_parquet(p_off / "X_train.parquet")
X_te_off = pd.read_parquet(p_off / "X_test.parquet")
y_tr_off = np.load(p_off / "y_train.npy", allow_pickle=True)
y_te_off = np.load(p_off / "y_test.npy", allow_pickle=True)
g_tr_off = np.load(p_off / "groups_train.npy")
cls_off = sorted(list(np.unique(y_tr_off)))
b_off = cls_off.index("Benign")
att_off = [c for c in cls_off if c != "Benign"]
att_cols_off = [cls_off.index(c) for c in att_off]

# Identify exact feature-identical test-in-train overlap rows (M4)
tr_hashes = set(pd.util.hash_pandas_object(X_tr_off, index=False).values)
te_hashes = pd.util.hash_pandas_object(X_te_off, index=False).values
non_overlap_mask = np.array([h not in tr_hashes for h in te_hashes], dtype=bool)
print(f"  UNSW-official overlap: {(~non_overlap_mask).sum()}/{len(non_overlap_mask)} ({100*(~non_overlap_mask).mean():.2f}%)", flush=True)

# Clean train-only HPO (30 trials LightGBM + XGB + RF)
cat_o = [c for c in X_tr_off.columns if not pd.api.types.is_numeric_dtype(X_tr_off[c])]
num_o = [c for c in X_tr_off.columns if pd.api.types.is_numeric_dtype(X_tr_off[c])]
# Carve 10% train-only dev
sgkf_dev = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=77)
_, dev_idx_o = next(sgkf_dev.split(X_tr_off, y_tr_off, g_tr_off))
X_dev_o = X_tr_off.iloc[dev_idx_o].reset_index(drop=True)
y_dev_o = y_tr_off[dev_idx_o]
g_dev_o = g_tr_off[dev_idx_o]
prep_do = TabularPreprocessor(cat_o, num_o, for_mlp=False, seed=77).fit(X_dev_o)
Xd_t, fn_do = prep_do.transform_tree(X_dev_o)
cd_o = [fn_do.index(c) for c in cat_o if c in fn_do]
cv_o = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=77).split(Xd_t, y_dev_o, g_dev_o))

c2i_o = {c: i for i, c in enumerate(cls_off)}
y_dev_oi = np.array([c2i_o[c] for c in y_dev_o], dtype=np.int32)

def tune_lgbm_o():
    def obj(t):
        p = {
            "num_leaves": t.suggest_int("num_leaves", 15, 127),
            "max_depth": t.suggest_int("max_depth", 4, 12),
            "learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "min_child_samples": t.suggest_int("min_child_samples", 10, 100),
            "feature_fraction": t.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": t.suggest_float("bagging_fraction", 0.6, 1.0),
            "lambda_l2": t.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
            "n_estimators": 300,
        }
        scs, bis = [], []
        for trf, vaf in cv_o:
            swf = sample_weights(y_dev_o[trf], class_weight_map(y_dev_o[trf], scheme="balanced"))
            cf = lgb.LGBMClassifier(
                **p, objective="multiclass", num_class=len(cls_off),
                random_state=77, n_jobs=4, verbose=-1,
            )
            cf.fit(
                Xd_t[trf], y_dev_oi[trf], sample_weight=swf,
                categorical_feature=cd_o if cd_o else "auto",
                eval_set=[(Xd_t[vaf], y_dev_oi[vaf])],
                callbacks=[lgb.early_stopping(25, verbose=False)],
            )
            bi = int(getattr(cf, "best_iteration_", p["n_estimators"]) or p["n_estimators"])
            Pva = cf.predict_proba(Xd_t[vaf])
            m, _ = compute_metrics(y_dev_o[vaf], np.array([cls_off[i] for i in np.argmax(Pva, axis=1)], dtype=object), cls_off, rare_off)
            scs.append(m["macro_f1_all"]); bis.append(bi)
        t.set_user_attr("bi", bis)
        return float(np.mean(scs))
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=77))
    st.optimize(obj, n_trials=25)
    bp = dict(st.best_params); bp["n_estimators"] = int(np.median(st.best_trial.user_attrs["bi"]))
    return bp

hp_lgb_o = tune_lgbm_o()
hp_hpo_rand = json.loads((find_dir("unsw_random", "hpo_best.json") / "hpo_best.json").read_text()).get("best_hyperparameters", {})
cb_beta_o = hp_hpo_rand.get("cb", {"beta": 0.9999}).get("beta", 0.9999)

# 5 splits x 2 seeds explicitly tracked
sp_off = np.load(p_off / "splits.npz")
off_rows = []
for rid in range(10):
    split_id = rid % 5
    seed = 10_000 + rid
    tr_i = sp_off[f"run{rid}_train"]
    cal_i = sp_off[f"run{rid}_cal"]
    Xtr_o, ytr_o = X_tr_off.iloc[tr_i].reset_index(drop=True), y_tr_off[tr_i]
    Xca_o, yca_o = X_tr_off.iloc[cal_i].reset_index(drop=True), y_tr_off[cal_i]

    pr_tree = TabularPreprocessor(cat_o, num_o, for_mlp=False, seed=seed).fit(Xtr_o)
    Xtr_t, fn_o = pr_tree.transform_tree(Xtr_o)
    Xca_t, _ = pr_tree.transform_tree(Xca_o)
    Xte_t, _ = pr_tree.transform_tree(X_te_off)
    ci_o = [fn_o.index(c) for c in cat_o if c in fn_o]

    configs_o = [
        ("LightGBM", "none"), ("LightGBM", "balanced"), ("LightGBM", "cb"),
        ("XGBoost", "cb"), ("RandomForest", "cb"), ("SMOTE-LightGBM", "none"), ("BalancedRandomForest", "none"),
    ]
    for lnr, w in configs_o:
        sw_o = sample_weights(ytr_o, class_weight_map(ytr_o, scheme=w, beta=cb_beta_o if "cb" in w else None))
        if lnr == "LightGBM":
            clf_o, _ = train_lgbm(Xtr_t, ytr_o, cls_off, sw_o, ci_o, params=hp_lgb_o, seed=seed)
        elif lnr == "XGBoost":
            clf_o, _ = train_xgboost(Xtr_t, ytr_o, cls_off, sw_o, params=hp_hpo_rand["xgboost"], seed=seed)
        elif lnr == "RandomForest":
            Xtr_imp = pr_tree.transform_imputed_tree(Xtr_o)
            Xca_imp = pr_tree.transform_imputed_tree(Xca_o)
            Xte_imp = pr_tree.transform_imputed_tree(X_te_off)
            clf_o, _ = train_random_forest(Xtr_imp, ytr_o, cls_off, sw_o, params=hp_hpo_rand["random_forest"], seed=seed)
            Pca_o, Pte_o = clf_o.predict_proba(Xca_imp), clf_o.predict_proba(Xte_imp)
        elif lnr == "SMOTE-LightGBM":
            Xtr_imp = pr_tree.transform_imputed_tree(Xtr_o)
            Xca_imp = pr_tree.transform_imputed_tree(Xca_o)
            Xte_imp = pr_tree.transform_imputed_tree(X_te_off)
            clf_o, _ = train_smote_lgbm(Xtr_imp, ytr_o, cls_off, rare_off, ci_o, params=hp_lgb_o, seed=seed)
            Pca_o, Pte_o = clf_o.predict_proba(Xca_imp), clf_o.predict_proba(Xte_imp)
        elif lnr == "BalancedRandomForest":
            Xtr_imp = pr_tree.transform_imputed_tree(Xtr_o)
            Xca_imp = pr_tree.transform_imputed_tree(Xca_o)
            Xte_imp = pr_tree.transform_imputed_tree(X_te_off)
            clf_o, _ = train_balanced_random_forest(Xtr_imp, ytr_o, cls_off, params=hp_hpo_rand["random_forest"], seed=seed)
            Pca_o, Pte_o = clf_o.predict_proba(Xca_imp), clf_o.predict_proba(Xte_imp)

        if lnr in ("LightGBM", "XGBoost"):
            Pca_o, Pte_o = clf_o.predict_proba(Xca_t), clf_o.predict_proba(Xte_t)

        cal_sc = 1.0 - Pca_o[yca_o == "Benign", b_off]
        te_sc = 1.0 - Pte_o[:, b_off]
        q_nom, _, _ = gate_threshold(cal_sc, alpha=0.01, rule="conformal")
        # Also matched realized FPR=3.5% threshold on test (for H4 diagnostic)
        q_matched35 = float(np.quantile(te_sc[y_te_off == "Benign"], 0.965))

        for test_variant, mask in [("full", np.ones(len(y_te_off), dtype=bool)), ("purged_no_overlap", non_overlap_mask)]:
            for gname, qv in [("conformal_0.01", q_nom), ("matched_fpr_3.5pct", q_matched35)]:
                if test_variant == "purged_no_overlap" and gname != "conformal_0.01":
                    continue
                flg = te_sc[mask] > qv
                yp = np.full(int(mask.sum()), "Benign", dtype=object)
                if np.any(flg):
                    yp[flg] = np.array([att_off[i] for i in np.argmax(Pte_o[mask][flg][:, att_cols_off], axis=1)], dtype=object)
                met, _ = compute_metrics(y_te_off[mask], yp, cls_off, rare_off)
                off_rows.append({
                    "run_id": rid, "split_id": split_id, "learner": lnr, "weighting": w,
                    "test_variant": test_variant, "gate_mode": gname,
                    "rare_macro_f1": met["rare_macro_f1"], "rare_macro_recall": met["rare_macro_recall"],
                    "benign_fpr": met["benign_fpr"], "macro_f1_all": met["macro_f1_all"], "mcc": met["mcc"],
                })
pd.DataFrame(off_rows).to_csv("/kaggle/working/rev2_unsw_official_clean_full.csv", index=False)
print("Saved rev2_unsw_official_clean_full.csv", flush=True)

# =====================================================================
# 4. H5: Anchor Baselines (LogisticRegression none/cb + trivial anchors) across all 5 protocols
# =====================================================================
print("=== [4/4] Anchor Baselines (LogisticRegression + Trivial) across all 5 protocols ===", flush=True)
anchor_rows = []
for ds_kw, ds_name, al in [
    ("botiot", "botiot", 0.02),
    ("unsw_random", "unsw_random", 0.01),
    ("unsw_official", "unsw_official", 0.01),
    ("edge", "edge", 0.01),
    ("ciciot", "ciciot", 0.01),
]:
    if ds_name == "unsw_official":
        p_a = find_dir("unsw_official", "X_train.parquet")
        rep_a = json.loads((p_a / "dataset_report.json").read_text())
        X_tr_all = pd.read_parquet(p_a / "X_train.parquet")
        X_te_all = pd.read_parquet(p_a / "X_test.parquet")
        y_tr_all = np.load(p_a / "y_train.npy", allow_pickle=True)
        y_te_all = np.load(p_a / "y_test.npy", allow_pickle=True)
        sp_a = np.load(p_a / "splits.npz")
        cls_a = sorted(list(np.unique(y_tr_all)))
    else:
        p_a = find_dir(ds_kw, "splits.npz")
        rep_a = json.loads((p_a / "dataset_report.json").read_text())
        X_all = pd.read_parquet(p_a / "X.parquet")
        y_all = np.load(p_a / "y.npy", allow_pickle=True)
        sp_a = np.load(p_a / "splits.npz")
        cls_a = sorted(list(np.unique(y_all)))

    rare_a = rep_a["rare_classes"]
    b_a = cls_a.index("Benign")
    att_a = [c for c in cls_a if c != "Benign"]
    att_cols_a = [cls_a.index(c) for c in att_a]
    hp_a = json.loads((find_dir("unsw_random" if ds_name == "unsw_official" else ds_kw, "hpo_best.json") / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    cb_ba = hp_a.get("cb", {"beta": 0.999}).get("beta", 0.999)

    for rid in range(10):
        tr_i, cal_i = sp_a[f"run{rid}_train"], sp_a[f"run{rid}_cal"]
        if ds_name == "unsw_official":
            Xtr_a, ytr_a = X_tr_all.iloc[tr_i].reset_index(drop=True), y_tr_all[tr_i]
            Xca_a, yca_a = X_tr_all.iloc[cal_i].reset_index(drop=True), y_tr_all[cal_i]
            Xte_a, yte_a = X_te_all, y_te_all
        else:
            te_i = sp_a[f"run{rid}_test"]
            Xtr_a, ytr_a = X_all.iloc[tr_i].reset_index(drop=True), y_all[tr_i]
            Xca_a, yca_a = X_all.iloc[cal_i].reset_index(drop=True), y_all[cal_i]
            Xte_a, yte_a = X_all.iloc[te_i].reset_index(drop=True), y_all[te_i]

        cat_cols = [c for c in Xtr_a.columns if not pd.api.types.is_numeric_dtype(Xtr_a[c])]
        num_cols = [c for c in Xtr_a.columns if pd.api.types.is_numeric_dtype(Xtr_a[c])]
        ct = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30, sparse_output=False), cat_cols),
        ])
        Xtr_m = ct.fit_transform(Xtr_a)
        Xca_m = ct.transform(Xca_a)
        Xte_m = ct.transform(Xte_a)

        for w in ["none", "cb"]:
            sw_a = sample_weights(ytr_a, class_weight_map(ytr_a, scheme=w, beta=cb_ba if w == "cb" else None))
            lr = LogisticRegression(max_iter=200, C=1.0, n_jobs=-1, random_state=10_000 + rid)
            lr.fit(Xtr_m, ytr_a, sample_weight=sw_a)
            # Align proba columns to cls_a
            Pca_raw, Pte_raw = lr.predict_proba(Xca_m), lr.predict_proba(Xte_m)
            Pca = np.zeros((len(Xca_m), len(cls_a)))
            Pte = np.zeros((len(Xte_m), len(cls_a)))
            for ci, c_name in enumerate(lr.classes_):
                idx_c = cls_a.index(c_name)
                Pca[:, idx_c] = Pca_raw[:, ci]
                Pte[:, idx_c] = Pte_raw[:, ci]

            q_a, _, feas_a = gate_threshold(1.0 - Pca[yca_a == "Benign", b_a], alpha=al, rule="conformal")
            if feas_a and q_a is not None:
                flg = (1.0 - Pte[:, b_a]) > q_a
                yp = np.full(len(yte_a), "Benign", dtype=object)
                if np.any(flg):
                    yp[flg] = np.array([att_a[i] for i in np.argmax(Pte[flg][:, att_cols_a], axis=1)], dtype=object)
                met, _ = compute_metrics(yte_a, yp, cls_a, rare_a)
                anchor_rows.append({
                    "dataset": ds_name, "anchor": "LogisticRegression", "weighting": w, "run_id": rid,
                    "rare_macro_f1": met["rare_macro_f1"], "rare_macro_recall": met["rare_macro_recall"],
                    "benign_fpr": met["benign_fpr"], "macro_f1_all": met["macro_f1_all"], "mcc": met["mcc"],
                })
        # Trivial majority-attack & always-benign anchors
        maj_att = pd.Series(ytr_a[ytr_a != "Benign"]).value_counts().index[0]
        for tname, pred_val in [("always_benign", "Benign"), ("majority_attack", maj_att)]:
            yp_t = np.full(len(yte_a), pred_val, dtype=object)
            met_t, _ = compute_metrics(yte_a, yp_t, cls_a, rare_a)
            anchor_rows.append({
                "dataset": ds_name, "anchor": tname, "weighting": "none", "run_id": rid,
                "rare_macro_f1": met_t["rare_macro_f1"], "rare_macro_recall": met_t["rare_macro_recall"],
                "benign_fpr": met_t["benign_fpr"], "macro_f1_all": met_t["macro_f1_all"], "mcc": met_t["mcc"],
            })
pd.DataFrame(anchor_rows).to_csv("/kaggle/working/rev2_anchor_baselines.csv", index=False)
print("Saved rev2_anchor_baselines.csv", flush=True)
'''

K2_HYGIENE_CELL2 = r'''import json
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from src.common import (
    class_weight_map, sample_weights, gate_threshold, compute_metrics,
    compute_tau_map, tune_logit_adjustment_t, assign_attack_type,
)
from src.models import TabularPreprocessor, train_lgbm

# =====================================================================
# 1. A5 / P3: Extended Hygiene Variants (unsw no_ct, edge no_ident, ciciot no_win)
# =====================================================================
print("=== [1/5] Extended Feature Hygiene (no_ct, no_ident, no_win) ===", flush=True)
hyg_rows = []
hyg_specs = [
    ("unsw_random", "no_ct", lambda cols: [c for c in cols if not c.startswith("ct_") and c not in ("is_sm_ips_ports", "is_ftp_login")]),
    ("edge", "no_ident", lambda cols: [c for c in cols if c not in ("http.referer", "dns.qry.name", "http.request.method", "dns.qry.name.len")]),
    ("ciciot", "no_win", lambda cols: [c for c in cols if c not in ("Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "Magnitue", "Radius", "Covariance", "Variance", "Weight")]),
]
for ds_kw, vname, keep_fn in hyg_specs:
    p_d = find_dir(ds_kw, "splits.npz")
    h_d = find_dir(ds_kw, "hpo_best.json")
    rep_d = json.loads((p_d / "dataset_report.json").read_text())
    hp_d = json.loads((h_d / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    cb_b = hp_d.get("cb", {"beta": 0.999}).get("beta", 0.999)
    rare_d = rep_d["rare_classes"]

    X_df = pd.read_parquet(p_d / "X.parquet")
    kept_cols = keep_fn(list(X_df.columns))
    X_sub = X_df[kept_cols].copy()
    y_all = np.load(p_d / "y.npy", allow_pickle=True)
    sp_d = np.load(p_d / "splits.npz")
    cls_d = sorted(list(np.unique(y_all)))
    b_d = cls_d.index("Benign")
    att_d = [c for c in cls_d if c != "Benign"]
    att_cols_d = [cls_d.index(c) for c in att_d]
    cat_d = [c for c in X_sub.columns if not pd.api.types.is_numeric_dtype(X_sub[c])]
    num_d = [c for c in X_sub.columns if pd.api.types.is_numeric_dtype(X_sub[c])]

    lgb_hp = dict(hp_d["lgbm"])
    if ds_kw == "edge":
        lgb_hp["max_delta_step"] = 2.0

    for rid in range(10):
        seed = 10_000 + rid
        tr_i, cal_i, te_i = sp_d[f"run{rid}_train"], sp_d[f"run{rid}_cal"], sp_d[f"run{rid}_test"]
        pr = TabularPreprocessor(cat_d, num_d, for_mlp=False, seed=seed).fit(X_sub.iloc[tr_i].reset_index(drop=True))
        Xtr_t, fn = pr.transform_tree(X_sub.iloc[tr_i].reset_index(drop=True))
        Xca_t, _ = pr.transform_tree(X_sub.iloc[cal_i].reset_index(drop=True))
        Xte_t, _ = pr.transform_tree(X_sub.iloc[te_i].reset_index(drop=True))
        ci = [fn.index(c) for c in cat_d if c in fn]
        ytr, yca, yte = y_all[tr_i], y_all[cal_i], y_all[te_i]
        for w in ["none", "cb"]:
            sw = sample_weights(ytr, class_weight_map(ytr, scheme=w, beta=cb_b if w == "cb" else None))
            clf, _ = train_lgbm(Xtr_t, ytr, cls_d, sw, ci, params=lgb_hp, seed=seed)
            Pca, Pte = clf.predict_proba(Xca_t), clf.predict_proba(Xte_t)
            q, _, _ = gate_threshold(1.0 - Pca[yca == "Benign", b_d], alpha=0.01, rule="conformal")
            flg = (1.0 - Pte[:, b_d]) > q
            yp = np.full(len(yte), "Benign", dtype=object)
            if np.any(flg):
                yp[flg] = np.array([att_d[i] for i in np.argmax(Pte[flg][:, att_cols_d], axis=1)], dtype=object)
            met, _ = compute_metrics(yte, yp, cls_d, rare_d)
            hyg_rows.append({
                "dataset": ds_kw, "variant": vname, "n_features": len(kept_cols),
                "weighting": w, "run_id": rid,
                "rare_macro_f1": met["rare_macro_f1"], "rare_macro_recall": met["rare_macro_recall"],
                "benign_fpr": met["benign_fpr"], "macro_f1_all": met["macro_f1_all"], "mcc": met["mcc"],
            })
pd.DataFrame(hyg_rows).to_csv("/kaggle/working/rev2_hygiene_ext.csv", index=False)
print("Saved rev2_hygiene_ext.csv", flush=True)

# =====================================================================
# 2. H3: Bot-IoT Conflicting-Label Group Calibration/Test Sensitivity
# =====================================================================
print("=== [2/5] Bot-IoT Conflicting-Label Calibration/Test Audit (H3) ===", flush=True)
p_bi = find_dir("botiot", "splits.npz")
h_bi = find_dir("botiot", "hpo_best.json")
rep_bi = json.loads((p_bi / "dataset_report.json").read_text())
hp_bi = json.loads((h_bi / "hpo_best.json").read_text()).get("best_hyperparameters", {})
cb_bi = hp_bi.get("cb", {"beta": 0.999}).get("beta", 0.999)
rare_bi = rep_bi["rare_classes"]
X_bi = pd.read_parquet(p_bi / "X.parquet")
y_bi = np.load(p_bi / "y.npy", allow_pickle=True)
g_bi = np.load(p_bi / "groups.npy")
sp_bi = np.load(p_bi / "splits.npz")
cls_bi = sorted(list(np.unique(y_bi)))
b_bi = cls_bi.index("Benign")
att_bi = [c for c in cls_bi if c != "Benign"]
att_cols_bi = [cls_bi.index(c) for c in att_bi]
cat_bi = [c for c in X_bi.columns if not pd.api.types.is_numeric_dtype(X_bi[c])]
num_bi = [c for c in X_bi.columns if pd.api.types.is_numeric_dtype(X_bi[c])]

# Identify conflicting groups (groups with >1 unique label)
df_g = pd.DataFrame({"g": g_bi, "y": y_bi})
g_nuniq = df_g.groupby("g")["y"].nunique()
conflict_groups = set(g_nuniq[g_nuniq > 1].index)
is_conflict = np.array([g in conflict_groups for g in g_bi], dtype=bool)

bi_rows = []
for rid in range(10):
    seed = 10_000 + rid
    tr_i, cal_i, te_i = sp_bi[f"run{rid}_train"], sp_bi[f"run{rid}_cal"], sp_bi[f"run{rid}_test"]
    pr = TabularPreprocessor(cat_bi, num_bi, for_mlp=False, seed=seed).fit(X_bi.iloc[tr_i].reset_index(drop=True))
    Xtr_t, fn = pr.transform_tree(X_bi.iloc[tr_i].reset_index(drop=True))
    Xca_t, _ = pr.transform_tree(X_bi.iloc[cal_i].reset_index(drop=True))
    Xte_t, _ = pr.transform_tree(X_bi.iloc[te_i].reset_index(drop=True))
    ci = [fn.index(c) for c in cat_bi if c in fn]
    ytr, yca, yte = y_bi[tr_i], y_bi[cal_i], y_bi[te_i]
    ca_ok = ~is_conflict[cal_i]
    te_ok = ~is_conflict[te_i]
    for w in ["none", "cb"]:
        sw = sample_weights(ytr, class_weight_map(ytr, scheme=w, beta=cb_bi if w == "cb" else None))
        clf, _ = train_lgbm(Xtr_t, ytr, cls_bi, sw, ci, params=hp_bi["lgbm"], seed=seed)
        Pca, Pte = clf.predict_proba(Xca_t), clf.predict_proba(Xte_t)
        for mode, m_ca, m_te in [
            ("baseline", np.ones(len(yca), bool), np.ones(len(yte), bool)),
            ("purge_cal_only", ca_ok, np.ones(len(yte), bool)),
            ("purge_test_only", np.ones(len(yca), bool), te_ok),
            ("purge_cal_and_test", ca_ok, te_ok),
        ]:
            q, _, feas = gate_threshold(1.0 - Pca[m_ca & (yca == "Benign"), b_bi], alpha=0.02, rule="conformal")
            if feas and q is not None:
                flg = (1.0 - Pte[m_te, b_bi]) > q
                yp = np.full(int(m_te.sum()), "Benign", dtype=object)
                if np.any(flg):
                    yp[flg] = np.array([att_bi[i] for i in np.argmax(Pte[m_te][flg][:, att_cols_bi], axis=1)], dtype=object)
                met, _ = compute_metrics(yte[m_te], yp, cls_bi, rare_bi)
                bi_rows.append({
                    "mode": mode, "weighting": w, "run_id": rid,
                    "n_cal_benign": int((m_ca & (yca == "Benign")).sum()),
                    "rare_macro_f1": met["rare_macro_f1"], "rare_macro_recall": met["rare_macro_recall"],
                    "benign_fpr": met["benign_fpr"],
                })
pd.DataFrame(bi_rows).to_csv("/kaggle/working/rev2_botiot_conflict_audit.csv", index=False)
print("Saved rev2_botiot_conflict_audit.csv", flush=True)

# =====================================================================
# 3. K2 + L3 + G6: Score Ablation, Split-Isotonic, and A2 Sensitivity (unsw_random & ciciot)
# =====================================================================
print("=== [3/5] Score Ablation, Split-Isotonic, A2 Sensitivity ===", flush=True)
score_rows = []
a2_rows = []
for ds_kw in ["unsw_random", "ciciot"]:
    p_d = find_dir(ds_kw, "splits.npz")
    h_d = find_dir(ds_kw, "hpo_best.json")
    rep_d = json.loads((p_d / "dataset_report.json").read_text())
    hp_d = json.loads((h_d / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    cb_b = hp_d.get("cb", {"beta": 0.999}).get("beta", 0.999)
    rare_d = rep_d["rare_classes"]
    X_df = pd.read_parquet(p_d / "X.parquet")
    y_all = np.load(p_d / "y.npy", allow_pickle=True)
    sp_d = np.load(p_d / "splits.npz")
    cls_d = sorted(list(np.unique(y_all)))
    b_d = cls_d.index("Benign")
    att_d = [c for c in cls_d if c != "Benign"]
    att_cols_d = [cls_d.index(c) for c in att_d]
    cat_d = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
    num_d = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]

    for rid in range(10):
        seed = 10_000 + rid
        tr_i, cal_i, te_i = sp_d[f"run{rid}_train"], sp_d[f"run{rid}_cal"], sp_d[f"run{rid}_test"]
        pr = TabularPreprocessor(cat_d, num_d, for_mlp=False, seed=seed).fit(X_df.iloc[tr_i].reset_index(drop=True))
        Xtr_t, fn = pr.transform_tree(X_df.iloc[tr_i].reset_index(drop=True))
        Xca_t, _ = pr.transform_tree(X_df.iloc[cal_i].reset_index(drop=True))
        Xte_t, _ = pr.transform_tree(X_df.iloc[te_i].reset_index(drop=True))
        ci = [fn.index(c) for c in cat_d if c in fn]
        ytr, yca, yte = y_all[tr_i], y_all[cal_i], y_all[te_i]

        for w in ["none", "cb"]:
            sw = sample_weights(ytr, class_weight_map(ytr, scheme=w, beta=cb_b if w == "cb" else None))
            clf, _ = train_lgbm(Xtr_t, ytr, cls_d, sw, ci, params=hp_d["lgbm"], seed=seed)
            Pca, Pte = clf.predict_proba(Xca_t), clf.predict_proba(Xte_t)

            if w == "cb":
                # K2: Non-conformity score ablation + split-isotonic
                ca_b = yca == "Benign"
                sc_variants = {
                    "1_minus_p0": (1.0 - Pca[:, b_d], 1.0 - Pte[:, b_d]),
                    "1_minus_max_att": (1.0 - np.max(Pca[:, att_cols_d], axis=1), 1.0 - np.max(Pte[:, att_cols_d], axis=1)),
                    "margin_max_att_minus_p0": (np.max(Pca[:, att_cols_d], axis=1) - Pca[:, b_d], np.max(Pte[:, att_cols_d], axis=1) - Pte[:, b_d]),
                }
                for sn, (sca, ste) in sc_variants.items():
                    q, _, _ = gate_threshold(sca[ca_b], alpha=0.01, rule="conformal")
                    flg = ste > q
                    yp = np.full(len(yte), "Benign", dtype=object)
                    if np.any(flg):
                        yp[flg] = np.array([att_d[i] for i in np.argmax(Pte[flg][:, att_cols_d], axis=1)], dtype=object)
                    met, _ = compute_metrics(yte, yp, cls_d, rare_d)
                    score_rows.append({
                        "dataset": ds_kw, "score_type": sn, "run_id": rid,
                        "rare_macro_f1": met["rare_macro_f1"], "rare_macro_recall": met["rare_macro_recall"],
                        "benign_fpr": met["benign_fpr"],
                    })
                # Split isotonic: fit on first half of cal, conformal quantile on second half
                rng_iso = np.random.default_rng(seed)
                perm_ca = rng_iso.permutation(len(yca))
                h1, h2 = perm_ca[: len(yca) // 2], perm_ca[len(yca) // 2 :]
                iso = IsotonicRegression(out_of_bounds="clip").fit(1.0 - Pca[h1, b_d], (yca[h1] != "Benign").astype(float))
                sca_h2 = iso.transform(1.0 - Pca[h2, b_d])
                ste_iso = iso.transform(1.0 - Pte[:, b_d])
                q_iso, _, _ = gate_threshold(sca_h2[yca[h2] == "Benign"], alpha=0.01, rule="conformal")
                flg_i = ste_iso > q_iso
                yp_i = np.full(len(yte), "Benign", dtype=object)
                if np.any(flg_i):
                    yp_i[flg_i] = np.array([att_d[i] for i in np.argmax(Pte[flg_i][:, att_cols_d], axis=1)], dtype=object)
                met_i, _ = compute_metrics(yte, yp_i, cls_d, rare_d)
                score_rows.append({
                    "dataset": ds_kw, "score_type": "isotonic_split", "run_id": rid,
                    "rare_macro_f1": met_i["rare_macro_f1"], "rare_macro_recall": met_i["rare_macro_recall"],
                    "benign_fpr": met_i["benign_fpr"],
                })

            # L3 + G6: Fixed-t grid + rare-F1-tuned t* + ungated A2
            att_tr_m = ytr != "Benign"
            att_cnt = pd.Series(ytr[att_tr_m]).value_counts().to_dict()
            pi_map = {c: (att_cnt.get(c, 1e-6) / max(int(att_tr_m.sum()), 1)) for c in att_d}
            q_a2, _, _ = gate_threshold(1.0 - Pca[yca == "Benign", b_d], alpha=0.01, rule="conformal")
            flg_a2 = (1.0 - Pte[:, b_d]) > q_a2
            Pte_att = Pte[:, att_cols_d]
            Pca_att = Pca[yca != "Benign"][:, att_cols_d]
            yca_att = yca[yca != "Benign"]

            # Tune t on rare_macro_f1 over calibration attacks
            best_t_rare, best_rf1 = 0.0, -1.0
            for tv in [0.0, 0.25, 0.5, 0.75, 1.0]:
                yp_c = assign_attack_type(Pca_att, att_d, "A2", logit_t=tv, pi_map=pi_map)
                m_c, _ = compute_metrics(yca_att, yp_c, att_d, rare_d)
                if m_c["rare_macro_f1"] > best_rf1 + 1e-9:
                    best_rf1, best_t_rare = m_c["rare_macro_f1"], tv

            for t_label, tv in [("t0.0", 0.0), ("t0.25", 0.25), ("t0.5", 0.5), ("t0.75", 0.75), ("t1.0", 1.0), ("tuned_rare_f1", best_t_rare)]:
                # Gated R2
                yp_g = np.full(len(yte), "Benign", dtype=object)
                if np.any(flg_a2):
                    yp_g[flg_a2] = assign_attack_type(Pte_att[flg_a2], att_d, "A2", logit_t=tv, pi_map=pi_map)
                m_g, _ = compute_metrics(yte, yp_g, cls_d, rare_d)
                a2_rows.append({
                    "dataset": ds_kw, "weighting": w, "run_id": rid, "gate": "R2_conformal",
                    "t_mode": t_label, "t_val": tv,
                    "rare_macro_f1": m_g["rare_macro_f1"], "rare_macro_recall": m_g["rare_macro_recall"], "benign_fpr": m_g["benign_fpr"],
                })
                # Ungated (predict attack on R0-attack flows with A2)
                pred_r0 = np.array([cls_d[i] for i in np.argmax(Pte, axis=1)], dtype=object)
                atk_r0 = pred_r0 != "Benign"
                yp_u = np.full(len(yte), "Benign", dtype=object)
                if np.any(atk_r0):
                    yp_u[atk_r0] = assign_attack_type(Pte_att[atk_r0], att_d, "A2", logit_t=tv, pi_map=pi_map)
                m_u, _ = compute_metrics(yte, yp_u, cls_d, rare_d)
                a2_rows.append({
                    "dataset": ds_kw, "weighting": w, "run_id": rid, "gate": "R0_ungated",
                    "t_mode": t_label, "t_val": tv,
                    "rare_macro_f1": m_u["rare_macro_f1"], "rare_macro_recall": m_u["rare_macro_recall"], "benign_fpr": m_u["benign_fpr"],
                })
pd.DataFrame(score_rows).to_csv("/kaggle/working/rev2_score_ablation.csv", index=False)
pd.DataFrame(a2_rows).to_csv("/kaggle/working/rev2_a2_sensitivity.csv", index=False)
print("Saved rev2_score_ablation.csv & rev2_a2_sensitivity.csv", flush=True)

# =====================================================================
# 4. A3: Edge Tie-Breaking Sensitivity + Tie Mass
# =====================================================================
print("=== [4/5] Edge Tie-Breaking Sensitivity (A3) ===", flush=True)
p_ed = find_dir("edge", "splits.npz")
h_ed = find_dir("edge", "hpo_best.json")
rep_ed = json.loads((p_ed / "dataset_report.json").read_text())
hp_ed = json.loads((h_ed / "hpo_best.json").read_text()).get("best_hyperparameters", {})
cb_ed = hp_ed.get("cb", {"beta": 0.99}).get("beta", 0.99)
rare_ed = rep_ed["rare_classes"]
X_ed = pd.read_parquet(p_ed / "X.parquet")
y_ed = np.load(p_ed / "y.npy", allow_pickle=True)
sp_ed = np.load(p_ed / "splits.npz")
cls_ed = sorted(list(np.unique(y_ed)))
b_ed = cls_ed.index("Benign")
att_ed = [c for c in cls_ed if c != "Benign"]
att_cols_ed = [cls_ed.index(c) for c in att_ed]
cat_ed = [c for c in X_ed.columns if not pd.api.types.is_numeric_dtype(X_ed[c])]
num_ed = [c for c in X_ed.columns if pd.api.types.is_numeric_dtype(X_ed[c])]
lgb_ed = dict(hp_ed["lgbm"]); lgb_ed["max_delta_step"] = 2.0

edge_tie_rows = []
for rid in range(10):
    seed = 10_000 + rid
    tr_i, cal_i, te_i = sp_ed[f"run{rid}_train"], sp_ed[f"run{rid}_cal"], sp_ed[f"run{rid}_test"]
    pr = TabularPreprocessor(cat_ed, num_ed, for_mlp=False, seed=seed).fit(X_ed.iloc[tr_i].reset_index(drop=True))
    Xtr_t, fn = pr.transform_tree(X_ed.iloc[tr_i].reset_index(drop=True))
    Xca_t, _ = pr.transform_tree(X_ed.iloc[cal_i].reset_index(drop=True))
    Xte_t, _ = pr.transform_tree(X_ed.iloc[te_i].reset_index(drop=True))
    ci = [fn.index(c) for c in cat_ed if c in fn]
    ytr, yca, yte = y_ed[tr_i], y_ed[cal_i], y_ed[te_i]
    sw = sample_weights(ytr, class_weight_map(ytr, scheme="cb", beta=cb_ed))
    clf, _ = train_lgbm(Xtr_t, ytr, cls_ed, sw, ci, params=lgb_ed, seed=seed)
    Pca, Pte = clf.predict_proba(Xca_t), clf.predict_proba(Xte_t)
    sca, ste = 1.0 - Pca[:, b_ed], 1.0 - Pte[:, b_ed]
    ca_b = yca == "Benign"
    q_det, _, _ = gate_threshold(sca[ca_b], alpha=0.01, rule="conformal")
    tie_mass_cal = float(np.mean(np.isclose(sca[ca_b], q_det, atol=1e-12)))
    tie_mass_te = float(np.mean(np.isclose(ste[yte == "Benign"], q_det, atol=1e-12)))

    # Randomized tie-breaking
    rng_tb = np.random.default_rng(seed)
    sca_jit = sca + rng_tb.uniform(-1e-9, 1e-9, size=len(sca))
    ste_jit = ste + rng_tb.uniform(-1e-9, 1e-9, size=len(ste))
    q_jit, _, _ = gate_threshold(sca_jit[ca_b], alpha=0.01, rule="conformal")

    for mode, flg in [("deterministic_strict", ste > q_det), ("randomized_tie_break", ste_jit > q_jit)]:
        yp = np.full(len(yte), "Benign", dtype=object)
        if np.any(flg):
            yp[flg] = np.array([att_ed[i] for i in np.argmax(Pte[flg][:, att_cols_ed], axis=1)], dtype=object)
        met, _ = compute_metrics(yte, yp, cls_ed, rare_ed)
        edge_tie_rows.append({
            "run_id": rid, "mode": mode, "tie_mass_cal": tie_mass_cal, "tie_mass_test": tie_mass_te,
            "rare_macro_f1": met["rare_macro_f1"], "rare_macro_recall": met["rare_macro_recall"], "benign_fpr": met["benign_fpr"],
        })
pd.DataFrame(edge_tie_rows).to_csv("/kaggle/working/rev2_edge_ties.csv", index=False)
print("Saved rev2_edge_ties.csv", flush=True)

# =====================================================================
# 5. D1 + B6: Group-Aware Domain AUC + Common-Holdout Chronological Recalibration
# =====================================================================
print("=== [5/5] Group-Aware Domain AUC (D1) & Common-Holdout Recalibration (B6) ===", flush=True)
p_off = find_dir("unsw_official", "X_train.parquet")
X_tr_off = pd.read_parquet(p_off / "X_train.parquet")
X_te_off = pd.read_parquet(p_off / "X_test.parquet")
y_tr_off = np.load(p_off / "y_train.npy", allow_pickle=True)
y_te_off = np.load(p_off / "y_test.npy", allow_pickle=True)
cat_o = [c for c in X_tr_off.columns if not pd.api.types.is_numeric_dtype(X_tr_off[c])]
num_o = [c for c in X_tr_off.columns if pd.api.types.is_numeric_dtype(X_tr_off[c])]

# Group-aware domain classifier AUC on benign flows (official train vs official test)
Xb_tr = X_tr_off[y_tr_off == "Benign"].reset_index(drop=True)
Xb_te = X_te_off[y_te_off == "Benign"].reset_index(drop=True)
Xb_dom = pd.concat([Xb_tr, Xb_te], ignore_index=True)
yb_dom = np.array([0] * len(Xb_tr) + [1] * len(Xb_te))
gb_dom = pd.util.hash_pandas_object(Xb_dom, index=False).values
aucs_grp = []
for tr_d, va_d in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(Xb_dom, yb_dom, gb_dom):
    pr_d = TabularPreprocessor(cat_o, num_o, for_mlp=False, seed=42).fit(Xb_dom.iloc[tr_d].reset_index(drop=True))
    Xtr_dt, fn_d = pr_d.transform_tree(Xb_dom.iloc[tr_d].reset_index(drop=True))
    Xva_dt, _ = pr_d.transform_tree(Xb_dom.iloc[va_d].reset_index(drop=True))
    ci_d = [fn_d.index(c) for c in cat_o if c in fn_d]
    import lightgbm as lgb
    clf_d = lgb.LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
    clf_d.fit(Xtr_dt, yb_dom[tr_d], categorical_feature=ci_d)
    aucs_grp.append(float(roc_auc_score(yb_dom[va_d], clf_d.predict_proba(Xva_dt)[:, 1])))
pd.DataFrame([{"protocol": "unsw_official", "group_aware_domain_auc_mean": np.mean(aucs_grp), "group_aware_domain_auc_sd": np.std(aucs_grp, ddof=1)}]).to_csv(
    "/kaggle/working/rev2_domain_auc_clean.csv", index=False
)

# Common-holdout chronological recalibration (B6): fixed evaluation holdout = benign idx >= 5000 + all attacks
hp_rand = json.loads((find_dir("unsw_random", "hpo_best.json") / "hpo_best.json").read_text()).get("best_hyperparameters", {})
cb_bo = hp_rand.get("cb", {"beta": 0.9999}).get("beta", 0.9999)
cls_o = sorted(list(np.unique(y_tr_off)))
b_o = cls_o.index("Benign")
att_o = [c for c in cls_o if c != "Benign"]
att_cols_o = [cls_o.index(c) for c in att_o]
rep_o = json.loads((p_off / "dataset_report.json").read_text())
rare_o = rep_o["rare_classes"]

pr_full = TabularPreprocessor(cat_o, num_o, for_mlp=False, seed=10_000).fit(X_tr_off)
Xtr_ft, fn_ft = pr_full.transform_tree(X_tr_off)
Xte_ft, _ = pr_full.transform_tree(X_te_off)
ci_ft = [fn_ft.index(c) for c in cat_o if c in fn_ft]
sw_ft = sample_weights(y_tr_off, class_weight_map(y_tr_off, scheme="cb", beta=cb_bo))
clf_ft, _ = train_lgbm(Xtr_ft, y_tr_off, cls_o, sw_ft, ci_ft, params=hp_rand["lgbm"], seed=10_000)
Pte_ft = clf_ft.predict_proba(Xte_ft)
sc_te_ft = 1.0 - Pte_ft[:, b_o]

ben_idx_te = np.where(y_te_off == "Benign")[0]
atk_idx_te = np.where(y_te_off != "Benign")[0]
holdout_ben_idx = ben_idx_te[5000:]
holdout_mask = np.concatenate([holdout_ben_idx, atk_idx_te])
y_hold = y_te_off[holdout_mask]
sc_hold = sc_te_ft[holdout_mask]
P_hold_att = Pte_ft[holdout_mask][:, att_cols_o]

recal_comm = []
for m in [100, 250, 500, 1000, 2000, 5000]:
    # Chronological prefix (first m benign flows) evaluated on common holdout (>=5000)
    cal_sc_chr = sc_te_ft[ben_idx_te[:m]]
    q_chr, _, feas = gate_threshold(cal_sc_chr, alpha=0.01, rule="conformal")
    if feas and q_chr is not None:
        flg = sc_hold > q_chr
        yp = np.full(len(y_hold), "Benign", dtype=object)
        if np.any(flg):
            yp[flg] = np.array([att_o[i] for i in np.argmax(P_hold_att[flg], axis=1)], dtype=object)
        met, _ = compute_metrics(y_hold, yp, cls_o, rare_o)
        recal_comm.append({"mode": "chronological_prefix", "m": m, "perm": 0, "benign_fpr": met["benign_fpr"], "rare_macro_f1": met["rare_macro_f1"]})
    # Random permutation (20 draws from first 5000 benign flows) on the SAME common holdout (>=5000)
    rng_p = np.random.default_rng(42 + m)
    for perm in range(20):
        sub_b = rng_p.choice(ben_idx_te[:5000], size=m, replace=False)
        q_p, _, feas_p = gate_threshold(sc_te_ft[sub_b], alpha=0.01, rule="conformal")
        if feas_p and q_p is not None:
            flg = sc_hold > q_p
            yp = np.full(len(y_hold), "Benign", dtype=object)
            if np.any(flg):
                yp[flg] = np.array([att_o[i] for i in np.argmax(P_hold_att[flg], axis=1)], dtype=object)
            met, _ = compute_metrics(y_hold, yp, cls_o, rare_o)
            recal_comm.append({"mode": "random_permutation", "m": m, "perm": perm, "benign_fpr": met["benign_fpr"], "rare_macro_f1": met["rare_macro_f1"]})
pd.DataFrame(recal_comm).to_csv("/kaggle/working/rev2_recal_common_holdout.csv", index=False)
print("Saved rev2_recal_common_holdout.csv", flush=True)
'''

K3_ABL_COST_CELL2 = r'''import json, time, resource, pickle, io
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import average_precision_score
from src.common import class_weight_map, sample_weights, gate_threshold, compute_metrics
from src.models import (
    TabularPreprocessor, train_lgbm, train_xgboost, train_random_forest,
    train_mlp_model, train_smote_lgbm, TwoTierCascade,
)

# =====================================================================
# 1. K3: Train/Cal Allocation Sensitivity (5%, 12.5%, 25% of non-test pool)
# =====================================================================
print("=== [1/5] Allocation Sensitivity (K3) on ciciot & botiot ===", flush=True)
alloc_rows = []
for ds_kw, al in [("botiot", 0.02), ("ciciot", 0.01)]:
    p_d = find_dir(ds_kw, "splits.npz")
    h_d = find_dir(ds_kw, "hpo_best.json")
    rep_d = json.loads((p_d / "dataset_report.json").read_text())
    hp_d = json.loads((h_d / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    cb_b = hp_d.get("cb", {"beta": 0.999}).get("beta", 0.999)
    rare_d = rep_d["rare_classes"]
    X_df = pd.read_parquet(p_d / "X.parquet")
    y_all = np.load(p_d / "y.npy", allow_pickle=True)
    g_all = np.load(p_d / "groups.npy")
    sp_d = np.load(p_d / "splits.npz")
    cls_d = sorted(list(np.unique(y_all)))
    b_d = cls_d.index("Benign")
    att_d = [c for c in cls_d if c != "Benign"]
    att_cols_d = [cls_d.index(c) for c in att_d]
    cat_d = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
    num_d = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]

    for rid in range(10):
        seed = 10_000 + rid
        nontest_idx = np.concatenate([sp_d[f"run{rid}_train"], sp_d[f"run{rid}_cal"]])
        te_i = sp_d[f"run{rid}_test"]
        rng_al = np.random.default_rng(seed)
        # Group-aware split of nontest_idx into cal (frac p_cal) and train (1-p_cal)
        uniq_g = np.unique(g_all[nontest_idx])
        for p_cal in [0.05, 0.125, 0.25]:
            rng_al_g = np.random.default_rng(seed + int(p_cal * 1000))
            perm_g = rng_al_g.permutation(uniq_g)
            cal_g = set(perm_g[: max(1, int(round(len(uniq_g) * p_cal)))])
            cal_mask = np.array([g in cal_g for g in g_all[nontest_idx]])
            cal_i = nontest_idx[cal_mask]
            tr_i = nontest_idx[~cal_mask]

            pr = TabularPreprocessor(cat_d, num_d, for_mlp=False, seed=seed).fit(X_df.iloc[tr_i].reset_index(drop=True))
            Xtr_t, fn = pr.transform_tree(X_df.iloc[tr_i].reset_index(drop=True))
            Xca_t, _ = pr.transform_tree(X_df.iloc[cal_i].reset_index(drop=True))
            Xte_t, _ = pr.transform_tree(X_df.iloc[te_i].reset_index(drop=True))
            ci = [fn.index(c) for c in cat_d if c in fn]
            ytr, yca, yte = y_all[tr_i], y_all[cal_i], y_all[te_i]

            for topo, w in [("flat", "none"), ("flat", "cb"), ("2tier", "cb")]:
                if topo == "flat":
                    sw = sample_weights(ytr, class_weight_map(ytr, scheme=w, beta=cb_b if w == "cb" else None))
                    clf, _ = train_lgbm(Xtr_t, ytr, cls_d, sw, ci, params=hp_d["lgbm"], seed=seed)
                    Pca, Pte = clf.predict_proba(Xca_t), clf.predict_proba(Xte_t)
                else:
                    cas = TwoTierCascade(hp_d["lgbm"], ci, seed=seed)
                    cas.fit(Xtr_t, ytr, weight_scheme=w, beta=cb_b if w == "cb" else None)
                    l0_m, l1_m = cas.l0_model, cas.l1_model
                    Pca = l0_m.predict_proba(Xca_t)
                    # Build full probability array [p_benign, p_attack * p_l1]
                    Pte_l0 = l0_m.predict_proba(Xte_t)
                    Pte_l1 = l1_m.predict_proba(Xte_t)
                    Pte = np.zeros((len(Xte_t), len(cls_d)))
                    Pte[:, b_d] = Pte_l0[:, 0]
                    for ci_l1, c_name in enumerate(att_d):
                        Pte[:, cls_d.index(c_name)] = Pte_l0[:, 1] * Pte_l1[:, ci_l1]
                    # For Pca[:, b_d]
                    Pca_full = np.zeros((len(Xca_t), len(cls_d)))
                    Pca_full[:, b_d] = Pca[:, 0]
                    Pca = Pca_full

                q, _, feas = gate_threshold(1.0 - Pca[yca == "Benign", b_d], alpha=al, rule="conformal")
                if feas and q is not None:
                    flg = (1.0 - Pte[:, b_d]) > q
                    yp = np.full(len(yte), "Benign", dtype=object)
                    if np.any(flg):
                        yp[flg] = np.array([att_d[i] for i in np.argmax(Pte[flg][:, att_cols_d], axis=1)], dtype=object)
                    met, _ = compute_metrics(yte, yp, cls_d, rare_d)
                    alloc_rows.append({
                        "dataset": ds_kw, "cal_frac": p_cal, "topology": topo, "weighting": w, "run_id": rid,
                        "n_cal_benign": int((yca == "Benign").sum()),
                        "rare_macro_f1": met["rare_macro_f1"], "rare_macro_recall": met["rare_macro_recall"], "benign_fpr": met["benign_fpr"],
                    })
pd.DataFrame(alloc_rows).to_csv("/kaggle/working/rev2_alloc_sensitivity.csv", index=False)
print("Saved rev2_alloc_sensitivity.csv", flush=True)

# =====================================================================
# 2. A6 + J1: Routed-Trained 2-Tier Cascade + Rare PR-AUC Comparison
# =====================================================================
print("=== [2/5] Routed-Trained 2-Tier & Rare PR-AUC (A6 / J1) ===", flush=True)
rt_rows = []
for ds_kw in ["unsw_random", "ciciot"]:
    p_d = find_dir(ds_kw, "splits.npz")
    h_d = find_dir(ds_kw, "hpo_best.json")
    rep_d = json.loads((p_d / "dataset_report.json").read_text())
    hp_d = json.loads((h_d / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    cb_b = hp_d.get("cb", {"beta": 0.999}).get("beta", 0.999)
    rare_d = rep_d["rare_classes"]
    X_df = pd.read_parquet(p_d / "X.parquet")
    y_all = np.load(p_d / "y.npy", allow_pickle=True)
    sp_d = np.load(p_d / "splits.npz")
    cls_d = sorted(list(np.unique(y_all)))
    b_d = cls_d.index("Benign")
    att_d = [c for c in cls_d if c != "Benign"]
    att_cols_d = [cls_d.index(c) for c in att_d]
    cat_d = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
    num_d = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]

    for rid in range(10):
        seed = 10_000 + rid
        tr_i, cal_i, te_i = sp_d[f"run{rid}_train"], sp_d[f"run{rid}_cal"], sp_d[f"run{rid}_test"]
        pr = TabularPreprocessor(cat_d, num_d, for_mlp=False, seed=seed).fit(X_df.iloc[tr_i].reset_index(drop=True))
        Xtr_t, fn = pr.transform_tree(X_df.iloc[tr_i].reset_index(drop=True))
        Xca_t, _ = pr.transform_tree(X_df.iloc[cal_i].reset_index(drop=True))
        Xte_t, _ = pr.transform_tree(X_df.iloc[te_i].reset_index(drop=True))
        ci = [fn.index(c) for c in cat_d if c in fn]
        ytr, yca, yte = y_all[tr_i], y_all[cal_i], y_all[te_i]

        # Flat cb
        sw_f = sample_weights(ytr, class_weight_map(ytr, scheme="cb", beta=cb_b))
        clf_f, _ = train_lgbm(Xtr_t, ytr, cls_d, sw_f, ci, params=hp_d["lgbm"], seed=seed)
        Pca_f, Pte_f = clf_f.predict_proba(Xca_t), clf_f.predict_proba(Xte_t)

        # 2tier teacher-forced
        cas_tf = TwoTierCascade(hp_d["lgbm"], ci, seed=seed)
        cas_tf.fit(Xtr_t, ytr, weight_scheme="cb", beta=cb_b)
        l0_m, l1_tf = cas_tf.l0_model, cas_tf.l1_model
        # 2tier routed-trained: fit L1 on training flows flagged by L0 at cal alpha=0.01 (or L0 > q)
        Pca_l0 = l0_m.predict_proba(Xca_t)
        q_l0, _, _ = gate_threshold(1.0 - Pca_l0[yca == "Benign", 0], alpha=0.01, rule="conformal")
        tr_routed_mask = (1.0 - l0_m.predict_proba(Xtr_t)[:, 0] > q_l0) & (ytr != "Benign")
        ytr_rt = ytr[tr_routed_mask]
        sw_rt = sample_weights(ytr_rt, class_weight_map(ytr_rt, scheme="cb", beta=cb_b))
        # Ensure all attack classes represented; fallback to full attack if a class vanished completely
        if len(np.unique(ytr_rt)) == len(att_d):
            l1_rt, _ = train_lgbm(Xtr_t[tr_routed_mask], ytr_rt, att_d, sw_rt, ci, params=hp_d["lgbm"], seed=seed)
        else:
            l1_rt = l1_tf

        Pte_l0 = l0_m.predict_proba(Xte_t)
        for name, Pca_cur, Pte_l1_cur in [("flat_cb", Pca_f, None), ("2tier_teacher_forced", Pca_l0, l1_tf.predict_proba(Xte_t)), ("2tier_routed_trained", Pca_l0, l1_rt.predict_proba(Xte_t))]:
            if Pte_l1_cur is None:
                Pte_cur = Pte_f
                q_c, _, _ = gate_threshold(1.0 - Pca_cur[yca == "Benign", b_d], alpha=0.01, rule="conformal")
                sc_te = 1.0 - Pte_cur[:, b_d]
                Pte_att = Pte_cur[:, att_cols_d]
            else:
                q_c = q_l0
                sc_te = 1.0 - Pte_l0[:, 0]
                Pte_att = Pte_l1_cur
                Pte_cur = np.zeros((len(Xte_t), len(cls_d)))
                Pte_cur[:, b_d] = Pte_l0[:, 0]
                for ci_1, cn in enumerate(att_d):
                    Pte_cur[:, cls_d.index(cn)] = Pte_l0[:, 1] * Pte_l1_cur[:, ci_1]

            flg = sc_te > q_c
            yp = np.full(len(yte), "Benign", dtype=object)
            if np.any(flg):
                yp[flg] = np.array([att_d[i] for i in np.argmax(Pte_att[flg], axis=1)], dtype=object)
            met, _ = compute_metrics(yte, yp, cls_d, rare_d)
            # Compute rare-class PR-AUC (threshold-free!)
            rare_aps = [float(average_precision_score((yte == rc).astype(int), Pte_cur[:, cls_d.index(rc)])) for rc in rare_d if np.any(yte == rc)]
            rt_rows.append({
                "dataset": ds_kw, "variant": name, "run_id": rid,
                "rare_macro_f1": met["rare_macro_f1"], "rare_macro_recall": met["rare_macro_recall"],
                "benign_fpr": met["benign_fpr"], "rare_macro_pr_auc": float(np.mean(rare_aps)),
            })
pd.DataFrame(rt_rows).to_csv("/kaggle/working/rev2_routed_train_and_prauc.csv", index=False)
print("Saved rev2_routed_train_and_prauc.csv", flush=True)

# =====================================================================
# 3. A12 / J2 / B5: SMOTE+cb, All-Minority SMOTE, OneHot RF/XGB
# =====================================================================
print("=== [3/5] SMOTE+cb & OneHot RF/XGB Controls ===", flush=True)
h5_rows = []
for ds_kw in ["unsw_random", "ciciot"]:
    p_d = find_dir(ds_kw, "splits.npz")
    h_d = find_dir(ds_kw, "hpo_best.json")
    rep_d = json.loads((p_d / "dataset_report.json").read_text())
    hp_d = json.loads((h_d / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    cb_b = hp_d.get("cb", {"beta": 0.999}).get("beta", 0.999)
    rare_d = rep_d["rare_classes"]
    X_df = pd.read_parquet(p_d / "X.parquet")
    y_all = np.load(p_d / "y.npy", allow_pickle=True)
    sp_d = np.load(p_d / "splits.npz")
    cls_d = sorted(list(np.unique(y_all)))
    b_d = cls_d.index("Benign")
    att_d = [c for c in cls_d if c != "Benign"]
    att_cols_d = [cls_d.index(c) for c in att_d]
    cat_d = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
    num_d = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]

    for rid in range(5):
        seed = 10_000 + rid
        tr_i, cal_i, te_i = sp_d[f"run{rid}_train"], sp_d[f"run{rid}_cal"], sp_d[f"run{rid}_test"]
        Xtr, ytr = X_df.iloc[tr_i].reset_index(drop=True), y_all[tr_i]
        Xca, yca = X_df.iloc[cal_i].reset_index(drop=True), y_all[cal_i]
        Xte, yte = X_df.iloc[te_i].reset_index(drop=True), y_all[te_i]
        pr = TabularPreprocessor(cat_d, num_d, for_mlp=False, seed=seed).fit(Xtr)
        Xtr_imp = pr.transform_imputed_tree(Xtr)
        _, fn_imp = pr.transform_tree(Xtr)
        Xca_imp = pr.transform_imputed_tree(Xca)
        Xte_imp = pr.transform_imputed_tree(Xte)
        ci = [fn_imp.index(c) for c in cat_d if c in fn_imp]

        # SMOTE-LightGBM with cb weighting
        from imblearn.over_sampling import SMOTE, SMOTENC
        vc = pd.Series(ytr).value_counts()
        tgt = int(round(0.02 * len(ytr)))
        sm_dict = {c: tgt for c, cnt in vc.items() if c != "Benign" and cnt < tgt}
        if sm_dict:
            k_nb = max(1, min(5, int(min(vc[c] for c in sm_dict)) - 1))
            sm = SMOTENC(categorical_features=ci, sampling_strategy=sm_dict, k_neighbors=k_nb, random_state=seed) if ci else SMOTE(sampling_strategy=sm_dict, k_neighbors=k_nb, random_state=seed)
            X_sm, y_sm = sm.fit_resample(Xtr_imp, ytr)
        else:
            X_sm, y_sm = Xtr_imp, ytr
        sw_sm_cb = sample_weights(y_sm, class_weight_map(y_sm, scheme="cb", beta=cb_b))
        clf_smcb, _ = train_lgbm(X_sm, y_sm, cls_d, sw_sm_cb, ci, params=hp_d["lgbm"], seed=seed)
        Pca_s, Pte_s = clf_smcb.predict_proba(Xca_imp), clf_smcb.predict_proba(Xte_imp)
        q_s, _, _ = gate_threshold(1.0 - Pca_s[yca == "Benign", b_d], alpha=0.01, rule="conformal")
        flg_s = (1.0 - Pte_s[:, b_d]) > q_s
        yp_s = np.full(len(yte), "Benign", dtype=object)
        if np.any(flg_s):
            yp_s[flg_s] = np.array([att_d[i] for i in np.argmax(Pte_s[flg_s][:, att_cols_d], axis=1)], dtype=object)
        met_s, _ = compute_metrics(yte, yp_s, cls_d, rare_d)
        h5_rows.append({"dataset": ds_kw, "control": "SMOTE_LightGBM_cb", "run_id": rid, "rare_macro_f1": met_s["rare_macro_f1"], "benign_fpr": met_s["benign_fpr"]})

        # OneHot RF & XGBoost on unsw_random (categorical schema)
        if ds_kw == "unsw_random" and cat_d:
            ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30, sparse_output=False)
            Xtr_oh = np.hstack([pr.imputer.transform(Xtr[num_d].to_numpy(dtype=np.float32)), ohe.fit_transform(Xtr[cat_d].astype(str))])
            Xca_oh = np.hstack([pr.imputer.transform(Xca[num_d].to_numpy(dtype=np.float32)), ohe.transform(Xca[cat_d].astype(str))])
            Xte_oh = np.hstack([pr.imputer.transform(Xte[num_d].to_numpy(dtype=np.float32)), ohe.transform(Xte[cat_d].astype(str))])
            sw_cb = sample_weights(ytr, class_weight_map(ytr, scheme="cb", beta=cb_b))
            for nm, fn_tr, p_nm in [("OneHot_XGB_cb", train_xgboost, "xgboost"), ("OneHot_RF_cb", train_random_forest, "random_forest")]:
                clf_o, _ = fn_tr(Xtr_oh, ytr, cls_d, sw_cb, params=hp_d[p_nm], seed=seed)
                Pca_o, Pte_o = clf_o.predict_proba(Xca_oh), clf_o.predict_proba(Xte_oh)
                q_o, _, _ = gate_threshold(1.0 - Pca_o[yca == "Benign", b_d], alpha=0.01, rule="conformal")
                flg_o = (1.0 - Pte_o[:, b_d]) > q_o
                yp_o = np.full(len(yte), "Benign", dtype=object)
                if np.any(flg_o):
                    yp_o[flg_o] = np.array([att_d[i] for i in np.argmax(Pte_o[flg_o][:, att_cols_d], axis=1)], dtype=object)
                met_o, _ = compute_metrics(yte, yp_o, cls_d, rare_d)
                h5_rows.append({"dataset": ds_kw, "control": nm, "run_id": rid, "rare_macro_f1": met_o["rare_macro_f1"], "benign_fpr": met_o["benign_fpr"]})
pd.DataFrame(h5_rows).to_csv("/kaggle/working/rev2_h5_controls.csv", index=False)
print("Saved rev2_h5_controls.csv", flush=True)

# =====================================================================
# 4. E1 / L4 / C8: Unified End-to-End CPU Cost Profiler (all 5 datasets incl unsw_official)
# =====================================================================
print("=== [4/5] Unified End-to-End CPU Cost Profiler (1T/4T + prep_mlp + RSS) ===", flush=True)
cost_rows = []
for ds_kw in ["botiot", "ciciot", "edge", "unsw_random", "unsw_official"]:
    if ds_kw == "unsw_official":
        p_c = find_dir("unsw_official", "X_train.parquet")
        X_tr_c = pd.read_parquet(p_c / "X_train.parquet")
        X_te_c = pd.read_parquet(p_c / "X_test.parquet")
        y_tr_c = np.load(p_c / "y_train.npy", allow_pickle=True)
        y_te_c = np.load(p_c / "y_test.npy", allow_pickle=True)
        g_tr_c = np.load(p_c / "groups_train.npy")
        sp_c = np.load(p_c / "splits.npz")
        Xtr0, ytr0, gtr0 = X_tr_c.iloc[sp_c["run0_train"]].reset_index(drop=True), y_tr_c[sp_c["run0_train"]], g_tr_c[sp_c["run0_train"]]
        Xte0 = X_te_c
        hp_c = json.loads((find_dir("unsw_random", "hpo_best.json") / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    else:
        p_c = find_dir(ds_kw, "splits.npz")
        X_c = pd.read_parquet(p_c / "X.parquet")
        y_c = np.load(p_c / "y.npy", allow_pickle=True)
        g_c = np.load(p_c / "groups.npy")
        sp_c = np.load(p_c / "splits.npz")
        Xtr0, ytr0, gtr0 = X_c.iloc[sp_c["run0_train"]].reset_index(drop=True), y_c[sp_c["run0_train"]], g_c[sp_c["run0_train"]]
        Xte0 = X_c.iloc[sp_c["run0_test"]].reset_index(drop=True)
        hp_c = json.loads((find_dir(ds_kw, "hpo_best.json") / "hpo_best.json").read_text()).get("best_hyperparameters", {})

    cls_c = sorted(list(np.unique(ytr0)))
    cb_bc = hp_c.get("cb", {"beta": 0.999}).get("beta", 0.999)
    cat_c = [c for c in Xtr0.columns if not pd.api.types.is_numeric_dtype(Xtr0[c])]
    num_c = [c for c in Xtr0.columns if pd.api.types.is_numeric_dtype(Xtr0[c])]

    pr_tr = TabularPreprocessor(cat_c, num_c, for_mlp=False, seed=10_000).fit(Xtr0)
    pr_ml = TabularPreprocessor(cat_c, num_c, for_mlp=True, seed=10_000).fit(Xtr0)
    Xtr_t, fn_c = pr_tr.transform_tree(Xtr0)
    Xtr_imp = pr_tr.transform_imputed_tree(Xtr0)
    Xtr_m = pr_ml.transform_mlp(Xtr0)
    ci_c = [fn_c.index(c) for c in cat_c if c in fn_c]
    sw_c = sample_weights(ytr0, class_weight_map(ytr0, scheme="cb", beta=cb_bc))

    # Time TabularPreprocessor_Tree & TabularPreprocessor_MLP (1T & 4T)
    X_single_df = Xte0.iloc[[0]]
    X_batch_df = Xte0.iloc[: min(10_000, len(Xte0))]
    for pname, fn_trans in [("TabularPreprocessor_Tree", pr_tr.transform_tree), ("TabularPreprocessor_MLP", pr_ml.transform_mlp)]:
        for _ in range(50):
            fn_trans(X_single_df)
        lats = []
        for _ in range(300):
            t0 = time.perf_counter_ns(); fn_trans(X_single_df); lats.append((time.perf_counter_ns() - t0) / 1000.0)
        t0 = time.perf_counter_ns()
        for _ in range(5):
            fn_trans(X_batch_df)
        dt_b = (time.perf_counter_ns() - t0) / 1e9
        cost_rows.append({"dataset": ds_kw, "learner": pname, "threads": 1, "single_median_us": float(np.median(lats)), "batch_flows_sec": float((5 * len(X_batch_df)) / dt_b), "disk_bytes": 0, "rss_mb": 0.0})

    # Models: LightGBM, XGBoost, RandomForest, MLP
    for nth in [1, 4]:
        torch.set_num_threads(nth)
        # LightGBM
        lg_p = dict(hp_c["lgbm"]); lg_p["n_jobs"] = nth
        if ds_kw == "edge": lg_p["max_delta_step"] = 2.0
        clf_lg, _ = train_lgbm(Xtr_t, ytr0, cls_c, sw_c, ci_c, params=lg_p, seed=10_000)
        Xte_t1, _ = pr_tr.transform_tree(X_single_df)
        Xte_tb, _ = pr_tr.transform_tree(X_batch_df)
        for _ in range(100): clf_lg.predict_proba(Xte_t1, num_threads=nth)
        l_mod, l_e2e = [], []
        for _ in range(500):
            t0 = time.perf_counter_ns(); _ = clf_lg.predict_proba(Xte_t1, num_threads=nth); l_mod.append((time.perf_counter_ns() - t0) / 1000.0)
            t1 = time.perf_counter_ns(); x1, _ = pr_tr.transform_tree(X_single_df); p1 = clf_lg.predict_proba(x1, num_threads=nth); _ = (1.0 - p1[0, 0]) > 0.98; l_e2e.append((time.perf_counter_ns() - t1) / 1000.0)
        t0 = time.perf_counter_ns()
        for _ in range(10): clf_lg.predict_proba(Xte_tb, num_threads=nth)
        bt_mod = (10 * len(X_batch_df)) / ((time.perf_counter_ns() - t0) / 1e9)
        t0 = time.perf_counter_ns()
        for _ in range(10): xb, _ = pr_tr.transform_tree(X_batch_df); clf_lg.predict_proba(xb, num_threads=nth)
        bt_e2e = (10 * len(X_batch_df)) / ((time.perf_counter_ns() - t0) / 1e9)
        buf = io.BytesIO(); pickle.dump(clf_lg, buf)
        cost_rows.append({"dataset": ds_kw, "learner": "LightGBM", "threads": nth, "single_median_us": float(np.median(l_mod)), "single_e2e_us": float(np.median(l_e2e)), "batch_flows_sec": float(bt_mod), "batch_e2e_flows_sec": float(bt_e2e), "disk_bytes": buf.tell(), "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0})

        # MLP (with prep_mlp E2E timing!)
        if nth == 1:
            clf_mlp, _ = train_mlp_model(
                Xtr_m, ytr0, gtr0, class_weight_map(ytr0, scheme="cb", beta=cb_bc), cls_c,
                lr=hp_c["mlp"]["lr"], dropout=hp_c["mlp"]["dropout"], seed=10_000, device="cpu",
            )
            clf_mlp.eval()
        def mlp_prob(x_arr):
            with torch.no_grad():
                return F.softmax(clf_mlp(torch.tensor(x_arr, dtype=torch.float32)), dim=1).numpy()
        Xte_m1 = pr_ml.transform_mlp(X_single_df)
        Xte_mb = pr_ml.transform_mlp(X_batch_df)
        for _ in range(100): mlp_prob(Xte_m1)
        l_mod, l_e2e = [], []
        for _ in range(500):
            t0 = time.perf_counter_ns(); _ = mlp_prob(Xte_m1); l_mod.append((time.perf_counter_ns() - t0) / 1000.0)
            t1 = time.perf_counter_ns(); xm1 = pr_ml.transform_mlp(X_single_df); pm1 = mlp_prob(xm1); _ = (1.0 - pm1[0, 0]) > 0.98; l_e2e.append((time.perf_counter_ns() - t1) / 1000.0)
        t0 = time.perf_counter_ns()
        for _ in range(10): mlp_prob(Xte_mb)
        bt_mod = (10 * len(X_batch_df)) / ((time.perf_counter_ns() - t0) / 1e9)
        t0 = time.perf_counter_ns()
        for _ in range(10): xmb = pr_ml.transform_mlp(X_batch_df); mlp_prob(xmb)
        bt_e2e = (10 * len(X_batch_df)) / ((time.perf_counter_ns() - t0) / 1e9)
        buf = io.BytesIO(); pickle.dump(clf_mlp, buf)
        cost_rows.append({"dataset": ds_kw, "learner": "MLP", "threads": nth, "single_median_us": float(np.median(l_mod)), "single_e2e_us": float(np.median(l_e2e)), "batch_flows_sec": float(bt_mod), "batch_e2e_flows_sec": float(bt_e2e), "disk_bytes": buf.tell(), "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0})
pd.DataFrame(cost_rows).to_csv("/kaggle/working/rev2_cost_unified_e2e.csv", index=False)
print("Saved rev2_cost_unified_e2e.csv", flush=True)

# =====================================================================
# 5. B9: Adversarial Benign-Mimicry Perturbation Sensitivity (run 0)
# =====================================================================
print("=== [5/5] Adversarial Perturbation Sensitivity (B9) ===", flush=True)
adv_rows = []
for ds_kw in ["unsw_random", "ciciot"]:
    p_d = find_dir(ds_kw, "splits.npz")
    h_d = find_dir(ds_kw, "hpo_best.json")
    rep_d = json.loads((p_d / "dataset_report.json").read_text())
    hp_d = json.loads((h_d / "hpo_best.json").read_text()).get("best_hyperparameters", {})
    cb_b = hp_d.get("cb", {"beta": 0.999}).get("beta", 0.999)
    rare_d = rep_d["rare_classes"]
    X_df = pd.read_parquet(p_d / "X.parquet")
    y_all = np.load(p_d / "y.npy", allow_pickle=True)
    sp_d = np.load(p_d / "splits.npz")
    cls_d = sorted(list(np.unique(y_all)))
    b_d = cls_d.index("Benign")
    att_d = [c for c in cls_d if c != "Benign"]
    att_cols_d = [cls_d.index(c) for c in att_d]
    cat_d = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
    num_d = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]

    tr_i, cal_i, te_i = sp_d["run0_train"], sp_d["run0_cal"], sp_d["run0_test"]
    Xtr, ytr = X_df.iloc[tr_i].reset_index(drop=True), y_all[tr_i]
    Xca, yca = X_df.iloc[cal_i].reset_index(drop=True), y_all[cal_i]
    Xte, yte = X_df.iloc[te_i].reset_index(drop=True), y_all[te_i]
    pr = TabularPreprocessor(cat_d, num_d, for_mlp=False, seed=10_000).fit(Xtr)
    Xtr_t, fn = pr.transform_tree(Xtr)
    Xca_t, _ = pr.transform_tree(Xca)
    ci = [fn.index(c) for c in cat_d if c in fn]
    sw = sample_weights(ytr, class_weight_map(ytr, scheme="cb", beta=cb_b))
    clf, _ = train_lgbm(Xtr_t, ytr, cls_d, sw, ci, params=hp_d["lgbm"], seed=10_000)
    Pca = clf.predict_proba(Xca_t)
    q, _, _ = gate_threshold(1.0 - Pca[yca == "Benign", b_d], alpha=0.01, rule="conformal")

    # Move attack numeric features toward benign centroid by fraction eps
    ben_mean = Xtr[ytr == "Benign"][num_d].mean()
    atk_m = yte != "Benign"
    for eps in [0.0, 0.1, 0.25, 0.5, 0.75]:
        Xp = Xte.copy()
        for nc in num_d:
            Xp.loc[atk_m, nc] = (1.0 - eps) * Xp.loc[atk_m, nc] + eps * ben_mean[nc]
        Xte_p, _ = pr.transform_tree(Xp)
        Pte = clf.predict_proba(Xte_p)
        flg = (1.0 - Pte[:, b_d]) > q
        yp = np.full(len(yte), "Benign", dtype=object)
        if np.any(flg):
            yp[flg] = np.array([att_d[i] for i in np.argmax(Pte[flg][:, att_cols_d], axis=1)], dtype=object)
        met, _ = compute_metrics(yte, yp, cls_d, rare_d)
        adv_rows.append({
            "dataset": ds_kw, "mimicry_eps": eps,
            "rare_macro_f1": met["rare_macro_f1"], "rare_macro_recall": met["rare_macro_recall"],
            "detection_rate": met["detection_rate"], "benign_fpr": met["benign_fpr"],
        })
pd.DataFrame(adv_rows).to_csv("/kaggle/working/rev2_adv_sensitivity.csv", index=False)
print("Saved rev2_adv_sensitivity.csv", flush=True)
'''


def write_nb(slug: str, title: str, cell2_code: str):
    kdir = KERNELS_DIR / slug
    kdir.mkdir(parents=True, exist_ok=True)
    ast.parse(CELL1_SETUP)
    ast.parse(cell2_code)

    nb = {
        "cells": [
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": CELL1_SETUP.splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": cell2_code.splitlines(keepends=True)},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    (kdir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")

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
        "kernel_sources": ALL_KERNEL_SOURCES,
        "model_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {kdir}")


if __name__ == "__main__":
    write_nb("rev2-core-controls", "rev2-core-controls", K1_CORE_CELL2)
    write_nb("rev2-hygiene-conformal", "rev2-hygiene-conformal", K2_HYGIENE_CELL2)
    write_nb("rev2-ablation-alloc-cost", "rev2-ablation-alloc-cost", K3_ABL_COST_CELL2)

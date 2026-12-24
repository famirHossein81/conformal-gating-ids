"""Compute all post-hoc audit tables from existing logs for §§1-18 remediation."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "stats" / "posthoc_audits.json"
out = {}

# 1. Global Holm + p_5x2
pc = pd.read_csv("stats/planned_comparisons_table.csv")
p_raws = pc["p_raw"].values
order = np.argsort(p_raws)
m = len(p_raws)
p_glob = np.empty(m)
running_max = 0.0
for rank, idx in enumerate(order):
    adj = min(1.0, p_raws[idx] * (m - rank))
    running_max = max(running_max, adj)
    p_glob[idx] = running_max
pc["p_holm_global"] = p_glob
pc["dz"] = pc["mean_diff"] / pc["std_diff"]
pc.to_csv("stats/planned_comparisons_table_full.csv", index=False)
pc.to_csv(ROOT / "stats" / "planned_comparisons_table.csv", index=False)
out["global_holm_examples"] = {
    "unsw_random_cb_p_glob": float(pc[(pc["dataset"]=="unsw_random")&(pc["comparison"]=="LGBM cb vs none")]["p_holm_global"].iloc[0]),
    "unsw_random_bal_p_glob": float(pc[(pc["dataset"]=="unsw_random")&(pc["comparison"]=="LGBM balanced vs none")]["p_holm_global"].iloc[0]),
    "unsw_official_cb_p_glob": float(pc[(pc["dataset"]=="unsw_official")&(pc["comparison"]=="LGBM cb vs none")]["p_holm_global"].iloc[0]),
    "ciciot_cb_p_glob": float(pc[(pc["dataset"]=="ciciot")&(pc["comparison"]=="LGBM cb vs none")]["p_holm_global"].iloc[0]),
    "botiot_cb_p_5x2": float(pc[(pc["dataset"]=="botiot")&(pc["comparison"]=="LGBM cb vs none")]["p_5x2"].iloc[0]),
}

# 2. Per-deployment conditional exceedance + enterprise Bayes precision (pi=1e-4 at alpha=0.001)
exc = {}
ent = {}
for ds in ["botiot", "ciciot", "edge", "unsw_random", "unsw_official"]:
    al = 0.02 if ds == "botiot" else 0.01
    g = pd.read_csv(f"results/{ds}/gate.csv")
    gb = g[(g["config_variant"]=="main")&(g["learner"]=="LightGBM")&(g["topology"]=="flat")&(g["weighting"]=="cb")&(g["rule"]=="conformal")&(np.isclose(g["alpha"], al))&(g["feasible"]==True)]
    fprs = gb["fp"].values / gb["n_benign_test"].values
    exc[ds] = {"alpha": al, "n_folds": int(len(fprs)), "n_exceed": int((fprs > al).sum()), "max_fpr": float(fprs.max()), "p95_fpr": float(np.quantile(fprs, 0.95))}

    ml = pd.read_csv(f"results/{ds}/metrics_long.csv")
    sub001 = ml[(ml["config_variant"]=="main")&(ml["learner"]=="LightGBM")&(ml["topology"]=="flat")&(ml["weighting"]=="cb")&(ml["rule"]=="conformal")&(np.isclose(ml["alpha"], 0.001))&(ml["assign"]=="A0")&(ml["feasible"]==True)]
    if not sub001.empty:
        piv = sub001.pivot_table(index="run_id", columns="metric", values="value")
        tpr = float(piv["detection_rate"].mean())
        fpr = float(piv["benign_fpr"].mean())
        pi_ent = 1e-4
        prec_ent = (pi_ent * tpr) / (pi_ent * tpr + (1 - pi_ent) * fpr) if (pi_ent * tpr + (1 - pi_ent) * fpr) > 0 else 0.0
        ent[ds] = {"tpr_001": tpr, "fpr_001": fpr, "enterprise_prec_1e4": float(prec_ent)}
out["conditional_exceedance"] = exc
out["enterprise_precision_alpha001"] = ent

# 3. Suppressed metrics + fit_seconds + code_version manifest summary
supp_summary = []
cv_manifest = []
for ds in ["botiot", "ciciot", "edge", "unsw_random", "unsw_official"]:
    al = 0.02 if ds == "botiot" else 0.01
    ml = pd.read_csv(f"results/{ds}/metrics_long.csv")
    tl = pd.read_csv(f"results/{ds}/train_log.csv")
    # Code version per config at primary operating point
    sub = ml[(ml["config_variant"]=="main")&(ml["rule"]=="conformal")&(np.isclose(ml["alpha"], al))&(ml["assign"]=="A0")&(ml["feasible"]==True)&(ml["metric"]=="rare_macro_f1")]
    for (lnr, topo, w), grp in sub.groupby(["learner", "topology", "weighting"]):
        cvs = grp["code_version"].value_counts().to_dict()
        cv_manifest.append({"dataset": ds, "learner": lnr, "topology": topo, "weighting": w, "n_runs": int(len(grp)), "code_versions": str(cvs)})

    # Suppressed metrics for flat LightGBM cb/none
    for w in ["none", "cb"]:
        s2 = ml[(ml["config_variant"]=="main")&(ml["learner"]=="LightGBM")&(ml["topology"]=="flat")&(ml["weighting"]==w)&(ml["rule"]=="conformal")&(np.isclose(ml["alpha"], al))&(ml["assign"]=="A0")&(ml["feasible"]==True)]
        p2 = s2.pivot_table(index="run_id", columns="metric", values="value")
        supp_summary.append({
            "dataset": ds, "weighting": w,
            "detection_rate": float(p2["detection_rate"].mean()),
            "balanced_accuracy": float(p2["balanced_accuracy"].mean()),
            "nonrare_attack_macro_f1": float(p2["nonrare_attack_macro_f1"].mean()) if "nonrare_attack_macro_f1" in p2 else np.nan,
            "fit_seconds_lgbm": float(tl[tl["model_id"].str.contains(f"lgbm__flat__{w}__main")]["fit_seconds"].mean()),
        })
out["suppressed_metrics"] = supp_summary
pd.DataFrame(cv_manifest).to_csv("stats/code_version_manifest.csv", index=False)

# 4. Raw-rare vs Sampled-rare comparison (C13)
raw_rare_cmp = []
for ds in ["botiot", "ciciot", "edge"]:
    rep = json.loads((ROOT / "dataset_reports" / f"{ds}_dataset_report.json").read_text())
    rc_raw = rep["raw_counts"]
    tot_atk_raw = sum(v for k, v in rc_raw.items() if k != "Benign")
    raw_rare = sorted([k for k, v in rc_raw.items() if k != "Benign" and (v / tot_atk_raw) < 0.02])
    samp_rare = sorted(rep["rare_classes"])
    al = 0.02 if ds == "botiot" else 0.01
    ml = pd.read_csv(f"results/{ds}/metrics_long.csv")
    for w in ["none", "cb"]:
        s3 = ml[(ml["config_variant"]=="main")&(ml["learner"]=="LightGBM")&(ml["topology"]=="flat")&(ml["weighting"]==w)&(ml["rule"]=="conformal")&(np.isclose(ml["alpha"], al))&(ml["assign"]=="A0")&(ml["feasible"]==True)]
        raw_cols = [f"f1__{c}" for c in raw_rare]
        s_raw = s3[s3["metric"].isin(raw_cols)].groupby("run_id")["value"].mean()
        raw_rare_cmp.append({
            "dataset": ds, "weighting": w,
            "n_raw_rare": len(raw_rare), "n_samp_rare": len(samp_rare),
            "raw_rare_f1_mean": float(s_raw.mean()), "raw_rare_f1_sd": float(s_raw.std(ddof=1)),
        })
out["raw_rare_comparison"] = raw_rare_cmp

# 5. Parquet SHA-256 hashes
hashes = {}
for p in sorted(Path("data/processed").glob("*/*.parquet")):
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    hashes[str(p).replace("\\", "/")] = {"bytes": p.stat().st_size, "sha256": h}
out["parquet_sha256"] = hashes

OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Saved stats/posthoc_audits.json and stats/code_version_manifest.csv")
print("Enterprise precisions:", json.dumps(ent, indent=2))
print("Raw rare cmp:", json.dumps(raw_rare_cmp, indent=2))
print("Conditional exceedance:", json.dumps(exc, indent=2))

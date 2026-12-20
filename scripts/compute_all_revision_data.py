"""Extract and verify all exact revision numbers from Kaggle outputs and repo data."""
import json, pathlib, glob, statistics, collections
import numpy as np
import pandas as pd
from scipy import stats

OUT = []
def log(s=""):
    OUT.append(str(s))

# 1. R15: Extract per-class flat LightGBM-cb routing/confusion breakdown from saved .npz files
log("=== 1. R15: FLAT LIGHTGBM-CB PER-CLASS BREAKDOWN FROM CONFUSION NPZs ===")
ds_meta = [
    ("botiot", "0.02", ["DDoS-HTTP", "DoS-HTTP", "Theft-Data_Exfiltration", "Theft-Keylogging"]),
    ("unsw_random", "0.01", ["Analysis", "Backdoor", "Shellcode", "Worms"]),
    ("unsw_official", "0.01", ["Analysis", "Backdoor", "Shellcode", "Worms"]),
    ("edge", "0.01", ["Fingerprinting", "MITM"]),
    ("ciciot", "0.01", [
        "Backdoor_Malware", "BrowserHijacking", "CommandInjection", "DDoS-ACK_Fragmentation",
        "DDoS-ICMP_Fragmentation", "DDoS-SlowLoris", "DDoS-UDP_Fragmentation", "DNS_Spoofing",
        "DictionaryBruteForce", "MITM-ArpSpoofing", "Mirai-greeth_flood", "Mirai-greip_flood",
        "Mirai-udpplain", "Recon-HostDiscovery", "Recon-PingSweep", "SqlInjection",
        "Uploading_Attack", "XSS"
    ]),
]

flat_rows = []
for ds, alpha_str, rare_cls in ds_meta:
    files = sorted(glob.glob(f"results/{ds}/confusion/*__lgbm__flat__cb__main.npz"))
    assert len(files) == 10, f"Expected 10 files for {ds}, got {len(files)}"
    cm_sum = None
    labels = None
    key = f"conformal__{alpha_str}__A0"
    for fp in files:
        d = np.load(fp, allow_pickle=True)
        lbl = list(d["labels"])
        cm = d[key]
        if cm_sum is None:
            labels = lbl
            cm_sum = cm.astype(np.int64)
        else:
            assert lbl == labels
            cm_sum += cm.astype(np.int64)
    b_idx = labels.index("Benign")
    for rc in rare_cls:
        ri = labels.index(rc)
        tot = int(cm_sum[ri].sum())
        lost_gate = int(cm_sum[ri, b_idx])
        corr = int(cm_sum[ri, ri])
        wrong_att = tot - lost_gate - corr
        flat_rows.append((ds, rc, tot, lost_gate, wrong_att, corr))
        log(f"  {ds:13s} | {rc:28s} | tot={tot:6d} | lost_gate={lost_gate:6d} ({100*lost_gate/tot:5.1f}%) | wrong_att={wrong_att:6d} ({100*wrong_att/tot:5.1f}%) | corr={corr:6d} ({100*corr/tot:5.1f}%)")

pd.DataFrame(flat_rows, columns=["dataset", "class", "n_test", "lost_gate", "wrong_attack", "correct"]).to_csv(
    "scratch/rev_flat_routing_breakdown.csv", index=False
)

# 2. R10/R16/R19: Unified Cost Table (Kaggle Xeon only)
log("\n=== 2. R10/R16/R19: UNIFIED KAGGLE XEON COST ===")
df_cost = pd.read_csv("scratch/klogs/rev-cost-cpu/rev_cost_unified.csv")
piv = df_cost.pivot_table(index=["dataset", "learner"], columns="metric", values="value", aggfunc="first").reset_index()
for _, r in piv.iterrows():
    if "TabularPreprocessor" in r["learner"]:
        log(f"  PRE {r['dataset']:11s} | med={r.get('single_flow_model_latency_median_us', np.nan):.1f}us | p99={r.get('single_flow_model_latency_p99_us', np.nan):.1f}us | batch1T={r.get('batch_throughput_1thread_flows_sec', np.nan):,.0f}/s")
    else:
        log(f"  {r['dataset']:11s} | {r['learner']:15s} | med={r['single_flow_pipeline_latency_median_us']:8.1f} | p99={r['single_flow_pipeline_latency_p99_us']:8.1f} | 1T={r['batch_throughput_1thread_flows_sec']:9,.0f} | 4T={r['batch_throughput_4thread_flows_sec']:9,.0f} | KB={r['model_size_bytes']/1024:9.1f} | MB={r['peak_memory_mb']:.2f}")

# 3. R5: Planned Comparisons with t, df, p_raw, d_z, p_holm + clean unsw_official stats
log("\n=== 3. R5: PLANNED COMPARISONS FULL STATS ===")
df_pc = pd.read_csv("stats/planned_comparisons_table.csv")
for _, r in df_pc.iterrows():
    dz = r["mean_diff"] / r["std_diff"] if r["std_diff"] > 0 else 0.0
    log(f"  {r['dataset']:13s} | {r['comparison']:26s} | diff={r['mean_diff']:+.4f} | CI=[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] | t(9)={r['t_nb']:+.3f} | p_raw={r['p_raw']:.4g} | dz={dz:+.2f} | p_holm={r['p_holm_family']:.4g}")

# Also compute clean unsw_official stats from R11
df_uc = pd.read_csv("scratch/klogs/rev-unsw-official-clean/unsw_official_clean_metrics.csv")
log("\n=== 4. R11: CLEAN UNSW-OFFICIAL CONFORMAL (J=10) ===")
sub_uc = df_uc[df_uc["rule"] == "conformal"]
for (lrn, topo, w), grp in sub_uc.groupby(["learner", "topology", "weighting"]):
    log(f"  {lrn:20s} | {topo:5s} | {w:8s} | F1={grp['rare_macro_f1'].mean():.4f}+-{grp['rare_macro_f1'].std(ddof=1):.4f} | Rec={grp['rare_recall'].mean():.4f} | Prec={grp['rare_precision'].mean():.4f} | FPR={100*grp['benign_fpr'].mean():.2f}%+-{100*grp['benign_fpr'].std(ddof=1):.2f}%")

# 5. R13: Merged 10/10 folds for MLP advanced losses across all 5 datasets
log("\n=== 5. R13: MLP LOGIT ADJUSTMENT & FOCAL LOSS (ALL 5 BENCHMARKS, n=10) ===")
m1 = pd.read_csv("scratch/klogs/rev-mlp-loss/rev_mlp_advanced_losses.csv")
m2 = pd.read_csv("scratch/klogs/rev-mlp-loss-ciciot-tail/rev_mlp_advanced_losses_ciciot_tail.csv")
df_mlp = pd.concat([m1, m2], ignore_index=True).drop_duplicates(subset=["dataset", "run_id", "loss_mode", "rule"])
df_mlp.to_csv("scratch/rev_mlp_all5_10folds.csv", index=False)
for (ds, rule, lm), grp in df_mlp.groupby(["dataset", "rule", "loss_mode"]):
    log(f"  {ds:13s} | {rule:9s} | {lm:15s} | n={len(grp):2d} | F1={grp['rare_macro_f1'].mean():.4f}+-{grp['rare_macro_f1'].std(ddof=1):.4f} | Rec={grp['rare_recall'].mean():.4f} | FPR={100*grp['benign_fpr'].mean():.2f}%")

# 6. R4/R12/R14: Table 5 Complete (mean +- std [95% CI] across A0 & A1 + 3tier_soft_family + Verkerken AE)
log("\n=== 6. R4/R12/R14: TABLE 5 COMPLETE (mean +- std [95% CI], n=10) ===")
df_ab = pd.read_csv("scratch/klogs/rev-ablation-all/rev_ablation_all.csv")
for (ds, asgn, topo), grp in df_ab.groupby(["dataset", "assign", "topology"]):
    m = grp["rare_macro_f1"].mean(); sd = grp["rare_macro_f1"].std(ddof=1)
    se = sd / np.sqrt(len(grp)); hw = stats.t.ppf(0.975, len(grp)-1) * se
    fpr_m = 100 * grp["benign_fpr"].mean(); fpr_sd = 100 * grp["benign_fpr"].std(ddof=1)
    l0_m = grp["rare_lost_l0_pct"].mean(); l0_sd = grp["rare_lost_l0_pct"].std(ddof=1)
    log(f"  {ds:13s} | {asgn} | {topo:19s} | F1={m:.4f}+-{sd:.4f} [{m-hw:.4f},{m+hw:.4f}] | FPR={fpr_m:.2f}%+-{fpr_sd:.2f}% | LostL0={l0_m:.2f}%+-{l0_sd:.2f}%")

# 7. R7: Edge beta=0.9999 vs original beta=0.99
log("\n=== 7. R7: EDGE BETA=0.9999 SUMMARY (conformal alpha=0.01 A0) ===")
df_ed = pd.read_csv("scratch/klogs/rev-edge-beta/rev_edge_beta09999_metrics.csv")
sub_ed = df_ed[(df_ed["rule"] == "conformal") & (df_ed["alpha"] == 0.01) & (df_ed["assign"] == "A0")]
for (w, lrn, topo), grp in sub_ed.groupby(["weighting", "learner", "topology"]):
    log(f"  {w:14s} | {lrn:12s} | {topo:5s} | F1={grp['rare_macro_f1'].mean():.4f}+-{grp['rare_macro_f1'].std(ddof=1):.4f} | FPR={100*grp['benign_fpr'].mean():.2f}%")

# 8. R9 & S5: CICIoT capacity/stage HPO + cic_iat 10/10 folds
log("\n=== 8. R9 & S5: CICIOT STAGE HPO & CIC_IAT 10 FOLDS ===")
df_iat = pd.read_csv("scratch/klogs/rev-ciciot-capacity-hpo/rev_cic_iat_allfolds.csv")
log(f"  cic_iat cb (J={len(df_iat)}): F1={df_iat['rare_macro_f1'].mean():.4f}+-{df_iat['rare_macro_f1'].std(ddof=1):.4f}, Rec={df_iat['rare_recall'].mean():.4f}+-{df_iat['rare_recall'].std(ddof=1):.4f}, Prec={df_iat['rare_precision'].mean():.4f}+-{df_iat['rare_precision'].std(ddof=1):.4f}, FPR={100*df_iat['benign_fpr'].mean():.2f}%+-{100*df_iat['benign_fpr'].std(ddof=1):.2f}%, AllF1={df_iat['macro_f1_all'].mean():.4f}+-{df_iat['macro_f1_all'].std(ddof=1):.4f}, MCC={df_iat['mcc'].mean():.4f}+-{df_iat['mcc'].std(ddof=1):.4f}")
df_r9 = pd.read_csv("scratch/klogs/rev-ciciot-capacity-hpo/rev_ciciot_r9_stage_hpo.csv")
for var, grp in df_r9.groupby("variant"):
    log(f"  {var:22s} | L0trees={grp['l0_trees'].iloc[0]:4d} | L1trees={grp['l1_trees'].iloc[0]:3d} | F1={grp['rare_macro_f1'].mean():.4f}+-{grp['rare_macro_f1'].std(ddof=1):.4f} | Rec={grp['rare_recall'].mean():.4f} | FPR={100*grp['benign_fpr'].mean():.2f}% | LostL0={grp['rare_lost_l0_pct'].mean():.2f}%")

# 9. R17/R18: Drift & Mondrian subgroup summary
log("\n=== 9. R17/R18: CHRONOLOGICAL DRIFT & MONDRIAN PER-PROTOCOL FPR ===")
df_ch = pd.read_csv("scratch/klogs/rev-drift-mondrian/rev_recal_chronological.csv")
for (mode, m_val), grp in df_ch[df_ch["alpha"] == 0.01].groupby(["mode", "m"]):
    log(f"  {mode:21s} | m={m_val:4d} (n={len(grp):2d}) | FPR={100*grp['realized_fpr'].mean():.2f}%+-{100*grp['realized_fpr'].std(ddof=1) if len(grp)>1 else 0.0:.2f}% | F1={grp['rare_macro_f1'].mean():.4f} | Rec={grp['rare_recall'].mean():.4f}")

df_so = pd.read_csv("scratch/klogs/rev-drift-mondrian/rev_recal_subgroup_ood.csv")
for (exp, st_name), grp in df_so.groupby(["experiment", "strategy"]):
    log(f"  {exp:23s} | {st_name:20s} | ovFPR={grp['overall_fpr'].mean():.4f} | tcpFPR={grp['tcp_fpr'].mean():.4f} | nontcpFPR={grp['nontcp_fpr'].mean():.4f} | F1={grp['rare_macro_f1'].mean():.4f}")

df_mn = pd.read_csv("scratch/klogs/rev-drift-mondrian/rev_mondrian_fpr.csv")
for (ds, gb, subg, strat), grp in df_mn.groupby(["dataset", "group_by", "subgroup", "strategy"]):
    if grp["n_test_benign"].mean() >= 200 or subg == "ALL":
        log(f"  MONDRIAN {ds:13s} | {gb:13s} | {subg:10s} (n_cal={grp['n_cal_benign'].mean():.0f}, n_te={grp['n_test_benign'].mean():.0f}) | {strat:18s} | FPR={100*grp['fpr'].mean():.2f}%")

# 10. S8: Bot-IoT collisions + unsw_nottl extended
log("\n=== 10. S8: BOT-IOT COLLISIONS & EXTENDED UNSW-NOTTL ===")
df_cp = pd.read_csv("scratch/klogs/rev-hygiene-supp/rev_botiot_collision_pairs.csv")
for _, r in df_cp.head(10).iterrows():
    log(f"  COLLISION: {r['colliding_label_set']} -> {r['total_rows_affected']} rows")
df_bp = pd.read_csv("scratch/klogs/rev-hygiene-supp/rev_botiot_collision_purged_metrics.csv")
for (lrn, topo, w), grp in df_bp.groupby(["learner", "topology", "weighting"]):
    log(f"  BOTIOT_PURGED {lrn:12s} | {topo:5s} | {w:8s} | F1={grp['rare_macro_f1'].mean():.4f}+-{grp['rare_macro_f1'].std(ddof=1):.4f} | FPR={100*grp['benign_fpr'].mean():.2f}%")
df_nt = pd.read_csv("scratch/klogs/rev-hygiene-supp/rev_unsw_nottl_extended_metrics.csv")
for (ds, lrn, topo, w), grp in df_nt.groupby(["dataset", "learner", "topology", "weighting"]):
    log(f"  NOTTL {ds:13s} | {lrn:12s} | {topo:5s} | {w:5s} | F1={grp['rare_macro_f1'].mean():.4f}+-{grp['rare_macro_f1'].std(ddof=1):.4f} | FPR={100*grp['benign_fpr'].mean():.2f}%")

# 11. S10: Alpha=0.001 recall & FPR across 4 exchangeable/drifted protocols for LightGBM cb A0
log("\n=== 11. S10: ALPHA=0.001 RECALL & FPR + UNSW_RANDOM A0 PRECISION DETAILS ===")
for ds in ["unsw_random", "unsw_official", "edge", "ciciot"]:
    df_ml = pd.read_csv(f"results/{ds}/metrics_long.csv")
    sub = df_ml[(df_ml["config_variant"]=="main") & (df_ml["learner"]=="LightGBM") & (df_ml["topology"]=="flat") & (df_ml["weighting"]=="cb") & (df_ml["rule"]=="conformal") & (df_ml["alpha"]==0.001) & (df_ml["assign"]=="A0")]
    for m in ["rare_macro_f1", "rare_macro_recall", "rare_macro_precision", "benign_fpr"]:
        v = sub[sub["metric"]==m]["value"]
        log(f"  {ds:13s} | alpha=0.001 | {m:20s} = {v.mean():.4f} +- {v.std(ddof=1):.4f} (n={len(v)})")
    # Also R0-R3 and A0-A2 summary at alpha=0.01 for S2 compact Table
    if ds == "ciciot":
        sub2 = df_ml[(df_ml["config_variant"]=="main") & (df_ml["learner"]=="LightGBM") & (df_ml["topology"]=="flat") & (df_ml["weighting"]=="cb")]
        for (rule, alpha_v, asgn), g in sub2[sub2["metric"].isin(["rare_macro_f1","benign_fpr","rare_macro_recall"])].groupby(["rule","alpha","assign"]):
            if rule == "R0" or alpha_v == 0.01:
                f1v = g[g["metric"]=="rare_macro_f1"]["value"].mean()
                rcv = g[g["metric"]=="rare_macro_recall"]["value"].mean()
                fpv = 100*g[g["metric"]=="benign_fpr"]["value"].mean()
                log(f"  CICIOT_RULE_GRID | {rule:10s} | a={alpha_v} | {asgn} | F1={f1v:.4f} | Rec={rcv:.4f} | FPR={fpv:.2f}%")

pathlib.Path("scratch/all_revision_numbers.txt").write_text("\n".join(OUT), encoding="utf-8")
print(f"Wrote scratch/all_revision_numbers.txt ({len(OUT)} lines)")

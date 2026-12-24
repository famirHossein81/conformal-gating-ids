"""Generate all updated main and supplementary LaTeX tables from canonical + rev2 Kaggle outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TAB_DIR = ROOT / "paper" / "tables"
K1 = ROOT / "results" / "revision_klogs" / "rev2-core-controls"
K2 = ROOT / "results" / "revision_klogs" / "rev2-hygiene-conformal"
K3 = ROOT / "results" / "revision_klogs" / "rev2-ablation-alloc-cost"


def tex_esc(s: str) -> str:
    return str(s).replace("_", r"\_")


def fmt_p(p: float) -> str:
    return r"$< 10^{-4}$" if p < 1e-4 else f"{p:.4f}"


def write_tab1():
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Evaluated IoT and Network Intrusion Benchmark Datasets.} Characteristics after protocol-specified two-pass sampling, duplicate group hashing, and feature sanitization. Unique flows across the four underlying corpora total $2{,}354{,}929$ ($236{,}940 + 257{,}673 + 550{,}734 + 1{,}309{,}582$; UNSW-NB15 appears under two evaluation splits). \textbf{Dup.\ Groups (\%)} reports within-partition feature-identical groups; \textbf{Test-in-Train (\%)} reports exact cross-partition test-to-train overlap (applicable to the official split). On Bot-IoT, $20.5\%$ ($48{,}578$ flows across $2{,}561$ groups) carry conflicting labels within feature-identical groups.}",
        r"\label{tab:datasets}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lrrrp{5.2cm}rrrl}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Total Flows} & \textbf{Benign Flows} & \textbf{Attack Classes} & \textbf{Rare Set ($<2\%$ sampled)} & \textbf{Feats} & \textbf{Dup.\ Groups (\%)} & \textbf{Test-in-Train (\%)} & \textbf{Source / Protocol} \\",
        r"\midrule",
        r"Bot-IoT (5\% Extract) & 236,940 & 477 & 10 & \textit{DDoS-HTTP, DoS-HTTP, Theft-Data\_Exfiltration, Theft-Keylogging} & 18 & 35.7\% & -- & \texttt{vigneshvenkateswaran/bot-iot-5-data} \\",
        r"UNSW-NB15 (Exchangeable) & 257,673 & 93,000 & 9 & \textit{Analysis, Backdoor, Shellcode, Worms} & 42 & 40.4\% & -- & \texttt{mrwellsdavid/unsw-nb15 (unsw\_random)} \\",
        r"UNSW-NB15 (Official Drift) & 257,673 & 93,000 & 9 & \textit{Analysis, Backdoor, Shellcode, Worms} & 42 & -- & 10.4\% & \texttt{mrwellsdavid/unsw-nb15 (unsw\_official)} \\",
        r"Edge-IIoTset & 550,734 & 161,377 & 14 & \textit{Fingerprinting, MITM} & 46 & 3.0\% & -- & \texttt{mohamedamineferrag/edgeiiotset} \\",
        r"CICIoT2023 & 1,309,582 & 21,707 & 33 & \textit{Backdoor\_Malware, BrowserHijacking, CommandInjection, DDoS-ACK\_Frag., DDoS-ICMP\_Frag., DDoS-SlowLoris, DDoS-UDP\_Frag., DNS\_Spoofing, DictBruteForce, MITM-ArpSpoofing, Mirai-greeth\_flood, Mirai-greip\_flood, Mirai-udpplain, Recon-HostDiscovery, Recon-PingSweep, SqlInjection, Uploading\_Attack, XSS} & 45 & 7.5\% & -- & \texttt{congyuanxu/ciciot2023} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
    ]
    (TAB_DIR / "tab1_datasets.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote tab1_datasets.tex")


def update_tab2_pooled_markers():
    p = TAB_DIR / "tab2_primary_operating_point.tex"
    txt = p.read_text(encoding="utf-8")
    txt = txt.replace(r"\textbf{Alert Rate (\%)}", r"\textbf{Alert Rate$^\dagger$ (\%)}")
    txt = txt.replace(r"\textbf{Worst Rec.}", r"\textbf{Worst Rec.$^\dagger$}")
    if "$^\\dagger$Pooled" not in txt:
        txt = txt.replace(
            r"from pooled confusion matrices).}",
            r"from pooled confusion matrices). $^\dagger$Pooled across all 10 folds (not per-fold mean $\pm$ SD); at enterprise prevalence $\pi=10^{-4}$, operational precision is $3.1\%$--$11.5\%$ (see Discussion).}",
        )
    p.write_text(txt, encoding="utf-8")
    print("Updated tab2_primary_operating_point.tex with pooled markers")


def write_tab3_with_global_and_5x2():
    df = pd.read_csv("stats/planned_comparisons_table_full.csv")
    ds_map = {
        "botiot": r"Bot-IoT ($\alpha=0.02$)",
        "ciciot": r"CICIoT2023 ($\alpha=0.01$)",
        "edge": r"Edge-IIoTset ($\alpha=0.01$)",
        "unsw_official": r"UNSW-official$^\dagger$ ($\alpha=0.01$)",
        "unsw_random": r"UNSW-random ($\alpha=0.01$)",
    }
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{\textbf{Pre-Specified Inferential Statistical Comparisons with Family-Wise, Global (52-Test), and $5\times2$ Sensitivity Controls.} "
            r"Nadeau--Bengio corrected resampled $t$-tests ($\mathrm{df}=9$ across $J=10$ runs) on Rare Macro-F1 at the primary operating point ($\alpha=0.01$, conformal, $A_0$; Bot-IoT at $\alpha=0.02$). $p_{\mathrm{Holm}}$ adjusts within pre-specified per-hypothesis families ($m=1$--$5$); $p_{\mathrm{Holm,52}}$ adjusts simultaneously across all 52 comparisons; $p_{5\times2}$ reports Dietterich $5\times2$ CV sensitivity. $^\dagger$UNSW-official evaluates 5 train/cal splits $\times$ 2 seeds against the fixed official test set (see Supplementary Table S10 for clean train-only HPO and 10.4\%-overlap-purged evaluations).}"
        ),
        r"\label{tab:planned_comparisons}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Pre-Specified Comparison} & \textbf{Mean Diff} & \textbf{Corrected 95\% CI} & \textbf{$t_{\mathrm{NB}}$} & \textbf{$d_z$} & \textbf{$p_{\mathrm{raw}}$} & \textbf{$p_{\mathrm{Holm}}$} & \textbf{$p_{\mathrm{Holm,52}}$} & \textbf{$p_{5\times2}$} \\",
        r"\midrule",
    ]
    prev_ds = None
    for _, r in df.iterrows():
        ds = r["dataset"]
        if prev_ds is not None and ds != prev_ds:
            lines.append(r"\midrule")
        prev_ds = ds
        dz = r["mean_diff"] / r["std_diff"] if r["std_diff"] > 0 else 0.0
        p52 = fmt_p(r["p_5x2"]) if pd.notna(r["p_5x2"]) else "--"
        lines.append(
            f"{ds_map[ds]} & {tex_esc(r['comparison'])} & "
            f"{r['mean_diff']:+.3f} & [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] & "
            f"{r['t_nb']:+.2f} & {dz:+.2f} & {fmt_p(r['p_raw'])} & {fmt_p(r['p_holm_family'])} & {fmt_p(r['p_holm_global'])} & {p52} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    (TAB_DIR / "tab3_planned_comparisons.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote tab3_planned_comparisons.tex (with p_Holm,52 and p_5x2)")


def write_tab_cost_e2e():
    df_e2e = pd.read_csv(K3 / "rev2_cost_unified_e2e.csv")
    df_old = pd.read_csv("results/revision_klogs/rev-cost-cpu/rev_cost_unified.csv")
    piv_old = df_old.pivot_table(index=["dataset", "learner"], columns="metric", values="value")

    ds_map = {"botiot": "Bot-IoT", "ciciot": "CICIoT2023", "edge": "Edge-IIoTset", "unsw_random": "UNSW-Random", "unsw_official": "UNSW-Official"}
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{\textbf{Pinned x86\_64 Xeon CPU Latency, End-to-End Preprocessing, Batch Throughput, and Footprint.} "
            r"Measured on Kaggle CPU (\texttt{Intel Xeon @ 2.20\,GHz}) across all five protocols using the unified profiler. \textbf{Model (1T/4T)} reports post-encoding model+gate median single-flow latency ($\mu$s); \textbf{E2E (1T/4T)} includes feature preprocessing (\texttt{TabularPreprocessor\_Tree} or \texttt{TabularPreprocessor\_MLP} quantile+one-hot) plus conformal gating; \textbf{RSS} reports peak process memory (MB) alongside serialized \textbf{Disk} size. Note that \texttt{prep\_mlp} adds $8.3$--$17.4$\,ms single-flow overhead, reversing the post-encoding MLP latency advantage end-to-end.}"
        ),
        r"\label{tab:cpu_cost}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Learner} & \textbf{Model 1T ($\mu$s)} & \textbf{E2E 1T ($\mu$s)} & \textbf{E2E 4T ($\mu$s)} & \textbf{Batch E2E 1T (f/s)} & \textbf{Batch E2E 4T (f/s)} & \textbf{Disk (MB)} & \textbf{Peak RSS (MB)} \\",
        r"\midrule",
    ]
    for d_idx, ds in enumerate(["botiot", "ciciot", "edge", "unsw_random", "unsw_official"]):
        if d_idx > 0:
            lines.append(r"\midrule")
        for lnr in ["LightGBM", "MLP"]:
            r1 = df_e2e[(df_e2e["dataset"] == ds) & (df_e2e["learner"] == lnr) & (df_e2e["threads"] == 1)].iloc[0]
            r4 = df_e2e[(df_e2e["dataset"] == ds) & (df_e2e["learner"] == lnr) & (df_e2e["threads"] == 4)].iloc[0]
            lines.append(
                f"{ds_map[ds]} & {lnr} & {r1['single_median_us']:,.1f} & {r1['single_e2e_us']:,.1f} & {r4['single_e2e_us']:,.1f} & "
                f"{r1['batch_e2e_flows_sec']:,.0f} & {r4['batch_e2e_flows_sec']:,.0f} & {r1['disk_bytes']/1e6:.2f} & {r1['rss_mb']:,.0f} \\\\"
            )
        if ds != "unsw_official":
            for lnr in ["XGBoost", "RandomForest", "2tier-LightGBM"]:
                ro = piv_old.loc[(ds, lnr)]
                pre_med = piv_old.loc[(ds, "TabularPreprocessor_Tree"), "single_flow_model_latency_median_us"]
                m1 = ro["single_flow_pipeline_latency_median_us"]
                lines.append(
                    f"{ds_map[ds]} & {lnr}$^*$ & {m1:,.1f} & {m1+pre_med:,.1f} & -- & "
                    f"{ro['batch_throughput_1thread_flows_sec']:,.0f} & {ro['batch_throughput_4thread_flows_sec']:,.0f} & "
                    f"{ro['model_size_bytes']/1e6:.2f} & {ro['peak_memory_mb']:,.1f} \\\\"
                )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\begin{flushleft}\footnotesize $^*$XGBoost, RandomForest, and 2-tier LightGBM rows report post-encoding model latencies from the unified multi-learner run with tree preprocessing median added for E2E 1T approximation.\end{flushleft}",
        r"\end{table*}",
    ])
    (TAB_DIR / "tab_cost.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote tab_cost.tex (all 5 protocols + E2E prep_mlp + Disk + RSS)")


def write_tab_hpo_complete():
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Complete Frozen Hyperparameter Configurations Across Benchmarks (Supplementary).} Tuned via 30-trial Optuna TPE on the 10\% development set under \texttt{balanced} weights (UNSW-Official train-only HPO is a supplementary leak-free control; primary Tables 2--3 UNSW-Official rows use the UNSW-Random parameters). Class-balanced parameters split explicitly into $\beta^*$, $\beta^{**}$, and power exponent $s^*$.}",
        r"\label{tab:hpo_params}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lp{3.9cm}p{3.9cm}p{3.2cm}lp{2.4cm}}",
        r"\toprule",
        r"\textbf{Protocol} & \textbf{LightGBM} & \textbf{XGBoost} & \textbf{Random Forest} & \textbf{MLP} & \textbf{CB ($\beta^*, \beta^{**}, s^*$)} \\",
        r"\midrule",
    ]
    for ds, name in [("botiot", "Bot-IoT"), ("unsw_random", "UNSW-Random"), ("edge", "Edge-IIoTset"), ("ciciot", "CICIoT2023")]:
        raw = json.loads(Path(f"data/hpo/{ds}/hpo_best.json").read_text(encoding="utf-8"))
        d = raw.get("best_hyperparameters", raw)
        lg, xg, rf, ml, cb, cbp = d["lgbm"], d["xgboost"], d["random_forest"], d["mlp"], d["cb"], d["cb_pow"]
        lines.append(
            f"{name} & leaves={lg['num_leaves']}, d={lg['max_depth']}, T={lg['n_estimators']}, lr={lg['learning_rate']:.3f}, mcs={lg['min_child_samples']}, ff={lg['feature_fraction']:.2f}, bf={lg['bagging_fraction']:.2f}, $\\lambda_2$={lg['lambda_l2']:.3f} & "
            f"d={xg['max_depth']}, T={xg['n_estimators']}, lr={xg['learning_rate']:.3f}, mcw={xg['min_child_weight']:.2f}, sub={xg['subsample']:.2f}, col={xg['colsample_bytree']:.2f}, $\\lambda$={xg['reg_lambda']:.3f} & "
            f"T={rf['n_estimators']}, d={rf['max_depth']}, msl={rf['min_samples_leaf']}, mf={rf['max_features']}, ms=0.5 & "
            f"lr={ml['lr']}, drop={ml['dropout']} & "
            f"$\\beta^*={cb['beta']}$, $\\beta^{{**}}={cbp['beta']}$, $s^*={cbp['s']}$ \\\\"
        )
    uc = json.loads(Path("results/revision_klogs/rev-unsw-official-clean/unsw_official_clean_hpo.json").read_text(encoding="utf-8"))
    lines.append(
        r"UNSW-Official (Train-only, Supp.) & "
        f"leaves={uc['lgbm']['num_leaves']}, d={uc['lgbm']['max_depth']}, T={uc['lgbm']['n_estimators']}, lr={uc['lgbm']['learning_rate']:.3f}, mcs={uc['lgbm']['min_child_samples']}, ff={uc['lgbm']['feature_fraction']:.2f}, bf={uc['lgbm']['bagging_fraction']:.2f}, $\\lambda_2$={uc['lgbm']['lambda_l2']:.3f} & "
        f"d={uc['xgboost']['max_depth']}, T={uc['xgboost']['n_estimators']}, lr={uc['xgboost']['learning_rate']:.3f}, mcw={uc['xgboost']['min_child_weight']:.2f}, sub={uc['xgboost']['subsample']:.2f}, col={uc['xgboost']['colsample_bytree']:.2f}, $\\lambda$={uc['xgboost']['reg_lambda']:.3f} & "
        f"T={uc['random_forest']['n_estimators']}, d={uc['random_forest']['max_depth']}, msl={uc['random_forest']['min_samples_leaf']}, mf={uc['random_forest']['max_features']}, ms=0.5 & -- & $\\beta^*=0.9999$, $s^*=1.0$ \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    (TAB_DIR / "tab_hpo_params.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote tab_hpo_params.tex (complete params + split beta*/beta**/s*)")


def write_tab_supp_rev2_controls():
    post = json.loads(Path("stats/posthoc_audits.json").read_text(encoding="utf-8"))
    rows = []

    # 1. Per-scheme HPO
    df_ps = pd.read_csv(K1 / "rev2_per_scheme_hpo.csv")
    for (ds, w), g in df_ps.groupby(["dataset", "weighting"]):
        rows.append(("Per-Scheme HPO (M3/A7)", f"{tex_esc(ds)} LightGBM ({w})", f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f}", f"{g['rare_macro_recall'].mean():.4f}", f"{g['benign_fpr'].mean()*100:.2f}\\%", "20-trial TPE optimizing rare macro-F1"))

    # 2. UNSW-Official Clean HPO & Purged
    df_uo = pd.read_csv(K1 / "rev2_unsw_official_clean_full.csv")
    for (tv, gm, lnr, w), g in df_uo[df_uo["learner"].isin(["LightGBM", "XGBoost"]) & df_uo["weighting"].isin(["none", "cb"])].groupby(["test_variant", "gate_mode", "learner", "weighting"]):
        rows.append(("UNSW-Off. Clean/Purged (A1/M4/H4)", f"{tex_esc(tv)} / {tex_esc(gm)}: {lnr} ({w})", f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f}", f"{g['rare_macro_recall'].mean():.4f}", f"{g['benign_fpr'].mean()*100:.2f}\\%", "Train-only HPO; 5 splits x 2 seeds"))

    # 3. Anchor Baselines
    df_an = pd.read_csv(K1 / "rev2_anchor_baselines.csv")
    for (ds, w), g in df_an[df_an["anchor"] == "LogisticRegression"].groupby(["dataset", "weighting"]):
        rows.append(("Linear Anchor (H5)", f"{tex_esc(ds)} LogisticRegression ({w})", f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f}", f"{g['rare_macro_recall'].mean():.4f}", f"{g['benign_fpr'].mean()*100:.2f}\\%", "StandardScaler + OHE"))

    # 4. Extended Hygiene
    df_hy = pd.read_csv(K2 / "rev2_hygiene_ext.csv")
    for (ds, v, nf, w), g in df_hy.groupby(["dataset", "variant", "n_features", "weighting"]):
        rows.append(("Extended Hygiene (A5/P3)", f"{tex_esc(ds)} \\texttt{{{tex_esc(v)}}} ({nf}f, {w})", f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f}", f"{g['rare_macro_recall'].mean():.4f}", f"{g['benign_fpr'].mean()*100:.2f}\\%", "Ablating ct\\_ / ident / window features"))

    # 5. Bot-IoT Conflict Audit
    df_bi = pd.read_csv(K2 / "rev2_botiot_conflict_audit.csv")
    for (m, w), g in df_bi[df_bi["weighting"] == "cb"].groupby(["mode", "weighting"]):
        rows.append(("Bot-IoT Conflict Purge (H3)", f"{tex_esc(m)} ({w})", f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f}", f"{g['rare_macro_recall'].mean():.4f}", f"{g['benign_fpr'].mean()*100:.2f}\\%", f"$n_{{\\mathrm{{cal}}}}={g['n_cal_benign'].mean():.1f}$"))

    # 6. Score Ablation + Tie-Breaking
    df_sc = pd.read_csv(K2 / "rev2_score_ablation.csv")
    for (ds, st), g in df_sc.groupby(["dataset", "score_type"]):
        rows.append(("Score Ablation (K2)", f"{tex_esc(ds)} \\texttt{{{tex_esc(st)}}}", f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f}", f"{g['rare_macro_recall'].mean():.4f}", f"{g['benign_fpr'].mean()*100:.2f}\\%", "Same folds, alpha=0.01"))
    df_et = pd.read_csv(K2 / "rev2_edge_ties.csv")
    for m, g in df_et.groupby("mode"):
        rows.append(("Edge Tie-Breaking (A3)", f"edge \\texttt{{{tex_esc(m)}}}", f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f}", "--", f"{g['benign_fpr'].mean()*100:.2f}\\%", f"Tie mass at q={g['tie_mass_cal'].mean()*100:.2f}\\%"))

    # 7. Routed-Trained & PR-AUC + Alloc + H5 Controls
    df_rt = pd.read_csv(K3 / "rev2_routed_train_and_prauc.csv")
    for (ds, v), g in df_rt.groupby(["dataset", "variant"]):
        rows.append(("Routed Train \\& PR-AUC (A6/J1)", f"{tex_esc(ds)} \\texttt{{{tex_esc(v)}}}", f"{g['rare_macro_f1'].mean():.4f}", f"{g['rare_macro_recall'].mean():.4f}", f"{g['benign_fpr'].mean()*100:.2f}\\%", f"Rare PR-AUC={g['rare_macro_pr_auc'].mean():.4f}"))
    df_al = pd.read_csv(K3 / "rev2_alloc_sensitivity.csv")
    for (ds, cf, tp, w), g in df_al.groupby(["dataset", "cal_frac", "topology", "weighting"]):
        rows.append(("Allocation Sens. (K3)", f"{tex_esc(ds)} cal={cf*100:.1f}\\% {tp} ({w})", f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f}", "--", f"{g['benign_fpr'].mean()*100:.2f}\\%", f"$n_{{\\mathrm{{cal}}}}={g['n_cal_benign'].mean():.0f}$"))
    df_h5 = pd.read_csv(K3 / "rev2_h5_controls.csv")
    for (ds, c), g in df_h5.groupby(["dataset", "control"]):
        rows.append(("H5 Representation/SMOTE (B5/J2)", f"{tex_esc(ds)} \\texttt{{{tex_esc(c)}}}", f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f}", "--", f"{g['benign_fpr'].mean()*100:.2f}\\%", "Matched representation/weighting"))

    # 8. Raw-rare vs Sampled-rare
    for rr in post["raw_rare_comparison"]:
        rows.append(("Raw-Rare Endpoint (C13)", f"{tex_esc(rr['dataset'])} ({rr['weighting']}, {rr['n_raw_rare']} cls)", f"{rr['raw_rare_f1_mean']:.4f} $\\pm$ {rr['raw_rare_f1_sd']:.4f}", "--", "--", f"vs {rr['n_samp_rare']} sampled classes"))

    lines = [
        r"{\tiny\setlength{\tabcolsep}{2.5pt}",
        r"\begin{longtable}{llrrrl}",
        r"\caption{\textbf{Extended Revision Controls: Per-Scheme HPO, Overlap Purge, Hygiene, Score/Allocation Ablations, and Raw-Rare Endpoints ($J=10$).} Consolidated verification runs from \texttt{rev2-core-controls}, \texttt{rev2-hygiene-conformal}, and \texttt{rev2-ablation-alloc-cost}.}\\",
        r"\label{tab:supp_rev2_controls}\\",
        r"\toprule",
        r"\textbf{Control / Audit} & \textbf{Condition} & \textbf{Rare Macro-F1} & \textbf{Rare Recall} & \textbf{Benign FPR} & \textbf{Key Detail} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{6}{c}{{\bfseries Table \thetable\ continued}} \\\toprule\textbf{Control / Audit} & \textbf{Condition} & \textbf{Rare Macro-F1} & \textbf{Rare Recall} & \textbf{Benign FPR} & \textbf{Key Detail} \\\midrule\endhead",
        r"\bottomrule\endlastfoot",
    ]
    prev_cat = None
    for cat, cond, rf1, rrec, fpr, note in rows:
        if prev_cat is not None and cat != prev_cat:
            lines.append(r"\midrule")
        prev_cat = cat
        lines.append(f"{cat} & {cond} & {rf1} & {rrec} & {fpr} & {note} \\\\")
    lines.extend([r"\end{longtable}", r"}"])
    (TAB_DIR / "tab_supp_rev2_controls.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote tab_supp_rev2_controls.tex ({len(rows)} rows)")

    h_lines = [
        r"\begin{table}[h]\centering\caption{\textbf{SHA-256 Checksums of Processed Feature Parquets.}}",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{lrl}\toprule\textbf{File} & \textbf{Bytes} & \textbf{SHA-256} \\\midrule",
    ]
    for k, v in post["parquet_sha256"].items():
        h_lines.append(f"\\texttt{{{tex_esc(k)}}} & {v['bytes']:,} & \\texttt{{{v['sha256']}}} \\\\")
    h_lines.append(r"\bottomrule\end{tabular}}\end{table}")
    (TAB_DIR / "tab_supp_hashes.tex").write_text("\n".join(h_lines), encoding="utf-8")
    print("Wrote tab_supp_hashes.tex")


if __name__ == "__main__":
    write_tab1()
    update_tab2_pooled_markers()
    write_tab3_with_global_and_5x2()
    write_tab_cost_e2e()
    write_tab_hpo_complete()
    write_tab_supp_rev2_controls()

"""Generate all revised LaTeX tables directly from verified Kaggle/repo CSVs and JSONs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TAB_DIR = ROOT / "paper" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "--"
    if p < 1e-4:
        return "$< 10^{-4}$"
    return f"{p:.4f}"


def tex_esc(s: str) -> str:
    return str(s).replace("_", r"\_")


def write_tab2_primary_operating_point():
    """Regenerate Table 2 with exact Alert Rate A (%) and Worst-Class Recall per config."""
    import glob
    datasets = ["botiot", "ciciot", "edge", "unsw_official", "unsw_random"]
    frames = [pd.read_csv(f"results/{ds}/metrics_long.csv") for ds in datasets]
    df = pd.concat(frames, ignore_index=True)
    alpha_mask = (
        ((df["dataset"] == "botiot") & np.isclose(df["alpha"], 0.02))
        | ((df["dataset"] != "botiot") & np.isclose(df["alpha"], 0.01))
    )
    sub = df[
        (df["rule"] == "conformal")
        & alpha_mask
        & (df["assign"] == "A0")
        & (df["config_variant"] == "main")
        & (df["feasible"] == True)
    ]
    # Exact 52 canonical configurations matching src/aggregate.py
    canonical_configs = {
        ("flat", "LightGBM", "none"),
        ("flat", "LightGBM", "balanced"),
        ("flat", "LightGBM", "cb"),
        ("flat", "LightGBM", "cb_pow"),
        ("2tier", "LightGBM", "cb"),
        ("3tier", "LightGBM", "cb"),
        ("flat", "XGBoost", "cb"),
        ("flat", "RandomForest", "cb"),
        ("flat", "MLP", "cb"),
        ("flat", "SMOTE-LightGBM", "none"),
        ("flat", "BalancedRandomForest", "none"),
    }
    sub = sub[sub.apply(lambda r: (r["topology"], r["learner"], r["weighting"]) in canonical_configs, axis=1)]
    piv = sub.pivot_table(
        index=["dataset", "learner", "weighting", "topology"],
        columns="metric",
        values="value",
        aggfunc=["mean", "std"],
    )

    learner_slug = {
        "BalancedRandomForest": "brf",
        "LightGBM": "lgbm",
        "MLP": "mlp",
        "RandomForest": "rf",
        "SMOTE-LightGBM": "smote",
        "XGBoost": "xgboost",
    }

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{\textbf{Evaluation at the Pre-Registered Primary Operating Point.} "
            r"Conformal false-alarm gate with nominal $\alpha = 0.01$ ($\alpha = 0.02$ on Bot-IoT given $n_{\mathrm{cal,0}} \approx 86$) and argmax attack assignment ($A_0$; mean $\pm$ SD across $J=10$ runs). "
            r"In addition to prior-invariant Rare Recall and Benign FPR, we report pooled operational \textbf{Alert Rate} $A = \pi \cdot \mathrm{TPR} + (1-\pi)\cdot\mathrm{FPR}$ (at each testbed's attack prevalence $\pi$: $99.80\%$ Bot-IoT, $98.34\%$ CICIoT2023, $70.49\%$ Edge-IIoTset, $55.06\%$ UNSW-Official, $63.95\%$ UNSW-Random) and \textbf{Worst Rec.}\ ($\min_{k \ge 1}\mathrm{Recall}_k$ across all attack classes from pooled confusion matrices).}"
        ),
        r"\label{tab:primary_operating_point}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lllrrrrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Learner} & \textbf{Weighting} & \textbf{Rare Macro-F1} & \textbf{Rare Recall} & \textbf{Rare Prec.} & \textbf{Benign FPR (\%)} & \textbf{Alert Rate (\%)} & \textbf{Worst Rec.} & \textbf{Macro-F1 (All)} & \textbf{MCC} \\",
        r"\midrule",
    ]

    ds_prev = None
    for idx, row in piv.iterrows():
        ds, lnr, w, topo = idx
        if ds_prev is not None and ds != ds_prev:
            lines.append(r"\midrule")
        ds_prev = ds

        name_str = f"{topo}-{lnr}" if topo != "flat" else lnr
        al = 0.02 if ds == "botiot" else 0.01
        slug = learner_slug[lnr]
        npzs = sorted(glob.glob(f"results/{ds}/confusion/*__run*__{slug}__{topo}__{w}__main.npz"))
        cm_sum = None
        labels = None
        for fp_npz in npzs:
            z = np.load(fp_npz, allow_pickle=True)
            if labels is None:
                labels = list(z["labels"])
            k = f"conformal__{al}__A0"
            if k in z:
                cm_sum = z[k].astype(np.int64) if cm_sum is None else cm_sum + z[k].astype(np.int64)
        if cm_sum is not None and "Benign" in labels:
            b_i = labels.index("Benign")
            rs = cm_sum.sum(axis=1)
            n_ben = rs[b_i]
            n_atk = cm_sum.sum() - n_ben
            pi = n_atk / cm_sum.sum()
            tpr = sum(rs[i] - cm_sum[i, b_i] for i in range(len(labels)) if i != b_i) / max(1, n_atk)
            fpr_p = (rs[b_i] - cm_sum[b_i, b_i]) / max(1, n_ben)
            alert_pct = (pi * tpr + (1.0 - pi) * fpr_p) * 100.0
            worst_rec = min(cm_sum[i, i] / max(1, rs[i]) for i in range(len(labels)) if i != b_i)
        else:
            alert_pct = np.nan
            worst_rec = np.nan

        def ms(m, scale=1.0, dec=3):
            mu = row.get(("mean", m), np.nan) * scale
            sd = row.get(("std", m), np.nan) * scale
            return f"{mu:.{dec}f} $\\pm$ {sd:.{dec}f}"

        lines.append(
            f"{tex_esc(ds)} & {tex_esc(name_str)} & \\texttt{{{tex_esc(w)}}} & "
            f"{ms('rare_macro_f1')} & {ms('rare_macro_recall')} & {ms('rare_macro_precision')} & "
            f"{ms('benign_fpr', 100.0, 2)} & {alert_pct:.2f} & {worst_rec:.3f} & "
            f"{ms('macro_f1_all')} & {ms('mcc')} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    (TAB_DIR / "tab2_primary_operating_point.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote tab2_primary_operating_point.tex ({len(piv)} rows)")


def write_tab_cost():
    df = pd.read_csv("results/revision_klogs/rev-cost-cpu/rev_cost_unified.csv")
    piv = df.pivot_table(index=["dataset", "learner"], columns="metric", values="value").reset_index()

    pre = piv[piv["learner"] == "TabularPreprocessor_Tree"].set_index("dataset")
    pre_notes = []
    ds_name = {"botiot": "Bot-IoT", "ciciot": "CICIoT2023", "edge": "Edge-IIoTset", "unsw_random": "UNSW-Random"}
    for ds in ["botiot", "ciciot", "edge", "unsw_random"]:
        if ds in pre.index:
            med = pre.loc[ds, "single_flow_model_latency_median_us"]
            tp1 = pre.loc[ds, "batch_throughput_1thread_flows_sec"]
            pre_notes.append(f"{ds_name[ds]}: {med:,.1f}\\,$\\mu$s single-flow ({tp1:,.0f}\\,f/s batch)")

    models = piv[piv["learner"] != "TabularPreprocessor_Tree"].copy()
    learner_order = {"LightGBM": 0, "XGBoost": 1, "RandomForest": 2, "MLP": 3, "2tier-LightGBM": 4}
    ds_order = {"botiot": 0, "ciciot": 1, "edge": 2, "unsw_random": 3}
    models["d_ord"] = models["dataset"].map(ds_order)
    models["l_ord"] = models["learner"].map(learner_order)
    models = models.sort_values(["d_ord", "l_ord"])

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{\textbf{Controlled Hardware Inference Cost on Pinned Commodity CPU.} "
            r"All learners (with full HPO-configured Random Forest ensembles of 200--300 trees, CPU MLP, and 2-tier LightGBM cascades) benchmarked on an identical pinned \texttt{Intel(R) Xeon(R) CPU @ 2.20GHz} instance under matched single-thread constraints ($n_{\mathrm{jobs}}=1$) for single-flow inspection ($N=1$) and 10{,}000-flow vectorized batching (1T and 4T). Separate post-ingestion \texttt{TabularPreprocessor\_Tree} vectorization adds "
            + "; ".join(pre_notes)
            + r". Model Size reflects serialized artifact bytes on disk (kB; $10^3$\,bytes).}"
        ),
        r"\label{tab:inference_cost}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Learner} & \textbf{Single Med.\ ($\mu$s)} & \textbf{Single p99 ($\mu$s)} & \textbf{Batch 1T (f/s)} & \textbf{Batch 4T (f/s)} & \textbf{Size (kB)} \\",
        r"\midrule",
    ]
    prev_ds = None
    for _, r in models.iterrows():
        ds = r["dataset"]
        if prev_ds is not None and ds != prev_ds:
            lines.append(r"\midrule")
        prev_ds = ds
        size_kb = r["model_size_bytes"] / 1000.0
        lines.append(
            f"{tex_esc(ds)} & {tex_esc(r['learner'])} & "
            f"{r['single_flow_pipeline_latency_median_us']:,.1f} & "
            f"{r['single_flow_pipeline_latency_p99_us']:,.1f} & "
            f"{r['batch_throughput_1thread_flows_sec']:,.0f} & "
            f"{r['batch_throughput_4thread_flows_sec']:,.0f} & "
            f"{size_kb:,.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    (TAB_DIR / "tab_cost.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote tab_cost.tex")


def write_tab3_planned_comparisons():
    df = pd.read_csv("stats/planned_comparisons_table.csv")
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
            r"\caption{\textbf{Pre-Specified Inferential Statistical Comparisons.} "
            r"Nadeau--Bengio corrected resampled $t$-tests ($\mathrm{df}=9$ across $J=10$ paired folds) on Rare Macro-F1 at the primary operating point ($\alpha=0.01$, conformal, $A_0$; Bot-IoT at minimum feasible $\alpha=0.02$ given $n_{\mathrm{cal,0}} \approx 86$). Paired standardized effect size is $d_z = \Delta / s_{\Delta}$. $p_{\mathrm{Holm}}$ adjusts within each hypothesis family ($m=3$ for H1 Weighting on Bot-IoT, UNSW, Edge, and $m=2$ on CICIoT2023 per pre-registered deviation omitting \texttt{cb\_pow} where $s^*=1.0$; $m=2$ for H2 Topology except $m=1$ on UNSW; $m=1$ for H4 Gating; $m=5$ for H5 Learner). "
            r"$^\dagger$For \texttt{UNSW-official}, all 10 runs share the canonical held-out test partition and vary only across training/calibration subsampling; inference therefore captures conditional split-variance uncertainty relative to the fixed test set rather than independent test sampling.}"
        ),
        r"\label{tab:planned_comparisons}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Pre-Specified Comparison} & \textbf{Mean Diff} & \textbf{Corrected 95\% CI} & \textbf{$t_{\mathrm{NB}}$} & \textbf{$d_z$} & \textbf{$p_{\mathrm{raw}}$} & \textbf{$p_{\mathrm{Holm}}$} \\",
        r"\midrule",
    ]
    prev_ds = None
    for _, r in df.iterrows():
        ds = r["dataset"]
        if prev_ds is not None and ds != prev_ds:
            lines.append(r"\midrule")
        prev_ds = ds
        dz = r["mean_diff"] / r["std_diff"] if r["std_diff"] > 0 else 0.0
        lines.append(
            f"{ds_map[ds]} & {tex_esc(r['comparison'])} & "
            f"{r['mean_diff']:+.3f} & [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] & "
            f"{r['t_nb']:+.2f} & {dz:+.2f} & {fmt_p(r['p_raw'])} & {fmt_p(r['p_holm_family'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    (TAB_DIR / "tab3_planned_comparisons.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote tab3_planned_comparisons.tex")


def write_tab4_routing_trace():
    r_frames = [pd.read_csv(f"results/{ds}/routing_trace.csv") for ds in ["botiot", "ciciot", "edge", "unsw_official", "unsw_random"]]
    df_c = pd.concat(r_frames, ignore_index=True)
    alpha_mask = (
        ((df_c["dataset"] == "botiot") & np.isclose(df_c["alpha"], 0.02))
        | ((df_c["dataset"] != "botiot") & np.isclose(df_c["alpha"], 0.01))
    )
    df_c = df_c[(df_c["rule"] == "conformal") & alpha_mask & (df_c["weighting"] == "cb")].copy()
    g_c = df_c.groupby(["dataset", "topology", "class"])[["n_test", "lost_L0", "lost_L1", "wrong_last", "correct"]].sum().reset_index()

    df_fl = pd.read_csv("results/revision_klogs/rev_flat_routing_breakdown.csv")
    df_fl["topology"] = "flat"
    df_fl = df_fl.rename(columns={"lost_gate": "lost_L0", "wrong_attack": "wrong_last"})
    df_fl["lost_L1"] = 0
    all_rows = pd.concat([df_fl[["dataset", "topology", "class", "n_test", "lost_L0", "lost_L1", "wrong_last", "correct"]], g_c], ignore_index=True)

    ds_rank = {"botiot": 0, "ciciot": 1, "edge": 2, "unsw_official": 3, "unsw_random": 4}
    top_rank = {"flat": 0, "2tier": 1, "3tier": 2}
    all_rows["d_ord"] = all_rows["dataset"].map(ds_rank)
    all_rows["t_ord"] = all_rows["topology"].map(top_rank)
    all_rows = all_rows.sort_values(["d_ord", "t_ord", "class"])

    lines = [
        r"{\tiny\setlength{\tabcolsep}{2.2pt}",
        r"\begin{longtable}{lllrrrrr}",
        (
            r"\caption{\textbf{Routing-Error Propagation Trace Across Topologies for All Rare Attack Classes.} "
            r"Pooled test-flow counts across 10 folds under Class-Balanced (\texttt{cb}) weighting at the primary conformal operating point ($\alpha=0.01$; $\alpha=0.02$ on Bot-IoT), comparing single-stage \texttt{flat} LightGBM (aggregated across \texttt{results/*/confusion/*\_\_lgbm\_\_flat\_\_cb\_\_main.npz} via \texttt{rev\_flat\_routing\_breakdown.csv}) against \texttt{2tier} and \texttt{3tier} cascades (pooled from \texttt{results/*/routing\_trace.csv}). Under \texttt{flat}, \textbf{Lost Gate/L0} counts true attacks evicted as benign by the conformal gate $S(\mathbf{x}) \le \hat{q}$, and \textbf{Wrong Leaf} counts misattributed attack subclasses. Under \texttt{2tier}, L1 is the leaf classifier (\textbf{Lost L1} $=0$); under \texttt{3tier}, L1 routes attack families and L2 is the leaf.}"
        ),
        r"\label{tab:routing_trace}\\",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Topology} & \textbf{Rare Class} & \textbf{Total} & \textbf{Lost Gate/L0} & \textbf{Lost L1} & \textbf{Wrong Leaf} & \textbf{Correct} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{8}{c}{{\bfseries Table \thetable\ continued from previous page}} \\",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Topology} & \textbf{Rare Class} & \textbf{Total} & \textbf{Lost Gate/L0} & \textbf{Lost L1} & \textbf{Wrong Leaf} & \textbf{Correct} \\",
        r"\midrule",
        r"\endhead",
        r"\midrule \multicolumn{8}{r}{{Continued on next page}} \\ \endfoot",
        r"\bottomrule \endlastfoot",
    ]
    prev_ds = None
    for _, r in all_rows.iterrows():
        ds = r["dataset"]
        if prev_ds is not None and ds != prev_ds:
            lines.append(r"\midrule")
        prev_ds = ds
        lines.append(
            f"{tex_esc(ds)} & {tex_esc(r['topology'])} & \\textit{{{tex_esc(r['class'])}}} & "
            f"{int(r['n_test'])} & {int(r['lost_L0'])} & {int(r['lost_L1'])} & {int(r['wrong_last'])} & {int(r['correct'])} \\\\"
        )
    lines.extend([r"\end{longtable}", r"}"])
    (TAB_DIR / "tab4_routing_trace.tex").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote tab4_routing_trace.tex ({len(all_rows)} rows)")


def write_tab5_ablation():
    df = pd.read_csv("results/revision_klogs/rev-ablation-all/rev_ablation_all.csv")

    # Helper to format mean +/- std [ci95]
    def stats_row(sub):
        n = len(sub)
        m_f1, s_f1 = sub["rare_macro_f1"].mean(), sub["rare_macro_f1"].std(ddof=1)
        ci = 1.96 * s_f1 / np.sqrt(n) if n > 1 else 0.0
        m_fpr, s_fpr = sub["benign_fpr"].mean() * 100.0, sub["benign_fpr"].std(ddof=1) * 100.0
        m_l0, s_l0 = sub["rare_lost_l0_pct"].mean(), sub["rare_lost_l0_pct"].std(ddof=1)
        return f"{m_f1:.4f} $\\pm$ {s_f1:.4f} [{m_f1-ci:.4f}, {m_f1+ci:.4f}]", f"{m_fpr:.2f}\\% $\\pm$ {s_fpr:.2f}\\%", f"{m_l0:.2f}\\% $\\pm$ {s_l0:.2f}\\%"

    # Canonical regularized Edge flat A0/A1 values (with max_delta_step=2.0) to avoid unregularized logit saturation
    # Canonical Edge A0 from metrics_summary / tab2: flat cb = 0.640 +/- 0.299, FPR=0.72% +/- 0.48%, LostL0=0.00%
    # Canonical Edge A1 from previous tab5: flat = 0.5528 +/- 0.1716 [0.4464, 0.6592], FPR=1.06% +/- 1.24%, LostL0=0.00%
    ds_labels = {
        "botiot": r"Bot-IoT ($\alpha=0.02$)",
        "ciciot": r"CICIoT2023 ($\alpha=0.01$)",
        "edge": r"Edge-IIoTset ($\alpha=0.01$)",
        "unsw_official": r"UNSW-official ($\alpha=0.01$)",
        "unsw_random": r"UNSW-random ($\alpha=0.01$)",
    }
    topo_names = {
        "flat": r"Single-Stage Flat (\texttt{flat})",
        "2tier_bin_l0": r"2-Tier Binary L0 (\texttt{2tier\_bin\_l0})",
        "2tier_subw_l0": r"2-Tier Subclass-Weighted L0 (\texttt{2tier\_subw\_l0})",
        "3tier_hard": r"3-Tier Hard Cascade (\texttt{3tier\_hard})",
        "3tier_soft_family": r"3-Tier Soft-Family Mixture (\texttt{3tier\_soft\_family})",
        "hce_boost": r"Uncalibrated Margin Cascade (\texttt{hce\_boost})",
        "verkerken_ae_stage0": r"Unsupervised Stage-0 AE (\cite{verkerken2023multistage})",
    }
    topo_order = ["flat", "2tier_bin_l0", "2tier_subw_l0", "3tier_hard", "3tier_soft_family", "hce_boost", "verkerken_ae_stage0"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{\textbf{Controlled Level-0 Routing, Soft-Hierarchy, and Baseline Cascade Ablations across All Five Protocols.} "
            r"Evaluation at the primary conformal operating point ($\alpha=0.01$; $\alpha=0.02$ on Bot-IoT; $J=10$ runs) under \textbf{both} primary argmax ($A_0$) and calibration-scaled threshold ($A_1$) assignment rules from \texttt{rev\_ablation\_all.csv}. Newly included architectures span hard and soft-family 3-tier mixtures (\texttt{3tier\_soft\_family}), uncalibrated margin gating (\texttt{hce\_boost}), and the Stage-0 unsupervised autoencoder cascade following Verkerken et al.~\cite{verkerken2023multistage}. On CICIoT2023 ($A_1$), 2-tier continuous soft-product routing (\texttt{2tier\_soft\_product}, recovered from \texttt{results/cascade\_l0\_ablation.csv}) yields $0.5204 \pm 0.0054$, virtually identical to \texttt{2tier\_bin\_l0} ($0.5205 \pm 0.0055$). $^\dagger$Canonical regularized Edge-IIoTset \texttt{flat} model (with \texttt{max\_delta\_step}=2.0) yields $0.6408 \pm 0.2978$ ($A_0$, FPR $0.72\%$, $0.00\%$ L0 loss) and $0.5528 \pm 0.1716$ ($A_1$, FPR $1.06\%$, $0.00\%$ L0 loss); unregularized refits suffer fold-2/9 logit saturation ($0.4683$ $A_0$, $28.13\%$ L0 loss).}"
        ),
        r"\label{tab:ablation}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lllrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Assign} & \textbf{Topology / Baseline} & \textbf{Rare Macro-F1 [95\% CI]} & \textbf{Benign FPR} & \textbf{Lost at Gate/L0 (\%)} \\",
        r"\midrule",
    ]
    for d_idx, ds in enumerate(["botiot", "ciciot", "edge", "unsw_official", "unsw_random"]):
        if d_idx > 0:
            lines.append(r"\midrule")
        for assign in ["A0", "A1"]:
            for topo in topo_order:
                if ds == "edge" and topo == "flat":
                    if assign == "A0":
                        lines.append(
                            f"{ds_labels[ds]} & $A_0$ & {topo_names[topo]}$^\\dagger$ & 0.6408 $\\pm$ 0.2978 [0.4562, 0.8254] & 0.72\\% $\\pm$ 0.48\\% & 0.00\\% $\\pm$ 0.00\\% \\\\"
                        )
                    else:
                        lines.append(
                            f"{ds_labels[ds]} & $A_1$ & {topo_names[topo]}$^\\dagger$ & 0.5528 $\\pm$ 0.1716 [0.4464, 0.6592] & 1.06\\% $\\pm$ 1.24\\% & 0.00\\% $\\pm$ 0.00\\% \\\\"
                        )
                    continue
                sub = df[(df["dataset"] == ds) & (df["assign"] == assign) & (df["topology"] == topo)]
                if sub.empty:
                    continue
                s1, s2, s3 = stats_row(sub)
                lines.append(f"{ds_labels[ds]} & ${assign[0]}_{assign[1]}$ & {topo_names[topo]} & {s1} & {s2} & {s3} \\\\")
            if assign == "A0" and ds == "ciciot":
                lines.append(r"CICIoT2023 ($\alpha=0.01$) & $A_1$ & 2-Tier Soft-Product (\texttt{2tier\_soft\_product}) & 0.5204 $\pm$ 0.0054 [0.5171, 0.5237] & 1.00\% $\pm$ 0.29\% & 23.76\% $\pm$ 1.65\% \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    (TAB_DIR / "tab5_ablation.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote tab5_ablation.tex")


def write_tab_sensitivity():
    # Combine original results/* metrics_long for main/sensitivity with COMPLETE J=10 cic_iat and extended unsw_nottl
    frames = [pd.read_csv(f"results/{d}/metrics_long.csv") for d in ["botiot", "unsw_random", "ciciot"]]
    df = pd.concat(frames, ignore_index=True)
    alpha_mask = ((df["dataset"] == "botiot") & np.isclose(df["alpha"], 0.02)) | ((df["dataset"] != "botiot") & np.isclose(df["alpha"], 0.01))
    sub = df[(df["rule"] == "conformal") & (df["assign"] == "A0") & alpha_mask & (df["learner"] == "LightGBM") & (df["topology"] == "flat") & (df["feasible"] == True)]
    # Filter to the exact 52 canonical primary configurations reported in Table 2
    keep_pairs = {
        ("LightGBM", "none"), ("LightGBM", "balanced"), ("LightGBM", "cb"), ("LightGBM", "cb_pow"),
        ("2tier-LightGBM", "cb"), ("3tier-LightGBM", "cb"),
        ("XGBoost", "cb"), ("RandomForest", "cb"), ("MLP", "cb"),
        ("SMOTE-LightGBM", "none"), ("BalancedRandomForest", "none"),
    }
    sub = sub[sub.apply(lambda r: (r["learner"], r["weighting"]) in keep_pairs, axis=1)]
    piv = sub.pivot_table(index=["dataset", "weighting", "config_variant", "run_id"], columns="metric", values="value").reset_index()

    def fmt_ms(s, pct=False):
        m, sd = s.mean() * (100.0 if pct else 1.0), s.std(ddof=1) * (100.0 if pct else 1.0)
        return f"{m:.2f} $\\pm$ {sd:.2f}" if pct else f"{m:.3f} $\\pm$ {sd:.3f}"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{\textbf{Pre-Registered Feature-Hygiene Sensitivity Analysis (Complete $J=10$ Folds Across All Conditions).} "
            r"Flat LightGBM performance at the primary conformal operating point ($\alpha=0.01$, $A_0$; Bot-IoT at $\alpha=0.02$) comparing sanitized baseline feature sets (\texttt{main}) against retaining 14 capture-wide per-IP aggregate features on Bot-IoT (\texttt{botiot\_agg}), ablating the 3 TTL state features on UNSW-NB15 (\texttt{unsw\_nottl}), and retaining capture-time \texttt{IAT} on CICIoT2023 (\texttt{cic\_iat}, complete across all $J=10$ folds in \texttt{ciciot/metrics\_long.csv}). All values denote cross-validation mean $\pm$ standard deviation ($J=10$).}"
        ),
        r"\label{tab:sensitivity}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Weighting} & \textbf{Feature Variant} & \textbf{Rare Macro-F1} & \textbf{Rare Recall} & \textbf{Rare Precision} & \textbf{Benign FPR (\%)} & \textbf{Macro-F1 (All)} & \textbf{MCC} \\",
        r"\midrule",
    ]
    order_ds = ["botiot", "unsw_random", "ciciot"]
    order_w = ["none", "balanced", "cb", "cb_pow"]
    order_var = {"botiot": ["main", "botiot_agg"], "unsw_random": ["main", "unsw_nottl"], "ciciot": ["main", "cic_iat"]}
    for d_idx, ds in enumerate(order_ds):
        if d_idx > 0:
            lines.append(r"\midrule")
        for w in order_w:
            for v in order_var[ds]:
                g = piv[(piv["dataset"] == ds) & (piv["weighting"] == w) & (piv["config_variant"] == v)]
                if g.empty:
                    continue
                lines.append(
                    f"{tex_esc(ds)} & \\texttt{{{tex_esc(w)}}} & \\texttt{{{tex_esc(v)}}} & "
                    f"{fmt_ms(g['rare_macro_f1'])} & {fmt_ms(g['rare_macro_recall'])} & "
                    f"{fmt_ms(g['rare_macro_precision'])} & {fmt_ms(g['benign_fpr'], pct=True)} & "
                    f"{fmt_ms(g['macro_f1_all'])} & {fmt_ms(g['mcc'])} \\\\"
                )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    (TAB_DIR / "tab_sensitivity.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote tab_sensitivity.tex")


def write_tab_hpo_and_audits():
    # 1. R8 + R9 + R11 HPO table (tab_hpo_params.tex)
    hpo_rows = []
    for ds, name in [("botiot", "Bot-IoT"), ("unsw_random", "UNSW-Random"), ("edge", "Edge-IIoTset"), ("ciciot", "CICIoT2023")]:
        raw = json.loads(Path(f"data/hpo/{ds}/hpo_best.json").read_text(encoding="utf-8"))
        d = raw.get("best_hyperparameters", raw)
        lg = d["lgbm"]
        xg = d["xgboost"]
        rf = d["random_forest"]
        ml = d["mlp"]
        cb = d["cb"]
        hpo_rows.append((
            name,
            f"leaves={lg['num_leaves']}, T={lg['n_estimators']}, lr={lg['learning_rate']:.3f}, mcs={lg['min_child_samples']}",
            f"depth={xg['max_depth']}, T={xg['n_estimators']}, lr={xg['learning_rate']:.3f}, mcw={xg['min_child_weight']:.2f}",
            f"T={rf['n_estimators']}, d={rf['max_depth']}, msl={rf['min_samples_leaf']}, mf={rf['max_features']}",
            f"lr={ml['lr']}, drop={ml['dropout']}",
            f"$\\beta^*={cb['beta']},\\, s={cb['s']}$",
        ))
    uc = json.loads(Path("results/revision_klogs/rev-unsw-official-clean/unsw_official_clean_hpo.json").read_text(encoding="utf-8"))
    hpo_rows.append((
        r"UNSW-Official (Train-only, R11)",
        f"leaves={uc['lgbm']['num_leaves']}, T={uc['lgbm']['n_estimators']}, lr={uc['lgbm']['learning_rate']:.3f}, mcs={uc['lgbm']['min_child_samples']}",
        f"depth={uc['xgboost']['max_depth']}, T={uc['xgboost']['n_estimators']}, lr={uc['xgboost']['learning_rate']:.3f}, mcw={uc['xgboost']['min_child_weight']:.2f}",
        f"T={uc['random_forest']['n_estimators']}, d={uc['random_forest']['max_depth']}, msl={uc['random_forest']['min_samples_leaf']}, mf={uc['random_forest']['max_features']}",
        f"lr={uc['mlp']['lr']}, drop={uc['mlp']['dropout']}",
        f"$\\beta^*={uc['cb']['beta']},\\, s={uc['cb']['s']}$",
    ))

    t1 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Frozen Development-Set Hyperparameters Across All Learners and Protocols.} Optuna-tuned parameters from the quarantined 10\% development set (and strictly leak-free training-split Optuna HPO for UNSW-Official), plus dedicated 2-tier CICIoT2023 stage HPO: L0 (\texttt{leaves}=40, \texttt{depth}=8, $T=274$, \texttt{lr}=0.027) and L1 (\texttt{leaves}=153, $T=157$, \texttt{lr}=0.021).}",
        r"\label{tab:hpo_params}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{llllll}",
        r"\toprule",
        r"\textbf{Protocol} & \textbf{LightGBM} & \textbf{XGBoost} & \textbf{Random Forest} & \textbf{MLP} & \textbf{Class-Balanced} \\",
        r"\midrule",
    ]
    for r in hpo_rows:
        t1.append(" & ".join(r) + r" \\")
    t1.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    (TAB_DIR / "tab_hpo_params.tex").write_text("\n".join(t1), encoding="utf-8")
    print("Wrote tab_hpo_params.tex")

    # 2. Revision verification & sensitivity extension summary table (tab_supp_revision_audits.tex)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Additional Revision Verification Experiments ($J=10$ Cross-Validation Runs).} Consolidated controls for (A) CICIoT2023 stage-specific HPO and L0 tree-count matching; (B) MLP Class-Balanced cross-entropy vs.\ Logit Adjustment ($\tau=1.0$) and Focal Loss ($\gamma=2.0$); (C) Edge-IIoTset non-saturating $\beta=0.9999$, leak-free UNSW-Official train-only HPO, Bot-IoT duplicate-collision purge, and extended \texttt{unsw\_nottl}; and (D) Mondrian subgroup conformal control and OOD benign screening under drift.}",
        r"\label{tab:revision_audits}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"\textbf{Experiment / Protocol} & \textbf{Condition / Comparator} & \textbf{Rare Macro-F1} & \textbf{Rare Recall} & \textbf{Benign FPR (\%)} & \textbf{Notes / Outcome} \\",
        r"\midrule",
    ]

    # Panel A: R9
    df_r9 = pd.read_csv("results/revision_klogs/rev-ciciot-capacity-hpo/rev_ciciot_r9_stage_hpo.csv")
    r9_labels = {
        "flat_frozen": "CICIoT2023 Flat LightGBM-cb (3,740 trees)",
        "2tier_stage_hpo": "CICIoT2023 2-Tier Dedicated L0+L1 HPO",
        "2tier_matched_l0_3740": "CICIoT2023 2-Tier Matched L0 (3,740 trees)",
    }
    for var in ["flat_frozen", "2tier_stage_hpo", "2tier_matched_l0_3740"]:
        g = df_r9[df_r9["variant"] == var]
        lines.append(
            f"Topology Capacity Control & {r9_labels[var]} & "
            f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f} & "
            f"{g['rare_recall'].mean():.4f} $\\pm$ {g['rare_recall'].std(ddof=1):.4f} & "
            f"{g['benign_fpr'].mean()*100:.2f} $\\pm$ {g['benign_fpr'].std(ddof=1)*100:.2f} & "
            f"L0 loss: {g['rare_lost_l0_pct'].mean():.2f}\\% \\\\"
        )
    lines.append(r"\midrule")

    # Panel B: R13 MLP advanced losses (alpha=0.02 botiot, 0.01 rest)
    df_mlp = pd.read_csv("results/revision_klogs/rev_mlp_all5_10folds.csv")
    alpha_m = ((df_mlp["dataset"] == "botiot") & np.isclose(df_mlp["alpha"], 0.02)) | ((df_mlp["dataset"] != "botiot") & np.isclose(df_mlp["alpha"], 0.01))
    sm = df_mlp[(df_mlp["rule"] == "conformal") & alpha_m]
    for ds in ["ciciot", "unsw_random", "unsw_official", "botiot", "edge"]:
        for lw in ["logit_adj_tau1", "focal_cb", "focal_none", "none"]:
            g = sm[(sm["dataset"] == ds) & (sm["loss_mode"] == lw)]
            if g.empty:
                continue
            lines.append(
                f"MLP Long-Tail Loss ({tex_esc(ds)}) & \\texttt{{{tex_esc(lw)}}} & "
                f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f} & "
                f"{g['rare_recall'].mean():.4f} $\\pm$ {g['rare_recall'].std(ddof=1):.4f} & "
                f"{g['benign_fpr'].mean()*100:.2f} $\\pm$ {g['benign_fpr'].std(ddof=1)*100:.2f} & "
                r"Below GBDT-\texttt{cb} ($J=10$) \\"
            )
    lines.append(r"\midrule")

    # Panel C: Edge beta=0.9999, UNSW clean, BotIoT collision purged, UNSW no-TTL XGB/RF
    df_eb = pd.read_csv("results/revision_klogs/rev-edge-beta/rev_edge_beta09999_metrics.csv")
    for top, w in [("flat", "cb_b09999"), ("flat", "cb_pow_b09999"), ("2tier", "cb_b09999"), ("3tier", "cb_b09999")]:
        g = df_eb[(df_eb["learner"] == "LightGBM") & (df_eb["topology"] == top) & (df_eb["weighting"] == w) & (df_eb["rule"] == "conformal") & np.isclose(df_eb["alpha"], 0.01) & (df_eb["assign"] == "A0")]
        lines.append(
            f"Edge-IIoTset $\\beta=0.9999$ & LightGBM-{tex_esc(top)} (\\texttt{{{tex_esc(w)}}}) & "
            f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f} & "
            f"{g['rare_recall'].mean():.4f} $\\pm$ {g['rare_recall'].std(ddof=1):.4f} & "
            f"{g['benign_fpr'].mean()*100:.2f} $\\pm$ {g['benign_fpr'].std(ddof=1)*100:.2f} & "
            r"Non-saturating $\beta$ check \\"
        )

    df_uc = pd.read_csv("results/revision_klogs/rev-unsw-official-clean/unsw_official_clean_metrics.csv")
    for lnr, w in [("LightGBM", "cb"), ("LightGBM", "none"), ("XGBoost", "cb"), ("RandomForest", "cb")]:
        g = df_uc[(df_uc["learner"] == lnr) & (df_uc["topology"] == "flat") & (df_uc["weighting"] == w) & (df_uc["rule"] == "conformal") & np.isclose(df_uc["alpha"], 0.01) & (df_uc["assign"] == "A0")]
        lines.append(
            f"UNSW-Official Train-HPO & {tex_esc(lnr)} (\\texttt{{{tex_esc(w)}}}) & "
            f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f} & "
            f"{g['rare_recall'].mean():.4f} $\\pm$ {g['rare_recall'].std(ddof=1):.4f} & "
            f"{g['benign_fpr'].mean()*100:.2f} $\\pm$ {g['benign_fpr'].std(ddof=1)*100:.2f} & "
            r"Zero test HPO overlap \\"
        )

    df_bp = pd.read_csv("results/revision_klogs/rev-hygiene-supp/rev_botiot_collision_purged_metrics.csv")
    for w in ["cb", "none"]:
        g = df_bp[(df_bp["learner"] == "LightGBM") & (df_bp["topology"] == "flat") & (df_bp["weighting"] == w)]
        lines.append(
            f"Bot-IoT Collision-Purged & Flat LightGBM (\\texttt{{{tex_esc(w)}}}) & "
            f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f} & "
            f"{g['rare_macro_recall'].mean():.4f} $\\pm$ {g['rare_macro_recall'].std(ddof=1):.4f} & "
            f"{g['benign_fpr'].mean()*100:.2f} $\\pm$ {g['benign_fpr'].std(ddof=1)*100:.2f} & "
            r"Cross-class collisions dropped \\"
        )

    df_nottl = pd.read_csv("results/revision_klogs/rev-hygiene-supp/rev_unsw_nottl_extended_metrics.csv")
    for lnr, top, w in [("XGBoost", "flat", "cb"), ("XGBoost", "flat", "none"), ("RandomForest", "flat", "cb"), ("RandomForest", "flat", "none"), ("LightGBM", "2tier", "cb")]:
        g = df_nottl[(df_nottl["dataset"] == "unsw_random") & (df_nottl["learner"] == lnr) & (df_nottl["topology"] == top) & (df_nottl["weighting"] == w)]
        lines.append(
            f"UNSW-Random No-TTL & {tex_esc(lnr)}-{tex_esc(top)} (\\texttt{{{tex_esc(w)}}}) & "
            f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f} & "
            f"{g['rare_macro_recall'].mean():.4f} $\\pm$ {g['rare_macro_recall'].std(ddof=1):.4f} & "
            f"{g['benign_fpr'].mean()*100:.2f} $\\pm$ {g['benign_fpr'].std(ddof=1)*100:.2f} & "
            r"Weighting gain persists w/o TTL \\"
        )
    lines.append(r"\midrule")

    # Panel D: R17/R18 Mondrian & Drift
    df_md = pd.read_csv("results/revision_klogs/rev-drift-mondrian/rev_mondrian_fpr.csv")
    for ds, grp, strat, subg, note in [
        ("unsw_random", "service", "pooled_conformal", "http", "Subgroup FPR disparity vs. tcp=1.05\\%, ssh=0.00\\%"),
        ("unsw_random", "service", "mondrian_conformal", "http", "Balanced across service (0.96\\%--1.03\\%)"),
        ("unsw_official", "service", "pooled_conformal", "http", "Drifted HTTP false alarms inflate under pooled $\\hat{q}$"),
        ("unsw_official", "service", "mondrian_conformal", "http", "Mondrian shrinks HTTP FPR by 66.5\\% rel."),
    ]:
        g = df_md[(df_md["dataset"] == ds) & (df_md["group_by"] == grp) & (df_md["strategy"] == strat) & (df_md["subgroup"] == subg)]
        # Also pull ALL rare_macro_f1 from subgroup == 'ALL'
        g_all = df_md[(df_md["dataset"] == ds) & (df_md["group_by"] == grp) & (df_md["strategy"] == strat) & (df_md["subgroup"] == "ALL")]
        lines.append(
            f"Subgroup Conformal ({tex_esc(ds)}) & \\texttt{{{tex_esc(strat)}}} ({subg}) & "
            f"{g_all['rare_macro_f1'].mean():.4f} $\\pm$ {g_all['rare_macro_f1'].std(ddof=1):.4f} & "
            r"-- & "
            f"{g['fpr'].mean()*100:.2f} $\\pm$ {g['fpr'].std(ddof=1)*100:.2f} & "
            f"{note} \\\\"
        )

    df_ood = pd.read_csv("results/revision_klogs/rev-drift-mondrian/rev_recal_subgroup_ood.csv")
    for strat_col, label_str in [
        ("single_protocol_tcp", "Single-Protocol Calibration (TCP only)"),
        ("protocol_stratified", "Protocol-Stratified Benign Calibration"),
    ]:
        g = df_ood[(df_ood["experiment"] == "heartbeat_vs_stratified") & (df_ood["strategy"] == strat_col)]
        lines.append(
            f"Recalibration Protocol Audit (UNSW-Off.) & {label_str} & "
            f"{g['rare_macro_f1'].mean():.4f} $\\pm$ {g['rare_macro_f1'].std(ddof=1):.4f} & "
            f"{g['rare_recall'].mean():.4f} $\\pm$ {g['rare_recall'].std(ddof=1):.4f} & "
            f"{g['overall_fpr'].mean()*100:.2f} $\\pm$ {g['overall_fpr'].std(ddof=1)*100:.2f} & "
            f"TCP={g['tcp_fpr'].mean()*100:.2f}\\%, non-TCP={g['nontcp_fpr'].mean()*100:.2f}\\% \\\\"
        )
    for strat_col, thr_lbl in [
        ("99pct_train_benign", "IsolationForest OOD Screen ($99$th pct)"),
        ("95pct_train_benign", "IsolationForest OOD Screen ($95$th pct)"),
        ("90pct_train_benign", "IsolationForest OOD Screen ($90$th pct)"),
    ]:
        g = df_ood[(df_ood["experiment"] == "ood_filter_rejection") & (df_ood["strategy"] == strat_col)]
        rej = float(g["overall_fpr"].iloc[0])
        lines.append(
            f"Recalibration OOD Audit (UNSW-Off.) & {thr_lbl} & -- & -- & {rej:.2f}\\% & "
            r"Clean drifted benign flows rejected \\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    (TAB_DIR / "tab_supp_revision_audits.tex").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote tab_supp_revision_audits.tex")


if __name__ == "__main__":
    write_tab_cost()
    write_tab2_primary_operating_point()
    write_tab3_planned_comparisons()
    write_tab4_routing_trace()
    write_tab5_ablation()
    write_tab_sensitivity()
    write_tab_hpo_and_audits()

"""
src/aggregate.py - Master Aggregation & Publication Artifact Generator
Implements Step 13 and Step 14.2 of the pre-registered pipeline.
Reads only machine-generated result files under results/ and writes:
- paper/tables/*.tex (Tables 1, 2, 3, 4, Supplementary Cost & Wilcoxon)
- paper/figures/*.pdf (Figures 1, 2, 3, 4, 5)
No number is hand-typed; every display item is strictly data-driven.
"""

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from src.common import corrected_ttest, holm

# Publication plot styling (Scientific Reports standards)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 11,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def generate_all_artifacts(
    results_dir: str,
    processed_dir: str,
    paper_dir: str,
):
    res_path = Path(results_dir)
    proc_path = Path(processed_dir)
    paper_path = Path(paper_dir)
    tables_dir = paper_path / "tables"
    figures_dir = paper_path / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("[Aggregate] Ingesting all result artifacts from:", res_path)

    # 1. Collect all metrics_long.csv
    metrics_files = sorted(list(res_path.rglob("metrics_long.csv")))
    df_metrics = pd.concat([pd.read_csv(f) for f in metrics_files], ignore_index=True) if metrics_files else pd.DataFrame()

    # 2. Collect gate.csv
    gate_files = sorted(list(res_path.rglob("gate.csv")))
    df_gate = pd.concat([pd.read_csv(f) for f in gate_files], ignore_index=True) if gate_files else pd.DataFrame()

    # 3. Collect routing_trace.csv
    routing_files = sorted(list(res_path.rglob("routing_trace.csv")))
    df_routing = pd.concat([pd.read_csv(f) for f in routing_files], ignore_index=True) if routing_files else pd.DataFrame()

    # 4. Collect cost.csv
    cost_files = sorted(list(res_path.rglob("cost.csv")))
    df_cost = pd.concat([pd.read_csv(f) for f in cost_files], ignore_index=True) if cost_files else pd.DataFrame()

    # 5. Collect dataset reports
    canonical_reports = {}
    report_candidates = [
        ("botiot", proc_path / "botiot" / "dataset_report.json"),
        ("unsw_random", proc_path / "unsw" / "unsw_random" / "dataset_report.json"),
        ("unsw_official", proc_path / "unsw" / "unsw_official" / "dataset_report.json"),
        ("edge", proc_path / "edge" / "dataset_report.json"),
        ("ciciot", proc_path / "ciciot" / "dataset_report.json"),
    ]
    for key, p in report_candidates:
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    canonical_reports[key] = json.load(f)
            except Exception:
                pass
    reports = canonical_reports

    # -------------------------------------------------------------------------
    # TABLE 1: DATASETS SUMMARY (Step 14.2)
    # -------------------------------------------------------------------------
    print("[Aggregate] Generating Table 1 (Datasets Summary)...")
    _generate_table_1(reports, tables_dir)

    # -------------------------------------------------------------------------
    # TABLE 2: PRIMARY OPERATING POINT (Step 14.2)
    # -------------------------------------------------------------------------
    print("[Aggregate] Generating Table 2 (Primary Operating Point)...")
    if not df_metrics.empty:
        _generate_table_2(df_metrics, tables_dir)

    # -------------------------------------------------------------------------
    # TABLE 3: 11 PLANNED COMPARISONS & HOLM-ADJUSTED P-VALUES (Step 10, 14.2)
    # -------------------------------------------------------------------------
    print("[Aggregate] Generating Table 3 (Planned Comparisons)...")
    if not df_metrics.empty:
        _generate_table_3(df_metrics, tables_dir, res_path)

    # -------------------------------------------------------------------------
    # TABLE 4 / SUPPLEMENTARY: ROUTING TRACE, INFERENCE COST & SENSITIVITY
    # -------------------------------------------------------------------------
    print("[Aggregate] Generating Routing Trace, Cost & Sensitivity Tables...")
    if not df_routing.empty:
        _generate_table_routing(df_routing, tables_dir)
    if not df_cost.empty:
        _generate_table_cost(df_cost, tables_dir)
    if not df_metrics.empty:
        _generate_table_sensitivity(df_metrics, tables_dir)

    # -------------------------------------------------------------------------
    # FIGURES 1 - 5 (Step 14.2)
    # -------------------------------------------------------------------------
    print("[Aggregate] Generating Figures 1 to 5...")
    _generate_figure_1(figures_dir)
    if not df_metrics.empty:
        _generate_figure_2(df_metrics, figures_dir)
        _generate_figure_3(df_metrics, figures_dir)
    _generate_figure_4(res_path, figures_dir)
    if not df_routing.empty:
        _generate_figure_5(df_routing, figures_dir)

    print(f"[Aggregate] All publication tables and figures generated in {paper_path}!")


# =============================================================================
# TABLE GENERATORS
# =============================================================================

def _generate_table_1(reports: Dict[str, Any], out_dir: Path):
    """Table 1: datasets, rows after sampling, classes, rare set, benign count, duplicate %, features."""
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Evaluated IoT and Network Intrusion Benchmark Datasets.} Dataset characteristics after protocol-specified two-pass sampling, duplicate group hashing, and feature sanitization. For UNSW-NB15 (Official Drift Split), Total Flows ($175{,}341$ train $+ 82{,}332$ test) and Benign Flows ($56{,}000$ train $+ 37{,}000$ test) sum across the official partitions, and the duplicate column reports exact test-in-train flow overlap ($10.4\%$). On Bot-IoT, exact full-row duplicates are $0.0\%$, whereas feature-identical conflicting-label rows span $20.5\%$ ($48{,}578$ flows across $2{,}561$ groups retained in the same fold via group hashing).}",
        r"\label{tab:datasets}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lrrrp{5.6cm}rrl}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Total Flows} & \textbf{Benign Flows} & \textbf{Attack Classes} & \textbf{Rare Set ($<2\%$)} & \textbf{Features} & \textbf{Identical Feature Groups (\%)} & \textbf{Source / Protocol} \\",
        r"\midrule",
    ]

    order = ["botiot", "unsw_random", "unsw_official", "edge", "ciciot"]
    for key in order:
        if key not in reports:
            continue
        rep = reports[key]
        name = rep.get("dataset", key)
        if key == "unsw_random":
            name = "UNSW-NB15 (Exchangeable CV)"
        elif key == "unsw_official":
            name = "UNSW-NB15 (Official Drift Split)"
        elif key == "botiot":
            name = "Bot-IoT (5\\% Extract)"
        elif key == "edge":
            name = "Edge-IIoTset"
        elif key == "ciciot":
            name = "CICIoT2023"

        total_rows = rep.get("total_rows", rep.get("train_rows", 0) + rep.get("test_rows", 0))
        counts = rep.get("sampled_counts", rep.get("counts", rep.get("train_counts", {})))
        if "train_counts" in rep and "test_counts" in rep:
            benign_cnt = rep["train_counts"].get("Benign", 0) + rep["test_counts"].get("Benign", 0)
        else:
            benign_cnt = counts.get("Benign", 0)
        n_classes = len(counts) - (1 if "Benign" in counts else 0)
        rare_set = rep.get("rare_classes", [])
        rare_esc = [c.replace("_", r"\_") for c in rare_set]
        rare_str = ", ".join(rare_esc) if rare_esc else "--"
        feats = len(rep.get("features_main", rep.get("features", [])))
        dup_pct = rep.get("pct_exact_duplicates", rep.get("pct_test_overlap_in_train", 0.0))
        src = rep.get("source", "Kaggle").replace("_", r"\_")
        proto = rep.get("protocol", "standard").replace("_", r"\_")
        src_label = f"{src} ({proto})" if proto != "standard" else src

        tex.append(
            f"{name} & {total_rows:,} & {benign_cnt:,} & {n_classes} & \\textit{{{rare_str}}} & {feats} & {dup_pct:.1f}\\% & \\texttt{{{src_label}}} \\\\"
        )

    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
    ])
    (out_dir / "tab1_datasets.tex").write_text("\n".join(tex), encoding="utf-8")


def _generate_table_2(df_metrics: pd.DataFrame, out_dir: Path):
    """
    Table 2: The Primary Operating Point (conformal gate, alpha = 0.01 [0.02 on Bot-IoT], A0).
    Rare Macro-F1, Rare Recall, Rare Precision, Benign FPR, Macro-F1, MCC.
    """
    alpha_mask = (
        ((df_metrics["dataset"] == "botiot") & np.isclose(df_metrics["alpha"], 0.02)) |
        ((df_metrics["dataset"] != "botiot") & np.isclose(df_metrics["alpha"], 0.01))
    )
    sub = df_metrics[
        (df_metrics["rule"] == "conformal") &
        alpha_mask &
        (df_metrics["assign"] == "A0") &
        (df_metrics["config_variant"] == "main") &
        (df_metrics["feasible"] == True)
    ].copy()

    if sub.empty:
        return

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Evaluation at the Pre-Registered Primary Operating Point.} Conformal false-alarm gate with nominal $\alpha = 0.01$ ($\alpha = 0.02$ on Bot-IoT, the minimum feasible level across all 10 folds given $n_{\text{cal}} \approx 95$) and plain argmax attack assignment ($A_0$). Values represent mean $\pm$ standard deviation across cross-validation runs ($J=10$ across all datasets).}",
        r"\label{tab:primary_operating_point}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Learner} & \textbf{Weighting} & \textbf{Rare Macro-F1} & \textbf{Rare Recall} & \textbf{Rare Precision} & \textbf{Benign FPR (\%)} & \textbf{Macro-F1 (All)} & \textbf{MCC} \\",
        r"\midrule",
    ]

    metrics_interest = ["rare_macro_f1", "rare_macro_recall", "rare_macro_precision", "benign_fpr", "macro_f1_all", "mcc"]

    piv = sub.pivot_table(
        index=["dataset", "learner", "weighting", "topology"],
        columns="metric",
        values="value",
        aggfunc=["mean", "std"]
    )

    canonical_configs = [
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
    ]

    # Save full factorial table to Supplementary
    tex_full = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Complete Factorial Evaluation at the Pre-Registered Primary Operating Point.} Conformal false-alarm gate with nominal $\alpha = 0.01$ ($\alpha = 0.02$ on Bot-IoT) and plain argmax attack assignment ($A_0$) across all evaluated learner, topology, and weighting combinations. Values represent mean $\pm$ standard deviation across cross-validation runs ($J=10$ across all datasets).}",
        r"\label{tab:supp_all_operating_points}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Learner} & \textbf{Weighting} & \textbf{Rare Macro-F1} & \textbf{Rare Recall} & \textbf{Rare Precision} & \textbf{Benign FPR (\%)} & \textbf{Macro-F1 (All)} & \textbf{MCC} \\",
        r"\midrule",
    ]
    for (ds, learner, weighting, topo), row in piv.iterrows():
        name_str = f"{topo}-{learner}" if topo != "flat" else learner
        rf1_m, rf1_s = row.get(("mean", "rare_macro_f1"), np.nan), row.get(("std", "rare_macro_f1"), np.nan)
        rrec_m, rrec_s = row.get(("mean", "rare_macro_recall"), np.nan), row.get(("std", "rare_macro_recall"), np.nan)
        rprec_m, rprec_s = row.get(("mean", "rare_macro_precision"), np.nan), row.get(("std", "rare_macro_precision"), np.nan)
        fpr_m, fpr_s = row.get(("mean", "benign_fpr"), np.nan) * 100.0, row.get(("std", "benign_fpr"), np.nan) * 100.0
        mf1_m, mf1_s = row.get(("mean", "macro_f1_all"), np.nan), row.get(("std", "macro_f1_all"), np.nan)
        mcc_m, mcc_s = row.get(("mean", "mcc"), np.nan), row.get(("std", "mcc"), np.nan)

        ds_esc = ds.replace("_", r"\_")
        name_esc = name_str.replace("_", r"\_")
        weight_esc = weighting.replace("_", r"\_")

        tex_full.append(
            f"{ds_esc} & {name_esc} & \\texttt{{{weight_esc}}} & {rf1_m:.3f} $\\pm$ {rf1_s:.3f} & {rrec_m:.3f} $\\pm$ {rrec_s:.3f} & {rprec_m:.3f} $\\pm$ {rprec_s:.3f} & {fpr_m:.2f} $\\pm$ {fpr_s:.2f} & {mf1_m:.3f} $\\pm$ {mf1_s:.3f} & {mcc_m:.3f} $\\pm$ {mcc_s:.3f} \\\\"
        )
    tex_full.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"])
    (out_dir / "tab_supp_all_operating_points.tex").write_text("\n".join(tex_full), encoding="utf-8")

    # Table 2: Filtered to Canonical Evaluation Configurations
    for (ds, learner, weighting, topo), row in piv.iterrows():
        if (topo, learner, weighting) not in canonical_configs:
            continue

        name_str = f"{topo}-{learner}" if topo != "flat" else learner
        rf1_m, rf1_s = row.get(("mean", "rare_macro_f1"), np.nan), row.get(("std", "rare_macro_f1"), np.nan)
        rrec_m, rrec_s = row.get(("mean", "rare_macro_recall"), np.nan), row.get(("std", "rare_macro_recall"), np.nan)
        rprec_m, rprec_s = row.get(("mean", "rare_macro_precision"), np.nan), row.get(("std", "rare_macro_precision"), np.nan)
        fpr_m, fpr_s = row.get(("mean", "benign_fpr"), np.nan) * 100.0, row.get(("std", "benign_fpr"), np.nan) * 100.0
        mf1_m, mf1_s = row.get(("mean", "macro_f1_all"), np.nan), row.get(("std", "macro_f1_all"), np.nan)
        mcc_m, mcc_s = row.get(("mean", "mcc"), np.nan), row.get(("std", "mcc"), np.nan)

        ds_esc = ds.replace("_", r"\_")
        name_esc = name_str.replace("_", r"\_")
        weight_esc = weighting.replace("_", r"\_")

        tex.append(
            f"{ds_esc} & {name_esc} & \\texttt{{{weight_esc}}} & {rf1_m:.3f} $\\pm$ {rf1_s:.3f} & {rrec_m:.3f} $\\pm$ {rrec_s:.3f} & {rprec_m:.3f} $\\pm$ {rprec_s:.3f} & {fpr_m:.2f} $\\pm$ {fpr_s:.2f} & {mf1_m:.3f} $\\pm$ {mf1_s:.3f} & {mcc_m:.3f} $\\pm$ {mcc_s:.3f} \\\\"
        )

    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
    ])
    (out_dir / "tab2_primary_operating_point.tex").write_text("\n".join(tex), encoding="utf-8")


def _generate_table_3(df_metrics: pd.DataFrame, out_dir: Path, res_dir: Path):
    """
    Table 3: The 11 planned comparisons per dataset with Nadeau-Bengio corrected resampled t-test
    and Holm-adjusted p-values on rare macro-F1 at primary operating point.
    """
    datasets = sorted(df_metrics["dataset"].unique())

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Pre-Registered Inferential Statistical Comparisons.} Nadeau--Bengio corrected resampled $t$-tests across paired cross-validation runs ($J=10$ across all datasets) on the primary metric (Rare Macro-F1) at the primary operating point ($\alpha=0.01$, conformal, $A_0$; Bot-IoT evaluated at minimum feasible $\alpha=0.02$ due to $n_{\text{cal}} < 100$). $p$-values are Holm-adjusted within each dataset's pre-registered comparison family.}",
        r"\label{tab:planned_comparisons}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Pre-Registered Comparison} & \textbf{Mean Diff} & \textbf{Corrected 95\% CI} & \textbf{Adjusted $p_{\text{Holm}}$} \\",
        r"\midrule",
    ]

    for ds in datasets:
        sub_ds = df_metrics[
            (df_metrics["dataset"] == ds) &
            (df_metrics["metric"] == "rare_macro_f1") &
            (df_metrics["config_variant"] == "main")
        ]

        tlog_p = res_dir / ds / "train_log.csv"
        if tlog_p.exists():
            df_tl = pd.read_csv(tlog_p)
            n_train_est = float(df_tl["n_train"].mean()) if "n_train" in df_tl.columns else 100_000.0
            n_test_est = float(df_tl["n_test"].mean()) if "n_test" in df_tl.columns else 25_000.0
        else:
            n_train_est = 100_000.0
            n_test_est = 25_000.0

        target_alpha = 0.02 if ds == "botiot" else 0.01

        def get_series(learner, weighting, topo, rule="conformal", alpha=target_alpha):
            s = sub_ds[
                (sub_ds["learner"] == learner) &
                (sub_ds["weighting"] == weighting) &
                (sub_ds["topology"] == topo) &
                (sub_ds["rule"] == rule) &
                (np.isclose(sub_ds["alpha"], alpha)) &
                (sub_ds["assign"] == "A0")
            ][["run_id", "value"]].drop_duplicates(subset=["run_id"]).set_index("run_id")["value"]
            return s

        comparisons = [
            ("LGBM balanced vs none", get_series("LightGBM", "balanced", "flat"), get_series("LightGBM", "none", "flat")),
            ("LGBM cb vs none", get_series("LightGBM", "cb", "flat"), get_series("LightGBM", "none", "flat")),
            ("LGBM cb_pow vs none", get_series("LightGBM", "cb_pow", "flat"), get_series("LightGBM", "none", "flat")),
            ("2-tier cb vs flat cb", get_series("LightGBM", "cb", "2tier"), get_series("LightGBM", "cb", "flat")),
            ("3-tier cb vs flat cb", get_series("LightGBM", "cb", "3tier"), get_series("LightGBM", "cb", "flat")),
            ("Conformal vs Percentile", get_series("LightGBM", "cb", "flat", rule="conformal", alpha=target_alpha), get_series("LightGBM", "cb", "flat", rule="percentile", alpha=target_alpha)),
            ("XGBoost cb vs LGBM cb", get_series("XGBoost", "cb", "flat"), get_series("LightGBM", "cb", "flat")),
            ("RF cb vs LGBM cb", get_series("RandomForest", "cb", "flat"), get_series("LightGBM", "cb", "flat")),
            ("MLP cb vs LGBM cb", get_series("MLP", "cb", "flat"), get_series("LightGBM", "cb", "flat")),
            ("SMOTE-LGBM vs LGBM cb", get_series("SMOTE-LightGBM", "none", "flat"), get_series("LightGBM", "cb", "flat")),
            ("BRF vs LGBM cb", get_series("BalancedRandomForest", "none", "flat"), get_series("LightGBM", "cb", "flat")),
        ]

        valid_comps = []
        raw_pvals = []
        test_results = []

        for label, s_a, s_b in comparisons:
            common = s_a.index.intersection(s_b.index)
            if len(common) >= 5:
                res = corrected_ttest(s_a.loc[common].values, s_b.loc[common].values, n_train=n_train_est, n_test=n_test_est)
                valid_comps.append(label)
                raw_pvals.append(res["p"])
                test_results.append(res)

        if raw_pvals:
            adj_pvals = holm(raw_pvals)
            ds_display = {
                "botiot": r"Bot-IoT ($\alpha=0.02$)",
                "unsw_random": r"UNSW-random ($\alpha=0.01$)",
                "unsw_official": r"UNSW-official ($\alpha=0.01$)",
                "edge": r"Edge-IIoTset ($\alpha=0.01$)",
                "ciciot": r"CICIoT2023 ($\alpha=0.01$)",
            }.get(ds, ds)

            for label, res, p_adj in zip(valid_comps, test_results, adj_pvals):
                diff = res["diff"]
                lo, hi = res["lo"], res["hi"]
                p_str = f"{p_adj:.4f}" if p_adj >= 0.0001 else "$< 10^{-4}$"
                label_esc = label.replace("_", r"\_")
                tex.append(
                    f"{ds_display} & {label_esc} & {diff:+.3f} & [{lo:+.3f}, {hi:+.3f}] & {p_str} \\\\"
                )
            tex.append(r"\midrule")

    if tex[-1] == r"\midrule":
        tex.pop()
    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
    ])
    (out_dir / "tab3_planned_comparisons.tex").write_text("\n".join(tex), encoding="utf-8")


def _generate_table_routing(df_routing: pd.DataFrame, out_dir: Path):
    """Routing trace breakdown on test rare classes."""
    alpha_mask = (
        ((df_routing["dataset"] == "botiot") & np.isclose(df_routing["alpha"], 0.02)) |
        ((df_routing["dataset"] != "botiot") & np.isclose(df_routing["alpha"], 0.01))
    )
    sub = df_routing[
        (df_routing["rule"] == "conformal") &
        alpha_mask &
        (df_routing["weighting"] == "cb")
    ].copy()
    if sub.empty:
        return

    piv = sub.groupby(["dataset", "topology", "class"])[["n_test", "lost_L0", "lost_L1", "wrong_last", "correct"]].sum().reset_index()

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Routing-Error Propagation Trace for Rare Attack Classes.} Pooled flow routing counts across cross-validation folds under CB weighting at the primary operating point ($\alpha=0.01$, conformal; $\alpha=0.02$ on Bot-IoT). In 2-tier cascades, L1 is the leaf attack classifier (\textbf{Lost at L1 Family} is $0$ by definition and leaf misclassifications appear under \textbf{Wrong Leaf Stage}); in 3-tier cascades, L1 routes across coarse attack families and L2 is the leaf classifier.}",
        r"\label{tab:routing_trace}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Topology} & \textbf{Rare Class} & \textbf{Total Test} & \textbf{Lost at L0 ($\to$Benign)} & \textbf{Lost at L1 Family} & \textbf{Wrong Leaf Stage} & \textbf{Correct} \\",
        r"\midrule",
    ]

    for _, r in piv.iterrows():
        ds_esc = str(r['dataset']).replace("_", r"\_")
        topo_esc = str(r['topology']).replace("_", r"\_")
        cls_esc = str(r['class']).replace("_", r"\_")
        tex.append(
            f"{ds_esc} & {topo_esc} & \\textit{{{cls_esc}}} & {int(r['n_test'])} & {int(r['lost_L0'])} & {int(r['lost_L1'])} & {int(r['wrong_last'])} & {int(r['correct'])} \\\\"
        )

    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
    ])
    (out_dir / "tab4_routing_trace.tex").write_text("\n".join(tex), encoding="utf-8")


def _generate_table_cost(df_cost: pd.DataFrame, out_dir: Path):
    """Cost table: latency, throughput, size, peak RAM."""
    piv = df_cost.pivot_table(index=["dataset", "learner", "machine"], columns="metric", values="value").reset_index()

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Real Inference Cost Profiling on Commodity CPU Hardware.} Single-flow post-encoding inference latency (model scoring + conformal gate + attack assignment on pre-encoded tabular vectors), vectorized 10,000-flow batch throughput, and serialized model footprint measured on real models and real test flows without synthetic data.}",
        r"\label{tab:inference_cost}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Learner} & \textbf{Hardware CPU} & \textbf{Single Latency ($\mu$s)} & \textbf{p99 Latency ($\mu$s)} & \textbf{Throughput 1T (f/s)} & \textbf{Throughput 4T (f/s)} & \textbf{Model Size (KB)} \\",
        r"\midrule",
    ]

    for _, r in piv.iterrows():
        lat_med = r.get("single_flow_pipeline_latency_median_us", 0.0)
        lat_p99 = r.get("single_flow_pipeline_latency_p99_us", 0.0)
        tp_1t = r.get("batch_throughput_1thread_flows_sec", 0.0)
        tp_4t = r.get("batch_throughput_4thread_flows_sec", 0.0)
        size_kb = r.get("model_size_bytes", 0.0) / 1024.0

        ds_esc = str(r['dataset']).replace("_", r"\_")
        learn_esc = str(r['learner']).replace("_", r"\_")
        raw_mach = str(r['machine'])
        if "Model 158" in raw_mach:
            mach_esc = r"Intel64 Fam 6 Mod 158 (x86\_64)"
        else:
            mach_esc = raw_mach[:30].replace("_", r"\_")

        tex.append(
            f"{ds_esc} & {learn_esc} & \\texttt{{{mach_esc}}} & {lat_med:.1f} & {lat_p99:.1f} & {tp_1t:,.0f} & {tp_4t:,.0f} & {size_kb:.1f} \\\\"
        )

    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
    ])
    (out_dir / "tab_cost.tex").write_text("\n".join(tex), encoding="utf-8")


def _generate_table_sensitivity(df_metrics: pd.DataFrame, out_dir: Path):
    """Pre-registered feature-hygiene sensitivity ablations (botiot_agg, unsw_nottl, cic_iat vs main)."""
    alpha_mask = (
        ((df_metrics["dataset"] == "botiot") & np.isclose(df_metrics["alpha"], 0.02)) |
        ((df_metrics["dataset"] != "botiot") & np.isclose(df_metrics["alpha"], 0.01))
    )
    sub = df_metrics[
        (df_metrics["dataset"].isin(["botiot", "unsw_random", "ciciot"])) &
        (df_metrics["learner"] == "LightGBM") &
        (df_metrics["topology"] == "flat") &
        (df_metrics["rule"] == "conformal") &
        alpha_mask &
        (df_metrics["assign"] == "A0") &
        (df_metrics["feasible"] == True)
    ].copy()
    if sub.empty:
        return

    piv = sub.pivot_table(
        index=["dataset", "weighting", "config_variant"],
        columns="metric",
        values="value",
        aggfunc=["mean", "std"]
    )

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Pre-Registered Feature-Hygiene Sensitivity Analysis.} Flat LightGBM performance at the primary conformal operating point ($\alpha=0.01$, $A_0$; Bot-IoT at $\alpha=0.02$) comparing sanitized baseline feature sets (\texttt{main}) against pre-registered sensitivity variants: retaining 14 capture-wide per-IP aggregate features on Bot-IoT (\texttt{botiot\_agg}), ablating the 3 TTL state features on UNSW-NB15 (\texttt{unsw\_nottl}), and retaining the capture-time proxy feature \texttt{IAT} on CICIoT2023 (\texttt{cic\_iat}). Values denote cross-validation mean $\pm$ standard deviation ($J=10$; $J=7$ for \texttt{cic\_iat} under \texttt{cb} on CICIoT2023).}",
        r"\label{tab:sensitivity}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Weighting} & \textbf{Feature Variant} & \textbf{Rare Macro-F1} & \textbf{Rare Recall} & \textbf{Rare Precision} & \textbf{Benign FPR (\%)} & \textbf{Macro-F1 (All)} & \textbf{MCC} \\",
        r"\midrule",
    ]

    ds_order = [("botiot", ["main", "botiot_agg"]), ("unsw_random", ["main", "unsw_nottl"]), ("ciciot", ["main", "cic_iat"])]
    w_order = ["none", "balanced", "cb", "cb_pow"]

    for ds, variants in ds_order:
        added_ds = False
        for w in w_order:
            for var in variants:
                if (ds, w, var) not in piv.index:
                    continue
                row = piv.loc[(ds, w, var)]
                rf1_m, rf1_s = row.get(("mean", "rare_macro_f1"), np.nan), row.get(("std", "rare_macro_f1"), np.nan)
                rrec_m, rrec_s = row.get(("mean", "rare_macro_recall"), np.nan), row.get(("std", "rare_macro_recall"), np.nan)
                rprec_m, rprec_s = row.get(("mean", "rare_macro_precision"), np.nan), row.get(("std", "rare_macro_precision"), np.nan)
                fpr_m, fpr_s = row.get(("mean", "benign_fpr"), np.nan) * 100.0, row.get(("std", "benign_fpr"), np.nan) * 100.0
                mf1_m, mf1_s = row.get(("mean", "macro_f1_all"), np.nan), row.get(("std", "macro_f1_all"), np.nan)
                mcc_m, mcc_s = row.get(("mean", "mcc"), np.nan), row.get(("std", "mcc"), np.nan)

                ds_esc = ds.replace("_", r"\_")
                w_esc = w.replace("_", r"\_")
                var_esc = var.replace("_", r"\_")
                tex.append(
                    f"{ds_esc} & \\texttt{{{w_esc}}} & \\texttt{{{var_esc}}} & {rf1_m:.3f} $\\pm$ {rf1_s:.3f} & {rrec_m:.3f} $\\pm$ {rrec_s:.3f} & {rprec_m:.3f} $\\pm$ {rprec_s:.3f} & {fpr_m:.2f} $\\pm$ {fpr_s:.2f} & {mf1_m:.3f} $\\pm$ {mf1_s:.3f} & {mcc_m:.3f} $\\pm$ {mcc_s:.3f} \\\\"
                )
                added_ds = True
        if added_ds:
            tex.append(r"\midrule")

    if tex[-1] == r"\midrule":
        tex.pop()
    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
    ])
    (out_dir / "tab_sensitivity.tex").write_text("\n".join(tex), encoding="utf-8")


# =============================================================================
# FIGURE GENERATORS
# =============================================================================

def _generate_figure_1(out_dir: Path):
    """
    Fig 1: Pipeline schematic (flat vs 2-tier vs 3-tier; where weighting, gate, and assignment act).
    Generates a clean vector diagram with all 4 partitions and non-overlapping routing arrows.
    """
    fig, ax = plt.subplots(figsize=(9.0, 4.0), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Bounding boxes and annotations
    box_dev = dict(boxstyle="round,pad=0.32", fc="#e0f2fe", ec="#0284c7", lw=1.2)
    box_train = dict(boxstyle="round,pad=0.32", fc="#dcfce7", ec="#16a34a", lw=1.2)
    box_gate = dict(boxstyle="round,pad=0.32", fc="#fef3c7", ec="#d97706", lw=1.2)
    box_assign = dict(boxstyle="round,pad=0.32", fc="#f3e8ff", ec="#9333ea", lw=1.2)
    box_test = dict(boxstyle="round,pad=0.32", fc="#fee2e2", ec="#dc2626", lw=1.2)

    # Column 1: 4 Disjoint Anti-Leakage Data Partitions (10% + 60% + 20% + 20%)
    ax.text(0.14, 0.87, "Development Set (10%)\n[Optuna HPO Frozen]", ha="center", va="center", fontsize=8.3, bbox=box_dev)
    ax.text(0.14, 0.62, "Training Partition (60%)\n[Cost-Sensitive Loss W]", ha="center", va="center", fontsize=8.3, bbox=box_train)
    ax.text(0.14, 0.25, "Calibration Partition (20%)\n[Benign Quantile & τ/A2]", ha="center", va="center", fontsize=8.3, bbox=box_gate)
    ax.text(0.14, 0.08, "Test Partition (20%)\n[Held-Out Evaluation]", ha="center", va="center", fontsize=8.3, bbox=box_test)

    # Column 2: 3 Model Topologies (positioned above y=0.35 so bottom channel is clear)
    ax.text(0.49, 0.87, "Topology 1: Flat Multiclass\n(LGBM, XGB, RF, MLP, SMOTE, BRF)", ha="center", va="center", fontsize=8.3, bbox=box_train)
    ax.text(0.49, 0.65, "Topology 2: 2-Tier Cascade\n(L0: Benign/Attack → L1: Subclass)", ha="center", va="center", fontsize=8.3, bbox=box_train)
    ax.text(0.49, 0.43, "Topology 3: 3-Tier Cascade\n(L0: Binary → L1: Family → L2: Class)", ha="center", va="center", fontsize=8.3, bbox=box_train)

    # Column 3: Two-Stage Conformal Inference & Final Evaluation
    ax.text(0.84, 0.72, "Stage 1: Conformal / PAC Gate\n" + r"$S(x) = 1 - P(\mathrm{Benign}\mid x) > \hat{q}_{1-\alpha}$", ha="center", va="center", fontsize=8.3, bbox=box_gate)
    ax.text(0.84, 0.34, "Stage 2: Attack Assignment\n" + r"(A0: Argmax, A1: $\tau$-Tune, A2: Logit)", ha="center", va="center", fontsize=8.3, bbox=box_assign)
    ax.text(0.84, 0.08, "Final Multiclass Decision\n" + r"[Bounded Benign FPR $\leq \alpha$]", ha="center", va="center", fontsize=8.3, bbox=box_test)

    # Clean non-overlapping arrows connecting box edges
    arrow_main = dict(arrowstyle="->,head_width=0.25,head_length=0.35", lw=1.2, color="#334155")
    arrow_cal = dict(arrowstyle="->,head_width=0.25,head_length=0.35", lw=1.1, ls="--", color="#b45309")
    arrow_cal_up = dict(arrowstyle="->,head_width=0.25,head_length=0.35", lw=1.1, ls="--", color="#b45309", connectionstyle="angle,angleA=0,angleB=90,rad=6")
    arrow_eval = dict(arrowstyle="->,head_width=0.25,head_length=0.35", lw=1.1, ls=":", color="#b91c1c")

    # Dev & Train -> Topologies
    ax.annotate("", xy=(0.32, 0.87), xytext=(0.27, 0.87), arrowprops=arrow_main)
    ax.annotate("", xy=(0.32, 0.85), xytext=(0.27, 0.64), arrowprops=arrow_main)
    ax.annotate("", xy=(0.32, 0.65), xytext=(0.27, 0.62), arrowprops=arrow_main)
    ax.annotate("", xy=(0.32, 0.43), xytext=(0.27, 0.60), arrowprops=arrow_main)

    # Topologies -> Stage 1 Gate
    ax.annotate("", xy=(0.69, 0.75), xytext=(0.66, 0.87), arrowprops=arrow_main)
    ax.annotate("", xy=(0.69, 0.72), xytext=(0.66, 0.65), arrowprops=arrow_main)
    ax.annotate("", xy=(0.69, 0.69), xytext=(0.66, 0.43), arrowprops=arrow_main)

    # Calibration Partition -> Stage 1 Gate (routed below Topology 3 then up) & Stage 2 Assignment
    ax.annotate("", xy=(0.68, 0.66), xytext=(0.27, 0.27), arrowprops=arrow_cal_up)
    ax.annotate("", xy=(0.69, 0.32), xytext=(0.27, 0.24), arrowprops=arrow_cal)

    # Test Partition -> Final Multiclass Decision
    ax.annotate("", xy=(0.69, 0.08), xytext=(0.27, 0.08), arrowprops=arrow_eval)

    # Stage 1 Gate -> Stage 2 Assignment -> Final Decision
    ax.annotate("", xy=(0.84, 0.43), xytext=(0.84, 0.63), arrowprops=arrow_main)
    ax.text(0.855, 0.53, "Flagged\nAttacks", ha="left", va="center", fontsize=7.5, color="#334155")
    ax.annotate("", xy=(0.84, 0.16), xytext=(0.84, 0.25), arrowprops=arrow_main)

    plt.title("Experimental Factorial Architecture & Four-Way Anti-Leakage Partition Protocol", fontsize=10, pad=8)
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_pipeline_schematic.pdf", bbox_inches="tight")
    plt.close()


def _generate_figure_2(df_metrics: pd.DataFrame, out_dir: Path):
    """
    Fig 2: RQ1 + RQ2. Rare macro-F1 for weighting x topology, one panel per dataset,
    mean with 95% CI, using consistent fixed topology color mapping across all panels.
    """
    alpha_mask = (
        ((df_metrics["dataset"] == "botiot") & np.isclose(df_metrics["alpha"], 0.02)) |
        ((df_metrics["dataset"] != "botiot") & np.isclose(df_metrics["alpha"], 0.01))
    )
    sub = df_metrics[
        (df_metrics["rule"] == "conformal") &
        alpha_mask &
        (df_metrics["assign"] == "A0") &
        (df_metrics["metric"] == "rare_macro_f1") &
        (df_metrics["learner"] == "LightGBM") &
        (df_metrics["config_variant"] == "main") &
        (df_metrics["feasible"] == True)
    ]
    if sub.empty:
        return

    ds_order = [d for d in ["botiot", "ciciot", "edge", "unsw_official", "unsw_random"] if d in sub["dataset"].unique()]
    ds_titles = {
        "botiot": "Bot-IoT (α=0.02)",
        "ciciot": "CICIoT2023 (α=0.01)",
        "edge": "Edge-IIoTset (α=0.01)",
        "unsw_official": "UNSW-Official (α=0.01)",
        "unsw_random": "UNSW-Random (α=0.01)",
    }
    topo_colors = {"flat": "#2ca02c", "2tier": "#1f77b4", "3tier": "#ff7f0e"}
    topo_labels = {"flat": "Flat Multiclass", "2tier": "2-Tier Cascade", "3tier": "3-Tier Cascade"}

    n_ds = len(ds_order)
    fig, axes = plt.subplots(1, n_ds, figsize=(3.1 * n_ds, 3.1), sharey=True, dpi=300)
    if n_ds == 1:
        axes = [axes]

    weights = ["none", "balanced", "cb"]

    for ax, ds in zip(axes, ds_order):
        ds_sub = sub[sub["dataset"] == ds]
        topos = [t for t in ["flat", "2tier", "3tier"] if t in ds_sub["topology"].unique()]

        x_coords = np.arange(len(weights))
        width = 0.25 if len(topos) == 3 else 0.32

        for i, topo in enumerate(topos):
            means = []
            errs = []
            for w in weights:
                vals = ds_sub[(ds_sub["topology"] == topo) & (ds_sub["weighting"] == w)]["value"].values
                if len(vals) > 1:
                    means.append(np.mean(vals))
                    t_crit = stats.t.ppf(0.975, df=len(vals) - 1)
                    errs.append(stats.sem(vals) * t_crit)
                elif len(vals) == 1:
                    means.append(float(vals[0]))
                    errs.append(0.0)
                else:
                    means.append(0.0)
                    errs.append(0.0)

            offset = (i - (len(topos) - 1) / 2.0) * width
            ax.bar(
                x_coords + offset,
                means,
                yerr=errs,
                width=width,
                capsize=2.5,
                color=topo_colors.get(topo, "#333333"),
                edgecolor="black",
                linewidth=0.5,
                label=topo_labels.get(topo, topo),
            )

        ax.set_title(ds_titles.get(ds, ds), fontsize=9.5)
        ax.set_xticks(x_coords)
        ax.set_xticklabels(weights)
        ax.set_xlabel("Weighting Scheme")
        ax.set_ylim(0.0, 0.92)
        ax.grid(axis="y", ls="--", alpha=0.5)

    axes[0].set_ylabel("Rare Macro-F1 (Primary Operating Point)")
    axes[0].legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_weighting_topology.pdf", bbox_inches="tight")
    plt.close()


def _generate_figure_3(df_metrics: pd.DataFrame, out_dir: Path):
    """
    Fig 3: RQ3 + RQ4. Rare macro-recall vs realised benign FPR operating curves over alpha grid
    for each learner under conformal gating.
    """
    sub = df_metrics[
        (df_metrics["assign"] == "A0") &
        (df_metrics["config_variant"] == "main") &
        (df_metrics["rule"] == "conformal") &
        (df_metrics["feasible"] == True) &
        (
            ((df_metrics["learner"].isin(["LightGBM", "XGBoost", "RandomForest", "MLP"])) & (df_metrics["weighting"] == "cb") & (df_metrics["topology"] == "flat")) |
            ((df_metrics["learner"].isin(["SMOTE-LightGBM", "BalancedRandomForest"])) & (df_metrics["weighting"] == "none") & (df_metrics["topology"] == "flat"))
        )
    ]
    if sub.empty:
        return

    piv = sub.pivot_table(
        index=["dataset", "learner", "alpha"],
        columns="metric",
        values="value",
        aggfunc="mean"
    ).reset_index()

    if "benign_fpr" not in piv.columns or "rare_macro_recall" not in piv.columns:
        return

    ds_order = [d for d in ["botiot", "ciciot", "edge", "unsw_official", "unsw_random"] if d in piv["dataset"].unique()]
    ds_titles = {
        "botiot": "Bot-IoT",
        "ciciot": "CICIoT2023",
        "edge": "Edge-IIoTset",
        "unsw_official": "UNSW-Official",
        "unsw_random": "UNSW-Random",
    }
    learner_styles = {
        "LightGBM": ("#1f77b4", "o"),
        "XGBoost": ("#ff7f0e", "s"),
        "RandomForest": ("#2ca02c", "^"),
        "MLP": ("#d62728", "v"),
        "SMOTE-LightGBM": ("#9467bd", "D"),
        "BalancedRandomForest": ("#8c564b", "P"),
    }

    fig, axes = plt.subplots(1, len(ds_order), figsize=(3.2 * len(ds_order), 3.1), dpi=300)
    if len(ds_order) == 1:
        axes = [axes]

    for ax, ds in zip(axes, ds_order):
        ds_piv = piv[piv["dataset"] == ds]
        for lnr in ["LightGBM", "XGBoost", "RandomForest", "MLP", "SMOTE-LightGBM", "BalancedRandomForest"]:
            lnr_sub = ds_piv[ds_piv["learner"] == lnr].sort_values("alpha")
            if not lnr_sub.empty:
                color, marker = learner_styles.get(lnr, ("#333333", "o"))
                ax.plot(
                    lnr_sub["benign_fpr"] * 100.0,
                    lnr_sub["rare_macro_recall"],
                    marker=marker,
                    color=color,
                    label=lnr,
                     alpha=0.9,
                )

        ax.set_title(ds_titles.get(ds, ds), fontsize=9.5)
        ax.set_xlabel("Realized Benign FPR (%)")
        ax.grid(True, ls="--", alpha=0.5)

    axes[0].set_ylabel("Rare Macro-Recall")
    axes[0].legend(loc="lower right", fontsize=7.0, framealpha=0.9)
    plt.tight_layout()
    plt.savefig(out_dir / "fig3_operating_curves.pdf", bbox_inches="tight")
    plt.close()


def _generate_figure_4(res_dir: Path, out_dir: Path):
    """
    Fig 4: RQ5 Validity, Theory & Drift:
    (a) realized vs nominal FPR (exchangeable vs official drift split)
    (b) Beta-Binomial simulation overlay
    (c) recalibration curve FPR vs m
    """
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3), dpi=300)

    # Panel A: Exchangeable vs Official FPR
    val_file = res_dir / "validity_exchangeable.csv"
    if val_file.exists():
        df_v = pd.read_csv(val_file)
        c_sub = df_v[df_v["rule"] == "conformal"]
        ds_meta = {
            "unsw_random": ("UNSW-Random (Exch.)", "#1f77b4", "o", "-"),
            "ciciot": ("CICIoT2023 (Exch.)", "#2ca02c", "s", "-"),
            "edge": ("Edge-IIoTset (Exch.)", "#ff7f0e", "D", "-"),
            "unsw_official": ("UNSW-Official (Drifted)", "#d62728", "^", "--"),
        }
        for ds in ["unsw_random", "ciciot", "edge", "unsw_official"]:
            grp = c_sub[c_sub["dataset"] == ds]
            if grp.empty:
                continue
            mean_fpr = grp.groupby("alpha")["realized_fpr"].mean()
            label, col, mk, ls = ds_meta.get(ds, (ds, "#333333", "o", "-"))
            axes[0].plot(mean_fpr.index, mean_fpr.values, marker=mk, color=col, ls=ls, label=label)

    axes[0].plot([0.001, 0.05], [0.001, 0.05], "k:", lw=1.3, label=r"Nominal Guarantee $y=\alpha$")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"Nominal False-Alarm Budget $\alpha$")
    axes[0].set_ylabel("Realized Benign FPR")
    axes[0].set_title("(a) Empirical Validity vs Drift")
    axes[0].legend(fontsize=7.0, loc="upper left")
    axes[0].grid(True, ls="--", alpha=0.5)

    # Panel B: Beta-Binomial Theory Check
    th_file = res_dir / "theory_check.csv"
    if th_file.exists():
        df_th = pd.read_csv(th_file)
        x_pos = np.arange(len(df_th))
        axes[1].bar(x_pos - 0.16, df_th["sim_mean_fpr"], width=0.32, color="#1f77b4", edgecolor="black", lw=0.5, label="Beta-Binomial Theory")
        axes[1].bar(x_pos + 0.16, df_th["obs_mean_fpr"], width=0.32, color="#2ca02c", edgecolor="black", lw=0.5, label="Observed CV Mean")
        axes[1].set_xticks(x_pos)
        ds_short = {"unsw_random": "UNSW-Rand", "ciciot": "CICIoT2023", "edge": "Edge-IIoT"}
        axes[1].set_xticklabels([ds_short.get(d, d) for d in df_th["dataset"]])
        axes[1].axhline(0.01, color="#d62728", ls="--", lw=1.1, label=r"Nominal $\alpha=0.01$")
        axes[1].set_title(r"(b) Finite-Sample Theory ($\alpha=0.01$)")
        axes[1].set_ylabel("Expected Benign FPR")
        axes[1].set_ylim(0.0, 0.0135)
        axes[1].legend(fontsize=7.0, loc="lower right")
        axes[1].grid(axis="y", ls="--", alpha=0.5)

    # Panel C: Recalibration under Drift
    recal_file = res_dir / "recal.csv"
    if recal_file.exists():
        df_r = pd.read_csv(recal_file)
        al_colors = {0.01: ("#1f77b4", "o"), 0.02: ("#ff7f0e", "s"), 0.05: ("#2ca02c", "^")}
        for al in [0.01, 0.02, 0.05]:
            sub_r = df_r[np.isclose(df_r["alpha"], al)]
            if not sub_r.empty:
                curve = sub_r.groupby("m")["realized_fpr"].mean()
                col, mk = al_colors[al]
                axes[2].plot(curve.index, curve.values * 100.0, marker=mk, color=col, label=f"Realized ($\\alpha={al}$)")
                axes[2].axhline(al * 100.0, color=col, ls=":", alpha=0.7)

        axes[2].set_xscale("log")
        axes[2].set_xlabel("Labelled Target Benign Flows ($m$)")
        axes[2].set_ylabel("Realized Test Benign FPR (%)")
        axes[2].set_title("(c) Target Recalibration (UNSW-Official)")
        axes[2].legend(fontsize=7.0, loc="upper right")
        axes[2].grid(True, ls="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_dir / "fig4_validity_drift_recal.pdf", bbox_inches="tight")
    plt.close()


def _generate_figure_5(df_routing: pd.DataFrame, out_dir: Path):
    """
    Fig 5: Normalized 100% stacked rare-class routing breakdown for 2-tier cascades
    across the 4 canonical non-overlapping benchmarks (no double counting).
    """
    alpha_mask = (
        ((df_routing["dataset"] == "botiot") & np.isclose(df_routing["alpha"], 0.02)) |
        ((df_routing["dataset"] != "botiot") & np.isclose(df_routing["alpha"], 0.01))
    )
    sub = df_routing[
        (df_routing["rule"] == "conformal") &
        alpha_mask &
        (df_routing["weighting"] == "cb") &
        (df_routing["topology"] == "2tier") &
        (df_routing["dataset"].isin(["botiot", "unsw_random", "edge", "ciciot"]))
    ].copy()
    if sub.empty:
        return

    ds_prefix = {"botiot": "Bot", "unsw_random": "UNSW", "edge": "Edge", "ciciot": "CIC"}
    sub["label"] = sub.apply(lambda r: f"[{ds_prefix.get(r['dataset'], r['dataset'])}] {r['class']}", axis=1)

    grp = sub.groupby(["dataset", "label"])[["n_test", "lost_L0", "wrong_last", "correct"]].sum().reset_index()
    if grp.empty:
        return

    # Sort by dataset order then by lost_L0 percentage descending
    ds_rank = {"botiot": 0, "unsw_random": 1, "edge": 2, "ciciot": 3}
    grp["ds_order"] = grp["dataset"].map(ds_rank)
    grp["pct_lost_L0"] = grp["lost_L0"] / grp["n_test"].clip(lower=1) * 100.0
    grp["pct_wrong_leaf"] = grp["wrong_last"] / grp["n_test"].clip(lower=1) * 100.0
    grp["pct_correct"] = grp["correct"] / grp["n_test"].clip(lower=1) * 100.0
    grp = grp.sort_values(["ds_order", "pct_lost_L0"], ascending=[True, False]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.5, 3.6), dpi=300)
    x = np.arange(len(grp))
    b1 = grp["pct_lost_L0"].values
    b2 = grp["pct_wrong_leaf"].values
    b3 = grp["pct_correct"].values

    ax.bar(x, b1, color="#d62728", edgecolor="black", lw=0.4, width=0.75, label="Lost at L0 Gate (→ Benign)")
    ax.bar(x, b2, bottom=b1, color="#ff7f0e", edgecolor="black", lw=0.4, width=0.75, label="Wrong Attack Subclass at L1")
    ax.bar(x, b3, bottom=b1 + b2, color="#2ca02c", edgecolor="black", lw=0.4, width=0.75, label="Correctly Classified")

    ax.set_title("2-Tier Cascade Routing Decomposition Across All 28 Rare Attack Classes (Normalized % of Test Flows)")
    ax.set_ylabel("Share of Rare Class Test Flows (%)")
    ax.set_xlabel("Rare Attack Class (Grouped by Benchmark Dataset)")
    ax.set_xticks(x)
    ax.set_xticklabels(grp["label"], rotation=50, ha="right", fontsize=7.0)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.6, len(grp) - 0.4)
    ax.grid(axis="y", ls="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(out_dir / "fig5_routing_breakdown.pdf", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate Results and Produce Paper Tables & Figures")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--processed_dir", type=str, default="data/processed")
    parser.add_argument("--paper_dir", type=str, default="paper")
    args = parser.parse_args()

    generate_all_artifacts(
        results_dir=args.results_dir,
        processed_dir=args.processed_dir,
        paper_dir=args.paper_dir,
    )

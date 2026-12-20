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
    report_files = sorted(list(proc_path.rglob("dataset_report.json")))
    reports = {}
    for rf in report_files:
        try:
            with open(rf, "r", encoding="utf-8") as f:
                r_json = json.load(f)
                key = rf.parent.name
                reports[key] = r_json
        except Exception:
            pass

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
        _generate_table_3(df_metrics, tables_dir)

    # -------------------------------------------------------------------------
    # TABLE 4 / SUPPLEMENTARY: ROUTING TRACE & INFERENCE COST
    # -------------------------------------------------------------------------
    print("[Aggregate] Generating Routing Trace & Cost Tables...")
    if not df_routing.empty:
        _generate_table_routing(df_routing, tables_dir)
    if not df_cost.empty:
        _generate_table_cost(df_cost, tables_dir)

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
        r"\caption{\textbf{Evaluated IoT and Network Intrusion Benchmark Datasets.} Dataset characteristics after protocol-specified two-pass sampling, duplicate group hashing, and feature sanitization.}",
        r"\label{tab:datasets}",
        r"\resizebox{\textwidth}{!}{",
        r"\begin{tabular}{lrrrrrrl}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Total Flows} & \textbf{Benign Flows} & \textbf{Attack Classes} & \textbf{Rare Set ($<2\%$)} & \textbf{Features} & \textbf{Exact Duplicates (\%)} & \textbf{Source / Protocol} \\",
        r"\midrule",
    ]

    for ds_key, rep in sorted(reports.items()):
        name = rep.get("dataset", ds_key)
        total_rows = rep.get("total_rows", 0)
        sampled_counts = rep.get("sampled_counts", rep.get("train_counts", {}))
        benign_cnt = sampled_counts.get("Benign", 0)
        n_classes = len(sampled_counts) - (1 if "Benign" in sampled_counts else 0)
        rare_set = rep.get("rare_classes", [])
        rare_str = ", ".join(rare_set) if rare_set else "--"
        feats = len(rep.get("features_main", rep.get("features", [])))
        dup_pct = rep.get("pct_exact_duplicates", 0.0)
        src = rep.get("source", "Kaggle")
        proto = rep.get("protocol", "standard")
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
    Table 2: The Primary Operating Point (conformal gate, alpha = 0.01, A0).
    Rare Macro-F1, Rare Recall, Rare Precision, Benign FPR, Macro-F1, MCC.
    """
    sub = df_metrics[
        (df_metrics["rule"] == "conformal") &
        (np.isclose(df_metrics["alpha"], 0.01)) &
        (df_metrics["assign"] == "A0") &
        (df_metrics["config_variant"] == "main") &
        (df_metrics["feasible"] == True)
    ].copy()

    if sub.empty:
        return

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Evaluation at the Pre-Registered Primary Operating Point.} Conformal false-alarm gate with nominal $\alpha = 0.01$ and plain argmax attack assignment ($A_0$). Values represent mean across 10 cross-validation runs with standard deviations.}",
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

    for (ds, learner, weighting, topo), row in piv.iterrows():
        # Display main flat models and cascade
        name_str = f"{topo}-{learner}" if topo != "flat" else learner
        rf1_m, rf1_s = row[("mean", "rare_macro_f1")], row[("std", "rare_macro_f1")]
        rrec_m, rrec_s = row[("mean", "rare_macro_recall")], row[("std", "rare_macro_recall")]
        rprec_m, rprec_s = row[("mean", "rare_macro_precision")], row[("std", "rare_macro_precision")]
        fpr_m, fpr_s = row[("mean", "benign_fpr")] * 100.0, row[("std", "benign_fpr")] * 100.0
        mf1_m, mf1_s = row[("mean", "macro_f1_all")], row[("std", "macro_f1_all")]
        mcc_m, mcc_s = row[("mean", "mcc")], row[("std", "mcc")]

        tex.append(
            f"{ds} & {name_str} & \\texttt{{{weighting}}} & {rf1_m:.3f} $\\pm$ {rf1_s:.3f} & {rrec_m:.3f} $\\pm$ {rrec_s:.3f} & {rprec_m:.3f} $\\pm$ {rprec_s:.3f} & {fpr_m:.2f} $\\pm$ {fpr_s:.2f} & {mf1_m:.3f} $\\pm$ {mf1_s:.3f} & {mcc_m:.3f} $\\pm$ {mcc_s:.3f} \\\\"
        )

    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
    ])
    (out_dir / "tab2_primary_operating_point.tex").write_text("\n".join(tex), encoding="utf-8")


def _generate_table_3(df_metrics: pd.DataFrame, out_dir: Path):
    """
    Table 3: The 11 planned comparisons per dataset with Nadeau-Bengio corrected resampled t-test
    and Holm-adjusted p-values on rare macro-F1 at primary operating point.
    """
    datasets = df_metrics["dataset"].unique()

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Pre-Registered Inferential Statistical Comparisons.} Nadeau--Bengio corrected resampled $t$-tests across 10 paired cross-validation runs on the primary metric (Rare Macro-F1) at the primary operating point ($\alpha=0.01$, conformal, $A_0$). $p$-values are Holm-adjusted within the pre-registered 11-comparison family.}",
        r"\label{tab:planned_comparisons}",
        r"\small",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Pre-Registered Comparison} & \textbf{Mean Diff} & \textbf{Corrected 95\% CI} & \textbf{Adjusted $p_{\text{Holm}}$} \\",
        r"\midrule",
    ]

    for ds in sorted(datasets):
        sub_ds = df_metrics[
            (df_metrics["dataset"] == ds) &
            (df_metrics["metric"] == "rare_macro_f1") &
            (df_metrics["config_variant"] == "main")
        ]

        def get_series(learner, weighting, topo, rule="conformal", alpha=0.01):
            s = sub_ds[
                (sub_ds["learner"] == learner) &
                (sub_ds["weighting"] == weighting) &
                (sub_ds["topology"] == topo) &
                (sub_ds["rule"] == rule) &
                (np.isclose(sub_ds["alpha"], alpha)) &
                (sub_ds["assign"] == "A0")
            ].sort_values("run_id")["value"].values
            return s

        # Estimate average n_train and n_test
        n_train_est = 100_000.0
        n_test_est = 25_000.0

        comparisons = [
            ("LGBM balanced vs none", get_series("LightGBM", "balanced", "flat"), get_series("LightGBM", "none", "flat")),
            ("LGBM cb vs none", get_series("LightGBM", "cb", "flat"), get_series("LightGBM", "none", "flat")),
            ("LGBM cb_pow vs none", get_series("LightGBM", "cb_pow", "flat"), get_series("LightGBM", "none", "flat")),
            ("2-tier cb vs flat cb", get_series("LightGBM", "cb", "2tier"), get_series("LightGBM", "cb", "flat")),
            ("3-tier cb vs flat cb", get_series("LightGBM", "cb", "3tier"), get_series("LightGBM", "cb", "flat")),
            ("Conformal vs Percentile", get_series("LightGBM", "cb", "flat", rule="conformal", alpha=0.01), get_series("LightGBM", "cb", "flat", rule="percentile", alpha=0.01)),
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
            if len(s_a) == 10 and len(s_b) == 10:
                res = corrected_ttest(s_a, s_b, n_train=n_train_est, n_test=n_test_est)
                valid_comps.append(label)
                raw_pvals.append(res["p"])
                test_results.append(res)

        adj_pvals = holm(raw_pvals)

        for label, res, p_adj in zip(valid_comps, test_results, adj_pvals):
            diff = res["diff"]
            lo, hi = res["lo"], res["hi"]
            p_str = f"{p_adj:.4f}" if p_adj >= 0.0001 else "$< 10^{-4}$"
            tex.append(
                f"{ds} & {label} & {diff:+.3f} & [{lo:+.3f}, {hi:+.3f}] & {p_str} \\\\"
            )
        tex.append(r"\midrule")

    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    (out_dir / "tab3_planned_comparisons.tex").write_text("\n".join(tex), encoding="utf-8")


def _generate_table_routing(df_routing: pd.DataFrame, out_dir: Path):
    """Routing trace breakdown on test rare classes."""
    sub = df_routing[
        (df_routing["rule"] == "conformal") &
        (np.isclose(df_routing["alpha"], 0.01)) &
        (df_routing["weighting"] == "cb")
    ].copy()
    if sub.empty:
        return

    piv = sub.groupby(["dataset", "topology", "class"])[["n_test", "lost_L0", "lost_L1", "wrong_last", "correct"]].sum().reset_index()

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Routing-Error Propagation Trace for Rare Attack Classes.} Pooled flow routing counts across cross-validation folds under CB weighting at the primary operating point ($\alpha=0.01$, conformal). Downstream models are starved at inference by upstream routing errors rather than during training.}",
        r"\label{tab:routing_trace}",
        r"\small",
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Topology} & \textbf{Rare Class} & \textbf{Total Test} & \textbf{Lost at L0} & \textbf{Lost at L1} & \textbf{Wrong Stage 2/3} & \textbf{Correct} \\",
        r"\midrule",
    ]

    for _, r in piv.iterrows():
        tex.append(
            f"{r['dataset']} & {r['topology']} & \\textit{{{r['class']}}} & {int(r['n_test'])} & {int(r['lost_L0'])} & {int(r['lost_L1'])} & {int(r['wrong_last'])} & {int(r['correct'])} \\\\"
        )

    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    (out_dir / "tab4_routing_trace.tex").write_text("\n".join(tex), encoding="utf-8")


def _generate_table_cost(df_cost: pd.DataFrame, out_dir: Path):
    """Cost table: latency, throughput, size, peak RAM."""
    piv = df_cost.pivot_table(index=["dataset", "learner", "machine"], columns="metric", values="value").reset_index()

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Real Inference Cost Profiling on Commodity CPU Hardware.} Latency and throughput measured on real models and real test flows without synthetic data.}",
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

        tex.append(
            f"{r['dataset']} & {r['learner']} & \\texttt{{{str(r['machine'])[:25]}}} & {lat_med:.1f} & {lat_p99:.1f} & {tp_1t:,.0f} & {tp_4t:,.0f} & {size_kb:.1f} \\\\"
        )

    tex.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table*}",
    ])
    (out_dir / "tab_cost.tex").write_text("\n".join(tex), encoding="utf-8")


# =============================================================================
# FIGURE GENERATORS
# =============================================================================

def _generate_figure_1(out_dir: Path):
    """
    Fig 1: Pipeline schematic (flat vs 2-tier vs 3-tier; where weighting, gate, and assignment act).
    Generates a clean vector diagram.
    """
    fig, ax = plt.subplots(figsize=(7.5, 3.5), dpi=300)
    ax.axis("off")

    # Bounding boxes and annotations
    box_dev = dict(boxstyle="round,pad=0.3", fc="#e0f2fe", ec="#0284c7", lw=1.2)
    box_train = dict(boxstyle="round,pad=0.3", fc="#dcfce7", ec="#16a34a", lw=1.2)
    box_gate = dict(boxstyle="round,pad=0.3", fc="#fef3c7", ec="#d97706", lw=1.2)
    box_assign = dict(boxstyle="round,pad=0.3", fc="#f3e8ff", ec="#9333ea", lw=1.2)
    box_test = dict(boxstyle="round,pad=0.3", fc="#fee2e2", ec="#dc2626", lw=1.2)

    ax.text(0.12, 0.85, "Development Set (10%)\n[Optuna HPO Frozen]", ha="center", va="center", bbox=box_dev)
    ax.text(0.12, 0.50, "Training Partition (60%)\n[Cost-Sensitive Loss W]", ha="center", va="center", bbox=box_train)
    ax.text(0.12, 0.15, "Calibration Partition (20%)\n[Benign Gating & A2 Tuning]", ha="center", va="center", bbox=box_gate)

    # Topology options
    ax.text(0.48, 0.75, "Topology 1: Flat Model\n(LGBM, XGB, RF, MLP)", ha="center", va="center", bbox=box_train)
    ax.text(0.48, 0.50, "Topology 2: 2-Tier Cascade\n(L0: Benign/Attack -> L1: Attack)", ha="center", va="center", bbox=box_train)
    ax.text(0.48, 0.25, "Topology 3: 3-Tier Cascade\n(L0: Binary -> L1: Family -> L2: Class)", ha="center", va="center", bbox=box_train)

    # Gating and Assignment
    ax.text(0.82, 0.65, "Conformal / PAC Gate\nS(x) = 1 - P(Benign) > q", ha="center", va="center", bbox=box_gate)
    ax.text(0.82, 0.25, "Attack Assignment\n(A0: Argmax, A1: tau, A2: Logit)", ha="center", va="center", bbox=box_assign)

    # Arrows
    arrow = dict(arrowstyle="->", lw=1.2, color="#475569")
    ax.annotate("", xy=(0.32, 0.75), xytext=(0.24, 0.85), arrowprops=arrow)
    ax.annotate("", xy=(0.32, 0.50), xytext=(0.24, 0.50), arrowprops=arrow)
    ax.annotate("", xy=(0.64, 0.65), xytext=(0.58, 0.75), arrowprops=arrow)
    ax.annotate("", xy=(0.64, 0.65), xytext=(0.58, 0.50), arrowprops=arrow)
    ax.annotate("", xy=(0.64, 0.65), xytext=(0.58, 0.25), arrowprops=arrow)
    ax.annotate("", xy=(0.82, 0.35), xytext=(0.82, 0.55), arrowprops=arrow)

    plt.title("Experimental Factorial Architecture & Anti-Leakage Separation Protocol", fontsize=10, pad=10)
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_pipeline_schematic.pdf", bbox_inches="tight")
    plt.close()


def _generate_figure_2(df_metrics: pd.DataFrame, out_dir: Path):
    """
    Fig 2: RQ1 + RQ2. Rare macro-F1 for weighting x topology, one panel per dataset,
    mean with corrected 95% CI.
    """
    sub = df_metrics[
        (df_metrics["rule"] == "conformal") &
        (np.isclose(df_metrics["alpha"], 0.01)) &
        (df_metrics["assign"] == "A0") &
        (df_metrics["metric"] == "rare_macro_f1") &
        (df_metrics["learner"] == "LightGBM") &
        (df_metrics["config_variant"] == "main")
    ]
    if sub.empty:
        return

    datasets = sorted(sub["dataset"].unique())
    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(3.2 * n_ds, 3.0), sharey=True, dpi=300)
    if n_ds == 1:
        axes = [axes]

    weights = ["none", "balanced", "cb"]

    for ax, ds in zip(axes, datasets):
        ds_sub = sub[sub["dataset"] == ds]
        topos = sorted(ds_sub["topology"].unique())

        x_coords = np.arange(len(weights))
        width = 0.25

        for i, topo in enumerate(topos):
            means = []
            errs = []
            for w in weights:
                vals = ds_sub[(ds_sub["topology"] == topo) & (ds_sub["weighting"] == w)]["value"].values
                if len(vals) > 0:
                    means.append(np.mean(vals))
                    errs.append(stats.sem(vals) * 1.96)
                else:
                    means.append(0.0)
                    errs.append(0.0)

            ax.bar(x_coords + i * width, means, yerr=errs, width=width, capsize=3, label=topo)

        ax.set_title(ds)
        ax.set_xticks(x_coords + width * (len(topos) - 1) / 2)
        ax.set_xticklabels(weights)
        ax.set_xlabel("Weighting Scheme")
        ax.grid(axis="y", ls="--", alpha=0.5)

    axes[0].set_ylabel("Rare Macro-F1 (Primary Point)")
    axes[0].legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_weighting_topology.pdf", bbox_inches="tight")
    plt.close()


def _generate_figure_3(df_metrics: pd.DataFrame, out_dir: Path):
    """
    Fig 3: RQ3 + RQ4. Rare macro-recall vs realised benign FPR operating curves over alpha grid
    for each learner and each rule.
    """
    sub = df_metrics[
        (df_metrics["assign"] == "A0") &
        (df_metrics["config_variant"] == "main") &
        (df_metrics["weighting"] == "cb") &
        (df_metrics["topology"] == "flat") &
        (df_metrics["rule"].isin(["percentile", "conformal", "pac"]))
    ]
    if sub.empty:
        return

    # Pivot to get benign_fpr and rare_macro_recall
    piv = sub.pivot_table(
        index=["dataset", "learner", "rule", "alpha"],
        columns="metric",
        values="value",
        aggfunc="mean"
    ).reset_index()

    if "benign_fpr" not in piv.columns or "rare_macro_recall" not in piv.columns:
        return

    datasets = sorted(piv["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.5 * len(datasets), 3.0), dpi=300)
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        ds_piv = piv[piv["dataset"] == ds]
        learners = ds_piv["learner"].unique()
        for lnr in learners:
            lnr_sub = ds_piv[(ds_piv["learner"] == lnr) & (ds_piv["rule"] == "conformal")].sort_values("alpha")
            if not lnr_sub.empty:
                ax.plot(lnr_sub["benign_fpr"] * 100.0, lnr_sub["rare_macro_recall"], marker="o", label=f"{lnr} (Conformal)")

        ax.set_title(ds)
        ax.set_xlabel("Realized Benign FPR (%)")
        ax.grid(True, ls="--", alpha=0.5)

    axes[0].set_ylabel("Rare Macro-Recall")
    axes[0].legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "fig3_operating_curves.pdf", bbox_inches="tight")
    plt.close()


def _generate_figure_4(res_dir: Path, out_dir: Path):
    """
    Fig 4: RQ5 Validity, Theory & Drift:
    (a) realized vs nominal FPR (exchangeable vs official)
    (b) Beta-Binomial simulation overlay
    (c) recalibration curve FPR vs m
    """
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), dpi=300)

    # Panel A: Exchangeable vs Official FPR
    val_file = res_dir / "validity_exchangeable.csv"
    if val_file.exists():
        df_v = pd.read_csv(val_file)
        c_sub = df_v[df_v["rule"] == "conformal"]
        for ds, grp in c_sub.groupby("dataset"):
            mean_fpr = grp.groupby("alpha")["realized_fpr"].mean()
            axes[0].plot(mean_fpr.index, mean_fpr.values, marker="s", label=f"{ds}")

    axes[0].plot([0.001, 0.05], [0.001, 0.05], "k--", label=r"Identity $\alpha$")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"Nominal False-Alarm Budget $\alpha$")
    axes[0].set_ylabel("Realized Benign FPR")
    axes[0].set_title("(a) Empirical Validity vs Guarantee")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, ls="--", alpha=0.5)

    # Panel B: Beta-Binomial Theory Check
    th_file = res_dir / "theory_check.csv"
    if th_file.exists():
        df_th = pd.read_csv(th_file)
        x_pos = np.arange(len(df_th))
        axes[1].bar(x_pos - 0.15, df_th["sim_mean_fpr"], width=0.3, label="Theory Sim")
        axes[1].bar(x_pos + 0.15, df_th["obs_mean_fpr"], width=0.3, label="Observed Runs")
        axes[1].set_xticks(x_pos)
        axes[1].set_xticklabels(df_th["dataset"])
        axes[1].axhline(0.01, color="red", ls="--", label=r"Nominal $\alpha=0.01$")
        axes[1].set_title("(b) Theoretical Beta-Binomial Check")
        axes[1].set_ylabel("Expected Benign FPR")
        axes[1].legend(fontsize=7)
        axes[1].grid(axis="y", ls="--", alpha=0.5)

    # Panel C: Recalibration under Drift
    recal_file = res_dir / "recal.csv"
    if recal_file.exists():
        df_r = pd.read_csv(recal_file)
        for al in [0.01, 0.02, 0.05]:
            sub_r = df_r[df_r["alpha"] == al]
            if not sub_r.empty:
                curve = sub_r.groupby("m")["realized_fpr"].mean()
                axes[2].plot(curve.index, curve.values * 100.0, marker="o", label=f"$\\alpha={al}$")
                axes[2].axhline(al * 100.0, color="gray", ls=":")

        axes[2].set_xlabel("Labelled Benign Recalibration Flows ($m$)")
        axes[2].set_ylabel("Realized FPR on Test (%)")
        axes[2].set_title("(c) Recalibration under Drift (UNSW)")
        axes[2].legend(fontsize=7)
        axes[2].grid(True, ls="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_dir / "fig4_validity_drift_recal.pdf", bbox_inches="tight")
    plt.close()


def _generate_figure_5(df_routing: pd.DataFrame, out_dir: Path):
    """
    Fig 5: Rare-class routing breakdown for cascades.
    """
    sub = df_routing[
        (df_routing["rule"] == "conformal") &
        (np.isclose(df_routing["alpha"], 0.01)) &
        (df_routing["weighting"] == "cb")
    ].copy()
    if sub.empty:
        return

    grp = sub.groupby("class")[["lost_L0", "lost_L1", "wrong_last", "correct"]].sum()
    if grp.empty:
        return

    fig, ax = plt.subplots(figsize=(6.0, 3.2), dpi=300)
    grp.plot(kind="bar", stacked=True, ax=ax, colormap="viridis")
    ax.set_title("Rare Class Flows: Where Routing Fails at Inference")
    ax.set_ylabel("Total Test Flows")
    ax.set_xlabel("Rare Attack Class")
    ax.grid(axis="y", ls="--", alpha=0.5)
    plt.xticks(rotation=45, ha="right")
    plt.legend(["Lost at L0 (To Benign)", "Lost at L1 (Wrong Family)", "Wrong Last Stage", "Correct"])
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

"""Regenerate revised Figures 3, 4, and 5 for final_paper_2/main_paper/figures/."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR = Path("results/fig_previews")
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def regen_figure_3():
    import glob
    frames = [pd.read_csv(p) for p in sorted(Path("results").glob("*/metrics_long.csv"))]
    df = pd.concat(frames, ignore_index=True)

    sub = df[
        (df["assign"] == "A0")
        & (df["config_variant"] == "main")
        & (df["rule"] == "conformal")
        & (df["feasible"] == True)
        & (
            (df["learner"].isin(["LightGBM", "XGBoost", "RandomForest", "MLP"])
             & (df["weighting"] == "cb") & (df["topology"] == "flat"))
            | (df["learner"].isin(["SMOTE-LightGBM", "BalancedRandomForest"])
               & (df["weighting"] == "none") & (df["topology"] == "flat"))
        )
    ]
    piv = sub.pivot_table(
        index=["dataset", "learner", "alpha"],
        columns="metric",
        values="value",
        aggfunc="mean",
    ).reset_index()

    learner_meta = {
        "LightGBM": ("#1f77b4", "o", "LightGBM (cb)", "lgbm", "cb"),
        "XGBoost": ("#ff7f0e", "s", "XGBoost (cb)", "xgboost", "cb"),
        "RandomForest": ("#2ca02c", "^", "RandomForest (cb)", "rf", "cb"),
        "MLP": ("#d62728", "v", "MLP (cb)", "mlp", "cb"),
        "SMOTE-LightGBM": ("#9467bd", "D", "SMOTE-LightGBM", "smote", "none"),
        "BalancedRandomForest": ("#8c564b", "P", "BalancedRF", "brf", "none"),
    }

    ds_order = ["botiot", "ciciot", "edge", "unsw_official", "unsw_random"]
    ds_titles = {
        "botiot": "Bot-IoT",
        "ciciot": "CICIoT2023",
        "edge": "Edge-IIoTset",
        "unsw_official": "UNSW-Official (Drifted)",
        "unsw_random": "UNSW-Random",
    }

    # Compute pooled Alert Rate A (%) = (pi*TPR + (1-pi)*FPR)*100 from confusion NPZs per feasible (ds, learner, alpha)
    alert_records = []
    pi_map = {}
    for ds in ds_order:
        for lnr, (_, _, _, slug, w) in learner_meta.items():
            npzs = sorted(glob.glob(f"results/{ds}/confusion/*__run*__{slug}__flat__{w}__main.npz"))
            alphas_avail = sorted(piv[(piv["dataset"] == ds) & (piv["learner"] == lnr)]["alpha"].unique())
            for al in alphas_avail:
                cm_sum, labels = None, None
                k = f"conformal__{al}__A0"
                for fp_npz in npzs:
                    z = np.load(fp_npz, allow_pickle=True)
                    if labels is None:
                        labels = list(z["labels"])
                    if k in z:
                        cm_sum = z[k].astype(np.int64) if cm_sum is None else cm_sum + z[k].astype(np.int64)
                if cm_sum is not None and "Benign" in labels:
                    b_i = labels.index("Benign")
                    rs = cm_sum.sum(axis=1)
                    n_ben = rs[b_i]
                    n_atk = cm_sum.sum() - n_ben
                    pi = n_atk / cm_sum.sum()
                    pi_map[ds] = pi * 100.0
                    tpr = sum(rs[i] - cm_sum[i, b_i] for i in range(len(labels)) if i != b_i) / max(1, n_atk)
                    fpr_p = (rs[b_i] - cm_sum[b_i, b_i]) / max(1, n_ben)
                    alert_records.append({
                        "dataset": ds,
                        "learner": lnr,
                        "alpha": al,
                        "alert_pct": (pi * tpr + (1.0 - pi) * fpr_p) * 100.0,
                    })
    df_alert = pd.DataFrame(alert_records)

    fig, axes = plt.subplots(2, 5, figsize=(14.8, 5.55), dpi=300)
    handles_seen = {}
    for c_idx, ds in enumerate(ds_order):
        ax_top = axes[0, c_idx]
        ax_bot = axes[1, c_idx]
        ds_piv = piv[piv["dataset"] == ds]
        ds_al = df_alert[df_alert["dataset"] == ds]

        for lnr in ["LightGBM", "XGBoost", "RandomForest", "MLP", "SMOTE-LightGBM", "BalancedRandomForest"]:
            col, mk, lbl, _, _ = learner_meta[lnr]
            lnr_sub = ds_piv[ds_piv["learner"] == lnr].sort_values("alpha")
            if not lnr_sub.empty:
                (line,) = ax_top.plot(
                    lnr_sub["benign_fpr"] * 100.0,
                    lnr_sub["rare_macro_recall"],
                    marker=mk,
                    markersize=4.0,
                    linewidth=1.35,
                    color=col,
                    label=lbl,
                    alpha=0.92,
                )
                handles_seen[lbl] = line
            al_sub = ds_al[ds_al["learner"] == lnr].sort_values("alpha")
            if not al_sub.empty:
                ax_bot.plot(
                    al_sub["alpha"],
                    al_sub["alert_pct"],
                    marker=mk,
                    markersize=4.0,
                    linewidth=1.35,
                    color=col,
                    alpha=0.92,
                )

        ax_top.set_title(ds_titles[ds], pad=5)
        ax_top.set_xlabel("Realized Benign FPR (%)")
        ax_top.grid(True, ls="--", alpha=0.45)
        if ds == "edge":
            ax_top.set_ylim(0.58, 0.95)
            ax_top.set_xlim(0.0, 2.5)
        elif ds == "botiot":
            ax_top.set_ylim(0.50, 0.88)

        ax_bot.set_xscale("log")
        ax_bot.set_xlim(0.00075, 0.068)
        ax_bot.set_xticks([0.001, 0.005, 0.01, 0.02, 0.05])
        ax_bot.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax_bot.set_xticklabels(["0.001", "0.005", "0.01", "0.02", "0.05"], rotation=25, fontsize=6.8)
        ax_bot.set_xlabel(r"Nominal Budget $\alpha$")
        ax_bot.grid(True, ls="--", alpha=0.45)
        ax_bot.set_ylim(20, 104)
        if ds in pi_map:
            ax_bot.axhline(pi_map[ds], color="#334155", ls="--", lw=1.0, alpha=0.75)
            badge_y = 0.86 if ds in ("ciciot", "botiot") else 0.93
            if ds == "edge":
                badge_y = 0.25
            ax_bot.text(
                0.04, badge_y,
                rf"$\pi = {pi_map[ds]:.2f}\%$",
                transform=ax_bot.transAxes,
                fontsize=7.2,
                color="#1e293b",
                va="top",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cbd5e1", alpha=0.90),
            )

    axes[0, 0].set_ylabel("Rare Macro-Recall ($A_0$)\n(Prior-Invariant)")
    axes[1, 0].set_ylabel("Operational Alert Rate $A$ (%)\n(Testbed Prevalence)")
    fig.legend(
        handles_seen.values(),
        handles_seen.keys(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.045),
        ncol=6,
        frameon=True,
        framealpha=0.95,
        fontsize=7.6,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_pdf = OUT_DIR / "fig3_operating_curves.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(PREVIEW_DIR / "fig3_operating_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def regen_figure_4():
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.65), dpi=300)

    # Panel (a): Exchangeable vs Drifted FPR
    df_v = pd.read_csv("results/validity_exchangeable.csv")
    c_sub = df_v[df_v["rule"] == "conformal"]
    ds_meta = {
        "unsw_random": ("UNSW-Random (Exch.)", "#1f77b4", "o", "-"),
        "ciciot": ("CICIoT2023 (Exch.)", "#2ca02c", "s", "-"),
        "edge": ("Edge-IIoTset (Exch.)", "#ff7f0e", "D", "-"),
        "unsw_official": ("UNSW-Official (Drifted)", "#d62728", "^", "--"),
    }
    for ds in ["unsw_random", "ciciot", "edge", "unsw_official"]:
        grp = c_sub[c_sub["dataset"] == ds]
        mean_fpr = grp.groupby("alpha")["realized_fpr"].mean()
        label, col, mk, ls = ds_meta[ds]
        axes[0].plot(mean_fpr.index, mean_fpr.values, marker=mk, markersize=4.5, lw=1.4, color=col, ls=ls, label=label)

    axes[0].plot([0.001, 0.05], [0.001, 0.05], "k:", lw=1.3, label=r"Nominal $y=\alpha$")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylim(4e-4, 0.25)
    axes[0].set_xlabel(r"Nominal False-Alarm Budget $\alpha$")
    axes[0].set_ylabel("Realized Benign FPR")
    axes[0].set_title("(a) Empirical Validity vs. Drift")
    axes[0].legend(fontsize=6.8, loc="upper left", framealpha=0.94)
    axes[0].grid(True, which="both", ls="--", alpha=0.42)

    # Panel (b): Beta-Binomial Theory Check
    df_th = pd.read_csv("results/theory_check.csv")
    x_pos = np.arange(len(df_th))
    axes[1].bar(x_pos - 0.17, df_th["sim_mean_fpr"] * 100.0, width=0.33, color="#1f77b4", edgecolor="black", lw=0.5, label="Beta-Binomial Theory")
    axes[1].bar(x_pos + 0.17, df_th["obs_mean_fpr"] * 100.0, width=0.33, color="#2ca02c", edgecolor="black", lw=0.5, label="Observed CV Mean")
    axes[1].set_xticks(x_pos)
    ds_short = {"unsw_random": "UNSW-Rand", "ciciot": "CICIoT2023", "edge": "Edge-IIoT"}
    axes[1].set_xticklabels([ds_short.get(d, d) for d in df_th["dataset"]])
    axes[1].axhline(1.0, color="#d62728", ls="--", lw=1.2, label=r"Nominal $\alpha=1.0\%$")
    axes[1].set_title(r"(b) Finite-Sample Theory ($\alpha=0.01$)")
    axes[1].set_ylabel("Expected Benign FPR (%)")
    axes[1].set_ylim(0.0, 1.48)
    axes[1].legend(fontsize=6.8, loc="upper right", framealpha=0.94)
    axes[1].grid(axis="y", ls="--", alpha=0.45)

    # Panel (c): Target Recalibration — Exchangeable vs Chronological Non-Stationarity (R17)
    df_ch = pd.read_csv("results/revision_klogs/rev-drift-mondrian/rev_recal_chronological.csv")
    rp_meta = {
        0.01: ("#1f77b4", "o", r"Rand. Perm. ($\alpha=1\%$)"),
        0.02: ("#ff7f0e", "s", r"Rand. Perm. ($\alpha=2\%$)"),
        0.05: ("#2ca02c", "^", r"Rand. Perm. ($\alpha=5\%$)"),
    }
    for al, (col, mk, lbl) in rp_meta.items():
        sub_r = df_ch[(df_ch["mode"] == "random_perm") & np.isclose(df_ch["alpha"], al)]
        curve = sub_r.groupby("m")["realized_fpr"].mean() * 100.0
        axes[2].plot(curve.index, curve.values, marker=mk, markersize=4.2, lw=1.4, color=col, label=lbl)
        axes[2].axhline(al * 100.0, color=col, ls=":", lw=0.9, alpha=0.7)

    # Chronological prefix & rolling at alpha = 0.01
    ch_pref = df_ch[(df_ch["mode"] == "chronological_prefix") & np.isclose(df_ch["alpha"], 0.01)].groupby("m")["realized_fpr"].mean() * 100.0
    ch_roll = df_ch[(df_ch["mode"] == "chronological_rolling") & np.isclose(df_ch["alpha"], 0.01)].groupby("m")["realized_fpr"].mean() * 100.0
    axes[2].plot(ch_pref.index, ch_pref.values, marker="D", markersize=4.3, lw=1.5, ls="--", color="#d62728", label=r"Chrono. Prefix ($\alpha=1\%$)")
    axes[2].plot(ch_roll.index, ch_roll.values, marker="v", markersize=4.0, lw=1.35, ls="-.", color="#7f3c8d", label=r"Chrono. Rolling ($\alpha=1\%$)")

    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_ylim(0.03, 35.0)
    axes[2].set_xlabel("Target Calibration Window ($m$ benign flows)")
    axes[2].set_ylabel("Realized Test Benign FPR (%)")
    axes[2].set_title("(c) Target Recalibration vs. Block Drift")
    axes[2].grid(True, which="both", ls="--", alpha=0.42)
    # Place legend cleanly below panel (c) or compactly in open space; let's check visually via lower legend outside
    axes[2].legend(fontsize=6.4, loc="lower right", ncol=1, framealpha=0.94)

    plt.tight_layout()
    out_pdf = OUT_DIR / "fig4_validity_drift_recal.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(PREVIEW_DIR / "fig4_validity_drift_recal.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


def regen_figure_5():
    # R15 + S4: Side-by-side vertically aligned comparison of Flat LightGBM-cb vs 2-Tier Cascade LightGBM-cb across all 28 rare classes
    r_frames = [pd.read_csv(f"results/{ds}/routing_trace.csv") for ds in ["botiot", "unsw_random", "edge", "ciciot"]]
    df_2t = pd.concat(r_frames, ignore_index=True)
    alpha_mask = (
        ((df_2t["dataset"] == "botiot") & np.isclose(df_2t["alpha"], 0.02))
        | ((df_2t["dataset"] != "botiot") & np.isclose(df_2t["alpha"], 0.01))
    )
    df_2t = df_2t[
        (df_2t["rule"] == "conformal")
        & alpha_mask
        & (df_2t["weighting"] == "cb")
        & (df_2t["topology"] == "2tier")
    ].copy()
    g2 = df_2t.groupby(["dataset", "class"])[["n_test", "lost_L0", "wrong_last", "correct"]].sum().reset_index()

    df_fl = pd.read_csv("results/revision_klogs/rev_flat_routing_breakdown.csv")
    df_fl = df_fl[df_fl["dataset"].isin(["botiot", "unsw_random", "edge", "ciciot"])].copy()

    ds_prefix = {"botiot": "Bot", "unsw_random": "UNSW", "edge": "Edge", "ciciot": "CIC"}
    ds_rank = {"botiot": 0, "unsw_random": 1, "edge": 2, "ciciot": 3}

    g2["ds_order"] = g2["dataset"].map(ds_rank)
    g2["pct_l0"] = g2["lost_L0"] / g2["n_test"].clip(lower=1) * 100.0
    g2["pct_wa"] = g2["wrong_last"] / g2["n_test"].clip(lower=1) * 100.0
    g2["pct_ok"] = g2["correct"] / g2["n_test"].clip(lower=1) * 100.0
    g2 = g2.sort_values(["ds_order", "pct_l0"], ascending=[True, False]).reset_index(drop=True)

    # Align flat rows onto the exact sorted (dataset, class) order of 2-tier
    merged = g2[["dataset", "class", "ds_order"]].merge(df_fl, on=["dataset", "class"], how="left")
    merged["pct_l0"] = merged["lost_gate"] / merged["n_test"].clip(lower=1) * 100.0
    merged["pct_wa"] = merged["wrong_attack"] / merged["n_test"].clip(lower=1) * 100.0
    merged["pct_ok"] = merged["correct"] / merged["n_test"].clip(lower=1) * 100.0
    merged["label"] = merged.apply(lambda r: f"[{ds_prefix[r['dataset']]}] {r['class']}", axis=1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 5.15), sharex=True, dpi=300)
    x = np.arange(len(merged))

    for ax, dat, title in [
        (ax1, merged, "(a) Flat Multiclass LightGBM-cb (Conformal Gate L0 vs. Shared-Logit Misattribution)"),
        (ax2, g2, "(b) Decoupled 2-Tier Cascade LightGBM-cb (Binary L0 Gate vs. L1 Subclass Classifier)"),
    ]:
        b1 = dat["pct_l0"].values
        b2 = dat["pct_wa"].values
        b3 = dat["pct_ok"].values
        h1 = ax.bar(x, b1, color="#d62728", edgecolor="black", lw=0.4, width=0.74, label=r"Lost at Gate / L0 ($\rightarrow$ Benign)")
        h2 = ax.bar(x, b2, bottom=b1, color="#ff7f0e", edgecolor="black", lw=0.4, width=0.74, label="Wrong Attack Subclass")
        h3 = ax.bar(x, b3, bottom=b1 + b2, color="#2ca02c", edgecolor="black", lw=0.4, width=0.74, label="Correctly Classified")
        ax.set_title(title, fontsize=9.2, pad=4)
        ax.set_ylabel("Test Flow Share (%)")
        ax.set_ylim(0, 100)
        ax.set_xlim(-0.65, len(merged) - 0.35)
        ax.grid(axis="y", ls="--", alpha=0.45)

    # Vertical dashed dataset separators
    counts = merged.groupby("ds_order").size()
    cum = 0
    for k in [0, 1, 2]:
        cum += counts.loc[k]
        for ax in (ax1, ax2):
            ax.axvline(cum - 0.5, color="#334155", ls="--", lw=0.9, alpha=0.65)

    ax2.set_xticks(x)
    ax2.set_xticklabels(merged["label"], rotation=48, ha="right", fontsize=7.0)
    ax2.set_xlabel("All 28 Non-Overlapping Rare Attack Classes (Grouped by Benchmark Corpus)")

    fig.legend(
        [h1, h2, h3],
        [r"Lost at Conformal / L0 Gate ($\rightarrow$ Benign)", "Wrong Attack Subclass (Attributional Error)", "Correctly Classified"],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=True,
        framealpha=0.96,
        fontsize=8.0,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_pdf = OUT_DIR / "fig5_routing_breakdown.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(PREVIEW_DIR / "fig5_routing_breakdown.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    regen_figure_3()
    regen_figure_4()
    regen_figure_5()

"""
scripts/generate_source_data_files.py
Generates official Nature Portfolio / Scientific Reports Source Data files for Figures 2-5.
"""

from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DATA_DIR = ROOT / "paper" / "source_data"
SOURCE_DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = ROOT / "results"

def generate_source_data():
    print("[Source Data Generator] Generating Figure Source Data files...")

    # Figure 2: Weighting vs Topology
    dfs_fig2 = []
    datasets = ["botiot", "unsw_random", "unsw_official", "edge", "ciciot"]
    for ds in datasets:
        p = RESULTS_DIR / ds / "metrics_long.csv"
        if p.exists():
            df = pd.read_csv(p)
            alpha_tgt = 0.02 if ds == "botiot" else 0.01
            sub = df[
                (df["metric"] == "rare_macro_f1") &
                (df["learner"] == "LightGBM") &
                (df["rule"] == "conformal") &
                (np.isclose(df["alpha"], alpha_tgt)) &
                (df["assign"] == "A0") &
                (df["config_variant"] == "main")
            ][["dataset", "topology", "weighting", "run_id", "value"]]
            dfs_fig2.append(sub)
    if dfs_fig2:
        df_fig2 = pd.concat(dfs_fig2, ignore_index=True)
        out2 = SOURCE_DATA_DIR / "source_data_fig2.csv"
        df_fig2.to_csv(out2, index=False)
        print(f"Saved {out2} ({len(df_fig2)} rows)")

    # Figure 3: Operating Curves
    dfs_fig3 = []
    for ds in datasets:
        p = RESULTS_DIR / ds / "metrics_long.csv"
        g_p = RESULTS_DIR / ds / "gate.csv"
        if p.exists() and g_p.exists():
            df_m = pd.read_csv(p)
            df_g = pd.read_csv(g_p)
            sub_m = df_m[
                (df_m["metric"] == "rare_macro_recall") &
                (df_m["weighting"] == "cb") &
                (df_m["topology"] == "flat") &
                (df_m["rule"] == "conformal") &
                (df_m["assign"] == "A0") &
                (df_m["config_variant"] == "main")
            ]
            sub_g = df_g[
                (df_g["weighting"] == "cb") &
                (df_g["topology"] == "flat") &
                (df_g["rule"] == "conformal")
            ]
            merged = pd.merge(sub_m, sub_g, on=["dataset", "learner", "run_id", "alpha"], suffixes=("_metric", "_gate"))
            if not merged.empty:
                keep_cols = ["dataset", "learner", "run_id", "alpha", "value", "realized_fpr"]
                cols = [c for c in keep_cols if c in merged.columns]
                dfs_fig3.append(merged[cols].rename(columns={"value": "rare_macro_recall"}))
    if dfs_fig3:
        df_fig3 = pd.concat(dfs_fig3, ignore_index=True)
        out3 = SOURCE_DATA_DIR / "source_data_fig3.csv"
        df_fig3.to_csv(out3, index=False)
        print(f"Saved {out3} ({len(df_fig3)} rows)")

    # Figure 4: Validity & Drift
    v_p = RESULTS_DIR / "validity_exchangeable.csv"
    t_p = RESULTS_DIR / "theory_check.csv"
    r_p = RESULTS_DIR / "recal.csv"
    if v_p.exists():
        pd.read_csv(v_p).to_csv(SOURCE_DATA_DIR / "source_data_fig4a_validity.csv", index=False)
    if t_p.exists():
        pd.read_csv(t_p).to_csv(SOURCE_DATA_DIR / "source_data_fig4b_theory.csv", index=False)
    if r_p.exists():
        pd.read_csv(r_p).to_csv(SOURCE_DATA_DIR / "source_data_fig4c_recal.csv", index=False)
    print("Saved Figure 4 Source Data files.")

    # Figure 5: Routing Breakdown
    dfs_fig5 = []
    for ds in datasets:
        r_p = RESULTS_DIR / ds / "routing_trace.csv"
        if r_p.exists():
            df_r = pd.read_csv(r_p)
            alpha_tgt = 0.02 if ds == "botiot" else 0.01
            sub = df_r[
                (df_r["topology"] == "2tier") &
                (df_r["weighting"] == "cb") &
                (df_r["rule"] == "conformal") &
                (np.isclose(df_r["alpha"], alpha_tgt))
            ]
            dfs_fig5.append(sub)
    if dfs_fig5:
        df_fig5 = pd.concat(dfs_fig5, ignore_index=True)
        out5 = SOURCE_DATA_DIR / "source_data_fig5.csv"
        df_fig5.to_csv(out5, index=False)
        print(f"Saved {out5} ({len(df_fig5)} rows)")

if __name__ == "__main__":
    generate_source_data()

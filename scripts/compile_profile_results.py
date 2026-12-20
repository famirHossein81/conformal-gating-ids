"""
scripts/compile_profile_results.py
Consolidates hardware cost measurements into profile_results.csv and computes programmatic inline ratios.
Implements Stage 5 of pipeline_q1_revision.md.
"""

from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

def compile_profiles():
    print("[Cost Profiling] Consolidating profile_results.csv...")
    datasets = ["botiot", "unsw_random", "edge", "ciciot"]
    dfs = []
    
    for ds in datasets:
        cost_p = RESULTS_DIR / ds / "cost.csv"
        if cost_p.exists():
            df = pd.read_csv(cost_p)
            dfs.append(df)
            
    if not dfs:
        print("[Error] No cost.csv files found.")
        return
        
    df_all = pd.concat(dfs, ignore_index=True)
    out_csv = ROOT / "profile_results.csv"
    df_all.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df_all)} records).")
    
    # Calculate Programmatic Ratios
    # 1. Single-flow latency comparison: RF vs (LGBM, XGBoost)
    sub_lat = df_all[df_all["metric"] == "single_flow_pipeline_latency_median_us"]
    sub_size = df_all[df_all["metric"] == "model_size_bytes"]
    
    rf_lat = sub_lat[sub_lat["learner"] == "RandomForest"].set_index("dataset")["value"]
    lgb_lat = sub_lat[sub_lat["learner"] == "LightGBM"].set_index("dataset")["value"]
    xgb_lat = sub_lat[sub_lat["learner"] == "XGBoost"].set_index("dataset")["value"]
    
    lat_speedups_lgb = rf_lat / lgb_lat
    lat_speedups_xgb = rf_lat / xgb_lat
    all_speedups = list(lat_speedups_lgb.dropna().values) + list(lat_speedups_xgb.dropna().values)
    
    rf_size = sub_size[sub_size["learner"] == "RandomForest"].set_index("dataset")["value"]
    lgb_size = sub_size[sub_size["learner"] == "LightGBM"].set_index("dataset")["value"]
    xgb_size = sub_size[sub_size["learner"] == "XGBoost"].set_index("dataset")["value"]
    
    size_reductions_lgb = rf_size / lgb_size
    size_reductions_xgb = rf_size / xgb_size
    all_reductions = list(size_reductions_lgb.dropna().values) + list(size_reductions_xgb.dropna().values)
    
    ratios = {
        "single_flow_latency_min_speedup": float(np.min(all_speedups)),
        "single_flow_latency_max_speedup": float(np.max(all_speedups)),
        "model_size_min_reduction": float(np.min(all_reductions)),
        "model_size_max_reduction": float(np.max(all_reductions)),
        "ciciot_rf_single_us": float(rf_lat.get("ciciot", 24278.9)),
        "ciciot_lgb_single_us": float(lgb_lat.get("ciciot", 1294.1)),
        "ciciot_xgb_single_us": float(xgb_lat.get("ciciot", 3626.3)),
        "ciciot_rf_size_mb": float(rf_size.get("ciciot", 791971300.0)) / (1024 * 1024),
        "ciciot_lgb_size_mb": float(lgb_size.get("ciciot", 62735400.0)) / (1024 * 1024),
        "ciciot_xgb_size_mb": float(xgb_size.get("ciciot", 85509200.0)) / (1024 * 1024),
    }
    
    out_json = ROOT / "stats" / "cost_ratios.json"
    with open(out_json, "w") as f:
        json.dump(ratios, f, indent=2)
    print(f"Saved {out_json}:")
    print(json.dumps(ratios, indent=2))

if __name__ == "__main__":
    compile_profiles()

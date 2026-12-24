"""Deterministically merge Kaggle rev_gate_*.csv and cic_iat Run 7 metrics into results/ and judge_need/results/."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KLOGS = ROOT / "results" / "revision_klogs"
RES = ROOT / "results"
JUDGE_RES = ROOT / "judge_need" / "results"

GATE_COLS = [
    "dataset", "protocol", "config_variant", "run_id",
    "learner", "weighting", "topology", "rule", "alpha",
    "n_cal_benign", "k", "q", "feasible", "fp", "n_benign_test",
]


def merge_gate(ds: str, rev_csv: Path | None = None):
    gate_path = RES / ds / "gate.csv"
    df_old = pd.read_csv(gate_path)
    if "config_variant" not in df_old.columns:
        df_old["config_variant"] = "main"

    if rev_csv is not None:
        df_new = pd.read_csv(rev_csv)
        keep_old = df_old[~((df_old["learner"] == "LightGBM") & (df_old["topology"] == "flat"))].copy()
        df_merged = pd.concat([keep_old[GATE_COLS], df_new[GATE_COLS]], ignore_index=True)
    else:
        df_merged = df_old[GATE_COLS].copy()

    df_merged = df_merged.sort_values(
        ["config_variant", "run_id", "learner", "topology", "weighting", "rule", "alpha"]
    ).reset_index(drop=True)
    df_merged.to_csv(gate_path, index=False)

    # Immediate strict parity check against metrics_long.csv
    ml = pd.read_csv(RES / ds / "metrics_long.csv")
    ml_fp = ml[(ml["rule"] != "R0") & (ml["assign"] == "A0") & (ml["feasible"] == True) & (ml["metric"] == "fp")][
        ["config_variant", "run_id", "learner", "weighting", "topology", "rule", "alpha", "value"]
    ].rename(columns={"value": "ml_fp"})
    merged_check = ml_fp.merge(
        df_merged,
        on=["config_variant", "run_id", "learner", "weighting", "topology", "rule", "alpha"],
        how="left",
    )
    missing = int(merged_check["fp"].isna().sum())
    assert missing == 0, f"{ds}: {missing} gate rows missing after merge!"
    mismatch = int((merged_check["ml_fp"].round().astype(int) != merged_check["fp"].round().astype(int)).sum())
    assert mismatch == 0, f"{ds}: {mismatch} gate fp mismatches after merge!"
    print(f"[GATE OK] {ds}: {len(df_merged)} rows, {len(merged_check)} checked -> 0 missing, 0 mismatches")


def merge_ciciot_run7():
    ml_path = RES / "ciciot" / "metrics_long.csv"
    r7_path = KLOGS / "rev-gate-ciciot" / "rev_ciciot_cic_iat_run7_metrics_long.csv"
    df_ml = pd.read_csv(ml_path)
    df_r7 = pd.read_csv(r7_path)
    dedup_cols = [
        "dataset", "protocol", "run_id", "learner", "weighting", "topology",
        "config_variant", "rule", "alpha", "assign", "metric",
    ]
    df_combined = pd.concat([df_ml, df_r7], ignore_index=True)
    df_combined = df_combined.drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)

    # Verify cic_iat cb now has 10 runs at primary conformal alpha=0.01 A0
    check = df_combined[
        (df_combined["config_variant"] == "cic_iat")
        & (df_combined["learner"] == "LightGBM")
        & (df_combined["topology"] == "flat")
        & (df_combined["weighting"] == "cb")
        & (df_combined["rule"] == "conformal")
        & np.isclose(df_combined["alpha"], 0.01)
        & (df_combined["assign"] == "A0")
        & (df_combined["metric"] == "rare_macro_f1")
    ]
    assert len(check) == 10, f"Expected 10 runs for cic_iat cb, got {len(check)}"
    df_combined.to_csv(ml_path, index=False)
    print(f"[CIC_IAT OK] metrics_long.csv updated ({len(df_combined)} rows, J=10 cic_iat cb mean={check['value'].mean():.6f})")


def sync_results_to_judge_need():
    for ds in ["botiot", "unsw_random", "unsw_official", "edge", "ciciot"]:
        shutil.copy2(RES / ds / "gate.csv", JUDGE_RES / ds / "gate.csv")
    shutil.copy2(RES / "ciciot" / "metrics_long.csv", JUDGE_RES / "ciciot" / "metrics_long.csv")

    rev_out = RES / "revision_klogs"
    judge_rev_out = JUDGE_RES / "revision_klogs"
    for kname, files in [
        ("rev-gate-botiot-unsw", ["rev_gate_botiot.csv", "rev_gate_unsw_random.csv"]),
        ("rev-gate-ciciot", ["rev_gate_ciciot.csv", "rev_ciciot_cic_iat_run7_metrics_long.csv"]),
    ]:
        (rev_out / kname).mkdir(parents=True, exist_ok=True)
        (judge_rev_out / kname).mkdir(parents=True, exist_ok=True)
        for fn in files:
            src = KLOGS / kname / fn
            shutil.copy2(src, rev_out / kname / fn)
            shutil.copy2(src, judge_rev_out / kname / fn)
    print("[SYNC OK] Updated gate.csv, ciciot/metrics_long.csv, and revision_klogs in judge_need/results/")


if __name__ == "__main__":
    merge_ciciot_run7()
    merge_gate("botiot", KLOGS / "rev-gate-botiot-unsw" / "rev_gate_botiot.csv")
    merge_gate("unsw_random", KLOGS / "rev-gate-botiot-unsw" / "rev_gate_unsw_random.csv")
    merge_gate("ciciot", KLOGS / "rev-gate-ciciot" / "rev_gate_ciciot.csv")
    merge_gate("unsw_official", None)
    merge_gate("edge", None)
    sync_results_to_judge_need()

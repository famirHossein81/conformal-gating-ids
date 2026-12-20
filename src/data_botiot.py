"""
src/data_botiot.py - Bot-IoT Preprocessing & Ingestion
Implements Step 3.1 of the pre-registered pipeline.
Composite labels, anti-leakage feature filtering, two-pass subsampling,
group-aware deduplication, and 2x5 CV split generation.
"""

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.common import (
    make_groups,
    make_dev_and_pool,
    make_cv_runs,
    assert_disjoint,
)

EXPECTED_LABELS = sorted([
    "Benign",
    "DDoS-HTTP",
    "DDoS-TCP",
    "DDoS-UDP",
    "DoS-HTTP",
    "DoS-TCP",
    "DoS-UDP",
    "Reconnaissance-OS_Fingerprint",
    "Reconnaissance-Service_Scan",
    "Theft-Keylogging",
    "Theft-Data_Exfiltration",
])

MAIN_CATEGORICAL = ["proto", "flgs", "state"]
MAIN_NUMERIC = [
    "pkts", "bytes", "dur", "mean", "stddev", "sum", "min", "max",
    "spkts", "dpkts", "sbytes", "dbytes", "rate", "srate", "drate"
]
MAIN_FEATURES = MAIN_CATEGORICAL + MAIN_NUMERIC

AGG_FEATURES = [
    "tnbpsrcip", "tnbpdstip", "tnp_psrcip", "tnp_pdstip", "tnp_perproto",
    "tnp_per_dport", "ar_p_proto_p_srcip", "ar_p_proto_p_dstip",
    "n_in_conn_p_dstip", "n_in_conn_p_srcip", "ar_p_proto_p_sport",
    "ar_p_proto_p_dport", "pkts_p_state_p_protocol_p_destip",
    "pkts_p_state_p_protocol_p_srcip"
]

DROPPED_REASONS = {
    "identifiers_time": [
        "pkseqid", "stime", "ltime", "saddr", "daddr", "sport", "dport", "seq"
    ],
    "redundant_encodings": ["flgs_number", "proto_number", "state_number"],
    "leakage_aggregates": AGG_FEATURES,
    "targets": ["attack", "category", "subcategory"],
}

FAMILY_MAP = {
    "Benign": "Benign",
    "DoS-HTTP": "DoS",
    "DoS-TCP": "DoS",
    "DoS-UDP": "DoS",
    "DDoS-HTTP": "DDoS",
    "DDoS-TCP": "DDoS",
    "DDoS-UDP": "DDoS",
    "Reconnaissance-OS_Fingerprint": "Reconnaissance",
    "Reconnaissance-Service_Scan": "Reconnaissance",
    "Theft-Keylogging": "Theft",
    "Theft-Data_Exfiltration": "Theft",
}


def build_composite_label(df: pd.DataFrame) -> pd.Series:
    cat = df["category"].astype(str).str.strip()
    sub = df["subcategory"].astype(str).str.strip()
    return pd.Series(
        np.where(cat == "Normal", "Benign", cat + "-" + sub),
        index=df.index,
        dtype=object,
    )


def process_botiot(
    data_dir: str,
    out_dir: str,
    sample_T: int = 100_000,
    sample_f: float = 0.04,
    seed: int = 2026,
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Locate files matching reduced_data_*.csv
    search_pattern = str(Path(data_dir) / "**" / "reduced_data_*.csv")
    csv_files = sorted(glob.glob(search_pattern, recursive=True))
    if not csv_files:
        # direct pattern check
        csv_files = sorted(glob.glob(str(Path(data_dir) / "reduced_data_*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"No files matching 'reduced_data_*.csv' found in data_dir={data_dir}."
        )

    print(f"[Bot-IoT] Found {len(csv_files)} files: {[Path(f).name for f in csv_files]}")

    # Pass 1: Count classes in full raw data
    print("[Bot-IoT] Pass 1: Scanning raw class frequencies...")
    raw_counts = {}
    for f in csv_files:
        # Read only category and subcategory
        cols = pd.read_csv(f, nrows=1).columns
        col_map = {c: c.strip().lower() for c in cols}
        inv_map = {v: k for k, v in col_map.items()}
        cat_col = inv_map["category"]
        sub_col = inv_map["subcategory"]
        df_labels = pd.read_csv(f, usecols=[cat_col, sub_col])
        df_labels = df_labels.rename(columns={cat_col: "category", sub_col: "subcategory"})
        labels = build_composite_label(df_labels)
        counts = labels.value_counts().to_dict()
        for k, v in counts.items():
            raw_counts[k] = raw_counts.get(k, 0) + v

    print(f"[Bot-IoT] Raw class counts: {raw_counts}")

    # Pass 2: Filter and Sample
    print(f"[Bot-IoT] Pass 2: Ingesting & sampling (T={sample_T}, f={sample_f})...")
    rng = np.random.default_rng(seed)
    dfs_main = []
    dfs_agg = []
    sampled_labels = []

    for f in csv_files:
        df_full = pd.read_csv(f)
        df_full.columns = [c.strip().lower() for c in df_full.columns]

        # Verify required columns exist
        missing_main = set(MAIN_FEATURES) - set(df_full.columns)
        assert not missing_main, f"Missing main features in {f}: {missing_main}"

        # Clean infinities
        df_full = df_full.replace([np.inf, -np.inf], np.nan)

        labels = build_composite_label(df_full)
        unique_in_file = sorted(set(labels.unique()))
        unexpected = unique_in_file - set(EXPECTED_LABELS)
        assert not unexpected, f"Unexpected labels in {f}: {unexpected}"

        # Determine rows to keep based on class full raw counts
        keep_mask = np.zeros(len(df_full), dtype=bool)
        for label_val in unique_in_file:
            idx = np.where(labels == label_val)[0]
            if raw_counts[label_val] < sample_T:
                keep_mask[idx] = True
            else:
                rand_draw = rng.random(len(idx)) < sample_f
                keep_mask[idx[rand_draw]] = True

        df_sub = df_full.iloc[keep_mask].copy()
        labels_sub = labels.iloc[keep_mask].values

        # Cast numerics to float32
        for num_col in MAIN_NUMERIC:
            df_sub[num_col] = df_sub[num_col].astype("float32")

        # Keep categoricals as object/category
        for cat_col in MAIN_CATEGORICAL:
            df_sub[cat_col] = df_sub[cat_col].astype(str).str.strip().astype("category")

        dfs_main.append(df_sub[MAIN_FEATURES])
        dfs_agg.append(df_sub[MAIN_FEATURES + AGG_FEATURES])
        sampled_labels.append(labels_sub)

    X_df = pd.concat(dfs_main, ignore_index=True)
    X_agg_df = pd.concat(dfs_agg, ignore_index=True)
    y = np.concatenate(sampled_labels)

    # Cast agg numerics to float32
    for c in AGG_FEATURES:
        X_agg_df[c] = X_agg_df[c].astype("float32")

    sampled_counts = pd.Series(y).value_counts().to_dict()
    print(f"[Bot-IoT] Post-sampling counts: {sampled_counts}")

    # Assert exactly 11 labels present
    present_labels = sorted(list(np.unique(y)))
    assert set(present_labels) == set(EXPECTED_LABELS), (
        f"Present labels {present_labels} != expected {EXPECTED_LABELS}"
    )

    # Assert family mapping covers all
    for lab in present_labels:
        assert lab in FAMILY_MAP, f"Label {lab} missing from FAMILY_MAP"

    # Compute Duplicate Groups
    print("[Bot-IoT] Computing duplicate groups via feature vector hashing...")
    groups = make_groups(X_df)
    n_total = len(y)
    n_groups = len(np.unique(groups))
    pct_duplicates = float(100.0 * (n_total - n_groups) / n_total)

    # Check for label conflicts across identical feature groups
    group_df = pd.DataFrame({"group": groups, "label": y})
    label_counts_per_group = group_df.groupby("group")["label"].nunique()
    conflicting_groups = set(label_counts_per_group[label_counts_per_group > 1].index)
    n_conflicting_groups = len(conflicting_groups)
    n_conflicting_rows = int(group_df["group"].isin(conflicting_groups).sum())

    # Rare classes: attack classes with pool share < 2%
    # Note: benign is not an attack class
    attack_mask = y != "Benign"
    total_pool_attacks = int(attack_mask.sum())
    rare_classes = []
    for lab, cnt in sampled_counts.items():
        if lab != "Benign":
            share = cnt / total_pool_attacks
            if share < 0.02:
                rare_classes.append(lab)
    rare_classes = sorted(rare_classes)
    print(f"[Bot-IoT] Identified rare classes (<2% attack share): {rare_classes}")

    # Development and Pool Splitting (Step 4.1)
    dev_idx, pool_idx, dropped_rows = make_dev_and_pool(y, groups, min_rows=100, seed=seed)
    print(f"[Bot-IoT] Splits: len(dev)={len(dev_idx)}, len(pool)={len(pool_idx)}, dropped={dropped_rows}")

    # Standard Protocol 2x5 CV Runs on Pool (Step 4.2)
    y_pool = y[pool_idx]
    g_pool = groups[pool_idx]
    runs = make_cv_runs(y_pool, g_pool, seed_base=1000)

    # Remap run indices from pool-relative to global indices
    global_runs = []
    for r in runs:
        gr = dict(
            run_id=r["run_id"],
            rep=r["rep"],
            fold=r["fold"],
            train=pool_idx[r["train"]],
            cal=pool_idx[r["cal"]],
            test=pool_idx[r["test"]],
        )
        assert_disjoint(gr, groups)
        global_runs.append(gr)

    # Save Output Files
    print(f"[Bot-IoT] Writing output artifacts to {out_path}...")
    X_df.to_parquet(out_path / "X.parquet", index=False)
    X_agg_df.to_parquet(out_path / "X_agg.parquet", index=False)
    np.save(out_path / "y.npy", y)
    np.save(out_path / "groups.npy", groups)

    # Save splits
    splits_dict = {
        "dev": dev_idx,
        "pool": pool_idx,
    }
    for gr in global_runs:
        rid = gr["run_id"]
        splits_dict[f"run{rid}_train"] = gr["train"]
        splits_dict[f"run{rid}_cal"] = gr["cal"]
        splits_dict[f"run{rid}_test"] = gr["test"]
    np.savez_compressed(out_path / "splits.npz", **splits_dict)

    # Save dataset_report.json
    report = {
        "dataset": "Bot-IoT",
        "source": "vigneshvenkateswaran/bot-iot-5-data",
        "raw_counts": raw_counts,
        "sampled_counts": sampled_counts,
        "rare_classes": rare_classes,
        "family_map": FAMILY_MAP,
        "features_main": MAIN_FEATURES,
        "features_dropped_reasons": DROPPED_REASONS,
        "total_rows": n_total,
        "unique_groups": n_groups,
        "pct_exact_duplicates": pct_duplicates,
        "n_conflicting_groups": n_conflicting_groups,
        "n_conflicting_rows": n_conflicting_rows,
        "len_dev": len(dev_idx),
        "len_pool": len(pool_idx),
        "dropped_dev_small_class_rows": dropped_rows,
    }
    with open(out_path / "dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[Bot-IoT] Preprocessing successfully completed! Artifacts saved in {out_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bot-IoT Preprocessing")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing raw Bot-IoT CSVs")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for processed files")
    parser.add_argument("--sample_T", type=int, default=100_000)
    parser.add_argument("--sample_f", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    process_botiot(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        sample_T=args.sample_T,
        sample_f=args.sample_f,
        seed=args.seed,
    )

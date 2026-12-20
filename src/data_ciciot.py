"""
src/data_ciciot.py - CICIoT2023 Ingestion & Preprocessing
Implements Step 3.3 of the pre-registered pipeline.
Supports streaming/chunked processing of original part-00xxx CSVs,
34-class label taxonomy, hierarchical family mapping, drops capture-time
proxy feature 'IAT' in main config (kept in sensitivity config), and exports 2x5 CV splits.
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

FAMILY_MAP = {
    # DDoS
    "DDoS-RSTFINFlood": "DDoS",
    "DDoS-PSHACK_Flood": "DDoS",
    "DDoS-SYN_Flood": "DDoS",
    "DDoS-UDP_Flood": "DDoS",
    "DDoS-TCP_Flood": "DDoS",
    "DDoS-ICMP_Flood": "DDoS",
    "DDoS-SynonymousIP_Flood": "DDoS",
    "DDoS-ACK_Fragmentation": "DDoS",
    "DDoS-UDP_Fragmentation": "DDoS",
    "DDoS-ICMP_Fragmentation": "DDoS",
    "DDoS-SlowLoris": "DDoS",
    "DDoS-HTTP_Flood": "DDoS",
    # DoS
    "DoS-UDP_Flood": "DoS",
    "DoS-TCP_Flood": "DoS",
    "DoS-SYN_Flood": "DoS",
    "DoS-HTTP_Flood": "DoS",
    # Mirai
    "Mirai-greeth_flood": "Mirai",
    "Mirai-greip_flood": "Mirai",
    "Mirai-udpplain": "Mirai",
    # Recon
    "Recon-PingSweep": "Recon",
    "Recon-OSScan": "Recon",
    "Recon-PortScan": "Recon",
    "Recon-HostDiscovery": "Recon",
    "VulnerabilityScan": "Recon",
    # Spoofing
    "MITM-ArpSpoofing": "Spoofing",
    "DNS_Spoofing": "Spoofing",
    # Brute Force
    "DictionaryBruteForce": "BruteForce",
    # Web
    "SqlInjection": "Web",
    "CommandInjection": "Web",
    "Backdoor_Malware": "Web",
    "Uploading_Attack": "Web",
    "XSS": "Web",
    "BrowserHijacking": "Web",
    # Benign
    "Benign": "Benign",
}


def map_label_to_family(label: str) -> str:
    if label in FAMILY_MAP:
        return FAMILY_MAP[label]
    if label.startswith("DDoS-"):
        return "DDoS"
    if label.startswith("DoS-"):
        return "DoS"
    if label.startswith("Mirai-"):
        return "Mirai"
    if label.startswith("Recon-"):
        return "Recon"
    raise KeyError(f"Label '{label}' is not mapped to any family!")


def process_ciciot(
    data_dir: str,
    out_dir: str,
    sample_T: int = 100_000,
    sample_f: float = 0.02,
    seed: int = 2026,
    chunksize: int = 500_000,
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Locate part CSV files
    csv_files = sorted(glob.glob(str(Path(data_dir) / "**" / "part-*.csv"), recursive=True))
    if not csv_files:
        csv_files = sorted(glob.glob(str(Path(data_dir) / "part-*.csv")))
    if not csv_files:
        # Fallback check for any csv files if dataset was extracted differently
        csv_files = sorted(glob.glob(str(Path(data_dir) / "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No part-*.csv files found in data_dir={data_dir}")

    print(f"[CICIoT2023] Found {len(csv_files)} files. Pass 1: Scanning raw class counts...")

    raw_counts = {}
    for f in csv_files:
        # Read only label column
        try:
            for chunk in pd.read_csv(f, usecols=["label"], chunksize=chunksize):
                clean_lbls = chunk["label"].astype(str).str.strip().replace({"BenignTraffic": "Benign"})
                counts = clean_lbls.value_counts().to_dict()
                for k, v in counts.items():
                    raw_counts[k] = raw_counts.get(k, 0) + v
        except Exception as e:
            print(f"Error reading labels from {f}: {e}")
            raise e

    print(f"[CICIoT2023] Found {len(raw_counts)} unique raw classes.")

    # Pass 2: Ingest and Sample
    print(f"[CICIoT2023] Pass 2: Sampling and feature extraction (T={sample_T}, f={sample_f})...")
    rng = np.random.default_rng(seed)

    dfs_main = []
    dfs_iat = []
    sampled_labels = []

    iat_col_name = None

    for f in csv_files:
        for chunk in pd.read_csv(f, chunksize=chunksize):
            chunk = chunk.replace([np.inf, -np.inf], np.nan)
            labels = chunk["label"].astype(str).str.strip().replace({"BenignTraffic": "Benign"})
            unique_in_chunk = sorted(set(labels.unique()))

            # Sampling mask
            keep_mask = np.zeros(len(chunk), dtype=bool)
            for lab in unique_in_chunk:
                idx = np.where(labels == lab)[0]
                if raw_counts.get(lab, 0) < sample_T:
                    keep_mask[idx] = True
                else:
                    rand_draw = rng.random(len(idx)) < sample_f
                    keep_mask[idx[rand_draw]] = True

            chunk_sub = chunk.iloc[keep_mask].copy()
            labels_sub = labels.iloc[keep_mask].values

            # Determine IAT feature column (case-insensitive check)
            if iat_col_name is None:
                for c in chunk.columns:
                    if c.strip().lower() == "iat":
                        iat_col_name = c
                        break

            # Feature columns: all numeric except 'label'
            feature_cols = [c for c in chunk.columns if c.strip().lower() != "label"]
            main_cols = [c for c in feature_cols if c != iat_col_name]

            # Cast to float32
            for c in feature_cols:
                chunk_sub[c] = pd.to_numeric(chunk_sub[c], errors="coerce").astype("float32")

            dfs_main.append(chunk_sub[main_cols])
            if iat_col_name is not None:
                dfs_iat.append(chunk_sub[feature_cols])
            sampled_labels.append(labels_sub)

    X_df = pd.concat(dfs_main, ignore_index=True)
    y = np.concatenate(sampled_labels)
    if dfs_iat:
        X_iat_df = pd.concat(dfs_iat, ignore_index=True)
    else:
        X_iat_df = X_df.copy()

    sampled_counts = pd.Series(y).value_counts().to_dict()
    print(f"[CICIoT2023] Post-sampling total rows: {len(y):,}. Classes: {len(sampled_counts)}")

    # Assert all classes mapped to family
    unique_labels = sorted(list(np.unique(y)))
    for lab in unique_labels:
        _ = map_label_to_family(lab)

    # Rare classes: attack classes with pool share < 2%
    attack_mask = y != "Benign"
    total_pool_attacks = int(attack_mask.sum())
    rare_classes = []
    for lab, cnt in sampled_counts.items():
        if lab != "Benign":
            if (cnt / total_pool_attacks) < 0.02:
                rare_classes.append(lab)
    rare_classes = sorted(rare_classes)
    print(f"[CICIoT2023] Rare classes (<2% pool attack share): {rare_classes}")

    # Groups and duplicate control
    print("[CICIoT2023] Computing duplicate groups via feature vector hashing...")
    groups = make_groups(X_df)
    n_total = len(y)
    n_groups = len(np.unique(groups))
    pct_duplicates = float(100.0 * (n_total - n_groups) / n_total)

    # Development and Pool Splitting
    dev_idx, pool_idx, dropped_rows = make_dev_and_pool(y, groups, min_rows=100, seed=seed)
    print(f"[CICIoT2023] Splits: len(dev)={len(dev_idx)}, len(pool)={len(pool_idx)}, dropped={dropped_rows}")

    y_pool = y[pool_idx]
    g_pool = groups[pool_idx]
    runs = make_cv_runs(y_pool, g_pool, seed_base=1000)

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

    # Save outputs
    print(f"[CICIoT2023] Writing output artifacts to {out_path}...")
    X_df.to_parquet(out_path / "X.parquet", index=False)
    X_iat_df.to_parquet(out_path / "X_iat.parquet", index=False)
    np.save(out_path / "y.npy", y)
    np.save(out_path / "groups.npy", groups)

    splits_dict = {"dev": dev_idx, "pool": pool_idx}
    for gr in global_runs:
        rid = gr["run_id"]
        splits_dict[f"run{rid}_train"] = gr["train"]
        splits_dict[f"run{rid}_cal"] = gr["cal"]
        splits_dict[f"run{rid}_test"] = gr["test"]
    np.savez_compressed(out_path / "splits.npz", **splits_dict)

    report = {
        "dataset": "CICIoT2023",
        "source": "congyuanxu/ciciot2023",
        "raw_counts": raw_counts,
        "sampled_counts": sampled_counts,
        "rare_classes": rare_classes,
        "family_map": {lab: map_label_to_family(lab) for lab in unique_labels},
        "features_main": list(X_df.columns),
        "features_iat": list(X_iat_df.columns),
        "dropped_features": [iat_col_name] if iat_col_name else [],
        "total_rows": n_total,
        "unique_groups": n_groups,
        "pct_exact_duplicates": pct_duplicates,
        "len_dev": len(dev_idx),
        "len_pool": len(pool_idx),
        "dropped_dev_small_rows": dropped_rows,
    }
    with open(out_path / "dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[CICIoT2023] Preprocessing complete. Artifacts written to {out_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CICIoT2023 Preprocessing")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing part-*.csv files")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--sample_T", type=int, default=100_000)
    parser.add_argument("--sample_f", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    process_ciciot(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        sample_T=args.sample_T,
        sample_f=args.sample_f,
        seed=args.seed,
    )

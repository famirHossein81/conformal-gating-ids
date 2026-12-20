"""
src/data_edge.py - Edge-IIoTset Ingestion & Preprocessing
Implements Step 3.4 of the pre-registered pipeline.
Loads DNN-EdgeIIoT-dataset.csv, strips network payload/time/IP identifiers,
handles high-cardinality categorical dropping, maps 15 classes to 6 families,
samples majority classes, hashes feature groups, and builds 2x5 CV splits.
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
    "Backdoor",
    "DDoS_HTTP",
    "DDoS_ICMP",
    "DDoS_TCP",
    "DDoS_UDP",
    "Fingerprinting",
    "MITM",
    "Password",
    "Port_Scanning",
    "Ransomware",
    "SQL_injection",
    "Uploading",
    "Vulnerability_scanner",
    "XSS",
])

DROPPED_IDENTIFIERS = [
    "frame.time",
    "ip.src_host",
    "ip.dst_host",
    "arp.src.proto_ipv4",
    "arp.dst.proto_ipv4",
    "http.file_data",
    "http.request.full_uri",
    "icmp.transmit_timestamp",
    "http.request.uri.query",
    "tcp.options",
    "tcp.payload",
    "tcp.srcport",
    "tcp.dstport",
    "udp.port",
    "mqtt.msg",
    "Attack_label",
    "Attack_type",
]

FAMILY_MAP = {
    "DDoS_UDP": "DDoS",
    "DDoS_ICMP": "DDoS",
    "DDoS_TCP": "DDoS",
    "DDoS_HTTP": "DDoS",
    "Port_Scanning": "InfoGathering",
    "Fingerprinting": "InfoGathering",
    "Vulnerability_scanner": "InfoGathering",
    "MITM": "MITM",
    "SQL_injection": "Injection",
    "XSS": "Injection",
    "Uploading": "Injection",
    "Backdoor": "Malware",
    "Password": "Malware",
    "Ransomware": "Malware",
    "Benign": "Benign",
}


def process_edge(
    data_dir: str,
    out_dir: str,
    sample_T: int = 100_000,
    sample_f: float = 0.10,
    seed: int = 2026,
    chunksize: int = 200_000,
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Locate DNN-EdgeIIoT-dataset.csv
    csv_file = Path(data_dir) / "DNN-EdgeIIoT-dataset.csv"
    if not csv_file.exists():
        matches = list(Path(data_dir).rglob("DNN-EdgeIIoT-dataset.csv"))
        if not matches:
            matches = list(Path(data_dir).rglob("*EdgeIIoT*.csv"))
        if not matches:
            raise FileNotFoundError(f"DNN-EdgeIIoT-dataset.csv not found in data_dir={data_dir}")
        csv_file = matches[0]

    print(f"[Edge-IIoTset] Loading {csv_file.name} (size: {csv_file.stat().st_size / 1e6:.1f} MB)...", flush=True)

    # Ingest: try pyarrow engine first (blazing fast C++ multi-threaded reader, immune to C tokenizer bugs)
    df_raw = None
    try:
        print("[Edge-IIoTset] Reading with PyArrow engine...", flush=True)
        df_raw = pd.read_csv(csv_file, engine="pyarrow")
        print(f"[Edge-IIoTset] PyArrow loaded {len(df_raw):,} rows successfully.", flush=True)
    except Exception as e:
        print(f"[Edge-IIoTset] PyArrow reader failed ({e}), falling back to standard read_csv with bad lines skipped...", flush=True)
        df_raw = pd.read_csv(csv_file, low_memory=False, on_bad_lines="skip")
        print(f"[Edge-IIoTset] Loaded {len(df_raw):,} rows.", flush=True)

    # Clean column names
    df_raw.columns = [c.strip() for c in df_raw.columns]
    target_col = "Attack_type"
    if target_col not in df_raw.columns:
        for c in df_raw.columns:
            if "attack_type" in c.lower():
                target_col = c
                break

    lbls = df_raw[target_col].astype(str).str.strip().replace({"Normal": "Benign"})
    raw_counts = lbls.value_counts().to_dict()
    print(f"[Edge-IIoTset] Raw class counts: {raw_counts}", flush=True)

    print(f"[Edge-IIoTset] Sampling (T={sample_T}, f={sample_f})...", flush=True)
    rng = np.random.default_rng(seed)
    keep_mask = np.zeros(len(df_raw), dtype=bool)
    for lab, cnt in raw_counts.items():
        idx = np.where(lbls == lab)[0]
        if cnt < sample_T:
            keep_mask[idx] = True
        else:
            rand_draw = rng.random(len(idx)) < sample_f
            keep_mask[idx[rand_draw]] = True

    df_sampled = df_raw.iloc[keep_mask].copy()
    y = lbls.iloc[keep_mask].values
    del df_raw  # Free memory immediately

    sampled_counts = pd.Series(y).value_counts().to_dict()
    print(f"[Edge-IIoTset] Post-sampling rows: {len(y):,}. Class counts: {sampled_counts}", flush=True)

    # Assert label set
    unique_labels = sorted(list(np.unique(y)))
    assert set(unique_labels) == set(EXPECTED_LABELS), (
        f"Unexpected labels: {unique_labels} != {EXPECTED_LABELS}"
    )

    # Feature cleaning
    drop_cols = [c for c in DROPPED_IDENTIFIERS if c in df_sampled.columns]
    df_features = df_sampled.drop(columns=drop_cols).copy()

    # High-cardinality object columns drop rule (> 1000 distinct values)
    high_card_dropped = []
    categorical_cols = []
    numeric_cols = []

    for c in df_features.columns:
        if df_features[c].dtype == object or str(df_features[c].dtype) == "category":
            n_distinct = df_features[c].nunique(dropna=True)
            if n_distinct > 1000:
                high_card_dropped.append((c, n_distinct))
            else:
                categorical_cols.append(c)
                df_features[c] = df_features[c].astype(str).str.strip().astype("category")
        else:
            numeric_cols.append(c)
            df_features[c] = pd.to_numeric(df_features[c], errors="coerce").astype("float32")

    if high_card_dropped:
        print(f"[Edge-IIoTset] Dropped high-cardinality columns (>1000 unique): {high_card_dropped}")
        df_features = df_features.drop(columns=[c for c, _ in high_card_dropped])

    # Assert all classes mapped to family
    for lab in unique_labels:
        assert lab in FAMILY_MAP, f"Label {lab} missing in FAMILY_MAP"

    # Rare classes: attack classes with pool share < 2%
    attack_mask = y != "Benign"
    total_pool_attacks = int(attack_mask.sum())
    rare_classes = []
    for lab, cnt in sampled_counts.items():
        if lab != "Benign":
            if (cnt / total_pool_attacks) < 0.02:
                rare_classes.append(lab)
    rare_classes = sorted(rare_classes)
    print(f"[Edge-IIoTset] Rare classes (<2% pool attack share): {rare_classes}")

    # Group hashing
    print("[Edge-IIoTset] Computing duplicate groups via feature vector hashing...")
    groups = make_groups(df_features)
    n_total = len(y)
    n_groups = len(np.unique(groups))
    pct_duplicates = float(100.0 * (n_total - n_groups) / n_total)

    # Splits
    dev_idx, pool_idx, dropped_rows = make_dev_and_pool(y, groups, min_rows=100, seed=seed)
    print(f"[Edge-IIoTset] Splits: len(dev)={len(dev_idx)}, len(pool)={len(pool_idx)}, dropped={dropped_rows}")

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

    # Save artifacts
    print(f"[Edge-IIoTset] Writing output artifacts to {out_path}...")
    df_features.to_parquet(out_path / "X.parquet", index=False)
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
        "dataset": "Edge-IIoTset",
        "source": "mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot",
        "raw_counts": raw_counts,
        "sampled_counts": sampled_counts,
        "rare_classes": rare_classes,
        "family_map": FAMILY_MAP,
        "features": list(df_features.columns),
        "categorical_features": categorical_cols,
        "dropped_identifiers": [c for c in DROPPED_IDENTIFIERS if c in df_sampled.columns],
        "dropped_high_cardinality": high_card_dropped,
        "total_rows": n_total,
        "unique_groups": n_groups,
        "pct_exact_duplicates": pct_duplicates,
        "len_dev": len(dev_idx),
        "len_pool": len(pool_idx),
        "dropped_dev_small_rows": dropped_rows,
    }
    with open(out_path / "dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[Edge-IIoTset] Preprocessing complete. Artifacts written to {out_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Edge-IIoTset Preprocessing")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing DNN-EdgeIIoT-dataset.csv")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--sample_T", type=int, default=100_000)
    parser.add_argument("--sample_f", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    process_edge(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        sample_T=args.sample_T,
        sample_f=args.sample_f,
        seed=args.seed,
    )

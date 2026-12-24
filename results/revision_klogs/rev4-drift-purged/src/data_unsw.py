"""
src/data_unsw.py - UNSW-NB15 Preprocessing & Split Ingestion
Implements Step 3.2 of the pre-registered pipeline.
Enforces exact row-count assertions (175,341 train, 82,332 test),
handles both UNSW-random and UNSW-official protocols, and exports
the sensitivity configuration without TTL features.
"""

import argparse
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
    make_unsw_official_runs,
    assert_disjoint,
)

EXPECTED_TRAIN_ROWS = 175_341
EXPECTED_TEST_ROWS = 82_332

EXPECTED_LABELS = sorted([
    "Benign",
    "Analysis",
    "Backdoor",
    "DoS",
    "Exploits",
    "Fuzzers",
    "Generic",
    "Reconnaissance",
    "Shellcode",
    "Worms",
])

CATEGORICAL_FEATURES = ["proto", "service", "state"]
TTL_FEATURES = ["sttl", "dttl", "ct_state_ttl"]
DROPPED_COLUMNS = ["id", "label", "attack_cat"]


def clean_unsw_df(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    df = df.copy()
    # Normalize attack_cat to Benign or category name
    if "attack_cat" not in df.columns:
        raise ValueError("Missing 'attack_cat' column in UNSW dataset")
    raw_cat = df["attack_cat"].fillna("Normal").astype(str).str.strip()
    labels = np.where(raw_cat.isin(["Normal", "normal", ""]), "Benign", raw_cat)

    # Feature columns (42 features total)
    feature_cols = [c for c in df.columns if c not in DROPPED_COLUMNS]
    assert len(feature_cols) == 42, f"Expected 42 features, found {len(feature_cols)}: {feature_cols}"

    X = df[feature_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    # Cast types
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype(str).str.strip().astype("category")

    numeric_cols = [c for c in feature_cols if c not in CATEGORICAL_FEATURES]
    for c in numeric_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype("float32")

    return X, labels


def process_unsw(data_dir: str, out_dir: str, seed: int = 2026):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    random_out = out_path / "unsw_random"
    official_out = out_path / "unsw_official"
    random_out.mkdir(parents=True, exist_ok=True)
    official_out.mkdir(parents=True, exist_ok=True)

    # 1. Locate files
    files = list(Path(data_dir).glob("*.csv")) + list(Path(data_dir).rglob("*.csv"))
    f175 = None
    f82 = None

    for f in set(files):
        try:
            # Check length with low-overhead line count or pd.read_csv
            line_count = sum(1 for _ in open(f, "rb")) - 1
            if line_count == EXPECTED_TRAIN_ROWS:
                f175 = f
            elif line_count == EXPECTED_TEST_ROWS:
                f82 = f
        except Exception:
            continue

    if f175 is None or f82 is None:
        # Fallback to direct name checks
        train_file = Path(data_dir) / "UNSW_NB15_training-set.csv"
        test_file = Path(data_dir) / "UNSW_NB15_testing-set.csv"
        if train_file.exists() and test_file.exists():
            df1 = pd.read_csv(train_file)
            df2 = pd.read_csv(test_file)
            if len(df1) == EXPECTED_TRAIN_ROWS:
                f175, f82 = train_file, test_file
            elif len(df2) == EXPECTED_TRAIN_ROWS:
                f175, f82 = test_file, train_file

    assert f175 is not None and f82 is not None, (
        f"Could not locate partitions with {EXPECTED_TRAIN_ROWS} and {EXPECTED_TEST_ROWS} rows in {data_dir}"
    )

    print(f"[UNSW] Ingesting training partition ({f175.name}) and testing partition ({f82.name})...")
    df_train_raw = pd.read_csv(f175)
    df_test_raw = pd.read_csv(f82)

    # Critical assertions from pipeline Step 3.2
    assert len(df_train_raw) == EXPECTED_TRAIN_ROWS, (
        f"Assertion failed: training-set row count {len(df_train_raw)} != {EXPECTED_TRAIN_ROWS}"
    )
    assert len(df_test_raw) == EXPECTED_TEST_ROWS, (
        f"Assertion failed: testing-set row count {len(df_test_raw)} != {EXPECTED_TEST_ROWS}"
    )
    print(f"[UNSW] Row count assertions passed: {len(df_train_raw):,} train, {len(df_test_raw):,} test.")

    X_train_raw, y_train_raw = clean_unsw_df(df_train_raw)
    X_test_raw, y_test_raw = clean_unsw_df(df_test_raw)

    # Assert label sets
    all_labels_train = set(np.unique(y_train_raw))
    all_labels_test = set(np.unique(y_test_raw))
    combined_labels = sorted(list(all_labels_train | all_labels_test))
    assert combined_labels == EXPECTED_LABELS, (
        f"Unexpected UNSW labels: {combined_labels} != {EXPECTED_LABELS}"
    )

    # Combined for global group hashing
    X_all = pd.concat([X_train_raw, X_test_raw], ignore_index=True)
    y_all = np.concatenate([y_train_raw, y_test_raw])
    groups_all = make_groups(X_all)

    groups_train = groups_all[:len(X_train_raw)]
    groups_test = groups_all[len(X_train_raw):]

    # Check test overlap with train in official split
    train_group_set = set(groups_train)
    test_overlap_mask = np.isin(groups_test, list(train_group_set))
    pct_test_overlap = float(100.0 * test_overlap_mask.sum() / len(groups_test))
    print(f"[UNSW-Official] % of test flows whose feature vector appears in training: {pct_test_overlap:.2f}%")

    # =========================================================================
    # PROTOCOL 1: UNSW-RANDOM (Exchangeable Control)
    # =========================================================================
    print("\n[UNSW] Generating UNSW-random artifacts (exchangeable control)...")
    dev_rand, pool_rand, dropped_rand = make_dev_and_pool(y_all, groups_all, min_rows=100, seed=seed)
    y_pool_rand = y_all[pool_rand]
    g_pool_rand = groups_all[pool_rand]
    runs_rand = make_cv_runs(y_pool_rand, g_pool_rand, seed_base=1000)

    # Attack share < 2% in pool
    pool_attack_mask = y_pool_rand != "Benign"
    total_pool_attacks = int(pool_attack_mask.sum())
    pool_counts = pd.Series(y_pool_rand).value_counts().to_dict()
    rare_classes_rand = []
    for lab, cnt in pool_counts.items():
        if lab != "Benign":
            if (cnt / total_pool_attacks) < 0.02:
                rare_classes_rand.append(lab)
    rare_classes_rand = sorted(rare_classes_rand)
    print(f"[UNSW-Random] Rare classes (<2% pool attack share): {rare_classes_rand}")

    global_runs_rand = []
    for r in runs_rand:
        gr = dict(
            run_id=r["run_id"],
            rep=r["rep"],
            fold=r["fold"],
            train=pool_rand[r["train"]],
            cal=pool_rand[r["cal"]],
            test=pool_rand[r["test"]],
        )
        assert_disjoint(gr, groups_all)
        global_runs_rand.append(gr)

    # Save random protocol
    X_all.to_parquet(random_out / "X.parquet", index=False)
    # Sensitivity config: without TTL features
    no_ttl_cols = [c for c in X_all.columns if c not in TTL_FEATURES]
    X_all[no_ttl_cols].to_parquet(random_out / "X_nottl.parquet", index=False)
    np.save(random_out / "y.npy", y_all)
    np.save(random_out / "groups.npy", groups_all)

    splits_rand_dict = {"dev": dev_rand, "pool": pool_rand}
    for gr in global_runs_rand:
        rid = gr["run_id"]
        splits_rand_dict[f"run{rid}_train"] = gr["train"]
        splits_rand_dict[f"run{rid}_cal"] = gr["cal"]
        splits_rand_dict[f"run{rid}_test"] = gr["test"]
    np.savez_compressed(random_out / "splits.npz", **splits_rand_dict)

    report_rand = {
        "dataset": "UNSW-NB15",
        "protocol": "unsw_random",
        "source": "mrwellsdavid/unsw-nb15",
        "counts": pd.Series(y_all).value_counts().to_dict(),
        "rare_classes": rare_classes_rand,
        "features": list(X_all.columns),
        "features_dropped_nottl": TTL_FEATURES,
        "total_rows": len(y_all),
        "unique_groups": len(np.unique(groups_all)),
        "pct_exact_duplicates": float(100.0 * (len(y_all) - len(np.unique(groups_all))) / len(y_all)),
        "len_dev": len(dev_rand),
        "len_pool": len(pool_rand),
        "dropped_dev_small_rows": dropped_rand,
    }
    with open(random_out / "dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(report_rand, f, indent=2)

    # =========================================================================
    # PROTOCOL 2: UNSW-OFFICIAL (Drift Benchmark)
    # =========================================================================
    print("\n[UNSW] Generating UNSW-official artifacts (drift benchmark)...")
    # Rare classes based on official training set
    train_attacks_mask = y_train_raw != "Benign"
    total_train_attacks = int(train_attacks_mask.sum())
    train_counts = pd.Series(y_train_raw).value_counts().to_dict()
    rare_classes_off = []
    for lab, cnt in train_counts.items():
        if lab != "Benign":
            if (cnt / total_train_attacks) < 0.02:
                rare_classes_off.append(lab)
    rare_classes_off = sorted(rare_classes_off)
    print(f"[UNSW-Official] Rare classes (<2% official train attack share): {rare_classes_off}")

    # Official splits: 5-fold on training file x 2 model seeds -> 10 runs
    official_runs = make_unsw_official_runs(
        groups_train, y_train_raw, n_test=len(X_test_raw), seed_base=1000
    )

    X_train_raw.to_parquet(official_out / "X_train.parquet", index=False)
    X_test_raw.to_parquet(official_out / "X_test.parquet", index=False)
    np.save(official_out / "y_train.npy", y_train_raw)
    np.save(official_out / "y_test.npy", y_test_raw)
    np.save(official_out / "groups_train.npy", groups_train)
    np.save(official_out / "groups_test.npy", groups_test)
    np.save(official_out / "test_overlap_mask.npy", test_overlap_mask)

    splits_off_dict = {
        "dedup_test_idx": np.where(~test_overlap_mask)[0]
    }
    for r in official_runs:
        rid = r["run_id"]
        splits_off_dict[f"run{rid}_train"] = r["train"]
        splits_off_dict[f"run{rid}_cal"] = r["cal"]
        splits_off_dict[f"run{rid}_test"] = r["test"]
    np.savez_compressed(official_out / "splits.npz", **splits_off_dict)

    report_off = {
        "dataset": "UNSW-NB15",
        "protocol": "unsw_official",
        "source": "mrwellsdavid/unsw-nb15",
        "train_rows": len(X_train_raw),
        "test_rows": len(X_test_raw),
        "train_counts": train_counts,
        "test_counts": pd.Series(y_test_raw).value_counts().to_dict(),
        "rare_classes": rare_classes_off,
        "features": list(X_train_raw.columns),
        "pct_test_overlap_in_train": pct_test_overlap,
        "n_dedup_test_rows": int((~test_overlap_mask).sum()),
    }
    with open(official_out / "dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(report_off, f, indent=2)

    print(f"[UNSW] Both protocols successfully processed into {out_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UNSW-NB15 Preprocessing")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing UNSW CSVs")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    process_unsw(data_dir=args.data_dir, out_dir=args.out_dir, seed=args.seed)

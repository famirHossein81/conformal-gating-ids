"""
src/common.py - Shared Core Pipeline Module
Implements splits, duplicate group hashing, cost-sensitive weight maps,
conformal/PAC/percentile gates, attack assignment strategies, metrics, and inferential statistics.

Strict anti-leakage: all transformers, weights, gates, and thresholds are fit
strictly on the designated train or calibration partitions.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import binom
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    matthews_corrcoef,
    balanced_accuracy_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from statsmodels.stats.multitest import multipletests


def get_code_version() -> str:
    """Return the git commit hash recorded in src/VERSION or fallback to git rev-parse."""
    version_file = Path(__file__).resolve().parent / "VERSION"
    if version_file.exists():
        v = version_file.read_text(encoding="utf-8").strip()
        if v:
            return v
    try:
        import subprocess
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


# ==============================================================================
# 1. SPLITS & GROUP HASHING (Step 4)
# ==============================================================================

def make_groups(X: pd.DataFrame) -> np.ndarray:
    """Identical feature vectors -> same group id to prevent duplicate leakage."""
    h = pd.util.hash_pandas_object(X, index=False).values
    return pd.factorize(h)[0]


def make_dev_and_pool(
    y: np.ndarray, groups: np.ndarray, min_rows: int = 100, seed: int = 2026
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    10% of groups -> development set (tuning only).
    Classes with < min_rows rows stay fully in the pool.
    """
    y = np.asarray(y)
    counts = pd.Series(y).value_counts()
    small = set(counts[counts < min_rows].index)
    eligible = np.where(~np.isin(y, list(small)))[0]
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    _, dev_rel = next(sgkf.split(np.zeros(len(eligible)), y[eligible], groups[eligible]))
    dev = eligible[dev_rel]
    dev_groups = np.unique(groups[dev])
    pool = np.where(~np.isin(groups, dev_groups))[0]
    dropped = len(y) - len(dev) - len(pool)  # rows of small classes sharing a group with dev rows
    return dev, pool, dropped


def make_cv_runs(y_pool: np.ndarray, g_pool: np.ndarray, seed_base: int = 1000) -> List[Dict[str, Any]]:
    """
    2 repetitions x 5 folds; inside each, 25% of the non-test part is calibration -> 60/20/20.
    """
    runs = []
    for rep in range(2):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed_base + rep)
        for fold, (trc, te) in enumerate(outer.split(np.zeros(len(y_pool)), y_pool, g_pool)):
            inner = StratifiedGroupKFold(
                n_splits=4, shuffle=True, random_state=seed_base + 100 + 10 * rep + fold
            )
            tr_rel, cal_rel = next(inner.split(np.zeros(len(trc)), y_pool[trc], g_pool[trc]))
            runs.append(
                dict(
                    run_id=rep * 5 + fold,
                    rep=rep,
                    fold=fold,
                    train=trc[tr_rel],
                    cal=trc[cal_rel],
                    test=te,
                )
            )
    return runs


def make_unsw_official_runs(
    train_groups: np.ndarray, y_train_full: np.ndarray, n_test: int, seed_base: int = 1000
) -> List[Dict[str, Any]]:
    """
    UNSW-official protocol:
    Test set is fixed (the entire testing-set file of 82,332 rows).
    Training file (175,341 rows) split via 5-fold StratifiedGroupKFold into train and calibration.
    2 model seeds per fold -> runs run_id = 5 * s + j, s in {0, 1}, 10 runs total.
    """
    runs = []
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed_base)
    splits = list(sgkf.split(np.zeros(len(y_train_full)), y_train_full, train_groups))
    for s in range(2):
        for j, (tr_idx, cal_idx) in enumerate(splits):
            run_id = 5 * s + j
            runs.append(
                dict(
                    run_id=run_id,
                    rep=s,
                    fold=j,
                    train=tr_idx,
                    cal=cal_idx,
                    test=np.arange(n_test),  # relative index into test set
                )
            )
    return runs


def assert_disjoint(run: Dict[str, Any], groups: np.ndarray):
    """Assert no duplicate feature vectors leak across train, cal, and test."""
    a, b, c = (set(groups[run[k]]) for k in ("train", "cal", "test"))
    assert not (a & b) and not (a & c) and not (b & c), "group leakage between splits"


# ==============================================================================
# 2. CLASS WEIGHTS (Step 6)
# ==============================================================================

def class_weight_map(
    y_train: np.ndarray, scheme: str, beta: Optional[float] = None, s: float = 1.0
) -> Dict[Any, float]:
    """
    Computes class weights normalized to mean weight = 1 (same scale for every scheme).
    Schemes: 'none', 'balanced', 'cb', 'cb_pow'.
    """
    classes, counts = np.unique(y_train, return_counts=True)
    K = len(classes)
    if scheme == "none":
        w = np.ones(K, dtype=float)
    elif scheme == "balanced":
        w = counts.sum() / (K * counts.astype(float))
    elif scheme in ("cb", "cb_pow"):
        if beta is None:
            raise ValueError(f"beta must be provided for scheme '{scheme}'")
        w = (1.0 - beta) / (1.0 - np.power(beta, counts.astype(float)))
        if scheme == "cb_pow":
            w = np.power(w, s)
    else:
        raise ValueError(f"Unknown weight scheme: {scheme}")

    w = w / w.mean()  # mean weight = 1
    return dict(zip(classes, w))


def sample_weights(y_train: np.ndarray, wmap: Dict[Any, float]) -> np.ndarray:
    """Map class weights to per-sample weights."""
    return pd.Series(y_train).map(wmap).to_numpy(dtype=float)


# ==============================================================================
# 3. DECISION RULES & GATES (Step 7)
# ==============================================================================

def gate_threshold(
    cal_benign_scores: np.ndarray, alpha: float, rule: str, delta: float = 0.05
) -> Tuple[Optional[float], Optional[int], bool]:
    """
    Computes non-conformity gate threshold q.
    A flow is flagged as attack iff S(x) > q.
    Returns: (q, k, feasible)
    """
    s = np.sort(np.asarray(cal_benign_scores, dtype=float))
    n = len(s)
    if n == 0:
        return None, None, False

    if rule == "percentile":
        # naive plug-in, no finite-sample correction
        return float(np.quantile(s, 1.0 - alpha)), None, True
    elif rule == "conformal":
        # marginal guarantee: E[FPR] <= alpha
        k = int(np.ceil((n + 1) * (1.0 - alpha) - 1e-9))
    elif rule == "pac":
        # P(FPR > alpha) <= delta over calibration draw
        ks = np.arange(1, n + 1)
        ok = binom.sf(ks - 1, n, 1.0 - alpha) <= delta
        k = int(ks[ok][0]) if ok.any() else n + 1
    else:
        raise ValueError(f"Unknown decision rule: {rule}")

    if k > n:
        return None, k, False  # infeasible: not enough benign calibration flows
    return float(s[k - 1]), k, True


# ==============================================================================
# 4. ATTACK-TYPE ASSIGNMENT (Step 7)
# ==============================================================================

def assign_attack_type(
    P_attack: np.ndarray,
    attack_classes: List[str],
    assign_strategy: str = "A0",
    tau_map: Optional[Dict[str, float]] = None,
    logit_t: float = 0.0,
    pi_map: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    Assigns attack classes to flows flagged as attack.
    P_attack: array of shape (N_flagged, len(attack_classes)) containing posterior probabilities.
    assign_strategy:
      - 'A0': plain argmax over attack classes.
      - 'A1': argmax of P[:, k] / tau_k over attack classes.
      - 'A2': argmax of log(P[:, k] + 1e-12) - t * log(pi_k) over attack classes.
    """
    if len(P_attack) == 0:
        return np.array([], dtype=object)

    att_arr = np.asarray(attack_classes, dtype=object)
    if assign_strategy == "A0":
        best_idx = np.argmax(P_attack, axis=1)
        return att_arr[best_idx]

    elif assign_strategy == "A1":
        if tau_map is None:
            tau_vec = np.ones(len(attack_classes), dtype=float)
        else:
            tau_vec = np.array([tau_map.get(c, 1.0) for c in attack_classes], dtype=float)
        scaled_P = P_attack / np.maximum(tau_vec, 1e-6)
        best_idx = np.argmax(scaled_P, axis=1)
        return att_arr[best_idx]

    elif assign_strategy == "A2":
        if pi_map is None:
            pi_vec = np.ones(len(attack_classes), dtype=float) / len(attack_classes)
        else:
            pi_vec = np.array([pi_map.get(c, 1e-6) for c in attack_classes], dtype=float)
        scores = np.log(P_attack + 1e-12) - logit_t * np.log(pi_vec + 1e-12)
        best_idx = np.argmax(scores, axis=1)
        return att_arr[best_idx]

    else:
        raise ValueError(f"Unknown assignment strategy: {assign_strategy}")


def compute_tau_map(
    P_cal: np.ndarray, y_cal: np.ndarray, classes: List[str], rare_classes: List[str]
) -> Dict[str, float]:
    """
    A1 calibration:
    For each rare class k with >= 5 calibration rows:
      tau_k = max(quantile_0.10(P_cal[y_cal == k, k]), 0.05)
    For all other classes, tau_k = 1.0.
    """
    class_to_idx = {c: i for i, c in enumerate(classes)}
    tau_map = {}
    for c in classes:
        if c in rare_classes and (y_cal == c).sum() >= 5:
            c_idx = class_to_idx[c]
            cal_scores_k = P_cal[y_cal == c, c_idx]
            tau_k = float(np.quantile(cal_scores_k, 0.10))
            tau_map[c] = max(tau_k, 0.05)
        else:
            tau_map[c] = 1.0
    return tau_map


def tune_logit_adjustment_t(
    P_cal_attack: np.ndarray,
    y_cal_attack: np.ndarray,
    attack_classes: List[str],
    pi_map: Dict[str, float],
) -> float:
    """
    A2 tuning:
    Choose t in {0, 0.25, 0.5, 0.75, 1.0} by macro-F1 over attack classes
    on the calibration attack rows. Ties -> prefer smaller t.
    """
    if len(y_cal_attack) == 0:
        return 0.0

    candidates = [0.0, 0.25, 0.5, 0.75, 1.0]
    best_t = 0.0
    best_f1 = -1.0

    for t in candidates:
        preds = assign_attack_type(
            P_cal_attack,
            attack_classes=attack_classes,
            assign_strategy="A2",
            logit_t=t,
            pi_map=pi_map,
        )
        _, _, f1_per_class, _ = precision_recall_fscore_support(
            y_cal_attack, preds, labels=attack_classes, zero_division=0
        )
        mean_f1 = float(np.mean(f1_per_class))
        if mean_f1 > best_f1 + 1e-9:  # strict improvement prefers smaller t on ties
            best_f1 = mean_f1
            best_t = t

    return best_t


# ==============================================================================
# 5. METRICS (Step 8)
# ==============================================================================

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    all_classes: List[str],
    rare_classes: List[str],
    P: Optional[np.ndarray] = None,
    benign_label: str = "Benign",
) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Computes all standard and fine-grained metrics on the test partition.
    Returns: (metrics_dict, confusion_matrix_array)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    all_classes = list(all_classes)
    rare_classes = list(rare_classes)
    attack_classes = [c for c in all_classes if c != benign_label]
    nonrare_attack_classes = [c for c in attack_classes if c not in rare_classes]

    is_true_benign = y_true == benign_label
    is_pred_benign = y_pred == benign_label

    n_benign = int(np.sum(is_true_benign))
    fp = int(np.sum(is_true_benign & (~is_pred_benign)))
    benign_fpr = float(fp / n_benign) if n_benign > 0 else 0.0

    is_true_attack = ~is_true_benign
    n_attack = int(np.sum(is_true_attack))
    tp_attack = int(np.sum(is_true_attack & (~is_pred_benign)))
    detection_rate = float(tp_attack / n_attack) if n_attack > 0 else 0.0

    # Fast O(N) integer confusion matrix via searchsorted on sorted classes
    K = len(all_classes)
    sort_idx = np.argsort(all_classes)
    sorted_classes = np.asarray(all_classes)[sort_idx]
    inv_sort = np.empty(K, dtype=np.int64)
    inv_sort[sort_idx] = np.arange(K, dtype=np.int64)

    yt_idx = inv_sort[np.searchsorted(sorted_classes, y_true)]
    yp_idx = inv_sort[np.searchsorted(sorted_classes, y_pred)]
    cm = np.bincount(yt_idx * K + yp_idx, minlength=K * K).reshape(K, K)

    supports = cm.sum(axis=1)
    pred_totals = cm.sum(axis=0)
    tp_per_class = np.diag(cm).astype(np.float64)

    precisions = np.divide(tp_per_class, pred_totals, out=np.zeros(K, dtype=np.float64), where=pred_totals > 0)
    recalls = np.divide(tp_per_class, supports, out=np.zeros(K, dtype=np.float64), where=supports > 0)
    denom_f1 = precisions + recalls
    f1s = np.divide(2.0 * precisions * recalls, denom_f1, out=np.zeros(K, dtype=np.float64), where=denom_f1 > 0)

    p_map = dict(zip(all_classes, precisions))
    r_map = dict(zip(all_classes, recalls))
    f_map = dict(zip(all_classes, f1s))
    sup_map = dict(zip(all_classes, supports))

    macro_f1_all = float(np.mean(f1s))

    # Rare classes
    rare_present = [c for c in rare_classes if sup_map.get(c, 0) > 0]
    if len(rare_present) > 0:
        rare_macro_f1 = float(np.mean([f_map[c] for c in rare_present]))
        rare_macro_recall = float(np.mean([r_map[c] for c in rare_present]))
        rare_macro_precision = float(np.mean([p_map[c] for c in rare_present]))
    else:
        rare_macro_f1 = 0.0
        rare_macro_recall = 0.0
        rare_macro_precision = 0.0

    # Non-rare attack classes
    nonrare_present = [c for c in nonrare_attack_classes if sup_map.get(c, 0) > 0]
    if len(nonrare_present) > 0:
        nonrare_attack_macro_f1 = float(np.mean([f_map[c] for c in nonrare_present]))
    else:
        nonrare_attack_macro_f1 = 0.0

    # Exact algebraic MCC and balanced accuracy directly from confusion matrix cm
    present_mask = supports > 0
    if int(np.sum(present_mask)) > 1:
        t_sum = supports.astype(np.float64)
        p_sum = pred_totals.astype(np.float64)
        n_correct = float(np.sum(tp_per_class))
        n_samples = float(np.sum(t_sum))
        cov_ytyp = n_correct * n_samples - float(np.dot(t_sum, p_sum))
        cov_ypyp = n_samples * n_samples - float(np.dot(p_sum, p_sum))
        cov_ytyt = n_samples * n_samples - float(np.dot(t_sum, t_sum))
        denom_mcc = np.sqrt(cov_ytyt * cov_ypyp)
        mcc = float(cov_ytyp / denom_mcc) if denom_mcc > 0 else 0.0
    else:
        mcc = 0.0
    balanced_acc = float(np.mean(recalls[present_mask])) if np.any(present_mask) else 0.0

    metrics = {
        "benign_fpr": benign_fpr,
        "fp": fp,
        "n_benign": n_benign,
        "detection_rate": detection_rate,
        "macro_f1_all": macro_f1_all,
        "rare_macro_f1": rare_macro_f1,
        "rare_macro_recall": rare_macro_recall,
        "rare_macro_precision": rare_macro_precision,
        "nonrare_attack_macro_f1": nonrare_attack_macro_f1,
        "mcc": mcc,
        "balanced_accuracy": balanced_acc,
    }

    # Per-class metrics
    for c in all_classes:
        metrics[f"precision__{c}"] = float(p_map[c])
        metrics[f"recall__{c}"] = float(r_map[c])
        metrics[f"f1__{c}"] = float(f_map[c])
        metrics[f"support__{c}"] = int(sup_map[c])

    # PR-AUC for rare classes if probabilities provided
    if P is not None and P.shape[1] == len(all_classes):
        for c in rare_classes:
            c_idx = all_classes.index(c)
            if sup_map.get(c, 0) > 0 and sup_map.get(c, 0) < len(y_true):
                try:
                    pr_auc = float(average_precision_score((yt_idx == c_idx).astype(int), P[:, c_idx]))
                    metrics[f"pr_auc__{c}"] = pr_auc
                except Exception:
                    metrics[f"pr_auc__{c}"] = 0.0
            else:
                metrics[f"pr_auc__{c}"] = 0.0

    return metrics, cm


# ==============================================================================
# 6. INFERENTIAL STATISTICS (Step 10)
# ==============================================================================

def corrected_ttest(
    a: np.ndarray, b: np.ndarray, n_train: float, n_test: float
) -> Dict[str, float]:
    """
    Nadeau-Bengio corrected resampled t-test over J paired runs.
    Corrects variance underestimation from overlapping resampled partitions.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    J = len(d)
    if J <= 1:
        mean = float(d.mean()) if J == 1 else 0.0
        return dict(diff=mean, lo=mean, hi=mean, t=np.nan, p=1.0)

    se = np.sqrt((1.0 / J + n_test / n_train) * d.var(ddof=1))
    mean = float(d.mean())
    if se == 0:
        return dict(diff=mean, lo=mean, hi=mean, t=np.nan, p=1.0 if mean == 0 else 0.0)

    t = mean / se
    p = float(2 * stats.t.sf(abs(t), J - 1))
    half = float(stats.t.ppf(0.975, J - 1) * se)
    return dict(diff=mean, lo=mean - half, hi=mean + half, t=t, p=p)


def holm(pvals: List[float]) -> np.ndarray:
    """Holm-Bonferroni step-down family-wise adjusted p-values."""
    if len(pvals) == 0:
        return np.array([])
    return multipletests(pvals, method="holm")[1]

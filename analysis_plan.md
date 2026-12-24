> **Note:** This document is an **internally documented analysis plan** (dated 2026-11-03); it was **not externally pre-registered** with a public registry or DOI. See Supplementary Note S1 for all subsequent deviations and revision audits.

# Analysis Plan: On the Roles of Cost-Sensitive Loss Weighting and Conformal False-Alarm Gating in Imbalanced IoT Intrusion Detection

**Date Frozen:** 2026-11-03  
**Status:** Internally documented prior to full experiment execution (not externally pre-registered).

---

## Part 0. Core Principle

1. **The test data is sacred.** You never choose anything (a hyperparameter, $\alpha$, $\beta$, the power $s$, a threshold, which seed to report, which model to show) by looking at test results. Every choice is made on the *development set* or the *calibration set*, as written below.

---

## Part 1. Research Questions, Hypotheses, and Primary Metrics

### Framing
In imbalanced IoT intrusion detection, is rare-attack detection driven by the **classifier topology** (flat vs. 2-tier vs. 3-tier cascade), by the **class weighting**, by the **learner**, or by the **decision rule**? And can a **conformal false-alarm gate** give an *auditable* false-alarm budget, when does that guarantee break (drift), and how much benign traffic is needed to repair it?

### Research Questions
- **RQ1 (weighting).** Does class weighting (balanced / class-balanced / power-scaled class-balanced) improve rare-attack detection over no weighting, for a flat model?
- **RQ2 (topology).** With weighting held fixed, do 2-tier and 3-tier cascades differ from a flat model in rare-attack detection?
- **RQ3 (learner).** Do LightGBM, XGBoost, Random Forest and an MLP differ at the same false-alarm budget?
- **RQ4 (decision rule).** At the same nominal false-alarm level $\alpha$, does the conformal gate differ from the plain percentile threshold, and does the high-probability (PAC) gate behave as theory predicts?
- **RQ5 (validity and drift).** Is the realised false-alarm rate $\le \alpha$ when calibration and test are exchangeable, how badly is it violated under the UNSW-NB15 official-split drift, and how many labelled benign flows from the new environment are needed to restore it?
- **RQ6 (cost).** What does inference cost on a CPU, measured on the real models?

### Pre-Registered Hypotheses and Decision Criteria

| ID | Hypothesis | How it is decided |
|---|---|---|
| H1 | Every weighting scheme gives higher **rare macro-F1** than no weighting (flat LightGBM, primary operating point). | Corrected t-test, Holm-adjusted $p < 0.05$, per dataset. |
| H2 | 2-tier and 3-tier cascades are **equivalent** to flat in rare macro-F1 when all use the CB weighting. | "Equivalent" only if the 95% corrected CI of the difference lies fully inside $[−0.02, +0.02]$. Otherwise "different" (if $p_{\text{Holm}} < 0.05$) or "inconclusive". |
| H3 | Under exchangeable splits, conformal gate pooled realised FPR is consistent with $\le \alpha$ at every feasible $\alpha$. | The Clopper–Pearson 95% lower bound of pooled FPR must be $\le \alpha$. |
| H4 | Conformal and percentile gates are equivalent in rare macro-F1 at the same $\alpha$. | Equivalence margin $\pm 0.01$, as in H2. |
| H5 | (exploratory) Learners differ at the primary operating point. | Corrected t-test, Holm. No direction assumed. |

### Primary Operating Point
- Conformal gate, nominal $\alpha = 0.01$, attack-type assignment A0 (plain argmax).
- Everything else is secondary/exploratory.

### Metrics
- **Primary metrics:** rare macro-F1 and benign FPR.
- **Secondary metrics:** rare macro-recall, rare macro-precision, macro-F1 over all classes, attack detection rate, MCC, balanced accuracy.

---

## Part 2. Datasets and Preprocessing

Four datasets are evaluated. TON-IoT Modbus is excluded from the main study (4 register features, 71.5% duplicates, conflicting labels).

### General Rules for All Datasets
1. **Assert, don't assume.** Validate expected columns and expected row counts on load.
2. **Label strings:** strip whitespace.
3. **Infinity:** replace $\pm\infty$ with `NaN`.
4. **Benign class name:** normalized to `"Benign"`.
5. **Families:** explicitly defined dictionary mapping; assert all classes mapped.
6. **Two-pass sampling:** pass 1 counts classes in full raw data. Pass 2 retains all rows of classes with count $< T$, and samples rows of larger classes with probability $f$ using `rng = np.random.default_rng(2026)` on sorted files.
7. **Rare set:** attack class with overall pool share $< 2\%$. Fixed once and recorded in `dataset_report.json`. (For UNSW-official, share is computed on the official training partition.)
8. **Group hashing:** duplicate rows get the hash of their feature vector. Rows in the same group never cross train / cal / test splits.

### 2.1 Bot-IoT (5% extract)
- **Source:** Kaggle `vigneshvenkateswaran/bot-iot-5-data`, files matching `reduced_data_*.csv`.
- **Column names:** stripped and lower-cased.
- **Composite label:** if `category == "Normal"` $\to$ `"Benign"`; otherwise `category + "-" + subcategory`.
  - Exactly 11 labels: `Benign`, `DDoS-HTTP`, `DDoS-TCP`, `DDoS-UDP`, `DoS-HTTP`, `DoS-TCP`, `DoS-UDP`, `Reconnaissance-OS_Fingerprint`, `Reconnaissance-Service_Scan`, `Theft-Keylogging`, `Theft-Data_Exfiltration`.
- **Sampling:** $T = 100\,000$, $f = 0.04$.
- **Main features (18):**
  - Categorical: `proto, flgs, state`
  - Numeric: `pkts, bytes, dur, mean, stddev, sum, min, max, spkts, dpkts, sbytes, dbytes, rate, srate, drate`
- **Dropped features:**
  - Identifiers/time: `pkseqid, stime, ltime, saddr, daddr, sport, dport, seq`
  - Redundant encodings: `flgs_number, proto_number, state_number`
  - Capture-wide per-IP aggregates (leakage): `tnbpsrcip, tnbpdstip, tnp_psrcip, tnp_pdstip, tnp_perproto, tnp_per_dport, ar_p_proto_p_srcip, ar_p_proto_p_dstip, n_in_conn_p_dstip, n_in_conn_p_srcip, ar_p_proto_p_sport, ar_p_proto_p_dport, pkts_p_state_p_protocol_p_destip, pkts_p_state_p_protocol_p_srcip`
  - Targets: `attack, category, subcategory`
- **Sensitivity configuration "BotIoT+agg":** retains the 18 features plus the 14 aggregates.
- **Families:** `Benign`, `DoS: DoS-*`, `DDoS: DDoS-*`, `Reconnaissance: Reconnaissance-*`, `Theft: Theft-*`.

### 2.2 UNSW-NB15
- **Source:** `UNSW_NB15_training-set.csv` (assert 175,341 rows) and `UNSW_NB15_testing-set.csv` (assert 82,332 rows) from `mrwellsdavid/unsw-nb15`.
- **Labels (10):** `attack_cat` stripped, `"Normal"` $\to$ `"Benign"`. Expected: `Benign, Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, Worms`.
- **Features (42):** all columns except `id, label, attack_cat`. Categorical: `proto, service, state`.
- **Sensitivity config "UNSW-noTTL":** drops `sttl, dttl, ct_state_ttl`.
- **Sampling:** No sampling.
- **Protocols:**
  - **UNSW-official:** train/cal on 175k file, test on 82k file.
  - **UNSW-random:** pool both files, standard 2x5 grouped CV.
- Cascades: flat and 2-tier only (no natural 3-tier family hierarchy).

### 2.3 CICIoT2023
- **Source:** Kaggle `congyuanxu/ciciot2023`, original CSV part files (`part-00xxx-....csv`).
- **Labels (34):** `label` stripped, `"BenignTraffic"` $\to$ `"Benign"`.
- **Family map:**
  - `DDoS`: `DDoS-*`
  - `DoS`: `DoS-*`
  - `Mirai`: `Mirai-*`
  - `Recon`: `Recon-*`, `VulnerabilityScan`
  - `Spoofing`: `MITM-ArpSpoofing`, `DNS_Spoofing`
  - `BruteForce`: `DictionaryBruteForce`
  - `Web`: `SqlInjection`, `CommandInjection`, `Backdoor_Malware`, `Uploading_Attack`, `XSS`, `BrowserHijacking`
  - `Benign`: `Benign`
- **Sampling:** $T = 100\,000$, $f = 0.02$. Read with `chunksize=500_000`, `float32`.
- **Features:** 46 numeric feature columns excluding `label`. Main configuration drops `IAT`. Sensitivity configuration "CIC+IAT" includes `IAT`.

### 2.4 Edge-IIoTset
- **Source:** `DNN-EdgeIIoT-dataset.csv` (Ferrag / Kaggle).
- **Labels (15):** `Attack_type` stripped, `"Normal"` $\to$ `"Benign"`.
- **Dropped columns:** `frame.time, ip.src_host, ip.dst_host, arp.src.proto_ipv4, arp.dst.proto_ipv4, http.file_data, http.request.full_uri, icmp.transmit_timestamp, http.request.uri.query, tcp.options, tcp.payload, tcp.srcport, tcp.dstport, udp.port, mqtt.msg, Attack_label, Attack_type`.
- Remaining object columns $\to$ categorical. If $>1\,000$ distinct values, drop.
- **Family map:**
  - `DDoS`: `DDoS_UDP, DDoS_ICMP, DDoS_TCP, DDoS_HTTP`
  - `InfoGathering`: `Port_Scanning, Fingerprinting, Vulnerability_scanner`
  - `MITM`: `MITM`
  - `Injection`: `SQL_injection, XSS, Uploading`
  - `Malware`: `Backdoor, Password, Ransomware`
  - `Benign`: `Benign`
- **Sampling:** $T = 100\,000$, $f = 0.10$.

---

## Part 3. Splits Protocol

```python
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

def make_groups(X: pd.DataFrame) -> np.ndarray:
    """Identical feature vectors -> same group id."""
    h = pd.util.hash_pandas_object(X, index=False).values
    return pd.factorize(h)[0]

def make_dev_and_pool(y, groups, min_rows=100, seed=2026):
    """10% of groups -> development set (tuning only). Classes with < min_rows rows stay fully in the pool."""
    y = np.asarray(y)
    counts = pd.Series(y).value_counts()
    small = set(counts[counts < min_rows].index)
    eligible = np.where(~np.isin(y, list(small)))[0]
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    _, dev_rel = next(sgkf.split(np.zeros(len(eligible)), y[eligible], groups[eligible]))
    dev = eligible[dev_rel]
    dev_groups = np.unique(groups[dev])
    pool = np.where(~np.isin(groups, dev_groups))[0]
    dropped = len(y) - len(dev) - len(pool)
    return dev, pool, dropped

def make_cv_runs(y_pool, g_pool, seed_base=1000):
    """2 repetitions x 5 folds; inside each, 25% of the non-test part is calibration -> 60/20/20."""
    runs = []
    for rep in range(2):
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed_base + rep)
        for fold, (trc, te) in enumerate(outer.split(np.zeros(len(y_pool)), y_pool, g_pool)):
            inner = StratifiedGroupKFold(n_splits=4, shuffle=True,
                                         random_state=seed_base + 100 + 10 * rep + fold)
            tr_rel, cal_rel = next(inner.split(np.zeros(len(trc)), y_pool[trc], g_pool[trc]))
            runs.append(dict(run_id=rep * 5 + fold, rep=rep, fold=fold,
                             train=trc[tr_rel], cal=trc[cal_rel], test=te))
    return runs

def assert_disjoint(run, groups):
    a, b, c = (set(groups[run[k]]) for k in ("train", "cal", "test"))
    assert not (a & b) and not (a & c) and not (b & c), "group leakage between splits"
```

### Protocols
- **Standard Protocol (Bot-IoT, CICIoT2023, Edge-IIoTset, UNSW-random):** 10% dev set isolated for HPO; pool split via 2 repetitions $\times$ 5 folds into 60/20/20 train/cal/test. Disjoint group assertions strictly verified.
- **UNSW-official Protocol:** Test set = 82,332 official test rows. Training set (175,341) partitioned via 5-fold StratifiedGroupKFold into train and calibration. 2 model seeds per fold ($5\cdot s + j$) $\to$ 10 runs. HPO parameters transferred from UNSW-random dev set.

---

## Part 4. Hyperparameter Tuning on Development Set

- Performed exclusively on the isolated 10% development set using Optuna (TPE sampler, `seed=2026`, 30 trials per learner).
- Metric: mean macro-F1 over all classes with balanced class weights using 3-fold StratifiedGroupKFold.
- Parameters frozen across all weighting schemes and topologies:
  - **LightGBM:** `num_leaves` log [15, 255]; `max_depth` $\in \{-1, 6, 8, 12\}$; `learning_rate` log [0.02, 0.2]; `min_child_samples` log [5, 100]; `feature_fraction` [0.5, 1.0]; `bagging_fraction` [0.5, 1.0] (`bagging_freq=1`); `lambda_l2` log [1e-3, 10]; `n_estimators` up to 2000 with early stopping (50 rounds). Final estimators = median best iteration over 3 folds.
  - **XGBoost:** `max_depth` [3, 12]; `learning_rate` log [0.02, 0.2]; `min_child_weight` log [1, 20]; `subsample` [0.5, 1.0]; `colsample_bytree` [0.5, 1.0]; `reg_lambda` log [1e-3, 10]; early stopping (50).
  - **Random Forest:** `n_estimators` = 300 (CICIoT2023: 200); `max_depth` $\in \{10, 20, 30, \text{None}\}$; `min_samples_leaf` [1, 10]; `max_features` $\in \{\text{"sqrt"}, 0.3, 0.5\}$; `max_samples` = 0.5.
  - **MLP:** Fixed 4-layer architecture. Grid: `lr` $\in \{10^{-3}, 3\cdot 10^{-4}\} \times \text{dropout} \in \{0.1, 0.3\}$.
- **CB Grid on Tuned LightGBM:**
  - $\beta \in \{0.99, 0.999, 0.9999\}$ with $s=1.0 \to \beta^*$.
  - $\beta \in \{0.99, 0.999, 0.9999\} \times s \in \{1.0, 1.25, 1.5\} \to (\beta^{**}, s^*)$.
  - If $s^* = 1.0$, cb_pow collapses to cb and is dropped, documented in Deviations.

---

## Part 5. Model Topologies and Weighting Schemes

### Weighting Schemes
Weights computed on training partition only and normalized to mean 1:
```python
def class_weight_map(y_train, scheme, beta=None, s=1.0):
    classes, counts = np.unique(y_train, return_counts=True)
    K = len(classes)
    if scheme == "none":
        w = np.ones(K)
    elif scheme == "balanced":
        w = counts.sum() / (K * counts)
    elif scheme in ("cb", "cb_pow"):
        w = (1.0 - beta) / (1.0 - np.power(beta, counts.astype(float)))
        if scheme == "cb_pow":
            w = np.power(w, s)
    else:
        raise ValueError(scheme)
    w = w / w.mean()
    return dict(zip(classes, w))
```
Schemes: $W = \{\text{none}, \text{balanced}, \text{cb}(\beta^*), \text{cb\_pow}(\beta^{**}, s^*)\}$.

### Evaluated Models
1. **Flat learners (16):** {LightGBM, XGBoost, Random Forest, MLP} $\times$ $W$.
2. **Imbalance baselines (2):** SMOTE + LightGBM (unweighted); BalancedRandomForest.
3. **Cascades (LightGBM, 8 configs; UNSW 4):**
   - 2-tier $\times$ $W$: Level 0 (Benign vs Attack) $\to$ Level 1 (multiclass attack classes).
   - 3-tier $\times$ $W$: Level 0 (Benign vs Attack) $\to$ Level 1 (family) $\to$ Level 2 (intra-family multiclass).
4. **Sensitivity configurations (4):** Flat LightGBM $\times$ $W$ on BotIoT+agg / UNSW-noTTL / CIC+IAT.

### Routing Trace
For cascades, every test rare flow is tracked: `lost_L0`, `lost_L1` (3-tier), `wrong_last`, `correct`. Mechanism is reported as **routing-error propagation**.

---

## Part 6. Decision Rules and Attack Assignment

Non-conformity score: $S(x) = 1 - P[x, b]$, where $b$ is the Benign class probability.  
Calibration benign scores: $s = \text{sort}(\{S(x_i) : y_i = \text{Benign}, i \in \text{Cal}\})$, length $n$.

```python
from scipy.stats import binom

def gate_threshold(cal_benign_scores, alpha, rule, delta=0.05):
    """Returns (q, k, feasible). A flow is flagged as attack iff S(x) > q."""
    s = np.sort(np.asarray(cal_benign_scores, dtype=float))
    n = len(s)
    if rule == "percentile":
        return float(np.quantile(s, 1.0 - alpha)), None, True
    if rule == "conformal":
        k = int(np.ceil((n + 1) * (1.0 - alpha) - 1e-9))
    elif rule == "pac":
        ks = np.arange(1, n + 1)
        ok = binom.sf(ks - 1, n, 1.0 - alpha) <= delta
        k = int(ks[ok][0]) if ok.any() else n + 1
    else:
        raise ValueError(rule)
    if k > n:
        return None, k, False
    return float(s[k - 1]), k, True
```

- **Rules:** R0 (ungated argmax), R1 (percentile), R2 (conformal), R3 (PAC, $\delta=0.05$).
- **Alpha grid:** $\{0.001, 0.005, 0.01, 0.02, 0.05\}$. Infeasible points ($k > n$) recorded as `feasible = False` without fallback.
- **Attack-Type Assignment (flat models):**
  - **A0:** argmax over attack classes.
  - **A1:** $\tau_k = \max(q_{0.10}(P_{\text{cal}}[y=k, k]), 0.05)$ for rare classes with $\ge 5$ calibration instances; $\tau_k = 1$ otherwise. Argmax of $P[:, k] / \tau_k$.
  - **A2 (Logit adjustment):** $\log(P[:,k] + 10^{-12}) - t \cdot \log(\pi_k)$ with $t \in \{0, 0.25, 0.5, 0.75, 1.0\}$ selected on calibration attack flows.

---

## Part 7. Metrics and Statistical Evaluation

### Computed Metrics
`benign_fpr`, `fp`, `n_benign`, `detection_rate`, per-class `precision, recall, f1`, `macro_f1_all`, `rare_macro_f1`, `rare_macro_recall`, `rare_macro_precision`, `nonrare_attack_macro_f1`, `mcc`, `balanced_accuracy`, `pr_auc_<class>`. Full confusion matrices saved per configuration.

### Inferential Statistics
Nadeau–Bengio corrected resampled t-test across the 10 paired runs:
```python
from scipy import stats
from statsmodels.stats.multitest import multipletests

def corrected_ttest(a, b, n_train, n_test):
    d = np.asarray(a, float) - np.asarray(b, float)
    J = len(d)
    se = np.sqrt((1.0 / J + n_test / n_train) * d.var(ddof=1))
    mean = d.mean()
    if se == 0:
        return dict(diff=mean, lo=mean, hi=mean, t=np.nan, p=1.0 if mean == 0 else 0.0)
    t = mean / se
    p = 2 * stats.t.sf(abs(t), J - 1)
    half = stats.t.ppf(0.975, J - 1) * se
    return dict(diff=mean, lo=mean - half, hi=mean + half, t=t, p=p)

def holm(pvals):
    return multipletests(pvals, method="holm")[1]
```

Planned comparisons family per dataset (Holm-adjusted on primary metric at primary operating point):
1. flat-LGBM balanced vs none
2. cb vs none
3. cb_pow vs none (if present)
4. 2-tier-cb vs flat-cb
5. 3-tier-cb vs flat-cb (not UNSW)
6. conformal vs percentile (flat-LGBM-cb, $\alpha=0.01$)
7. XGB-cb vs LGBM-cb
8. RF-cb vs LGBM-cb
9. MLP-cb vs LGBM-cb
10. SMOTE-LGBM vs LGBM-cb
11. BRF vs LGBM-cb

---

## Part 8. Conformal Validity, Drift, and Recalibration Study (RQ5)

1. **Exchangeable validity:** Pooled Clopper–Pearson 95% CI on UNSW-random, CICIoT2023, Edge-IIoTset.
2. **Theory check:** Realized FPR compared against theoretical $\text{Beta}(n+1-k, k)$ law.
3. **Drift diagnosis (UNSW-official):** LightGBM domain classifier (AUC calibration vs test benign); top-10 two-sample Kolmogorov–Smirnov features.
4. **Recalibration experiment:** Permute official-test benign rows; draw $m \in \{100, 250, 500, 1000, 2000, 5000\}$ to recalibrate $q$; evaluate realized FPR and rare macro-F1 on remaining test.

---

## Part 9. Hardware Inference Profiling (RQ6)

Measured on real models on CPU (single-thread and 4-thread):
- Single-flow latency: 200 warm-up, 2,000 evaluations. Median and 99th percentile ($\mu\text{s}$). Full pipeline latency (model + gate + assignment).
- Batch throughput: 10,000 test flows, single-thread and 4-thread.
- Model footprint: model file size on disk and uncompressed memory.
- Host CPU logged via system specifications.

---

## Deviations

- **2026-11-03 (CICIoT2023 cb_pow drop):** Grid search on the isolated 10% development set selected $s^* = 1.0$ (with $\beta^{**} = 0.9999$), which renders `cb_pow` mathematically identical to `cb` ($\beta^* = 0.9999$). Per pre-registered protocol (Part 4 and Part 5), `cb_pow` was dropped for the CICIoT2023 factorial runs to avoid redundant computation and duplicate hypotheses in the Holm family.
